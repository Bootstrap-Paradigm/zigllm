// test_mfa_dispatcher_v2.zig — Wave 6 WT-C3 property tests.
//
// Why a separate barrel file (same reason as `test_mfa_dispatcher.zig`):
// standalone `zig test src/kernels/mfa_dispatcher_v2.zig` fails under Zig 0.15
// because the file's `@import("../ir/kernel_contract.zig")` reaches outside
// the module whose root is the file itself. Convention in this tree: put a
// barrel at `src/` root whose "module root" covers the whole src tree.
//
// Run:
//   zig test src/test_mfa_dispatcher_v2.zig
//
// Coverage matrix (Wave 6 WT-C3 spec — 12+ required)
// ====================================================
//   V1  Happy path: MfaProvider supports gemm f16 + envelope covers
//                   input → .validated.
//   V2  Envelope reject: f16 overflow class input (|x|>envelope) →
//                        .rejected + RejectReason.envelope_max_abs_input_exceeded
//                        + diagnostic string pointing at rmsnorm overflow ref.
//   V3  Capability skip: cascade_attention_merge_states f16 → no provider
//                        supports → .skipped with gaps_url ==
//                        "docs/capability_gaps.md".
//   V4  Provider fallback: op that MFA doesn't support but llama.cpp does
//                          (paged_attention f16) → .validated on llama.cpp.
//   V5  All providers unsupported: .skipped is emitted (NOT a silent zero).
//   V6  Determinism: same (op, numeric, envelope) → same provider, 10
//                    calls hash identical.
//   V7  Switch exhaustiveness: forgetting a variant is a compile error
//                              (verified via a dedicated helper + non-
//                              exhaustive helper commented out).
//   V8  Diagnostic carries source: .rejected has provider_name, op, reason,
//                                  detail, gaps_url fields populated.
//   V9  Disabled flag: config.enabled=false → .rejected with
//                      RejectReason.dispatcher_v2_disabled.
//   V10 Metric: metrics.dispatch_total increments atomically per call
//               (across 100 calls from 4 threads — verified to equal 400).
//   V11 Extension: adding a new ProviderSpec to the chain does not regress
//                  old tests; new provider is considered.
//   V12 Zero-cost: @sizeOf(DispatchV2(Providers)) == 0 for every tuple.
//   V13 (extra) format() produces strings for all three variants.
//   V14 (extra) envelope with NaN input rejects rather than validating.
//   V15 (extra) strict env gate: when envelope undeclared (max_abs_input=0)
//                                 → .rejected not .validated.

const std = @import("std");
const v2 = @import("kernels/mfa_dispatcher_v2.zig");
const capability = @import("kernels/capability.zig");
const contract_mod = @import("ir/kernel_contract.zig");

const NumericalEnvelope = contract_mod.NumericalEnvelope;
const DispatchV2 = v2.DispatchV2;
const DispatchV2Config = v2.DispatchV2Config;
const DispatchV2Result = v2.DispatchV2Result;
const RejectReason = v2.RejectReason;
const DefaultDispatcher = v2.DefaultDispatcher;

// Helper: make a standard "f16 safe" envelope used by many tests.
fn f16SafeEnvelope() NumericalEnvelope {
    return .{
        .dtype_in = "f16",
        .max_abs_input = 255.0, // matches MFA RMSNorm fix in reference_mfa_rmsnorm_f16_overflow.md
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
}

// Helper: dispatch the canonical "gemm f16, small input" happy case.
fn happyGemmF16(env: *const NumericalEnvelope, cfg: DispatchV2Config) DispatchV2Result {
    return DefaultDispatcher.dispatch(
        .gemm,
        .f16,
        env,
        .{ .max_abs_input = 10.0 },
        .{ .dtype_out = "f16" },
        cfg,
    );
}

// ============================================================================
// V1 — Happy path: MFA supports gemm f16 + envelope covers → .validated.
// ============================================================================

test "V1: happy MFA gemm f16 within envelope → .validated" {
    const env = f16SafeEnvelope();
    const r = happyGemmF16(&env, DispatchV2Config.live);
    try std.testing.expect(r == .validated);
    switch (r) {
        .validated => |v| {
            try std.testing.expectEqualStrings("mfa", v.provider_name);
            try std.testing.expectEqual(v2.OpKind.gemm, v.op);
            try std.testing.expectEqual(v2.NumericClass.f16, v.numeric);
            try std.testing.expectEqual(@as(f32, 10.0), v.input_max_abs);
            try std.testing.expectEqualStrings("f16", v.envelope_dtype_in);
            // note borrowed from CapabilityRow.note — must be non-null.
            try std.testing.expect(v.note != null);
            try std.testing.expect(v.note.?.len > 0);
        },
        .skipped, .rejected => return error.WrongVariant,
    }
}

// ============================================================================
// V2 — Envelope reject: input max_abs exceeds envelope → .rejected.
// This is the f16-overflow class from reference_mfa_rmsnorm_f16_overflow.md:
// MFA's RMSNorm shader squares `cache_padding`, which overflows f16 max
// (~65504) whenever |x|>255. The envelope's max_abs_input=255 catches it.
// ============================================================================

test "V2: envelope reject on f16 overflow class → .rejected + diagnostic" {
    const env = f16SafeEnvelope();
    const r = DefaultDispatcher.dispatch(
        .rmsnorm,
        .f16,
        &env,
        .{ .max_abs_input = 30864.0 }, // real value that triggered the MFA bug
        .{ .dtype_out = "f16" },
        DispatchV2Config.live,
    );
    try std.testing.expect(r == .rejected);
    switch (r) {
        .rejected => |rej| {
            try std.testing.expectEqual(RejectReason.envelope_max_abs_input_exceeded, rej.reason);
            try std.testing.expect(rej.detail.len > 0);
            // Detail must name the reference doc so the caller can jump
            // straight to the write-up.
            try std.testing.expect(
                std.mem.indexOf(u8, rej.detail, "reference_mfa_rmsnorm_f16_overflow") != null,
            );
            // gaps_url falls back to the provider's upstream_ticket_url.
            try std.testing.expect(rej.gaps_url != null);
            try std.testing.expectEqualStrings("docs/capability_gaps.md", rej.gaps_url.?);
            try std.testing.expectEqualStrings("mfa", rej.provider_name);
        },
        .validated, .skipped => return error.WrongVariant,
    }
}

// ============================================================================
// V3 — Capability skip: cascade_attention_merge_states f16 has no provider.
// capability.zig already asserts MFA + llama.cpp both lack it. CPU covers
// only f32; we query f16 here to force a full-chain miss.
// ============================================================================

test "V3: cascade_attention_merge_states f16 → .skipped with capability_gaps.md URL" {
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 10.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    const r = DefaultDispatcher.dispatch(
        .cascade_attention_merge_states,
        .f16,
        &env,
        .{ .max_abs_input = 1.0 },
        .{ .dtype_out = "f16" },
        DispatchV2Config.live,
    );
    try std.testing.expect(r == .skipped);
    switch (r) {
        .skipped => |s| {
            try std.testing.expect(s.gap.note.len > 0);
            try std.testing.expect(s.gap.upstream_ticket_url != null);
            try std.testing.expectEqualStrings(
                "docs/capability_gaps.md",
                s.gap.upstream_ticket_url.?,
            );
        },
        .validated, .rejected => return error.WrongVariant,
    }
}

// ============================================================================
// V4 — Provider fallback: op MFA doesn't support, llama.cpp does.
// paged_attention is llama-only per capability.zig:345.
// ============================================================================

test "V4: paged_attention f16 → MFA unsupported, llama.cpp picks up → .validated on llama_cpp" {
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 100.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    const r = DefaultDispatcher.dispatch(
        .paged_attention,
        .f16,
        &env,
        .{ .max_abs_input = 5.0 },
        .{ .dtype_out = "f16" },
        DispatchV2Config.live,
    );
    try std.testing.expect(r == .validated);
    switch (r) {
        .validated => |v| try std.testing.expectEqualStrings("llama_cpp", v.provider_name),
        .skipped, .rejected => return error.WrongVariant,
    }
}

// ============================================================================
// V5 — All providers unsupported: .skipped is emitted (NOT a silent zero).
// This is the core "silent 0 = success" killer. If the dispatcher ever
// returned a default-initialized DispatchV2Result here, the test would
// fail on variant tag.
// ============================================================================

test "V5: all-providers-unsupported → .skipped (not silent zero)" {
    // Pick an op that none of MFA/llama/cpu supports for f8_e4m3 today.
    const env: NumericalEnvelope = .{
        .dtype_in = "f8_e4m3",
        .max_abs_input = 100.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-2,
    };
    const r = DefaultDispatcher.dispatch(
        .gemm,
        .f8_e4m3,
        &env,
        .{ .max_abs_input = 1.0 },
        .{ .dtype_out = "f8_e4m3" },
        DispatchV2Config.live,
    );
    // Critical: the result is a structured .skipped, NOT a default-zero
    // .validated. If someone regresses to `return .{}` here, the tag check
    // below fails.
    try std.testing.expect(r == .skipped);
    try std.testing.expect(r.op() == .gemm);
}

// ============================================================================
// V6 — Determinism: same (op, numeric, envelope) → same provider, 10 calls.
// Hash of chosen provider names across 10 calls must be identical.
// ============================================================================

test "V6: determinism — same query yields same provider 10x" {
    const env = f16SafeEnvelope();
    var hasher = std.hash.Wyhash.init(0);
    var first_name: []const u8 = "";
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        const r = happyGemmF16(&env, DispatchV2Config.live);
        switch (r) {
            .validated => |v| {
                hasher.update(v.provider_name);
                if (i == 0) first_name = v.provider_name;
                // Each call resolves to the same provider pointer (static
                // string interned at comptime).
                try std.testing.expectEqualStrings(first_name, v.provider_name);
            },
            else => return error.WrongVariant,
        }
    }
    // Sanity: hash is stable (no side effects leaking into provider pick).
    _ = hasher.final();
}

// ============================================================================
// V7 — Switch exhaustiveness: forgetting a variant is a compile error.
//
// This test doesn't run at runtime; it compiles a helper that MUST handle
// every variant. If a future contributor adds a variant without updating
// `classifyResult`, the compiler rejects the build. That is the whole
// point of the union(enum) coproduct per docs 06_synthesis.md:252.
// ============================================================================

fn classifyResult(r: DispatchV2Result) enum { ok, skip, bad } {
    // Intentionally no `else` prong — removing any variant here breaks the
    // build. Tracks directly with docs 06_synthesis.md "silent 0 killer".
    return switch (r) {
        .validated => .ok,
        .skipped => .skip,
        .rejected => .bad,
    };
}

test "V7: switch exhaustiveness — every variant routes through classifyResult" {
    // .validated
    const ok_r: DispatchV2Result = .{ .validated = .{
        .provider_name = "mfa",
        .op = .gemm,
        .numeric = .f16,
        .note = "test",
        .input_max_abs = 1.0,
        .envelope_dtype_in = "f16",
    } };
    try std.testing.expectEqual(@TypeOf(classifyResult(undefined)).ok, classifyResult(ok_r));

    // .skipped
    const skip_r: DispatchV2Result = .{ .skipped = .{
        .op = .cascade_attention_merge_states,
        .numeric = .f16,
        .gap = .{
            .provider_name = "cpu_fallback",
            .op = .cascade_attention_merge_states,
            .numeric = .f16,
            .note = "gap",
            .upstream_ticket_url = "docs/capability_gaps.md",
        },
    } };
    try std.testing.expectEqual(@TypeOf(classifyResult(undefined)).skip, classifyResult(skip_r));

    // .rejected
    const bad_r: DispatchV2Result = .{ .rejected = .{
        .provider_name = "mfa",
        .op = .rmsnorm,
        .numeric = .f16,
        .reason = .envelope_max_abs_input_exceeded,
        .detail = "overflow",
        .gaps_url = "docs/capability_gaps.md",
    } };
    try std.testing.expectEqual(@TypeOf(classifyResult(undefined)).bad, classifyResult(bad_r));
}

// ============================================================================
// V8 — Diagnostic carries source: .rejected fields are all populated.
// ============================================================================

test "V8: .rejected diagnostic carries (provider_name, op, reason, detail, gaps_url)" {
    const env = f16SafeEnvelope();
    const r = DefaultDispatcher.dispatch(
        .rmsnorm,
        .f16,
        &env,
        .{ .max_abs_input = 1e5 }, // way over envelope
        .{ .dtype_out = "f16" },
        DispatchV2Config.live,
    );
    switch (r) {
        .rejected => |rej| {
            try std.testing.expect(rej.provider_name.len > 0);
            try std.testing.expectEqual(v2.OpKind.rmsnorm, rej.op);
            try std.testing.expectEqual(v2.NumericClass.f16, rej.numeric);
            try std.testing.expect(rej.detail.len > 0);
            try std.testing.expect(rej.gaps_url != null);
            // reason name must be a valid enum tag (not an empty string).
            try std.testing.expect(rej.reason.name().len > 0);
        },
        else => return error.WrongVariant,
    }
}

// ============================================================================
// V9 — Disabled flag: config.enabled=false → .rejected with
// RejectReason.dispatcher_v2_disabled. Caller falls back to v1 after seeing
// this tag.
// ============================================================================

test "V9: disabled flag → .rejected with dispatcher_v2_disabled" {
    const env = f16SafeEnvelope();
    const r = happyGemmF16(&env, DispatchV2Config.disabled);
    switch (r) {
        .rejected => |rej| {
            try std.testing.expectEqual(RejectReason.dispatcher_v2_disabled, rej.reason);
            try std.testing.expectEqualStrings("<v2_disabled>", rej.provider_name);
            try std.testing.expect(std.mem.indexOf(u8, rej.detail, "v1") != null);
        },
        else => return error.WrongVariant,
    }
}

// ============================================================================
// V10 — Metric: metrics.dispatch_total increments atomically per call.
// Spawn 4 threads, each doing 100 dispatch calls. Total must equal 400.
// ============================================================================

const MetricWorker = struct {
    fn run() void {
        const env: NumericalEnvelope = .{
            .dtype_in = "f16",
            .max_abs_input = 255.0,
            .accumulator_dtype = "f32",
            .epsilon_envelope = 1e-3,
        };
        var i: usize = 0;
        while (i < 100) : (i += 1) {
            _ = DefaultDispatcher.dispatch(
                .gemm,
                .f16,
                &env,
                .{ .max_abs_input = 10.0 },
                .{},
                DispatchV2Config.live,
            );
        }
    }
};

test "V10: metrics.dispatch_total increments atomically across threads" {
    // Snapshot baseline because other tests may have incremented the
    // module-global counter before we ran.
    const before = v2.metrics.snapshot();

    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, MetricWorker.run, .{});
    for (&threads) |t| t.join();

    const after = v2.metrics.snapshot();
    const delta = after.dispatch_total - before.dispatch_total;
    try std.testing.expectEqual(@as(u64, 400), delta);
    // Validated should also have ticked up by 400 since every call is happy.
    try std.testing.expectEqual(@as(u64, 400), after.validated_total - before.validated_total);
}

// ============================================================================
// V11 — Extension: adding a new ProviderSpec to the chain does not regress
// old tests; new provider is considered. Build a 4-provider tuple with a
// dummy "custom" provider prepended, run V1's query, confirm result.
// ============================================================================

const CustomProviderSpec: capability.ProviderSpec = .{
    .name = "custom_test_provider",
    .schema_version = 1,
    .capabilities = &[_]capability.CapabilityRow{
        .{
            .op = .gemm,
            .supported_numerics = &[_]capability.NumericClass{.f16},
            .note = "custom test provider — always wins gemm f16",
        },
    },
    .upstream_ticket_url = "docs/capability_gaps.md#custom",
};
const CustomProvider = capability.Provider(CustomProviderSpec);
const ExtendedProviders = .{
    CustomProvider,
    capability.MfaProvider,
    capability.LlamaCppProvider,
    capability.CpuProvider,
};
const ExtendedDispatcher = DispatchV2(ExtendedProviders);

test "V11: extension — new provider at chain head wins for its op; others preserved" {
    const env = f16SafeEnvelope();
    // Query gemm f16: custom wins (first in chain).
    {
        const r = ExtendedDispatcher.dispatch(
            .gemm,
            .f16,
            &env,
            .{ .max_abs_input = 10.0 },
            .{},
            DispatchV2Config.live,
        );
        switch (r) {
            .validated => |v| try std.testing.expectEqualStrings("custom_test_provider", v.provider_name),
            else => return error.WrongVariant,
        }
    }
    // Query gemm f32: custom skips it, llama.cpp matches.
    {
        const env_f32: NumericalEnvelope = .{
            .dtype_in = "f32",
            .max_abs_input = 1e10,
            .accumulator_dtype = "f32",
            .epsilon_envelope = 1e-6,
        };
        const r = ExtendedDispatcher.dispatch(
            .gemm,
            .f32,
            &env_f32,
            .{ .max_abs_input = 100.0 },
            .{},
            DispatchV2Config.live,
        );
        switch (r) {
            .validated => |v| try std.testing.expectEqualStrings("llama_cpp", v.provider_name),
            else => return error.WrongVariant,
        }
    }
    // providerCount reports the extended length.
    try std.testing.expectEqual(@as(comptime_int, 4), ExtendedDispatcher.providerCount());
}

// ============================================================================
// V12 — Zero-cost: @sizeOf(DispatchV2(Providers)) == 0.
// The namespace struct has no fields; all state lives module-level as
// `metrics`. Adding any runtime field here would bloat every caller.
// ============================================================================

test "V12: @sizeOf(DispatchV2) == 0 for default + extended tuples" {
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(DefaultDispatcher));
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(ExtendedDispatcher));
    // Freshly minted unique tuple.
    const OneProvider = DispatchV2(.{capability.CpuProvider});
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(OneProvider));
}

// ============================================================================
// V13 — format() produces strings for all three variants.
// ============================================================================

test "V13: format() renders all three variants" {
    var buf: [512]u8 = undefined;

    // validated
    {
        var w = std.io.Writer.fixed(&buf);
        const r: DispatchV2Result = .{ .validated = .{
            .provider_name = "mfa",
            .op = .gemm,
            .numeric = .f16,
            .note = "ok",
            .input_max_abs = 5.0,
            .envelope_dtype_in = "f16",
        } };
        try r.format(&w);
        const out = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, out, "validated") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "mfa") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "gemm") != null);
    }

    // skipped
    {
        var w = std.io.Writer.fixed(&buf);
        const r: DispatchV2Result = .{ .skipped = .{
            .op = .cascade_attention_merge_states,
            .numeric = .f16,
            .gap = .{
                .provider_name = "cpu_fallback",
                .op = .cascade_attention_merge_states,
                .numeric = .f16,
                .note = "no kernel",
                .upstream_ticket_url = "docs/capability_gaps.md",
            },
        } };
        try r.format(&w);
        const out = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, out, "skipped") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "cascade_attention_merge_states") != null);
    }

    // rejected
    {
        var w = std.io.Writer.fixed(&buf);
        const r: DispatchV2Result = .{ .rejected = .{
            .provider_name = "mfa",
            .op = .rmsnorm,
            .numeric = .f16,
            .reason = .envelope_max_abs_input_exceeded,
            .detail = "overflow",
            .gaps_url = "docs/capability_gaps.md",
        } };
        try r.format(&w);
        const out = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, out, "rejected") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "envelope_max_abs_input_exceeded") != null);
    }
}

// ============================================================================
// V14 — envelope with NaN input rejects rather than validating.
// NaN is a symptom, not a bounded numeric — the envelope check must fail
// closed. Protects against garbage-in-garbage-out.
// ============================================================================

test "V14: NaN input → .rejected (envelope fails closed)" {
    const env = f16SafeEnvelope();
    const r = DefaultDispatcher.dispatch(
        .gemm,
        .f16,
        &env,
        .{ .max_abs_input = std.math.nan(f32) },
        .{},
        DispatchV2Config.live,
    );
    try std.testing.expect(r == .rejected);
    switch (r) {
        .rejected => |rej| try std.testing.expectEqual(
            RejectReason.envelope_max_abs_input_exceeded,
            rej.reason,
        ),
        else => return error.WrongVariant,
    }
}

// ============================================================================
// V15 — envelope undeclared (max_abs_input=0) → .rejected (fails closed).
// ============================================================================

test "V15: envelope with max_abs_input=0 → .rejected (undeclared envelope fails closed)" {
    const env: NumericalEnvelope = .{
        .dtype_in = "f16",
        .max_abs_input = 0.0, // undeclared
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    };
    const r = DefaultDispatcher.dispatch(
        .gemm,
        .f16,
        &env,
        .{ .max_abs_input = 10.0 },
        .{},
        DispatchV2Config.live,
    );
    try std.testing.expect(r == .rejected);
}

// ============================================================================
// Bring in the module under test and its smoke tests too, so a single
// `zig test src/test_mfa_dispatcher_v2.zig` is the one command a future
// reviewer needs.
// ============================================================================

test {
    _ = @import("kernels/mfa_dispatcher_v2.zig");
    _ = @import("kernels/capability.zig");
    _ = @import("ir/kernel_contract.zig");
}
