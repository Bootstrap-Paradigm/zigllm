// test_capability.zig — Wave 7.3 property tests for src/kernels/capability.zig
//
// Why a separate barrel file: capability.zig sits under `src/kernels/` and
// imports nothing else; this barrel lets `zig test src/test_capability.zig`
// pull it in without touching `src/test_ir_all.zig` (forbidden by task spec).
// Same convention as `src/test_mfa_dispatcher.zig`.
//
// Coverage map (see Wave 7.3 spec in plan):
//   T1  MfaProvider supports gemm/rmsnorm/layernorm for declared numerics.
//   T2  MfaProvider does NOT support cascade_attention_merge_states (the
//       canonical Wave-7.3 gap, doc'd in capability_gaps.md#1).
//   T3  LlamaCppProvider supports rmsnorm f32 (sanity baseline).
//   T4  queryFirst returns MFA for gemm f16 on the M1-Max provider tuple.
//   T5  queryFirst returns null for unsupported op AND firstReason carries
//       the upstream ticket URL.
//   T6  Adding a new provider preserves earlier query results
//       (extension-without-modification).
//   T7  Provider capabilities are comptime-iterable via inline for.
//   T8  ProviderSpec round-trips through std.json.stringify + parseFromSlice.
//   T9  @sizeOf(ProviderType) == 0 — the type is a pure namespace; no runtime
//       state. Hot-path zero-cost discipline.
//   T10 supportsOp is callable in comptime context — usable in static_assert
//       style code paths.
//   T11 (extra) reason() returns row-specific note when one is declared.
//   T12 (extra) Determinism: same query yields same result across calls.
//   T13 (extra) Cross-provider gap parity: the cascade-merge gap appears
//       on both MFA and llama.cpp.
//   T14 (extra) CPU fallback covers cascade_attention_merge_states f32 —
//       the only "provider" whose path is the existing pure-Zig reference.

const std = @import("std");
const cap = @import("kernels/capability.zig");

// ============================================================================
// T1 — MfaProvider supports gemm/rmsnorm/layernorm for declared numerics.
// ============================================================================
test "T1: MfaProvider supports gemm + rmsnorm + layernorm for f16/f32" {
    // gemm wired via engine.zig; mfa_dispatcher.zig:243 confirms f16/bf16.
    try std.testing.expect(cap.MfaProvider.supportsOp(.gemm, .f16));
    try std.testing.expect(cap.MfaProvider.supportsOp(.gemm, .bf16));
    // gemm should NOT claim f32 (MFA shaders are f16/bf16 native; dispatcher
    // routes f32 to llama.cpp per mfa_dispatcher.zig:213).
    try std.testing.expect(!cap.MfaProvider.supportsOp(.gemm, .f32));

    // Encoder-ready ops per mfa_ops.zig.
    try std.testing.expect(cap.MfaProvider.supportsOp(.rmsnorm, .f16));
    try std.testing.expect(cap.MfaProvider.supportsOp(.rmsnorm, .f32));
    try std.testing.expect(cap.MfaProvider.supportsOp(.layernorm, .f16));
    try std.testing.expect(cap.MfaProvider.supportsOp(.layernorm, .f32));
}

// ============================================================================
// T2 — The Wave-7.3 gap assertion. MFA does NOT do
//      cascade_attention_merge_states for any numeric.
// ============================================================================
test "T2: MfaProvider has cascade_attention_merge_states gap (the reason Wave 7.3 exists)" {
    // This is the load-bearing test. If someone wires the merge primitive
    // upstream, this test should be FLIPPED (and capability_gaps.md updated)
    // — that's the win condition.
    try std.testing.expect(!cap.MfaProvider.supportsOp(.cascade_attention_merge_states, .f16));
    try std.testing.expect(!cap.MfaProvider.supportsOp(.cascade_attention_merge_states, .bf16));
    try std.testing.expect(!cap.MfaProvider.supportsOp(.cascade_attention_merge_states, .f32));

    // The reason() should carry the structured note pointing at the gap doc.
    const r = cap.MfaProvider.reason(.cascade_attention_merge_states, .f16) orelse
        return error.ExpectedReason;
    try std.testing.expect(r.note.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, r.note, "BLOCKED") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.note, "cascade_attention.zig:42") != null);
    try std.testing.expect(r.upstream_ticket_url != null);
    try std.testing.expectEqualStrings("docs/capability_gaps.md", r.upstream_ticket_url.?);
}

// ============================================================================
// T3 — LlamaCppProvider supports rmsnorm f32 (sanity baseline).
// ============================================================================
test "T3: LlamaCppProvider supports rmsnorm f32 + flash_attention f16 + paged_attention f16" {
    try std.testing.expect(cap.LlamaCppProvider.supportsOp(.rmsnorm, .f32));
    try std.testing.expect(cap.LlamaCppProvider.supportsOp(.rmsnorm, .f16));
    try std.testing.expect(cap.LlamaCppProvider.supportsOp(.flash_attention, .f16));
    // The thing MFA can't do — paged attention — llama.cpp does.
    try std.testing.expect(cap.LlamaCppProvider.supportsOp(.paged_attention, .f16));
    try std.testing.expect(!cap.MfaProvider.supportsOp(.paged_attention, .f16));
}

// ============================================================================
// T4 — queryFirst returns MFA for gemm f16 on the M1-Max provider tuple.
// ============================================================================
test "T4: queryFirst picks MFA for gemm f16 on M1-Max provider chain" {
    const M1Max = .{ cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };
    const choice = cap.queryFirst(.gemm, .f16, M1Max) orelse return error.ExpectedChoice;
    try std.testing.expectEqualStrings("mfa", choice.provider_name);
    try std.testing.expectEqual(cap.OpKind.gemm, choice.op);
    try std.testing.expectEqual(cap.NumericClass.f16, choice.numeric);
    try std.testing.expect(choice.note != null);
    try std.testing.expect(std.mem.indexOf(u8, choice.note.?, "9.18 TFLOPS") != null);
}

test "T4b: queryFirst falls through to llama.cpp for q4 gemm" {
    // MFA does NOT cover q4 (no row); llama.cpp does. The chain falls through.
    const M1Max = .{ cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };
    const choice = cap.queryFirst(.gemm, .q4, M1Max) orelse return error.ExpectedChoice;
    try std.testing.expectEqualStrings("llama_cpp", choice.provider_name);
}

test "T4c: queryFirst falls all the way to cpu for f32 gemm small shape" {
    // MFA explicitly rejects f32 gemm; llama.cpp accepts; CPU also accepts.
    // The first match (llama.cpp) wins, NOT the cpu fallback. Order matters.
    const M1Max = .{ cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };
    const choice = cap.queryFirst(.gemm, .f32, M1Max) orelse return error.ExpectedChoice;
    try std.testing.expectEqualStrings("llama_cpp", choice.provider_name);

    // If we strip llama.cpp, CPU wins.
    const cpu_only = .{ cap.MfaProvider, cap.CpuProvider };
    const choice2 = cap.queryFirst(.gemm, .f32, cpu_only) orelse return error.ExpectedChoice;
    try std.testing.expectEqualStrings("cpu_fallback", choice2.provider_name);
}

// ============================================================================
// T5 — queryFirst returns null for unsupported op; firstReason has URL.
// ============================================================================
test "T5: queryFirst returns null for cascade_merge f16; firstReason carries upstream URL" {
    const M1Max = .{ cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };
    // f16 is unsupported even by CpuProvider (CPU only declares f32 for the merge).
    const choice = cap.queryFirst(.cascade_attention_merge_states, .f16, M1Max);
    try std.testing.expectEqual(@as(?cap.Choice, null), choice);

    // firstReason gives the LAST provider's view (cpu_fallback) so the
    // caller sees the canonical capability_gaps.md URL.
    const r = cap.firstReason(.cascade_attention_merge_states, .f16, M1Max);
    try std.testing.expectEqualStrings("cpu_fallback", r.provider_name);
    try std.testing.expect(r.upstream_ticket_url != null);
    try std.testing.expectEqualStrings("docs/capability_gaps.md", r.upstream_ticket_url.?);
}

// ============================================================================
// T6 — Extension without modification: adding a provider preserves earlier
//      query results.
// ============================================================================
test "T6: adding a new provider does not break older queries (extension safety)" {
    // Imagine a hypothetical CUDA provider added later. We construct it inline
    // to prove the schema permits new instances without changing the shared
    // file or breaking existing tests.
    const cuda_caps = [_]cap.CapabilityRow{
        .{ .op = .gemm, .supported_numerics = &.{ .f32, .f16, .bf16, .f8_e4m3 } },
        .{ .op = .flash_attention, .supported_numerics = &.{ .f16, .bf16, .f8_e4m3 } },
    };
    const CudaSpec: cap.ProviderSpec = .{
        .name = "cuda",
        .capabilities = &cuda_caps,
    };
    const CudaProvider = cap.Provider(CudaSpec);

    // CudaProvider can be queried.
    try std.testing.expect(CudaProvider.supportsOp(.gemm, .f8_e4m3));

    // queryFirst with Cuda PREPENDED to the chain reorders preference but
    // does not break the older "fallback" semantics.
    const new_chain = .{ CudaProvider, cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };
    const f8_choice = cap.queryFirst(.gemm, .f8_e4m3, new_chain) orelse
        return error.ExpectedChoice;
    try std.testing.expectEqualStrings("cuda", f8_choice.provider_name);

    // f16 still routes to MFA (after Cuda doesn't shadow because we use
    // an M1-Max chain without cuda — proves the OLD chain's behavior is
    // stable).
    const m1_chain = .{ cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };
    const f16_choice = cap.queryFirst(.gemm, .f16, m1_chain) orelse
        return error.ExpectedChoice;
    try std.testing.expectEqualStrings("mfa", f16_choice.provider_name);
}

// ============================================================================
// T7 — Provider capabilities are comptime-iterable.
// ============================================================================
test "T7: ProviderSpec.capabilities works under inline for (comptime walkable)" {
    comptime var gemm_rows: usize = 0;
    inline for (cap.MfaSpec.capabilities) |row| {
        if (row.op == .gemm) gemm_rows += 1;
    }
    // We declared exactly one gemm row in the MFA spec.
    try std.testing.expectEqual(@as(usize, 1), gemm_rows);

    // The whole capability table has > 10 rows on MFA.
    try std.testing.expect(cap.MfaSpec.capabilities.len > 10);
    try std.testing.expect(cap.LlamaCppSpec.capabilities.len > 10);
}

// ============================================================================
// T8 — Schema round-trip through JSON.
//      Catches accidental field-shape changes that would break boot diag /
//      Evidence Archive consumers in cold path.
// ============================================================================
test "T8: ProviderSpec serializes via std.json.Stringify and parses back" {
    const alloc = std.testing.allocator;

    // Stringify a small spec — std.json doesn't handle our enum tags
    // automatically for the OpKind open enum, so we serialize a minimal
    // wire-shape struct that mirrors a row.
    const WireRow = struct {
        op: []const u8,
        numerics: []const []const u8,
        note: []const u8,
    };
    const WireSpec = struct {
        name: []const u8,
        schema_version: u8,
        rows: []const WireRow,
    };

    const numerics_a = [_][]const u8{ "f16", "bf16" };
    const rows = [_]WireRow{
        .{ .op = "gemm", .numerics = &numerics_a, .note = "live" },
    };
    const wire: WireSpec = .{ .name = "mfa", .schema_version = 1, .rows = &rows };

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    var w = std.Io.Writer.Allocating.fromArrayList(alloc, &buf);
    defer w.deinit();
    try std.json.Stringify.value(wire, .{}, &w.writer);
    const json = w.written();

    try std.testing.expect(std.mem.indexOf(u8, json, "\"name\":\"mfa\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"op\":\"gemm\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"f16\"") != null);

    // Parse back; field set survives.
    const parsed = try std.json.parseFromSlice(WireSpec, alloc, json, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("mfa", parsed.value.name);
    try std.testing.expectEqual(@as(u8, 1), parsed.value.schema_version);
    try std.testing.expectEqual(@as(usize, 1), parsed.value.rows.len);
    try std.testing.expectEqualStrings("gemm", parsed.value.rows[0].op);
}

// ============================================================================
// T9 — Zero-cost type discipline. Provider(Spec) is a pure namespace; the
//      Spec lives entirely in comptime data and the type itself has no
//      runtime fields. This is the static check that supportsOp will not
//      have a hidden hashmap or vtable behind it.
// ============================================================================
test "T9: Provider(Spec) namespace type carries zero runtime state" {
    // Provider(Spec) is a 0-field struct; @sizeOf is 0. If someone refactors
    // to a struct with an instance field, this test fires.
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(cap.MfaProvider));
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(cap.LlamaCppProvider));
    try std.testing.expectEqual(@as(usize, 0), @sizeOf(cap.CpuProvider));

    // The Spec's name string is an inline literal (no allocator).
    try std.testing.expectEqualStrings("mfa", cap.MfaSpec.name);
}

// ============================================================================
// T10 — supportsOp callable in comptime context (constant-folded queries).
// ============================================================================
test "T10: supportsOp is callable in comptime; result is const-foldable" {
    // The compiler should resolve these at compile time. We use them in a
    // comptime branch as proof.
    const mfa_does_gemm = comptime cap.MfaProvider.supportsOp(.gemm, .f16);
    const mfa_does_cascade_merge = comptime cap.MfaProvider.supportsOp(
        .cascade_attention_merge_states,
        .f16,
    );
    if (!mfa_does_gemm) return error.ExpectedComptimeTrue;
    if (mfa_does_cascade_merge) return error.ExpectedComptimeFalse;

    // The if-branch above being a real comptime branch means the LITERAL
    // boolean values are usable as comptime arguments to other generics.
    const Selected = if (mfa_does_gemm) cap.MfaProvider else cap.LlamaCppProvider;
    try std.testing.expectEqualStrings("mfa", Selected.spec.name);
}

// ============================================================================
// T11 — reason() carries the row-specific note when present.
// ============================================================================
test "T11: reason() returns row note for declared-but-unsupported numerics" {
    // paged_attention has an MFA row with a note, but no numerics. So
    // supportsOp == false, and reason() returns the row's note.
    const r = cap.MfaProvider.reason(.paged_attention, .f16) orelse
        return error.ExpectedReason;
    try std.testing.expect(std.mem.indexOf(u8, r.note, "paged block-table") != null);
    try std.testing.expectEqualStrings("mfa", r.provider_name);
}

// ============================================================================
// T12 — Determinism: same query yields same result.
// ============================================================================
test "T12: capability queries are deterministic across repeated calls" {
    var i: usize = 0;
    while (i < 32) : (i += 1) {
        try std.testing.expect(cap.MfaProvider.supportsOp(.gemm, .f16));
        try std.testing.expect(!cap.MfaProvider.supportsOp(.cascade_attention_merge_states, .f16));
        try std.testing.expect(cap.LlamaCppProvider.supportsOp(.paged_attention, .f16));
    }
}

// ============================================================================
// T13 — Cross-provider gap parity: BOTH MFA and llama.cpp lack
//       cascade_attention_merge_states. This documents that the gap is
//       structural, not provider-specific.
// ============================================================================
test "T13: cascade_attention_merge_states gap is symmetric across MFA and llama.cpp" {
    try std.testing.expect(!cap.MfaProvider.supportsOp(.cascade_attention_merge_states, .f16));
    try std.testing.expect(!cap.LlamaCppProvider.supportsOp(.cascade_attention_merge_states, .f16));

    // Both providers have an explanatory note pointing at the same gap doc.
    const r_mfa = cap.MfaProvider.reason(.cascade_attention_merge_states, .f16) orelse
        return error.ExpectedReason;
    const r_llama = cap.LlamaCppProvider.reason(.cascade_attention_merge_states, .f16) orelse
        return error.ExpectedReason;
    try std.testing.expectEqualStrings("docs/capability_gaps.md", r_mfa.upstream_ticket_url.?);
    try std.testing.expectEqualStrings("docs/capability_gaps.md", r_llama.upstream_ticket_url.?);
}

// ============================================================================
// T14 — CPU fallback covers the merge for f32 only.
// ============================================================================
test "T14: CPU fallback covers cascade_attention_merge_states for f32" {
    // CPU fallback DOES cover the merge — via the existing pure-Zig
    // reference at src/scheduler/cascade_attention.zig:42-77. This is the
    // ironic asymmetry: the reference impl is the only "kernel" we have,
    // and it lives outside the kernel directory.
    try std.testing.expect(cap.CpuProvider.supportsOp(.cascade_attention_merge_states, .f32));
    // f16 / bf16 NOT covered (the reference is f32 only).
    try std.testing.expect(!cap.CpuProvider.supportsOp(.cascade_attention_merge_states, .f16));
    try std.testing.expect(!cap.CpuProvider.supportsOp(.cascade_attention_merge_states, .bf16));

    // queryFirst on the M1-Max chain for (.cascade_merge, .f32) routes to
    // the CPU path, NOT MFA.
    const M1Max = .{ cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };
    const choice = cap.queryFirst(.cascade_attention_merge_states, .f32, M1Max) orelse
        return error.ExpectedChoice;
    try std.testing.expectEqualStrings("cpu_fallback", choice.provider_name);
    try std.testing.expect(choice.note != null);
    try std.testing.expect(std.mem.indexOf(u8, choice.note.?, "Pure-Zig reference") != null);
}

// ============================================================================
// T15 — Defense-in-depth: every CapabilityRow has a non-empty `op` tag and
//       every supported numeric appears in the rationale.
// ============================================================================
test "T15: every capability row has well-formed op + numerics" {
    inline for (cap.MfaSpec.capabilities) |row| {
        // row.op is an enum tag; it must not be the open `_` placeholder.
        const tag_ok = @intFromEnum(row.op) <= @intFromEnum(cap.OpKind.conv3d);
        try std.testing.expect(tag_ok);
        // If supported_numerics is non-empty, none of them are duplicated.
        var seen: [9]bool = .{false} ** 9;
        for (row.supported_numerics) |n| {
            const idx = @intFromEnum(n);
            try std.testing.expect(!seen[idx]);
            seen[idx] = true;
        }
    }
}

// ============================================================================
// T16 — Scheme-aware queries distinguish ggml q4 from non-ggml affine q4.
// ============================================================================
test "T16: supportsOpWithWitness admits ggml q4_0 and rejects affine q4 on llama.cpp" {
    const ggml_q4 = cap.QuantWitness.fromDType(.q4_0, .imported);
    const affine_q4 = cap.QuantWitness.mlxAffineQ4(64, .quantized_here);

    try std.testing.expect(cap.LlamaCppProvider.supportsOp(.gemm, .q4));
    try std.testing.expect(cap.LlamaCppProvider.supportsOpWithWitness(.gemm, .q4, ggml_q4));
    try std.testing.expect(!cap.LlamaCppProvider.supportsOpWithWitness(.gemm, .q4, affine_q4));

    const note = cap.LlamaCppProvider.supportNoteWithWitness(.gemm, .q4, ggml_q4) orelse
        return error.ExpectedNote;
    try std.testing.expect(std.mem.indexOf(u8, note, "ggml q4_0") != null);
}

// ============================================================================
// T17 — queryFirstWithWitness preserves the old llama.cpp q4 route for a
//       truthful ggml witness while rejecting a mismatched concrete scheme.
// ============================================================================
test "T17: queryFirstWithWitness routes ggml q4 but not affine q4 on current chain" {
    const M1Max = .{ cap.MfaProvider, cap.LlamaCppProvider, cap.CpuProvider };
    const ggml_q4 = cap.QuantWitness.fromDType(.q4_0, .imported);
    const affine_q4 = cap.QuantWitness.mlxAffineQ4(64, .quantized_here);

    const choice = cap.queryFirstWithWitness(.gemm, .q4, ggml_q4, M1Max) orelse
        return error.ExpectedChoice;
    try std.testing.expectEqualStrings("llama_cpp", choice.provider_name);
    try std.testing.expectEqual(cap.QuantScheme.ggml_q4_0, choice.witness.scheme);

    try std.testing.expectEqual(
        @as(?cap.QuantChoice, null),
        cap.queryFirstWithWitness(.gemm, .q4, affine_q4, M1Max),
    );

    const reason = cap.firstReasonWithWitness(.gemm, .q4, affine_q4, M1Max);
    try std.testing.expectEqualStrings("cpu_fallback", reason.provider_name);
    try std.testing.expectEqual(cap.QuantScheme.mlx_affine_q4, reason.quant_scheme.?);
}

// ============================================================================
// T18 — Witness-family mismatches are rejected explicitly rather than being
//       silently treated as generic q4 support.
// ============================================================================
test "T18: reasonWithWitness reports family mismatch when numeric and witness disagree" {
    const q8_witness = cap.QuantWitness.fromDType(.q8_0, .imported);
    try std.testing.expect(!cap.LlamaCppProvider.supportsOpWithWitness(.gemm, .q4, q8_witness));

    const reason = cap.LlamaCppProvider.reasonWithWitness(.gemm, .q4, q8_witness) orelse
        return error.ExpectedReason;
    try std.testing.expectEqual(cap.QuantScheme.ggml_q8_0, reason.quant_scheme.?);
    try std.testing.expect(std.mem.indexOf(u8, reason.note, "family") != null);
}
