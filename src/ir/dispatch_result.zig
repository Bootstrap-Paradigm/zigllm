// dispatch_result.zig — Coproduct-complete DispatchResult for the algebra
// selector.
//
// Why this exists (the "silent 0 = success" bug story):
//
//   Phase 3's MFA decode-validator originally returned a single f32
//   `rel_l2`. When the MFA kernel crashed mid-dispatch on an f16 overflow
//   path, it wrote zeros into the output buffer and the validator
//   cheerfully computed rel_L2 = 1.0 — "succeeded" with garbage. A
//   post-hoc `skip_count` field was bolted on to paper over this. That's
//   exactly the class of bug a coproduct (tagged union) forbids by
//   construction: you cannot read a `.validated.rel_l2` from a value
//   whose tag is `.skipped`.
//
// Design lens — docs 127/134/140/148:
//
//   * `union(enum)` = categorical coproduct = Sum type. Every consumer
//     MUST exhaust the variants (or explicitly opt out with an `else`).
//   * No "sentinel rel_l2 = 1.0 means we skipped" nonsense. If the
//     kernel wasn't validated, the value simply does not have an rel_l2
//     field.
//   * Orthogonal to `ir/dispatch.zig`'s canonical DispatchPlan —
//     DispatchResult is the *observation* after a (possibly simulated)
//     dispatch attempt, while DispatchPlan is the instruction the
//     scheduler emits. Same kernel_id vocabulary, different semantic
//     layer.
//
// Style precedent: `modes/serve.zig` SetupOutcome (plain enum there,
// but same exhaustive-return contract) and
// `ir/dispatch/dispatch_decision.zig` (struct with `format`).

const std = @import("std");

/// Why the selector chose not to run the validator against this kernel.
/// Keep this list curated: adding a variant here is intentionally a
/// breaking change for every `switch (reason)` site, because each reason
/// typically warrants a distinct human-readable message in logs.
pub const SkipReason = enum {
    /// NumericalEnvelope rejected the candidate (see docs 140:353).
    /// Future: smell #1 integration — the validator consults the
    /// kernel's envelope_signature before dispatch.
    envelope_exceeded,
    /// Kernel registry has no entry for this dtype (e.g. q4_0 on an
    /// fp16-only kernel).
    unsupported_dtype,
    /// `preconditions.shape_constraints` from the KernelContract were
    /// violated (e.g. K % 8 != 0 on a tile=8 kernel).
    shape_mismatch,
    /// Kernel is metal-only on a CUDA host, or CUDA-only on a Mac, etc.
    /// Platform gate decided before codegen.
    platform_absent,
    /// Zero-copy import pool refused the buffer (not page-aligned, or
    /// the host backing store crosses a page boundary the kernel
    /// assumes).
    alignment_failure,
    /// Caller set always_skip (useful for A/B validation runs where
    /// one side is deliberately left unexecuted).
    explicit_opt_out,

    /// Short lowercase tag, stable for logs/evidence archives.
    pub fn name(self: SkipReason) []const u8 {
        return @tagName(self);
    }
};

/// Result of attempting to dispatch + validate one kernel against one
/// concrete (shape × dtype) call site.
///
/// CONTRACT: callers must handle all three variants. Because this is a
/// `union(enum)`, a `switch (result) {...}` without an `else` prong is
/// a compile error if any variant is missing — that's the whole point.
///
/// Memory: `skipped.detail` is a *borrowed* slice. The validator that
/// produces the result owns the backing storage (an arena, a static
/// string, or the EvidencePacket the caller embeds it into). This type
/// does no allocation and carries no deinit.
pub const DispatchResult = union(enum) {
    /// The kernel ran AND a reference implementation agreed within
    /// the expected envelope. `rel_l2` is the measured relative-L2
    /// distance between kernel output and reference, NOT a sentinel.
    validated: struct {
        /// Hash-based KernelId (u32) — avoid importing kernel_registry
        /// here so this file stays self-contained.
        kernel_id: u32,
        /// Measured relative-L2 distance. In [0, inf); lower = better.
        rel_l2: f32,
        /// How many output samples entered the rel_L2 reduction.
        /// Zero means "validator decided the tensor was empty" — which
        /// the selector should treat as `.unknown`, not `.validated`.
        n_samples: u64,
        /// Max absolute input value that flowed into the kernel. Used
        /// downstream to match an execution against a NumericalEnvelope
        /// (e.g. "MFA flash_attn envelope requires max_abs_input < 256").
        max_abs_input: f32,
    },
    /// The validator decided not to run the kernel at all. `reason`
    /// carries the machine tag; `detail` is free-form human-readable.
    skipped: struct {
        kernel_id: u32,
        reason: SkipReason,
        /// Borrowed slice — caller owns the backing storage.
        /// Empty string is legal ("no extra detail").
        detail: []const u8,
    },
    /// The selector hasn't seen this (kernel, shape) combo yet. NOT an
    /// error — just absence of evidence. The scheduler treats this as
    /// "fall back to CostStore prior, queue a future validator run".
    unknown: struct {
        kernel_id: u32,
    },

    /// The kernel this result pertains to. Every variant carries a
    /// kernel_id; extracting it without a switch is the 80% case.
    pub fn kernelId(self: DispatchResult) u32 {
        return switch (self) {
            .validated => |v| v.kernel_id,
            .skipped => |s| s.kernel_id,
            .unknown => |u| u.kernel_id,
        };
    }

    /// True iff the variant is `.validated`. Use at call sites that
    /// want "did we actually measure this one?" without destructuring.
    /// Note: `.skipped` and `.unknown` are BOTH false — the caller has
    /// to choose a policy.
    pub fn isValidated(self: DispatchResult) bool {
        return self == .validated;
    }

    pub fn format(self: DispatchResult, writer: *std.io.Writer) !void {
        switch (self) {
            .validated => |v| try writer.print(
                "DispatchResult.validated{{ kernel_id={d}, rel_l2={d:.4}, n_samples={d}, max_abs_input={d:.4} }}",
                .{ v.kernel_id, v.rel_l2, v.n_samples, v.max_abs_input },
            ),
            .skipped => |s| try writer.print(
                "DispatchResult.skipped{{ kernel_id={d}, reason={s}, detail=\"{s}\" }}",
                .{ s.kernel_id, s.reason.name(), s.detail },
            ),
            .unknown => |u| try writer.print(
                "DispatchResult.unknown{{ kernel_id={d} }}",
                .{u.kernel_id},
            ),
        }
    }
};

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

test "validated variant: constructs and exposes fields" {
    const r: DispatchResult = .{ .validated = .{
        .kernel_id = 0xDEADBEEF,
        .rel_l2 = 0.0025,
        .n_samples = 4096,
        .max_abs_input = 12.5,
    } };

    try std.testing.expect(r.isValidated());
    try std.testing.expectEqual(@as(u32, 0xDEADBEEF), r.kernelId());

    switch (r) {
        .validated => |v| {
            try std.testing.expectEqual(@as(f32, 0.0025), v.rel_l2);
            try std.testing.expectEqual(@as(u64, 4096), v.n_samples);
            try std.testing.expectEqual(@as(f32, 12.5), v.max_abs_input);
        },
        .skipped, .unknown => return error.WrongVariant,
    }
}

test "skipped variant: reason + detail are preserved" {
    const r: DispatchResult = .{ .skipped = .{
        .kernel_id = 42,
        .reason = .envelope_exceeded,
        .detail = "max_abs_input=30864 > envelope=255",
    } };

    try std.testing.expect(!r.isValidated());
    try std.testing.expectEqual(@as(u32, 42), r.kernelId());

    switch (r) {
        .skipped => |s| {
            try std.testing.expectEqual(SkipReason.envelope_exceeded, s.reason);
            try std.testing.expectEqualStrings(
                "max_abs_input=30864 > envelope=255",
                s.detail,
            );
            try std.testing.expectEqualStrings("envelope_exceeded", s.reason.name());
        },
        .validated, .unknown => return error.WrongVariant,
    }
}

test "unknown variant: kernel_id only, no data leak" {
    const r: DispatchResult = .{ .unknown = .{ .kernel_id = 7 } };

    try std.testing.expect(!r.isValidated());
    try std.testing.expectEqual(@as(u32, 7), r.kernelId());

    switch (r) {
        .unknown => |u| try std.testing.expectEqual(@as(u32, 7), u.kernel_id),
        .validated, .skipped => return error.WrongVariant,
    }
}

test "format produces human-readable string for every variant" {
    var buf: [256]u8 = undefined;

    // validated
    {
        var w = std.io.Writer.fixed(&buf);
        const r: DispatchResult = .{ .validated = .{
            .kernel_id = 17,
            .rel_l2 = 0.01,
            .n_samples = 128,
            .max_abs_input = 3.5,
        } };
        try r.format(&w);
        const out = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, out, "validated") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "kernel_id=17") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "rel_l2=") != null);
    }

    // skipped
    {
        var w = std.io.Writer.fixed(&buf);
        const r: DispatchResult = .{ .skipped = .{
            .kernel_id = 99,
            .reason = .unsupported_dtype,
            .detail = "q4_0 not in kernel dtype set",
        } };
        try r.format(&w);
        const out = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, out, "skipped") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "unsupported_dtype") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "q4_0") != null);
    }

    // unknown
    {
        var w = std.io.Writer.fixed(&buf);
        const r: DispatchResult = .{ .unknown = .{ .kernel_id = 3 } };
        try r.format(&w);
        const out = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, out, "unknown") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "kernel_id=3") != null);
    }
}

/// Demonstrator: a consumer that MUST handle all three variants. If a
/// new variant is added to DispatchResult without updating this
/// function, Zig's exhaustiveness check turns that into a compile
/// error. That IS the coproduct-completeness contract — the whole point
/// of this file.
fn classifyForScheduler(r: DispatchResult) enum { ok, retry, defer_ } {
    return switch (r) {
        .validated => |v| if (v.rel_l2 < 0.05) .ok else .retry,
        .skipped => |s| switch (s.reason) {
            .envelope_exceeded, .shape_mismatch, .unsupported_dtype => .retry,
            .platform_absent, .alignment_failure, .explicit_opt_out => .defer_,
        },
        .unknown => .defer_,
    };
}

test "exhaustive consumer: classifyForScheduler covers every variant" {
    // validated, low rel_L2 -> .ok
    try std.testing.expectEqual(
        @TypeOf(classifyForScheduler(undefined)).ok,
        classifyForScheduler(.{ .validated = .{
            .kernel_id = 1,
            .rel_l2 = 0.001,
            .n_samples = 64,
            .max_abs_input = 1.0,
        } }),
    );

    // validated, high rel_L2 -> .retry
    try std.testing.expectEqual(
        @TypeOf(classifyForScheduler(undefined)).retry,
        classifyForScheduler(.{ .validated = .{
            .kernel_id = 1,
            .rel_l2 = 0.5,
            .n_samples = 64,
            .max_abs_input = 1.0,
        } }),
    );

    // skipped(envelope_exceeded) -> .retry (maybe re-pack to fit envelope)
    try std.testing.expectEqual(
        @TypeOf(classifyForScheduler(undefined)).retry,
        classifyForScheduler(.{ .skipped = .{
            .kernel_id = 2,
            .reason = .envelope_exceeded,
            .detail = "",
        } }),
    );

    // skipped(platform_absent) -> .defer_ (nothing to retry with)
    try std.testing.expectEqual(
        @TypeOf(classifyForScheduler(undefined)).defer_,
        classifyForScheduler(.{ .skipped = .{
            .kernel_id = 2,
            .reason = .platform_absent,
            .detail = "",
        } }),
    );

    // unknown -> .defer_ (wait for validator pass)
    try std.testing.expectEqual(
        @TypeOf(classifyForScheduler(undefined)).defer_,
        classifyForScheduler(.{ .unknown = .{ .kernel_id = 3 } }),
    );
}
