// dispatch_decision.zig — shared types for provider-selection passes.
//
// Scope: these structs are the output shape of any provider-picking dispatcher
// (mfa_dispatcher.zig today; room for cuda_dispatcher / cpu_dispatcher tomorrow
// under the same type). They sit BELOW the canonical `ir/dispatch.zig`
// DispatchPlan — the `kernel_id` field (string) is what the scheduler needs to
// cite in a DispatchEntry.fallback_name or look up in the Registry.
//
// Algebra context (docs 127/134/140):
//   - Provider is orthogonal to signature. Two providers may share the same
//     algebraic signature (e.g. both MFA and ggml cover "C"); the dispatcher
//     picks based on (shape × dtype × CostStore-measured μs).
//   - NumericalEnvelope (140:353) matters: MFA flash_attention is
//     associative_safe=false so running it on strict-determinism flows
//     requires a check. The dispatcher surfaces this via `rationale`.
//   - Rationale is human-readable — no guessing from kernel_id.
//
// This file contains ONLY types + zero-cost constructors. No side effects,
// no allocator usage. Keeps the dispatcher code path free of allocation.

const std = @import("std");

/// Kernel provider. "mfa" = libmfa_zig.a (Draw Things/ccv). "llama_cpp" =
/// the ggml/llama.cpp Metal/CPU kernels already wired through engine.zig.
/// "cpu_fallback" = Accelerate.framework / naive Zig. "unsupported" = the
/// shape/dtype/op combination has no provider in this build (caller must
/// decompose, convert dtype, or error).
pub const Provider = enum {
    mfa,
    llama_cpp,
    cpu_fallback,
    unsupported,

    pub fn name(self: Provider) []const u8 {
        return @tagName(self);
    }
};

/// One dispatcher decision. `kernel_id` is a short string suitable for
/// DispatchEntry.fallback_name until the Registry lookup lands.
/// `rationale` is a static or arena-owned slice — callers either embed into
/// Evidence or write to a debug log; the dispatcher itself doesn't free it
/// (the provided arena owns it when dynamic).
pub const DispatchDecision = struct {
    provider: Provider,
    kernel_id: []const u8,
    /// Why this provider was chosen. Must be non-empty. Human-readable.
    rationale: []const u8,
    /// Confidence hint for downstream ranking (0.0 = pure fallback, 1.0 =
    /// measured beat the alternative). Default 0.5 = rule-based pick with
    /// no CostStore evidence yet.
    confidence: f32 = 0.5,

    pub fn format(self: DispatchDecision, writer: *std.io.Writer) !void {
        try writer.print(
            "DispatchDecision{{ provider={s}, kernel_id={s}, rationale=\"{s}\", conf={d:.2} }}",
            .{ self.provider.name(), self.kernel_id, self.rationale, self.confidence },
        );
    }
};

test "Provider.name returns tag string" {
    try std.testing.expectEqualStrings("mfa", Provider.mfa.name());
    try std.testing.expectEqualStrings("llama_cpp", Provider.llama_cpp.name());
    try std.testing.expectEqualStrings("cpu_fallback", Provider.cpu_fallback.name());
    try std.testing.expectEqualStrings("unsupported", Provider.unsupported.name());
}

test "DispatchDecision default confidence is 0.5" {
    const d: DispatchDecision = .{
        .provider = .mfa,
        .kernel_id = "mfa_gemm",
        .rationale = "unit-test",
    };
    try std.testing.expectEqual(@as(f32, 0.5), d.confidence);
    try std.testing.expectEqualStrings("mfa_gemm", d.kernel_id);
    try std.testing.expectEqualStrings("unit-test", d.rationale);
}
