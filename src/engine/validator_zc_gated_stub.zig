// validator_zc_gated_stub.zig — Stand-in for validator_zc_gated.zig when
// `-Dmfa=false`.
//
// `validator_zc_gated.zig` transitively imports `validator_zc.zig`, which
// declares 7 extern "c" `ccv_nnc_*` symbols that only link when
// `linkMfa(b, exe)` is in the build graph (guarded by `if (use_mfa)` in
// build.zig). Under `-Dmfa=false` those symbols are missing and the link
// fails. This stub has the same public surface that `src/modes/serve.zig`
// consumes, but `init` fails closed so serve falls back to ggml's native
// RMSNorm at runtime. Pattern mirrors `validator_zc_stub.zig` next to it
// and the decode_validator pair in `src/modes/embed.zig`.
//
// See docs/u3_mfa_false_regression_research_2026_04_19.md.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

// `validator_zc_envelope.zig` is pure Zig (no MFA externs), safe to reuse.
const envelope_mod = @import("validator_zc_envelope.zig");
pub const EnvelopeConfig = envelope_mod.EnvelopeConfig;
pub const default_unpatched_envelope = envelope_mod.default_unpatched_envelope;

pub const ValidatorZCGated = struct {
    cfg: EnvelopeConfig = default_unpatched_envelope,

    /// Fail closed — the real ValidatorZCGated needs a live MFA context.
    /// serve.zig's existing catch branch falls back to ggml's native RMSNorm.
    pub fn init(_: std.mem.Allocator, _: EnvelopeConfig, _: u64) !ValidatorZCGated {
        return error.MfaUnavailableInBuild;
    }

    pub fn deinit(self: *ValidatorZCGated) void {
        _ = self;
    }
};

/// Signature matches `ggml_backend_sched_eval_callback`. Never reached at
/// runtime under `-Dmfa=false` because `init` always fails and serve.zig
/// leaves `llama_context_params.cb_eval` null; the symbol exists only so
/// `rmsnorm_cb_eval = validator_zc_gated_mod.cbEvalGated;` typechecks.
pub fn cbEvalGated(_: [*c]c.ggml_tensor, _: bool, _: ?*anyopaque) callconv(.c) bool {
    return false;
}

pub fn printReport(_: *const ValidatorZCGated, _: anytype) !void {}
