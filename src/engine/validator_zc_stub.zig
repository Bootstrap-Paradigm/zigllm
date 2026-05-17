// validator_zc_stub.zig — Stand-in for validator_zc.zig when -Dmfa=false.
//
// validator_zc.zig @cImport's MFA headers and declares extern "c" refs
// to ccv_nnc_init_mfa_context / _start_command_batch / _encode_normalization /
// ... — symbols that only link when `linkMfa` is in the build (use_mfa=true).
//
// Under -Dmfa=false, modes/embed.zig swaps this stub in via the
// `if (build_config.use_mfa) ... else @import("validator_zc_stub.zig")`
// pattern that already exists for decode_validator_mod. Same degradation
// contract: init returns error, cbEvalZC is a no-op that never runs
// because nothing holds a non-null pointer to stub ValidatorZC.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

pub const ValidatorZC = struct {
    pub fn init(_: std.mem.Allocator, _: u64) !ValidatorZC {
        return error.MfaUnavailableInBuild;
    }

    pub fn deinit(self: *ValidatorZC) void {
        _ = self;
    }
};

pub fn cbEvalZC(_: [*c]c.ggml_tensor, _: bool, _: ?*anyopaque) callconv(.c) bool {
    return false;
}

pub fn printReport(_: *const ValidatorZC, _: anytype) !void {}
