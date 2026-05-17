// decode_validator_stub.zig — honest no-MFA surface for builds with
// `-Dmfa=false`.
//
// This preserves the call-site API of decode_validator.zig without pulling
// mfa_ops.zig / mfa_helpers.zig / mfa.h into binaries that explicitly
// disable MFA. Callers still get a truthful result: init fails with
// error.MfaDisabled, and cb_eval never intercepts anything.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

pub const DecodeValidator = struct {
    allocator: std.mem.Allocator,
    verbose: bool = false,
    max_abs_input: f32 = 255.0,
    substitute: bool = false,
    substitutions: u64 = 0,

    pub fn init(a: std.mem.Allocator) !DecodeValidator {
        _ = a;
        return error.MfaDisabled;
    }

    pub fn deinit(self: *DecodeValidator) void {
        _ = self;
    }

    pub fn printReport(self: *DecodeValidator, writer: anytype) !void {
        _ = self;
        _ = writer;
    }
};

pub fn cbEval(_: [*c]c.ggml_tensor, _: bool, _: ?*anyopaque) callconv(.c) bool {
    return false;
}
