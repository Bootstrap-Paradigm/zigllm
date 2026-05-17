// ggml_token.zig — Phase 1 whole-token kernel: wraps llama_decode.
//
// Decoding one token goes through every layer of the model in one ggml graph
// commit. This kernel is the Phase 1 substitute for the direct llama_decode
// call in backend_algebra.chat(); it lets the dispatch loop route one entry
// per decode step through the vtable with zero behavior change.
//
// Phase 2 will introduce per-op kernels (mfa_attention, mfa_rms_norm, ...)
// that substitute individual ops; this whole-token kernel stays around as
// the default / fallback.

const std = @import("std");
const vt = @import("kernel_vtable");
const llama = @cImport({
    @cInclude("llama.h");
});

fn run(ctx: *vt.KernelCtx) u64 {
    const d = switch (ctx.op_data) {
        .ggml_token => |x| x,
        else => return 0,
    };
    const lctx: ?*llama.llama_context = @ptrCast(@alignCast(d.llama_ctx));
    const batch_ptr: *llama.llama_batch = @ptrCast(@alignCast(d.batch_ptr));

    const t0 = std.time.nanoTimestamp();
    const rc = llama.llama_decode(lctx, batch_ptr.*);
    const t1 = std.time.nanoTimestamp();

    d.status_out.* = @intCast(rc);
    return @intCast(t1 - t0);
}

pub const kernel: vt.Kernel = .{
    .name = "ggml_token",
    .backend = .ggml_full,
    .op = .token_forward,
    .run = run,
};
