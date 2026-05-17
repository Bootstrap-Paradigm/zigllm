// mfa_rms_norm_bench_stub.zig — Stand-in for mfa_rms_norm_bench when MFA disabled.
//
// Sibling of mfa_gemm_bench_stub.zig. Reports -1 into gb_per_s_out sentinel.

const std = @import("std");
const vt = @import("kernel_vtable");

fn run(ctx: *vt.KernelCtx) u64 {
    if (ctx.op_data == .rms_norm_bench) {
        ctx.op_data.rms_norm_bench.gb_per_s_out.* = -1.0;
    }
    return 0;
}

pub const kernel: vt.Kernel = .{
    .name = "mfa_rms_norm_bench",
    .backend = .mfa,
    .op = .rms_norm,
    .run = run,
};
