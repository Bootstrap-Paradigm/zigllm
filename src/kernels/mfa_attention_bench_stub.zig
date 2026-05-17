// mfa_attention_bench_stub.zig — Stand-in for mfa_attention_bench when MFA disabled.
//
// Sibling of mfa_gemm_bench_stub.zig — same degradation contract: returns 0 ns and
// writes -1 into tflops_out to signal "MFA unavailable".

const std = @import("std");
const vt = @import("kernel_vtable");

fn run(ctx: *vt.KernelCtx) u64 {
    if (ctx.op_data == .attention_bench) {
        ctx.op_data.attention_bench.tflops_out.* = -1.0;
    }
    return 0;
}

pub const kernel: vt.Kernel = .{
    .name = "mfa_attention_bench",
    .backend = .mfa,
    .op = .attention,
    .run = run,
};
