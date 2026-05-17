// mfa_gemm_bench_stub.zig — Stand-in for mfa_gemm_bench when MFA is disabled.
//
// Built into `-Dbackend=algebra -Dmfa=false` so backend_algebra.zig can still
// @import("mfa_gemm_bench").kernel without linking libmfa_zig.a. The stub's
// `run` reports a negative sentinel into tflops_out so callers know the
// result is degraded (not a real measurement).
//
// See algebra_endgame_research_2026_04_19.md §3.1.

const std = @import("std");
const vt = @import("kernel_vtable");

fn run(ctx: *vt.KernelCtx) u64 {
    if (ctx.op_data == .gemm_bench) {
        ctx.op_data.gemm_bench.tflops_out.* = -1.0; // sentinel: "MFA unavailable"
    }
    return 0;
}

pub const kernel: vt.Kernel = .{
    .name = "mfa_gemm_bench",
    .backend = .mfa,
    .op = .gemm_standalone_bench,
    .run = run,
};
