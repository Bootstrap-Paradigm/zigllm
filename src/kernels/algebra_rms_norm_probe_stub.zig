// algebra_rms_norm_probe_stub.zig — Stand-in for algebra_rms_norm_probe when MFA disabled.
//
// Real probe (`algebra_rms_norm_probe.zig`) @cImport("mfa.h") + wires Metal-level
// MTLCopyAllDevices, so it can't link under `-Dmfa=false`. Stub reports -1 into
// gb_per_s_out so the caller (backend_algebra.chat --trace path) degrades
// gracefully with "DEGRADED ... Metal/MFA init failed, probe skipped".

const std = @import("std");
const vt = @import("kernel_vtable");

fn run(ctx: *vt.KernelCtx) u64 {
    if (ctx.op_data == .rms_norm_bench) {
        // Use the same sentinel backend_algebra.chat already handles in the
        // real probe code path: probe_delta < 0 → skip accumulation + print
        // DEGRADED message. -1 is the chosen "MFA unavailable at build" code.
        ctx.op_data.rms_norm_bench.gb_per_s_out.* = -1.0;
    }
    return 0;
}

pub const kernel: vt.Kernel = .{
    .name = "algebra_rms_norm_probe",
    .backend = .mfa,
    .op = .rms_norm,
    .run = run,
};
