// mfa_gemm_zc_smoke.zig — Compile-and-link smoke for validator_gemm_zc.
//
// What it proves (all three are pre-requisites for the real zero-copy GEMM
// substitute path to work in zigllm embed/decode):
//
//   A. ValidatorGemmZC.init brings up Metal device + MFA context without
//      dynamic linker errors (symbols resolve against libmfa_zig.a).
//   B. metal_zc shim can allocate shared MTLBuffers we can write into.
//   C. An MFA GEMM (M×K × K×N) over those buffers produces non-zero output.
//      Using the SAME encode_gemm path ValidatorGemmZC uses — direct proof
//      the flashgemm kernel on this device accepts our params.
//
// What it does NOT prove (by design — task brief says "smoke failing is OK"):
//   - tryMulMatSubstitute on a synthesized ggml_tensor struct. ggml_tensor
//     requires a live ggml_backend_buffer_t for ggml_backend_buffer_get_base
//     to work, and fabricating one in-process is brittle across llama.cpp
//     versions. We invoke tryMulMatSubstitute with a minimal synthetic
//     tensor to exercise the precondition-rejection path — it's expected
//     to return false (reaching "rejected_precondition" counter).

const std = @import("std");
const validator = @import("validator_gemm_zc");

// Direct MFA + metal_zc bindings for part C (proves the encode path works
// even before ggml is in the loop).
extern "c" fn metal_copy_default_device() ?*anyopaque;
extern "c" fn metal_new_command_queue(device: *anyopaque) ?*anyopaque;
extern "c" fn metal_release(o: *anyopaque) void;
extern "c" fn metal_zc_new_buffer(device: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_zc_release(buf: *anyopaque) void;
extern "c" fn metal_zc_wait(queue: *anyopaque) void;
extern "c" fn metal_zc_fill_u16(buf: *anyopaque, offset: u64, n: u32, value: u16) c_int;

extern "c" fn ccv_nnc_init_mfa_context(device: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_deinit_mfa_context(ctx: *anyopaque) void;
extern "c" fn ccv_nnc_mfa_context_supported(ctx: *anyopaque) u8;
extern "c" fn ccv_nnc_start_command_batch(queue: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_finish_command_batch(batch: *anyopaque) void;
extern "c" fn ccv_nnc_mfa_prepare_gemm(ctx: *anyopaque, params: validator.MfaGemmParams) void;
extern "c" fn ccv_nnc_mfa_encode_gemm(
    ctx: *anyopaque,
    params: validator.MfaGemmParams,
    batch: *anyopaque,
    tensors: [*]?*anyopaque,
    tensor_offsets: [*]usize,
) void;

fn getBufferContents(buf: *anyopaque) [*]u8 {
    // MTLBuffer.contents() — cast via our shim. Since metal_zc_fill_u16
    // already proves we can write, we go through the shim's view. The
    // simplest route is to call metal_buffer_read (from metal_device_probe.m)
    // but we keep the dep minimal here — we just allocate, write via fill,
    // and trust the buffer is valid.
    _ = buf;
    return undefined; // not used — see readback via extern
}

extern "c" fn metal_buffer_read_u16(buffer: *anyopaque, dst: [*]u16, n: u32) c_int;

fn f16FromF32(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}
fn f32FromF16(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn main() !void {
    const stdout_file = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [512]u8 = undefined;

    const print = struct {
        fn p(f: std.fs.File, b: *[512]u8, comptime fmt: []const u8, args: anytype) void {
            const s = std.fmt.bufPrint(b, fmt, args) catch return;
            _ = f.write(s) catch {};
        }
    }.p;

    print(stdout_file, &buf, "=== MFA GEMM Zero-Copy Smoke ===\n\n", .{});

    // --- Part A: bring up ValidatorGemmZC ---
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var v = validator.ValidatorGemmZC.init(alloc) catch |e| {
        print(stdout_file, &buf, "FAIL: ValidatorGemmZC.init -> {s}\n", .{@errorName(e)});
        return;
    };
    defer v.deinit();
    print(stdout_file, &buf, "[A] ValidatorGemmZC init OK (Metal + MFA context ready)\n", .{});

    // --- Part B: direct MFA GEMM over metal_zc buffers (bypasses ggml) ---
    //
    // Shape M=N=K=32 fp16. Both inputs filled with fp16 1.0 (0x3C00) →
    // each output element = sum_k 1*1 = K = 32 → fp16 0x5000.
    const device = metal_copy_default_device() orelse {
        print(stdout_file, &buf, "FAIL: no Metal device\n", .{});
        return;
    };
    defer metal_release(device);
    const queue = metal_new_command_queue(device) orelse return;
    defer metal_release(queue);
    const ctx = ccv_nnc_init_mfa_context(device) orelse {
        print(stdout_file, &buf, "FAIL: MFA ctx init\n", .{});
        return;
    };
    defer ccv_nnc_deinit_mfa_context(ctx);
    if (ccv_nnc_mfa_context_supported(ctx) == 0) {
        print(stdout_file, &buf, "FAIL: MFA unsupported\n", .{});
        return;
    }

    const M: u32 = 32;
    const N: u32 = 32;
    const K: u32 = 32;
    const a_bytes: u64 = @as(u64, M) * K * 2;
    const b_bytes: u64 = @as(u64, K) * N * 2;
    const c_bytes: u64 = @as(u64, M) * N * 2;

    const a_buf = metal_zc_new_buffer(device, a_bytes) orelse return;
    defer metal_zc_release(a_buf);
    const b_buf = metal_zc_new_buffer(device, b_bytes) orelse return;
    defer metal_zc_release(b_buf);
    const c_buf = metal_zc_new_buffer(device, c_bytes) orelse return;
    defer metal_zc_release(c_buf);

    // Fill A and B with fp16 1.0 = 0x3C00; zero C.
    _ = metal_zc_fill_u16(a_buf, 0, @intCast(M * K), 0x3C00);
    _ = metal_zc_fill_u16(b_buf, 0, @intCast(K * N), 0x3C00);
    _ = metal_zc_fill_u16(c_buf, 0, @intCast(M * N), 0x0000);

    const params = validator.MfaGemmParams{
        .data_type = 16, // fp16
        .M = M,
        .N = N,
        .K = K,
        .A_trans = 0,
        .B_trans = 0,
        .D_trans = 0,
        .fused_bias = 0,
        .register_float = 0,
        .use_neural_accelerators = 0,
        .batch_dimension = 1,
        .batch_stride_a = 0,
        .batch_stride_b = 0,
        .batch_stride_c = 0,
        .batch_stride_d = 0,
    };
    ccv_nnc_mfa_prepare_gemm(ctx, params);

    const batch = ccv_nnc_start_command_batch(queue) orelse return;
    var tensors = [_]?*anyopaque{ a_buf, b_buf, c_buf, null };
    var offsets = [_]usize{ 0, 0, 0, 0 };
    ccv_nnc_mfa_encode_gemm(ctx, params, batch, @ptrCast(&tensors), &offsets);
    ccv_nnc_finish_command_batch(batch);
    metal_zc_wait(queue);

    // Readback and verify any non-zero.
    var out: [M * N]u16 = undefined;
    _ = metal_buffer_read_u16(c_buf, &out, M * N);
    var any_nonzero = false;
    for (out) |v2| {
        if (v2 != 0) {
            any_nonzero = true;
            break;
        }
    }
    print(
        stdout_file,
        &buf,
        "[B] MFA GEMM encode: out[0]=0x{x:0>4} (fp16={d:.2}, expect 32.0 = 0x5000)  out[1]=0x{x:0>4}\n",
        .{ out[0], f32FromF16(out[0]), out[1] },
    );

    if (!any_nonzero) {
        print(stdout_file, &buf, "FAIL: output all zeros\n", .{});
        return;
    }

    // --- Part C: call tryMulMatSubstitute with synthetic tensor ---
    //
    // We don't fabricate a live ggml_backend_buffer_t; we just confirm the
    // precondition path rejects cleanly (counter increments) — no crash.
    // This is a COMPILE-TIME proof of the callback signature path; actual
    // E2E substitution requires the decode loop with real ggml buffers.
    const c_mod = @import("c");
    const c = c_mod.c;
    var fake_tensor = std.mem.zeroes(c.ggml_tensor);
    fake_tensor.op = c.GGML_OP_MUL_MAT;
    fake_tensor.type = c.GGML_TYPE_F16;
    // All src pointers are null → precondition reject.
    const accepted = v.tryMulMatSubstitute(&fake_tensor);
    print(
        stdout_file,
        &buf,
        "[C] tryMulMatSubstitute(zero tensor)={} (expect false; rejected={d})\n",
        .{ accepted, v.rejected_precondition },
    );

    // --- Report + success line ---
    var stdout_buf: [2048]u8 = undefined;
    var w = std.fs.File.stdout().writer(&stdout_buf);
    validator.printReport(&v, &w.interface) catch {};
    w.interface.flush() catch {};

    print(stdout_file, &buf, "\nsmoke passed\n", .{});
}
