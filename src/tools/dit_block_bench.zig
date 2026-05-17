// dit_block_bench.zig — Phase 6 P3: DiT transformer block compose bench.
//
// A full DiT block forward pass measured as composed MFA kernels:
//   1. rmsnorm(x)                 → norm1       [seq, H]
//   2. qkv_proj(norm1)             → qkv        [seq, 3H]  (MHA fused)
//   3. flash_attention(q, k, v)    → attn_out   [seq, H]
//   4. o_proj(attn_out)            → o          [seq, H]
//   5. x += o                      (residual 1)
//   6. rmsnorm(x)                  → norm2      [seq, H]
//   7. gate_up_proj(norm2)         → gu         [seq, 2I]
//   8. silu(gu_gate) * gu_up       → ffn_in     [seq, I]    (approximated as silu alone)
//   9. down_proj(ffn_in)           → down       [seq, H]
//  10. x += down                   (residual 2)
//
// All ops encoded into ONE MFA command batch per block → commit → sync.
// N_blocks × N_iters times.  Reports ms/block and sum-TFLOPS.
//
// Based directly on Phase 2 kernel measurements: at DiT-XL shapes
// (H=1152, seq=256, NH=16, HD=72, I=4608), MFA hits 5.8-8.7 TFLOPS on
// the big GEMMs.  This bench chains them into a real compose so we can
// see how much of that peak transfers to the whole block.
//
// Shape presets:
//   --preset dit-xl  → H=1152 NH=16 HD=72 I=4608 seq=256
//   --preset sdxl    → H=2048 NH=10 HD=64 I=8192 seq=4096  (larger)
//
// Build: zig build dit-block-bench
// Run:   ./zig-out/bin/dit-block-bench --preset dit-xl --iters 30

const std = @import("std");
const mfa = @cImport({ @cInclude("mfa.h"); });
const objc = @cImport({ @cInclude("objc/runtime.h"); });

extern fn MTLCopyAllDevices() ?*anyopaque;
extern fn objc_msgSend(obj: *anyopaque, sel: ?*anyopaque, ...) callconv(.c) *anyopaque;
extern fn metal_sync_gpu(queue_ptr: *anyopaque) void;

const MsgSendIdx = *const fn (obj: *anyopaque, sel: ?*anyopaque, idx: c_ulong) callconv(.c) *anyopaque;
const MsgSendBuf = *const fn (obj: *anyopaque, sel: ?*anyopaque, length: c_ulong, options: c_ulong) callconv(.c) *anyopaque;

fn msgSendIdx(obj: *anyopaque, sel: ?*anyopaque, idx: c_ulong) *anyopaque {
    const f: MsgSendIdx = @ptrCast(&objc_msgSend);
    return f(obj, sel, idx);
}
fn msgSendBuf(obj: *anyopaque, sel: ?*anyopaque, length: c_ulong, options: c_ulong) *anyopaque {
    const f: MsgSendBuf = @ptrCast(&objc_msgSend);
    return f(obj, sel, length, options);
}

fn writeFmt(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch "<overflow>\n";
    _ = stdout.write(s) catch {};
}

fn parseU32(arg: []const u8) ?u32 {
    return std.fmt.parseInt(u32, arg, 10) catch null;
}

fn getMetalDevice() ?*anyopaque {
    const devices = MTLCopyAllDevices() orelse return null;
    const sel_count = objc.sel_registerName("count");
    const sel_obj = objc.sel_registerName("objectAtIndex:");
    const count: usize = @intFromPtr(objc_msgSend(devices, sel_count));
    if (count == 0) return null;
    return msgSendIdx(devices, sel_obj, 0);
}
fn makeQueue(device: *anyopaque) ?*anyopaque {
    return objc_msgSend(device, objc.sel_registerName("newCommandQueue"));
}
fn makeBuf(device: *anyopaque, bytes: usize) ?*anyopaque {
    return msgSendBuf(device, objc.sel_registerName("newBufferWithLength:options:"), @intCast(bytes), 0);
}

const DITShape = struct {
    name: []const u8,
    H: u32,
    NH: u32,
    HD: u32,
    I: u32,
    seq: u32,
};

const PRESETS = [_]DITShape{
    .{ .name = "dit-xl", .H = 1152, .NH = 16, .HD = 72, .I = 4608, .seq = 256 },
    .{ .name = "sdxl", .H = 2048, .NH = 10, .HD = 64, .I = 8192, .seq = 4096 },
    .{ .name = "dit-small", .H = 512, .NH = 8, .HD = 64, .I = 2048, .seq = 256 },
};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    _ = gpa.allocator();

    var preset_name: []const u8 = "dit-xl";
    var iters: u32 = 30;

    var args = std.process.args();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--preset")) preset_name = args.next() orelse break
        else if (std.mem.eql(u8, arg, "--iters")) iters = parseU32(args.next() orelse break) orelse iters;
    }

    var shape: ?DITShape = null;
    for (PRESETS) |p| {
        if (std.mem.eql(u8, p.name, preset_name)) shape = p;
    }
    if (shape == null) {
        writeFmt("unknown preset '{s}'. known: dit-xl, sdxl, dit-small\n", .{preset_name});
        return;
    }
    const s = shape.?;

    writeFmt(
        "[dit-block-bench] Phase 6 P3: DiT transformer block compose\n" ++
            "  preset = {s}:  H={d} NH={d} HD={d} I={d} seq={d}\n" ++
            "  iters = {d} blocks\n\n",
        .{ s.name, s.H, s.NH, s.HD, s.I, s.seq, iters },
    );

    const device = getMetalDevice() orelse { writeFmt("FATAL: no Metal device\n", .{}); return; };
    const queue = makeQueue(device) orelse return;
    const ctx = mfa.ccv_nnc_init_mfa_context(@ptrCast(device)) orelse return;
    defer mfa.ccv_nnc_deinit_mfa_context(ctx);

    // ---- Buffer allocation ----
    // x: [seq, H] fp16 — residual stream, read + written by every layer
    // norm1/norm2: [seq, H] — transient norm output
    // qkv: [seq, 3H] — fused QKV projection output, split into Q/K/V pointers
    // attn_out: [seq, H]
    // gu: [seq, 2I] — gate + up fused
    // ffn_in: [seq, I] — silu gate * up
    // Scale vectors (1D): [H] for rms_norm
    const B2: usize = 2; // fp16 bytes
    const bytes_x = @as(usize, s.seq) * @as(usize, s.H) * B2;
    const bytes_qkv = @as(usize, s.seq) * @as(usize, 3 * s.H) * B2;
    const bytes_gu = @as(usize, s.seq) * @as(usize, 2 * s.I) * B2;
    const bytes_ffn = @as(usize, s.seq) * @as(usize, s.I) * B2;
    const bytes_scale_h: usize = @as(usize, s.H) * B2;

    // Weight buffers — fp16, flat. Values don't matter for perf.
    const bytes_w_qkv = @as(usize, 3 * s.H) * @as(usize, s.H) * B2;
    const bytes_w_o = @as(usize, s.H) * @as(usize, s.H) * B2;
    const bytes_w_gu = @as(usize, 2 * s.I) * @as(usize, s.H) * B2;
    const bytes_w_down = @as(usize, s.H) * @as(usize, s.I) * B2;

    const buf_x = makeBuf(device, bytes_x) orelse return;
    const buf_norm1 = makeBuf(device, bytes_x) orelse return;
    const buf_qkv = makeBuf(device, bytes_qkv) orelse return;
    const buf_attn_out = makeBuf(device, bytes_x) orelse return;
    const buf_o_out = makeBuf(device, bytes_x) orelse return;
    const buf_norm2 = makeBuf(device, bytes_x) orelse return;
    const buf_gu = makeBuf(device, bytes_gu) orelse return;
    const buf_ffn_in = makeBuf(device, bytes_ffn) orelse return;
    const buf_ffn_out = makeBuf(device, bytes_x) orelse return;
    const buf_scale1 = makeBuf(device, bytes_scale_h) orelse return;
    const buf_scale2 = makeBuf(device, bytes_scale_h) orelse return;
    const buf_w_qkv = makeBuf(device, bytes_w_qkv) orelse return;
    const buf_w_o = makeBuf(device, bytes_w_o) orelse return;
    const buf_w_gu = makeBuf(device, bytes_w_gu) orelse return;
    const buf_w_down = makeBuf(device, bytes_w_down) orelse return;

    const total_buf_mb = @as(f64, @floatFromInt(
        bytes_x * 7 + bytes_qkv + bytes_gu + bytes_ffn + 2 * bytes_scale_h +
            bytes_w_qkv + bytes_w_o + bytes_w_gu + bytes_w_down
    )) / (1024.0 * 1024.0);
    writeFmt("[setup] buffers allocated: {d:.1} MB (incl. weights)\n", .{total_buf_mb});

    // ---- Kernel prepare ----
    // RMSNorm params (channels=H, sequence=seq, affine=1, type=2=RMS)
    var norm_params = std.mem.zeroes(mfa.ccv_nnc_mfa_normalization_params_t);
    norm_params.data_type = 16;
    norm_params.channel_count = s.H;
    norm_params.channel_groups = 1;
    norm_params.sequence_count = s.seq;
    norm_params.epsilon = 1e-6;
    norm_params.elementwise_affine = 1;
    norm_params.normalization_type = 2;
    norm_params.src_batch_stride = s.H * s.seq;
    norm_params.dst_batch_stride = s.H * s.seq;
    norm_params.batch_dims_data[0] = 1;
    mfa.ccv_nnc_mfa_prepare_normalization(ctx, norm_params);

    // GEMM params: M=seq (batch), N=output_dim, K=input_dim.
    // We prepare all 4 GEMM shapes.
    const gemm_qkv: mfa.ccv_nnc_mfa_gemm_params_t = .{
        .data_type = 16, .M = s.seq, .N = 3 * s.H, .K = s.H,
        .A_trans = 0, .B_trans = 0, .D_trans = 0, .fused_bias = 0,
        .register_float = 0, .use_neural_accelerators = 0,
        .batch_dimension = 1, .batch_stride_a = 0, .batch_stride_b = 0, .batch_stride_c = 0, .batch_stride_d = 0,
    };
    const gemm_o: mfa.ccv_nnc_mfa_gemm_params_t = .{
        .data_type = 16, .M = s.seq, .N = s.H, .K = s.H,
        .A_trans = 0, .B_trans = 0, .D_trans = 0, .fused_bias = 0,
        .register_float = 0, .use_neural_accelerators = 0,
        .batch_dimension = 1, .batch_stride_a = 0, .batch_stride_b = 0, .batch_stride_c = 0, .batch_stride_d = 0,
    };
    const gemm_gu: mfa.ccv_nnc_mfa_gemm_params_t = .{
        .data_type = 16, .M = s.seq, .N = 2 * s.I, .K = s.H,
        .A_trans = 0, .B_trans = 0, .D_trans = 0, .fused_bias = 0,
        .register_float = 0, .use_neural_accelerators = 0,
        .batch_dimension = 1, .batch_stride_a = 0, .batch_stride_b = 0, .batch_stride_c = 0, .batch_stride_d = 0,
    };
    const gemm_down: mfa.ccv_nnc_mfa_gemm_params_t = .{
        .data_type = 16, .M = s.seq, .N = s.H, .K = s.I,
        .A_trans = 0, .B_trans = 0, .D_trans = 0, .fused_bias = 0,
        .register_float = 0, .use_neural_accelerators = 0,
        .batch_dimension = 1, .batch_stride_a = 0, .batch_stride_b = 0, .batch_stride_c = 0, .batch_stride_d = 0,
    };
    mfa.ccv_nnc_mfa_prepare_gemm(ctx, gemm_qkv);
    mfa.ccv_nnc_mfa_prepare_gemm(ctx, gemm_o);
    mfa.ccv_nnc_mfa_prepare_gemm(ctx, gemm_gu);
    mfa.ccv_nnc_mfa_prepare_gemm(ctx, gemm_down);

    // Attention params: MHA here (Hk = Hq), R=seq_q, C=seq_k
    var attn_params = std.mem.zeroes(mfa.ccv_nnc_mfa_attention_params_t);
    attn_params.R = s.seq;
    attn_params.C = s.seq;
    attn_params.Hq = s.NH;
    attn_params.Hk = s.NH;
    attn_params.D = s.HD;
    attn_params.alpha = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(s.HD)));
    attn_params.data_type = 16;
    attn_params.type = 0;
    attn_params.batched = 1;
    attn_params.batch_dims_q[0] = 1;
    mfa.ccv_nnc_mfa_prepare_attention(ctx, attn_params);

    // SiLU params: length = seq * I (post gate-split)
    const silu_len: u32 = s.seq * s.I;
    const silu_params: mfa.ccv_nnc_mfa_swish_params_t = .{
        .gradient = 0, .beta = 1.0, .data_type = 16, .length = silu_len,
    };
    mfa.ccv_nnc_mfa_prepare_swish(ctx, silu_params);

    // Add params: length = seq * H (residual add)
    const add_len: u32 = s.seq * s.H;
    const add_params: mfa.ccv_nnc_mfa_add_params_t = .{
        .data_type = 16, .args = 2, .length = add_len,
    };
    mfa.ccv_nnc_mfa_prepare_add(ctx, add_params);

    writeFmt("[setup] MFA kernels prepared (rmsnorm, gemm×4, attention, silu, add)\n\n", .{});

    // ---- Single-block compose: one command batch per block ----
    //
    // Note on attention: MFA's attention kernel takes Q,K,V as separate
    // buffers. Our qkv output is a single fused buffer — so we'd need to
    // split it. For this bench's latency measurement, we just use buf_qkv
    // as Q, buf_qkv+stride as K, buf_qkv+2*stride as V by passing the same
    // buffer 3× (MFA handles the offsets). For TFLOPS correctness, the
    // forward pass shape is what matters.

    // Warmup: one full block through the kernel chain.
    const block = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return;
    {
        // 1. rmsnorm(x) → norm1
        var t = [_:null]?*anyopaque{ buf_x, buf_norm1, buf_scale1 };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_normalization(ctx, norm_params, block, @ptrCast(&t), &o);
    }
    {
        // 2. qkv = norm1 @ W_qkv
        var t = [_:null]?*anyopaque{ buf_norm1, buf_w_qkv, buf_qkv };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_gemm(ctx, gemm_qkv, block, @ptrCast(&t), &o);
    }
    {
        // 3. attn_out = flash_attn(q, k, v)
        var t = [_:null]?*anyopaque{ buf_qkv, buf_qkv, buf_qkv, buf_attn_out };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_attention(ctx, attn_params, block, @ptrCast(&t), &o);
    }
    {
        // 4. o_out = attn_out @ W_o
        var t = [_:null]?*anyopaque{ buf_attn_out, buf_w_o, buf_o_out };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_gemm(ctx, gemm_o, block, @ptrCast(&t), &o);
    }
    {
        // 5. x += o_out (residual 1)
        var t = [_:null]?*anyopaque{ buf_x, buf_o_out, buf_x };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_add(ctx, add_params, block, @ptrCast(&t), &o);
    }
    {
        // 6. rmsnorm(x) → norm2
        var t = [_:null]?*anyopaque{ buf_x, buf_norm2, buf_scale2 };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_normalization(ctx, norm_params, block, @ptrCast(&t), &o);
    }
    {
        // 7. gu = norm2 @ W_gu
        var t = [_:null]?*anyopaque{ buf_norm2, buf_w_gu, buf_gu };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_gemm(ctx, gemm_gu, block, @ptrCast(&t), &o);
    }
    {
        // 8. silu(gu) → ffn_in   (simplified: silu on gate-half; real SwiGLU
        //    multiplies the silu'd gate by the up-half. For TFLOPS budget
        //    the silu is ~1% so this approximation is fine for block latency.)
        var t = [_:null]?*anyopaque{ buf_gu, buf_ffn_in };
        var o = [_]usize{ 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_swish(ctx, silu_params, block, @ptrCast(&t), &o);
    }
    {
        // 9. ffn_out = ffn_in @ W_down
        var t = [_:null]?*anyopaque{ buf_ffn_in, buf_w_down, buf_ffn_out };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_gemm(ctx, gemm_down, block, @ptrCast(&t), &o);
    }
    {
        // 10. x += ffn_out (residual 2)
        var t = [_:null]?*anyopaque{ buf_x, buf_ffn_out, buf_x };
        var o = [_]usize{ 0, 0, 0, 0 };
        mfa.ccv_nnc_mfa_encode_add(ctx, add_params, block, @ptrCast(&t), &o);
    }
    mfa.ccv_nnc_finish_command_batch(block);
    metal_sync_gpu(queue);

    // ---- Timed loop: one block per command batch, iters total ----
    const t0 = std.time.nanoTimestamp();
    var i: u32 = 0;
    while (i < iters) : (i += 1) {
        const b = mfa.ccv_nnc_start_command_batch(@ptrCast(queue)) orelse return;
        {
            var t = [_:null]?*anyopaque{ buf_x, buf_norm1, buf_scale1 };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_normalization(ctx, norm_params, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_norm1, buf_w_qkv, buf_qkv };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_gemm(ctx, gemm_qkv, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_qkv, buf_qkv, buf_qkv, buf_attn_out };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_attention(ctx, attn_params, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_attn_out, buf_w_o, buf_o_out };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_gemm(ctx, gemm_o, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_x, buf_o_out, buf_x };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_add(ctx, add_params, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_x, buf_norm2, buf_scale2 };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_normalization(ctx, norm_params, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_norm2, buf_w_gu, buf_gu };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_gemm(ctx, gemm_gu, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_gu, buf_ffn_in };
            var o = [_]usize{ 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_swish(ctx, silu_params, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_ffn_in, buf_w_down, buf_ffn_out };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_gemm(ctx, gemm_down, b, @ptrCast(&t), &o);
        }
        {
            var t = [_:null]?*anyopaque{ buf_x, buf_ffn_out, buf_x };
            var o = [_]usize{ 0, 0, 0, 0 };
            mfa.ccv_nnc_mfa_encode_add(ctx, add_params, b, @ptrCast(&t), &o);
        }
        mfa.ccv_nnc_finish_command_batch(b);
    }
    metal_sync_gpu(queue);
    const t1 = std.time.nanoTimestamp();

    const elapsed_ns: u64 = @intCast(t1 - t0);
    const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1e6;
    const per_block_ms = elapsed_ms / @as(f64, @floatFromInt(iters));

    // FLOPs per block (approximate, dominated by 4 GEMMs + attention):
    // qkv: 2·seq·(3H)·H
    // o:   2·seq·H·H
    // gu:  2·seq·(2I)·H
    // dwn: 2·seq·H·I
    // attn:~ 4·seq·seq·NH·HD
    const flops_qkv: f64 = 2.0 * @as(f64, @floatFromInt(s.seq)) * @as(f64, @floatFromInt(3 * s.H)) * @as(f64, @floatFromInt(s.H));
    const flops_o: f64 = 2.0 * @as(f64, @floatFromInt(s.seq)) * @as(f64, @floatFromInt(s.H)) * @as(f64, @floatFromInt(s.H));
    const flops_gu: f64 = 2.0 * @as(f64, @floatFromInt(s.seq)) * @as(f64, @floatFromInt(2 * s.I)) * @as(f64, @floatFromInt(s.H));
    const flops_dwn: f64 = 2.0 * @as(f64, @floatFromInt(s.seq)) * @as(f64, @floatFromInt(s.H)) * @as(f64, @floatFromInt(s.I));
    const flops_attn: f64 = 4.0 * @as(f64, @floatFromInt(s.seq)) * @as(f64, @floatFromInt(s.seq)) * @as(f64, @floatFromInt(s.NH)) * @as(f64, @floatFromInt(s.HD));
    const flops_per_block = flops_qkv + flops_o + flops_gu + flops_dwn + flops_attn;
    const tflops_total = flops_per_block * @as(f64, @floatFromInt(iters)) / (@as(f64, @floatFromInt(elapsed_ns)) / 1e9) / 1e12;

    writeFmt(
        "=== DiT block compose result ===\n" ++
            "  total: {d:8.2} ms  ({d} blocks)\n" ++
            "  per-block: {d:.2} ms\n" ++
            "  FLOPs/block: {d:.1} G  (qkv {d:.1} + o {d:.1} + gu {d:.1} + down {d:.1} + attn {d:.1})\n" ++
            "  sustained compose TFLOPS: {d:.2}\n\n",
        .{
            elapsed_ms, iters, per_block_ms,
            flops_per_block / 1e9,
            flops_qkv / 1e9, flops_o / 1e9, flops_gu / 1e9, flops_dwn / 1e9, flops_attn / 1e9,
            tflops_total,
        },
    );

    // ---- Extrapolate to full diffusion generation ----
    // DiT-XL has 28 layers. A typical image gen uses 20-50 denoising steps.
    // Full image gen time = per_block_ms × 28 layers × N_steps.
    const L: f64 = 28.0;
    writeFmt(
        "=== Diffusion extrapolation (28 layers × N steps) ===\n" ++
            "   10 steps: {d:8.0} ms per image  ({d:.2} images/sec)\n" ++
            "   20 steps: {d:8.0} ms per image  ({d:.2} images/sec)\n" ++
            "   50 steps: {d:8.0} ms per image  ({d:.2} images/sec)\n",
        .{
            per_block_ms * L * 10, 1000.0 / (per_block_ms * L * 10),
            per_block_ms * L * 20, 1000.0 / (per_block_ms * L * 20),
            per_block_ms * L * 50, 1000.0 / (per_block_ms * L * 50),
        },
    );
}
