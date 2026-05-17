// DiT-XL/2-256 Complete Forward Pass on MFA Metal Kernels
// Full architecture: PatchEmbed → 28×(AdaLN + SelfAttn + FFN) → Unpatchify
// Generates 256×256 ImageNet images from class labels
//
// All GPU compute via MFA (Draw Things BSD-3 kernels):
//   GEMM (9.18 TFLOPS), FlashAttention (8.06 TFLOPS), GELU, Add
// Math (Zig CPU): sinusoidal embed, LayerNorm, AdaLN modulation, DDIM scheduler

const std = @import("std");
const build_config = @import("config");
const mfa = @cImport({
    @cInclude("mfa.h");
});

// Constants for DiT-XL/2-256
pub const S: u32 = 256; // spatial tokens (16×16 from 32×32 latent with patch=2)
pub const D: u32 = 1152; // hidden dim
pub const H: u32 = 16; // attention heads
pub const Dh: u32 = 72; // head dim = D/H
pub const FFN: u32 = 4608; // ff intermediate = 4×D
pub const LAYERS: u32 = 28;
pub const PATCH: u32 = 2; // patch size
pub const IN_CH: u32 = 4; // latent channels
pub const OUT_CH: u32 = 8; // output channels (predicts noise + variance)
pub const LATENT_H: u32 = 32;
pub const LATENT_W: u32 = 32;
pub const N_CLASSES: u32 = 1000;
pub const T_DIM: u32 = 256; // timestep embedding dim

// Weight paths
pub const WEIGHT_DIR = build_config.models_root ++ "/dit-xl/weights_all";

pub const DiTWeights = struct {
    // Per-block weights (loaded for all 28 blocks)
    attn_q: [LAYERS]*anyopaque, // [D, D] each
    attn_k: [LAYERS]*anyopaque,
    attn_v: [LAYERS]*anyopaque,
    attn_o: [LAYERS]*anyopaque,
    attn_q_bias: [LAYERS]*anyopaque, // [D] each
    attn_k_bias: [LAYERS]*anyopaque,
    attn_v_bias: [LAYERS]*anyopaque,
    attn_o_bias: [LAYERS]*anyopaque,
    ffn1_w: [LAYERS]*anyopaque, // [FFN, D]
    ffn1_b: [LAYERS]*anyopaque, // [FFN]
    ffn2_w: [LAYERS]*anyopaque, // [D, FFN]
    ffn2_b: [LAYERS]*anyopaque, // [D]
    adaln_w: [LAYERS]*anyopaque, // [6*D, D]
    adaln_b: [LAYERS]*anyopaque, // [6*D]
    t_emb_w1: [LAYERS]*anyopaque, // [D, T_DIM]
    t_emb_b1: [LAYERS]*anyopaque, // [D]
    t_emb_w2: [LAYERS]*anyopaque, // [D, D]
    t_emb_b2: [LAYERS]*anyopaque, // [D]
    class_emb: [LAYERS]*anyopaque, // [N_CLASSES+1, D]

    // Global weights
    patch_embed_w: *anyopaque, // [D, IN_CH, PATCH, PATCH]
    patch_embed_b: *anyopaque, // [D]
    proj_out1_w: *anyopaque, // [2*D, D] (predicts mean noise for 2×patch²×in_ch)
    proj_out1_b: *anyopaque,
    proj_out2_w: *anyopaque, // [PATCH*PATCH*IN_CH*2, D]
    proj_out2_b: *anyopaque,
};

// This file defines the architecture. The actual MFA dispatch implementation
// is in a separate ObjC file (dit_forward_mfa.m) because MFA needs ObjC for
// Metal command buffer management.
//
// The Zig code handles:
//   - Weight loading (read fp16 binary files)
//   - Noise scheduling (DDIM math)
//   - LayerNorm / AdaLN modulation (CPU-side fp16 math)
//   - Image output (latent → PPM)
//
// See: NEXT_SESSION_REAL_MODEL.md for the complete architecture description

/// Read a binary file into a buffer
pub fn readBinary(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const file = try std.fs.openFileAbsolute(path, .{});
    defer file.close();
    const stat = try file.stat();
    const buf = try allocator.alloc(u8, stat.size);
    const n = try file.readAll(buf);
    if (n != stat.size) return error.IncompleteRead;
    return buf;
}

/// Sinusoidal timestep embedding: t → [sin(t*f_0), sin(t*f_1), ..., cos(t*f_0), ...]
/// where f_i = 10000^(-2i/d)
pub fn timestepEmbedding(t: f32, freqs: []const f32, out: []f16) void {
    const half_d = freqs.len;
    for (freqs, 0..) |freq, i| {
        const angle = t * freq;
        out[i] = @floatCast(@sin(angle));
        out[i + half_d] = @floatCast(@cos(angle));
    }
}

/// CPU-side LayerNorm: x = (x - mean) / sqrt(var + eps).
///
/// Reference implementation. For GPU dispatch use `engine.mfa_helpers.
/// layerNormSlice` (MetalMfaSession + MFA encoder) — numerically equivalent
/// to 1 ulp f16 as proven by `zig build mfa-norm-parity` at DiT's 256×1152
/// shape. Default forward path should use MFA once imagine() integration
/// threads a MetalMfaSession through.
pub fn layerNorm(x: []f16, out: []f16, dim: u32, n_tokens: u32, eps: f32) void {
    var token: u32 = 0;
    while (token < n_tokens) : (token += 1) {
        const start = token * dim;
        const end = start + dim;
        const slice = x[start..end];

        // Mean
        var sum: f32 = 0;
        for (slice) |v| sum += @as(f32, v);
        const mean = sum / @as(f32, @floatFromInt(dim));

        // Variance
        var var_sum: f32 = 0;
        for (slice) |v| {
            const d = @as(f32, v) - mean;
            var_sum += d * d;
        }
        const inv_std = 1.0 / @sqrt(var_sum / @as(f32, @floatFromInt(dim)) + eps);

        // Normalize
        for (slice, out[start..end]) |v, *o| {
            o.* = @floatCast((@as(f32, v) - mean) * inv_std);
        }
    }
}

/// DDIM scheduler step: x_{t-1} from x_t and noise prediction
pub fn ddimStep(
    x_t: []f16,
    noise_pred: []f16,
    alpha_bar_t: f32,
    alpha_bar_prev: f32,
    out: []f16,
) void {
    const sqrt_ab = @sqrt(alpha_bar_t);
    const sqrt_1_ab = @sqrt(1.0 - alpha_bar_t);
    const sqrt_ab_prev = @sqrt(alpha_bar_prev);
    const sqrt_1_ab_prev = @sqrt(1.0 - alpha_bar_prev);

    for (x_t, noise_pred, out) |xt, np, *o| {
        // x0_pred = (x_t - sqrt(1-alpha_bar_t) * noise) / sqrt(alpha_bar_t)
        const x0 = (@as(f32, xt) - sqrt_1_ab * @as(f32, np)) / sqrt_ab;
        // x_{t-1} = sqrt(alpha_bar_{t-1}) * x0 + sqrt(1-alpha_bar_{t-1}) * noise_dir
        o.* = @floatCast(sqrt_ab_prev * x0 + sqrt_1_ab_prev * @as(f32, np));
    }
}

/// Save [C, H, W] fp16 as PPM image (crude but no dependencies)
pub fn savePPM(path: []const u8, data: []const f16, channels: u32, height: u32, width: u32) !void {
    const file = try std.fs.createFileAbsolute(path, .{});
    defer file.close();
    const w = file.writer();

    try w.print("P6\n{d} {d}\n255\n", .{ width, height });

    var y: u32 = 0;
    while (y < height) : (y += 1) {
        var x: u32 = 0;
        while (x < width) : (x += 1) {
            // CHW layout
            const r_idx = 0 * height * width + y * width + x;
            const g_idx = 1 * height * width + y * width + x;
            const b_idx = if (channels >= 3) 2 * height * width + y * width + x else r_idx;

            const r: f32 = @as(f32, data[r_idx]);
            const g: f32 = @as(f32, data[g_idx]);
            const b: f32 = @as(f32, data[b_idx]);

            // Clamp to [0, 1] then scale to [0, 255]
            const rb: u8 = @intFromFloat(std.math.clamp(r * 255.0, 0, 255));
            const gb: u8 = @intFromFloat(std.math.clamp(g * 255.0, 0, 255));
            const bb: u8 = @intFromFloat(std.math.clamp(b * 255.0, 0, 255));

            try w.writeByte(rb);
            try w.writeByte(gb);
            try w.writeByte(bb);
        }
    }
}
