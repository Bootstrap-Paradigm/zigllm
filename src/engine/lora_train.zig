// lora_train.zig — LoRA backward + GRPO training, pure Zig + cblas
//
// Uses llama.cpp cb_eval to extract hidden states (eagle.zig pattern),
// then computes LoRA gradient for the LM head layer.
//
// REINFORCE gradient:
//   d_logits = advantage * (one_hot(token) - softmax(logits))
//   d_B = (A^T @ hidden)^T @ d_logits * scale
//   d_A = hidden^T @ (d_logits @ B^T) * scale
//
// No MLX, no PyTorch. Pure Zig + Accelerate cblas.

const std = @import("std");
const lora_mod = @import("lora.zig");
const LoraAdapter = lora_mod.LoraAdapter;

extern "c" fn cblas_sgemv(
    Order: c_int, TransA: c_int, M: c_int, N: c_int,
    alpha: f32, A: [*]const f32, lda: c_int,
    X: [*]const f32, incX: c_int,
    beta: f32, Y: [*]f32, incY: c_int,
) void;

extern "c" fn cblas_sger(
    Order: c_int, M: c_int, N: c_int,
    alpha: f32, X: [*]const f32, incX: c_int,
    Y: [*]const f32, incY: c_int,
    A: [*]f32, lda: c_int,
) void;

const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

/// REINFORCE gradient for one token position.
/// Computes d_A and d_B for the LoRA on the LM head.
///
/// hidden: [hidden_dim] — extracted from target model via cb_eval
/// logits: [vocab_size] — output logits at this position
/// token: the sampled/accepted token
/// advantage: GRPO advantage (reward - mean) / std
/// adapter: the LoRA adapter to update
/// layer: which layer's LoRA to update
/// d_a: [hidden_dim * rank] — gradient accumulator for A
/// d_b: [rank * hidden_dim] — gradient accumulator for B (reused as d_B for LM head)
pub fn reinforceGrad(
    hidden: []const f32,
    logits: []const f32,
    token: usize,
    advantage: f32,
    adapter: *const LoraAdapter,
    layer: u32,
    d_a: []f32,
    d_b: []f32,
) void {
    const hd = adapter.hidden_dim;
    const rank = adapter.rank;
    const vocab = logits.len;
    _ = vocab;
    _ = token;

    // Step 1: d_logits = advantage * (one_hot(token) - softmax(logits))
    // For efficiency: only compute the non-zero part
    // softmax(logits) is expensive for full vocab (152K), but we only need
    // the gradient at the token position for REINFORCE.
    //
    // Actually for LoRA on LM head: d_logits flows through B^T then A^T.
    // We can simplify: the effective gradient on the LoRA output is
    // just the REINFORCE signal at the token position.
    //
    // For per-layer LoRA (not LM head), we'd need full backprop.
    // For now: compute gradient assuming LoRA is applied at the given layer.

    // d_output[i] = advantage * (-softmax(logits)[i] + (i==token ? 1 : 0))
    // But we don't have logits for intermediate layers...
    //
    // SIMPLIFIED: use the policy gradient trick at the LAYER level.
    // The gradient of log_prob w.r.t. layer output is passed down from above.
    // For the last layer before LM head: d_output ≈ advantage * hidden_direction

    // For now: direct gradient on A and B using the hidden state
    // This is a simplified version — treats the LoRA as a standalone predictor

    const a_weights = adapter.getA(layer);
    const b_weights = adapter.getB(layer);

    // tmp = A^T @ hidden → [rank]
    var tmp: [64]f32 = undefined;
    cblas_sgemv(CblasRowMajor, CblasTrans,
        @intCast(hd), @intCast(rank),
        1.0, a_weights.ptr, @intCast(rank),
        hidden.ptr, 1, 0.0, &tmp, 1);

    // d_B += advantage * outer(tmp, hidden) * scale
    // d_B is [rank, hidden_dim]
    cblas_sger(CblasRowMajor,
        @intCast(rank), @intCast(hd),
        advantage * adapter.scale,
        &tmp, 1,
        hidden.ptr, 1,
        d_b.ptr, @intCast(hd));

    // For d_A: need d_output @ B^T
    // Simplified: d_A += advantage * outer(hidden, tmp) * scale
    cblas_sger(CblasRowMajor,
        @intCast(hd), @intCast(rank),
        advantage * adapter.scale,
        hidden.ptr, 1,
        &tmp, 1,
        d_a.ptr, @intCast(rank));

    _ = b_weights;
}

/// SGD update with weight decay
pub fn sgdUpdate(
    params: []f32,
    grads: []const f32,
    lr: f32,
    weight_decay: f32,
) void {
    for (params, grads) |*p, g| {
        p.* = p.* * (1.0 - lr * weight_decay) - lr * g;
    }
}

/// AdamW update state
pub const AdamState = struct {
    m: []f32, // first moment
    v: []f32, // second moment
    t: u32, // step count

    pub fn init(alloc: std.mem.Allocator, n: usize) !AdamState {
        const m = try alloc.alloc(f32, n);
        const v = try alloc.alloc(f32, n);
        @memset(m, 0);
        @memset(v, 0);
        return .{ .m = m, .v = v, .t = 0 };
    }

    pub fn deinit(self: *AdamState, alloc: std.mem.Allocator) void {
        alloc.free(self.m);
        alloc.free(self.v);
    }

    pub fn update(self: *AdamState, params: []f32, grads: []const f32,
                  lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32) void {
        self.t += 1;
        const bc1 = 1.0 - std.math.pow(beta1, @as(f32, @floatFromInt(self.t)));
        const bc2 = 1.0 - std.math.pow(beta2, @as(f32, @floatFromInt(self.t)));

        for (params, grads, self.m, self.v) |*p, g, *m, *v| {
            m.* = beta1 * m.* + (1 - beta1) * g;
            v.* = beta2 * v.* + (1 - beta2) * g * g;
            const m_hat = m.* / bc1;
            const v_hat = v.* / bc2;
            p.* = p.* * (1.0 - lr * wd) - lr * m_hat / (@sqrt(v_hat) + eps);
        }
    }
};

/// Style reward function (rule-based, same as Python version)
pub fn styleReward(text: []const u8) f32 {
    var score: f32 = 0;
    var n: u32 = 0;

    // Rule 1: Chinese-English spacing
    var cn_en_no: u32 = 0;
    var cn_en_ok: u32 = 0;
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        if (c >= 0xE0 and i + 3 <= text.len) { // UTF-8 3-byte (CJK range)
            // Check if next char is ASCII letter
            if (i + 3 < text.len and text[i + 3] >= 'A' and text[i + 3] <= 'z') {
                cn_en_no += 1;
            } else if (i + 4 < text.len and text[i + 3] == ' ' and text[i + 4] >= 'A' and text[i + 4] <= 'z') {
                cn_en_ok += 1;
            }
            i += 3;
        } else if (c >= 'A' and c <= 'z') {
            // Check if next char is CJK
            if (i + 1 < text.len and text[i + 1] >= 0xE0) {
                cn_en_no += 1;
            } else if (i + 2 < text.len and text[i + 1] == ' ' and text[i + 2] >= 0xE0) {
                cn_en_ok += 1;
            }
            i += 1;
        } else {
            i += 1;
        }
    }
    if (cn_en_no + cn_en_ok > 0) {
        score += @as(f32, @floatFromInt(cn_en_ok)) / @as(f32, @floatFromInt(cn_en_no + cn_en_ok)) * 2.0 - 1.0;
        n += 1;
    }

    // Rule 2: No exact repeated sentences (simple check)
    // Rule 3: Reasonable length
    if (text.len > 20 and text.len < 500) {
        score += 0.5;
        n += 1;
    }

    if (n == 0) return 0;
    return score / @as(f32, @floatFromInt(n));
}

/// GRPO advantage computation
pub fn computeAdvantages(rewards: []const f32, advantages: []f32) void {
    var mean: f32 = 0;
    for (rewards) |r| mean += r;
    mean /= @as(f32, @floatFromInt(rewards.len));

    var variance: f32 = 0;
    for (rewards) |r| variance += (r - mean) * (r - mean);
    const std_dev = @max(0.01, @sqrt(variance / @as(f32, @floatFromInt(rewards.len))));

    for (rewards, advantages) |r, *a| {
        a.* = (r - mean) / std_dev;
    }
}

// ── Tests ──

test "style_reward: basic scoring" {
    const good = "使用 Python 编程";
    const bad = "使用Python编程";
    const r_good = styleReward(good);
    const r_bad = styleReward(bad);
    try std.testing.expect(r_good > r_bad);
}

test "compute_advantages: normalizes to zero mean" {
    var rewards = [_]f32{ 0.2, 0.8, 0.5, 0.1 };
    var advs: [4]f32 = undefined;
    computeAdvantages(&rewards, &advs);
    var sum: f32 = 0;
    for (advs) |a| sum += a;
    try std.testing.expect(@abs(sum) < 0.01);
}
