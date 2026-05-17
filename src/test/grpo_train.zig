// grpo_train.zig — v8: GRPO with KL-penalized logit bias that ACTUALLY trains
//
// Key fix vs v1-v7: the adapter is APPLIED during sampling AND has KL penalty.
//
// Architecture:
//   bias = (A^T @ hidden) @ B * scale    → [vocab_size]
//   modified_logits = base_logits + bias
//   token ~ softmax(modified_logits / temp)
//
// Why this is context-dependent (unlike v1's claim):
//   hidden state changes at EVERY position. After Chinese text, hidden encodes
//   "Chinese context" → bias pushes space token up. After English text, different bias.
//   A learns to PROJECT hidden into rank-space features, B maps those to vocab biases.
//
// Why v1-v5 collapsed:
//   No KL penalty → bias grows unbounded → one token dominates → collapse
//
// Fix: reward_effective = style_reward - β * per_token_KL
//   KL = log p_new(token) - log p_base(token)
//   This keeps the policy close to base model while improving style.
//
// Usage: zig build run-grpo -- <model.gguf>

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const gpu_layer_policy = @import("gpu_layer_policy");
const Engine = engine_mod.Engine;
const LlamaToken = engine_mod.LlamaToken;

fn fp(comptime fmt: []const u8, args: anytype) void {
    std.debug.print(fmt, args);
}

extern "c" fn cblas_sgemv(
    Order: c_int,
    TransA: c_int,
    M: c_int,
    N: c_int,
    alpha: f32,
    A: [*]const f32,
    lda: c_int,
    X: [*]const f32,
    incX: c_int,
    beta: f32,
    Y: [*]f32,
    incY: c_int,
) void;
extern "c" fn cblas_sger(
    Order: c_int,
    M: c_int,
    N: c_int,
    alpha: f32,
    X: [*]const f32,
    incX: c_int,
    Y: [*]const f32,
    incY: c_int,
    A: [*]f32,
    lda: c_int,
) void;
const CblasRowMajor: c_int = 101;
const CblasTrans: c_int = 112;

// ── Config ──
const N_ROLLOUTS: usize = 8;
const MAX_GEN: usize = 128;
const TEMPERATURE: f32 = 0.9;
const RANK: usize = 8;
const SCALE: f32 = 2.0;
const LR: f32 = 5e-5;
const N_EPOCHS: usize = 8;
const GRAD_CLIP: f32 = 0.5;
const KL_BETA: f32 = 0.5; // stronger KL penalty — conservative training

// ══════════════════════════════════════════════════════════════
// Style Reward v2 (additive, no ceiling)
// ══════════════════════════════════════════════════════════════
fn styleReward(text: []const u8) f32 {
    if (text.len < 10) return -3.0;
    var score: f32 = 0;
    var cn_en_good: u32 = 0;
    var cn_en_bad: u32 = 0;
    var i: usize = 0;
    while (i < text.len) {
        const ch = text[i];
        if (ch >= 0xE0 and i + 3 <= text.len) {
            if (i + 3 < text.len) {
                const next = text[i + 3];
                if (next >= 'A' and next <= 'z') cn_en_bad += 1 else if (next == ' ' and i + 4 < text.len and text[i + 4] >= 'A' and text[i + 4] <= 'z') cn_en_good += 1;
            }
            i += 3;
        } else if (ch >= 'A' and ch <= 'z') {
            if (i + 1 < text.len) {
                if (text[i + 1] >= 0xE0) cn_en_bad += 1 else if (text[i + 1] == ' ' and i + 2 < text.len and text[i + 2] >= 0xE0) cn_en_good += 1;
            }
            i += 1;
        } else i += 1;
    }
    score += @as(f32, @floatFromInt(cn_en_good)) * 0.3;
    score -= @as(f32, @floatFromInt(cn_en_bad)) * 0.5;
    if (cn_en_good > 0 and cn_en_bad == 0) score += 1.0;

    var has_cjk = false;
    var has_word = false;
    var wl: u32 = 0;
    for (text) |ch| {
        if (ch >= 0xE0) {
            has_cjk = true;
            wl = 0;
        } else if ((ch >= 'A' and ch <= 'Z') or (ch >= 'a' and ch <= 'z')) {
            wl += 1;
            if (wl >= 3) has_word = true;
        } else wl = 0;
    }
    if (has_cjk and has_word) score += 1.0 else score -= 0.5;

    var j: usize = 0;
    var cn_p: u32 = 0;
    while (j + 3 <= text.len) : (j += 1) {
        if (text[j] == 0xE3 and text[j + 1] == 0x80 and (text[j + 2] == 0x82 or text[j + 2] == 0x81)) cn_p += 1;
        if (text[j] == 0xEF and text[j + 1] == 0xBC) cn_p += 1;
    }
    if (cn_p >= 2) score += 0.5;

    if (text.len > 40) {
        var unique: u32 = 0;
        var total: u32 = 0;
        var k: usize = 0;
        while (k + 8 <= text.len) : (k += 4) {
            total += 1;
            var dup = false;
            var m: usize = 0;
            while (m < k) : (m += 4) {
                if (m + 8 <= text.len and std.mem.eql(u8, text[k .. k + 8], text[m .. m + 8])) {
                    dup = true;
                    break;
                }
            }
            if (!dup) unique += 1;
        }
        if (total > 0) {
            const div = @as(f32, @floatFromInt(unique)) / @as(f32, @floatFromInt(total));
            if (div < 0.3) score -= 3.0;
            if (div > 0.8) score += 0.5;
        }
    }
    const lf = @as(f32, @floatFromInt(text.len));
    if (lf > 50) score += 0.3;
    if (lf > 100) score += 0.3;
    if (lf > 200) score += 0.3;
    return score;
}

fn computeAdvantages(rewards: []const f32, advantages: []f32) void {
    var mean: f32 = 0;
    for (rewards) |r| mean += r;
    mean /= @as(f32, @floatFromInt(rewards.len));
    var variance: f32 = 0;
    for (rewards) |r| variance += (r - mean) * (r - mean);
    const sd = @max(@as(f32, 0.01), @sqrt(variance / @as(f32, @floatFromInt(rewards.len))));
    for (rewards, advantages) |r, *a| a.* = (r - mean) / sd;
}

fn sampleTemp(logits: []const f32, temp: f32, random: std.Random) LlamaToken {
    var mx: f32 = logits[0];
    for (logits[1..]) |v| if (v > mx) {
        mx = v;
    };
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(@as(f64, (v - mx) / temp));
    var u: f64 = random.float(f64) * sum;
    for (logits, 0..) |v, idx| {
        u -= @exp(@as(f64, (v - mx) / temp));
        if (u <= 0) return @intCast(idx);
    }
    return @intCast(logits.len - 1);
}

/// Compute log softmax for a single token position
fn logSoftmax(logits: []const f32, token: usize) f32 {
    var mx: f32 = logits[0];
    for (logits[1..]) |v| if (v > mx) {
        mx = v;
    };
    var lse: f64 = 0;
    for (logits) |v| lse += @exp(@as(f64, v - mx));
    return @as(f32, @floatCast(@as(f64, logits[token] - mx) - @log(lse)));
}

fn detokenize(vocab: *const c.llama_vocab, tokens: []const LlamaToken, buf: []u8) []const u8 {
    var pos: usize = 0;
    for (tokens) |tok| {
        const rem = buf.len - pos;
        if (rem < 8) break;
        const n = c.llama_token_to_piece(vocab, tok, @ptrCast(buf[pos..].ptr), @intCast(rem), 0, true);
        if (n > 0) pos += @intCast(n);
    }
    return buf[0..pos];
}

// ══════════════════════════════════════════════════════════════
// Logit Bias Adapter — APPLIED during sampling
//
// bias[vocab] = B^T @ (A^T @ hidden) * scale
// modified_logits = base_logits + bias
//
// This IS context-dependent: hidden changes at every position.
// KL penalty prevents collapse.
// ══════════════════════════════════════════════════════════════
const Adapter = struct {
    a: []f32, // [hd * rank]
    b: []f32, // [rank * vocab]
    d_a: []f32,
    d_b: []f32,
    hd: usize,
    vs: usize,
    rk: usize,
    scale: f32,
    tmp: [64]f32,
    bias: []f32, // scratch [vocab] for bias output

    m_a: []f32,
    v_a: []f32,
    m_b: []f32,
    v_b: []f32,
    t: u32,

    fn init(alloc: std.mem.Allocator, hd: usize, vs: usize, rk: usize, scale: f32) !Adapter {
        const a_sz = hd * rk;
        const b_sz = rk * vs;
        const a = try alloc.alloc(f32, a_sz);
        const b = try alloc.alloc(f32, b_sz);
        const da = try alloc.alloc(f32, a_sz);
        const db = try alloc.alloc(f32, b_sz);
        const ma = try alloc.alloc(f32, a_sz);
        const va = try alloc.alloc(f32, a_sz);
        const mb = try alloc.alloc(f32, b_sz);
        const vb = try alloc.alloc(f32, b_sz);
        const bias = try alloc.alloc(f32, vs);

        var rng = std.Random.DefaultPrng.init(42);
        const random = rng.random();
        for (a) |*v| v.* = (random.float(f32) - 0.5) * 0.01;
        @memset(b, 0); // B=0 → initial bias = 0 (no change)
        @memset(da, 0);
        @memset(db, 0);
        @memset(ma, 0);
        @memset(va, 0);
        @memset(mb, 0);
        @memset(vb, 0);

        return .{
            .a = a,
            .b = b,
            .d_a = da,
            .d_b = db,
            .hd = hd,
            .vs = vs,
            .rk = rk,
            .scale = scale,
            .tmp = [_]f32{0} ** 64,
            .bias = bias,
            .m_a = ma,
            .v_a = va,
            .m_b = mb,
            .v_b = vb,
            .t = 0,
        };
    }

    fn deinit(self: *Adapter, alloc: std.mem.Allocator) void {
        alloc.free(self.a);
        alloc.free(self.b);
        alloc.free(self.d_a);
        alloc.free(self.d_b);
        alloc.free(self.m_a);
        alloc.free(self.v_a);
        alloc.free(self.m_b);
        alloc.free(self.v_b);
        alloc.free(self.bias);
    }

    fn nParams(self: *const Adapter) usize {
        return self.hd * self.rk + self.rk * self.vs;
    }

    /// Compute bias and ADD to logits in-place. Returns bias for KL computation.
    fn applyBias(self: *Adapter, hidden: []const f32, logits: []f32) void {
        // tmp = A^T @ hidden → [rank]
        cblas_sgemv(CblasRowMajor, CblasTrans, @intCast(self.hd), @intCast(self.rk), 1.0, self.a.ptr, @intCast(self.rk), hidden.ptr, 1, 0.0, &self.tmp, 1);
        // bias = B^T @ tmp * scale → [vocab]
        cblas_sgemv(CblasRowMajor, CblasTrans, @intCast(self.rk), @intCast(self.vs), self.scale, self.b.ptr, @intCast(self.vs), &self.tmp, 1, 0.0, self.bias.ptr, 1);
        // logits += bias
        for (logits, self.bias) |*l, bi| l.* += bi;
    }

    /// Sparse REINFORCE gradient: only update B[:, token]
    fn accumGrad(self: *Adapter, hidden: []const f32, token: usize, advantage: f32) void {
        // tmp = A^T @ hidden (reuse from forward if available)
        cblas_sgemv(CblasRowMajor, CblasTrans, @intCast(self.hd), @intCast(self.rk), 1.0, self.a.ptr, @intCast(self.rk), hidden.ptr, 1, 0.0, &self.tmp, 1);
        // d_B[:, token] += advantage * scale * tmp
        for (0..self.rk) |ri| {
            self.d_b[ri * self.vs + token] += advantage * self.scale * self.tmp[ri];
        }
        // d_A += advantage * scale * outer(hidden, B[:, token])
        var b_col: [64]f32 = undefined;
        for (0..self.rk) |ri| b_col[ri] = self.b[ri * self.vs + token];
        cblas_sger(CblasRowMajor, @intCast(self.hd), @intCast(self.rk), advantage * self.scale, hidden.ptr, 1, &b_col, 1, self.d_a.ptr, @intCast(self.rk));
    }

    fn zeroGrad(self: *Adapter) void {
        @memset(self.d_a, 0);
        @memset(self.d_b, 0);
    }

    fn gradNorm(self: *const Adapter) f32 {
        var s: f64 = 0;
        for (self.d_a) |v| s += @as(f64, v) * @as(f64, v);
        for (self.d_b) |v| s += @as(f64, v) * @as(f64, v);
        return @floatCast(@sqrt(s));
    }

    fn biasNorm(self: *const Adapter) f32 {
        var s: f64 = 0;
        for (self.b) |v| s += @as(f64, v) * @as(f64, v);
        return @floatCast(@sqrt(s));
    }

    fn clipAndUpdate(self: *Adapter) void {
        const gn = self.gradNorm();
        if (gn > GRAD_CLIP) {
            const c2 = GRAD_CLIP / gn;
            for (self.d_a) |*v| v.* *= c2;
            for (self.d_b) |*v| v.* *= c2;
        }
        self.t += 1;
        const tf: f32 = @floatFromInt(self.t);
        const bc1 = 1.0 - std.math.pow(f32, 0.9, tf);
        const bc2 = 1.0 - std.math.pow(f32, 0.999, tf);
        adamStep(self.a, self.d_a, self.m_a, self.v_a, LR, bc1, bc2);
        adamStep(self.b, self.d_b, self.m_b, self.v_b, LR, bc1, bc2);
    }

    fn adamStep(p: []f32, g: []const f32, m: []f32, v: []f32, lr: f32, bc1: f32, bc2: f32) void {
        for (p, g, m, v) |*pi, gi, *mi, *vi| {
            mi.* = 0.9 * mi.* + 0.1 * gi;
            vi.* = 0.999 * vi.* + 0.001 * gi * gi;
            const mh = mi.* / bc1;
            const vh = vi.* / bc2;
            pi.* = pi.* * (1.0 - lr * 0.01) - lr * mh / (@sqrt(vh) + 1e-8);
        }
    }
};

// ══════════════════════════════════════════════════════════════
pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var args = try std.process.argsWithAllocator(alloc);
    defer args.deinit();
    _ = args.next();
    const model_path_raw = args.next() orelse {
        fp("Usage: zig-grpo-train <model.gguf>\n", .{});
        return;
    };
    const model_path = try alloc.dupeZ(u8, model_path_raw);
    defer alloc.free(model_path);

    const silent: c.ggml_log_callback = struct {
        fn f(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
    }.f;
    c.llama_log_set(silent, null);
    c.ggml_backend_load_all();

    fp("=" ** 70 ++ "\n", .{});
    fp("GRPO v8 — KL-penalized logit bias, APPLIED during sampling\n", .{});
    fp("=" ** 70 ++ "\n\n", .{});

    fp("Loading model: {s}\n", .{model_path});
    const n_ctx: u32 = 4096;
    const load_policy = gpu_layer_policy.defaultSelection(n_ctx);
    fp(
        "[grpo][load-policy] flash_attn={s}, n_gpu_layers={d}, n_ctx={d}\n",
        .{ engine_mod.FlashAttentionMode.auto.label(), load_policy.n_gpu_layers, load_policy.n_ctx },
    );
    var eng = try Engine.init(alloc, .{
        .model_path = model_path,
        .n_gpu_layers = load_policy.n_gpu_layers,
        .n_ctx = load_policy.n_ctx,
        .n_seq_max = @intCast(N_ROLLOUTS + 1),
        .flash_attn = .auto,
        .embeddings = true,
    });
    defer eng.deinit();

    const n_vocab: usize = @intCast(c.llama_vocab_n_tokens(eng.vocab));
    const n_embd: usize = eng.nEmbd();
    fp("  vocab={d}, hidden_dim={d}\n", .{ n_vocab, n_embd });

    var adapter = try Adapter.init(alloc, n_embd, n_vocab, RANK, SCALE);
    defer adapter.deinit(alloc);
    fp("  Adapter: A[{d}x{d}] + B[{d}x{d}] = {d} params ({d:.1} MB)\n", .{
        n_embd,                                               RANK, RANK, n_vocab, adapter.nParams(),
        @as(f64, @floatFromInt(adapter.nParams() * 4)) / 1e6,
    });
    fp("  KL_BETA={d:.2}, SCALE={d:.1}, LR={d}, TEMP={d:.1}\n\n", .{ KL_BETA, SCALE, LR, TEMPERATURE });

    const train_prompts = [_][]const u8{
        "Python和JavaScript有什么区别？请用中文回答",
        "什么是Machine Learning？和Deep Learning有什么关系？",
        "请解释REST API和GraphQL的优缺点",
        "Docker和Kubernetes在DevOps中扮演什么角色？",
        "TypeScript相比JavaScript有哪些优势？",
        "Git中的branch、merge、rebase分别是什么意思？",
        "Linux系统中grep、awk、sed这三个命令怎么用？",
        "React和Vue这两个前端framework有什么区别？",
        "什么是CI/CD？Jenkins和GitHub Actions哪个好？",
        "Rust的ownership和borrowing机制是怎么工作的？",
        "NoSQL和SQL数据库各自适合什么场景？",
        "解释HTTP、HTTPS、WebSocket这三种协议的区别",
    };
    const val_prompts = [_][]const u8{
        "用中文介绍TensorFlow和PyTorch的区别",
        "什么是Cloud Native？和传统部署有什么不同？",
        "解释OAuth 2.0的工作流程",
    };

    var rollout_hidden: [N_ROLLOUTS][]f32 = undefined;
    var rollout_tokens: [N_ROLLOUTS][MAX_GEN]LlamaToken = undefined;
    var rollout_len: [N_ROLLOUTS]usize = [_]usize{0} ** N_ROLLOUTS;
    var rollout_kl: [N_ROLLOUTS]f32 = [_]f32{0} ** N_ROLLOUTS; // per-rollout total KL
    for (0..N_ROLLOUTS) |r| rollout_hidden[r] = try alloc.alloc(f32, MAX_GEN * n_embd);
    defer for (0..N_ROLLOUTS) |r| alloc.free(rollout_hidden[r]);

    const logits_buf = try alloc.alloc(f32, n_vocab);
    defer alloc.free(logits_buf);
    var rng = std.Random.DefaultPrng.init(12345);

    // ── Helper: generate with adapter applied ──
    const GenResult = struct { text: []const u8, reward: f32 };
    _ = GenResult;

    // ══════════════════════════════════════════════════════════
    // Phase 0: Baseline (greedy, NO adapter)
    // ══════════════════════════════════════════════════════════
    fp("[Before] Greedy, no adapter:\n", .{});
    {
        var buf: [4096]u8 = undefined;
        for (val_prompts) |prompt| {
            eng.seqRemove(0);
            var tb: [512]LlamaToken = undefined;
            const toks = try eng.tokenizeInto(prompt, &tb, true);
            try eng.prefill(0, toks, 0);
            var gt: [256]LlamaToken = undefined;
            var ng: usize = 0;
            var tok = eng.sampleGreedy(-1);
            var pos: c.llama_pos = @intCast(toks.len);
            while (ng < 128) : (ng += 1) {
                if (c.llama_vocab_is_eog(eng.vocab, tok)) break;
                gt[ng] = tok;
                try eng.decodeOne(0, tok, pos);
                tok = eng.sampleGreedy(-1);
                pos += 1;
            }
            const text = detokenize(eng.vocab, gt[0..ng], &buf);
            fp("  rw={d:>6.2} \"{s}\"\n    → {s}\n", .{ styleReward(text), prompt, text[0..@min(text.len, 90)] });
        }
    }

    // ══════════════════════════════════════════════════════════
    // Training Loop
    // ══════════════════════════════════════════════════════════
    fp("\n[Training] {d} prompts x {d} epochs x {d} rollouts, KL_BETA={d:.2}\n", .{
        train_prompts.len, N_EPOCHS, N_ROLLOUTS, KL_BETA,
    });
    const t0 = std.time.nanoTimestamp();
    var step: u32 = 0;

    for (0..N_EPOCHS) |epoch| {
        var e_reward: f64 = 0;
        var e_kl: f64 = 0;
        var e_best: f64 = 0;
        var e_steps: u32 = 0;

        for (train_prompts) |prompt| {
            step += 1;
            for (0..N_ROLLOUTS) |s| eng.seqRemove(@intCast(s));

            var tb: [512]LlamaToken = undefined;
            const ptoks = try eng.tokenizeInto(prompt, &tb, true);
            try eng.prefill(0, ptoks, 0);
            const plen: c.llama_pos = @intCast(ptoks.len);
            for (1..N_ROLLOUTS) |r| eng.seqCopy(0, @intCast(r));

            // Reset KL accumulators
            for (0..N_ROLLOUTS) |r| rollout_kl[r] = 0;

            // ── Sample first token WITH adapter bias ──
            {
                const hidden = eng.getEmbeddings(-1);
                const base = c.llama_get_logits_ith(eng.ctx, -1);
                for (0..N_ROLLOUTS) |r| {
                    @memcpy(logits_buf, base[0..n_vocab]);
                    if (hidden) |h| {
                        @memcpy(rollout_hidden[r][0..n_embd], h);
                        adapter.applyBias(h, logits_buf); // ← APPLIED!
                    }
                    // Compute KL for this token
                    const tok = sampleTemp(logits_buf, TEMPERATURE, rng.random());
                    const lp_new = logSoftmax(logits_buf, @intCast(tok));
                    const lp_base = logSoftmax(base[0..n_vocab], @intCast(tok));
                    rollout_kl[r] += lp_new - lp_base;
                    rollout_tokens[r][0] = tok;
                    rollout_len[r] = 1;
                }
            }

            // ── Generate rest with adapter bias ──
            var done = [_]bool{false} ** N_ROLLOUTS;
            var gs: usize = 1;
            while (gs < MAX_GEN) : (gs += 1) {
                var entries: [N_ROLLOUTS]Engine.DecodeEntry = undefined;
                var na: usize = 0;
                for (0..N_ROLLOUTS) |r| {
                    if (done[r]) continue;
                    const last = rollout_tokens[r][rollout_len[r] - 1];
                    if (c.llama_vocab_is_eog(eng.vocab, last)) {
                        done[r] = true;
                        continue;
                    }
                    entries[na] = .{ .seq_id = @intCast(r), .token = last, .pos = plen + @as(c.llama_pos, @intCast(gs - 1)) };
                    na += 1;
                }
                if (na == 0) break;
                try eng.decodeBatchStep(entries[0..na]);

                var bi: c_int = 0;
                for (0..N_ROLLOUTS) |r| {
                    if (done[r]) continue;
                    const base = c.llama_get_logits_ith(eng.ctx, bi);
                    @memcpy(logits_buf, base[0..n_vocab]);

                    if (eng.getEmbeddings(bi)) |h| {
                        @memcpy(rollout_hidden[r][gs * n_embd .. (gs + 1) * n_embd], h);
                        adapter.applyBias(h, logits_buf); // ← APPLIED!
                    }
                    bi += 1;

                    const tok = sampleTemp(logits_buf, TEMPERATURE, rng.random());
                    const lp_new = logSoftmax(logits_buf, @intCast(tok));
                    const lp_base = logSoftmax(base[0..n_vocab], @intCast(tok));
                    rollout_kl[r] += lp_new - lp_base;
                    rollout_tokens[r][gs] = tok;
                    rollout_len[r] = gs + 1;
                }
            }

            // ── Score with KL-penalized reward ──
            var rewards: [N_ROLLOUTS]f32 = undefined;
            var raw_rewards: [N_ROLLOUTS]f32 = undefined;
            var advantages: [N_ROLLOUTS]f32 = undefined;
            var text_bufs: [N_ROLLOUTS][2048]u8 = undefined;
            var texts: [N_ROLLOUTS][]const u8 = undefined;
            var best_rw: f32 = -999;

            for (0..N_ROLLOUTS) |r| {
                texts[r] = detokenize(eng.vocab, rollout_tokens[r][0..rollout_len[r]], &text_bufs[r]);
                raw_rewards[r] = styleReward(texts[r]);
                const avg_kl = rollout_kl[r] / @as(f32, @floatFromInt(@max(rollout_len[r], 1)));
                rewards[r] = raw_rewards[r] - KL_BETA * avg_kl; // KL penalty!
                if (raw_rewards[r] > best_rw) best_rw = raw_rewards[r];
            }
            computeAdvantages(&rewards, &advantages);

            // ── Log ──
            fp("\n  [Step {d}] \"{s}\"\n", .{ step, prompt });
            for (0..N_ROLLOUTS) |r| {
                const show = @min(texts[r].len, 55);
                const avg_kl = rollout_kl[r] / @as(f32, @floatFromInt(@max(rollout_len[r], 1)));
                fp("    r{d}: [{d:>3} tok] rw={d:>6.1} kl={d:>5.2} adv={d:>5.1} \"{s}\"\n", .{
                    r, rollout_len[r], raw_rewards[r], avg_kl, advantages[r], texts[r][0..show],
                });
            }

            // ── Gradient ──
            adapter.zeroGrad();
            var gt: u32 = 0;
            for (0..N_ROLLOUTS) |r| {
                if (@abs(advantages[r]) < 0.01) continue;
                for (0..rollout_len[r]) |t| {
                    adapter.accumGrad(
                        rollout_hidden[r][t * n_embd .. (t + 1) * n_embd],
                        @intCast(rollout_tokens[r][t]),
                        advantages[r] / @as(f32, @floatFromInt(rollout_len[r])),
                    );
                    gt += 1;
                }
            }
            adapter.clipAndUpdate();

            var mean_kl: f64 = 0;
            for (0..N_ROLLOUTS) |r| mean_kl += rollout_kl[r] / @as(f64, @floatFromInt(@max(rollout_len[r], 1)));
            mean_kl /= N_ROLLOUTS;

            fp("    grad={d:.4} b_norm={d:.6} avg_kl={d:.3}\n", .{
                adapter.gradNorm(), adapter.biasNorm(), mean_kl,
            });

            var mr: f64 = 0;
            for (raw_rewards) |r| mr += r;
            e_reward += mr / N_ROLLOUTS;
            e_kl += mean_kl;
            e_best += best_rw;
            e_steps += 1;
        }

        const elapsed = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1e9;
        fp("\n  == Epoch {d}/{d}: avg_rw={d:.2} avg_kl={d:.3} best={d:.1} ({d:.0}s) ==\n", .{
            epoch + 1,                                   N_EPOCHS,
            e_reward / @as(f64, @floatFromInt(e_steps)), e_kl / @as(f64, @floatFromInt(e_steps)),
            e_best / @as(f64, @floatFromInt(e_steps)),   elapsed,
        });
    }

    // ══════════════════════════════════════════════════════════
    // After Training: generate with trained adapter
    // ══════════════════════════════════════════════════════════
    fp("\n[After] Greedy + trained adapter:\n", .{});
    {
        var buf: [4096]u8 = undefined;
        for (val_prompts) |prompt| {
            eng.seqRemove(0);
            var tb: [512]LlamaToken = undefined;
            const toks = try eng.tokenizeInto(prompt, &tb, true);
            try eng.prefill(0, toks, 0);
            var gt: [256]LlamaToken = undefined;
            var ng: usize = 0;
            var pos: c.llama_pos = @intCast(toks.len);

            // First token with bias
            if (eng.getEmbeddings(-1)) |h| {
                const base = c.llama_get_logits_ith(eng.ctx, -1);
                @memcpy(logits_buf, base[0..n_vocab]);
                adapter.applyBias(h, logits_buf);
                gt[0] = sampleTemp(logits_buf, 0.01, rng.random()); // near-greedy
            } else {
                gt[0] = eng.sampleGreedy(-1);
            }
            ng = 1;

            var tok = gt[0];
            while (ng < 128) {
                if (c.llama_vocab_is_eog(eng.vocab, tok)) break;
                try eng.decodeOne(0, tok, pos);
                pos += 1;
                if (eng.getEmbeddings(-1)) |h| {
                    const base = c.llama_get_logits_ith(eng.ctx, -1);
                    @memcpy(logits_buf, base[0..n_vocab]);
                    adapter.applyBias(h, logits_buf);
                    tok = sampleTemp(logits_buf, 0.01, rng.random());
                } else tok = eng.sampleGreedy(-1);
                gt[ng] = tok;
                ng += 1;
            }

            const text = detokenize(eng.vocab, gt[0..ng], &buf);
            fp("  rw={d:>6.2} \"{s}\"\n    → {s}\n", .{ styleReward(text), prompt, text[0..@min(text.len, 90)] });
        }
    }

    const total = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1e9;
    fp("\n" ++ "=" ** 70 ++ "\n", .{});
    fp("Done: {d:.0}s, {d} steps, adapter {d:.1} MB, b_norm={d:.6}\n", .{
        total, step, @as(f64, @floatFromInt(adapter.nParams() * 4)) / 1e6, adapter.biasNorm(),
    });
}
