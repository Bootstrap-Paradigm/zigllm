// backend_mlx.zig — MLX-C forward pass backend for SmolLM-135M-Instruct-4bit
//
// Lifted from the original monolithic main.zig. Uses mlx-c for the forward pass,
// tok_shim (llama.cpp) for tokenization, and minja for chat template rendering.

const std = @import("std");
const mlx_quant_evidence = @import("backend_mlx_quant_evidence.zig");

pub const quant_evidence = mlx_quant_evidence;
pub const algebra_quant_provider_witness = mlx_quant_evidence.providerWitness(.baseline);

/// Sampling / generation config for the MLX backend.
pub const Config = struct {
    model_path: ?[*:0]const u8 = null,
    temperature: f32 = 0,
    top_k: i32 = 40,
    top_p: f32 = 0.9,
    max_tokens: u32 = 256,
    seed: u32 = 42,
};

const c = @cImport({
    @cInclude("mlx/c/mlx.h");
});

// ============================================================================
// External C shim declarations
// ============================================================================

// Tokenizer (llama.cpp)
extern "c" fn tok_load(path: [*:0]const u8) ?*anyopaque;
extern "c" fn tok_free(handle: ?*anyopaque) void;
extern "c" fn tok_encode(
    handle: ?*anyopaque,
    text: [*:0]const u8,
    out_ids: [*]i32,
    max_ids: i32,
    add_special: c_int,
    parse_special: c_int,
) i32;
extern "c" fn tok_decode(
    handle: ?*anyopaque,
    ids: [*]const i32,
    n_ids: i32,
    unparse_special: c_int,
) ?[*:0]u8;
extern "c" fn tok_free_string(s: [*:0]u8) void;

// Minja (chat template)
extern "c" fn minja_render(template_src: [*:0]const u8, context_json: [*:0]const u8) ?[*:0]u8;
extern "c" fn minja_free(s: [*:0]u8) void;

// ============================================================================
// Hardcoded paths (T1)
// ============================================================================

const MODEL_PATH = "/Users/wangtz/.cache/huggingface/hub/models--mlx-community--SmolLM-135M-Instruct-4bit/snapshots/642e06afe3fab57fd6cc518637c471af0a569e1e/model.safetensors";
const GGUF_PATH = "/tmp/gguf/SmolLM-135M-Instruct.Q4_K_M.gguf";
const CHAT_TEMPLATE = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";
const EOS_TOKEN: i32 = 2;

// ============================================================================
// Model constants (SmolLM-135M-Instruct-4bit)
// ============================================================================

const HIDDEN: c_int = 576;
const N_HEADS: c_int = 9;
const N_KV_HEADS: c_int = 3;
const HEAD_DIM: c_int = 64;
const N_LAYERS: c_int = 30;
const GROUP_SIZE: c_int = mlx_quant_evidence.mlx_affine_group_size_c;
const BITS: c_int = mlx_quant_evidence.mlx_affine_bits_c;
const VOCAB: c_int = 49152;
const ROPE_THETA: f32 = 10000.0;

// ============================================================================
// MLX array wrapper
// ============================================================================

const Arr = struct {
    a: c.mlx_array,
    pub fn new() Arr {
        return .{ .a = c.mlx_array_new() };
    }
    pub fn deinit(self: *Arr) void {
        _ = c.mlx_array_free(self.a);
    }
    pub fn dim(self: Arr, axis: c_int) c_int {
        return c.mlx_array_dim(self.a, axis);
    }
};

fn opt_int(v: c_int) c.mlx_optional_int {
    return .{ .value = v, .has_value = true };
}

const stream_t = c.mlx_stream;

// ============================================================================
// Layer weights (pre-fetched, avoids per-forward map lookups)
// ============================================================================

const LayerW = struct {
    input_norm: c.mlx_array,
    post_norm: c.mlx_array,
    q_w: c.mlx_array,
    q_s: c.mlx_array,
    q_b: c.mlx_array,
    k_w: c.mlx_array,
    k_s: c.mlx_array,
    k_b: c.mlx_array,
    v_w: c.mlx_array,
    v_s: c.mlx_array,
    v_b: c.mlx_array,
    o_w: c.mlx_array,
    o_s: c.mlx_array,
    o_b: c.mlx_array,
    g_w: c.mlx_array,
    g_s: c.mlx_array,
    g_b: c.mlx_array,
    u_w: c.mlx_array,
    u_s: c.mlx_array,
    u_b: c.mlx_array,
    d_w: c.mlx_array,
    d_s: c.mlx_array,
    d_b: c.mlx_array,
};

// ============================================================================
// KV cache
// ============================================================================

const KVCache = struct {
    keys: [N_LAYERS]c.mlx_array,
    values: [N_LAYERS]c.mlx_array,
    offset: c_int,

    pub fn init() KVCache {
        var self: KVCache = undefined;
        var i: usize = 0;
        while (i < N_LAYERS) : (i += 1) {
            self.keys[i] = c.mlx_array_new();
            self.values[i] = c.mlx_array_new();
        }
        self.offset = 0;
        return self;
    }
    pub fn deinit(self: *KVCache) void {
        var i: usize = 0;
        while (i < N_LAYERS) : (i += 1) {
            _ = c.mlx_array_free(self.keys[i]);
            _ = c.mlx_array_free(self.values[i]);
        }
    }
};

// ============================================================================
// Model: holds all weights, provides forward + generate
// ============================================================================

const Model = struct {
    layers: [N_LAYERS]LayerW,
    embed_dq: Arr, // dequantized embedding [vocab, hidden]
    embed_T: Arr, // transposed embedding [hidden, vocab] for lm_head
    final_norm_w: c.mlx_array,
    stream: stream_t,

    pub fn deinit(self: *Model) void {
        var i: usize = 0;
        while (i < N_LAYERS) : (i += 1) {
            free_layer(&self.layers[i]);
        }
        self.embed_dq.deinit();
        self.embed_T.deinit();
        _ = c.mlx_array_free(self.final_norm_w);
        _ = c.mlx_stream_free(self.stream);
    }
};

// ============================================================================
// Helper functions
// ============================================================================

fn rms_norm(out: *Arr, x: Arr, wt: c.mlx_array, eps: f32, s: stream_t) void {
    var sq = Arr.new();
    defer sq.deinit();
    var x_sq = Arr.new();
    defer x_sq.deinit();
    _ = c.mlx_square(&x_sq.a, x.a, s);

    var axis: c_int = -1;
    _ = c.mlx_mean_axes(&sq.a, x_sq.a, &axis, 1, true, s);

    var sq_plus = Arr.new();
    defer sq_plus.deinit();
    const eps_a = c.mlx_array_new_float(eps);
    defer _ = c.mlx_array_free(eps_a);
    _ = c.mlx_add(&sq_plus.a, sq.a, eps_a, s);

    var rsq = Arr.new();
    defer rsq.deinit();
    _ = c.mlx_rsqrt(&rsq.a, sq_plus.a, s);

    var normed = Arr.new();
    defer normed.deinit();
    _ = c.mlx_multiply(&normed.a, x.a, rsq.a, s);

    _ = c.mlx_multiply(&out.a, normed.a, wt, s);
}

fn qmm(out: *Arr, x: Arr, wt: c.mlx_array, scales: c.mlx_array, biases: c.mlx_array, gs: c_int, bits: c_int, s: stream_t) void {
    _ = c.mlx_quantized_matmul(
        &out.a,
        x.a,
        wt,
        scales,
        biases,
        true,
        opt_int(gs),
        opt_int(bits),
        mlx_quant_evidence.mlx_affine_scheme_name.ptr,
        s,
    );
}

fn fetch(map: *c.mlx_map_string_to_array, key: []const u8) c.mlx_array {
    var arr = c.mlx_array_new();
    var key_buf: [256]u8 = undefined;
    std.mem.copyForwards(u8, &key_buf, key);
    key_buf[key.len] = 0;
    _ = c.mlx_map_string_to_array_get(&arr, map.*, &key_buf);
    return arr;
}

fn load_layer(map: *c.mlx_map_string_to_array, layer: u32) LayerW {
    var buf: [256]u8 = undefined;
    const pfx = std.fmt.bufPrint(&buf, "model.layers.{d}", .{layer}) catch unreachable;

    const make = struct {
        fn f(m: *c.mlx_map_string_to_array, prefix: []const u8, suffix: []const u8) c.mlx_array {
            var b: [256]u8 = undefined;
            const name = std.fmt.bufPrint(&b, "{s}{s}", .{ prefix, suffix }) catch unreachable;
            return fetch(m, name);
        }
    }.f;

    return .{
        .input_norm = make(map, pfx, ".input_layernorm.weight"),
        .post_norm = make(map, pfx, ".post_attention_layernorm.weight"),
        .q_w = make(map, pfx, ".self_attn.q_proj.weight"),
        .q_s = make(map, pfx, ".self_attn.q_proj.scales"),
        .q_b = make(map, pfx, ".self_attn.q_proj.biases"),
        .k_w = make(map, pfx, ".self_attn.k_proj.weight"),
        .k_s = make(map, pfx, ".self_attn.k_proj.scales"),
        .k_b = make(map, pfx, ".self_attn.k_proj.biases"),
        .v_w = make(map, pfx, ".self_attn.v_proj.weight"),
        .v_s = make(map, pfx, ".self_attn.v_proj.scales"),
        .v_b = make(map, pfx, ".self_attn.v_proj.biases"),
        .o_w = make(map, pfx, ".self_attn.o_proj.weight"),
        .o_s = make(map, pfx, ".self_attn.o_proj.scales"),
        .o_b = make(map, pfx, ".self_attn.o_proj.biases"),
        .g_w = make(map, pfx, ".mlp.gate_proj.weight"),
        .g_s = make(map, pfx, ".mlp.gate_proj.scales"),
        .g_b = make(map, pfx, ".mlp.gate_proj.biases"),
        .u_w = make(map, pfx, ".mlp.up_proj.weight"),
        .u_s = make(map, pfx, ".mlp.up_proj.scales"),
        .u_b = make(map, pfx, ".mlp.up_proj.biases"),
        .d_w = make(map, pfx, ".mlp.down_proj.weight"),
        .d_s = make(map, pfx, ".mlp.down_proj.scales"),
        .d_b = make(map, pfx, ".mlp.down_proj.biases"),
    };
}

fn free_layer(l: *LayerW) void {
    _ = c.mlx_array_free(l.input_norm);
    _ = c.mlx_array_free(l.post_norm);
    _ = c.mlx_array_free(l.q_w);
    _ = c.mlx_array_free(l.q_s);
    _ = c.mlx_array_free(l.q_b);
    _ = c.mlx_array_free(l.k_w);
    _ = c.mlx_array_free(l.k_s);
    _ = c.mlx_array_free(l.k_b);
    _ = c.mlx_array_free(l.v_w);
    _ = c.mlx_array_free(l.v_s);
    _ = c.mlx_array_free(l.v_b);
    _ = c.mlx_array_free(l.o_w);
    _ = c.mlx_array_free(l.o_s);
    _ = c.mlx_array_free(l.o_b);
    _ = c.mlx_array_free(l.g_w);
    _ = c.mlx_array_free(l.g_s);
    _ = c.mlx_array_free(l.g_b);
    _ = c.mlx_array_free(l.u_w);
    _ = c.mlx_array_free(l.u_s);
    _ = c.mlx_array_free(l.u_b);
    _ = c.mlx_array_free(l.d_w);
    _ = c.mlx_array_free(l.d_s);
    _ = c.mlx_array_free(l.d_b);
}

// ============================================================================
// Forward pass: token IDs -> hidden states (with KV cache + RoPE)
// ============================================================================

fn forward_pass(
    layers: []const LayerW,
    embed_table: c.mlx_array,
    input_ids: c.mlx_array,
    cache: *KVCache,
    offset: c_int,
    s: stream_t,
) Arr {
    // 1. embedding lookup
    var x = Arr.new();
    _ = c.mlx_take_axis(&x.a, embed_table, input_ids, 0, s);

    const L_new = c.mlx_array_dim(input_ids, 1);

    // Build causal mask for prefill (L_new > 1).
    // CRITICAL: Use fp16 to avoid promoting attention path to fp32 (3x slowdown).
    // For decode (L_new == 1), skip mask entirely — SDPA handles it.
    var mask_arr = Arr.new();
    defer mask_arr.deinit();
    var mask_heap: ?[]f16 = null;
    defer if (mask_heap) |m| std.heap.page_allocator.free(m);
    if (L_new > 1) {
        const rows: usize = @intCast(L_new);
        const cols: usize = @intCast(offset + L_new);
        const neg_inf_f16: f16 = -std.math.inf(f16);
        const data = std.heap.page_allocator.alloc(f16, rows * cols) catch unreachable;
        mask_heap = data;
        var ii: usize = 0;
        while (ii < rows) : (ii += 1) {
            var jj: usize = 0;
            while (jj < cols) : (jj += 1) {
                const i_abs: isize = @as(isize, @intCast(ii)) + @as(isize, @intCast(offset));
                data[ii * cols + jj] = if (@as(isize, @intCast(jj)) <= i_abs) 0.0 else neg_inf_f16;
            }
        }
        var mshape = [_]c_int{ @intCast(rows), @intCast(cols) };
        _ = c.mlx_array_free(mask_arr.a);
        mask_arr.a = c.mlx_array_new_data(@ptrCast(data.ptr), &mshape, 2, c.MLX_FLOAT16);
    }

    var layer_idx: usize = 0;
    while (layer_idx < @as(usize, @intCast(N_LAYERS))) : (layer_idx += 1) {
        const lw = layers[layer_idx];

        // input layer norm
        var x_n = Arr.new();
        defer x_n.deinit();
        rms_norm(&x_n, x, lw.input_norm, 1e-5, s);

        // q, k, v projections
        var q = Arr.new();
        defer q.deinit();
        var k = Arr.new();
        defer k.deinit();
        var v = Arr.new();
        defer v.deinit();
        qmm(&q, x_n, lw.q_w, lw.q_s, lw.q_b, GROUP_SIZE, BITS, s);
        qmm(&k, x_n, lw.k_w, lw.k_s, lw.k_b, GROUP_SIZE, BITS, s);
        qmm(&v, x_n, lw.v_w, lw.v_s, lw.v_b, GROUP_SIZE, BITS, s);

        const B = q.dim(0);
        const L = q.dim(1);

        // Reshape / transpose to [B, n_heads, L, head_dim]
        var q_shape = [_]c_int{ B, L, N_HEADS, HEAD_DIM };
        var k_shape = [_]c_int{ B, L, N_KV_HEADS, HEAD_DIM };
        var perm = [_]c_int{ 0, 2, 1, 3 };

        var q_r = Arr.new();
        defer q_r.deinit();
        _ = c.mlx_reshape(&q_r.a, q.a, &q_shape, 4, s);
        var q_t = Arr.new();
        defer q_t.deinit();
        _ = c.mlx_transpose_axes(&q_t.a, q_r.a, &perm, 4, s);

        var k_r = Arr.new();
        defer k_r.deinit();
        _ = c.mlx_reshape(&k_r.a, k.a, &k_shape, 4, s);
        var k_t = Arr.new();
        defer k_t.deinit();
        _ = c.mlx_transpose_axes(&k_t.a, k_r.a, &perm, 4, s);

        var v_r = Arr.new();
        defer v_r.deinit();
        _ = c.mlx_reshape(&v_r.a, v.a, &k_shape, 4, s);
        var v_t = Arr.new();
        defer v_t.deinit();
        _ = c.mlx_transpose_axes(&v_t.a, v_r.a, &perm, 4, s);

        // RoPE on q and k
        var q_rope = Arr.new();
        defer q_rope.deinit();
        var k_rope = Arr.new();
        defer k_rope.deinit();
        {
            const null_freqs = c.mlx_array_new();
            defer _ = c.mlx_array_free(null_freqs);
            _ = c.mlx_fast_rope(
                &q_rope.a,
                q_t.a,
                HEAD_DIM,
                false,
                .{ .value = ROPE_THETA, .has_value = true },
                1.0,
                offset,
                null_freqs,
                s,
            );
            _ = c.mlx_fast_rope(
                &k_rope.a,
                k_t.a,
                HEAD_DIM,
                false,
                .{ .value = ROPE_THETA, .has_value = true },
                1.0,
                offset,
                null_freqs,
                s,
            );
        }

        // Append to KV cache via concatenate
        var k_full = Arr.new();
        defer k_full.deinit();
        var v_full = Arr.new();
        defer v_full.deinit();
        if (offset == 0) {
            _ = c.mlx_array_set(&k_full.a, k_rope.a);
            _ = c.mlx_array_set(&v_full.a, v_t.a);
        } else {
            const vec_k = c.mlx_vector_array_new();
            defer _ = c.mlx_vector_array_free(vec_k);
            _ = c.mlx_vector_array_append_value(vec_k, cache.keys[layer_idx]);
            _ = c.mlx_vector_array_append_value(vec_k, k_rope.a);
            _ = c.mlx_concatenate_axis(&k_full.a, vec_k, 2, s);

            const vec_v = c.mlx_vector_array_new();
            defer _ = c.mlx_vector_array_free(vec_v);
            _ = c.mlx_vector_array_append_value(vec_v, cache.values[layer_idx]);
            _ = c.mlx_vector_array_append_value(vec_v, v_t.a);
            _ = c.mlx_concatenate_axis(&v_full.a, vec_v, 2, s);
        }

        _ = c.mlx_array_set(&cache.keys[layer_idx], k_full.a);
        _ = c.mlx_array_set(&cache.values[layer_idx], v_full.a);

        // Attention via mlx_fast_scaled_dot_product_attention
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));

        var attn_out = Arr.new();
        defer attn_out.deinit();
        if (L_new > 1) {
            const null_sinks = c.mlx_array_new();
            defer _ = c.mlx_array_free(null_sinks);
            _ = c.mlx_fast_scaled_dot_product_attention(
                &attn_out.a,
                q_rope.a,
                k_full.a,
                v_full.a,
                scale,
                "array",
                mask_arr.a,
                null_sinks,
                s,
            );
        } else {
            const null_mask = c.mlx_array_new();
            defer _ = c.mlx_array_free(null_mask);
            const null_sinks = c.mlx_array_new();
            defer _ = c.mlx_array_free(null_sinks);
            _ = c.mlx_fast_scaled_dot_product_attention(
                &attn_out.a,
                q_rope.a,
                k_full.a,
                v_full.a,
                scale,
                "",
                null_mask,
                null_sinks,
                s,
            );
        }

        // attn_out: [B, n_heads, L, head_dim] -> [B, L, hidden]
        var perm_back = [_]c_int{ 0, 2, 1, 3 };
        var attn_t2 = Arr.new();
        defer attn_t2.deinit();
        _ = c.mlx_transpose_axes(&attn_t2.a, attn_out.a, &perm_back, 4, s);

        var out_shape = [_]c_int{ B, L, HIDDEN };
        var attn_flat = Arr.new();
        defer attn_flat.deinit();
        _ = c.mlx_reshape(&attn_flat.a, attn_t2.a, &out_shape, 3, s);

        // o_proj
        var o_out = Arr.new();
        defer o_out.deinit();
        qmm(&o_out, attn_flat, lw.o_w, lw.o_s, lw.o_b, GROUP_SIZE, BITS, s);

        // residual
        var x2 = Arr.new();
        _ = c.mlx_add(&x2.a, x.a, o_out.a, s);
        x.deinit();
        x = x2;

        // post norm
        var x_n2 = Arr.new();
        defer x_n2.deinit();
        rms_norm(&x_n2, x, lw.post_norm, 1e-5, s);

        // MLP: SwiGLU
        var gate = Arr.new();
        defer gate.deinit();
        var up = Arr.new();
        defer up.deinit();
        qmm(&gate, x_n2, lw.g_w, lw.g_s, lw.g_b, GROUP_SIZE, BITS, s);
        qmm(&up, x_n2, lw.u_w, lw.u_s, lw.u_b, GROUP_SIZE, BITS, s);

        var sig = Arr.new();
        defer sig.deinit();
        _ = c.mlx_sigmoid(&sig.a, gate.a, s);
        var silu = Arr.new();
        defer silu.deinit();
        _ = c.mlx_multiply(&silu.a, sig.a, gate.a, s);
        var gated = Arr.new();
        defer gated.deinit();
        _ = c.mlx_multiply(&gated.a, silu.a, up.a, s);

        var down = Arr.new();
        defer down.deinit();
        qmm(&down, gated, lw.d_w, lw.d_s, lw.d_b, GROUP_SIZE, BITS, s);

        var x3 = Arr.new();
        _ = c.mlx_add(&x3.a, x.a, down.a, s);
        x.deinit();
        x = x3;
    }

    return x;
}

// ============================================================================
// logits_from_hidden: final norm + lm_head matmul
// ============================================================================

fn logits_last_pos(h: Arr, model: *const Model, seq_len: c_int) Arr {
    const s = model.stream;

    var h_norm = Arr.new();
    defer h_norm.deinit();
    rms_norm(&h_norm, h, model.final_norm_w, 1e-5, s);

    var h_last = Arr.new();
    defer h_last.deinit();
    if (seq_len > 1) {
        var start = [_]c_int{ 0, seq_len - 1, 0 };
        var stop = [_]c_int{ 1, seq_len, HIDDEN };
        var step = [_]c_int{ 1, 1, 1 };
        _ = c.mlx_slice(&h_last.a, h_norm.a, &start, 3, &stop, 3, &step, 3, s);
    } else {
        _ = c.mlx_array_set(&h_last.a, h_norm.a);
    }

    var logits = Arr.new();
    _ = c.mlx_matmul(&logits.a, h_last.a, model.embed_T.a, s);
    return logits;
}

// ============================================================================
// argmax on logits [1, 1, vocab] -> i32 token ID
// ============================================================================

fn argmax_token(logits: Arr, s: stream_t) i32 {
    const axis: c_int = -1;
    var am = Arr.new();
    defer am.deinit();
    _ = c.mlx_argmax_axis(&am.a, logits.a, axis, false, s);
    var am32 = Arr.new();
    defer am32.deinit();
    _ = c.mlx_astype(&am32.a, am.a, c.MLX_INT32, s);
    _ = c.mlx_array_eval(am32.a);
    const ptr = c.mlx_array_data_int32(am32.a);
    return ptr[0];
}

// ============================================================================
// Load model from safetensors
// ============================================================================

fn load_model() !Model {
    const cpu_stream = c.mlx_default_cpu_stream_new();
    defer _ = c.mlx_stream_free(cpu_stream);
    const stream = c.mlx_default_gpu_stream_new();

    var weights = c.mlx_map_string_to_array_new();
    defer _ = c.mlx_map_string_to_array_free(weights);
    var metadata = c.mlx_map_string_to_string_new();
    defer _ = c.mlx_map_string_to_string_free(metadata);

    if (c.mlx_load_safetensors(&weights, &metadata, MODEL_PATH, cpu_stream) != 0) {
        return error.ModelLoadFailed;
    }

    // Eval all weights
    const iter = c.mlx_map_string_to_array_iterator_new(weights);
    defer _ = c.mlx_map_string_to_array_iterator_free(iter);
    var key_ptr: [*c]const u8 = null;
    var arr_iter = c.mlx_array_new();
    defer _ = c.mlx_array_free(arr_iter);
    while (c.mlx_map_string_to_array_iterator_next(&key_ptr, &arr_iter, iter) == 0) {
        _ = c.mlx_array_eval(arr_iter);
    }

    // Dequantize embedding table
    const embed_w = fetch(&weights, "model.embed_tokens.weight");
    const embed_s = fetch(&weights, "model.embed_tokens.scales");
    const embed_b = fetch(&weights, "model.embed_tokens.biases");
    defer _ = c.mlx_array_free(embed_w);
    defer _ = c.mlx_array_free(embed_s);
    defer _ = c.mlx_array_free(embed_b);

    var embed_dq = Arr.new();
    const no_global_scale = c.mlx_array_new();
    defer _ = c.mlx_array_free(no_global_scale);
    const no_dtype: c.mlx_optional_dtype = .{ .value = c.MLX_FLOAT16, .has_value = false };
    _ = c.mlx_dequantize(
        &embed_dq.a,
        embed_w,
        embed_s,
        embed_b,
        opt_int(GROUP_SIZE),
        opt_int(BITS),
        mlx_quant_evidence.mlx_affine_scheme_name.ptr,
        no_global_scale,
        no_dtype,
        stream,
    );
    _ = c.mlx_array_eval(embed_dq.a);

    // Pre-transposed embedding for lm_head
    var perm_e = [_]c_int{ 1, 0 };
    var embed_T = Arr.new();
    _ = c.mlx_transpose_axes(&embed_T.a, embed_dq.a, &perm_e, 2, stream);
    _ = c.mlx_array_eval(embed_T.a);

    // Load layer weights
    var layers: [N_LAYERS]LayerW = undefined;
    {
        var i: u32 = 0;
        while (i < N_LAYERS) : (i += 1) {
            layers[i] = load_layer(&weights, i);
        }
    }

    const final_norm_w = fetch(&weights, "model.norm.weight");

    return Model{
        .layers = layers,
        .embed_dq = embed_dq,
        .embed_T = embed_T,
        .final_norm_w = final_norm_w,
        .stream = stream,
    };
}

// ============================================================================
// Public interface: init / deinit / chat
// ============================================================================

const Self = @This();

model: Model,
tok_handle: *anyopaque,
cache: KVCache,

pub fn providerWitness() *const mlx_quant_evidence.ProviderWitness {
    return algebra_quant_provider_witness;
}

pub fn witnessLine(writer: anytype) !void {
    try mlx_quant_evidence.writeProviderWitnessLine(writer, algebra_quant_provider_witness);
}

pub fn init(config: Config) !Self {
    _ = config; // mlx backend ignores most config (hardcoded model paths for now)
    const tok_handle = tok_load(GGUF_PATH) orelse return error.TokenizerLoadFailed;
    var model = load_model() catch return error.ModelLoadFailed;
    _ = &model;
    return .{
        .model = model,
        .tok_handle = tok_handle,
        .cache = KVCache.init(),
    };
}

pub fn deinit(self: *Self) void {
    self.cache.deinit();
    self.model.deinit();
    tok_free(self.tok_handle);
}

pub fn chat(self: *Self, user_message: []const u8, config: Config) !void {
    const max_tokens = config.max_tokens;
    const stdout_file = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    // Build JSON context for minja
    var json_buf: [4096]u8 = undefined;
    var json_stream = std.io.fixedBufferStream(&json_buf);
    const json_writer = json_stream.writer();
    try json_writer.writeAll("{\"messages\":[{\"role\":\"user\",\"content\":\"");
    for (user_message) |ch| {
        switch (ch) {
            '"' => try json_writer.writeAll("\\\""),
            '\\' => try json_writer.writeAll("\\\\"),
            '\n' => try json_writer.writeAll("\\n"),
            '\t' => try json_writer.writeAll("\\t"),
            else => try json_writer.writeByte(ch),
        }
    }
    try json_writer.writeAll("\"}],\"add_generation_prompt\":true}");
    const json_len = json_stream.pos;
    json_buf[json_len] = 0;
    const json_z: [*:0]const u8 = @ptrCast(&json_buf);

    const rendered_ptr = minja_render(CHAT_TEMPLATE, json_z) orelse return error.TemplateRenderFailed;
    defer minja_free(rendered_ptr);

    const rendered_len = std.mem.len(rendered_ptr);
    const rendered_slice = rendered_ptr[0..rendered_len];

    if (rendered_len >= 6 and std.mem.eql(u8, rendered_slice[0..6], "ERROR:")) {
        _ = stdout_file.write(rendered_slice) catch 0;
        _ = stdout_file.write("\n") catch 0;
        return error.TemplateRenderFailed;
    }

    // Tokenize — need null-terminated copy
    var alloc_buf: [8192]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&alloc_buf);
    const alloc = fba.allocator();
    const rendered_z = alloc.dupeZ(u8, rendered_slice) catch return error.PromptTooLong;

    var ids_buf: [1024]i32 = undefined;
    const n_tokens = tok_encode(
        self.tok_handle,
        rendered_z.ptr,
        &ids_buf,
        @intCast(ids_buf.len),
        0, // add_special = false
        1, // parse_special = true
    );
    if (n_tokens <= 0) return error.TokenizationFailed;

    // Prefill
    const prompt_len: c_int = @intCast(n_tokens);
    var prompt_shape = [_]c_int{ 1, prompt_len };
    const prompt_ids = c.mlx_array_new_data(@ptrCast(&ids_buf), &prompt_shape, 2, c.MLX_INT32);
    defer _ = c.mlx_array_free(prompt_ids);

    var h = forward_pass(self.model.layers[0..], self.model.embed_dq.a, prompt_ids, &self.cache, 0, self.model.stream);
    var logits = logits_last_pos(h, &self.model, prompt_len);
    h.deinit();
    _ = c.mlx_array_eval(logits.a);
    self.cache.offset += prompt_len;

    var next_tok = argmax_token(logits, self.model.stream);
    logits.deinit();

    // Decode loop
    var gen_count: u32 = 0;
    while (gen_count < max_tokens) : (gen_count += 1) {
        if (next_tok == EOS_TOKEN) break;

        const tok_str = tok_decode(self.tok_handle, @ptrCast(&next_tok), 1, 0);
        if (tok_str) |s| {
            const slen = std.mem.len(s);
            _ = stdout_file.write(s[0..slen]) catch 0;
            tok_free_string(s);
        }

        var in_shape = [_]c_int{ 1, 1 };
        const in_ids = c.mlx_array_new_data(@ptrCast(&next_tok), &in_shape, 2, c.MLX_INT32);
        defer _ = c.mlx_array_free(in_ids);

        var h2 = forward_pass(self.model.layers[0..], self.model.embed_dq.a, in_ids, &self.cache, self.cache.offset, self.model.stream);
        var lo = logits_last_pos(h2, &self.model, 1);
        h2.deinit();
        _ = c.mlx_array_eval(lo.a);
        self.cache.offset += 1;

        next_tok = argmax_token(lo, self.model.stream);
        lo.deinit();
    }

    _ = stdout_file.write("\n") catch 0;
}
