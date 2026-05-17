// eagle_gpu.zig — GPU-accelerated EAGLE forward pass via mlx-c.
//
// Drop-in replacement for the CPU cblas_sgemv forward in eagle.zig.
// All weight storage, KV cache, and computation run on the Metal GPU via MLX.
//
// Usage from eagle.zig:
//   1. At init: EagleGpu.init(alloc, eagle_path) loads weights onto GPU
//   2. Per cycle: fcForward(hidden_states) → initial hidden
//   3. Per draft step: forward(hidden, token_emb, pos) → draft token
//   4. Per cycle: resetKV() clears KV cache
//
// Expected speedup: ~50x over CPU (from ~47ms to ~1ms per forward step).

const std = @import("std");
const c_mod = @import("c");
const llama_c = c_mod.c;
const engine_mod = @import("engine");
const LlamaToken = engine_mod.LlamaToken;

// ============================================================================
// mlx-c bindings
// ============================================================================

const c = @cImport({
    @cInclude("mlx/c/mlx.h");
});

// ============================================================================
// Convenience wrapper (same pattern as backend_mlx.zig)
// ============================================================================

const Arr = struct {
    a: c.mlx_array,

    fn new() Arr {
        return .{ .a = c.mlx_array_new() };
    }
    fn deinit(self: *Arr) void {
        _ = c.mlx_array_free(self.a);
    }
    fn dim(self: Arr, axis: c_int) c_int {
        return c.mlx_array_dim(self.a, axis);
    }
    fn set(self: *Arr, src: c.mlx_array) void {
        _ = c.mlx_array_set(&self.a, src);
    }
};

// ============================================================================
// MLX helper functions
// ============================================================================

/// RMS norm via mlx ops: out = x / sqrt(mean(x^2) + eps) * weight
fn rmsNorm(out: *Arr, x: c.mlx_array, weight: c.mlx_array, eps: f32, s: c.mlx_stream) void {
    _ = c.mlx_fast_rms_norm(&out.a, x, weight, eps, s);
}

/// SiLU activation: silu(x) = x * sigmoid(x)
fn siluOp(out: *Arr, x: c.mlx_array, s: c.mlx_stream) void {
    var sig = Arr.new();
    defer sig.deinit();
    _ = c.mlx_sigmoid(&sig.a, x, s);
    _ = c.mlx_multiply(&out.a, sig.a, x, s);
}

// ============================================================================
// EagleGpu — GPU-accelerated EAGLE head
// ============================================================================

pub const EagleGpu = struct {
    alloc: std.mem.Allocator,
    stream: c.mlx_stream,

    // Model dimensions
    hidden_dim: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    inter_dim: c_int,
    draft_vocab: c_int,

    // Weights (all mlx arrays on GPU)
    fc_w: c.mlx_array, // [hidden_dim, 3*hidden_dim]
    hidden_norm_w: c.mlx_array, // [hidden_dim]
    input_layernorm_w: c.mlx_array, // [hidden_dim]
    q_proj_w: c.mlx_array, // [n_heads*head_dim, 2*hidden_dim]
    k_proj_w: c.mlx_array, // [n_kv_heads*head_dim, 2*hidden_dim]
    v_proj_w: c.mlx_array, // [n_kv_heads*head_dim, 2*hidden_dim]
    o_proj_w: c.mlx_array, // [hidden_dim, n_heads*head_dim]
    post_attn_norm_w: c.mlx_array, // [hidden_dim]
    gate_proj_w: c.mlx_array, // [inter_dim, hidden_dim]
    up_proj_w: c.mlx_array, // [inter_dim, hidden_dim]
    down_proj_w: c.mlx_array, // [hidden_dim, inter_dim]
    norm_w: c.mlx_array, // [hidden_dim]
    lm_head_w: c.mlx_array, // [draft_vocab, hidden_dim]

    // Transposed weight matrices for matmul (x @ W^T = matmul(x, W_T))
    // MLX matmul: matmul(A[m,k], B[k,n]) -> C[m,n]
    // For y = W @ x where W is [out, in] and x is [1, in]:
    //   We do matmul(x[1,in], W^T[in,out]) -> y[1,out]
    fc_wt: c.mlx_array, // [3*hidden_dim, hidden_dim]
    q_proj_wt: c.mlx_array, // [2*hidden_dim, n_heads*head_dim]
    k_proj_wt: c.mlx_array, // [2*hidden_dim, n_kv_heads*head_dim]
    v_proj_wt: c.mlx_array, // [2*hidden_dim, n_kv_heads*head_dim]
    o_proj_wt: c.mlx_array, // [n_heads*head_dim, hidden_dim]
    gate_proj_wt: c.mlx_array, // [hidden_dim, inter_dim]
    up_proj_wt: c.mlx_array, // [hidden_dim, inter_dim]
    down_proj_wt: c.mlx_array, // [inter_dim, hidden_dim]
    lm_head_wt: c.mlx_array, // [hidden_dim, draft_vocab]

    // d2t mapping (kept on CPU for token mapping)
    d2t: []i64,

    // KV cache (mlx arrays on GPU)
    // Shape: [1, n_kv_heads, seq_len, head_dim]
    k_cache: c.mlx_array,
    v_cache: c.mlx_array,
    kv_len: c_int,

    pub fn init(alloc: std.mem.Allocator, path: []const u8) !EagleGpu {
        std.debug.print("Loading EAGLE head (GPU/MLX): {s}\n", .{path});

        const stream = c.mlx_default_gpu_stream_new();
        const cpu_stream = c.mlx_default_cpu_stream_new();
        defer _ = c.mlx_stream_free(cpu_stream);

        // Determine safetensors file path
        var path_buf: [512]u8 = undefined;
        const sf_path: [:0]const u8 = blk: {
            if (std.mem.endsWith(u8, path, ".safetensors")) {
                @memcpy(path_buf[0..path.len], path);
                path_buf[path.len] = 0;
                break :blk path_buf[0..path.len :0];
            }
            const joined = std.fmt.bufPrint(&path_buf, "{s}/model.safetensors", .{path}) catch return error.PathTooLong;
            path_buf[joined.len] = 0;
            break :blk path_buf[0..joined.len :0];
        };

        // Load safetensors
        var weights = c.mlx_map_string_to_array_new();
        defer _ = c.mlx_map_string_to_array_free(weights);
        var metadata = c.mlx_map_string_to_string_new();
        defer _ = c.mlx_map_string_to_string_free(metadata);

        if (c.mlx_load_safetensors(&weights, &metadata, sf_path.ptr, cpu_stream) != 0) {
            std.debug.print("  ERROR: failed to load safetensors: {s}\n", .{sf_path});
            return error.LoadFailed;
        }

        // Eval all weights to materialize them
        const iter = c.mlx_map_string_to_array_iterator_new(weights);
        defer _ = c.mlx_map_string_to_array_iterator_free(iter);
        var key_ptr: [*c]const u8 = null;
        var arr_iter = c.mlx_array_new();
        defer _ = c.mlx_array_free(arr_iter);
        while (c.mlx_map_string_to_array_iterator_next(&key_ptr, &arr_iter, iter) == 0) {
            _ = c.mlx_array_eval(arr_iter);
        }

        // Fetch individual weights
        const fetch = struct {
            fn f(map: c.mlx_map_string_to_array, key: [:0]const u8) c.mlx_array {
                var arr = c.mlx_array_new();
                _ = c.mlx_map_string_to_array_get(&arr, map, key.ptr);
                return arr;
            }
        }.f;

        var fc_w = fetch(weights, "fc.weight");
        var hidden_norm_w = fetch(weights, "midlayer.hidden_norm.weight");
        var input_layernorm_w = fetch(weights, "midlayer.input_layernorm.weight");
        var q_proj_w = fetch(weights, "midlayer.self_attn.q_proj.weight");
        var k_proj_w = fetch(weights, "midlayer.self_attn.k_proj.weight");
        var v_proj_w = fetch(weights, "midlayer.self_attn.v_proj.weight");
        var o_proj_w = fetch(weights, "midlayer.self_attn.o_proj.weight");
        var post_attn_norm_w = fetch(weights, "midlayer.post_attention_layernorm.weight");
        var gate_proj_w = fetch(weights, "midlayer.mlp.gate_proj.weight");
        var up_proj_w = fetch(weights, "midlayer.mlp.up_proj.weight");
        var down_proj_w = fetch(weights, "midlayer.mlp.down_proj.weight");
        var norm_w = fetch(weights, "norm.weight");
        var lm_head_w = fetch(weights, "lm_head.weight");

        // Get dimensions from weight shapes
        const hidden_dim = c.mlx_array_dim(fc_w, 0);
        const fc_in_dim = c.mlx_array_dim(fc_w, 1);
        const q_out_dim = c.mlx_array_dim(q_proj_w, 0);
        const kv_dim = c.mlx_array_dim(k_proj_w, 0);
        const inter_dim = c.mlx_array_dim(gate_proj_w, 0);
        const draft_vocab = c.mlx_array_dim(lm_head_w, 0);
        const head_dim: c_int = 128;
        const n_heads = @divExact(q_out_dim, head_dim);
        const n_kv_heads = @divExact(kv_dim, head_dim);

        std.debug.print("  GPU dims: hidden={d}, fc_in={d}, n_heads={d}, n_kv_heads={d}, head_dim={d}, inter={d}, vocab={d}\n", .{
            hidden_dim, fc_in_dim, n_heads, n_kv_heads, head_dim, inter_dim, draft_vocab,
        });

        // Cast weights from BF16 to F32 for computation
        // (safetensors stores BF16; MLX matmul on Metal handles F32 well)
        const castF32 = struct {
            fn f(arr: *c.mlx_array, s: c.mlx_stream) void {
                var tmp = c.mlx_array_new();
                _ = c.mlx_astype(&tmp, arr.*, c.MLX_FLOAT32, s);
                _ = c.mlx_array_eval(tmp);
                _ = c.mlx_array_free(arr.*);
                arr.* = tmp;
            }
        }.f;

        castF32(&fc_w, stream);
        castF32(&hidden_norm_w, stream);
        castF32(&input_layernorm_w, stream);
        castF32(&q_proj_w, stream);
        castF32(&k_proj_w, stream);
        castF32(&v_proj_w, stream);
        castF32(&o_proj_w, stream);
        castF32(&post_attn_norm_w, stream);
        castF32(&gate_proj_w, stream);
        castF32(&up_proj_w, stream);
        castF32(&down_proj_w, stream);
        castF32(&norm_w, stream);
        castF32(&lm_head_w, stream);

        // Pre-transpose weight matrices for efficient matmul:
        //   y = x @ W^T  (where W is [out_dim, in_dim])
        const transposeWeight = struct {
            fn f(w: c.mlx_array, s: c.mlx_stream) c.mlx_array {
                var wt = c.mlx_array_new();
                _ = c.mlx_transpose(&wt, w, s);
                _ = c.mlx_array_eval(wt);
                return wt;
            }
        }.f;

        const fc_wt = transposeWeight(fc_w, stream);
        const q_proj_wt = transposeWeight(q_proj_w, stream);
        const k_proj_wt = transposeWeight(k_proj_w, stream);
        const v_proj_wt = transposeWeight(v_proj_w, stream);
        const o_proj_wt = transposeWeight(o_proj_w, stream);
        const gate_proj_wt = transposeWeight(gate_proj_w, stream);
        const up_proj_wt = transposeWeight(up_proj_w, stream);
        const down_proj_wt = transposeWeight(down_proj_w, stream);
        const lm_head_wt = transposeWeight(lm_head_w, stream);

        // Load d2t mapping (I64 tensor) — need this on CPU for token mapping
        // Read it out as i64 data
        const d2t_arr = fetch(weights, "d2t");
        _ = c.mlx_array_eval(d2t_arr);
        const d2t_size = c.mlx_array_size(d2t_arr);
        const d2t_ptr = c.mlx_array_data_int64(d2t_arr);
        const d2t = try alloc.alloc(i64, d2t_size);
        if (d2t_ptr != null) {
            @memcpy(d2t, d2t_ptr[0..d2t_size]);
        }
        _ = c.mlx_array_free(d2t_arr);

        // Initialize empty KV cache
        const k_cache = c.mlx_array_new();
        const v_cache = c.mlx_array_new();

        std.debug.print("  EAGLE GPU head loaded successfully\n", .{});

        return .{
            .alloc = alloc,
            .stream = stream,
            .hidden_dim = hidden_dim,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .inter_dim = inter_dim,
            .draft_vocab = draft_vocab,
            .fc_w = fc_w,
            .hidden_norm_w = hidden_norm_w,
            .input_layernorm_w = input_layernorm_w,
            .q_proj_w = q_proj_w,
            .k_proj_w = k_proj_w,
            .v_proj_w = v_proj_w,
            .o_proj_w = o_proj_w,
            .post_attn_norm_w = post_attn_norm_w,
            .gate_proj_w = gate_proj_w,
            .up_proj_w = up_proj_w,
            .down_proj_w = down_proj_w,
            .norm_w = norm_w,
            .lm_head_w = lm_head_w,
            .fc_wt = fc_wt,
            .q_proj_wt = q_proj_wt,
            .k_proj_wt = k_proj_wt,
            .v_proj_wt = v_proj_wt,
            .o_proj_wt = o_proj_wt,
            .gate_proj_wt = gate_proj_wt,
            .up_proj_wt = up_proj_wt,
            .down_proj_wt = down_proj_wt,
            .lm_head_wt = lm_head_wt,
            .d2t = d2t,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .kv_len = 0,
        };
    }

    pub fn deinit(self: *EagleGpu) void {
        _ = c.mlx_array_free(self.fc_w);
        _ = c.mlx_array_free(self.hidden_norm_w);
        _ = c.mlx_array_free(self.input_layernorm_w);
        _ = c.mlx_array_free(self.q_proj_w);
        _ = c.mlx_array_free(self.k_proj_w);
        _ = c.mlx_array_free(self.v_proj_w);
        _ = c.mlx_array_free(self.o_proj_w);
        _ = c.mlx_array_free(self.post_attn_norm_w);
        _ = c.mlx_array_free(self.gate_proj_w);
        _ = c.mlx_array_free(self.up_proj_w);
        _ = c.mlx_array_free(self.down_proj_w);
        _ = c.mlx_array_free(self.norm_w);
        _ = c.mlx_array_free(self.lm_head_w);
        _ = c.mlx_array_free(self.fc_wt);
        _ = c.mlx_array_free(self.q_proj_wt);
        _ = c.mlx_array_free(self.k_proj_wt);
        _ = c.mlx_array_free(self.v_proj_wt);
        _ = c.mlx_array_free(self.o_proj_wt);
        _ = c.mlx_array_free(self.gate_proj_wt);
        _ = c.mlx_array_free(self.up_proj_wt);
        _ = c.mlx_array_free(self.down_proj_wt);
        _ = c.mlx_array_free(self.lm_head_wt);
        _ = c.mlx_array_free(self.k_cache);
        _ = c.mlx_array_free(self.v_cache);
        _ = c.mlx_stream_free(self.stream);
        self.alloc.free(self.d2t);
    }

    pub fn resetKV(self: *EagleGpu) void {
        _ = c.mlx_array_free(self.k_cache);
        _ = c.mlx_array_free(self.v_cache);
        self.k_cache = c.mlx_array_new();
        self.v_cache = c.mlx_array_new();
        self.kv_len = 0;
    }

    /// FC fusion: h = fc_w @ concat_hidden_states
    /// Input: hidden_states is [3 * hidden_dim] f32 on CPU
    /// Returns: [hidden_dim] f32 on CPU (the initial hidden state for EAGLE forward)
    pub fn fcForward(self: *EagleGpu, fc_input: []const f32, output: []f32) void {
        const s = self.stream;
        const hd = self.hidden_dim;

        // Create input array [1, 3*hidden_dim]
        var in_shape = [_]c_int{ 1, 3 * hd };
        const x = c.mlx_array_new_data(fc_input.ptr, &in_shape, 2, c.MLX_FLOAT32);
        defer _ = c.mlx_array_free(x);

        // h = x @ fc_wt  -> [1, hidden_dim]
        var h = Arr.new();
        defer h.deinit();
        _ = c.mlx_matmul(&h.a, x, self.fc_wt, s);

        // Eval and read back
        _ = c.mlx_array_eval(h.a);
        const ptr = c.mlx_array_data_float32(h.a);
        if (ptr != null) {
            @memcpy(output[0..@intCast(hd)], ptr[0..@intCast(hd)]);
        }
    }

    /// Full EAGLE forward pass for a single token (on GPU).
    ///
    /// hidden_state: [hidden_dim] — the current hidden ("g" vector)
    /// token_emb:    [hidden_dim] — token embedding
    /// pos:          position for RoPE
    ///
    /// Returns: target token ID (after d2t mapping)
    /// Also writes the updated hidden state back to hidden_state.
    pub fn forward(self: *EagleGpu, hidden_state: []f32, token_emb: []const f32, pos: usize) LlamaToken {
        const s = self.stream;
        const hd = self.hidden_dim;
        const head_dim_i = self.head_dim;

        // Create input arrays on GPU: [1, hidden_dim]
        var h_shape = [_]c_int{ 1, hd };
        const g_in = c.mlx_array_new_data(hidden_state.ptr, &h_shape, 2, c.MLX_FLOAT32);
        defer _ = c.mlx_array_free(g_in);
        const e_in = c.mlx_array_new_data(token_emb.ptr, &h_shape, 2, c.MLX_FLOAT32);
        defer _ = c.mlx_array_free(e_in);

        // Step 1: RMS norm both inputs
        // g' = hidden_norm(g) -> [1, hidden_dim]
        var g_norm = Arr.new();
        defer g_norm.deinit();
        rmsNorm(&g_norm, g_in, self.hidden_norm_w, 1e-6, s);

        // e' = input_layernorm(token_emb) -> [1, hidden_dim]
        var e_norm = Arr.new();
        defer e_norm.deinit();
        rmsNorm(&e_norm, e_in, self.input_layernorm_w, 1e-6, s);

        // Step 2: Concatenate [e', g'] -> [1, 2*hidden_dim]
        // EAGLE does cat(input_emb_normed, hidden_normed) = [e', g']
        const cat_arrays = [_]c.mlx_array{ e_norm.a, g_norm.a };
        const cat_vec = c.mlx_vector_array_new_data(&cat_arrays, 2);
        defer _ = c.mlx_vector_array_free(cat_vec);
        var concat = Arr.new();
        defer concat.deinit();
        _ = c.mlx_concatenate_axis(&concat.a, cat_vec, 1, s);

        // Step 3: Q, K, V projections from [1, 2*hidden_dim]
        // Q: [1, q_dim] = concat @ q_proj_wt
        var q = Arr.new();
        defer q.deinit();
        _ = c.mlx_matmul(&q.a, concat.a, self.q_proj_wt, s);

        // K: [1, kv_dim]
        var k_new = Arr.new();
        defer k_new.deinit();
        _ = c.mlx_matmul(&k_new.a, concat.a, self.k_proj_wt, s);

        // V: [1, kv_dim]
        var v_new = Arr.new();
        defer v_new.deinit();
        _ = c.mlx_matmul(&v_new.a, concat.a, self.v_proj_wt, s);

        // Step 4: Reshape Q, K, V for multi-head attention
        // Q: [1, 1, n_heads, head_dim] -> transpose to [1, n_heads, 1, head_dim]
        var q_shape = [_]c_int{ 1, 1, self.n_heads, head_dim_i };
        var k_shape = [_]c_int{ 1, 1, self.n_kv_heads, head_dim_i };
        var perm = [_]c_int{ 0, 2, 1, 3 };

        var q_r = Arr.new();
        defer q_r.deinit();
        _ = c.mlx_reshape(&q_r.a, q.a, &q_shape, 4, s);
        var q_t = Arr.new();
        defer q_t.deinit();
        _ = c.mlx_transpose_axes(&q_t.a, q_r.a, &perm, 4, s);

        var k_r = Arr.new();
        defer k_r.deinit();
        _ = c.mlx_reshape(&k_r.a, k_new.a, &k_shape, 4, s);
        var k_t = Arr.new();
        defer k_t.deinit();
        _ = c.mlx_transpose_axes(&k_t.a, k_r.a, &perm, 4, s);

        var v_r = Arr.new();
        defer v_r.deinit();
        _ = c.mlx_reshape(&v_r.a, v_new.a, &k_shape, 4, s);
        var v_t = Arr.new();
        defer v_t.deinit();
        _ = c.mlx_transpose_axes(&v_t.a, v_r.a, &perm, 4, s);

        // Step 5: RoPE on Q and K
        // Shapes: Q [1, n_heads, 1, head_dim], K [1, n_kv_heads, 1, head_dim]
        const null_freqs = c.mlx_array_new();
        defer _ = c.mlx_array_free(null_freqs);

        var q_rope = Arr.new();
        defer q_rope.deinit();
        _ = c.mlx_fast_rope(
            &q_rope.a,
            q_t.a,
            head_dim_i,
            false, // not traditional
            .{ .value = 1000000.0, .has_value = true }, // theta
            1.0, // scale
            @intCast(pos), // offset (position)
            null_freqs,
            s,
        );

        var k_rope = Arr.new();
        defer k_rope.deinit();
        _ = c.mlx_fast_rope(
            &k_rope.a,
            k_t.a,
            head_dim_i,
            false,
            .{ .value = 1000000.0, .has_value = true },
            1.0,
            @intCast(pos),
            null_freqs,
            s,
        );

        // Step 6: Update KV cache
        // Append new K, V to cache via concatenate on sequence dimension (axis=2)
        var k_full = Arr.new();
        defer k_full.deinit();
        var v_full = Arr.new();
        defer v_full.deinit();

        if (self.kv_len == 0) {
            k_full.set(k_rope.a);
            v_full.set(v_t.a);
        } else {
            const vec_k = c.mlx_vector_array_new();
            defer _ = c.mlx_vector_array_free(vec_k);
            _ = c.mlx_vector_array_append_value(vec_k, self.k_cache);
            _ = c.mlx_vector_array_append_value(vec_k, k_rope.a);
            _ = c.mlx_concatenate_axis(&k_full.a, vec_k, 2, s);

            const vec_v = c.mlx_vector_array_new();
            defer _ = c.mlx_vector_array_free(vec_v);
            _ = c.mlx_vector_array_append_value(vec_v, self.v_cache);
            _ = c.mlx_vector_array_append_value(vec_v, v_t.a);
            _ = c.mlx_concatenate_axis(&v_full.a, vec_v, 2, s);
        }

        // Save updated cache
        _ = c.mlx_array_set(&self.k_cache, k_full.a);
        _ = c.mlx_array_set(&self.v_cache, v_full.a);
        self.kv_len += 1;

        // Step 7: Scaled dot-product attention
        // Q: [1, n_heads, 1, head_dim]
        // K: [1, n_kv_heads, seq_len, head_dim]
        // V: [1, n_kv_heads, seq_len, head_dim]
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim_i)));
        const null_mask = c.mlx_array_new();
        defer _ = c.mlx_array_free(null_mask);
        const null_sinks = c.mlx_array_new();
        defer _ = c.mlx_array_free(null_sinks);

        var attn_out = Arr.new();
        defer attn_out.deinit();
        _ = c.mlx_fast_scaled_dot_product_attention(
            &attn_out.a,
            q_rope.a,
            k_full.a,
            v_full.a,
            scale,
            "", // no mask needed for single-token decode with causal
            null_mask,
            null_sinks,
            s,
        );

        // Step 8: Reshape attention output: [1, n_heads, 1, head_dim] -> [1, hidden_dim]
        var perm_back = [_]c_int{ 0, 2, 1, 3 };
        var attn_t2 = Arr.new();
        defer attn_t2.deinit();
        _ = c.mlx_transpose_axes(&attn_t2.a, attn_out.a, &perm_back, 4, s);

        var out_shape = [_]c_int{ 1, hd };
        var attn_flat = Arr.new();
        defer attn_flat.deinit();
        _ = c.mlx_reshape(&attn_flat.a, attn_t2.a, &out_shape, 2, s);

        // Step 9: O projection: [1, hidden_dim] = attn_flat @ o_proj_wt
        var o_out = Arr.new();
        defer o_out.deinit();
        _ = c.mlx_matmul(&o_out.a, attn_flat.a, self.o_proj_wt, s);

        // Step 10: Residual add (g + attn_output) -> h
        var h = Arr.new();
        defer h.deinit();
        _ = c.mlx_add(&h.a, g_in, o_out.a, s);

        // Step 11: Post-attention norm + MLP
        var h_norm = Arr.new();
        defer h_norm.deinit();
        rmsNorm(&h_norm, h.a, self.post_attn_norm_w, 1e-6, s);

        // gate = h_norm @ gate_proj_wt -> [1, inter_dim]
        var gate = Arr.new();
        defer gate.deinit();
        _ = c.mlx_matmul(&gate.a, h_norm.a, self.gate_proj_wt, s);

        // up = h_norm @ up_proj_wt -> [1, inter_dim]
        var up = Arr.new();
        defer up.deinit();
        _ = c.mlx_matmul(&up.a, h_norm.a, self.up_proj_wt, s);

        // SiLU(gate) * up
        var silu_gate = Arr.new();
        defer silu_gate.deinit();
        siluOp(&silu_gate, gate.a, s);
        var gated = Arr.new();
        defer gated.deinit();
        _ = c.mlx_multiply(&gated.a, silu_gate.a, up.a, s);

        // down = gated @ down_proj_wt -> [1, hidden_dim]
        var down = Arr.new();
        defer down.deinit();
        _ = c.mlx_matmul(&down.a, gated.a, self.down_proj_wt, s);

        // Step 12: Residual: h = h + down
        var h_final = Arr.new();
        defer h_final.deinit();
        _ = c.mlx_add(&h_final.a, h.a, down.a, s);

        // Step 13: Final norm + LM head
        var h_normed = Arr.new();
        defer h_normed.deinit();
        rmsNorm(&h_normed, h_final.a, self.norm_w, 1e-6, s);

        // logits = h_normed @ lm_head_wt -> [1, draft_vocab]
        var logits = Arr.new();
        defer logits.deinit();
        _ = c.mlx_matmul(&logits.a, h_normed.a, self.lm_head_wt, s);

        // Step 14: Argmax on logits
        const axis: c_int = -1;
        var am = Arr.new();
        defer am.deinit();
        _ = c.mlx_argmax_axis(&am.a, logits.a, axis, false, s);
        var am32 = Arr.new();
        defer am32.deinit();
        _ = c.mlx_astype(&am32.a, am.a, c.MLX_INT32, s);

        // Eval both am32 and h_final in a single GPU dispatch
        {
            const eval_arrays = [_]c.mlx_array{ am32.a, h_final.a };
            const eval_vec = c.mlx_vector_array_new_data(&eval_arrays, 2);
            defer _ = c.mlx_vector_array_free(eval_vec);
            _ = c.mlx_eval(eval_vec);
        }

        // Read back hidden state
        const h_ptr = c.mlx_array_data_float32(h_final.a);
        if (h_ptr != null) {
            @memcpy(hidden_state[0..@intCast(hd)], h_ptr[0..@intCast(hd)]);
        }

        // Read argmax result
        const am_ptr = c.mlx_array_data_int32(am32.a);
        const draft_idx: usize = if (am_ptr != null) @intCast(am_ptr[0]) else 0;

        // Map draft token to target token: target_id = draft_id + d2t[draft_id]
        if (draft_idx < self.d2t.len) {
            const target_id = @as(i64, @intCast(draft_idx)) + self.d2t[draft_idx];
            return @intCast(target_id);
        }
        return 0;
    }

    /// Forward pass returning top-K predictions (for tree speculation / EAGLE-2).
    /// Same as forward() but returns up to `k` candidate tokens instead of just argmax.
    /// Also writes the updated hidden state back to hidden_state.
    /// Returns the number of valid candidates written to out_tokens (up to k).
    pub fn forwardTopK(
        self: *EagleGpu,
        hidden_state: []f32,
        token_emb: []const f32,
        pos: usize,
        k: u32,
        out_tokens: []LlamaToken,
        out_logits: ?[]f32,
    ) u32 {
        const s = self.stream;
        const hd = self.hidden_dim;
        const head_dim_i = self.head_dim;

        // Create input arrays on GPU: [1, hidden_dim]
        var h_shape = [_]c_int{ 1, hd };
        const g_in = c.mlx_array_new_data(hidden_state.ptr, &h_shape, 2, c.MLX_FLOAT32);
        defer _ = c.mlx_array_free(g_in);
        const e_in = c.mlx_array_new_data(token_emb.ptr, &h_shape, 2, c.MLX_FLOAT32);
        defer _ = c.mlx_array_free(e_in);

        // Step 1: RMS norm both inputs
        var g_norm = Arr.new();
        defer g_norm.deinit();
        rmsNorm(&g_norm, g_in, self.hidden_norm_w, 1e-6, s);
        var e_norm = Arr.new();
        defer e_norm.deinit();
        rmsNorm(&e_norm, e_in, self.input_layernorm_w, 1e-6, s);

        // Step 2: Concatenate [e', g'] -> [1, 2*hidden_dim]
        const cat_arrays = [_]c.mlx_array{ e_norm.a, g_norm.a };
        const cat_vec = c.mlx_vector_array_new_data(&cat_arrays, 2);
        defer _ = c.mlx_vector_array_free(cat_vec);
        var concat = Arr.new();
        defer concat.deinit();
        _ = c.mlx_concatenate_axis(&concat.a, cat_vec, 1, s);

        // Step 3: Q, K, V projections
        var q = Arr.new();
        defer q.deinit();
        _ = c.mlx_matmul(&q.a, concat.a, self.q_proj_wt, s);
        var k_new = Arr.new();
        defer k_new.deinit();
        _ = c.mlx_matmul(&k_new.a, concat.a, self.k_proj_wt, s);
        var v_new = Arr.new();
        defer v_new.deinit();
        _ = c.mlx_matmul(&v_new.a, concat.a, self.v_proj_wt, s);

        // Step 4: Reshape Q, K, V for multi-head attention
        var q_shape = [_]c_int{ 1, 1, self.n_heads, head_dim_i };
        var k_shape = [_]c_int{ 1, 1, self.n_kv_heads, head_dim_i };
        var perm = [_]c_int{ 0, 2, 1, 3 };

        var q_r = Arr.new();
        defer q_r.deinit();
        _ = c.mlx_reshape(&q_r.a, q.a, &q_shape, 4, s);
        var q_t = Arr.new();
        defer q_t.deinit();
        _ = c.mlx_transpose_axes(&q_t.a, q_r.a, &perm, 4, s);

        var k_r = Arr.new();
        defer k_r.deinit();
        _ = c.mlx_reshape(&k_r.a, k_new.a, &k_shape, 4, s);
        var k_t = Arr.new();
        defer k_t.deinit();
        _ = c.mlx_transpose_axes(&k_t.a, k_r.a, &perm, 4, s);

        var v_r = Arr.new();
        defer v_r.deinit();
        _ = c.mlx_reshape(&v_r.a, v_new.a, &k_shape, 4, s);
        var v_t = Arr.new();
        defer v_t.deinit();
        _ = c.mlx_transpose_axes(&v_t.a, v_r.a, &perm, 4, s);

        // Step 5: RoPE
        const null_freqs = c.mlx_array_new();
        defer _ = c.mlx_array_free(null_freqs);

        var q_rope = Arr.new();
        defer q_rope.deinit();
        _ = c.mlx_fast_rope(&q_rope.a, q_t.a, head_dim_i, false, .{ .value = 1000000.0, .has_value = true }, 1.0, @intCast(pos), null_freqs, s);
        var k_rope = Arr.new();
        defer k_rope.deinit();
        _ = c.mlx_fast_rope(&k_rope.a, k_t.a, head_dim_i, false, .{ .value = 1000000.0, .has_value = true }, 1.0, @intCast(pos), null_freqs, s);

        // Step 6: Update KV cache
        var k_full = Arr.new();
        defer k_full.deinit();
        var v_full = Arr.new();
        defer v_full.deinit();
        if (self.kv_len == 0) {
            k_full.set(k_rope.a);
            v_full.set(v_t.a);
        } else {
            const vec_k = c.mlx_vector_array_new();
            defer _ = c.mlx_vector_array_free(vec_k);
            _ = c.mlx_vector_array_append_value(vec_k, self.k_cache);
            _ = c.mlx_vector_array_append_value(vec_k, k_rope.a);
            _ = c.mlx_concatenate_axis(&k_full.a, vec_k, 2, s);
            const vec_v = c.mlx_vector_array_new();
            defer _ = c.mlx_vector_array_free(vec_v);
            _ = c.mlx_vector_array_append_value(vec_v, self.v_cache);
            _ = c.mlx_vector_array_append_value(vec_v, v_t.a);
            _ = c.mlx_concatenate_axis(&v_full.a, vec_v, 2, s);
        }
        _ = c.mlx_array_set(&self.k_cache, k_full.a);
        _ = c.mlx_array_set(&self.v_cache, v_full.a);
        self.kv_len += 1;

        // Step 7: Scaled dot-product attention
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim_i)));
        const null_mask = c.mlx_array_new();
        defer _ = c.mlx_array_free(null_mask);
        const null_sinks = c.mlx_array_new();
        defer _ = c.mlx_array_free(null_sinks);

        var attn_out = Arr.new();
        defer attn_out.deinit();
        _ = c.mlx_fast_scaled_dot_product_attention(&attn_out.a, q_rope.a, k_full.a, v_full.a, scale, "", null_mask, null_sinks, s);

        // Step 8: Reshape + O projection
        var perm_back = [_]c_int{ 0, 2, 1, 3 };
        var attn_t2 = Arr.new();
        defer attn_t2.deinit();
        _ = c.mlx_transpose_axes(&attn_t2.a, attn_out.a, &perm_back, 4, s);
        var out_shape = [_]c_int{ 1, hd };
        var attn_flat = Arr.new();
        defer attn_flat.deinit();
        _ = c.mlx_reshape(&attn_flat.a, attn_t2.a, &out_shape, 2, s);
        var o_out = Arr.new();
        defer o_out.deinit();
        _ = c.mlx_matmul(&o_out.a, attn_flat.a, self.o_proj_wt, s);

        // Step 10-12: Residual + MLP + Final norm + LM head
        var h = Arr.new();
        defer h.deinit();
        _ = c.mlx_add(&h.a, g_in, o_out.a, s);
        var h_norm = Arr.new();
        defer h_norm.deinit();
        rmsNorm(&h_norm, h.a, self.post_attn_norm_w, 1e-6, s);
        var gate = Arr.new();
        defer gate.deinit();
        _ = c.mlx_matmul(&gate.a, h_norm.a, self.gate_proj_wt, s);
        var up = Arr.new();
        defer up.deinit();
        _ = c.mlx_matmul(&up.a, h_norm.a, self.up_proj_wt, s);
        var silu_gate = Arr.new();
        defer silu_gate.deinit();
        siluOp(&silu_gate, gate.a, s);
        var gated = Arr.new();
        defer gated.deinit();
        _ = c.mlx_multiply(&gated.a, silu_gate.a, up.a, s);
        var down = Arr.new();
        defer down.deinit();
        _ = c.mlx_matmul(&down.a, gated.a, self.down_proj_wt, s);
        var h_final = Arr.new();
        defer h_final.deinit();
        _ = c.mlx_add(&h_final.a, h.a, down.a, s);
        var h_normed = Arr.new();
        defer h_normed.deinit();
        rmsNorm(&h_normed, h_final.a, self.norm_w, 1e-6, s);
        var logits = Arr.new();
        defer logits.deinit();
        _ = c.mlx_matmul(&logits.a, h_normed.a, self.lm_head_wt, s);

        // Step 14: Read logits to CPU and find top-K manually (draft_vocab is small ~16K)
        // For small k (2-4), CPU scan is faster than GPU top-k + readback overhead.
        const actual_k: c_int = @intCast(@min(k, @as(u32, @intCast(self.draft_vocab))));

        // Eval h_final and logits together
        {
            const eval_arrays = [_]c.mlx_array{ h_final.a, logits.a };
            const eval_vec = c.mlx_vector_array_new_data(&eval_arrays, 2);
            defer _ = c.mlx_vector_array_free(eval_vec);
            _ = c.mlx_eval(eval_vec);
        }

        // Read back hidden state
        const h_ptr = c.mlx_array_data_float32(h_final.a);
        if (h_ptr != null) {
            @memcpy(hidden_state[0..@intCast(hd)], h_ptr[0..@intCast(hd)]);
        }

        // Read logits to CPU and find top-K manually (draft_vocab is small, ~16K)
        const logits_ptr = c.mlx_array_data_float32(logits.a);
        if (logits_ptr == null) return 0;

        const dv: usize = @intCast(self.draft_vocab);
        const actual_k_usize: usize = @intCast(actual_k);

        // Simple top-K selection: for k <= 4, linear scan is fine
        var top_indices: [8]usize = .{0} ** 8;
        var top_vals: [8]f32 = .{-std.math.inf(f32)} ** 8;

        for (0..dv) |vi| {
            const val = logits_ptr[vi];
            // Insert into sorted top-k if val > smallest in top-k
            if (val > top_vals[actual_k_usize - 1]) {
                // Find insertion position
                var ins: usize = 0;
                while (ins < actual_k_usize and top_vals[ins] >= val) : (ins += 1) {}
                // Shift down
                var j: usize = actual_k_usize - 1;
                while (j > ins) : (j -= 1) {
                    top_vals[j] = top_vals[j - 1];
                    top_indices[j] = top_indices[j - 1];
                }
                top_vals[ins] = val;
                top_indices[ins] = vi;
            }
        }

        // Map draft indices to target tokens
        var n_valid: u32 = 0;
        for (0..actual_k_usize) |ki| {
            if (n_valid >= k or n_valid >= out_tokens.len) break;
            const draft_idx = top_indices[ki];
            if (draft_idx < self.d2t.len) {
                const target_id = @as(i64, @intCast(draft_idx)) + self.d2t[draft_idx];
                out_tokens[n_valid] = @intCast(target_id);
                if (out_logits) |ol| {
                    if (n_valid < ol.len) ol[n_valid] = top_vals[ki];
                }
                n_valid += 1;
            }
        }

        return n_valid;
    }
};
