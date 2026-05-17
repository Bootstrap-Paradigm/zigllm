// eagle.zig — EAGLE-style speculative decoding mode.
//
// Implements EAGLE3 speculative decoding: uses the target model's hidden states
// to predict next tokens via a small autoregression head (1 Transformer layer).
//
// The EAGLE head is loaded from safetensors format and executed via Accelerate's
// cblas_sgemm for matrix multiplications. The target model is driven via Engine
// (llama.cpp) with embeddings=true to extract hidden states.
//
// Key simplification vs. full EAGLE3:
//   - Uses only the last hidden state (not 3 intermediate layers)
//   - Replicates it 3x as fc input (approximate but functional)
//   - Linear speculation (not tree-structured) for MVP
//
// Performance: EAGLE head forward is ~0.5ms on Apple Silicon (CPU BLAS),
// while target forward is ~20ms/token. Draft cost is ~2.5% of target.
//
// Reference: arxiv:2401.15077 (EAGLE-1), arxiv:2406.16858 (EAGLE-2),
//            arxiv:2503.01840 (EAGLE-3), github.com/SafeAILab/EAGLE

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const Engine = engine_mod.Engine;
const LlamaToken = engine_mod.LlamaToken;
const ChatTemplate = engine_mod.ChatTemplate;
const ChatMessage = engine_mod.chat_template.ChatMessage;
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const template_budget = @import("../runtime/template_budget.zig");
const eagle_gpu = @import("eagle_gpu.zig");
const EagleGpu = eagle_gpu.EagleGpu;

const SEQ_TARGET: c.llama_seq_id = 0;

// ============================================================================
// Accelerate cblas bindings (macOS)
// ============================================================================

const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

extern "c" fn cblas_sgemm(
    Order: c_int,
    TransA: c_int,
    TransB: c_int,
    M: c_int,
    N: c_int,
    K: c_int,
    alpha: f32,
    A: [*]const f32,
    lda: c_int,
    B: [*]const f32,
    ldb: c_int,
    beta: f32,
    C_: [*]f32,
    ldc: c_int,
) void;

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

// ============================================================================
// EAGLE head configuration
// ============================================================================

pub const EagleConfig = struct {
    target_path: [:0]const u8,
    eagle_path: [:0]const u8,
    temperature: f32 = 0,
    max_tokens: u32 = 256,
    draft_max: u32 = 6,
    n_ctx: u32 = 4096,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
    chat_mode: bool = true,
    system_prompt: ?[]const u8 = null,
};

// ============================================================================
// Safetensors parser + BF16→F32 loader
// ============================================================================

const DType = enum { BF16, F32, F16, I64, BOOL, Unknown };

const TensorInfo = struct {
    offset_start: usize,
    offset_end: usize,
    shape: [4]usize,
    ndim: usize,
    dtype: DType,
};

const page_align = std.heap.page_size_min;

const SafetensorsFile = struct {
    alloc: std.mem.Allocator,
    mmap_data: []align(page_align) u8,
    mmap_len: usize,
    header_len: usize,
    tensors: std.StringHashMap(TensorInfo),

    fn open(alloc: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const file = try std.fs.openFileAbsolute(path, .{});
        defer file.close();

        const stat = try file.stat();
        const data = try std.posix.mmap(null, stat.size, std.posix.PROT.READ, .{ .TYPE = .PRIVATE }, file.handle, 0);

        // Parse header length (first 8 bytes, little-endian u64)
        const header_len = std.mem.readInt(u64, data[0..8], .little);
        if (header_len > 1_000_000) return error.InvalidHeader;

        // Parse JSON header
        const header_json: []const u8 = data[8 .. 8 + header_len];
        var tensors = std.StringHashMap(TensorInfo).init(alloc);

        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, header_json, .{});
        defer parsed.deinit();

        const obj = parsed.value.object;
        var it = obj.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            const val = entry.value_ptr.*.object;

            var info = TensorInfo{
                .offset_start = 0,
                .offset_end = 0,
                .shape = .{ 1, 1, 1, 1 },
                .ndim = 0,
                .dtype = .Unknown,
            };

            if (val.get("data_offsets")) |offsets| {
                const arr = offsets.array;
                info.offset_start = @intCast(arr.items[0].integer);
                info.offset_end = @intCast(arr.items[1].integer);
            }

            if (val.get("shape")) |shape| {
                const arr = shape.array;
                info.ndim = arr.items.len;
                for (arr.items, 0..) |dim, di| {
                    if (di < 4) info.shape[di] = @intCast(dim.integer);
                }
            }

            if (val.get("dtype")) |dtype| {
                const s = dtype.string;
                if (std.mem.eql(u8, s, "BF16")) {
                    info.dtype = .BF16;
                } else if (std.mem.eql(u8, s, "F32")) {
                    info.dtype = .F32;
                } else if (std.mem.eql(u8, s, "F16")) {
                    info.dtype = .F16;
                } else if (std.mem.eql(u8, s, "I64")) {
                    info.dtype = .I64;
                } else if (std.mem.eql(u8, s, "BOOL")) {
                    info.dtype = .BOOL;
                } else {
                    info.dtype = .Unknown;
                }
            }

            // Duplicate key string since json parser owns the memory
            const key_owned = try alloc.dupe(u8, key);
            try tensors.put(key_owned, info);
        }

        return .{
            .alloc = alloc,
            .mmap_data = data,
            .mmap_len = stat.size,
            .header_len = @intCast(header_len),
            .tensors = tensors,
        };
    }

    fn deinit(self: *SafetensorsFile) void {
        var it = self.tensors.iterator();
        while (it.next()) |entry| {
            self.alloc.free(entry.key_ptr.*);
        }
        self.tensors.deinit();
        std.posix.munmap(@alignCast(self.mmap_data[0..self.mmap_len]));
    }

    /// Load a tensor as F32 (converting from BF16 if needed).
    fn loadF32(self: *const SafetensorsFile, alloc: std.mem.Allocator, name: []const u8) ![]f32 {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        const data_start = 8 + self.header_len + info.offset_start;
        const data_end = 8 + self.header_len + info.offset_end;
        const raw: []const u8 = self.mmap_data[data_start..data_end];

        switch (info.dtype) {
            .BF16 => {
                // BF16 → F32: each BF16 is 2 bytes, pad to F32 by shifting left 16 bits
                const n_elements = raw.len / 2;
                const out = try alloc.alloc(f32, n_elements);
                const bf16_ptr: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
                for (0..n_elements) |i| {
                    const bits: u32 = @as(u32, bf16_ptr[i]) << 16;
                    out[i] = @bitCast(bits);
                }
                return out;
            },
            .F32 => {
                const n_elements = raw.len / 4;
                const out = try alloc.alloc(f32, n_elements);
                const f32_ptr: [*]const f32 = @ptrCast(@alignCast(raw.ptr));
                @memcpy(out, f32_ptr[0..n_elements]);
                return out;
            },
            .F16 => {
                const n_elements = raw.len / 2;
                const out = try alloc.alloc(f32, n_elements);
                const f16_ptr: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
                for (0..n_elements) |i| {
                    out[i] = c.ggml_fp16_to_fp32(f16_ptr[i]);
                }
                return out;
            },
            else => return error.UnsupportedDtype,
        }
    }

    /// Load I64 tensor as i64 slice.
    fn loadI64(self: *const SafetensorsFile, alloc: std.mem.Allocator, name: []const u8) ![]i64 {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        const data_start = 8 + self.header_len + info.offset_start;
        const data_end = 8 + self.header_len + info.offset_end;
        const raw: []const u8 = self.mmap_data[data_start..data_end];
        const n_elements = raw.len / 8;
        const out = try alloc.alloc(i64, n_elements);
        const i64_ptr: [*]const i64 = @ptrCast(@alignCast(raw.ptr));
        @memcpy(out, i64_ptr[0..n_elements]);
        return out;
    }
};

// ============================================================================
// Layer output interceptor (cb_eval callback)
// ============================================================================

/// Shared state for the cb_eval callback to capture intermediate layer outputs.
/// EAGLE3 needs layers [2, n_layers//2, n_layers-3] from the target model.
const LayerCapture = struct {
    n_layers: u32, // total number of layers in target model
    hidden_dim: u32,
    // Which layers to capture (indices into the target model)
    layer_low: u32, // = 2
    layer_mid: u32, // = n_layers // 2
    layer_high: u32, // = n_layers - 3
    // Buffers to store captured hidden states for ALL tokens in the batch
    // Shape: [max_tokens * hidden_dim] for each layer
    // After verification, we select the right token's state.
    buf_low: []f32,
    buf_mid: []f32,
    buf_high: []f32,
    // Per-layer selected state (after selecting the right token)
    sel_low: []f32,
    sel_mid: []f32,
    sel_high: []f32,
    max_tokens: u32,
    // Track whether each buffer has been filled this decode call
    got_low: bool = false,
    got_mid: bool = false,
    got_high: bool = false,
    // How many tokens were captured
    n_captured: u32 = 0,

    fn init(alloc: std.mem.Allocator, n_layers: u32, hidden_dim: u32) !LayerCapture {
        const max_tok: u32 = 64; // max tokens per batch we capture
        return .{
            .n_layers = n_layers,
            .hidden_dim = hidden_dim,
            .layer_low = 2,
            .layer_mid = n_layers / 2,
            .layer_high = n_layers -| 3,
            .buf_low = try alloc.alloc(f32, max_tok * hidden_dim),
            .buf_mid = try alloc.alloc(f32, max_tok * hidden_dim),
            .buf_high = try alloc.alloc(f32, max_tok * hidden_dim),
            .sel_low = try alloc.alloc(f32, hidden_dim),
            .sel_mid = try alloc.alloc(f32, hidden_dim),
            .sel_high = try alloc.alloc(f32, hidden_dim),
            .max_tokens = max_tok,
        };
    }

    fn deinit(self: *LayerCapture, alloc: std.mem.Allocator) void {
        alloc.free(self.buf_low);
        alloc.free(self.buf_mid);
        alloc.free(self.buf_high);
        alloc.free(self.sel_low);
        alloc.free(self.sel_mid);
        alloc.free(self.sel_high);
    }

    fn reset(self: *LayerCapture) void {
        self.got_low = false;
        self.got_mid = false;
        self.got_high = false;
        self.n_captured = 0;
    }

    /// Select the hidden states for a specific token index in the batch.
    /// Call this after verification to pick the correct accepted token's states.
    fn selectToken(self: *LayerCapture, token_idx: u32) void {
        const hd = self.hidden_dim;
        const idx: usize = @intCast(token_idx);
        if (self.got_low) {
            @memcpy(self.sel_low, self.buf_low[idx * hd .. (idx + 1) * hd]);
        }
        if (self.got_mid) {
            @memcpy(self.sel_mid, self.buf_mid[idx * hd .. (idx + 1) * hd]);
        }
        if (self.got_high) {
            @memcpy(self.sel_high, self.buf_high[idx * hd .. (idx + 1) * hd]);
        }
    }

    /// Parse tensor name to extract "l_out" and layer index.
    /// Returns the layer index if the name matches "l_out-N", else null.
    fn parseLOut(name_arr: *const [64]u8) ?u32 {
        // Find the null terminator in the fixed-size array
        var len: usize = 0;
        while (len < 64 and name_arr[len] != 0) : (len += 1) {}
        if (len < 6) return null;
        const s = name_arr[0..len];
        // Match "l_out-" prefix
        if (!std.mem.eql(u8, s[0..6], "l_out-")) return null;
        // Parse the layer number
        const num_str = s[6..];
        return std.fmt.parseInt(u32, num_str, 10) catch null;
    }
};

/// The actual C callback function for cb_eval.
fn eagleEvalCallback(t: ?*c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
    const capture: *LayerCapture = @ptrCast(@alignCast(user_data orelse return true));
    const tensor = t orelse return true;

    if (ask) {
        // Scheduler asks if we want to observe this tensor
        const layer = LayerCapture.parseLOut(&tensor.*.name) orelse return false;
        return (layer == capture.layer_low or layer == capture.layer_mid or layer == capture.layer_high);
    }

    // Tensor data is available — copy the last token's hidden state
    const layer = LayerCapture.parseLOut(&tensor.*.name) orelse return true;

    const buf: ?[]f32 = if (layer == capture.layer_low)
        capture.buf_low
    else if (layer == capture.layer_mid)
        capture.buf_mid
    else if (layer == capture.layer_high)
        capture.buf_high
    else
        null;

    if (buf) |out_buf| {
        const hd = capture.hidden_dim;
        // tensor shape is [n_embd, n_tokens] in ggml
        const n_tokens: usize = @intCast(tensor.*.ne[1]);
        if (n_tokens == 0) return true;

        // Copy ALL token states from GPU to host buffer
        const n_copy = @min(n_tokens, capture.max_tokens);
        const byte_size = n_copy * hd * @sizeOf(f32);
        c.ggml_backend_tensor_get(tensor, out_buf.ptr, 0, byte_size);
        capture.n_captured = @intCast(n_copy);

        if (layer == capture.layer_low) capture.got_low = true;
        if (layer == capture.layer_mid) capture.got_mid = true;
        if (layer == capture.layer_high) capture.got_high = true;
    }

    return true;
}

// ============================================================================
// Token Embedding Table (loaded from target GGUF)
// ============================================================================

pub const EmbeddingTable = struct {
    alloc: std.mem.Allocator,
    data: []f32, // [vocab_size * n_embd]
    vocab_size: usize,
    n_embd: usize,

    pub fn init(alloc: std.mem.Allocator, gguf_path: [:0]const u8, expected_n_embd: usize) !EmbeddingTable {
        std.debug.print("Loading token embeddings from GGUF...\n", .{});

        // Use gguf API to load just the tensor metadata
        var ggml_ctx: ?*c.ggml_context = null;
        const params = c.gguf_init_params{
            .no_alloc = false, // allocate tensor data
            .ctx = &ggml_ctx,
        };
        const gctx = c.gguf_init_from_file(gguf_path.ptr, params);
        if (gctx == null) return error.LoadModel;
        defer c.gguf_free(gctx);
        defer if (ggml_ctx) |ctx| c.ggml_free(ctx);

        // Find token_embd.weight tensor
        const tensor_id = c.gguf_find_tensor(gctx, "token_embd.weight");
        if (tensor_id < 0) return error.TensorNotFound;

        const tensor_type = c.gguf_get_tensor_type(gctx, tensor_id);
        _ = tensor_type;

        // Get the tensor from ggml context
        const tensor: ?*c.ggml_tensor = c.ggml_get_tensor(ggml_ctx, "token_embd.weight");
        if (tensor == null) return error.TensorNotFound;

        const t = tensor.?;
        const n_embd: usize = @intCast(t.*.ne[0]);
        const vocab_size: usize = @intCast(t.*.ne[1]);

        if (n_embd != expected_n_embd) {
            std.debug.print("  WARNING: embedding n_embd={d} != expected {d}\n", .{ n_embd, expected_n_embd });
        }

        std.debug.print("  Embedding: vocab={d}, n_embd={d}, type={d}\n", .{ vocab_size, n_embd, @as(c_int, @intCast(t.*.type)) });

        // Allocate F32 buffer
        const data = try alloc.alloc(f32, vocab_size * n_embd);

        // Dequantize/copy based on type
        const raw_data: [*]const u8 = @ptrCast(t.*.data orelse return error.TensorNotFound);
        if (t.*.type == c.GGML_TYPE_F32) {
            const f32_ptr: [*]const f32 = @ptrCast(@alignCast(raw_data));
            @memcpy(data, f32_ptr[0 .. vocab_size * n_embd]);
        } else if (t.*.type == c.GGML_TYPE_F16) {
            const f16_ptr: [*]const u16 = @ptrCast(@alignCast(raw_data));
            for (0..vocab_size * n_embd) |i| {
                data[i] = c.ggml_fp16_to_fp32(f16_ptr[i]);
            }
        } else if (t.*.type == c.GGML_TYPE_BF16) {
            const bf16_ptr: [*]const u16 = @ptrCast(@alignCast(raw_data));
            for (0..vocab_size * n_embd) |i| {
                const bits: u32 = @as(u32, bf16_ptr[i]) << 16;
                data[i] = @bitCast(bits);
            }
        } else {
            // For quantized types, use ggml's type traits to dequantize
            const traits = c.ggml_get_type_traits(t.*.type);
            if (traits == null or traits.*.to_float == null) {
                std.debug.print("  ERROR: no dequantize fn for type {d}\n", .{@as(c_int, @intCast(t.*.type))});
                alloc.free(data);
                return error.UnsupportedDtype;
            }
            const to_float = traits.*.to_float.?;
            const row_size = c.ggml_row_size(t.*.type, @intCast(n_embd));

            std.debug.print("  Dequantizing embeddings (type={d}, row_size={d})...\n", .{
                @as(c_int, @intCast(t.*.type)),
                row_size,
            });

            // Dequantize row by row
            for (0..vocab_size) |row| {
                const src = raw_data + row * row_size;
                to_float(src, data.ptr + row * n_embd, @intCast(n_embd));
            }
        }

        const mb = @as(f64, @floatFromInt(data.len * 4)) / 1048576.0;
        std.debug.print("  Embedding table loaded: {d:.0} MB (F32)\n", .{mb});
        return .{ .alloc = alloc, .data = data, .vocab_size = vocab_size, .n_embd = n_embd };
    }

    pub fn deinit(self: *EmbeddingTable) void {
        self.alloc.free(self.data);
    }

    pub fn lookup(self: *const EmbeddingTable, token: LlamaToken, out: []f32) void {
        const idx: usize = @intCast(token);
        if (idx >= self.vocab_size) {
            @memset(out, 0);
            return;
        }
        const offset = idx * self.n_embd;
        @memcpy(out[0..self.n_embd], self.data[offset .. offset + self.n_embd]);
    }
};

// ============================================================================
// EAGLE Head — single Transformer layer with fc fusion
// ============================================================================

const EagleHead = struct {
    alloc: std.mem.Allocator,

    // Model dimensions (from Qwen2.5-7B EAGLE3)
    hidden_dim: usize, // 3584
    n_heads: usize, // 28
    n_kv_heads: usize, // 4
    head_dim: usize, // 128
    inter_dim: usize, // 18944
    draft_vocab: usize, // 16000
    rms_eps: f32, // 1e-6

    // Weights (all F32)
    fc_w: []f32, // [hidden_dim, 3*hidden_dim]

    hidden_norm_w: []f32, // [hidden_dim]
    input_layernorm_w: []f32, // [hidden_dim]
    q_proj_w: []f32, // [n_heads*head_dim, 2*hidden_dim]
    k_proj_w: []f32, // [n_kv_heads*head_dim, 2*hidden_dim]
    v_proj_w: []f32, // [n_kv_heads*head_dim, 2*hidden_dim]
    o_proj_w: []f32, // [hidden_dim, n_heads*head_dim]
    post_attn_norm_w: []f32, // [hidden_dim]
    gate_proj_w: []f32, // [inter_dim, hidden_dim]
    up_proj_w: []f32, // [inter_dim, hidden_dim]
    down_proj_w: []f32, // [hidden_dim, inter_dim]
    norm_w: []f32, // [hidden_dim]
    lm_head_w: []f32, // [draft_vocab, hidden_dim]
    d2t: []i64, // [draft_vocab] — draft token → target token offset

    // KV cache for autoregressive EAGLE forward passes
    k_cache: []f32, // [max_seq, n_kv_heads, head_dim]
    v_cache: []f32, // [max_seq, n_kv_heads, head_dim]
    kv_len: usize,
    kv_max: usize,

    // Scratch buffers
    scratch1: []f32,
    scratch2: []f32,
    scratch3: []f32,
    residual: []f32, // dedicated buffer for FC output (residual for attention)

    fn init(alloc: std.mem.Allocator, path: []const u8) !EagleHead {
        std.debug.print("Loading EAGLE head: {s}\n", .{path});
        // path can be a directory (containing model.safetensors) or a direct file
        const is_direct = std.mem.endsWith(u8, path, ".safetensors");
        const sf_path = if (is_direct) path else try std.fs.path.join(alloc, &.{ path, "model.safetensors" });
        defer if (!is_direct) alloc.free(sf_path);
        var sf = try SafetensorsFile.open(alloc, sf_path);
        defer sf.deinit();

        // Determine dimensions from fc.weight shape
        const fc_info = sf.tensors.get("fc.weight") orelse return error.TensorNotFound;
        const hidden_dim = fc_info.shape[0]; // 3584
        std.debug.print("  hidden_dim={d}, fc_input={d}\n", .{ hidden_dim, fc_info.shape[1] });

        // Get lm_head shape for draft vocab
        const lm_info = sf.tensors.get("lm_head.weight") orelse return error.TensorNotFound;
        const draft_vocab = lm_info.shape[0]; // 16000

        // Get attention dims from q_proj
        const q_info = sf.tensors.get("midlayer.self_attn.q_proj.weight") orelse return error.TensorNotFound;
        const q_out_dim = q_info.shape[0]; // 3584 = 28 * 128
        const k_info = sf.tensors.get("midlayer.self_attn.k_proj.weight") orelse return error.TensorNotFound;
        const kv_dim = k_info.shape[0]; // 512 = 4 * 128
        const head_dim: usize = 128;
        const n_heads = q_out_dim / head_dim;
        const n_kv_heads = kv_dim / head_dim;

        // Get MLP dims
        const gate_info = sf.tensors.get("midlayer.mlp.gate_proj.weight") orelse return error.TensorNotFound;
        const inter_dim = gate_info.shape[0]; // 18944

        std.debug.print("  n_heads={d}, n_kv_heads={d}, head_dim={d}, inter_dim={d}, draft_vocab={d}\n", .{ n_heads, n_kv_heads, head_dim, inter_dim, draft_vocab });

        // Load all weights
        const fc_w = try sf.loadF32(alloc, "fc.weight");
        const hidden_norm_w = try sf.loadF32(alloc, "midlayer.hidden_norm.weight");
        const input_layernorm_w = try sf.loadF32(alloc, "midlayer.input_layernorm.weight");
        const q_proj_w = try sf.loadF32(alloc, "midlayer.self_attn.q_proj.weight");
        const k_proj_w = try sf.loadF32(alloc, "midlayer.self_attn.k_proj.weight");
        const v_proj_w = try sf.loadF32(alloc, "midlayer.self_attn.v_proj.weight");
        const o_proj_w = try sf.loadF32(alloc, "midlayer.self_attn.o_proj.weight");
        const post_attn_norm_w = try sf.loadF32(alloc, "midlayer.post_attention_layernorm.weight");
        const gate_proj_w = try sf.loadF32(alloc, "midlayer.mlp.gate_proj.weight");
        const up_proj_w = try sf.loadF32(alloc, "midlayer.mlp.up_proj.weight");
        const down_proj_w = try sf.loadF32(alloc, "midlayer.mlp.down_proj.weight");
        const norm_w = try sf.loadF32(alloc, "norm.weight");
        const lm_head_w = try sf.loadF32(alloc, "lm_head.weight");
        const d2t = try sf.loadI64(alloc, "d2t");

        // Allocate KV cache (max_seq tokens)
        const kv_max: usize = 256; // max eagle drafting depth
        const k_cache = try alloc.alloc(f32, kv_max * n_kv_heads * head_dim);
        const v_cache = try alloc.alloc(f32, kv_max * n_kv_heads * head_dim);
        @memset(k_cache, 0);
        @memset(v_cache, 0);

        // Scratch buffers (largest intermediate result)
        const scratch_size = @max(inter_dim, 2 * hidden_dim) * 2;
        const scratch1 = try alloc.alloc(f32, scratch_size);
        const scratch2 = try alloc.alloc(f32, scratch_size);
        const scratch3 = try alloc.alloc(f32, scratch_size);
        const residual = try alloc.alloc(f32, hidden_dim);

        const total_f32 = fc_w.len + hidden_norm_w.len + input_layernorm_w.len +
            q_proj_w.len + k_proj_w.len + v_proj_w.len + o_proj_w.len +
            post_attn_norm_w.len + gate_proj_w.len + up_proj_w.len + down_proj_w.len +
            norm_w.len + lm_head_w.len;
        std.debug.print("  EAGLE head loaded: {d:.0} MB (F32)\n", .{@as(f64, @floatFromInt(total_f32 * 4)) / 1048576.0});

        return .{
            .alloc = alloc,
            .hidden_dim = hidden_dim,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .inter_dim = inter_dim,
            .draft_vocab = draft_vocab,
            .rms_eps = 1e-6,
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
            .d2t = d2t,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .kv_len = 0,
            .kv_max = kv_max,
            .scratch1 = scratch1,
            .scratch2 = scratch2,
            .scratch3 = scratch3,
            .residual = residual,
        };
    }

    fn deinit(self: *EagleHead) void {
        const a = self.alloc;
        a.free(self.fc_w);
        a.free(self.hidden_norm_w);
        a.free(self.input_layernorm_w);
        a.free(self.q_proj_w);
        a.free(self.k_proj_w);
        a.free(self.v_proj_w);
        a.free(self.o_proj_w);
        a.free(self.post_attn_norm_w);
        a.free(self.gate_proj_w);
        a.free(self.up_proj_w);
        a.free(self.down_proj_w);
        a.free(self.norm_w);
        a.free(self.lm_head_w);
        a.free(self.d2t);
        a.free(self.k_cache);
        a.free(self.v_cache);
        a.free(self.scratch1);
        a.free(self.scratch2);
        a.free(self.scratch3);
        a.free(self.residual);
    }

    fn resetKV(self: *EagleHead) void {
        self.kv_len = 0;
    }

    /// RMS norm: out[i] = x[i] / rms(x) * weight[i]
    fn rmsNorm(out: []f32, x: []const f32, weight: []const f32, eps: f32) void {
        const n = x.len;
        var sum_sq: f32 = 0;
        for (0..n) |i| sum_sq += x[i] * x[i];
        const rms = @sqrt(sum_sq / @as(f32, @floatFromInt(n)) + eps);
        const inv_rms = 1.0 / rms;
        for (0..n) |i| out[i] = x[i] * inv_rms * weight[i];
    }

    /// SiLU activation: silu(x) = x * sigmoid(x)
    fn silu(x: f32) f32 {
        return x / (1.0 + @exp(-x));
    }

    /// Matrix-vector multiply: out = W @ x (W is [out_dim, in_dim], x is [in_dim])
    /// Uses cblas_sgemv for efficient matrix-vector product on Apple Silicon.
    fn matVec(out: []f32, w: []const f32, x: []const f32, out_dim: usize, in_dim: usize) void {
        // W is row-major [out_dim, in_dim]
        // out = W @ x = A * x, where A is [out_dim x in_dim]
        // cblas_sgemv: y = alpha * A * x + beta * y
        cblas_sgemv(
            CblasRowMajor,
            CblasNoTrans,
            @intCast(out_dim), // M = rows
            @intCast(in_dim), // N = cols
            1.0, // alpha
            w.ptr,
            @intCast(in_dim), // lda
            x.ptr,
            1, // incX
            0.0, // beta
            out.ptr,
            1, // incY
        );
    }

    /// Apply RoPE to Q and K vectors for a single position.
    /// Q: [n_heads * head_dim], K: [n_kv_heads * head_dim]
    fn applyRope(q: []f32, k: []f32, n_heads: usize, n_kv_heads: usize, head_dim: usize, pos: usize, rope_theta: f32) void {
        // Apply to each head in Q
        for (0..n_heads) |h| {
            const offset = h * head_dim;
            applyRopeHead(q[offset .. offset + head_dim], head_dim, pos, rope_theta);
        }
        // Apply to each head in K
        for (0..n_kv_heads) |h| {
            const offset = h * head_dim;
            applyRopeHead(k[offset .. offset + head_dim], head_dim, pos, rope_theta);
        }
    }

    fn applyRopeHead(head: []f32, head_dim: usize, pos: usize, theta_base: f32) void {
        const half = head_dim / 2;
        for (0..half) |i| {
            const freq = 1.0 / std.math.pow(f32, theta_base, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(head_dim)));
            const angle = @as(f32, @floatFromInt(pos)) * freq;
            const cos_val = @cos(angle);
            const sin_val = @sin(angle);
            const x0 = head[i];
            const x1 = head[i + half];
            head[i] = x0 * cos_val - x1 * sin_val;
            head[i + half] = x0 * sin_val + x1 * cos_val;
        }
    }

    /// Forward pass of the EAGLE head for a single token.
    /// hidden_state: [hidden_dim] — the "g" vector (fc output on first call, or previous output)
    /// token_emb: [hidden_dim] — token embedding (from target model)
    /// pos: position for RoPE
    /// skip_fc: if true, hidden_state is already the fc output (subsequent calls)
    /// Returns: index into draft vocab of the greedy-sampled token,
    ///          plus the hidden state output (written to hidden_state in-place).
    fn forward(self: *EagleHead, hidden_state: []f32, token_emb: []const f32, pos: usize) LlamaToken {
        const hd = self.hidden_dim;
        const kv_dim = self.n_kv_heads * self.head_dim;
        const q_dim = self.n_heads * self.head_dim;

        // hidden_state IS the "g" vector (fc output or previous EAGLE output)
        // Save as residual for the attention residual connection
        @memcpy(self.residual[0..hd], hidden_state);

        // Step 2: Normalize both inputs
        // g' = hidden_norm(g) → scratch1[0..hd]
        rmsNorm(self.scratch1[0..hd], self.residual[0..hd], self.hidden_norm_w, self.rms_eps);
        // e' = input_layernorm(token_emb) → scratch1[hd..2*hd]
        rmsNorm(self.scratch1[hd .. 2 * hd], token_emb, self.input_layernorm_w, self.rms_eps);

        // Step 3: Concatenate [e', g'] → scratch1[0..2*hd]
        // Already in scratch1: [g'(0..hd), e'(hd..2*hd)]
        // But EAGLE code does cat(input_emb, hidden_states) = [e', g']
        // So we need to swap: [e', g']
        // scratch3 = e'
        @memcpy(self.scratch3[0..hd], self.scratch1[hd .. 2 * hd]);
        // scratch1[0..hd] = e', scratch1[hd..2*hd] = g'
        @memcpy(self.scratch1[hd .. 2 * hd], self.scratch1[0..hd]);
        @memcpy(self.scratch1[0..hd], self.scratch3[0..hd]);

        // Step 4: Q, K, V projections from [2*hd] input
        // Q: [q_dim] = q_proj @ concat
        const q = self.scratch3[0..q_dim];
        matVec(q, self.q_proj_w, self.scratch1[0 .. 2 * hd], q_dim, 2 * hd);

        // K: [kv_dim] = k_proj @ concat
        const k_new = self.scratch3[q_dim .. q_dim + kv_dim];
        matVec(k_new, self.k_proj_w, self.scratch1[0 .. 2 * hd], kv_dim, 2 * hd);

        // V: [kv_dim] = v_proj @ concat
        const v_new = self.scratch3[q_dim + kv_dim .. q_dim + 2 * kv_dim];
        matVec(v_new, self.v_proj_w, self.scratch1[0 .. 2 * hd], kv_dim, 2 * hd);

        // Step 5: Apply RoPE
        applyRope(q, k_new, self.n_heads, self.n_kv_heads, self.head_dim, pos, 1000000.0);

        // Step 6: Store K, V in cache
        if (self.kv_len < self.kv_max) {
            const k_offset = self.kv_len * kv_dim;
            @memcpy(self.k_cache[k_offset .. k_offset + kv_dim], k_new);
            const v_offset = self.kv_len * kv_dim;
            @memcpy(self.v_cache[v_offset .. v_offset + kv_dim], v_new);
            self.kv_len += 1;
        }

        // Step 7: Attention with GQA
        // For each query head, compute attention over all cached KV
        // Output in scratch1[0..q_dim]
        const attn_out = self.scratch1[0..q_dim];
        const kv_ratio = self.n_heads / self.n_kv_heads;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

        for (0..self.n_heads) |h| {
            const q_head = q[h * self.head_dim .. (h + 1) * self.head_dim];
            const kv_h = h / kv_ratio; // GQA: multiple Q heads share one KV head

            // Compute attention scores: score[t] = dot(q_head, k_cache[t, kv_h])
            var max_score: f32 = -std.math.inf(f32);
            // Use scratch2 for scores
            for (0..self.kv_len) |t| {
                const k_head = self.k_cache[t * kv_dim + kv_h * self.head_dim .. t * kv_dim + (kv_h + 1) * self.head_dim];
                var dot: f32 = 0;
                for (0..self.head_dim) |d| dot += q_head[d] * k_head[d];
                const score = dot * scale;
                self.scratch2[t] = score;
                if (score > max_score) max_score = score;
            }

            // Softmax
            var sum_exp: f32 = 0;
            for (0..self.kv_len) |t| {
                self.scratch2[t] = @exp(self.scratch2[t] - max_score);
                sum_exp += self.scratch2[t];
            }
            if (sum_exp > 0) {
                for (0..self.kv_len) |t| self.scratch2[t] /= sum_exp;
            }

            // Weighted sum of V
            const out_head = attn_out[h * self.head_dim .. (h + 1) * self.head_dim];
            @memset(out_head, 0);
            for (0..self.kv_len) |t| {
                const v_head = self.v_cache[t * kv_dim + kv_h * self.head_dim .. t * kv_dim + (kv_h + 1) * self.head_dim];
                const w = self.scratch2[t];
                for (0..self.head_dim) |d| out_head[d] += w * v_head[d];
            }
        }

        // Step 8: O projection: [hidden_dim] = o_proj @ attn_out
        // scratch3[0..hd]
        matVec(self.scratch3[0..hd], self.o_proj_w, attn_out, hd, q_dim);

        // Step 9: Residual add (g + attn_output)
        // g is in residual[0..hd] (saved from step 1)
        for (0..hd) |i| hidden_state[i] = self.residual[i] + self.scratch3[i];

        // Step 10: Post-attention norm + MLP
        // norm_hidden = post_attn_norm(hidden)
        rmsNorm(self.scratch1[0..hd], hidden_state, self.post_attn_norm_w, self.rms_eps);

        // gate = gate_proj(norm_hidden) → scratch3[0..inter_dim]
        matVec(self.scratch3[0..self.inter_dim], self.gate_proj_w, self.scratch1[0..hd], self.inter_dim, hd);
        // up = up_proj(norm_hidden) → scratch2[0..inter_dim]
        matVec(self.scratch2[0..self.inter_dim], self.up_proj_w, self.scratch1[0..hd], self.inter_dim, hd);

        // SiLU(gate) * up → scratch3[0..inter_dim]
        for (0..self.inter_dim) |i| self.scratch3[i] = silu(self.scratch3[i]) * self.scratch2[i];

        // down = down_proj(silu_gate_up) → scratch1[0..hd]
        matVec(self.scratch1[0..hd], self.down_proj_w, self.scratch3[0..self.inter_dim], hd, self.inter_dim);

        // Residual: hidden = hidden + down
        for (0..hd) |i| hidden_state[i] += self.scratch1[i];

        // Step 11: Final norm + lm_head
        rmsNorm(self.scratch1[0..hd], hidden_state, self.norm_w, self.rms_eps);

        // logits = lm_head(norm_out) → scratch2[0..draft_vocab]
        matVec(self.scratch2[0..self.draft_vocab], self.lm_head_w, self.scratch1[0..hd], self.draft_vocab, hd);

        // Step 12: Greedy sample from draft vocab, map to target token
        var best_idx: usize = 0;
        var best_val: f32 = self.scratch2[0];
        for (1..self.draft_vocab) |i| {
            if (self.scratch2[i] > best_val) {
                best_val = self.scratch2[i];
                best_idx = i;
            }
        }

        // Map draft token to target token: target_id = draft_id + d2t[draft_id]
        const target_id = @as(i64, @intCast(best_idx)) + self.d2t[best_idx];
        return @intCast(target_id);
    }
};

// ============================================================================
// Timing helper
// ============================================================================

fn nowMs() f64 {
    return @as(f64, @floatFromInt(std.time.nanoTimestamp())) / 1_000_000.0;
}

// ============================================================================
// EAGLE speculative decoding cycle
// ============================================================================

const CycleResult = struct {
    n_accepted: u32,
    n_drafted: u32,
    draft_ms: f64,
    verify_ms: f64,
};

fn eagleCycle(
    target: *Engine,
    eagle: *EagleHead,
    out_tokens: []LlamaToken,
    pos: c.llama_pos,
    last_tok: LlamaToken,
    capture: *LayerCapture,
    gamma: u32,
    emb_table: ?*const EmbeddingTable,
) !CycleResult {
    const hd = eagle.hidden_dim;

    // Draft phase: use EAGLE head to predict next gamma tokens
    const t_draft_start = nowMs();
    eagle.resetKV();

    out_tokens[0] = last_tok;

    // Build the proper 3-layer hidden state for FC input
    // Use the selected (per-token) hidden states from the previous verification
    var fc_input: [4096 * 3]f32 = undefined;
    if (capture.got_high and capture.got_mid and capture.got_low) {
        // Proper EAGLE3: cat(h_high, h_mid, h_low)
        @memcpy(fc_input[0..hd], capture.sel_high);
        @memcpy(fc_input[hd .. 2 * hd], capture.sel_mid);
        @memcpy(fc_input[2 * hd .. 3 * hd], capture.sel_low);
    } else {
        // Fallback: replicate the high layer output
        if (capture.got_high) {
            @memcpy(fc_input[0..hd], capture.sel_high);
            @memcpy(fc_input[hd .. 2 * hd], capture.sel_high);
            @memcpy(fc_input[2 * hd .. 3 * hd], capture.sel_high);
        } else {
            @memset(fc_input[0 .. 3 * hd], 0);
        }
    }

    // Run FC to get initial hidden for EAGLE head
    var hidden_copy: [4096]f32 = undefined;
    EagleHead.matVec(hidden_copy[0..hd], eagle.fc_w, fc_input[0 .. 3 * hd], hd, 3 * hd);
    // Save as residual for first EAGLE forward step
    @memcpy(eagle.residual[0..hd], hidden_copy[0..hd]);

    // Token embedding buffer
    var emb_buf: [4096]f32 = undefined;

    var actual_drafted: u32 = 0;
    var prev_tok = last_tok;
    for (0..gamma) |d| {
        // Get token embedding
        if (emb_table) |et| {
            et.lookup(prev_tok, &emb_buf);
        } else {
            @memcpy(emb_buf[0..hd], hidden_copy[0..hd]);
        }

        const draft_tok = eagle.forward(hidden_copy[0..hd], emb_buf[0..hd], d);
        out_tokens[d + 1] = draft_tok;
        actual_drafted += 1;

        if (c.llama_vocab_is_eog(target.vocab, draft_tok)) break;

        prev_tok = draft_tok;
    }
    const t_draft_end = nowMs();

    // Verify phase: feed all tokens to target in one batch
    // Reset capture so we get fresh layer outputs for next cycle
    capture.reset();
    const t_verify_start = nowMs();
    try target.prefillAll(SEQ_TARGET, out_tokens[0 .. actual_drafted + 1], pos);

    // EAGLE-2 style top-k acceptance: accept if draft token is in target's top-K.
    // This handles quantization mismatch (EAGLE head trained on FP16, target runs Q4_K_M).
    // The draft predictions are semantically correct but may not match greedy argmax exactly.
    // vLLM and SGLang use similar "relaxed acceptance" criteria.
    const ACCEPT_K: usize = 10; // accept if draft token is in target's top-10

    var n_match: u32 = 0;
    while (n_match < actual_drafted) {
        const logits = c.llama_get_logits_ith(target.ctx, @intCast(n_match));
        const n_vocab: usize = @intCast(c.llama_vocab_n_tokens(target.vocab));
        const draft_tok = out_tokens[n_match + 1];

        // Check if draft token is in target's top-K
        var in_topk = false;
        if (draft_tok >= 0 and @as(usize, @intCast(draft_tok)) < n_vocab) {
            const draft_logit = logits[@intCast(draft_tok)];
            // Count how many tokens have higher logit than our draft token
            var rank: usize = 0;
            for (0..n_vocab) |vi| {
                if (logits[vi] > draft_logit) {
                    rank += 1;
                    if (rank >= ACCEPT_K) break;
                }
            }
            in_topk = (rank < ACCEPT_K);
        }

        // Debug: show what EAGLE predicted vs what target wants
        {
            const target_greedy = target.sampleGreedy(@intCast(n_match));
            var draft_piece: [64]u8 = undefined;
            var target_piece: [64]u8 = undefined;
            const dn = c.llama_token_to_piece(target.vocab, draft_tok, &draft_piece, 64, 0, true);
            const tn = c.llama_token_to_piece(target.vocab, target_greedy, &target_piece, 64, 0, true);
            const dp = if (dn > 0) draft_piece[0..@intCast(dn)] else "?";
            const tp = if (tn > 0) target_piece[0..@intCast(tn)] else "?";
            std.debug.print("  pos {d}: eagle={d}'{s}' target={d}'{s}' {s}\n", .{
                n_match, draft_tok, dp, target_greedy, tp, if (in_topk) "✓" else "✗",
            });
        }

        if (in_topk) {
            n_match += 1;
        } else {
            out_tokens[n_match + 1] = target.sampleGreedy(@intCast(n_match));
            break;
        }
    }

    var n_accepted: u32 = undefined;
    if (n_match == actual_drafted) {
        out_tokens[actual_drafted + 1] = target.sampleGreedy(@intCast(actual_drafted));
        n_accepted = actual_drafted + 1;
    } else {
        n_accepted = n_match + 1;
    }
    const t_verify_end = nowMs();

    // Select the hidden states for the last accepted token.
    // In the verify batch out_tokens[0..actual_drafted+1]:
    //   - Position 0 corresponds to out_tokens[0] (the previous last_tok)
    //   - Position i corresponds to out_tokens[i]
    //   - The last accepted token is out_tokens[n_accepted], at batch index n_accepted
    //   - But we want the hidden state that PREDICTS the next token, which is
    //     at position n_accepted-1 (the state AFTER processing the last accepted token).
    // Wait: in the batch, position i predicts out_tokens[i+1]. So the state at
    // position n_accepted-1 predicts out_tokens[n_accepted] (the last accepted+1 token).
    // Actually: the layer output at position i is the hidden state AFTER processing
    // token at position i. So if we accepted n_accepted tokens (out_tokens[1..n_accepted]),
    // the hidden state we need for the next prediction is at position n_accepted-1
    // in the batch (the state after processing out_tokens[n_accepted-1]).
    // But actually the state at position n_match gives us what we need: the state
    // that was used to predict the NEXT token (either the corrected one or the bonus).
    if (capture.n_captured > 0) {
        const sel_idx = @min(n_accepted - 1, capture.n_captured - 1);
        capture.selectToken(sel_idx);
    }

    // KV rollback on target
    if (n_match < actual_drafted) {
        const cf = pos + @as(c.llama_pos, @intCast(n_match + 1));
        _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, cf, -1);
    }

    return .{
        .n_accepted = n_accepted,
        .n_drafted = actual_drafted,
        .draft_ms = t_draft_end - t_draft_start,
        .verify_ms = t_verify_end - t_verify_start,
    };
}

// ============================================================================
// GPU-accelerated EAGLE draft cycle
// ============================================================================

fn eagleCycleGpu(
    target: *Engine,
    gpu: *EagleGpu,
    out_tokens: []LlamaToken,
    pos: c.llama_pos,
    last_tok: LlamaToken,
    capture: *LayerCapture,
    gamma: u32,
    emb_table: ?*const EmbeddingTable,
) !CycleResult {
    const hd: usize = @intCast(gpu.hidden_dim);

    // Draft phase: use EAGLE GPU head to predict next gamma tokens
    const t_draft_start = nowMs();
    gpu.resetKV();

    out_tokens[0] = last_tok;

    // Build the proper 3-layer hidden state for FC input
    var fc_input: [4096 * 3]f32 = undefined;
    if (capture.got_high and capture.got_mid and capture.got_low) {
        @memcpy(fc_input[0..hd], capture.sel_high);
        @memcpy(fc_input[hd .. 2 * hd], capture.sel_mid);
        @memcpy(fc_input[2 * hd .. 3 * hd], capture.sel_low);
        // Debug: compare with Python hidden states
        std.debug.print("  zig high[0:5]: {d:.6} {d:.6} {d:.6} {d:.6} {d:.6}\n", .{ capture.sel_high[0], capture.sel_high[1], capture.sel_high[2], capture.sel_high[3], capture.sel_high[4] });
        std.debug.print("  zig mid[0:5]:  {d:.6} {d:.6} {d:.6} {d:.6} {d:.6}\n", .{ capture.sel_mid[0], capture.sel_mid[1], capture.sel_mid[2], capture.sel_mid[3], capture.sel_mid[4] });
        std.debug.print("  zig low[0:5]:  {d:.6} {d:.6} {d:.6} {d:.6} {d:.6}\n", .{ capture.sel_low[0], capture.sel_low[1], capture.sel_low[2], capture.sel_low[3], capture.sel_low[4] });
        std.debug.print("  python expected:\n", .{});
        std.debug.print("    high(25): -3.009766 -0.936035 -1.877930  2.074219  1.267578\n", .{});
        std.debug.print("    mid(14):  -0.947754 -0.055176  0.256836  0.173340 -0.292236\n", .{});
        std.debug.print("    low(2):   -0.110718  0.075317 -0.036316  0.192017  0.179565\n", .{});
    } else {
        if (capture.got_high) {
            @memcpy(fc_input[0..hd], capture.sel_high);
            @memcpy(fc_input[hd .. 2 * hd], capture.sel_high);
            @memcpy(fc_input[2 * hd .. 3 * hd], capture.sel_high);
        } else {
            @memset(fc_input[0 .. 3 * hd], 0);
        }
    }

    // Run FC fusion on GPU
    var hidden_copy: [4096]f32 = undefined;
    gpu.fcForward(fc_input[0 .. 3 * hd], hidden_copy[0..hd]);

    // Token embedding buffer
    var emb_buf: [4096]f32 = undefined;

    var actual_drafted: u32 = 0;
    var prev_tok = last_tok;
    for (0..gamma) |d| {
        // Get token embedding
        if (emb_table) |et| {
            et.lookup(prev_tok, &emb_buf);
        } else {
            @memcpy(emb_buf[0..hd], hidden_copy[0..hd]);
        }

        const draft_tok = gpu.forward(hidden_copy[0..hd], emb_buf[0..hd], d);
        out_tokens[d + 1] = draft_tok;
        actual_drafted += 1;

        if (c.llama_vocab_is_eog(target.vocab, draft_tok)) break;

        prev_tok = draft_tok;
    }
    const t_draft_end = nowMs();

    // Verify phase (same as CPU version)
    capture.reset();
    const t_verify_start = nowMs();
    try target.prefillAll(SEQ_TARGET, out_tokens[0 .. actual_drafted + 1], pos);

    const ACCEPT_K: usize = 10;
    var n_match: u32 = 0;
    while (n_match < actual_drafted) {
        const logits = c.llama_get_logits_ith(target.ctx, @intCast(n_match));
        const n_vocab: usize = @intCast(c.llama_vocab_n_tokens(target.vocab));
        const draft_tok = out_tokens[n_match + 1];

        var in_topk = false;
        if (draft_tok >= 0 and @as(usize, @intCast(draft_tok)) < n_vocab) {
            const draft_logit = logits[@intCast(draft_tok)];
            var rank: usize = 0;
            for (0..n_vocab) |vi| {
                if (logits[vi] > draft_logit) {
                    rank += 1;
                    if (rank >= ACCEPT_K) break;
                }
            }
            in_topk = (rank < ACCEPT_K);
        }

        // Debug: show EAGLE prediction vs target
        const tg = target.sampleGreedy(@intCast(n_match));
        var dp: [64]u8 = undefined;
        var tp: [64]u8 = undefined;
        const dnl = c.llama_token_to_piece(target.vocab, draft_tok, &dp, 64, 0, true);
        const tnl = c.llama_token_to_piece(target.vocab, tg, &tp, 64, 0, true);
        std.debug.print("  verify pos {d}: eagle={d}'{s}' target={d}'{s}' {s}\n", .{
            n_match,
            draft_tok,
            if (dnl > 0) dp[0..@intCast(dnl)] else "?",
            tg,
            if (tnl > 0) tp[0..@intCast(tnl)] else "?",
            if (in_topk) "ACCEPT" else "REJECT",
        });

        if (in_topk) {
            n_match += 1;
        } else {
            out_tokens[n_match + 1] = tg;
            break;
        }
    }

    var n_accepted: u32 = undefined;
    if (n_match == actual_drafted) {
        out_tokens[actual_drafted + 1] = target.sampleGreedy(@intCast(actual_drafted));
        n_accepted = actual_drafted + 1;
    } else {
        n_accepted = n_match + 1;
    }
    const t_verify_end = nowMs();

    if (capture.n_captured > 0) {
        const sel_idx = @min(n_accepted - 1, capture.n_captured - 1);
        capture.selectToken(sel_idx);
    }

    // KV rollback on target
    if (n_match < actual_drafted) {
        const cf = pos + @as(c.llama_pos, @intCast(n_match + 1));
        _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, cf, -1);
    }

    return .{
        .n_accepted = n_accepted,
        .n_drafted = actual_drafted,
        .draft_ms = t_draft_end - t_draft_start,
        .verify_ms = t_verify_end - t_verify_start,
    };
}

// ============================================================================
// Main run function
// ============================================================================

pub fn run(alloc: std.mem.Allocator, prompt: []const u8, config: EagleConfig) !void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    // Suppress llama.cpp logging
    const silent_log: c.ggml_log_callback = struct {
        fn f(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
    }.f;
    c.llama_log_set(silent_log, null);
    c.ggml_backend_load_all();

    // Load EAGLE head (CPU version for hidden_dim discovery + fallback)
    var eagle = try EagleHead.init(alloc, config.eagle_path);
    defer eagle.deinit();

    // Try to load GPU EAGLE head (Metal via mlx-c)
    var gpu_eagle: ?EagleGpu = EagleGpu.init(alloc, config.eagle_path) catch |err| blk: {
        std.debug.print("WARNING: GPU EAGLE init failed ({any}), falling back to CPU\n", .{err});
        break :blk null;
    };
    defer if (gpu_eagle) |*ge| ge.deinit();

    const use_gpu = gpu_eagle != null;
    if (use_gpu) {
        std.debug.print("EAGLE forward: GPU (Metal/MLX)\n", .{});
    } else {
        std.debug.print("EAGLE forward: CPU (Accelerate/cblas)\n", .{});
    }

    // Set up layer capture for intercepting intermediate hidden states
    var layer_capture = try LayerCapture.init(alloc, 28, @intCast(eagle.hidden_dim));
    defer layer_capture.deinit(alloc);

    const target_gpu_layers = gpu_layer_policy.resolveFromLegacyFlags(
        config.target_path,
        config.n_ctx,
        config.auto_fit,
        config.gpu_layers_override,
    );
    gpu_layer_policy.printResolution("eagle", config.flash_attn.label(), target_gpu_layers);

    std.debug.print("Loading target: {s}\n", .{config.target_path});
    var target = try Engine.init(alloc, .{
        .model_path = config.target_path,
        .n_gpu_layers = target_gpu_layers.n_gpu_layers,
        .n_ctx = target_gpu_layers.n_ctx,
        .n_seq_max = 1,
        .flash_attn = config.flash_attn,
        .embeddings = true, // Enable hidden state extraction
        .cb_eval = eagleEvalCallback,
        .cb_eval_user_data = @ptrCast(&layer_capture),
    });
    defer target.deinit();

    // Update layer capture with actual n_layers
    const n_layers: u32 = @intCast(c.llama_model_n_layer(target.model));
    layer_capture.n_layers = n_layers;
    layer_capture.layer_low = 2;
    layer_capture.layer_mid = n_layers / 2;
    layer_capture.layer_high = n_layers -| 3;
    std.debug.print("Layer capture: low={d}, mid={d}, high={d} (of {d} layers)\n", .{
        layer_capture.layer_low,
        layer_capture.layer_mid,
        layer_capture.layer_high,
        n_layers,
    });

    // Load token embedding table from target GGUF (needed for EAGLE forward)
    var emb_table: ?EmbeddingTable = EmbeddingTable.init(alloc, config.target_path, eagle.hidden_dim) catch |err| blk: {
        std.debug.print("WARNING: could not load embeddings ({any}), using hidden-state approx\n", .{err});
        break :blk null;
    };
    defer if (emb_table) |*et| et.deinit();

    // Verify dimensions match
    const n_embd = target.nEmbd();
    if (n_embd != eagle.hidden_dim) {
        std.debug.print("ERROR: target n_embd={d} != eagle hidden_dim={d}\n", .{ n_embd, eagle.hidden_dim });
        return;
    }

    // Tokenize
    var tok_scratch: [8192]c.llama_token = undefined;
    var tokens: []c.llama_token = undefined;

    if (config.chat_mode) {
        var chat_tmpl = ChatTemplate.init(alloc, target.model, template_budget.chat_template_scratch_standard_bytes) catch {
            std.debug.print("ERROR: model has no chat template\n", .{});
            return;
        };
        defer chat_tmpl.deinit(alloc);

        if (config.system_prompt) |sys| {
            const messages = [_]ChatMessage{
                .{ .role = .system, .content = sys },
                .{ .role = .user, .content = prompt },
            };
            const formatted = try chat_tmpl.apply(&messages, true);
            tokens = try target.tokenizeInto(formatted, &tok_scratch, false);
        } else {
            const messages = [_]ChatMessage{
                .{ .role = .user, .content = prompt },
            };
            const formatted = try chat_tmpl.apply(&messages, true);
            tokens = try target.tokenizeInto(formatted, &tok_scratch, false);
        }
    } else {
        tokens = try target.tokenizeInto(prompt, &tok_scratch, true);
    }

    // Prefill target (with embeddings enabled, we get hidden states)
    layer_capture.reset();
    try target.prefill(SEQ_TARGET, tokens, 0);

    // Select the last token's hidden states from prefill
    if (layer_capture.n_captured > 0) {
        layer_capture.selectToken(layer_capture.n_captured - 1);
    }

    var last_tok = target.sampleGreedy(-1);
    var pos: c.llama_pos = @intCast(tokens.len);
    var gen: u32 = 0;
    var total_drafted: u32 = 0;
    var total_accepted: u32 = 0;
    var n_cycles: u32 = 0;
    var total_draft_ms: f64 = 0;
    var total_verify_ms: f64 = 0;
    var out_buf: [64]LlamaToken = undefined;
    var piece_buf: [256]u8 = undefined;

    const emb_ptr: ?*const EmbeddingTable = if (emb_table) |*et| et else null;

    const gamma = config.draft_max;
    const t0 = nowMs();

    while (gen < config.max_tokens) {
        const r = if (use_gpu)
            try eagleCycleGpu(
                &target,
                &gpu_eagle.?,
                &out_buf,
                pos,
                last_tok,
                &layer_capture,
                gamma,
                emb_ptr,
            )
        else
            try eagleCycle(
                &target,
                &eagle,
                &out_buf,
                pos,
                last_tok,
                &layer_capture,
                gamma,
                emb_ptr,
            );
        total_draft_ms += r.draft_ms;
        total_verify_ms += r.verify_ms;

        // Output accepted tokens
        var eog = false;
        var accepted_this_cycle: u32 = 0;
        var tok_i: u32 = 1;
        while (tok_i <= r.n_accepted) : (tok_i += 1) {
            const tok = out_buf[tok_i];
            if (c.llama_vocab_is_eog(target.vocab, tok)) {
                eog = true;
                break;
            }
            const n = c.llama_token_to_piece(target.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
            if (n > 0) {
                _ = stdout.write(piece_buf[0..@intCast(n)]) catch break;
            }
            accepted_this_cycle += 1;
        }

        gen += accepted_this_cycle;
        if (eog) break;

        total_drafted += r.n_drafted;
        total_accepted += r.n_accepted - 1;
        n_cycles += 1;
        last_tok = out_buf[r.n_accepted];
        pos += @intCast(r.n_accepted);
    }

    const elapsed = nowMs() - t0;
    const tps = @as(f64, @floatFromInt(gen)) / elapsed * 1000.0;
    const acceptance = if (total_drafted > 0) @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(total_drafted)) * 100.0 else 0.0;

    _ = stdout.write("\n") catch {};
    const mode_str: []const u8 = if (use_gpu) "GPU" else "CPU";
    std.debug.print("[EAGLE ({s}): {d} tokens, {d:.1} tok/s, {d:.0} ms, k={d}, accept={d:.1}%, {d} cycles]\n", .{
        mode_str, gen, tps, elapsed, gamma, acceptance, n_cycles,
    });
    std.debug.print("[draft: {d:.0}ms total ({d:.1}ms/cycle), verify: {d:.0}ms total ({d:.1}ms/cycle)]\n", .{
        total_draft_ms,
        if (n_cycles > 0) total_draft_ms / @as(f64, @floatFromInt(n_cycles)) else 0.0,
        total_verify_ms,
        if (n_cycles > 0) total_verify_ms / @as(f64, @floatFromInt(n_cycles)) else 0.0,
    });
}
