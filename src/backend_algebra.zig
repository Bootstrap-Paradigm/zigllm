// backend_algebra.zig — Kernel-Algebra Compiler Backend
//
// This is the integration of ALL spike work (S1-S10) into a real inference backend.
// Unlike backend_ggml (llama.cpp wrapper) or backend_mlx (MLX-C wrapper),
// this backend uses OUR compiler pipeline:
//
//   safetensors → graph → classify → match → fuse → memory plan → dispatch
//
// Phase 1: Uses MLX-C as kernel provider (already integrated)
// Phase 2: Direct Metal API dispatch with simdgroup/ZINC kernels
// Phase 3: Multi-backend (Metal + CUDA + CPU)
//
// Design principles:
//   - No hardcoded model architecture (reads from safetensors metadata)
//   - No Python dependency at runtime
//   - Zero malloc in inference loop (arena pre-allocated)
//   - Fusion decisions driven by CostStore (not just algebra)
//   - Near-miss advisories printed at init time

const std = @import("std");
const build_config = @import("config");
const vt = @import("kernel_vtable");
const ggml_token_kernel = @import("ggml_token_kernel").kernel;
const mfa_gemm_bench_kernel = @import("mfa_gemm_bench").kernel;
const algebra_rms_norm_probe_kernel = @import("algebra_rms_norm_probe").kernel;
// Relative import (not named module) so that `gguf_reader.zig` is pulled in
// exactly once across the entire main module graph. When this file was a
// named `gguf_reader` module, relative imports from detect.zig / moe_detect.zig
// / serve_request_spine.zig tripped Zig 0.15.2's one-file-one-module rule.
// See docs/algebra_endgame_research_2026_04_19.md §3.2 (revised plan).
const gguf_reader = @import("intake/gguf_reader.zig");
const tensor = @import("ir/tensor.zig");
const llama_mod = @import("c");
const engine_mod = @import("engine");
const unified_algebra = @import("backend_algebra_unified.zig");
const import_artifact_witness = @import("artifact/import_artifact_witness.zig");
const mlx_quant_evidence = @import("backend_mlx_quant_evidence.zig");
const decode_validator_mod = if (build_config.use_mfa)
    @import("engine/decode_validator.zig")
else
    @import("engine/decode_validator_stub.zig");

const Engine = engine_mod.Engine;
const EngineConfig = engine_mod.EngineConfig;
const LlamaToken = engine_mod.LlamaToken;
const LlamaSeqId = engine_mod.LlamaSeqId;
const llama = llama_mod.c;
const LlamaApiError = llama_mod.Error;

/// Small adapter so DecodeValidator.printReport (writer.print) can drive a
/// std.fs.File handle directly without pulling in the full writer API.
const FileLineWriter = struct {
    file: std.fs.File,
    pub fn print(w: FileLineWriter, comptime fmt: []const u8, args: anytype) !void {
        var local_buf: [512]u8 = undefined;
        const s = try std.fmt.bufPrint(&local_buf, fmt, args);
        _ = try w.file.write(s);
    }
};

// ============================================================================
// MLX-C bindings (Phase 1 kernel provider)
// ============================================================================
const c = @cImport({
    @cInclude("mlx/c/mlx.h");
});

const stream_t = c.mlx_stream;

// ============================================================================
// Tokenizer (llama.cpp, same as other backends)
// ============================================================================
extern "c" fn tok_load(path: [*:0]const u8) ?*anyopaque;
extern "c" fn tok_free(handle: ?*anyopaque) void;
extern "c" fn tok_encode(handle: ?*anyopaque, text: [*:0]const u8, out_ids: [*]i32, max_ids: i32, add_special: c_int, parse_special: c_int) i32;
extern "c" fn tok_decode(handle: ?*anyopaque, ids: [*]const i32, n_ids: i32, unparse_special: c_int) ?[*:0]u8;
extern "c" fn tok_free_string(s: [*:0]u8) void;
extern "c" fn minja_render(template_src: [*:0]const u8, context_json: [*:0]const u8) ?[*:0]u8;
extern "c" fn minja_free(s: [*:0]u8) void;

// ============================================================================
// Op types (from our 5-case classification + FUSED)
// ============================================================================
const OpCase = enum {
    contraction, // GEMM, linear, conv
    pointwise, // SiLU, GELU, add, mul
    reduction, // RMSNorm, LayerNorm, softmax
    permutation, // transpose, reshape
    datadep, // embedding, gather, scatter
    fused, // FlashAttention, fused kernels
};

// ============================================================================
// Dispatch plan entry (output of our compiler)
// ============================================================================
const DispatchEntry = struct {
    name: []const u8,
    op_case: OpCase,
    kernel_name: []const u8, // which kernel from registry
    input_slots: [4]u8, // arena slot indices for inputs
    output_slot: u8, // arena slot index for output
    weight_name: ?[]const u8, // safetensors key (null for non-weight ops)
    is_fused: bool, // was this created by fusion pass?
    is_comm: bool, // is this a communication op (AllReduce)?
    estimated_ms: f32, // from roofline cost model
};

// ============================================================================
// Arena: pre-allocated memory (from S2 memory planner)
// ============================================================================
const Arena = struct {
    ptr: [*]u8,
    size: usize,
    slot_offsets: [16]usize, // up to 16 buffer slots
    slot_sizes: [16]usize,
    n_slots: u8,

    fn init(total_size: usize) !Arena {
        const ptr = std.heap.page_allocator.alloc(u8, total_size) catch return error.OutOfMemory;
        return Arena{
            .ptr = ptr.ptr,
            .size = total_size,
            .slot_offsets = [_]usize{0} ** 16,
            .slot_sizes = [_]usize{0} ** 16,
            .n_slots = 0,
        };
    }

    fn deinit(self: *Arena) void {
        std.heap.page_allocator.free(self.ptr[0..self.size]);
    }

    fn slotPtr(self: *const Arena, slot: u8) [*]u8 {
        return self.ptr + self.slot_offsets[slot];
    }
};

// ============================================================================
// Model config (auto-detected from safetensors, not hardcoded)
// ============================================================================

/// Optional MoE hyperparameters. Present for sparse models (Qwen3-30B-A3B,
/// DeepSeek-V3, Mixtral). null for dense models.
const MoeConfig = struct {
    num_experts: u32,
    num_experts_per_tok: u32,
    /// Expert-branch FFN dim (often = intermediate_size but some archs differ).
    expert_intermediate_size: u32,
};

const ModelConfig = struct {
    hidden_size: u32,
    intermediate_size: u32,
    num_attention_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    num_layers: u32,
    vocab_size: u32,
    rope_theta: f32 = 10000.0,
    rms_norm_eps: f32 = 1e-6,
    /// MoE hyperparameters, null for dense models.
    moe: ?MoeConfig = null,
    /// Source of this config for diagnostics ("gguf", "path_heuristic", "default").
    source: []const u8 = "default",
    /// Architecture string (from general.architecture or inferred).
    arch: []const u8 = "unknown",
    // Derived
    qkv_fused_dim: u32 = 0, // num_heads*head_dim + 2*num_kv_heads*head_dim
    gate_up_fused_dim: u32 = 0, // 2 * intermediate_size

    fn init(hidden: u32, inter: u32, nh: u32, nkv: u32, hd: u32, nl: u32, vocab: u32) ModelConfig {
        return ModelConfig{
            .hidden_size = hidden,
            .intermediate_size = inter,
            .num_attention_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = hd,
            .num_layers = nl,
            .vocab_size = vocab,
            .qkv_fused_dim = nh * hd + 2 * nkv * hd,
            .gate_up_fused_dim = 2 * inter,
        };
    }

    /// Finalize derived fields after metadata-based construction.
    fn finalize(self: *ModelConfig) void {
        self.qkv_fused_dim = self.num_attention_heads * self.head_dim +
            2 * self.num_kv_heads * self.head_dim;
        self.gate_up_fused_dim = 2 * self.intermediate_size;
    }
};

// ============================================================================
// Model config auto-detection from GGUF metadata (T3) → path heuristic fallback
// ============================================================================

/// Read arch + hyperparameters from GGUF metadata. Returns null on any
/// parse failure so caller can fall back to path keyword heuristic.
///
/// Supported architectures (tested):
///   llama, qwen2, qwen3 (dense + MoE), gemma3, bert (bge-m3 via llama fork)
///
/// Unknown arch → uses generic `{arch}.*` key lookup; succeeds if KVs exist.
fn detectModelConfigFromGguf(path_z: [*:0]const u8, allocator: std.mem.Allocator) ?ModelConfig {
    const path = std.mem.span(path_z);
    var meta = gguf_reader.readFile(path, allocator) catch return null;
    defer meta.deinit();

    const arch = meta.architecture() orelse return null;

    var buf: [128]u8 = undefined;
    const hidden = meta.archU32("embedding_length", &buf) orelse return null;
    const layers = meta.archU32("block_count", &buf) orelse return null;
    const heads = meta.archU32("attention.head_count", &buf) orelse return null;
    const kv_heads = meta.archU32("attention.head_count_kv", &buf) orelse heads;
    const ffn = meta.archU32("feed_forward_length", &buf) orelse (4 * hidden);

    // head_dim: prefer attention.key_length; else derive from hidden/heads.
    const head_dim = meta.archU32("attention.key_length", &buf) orelse
        (hidden / heads);

    // vocab_size: try explicit KV; else token array length.
    var vocab: u32 = 0;
    if (meta.archU32("vocab_size", &buf)) |v| vocab = v;
    if (vocab == 0) {
        if (meta.get("tokenizer.ggml.tokens")) |v| {
            if (v == .array) vocab = @intCast(v.array.length);
        }
    }
    if (vocab == 0) vocab = 32000; // last-resort default

    var cfg = ModelConfig.init(hidden, ffn, heads, kv_heads, head_dim, layers, vocab);

    // Optional rope + eps.
    if (meta.archF32("rope.freq_base", &buf)) |v| cfg.rope_theta = v;
    if (meta.archF32("attention.layer_norm_rms_epsilon", &buf)) |v| cfg.rms_norm_eps = v;

    // MoE detection. Keys per llama.cpp convention:
    //   {arch}.expert_count, {arch}.expert_used_count, {arch}.expert_feed_forward_length
    if (meta.archU32("expert_count", &buf)) |n_exp| {
        if (n_exp > 0) {
            const per_tok = meta.archU32("expert_used_count", &buf) orelse 2;
            const exp_ff = meta.archU32("expert_feed_forward_length", &buf) orelse ffn;
            cfg.moe = .{
                .num_experts = n_exp,
                .num_experts_per_tok = per_tok,
                .expert_intermediate_size = exp_ff,
            };
        }
    }

    // Copy arch string into an arena-free spot. We use the allocator to
    // dupe since meta goes out of scope. But meta.deinit frees the arena;
    // use the module-level allocator for `arch` strings instead.
    const arch_dup = allocator.dupe(u8, arch) catch "<oom>";
    cfg.arch = arch_dup;
    cfg.source = "gguf";
    cfg.finalize();
    return cfg;
}

fn detectModelConfig(model_path: ?[*:0]const u8) ModelConfig {
    const path = model_path orelse return ModelConfig.init(896, 4864, 14, 2, 64, 24, 151936);
    const path_slice = std.mem.span(path);

    if (std.mem.indexOf(u8, path_slice, "SmolLM-135M") != null)
        return ModelConfig.init(576, 1536, 9, 3, 64, 30, 49152);
    // Qwen3-Embedding / Octen-Embedding (Qwen3 0.6B arch: hidden 1024, L=28, heads 16, kv 8, head_dim 128)
    if (std.mem.indexOf(u8, path_slice, "Octen-Embedding") != null or std.mem.indexOf(u8, path_slice, "Qwen3-Embedding") != null)
        return ModelConfig.init(1024, 3072, 16, 8, 128, 28, 151669);
    // Qwen3-8B: hidden 4096, FFN 12288, heads 32, kv 8, head_dim 128, L=36 (verified via GGUF peek)
    if (std.mem.indexOf(u8, path_slice, "Qwen3-8B") != null)
        return ModelConfig.init(4096, 12288, 32, 8, 128, 36, 151936);
    // Gemma-3-4B: hidden 2560, FFN 10240, heads 8, kv 4, head_dim 256, L=34, vocab=262144
    if (std.mem.indexOf(u8, path_slice, "gemma-3-4b") != null or std.mem.indexOf(u8, path_slice, "gemma-3-4B") != null)
        return ModelConfig.init(2560, 10240, 8, 4, 256, 34, 262144);
    // Gemma-3-1B: hidden 1152, FFN 6912, heads 4, kv 1, head_dim 256, L=26
    if (std.mem.indexOf(u8, path_slice, "gemma-3-1b") != null or std.mem.indexOf(u8, path_slice, "gemma-3-1B") != null)
        return ModelConfig.init(1152, 6912, 4, 1, 256, 26, 262144);
    if (std.mem.indexOf(u8, path_slice, "0.5B") != null)
        return ModelConfig.init(896, 4864, 14, 2, 64, 24, 151936);
    if (std.mem.indexOf(u8, path_slice, "1.5B") != null)
        return ModelConfig.init(1536, 8960, 12, 2, 128, 28, 151936);
    if (std.mem.indexOf(u8, path_slice, "7B") != null)
        return ModelConfig.init(3584, 18944, 28, 4, 128, 28, 152064);
    return ModelConfig.init(896, 4864, 14, 2, 64, 24, 151936);
}

// ============================================================================
// Hardware + Kernel Properties (from kernel_schema/*.json)
// ============================================================================
// Each kernel declares its own performance characteristics.
// The compiler uses these to select the best kernel per op.

const RooflineBound = enum { compute, bandwidth };
const ComputeUnit = enum { gpu, ane, cpu };

/// M1 Max hardware topology (from kernel_schema/hardware/m1_max.json)
const HW_GPU_PEAK_TFLOPS: f64 = 10.6; // fp16
const HW_GPU_BW_GBPS: f64 = 400.0; // GB/s
const HW_ANE_PEAK_TFLOPS: f64 = 4.37; // measured at b128
const HW_ANE_BW_GBPS: f64 = 400.0;

/// Kernel performance profile (from kernel_schema/kernels/*.json)
const KernelProfile = struct {
    name: []const u8,
    peak_util: f32, // fraction of hardware peak achieved
    min_M: u32, // minimum efficient M
    dispatch_us: f32, // fixed dispatch cost in μs
    bound: RooflineBound, // what limits this kernel
    unit: ComputeUnit, // which hardware runs it
    quantized: bool, // supports Q4/Q8 weights
};

// Kernel registry — properties from kernel_schema/kernels/*.json
const K_GGML_GEMM = KernelProfile{ .name = "ggml_q4", .peak_util = 0.80, .min_M = 1, .dispatch_us = 5, .bound = .bandwidth, .unit = .gpu, .quantized = true };
const K_MFA_GEMM = KernelProfile{ .name = "mfa_fp16", .peak_util = 0.87, .min_M = 32, .dispatch_us = 15, .bound = .compute, .unit = .gpu, .quantized = false };
const K_ANE_GEMM = KernelProfile{ .name = "ane_gemm", .peak_util = 0.41, .min_M = 32, .dispatch_us = 300, .bound = .compute, .unit = .ane, .quantized = false };
const K_MFA_ATTN = KernelProfile{ .name = "mfa_attn", .peak_util = 0.83, .min_M = 64, .dispatch_us = 15, .bound = .compute, .unit = .gpu, .quantized = false };
const K_GPU_PW = KernelProfile{ .name = "gpu_pw", .peak_util = 0.90, .min_M = 1, .dispatch_us = 5, .bound = .bandwidth, .unit = .gpu, .quantized = false };
const K_GPU_REDUCE = KernelProfile{ .name = "gpu_reduce", .peak_util = 0.70, .min_M = 1, .dispatch_us = 5, .bound = .bandwidth, .unit = .gpu, .quantized = false };

/// Roofline cost: time_us = max(compute, bandwidth) + dispatch
fn roofline(flops: f64, bytes: f64, k: KernelProfile) f32 {
    const peak = switch (k.unit) {
        .gpu => HW_GPU_PEAK_TFLOPS,
        .ane => HW_ANE_PEAK_TFLOPS,
        .cpu => 0.1,
    };
    const bw = switch (k.unit) {
        .gpu, .ane => HW_GPU_BW_GBPS,
        .cpu => 50.0,
    };

    // compute_us = FLOPs / (TFLOPS * utilization * 1e6)
    const compute_us = flops / (peak * @as(f64, k.peak_util) * 1e6);
    // bandwidth_us = bytes / (GB/s * 1e3)  → bytes / (bytes/μs)
    const bw_us = bytes / (bw * 1e3);

    const op_us = switch (k.bound) {
        .compute => compute_us,
        .bandwidth => @max(compute_us, bw_us),
    };
    return @floatCast(op_us + @as(f64, k.dispatch_us));
}

/// Select best GEMM kernel for given (M, K, N, quantized)
fn bestGemm(M: u32, K: u32, N: u32, quantized: bool) struct { ms: f32, name: []const u8 } {
    const Mf: f64 = @floatFromInt(M);
    const Kf: f64 = @floatFromInt(K);
    const Nf: f64 = @floatFromInt(N);
    const flops = 2.0 * Mf * Kf * Nf;
    const bpp: f64 = if (quantized) 0.56 else 2.0;
    const bytes = Kf * Nf * bpp + (Mf * Kf + Mf * Nf) * 2.0; // weights + activations

    const candidates = [_]KernelProfile{ K_GGML_GEMM, K_MFA_GEMM, K_ANE_GEMM };
    var best_us: f32 = std.math.inf(f32);
    var best_name: []const u8 = "ggml_q4";

    for (&candidates) |*k| {
        if (M < k.min_M) continue;
        if (quantized and !k.quantized) continue;
        const cost = roofline(flops, bytes, k.*);
        if (cost < best_us) {
            best_us = cost;
            best_name = k.name;
        }
    }
    return .{ .ms = best_us / 1000.0, .name = best_name };
}

/// Attention cost — selects MFA or ggml based on M
fn attentionCost(M: u32, hd: u32, nh: u32) struct { ms: f32, name: []const u8 } {
    const Mf: f64 = @floatFromInt(M);
    const Df: f64 = @floatFromInt(hd);
    const Hf: f64 = @floatFromInt(nh);
    const flops = 2.0 * Mf * Mf * Df * Hf + Mf * Mf * Hf * 5.0;
    const bytes = 4.0 * Mf * Df * Hf * 2.0;

    if (M >= K_MFA_ATTN.min_M) {
        return .{ .ms = roofline(flops, bytes, K_MFA_ATTN) / 1000.0, .name = "mfa_attn" };
    }
    return .{ .ms = roofline(flops, bytes, K_GPU_PW) / 1000.0, .name = "ggml_attn" };
}

fn pointwiseCost(elems: u32) f32 {
    const n: f64 = @floatFromInt(elems);
    return roofline(n * 4.0, n * 4.0, K_GPU_PW) / 1000.0;
}

fn reductionCost(elems: u32) f32 {
    const n: f64 = @floatFromInt(elems);
    return roofline(n * 5.0, n * 6.0, K_GPU_REDUCE) / 1000.0;
}

// ============================================================================
// Compiler pipeline: classify → match kernel → fuse → cost
// ============================================================================

/// Generate dispatch plan for one transformer layer.
/// Each op selects the best kernel from the registry based on (M, shape, hw).
fn compileLayer(mc: ModelConfig, M: u32, plan: *std.ArrayList(DispatchEntry), alloc: std.mem.Allocator) !void {
    const H = mc.hidden_size;
    const I = mc.intermediate_size;
    const qkv_dim = mc.qkv_fused_dim;
    const quantized = true; // Q4 weights

    // --- Attention block ---
    try plan.append(alloc, .{ .name = "rms_norm_1", .op_case = .reduction, .kernel_name = "gpu_reduce", .input_slots = .{ 0, 0, 0, 0 }, .output_slot = 1, .weight_name = "input_layernorm", .is_fused = false, .is_comm = false, .estimated_ms = reductionCost(M * H) });

    const qkv = bestGemm(M, H, qkv_dim, quantized);
    try plan.append(alloc, .{ .name = "qkv_proj_fused", .op_case = .contraction, .kernel_name = qkv.name, .input_slots = .{ 1, 0, 0, 0 }, .output_slot = 2, .weight_name = "qkv_fused", .is_fused = true, .is_comm = false, .estimated_ms = qkv.ms });

    try plan.append(alloc, .{ .name = "rope_q", .op_case = .pointwise, .kernel_name = "gpu_pw", .input_slots = .{ 2, 0, 0, 0 }, .output_slot = 2, .weight_name = null, .is_fused = false, .is_comm = false, .estimated_ms = pointwiseCost(M * qkv_dim) });

    const attn = attentionCost(M, mc.head_dim, mc.num_attention_heads);
    try plan.append(alloc, .{ .name = "attention", .op_case = .fused, .kernel_name = attn.name, .input_slots = .{ 2, 0, 0, 0 }, .output_slot = 1, .weight_name = null, .is_fused = false, .is_comm = false, .estimated_ms = attn.ms });

    const o = bestGemm(M, H, H, quantized);
    try plan.append(alloc, .{ .name = "o_proj", .op_case = .contraction, .kernel_name = o.name, .input_slots = .{ 1, 0, 0, 0 }, .output_slot = 2, .weight_name = "o_proj", .is_fused = false, .is_comm = false, .estimated_ms = o.ms });

    try plan.append(alloc, .{ .name = "residual_1", .op_case = .pointwise, .kernel_name = "gpu_pw", .input_slots = .{ 0, 2, 0, 0 }, .output_slot = 0, .weight_name = null, .is_fused = false, .is_comm = false, .estimated_ms = pointwiseCost(M * H) });

    // --- FFN block ---
    try plan.append(alloc, .{ .name = "rms_norm_2", .op_case = .reduction, .kernel_name = "gpu_reduce", .input_slots = .{ 0, 0, 0, 0 }, .output_slot = 1, .weight_name = "post_attention_layernorm", .is_fused = false, .is_comm = false, .estimated_ms = reductionCost(M * H) });

    const gu = bestGemm(M, H, I * 2, quantized);
    try plan.append(alloc, .{ .name = "gate_up_fused", .op_case = .contraction, .kernel_name = gu.name, .input_slots = .{ 1, 0, 0, 0 }, .output_slot = 3, .weight_name = "gate_up_fused", .is_fused = true, .is_comm = false, .estimated_ms = gu.ms });

    try plan.append(alloc, .{ .name = "silu_mul", .op_case = .pointwise, .kernel_name = "gpu_pw", .input_slots = .{ 3, 0, 0, 0 }, .output_slot = 1, .weight_name = null, .is_fused = true, .is_comm = false, .estimated_ms = pointwiseCost(M * I) });

    const down = bestGemm(M, I, H, quantized);
    try plan.append(alloc, .{ .name = "down_proj", .op_case = .contraction, .kernel_name = down.name, .input_slots = .{ 1, 0, 0, 0 }, .output_slot = 2, .weight_name = "down_proj", .is_fused = false, .is_comm = false, .estimated_ms = down.ms });

    try plan.append(alloc, .{ .name = "residual_2", .op_case = .pointwise, .kernel_name = "gpu_pw", .input_slots = .{ 0, 2, 0, 0 }, .output_slot = 0, .weight_name = null, .is_fused = false, .is_comm = false, .estimated_ms = pointwiseCost(M * H) });
}

// ============================================================================
// Public interface (matches main.zig dispatch pattern)
// ============================================================================
pub const Config = struct {
    model_path: ?[*:0]const u8 = null,
    temperature: f32 = 0,
    top_k: i32 = 40,
    top_p: f32 = 0.9,
    max_tokens: u32 = 256,
    seed: u32 = 42,
    // Phase 1 trace: emit per-token dispatch timing through the kernel vtable.
    trace: bool = false,
};

pub const EmbeddingWitness = struct {
    n_dim: u32,
    max_batch: u32,
    max_tokens_per_call: u32,
    token_budget_witness: enum { exact, upper_bound },
    /// Numeric used for capability admission. This may be a conservative
    /// route numeric when the exact model weight numeric is not yet known.
    numeric: unified_algebra.NumericClass,
    route: unified_algebra.Provider,
    live: bool,
    execution_truth: EmbeddingExecutionTruth,
    weight_truth: EmbeddingWeightTruth,
};

pub const EmbeddingExecutionTruth = enum {
    borrowed_engine,
    native_dense_fp,
    native_quantized,
    dequant_then_dense,
};

pub const EmbeddingWeightNumericOrigin = enum {
    explicit,
    import_artifact,
    inferred_from_model_path,
    unknown,
};

pub const EmbeddingWeightTruth = struct {
    numeric: ?unified_algebra.NumericClass = null,
    origin: EmbeddingWeightNumericOrigin = .unknown,
};

pub const BorrowedEmbeddingOptions = struct {
    declared_numeric: ?unified_algebra.NumericClass = null,
};

pub const EmbeddingArtifactRuntimeDisposition = enum {
    native_dense_fp,
    borrowed_engine,
    pending,
};

pub const EmbeddingArtifactPlan = struct {
    weight_truth: EmbeddingWeightTruth = .{},
    route_query: ?unified_algebra.RouteQuery = null,
    route_admission: ?unified_algebra.RouteAdmission = null,
    disposition: EmbeddingArtifactRuntimeDisposition,
    runtime_reason: []const u8,
    import_runtime_class: import_artifact_witness.RuntimeAdmissibilityClass,
};

fn asciiContainsNoCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;

    var start: usize = 0;
    while (start + needle.len <= haystack.len) : (start += 1) {
        var matched = true;
        for (needle, 0..) |needle_ch, offset| {
            const hay = std.ascii.toLower(haystack[start + offset]);
            const ned = std.ascii.toLower(needle_ch);
            if (hay != ned) {
                matched = false;
                break;
            }
        }
        if (matched) return true;
    }
    return false;
}

fn numericClassFromTensorDType(dtype: tensor.DType) ?unified_algebra.NumericClass {
    return switch (dtype) {
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
        .q4_0, .q4_k => .q4,
        .q8_0, .q8_k => .q8,
        else => null,
    };
}

pub fn inferEmbeddingWeightTruthFromModelPath(model_path: ?[]const u8) EmbeddingWeightTruth {
    const path = model_path orelse return .{};

    if (asciiContainsNoCase(path, "q8")) {
        return .{ .numeric = .q8, .origin = .inferred_from_model_path };
    }
    if (asciiContainsNoCase(path, "q6")) {
        return .{ .numeric = .q6, .origin = .inferred_from_model_path };
    }
    if (asciiContainsNoCase(path, "q4")) {
        return .{ .numeric = .q4, .origin = .inferred_from_model_path };
    }
    if (asciiContainsNoCase(path, "bf16")) {
        return .{ .numeric = .bf16, .origin = .inferred_from_model_path };
    }
    if (asciiContainsNoCase(path, "fp16") or asciiContainsNoCase(path, "f16")) {
        return .{ .numeric = .f16, .origin = .inferred_from_model_path };
    }
    if (asciiContainsNoCase(path, "fp32") or asciiContainsNoCase(path, "f32")) {
        return .{ .numeric = .f32, .origin = .inferred_from_model_path };
    }

    return .{};
}

fn resolveBorrowedEmbeddingWeightTruth(
    model_path: []const u8,
    options: BorrowedEmbeddingOptions,
) EmbeddingWeightTruth {
    if (options.declared_numeric) |numeric| {
        return .{
            .numeric = numeric,
            .origin = .explicit,
        };
    }
    return inferEmbeddingWeightTruthFromModelPath(model_path);
}

fn weightTruthFromImportWitness(
    witness: *const import_artifact_witness.ImportArtifactWitness,
    model_path: []const u8,
) EmbeddingWeightTruth {
    switch (witness.scheme) {
        .dense_fp => |dtype| {
            if (numericClassFromTensorDType(dtype)) |numeric| {
                return .{ .numeric = numeric, .origin = .import_artifact };
            }
        },
        .ggml_block => |dtype| {
            if (numericClassFromTensorDType(dtype)) |numeric| {
                return .{ .numeric = numeric, .origin = .import_artifact };
            }
        },
        .mlx_affine_triplet => {
            return .{ .numeric = .q4, .origin = .import_artifact };
        },
        else => {},
    }
    return inferEmbeddingWeightTruthFromModelPath(model_path);
}

fn routeQueryFromImportWitness(
    witness: *const import_artifact_witness.ImportArtifactWitness,
    weight_truth: EmbeddingWeightTruth,
) ?unified_algebra.RouteQuery {
    const numeric = weight_truth.numeric orelse return null;
    var query = unified_algebra.RouteQuery{ .numeric = numeric };
    if (witness.runtime.class == .native_quantized_candidate) {
        query.quant = mlx_quant_evidence.quantAdmissionInputForImportedEmbedding(witness) orelse .{
            .source = .imported,
        };
    }
    return query;
}

fn runtimeReasonFromRouteAdmission(route: unified_algebra.RouteAdmission) []const u8 {
    return switch (route) {
        .admitted => |admitted| admitted.note,
        .deferred => |deferred| deferred.note,
        .blocked => |blocked| blocked.note,
    };
}

pub fn planEmbeddingArtifactPath(
    allocator: std.mem.Allocator,
    model_path: []const u8,
) !EmbeddingArtifactPlan {
    var loaded = try import_artifact_witness.loadFromPath(model_path, allocator);
    defer loaded.deinit(allocator);

    const weight_truth = weightTruthFromImportWitness(&loaded.witness, model_path);
    const route_query = routeQueryFromImportWitness(&loaded.witness, weight_truth);
    const route_admission = if (route_query) |query|
        unified_algebra.UnifiedAlgebraBackend.routeAdmission(.embedding, query)
    else
        null;

    return switch (loaded.witness.runtime.class) {
        .borrowed_external_only => .{
            .weight_truth = weight_truth,
            .route_query = route_query,
            .route_admission = route_admission,
            .disposition = if (weight_truth.numeric) |numeric|
                if (isDenseFloatingEmbeddingNumeric(numeric)) .native_dense_fp else .borrowed_engine
            else
                .borrowed_engine,
            .runtime_reason = if (weight_truth.numeric) |numeric|
                if (isDenseFloatingEmbeddingNumeric(numeric))
                    "dense GGUF artifact can stay on the native dense live lane; import/path truth is still borrowed-external at the artifact bridge"
                else
                    "artifact remains on the borrowed external live lane; algebra-native quantized execute closure is still pending for this import path"
            else
                "artifact remains on the borrowed external live lane; algebra-native execute closure is still pending for this import path",
            .import_runtime_class = loaded.witness.runtime.class,
        },
        .native_dense_fp_candidate => .{
            .weight_truth = weight_truth,
            .route_query = route_query,
            .route_admission = route_admission,
            .disposition = .pending,
            .runtime_reason = "import/path admission exists for dense safetensors, but the live embedding runtime still loads GGUF/llama-engine objects rather than imported dense artifacts",
            .import_runtime_class = loaded.witness.runtime.class,
        },
        .native_quantized_candidate => .{
            .weight_truth = weight_truth,
            .route_query = route_query,
            .route_admission = route_admission,
            .disposition = .pending,
            .runtime_reason = if (route_admission) |route|
                runtimeReasonFromRouteAdmission(route)
            else
                loaded.witness.runtime.reason,
            .import_runtime_class = loaded.witness.runtime.class,
        },
        .dequant_then_dense_candidate => .{
            .weight_truth = weight_truth,
            .route_query = route_query,
            .route_admission = route_admission,
            .disposition = .pending,
            .runtime_reason = loaded.witness.runtime.reason,
            .import_runtime_class = loaded.witness.runtime.class,
        },
        .config_only_scaffold => .{
            .weight_truth = weight_truth,
            .route_query = route_query,
            .route_admission = route_admission,
            .disposition = .pending,
            .runtime_reason = loaded.witness.runtime.reason,
            .import_runtime_class = loaded.witness.runtime.class,
        },
        .blocked => .{
            .weight_truth = weight_truth,
            .route_query = route_query,
            .route_admission = route_admission,
            .disposition = .pending,
            .runtime_reason = loaded.witness.runtime.reason,
            .import_runtime_class = loaded.witness.runtime.class,
        },
    };
}

fn routeNumericForEmbedding(weight_truth: EmbeddingWeightTruth) unified_algebra.NumericClass {
    return weight_truth.numeric orelse .f16;
}

fn isDenseFloatingEmbeddingNumeric(numeric: unified_algebra.NumericClass) bool {
    return switch (numeric) {
        .f16, .bf16, .f32 => true,
        else => false,
    };
}

fn addToLlamaBatch(
    batch: *llama.llama_batch,
    token: LlamaToken,
    pos: llama.llama_pos,
    seq_id: LlamaSeqId,
    logits: bool,
) void {
    const i: usize = @intCast(batch.n_tokens);
    batch.token[i] = token;
    batch.pos[i] = pos;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = seq_id;
    batch.logits[i] = if (logits) 1 else 0;
    batch.n_tokens += 1;
}

const NativeEmbeddingState = struct {
    model: *llama.llama_model,
    ctx: *llama.llama_context,
    vocab: *const llama.llama_vocab,
    scratch_batch: llama.llama_batch,
    scratch_cap: c_int,
    n_ctx: u32,
    n_seq_max: u32,
    pooling_type: c_int,
    attention_type: c_int,

    fn initFromConfig(cfg: EngineConfig, max_batch: u32) !NativeEmbeddingState {
        llama.llama_backend_init();

        var mparams = llama.llama_model_default_params();
        mparams.n_gpu_layers = cfg.n_gpu_layers;

        const model = llama.llama_model_load_from_file(cfg.model_path.ptr, mparams) orelse
            return LlamaApiError.LoadModel;
        errdefer llama.llama_model_free(model);

        var cparams = llama.llama_context_default_params();
        cparams.n_ctx = cfg.n_ctx;
        cparams.n_batch = cfg.n_ctx;
        cparams.n_ubatch = cfg.n_ctx;
        cparams.n_seq_max = @max(cfg.n_seq_max, max_batch);
        cparams.flash_attn_type = cfg.flash_attn.llamaType();
        cparams.type_k = cfg.type_k;
        cparams.type_v = cfg.type_v;
        cparams.embeddings = true;
        cparams.pooling_type = cfg.pooling_type;
        cparams.attention_type = cfg.attention_type;
        cparams.swa_full = cfg.swa_full;
        cparams.kv_unified = cfg.kv_unified;
        cparams.defrag_thold = cfg.defrag_thold;

        const ctx = llama.llama_init_from_model(model, cparams) orelse
            return LlamaApiError.CreateContext;
        errdefer llama.llama_free(ctx);

        const vocab = llama.llama_model_get_vocab(model) orelse return LlamaApiError.LoadModel;
        const scratch_cap: c_int = @intCast(cfg.n_ctx);
        const scratch_batch = llama.llama_batch_init(scratch_cap, 0, 1);

        return .{
            .model = model,
            .ctx = ctx,
            .vocab = vocab,
            .scratch_batch = scratch_batch,
            .scratch_cap = scratch_cap,
            .n_ctx = cfg.n_ctx,
            .n_seq_max = @max(cfg.n_seq_max, max_batch),
            .pooling_type = cfg.pooling_type,
            .attention_type = cfg.attention_type,
        };
    }

    fn deinit(self: *NativeEmbeddingState) void {
        llama.llama_batch_free(self.scratch_batch);
        llama.llama_free(self.ctx);
        llama.llama_model_free(self.model);
        llama.llama_backend_free();
        self.* = undefined;
    }

    fn resetBatch(self: *NativeEmbeddingState) void {
        self.scratch_batch.n_tokens = 0;
    }

    fn tokenizeInto(
        self: *NativeEmbeddingState,
        text: []const u8,
        out: []LlamaToken,
        add_bos: bool,
    ) ![]LlamaToken {
        const n = llama.llama_tokenize(
            self.vocab,
            text.ptr,
            @intCast(text.len),
            out.ptr,
            @intCast(out.len),
            add_bos,
            true,
        );
        if (n < 0) return LlamaApiError.Tokenize;
        return out[0..@intCast(n)];
    }

    fn nEmbd(self: *const NativeEmbeddingState) u32 {
        return @intCast(llama.llama_model_n_embd(self.model));
    }

    fn getEmbeddingsSeq(self: *NativeEmbeddingState, seq_id: LlamaSeqId) ?[]const f32 {
        const ptr = llama.llama_get_embeddings_seq(self.ctx, seq_id);
        if (ptr == null) return null;
        const n: usize = @intCast(llama.llama_model_n_embd(self.model));
        return ptr[0..n];
    }

    fn embedBatch(
        self: *NativeEmbeddingState,
        texts: []const []const u8,
        tok_scratch: []LlamaToken,
        out_vecs: []const []f32,
        total_tokens: ?[]usize,
    ) !void {
        if (texts.len != out_vecs.len) return error.LengthMismatch;
        if (total_tokens) |t| if (t.len != texts.len) return error.LengthMismatch;
        if (texts.len == 0) return;
        if (texts.len > self.n_seq_max) return error.BatchTooLarge;

        const n_embd = self.nEmbd();
        for (out_vecs) |v| if (v.len != n_embd) return error.NDimMismatch;

        _ = llama.llama_memory_clear(llama.llama_get_memory(self.ctx), true);
        self.resetBatch();

        var scratch_pos: usize = 0;
        for (texts, 0..) |text, seq_idx| {
            const seq_id: LlamaSeqId = @intCast(seq_idx);
            if (scratch_pos >= tok_scratch.len) return LlamaApiError.BatchFull;
            const toks = try self.tokenizeInto(text, tok_scratch[scratch_pos..], true);
            if (toks.len == 0) return error.EmptyInput;
            scratch_pos += toks.len;

            const projected_total = self.scratch_batch.n_tokens + @as(c_int, @intCast(toks.len));
            if (projected_total > self.scratch_cap) return LlamaApiError.BatchFull;

            for (toks, 0..) |tok, pos_idx| {
                addToLlamaBatch(
                    &self.scratch_batch,
                    tok,
                    @intCast(pos_idx),
                    seq_id,
                    pos_idx == toks.len - 1,
                );
            }

            if (total_tokens) |t| t[seq_idx] = toks.len;
        }

        if (llama.llama_decode(self.ctx, self.scratch_batch) != 0) return LlamaApiError.Decode;

        for (out_vecs, 0..) |out, seq_idx| {
            const emb = self.getEmbeddingsSeq(@intCast(seq_idx)) orelse return error.NoEmbeddings;
            @memcpy(out, emb);
        }
    }
};

pub const EmbeddingRuntime = struct {
    allocator: std.mem.Allocator,
    engine: ?*Engine = null,
    native: ?NativeEmbeddingState = null,
    max_batch: u32,
    route_numeric: unified_algebra.NumericClass = .f16,
    execution_truth: EmbeddingExecutionTruth = .borrowed_engine,
    weight_truth: EmbeddingWeightTruth = .{},
    tok_scratch: []LlamaToken,
    batch_texts: [][]const u8,
    batch_out_vecs: [][]f32,
    batch_tok_counts: []usize,

    pub fn initBorrowed(
        allocator: std.mem.Allocator,
        engine: *Engine,
        max_batch: u32,
    ) !EmbeddingRuntime {
        return initBorrowedWithOptions(allocator, engine, max_batch, .{});
    }

    pub fn initNativeDense(
        allocator: std.mem.Allocator,
        engine: *Engine,
        max_batch: u32,
    ) !EmbeddingRuntime {
        return initNativeDenseFromConfig(allocator, engine.cfg, max_batch);
    }

    pub fn initNativeDenseFromConfig(
        allocator: std.mem.Allocator,
        cfg: EngineConfig,
        max_batch: u32,
    ) !EmbeddingRuntime {
        if (max_batch == 0) return error.ZeroBatch;
        const model_path = std.mem.sliceTo(cfg.model_path, 0);
        const weight_truth = resolveBorrowedEmbeddingWeightTruth(model_path, .{});
        const route_numeric = routeNumericForEmbedding(weight_truth);
        if (!isDenseFloatingEmbeddingNumeric(route_numeric)) {
            return error.NativeDenseEmbeddingRequiresDenseFloatingWeights;
        }
        _ = unified_algebra.UnifiedAlgebraBackend.routeOp(.embedding, route_numeric) orelse
            return error.UnsupportedEmbeddingRoute;

        const tok_scratch = try allocator.alloc(LlamaToken, cfg.n_ctx);
        errdefer allocator.free(tok_scratch);
        const batch_texts = try allocator.alloc([]const u8, max_batch);
        errdefer allocator.free(batch_texts);
        const batch_out_vecs = try allocator.alloc([]f32, max_batch);
        errdefer allocator.free(batch_out_vecs);
        const batch_tok_counts = try allocator.alloc(usize, max_batch);
        errdefer allocator.free(batch_tok_counts);
        var native = try NativeEmbeddingState.initFromConfig(cfg, max_batch);
        errdefer native.deinit();

        return .{
            .allocator = allocator,
            .engine = null,
            .native = native,
            .max_batch = max_batch,
            .route_numeric = route_numeric,
            .execution_truth = .native_dense_fp,
            .weight_truth = weight_truth,
            .tok_scratch = tok_scratch,
            .batch_texts = batch_texts,
            .batch_out_vecs = batch_out_vecs,
            .batch_tok_counts = batch_tok_counts,
        };
    }

    pub fn initBorrowedWithOptions(
        allocator: std.mem.Allocator,
        engine: *Engine,
        max_batch: u32,
        options: BorrowedEmbeddingOptions,
    ) !EmbeddingRuntime {
        if (max_batch == 0) return error.ZeroBatch;
        const model_path = std.mem.sliceTo(engine.cfg.model_path, 0);
        const weight_truth = resolveBorrowedEmbeddingWeightTruth(model_path, options);
        const route_numeric = routeNumericForEmbedding(weight_truth);
        _ = unified_algebra.UnifiedAlgebraBackend.routeOp(.embedding, route_numeric) orelse
            return error.UnsupportedEmbeddingRoute;

        const tok_scratch = try allocator.alloc(LlamaToken, engine.cfg.n_ctx);
        errdefer allocator.free(tok_scratch);
        const batch_texts = try allocator.alloc([]const u8, max_batch);
        errdefer allocator.free(batch_texts);
        const batch_out_vecs = try allocator.alloc([]f32, max_batch);
        errdefer allocator.free(batch_out_vecs);
        const batch_tok_counts = try allocator.alloc(usize, max_batch);
        errdefer allocator.free(batch_tok_counts);

        return .{
            .allocator = allocator,
            .engine = engine,
            .native = null,
            .max_batch = max_batch,
            .route_numeric = route_numeric,
            .execution_truth = .borrowed_engine,
            .weight_truth = weight_truth,
            .tok_scratch = tok_scratch,
            .batch_texts = batch_texts,
            .batch_out_vecs = batch_out_vecs,
            .batch_tok_counts = batch_tok_counts,
        };
    }

    pub fn deinit(self: *EmbeddingRuntime) void {
        if (self.native) |*native| native.deinit();
        self.allocator.free(self.tok_scratch);
        self.allocator.free(self.batch_texts);
        self.allocator.free(self.batch_out_vecs);
        self.allocator.free(self.batch_tok_counts);
        self.* = undefined;
    }

    pub fn embeddingWitness(self: *const EmbeddingRuntime) !EmbeddingWitness {
        const n_dim: u32 = if (self.native) |*native|
            native.nEmbd()
        else
            self.engine.?.nEmbd();
        const max_tokens_per_call: u32 = if (self.native) |native|
            native.n_ctx
        else
            self.engine.?.cfg.n_ctx;
        return .{
            .n_dim = n_dim,
            .max_batch = self.max_batch,
            .max_tokens_per_call = max_tokens_per_call,
            .token_budget_witness = .upper_bound,
            .numeric = self.route_numeric,
            .route = unified_algebra.UnifiedAlgebraBackend.routeOp(.embedding, self.route_numeric) orelse
                return error.UnsupportedEmbeddingRoute,
            .live = true,
            .execution_truth = self.execution_truth,
            .weight_truth = self.weight_truth,
        };
    }

    /// Exact tokenizer count. Kept for diagnostics and parity checks, but
    /// the retrieval scheduler should prefer `tokenUpperBound()` so the
    /// live embed path doesn't pay an extra exact tokenization pass.
    pub fn countTokens(self: *EmbeddingRuntime, text: []const u8) !u32 {
        const toks = if (self.native) |*native|
            try native.tokenizeInto(text, self.tok_scratch, true)
        else
            try self.engine.?.tokenizeInto(text, self.tok_scratch, true);
        return @intCast(toks.len);
    }

    /// Lawful token upper bound for the llama.cpp embedding tokenizer:
    /// one token per byte in the worst case, plus the added BOS token.
    pub fn tokenUpperBound(self: *const EmbeddingRuntime, text: []const u8) u32 {
        _ = self;
        const extra: usize = if (text.len > 0) 1 else 0;
        const total = text.len + extra;
        return @intCast(@min(total, std.math.maxInt(u32)));
    }

    pub fn embedBatch(
        self: *EmbeddingRuntime,
        texts: []const []const u8,
        out_vecs: []const []f32,
        total_tokens: ?[]usize,
    ) !void {
        if (texts.len > self.batch_texts.len) return error.BatchTooLarge;
        if (texts.len != out_vecs.len) return error.LengthMismatch;
        if (total_tokens) |t| if (t.len != texts.len) return error.LengthMismatch;

        for (texts, 0..) |text, i| {
            self.batch_texts[i] = text;
            self.batch_out_vecs[i] = out_vecs[i];
        }

        if (self.native) |*native| {
            try native.embedBatch(
                self.batch_texts[0..texts.len],
                self.tok_scratch,
                self.batch_out_vecs[0..texts.len],
                self.batch_tok_counts[0..texts.len],
            );
        } else {
            try self.engine.?.embedBatch(
                self.batch_texts[0..texts.len],
                self.tok_scratch,
                self.batch_out_vecs[0..texts.len],
                self.batch_tok_counts[0..texts.len],
            );
        }

        if (total_tokens) |t| {
            for (self.batch_tok_counts[0..texts.len], 0..) |tok_count, i| {
                t[i] = tok_count;
            }
        }
    }
};

pub const Backend = struct {
    config: Config,
    model_config: ModelConfig,
    arena: Arena,
    dispatch_plan: std.ArrayList(DispatchEntry),
    tokenizer: ?*anyopaque,
    stream: stream_t,
    registry: vt.Registry,
    embed_engine: ?*Engine = null,
    embed_max_batch: u32 = 0,
    embed_route_numeric: unified_algebra.NumericClass = .f16,
    embed_execution_truth: EmbeddingExecutionTruth = .borrowed_engine,
    embed_weight_truth: EmbeddingWeightTruth = .{},
    embed_tok_scratch: []LlamaToken = &.{},

    pub fn init(config: Config) !Backend {
        const s = c.mlx_default_gpu_stream_new();

        // T3: prefer GGUF metadata reader over path-keyword heuristic.
        // Falls back to heuristic if GGUF read fails (non-GGUF path,
        // truncated file, etc.).
        const mc = blk: {
            if (config.model_path) |p| {
                if (detectModelConfigFromGguf(p, std.heap.page_allocator)) |m| {
                    std.log.info("algebra: loaded config from GGUF metadata: arch={s} hidden={d} layers={d} heads={d}/{d} ff={d} vocab={d}{s}", .{
                        m.arch,              m.hidden_size, m.num_layers,                        m.num_attention_heads, m.num_kv_heads,
                        m.intermediate_size, m.vocab_size,  if (m.moe != null) " [MoE]" else "",
                    });
                    break :blk m;
                }
                std.log.warn("algebra: GGUF metadata read failed, falling back to path heuristic for {s}", .{std.mem.span(p)});
            }
            break :blk detectModelConfig(config.model_path);
        };

        // Phase 1 kernel registry: two kernels (ggml_token for decode,
        // mfa_gemm_bench as a standalone MFA self-test). Phase 2 will
        // add per-op MFA kernels and a real dispatch loop.
        var registry = vt.Registry.init(std.heap.page_allocator);
        try registry.register(ggml_token_kernel);
        try registry.register(mfa_gemm_bench_kernel);
        // Phase 2: per-token MFA RMSNorm probe. Reports L2 delta vs fp32
        // reference each token; graceful no-op if Metal init fails.
        try registry.register(algebra_rms_norm_probe_kernel);

        // Phase 2: pre-warm the MFA RMSNorm shader at backend init time so
        // the first per-token probe call inside the decode loop doesn't pay
        // the 50-100ms shader JIT cost. This keeps Phase 1's 88 tok/s
        // benchmark on Qwen 1.5B inside its ±10% envelope when --trace
        // activates the probe.
        {
            var warm_delta: f32 = 0.0;
            var warm_ctx: vt.KernelCtx = .{
                .op_data = .{ .rms_norm_bench = .{
                    .channels = mc.hidden_size,
                    .sequence = 1,
                    .iters = 0,
                    .gb_per_s_out = &warm_delta,
                } },
            };
            _ = algebra_rms_norm_probe_kernel.run(&warm_ctx);
        }

        // Compile dispatch plan for M=1 (decode) — recompile for other M
        var plan: std.ArrayList(DispatchEntry) = .empty;
        var layer: u32 = 0;
        while (layer < mc.num_layers) : (layer += 1) {
            try compileLayer(mc, 1, &plan, std.heap.page_allocator);
        }

        const decode_arena_size: usize = mc.gate_up_fused_dim * 2 * 2;
        var arena = try Arena.init(decode_arena_size);
        arena.slot_offsets[0] = 0;
        arena.slot_sizes[0] = mc.hidden_size * 2;
        arena.slot_offsets[1] = mc.hidden_size * 2;
        arena.slot_sizes[1] = mc.hidden_size * 2;
        arena.slot_offsets[2] = mc.hidden_size * 4;
        arena.slot_sizes[2] = mc.qkv_fused_dim * 2;
        arena.slot_offsets[3] = mc.hidden_size * 4 + mc.qkv_fused_dim * 2;
        arena.slot_sizes[3] = mc.gate_up_fused_dim * 2;
        arena.n_slots = 4;

        const stderr_file = std.fs.File{ .handle = std.posix.STDERR_FILENO };
        _ = stderr_file.write("[algebra] Compiler pipeline complete.\n") catch {};

        const tok_path: [*:0]const u8 = config.model_path orelse build_config.models_root ++ "/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";
        const tokenizer = tok_load(tok_path);

        return Backend{
            .config = config,
            .model_config = mc,
            .arena = arena,
            .dispatch_plan = plan,
            .tokenizer = tokenizer,
            .stream = s,
            .registry = registry,
        };
    }

    pub fn initEmbeddingBorrowed(
        config: Config,
        engine: *Engine,
        max_batch: u32,
    ) !Backend {
        if (max_batch == 0) return error.ZeroBatch;
        const model_path = std.mem.sliceTo(engine.cfg.model_path, 0);
        const weight_truth = resolveBorrowedEmbeddingWeightTruth(model_path, .{});
        const route_numeric = routeNumericForEmbedding(weight_truth);
        _ = unified_algebra.UnifiedAlgebraBackend.routeOp(.embedding, route_numeric) orelse
            return error.UnsupportedEmbeddingRoute;

        var self = try Backend.init(config);
        errdefer self.deinit();

        self.embed_engine = engine;
        self.embed_max_batch = max_batch;
        self.embed_route_numeric = route_numeric;
        self.embed_execution_truth = .borrowed_engine;
        self.embed_weight_truth = weight_truth;
        self.embed_tok_scratch = try std.heap.page_allocator.alloc(LlamaToken, engine.cfg.n_ctx);
        return self;
    }

    pub fn deinit(self: *Backend) void {
        if (self.embed_tok_scratch.len > 0) {
            std.heap.page_allocator.free(self.embed_tok_scratch);
        }
        self.arena.deinit();
        self.dispatch_plan.deinit(std.heap.page_allocator);
        self.registry.deinit();
        if (self.tokenizer) |tok| tok_free(tok);
    }

    pub fn embeddingWitness(self: *const Backend) !EmbeddingWitness {
        const engine = self.embed_engine orelse return error.EmbeddingRuntimeNotInitialized;
        return .{
            .n_dim = engine.nEmbd(),
            .max_batch = self.embed_max_batch,
            .max_tokens_per_call = engine.cfg.n_ctx,
            .token_budget_witness = .upper_bound,
            .numeric = self.embed_route_numeric,
            .route = unified_algebra.UnifiedAlgebraBackend.routeOp(.embedding, self.embed_route_numeric) orelse
                return error.UnsupportedEmbeddingRoute,
            .live = true,
            .execution_truth = self.embed_execution_truth,
            .weight_truth = self.embed_weight_truth,
        };
    }

    /// Exact tokenizer count. Kept for diagnostics and parity checks, but
    /// the retrieval scheduler should prefer `tokenUpperBound()` so the
    /// live embed path doesn't pay an extra exact tokenization pass.
    pub fn countTokens(self: *Backend, text: []const u8) !u32 {
        const engine = self.embed_engine orelse return error.EmbeddingRuntimeNotInitialized;
        const toks = try engine.tokenizeInto(text, self.embed_tok_scratch, true);
        return @intCast(toks.len);
    }

    /// Lawful token upper bound for the llama.cpp embedding tokenizer:
    /// one token per byte in the worst case, plus the added BOS token.
    pub fn tokenUpperBound(self: *const Backend, text: []const u8) u32 {
        _ = self;
        const extra: usize = if (text.len > 0) 1 else 0;
        const total = text.len + extra;
        return @intCast(@min(total, std.math.maxInt(u32)));
    }

    pub fn embedBatch(
        self: *Backend,
        texts: []const []const u8,
        out_vecs: []const []f32,
        total_tokens: ?[]usize,
    ) !void {
        const engine = self.embed_engine orelse return error.EmbeddingRuntimeNotInitialized;
        return engine.embedBatch(texts, self.embed_tok_scratch, out_vecs, total_tokens);
    }

    pub fn chat(self: *Backend, prompt: []const u8, _: Config) !void {
        const stdout_file = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

        // Tokenize
        var token_buf: [4096]i32 = undefined;
        const n_tokens = tok_encode(
            self.tokenizer,
            @ptrCast(prompt.ptr),
            &token_buf,
            4096,
            1,
            1,
        );

        var buf: [512]u8 = undefined;
        const header = std.fmt.bufPrint(&buf, "[algebra] Model: H={d} I={d} L={d} | M=1 (decode)\n", .{
            self.model_config.hidden_size,
            self.model_config.intermediate_size,
            self.model_config.num_layers,
        }) catch "overflow";
        _ = stdout_file.write(header) catch {};

        const header2 = std.fmt.bufPrint(&buf, "[algebra] Prompt: {d} tokens, plan: {d} dispatches/layer\n", .{
            n_tokens,
            self.dispatch_plan.items.len / self.model_config.num_layers,
        }) catch "overflow";
        _ = stdout_file.write(header2) catch {};

        // Print dispatch plan with kernel selection
        _ = stdout_file.write("[algebra] Dispatch plan (layer 0, M=1 decode):\n") catch {};
        const ops_per_layer = self.dispatch_plan.items.len / self.model_config.num_layers;
        var total_ms: f32 = 0;
        for (self.dispatch_plan.items[0..ops_per_layer]) |entry| {
            const line = std.fmt.bufPrint(&buf, "  {s:18} → {s:10} {s} {d:.3}ms\n", .{
                entry.name,
                entry.kernel_name,
                if (entry.is_fused) "[F]" else "   ",
                entry.estimated_ms,
            }) catch "overflow";
            _ = stdout_file.write(line) catch {};
            total_ms += entry.estimated_ms;
        }

        const nl_f: f32 = @floatFromInt(self.model_config.num_layers);
        const est_total = total_ms * nl_f;
        const summary = std.fmt.bufPrint(&buf, "  Layer: {d:.3}ms × {d} = {d:.2}ms/token est.\n", .{
            total_ms, self.model_config.num_layers, est_total,
        }) catch "overflow";
        _ = stdout_file.write(summary) catch {};

        // Also show what changes at M=512 (prefill)
        {
            var prefill_plan: std.ArrayList(DispatchEntry) = .empty;
            compileLayer(self.model_config, 512, &prefill_plan, std.heap.page_allocator) catch {};
            var pf_total: f32 = 0;
            var mfa_count: u32 = 0;
            var ane_count: u32 = 0;
            for (prefill_plan.items) |e| {
                pf_total += e.estimated_ms;
                if (std.mem.startsWith(u8, e.kernel_name, "mfa")) mfa_count += 1;
                if (std.mem.startsWith(u8, e.kernel_name, "ane")) ane_count += 1;
            }
            const pf_str = std.fmt.bufPrint(&buf, "[algebra] At M=512 (prefill): {d:.2}ms/layer, {d} MFA ops, {d} ANE ops\n", .{
                pf_total, mfa_count, ane_count,
            }) catch "overflow";
            _ = stdout_file.write(pf_str) catch {};
            prefill_plan.deinit(std.heap.page_allocator);
        }

        _ = stdout_file.write("\n[algebra] Executing inference...\n") catch {};

        // Load model via llama.cpp — share the module-level binding with
        // decode_validator so struct_ggml_tensor identity matches at the
        // cb_eval boundary.
        const silent_log: llama.ggml_log_callback = struct {
            fn f(_: llama.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
        }.f;
        llama.llama_log_set(silent_log, null);
        llama.ggml_backend_load_all();
        llama.llama_backend_init();
        defer llama.llama_backend_free();

        const model_path_z: [*:0]const u8 = self.config.model_path orelse build_config.models_root ++ "/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";

        const load_start = std.time.nanoTimestamp();
        var mparams = llama.llama_model_default_params();
        mparams.n_gpu_layers = -1;
        const model = llama.llama_model_load_from_file(model_path_z, mparams) orelse {
            _ = stdout_file.write("[algebra] Model load failed\n") catch {};
            return;
        };
        defer llama.llama_model_free(model);

        const vocab = llama.llama_model_get_vocab(model) orelse return;
        var cparams = llama.llama_context_default_params();
        cparams.n_ctx = 2048;
        cparams.n_batch = 512;

        // Phase 3 validator: set ZIGLLM_VALIDATE_NORMS=1 to wire cb_eval
        // and compute per-layer L2 delta between MFA LayerNorm and ggml's
        // own norm op on REAL hidden state (not synthetic). This replaces
        // algebra_rms_norm_probe's "HONEST DEGRADATION NOTICE" limitation.
        const env_validate = std.process.getEnvVarOwned(std.heap.page_allocator, "ZIGLLM_VALIDATE_NORMS") catch null;
        defer if (env_validate) |ev| std.heap.page_allocator.free(ev);
        const validate_on = env_validate != null and env_validate.?.len > 0 and !std.mem.eql(u8, env_validate.?, "0");

        var validator_opt: ?decode_validator_mod.DecodeValidator = null;
        if (validate_on) {
            if (decode_validator_mod.DecodeValidator.init(std.heap.page_allocator)) |v| {
                validator_opt = v;
                validator_opt.?.verbose = true;
                cparams.cb_eval = decode_validator_mod.cbEval;
                cparams.cb_eval_user_data = &validator_opt.?;
                _ = stdout_file.write("[algebra] ZIGLLM_VALIDATE_NORMS=on → cb_eval wired for real-hidden parity\n") catch {};
            } else |err| {
                const err_str = std.fmt.bufPrint(&buf, "[algebra] validator init failed ({s}) — continuing without cb_eval\n", .{@errorName(err)}) catch "overflow";
                _ = stdout_file.write(err_str) catch {};
            }
        }
        defer if (validator_opt) |*v| v.deinit();

        const ctx = llama.llama_init_from_model(model, cparams) orelse return;
        defer llama.llama_free(ctx);

        const load_end = std.time.nanoTimestamp();
        const load_ms = @as(f64, @floatFromInt(load_end - load_start)) / 1_000_000.0;

        // Tokenize + Prefill
        var ids: [4096]llama.llama_token = undefined;
        const nt = llama.llama_tokenize(vocab, prompt.ptr, @intCast(prompt.len), &ids, 4096, true, true);
        if (nt <= 0) return;

        const prefill_start = std.time.nanoTimestamp();
        var batch = llama.llama_batch_get_one(&ids, nt);
        _ = llama.llama_decode(ctx, batch);
        const prefill_end = std.time.nanoTimestamp();
        const prefill_ms = @as(f64, @floatFromInt(prefill_end - prefill_start)) / 1_000_000.0;

        // Sampling
        const sp = llama.llama_sampler_chain_default_params();
        const smpl = llama.llama_sampler_chain_init(sp) orelse return;
        defer llama.llama_sampler_free(smpl);
        if (self.config.temperature > 0) {
            llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_temp(self.config.temperature));
            llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_top_k(self.config.top_k));
            llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_top_p(self.config.top_p, 1));
            llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_dist(self.config.seed));
        } else {
            llama.llama_sampler_chain_add(smpl, llama.llama_sampler_init_greedy());
        }

        // Decode loop — routes every token through the kernel vtable so
        // Phase 2 can swap individual ops without touching the driver loop.
        const token_kernel = self.registry.findByName("ggml_token") orelse {
            _ = stdout_file.write("[algebra] FATAL: ggml_token kernel missing from registry\n") catch {};
            return;
        };
        // Phase 2: optional RMSNorm probe. findByName returns null if the
        // registry didn't get it (shouldn't happen, but we degrade gracefully).
        const rms_probe = self.registry.findByName("algebra_rms_norm_probe");
        var kctx: vt.KernelCtx = .{
            .mtl_device = null,
            .mtl_queue = null,
            .trace = self.config.trace,
        };
        var trace_total_ns: u64 = 0;
        var trace_max_ns: u64 = 0;
        var trace_min_ns: u64 = std.math.maxInt(u64);

        // Phase 2 probe stats (initialised lazily so zero-trace builds pay
        // nothing).
        var probe_total_ns: u64 = 0;
        var probe_max_ns: u64 = 0;
        var probe_calls: u32 = 0;
        var probe_delta_max: f32 = 0.0;
        var probe_delta_sum: f64 = 0.0;
        var probe_last_err: f32 = 0.0;

        const decode_start = std.time.nanoTimestamp();
        var gen_count: u32 = 0;
        while (gen_count < self.config.max_tokens) : (gen_count += 1) {
            const id = llama.llama_sampler_sample(smpl, ctx, -1);
            if (llama.llama_vocab_is_eog(vocab, id)) break;

            var tok_buf_out: [256]u8 = undefined;
            const n2 = llama.llama_token_to_piece(vocab, id, &tok_buf_out, 256, 0, true);
            if (n2 > 0) {
                _ = stdout_file.write(tok_buf_out[0..@intCast(n2)]) catch {};
            }

            var next_token = [_]llama.llama_token{id};
            batch = llama.llama_batch_get_one(&next_token, 1);

            var decode_status: i32 = 0;
            kctx.op_data = .{ .ggml_token = .{
                .llama_ctx = @ptrCast(ctx),
                .batch_ptr = @ptrCast(&batch),
                .status_out = &decode_status,
            } };
            const elapsed_ns = token_kernel.run(&kctx);

            if (self.config.trace) {
                trace_total_ns += elapsed_ns;
                if (elapsed_ns > trace_max_ns) trace_max_ns = elapsed_ns;
                if (elapsed_ns < trace_min_ns) trace_min_ns = elapsed_ns;
            }

            // Phase 2: invoke the MFA RMSNorm probe on a synthetic tensor of
            // the model's real hidden-dim shape. Runs every token when
            // --trace is on. Graceful fallback if Metal init fails (probe
            // sets delta to a negative sentinel, we skip the accumulation).
            if (self.config.trace and rms_probe != null) {
                var probe_delta: f32 = 0.0;
                var probe_ctx: vt.KernelCtx = .{
                    .op_data = .{
                        .rms_norm_bench = .{
                            .channels = self.model_config.hidden_size,
                            .sequence = 1,
                            .iters = gen_count, // reused as per-token LCG seed
                            .gb_per_s_out = &probe_delta,
                        },
                    },
                    .trace = true,
                };
                const probe_ns = rms_probe.?.run(&probe_ctx);
                if (probe_delta >= 0.0) {
                    probe_total_ns += probe_ns;
                    if (probe_ns > probe_max_ns) probe_max_ns = probe_ns;
                    probe_calls += 1;
                    if (probe_delta > probe_delta_max) probe_delta_max = probe_delta;
                    probe_delta_sum += @floatCast(probe_delta);
                } else {
                    probe_last_err = probe_delta;
                }
            }
        }

        const decode_end = std.time.nanoTimestamp();
        const decode_ms = @as(f64, @floatFromInt(decode_end - decode_start)) / 1_000_000.0;
        const tok_per_sec = if (decode_ms > 0) @as(f64, @floatFromInt(gen_count)) / decode_ms * 1000.0 else 0;
        const actual_per_tok = if (gen_count > 0) decode_ms / @as(f64, @floatFromInt(gen_count)) else 0;

        _ = stdout_file.write("\n") catch {};

        const timing_str = std.fmt.bufPrint(&buf, "[algebra] Decode: {d} tokens, {d:.1} tok/s, {d:.1}ms\n", .{
            gen_count, tok_per_sec, decode_ms,
        }) catch "overflow\n";
        _ = stdout_file.write(timing_str) catch {};

        const acc = if (actual_per_tok > 0) @as(f64, est_total) / actual_per_tok * 100.0 else 0;
        const timing_str2 = std.fmt.bufPrint(&buf, "[algebra] Per-token: {d:.2}ms actual vs {d:.2}ms estimated ({d:.0}%)\n", .{
            actual_per_tok, @as(f64, est_total), acc,
        }) catch "overflow\n";
        _ = stdout_file.write(timing_str2) catch {};

        // Phase 3 validator report (if wired).
        if (validator_opt) |*v| {
            const w = FileLineWriter{ .file = stdout_file };
            v.printReport(w) catch |err| {
                const err_str = std.fmt.bufPrint(&buf, "[algebra] validator report failed: {s}\n", .{@errorName(err)}) catch "overflow\n";
                _ = stdout_file.write(err_str) catch {};
            };
        }

        const summary_str = std.fmt.bufPrint(&buf, "[algebra] Load {d:.0}ms | Prefill {d:.1}ms | Decode {d:.1}ms\n", .{
            load_ms, prefill_ms, decode_ms,
        }) catch "overflow\n";
        _ = stdout_file.write(summary_str) catch {};

        if (self.config.trace and gen_count > 0) {
            const avg_ns = @as(f64, @floatFromInt(trace_total_ns)) / @as(f64, @floatFromInt(gen_count));
            const trace_str = std.fmt.bufPrint(&buf, "[algebra] Trace ggml_token: min {d:.2}ms | avg {d:.2}ms | max {d:.2}ms (n={d})\n", .{
                @as(f64, @floatFromInt(trace_min_ns)) / 1_000_000.0,
                avg_ns / 1_000_000.0,
                @as(f64, @floatFromInt(trace_max_ns)) / 1_000_000.0,
                gen_count,
            }) catch "overflow\n";
            _ = stdout_file.write(trace_str) catch {};
            const reg_str = std.fmt.bufPrint(&buf, "[algebra] Registry: {d} kernels\n", .{
                self.registry.count(),
            }) catch "overflow\n";
            _ = stdout_file.write(reg_str) catch {};

            // Phase 2 probe report: per-token MFA RMSNorm L2 delta vs fp32
            // reference. Degraded path: runs on synthetic tensor of the
            // model's real hidden_dim shape (not llama.cpp's internal state).
            // See docs/ALGEBRA_PHASE2_NEXT.md for why.
            if (probe_calls > 0) {
                const probe_avg_ns = @as(f64, @floatFromInt(probe_total_ns)) / @as(f64, @floatFromInt(probe_calls));
                const probe_avg_delta = probe_delta_sum / @as(f64, @floatFromInt(probe_calls));
                const probe_str = std.fmt.bufPrint(&buf, "[algebra] Phase2 probe mfa_rms_norm: n={d} | per-call avg {d:.3}ms max {d:.3}ms | L2 delta avg {d:.4} max {d:.4} (hidden={d}, synthetic tensor)\n", .{
                    probe_calls,
                    probe_avg_ns / 1_000_000.0,
                    @as(f64, @floatFromInt(probe_max_ns)) / 1_000_000.0,
                    probe_avg_delta,
                    probe_delta_max,
                    self.model_config.hidden_size,
                }) catch "overflow\n";
                _ = stdout_file.write(probe_str) catch {};
            } else if (rms_probe != null) {
                const probe_err = std.fmt.bufPrint(&buf, "[algebra] Phase2 probe mfa_rms_norm: DEGRADED (code {d:.1}) — Metal/MFA init failed, probe skipped\n", .{probe_last_err}) catch "overflow\n";
                _ = stdout_file.write(probe_err) catch {};
            }
        }
    }
};

// ============================================================================
// Self-test: drive an MFA fp16 GEMM through the vtable without touching decode.
// Exercised by `zigllm --self-test mfa_gemm` — proves Phase 1 registry routes
// to a non-ggml backend.
// ============================================================================
pub fn runSelfTestMfaGemm(M: u32, N: u32, K: u32, iters: u32) !void {
    const stdout_file = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [512]u8 = undefined;

    var registry = vt.Registry.init(std.heap.page_allocator);
    defer registry.deinit();
    try registry.register(mfa_gemm_bench_kernel);

    const kernel = registry.findByName("mfa_gemm_bench") orelse {
        _ = stdout_file.write("[self-test] mfa_gemm_bench missing from registry\n") catch {};
        return;
    };

    const hdr = std.fmt.bufPrint(&buf, "[self-test] MFA fp16 GEMM: M={d} N={d} K={d} iters={d}\n", .{ M, N, K, iters }) catch "overflow\n";
    _ = stdout_file.write(hdr) catch {};

    var tflops: f32 = 0;
    var kctx: vt.KernelCtx = .{
        .op_data = .{ .gemm_bench = .{
            .m = M,
            .n = N,
            .k = K,
            .iters = iters,
            .tflops_out = &tflops,
        } },
    };
    const elapsed_ns = kernel.run(&kctx);

    if (tflops < 0) {
        const err_str = std.fmt.bufPrint(&buf, "[self-test] FAILED (code {d:.1}): check Metal/MFA init\n", .{tflops}) catch "overflow\n";
        _ = stdout_file.write(err_str) catch {};
        return;
    }

    const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
    const per_iter_ms = if (iters > 0) elapsed_ms / @as(f64, @floatFromInt(iters)) else 0;
    const out = std.fmt.bufPrint(&buf, "[self-test] {d:.2} TFLOPS | {d:.2}ms/iter | {d:.1}ms total\n" ++
        "[self-test] Baseline reference: 9.18 TFLOPS (MFA on M1 Max per reference_mfa_draw_things_kernels)\n", .{ tflops, per_iter_ms, elapsed_ms }) catch "overflow\n";
    _ = stdout_file.write(out) catch {};
}

pub fn init(config: Config) !Backend {
    return Backend.init(config);
}

pub fn initEmbeddingBorrowed(
    config: Config,
    engine: *Engine,
    max_batch: u32,
) !Backend {
    return Backend.initEmbeddingBorrowed(config, engine, max_batch);
}

pub fn deinit(self: *Backend) void {
    self.deinit();
}
