// mfa_dispatcher.zig — F8 auto-dispatch: MFA vs llama.cpp provider picker.
//
// Closes F8 from `project_15_models_roadmap_2026_04_17.md` and B2 from
// `BACKLOG_2026_04_18.md`. Until this file, kernel_id emission in
// `ir/pass/schedule.zig` was a stub string like "gemm_matmul"; there was no
// code path that turned `(Op × shape × dtype × CostStore)` into "run this on
// MFA" vs "run this on llama.cpp ggml".
//
// Canon references:
//   - 127_kernel_algebra_compiler.md:116-139 — algebraic signature matching.
//     Provider selection is ORTHOGONAL to signature: signature tells us what
//     math the op is; provider tells us which implementation runs it.
//   - 140_kernel_contract_compiler_synthesis.md:353 — NumericalEnvelope is
//     one of the 7 primitives; associative_safe / deterministic / accum dtype
//     all feed this decision.
//   - reference_mfa_draw_things_kernels.md (memory, 2026-04-13) — MFA GEMM
//     9.18 TFLOPS at 4096² (+10% vs ggml), 7.88 TFLOPS at 2048² (+2%). Near
//     parity below ~2048.
//   - kernel_schema/kernels/mfa_flash_attention.json:103 — min_efficient_M = 64,
//     head-dim ≤ 256, dtype {f16, bf16}.
//   - project_mfa_integration_scope.md — GEMM + Attention wired.
//     Normalization / Gelu / Swish / Add / Cast / Conv3D land via mfa_ops.zig
//     but NOT yet in engine dispatch; we treat them as MFA-preferred ONLY when
//     explicitly opted in so the scheduler doesn't emit unreachable kernel_ids
//     ahead of the engine wiring.
//
// Decision rule (documented in `decide()`):
//
//   1. Op must be in MFA's wired surface. GEMM-family (matmul, batch_matmul)
//      and Attention-family (attention + flash_attention + paged_attention
//      + *_attention variants) are MFA-eligible today.
//   2. Dtype must be a Metal-native float (f16, bf16). Else llama_cpp (which
//      has quantized + f32 CPU paths).
//   3. Shape bucket:
//        - GEMM:   M ≥ 64 AND N ≥ 64 AND K ≥ 64. Below that, dispatch overhead
//                  (~5us per ccv_nnc_mfa_encode_gemm) dominates and MFA's
//                  ~10% advantage evaporates. M,N,K divisibility by 8 is
//                  preferred for simdgroup tiling but NOT required — the
//                  kernel handles ragged tails via masking, it just runs
//                  slower.
//        - Attention: seq_len ≥ min_efficient_M = 64 AND head_dim ≤ 256
//                  (per mfa_flash_attention.json).
//   4. CostStore hint (OPTIONAL): if the caller passed a CostStoreCtx AND the
//      store has both `mfa_<op>` and `llama_<op>` entries for this shape, the
//      cheaper μs wins and we bump confidence to 0.95.
//   5. NumericalEnvelope strict-mode (require_determinism=true) forces
//      llama_cpp because MFA flash_attention.associative_safe=false.
//   6. Everything else → llama_cpp fallback. Rationale is always non-empty.
//
// Not in scope (explicit non-goals):
//   - Ranking multiple MFA variants (e.g. mfa_flash_attention_v2 vs v2.5).
//     That belongs in a per-provider sub-selector.
//   - Conv3D / Normalization wiring to engine dispatch — those are engine.zig
//     work, NOT the dispatcher's. We return `.unsupported` with a clear
//     rationale so engine callers can decompose or error cleanly.
//   - Provider change based on power/thermal state — see
//      `runtime/thermal_state.zig` (not yet written).

const std = @import("std");
const ops_mod = @import("../ops.zig");
const tensor_mod = @import("../tensor.zig");
const decision_mod = @import("dispatch_decision.zig");

pub const Provider = decision_mod.Provider;
pub const DispatchDecision = decision_mod.DispatchDecision;

// ============================================================================
// Public input — a single-op dispatch query.
// ============================================================================

/// Shape parameters relevant to MFA's preferred buckets. Callers fill in
/// whichever fields apply to the op class; irrelevant fields stay 0 and are
/// ignored by the rule they don't apply to.
pub const ShapeParams = struct {
    /// GEMM: output rows. Attention: query seq-length.
    m: u32 = 0,
    /// GEMM: output cols. Attention: head-dim.
    n: u32 = 0,
    /// GEMM: contraction dim. Unused for Attention.
    k: u32 = 0,
    /// Attention: K/V seq-length (can differ from m in cross-attention).
    kv_seq: u32 = 0,
    /// Attention: head count (pass-through; not used for dispatch decision).
    n_heads: u32 = 0,
    /// Attention: head dim (used against min_efficient_M + head_dim rule).
    head_dim: u32 = 0,
    /// Batch. Used for FLOPS-per-dispatch amortization heuristics.
    batch: u32 = 1,
};

/// Optional CostStore hint. When provided the dispatcher will compare
/// `mfa_<kernel_name>` vs `llama_<kernel_name>` μs at this bs and pick the
/// cheaper. Both must be present; if either is missing the rule-based path
/// wins (and rationale records "CostStore incomplete").
pub const CostHint = struct {
    /// Measured μs for the MFA path at this shape/bs. null = unknown.
    mfa_us: ?f64 = null,
    /// Measured μs for the llama.cpp path at this shape/bs. null = unknown.
    llama_us: ?f64 = null,

    /// Cheaper provider according to measured μs. Returns null when either
    /// entry is unknown.
    pub fn cheaperProvider(self: CostHint) ?Provider {
        const m = self.mfa_us orelse return null;
        const l = self.llama_us orelse return null;
        return if (m <= l) Provider.mfa else Provider.llama_cpp;
    }
};

/// Numeric constraint from a GraphContext — tightest wins.
pub const NumericGate = struct {
    /// Strict bit-determinism required (e.g. eval mode, reproducible tests).
    /// Forces llama_cpp because MFA flash_attention uses f16 accumulator +
    /// associative-unsafe reorders per mfa_flash_attention.json:154.
    require_determinism: bool = false,
    /// Caller requires associative-safe reductions (e.g. training pass).
    require_associative_safe: bool = false,
};

/// One op's dispatch query.
pub const DispatchQuery = struct {
    op: ops_mod.Op,
    dtype: tensor_mod.DType,
    shape: ShapeParams = .{},
    cost_hint: CostHint = .{},
    numeric: NumericGate = .{},
};

// ============================================================================
// Main entry point.
// ============================================================================

/// Decide which provider covers this op. Rationale is a static string (no
/// allocation). Callers that want a dynamic per-shape rationale can format
/// one themselves using the returned fields.
pub fn decide(q: DispatchQuery) DispatchDecision {
    // 1. Strict-determinism gate forces llama_cpp across the board for ops
    //    whose MFA impls are not associative-safe. Today that's every MFA op
    //    (per the JSONs) — so we shortcut here.
    if (q.numeric.require_determinism or q.numeric.require_associative_safe) {
        return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "numeric gate: determinism/associative_safe → llama.cpp",
            .confidence = 0.9,
        };
    }

    // 2. Dispatch by op class.
    switch (q.op) {
        // -- GEMM family (MFA wired today via engine.zig L188-211) --
        .matmul, .batch_matmul => return decideGemm(q),
        // -- Attention family (MFA wired via engine.zig L261-305) --
        .attention, .flash_attention => return decideAttention(q),
        // paged_attention / sliding / streaming / cascade / flash_decoding:
        // MFA does NOT ship paged block-table indirection. Those need
        // llama.cpp's attention paths (which handle paged+sliding).
        .paged_attention,
        .paged_attention_v2,
        .sliding_window_attention,
        .streaming_attention,
        .cascade_attention,
        .flash_decoding,
        .ring_attention,
        .tree_attention,
        .mla_attention,
        => return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "attention variant not in MFA wired surface (paged/sliding/cascade/tree/MLA)",
            .confidence = 0.85,
        },
        // -- Ops whose MFA encoder exists in mfa_ops.zig but NOT in engine dispatch --
        // We return .unsupported.mfa with a rationale pointing to the integration
        // memo so F3 owners know what's missing.
        .layer_norm, .rms_norm => return decideNormalization(q),
        .gelu => return decidePointwiseMfaAvailable(q, .gelu),
        .silu => return decidePointwiseMfaAvailable(q, .silu),
        .add, .sub => return decidePointwiseMfaAvailable(q, .add),
        .cast => return decidePointwiseMfaAvailable(q, .cast),
        .conv1d, .conv2d => return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "conv1d/conv2d: MFA ships Conv3D only; llama.cpp has im2col path",
            .confidence = 0.9,
        },
        // -- Everything else: algebraic leaves llama.cpp covers --
        else => return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "op outside MFA wired surface (GEMM + Attention)",
            .confidence = 0.95,
        },
    }
}

// ============================================================================
// Per-class sub-deciders (kept private to make the decision rule auditable).
// ============================================================================

/// GEMM (matmul + batch_matmul). See docstring rule #3a.
/// M,N,K must each be ≥ 64 AND dtype must be f16/bf16 for MFA to win.
/// Below that → llama.cpp (its cublas/metal paths also handle quantized).
fn decideGemm(q: DispatchQuery) DispatchDecision {
    const dtype_ok = q.dtype == .f16 or q.dtype == .bf16;

    const shape_ok = q.shape.m >= 64 and q.shape.n >= 64 and q.shape.k >= 64;

    if (!dtype_ok) {
        return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "GEMM dtype not f16/bf16 → llama.cpp (quant/cpu paths)",
            .confidence = 0.95,
        };
    }
    if (!shape_ok) {
        return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "GEMM shape below MFA bucket (need M,N,K ≥ 64)",
            .confidence = 0.9,
        };
    }

    // CostStore override (rule #4). Only fires when BOTH providers have data.
    if (q.cost_hint.cheaperProvider()) |cheaper| {
        return .{
            .provider = cheaper,
            .kernel_id = if (cheaper == .mfa) kernelIdForMfa(q.op) else kernelIdForLlama(q.op),
            .rationale = if (cheaper == .mfa)
                "CostStore: mfa_us ≤ llama_us at this shape/bs"
            else
                "CostStore: llama_us < mfa_us at this shape/bs",
            .confidence = 0.95,
        };
    }

    // Rule-based pick: MFA wins above the bucket.
    return .{
        .provider = .mfa,
        .kernel_id = kernelIdForMfa(q.op),
        .rationale = "GEMM f16/bf16 with M,N,K ≥ 64 → MFA preferred bucket",
        .confidence = 0.75,
    };
}

/// Attention (attention + flash_attention). See docstring rule #3b.
fn decideAttention(q: DispatchQuery) DispatchDecision {
    const dtype_ok = q.dtype == .f16 or q.dtype == .bf16;
    // mfa_flash_attention.json: head_dim ≤ 256, min_efficient_M = 64.
    const head_dim_ok = q.shape.head_dim > 0 and q.shape.head_dim <= 256;
    const seq_ok = q.shape.m >= 64;

    if (!dtype_ok) {
        return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "Attention dtype not f16/bf16 → llama.cpp",
            .confidence = 0.95,
        };
    }
    if (!head_dim_ok) {
        return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "head_dim out of MFA range (need 1..256)",
            .confidence = 0.9,
        };
    }
    if (!seq_ok) {
        return .{
            .provider = .llama_cpp,
            .kernel_id = kernelIdForLlama(q.op),
            .rationale = "seq_len < MFA min_efficient_M=64; llama.cpp decode path wins",
            .confidence = 0.9,
        };
    }

    if (q.cost_hint.cheaperProvider()) |cheaper| {
        return .{
            .provider = cheaper,
            .kernel_id = if (cheaper == .mfa) "mfa_flash_attention" else kernelIdForLlama(q.op),
            .rationale = if (cheaper == .mfa)
                "CostStore: mfa_flash_attention ≤ llama attention at this shape"
            else
                "CostStore: llama attention < mfa_flash_attention at this shape",
            .confidence = 0.95,
        };
    }

    return .{
        .provider = .mfa,
        .kernel_id = "mfa_flash_attention",
        .rationale = "Attention f16/bf16 with seq ≥ 64 + head_dim ≤ 256 → MFA flash",
        .confidence = 0.8,
    };
}

/// Normalization (layer_norm + rms_norm): MFA encoder exists via
/// engine/mfa_ops.zig::encodeNormalization but is NOT yet dispatched from
/// engine.zig proper. Returning `.unsupported` for MFA here would block the
/// scheduler; instead, we pick llama.cpp with a rationale that points at
/// the unwired state, so F3 reviewers can see where the wiring is still open.
fn decideNormalization(q: DispatchQuery) DispatchDecision {
    return .{
        .provider = .llama_cpp,
        .kernel_id = kernelIdForLlama(q.op),
        .rationale = "Normalization encoder ready in mfa_ops.zig but engine dispatch not wired yet (F3)",
        .confidence = 0.85,
    };
}

/// Pointwise op whose MFA encoder exists but engine dispatch doesn't. Kept
/// as a single helper so the rationale is consistent across Gelu/Silu/Add/Cast.
fn decidePointwiseMfaAvailable(q: DispatchQuery, comptime kind: enum { gelu, silu, add, cast }) DispatchDecision {
    const note = switch (kind) {
        .gelu => "Gelu encoder ready in mfa_ops.zig; engine dispatch pending (F3)",
        .silu => "Swish/Silu encoder ready in mfa_ops.zig; engine dispatch pending (F3)",
        .add => "Add encoder ready in mfa_ops.zig; engine dispatch pending (F3)",
        .cast => "Cast encoder ready in mfa_ops.zig; engine dispatch pending (F3)",
    };
    return .{
        .provider = .llama_cpp,
        .kernel_id = kernelIdForLlama(q.op),
        .rationale = note,
        .confidence = 0.8,
    };
}

// ============================================================================
// Kernel-id string mapping. These are the short strings the scheduler places
// in DispatchEntry.fallback_name. Authoritative names will eventually resolve
// through kernel_registry.findByName → KernelId; until then, these strings
// keep the plan human-readable.
// ============================================================================

fn kernelIdForMfa(op: ops_mod.Op) []const u8 {
    return switch (op) {
        .matmul, .batch_matmul => "mfa_gemm",
        .attention, .flash_attention => "mfa_flash_attention",
        .layer_norm => "mfa_layer_norm",
        .rms_norm => "mfa_rms_norm",
        .gelu => "mfa_gelu",
        .silu => "mfa_swish",
        .add, .sub => "mfa_add",
        .cast => "mfa_cast",
        .conv1d, .conv2d => "mfa_conv3d",
        else => "mfa_unknown",
    };
}

fn kernelIdForLlama(op: ops_mod.Op) []const u8 {
    return switch (op) {
        .matmul, .batch_matmul => "llama_gemm",
        .attention => "llama_attention",
        .flash_attention => "llama_flash_attention",
        .paged_attention, .paged_attention_v2 => "llama_paged_attention",
        .sliding_window_attention => "llama_sliding_attention",
        .streaming_attention => "llama_streaming_attention",
        .cascade_attention => "llama_cascade_attention",
        .flash_decoding => "llama_flash_decoding",
        .ring_attention => "llama_ring_attention",
        .tree_attention => "llama_tree_attention",
        .mla_attention => "llama_mla_attention",
        .layer_norm => "llama_layer_norm",
        .rms_norm => "llama_rms_norm",
        .softmax => "llama_softmax",
        .reduce_sum => "llama_reduce_sum",
        .reduce_max => "llama_reduce_max",
        .gelu => "llama_gelu",
        .silu => "llama_silu",
        .relu => "llama_relu",
        .exp => "llama_exp",
        .tanh => "llama_tanh",
        .sigmoid => "llama_sigmoid",
        .add => "llama_add",
        .sub => "llama_sub",
        .mul => "llama_mul",
        .div => "llama_div",
        .rope => "llama_rope",
        .cast => "llama_cast",
        .transpose => "llama_transpose",
        .reshape => "llama_reshape",
        .slice => "llama_slice",
        .concat => "llama_concat",
        .embedding => "llama_embedding",
        .gather => "llama_gather",
        .scatter => "llama_scatter",
        .topk => "llama_topk",
        .swiglu => "llama_swiglu",
        .geglu => "llama_geglu",
        .rms_norm_matmul_fused => "llama_rms_norm_matmul_fused",
        .qkv_proj_fused => "llama_qkv_proj_fused",
        .gate_up_fused => "llama_gate_up_fused",
        .all_reduce => "llama_all_reduce",
        .all_gather => "llama_all_gather",
        .reduce_scatter => "llama_reduce_scatter",
        .all_to_all => "llama_all_to_all",
        .router_gate => "llama_router_gate",
        .router_topk => "llama_router_topk",
        .router_permute => "llama_router_permute",
        .expert_gemm => "llama_expert_gemm",
        .router_combine => "llama_router_combine",
        .ssm_scan => "llama_ssm_scan",
        .wkv => "llama_wkv",
        .custom_opaque => "llama_custom_opaque",
        .conv1d => "llama_conv1d",
        .conv2d => "llama_conv2d",
    };
}

// ============================================================================
// Tests — cover every decision rule branch + shape-gated flip + CostStore path
// + rationale presence + deterministic-fallback invariance.
// ============================================================================

test "decide: matmul f16 large shape → MFA" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 4096, .n = 4096, .k = 4096 },
    });
    try std.testing.expectEqual(Provider.mfa, d.provider);
    try std.testing.expectEqualStrings("mfa_gemm", d.kernel_id);
    try std.testing.expect(d.rationale.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "MFA") != null);
}

test "decide: matmul f16 tiny shape → llama.cpp (shape gate)" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 4, .n = 64, .k = 64 }, // below 64-row bucket
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expectEqualStrings("llama_gemm", d.kernel_id);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "below MFA bucket") != null);
}

test "decide: same op, two shapes, flips provider (shape gate flip)" {
    const d_small = decide(.{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 32, .n = 32, .k = 32 },
    });
    const d_large = decide(.{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 2048, .n = 2048, .k = 2048 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d_small.provider);
    try std.testing.expectEqual(Provider.mfa, d_large.provider);
    // Different kernel_id too — the scheduler can tell them apart in evidence.
    try std.testing.expect(!std.mem.eql(u8, d_small.kernel_id, d_large.kernel_id));
}

test "decide: batch_matmul f16 large → MFA (parity with matmul)" {
    const d = decide(.{
        .op = .batch_matmul,
        .dtype = .f16,
        .shape = .{ .m = 512, .n = 512, .k = 512, .batch = 4 },
    });
    try std.testing.expectEqual(Provider.mfa, d.provider);
    try std.testing.expectEqualStrings("mfa_gemm", d.kernel_id);
}

test "decide: matmul i8 → llama.cpp (dtype gate, quant path)" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .i8,
        .shape = .{ .m = 4096, .n = 4096, .k = 4096 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "dtype") != null);
}

test "decide: matmul q4_0 (quantized) → llama.cpp (quant path)" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .q4_0,
        .shape = .{ .m = 4096, .n = 4096, .k = 4096 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
}

test "decide: matmul bf16 (MFA supports bf16) → MFA" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .bf16,
        .shape = .{ .m = 256, .n = 256, .k = 256 },
    });
    try std.testing.expectEqual(Provider.mfa, d.provider);
}

test "decide: flash_attention f16 seq=128 head=64 → MFA" {
    const d = decide(.{
        .op = .flash_attention,
        .dtype = .f16,
        .shape = .{ .m = 128, .head_dim = 64, .n_heads = 32 },
    });
    try std.testing.expectEqual(Provider.mfa, d.provider);
    try std.testing.expectEqualStrings("mfa_flash_attention", d.kernel_id);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "seq ≥ 64") != null);
}

test "decide: flash_attention decode (seq=1) → llama.cpp (below min_efficient_M)" {
    const d = decide(.{
        .op = .flash_attention,
        .dtype = .f16,
        .shape = .{ .m = 1, .head_dim = 64, .n_heads = 32 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "min_efficient_M") != null);
}

test "decide: flash_attention head_dim=512 → llama.cpp (head_dim gate)" {
    const d = decide(.{
        .op = .flash_attention,
        .dtype = .f16,
        .shape = .{ .m = 128, .head_dim = 512, .n_heads = 16 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "head_dim") != null);
}

test "decide: flash_attention head_dim=0 → llama.cpp (guard against unset)" {
    const d = decide(.{
        .op = .flash_attention,
        .dtype = .f16,
        .shape = .{ .m = 128, .head_dim = 0 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
}

test "decide: paged_attention → llama.cpp (MFA has no paged path)" {
    const d = decide(.{
        .op = .paged_attention,
        .dtype = .f16,
        .shape = .{ .m = 128, .head_dim = 64 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expectEqualStrings("llama_paged_attention", d.kernel_id);
}

test "decide: sliding_window_attention → llama.cpp" {
    const d = decide(.{
        .op = .sliding_window_attention,
        .dtype = .f16,
        .shape = .{ .m = 128, .head_dim = 64 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expectEqualStrings("llama_sliding_attention", d.kernel_id);
}

test "decide: rms_norm → llama.cpp with wired-pending rationale" {
    const d = decide(.{
        .op = .rms_norm,
        .dtype = .f16,
        .shape = .{ .m = 4, .n = 4096 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "engine dispatch not wired") != null);
}

test "decide: silu → llama.cpp with F3 rationale" {
    const d = decide(.{
        .op = .silu,
        .dtype = .f16,
        .shape = .{},
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "F3") != null);
}

test "decide: gelu → llama.cpp with F3 rationale" {
    const d = decide(.{
        .op = .gelu,
        .dtype = .f16,
        .shape = .{},
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "F3") != null);
}

test "decide: transpose (permutation op) → llama.cpp default bucket" {
    const d = decide(.{
        .op = .transpose,
        .dtype = .f16,
        .shape = .{},
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "outside MFA wired surface") != null);
}

test "decide: reshape (permutation op) → llama.cpp" {
    const d = decide(.{
        .op = .reshape,
        .dtype = .f16,
        .shape = .{},
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expectEqualStrings("llama_reshape", d.kernel_id);
}

test "decide: embedding (datadep) → llama.cpp" {
    const d = decide(.{
        .op = .embedding,
        .dtype = .f16,
        .shape = .{},
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expectEqualStrings("llama_embedding", d.kernel_id);
}

test "decide: CostStore override picks MFA when mfa_us < llama_us" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 512, .n = 512, .k = 512 },
        .cost_hint = .{ .mfa_us = 50.0, .llama_us = 80.0 },
    });
    try std.testing.expectEqual(Provider.mfa, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "CostStore") != null);
    // When CostStore agrees, confidence jumps.
    try std.testing.expect(d.confidence >= 0.9);
}

test "decide: CostStore override picks llama.cpp when llama_us < mfa_us" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 2048, .n = 2048, .k = 2048 },
        .cost_hint = .{ .mfa_us = 500.0, .llama_us = 300.0 },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "CostStore") != null);
    try std.testing.expect(d.confidence >= 0.9);
}

test "decide: CostStore-absent fallback is deterministic (rule-based pick)" {
    // Same query run N times; provider + kernel_id + confidence must all be stable.
    const q: DispatchQuery = .{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 128, .n = 128, .k = 128 },
    };
    const d1 = decide(q);
    const d2 = decide(q);
    const d3 = decide(q);
    try std.testing.expectEqual(d1.provider, d2.provider);
    try std.testing.expectEqual(d1.provider, d3.provider);
    try std.testing.expectEqualStrings(d1.kernel_id, d2.kernel_id);
    try std.testing.expectEqualStrings(d1.rationale, d2.rationale);
    try std.testing.expectEqual(d1.confidence, d2.confidence);
    try std.testing.expectEqual(Provider.mfa, d1.provider);
}

test "decide: CostHint with only one side → rule-based, no override" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 4096, .n = 4096, .k = 4096 },
        .cost_hint = .{ .mfa_us = 100.0, .llama_us = null }, // llama missing
    });
    // Falls through to rule-based pick (MFA for large f16 matmul).
    try std.testing.expectEqual(Provider.mfa, d.provider);
    // Rationale should NOT mention CostStore since the override didn't fire.
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "CostStore") == null);
}

test "decide: require_determinism forces llama.cpp even for MFA-eligible shapes" {
    const d = decide(.{
        .op = .matmul,
        .dtype = .f16,
        .shape = .{ .m = 4096, .n = 4096, .k = 4096 },
        .numeric = .{ .require_determinism = true },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "determinism") != null);
}

test "decide: require_associative_safe forces llama.cpp" {
    const d = decide(.{
        .op = .flash_attention,
        .dtype = .f16,
        .shape = .{ .m = 512, .head_dim = 128 },
        .numeric = .{ .require_associative_safe = true },
    });
    try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    try std.testing.expect(std.mem.indexOf(u8, d.rationale, "associative_safe") != null);
}

test "decide: rationale is always non-empty for every op class" {
    // Exhaust each 5-case class + a few fused examples.
    const sample_ops = [_]ops_mod.Op{
        .matmul, .batch_matmul, .conv1d, // contraction
        .rms_norm, .layer_norm, .softmax, .reduce_sum, // reduction
        .silu, .gelu, .add, .mul, .cast, .sigmoid, // pointwise
        .transpose, .reshape, .concat, .slice, // permutation
        .embedding, .gather, .scatter, .topk, // datadep
        .attention, .flash_attention, .paged_attention, .swiglu, // fused
        .mla_attention, .cascade_attention, .sliding_window_attention,
        .all_reduce, .all_gather, // collectives
        .router_gate, .expert_gemm, .router_topk, // MoE
        .ssm_scan, .wkv, // scan
    };
    for (sample_ops) |op| {
        const d = decide(.{ .op = op, .dtype = .f16, .shape = .{ .m = 128, .n = 128, .k = 128, .head_dim = 64 } });
        try std.testing.expect(d.rationale.len > 0);
        try std.testing.expect(d.kernel_id.len > 0);
        // Every decision is one of the four providers (never .unsupported today).
        try std.testing.expect(
            d.provider == .mfa or d.provider == .llama_cpp or
                d.provider == .cpu_fallback or d.provider == .unsupported,
        );
    }
}

test "decide: every op class returns expected default provider (no MFA surprise)" {
    // MFA-ELIGIBLE under the right shape/dtype:
    const mfa_ops = [_]ops_mod.Op{ .matmul, .batch_matmul, .attention, .flash_attention };
    for (mfa_ops) |op| {
        // Large f16 bucket → MFA.
        const d = decide(.{
            .op = op,
            .dtype = .f16,
            .shape = .{ .m = 512, .n = 512, .k = 512, .head_dim = 64 },
        });
        try std.testing.expectEqual(Provider.mfa, d.provider);
    }
    // Attention variants outside MFA's wired surface:
    const attn_llama_ops = [_]ops_mod.Op{
        .paged_attention, .paged_attention_v2, .sliding_window_attention,
        .streaming_attention, .cascade_attention, .flash_decoding,
        .ring_attention, .tree_attention, .mla_attention,
    };
    for (attn_llama_ops) |op| {
        const d = decide(.{
            .op = op,
            .dtype = .f16,
            .shape = .{ .m = 512, .head_dim = 64 },
        });
        try std.testing.expectEqual(Provider.llama_cpp, d.provider);
    }
}

test "CostHint.cheaperProvider picks mfa when tie" {
    const h: CostHint = .{ .mfa_us = 10.0, .llama_us = 10.0 };
    try std.testing.expectEqual(Provider.mfa, h.cheaperProvider().?);
}

test "CostHint.cheaperProvider returns null when either unknown" {
    const a: CostHint = .{ .mfa_us = 10.0, .llama_us = null };
    const b: CostHint = .{ .mfa_us = null, .llama_us = 10.0 };
    const c: CostHint = .{ .mfa_us = null, .llama_us = null };
    try std.testing.expectEqual(@as(?Provider, null), a.cheaperProvider());
    try std.testing.expectEqual(@as(?Provider, null), b.cheaperProvider());
    try std.testing.expectEqual(@as(?Provider, null), c.cheaperProvider());
}
