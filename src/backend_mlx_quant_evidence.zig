const std = @import("std");
const unified_algebra = @import("backend_algebra_unified.zig");
const import_artifact = @import("artifact/import_artifact_witness.zig");
const hf = @import("intake/hf_config.zig");
const safetensors = @import("intake/safetensors_reader.zig");

// MLX-specific quant leaf evidence for the algebra embedding lane.
//
// Scope:
// - make the current MLX leaf/runtime truth explicit
// - stay provider-local for Wave 1 instead of inventing the global contract
// - keep the object pure Zig so it can be tested without MLX headers/runtime

pub const mlx_affine_scheme_name: []const u8 = "affine";
pub const grouped_affine_rows_layout_tag: []const u8 = "grouped_affine_rows";
pub const mlx_affine_group_size: u32 = 64;
pub const mlx_affine_bits: u8 = 4;
pub const mlx_affine_group_size_c: c_int = 64;
pub const mlx_affine_bits_c: c_int = 4;

const no_slices = [_]OutputSlice{};
const no_covers = [_]LeafKind{};

pub const ProviderKind = enum {
    baseline,
    fused,
};

pub const QuantFamily = enum {
    dense_fp,
    q4,
    q6,
    q8,
};

pub const QuantScheme = enum {
    none,
    mlx_affine_grouped,
};

pub const QuantOrigin = enum {
    imported,
    quantized_here,
    borrowed_external,
};

pub const WeightLayout = enum {
    dense,
    grouped_affine_rows,
};

pub const LeafKind = enum {
    embedding_lookup,
    q_proj,
    k_proj,
    v_proj,
    qkv_proj_fused,
    o_proj,
    gate_proj,
    up_proj,
    gate_up_proj_fused,
    down_proj,
    lm_head,
};

pub const KernelKind = enum {
    mlx_quantized_matmul,
    mlx_dequantize,
    mlx_take_axis,
    mlx_transpose_axes,
    mlx_matmul,
    mlx_slice,
};

pub const ExecutionTruth = enum {
    native_quantized,
    native_dense_fp,
    borrowed_engine,
    dequant_then_dense,
    scaffold_fallback,
};

pub const OutputSlice = struct {
    leaf: LeafKind,
    start: u16,
    len: u16,
};

pub const LayoutWitness = struct {
    layout: WeightLayout,
    group_size: ?u32 = null,
    bits: ?u8 = null,
    has_scales: bool = false,
    has_biases: bool = false,
    concat_axis: ?u8 = null,
    output_slices: []const OutputSlice = &no_slices,
};

pub const QuantWitness = struct {
    family: QuantFamily,
    scheme: QuantScheme,
    origin: QuantOrigin,
    layout: LayoutWitness,

    pub fn isQuantized(self: QuantWitness) bool {
        return self.family != .dense_fp;
    }
};

pub const ExecutionWitness = struct {
    truth: ExecutionTruth,
    primary_kernel: KernelKind,
    staged_from_kernel: ?KernelKind = null,
    split_kernel: ?KernelKind = null,
};

pub const LeafWitness = struct {
    leaf: LeafKind,
    artifact: QuantWitness,
    execution: ExecutionWitness,
    covers: []const LeafKind = &no_covers,
    note: []const u8 = "",

    pub fn coversLeaf(self: LeafWitness, target: LeafKind) bool {
        if (self.leaf == target) return true;
        for (self.covers) |covered| {
            if (covered == target) return true;
        }
        return false;
    }
};

pub const ProviderWitness = struct {
    provider_name: []const u8,
    backend_name: []const u8 = "mlx-c",
    provider_kind: ProviderKind,
    model_name: []const u8 = "SmolLM-135M-Instruct-4bit",
    leaves: []const LeafWitness,

    pub fn findLeaf(self: *const ProviderWitness, leaf: LeafKind) ?*const LeafWitness {
        for (self.leaves) |*witness| {
            if (witness.leaf == leaf) return witness;
        }
        return null;
    }

    pub fn findCoveringLeaf(self: *const ProviderWitness, leaf: LeafKind) ?*const LeafWitness {
        for (self.leaves) |*witness| {
            if (witness.coversLeaf(leaf)) return witness;
        }
        return null;
    }

    pub fn countTruth(self: *const ProviderWitness, truth: ExecutionTruth) usize {
        var count: usize = 0;
        for (self.leaves) |witness| {
            if (witness.execution.truth == truth) count += 1;
        }
        return count;
    }
};

pub fn quantAdmissionInputForImportedEmbedding(
    witness: *const import_artifact.ImportArtifactWitness,
) ?unified_algebra.QuantAdmissionInput {
    return switch (witness.scheme) {
        .mlx_affine_triplet => .{
            .concrete_scheme = mlx_affine_scheme_name,
            .layout_tag = grouped_affine_rows_layout_tag,
            .source = .imported,
        },
        else => null,
    };
}

const qkv_slices = [_]OutputSlice{
    .{ .leaf = .q_proj, .start = 0, .len = 576 },
    .{ .leaf = .k_proj, .start = 576, .len = 192 },
    .{ .leaf = .v_proj, .start = 768, .len = 192 },
};

const gate_up_slices = [_]OutputSlice{
    .{ .leaf = .gate_proj, .start = 0, .len = 1536 },
    .{ .leaf = .up_proj, .start = 1536, .len = 1536 },
};

const imported_affine_q4 = QuantWitness{
    .family = .q4,
    .scheme = .mlx_affine_grouped,
    .origin = .imported,
    .layout = .{
        .layout = .grouped_affine_rows,
        .group_size = mlx_affine_group_size,
        .bits = mlx_affine_bits,
        .has_scales = true,
        .has_biases = true,
    },
};

const imported_affine_q4_qkv_fused = QuantWitness{
    .family = .q4,
    .scheme = .mlx_affine_grouped,
    .origin = .imported,
    .layout = .{
        .layout = .grouped_affine_rows,
        .group_size = mlx_affine_group_size,
        .bits = mlx_affine_bits,
        .has_scales = true,
        .has_biases = true,
        .concat_axis = 0,
        .output_slices = &qkv_slices,
    },
};

const imported_affine_q4_gate_up_fused = QuantWitness{
    .family = .q4,
    .scheme = .mlx_affine_grouped,
    .origin = .imported,
    .layout = .{
        .layout = .grouped_affine_rows,
        .group_size = mlx_affine_group_size,
        .bits = mlx_affine_bits,
        .has_scales = true,
        .has_biases = true,
        .concat_axis = 0,
        .output_slices = &gate_up_slices,
    },
};

const baseline_leaves = [_]LeafWitness{
    .{
        .leaf = .embedding_lookup,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .dequant_then_dense,
            .primary_kernel = .mlx_take_axis,
            .staged_from_kernel = .mlx_dequantize,
        },
        .note = "embedding table is dequantized once at load and lookup executes on the dense runtime view",
    },
    .{
        .leaf = .q_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .k_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .v_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .o_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .gate_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .up_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .down_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .lm_head,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_dense_fp,
            .primary_kernel = .mlx_matmul,
            .staged_from_kernel = .mlx_dequantize,
        },
        .note = "lm_head consumes the transposed dense embedding view materialized from imported quantized weights",
    },
};

const fused_leaves = [_]LeafWitness{
    .{
        .leaf = .embedding_lookup,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .dequant_then_dense,
            .primary_kernel = .mlx_take_axis,
            .staged_from_kernel = .mlx_dequantize,
        },
        .note = "embedding table is dequantized once at load and lookup executes on the dense runtime view",
    },
    .{
        .leaf = .qkv_proj_fused,
        .artifact = imported_affine_q4_qkv_fused,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
            .split_kernel = .mlx_slice,
        },
        .covers = &[_]LeafKind{ .q_proj, .k_proj, .v_proj },
        .note = "Q/K/V quantized weights, scales, and biases are concatenated along axis 0 and split after one qmm",
    },
    .{
        .leaf = .o_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .gate_up_proj_fused,
        .artifact = imported_affine_q4_gate_up_fused,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
            .split_kernel = .mlx_slice,
        },
        .covers = &[_]LeafKind{ .gate_proj, .up_proj },
        .note = "Gate/Up quantized weights, scales, and biases are concatenated along axis 0 and split after one qmm",
    },
    .{
        .leaf = .down_proj,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_quantized,
            .primary_kernel = .mlx_quantized_matmul,
        },
    },
    .{
        .leaf = .lm_head,
        .artifact = imported_affine_q4,
        .execution = .{
            .truth = .native_dense_fp,
            .primary_kernel = .mlx_matmul,
            .staged_from_kernel = .mlx_dequantize,
        },
        .note = "lm_head consumes the transposed dense embedding view materialized from imported quantized weights",
    },
};

const baseline_provider = ProviderWitness{
    .provider_name = "mlx/smollm-135m-4bit",
    .provider_kind = .baseline,
    .leaves = &baseline_leaves,
};

const fused_provider = ProviderWitness{
    .provider_name = "mlx/smollm-135m-4bit-fused",
    .provider_kind = .fused,
    .leaves = &fused_leaves,
};

pub fn providerWitness(kind: ProviderKind) *const ProviderWitness {
    return switch (kind) {
        .baseline => &baseline_provider,
        .fused => &fused_provider,
    };
}

pub fn writeProviderWitnessLine(writer: anytype, witness: *const ProviderWitness) !void {
    try writer.print(
        "mlx-quant-provider: {s}  kind={s}  leaves={d}  native_quantized={d}  dequant_then_dense={d}  native_dense_fp={d}\n",
        .{
            witness.provider_name,
            @tagName(witness.provider_kind),
            witness.leaves.len,
            witness.countTruth(.native_quantized),
            witness.countTruth(.dequant_then_dense),
            witness.countTruth(.native_dense_fp),
        },
    );
}

const testing = std.testing;

test "baseline witness separates imported q4 artifact truth from execution truth" {
    const witness = providerWitness(.baseline);
    try testing.expectEqual(@as(usize, 9), witness.leaves.len);
    try testing.expectEqual(@as(usize, 7), witness.countTruth(.native_quantized));
    try testing.expectEqual(@as(usize, 1), witness.countTruth(.dequant_then_dense));
    try testing.expectEqual(@as(usize, 1), witness.countTruth(.native_dense_fp));

    const embedding = witness.findLeaf(.embedding_lookup) orelse return error.MissingEmbeddingWitness;
    try testing.expectEqual(ExecutionTruth.dequant_then_dense, embedding.execution.truth);
    try testing.expectEqual(KernelKind.mlx_take_axis, embedding.execution.primary_kernel);
    try testing.expectEqual(@as(?KernelKind, .mlx_dequantize), embedding.execution.staged_from_kernel);
    try testing.expect(embedding.artifact.isQuantized());
    try testing.expectEqual(QuantScheme.mlx_affine_grouped, embedding.artifact.scheme);
    try testing.expectEqual(@as(?u32, mlx_affine_group_size), embedding.artifact.layout.group_size);
    try testing.expectEqual(@as(?u8, mlx_affine_bits), embedding.artifact.layout.bits);

    const q_proj = witness.findLeaf(.q_proj) orelse return error.MissingQProjWitness;
    try testing.expectEqual(ExecutionTruth.native_quantized, q_proj.execution.truth);
    try testing.expectEqual(KernelKind.mlx_quantized_matmul, q_proj.execution.primary_kernel);

    const lm_head = witness.findLeaf(.lm_head) orelse return error.MissingLmHeadWitness;
    try testing.expectEqual(ExecutionTruth.native_dense_fp, lm_head.execution.truth);
    try testing.expectEqual(KernelKind.mlx_matmul, lm_head.execution.primary_kernel);
    try testing.expectEqual(@as(?KernelKind, .mlx_dequantize), lm_head.execution.staged_from_kernel);
}

test "fused witness exposes concat layout and logical coverage explicitly" {
    const witness = providerWitness(.fused);
    try testing.expectEqual(@as(usize, 6), witness.leaves.len);
    try testing.expectEqual(@as(usize, 4), witness.countTruth(.native_quantized));
    try testing.expectEqual(@as(usize, 1), witness.countTruth(.dequant_then_dense));
    try testing.expectEqual(@as(usize, 1), witness.countTruth(.native_dense_fp));

    const qkv = witness.findLeaf(.qkv_proj_fused) orelse return error.MissingQkvWitness;
    try testing.expectEqual(ExecutionTruth.native_quantized, qkv.execution.truth);
    try testing.expectEqual(@as(?u8, 0), qkv.artifact.layout.concat_axis);
    try testing.expectEqual(@as(usize, 3), qkv.artifact.layout.output_slices.len);
    try testing.expectEqual(LeafKind.q_proj, qkv.artifact.layout.output_slices[0].leaf);
    try testing.expectEqual(@as(u16, 576), qkv.artifact.layout.output_slices[0].len);
    try testing.expect(qkv.coversLeaf(.q_proj));
    try testing.expect(qkv.coversLeaf(.k_proj));
    try testing.expect(qkv.coversLeaf(.v_proj));

    const q_cover = witness.findCoveringLeaf(.q_proj) orelse return error.MissingQProjCoverage;
    try testing.expectEqual(LeafKind.qkv_proj_fused, q_cover.leaf);

    const gate_up = witness.findLeaf(.gate_up_proj_fused) orelse return error.MissingGateUpWitness;
    try testing.expectEqual(@as(usize, 2), gate_up.artifact.layout.output_slices.len);
    try testing.expect(gate_up.coversLeaf(.gate_proj));
    try testing.expect(gate_up.coversLeaf(.up_proj));
}

test "witness line reports truthful execution mix" {
    var buf: [256]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try writeProviderWitnessLine(fbs.writer(), providerWitness(.fused));
    const out = fbs.getWritten();
    try testing.expect(std.mem.indexOf(u8, out, "mlx/smollm-135m-4bit-fused") != null);
    try testing.expect(std.mem.indexOf(u8, out, "native_quantized=4") != null);
    try testing.expect(std.mem.indexOf(u8, out, "dequant_then_dense=1") != null);
    try testing.expect(std.mem.indexOf(u8, out, "native_dense_fp=1") != null);
    try testing.expect(std.mem.endsWith(u8, out, "\n"));
}

test "mlx quant evidence upgrades imported mlx-affine witness into scheme-aware admission input" {
    const header =
        \\{
        \\  "model.embed_tokens.weight":{"dtype":"U32","shape":[49152,72],"data_offsets":[0,64]},
        \\  "model.embed_tokens.scales":{"dtype":"F16","shape":[49152,9],"data_offsets":[64,128]},
        \\  "model.embed_tokens.biases":{"dtype":"F16","shape":[49152,9],"data_offsets":[128,192]},
        \\  "model.layers.0.input_layernorm.weight":{"dtype":"F16","shape":[576],"data_offsets":[192,256]}
        \\}
    ;
    var st = try safetensors.parseHeader(header, 8, testing.allocator);
    defer st.deinit();

    const cfg_bytes =
        \\{
        \\  "architectures": ["LlamaForCausalLM"],
        \\  "model_type": "llama",
        \\  "hidden_size": 576,
        \\  "num_hidden_layers": 30,
        \\  "num_attention_heads": 9,
        \\  "num_key_value_heads": 3,
        \\  "intermediate_size": 1536,
        \\  "vocab_size": 49152
        \\}
    ;
    var cfg = try hf.parse(cfg_bytes, testing.allocator);
    defer cfg.deinit();

    const witness = import_artifact.fromSafetensorsHeader(&st, &cfg);
    const quant = quantAdmissionInputForImportedEmbedding(&witness) orelse return error.TestUnexpectedResult;

    try testing.expectEqualStrings(mlx_affine_scheme_name, quant.concrete_scheme.?);
    try testing.expectEqualStrings(grouped_affine_rows_layout_tag, quant.layout_tag.?);
    try testing.expectEqual(unified_algebra.QuantWitnessSource.imported, quant.source);

    const route = unified_algebra.UnifiedAlgebraBackend.routeAdmission(.embedding, .{
        .numeric = .q4,
        .quant = quant,
    });
    switch (route) {
        .deferred => |deferred| {
            try testing.expectEqual(unified_algebra.AdmissionReason.quantized_embedding_provider_admission_pending, deferred.admission_reason);
            try testing.expectEqual(unified_algebra.QuantWitnessRequirement.scheme_aware_provider_admission, deferred.quant.required_witness);
        },
        else => return error.TestUnexpectedResult,
    }
}
