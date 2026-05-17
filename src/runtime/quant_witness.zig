const std = @import("std");
const tensor = @import("../ir/tensor.zig");

/// Coarse quant family kept separate from the exact concrete scheme.
/// This is the level that existing `NumericClass.q4/q6/q8` reasoning speaks.
pub const QuantFamily = enum(u8) {
    dense_fp,
    q4,
    q6,
    q8,
    i8,
};

/// Where the quantized artifact truth came from.
pub const QuantSource = enum(u8) {
    imported,
    quantized_here,
    borrowed_external,
};

/// Storage/layout assumptions that matter for lawful provider matching.
pub const QuantLayout = enum(u8) {
    dense,
    ggml_block,
    ggml_k_block,
    affine_grouped,
    rowwise,
};

/// Concrete schemes. The coarse family is intentionally not enough because
/// provider leaves consume materially different storage/layout contracts.
pub const QuantScheme = enum(u8) {
    dense_fp,
    ggml_q4_0,
    ggml_q4_k,
    ggml_q6_k,
    ggml_q8_0,
    ggml_q8_k,
    mlx_affine_q4,
    mlx_affine_q6,
    mlx_affine_q8,
    rowwise_i8,

    pub fn family(self: QuantScheme) QuantFamily {
        return switch (self) {
            .dense_fp => .dense_fp,
            .ggml_q4_0, .ggml_q4_k, .mlx_affine_q4 => .q4,
            .ggml_q6_k, .mlx_affine_q6 => .q6,
            .ggml_q8_0, .ggml_q8_k, .mlx_affine_q8 => .q8,
            .rowwise_i8 => .i8,
        };
    }

    pub fn layout(self: QuantScheme) QuantLayout {
        return switch (self) {
            .dense_fp => .dense,
            .ggml_q4_0, .ggml_q8_0 => .ggml_block,
            .ggml_q4_k, .ggml_q6_k, .ggml_q8_k => .ggml_k_block,
            .mlx_affine_q4, .mlx_affine_q6, .mlx_affine_q8 => .affine_grouped,
            .rowwise_i8 => .rowwise,
        };
    }
};

pub const QuantWitness = struct {
    family: QuantFamily,
    scheme: QuantScheme,
    layout: QuantLayout,
    group_size: u16 = 0,
    has_scales: bool = false,
    has_offsets: bool = false,
    source: QuantSource,
    storage_dtype: ?tensor.DType = null,

    pub fn dense(dtype: tensor.DType, source: QuantSource) QuantWitness {
        std.debug.assert(dtype.isFloat());
        return .{
            .family = .dense_fp,
            .scheme = .dense_fp,
            .layout = .dense,
            .source = source,
            .storage_dtype = dtype,
        };
    }

    pub fn fromDType(dtype: tensor.DType, source: QuantSource) QuantWitness {
        return switch (dtype) {
            .f16, .bf16, .f32, .f64 => dense(dtype, source),
            .q4_0 => .{
                .family = .q4,
                .scheme = .ggml_q4_0,
                .layout = .ggml_block,
                .group_size = 32,
                .has_scales = true,
                .source = source,
                .storage_dtype = dtype,
            },
            .q4_k => .{
                .family = .q4,
                .scheme = .ggml_q4_k,
                .layout = .ggml_k_block,
                .group_size = 256,
                .has_scales = true,
                .has_offsets = true,
                .source = source,
                .storage_dtype = dtype,
            },
            .q8_0 => .{
                .family = .q8,
                .scheme = .ggml_q8_0,
                .layout = .ggml_block,
                .group_size = 32,
                .has_scales = true,
                .source = source,
                .storage_dtype = dtype,
            },
            .q8_k => .{
                .family = .q8,
                .scheme = .ggml_q8_k,
                .layout = .ggml_k_block,
                .group_size = 256,
                .has_scales = true,
                .has_offsets = true,
                .source = source,
                .storage_dtype = dtype,
            },
            .i8 => .{
                .family = .i8,
                .scheme = .rowwise_i8,
                .layout = .rowwise,
                .group_size = 1,
                .source = source,
                .storage_dtype = dtype,
            },
            else => @panic("QuantWitness.fromDType: dtype has no modeled quant scheme yet"),
        };
    }

    pub fn mlxAffineQ4(group_size: u16, source: QuantSource) QuantWitness {
        std.debug.assert(group_size != 0);
        return .{
            .family = .q4,
            .scheme = .mlx_affine_q4,
            .layout = .affine_grouped,
            .group_size = group_size,
            .has_scales = true,
            .has_offsets = true,
            .source = source,
        };
    }

    pub fn mlxAffineQ6(group_size: u16, source: QuantSource) QuantWitness {
        std.debug.assert(group_size != 0);
        return .{
            .family = .q6,
            .scheme = .mlx_affine_q6,
            .layout = .affine_grouped,
            .group_size = group_size,
            .has_scales = true,
            .has_offsets = true,
            .source = source,
        };
    }

    pub fn mlxAffineQ8(group_size: u16, source: QuantSource) QuantWitness {
        std.debug.assert(group_size != 0);
        return .{
            .family = .q8,
            .scheme = .mlx_affine_q8,
            .layout = .affine_grouped,
            .group_size = group_size,
            .has_scales = true,
            .has_offsets = true,
            .source = source,
        };
    }

    pub fn isQuantized(self: QuantWitness) bool {
        return self.family != .dense_fp;
    }
};

test "quant_witness maps ggml q4_0 dtype to concrete scheme metadata" {
    const witness = QuantWitness.fromDType(.q4_0, .imported);
    try std.testing.expectEqual(QuantFamily.q4, witness.family);
    try std.testing.expectEqual(QuantScheme.ggml_q4_0, witness.scheme);
    try std.testing.expectEqual(QuantLayout.ggml_block, witness.layout);
    try std.testing.expectEqual(@as(u16, 32), witness.group_size);
    try std.testing.expect(witness.has_scales);
    try std.testing.expect(!witness.has_offsets);
    try std.testing.expectEqual(QuantSource.imported, witness.source);
    try std.testing.expectEqual(tensor.DType.q4_0, witness.storage_dtype.?);
}

test "quant_witness keeps dense fp separate from quantized families" {
    const witness = QuantWitness.fromDType(.bf16, .borrowed_external);
    try std.testing.expectEqual(QuantFamily.dense_fp, witness.family);
    try std.testing.expectEqual(QuantScheme.dense_fp, witness.scheme);
    try std.testing.expectEqual(QuantLayout.dense, witness.layout);
    try std.testing.expect(!witness.isQuantized());
    try std.testing.expectEqual(QuantSource.borrowed_external, witness.source);
    try std.testing.expectEqual(tensor.DType.bf16, witness.storage_dtype.?);
}

test "quant_witness can model non-ggml affine q4 separately from coarse q4" {
    const witness = QuantWitness.mlxAffineQ4(64, .quantized_here);
    try std.testing.expectEqual(QuantFamily.q4, witness.family);
    try std.testing.expectEqual(QuantScheme.mlx_affine_q4, witness.scheme);
    try std.testing.expectEqual(QuantLayout.affine_grouped, witness.layout);
    try std.testing.expectEqual(@as(u16, 64), witness.group_size);
    try std.testing.expect(witness.has_scales);
    try std.testing.expect(witness.has_offsets);
    try std.testing.expectEqual(QuantSource.quantized_here, witness.source);
    try std.testing.expect(witness.isQuantized());
}
