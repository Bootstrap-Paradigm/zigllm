// import_artifact_witness.zig — truthful bridge from imported artifacts to
// quantization/layout/runtime-admissibility classes.
//
// Scope:
//   - classify what an imported artifact LOOKS LIKE today
//   - do NOT claim execute closure
//   - keep the object small and reusable by later route/provider work
//
// This file deliberately sits between raw intake (`gguf_reader`,
// `safetensors_reader`, `hf_config`) and later provider/runtime lanes.
// It answers:
//
//   "What artifact do we have?"
//   "What quant/layout truth does the artifact itself expose?"
//   "What runtime-admissibility class is honest right now?"
//
// It does NOT answer:
//
//   "Can a specific backend execute it end-to-end today?"
//
// That distinction is the point of Wave 1.

const std = @import("std");
const tensor = @import("../ir/tensor.zig");
const gguf = @import("../intake/gguf_reader.zig");
const hf = @import("../intake/hf_config.zig");
const safetensors = @import("../intake/safetensors_reader.zig");
const artifact_locator = @import("../intake/artifact_locator.zig");

pub const ArtifactKind = enum {
    safetensors,
    gguf,
    hf_config_only,
};

pub const ArtifactOrigin = enum {
    imported,
    borrowed_external,
    config_only,
};

pub const QuantFamily = enum {
    dense_fp,
    q4,
    q5,
    q8,
    integer_packed,
    mixed,
    unknown,
};

pub const MlxAffineTriplet = struct {
    packed_dtype: tensor.DType,
    scales_dtype: tensor.DType,
    biases_dtype: tensor.DType,
};

pub const QuantScheme = union(enum) {
    dense_fp: tensor.DType,
    ggml_block: tensor.DType,
    mlx_affine_triplet: MlxAffineTriplet,
    integer_dense: tensor.DType,
    mixed: void,
    unknown: void,

    pub fn name(self: QuantScheme) []const u8 {
        return switch (self) {
            .dense_fp => "dense_fp",
            .ggml_block => "ggml_block",
            .mlx_affine_triplet => "mlx_affine_triplet",
            .integer_dense => "integer_dense",
            .mixed => "mixed",
            .unknown => "unknown",
        };
    }
};

pub const LayoutWitness = union(enum) {
    dense_homogeneous: tensor.DType,
    dense_mixed_float: void,
    ggml_block_homogeneous: tensor.DType,
    mlx_affine_triplet: MlxAffineTriplet,
    integer_dense: tensor.DType,
    mixed: void,
    config_only: void,
    unknown: void,

    pub fn name(self: LayoutWitness) []const u8 {
        return switch (self) {
            .dense_homogeneous => "dense_homogeneous",
            .dense_mixed_float => "dense_mixed_float",
            .ggml_block_homogeneous => "ggml_block_homogeneous",
            .mlx_affine_triplet => "mlx_affine_triplet",
            .integer_dense => "integer_dense",
            .mixed => "mixed",
            .config_only => "config_only",
            .unknown => "unknown",
        };
    }
};

pub const RuntimeAdmissibilityClass = enum {
    config_only_scaffold,
    native_dense_fp_candidate,
    native_quantized_candidate,
    dequant_then_dense_candidate,
    borrowed_external_only,
    blocked,
};

pub const RuntimeAdmissibility = struct {
    class: RuntimeAdmissibilityClass,
    reason: []const u8,
};

pub const ImportArtifactWitness = struct {
    artifact_kind: ArtifactKind,
    origin: ArtifactOrigin,
    architecture: []const u8 = "",
    model_type: []const u8 = "",
    has_config: bool,
    tensor_count: usize,
    dense_float_tensor_count: usize,
    integer_tensor_count: usize,
    direct_quantized_tensor_count: usize,
    mlx_affine_triplet_count: usize,
    family: QuantFamily,
    scheme: QuantScheme,
    layout: LayoutWitness,
    homogeneous: bool,
    runtime: RuntimeAdmissibility,
};

pub const LoadedImportArtifactWitness = struct {
    resolved: artifact_locator.ResolvedArtifactInput,
    hf_config: ?hf.HfConfig = null,
    gguf_meta: ?gguf.Metadata = null,
    safetensors_header: ?safetensors.Safetensors = null,
    witness: ImportArtifactWitness,

    pub fn deinit(self: *LoadedImportArtifactWitness, allocator: std.mem.Allocator) void {
        if (self.hf_config) |*cfg| cfg.deinit();
        if (self.gguf_meta) |*meta| meta.deinit();
        if (self.safetensors_header) |*st| st.deinit();
        self.resolved.deinit(allocator);
        self.* = undefined;
    }
};

pub fn loadFromPath(path: []const u8, allocator: std.mem.Allocator) !LoadedImportArtifactWitness {
    var resolved = try artifact_locator.resolve(path, allocator);
    errdefer resolved.deinit(allocator);

    switch (resolved.kind) {
        .safetensors => {
            var st = try safetensors.readFile(resolved.path, allocator);
            errdefer st.deinit();

            var cfg_opt: ?hf.HfConfig = null;
            errdefer if (cfg_opt) |*cfg| cfg.deinit();
            if (resolved.sibling_config_path) |cfg_path| {
                cfg_opt = try hf.readFile(cfg_path, allocator);
            }

            const witness = fromSafetensorsHeader(&st, if (cfg_opt) |*cfg| cfg else null);
            return .{
                .resolved = resolved,
                .hf_config = cfg_opt,
                .safetensors_header = st,
                .witness = witness,
            };
        },
        .gguf => {
            var meta = try gguf.readFile(resolved.path, allocator);
            errdefer meta.deinit();
            const witness = fromGgufMetadata(&meta);
            return .{
                .resolved = resolved,
                .gguf_meta = meta,
                .witness = witness,
            };
        },
        .json => {
            var cfg = try hf.readFile(resolved.path, allocator);
            errdefer cfg.deinit();
            const witness = fromHfConfig(&cfg);
            return .{
                .resolved = resolved,
                .hf_config = cfg,
                .witness = witness,
            };
        },
    }
}

pub fn fromHfConfig(cfg: *const hf.HfConfig) ImportArtifactWitness {
    return .{
        .artifact_kind = .hf_config_only,
        .origin = .config_only,
        .architecture = primaryArchitecture(cfg),
        .model_type = cfg.model_type,
        .has_config = true,
        .tensor_count = 0,
        .dense_float_tensor_count = 0,
        .integer_tensor_count = 0,
        .direct_quantized_tensor_count = 0,
        .mlx_affine_triplet_count = 0,
        .family = .unknown,
        .scheme = .unknown,
        .layout = .config_only,
        .homogeneous = false,
        .runtime = .{
            .class = .config_only_scaffold,
            .reason = "config exists, but no weight artifact is attached; planner/config scaffolding only",
        },
    };
}

pub fn fromGgufMetadata(meta: *const gguf.Metadata) ImportArtifactWitness {
    const counts = countGgufTensorKinds(meta);
    const arch = meta.architecture() orelse "";

    if (counts.total == 0) {
        return .{
            .artifact_kind = .gguf,
            .origin = .borrowed_external,
            .architecture = arch,
            .model_type = arch,
            .has_config = true,
            .tensor_count = @intCast(meta.tensor_count),
            .dense_float_tensor_count = 0,
            .integer_tensor_count = 0,
            .direct_quantized_tensor_count = 0,
            .mlx_affine_triplet_count = 0,
            .family = .unknown,
            .scheme = .unknown,
            .layout = .unknown,
            .homogeneous = false,
            .runtime = .{
                .class = .borrowed_external_only,
                .reason = "GGUF metadata is available, but tensor infos were not parsed; borrowed external runtime is still the only truthful lane here",
            },
        };
    }

    if (counts.direct_quantized > 0) {
        const primary_quant = counts.primary_quantized.?;
        const primary_dtype = ggufTensorTypeToTensorDType(primary_quant);
        return .{
            .artifact_kind = .gguf,
            .origin = .borrowed_external,
            .architecture = arch,
            .model_type = arch,
            .has_config = true,
            .tensor_count = counts.total,
            .dense_float_tensor_count = counts.dense_float,
            .integer_tensor_count = counts.integer,
            .direct_quantized_tensor_count = counts.direct_quantized,
            .mlx_affine_triplet_count = 0,
            .family = familyFromGgufQuant(primary_quant),
            .scheme = if (primary_dtype) |dtype| .{ .ggml_block = dtype } else .unknown,
            .layout = if (counts.dense_float == 0 and counts.integer == 0 and counts.quantized_dtype_count <= 1)
                if (primary_dtype) |dtype| .{ .ggml_block_homogeneous = dtype } else .unknown
            else
                .mixed,
            .homogeneous = counts.dense_float == 0 and counts.integer == 0 and counts.quantized_dtype_count <= 1,
            .runtime = .{
                .class = .native_quantized_candidate,
                .reason = "GGUF tensor infos expose block-quantized leaves; artifact admission can now truthfully surface a native-quantized candidate, even though execute closure is still pending",
            },
        };
    }

    if (counts.dense_float == counts.total) {
        const primary = ggufTensorTypeToTensorDType(counts.primary_float orelse .f16) orelse .f16;
        const homogeneous = counts.float_dtype_count <= 1;
        return .{
            .artifact_kind = .gguf,
            .origin = .borrowed_external,
            .architecture = arch,
            .model_type = arch,
            .has_config = true,
            .tensor_count = counts.total,
            .dense_float_tensor_count = counts.dense_float,
            .integer_tensor_count = counts.integer,
            .direct_quantized_tensor_count = counts.direct_quantized,
            .mlx_affine_triplet_count = 0,
            .family = .dense_fp,
            .scheme = .{ .dense_fp = primary },
            .layout = if (homogeneous) .{ .dense_homogeneous = primary } else .dense_mixed_float,
            .homogeneous = homogeneous,
            .runtime = .{
                .class = .native_dense_fp_candidate,
                .reason = "GGUF tensor infos expose only dense floating-point leaves; native dense-fp admission is now truthful at the artifact layer",
            },
        };
    }

    if (counts.integer > 0 and counts.direct_quantized == 0) {
        const primary = ggufTensorTypeToTensorDType(counts.primary_integer orelse .i32) orelse .i32;
        return .{
            .artifact_kind = .gguf,
            .origin = .borrowed_external,
            .architecture = arch,
            .model_type = arch,
            .has_config = true,
            .tensor_count = counts.total,
            .dense_float_tensor_count = counts.dense_float,
            .integer_tensor_count = counts.integer,
            .direct_quantized_tensor_count = counts.direct_quantized,
            .mlx_affine_triplet_count = 0,
            .family = .integer_packed,
            .scheme = .{ .integer_dense = primary },
            .layout = .{ .integer_dense = primary },
            .homogeneous = counts.integer_dtype_count <= 1,
            .runtime = .{
                .class = .dequant_then_dense_candidate,
                .reason = "GGUF tensor infos expose integer-packed leaves without a recognized native quantized scheme; only a dequant-then-dense lane is truthful today",
            },
        };
    }

    return .{
        .artifact_kind = .gguf,
        .origin = .borrowed_external,
        .architecture = arch,
        .model_type = arch,
        .has_config = true,
        .tensor_count = counts.total,
        .dense_float_tensor_count = counts.dense_float,
        .integer_tensor_count = counts.integer,
        .direct_quantized_tensor_count = counts.direct_quantized,
        .mlx_affine_triplet_count = 0,
        .family = .mixed,
        .scheme = .mixed,
        .layout = .mixed,
        .homogeneous = false,
        .runtime = .{
            .class = .blocked,
            .reason = "GGUF tensor infos expose a mixed layout that does not collapse to one truthful runtime candidate yet",
        },
    };
}

pub fn fromSafetensorsHeader(
    st: *const safetensors.Safetensors,
    cfg_opt: ?*const hf.HfConfig,
) ImportArtifactWitness {
    const counts = countTensorKinds(st);
    const mlx_triplets = countMlxAffineTriplets(st);
    const has_config = cfg_opt != null;

    const arch = if (cfg_opt) |cfg| primaryArchitecture(cfg) else "";
    const model_type = if (cfg_opt) |cfg| cfg.model_type else "";

    if (counts.total == 0) {
        return .{
            .artifact_kind = .safetensors,
            .origin = .imported,
            .architecture = arch,
            .model_type = model_type,
            .has_config = has_config,
            .tensor_count = 0,
            .dense_float_tensor_count = 0,
            .integer_tensor_count = 0,
            .direct_quantized_tensor_count = 0,
            .mlx_affine_triplet_count = 0,
            .family = .unknown,
            .scheme = .unknown,
            .layout = .unknown,
            .homogeneous = false,
            .runtime = .{
                .class = .blocked,
                .reason = "safetensors header contains no tensor entries",
            },
        };
    }

    if (mlx_triplets > 0 and counts.integer_weight_tensors > 0 and mlx_triplets == counts.integer_weight_tensors) {
        const triplet = firstMlxAffineTriplet(st).?;
        return .{
            .artifact_kind = .safetensors,
            .origin = .imported,
            .architecture = arch,
            .model_type = model_type,
            .has_config = has_config,
            .tensor_count = counts.total,
            .dense_float_tensor_count = counts.dense_float,
            .integer_tensor_count = counts.integer,
            .direct_quantized_tensor_count = counts.direct_quantized,
            .mlx_affine_triplet_count = mlx_triplets,
            .family = .integer_packed,
            .scheme = .{ .mlx_affine_triplet = triplet },
            .layout = .{ .mlx_affine_triplet = triplet },
            .homogeneous = false,
            .runtime = if (has_config)
                .{
                    .class = .native_quantized_candidate,
                    .reason = "recognized packed weight + scales + biases triplets in safetensors; provider-specific quantized execute closure is still pending",
                }
            else
                .{
                    .class = .blocked,
                    .reason = "recognized quantized triplets, but no HF config is attached to admit an architecture/runtime lane",
                },
        };
    }

    if (counts.direct_quantized > 0 and counts.direct_quantized == counts.total) {
        const primary = counts.primary_quantized orelse .q4_0;
        return .{
            .artifact_kind = .safetensors,
            .origin = .imported,
            .architecture = arch,
            .model_type = model_type,
            .has_config = has_config,
            .tensor_count = counts.total,
            .dense_float_tensor_count = counts.dense_float,
            .integer_tensor_count = counts.integer,
            .direct_quantized_tensor_count = counts.direct_quantized,
            .mlx_affine_triplet_count = 0,
            .family = familyFromDirectQuant(primary),
            .scheme = .{ .ggml_block = primary },
            .layout = .{ .ggml_block_homogeneous = primary },
            .homogeneous = true,
            .runtime = if (has_config)
                .{
                    .class = .native_quantized_candidate,
                    .reason = "artifact carries direct block-quantized tensor dtypes; scheme-aware provider admission can reason about it, but execute closure is still pending",
                }
            else
                .{
                    .class = .blocked,
                    .reason = "block-quantized safetensors artifact has no attached config; architecture/runtime admission is blocked",
                },
        };
    }

    if (counts.dense_float == counts.total) {
        const primary = counts.primary_float orelse .f16;
        const homogeneous = counts.float_dtype_count <= 1;
        return .{
            .artifact_kind = .safetensors,
            .origin = .imported,
            .architecture = arch,
            .model_type = model_type,
            .has_config = has_config,
            .tensor_count = counts.total,
            .dense_float_tensor_count = counts.dense_float,
            .integer_tensor_count = counts.integer,
            .direct_quantized_tensor_count = counts.direct_quantized,
            .mlx_affine_triplet_count = 0,
            .family = .dense_fp,
            .scheme = .{ .dense_fp = primary },
            .layout = if (homogeneous) .{ .dense_homogeneous = primary } else .dense_mixed_float,
            .homogeneous = homogeneous,
            .runtime = if (has_config)
                .{
                    .class = .native_dense_fp_candidate,
                    .reason = "dense floating-point safetensors weights plus HF config are present; native dense-fp runtime may admit this artifact once architecture-specific execute closure exists",
                }
            else
                .{
                    .class = .blocked,
                    .reason = "dense floating-point safetensors weights are present, but no HF config is attached for architecture/runtime admission",
                },
        };
    }

    if (counts.integer > 0 and counts.direct_quantized == 0 and mlx_triplets == 0) {
        const primary = counts.primary_integer orelse .u32;
        return .{
            .artifact_kind = .safetensors,
            .origin = .imported,
            .architecture = arch,
            .model_type = model_type,
            .has_config = has_config,
            .tensor_count = counts.total,
            .dense_float_tensor_count = counts.dense_float,
            .integer_tensor_count = counts.integer,
            .direct_quantized_tensor_count = counts.direct_quantized,
            .mlx_affine_triplet_count = 0,
            .family = .integer_packed,
            .scheme = .{ .integer_dense = primary },
            .layout = .{ .integer_dense = primary },
            .homogeneous = counts.integer_dtype_count <= 1,
            .runtime = if (has_config)
                .{
                    .class = .dequant_then_dense_candidate,
                    .reason = "integer-weight safetensors artifact lacks a recognized quant companion layout; only a dequant-then-dense lane is truthful today",
                }
            else
                .{
                    .class = .blocked,
                    .reason = "integer-weight safetensors artifact lacks both a recognized quant layout and an attached config",
                },
        };
    }

    return .{
        .artifact_kind = .safetensors,
        .origin = .imported,
        .architecture = arch,
        .model_type = model_type,
        .has_config = has_config,
        .tensor_count = counts.total,
        .dense_float_tensor_count = counts.dense_float,
        .integer_tensor_count = counts.integer,
        .direct_quantized_tensor_count = counts.direct_quantized,
        .mlx_affine_triplet_count = mlx_triplets,
        .family = .mixed,
        .scheme = .mixed,
        .layout = .mixed,
        .homogeneous = false,
        .runtime = if (has_config)
            .{
                .class = .blocked,
                .reason = "artifact mixes float/integer/quantized layouts without a single recognized runtime scheme; import truth is known, execute admission is blocked",
            }
        else
            .{
                .class = .blocked,
                .reason = "artifact mixes multiple layouts and no config is attached; both scheme admission and architecture admission are blocked",
            },
    };
}

const TensorCounts = struct {
    total: usize = 0,
    dense_float: usize = 0,
    integer: usize = 0,
    direct_quantized: usize = 0,
    integer_weight_tensors: usize = 0,
    primary_float: ?tensor.DType = null,
    primary_integer: ?tensor.DType = null,
    primary_quantized: ?tensor.DType = null,
    float_dtype_count: u8 = 0,
    integer_dtype_count: u8 = 0,
};

const GgufTensorCounts = struct {
    total: usize = 0,
    dense_float: usize = 0,
    integer: usize = 0,
    direct_quantized: usize = 0,
    primary_float: ?gguf.TensorType = null,
    primary_integer: ?gguf.TensorType = null,
    primary_quantized: ?gguf.TensorType = null,
    float_dtype_count: u8 = 0,
    integer_dtype_count: u8 = 0,
    quantized_dtype_count: u8 = 0,
};

fn countTensorKinds(st: *const safetensors.Safetensors) TensorCounts {
    var out = TensorCounts{};
    var seen_float = std.EnumSet(tensor.DType).initEmpty();
    var seen_int = std.EnumSet(tensor.DType).initEmpty();

    for (st.entries) |e| {
        out.total += 1;
        if (e.dtype.isFloat()) {
            out.dense_float += 1;
            if (out.primary_float == null) out.primary_float = e.dtype;
            seen_float.insert(e.dtype);
        } else if (e.dtype.isQuantized()) {
            out.direct_quantized += 1;
            if (out.primary_quantized == null) out.primary_quantized = e.dtype;
        } else {
            out.integer += 1;
            if (out.primary_integer == null) out.primary_integer = e.dtype;
            seen_int.insert(e.dtype);
            if (std.mem.endsWith(u8, e.name, ".weight")) out.integer_weight_tensors += 1;
        }
    }

    out.float_dtype_count = @intCast(seen_float.count());
    out.integer_dtype_count = @intCast(seen_int.count());
    return out;
}

fn countGgufTensorKinds(meta: *const gguf.Metadata) GgufTensorCounts {
    var out = GgufTensorCounts{};
    var seen_float = std.StaticBitSet(32).initEmpty();
    var seen_int = std.StaticBitSet(32).initEmpty();
    var seen_quant = std.StaticBitSet(32).initEmpty();

    for (meta.tensors.items) |entry| {
        out.total += 1;
        if (entry.tensor_type.isFloat()) {
            out.dense_float += 1;
            if (out.primary_float == null) out.primary_float = entry.tensor_type;
            seen_float.set(@intFromEnum(entry.tensor_type));
        } else if (entry.tensor_type.isQuantized()) {
            out.direct_quantized += 1;
            if (out.primary_quantized == null) out.primary_quantized = entry.tensor_type;
            seen_quant.set(@intFromEnum(entry.tensor_type));
        } else if (entry.tensor_type.isInteger()) {
            out.integer += 1;
            if (out.primary_integer == null) out.primary_integer = entry.tensor_type;
            seen_int.set(@intFromEnum(entry.tensor_type));
        }
    }

    out.float_dtype_count = @intCast(seen_float.count());
    out.integer_dtype_count = @intCast(seen_int.count());
    out.quantized_dtype_count = @intCast(seen_quant.count());
    return out;
}

fn countMlxAffineTriplets(st: *const safetensors.Safetensors) usize {
    var count: usize = 0;
    for (st.entries) |e| {
        if (!std.mem.endsWith(u8, e.name, ".weight")) continue;
        if (e.dtype.isFloat() or e.dtype.isQuantized()) continue;
        if (hasCompanion(st, baseName(e.name), ".scales") and hasCompanion(st, baseName(e.name), ".biases")) {
            count += 1;
        }
    }
    return count;
}

fn firstMlxAffineTriplet(st: *const safetensors.Safetensors) ?MlxAffineTriplet {
    for (st.entries) |e| {
        if (!std.mem.endsWith(u8, e.name, ".weight")) continue;
        if (e.dtype.isFloat() or e.dtype.isQuantized()) continue;
        const base = baseName(e.name);
        const scales = findCompanion(st, base, ".scales") orelse continue;
        const biases = findCompanion(st, base, ".biases") orelse continue;
        if (!scales.dtype.isFloat() or !biases.dtype.isFloat()) continue;
        return .{
            .packed_dtype = e.dtype,
            .scales_dtype = scales.dtype,
            .biases_dtype = biases.dtype,
        };
    }
    return null;
}

fn baseName(weight_name: []const u8) []const u8 {
    return weight_name[0 .. weight_name.len - ".weight".len];
}

fn hasCompanion(st: *const safetensors.Safetensors, base: []const u8, suffix: []const u8) bool {
    return findCompanion(st, base, suffix) != null;
}

fn findCompanion(st: *const safetensors.Safetensors, base: []const u8, suffix: []const u8) ?safetensors.TensorEntry {
    for (st.entries) |e| {
        if (!std.mem.startsWith(u8, e.name, base)) continue;
        if (e.name.len != base.len + suffix.len) continue;
        if (std.mem.eql(u8, e.name[base.len..], suffix)) return e;
    }
    return null;
}

fn primaryArchitecture(cfg: *const hf.HfConfig) []const u8 {
    if (cfg.architectures.len > 0) return cfg.architectures[0];
    return cfg.model_type;
}

fn familyFromDirectQuant(dtype: tensor.DType) QuantFamily {
    return switch (dtype) {
        .q4_0, .q4_k => .q4,
        .q5_k => .q5,
        .q8_0, .q8_k => .q8,
        else => .unknown,
    };
}

fn familyFromGgufQuant(tensor_type: gguf.TensorType) QuantFamily {
    return switch (tensor_type) {
        .q4_0, .q4_1, .q4_k => .q4,
        .q5_0, .q5_1, .q5_k => .q5,
        .q8_0, .q8_1, .q8_k => .q8,
        else => .unknown,
    };
}

fn ggufTensorTypeToTensorDType(tensor_type: gguf.TensorType) ?tensor.DType {
    return switch (tensor_type) {
        .f16 => .f16,
        .f32 => .f32,
        .q4_0 => .q4_0,
        .q4_k => .q4_k,
        .q5_k => .q5_k,
        .q8_0 => .q8_0,
        .q8_k => .q8_k,
        .i8 => .i8,
        .i16 => .i16,
        .i32 => .i32,
        else => null,
    };
}

fn writeU32(writer: anytype, value: u32) !void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, value, .little);
    try writer.writeAll(&buf);
}

fn writeU64(writer: anytype, value: u64) !void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, value, .little);
    try writer.writeAll(&buf);
}

fn writeString(writer: anytype, value: []const u8) !void {
    try writeU64(writer, value.len);
    try writer.writeAll(value);
}

fn writeSyntheticGguf(
    dir: std.fs.Dir,
    path: []const u8,
    arch: []const u8,
    tensors: []const gguf.TensorInfo,
) !void {
    var file = try dir.createFile(path, .{});
    defer file.close();

    try file.writeAll("GGUF");
    try writeU32(file, 3);
    try writeU64(file, tensors.len);
    try writeU64(file, 1);

    try writeString(file, "general.architecture");
    try writeU32(file, @intFromEnum(gguf.ValueType.string));
    try writeString(file, arch);

    for (tensors) |tensor_info| {
        try writeString(file, tensor_info.name);
        try writeU32(file, @intCast(tensor_info.dims.len));
        for (tensor_info.dims) |dim| try writeU64(file, dim);
        try writeU32(file, @intFromEnum(tensor_info.tensor_type));
        try writeU64(file, tensor_info.offset);
    }
}

test "artifact witness: config only stays scaffold" {
    const cfg_bytes =
        \\{
        \\  "architectures": ["Qwen3ForCausalLM"],
        \\  "model_type": "qwen3",
        \\  "hidden_size": 1024
        \\}
    ;
    var cfg = try hf.parse(cfg_bytes, std.testing.allocator);
    defer cfg.deinit();

    const w = fromHfConfig(&cfg);
    try std.testing.expectEqual(ArtifactKind.hf_config_only, w.artifact_kind);
    try std.testing.expectEqual(RuntimeAdmissibilityClass.config_only_scaffold, w.runtime.class);
    try std.testing.expectEqualStrings("Qwen3ForCausalLM", w.architecture);
}

test "artifact witness: dense bf16 safetensors become native dense-fp candidate" {
    const header =
        \\{
        \\  "embed_tokens.weight":{"dtype":"BF16","shape":[151669,1024],"data_offsets":[0,310618112]},
        \\  "layers.0.input_layernorm.weight":{"dtype":"BF16","shape":[1024],"data_offsets":[310618112,310620160]}
        \\}
    ;
    var st = try safetensors.parseHeader(header, 33392, std.testing.allocator);
    defer st.deinit();

    const cfg_bytes =
        \\{
        \\  "architectures": ["Qwen3ForCausalLM"],
        \\  "model_type": "qwen3",
        \\  "hidden_size": 1024,
        \\  "num_hidden_layers": 28,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 8,
        \\  "intermediate_size": 3072,
        \\  "vocab_size": 151669
        \\}
    ;
    var cfg = try hf.parse(cfg_bytes, std.testing.allocator);
    defer cfg.deinit();

    const w = fromSafetensorsHeader(&st, &cfg);
    try std.testing.expectEqual(QuantFamily.dense_fp, w.family);
    try std.testing.expectEqual(RuntimeAdmissibilityClass.native_dense_fp_candidate, w.runtime.class);
    try std.testing.expectEqualStrings("Qwen3ForCausalLM", w.architecture);
    try std.testing.expectEqual(@as(usize, 2), w.dense_float_tensor_count);
    try std.testing.expectEqual(@as(usize, 0), w.integer_tensor_count);
}

test "artifact witness: mlx triplets become native quantized candidate" {
    const header =
        \\{
        \\  "model.embed_tokens.weight":{"dtype":"U32","shape":[49152,72],"data_offsets":[0,14155776]},
        \\  "model.embed_tokens.scales":{"dtype":"F16","shape":[49152,9],"data_offsets":[14155776,15040512]},
        \\  "model.embed_tokens.biases":{"dtype":"F16","shape":[49152,9],"data_offsets":[15040512,15925248]},
        \\  "model.layers.0.input_layernorm.weight":{"dtype":"F16","shape":[576],"data_offsets":[15925248,15926400]}
        \\}
    ;
    var st = try safetensors.parseHeader(header, 74719, std.testing.allocator);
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
    var cfg = try hf.parse(cfg_bytes, std.testing.allocator);
    defer cfg.deinit();

    const w = fromSafetensorsHeader(&st, &cfg);
    try std.testing.expectEqual(QuantFamily.integer_packed, w.family);
    try std.testing.expectEqual(RuntimeAdmissibilityClass.native_quantized_candidate, w.runtime.class);
    try std.testing.expectEqual(@as(usize, 1), w.mlx_affine_triplet_count);
    try std.testing.expectEqualStrings("mlx_affine_triplet", w.layout.name());
}

test "artifact witness: quantized gguf becomes native quantized candidate" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tensors = [_]gguf.TensorInfo{
        .{
            .name = "tok_embeddings.weight",
            .dims = &.{ 64, 128 },
            .tensor_type = .q4_k,
            .offset = 128,
        },
        .{
            .name = "output_norm.weight",
            .dims = &.{128},
            .tensor_type = .f16,
            .offset = 512,
        },
    };
    try writeSyntheticGguf(tmp.dir, "quant.gguf", "llama", tensors[0..]);

    const path = try tmp.dir.realpathAlloc(std.testing.allocator, "quant.gguf");
    defer std.testing.allocator.free(path);

    var meta = try gguf.readFile(path, std.testing.allocator);
    defer meta.deinit();

    const w = fromGgufMetadata(&meta);
    try std.testing.expectEqual(ArtifactKind.gguf, w.artifact_kind);
    try std.testing.expectEqual(RuntimeAdmissibilityClass.native_quantized_candidate, w.runtime.class);
    try std.testing.expectEqual(QuantFamily.q4, w.family);
    try std.testing.expectEqual(@as(usize, 1), w.direct_quantized_tensor_count);
    try std.testing.expectEqual(@as(usize, 1), w.dense_float_tensor_count);
}

test "artifact witness: dense gguf becomes native dense-fp candidate" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tensors = [_]gguf.TensorInfo{
        .{
            .name = "embed.weight",
            .dims = &.{ 64, 128 },
            .tensor_type = .f16,
            .offset = 128,
        },
        .{
            .name = "norm.weight",
            .dims = &.{128},
            .tensor_type = .f32,
            .offset = 1024,
        },
    };
    try writeSyntheticGguf(tmp.dir, "dense.gguf", "qwen3", tensors[0..]);

    const path = try tmp.dir.realpathAlloc(std.testing.allocator, "dense.gguf");
    defer std.testing.allocator.free(path);

    var meta = try gguf.readFile(path, std.testing.allocator);
    defer meta.deinit();

    const w = fromGgufMetadata(&meta);
    try std.testing.expectEqual(RuntimeAdmissibilityClass.native_dense_fp_candidate, w.runtime.class);
    try std.testing.expectEqual(QuantFamily.dense_fp, w.family);
    try std.testing.expectEqual(@as(usize, 2), w.dense_float_tensor_count);
}

test "artifact witness: loadFromPath resolves config plus safetensors directory" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const header_json =
        \\{
        \\  "model.embed_tokens.weight":{"dtype":"U32","shape":[49152,72],"data_offsets":[0,64]},
        \\  "model.embed_tokens.scales":{"dtype":"F16","shape":[49152,9],"data_offsets":[64,128]},
        \\  "model.embed_tokens.biases":{"dtype":"F16","shape":[49152,9],"data_offsets":[128,192]},
        \\  "model.layers.0.input_layernorm.weight":{"dtype":"F16","shape":[576],"data_offsets":[192,256]}
        \\}
    ;
    const cfg_json =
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

    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = cfg_json });

    const model_file = try tmp.dir.createFile("model.safetensors", .{});
    defer model_file.close();
    var writer = model_file.deprecatedWriter();
    try writer.writeInt(u64, header_json.len, .little);
    try writer.writeAll(header_json);
    try writer.writeByteNTimes(0, 256);

    const root = try tmp.dir.realpathAlloc(std.testing.allocator, ".");
    defer std.testing.allocator.free(root);

    var loaded = try loadFromPath(root, std.testing.allocator);
    defer loaded.deinit(std.testing.allocator);

    try std.testing.expectEqual(artifact_locator.ResolvedArtifactInput.Kind.safetensors, loaded.resolved.kind);
    try std.testing.expect(loaded.hf_config != null);
    try std.testing.expect(loaded.safetensors_header != null);
    try std.testing.expectEqual(RuntimeAdmissibilityClass.native_quantized_candidate, loaded.witness.runtime.class);
    try std.testing.expectEqualStrings("llama", loaded.witness.model_type);
}

test "artifact witness: loadFromPath keeps config-only directory scaffold truth" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const cfg_json =
        \\{
        \\  "architectures": ["Qwen3ForCausalLM"],
        \\  "model_type": "qwen3",
        \\  "hidden_size": 1024
        \\}
    ;
    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = cfg_json });

    const root = try tmp.dir.realpathAlloc(std.testing.allocator, ".");
    defer std.testing.allocator.free(root);

    var loaded = try loadFromPath(root, std.testing.allocator);
    defer loaded.deinit(std.testing.allocator);

    try std.testing.expectEqual(artifact_locator.ResolvedArtifactInput.Kind.json, loaded.resolved.kind);
    try std.testing.expect(loaded.hf_config != null);
    try std.testing.expectEqual(RuntimeAdmissibilityClass.config_only_scaffold, loaded.witness.runtime.class);
    try std.testing.expectEqualStrings("Qwen3ForCausalLM", loaded.witness.architecture);
}
