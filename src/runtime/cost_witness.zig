const std = @import("std");
const coststore = @import("coststore.zig");
const truth = @import("execution_truth.zig");

pub const EvidenceClass = enum {
    measured,
    estimated,
    declared,
    unavailable,
};

pub const ShapeMatchClass = enum {
    exact_shape,
    label_only,
    unavailable,
};

pub const CostWitness = struct {
    kernel_name: []const u8,
    backend: []const u8,
    shape: coststore.ShapeKey,
    label: []const u8 = "",
    bs: u32 = 0,
    time_us: ?f32 = null,
    source_class: EvidenceClass = .unavailable,
    path_class: truth.ExecutionPathClass = .unknown,
    store_source: ?coststore.CostSource = null,
    specificity: ShapeMatchClass = .unavailable,
    confidence: f32 = 0,

    pub fn fromStore(
        store: *const coststore.CostStore,
        kernel_name: []const u8,
        backend: []const u8,
        shape: coststore.ShapeKey,
        label: []const u8,
        bs: u32,
    ) CostWitness {
        var best_exact: ?coststore.CostEntry = null;
        var best_exact_conf: f32 = -1;
        for (store.entries.items) |entry| {
            const entry_bs = if (entry.bs != 0) entry.bs else entry.key.bs;
            if (!std.mem.eql(u8, entry.key.kernel_name, kernel_name)) continue;
            if (!std.mem.eql(u8, entry.key.backend, backend)) continue;
            if (bs != 0 and entry_bs != bs) continue;
            if (!coststore.ShapeKey.eql(entry.key.shape, shape)) continue;
            const conf = entry.source.confidence();
            if (conf > best_exact_conf) {
                best_exact = entry;
                best_exact_conf = conf;
            }
        }
        if (best_exact) |entry| {
            return fromEntry(entry, kernel_name, backend, shape, label, bs, .exact_shape);
        }

        var best_label: ?coststore.CostEntry = null;
        var best_label_conf: f32 = -1;
        for (store.entries.items) |entry| {
            const entry_bs = if (entry.bs != 0) entry.bs else entry.key.bs;
            const entry_label = if (entry.label.len > 0) entry.label else entry.key.label;
            if (!std.mem.eql(u8, entry.key.kernel_name, kernel_name)) continue;
            if (!std.mem.eql(u8, entry.key.backend, backend)) continue;
            if (bs != 0 and entry_bs != bs) continue;
            if (!std.mem.eql(u8, entry_label, label)) continue;
            const conf = entry.source.confidence();
            if (conf > best_label_conf) {
                best_label = entry;
                best_label_conf = conf;
            }
        }
        if (best_label) |entry| {
            return fromEntry(entry, kernel_name, backend, shape, label, bs, .label_only);
        }

        return .{
            .kernel_name = kernel_name,
            .backend = backend,
            .shape = shape,
            .label = label,
            .bs = bs,
        };
    }

    pub fn effectiveTimeUs(self: CostWitness) f32 {
        return self.time_us orelse std.math.inf(f32);
    }

    pub fn withPathClass(self: CostWitness, path_class: truth.ExecutionPathClass) CostWitness {
        var tagged = self;
        tagged.path_class = path_class;
        return tagged;
    }

    pub fn matchesPathClass(self: CostWitness, path_class: truth.ExecutionPathClass) bool {
        return self.path_class == path_class;
    }

    pub fn isPathClassified(self: CostWitness) bool {
        return self.path_class != .unknown;
    }
};

fn fromEntry(
    entry: coststore.CostEntry,
    kernel_name: []const u8,
    backend: []const u8,
    shape: coststore.ShapeKey,
    label: []const u8,
    bs: u32,
    specificity: ShapeMatchClass,
) CostWitness {
    return .{
        .kernel_name = kernel_name,
        .backend = backend,
        .shape = shape,
        .label = label,
        .bs = bs,
        .time_us = entry.time_us,
        .source_class = classifySource(entry.source),
        .store_source = entry.source,
        .specificity = specificity,
        .confidence = entry.source.confidence(),
    };
}

fn classifySource(source: coststore.CostSource) EvidenceClass {
    return switch (source) {
        .native_metal, .measured => .measured,
        .native_scaled, .simulated, .roofline_derived, .python_spike => .estimated,
    };
}

test "cost_witness prefers exact-shape evidence over coarser label evidence" {
    const a = std.testing.allocator;
    var store = try coststore.CostStore.init(a);
    defer store.deinit();

    const shape = coststore.ShapeKey{ .batch = 1, .m = 64, .k = 128, .n = 256, .dtype_tag = 1 };

    try store.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "m1",
            .level = .l1_independent,
            .shape = .{},
            .label = "q_proj",
            .bs = 1,
        },
        .label = "q_proj",
        .bs = 1,
        .time_us = 9.0,
        .source = .simulated,
    });
    try store.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "m1",
            .level = .l1_independent,
            .shape = shape,
            .label = "q_proj",
            .bs = 1,
        },
        .label = "q_proj",
        .bs = 1,
        .time_us = 12.0,
        .source = .measured,
    });

    const witness = CostWitness.fromStore(&store, "gemm", "m1", shape, "q_proj", 1);
    try std.testing.expectEqual(ShapeMatchClass.exact_shape, witness.specificity);
    try std.testing.expectEqual(EvidenceClass.measured, witness.source_class);
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), witness.time_us.?, 0.001);
}

test "cost_witness falls back to label evidence when shape evidence is absent" {
    const a = std.testing.allocator;
    var store = try coststore.CostStore.init(a);
    defer store.deinit();

    try store.upsert(.{
        .key = .{
            .kernel_name = "rms_norm",
            .backend = "m1",
            .level = .l1_independent,
            .shape = .{},
            .label = "attn_norm",
            .bs = 2,
        },
        .label = "attn_norm",
        .bs = 2,
        .time_us = 4.5,
        .source = .native_scaled,
    });

    const witness = CostWitness.fromStore(&store, "rms_norm", "m1", .{ .batch = 2 }, "attn_norm", 2);
    try std.testing.expectEqual(ShapeMatchClass.label_only, witness.specificity);
    try std.testing.expectEqual(EvidenceClass.estimated, witness.source_class);
    try std.testing.expectApproxEqAbs(@as(f32, 4.5), witness.time_us.?, 0.001);
}

test "cost_witness records explicit unavailability when the store has no usable evidence" {
    const a = std.testing.allocator;
    var store = try coststore.CostStore.init(a);
    defer store.deinit();

    const witness = CostWitness.fromStore(&store, "unknown_kernel", "m1", .{}, "", 1);
    try std.testing.expectEqual(EvidenceClass.unavailable, witness.source_class);
    try std.testing.expectEqual(ShapeMatchClass.unavailable, witness.specificity);
    try std.testing.expect(std.math.isInf(witness.effectiveTimeUs()));
}

test "cost_witness keeps execution path truth separate from evidence class" {
    const base = CostWitness{
        .kernel_name = "embed",
        .backend = "mlx",
        .shape = .{ .batch = 16, .seq = 128 },
        .time_us = 33.0,
        .source_class = .measured,
        .specificity = .exact_shape,
        .confidence = 1.0,
    };
    const quantized = base.withPathClass(.native_quantized);
    const borrowed = base.withPathClass(.borrowed_engine);

    try std.testing.expect(quantized.isPathClassified());
    try std.testing.expect(quantized.matchesPathClass(.native_quantized));
    try std.testing.expect(!quantized.matchesPathClass(.borrowed_engine));
    try std.testing.expect(borrowed.matchesPathClass(.borrowed_engine));
    try std.testing.expect(!base.isPathClassified());
}
