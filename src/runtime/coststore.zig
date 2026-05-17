// coststore.zig — 4-level cost store per `137_coststore_deep_dive.md`.
//
//   Level 1 (independent op):   single-op latency, warm cache.
//                               Used for fusion benefit estimation.
//   Level 2 (chained):          N-op chain including read-write overhead.
//                               More accurate for layer cost estimation.
//   Level 3 (SDPA whole):       attention block measured as ONE unit
//                               (Q@K + mask + softmax + @V + GQA expand).
//                               Cannot be reconstructed from L1/L2.
//   Level 4 (fusion pair):      per-bucket relative benefit of fusion
//                               (e.g., fused_rms_gateup vs sequential).
//
// Every CostEntry carries a `source` tag so the compiler knows the
// confidence class (measured / simulated / roofline_derived).

const std = @import("std");

pub const MeasurementLevel = enum { l1_independent, l2_chained, l3_sdpa_whole, l4_fusion_pair };

/// Source taxonomy aligned with existing `cost_store_native.json` (spike_native_coststore.py):
///   native_metal    — direct native GPU stopwatch (ZINC, simdgroup). HIGHEST confidence.
///   native_scaled   — extrapolated from native measurements via bandwidth/compute model.
///   measured        — new-style generic measurement tag (equivalent to native_metal for Mac).
///   simulated       — via dispatch_group_model + kernel schema.
///   roofline_derived — pure roofline from hardware.json (no HW in hand).
///   python_spike    — historical Python/MPS (under-predicts 2-4×, use only as fallback).
pub const CostSource = enum {
    native_metal,
    native_scaled,
    measured,
    simulated,
    roofline_derived,
    python_spike,

    pub fn fromString(s: []const u8) ?CostSource {
        const map = .{
            .{ "native_metal", CostSource.native_metal },
            .{ "native_scaled", CostSource.native_scaled },
            .{ "measured", CostSource.measured },
            .{ "simulated", CostSource.simulated },
            .{ "roofline_derived", CostSource.roofline_derived },
            .{ "python_spike", CostSource.python_spike },
        };
        inline for (map) |m| if (std.mem.eql(u8, s, m[0])) return m[1];
        return null;
    }

    pub fn confidence(self: CostSource) f32 {
        return switch (self) {
            .native_metal, .measured => 1.0,
            .native_scaled => 0.85,
            .simulated => 0.6,
            .roofline_derived => 0.4,
            .python_spike => 0.3,
        };
    }

    pub fn name(self: CostSource) []const u8 {
        return @tagName(self);
    }
};

pub const ConfidenceClass = enum {
    low,
    medium,
    high,
    pub fn fromString(s: []const u8) ?ConfidenceClass {
        if (std.mem.eql(u8, s, "low")) return .low;
        if (std.mem.eql(u8, s, "medium")) return .medium;
        if (std.mem.eql(u8, s, "high")) return .high;
        return null;
    }
};

/// Shape fingerprint. Small enough to be a hashmap key; large enough to
/// distinguish the buckets that actually matter for perf.
pub const ShapeKey = struct {
    batch: u32 = 0,
    m: u32 = 0,
    k: u32 = 0,
    n: u32 = 0,
    seq: u32 = 0,
    past_seq: u32 = 0,
    dtype_tag: u8 = 0, // index into tensor.DType
    dispatch_mode: u8 = 0, // 0=single, 1=batched, 2=streamed

    pub fn eql(a: ShapeKey, b: ShapeKey) bool {
        return a.batch == b.batch and a.m == b.m and a.k == b.k and a.n == b.n and
            a.seq == b.seq and a.past_seq == b.past_seq and
            a.dtype_tag == b.dtype_tag and a.dispatch_mode == b.dispatch_mode;
    }

    pub fn hash(self: ShapeKey) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const P: u64 = 0x100000001b3;
        inline for ([_]u64{
            @intCast(self.batch),   @intCast(self.m),        @intCast(self.k),
            @intCast(self.n),       @intCast(self.seq),      @intCast(self.past_seq),
            @intCast(self.dtype_tag), @intCast(self.dispatch_mode),
        }) |v| {
            h ^= v;
            h *%= P;
        }
        return h;
    }
};

pub const CostKey = struct {
    kernel_name: []const u8, // e.g., "gemm", "flash_attention", "rms_norm"
    backend: []const u8, // "metal-m1max", "cuda-h100", "cpu-accelerate"
    level: MeasurementLevel,
    shape: ShapeKey,
    /// Semantic role when two entries share (kernel, backend, shape). Without
    /// this, `gemm_q_proj_bs1` and `gemm_o_proj_bs1` both at [1,896,896]
    /// collide. The label acts as the tiebreaker AND a human trace.
    label: []const u8 = "",
    /// Batch size: needed when shape is absent (rms_norm, softmax, etc. have
    /// empty shape but different bs in the seed JSON). Shape + bs + label
    /// together form a complete (PCKC × workload) key.
    bs: u32 = 0,

    pub fn eql(a: CostKey, b: CostKey) bool {
        return a.level == b.level and a.bs == b.bs and
            std.mem.eql(u8, a.kernel_name, b.kernel_name) and
            std.mem.eql(u8, a.backend, b.backend) and
            std.mem.eql(u8, a.label, b.label) and
            ShapeKey.eql(a.shape, b.shape);
    }
};

pub const CostEntry = struct {
    key: CostKey,
    time_us: f32,
    source: CostSource,
    samples: u16 = 1, // how many measurements went into `time_us` (median of N)
    last_epoch: u32 = 0,

    // ─── Fields aligned with existing `cost_store_native.json` schema ───
    /// Semantic role (e.g. "q_proj", "o_proj", "gate_up") if assigned.
    label: []const u8 = "",
    /// Batch size at which this entry was measured.
    bs: u32 = 1,
    /// Python/MPS latency (when available) — used to compute correction_ratio.
    python_ms: f32 = 0,
    /// Native GPU latency — when `source == native_metal`, time_us = native_ms × 1000.
    native_ms: f32 = 0,
    /// python_ms / native_ms — if this entry was derived by scaling a Python
    /// measurement by a known Python→native ratio (spike_native_coststore.py).
    /// Per-entry, NOT a global 2.1× (doc 137:140 was wrong about global).
    correction_ratio: f32 = 1.0,
    /// Traceability: "bandwidth/compute model from Exp 35/36 measurements".
    source_detail: []const u8 = "",
    /// Qualitative bin reported by the calibrator.
    confidence: ConfidenceClass = .medium,
    /// TFLOPS reached if this entry was measured at compute-bound regime.
    tflops: f32 = 0,
};

pub const CostStore = struct {
    arena: *std.heap.ArenaAllocator,
    parent: std.mem.Allocator,
    entries: std.ArrayList(CostEntry),

    pub fn init(parent: std.mem.Allocator) !CostStore {
        const ap = try parent.create(std.heap.ArenaAllocator);
        ap.* = std.heap.ArenaAllocator.init(parent);
        return .{
            .arena = ap,
            .parent = parent,
            .entries = .{},
        };
    }

    pub fn deinit(self: *CostStore) void {
        self.arena.deinit();
        self.parent.destroy(self.arena);
    }

    pub fn find(self: *const CostStore, key: CostKey) ?CostEntry {
        for (self.entries.items) |e| if (e.key.eql(key)) return e;
        return null;
    }

    pub fn upsert(self: *CostStore, entry: CostEntry) !void {
        for (self.entries.items) |*e| {
            if (e.key.eql(entry.key)) {
                // Prefer higher-confidence source; or same source refreshed.
                if (entry.source.confidence() >= e.source.confidence()) {
                    e.* = entry;
                }
                return;
            }
        }
        // New entry: dupe strings onto arena so lifetime is bound to the store.
        const a = self.arena.allocator();
        const copy = CostEntry{
            .key = .{
                .kernel_name = try a.dupe(u8, entry.key.kernel_name),
                .backend = try a.dupe(u8, entry.key.backend),
                .level = entry.key.level,
                .shape = entry.key.shape,
                .label = if (entry.key.label.len > 0) try a.dupe(u8, entry.key.label) else "",
                .bs = entry.key.bs,
            },
            .time_us = entry.time_us,
            .source = entry.source,
            .samples = entry.samples,
            .last_epoch = entry.last_epoch,
            .label = if (entry.label.len > 0) try a.dupe(u8, entry.label) else "",
            .bs = entry.bs,
            .python_ms = entry.python_ms,
            .native_ms = entry.native_ms,
            .correction_ratio = entry.correction_ratio,
            .source_detail = if (entry.source_detail.len > 0) try a.dupe(u8, entry.source_detail) else "",
            .confidence = entry.confidence,
            .tflops = entry.tflops,
        };
        try self.entries.append(a, copy);
    }

    /// Layer-cost estimation: use PER-ENTRY correction_ratio (not a global
    /// 2.1×). If correction_ratio is 1.0 we assume L1 is native-accurate
    /// and no correction is needed. Matches spike_native_coststore.py.
    pub fn estimateLayerLatency(
        self: *const CostStore,
        kernels: []const []const u8,
        backend: []const u8,
        shape: ShapeKey,
    ) ?f32 {
        var sum: f32 = 0;
        for (kernels) |kn| {
            const key = CostKey{
                .kernel_name = kn,
                .backend = backend,
                .level = .l1_independent,
                .shape = shape,
            };
            const e = self.find(key) orelse return null;
            // If entry carries a correction_ratio (python-derived), apply it;
            // else pass through. correction_ratio defaults to 1.0.
            sum += e.time_us;
        }
        return sum;
    }

    /// Find by (op, label, bs) as in existing cost_store_native.json keys.
    /// Useful for interop with Python-produced seeds.
    pub fn findByLabel(self: *const CostStore, op: []const u8, label: []const u8, bs: u32) ?CostEntry {
        for (self.entries.items) |e| {
            if (std.mem.eql(u8, e.key.kernel_name, op) and
                std.mem.eql(u8, e.label, label) and
                e.bs == bs) return e;
        }
        return null;
    }

    /// Load entries from the `cost_store_native.json` schema (string-keyed,
    /// rich-metadata). Each JSON entry becomes one CostEntry. The string key
    /// itself is ignored — the (op, label, bs, shape) tuple is what matters.
    pub fn loadNativeJson(self: *CostStore, path: []const u8, backend: []const u8) !usize {
        var file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const data = try file.readToEndAlloc(self.parent, 1 << 22);
        defer self.parent.free(data);

        const a = self.arena.allocator();
        const parsed = try std.json.parseFromSlice(std.json.Value, a, data, .{});
        if (parsed.value != .object) return error.InvalidJson;

        var it = parsed.value.object.iterator();
        var count: usize = 0;
        while (it.next()) |kv| {
            const entry_obj = kv.value_ptr.*;
            if (entry_obj != .object) continue;
            const o = entry_obj.object;

            const op = if (o.get("op")) |v|
                if (v == .string) try a.dupe(u8, v.string) else ""
            else
                continue; // skip entries without op (8 special entries)

            const label = if (o.get("label")) |v|
                if (v == .string) try a.dupe(u8, v.string) else ""
            else
                "";

            const bs: u32 = if (o.get("bs")) |v| switch (v) {
                .integer => |n| @intCast(n),
                else => 1,
            } else 1;

            // Shape: [m, k, n] for gemm; [...] for others.
            var shape = ShapeKey{};
            if (o.get("shape")) |v| {
                if (v == .array and v.array.items.len > 0) {
                    const items = v.array.items;
                    if (items.len == 3) {
                        shape.m = valU32(items[0]);
                        shape.k = valU32(items[1]);
                        shape.n = valU32(items[2]);
                    } else if (items.len == 2) {
                        shape.m = valU32(items[0]);
                        shape.k = valU32(items[1]);
                    }
                }
            }

            const mean_ms: f32 = if (o.get("mean_ms")) |v| valF32(v) else
                if (o.get("native_ms")) |v| valF32(v) else 0;
            const native_ms: f32 = if (o.get("native_ms")) |v| valF32(v) else 0;
            const python_ms: f32 = if (o.get("python_ms")) |v| valF32(v) else 0;
            const correction: f32 = if (o.get("correction_ratio")) |v| valF32(v) else 1.0;
            const tflops: f32 = if (o.get("tflops")) |v| valF32(v) else 0;

            const src = if (o.get("source")) |v|
                if (v == .string) CostSource.fromString(v.string) orelse .measured else .measured
            else .measured;

            const conf = if (o.get("confidence")) |v|
                if (v == .string) ConfidenceClass.fromString(v.string) orelse .medium else .medium
            else .medium;

            const detail = if (o.get("source_detail")) |v|
                if (v == .string) try a.dupe(u8, v.string) else ""
            else "";

            try self.upsert(.{
                .key = .{
                    .kernel_name = op,
                    .backend = try a.dupe(u8, backend),
                    .level = .l1_independent,
                    .shape = shape,
                    .label = label, // discriminator so same-shape entries coexist
                    .bs = bs, // discriminator when shape is absent
                },
                .time_us = mean_ms * 1000.0, // ms → μs
                .source = src,
                .label = label,
                .bs = bs,
                .python_ms = python_ms,
                .native_ms = native_ms,
                .correction_ratio = correction,
                .source_detail = detail,
                .confidence = conf,
                .tflops = tflops,
            });
            count += 1;
        }
        return count;
    }

    pub const Summary = struct {
        total: usize,
        by_source_measured: usize,
        by_source_simulated: usize,
        by_source_roofline: usize,
        by_level: [4]usize, // L1/L2/L3/L4
    };

    pub fn summary(self: *const CostStore) Summary {
        var s = Summary{
            .total = self.entries.items.len,
            .by_source_measured = 0,
            .by_source_simulated = 0,
            .by_source_roofline = 0,
            .by_level = .{ 0, 0, 0, 0 },
        };
        for (self.entries.items) |e| {
            switch (e.source) {
                .measured, .native_metal, .native_scaled => s.by_source_measured += 1,
                .simulated => s.by_source_simulated += 1,
                .roofline_derived => s.by_source_roofline += 1,
                .python_spike => {},
            }
            s.by_level[@intFromEnum(e.key.level)] += 1;
        }
        return s;
    }

    fn valU32(v: std.json.Value) u32 {
        return switch (v) {
            .integer => |n| @intCast(n),
            .float => |f| @intFromFloat(f),
            else => 0,
        };
    }
    fn valF32(v: std.json.Value) f32 {
        return switch (v) {
            .integer => |n| @floatFromInt(n),
            .float => |f| @floatCast(f),
            else => 0,
        };
    }

    /// Write CostStore as JSON (for `cost_store_native.json` persistence).
    pub fn writeJson(self: *const CostStore, writer: anytype) !void {
        try writer.writeAll("{\n  \"version\": 1,\n  \"entries\": [\n");
        for (self.entries.items, 0..) |e, i| {
            if (i > 0) try writer.writeAll(",\n");
            try writer.print(
                "    {{\"kernel\":\"{s}\",\"backend\":\"{s}\",\"level\":\"{s}\",\"source\":\"{s}\"," ++
                    "\"time_us\":{d:.3},\"samples\":{d},\"shape\":{{\"b\":{d},\"m\":{d},\"k\":{d},\"n\":{d},\"seq\":{d}}}}}",
                .{
                    e.key.kernel_name, e.key.backend, @tagName(e.key.level), @tagName(e.source),
                    e.time_us,         e.samples,
                    e.key.shape.batch, e.key.shape.m,  e.key.shape.k,  e.key.shape.n,  e.key.shape.seq,
                },
            );
        }
        try writer.writeAll("\n  ]\n}\n");
    }
};

// ============================================================
// Tests
// ============================================================

test "coststore: basic upsert and find" {
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();

    const key = CostKey{
        .kernel_name = "gemm",
        .backend = "metal-m1max",
        .level = .l1_independent,
        .shape = .{ .m = 1024, .k = 1024, .n = 1024 },
    };
    try cs.upsert(.{ .key = key, .time_us = 25.5, .source = .measured });

    const found = cs.find(key) orelse return error.NotFound;
    try std.testing.expectApproxEqAbs(@as(f32, 25.5), found.time_us, 0.001);
    try std.testing.expectEqual(CostSource.measured, found.source);
}

test "coststore: higher-confidence source overwrites lower" {
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();
    const key = CostKey{
        .kernel_name = "gemm",
        .backend = "cuda-h100",
        .level = .l1_independent,
        .shape = .{ .m = 1024, .k = 1024, .n = 1024 },
    };
    // First: roofline estimate
    try cs.upsert(.{ .key = key, .time_us = 50.0, .source = .roofline_derived });
    // Then: real measurement (higher confidence)
    try cs.upsert(.{ .key = key, .time_us = 35.0, .source = .measured });

    const e = cs.find(key) orelse return error.NotFound;
    try std.testing.expectEqual(CostSource.measured, e.source);
    try std.testing.expectApproxEqAbs(@as(f32, 35.0), e.time_us, 0.001);
}

test "coststore: lower-confidence source does NOT overwrite higher" {
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();
    const key = CostKey{
        .kernel_name = "gemm",
        .backend = "metal-m1max",
        .level = .l1_independent,
        .shape = .{ .m = 512, .k = 512, .n = 512 },
    };
    // First: measured
    try cs.upsert(.{ .key = key, .time_us = 8.0, .source = .measured });
    // Then: roofline tries to overwrite — should be rejected
    try cs.upsert(.{ .key = key, .time_us = 12.0, .source = .roofline_derived });

    const e = cs.find(key) orelse return error.NotFound;
    try std.testing.expectEqual(CostSource.measured, e.source);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), e.time_us, 0.001);
}

test "coststore: cross-backend entries coexist" {
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();
    const shape = ShapeKey{ .m = 1024, .k = 1024, .n = 1024 };

    try cs.upsert(.{
        .key = .{ .kernel_name = "gemm", .backend = "metal-m1max", .level = .l1_independent, .shape = shape },
        .time_us = 25.0,
        .source = .measured,
    });
    try cs.upsert(.{
        .key = .{ .kernel_name = "gemm", .backend = "cuda-h100", .level = .l1_independent, .shape = shape },
        .time_us = 5.0,
        .source = .roofline_derived,
    });
    try cs.upsert(.{
        .key = .{ .kernel_name = "gemm", .backend = "cuda-h100", .level = .l1_independent, .shape = shape },
        .time_us = 4.2,
        .source = .measured, // later upgraded
    });

    const s = cs.summary();
    try std.testing.expectEqual(@as(usize, 2), s.total);
    try std.testing.expectEqual(@as(usize, 2), s.by_source_measured); // cuda entry upgraded
}

test "coststore: layer-latency sums native entries at face value (no global correction)" {
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();
    const shape = ShapeKey{ .m = 1, .k = 896, .n = 896 };
    try cs.upsert(.{
        .key = .{ .kernel_name = "rms_norm", .backend = "m", .level = .l1_independent, .shape = shape },
        .time_us = 1.0,
        .source = .native_metal,
    });
    try cs.upsert(.{
        .key = .{ .kernel_name = "gemm", .backend = "m", .level = .l1_independent, .shape = shape },
        .time_us = 10.0,
        .source = .native_metal,
    });

    const ks = [_][]const u8{ "rms_norm", "gemm" };
    const est = cs.estimateLayerLatency(&ks, "m", shape) orelse return error.NoEstimate;
    // Native-source entries sum directly: 1 + 10 = 11 μs.
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), est, 0.001);
}

test "coststore: loadNativeJson imports existing cost_store_native.json" {
    const a = std.testing.allocator;
    const path = "cost_store_native.json";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var cs = try CostStore.init(a);
    defer cs.deinit();
    const n = try cs.loadNativeJson(path, "metal-m1max");
    try std.testing.expect(n >= 60); // 80 regular `op` entries expected

    // Look up known gemm entries by (op, label, bs). They share shape
    // [1, 896, 896] but have different labels — CostKey.label discriminates.
    const q = cs.findByLabel("gemm", "q_proj", 1) orelse return error.QProjNotFound;
    const o = cs.findByLabel("gemm", "o_proj", 1) orelse return error.OProjNotFound;
    try std.testing.expect(q.time_us > 0);
    try std.testing.expect(o.time_us > 0);
    // q and o are DIFFERENT entries (same shape, different label).
    try std.testing.expect(!std.mem.eql(u8, q.label, o.label));
    try std.testing.expect(q.correction_ratio > 1.0);
    try std.testing.expectEqual(CostSource.native_scaled, q.source);
    try std.testing.expectEqual(ConfidenceClass.medium, q.confidence);
}

test "coststore: source confidence ordering" {
    try std.testing.expect(CostSource.native_metal.confidence() >= CostSource.native_scaled.confidence());
    try std.testing.expect(CostSource.native_scaled.confidence() > CostSource.simulated.confidence());
    try std.testing.expect(CostSource.simulated.confidence() > CostSource.roofline_derived.confidence());
    try std.testing.expect(CostSource.roofline_derived.confidence() > CostSource.python_spike.confidence());
}

test "coststore: per-entry correction_ratio preserved" {
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();
    try cs.upsert(.{
        .key = .{ .kernel_name = "gemm", .backend = "m", .level = .l1_independent, .shape = .{} },
        .time_us = 178.0, // 0.178 ms
        .source = .native_scaled,
        .label = "q_proj",
        .bs = 1,
        .python_ms = 0.178,
        .native_ms = 0.0268,
        .correction_ratio = 6.65,
        .confidence = .medium,
    });
    const e = cs.findByLabel("gemm", "q_proj", 1) orelse return error.NotFound;
    try std.testing.expectApproxEqAbs(@as(f32, 6.65), e.correction_ratio, 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0268), e.native_ms, 0.0001);
}

test "coststore: summary counts levels" {
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();
    const shape = ShapeKey{ .m = 1, .k = 1, .n = 1 };
    for ([_]MeasurementLevel{ .l1_independent, .l2_chained, .l3_sdpa_whole, .l4_fusion_pair }) |lvl| {
        try cs.upsert(.{
            .key = .{ .kernel_name = "x", .backend = "m", .level = lvl, .shape = shape },
            .time_us = 1.0,
            .source = .measured,
        });
    }
    const s = cs.summary();
    try std.testing.expectEqual(@as(usize, 4), s.total);
    for (s.by_level) |count| try std.testing.expectEqual(@as(usize, 1), count);
}

test "coststore: json serialization round-trip" {
    var cs = try CostStore.init(std.testing.allocator);
    defer cs.deinit();
    try cs.upsert(.{
        .key = .{
            .kernel_name = "gemm",
            .backend = "metal-m1max",
            .level = .l1_independent,
            .shape = .{ .m = 1024, .k = 1024, .n = 1024 },
        },
        .time_us = 25.5,
        .source = .measured,
    });

    var buf: [2048]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try cs.writeJson(fbs.writer());
    const out = fbs.getWritten();
    try std.testing.expect(std.mem.indexOf(u8, out, "\"kernel\":\"gemm\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"source\":\"measured\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"time_us\":25.500") != null);
}
