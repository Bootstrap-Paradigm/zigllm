// program_state_table.zig — Per-logical_program_id runtime state store.
//
// Ported from `experiments/72_manifest_state_lookup_spike/main.zig`. Runtime
// holds one entry per model (identified by `logical_program_id`): its prefix
// hash cache, its ProbeTable, its ShapeBucket set. Looked up in O(N) per
// request (N = active models, usually small) and dispatches further.

const std = @import("std");
const probe = @import("probe_state.zig");
const bucket = @import("bucket_runtime.zig");

pub const PrefixStatus = enum { none, hit, reloaded };

pub const PrefixEntry = struct {
    logical_program_id: []const u8,
    prefix_hash: u64,
    hot_tokens: u32,
    spilled: bool,
};

pub const ProgramState = struct {
    logical_program_id: []const u8,
    bucket_runtime: bucket.BucketRuntime,
    prefix_entries: std.ArrayList(PrefixEntry),
    probes: probe.ProbeTable,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *ProgramState) void {
        self.prefix_entries.deinit(self.allocator);
        self.probes.deinit();
    }

    pub fn classifyPrefix(self: *const ProgramState, prefix_hash: u64) PrefixStatus {
        if (prefix_hash == 0) return .none;
        for (self.prefix_entries.items) |e| {
            if (e.prefix_hash == prefix_hash) {
                return if (e.spilled) .reloaded else .hit;
            }
        }
        return .none;
    }

    pub fn recordPrefix(self: *ProgramState, prefix_hash: u64, hot_tokens: u32) !void {
        const existing = self.findPrefixMut(prefix_hash);
        if (existing) |e| {
            e.hot_tokens = hot_tokens;
            e.spilled = false;
            return;
        }
        try self.prefix_entries.append(self.allocator, .{
            .logical_program_id = self.logical_program_id,
            .prefix_hash = prefix_hash,
            .hot_tokens = hot_tokens,
            .spilled = false,
        });
    }

    pub fn spillPrefix(self: *ProgramState, prefix_hash: u64) void {
        if (self.findPrefixMut(prefix_hash)) |e| e.spilled = true;
    }

    fn findPrefixMut(self: *ProgramState, prefix_hash: u64) ?*PrefixEntry {
        for (self.prefix_entries.items) |*e| if (e.prefix_hash == prefix_hash) return e;
        return null;
    }
};

pub const ProgramStateTable = struct {
    allocator: std.mem.Allocator,
    entries: std.ArrayList(*ProgramState),

    pub fn init(allocator: std.mem.Allocator) ProgramStateTable {
        return .{
            .allocator = allocator,
            .entries = .{},
        };
    }

    pub fn deinit(self: *ProgramStateTable) void {
        for (self.entries.items) |ps| {
            ps.deinit();
            self.allocator.destroy(ps);
        }
        self.entries.deinit(self.allocator);
    }

    pub fn find(self: *const ProgramStateTable, lpi: []const u8) ?*ProgramState {
        for (self.entries.items) |ps| if (std.mem.eql(u8, ps.logical_program_id, lpi)) return ps;
        return null;
    }

    pub fn getOrCreate(
        self: *ProgramStateTable,
        lpi: []const u8,
        buckets: []const bucket.Shape,
    ) !*ProgramState {
        if (self.find(lpi)) |ps| return ps;
        const ps = try self.allocator.create(ProgramState);
        ps.* = .{
            .logical_program_id = lpi,
            .bucket_runtime = bucket.BucketRuntime.init(buckets),
            .prefix_entries = .{},
            .probes = probe.ProbeTable.init(self.allocator),
            .allocator = self.allocator,
        };
        try self.entries.append(self.allocator, ps);
        return ps;
    }
};

test "program_state_table: getOrCreate returns same pointer on second call" {
    const a = std.testing.allocator;
    var tbl = ProgramStateTable.init(a);
    defer tbl.deinit();

    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps1 = try tbl.getOrCreate("qwen2_h896_v1", &buckets);
    const ps2 = try tbl.getOrCreate("qwen2_h896_v1", &buckets);
    try std.testing.expectEqual(ps1, ps2);
    try std.testing.expectEqual(@as(usize, 1), tbl.entries.items.len);
}

test "program_state_table: prefix classifyPrefix: none → hit → reloaded" {
    const a = std.testing.allocator;
    var tbl = ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};
    const ps = try tbl.getOrCreate("test_v1", &buckets);

    try std.testing.expectEqual(PrefixStatus.none, ps.classifyPrefix(0xabc));
    try ps.recordPrefix(0xabc, 64);
    try std.testing.expectEqual(PrefixStatus.hit, ps.classifyPrefix(0xabc));
    ps.spillPrefix(0xabc);
    try std.testing.expectEqual(PrefixStatus.reloaded, ps.classifyPrefix(0xabc));
}

test "program_state_table: cross-program isolation" {
    const a = std.testing.allocator;
    var tbl = ProgramStateTable.init(a);
    defer tbl.deinit();
    const buckets = [_]bucket.Shape{.{ .batch = 1, .seq = 128 }};

    const ps_qwen = try tbl.getOrCreate("qwen_v1", &buckets);
    const ps_llama = try tbl.getOrCreate("llama_v1", &buckets);

    try ps_qwen.recordPrefix(0xdead, 32);
    try std.testing.expectEqual(PrefixStatus.none, ps_llama.classifyPrefix(0xdead));
    try std.testing.expectEqual(PrefixStatus.hit, ps_qwen.classifyPrefix(0xdead));
}

test "program_state_table: bucket runtime per program" {
    const a = std.testing.allocator;
    var tbl = ProgramStateTable.init(a);
    defer tbl.deinit();
    const bs_small = [_]bucket.Shape{
        .{ .batch = 1, .seq = 128 },
        .{ .batch = 4, .seq = 512 },
    };
    const ps = try tbl.getOrCreate("prog_v1", &bs_small);
    const sel = ps.bucket_runtime.select(.{ .batch = 2, .seq = 300 });
    switch (sel) {
        .choose => |m| {
            try std.testing.expectEqual(@as(usize, 4), m.bucket.batch);
            try std.testing.expectEqual(@as(usize, 512), m.bucket.seq);
        },
        else => return error.ExpectedBucket,
    }
}
