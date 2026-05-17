// paged_kv_snapshot.zig — Stable JSON schema for a PagePool + PageTable snapshot.
//
// Why this file exists as POD structs (not importing `scheduler.paged_kv`):
//   The diagnostic tool (`paged_kv_invariant_diagnostic`) is a governance-style
//   standalone binary. It reads JSON, computes a typed witness, emits JSON,
//   and exits. Pulling in `scheduler.paged_kv` would drag the whole scheduler
//   module graph. Instead we define a decoupled wire schema here; serve can
//   convert its live `PagePool + PageTable` into this schema when it wants
//   to dump state for external inspection.
//
// Schema version is "1.1". The parser remains permissive for 1.0 snapshots so
// old dumps remain readable after contract fields were added.

const std = @import("std");

pub const VERSION: []const u8 = "1.1";
pub const VERSION_V1_0: []const u8 = "1.0";
pub const KIND: []const u8 = "paged_kv_snapshot";

pub const PageHeader = struct {
    page_id: u32,
    ref_count: u32,
    backend_offset: u64,
};

pub const Request = struct {
    slot: u32,
    pages: []u32,
    n_pages: u32,
    last_page_len: u16,
};

pub const Pool = struct {
    num_pages: u32,
    page_size: u16,
    max_inflight_requests: u32,
    headroom_requests: u32,
    max_requests: u32,
    max_pages_per_request: u32,
    headers: []PageHeader,
    free_stack: []u32,
    free_top: i32,
};

pub const Table = struct {
    in_use: []bool,
    requests: []Request,
};

pub const Snapshot = struct {
    version: []const u8 = VERSION,
    kind: []const u8 = KIND,
    pool: Pool,
    table: Table,
};

pub const ParseError = error{
    InvalidJson,
    WrongKind,
    WrongVersion,
    MissingField,
    WrongType,
    OutOfMemory,
};

/// Parse a snapshot JSON string. All slices are allocated from `alloc`.
/// Caller owns the returned Snapshot; free with `freeSnapshot` when done.
pub fn parse(alloc: std.mem.Allocator, text: []const u8) ParseError!Snapshot {
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, text, .{}) catch return error.InvalidJson;
    defer parsed.deinit();
    const root = parsed.value;
    if (root != .object) return error.InvalidJson;
    const obj = root.object;

    const kind = getString(obj, "kind") catch return error.MissingField;
    if (!std.mem.eql(u8, kind, KIND)) return error.WrongKind;
    const version = getString(obj, "version") catch return error.MissingField;
    if (!std.mem.eql(u8, version, VERSION) and !std.mem.eql(u8, version, VERSION_V1_0)) {
        return error.WrongVersion;
    }

    const pool_v = obj.get("pool") orelse return error.MissingField;
    const table_v = obj.get("table") orelse return error.MissingField;
    if (pool_v != .object or table_v != .object) return error.WrongType;

    const pool = try parsePool(alloc, pool_v.object);
    const table = try parseTable(alloc, table_v.object);

    return .{
        .version = try alloc.dupe(u8, version),
        .kind = try alloc.dupe(u8, kind),
        .pool = pool,
        .table = table,
    };
}

fn parsePool(alloc: std.mem.Allocator, obj: std.json.ObjectMap) ParseError!Pool {
    const num_pages: u32 = @intCast(try getInt(obj, "num_pages"));
    const page_size_raw = try getInt(obj, "page_size");
    const max_inflight_requests: u32 = @intCast(getIntOrDefault(obj, "max_inflight_requests", 0));
    const headroom_requests: u32 = @intCast(getIntOrDefault(obj, "headroom_requests", 0));
    const max_requests: u32 = @intCast(try getInt(obj, "max_requests"));
    const max_pages_per_request: u32 = @intCast(try getInt(obj, "max_pages_per_request"));
    const free_top: i32 = @intCast(try getInt(obj, "free_top"));

    const headers_v = obj.get("headers") orelse return error.MissingField;
    const free_v = obj.get("free_stack") orelse return error.MissingField;
    if (headers_v != .array or free_v != .array) return error.WrongType;

    var headers = try alloc.alloc(PageHeader, headers_v.array.items.len);
    errdefer alloc.free(headers);
    for (headers_v.array.items, 0..) |h_v, i| {
        if (h_v != .object) return error.WrongType;
        const h = h_v.object;
        headers[i] = .{
            .page_id = @intCast(try getInt(h, "page_id")),
            .ref_count = @intCast(try getInt(h, "ref_count")),
            .backend_offset = @intCast(try getInt(h, "backend_offset")),
        };
    }

    var free_stack = try alloc.alloc(u32, free_v.array.items.len);
    errdefer alloc.free(free_stack);
    for (free_v.array.items, 0..) |v, i| {
        if (v != .integer) return error.WrongType;
        free_stack[i] = @intCast(v.integer);
    }

    return .{
        .num_pages = num_pages,
        .page_size = @intCast(page_size_raw),
        .max_inflight_requests = max_inflight_requests,
        .headroom_requests = headroom_requests,
        .max_requests = max_requests,
        .max_pages_per_request = max_pages_per_request,
        .headers = headers,
        .free_stack = free_stack,
        .free_top = free_top,
    };
}

fn parseTable(alloc: std.mem.Allocator, obj: std.json.ObjectMap) ParseError!Table {
    const in_use_v = obj.get("in_use") orelse return error.MissingField;
    const requests_v = obj.get("requests") orelse return error.MissingField;
    if (in_use_v != .array or requests_v != .array) return error.WrongType;

    var in_use = try alloc.alloc(bool, in_use_v.array.items.len);
    errdefer alloc.free(in_use);
    for (in_use_v.array.items, 0..) |v, i| {
        if (v != .bool) return error.WrongType;
        in_use[i] = v.bool;
    }

    var requests = try alloc.alloc(Request, requests_v.array.items.len);
    errdefer alloc.free(requests);
    for (requests_v.array.items, 0..) |r_v, i| {
        if (r_v != .object) return error.WrongType;
        const r = r_v.object;
        const pages_v = r.get("pages") orelse return error.MissingField;
        if (pages_v != .array) return error.WrongType;
        var pages = try alloc.alloc(u32, pages_v.array.items.len);
        errdefer alloc.free(pages);
        for (pages_v.array.items, 0..) |p_v, j| {
            if (p_v != .integer) return error.WrongType;
            pages[j] = @intCast(p_v.integer);
        }
        requests[i] = .{
            .slot = @intCast(try getInt(r, "slot")),
            .pages = pages,
            .n_pages = @intCast(try getInt(r, "n_pages")),
            .last_page_len = @intCast(try getInt(r, "last_page_len")),
        };
    }

    return .{ .in_use = in_use, .requests = requests };
}

fn getInt(obj: std.json.ObjectMap, key: []const u8) ParseError!i64 {
    const v = obj.get(key) orelse return error.MissingField;
    if (v != .integer) return error.WrongType;
    return v.integer;
}

fn getString(obj: std.json.ObjectMap, key: []const u8) ParseError![]const u8 {
    const v = obj.get(key) orelse return error.MissingField;
    if (v != .string) return error.WrongType;
    return v.string;
}

fn getIntOrDefault(obj: std.json.ObjectMap, key: []const u8, default: i64) i64 {
    const v = obj.get(key) orelse return default;
    if (v != .integer) return default;
    return v.integer;
}

/// Write a snapshot to a writer as pretty-printed JSON. Deterministic field
/// order so two runs on the same state produce byte-identical output.
pub fn write(writer: anytype, snap: *const Snapshot) !void {
    try writer.writeAll("{\n");
    try writer.print("  \"version\": \"{s}\",\n", .{snap.version});
    try writer.print("  \"kind\": \"{s}\",\n", .{snap.kind});
    try writer.writeAll("  \"pool\": {\n");
    try writer.print("    \"num_pages\": {d},\n", .{snap.pool.num_pages});
    try writer.print("    \"page_size\": {d},\n", .{snap.pool.page_size});
    try writer.print("    \"max_inflight_requests\": {d},\n", .{snap.pool.max_inflight_requests});
    try writer.print("    \"headroom_requests\": {d},\n", .{snap.pool.headroom_requests});
    try writer.print("    \"max_requests\": {d},\n", .{snap.pool.max_requests});
    try writer.print("    \"max_pages_per_request\": {d},\n", .{snap.pool.max_pages_per_request});
    try writer.print("    \"free_top\": {d},\n", .{snap.pool.free_top});
    try writer.writeAll("    \"headers\": [\n");
    for (snap.pool.headers, 0..) |h, i| {
        try writer.print(
            "      {{\"page_id\": {d}, \"ref_count\": {d}, \"backend_offset\": {d}}}{s}\n",
            .{ h.page_id, h.ref_count, h.backend_offset, if (i + 1 < snap.pool.headers.len) "," else "" },
        );
    }
    try writer.writeAll("    ],\n");
    try writer.writeAll("    \"free_stack\": [");
    for (snap.pool.free_stack, 0..) |p, i| {
        try writer.print("{d}{s}", .{ p, if (i + 1 < snap.pool.free_stack.len) ", " else "" });
    }
    try writer.writeAll("]\n");
    try writer.writeAll("  },\n");
    try writer.writeAll("  \"table\": {\n");
    try writer.writeAll("    \"in_use\": [");
    for (snap.table.in_use, 0..) |b, i| {
        try writer.print("{s}{s}", .{ if (b) "true" else "false", if (i + 1 < snap.table.in_use.len) ", " else "" });
    }
    try writer.writeAll("],\n");
    try writer.writeAll("    \"requests\": [\n");
    for (snap.table.requests, 0..) |r, i| {
        try writer.print(
            "      {{\"slot\": {d}, \"n_pages\": {d}, \"last_page_len\": {d}, \"pages\": [",
            .{ r.slot, r.n_pages, r.last_page_len },
        );
        for (r.pages, 0..) |p, j| {
            try writer.print("{d}{s}", .{ p, if (j + 1 < r.pages.len) ", " else "" });
        }
        try writer.print("]}}{s}\n", .{if (i + 1 < snap.table.requests.len) "," else ""});
    }
    try writer.writeAll("    ]\n");
    try writer.writeAll("  }\n");
    try writer.writeAll("}\n");
}

/// Free all allocations made by `parse`. Safe to call on a zero-initialized
/// Snapshot (all slices empty).
pub fn freeSnapshot(alloc: std.mem.Allocator, snap: *Snapshot) void {
    alloc.free(snap.version);
    alloc.free(snap.kind);
    alloc.free(snap.pool.headers);
    alloc.free(snap.pool.free_stack);
    alloc.free(snap.table.in_use);
    for (snap.table.requests) |r| alloc.free(r.pages);
    alloc.free(snap.table.requests);
}

// ================== tests ==================

const testing = std.testing;

test "round-trip a tiny snapshot" {
    var headers = [_]PageHeader{
        .{ .page_id = 0, .ref_count = 1, .backend_offset = 0 },
        .{ .page_id = 1, .ref_count = 0, .backend_offset = 16 },
        .{ .page_id = 2, .ref_count = 2, .backend_offset = 32 },
    };
    var free_stack = [_]u32{1};
    var r0_pages = [_]u32{ 0, 2 };
    var r1_pages = [_]u32{2};
    var requests = [_]Request{
        .{ .slot = 0, .pages = &r0_pages, .n_pages = 2, .last_page_len = 8 },
        .{ .slot = 1, .pages = &r1_pages, .n_pages = 1, .last_page_len = 4 },
    };
    var in_use = [_]bool{ true, true, false };
    const snap = Snapshot{
        .pool = .{
            .num_pages = 3,
            .page_size = 16,
            .max_inflight_requests = 2,
            .headroom_requests = 1,
            .max_requests = 3,
            .max_pages_per_request = 2,
            .headers = &headers,
            .free_stack = &free_stack,
            .free_top = 0,
        },
        .table = .{ .in_use = &in_use, .requests = &requests },
    };

    var buf = std.ArrayList(u8){};
    defer buf.deinit(testing.allocator);
    try write(buf.writer(testing.allocator), &snap);

    var parsed = try parse(testing.allocator, buf.items);
    defer freeSnapshot(testing.allocator, &parsed);

    try testing.expectEqual(@as(u32, 3), parsed.pool.num_pages);
    try testing.expectEqual(@as(u16, 16), parsed.pool.page_size);
    try testing.expectEqual(@as(u32, 2), parsed.pool.max_inflight_requests);
    try testing.expectEqual(@as(u32, 1), parsed.pool.headroom_requests);
    try testing.expectEqual(@as(usize, 3), parsed.pool.headers.len);
    try testing.expectEqual(@as(u32, 2), parsed.pool.headers[2].ref_count);
    try testing.expectEqual(@as(usize, 1), parsed.pool.free_stack.len);
    try testing.expectEqual(@as(u32, 1), parsed.pool.free_stack[0]);
    try testing.expectEqual(@as(i32, 0), parsed.pool.free_top);
    try testing.expectEqual(@as(usize, 2), parsed.table.requests.len);
    try testing.expectEqual(@as(u32, 0), parsed.table.requests[0].slot);
    try testing.expectEqual(@as(u32, 2), parsed.table.requests[0].pages[1]);
    try testing.expect(parsed.table.in_use[0]);
    try testing.expect(!parsed.table.in_use[2]);
}

test "wrong kind is rejected" {
    const bad =
        \\{"version":"1.1","kind":"something_else","pool":{},"table":{}}
    ;
    try testing.expectError(error.WrongKind, parse(testing.allocator, bad));
}

test "wrong version is rejected" {
    const bad =
        \\{"version":"9.9","kind":"paged_kv_snapshot","pool":{},"table":{}}
    ;
    try testing.expectError(error.WrongVersion, parse(testing.allocator, bad));
}

test "version 1.0 snapshots remain parseable with zeroed contract fields" {
    const old =
        \\{
        \\  "version": "1.0",
        \\  "kind": "paged_kv_snapshot",
        \\  "pool": {
        \\    "num_pages": 1,
        \\    "page_size": 16,
        \\    "max_requests": 1,
        \\    "max_pages_per_request": 1,
        \\    "free_top": 0,
        \\    "headers": [{"page_id": 0, "ref_count": 0, "backend_offset": 0}],
        \\    "free_stack": [0]
        \\  },
        \\  "table": {
        \\    "in_use": [false],
        \\    "requests": []
        \\  }
        \\}
    ;
    var parsed = try parse(testing.allocator, old);
    defer freeSnapshot(testing.allocator, &parsed);

    try testing.expectEqual(@as(u32, 0), parsed.pool.max_inflight_requests);
    try testing.expectEqual(@as(u32, 0), parsed.pool.headroom_requests);
    try testing.expectEqual(@as(u32, 1), parsed.pool.max_requests);
}
