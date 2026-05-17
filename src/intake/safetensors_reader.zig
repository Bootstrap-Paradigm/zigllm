// safetensors_reader.zig — Minimal safetensors header parser.
//
// File format: https://github.com/huggingface/safetensors
//   [u64 header_length, little-endian]
//   [header JSON (UTF-8, exactly header_length bytes)]
//   [raw tensor bytes ...]
//
// Header JSON:
//   {
//     "tensor_name": {
//       "dtype": "F16",        // F16 BF16 F32 F64 I8 U8 I16 U16 I32 U32 I64 U64 BOOL
//       "shape": [dims...],
//       "data_offsets": [start, end]  // relative to end of header
//     },
//     ...
//     "__metadata__": { ... }  // optional
//   }
//
// We parse only the header (weights stay mmap'd). Exposes:
//   iterTensors(file) → each (name, dtype, shape, (abs_start, abs_end))
//   which weight_store.zig maps to Graph Value ids.

const std = @import("std");
const tensor = @import("../ir/tensor.zig");

pub const SafetensorsError = error{
    InvalidHeader,
    TruncatedFile,
    UnsupportedDtype,
    UnsupportedShapeRank,
};

pub const TensorEntry = struct {
    name: []const u8,
    dtype: tensor.DType,
    shape: tensor.Shape,
    data_offset_abs: u64, // absolute byte offset in file
    data_size: u64,
};

pub const Safetensors = struct {
    parent: std.mem.Allocator,
    arena: *std.heap.ArenaAllocator,
    entries: []TensorEntry,
    /// Byte offset where data section begins (= 8 + header_length).
    data_base: u64,

    pub fn deinit(self: *Safetensors) void {
        self.arena.deinit();
        self.parent.destroy(self.arena);
    }

    /// Look up tensor entry by name. O(N) — fine for our metadata
    /// consumption; callers can build a HashMap if needed.
    pub fn find(self: *const Safetensors, name: []const u8) ?TensorEntry {
        for (self.entries) |e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }
};

pub fn readFile(path: []const u8, allocator: std.mem.Allocator) !Safetensors {
    var file = try std.fs.cwd().openFile(path, .{});
    defer file.close();

    // Read 8-byte header length.
    var len_buf: [8]u8 = undefined;
    const n = try file.readAll(&len_buf);
    if (n < 8) return SafetensorsError.TruncatedFile;
    const header_len = std.mem.readInt(u64, &len_buf, .little);

    // Read header JSON.
    const header_bytes = try allocator.alloc(u8, @intCast(header_len));
    defer allocator.free(header_bytes);
    const h = try file.readAll(header_bytes);
    if (h < header_len) return SafetensorsError.TruncatedFile;

    const data_base: u64 = 8 + header_len;
    return parseHeader(header_bytes, data_base, allocator);
}

pub fn parseHeader(header: []const u8, data_base: u64, allocator: std.mem.Allocator) !Safetensors {
    const arena_ptr = try allocator.create(std.heap.ArenaAllocator);
    arena_ptr.* = std.heap.ArenaAllocator.init(allocator);
    errdefer {
        arena_ptr.deinit();
        allocator.destroy(arena_ptr);
    }
    const a = arena_ptr.allocator();

    const parsed = try std.json.parseFromSlice(std.json.Value, a, header, .{});
    const root = parsed.value;
    if (root != .object) return SafetensorsError.InvalidHeader;
    const obj = root.object;

    var entries = std.ArrayList(TensorEntry){};
    var it = obj.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        if (kv.value_ptr.* != .object) continue;
        const v_obj = kv.value_ptr.object;

        const dtype_str = (v_obj.get("dtype") orelse continue).string;
        const dtype = parseDtype(dtype_str) orelse return SafetensorsError.UnsupportedDtype;

        const shape_v = v_obj.get("shape") orelse continue;
        if (shape_v != .array) continue;
        const dims_arr = shape_v.array.items;
        if (dims_arr.len > 6) return SafetensorsError.UnsupportedShapeRank;
        var dims: [6]i64 = .{ 0, 0, 0, 0, 0, 0 };
        for (dims_arr, 0..) |d, i| {
            dims[i] = switch (d) {
                .integer => |n| n,
                .float => |f| @intFromFloat(f),
                else => 0,
            };
        }
        const shape = tensor.Shape{ .dims = dims, .rank = @intCast(dims_arr.len) };

        const offsets_v = v_obj.get("data_offsets") orelse continue;
        if (offsets_v != .array or offsets_v.array.items.len != 2) continue;
        const off_start: u64 = switch (offsets_v.array.items[0]) {
            .integer => |n| @intCast(n),
            else => 0,
        };
        const off_end: u64 = switch (offsets_v.array.items[1]) {
            .integer => |n| @intCast(n),
            else => 0,
        };

        try entries.append(a, .{
            .name = try a.dupe(u8, name),
            .dtype = dtype,
            .shape = shape,
            .data_offset_abs = data_base + off_start,
            .data_size = off_end - off_start,
        });
    }

    return .{
        .parent = allocator,
        .arena = arena_ptr,
        .entries = try entries.toOwnedSlice(a),
        .data_base = data_base,
    };
}

fn parseDtype(s: []const u8) ?tensor.DType {
    const map = .{
        .{ "F16", tensor.DType.f16 },
        .{ "BF16", tensor.DType.bf16 },
        .{ "F32", tensor.DType.f32 },
        .{ "F64", tensor.DType.f64 },
        .{ "I8", tensor.DType.i8 },
        .{ "U8", tensor.DType.u8 },
        .{ "I16", tensor.DType.i16 },
        .{ "U16", tensor.DType.u16 },
        .{ "I32", tensor.DType.i32 },
        .{ "U32", tensor.DType.u32 },
        .{ "I64", tensor.DType.i64 },
        .{ "U64", tensor.DType.u64 },
        .{ "BOOL", tensor.DType.bool_ },
    };
    inline for (map) |entry| {
        if (std.mem.eql(u8, s, entry[0])) return entry[1];
    }
    return null;
}

test "safetensors: read IREE test parameters_a" {
    const path = "../05_zig_iree/iree-src/tools/test/parameters_a.safetensors";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var st = try readFile(path, std.testing.allocator);
    defer st.deinit();
    try std.testing.expect(st.entries.len > 0);
}

test "safetensors: read IREE test multiple.safetensors" {
    const path = "../05_zig_iree/iree-src/runtime/src/iree/io/formats/safetensors/testdata/multiple.safetensors";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var st = try readFile(path, std.testing.allocator);
    defer st.deinit();
    try std.testing.expect(st.entries.len >= 2);

    // Every entry must have a valid name + dtype + shape
    for (st.entries) |e| {
        try std.testing.expect(e.name.len > 0);
        try std.testing.expect(e.data_size > 0);
    }
}

test "safetensors: read MLX example arrays.safetensors" {
    const path = "../../vendor/mlx-c-fresh/examples/arrays.safetensors";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var st = try readFile(path, std.testing.allocator);
    defer st.deinit();
    try std.testing.expect(st.entries.len > 0);
}

test "safetensors: find lookup works" {
    const path = "../05_zig_iree/iree-src/runtime/src/iree/io/formats/safetensors/testdata/multiple.safetensors";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;
    var st = try readFile(path, std.testing.allocator);
    defer st.deinit();
    if (st.entries.len > 0) {
        const first_name = st.entries[0].name;
        const e = st.find(first_name) orelse return error.NotFound;
        try std.testing.expectEqualStrings(first_name, e.name);
    }
}
