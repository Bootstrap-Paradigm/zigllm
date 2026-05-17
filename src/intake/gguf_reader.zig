// gguf_reader.zig — Minimal GGUF v3 metadata parser.
//
// No dependency on llama.cpp. We only read the metadata section (string /
// int / float KV pairs) to extract the general.architecture + <arch>.*
// hyperparameters needed by arch_builder. Tensor data stays on disk;
// weight loading is a separate concern (weight_store.zig, phase L₅).
//
// Format reference: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
//
//   Header:
//     magic:       "GGUF" (4)
//     version:     u32 (=3)
//     tensor_cnt:  u64
//     kv_cnt:      u64
//   KV × kv_cnt:
//     key_len u64; key [len]; value_type u32; value ...
//   Tensor info × tensor_cnt:
//     name_len u64; name; n_dims u32; dims[n_dims] u64; type u32; offset u64
//   (padded to alignment, then raw tensor data)
//
// We read header + KV section + tensor infos. Raw tensor data stays on disk.

const std = @import("std");

pub const GgufError = error{
    BadMagic,
    UnsupportedVersion,
    UnsupportedType,
    Truncated,
    Eof,
};

pub const ValueType = enum(u32) {
    u8_ = 0,
    i8_ = 1,
    u16_ = 2,
    i16_ = 3,
    u32_ = 4,
    i32_ = 5,
    f32_ = 6,
    bool_ = 7,
    string = 8,
    array = 9,
    u64_ = 10,
    i64_ = 11,
    f64_ = 12,
    _,
};

pub const TensorType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    i8 = 16,
    i16 = 17,
    i32 = 18,
    _,

    pub fn isFloat(self: TensorType) bool {
        return switch (self) {
            .f16, .f32 => true,
            else => false,
        };
    }

    pub fn isQuantized(self: TensorType) bool {
        return switch (self) {
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k => true,
            else => false,
        };
    }

    pub fn isInteger(self: TensorType) bool {
        return switch (self) {
            .i8, .i16, .i32 => true,
            else => false,
        };
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    dims: []const u64,
    tensor_type: TensorType,
    offset: u64,
};

pub const Value = union(enum) {
    u8_: u8,
    i8_: i8,
    u16_: u16,
    i16_: i16,
    u32_: u32,
    i32_: i32,
    f32_: f32,
    bool_: bool,
    string: []const u8,
    u64_: u64,
    i64_: i64,
    f64_: f64,
    array: ArrayValue, // length only; contents lazily re-read if ever needed
    unknown: void,

    pub fn asU32(self: Value) ?u32 {
        return switch (self) {
            .u32_ => |v| v,
            .u64_ => |v| @intCast(v),
            .i32_ => |v| @intCast(v),
            .i64_ => |v| @intCast(v),
            else => null,
        };
    }

    pub fn asF32(self: Value) ?f32 {
        return switch (self) {
            .f32_ => |v| v,
            .f64_ => |v| @floatCast(v),
            else => null,
        };
    }

    pub fn asString(self: Value) ?[]const u8 {
        return switch (self) {
            .string => |s| s,
            else => null,
        };
    }
};

pub const ArrayValue = struct {
    elem_type: ValueType,
    length: u64,
};

pub const Metadata = struct {
    parent: std.mem.Allocator,
    arena: *std.heap.ArenaAllocator, // heap-boxed so its address is stable across moves
    version: u32,
    tensor_count: u64,
    entries: std.ArrayList(Entry),
    tensors: std.ArrayList(TensorInfo),

    pub const Entry = struct {
        key: []const u8,
        value: Value,
    };

    pub fn deinit(self: *Metadata) void {
        // Arena frees entries-backing + all strings + array contents in one shot.
        self.arena.deinit();
        self.parent.destroy(self.arena);
    }

    pub fn get(self: *const Metadata, key: []const u8) ?Value {
        for (self.entries.items) |e| {
            if (std.mem.eql(u8, e.key, key)) return e.value;
        }
        return null;
    }

    /// Return the inferred architecture string from `general.architecture`.
    pub fn architecture(self: *const Metadata) ?[]const u8 {
        if (self.get("general.architecture")) |v| return v.asString();
        return null;
    }

    /// Resolve `<arch>.<suffix>` where <arch> comes from general.architecture.
    pub fn archU32(self: *const Metadata, suffix: []const u8, buf: []u8) ?u32 {
        const arch = self.architecture() orelse return null;
        const key = std.fmt.bufPrint(buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        if (self.get(key)) |v| return v.asU32();
        return null;
    }

    pub fn archF32(self: *const Metadata, suffix: []const u8, buf: []u8) ?f32 {
        const arch = self.architecture() orelse return null;
        const key = std.fmt.bufPrint(buf, "{s}.{s}", .{ arch, suffix }) catch return null;
        if (self.get(key)) |v| return v.asF32();
        return null;
    }
};

/// Read GGUF metadata from a file path. Only parses header + KV section.
pub fn readFile(path: []const u8, allocator: std.mem.Allocator) !Metadata {
    var file = try std.fs.cwd().openFile(path, .{});
    defer file.close();
    return readStream(file.deprecatedReader(), allocator);
}

/// Read metadata from any stream. Accepts anything with `.readAll` /
/// `.readByte` etc. — works with std.fs.File's reader too.
pub fn readStream(reader: anytype, allocator: std.mem.Allocator) !Metadata {
    const arena_ptr = try allocator.create(std.heap.ArenaAllocator);
    arena_ptr.* = std.heap.ArenaAllocator.init(allocator);
    errdefer {
        arena_ptr.deinit();
        allocator.destroy(arena_ptr);
    }
    const a = arena_ptr.allocator();

    var magic: [4]u8 = undefined;
    try readAllExact(reader, &magic);
    if (!std.mem.eql(u8, &magic, "GGUF")) return GgufError.BadMagic;

    const version = try readU32(reader);
    if (version != 3 and version != 2) return GgufError.UnsupportedVersion;

    const tensor_count = try readU64(reader);
    const kv_count = try readU64(reader);

    var meta: Metadata = .{
        .parent = allocator,
        .arena = arena_ptr,
        .version = version,
        .tensor_count = tensor_count,
        .entries = .{},
        .tensors = .{},
    };

    var i: u64 = 0;
    while (i < kv_count) : (i += 1) {
        const key = try readString(reader, a);
        const vtype_raw = try readU32(reader);
        const vtype: ValueType = @enumFromInt(vtype_raw);
        const value = try readValue(reader, vtype, a);
        try meta.entries.append(a, .{ .key = key, .value = value });
    }

    i = 0;
    while (i < tensor_count) : (i += 1) {
        const name = try readString(reader, a);
        const n_dims = try readU32(reader);
        const dims = try a.alloc(u64, n_dims);
        for (dims) |*dim| dim.* = try readU64(reader);
        const tensor_type: TensorType = @enumFromInt(try readU32(reader));
        const offset = try readU64(reader);
        try meta.tensors.append(a, .{
            .name = name,
            .dims = dims,
            .tensor_type = tensor_type,
            .offset = offset,
        });
    }
    return meta;
}

fn readAllExact(reader: anytype, buf: []u8) !void {
    var n: usize = 0;
    while (n < buf.len) {
        const got = try reader.read(buf[n..]);
        if (got == 0) return GgufError.Truncated;
        n += got;
    }
}

fn readU32(reader: anytype) !u32 {
    var buf: [4]u8 = undefined;
    try readAllExact(reader, &buf);
    return std.mem.readInt(u32, &buf, .little);
}

fn readU64(reader: anytype) !u64 {
    var buf: [8]u8 = undefined;
    try readAllExact(reader, &buf);
    return std.mem.readInt(u64, &buf, .little);
}

fn readI32(reader: anytype) !i32 {
    var buf: [4]u8 = undefined;
    try readAllExact(reader, &buf);
    return std.mem.readInt(i32, &buf, .little);
}

fn readI64(reader: anytype) !i64 {
    var buf: [8]u8 = undefined;
    try readAllExact(reader, &buf);
    return std.mem.readInt(i64, &buf, .little);
}

fn readF32(reader: anytype) !f32 {
    var buf: [4]u8 = undefined;
    try readAllExact(reader, &buf);
    return @bitCast(std.mem.readInt(u32, &buf, .little));
}

fn readF64(reader: anytype) !f64 {
    var buf: [8]u8 = undefined;
    try readAllExact(reader, &buf);
    return @bitCast(std.mem.readInt(u64, &buf, .little));
}

fn readU16(reader: anytype) !u16 {
    var buf: [2]u8 = undefined;
    try readAllExact(reader, &buf);
    return std.mem.readInt(u16, &buf, .little);
}

fn readString(reader: anytype, alloc: std.mem.Allocator) ![]const u8 {
    const len = try readU64(reader);
    const buf = try alloc.alloc(u8, @intCast(len));
    try readAllExact(reader, buf);
    return buf;
}

const ReadError = GgufError || std.mem.Allocator.Error || anyerror;

fn readValue(reader: anytype, vt: ValueType, alloc: std.mem.Allocator) ReadError!Value {
    return switch (vt) {
        .u8_ => blk: {
            var b: [1]u8 = undefined;
            try readAllExact(reader, &b);
            break :blk .{ .u8_ = b[0] };
        },
        .i8_ => blk: {
            var b: [1]u8 = undefined;
            try readAllExact(reader, &b);
            break :blk .{ .i8_ = @bitCast(b[0]) };
        },
        .u16_ => .{ .u16_ = try readU16(reader) },
        .i16_ => .{ .i16_ = @bitCast(try readU16(reader)) },
        .u32_ => .{ .u32_ = try readU32(reader) },
        .i32_ => .{ .i32_ = try readI32(reader) },
        .f32_ => .{ .f32_ = try readF32(reader) },
        .bool_ => blk: {
            var b: [1]u8 = undefined;
            try readAllExact(reader, &b);
            break :blk .{ .bool_ = b[0] != 0 };
        },
        .string => .{ .string = try readString(reader, alloc) },
        .u64_ => .{ .u64_ = try readU64(reader) },
        .i64_ => .{ .i64_ = try readI64(reader) },
        .f64_ => .{ .f64_ = try readF64(reader) },
        .array => try readArray(reader, alloc),
        else => GgufError.UnsupportedType,
    };
}

fn readArray(reader: anytype, alloc: std.mem.Allocator) ReadError!Value {
    const elem_type: ValueType = @enumFromInt(try readU32(reader));
    const length = try readU64(reader);
    // Skip contents (we don't need token lists etc. for logical_program_id).
    var i: u64 = 0;
    while (i < length) : (i += 1) {
        _ = try readValue(reader, elem_type, alloc);
    }
    return .{ .array = .{ .elem_type = elem_type, .length = length } };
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

fn writeMinimalGguf(
    dir: std.fs.Dir,
    path: []const u8,
    arch: []const u8,
    tensors: []const TensorInfo,
) !void {
    var file = try dir.createFile(path, .{});
    defer file.close();

    try file.writeAll("GGUF");
    try writeU32(file, 3);
    try writeU64(file, tensors.len);
    try writeU64(file, 1);

    try writeString(file, "general.architecture");
    try writeU32(file, @intFromEnum(ValueType.string));
    try writeString(file, arch);

    for (tensors) |tensor| {
        try writeString(file, tensor.name);
        try writeU32(file, @intCast(tensor.dims.len));
        for (tensor.dims) |dim| try writeU64(file, dim);
        try writeU32(file, @intFromEnum(tensor.tensor_type));
        try writeU64(file, tensor.offset);
    }
}

test "synthetic gguf parses tensor infos" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tensors = [_]TensorInfo{
        .{
            .name = "tok_embeddings.weight",
            .dims = &.{ 32, 64 },
            .tensor_type = .q4_k,
            .offset = 128,
        },
        .{
            .name = "output_norm.weight",
            .dims = &.{64},
            .tensor_type = .f16,
            .offset = 256,
        },
    };
    try writeMinimalGguf(tmp.dir, "synthetic.gguf", "llama", tensors[0..]);

    const path = try tmp.dir.realpathAlloc(std.testing.allocator, "synthetic.gguf");
    defer std.testing.allocator.free(path);

    var meta = try readFile(path, std.testing.allocator);
    defer meta.deinit();

    try std.testing.expectEqual(@as(u64, 2), meta.tensor_count);
    try std.testing.expectEqual(@as(usize, 2), meta.tensors.items.len);
    try std.testing.expectEqualStrings("tok_embeddings.weight", meta.tensors.items[0].name);
    try std.testing.expectEqual(TensorType.q4_k, meta.tensors.items[0].tensor_type);
    try std.testing.expectEqual(@as(u64, 32), meta.tensors.items[0].dims[0]);
    try std.testing.expectEqualStrings("output_norm.weight", meta.tensors.items[1].name);
    try std.testing.expectEqual(TensorType.f16, meta.tensors.items[1].tensor_type);
}

test "read SmolLM-135M GGUF metadata" {
    const path = "../../models/gguf/SmolLM-135M-Instruct.Q4_K_M.gguf";
    // Skip test if file not present (CI without model assets).
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var meta = try readFile(path, std.testing.allocator);
    defer meta.deinit();
    try std.testing.expectEqual(@as(u32, 3), meta.version);
    const arch = meta.architecture() orelse return error.MissingArch;
    try std.testing.expectEqualStrings("llama", arch);

    var buf: [128]u8 = undefined;
    const blocks = meta.archU32("block_count", &buf) orelse return error.MissingBlockCount;
    const hidden = meta.archU32("embedding_length", &buf) orelse return error.MissingHidden;
    const heads = meta.archU32("attention.head_count", &buf) orelse return error.MissingHeads;
    const kv_heads = meta.archU32("attention.head_count_kv", &buf) orelse return error.MissingKvHeads;
    const ff = meta.archU32("feed_forward_length", &buf) orelse return error.MissingFf;

    try std.testing.expectEqual(@as(u32, 30), blocks);
    try std.testing.expectEqual(@as(u32, 576), hidden);
    try std.testing.expectEqual(@as(u32, 9), heads);
    try std.testing.expectEqual(@as(u32, 3), kv_heads);
    try std.testing.expectEqual(@as(u32, 1536), ff);
}

test "read Qwen2.5-0.5B GGUF metadata" {
    const path = "../../models/gguf/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var meta = try readFile(path, std.testing.allocator);
    defer meta.deinit();
    const arch = meta.architecture() orelse return error.MissingArch;
    try std.testing.expectEqualStrings("qwen2", arch);

    var buf: [128]u8 = undefined;
    try std.testing.expectEqual(@as(u32, 24), meta.archU32("block_count", &buf).?);
    try std.testing.expectEqual(@as(u32, 896), meta.archU32("embedding_length", &buf).?);
    try std.testing.expectEqual(@as(u32, 14), meta.archU32("attention.head_count", &buf).?);
    try std.testing.expectEqual(@as(u32, 2), meta.archU32("attention.head_count_kv", &buf).?);
    try std.testing.expectEqual(@as(u32, 4864), meta.archU32("feed_forward_length", &buf).?);
}

test "read Qwen2.5-1.5B GGUF metadata" {
    const path = "../../models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf";
    std.fs.cwd().access(path, .{}) catch return error.SkipZigTest;

    var meta = try readFile(path, std.testing.allocator);
    defer meta.deinit();
    try std.testing.expectEqualStrings("qwen2", meta.architecture().?);
    var buf: [128]u8 = undefined;
    try std.testing.expectEqual(@as(u32, 28), meta.archU32("block_count", &buf).?);
    try std.testing.expectEqual(@as(u32, 1536), meta.archU32("embedding_length", &buf).?);
}
