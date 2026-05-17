// tensor.zig — Minimal primitive: TensorType = (DType, Shape, Storage)
//
// This is the atomic object in Category of Pipelines (120_algebraic_architecture.md):
// objects of Gr are TensorTypes; morphisms are vmfb stages.
//
// Shape supports both static and dynamic dims. Dynamic dim = -1 at compile-time,
// concretized at manifest-build when ShapeBuckets pin a batch/seq.
//
// Storage discriminates weight (mmap-immutable) vs activation (arena-lifetime)
// vs kv_cache (long-lived, paged) vs temporary (per-op scratch).

const std = @import("std");

pub const DType = enum(u8) {
    f16,
    bf16,
    f32,
    f64,
    i8,
    i16,
    i32,
    i64,
    u8,
    u16,
    u32,
    u64,
    q4_0, // ggml 4-bit block, 0.56 bytes/param
    q4_k,
    q5_k,
    q8_0,
    q8_k,
    bool_,

    pub fn byteSize(self: DType) f32 {
        return switch (self) {
            .f16, .bf16, .i16, .u16 => 2.0,
            .f32, .i32, .u32 => 4.0,
            .f64, .i64, .u64 => 8.0,
            .i8, .u8, .bool_ => 1.0,
            // Quantized block sizes per ggml convention (approximate bytes/param).
            .q4_0 => 0.5625, // 32 vals in 18 bytes
            .q4_k => 0.5625,
            .q5_k => 0.6875,
            .q8_0 => 1.0625,
            .q8_k => 1.0625,
        };
    }

    pub fn isQuantized(self: DType) bool {
        return switch (self) {
            .q4_0, .q4_k, .q5_k, .q8_0, .q8_k => true,
            else => false,
        };
    }

    pub fn isFloat(self: DType) bool {
        return switch (self) {
            .f16, .bf16, .f32, .f64 => true,
            else => false,
        };
    }

    pub fn name(self: DType) []const u8 {
        return @tagName(self);
    }
};

/// Shape: up to 6 dims. Static dim >= 0; dynamic dim = DYNAMIC.
/// Matches linalg tensor<?x512xf16> convention.
pub const DYNAMIC: i64 = -1;

pub const Shape = struct {
    dims: [6]i64,
    rank: u8,

    pub fn init(dims: []const i64) Shape {
        std.debug.assert(dims.len <= 6);
        var s = Shape{ .dims = .{ 0, 0, 0, 0, 0, 0 }, .rank = @intCast(dims.len) };
        for (dims, 0..) |d, i| s.dims[i] = d;
        return s;
    }

    pub fn slice(self: *const Shape) []const i64 {
        return self.dims[0..self.rank];
    }

    /// Number of elements. Returns error if any dim is dynamic.
    pub fn numel(self: Shape) error{DynamicDim}!u64 {
        var n: u64 = 1;
        for (self.slice()) |d| {
            if (d == DYNAMIC) return error.DynamicDim;
            n *= @intCast(d);
        }
        return n;
    }

    pub fn hasDynamic(self: Shape) bool {
        for (self.slice()) |d| if (d == DYNAMIC) return true;
        return false;
    }

    /// Byte size at this dtype, or error if dynamic.
    pub fn byteSize(self: Shape, dtype: DType) error{DynamicDim}!u64 {
        const n = try self.numel();
        return @intFromFloat(@as(f64, @floatFromInt(n)) * dtype.byteSize());
    }

    /// Equality including dynamic positions.
    pub fn eql(self: Shape, other: Shape) bool {
        if (self.rank != other.rank) return false;
        for (self.slice(), other.slice()) |a, b| if (a != b) return false;
        return true;
    }

    /// Compatible: same rank, and each dim matches or at least one side is DYNAMIC.
    /// Used when a pass binds a dynamic dim to a bucket.
    pub fn compatible(self: Shape, other: Shape) bool {
        if (self.rank != other.rank) return false;
        for (self.slice(), other.slice()) |a, b| {
            if (a == DYNAMIC or b == DYNAMIC) continue;
            if (a != b) return false;
        }
        return true;
    }

    pub fn format(self: Shape, writer: *std.io.Writer) !void {
        try writer.writeByte('[');
        for (self.slice(), 0..) |d, i| {
            if (i > 0) try writer.writeByte('x');
            if (d == DYNAMIC) {
                try writer.writeByte('?');
            } else {
                try writer.print("{d}", .{d});
            }
        }
        try writer.writeByte(']');
    }
};

/// Storage kind discriminates lifetime and aliasing.
/// - weight: mmap-immutable, loaded once, lifetime = process
/// - activation: arena-allocated, lifetime = one dispatch or fused group
/// - kv_cache: long-lived, paged block-pool (free monoid, see 104:273-298)
/// - temporary: per-op scratch, may alias across ops
pub const Storage = enum {
    weight,
    activation,
    kv_cache,
    temporary,
};

/// TensorType: the atomic object of Gr. Everything else (Value, Node, Graph)
/// threads TensorTypes through SSA edges.
pub const TensorType = struct {
    shape: Shape,
    dtype: DType,
    storage: Storage,

    pub fn init(shape: Shape, dtype: DType, storage: Storage) TensorType {
        return .{ .shape = shape, .dtype = dtype, .storage = storage };
    }

    pub fn byteSize(self: TensorType) error{DynamicDim}!u64 {
        return self.shape.byteSize(self.dtype);
    }

    pub fn eql(self: TensorType, other: TensorType) bool {
        return self.dtype == other.dtype and self.storage == other.storage and self.shape.eql(other.shape);
    }

    pub fn format(self: TensorType, writer: *std.io.Writer) !void {
        try writer.print("tensor<{f}x{s}:{s}>", .{ self.shape, self.dtype.name(), @tagName(self.storage) });
    }
};

test "DType byte sizes" {
    try std.testing.expectEqual(@as(f32, 2.0), DType.f16.byteSize());
    try std.testing.expectEqual(@as(f32, 4.0), DType.f32.byteSize());
    try std.testing.expectEqual(@as(f32, 0.5625), DType.q4_0.byteSize());
    try std.testing.expect(DType.q4_0.isQuantized());
    try std.testing.expect(!DType.f16.isQuantized());
    try std.testing.expect(DType.bf16.isFloat());
    try std.testing.expect(!DType.i32.isFloat());
}

test "Shape numel" {
    const s = Shape.init(&[_]i64{ 2, 3, 4 });
    try std.testing.expectEqual(@as(u64, 24), try s.numel());
    try std.testing.expect(!s.hasDynamic());

    const d = Shape.init(&[_]i64{ DYNAMIC, 4 });
    try std.testing.expect(d.hasDynamic());
    try std.testing.expectError(error.DynamicDim, d.numel());
}

test "Shape byteSize" {
    const s = Shape.init(&[_]i64{ 4, 512 });
    try std.testing.expectEqual(@as(u64, 4 * 512 * 2), try s.byteSize(.f16));
    try std.testing.expectEqual(@as(u64, @intFromFloat(@as(f64, 4 * 512) * 0.5625)), try s.byteSize(.q4_0));
}

test "Shape compatible with dynamic" {
    const a = Shape.init(&[_]i64{ 2, 3 });
    const b = Shape.init(&[_]i64{ DYNAMIC, 3 });
    const c = Shape.init(&[_]i64{ 2, 4 });
    try std.testing.expect(a.compatible(b));
    try std.testing.expect(b.compatible(a));
    try std.testing.expect(!a.compatible(c));
    try std.testing.expect(!b.compatible(c));
}

test "TensorType equality" {
    const t1 = TensorType.init(Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const t2 = TensorType.init(Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const t3 = TensorType.init(Shape.init(&[_]i64{ 4, 512 }), .f16, .weight);
    try std.testing.expect(t1.eql(t2));
    try std.testing.expect(!t1.eql(t3));
}
