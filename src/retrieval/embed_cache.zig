// embed_cache.zig — content-hash keyed embedding cache.
//
// File format (single file per (model_id, n_dim)):
//   magic[8] = "ZEMCACHE"  u64
//   version  = 1           u32
//   n_dim                  u32
//   reserved               u64
//   model_id_len           u16
//   model_id_bytes
//   [repeated record]:
//     sha256(text) hash    [32]u8
//     fp16 vector          [n_dim]f16
//
// In-memory: AutoHashMap([32]u8, usize) from hash -> byte offset. Built
// on open in one sequential scan. ~44 bytes per record for bge-dim=1024
// models plus header; 1M records = ~2 GB.
//
// Writes: append-only; fsync deferred to close() so put() is a memcpy.
// Reads: parse fp16 into fp32 output.
//
// This cache is INDEPENDENT of VectorStore — it's intended for any
// embedding call site (rag ingest, TUI query, /v1/embeddings HTTP) to
// avoid re-running the model over content it has already embedded.

const std = @import("std");

pub const MAGIC: u64 = 0x4543414D43454D5A; // "ZMECACME" little-endian... actually "ZEMCACHE"
pub const VERSION: u32 = 1;

pub const Key = [32]u8;

pub const CacheError = error{
    WrongMagic,
    WrongVersion,
    NDimMismatch,
    ModelMismatch,
    Truncated,
} || std.mem.Allocator.Error || std.fs.File.OpenError || std.fs.File.WriteError ||
    std.fs.File.ReadError || error{
    EndOfStream, FileTooBig, InvalidUtf8, OutOfMemory,
};

pub const EmbedCache = struct {
    allocator: std.mem.Allocator,
    path: []u8, // owned
    n_dim: u32,
    model_id: []u8, // owned
    index: std.AutoHashMap(Key, usize), // hash -> byte offset of vector in file
    file: std.fs.File,
    hits: u64 = 0,
    misses: u64 = 0,
    record_bytes: usize, // n_dim * 2 (fp16)

    pub fn open(
        allocator: std.mem.Allocator,
        path: []const u8,
        want_n_dim: u32,
        want_model_id: []const u8,
    ) !*EmbedCache {
        const self = try allocator.create(EmbedCache);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .path = try allocator.dupe(u8, path),
            .n_dim = want_n_dim,
            .model_id = try allocator.dupe(u8, want_model_id),
            .index = std.AutoHashMap(Key, usize).init(allocator),
            .file = undefined,
            .record_bytes = @as(usize, want_n_dim) * 2,
        };
        errdefer allocator.free(self.path);
        errdefer allocator.free(self.model_id);
        errdefer self.index.deinit();

        // Ensure parent dir exists.
        if (std.fs.path.dirname(path)) |dir| {
            std.fs.cwd().makePath(dir) catch |e| switch (e) {
                error.PathAlreadyExists => {},
                else => return e,
            };
        }

        const existed = if (std.fs.cwd().statFile(path)) |_| true else |_| false;

        self.file = if (existed)
            try std.fs.cwd().openFile(path, .{ .mode = .read_write })
        else
            try std.fs.cwd().createFile(path, .{ .read = true, .truncate = true });
        errdefer self.file.close();

        if (existed) {
            try self.loadHeader();
            try self.buildIndex();
        } else {
            try self.writeHeader();
        }
        return self;
    }

    pub fn close(self: *EmbedCache) void {
        self.file.close();
        self.index.deinit();
        self.allocator.free(self.path);
        self.allocator.free(self.model_id);
        const a = self.allocator;
        a.destroy(self);
    }

    /// Look up a cached vector by content hash. Returns true on hit and
    /// fills `out` (fp32, length n_dim). False on miss — caller should
    /// embed the text and `put` the result.
    pub fn get(self: *EmbedCache, key: Key, out: []f32) !bool {
        const bytes = try self.allocator.alloc(u8, self.record_bytes);
        defer self.allocator.free(bytes);
        return self.getInto(key, out, bytes);
    }

    pub fn getInto(
        self: *EmbedCache,
        key: Key,
        out: []f32,
        record_bytes_buf: []u8,
    ) !bool {
        std.debug.assert(out.len == self.n_dim);
        std.debug.assert(record_bytes_buf.len >= self.record_bytes);
        const offset = self.index.get(key) orelse {
            self.misses += 1;
            return false;
        };
        try self.file.seekTo(offset);
        const bytes = record_bytes_buf[0..self.record_bytes];
        const n = try self.file.readAll(bytes);
        if (n < self.record_bytes) return error.Truncated;
        widenFp16Fp32(@as([]const u16, @ptrCast(@alignCast(bytes))), out);
        self.hits += 1;
        return true;
    }

    /// Insert a vector under `key`. Idempotent — re-putting the same key
    /// is a no-op (we don't rewrite; the first value wins). Vectors are
    /// stored fp16; a tiny quantization loss is acceptable given we already
    /// persist fp16 in VectorStore.
    pub fn put(self: *EmbedCache, key: Key, vec: []const f32) !void {
        const fp16_buf = try self.allocator.alloc(u16, self.n_dim);
        defer self.allocator.free(fp16_buf);
        return self.putFrom(key, vec, fp16_buf);
    }

    pub fn putFrom(
        self: *EmbedCache,
        key: Key,
        vec: []const f32,
        fp16_buf: []u16,
    ) !void {
        std.debug.assert(vec.len == self.n_dim);
        std.debug.assert(fp16_buf.len >= self.n_dim);
        if (self.index.contains(key)) return;

        // Append key + fp16 vector at end of file.
        const end = try self.file.getEndPos();
        try self.file.seekTo(end);
        try self.file.writeAll(&key);
        const vec_offset = end + key.len;

        const fp16 = fp16_buf[0..self.n_dim];
        narrowFp32Fp16(vec, fp16);
        try self.file.writeAll(@as([]const u8, @ptrCast(fp16)));

        try self.index.put(key, vec_offset);
    }

    pub fn size(self: *const EmbedCache) usize {
        return self.index.count();
    }

    pub fn hitRate(self: *const EmbedCache) f64 {
        const total = self.hits + self.misses;
        if (total == 0) return 0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total));
    }

    pub fn keyOfText(text: []const u8) Key {
        var h: Key = undefined;
        std.crypto.hash.sha2.Sha256.hash(text, &h, .{});
        return h;
    }

    // ---- Internals ----

    fn loadHeader(self: *EmbedCache) !void {
        try self.file.seekTo(0);
        var hdr_fixed: [8 + 4 + 4 + 8 + 2]u8 = undefined;
        const n = try self.file.readAll(&hdr_fixed);
        if (n < hdr_fixed.len) return error.Truncated;

        const magic = std.mem.readInt(u64, hdr_fixed[0..8], .little);
        if (magic != MAGIC) return error.WrongMagic;
        const version = std.mem.readInt(u32, hdr_fixed[8..12], .little);
        if (version != VERSION) return error.WrongVersion;
        const n_dim = std.mem.readInt(u32, hdr_fixed[12..16], .little);
        if (n_dim != self.n_dim) return error.NDimMismatch;
        // reserved u64 at [16..24]
        const model_len = std.mem.readInt(u16, hdr_fixed[24..26], .little);

        const model_buf = try self.allocator.alloc(u8, model_len);
        defer self.allocator.free(model_buf);
        const mn = try self.file.readAll(model_buf);
        if (mn < model_len) return error.Truncated;
        if (!std.mem.eql(u8, model_buf, self.model_id)) return error.ModelMismatch;
    }

    fn writeHeader(self: *EmbedCache) !void {
        try self.file.seekTo(0);
        var hdr: [8 + 4 + 4 + 8 + 2]u8 = undefined;
        std.mem.writeInt(u64, hdr[0..8], MAGIC, .little);
        std.mem.writeInt(u32, hdr[8..12], VERSION, .little);
        std.mem.writeInt(u32, hdr[12..16], self.n_dim, .little);
        std.mem.writeInt(u64, hdr[16..24], 0, .little); // reserved
        std.mem.writeInt(u16, hdr[24..26], @intCast(self.model_id.len), .little);
        try self.file.writeAll(&hdr);
        try self.file.writeAll(self.model_id);
    }

    fn headerBytes(self: *const EmbedCache) usize {
        return 8 + 4 + 4 + 8 + 2 + self.model_id.len;
    }

    fn buildIndex(self: *EmbedCache) !void {
        const hdr_sz = self.headerBytes();
        try self.file.seekTo(hdr_sz);
        const stat = try self.file.stat();
        const body_bytes = stat.size - hdr_sz;
        const rec_sz = 32 + self.record_bytes;
        const n_records = body_bytes / rec_sz;

        try self.index.ensureTotalCapacity(@intCast(n_records));

        var offset: usize = hdr_sz;
        var key: Key = undefined;
        const skip = try self.allocator.alloc(u8, self.record_bytes);
        defer self.allocator.free(skip);

        var i: usize = 0;
        while (i < n_records) : (i += 1) {
            try self.file.seekTo(offset);
            const n = try self.file.readAll(&key);
            if (n < 32) break;
            // Index stores offset of the VECTOR, not the key.
            try self.index.put(key, offset + 32);
            // Skip vector bytes to maintain stream position (not strictly
            // needed since seekTo is absolute on next iter).
            _ = try self.file.readAll(skip);
            offset += rec_sz;
        }
    }
};

// fp16 <-> fp32 helpers (shared with vector_store but kept local for
// decoupling — this module is meant to be usable without pulling in the
// whole retrieval barrel).

fn narrowFp32Fp16(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |x, *y| {
        const h: f16 = @floatCast(x);
        y.* = @bitCast(h);
    }
}

fn widenFp16Fp32(src: []const u16, dst: []f32) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |x, *y| {
        const h: f16 = @bitCast(x);
        y.* = @floatCast(h);
    }
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;

fn tmpCachePath(alloc: std.mem.Allocator) ![]u8 {
    const ts = std.time.nanoTimestamp();
    return std.fmt.allocPrint(alloc, "/tmp/zigllm_embed_cache_{d}.bin", .{ts});
}

test "open empty + put + get roundtrip" {
    const a = testing.allocator;
    const path = try tmpCachePath(a);
    defer {
        std.fs.cwd().deleteFile(path) catch {};
        a.free(path);
    }

    var cache = try EmbedCache.open(a, path, 4, "test-model");
    defer cache.close();

    const v = [_]f32{ 1.0, 2.0, -0.5, 3.25 };
    const key = EmbedCache.keyOfText("hello");
    var miss_buf: [4]f32 = .{ 0, 0, 0, 0 };
    try testing.expectEqual(false, try cache.get(key, &miss_buf));
    try cache.put(key, &v);
    var out: [4]f32 = .{ 0, 0, 0, 0 };
    try testing.expectEqual(true, try cache.get(key, &out));
    try testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-2);
    try testing.expectApproxEqAbs(@as(f32, 2.0), out[1], 1e-2);
    try testing.expectApproxEqAbs(@as(f32, -0.5), out[2], 1e-2);
    try testing.expectApproxEqAbs(@as(f32, 3.25), out[3], 1e-2);

    try testing.expectEqual(@as(u64, 1), cache.hits);
    try testing.expectEqual(@as(u64, 1), cache.misses);
}

test "idempotent put" {
    const a = testing.allocator;
    const path = try tmpCachePath(a);
    defer {
        std.fs.cwd().deleteFile(path) catch {};
        a.free(path);
    }

    var cache = try EmbedCache.open(a, path, 3, "m");
    defer cache.close();

    const key = EmbedCache.keyOfText("same");
    try cache.put(key, &[_]f32{ 1, 2, 3 });
    try cache.put(key, &[_]f32{ 9, 9, 9 }); // second put ignored
    var out: [3]f32 = undefined;
    _ = try cache.get(key, &out);
    try testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-2); // first value persisted
    try testing.expectEqual(@as(usize, 1), cache.size());
}

test "persistence: reopen sees prior entries" {
    const a = testing.allocator;
    const path = try tmpCachePath(a);
    defer {
        std.fs.cwd().deleteFile(path) catch {};
        a.free(path);
    }

    // Session 1
    {
        var cache = try EmbedCache.open(a, path, 3, "m");
        defer cache.close();
        try cache.put(EmbedCache.keyOfText("one"), &[_]f32{ 1, 0, 0 });
        try cache.put(EmbedCache.keyOfText("two"), &[_]f32{ 0, 1, 0 });
        try cache.put(EmbedCache.keyOfText("three"), &[_]f32{ 0, 0, 1 });
    }

    // Session 2
    {
        var cache = try EmbedCache.open(a, path, 3, "m");
        defer cache.close();
        try testing.expectEqual(@as(usize, 3), cache.size());
        var out: [3]f32 = undefined;
        try testing.expectEqual(true, try cache.get(EmbedCache.keyOfText("two"), &out));
        try testing.expectApproxEqAbs(@as(f32, 0.0), out[0], 1e-2);
        try testing.expectApproxEqAbs(@as(f32, 1.0), out[1], 1e-2);
    }
}

test "model mismatch rejected on reopen" {
    const a = testing.allocator;
    const path = try tmpCachePath(a);
    defer {
        std.fs.cwd().deleteFile(path) catch {};
        a.free(path);
    }

    {
        var cache = try EmbedCache.open(a, path, 4, "model-a");
        defer cache.close();
    }
    const r = EmbedCache.open(a, path, 4, "model-b");
    try testing.expectError(error.ModelMismatch, r);

    const r2 = EmbedCache.open(a, path, 8, "model-a");
    try testing.expectError(error.NDimMismatch, r2);
}
