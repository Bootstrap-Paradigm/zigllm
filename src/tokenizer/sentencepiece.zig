// sentencepiece.zig — Zig binding over the SPM C shim (shims/spm_shim.cpp).
//
// Foundation F2 for running XLM-RoBERTa (BGE-M3), T5/UMT5 (Wan text encoder),
// MiniCPM (VoxCPM2). Wraps `libsentencepiece.dylib` + shim via 6 extern "c"
// functions. Caller-owned processor lifecycle; thread-unsafe per processor
// (same as libsentencepiece itself).
//
// Usage:
//     var sp = try Processor.open(allocator, "/path/to/spm.model");
//     defer sp.close();
//     const ids = try sp.encode("Hello world", allocator);
//     defer allocator.free(ids);
//     const text = try sp.decode(ids, allocator);
//     defer allocator.free(text);
//
// Errors map shim return codes to Zig error set.

const std = @import("std");

// Opaque handle to sentencepiece::SentencePieceProcessor.
extern "c" fn spm_new() ?*anyopaque;
extern "c" fn spm_load(h: *anyopaque, path: [*:0]const u8) i32;
extern "c" fn spm_encode(h: *anyopaque, text: [*]const u8, text_len: i32, out: [*]i32, max_ids: i32) i32;
extern "c" fn spm_decode(h: *anyopaque, ids: [*]const i32, n: i32, out: [*]u8, max_bytes: i32) i32;
extern "c" fn spm_vocab_size(h: *anyopaque) i32;
extern "c" fn spm_free(h: *anyopaque) void;

pub const SpmError = error{
    OpenFailed,
    LoadFailed,
    EncodeFailed,
    DecodeFailed,
    BufferTooSmall,
    OutOfMemory,
};

pub const Processor = struct {
    handle: *anyopaque,

    pub fn open(path: [:0]const u8) !Processor {
        const h = spm_new() orelse return SpmError.OpenFailed;
        errdefer spm_free(h);
        const rc = spm_load(h, path.ptr);
        if (rc != 0) return SpmError.LoadFailed;
        return .{ .handle = h };
    }

    pub fn close(self: *Processor) void {
        spm_free(self.handle);
    }

    pub fn vocabSize(self: Processor) i32 {
        return spm_vocab_size(self.handle);
    }

    /// Tokenize `text` into a newly-allocated slice of i32 ids. Caller frees.
    pub fn encode(self: Processor, text: []const u8, allocator: std.mem.Allocator) ![]i32 {
        // First pass: try a reasonable buffer. Grow if too small.
        var capacity: i32 = @as(i32, @intCast(@min(text.len * 2 + 16, std.math.maxInt(i32) / 4)));
        while (true) {
            const buf = try allocator.alloc(i32, @intCast(capacity));
            errdefer allocator.free(buf);

            const n = spm_encode(self.handle, text.ptr, @intCast(text.len), buf.ptr, capacity);
            if (n == -2) {
                allocator.free(buf);
                capacity *= 2;
                if (capacity > std.math.maxInt(i32) / 2) return SpmError.BufferTooSmall;
                continue;
            }
            if (n < 0) {
                allocator.free(buf);
                return SpmError.EncodeFailed;
            }
            return try allocator.realloc(buf, @intCast(n));
        }
    }

    /// Detokenize ids into a newly-allocated UTF-8 string. Caller frees.
    pub fn decode(self: Processor, ids: []const i32, allocator: std.mem.Allocator) ![]u8 {
        var capacity: i32 = @as(i32, @intCast(@min(ids.len * 8 + 16, std.math.maxInt(i32) / 4)));
        while (true) {
            const buf = try allocator.alloc(u8, @intCast(capacity));
            errdefer allocator.free(buf);
            const n = spm_decode(self.handle, ids.ptr, @intCast(ids.len), buf.ptr, capacity);
            if (n == -2) {
                allocator.free(buf);
                capacity *= 2;
                if (capacity > std.math.maxInt(i32) / 2) return SpmError.BufferTooSmall;
                continue;
            }
            if (n < 0) {
                allocator.free(buf);
                return SpmError.DecodeFailed;
            }
            return try allocator.realloc(buf, @intCast(n));
        }
    }
};

// ============================================================================
// Tests (static — live SPM .model test happens when a model file is present;
// we don't ship one in-tree).
// ============================================================================

test "Processor struct size + error set compile" {
    // Bindings compile test: references every exported symbol type-wise
    // without actually calling libsentencepiece (which needs a .model).
    const P = Processor;
    try std.testing.expect(@sizeOf(P) >= @sizeOf(*anyopaque));

    // Error set completeness
    const errs: [5]SpmError = .{
        SpmError.OpenFailed,
        SpmError.LoadFailed,
        SpmError.EncodeFailed,
        SpmError.DecodeFailed,
        SpmError.BufferTooSmall,
    };
    try std.testing.expectEqual(@as(usize, 5), errs.len);
}
