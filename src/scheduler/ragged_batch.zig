// ragged_batch.zig — Variable-length request packing.
//
// A ragged batch is N requests with differing query / key lengths, packed
// into contiguous token arrays so a single attention call (or decode call)
// processes the whole batch without padding.
//
// Schema (FlashInfer / vLLM ragged layout):
//   qo_indptr[0..N+1]     — query/output offsets per request
//   kv_indptr[0..N+1]     — KV offsets per request (used by paged layout)
//   token_ids[total_q]    — flat token IDs for all query positions
//   request_ids[total_q]  — maps each query slot back to its source request
//
// This module is pure packing: it does not call llama.cpp or Metal, it just
// gives a stable layout that both the llama_batch backend adapter and a future
// MFA-direct backend can consume.

const std = @import("std");

pub const RaggedError = error{
    Overflow,
    InvalidRequest,
    DimensionMismatch,
};

pub const RequestKind = enum { prefill, decode };

pub const RequestSpec = struct {
    /// Caller-defined slot identifier (propagates back after decode).
    request_slot: u32,
    /// Number of query tokens this request contributes this tick
    /// (prefill: chunk size; decode: usually 1; speculative: draft_len+1).
    n_query_tokens: u16,
    /// Current KV length BEFORE these query tokens are added
    /// (0 for fresh prefill, N for decode step N+1).
    n_kv_prior: u32,
    kind: RequestKind,
};

pub const RaggedBatch = struct {
    alloc: std.mem.Allocator,
    capacity_tokens: u32,
    capacity_requests: u32,

    qo_indptr: []u32,
    kv_indptr: []u32,
    token_ids: []i32, // llama_token is i32
    request_slots: []u32,
    kinds: []RequestKind,

    n_requests: u32,
    n_tokens: u32,

    pub fn init(
        alloc: std.mem.Allocator,
        capacity_tokens: u32,
        capacity_requests: u32,
    ) !RaggedBatch {
        const qo = try alloc.alloc(u32, capacity_requests + 1);
        errdefer alloc.free(qo);
        const kv = try alloc.alloc(u32, capacity_requests + 1);
        errdefer alloc.free(kv);
        const toks = try alloc.alloc(i32, capacity_tokens);
        errdefer alloc.free(toks);
        const slots = try alloc.alloc(u32, capacity_tokens);
        errdefer alloc.free(slots);
        const kinds = try alloc.alloc(RequestKind, capacity_requests);
        errdefer alloc.free(kinds);

        return .{
            .alloc = alloc,
            .capacity_tokens = capacity_tokens,
            .capacity_requests = capacity_requests,
            .qo_indptr = qo,
            .kv_indptr = kv,
            .token_ids = toks,
            .request_slots = slots,
            .kinds = kinds,
            .n_requests = 0,
            .n_tokens = 0,
        };
    }

    pub fn deinit(self: *RaggedBatch) void {
        self.alloc.free(self.qo_indptr);
        self.alloc.free(self.kv_indptr);
        self.alloc.free(self.token_ids);
        self.alloc.free(self.request_slots);
        self.alloc.free(self.kinds);
    }

    pub fn reset(self: *RaggedBatch) void {
        self.n_requests = 0;
        self.n_tokens = 0;
        self.qo_indptr[0] = 0;
        self.kv_indptr[0] = 0;
    }

    /// Append a request. `tokens` has length spec.n_query_tokens.
    pub fn append(
        self: *RaggedBatch,
        spec: RequestSpec,
        tokens: []const i32,
    ) RaggedError!void {
        if (spec.n_query_tokens == 0) return error.InvalidRequest;
        if (tokens.len != spec.n_query_tokens) return error.DimensionMismatch;
        if (self.n_requests >= self.capacity_requests) return error.Overflow;
        if (@as(u64, self.n_tokens) + spec.n_query_tokens > self.capacity_tokens) return error.Overflow;

        const dst = self.token_ids[self.n_tokens .. self.n_tokens + spec.n_query_tokens];
        @memcpy(dst, tokens);
        var i: u32 = 0;
        while (i < spec.n_query_tokens) : (i += 1) {
            self.request_slots[self.n_tokens + i] = spec.request_slot;
        }

        self.kinds[self.n_requests] = spec.kind;
        self.n_tokens += spec.n_query_tokens;
        self.n_requests += 1;

        self.qo_indptr[self.n_requests] = self.n_tokens;
        self.kv_indptr[self.n_requests] = self.kv_indptr[self.n_requests - 1] + spec.n_kv_prior + spec.n_query_tokens;
    }

    pub fn tokensFor(self: *const RaggedBatch, request_idx: u32) []const i32 {
        const lo = self.qo_indptr[request_idx];
        const hi = self.qo_indptr[request_idx + 1];
        return self.token_ids[lo..hi];
    }

    /// Total KV length required by this batch (sum of (prior + new) over requests).
    pub fn totalKvTokens(self: *const RaggedBatch) u32 {
        if (self.n_requests == 0) return 0;
        return self.kv_indptr[self.n_requests];
    }

    /// Emit the batch as a stable-schema JSON document. Deterministic field
    /// order so two runs on the same state produce byte-identical output.
    /// This is the live-observability counterpart to paged_kv_snapshot.write:
    /// same design (kind + version fields, pure data, file-composable).
    pub fn write(self: *const RaggedBatch, writer: anytype) !void {
        try writer.writeAll("{\n");
        try writer.writeAll("  \"version\": \"1.0\",\n");
        try writer.writeAll("  \"kind\": \"ragged_batch\",\n");
        try writer.print("  \"n_requests\": {d},\n", .{self.n_requests});
        try writer.print("  \"n_tokens\": {d},\n", .{self.n_tokens});
        try writer.print("  \"total_kv_tokens\": {d},\n", .{self.totalKvTokens()});
        try writer.writeAll("  \"qo_indptr\": [");
        var i: u32 = 0;
        while (i <= self.n_requests) : (i += 1) {
            try writer.print("{d}{s}", .{ self.qo_indptr[i], if (i < self.n_requests) ", " else "" });
        }
        try writer.writeAll("],\n");
        try writer.writeAll("  \"kv_indptr\": [");
        i = 0;
        while (i <= self.n_requests) : (i += 1) {
            try writer.print("{d}{s}", .{ self.kv_indptr[i], if (i < self.n_requests) ", " else "" });
        }
        try writer.writeAll("],\n");
        try writer.writeAll("  \"kinds\": [");
        i = 0;
        while (i < self.n_requests) : (i += 1) {
            try writer.print("\"{s}\"{s}", .{ @tagName(self.kinds[i]), if (i + 1 < self.n_requests) ", " else "" });
        }
        try writer.writeAll("],\n");
        try writer.writeAll("  \"request_slots\": [");
        i = 0;
        while (i < self.n_tokens) : (i += 1) {
            try writer.print("{d}{s}", .{ self.request_slots[i], if (i + 1 < self.n_tokens) ", " else "" });
        }
        try writer.writeAll("],\n");
        try writer.writeAll("  \"token_ids\": [");
        i = 0;
        while (i < self.n_tokens) : (i += 1) {
            try writer.print("{d}{s}", .{ self.token_ids[i], if (i + 1 < self.n_tokens) ", " else "" });
        }
        try writer.writeAll("]\n");
        try writer.writeAll("}\n");
    }
};

// ================== tests ==================

const testing = std.testing;

test "RaggedBatch append produces monotonic indptr" {
    var b = try RaggedBatch.init(testing.allocator, 32, 4);
    defer b.deinit();
    b.reset();

    const t0 = [_]i32{ 1, 2, 3, 4, 5 };
    try b.append(.{ .request_slot = 0, .n_query_tokens = 5, .n_kv_prior = 0, .kind = .prefill }, &t0);

    const t1 = [_]i32{42};
    try b.append(.{ .request_slot = 1, .n_query_tokens = 1, .n_kv_prior = 128, .kind = .decode }, &t1);

    const t2 = [_]i32{ 7, 8 };
    try b.append(.{ .request_slot = 2, .n_query_tokens = 2, .n_kv_prior = 16, .kind = .prefill }, &t2);

    try testing.expectEqual(@as(u32, 3), b.n_requests);
    try testing.expectEqual(@as(u32, 8), b.n_tokens);

    try testing.expectEqual(@as(u32, 0), b.qo_indptr[0]);
    try testing.expectEqual(@as(u32, 5), b.qo_indptr[1]);
    try testing.expectEqual(@as(u32, 6), b.qo_indptr[2]);
    try testing.expectEqual(@as(u32, 8), b.qo_indptr[3]);

    // kv_indptr accumulates prior + new for each request
    try testing.expectEqual(@as(u32, 0), b.kv_indptr[0]);
    try testing.expectEqual(@as(u32, 5), b.kv_indptr[1]); // 0 + 0 + 5
    try testing.expectEqual(@as(u32, 5 + 128 + 1), b.kv_indptr[2]);
    try testing.expectEqual(@as(u32, 5 + 129 + 16 + 2), b.kv_indptr[3]);

    try testing.expectEqualSlices(i32, &t0, b.tokensFor(0));
    try testing.expectEqualSlices(i32, &t1, b.tokensFor(1));
    try testing.expectEqualSlices(i32, &t2, b.tokensFor(2));

    // request_slot annotations propagate per-token
    try testing.expectEqual(@as(u32, 0), b.request_slots[0]);
    try testing.expectEqual(@as(u32, 1), b.request_slots[5]);
    try testing.expectEqual(@as(u32, 2), b.request_slots[6]);
}

test "RaggedBatch enforces capacity" {
    var b = try RaggedBatch.init(testing.allocator, 4, 2);
    defer b.deinit();
    b.reset();

    const t = [_]i32{ 1, 2, 3 };
    try b.append(.{ .request_slot = 0, .n_query_tokens = 3, .n_kv_prior = 0, .kind = .prefill }, &t);
    const overflow = [_]i32{ 9, 9 };
    try testing.expectError(error.Overflow, b.append(.{ .request_slot = 1, .n_query_tokens = 2, .n_kv_prior = 0, .kind = .prefill }, &overflow));
}

test "RaggedBatch write emits stable schema" {
    var b = try RaggedBatch.init(testing.allocator, 16, 4);
    defer b.deinit();
    b.reset();

    const t0 = [_]i32{ 1, 2, 3 };
    try b.append(.{ .request_slot = 0, .n_query_tokens = 3, .n_kv_prior = 0, .kind = .prefill }, &t0);
    const t1 = [_]i32{42};
    try b.append(.{ .request_slot = 1, .n_query_tokens = 1, .n_kv_prior = 128, .kind = .decode }, &t1);

    var buf: [2048]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try b.write(fbs.writer());
    const out = fbs.getWritten();

    try testing.expect(std.mem.indexOf(u8, out, "\"kind\": \"ragged_batch\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"n_requests\": 2") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"kinds\": [\"prefill\", \"decode\"]") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"token_ids\": [1, 2, 3, 42]") != null);
}

test "RaggedBatch reset is reusable" {
    var b = try RaggedBatch.init(testing.allocator, 16, 4);
    defer b.deinit();
    b.reset();

    const t = [_]i32{ 1, 2, 3 };
    try b.append(.{ .request_slot = 0, .n_query_tokens = 3, .n_kv_prior = 0, .kind = .prefill }, &t);
    try testing.expectEqual(@as(u32, 1), b.n_requests);

    b.reset();
    try testing.expectEqual(@as(u32, 0), b.n_requests);
    try testing.expectEqual(@as(u32, 0), b.n_tokens);
    try b.append(.{ .request_slot = 5, .n_query_tokens = 3, .n_kv_prior = 0, .kind = .prefill }, &t);
    try testing.expectEqual(@as(u32, 5), b.request_slots[0]);
}
