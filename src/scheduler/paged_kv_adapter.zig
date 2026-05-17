// paged_kv_adapter.zig — Bridge between PageTable bookkeeping and whatever
// KV backend the scheduler actually drives.
//
// Two backends we care about:
//   1. llama.cpp: call `llama_kv_cache_seq_rm` / `llama_kv_cache_seq_cp` via
//      function pointers we accept at init. Keeps this file llama-free so
//      the tests run without linking libllama.a.
//   2. MFA / Metal direct: same adapter, different function pointers that
//      translate page IDs into MTLBuffer offsets.
//
// What the adapter owns
//   - Reference to a PagePool + PageTable (not owned; caller manages lifetime)
//   - A per-request seq_id map (each admitted request gets a seq_id which the
//     backend uses to address its KV slot)
//   - A vtable of backend ops
//
// What the adapter does NOT own
//   - KV bytes (backend owns them)
//   - Request scheduling (BatchBuilder does that)
//
// The adapter is the minimum layer that lets `serve.zig` say:
//
//   adapter.admit(n_prompt_tokens) → request_handle or error.OverCapacity
//   adapter.onTokensWritten(handle, n_new)
//   adapter.release(handle)                        // tail pages reclaimed
//   adapter.releaseSharedPrefix(parent_handle)     // prefix refcount--
//
// And have the underlying PageTable stay consistent with the backend's KV.

const std = @import("std");
const paged_kv = @import("paged_kv.zig");

pub const RequestHandle = struct {
    slot: u32,
    seq_id: i32,
};

pub const AdapterError = error{
    OverCapacity,
    NoFreeSlot,
    NoFreeSeqId,
    InvalidHandle,
    BackendRejected,
} || paged_kv.PagePoolError;

/// Backend ops vtable. Opaque `ctx` is passed back to every call.
/// All ops must be non-blocking from the scheduler's perspective (they
/// run on the decode thread). llama.cpp's seq_* APIs satisfy this.
pub const BackendOps = struct {
    ctx: *anyopaque,

    /// Reserve a seq_id for a new request. Return error if out of seq_ids.
    reserveSeq: *const fn (ctx: *anyopaque) AdapterError!i32,
    /// Release a seq_id and any KV bytes it holds (equivalent to
    /// llama_kv_cache_seq_rm(ctx, seq_id, -1, -1)).
    releaseSeq: *const fn (ctx: *anyopaque, seq_id: i32) void,
    /// Copy KV bytes from src_seq to dst_seq over [start, end). Used by
    /// CascadeAttention to clone a shared prefix for a new child when the
    /// backend doesn't directly support ref-counted pages. For llama.cpp,
    /// this is `llama_kv_cache_seq_cp`.
    copySeqRange: *const fn (ctx: *anyopaque, src_seq: i32, dst_seq: i32, start: i32, end: i32) void,
};

pub const AdapterConfig = struct {
    max_seq_ids: u32,
};

pub const PagedKvAdapter = struct {
    alloc: std.mem.Allocator,
    pool: *paged_kv.PagePool,
    table: *paged_kv.PageTable,
    ops: BackendOps,
    cfg: AdapterConfig,

    /// Stack of free seq_ids [0..max_seq_ids).
    free_seq: []i32,
    free_top: i32,
    /// slot → seq_id mapping (so release(slot) knows which seq to free).
    slot_to_seq: []i32,
    /// metrics
    n_admitted: u64 = 0,
    n_rejected_capacity: u64 = 0,
    n_prefix_clones: u64 = 0,

    pub fn init(
        alloc: std.mem.Allocator,
        pool: *paged_kv.PagePool,
        table: *paged_kv.PageTable,
        ops: BackendOps,
        cfg: AdapterConfig,
    ) !PagedKvAdapter {
        const free_seq = try alloc.alloc(i32, cfg.max_seq_ids);
        errdefer alloc.free(free_seq);
        const slot_to_seq = try alloc.alloc(i32, table.cfg.max_requests);
        errdefer alloc.free(slot_to_seq);

        for (free_seq, 0..) |*s, i| s.* = @intCast(cfg.max_seq_ids - 1 - i);
        @memset(slot_to_seq, -1);

        return .{
            .alloc = alloc,
            .pool = pool,
            .table = table,
            .ops = ops,
            .cfg = cfg,
            .free_seq = free_seq,
            .free_top = @as(i32, @intCast(cfg.max_seq_ids)) - 1,
            .slot_to_seq = slot_to_seq,
        };
    }

    pub fn deinit(self: *PagedKvAdapter) void {
        self.alloc.free(self.free_seq);
        self.alloc.free(self.slot_to_seq);
    }

    /// Estimate pages required to hold n_tokens (ceil-divide by page_size).
    pub fn pagesForTokens(self: *const PagedKvAdapter, n_tokens: u32) u32 {
        const ps: u32 = self.pool.cfg.page_size;
        return (n_tokens + ps - 1) / ps;
    }

    /// Admit a new request that will eventually hold `n_prompt_tokens` +
    /// `expected_generation_tokens` KV. Fails if pool can't fit, or no seq.
    pub fn admit(
        self: *PagedKvAdapter,
        slot: u32,
        n_prompt_tokens: u32,
        expected_generation_tokens: u32,
    ) AdapterError!RequestHandle {
        if (slot >= self.table.cfg.max_requests) return error.NoFreeSlot;
        if (self.slot_to_seq[slot] != -1) return error.NoFreeSlot;

        const total_tokens = n_prompt_tokens + expected_generation_tokens;
        const need = self.pagesForTokens(total_tokens);
        if (need > self.pool.freeCount()) {
            self.n_rejected_capacity += 1;
            return error.OverCapacity;
        }

        // Reserve seq_id from backend first — it can say no.
        const seq_id = self.ops.reserveSeq(self.ops.ctx) catch return error.NoFreeSeqId;

        // Open a table slot. If this fails AFTER reserving seq_id, give it back.
        self.table.openRequest(slot) catch |e| {
            self.ops.releaseSeq(self.ops.ctx, seq_id);
            return switch (e) {
                error.RequestTableFull => error.NoFreeSlot,
                else => error.BackendRejected,
            };
        };

        self.slot_to_seq[slot] = seq_id;
        self.n_admitted += 1;
        return .{ .slot = slot, .seq_id = seq_id };
    }

    /// Record that the backend has appended `n_new` tokens to the request's
    /// KV. Updates the PageTable so future admission has the right accounting.
    pub fn onTokensWritten(self: *PagedKvAdapter, handle: RequestHandle, n_new: u16) AdapterError!void {
        self.table.noteTokensAppended(handle.slot, n_new) catch |e| {
            return switch (e) {
                error.PageBudgetExceeded => error.OverCapacity,
                else => error.InvalidHandle,
            };
        };
    }

    /// Create a child request that will share the parent's first `prefix_tokens`
    /// of KV. Copies KV bytes via backend (llama_kv_cache_seq_cp style) and
    /// bumps refcount on the parent's prefix pages. Child gets its own seq_id.
    pub fn admitWithSharedPrefix(
        self: *PagedKvAdapter,
        child_slot: u32,
        parent: RequestHandle,
        prefix_tokens: u32,
        expected_tail_tokens: u32,
    ) AdapterError!RequestHandle {
        if (child_slot >= self.table.cfg.max_requests) return error.NoFreeSlot;
        if (self.slot_to_seq[child_slot] != -1) return error.NoFreeSlot;

        // Parent must have ≥ prefix_tokens of data already.
        const parent_have = self.table.tokenCount(parent.slot);
        if (parent_have < prefix_tokens) return error.InvalidHandle;

        const tail_pages = self.pagesForTokens(expected_tail_tokens);
        if (tail_pages > self.pool.freeCount()) {
            self.n_rejected_capacity += 1;
            return error.OverCapacity;
        }

        const seq_id = self.ops.reserveSeq(self.ops.ctx) catch return error.NoFreeSeqId;
        errdefer self.ops.releaseSeq(self.ops.ctx, seq_id);

        try self.table.openRequest(child_slot);
        errdefer self.table.closeRequest(child_slot) catch {};

        // Adopt parent prefix pages by refcount — no physical allocation.
        const parent_rp = self.table.request_pages[parent.slot];
        const ps: u16 = self.pool.cfg.page_size;
        var adopted: u32 = 0;
        var page_idx: u32 = 0;
        while (adopted < prefix_tokens and page_idx < parent_rp.n_pages) : (page_idx += 1) {
            const this_page_tokens: u32 = if (page_idx + 1 == parent_rp.n_pages) parent_rp.last_page_len else ps;
            if (adopted + this_page_tokens > prefix_tokens) break; // partial page — can't share
            try self.table.appendSharedPage(child_slot, parent_rp.pages[page_idx]);
            adopted += this_page_tokens;
        }

        // Ask backend to clone KV bytes for the adopted range.
        self.ops.copySeqRange(self.ops.ctx, parent.seq_id, seq_id, 0, @intCast(adopted));
        self.n_prefix_clones += 1;

        self.slot_to_seq[child_slot] = seq_id;
        self.n_admitted += 1;
        return .{ .slot = child_slot, .seq_id = seq_id };
    }

    /// Release a request: return tail pages to pool, drop prefix refcounts,
    /// tell backend to free the seq_id.
    pub fn release(self: *PagedKvAdapter, handle: RequestHandle) AdapterError!void {
        if (handle.slot >= self.table.cfg.max_requests) return error.InvalidHandle;
        if (self.slot_to_seq[handle.slot] != handle.seq_id) return error.InvalidHandle;

        try self.table.closeRequest(handle.slot);
        self.ops.releaseSeq(self.ops.ctx, handle.seq_id);

        const idx: u32 = @intCast(self.free_top + 1);
        if (idx < self.cfg.max_seq_ids) {
            self.free_top += 1;
            self.free_seq[@intCast(self.free_top)] = handle.seq_id;
        }
        self.slot_to_seq[handle.slot] = -1;
    }

    pub fn freePageCount(self: *const PagedKvAdapter) u32 {
        return self.pool.freeCount();
    }

    pub fn utilizationPct(self: *const PagedKvAdapter) u32 {
        const used = self.pool.usedCount();
        const total = self.pool.cfg.num_pages;
        return if (total == 0) 0 else (used * 100) / total;
    }
};

// ================== tests with mock backend ==================

const testing = std.testing;

const MockBackend = struct {
    next_seq: i32 = 0,
    max_seq: i32 = 16,
    reserved: [16]bool = @splat(false),
    released_calls: u32 = 0,
    copy_calls: u32 = 0,
    last_copy_src: i32 = -1,
    last_copy_dst: i32 = -1,
    last_copy_start: i32 = -1,
    last_copy_end: i32 = -1,

    fn reserve(ctx: *anyopaque) AdapterError!i32 {
        const self: *MockBackend = @alignCast(@ptrCast(ctx));
        var s: i32 = 0;
        while (s < self.max_seq) : (s += 1) {
            if (!self.reserved[@intCast(s)]) {
                self.reserved[@intCast(s)] = true;
                return s;
            }
        }
        return error.NoFreeSeqId;
    }
    fn release(ctx: *anyopaque, seq_id: i32) void {
        const self: *MockBackend = @alignCast(@ptrCast(ctx));
        if (seq_id >= 0 and seq_id < self.max_seq) {
            self.reserved[@intCast(seq_id)] = false;
            self.released_calls += 1;
        }
    }
    fn copy(ctx: *anyopaque, src: i32, dst: i32, start: i32, end: i32) void {
        const self: *MockBackend = @alignCast(@ptrCast(ctx));
        self.copy_calls += 1;
        self.last_copy_src = src;
        self.last_copy_dst = dst;
        self.last_copy_start = start;
        self.last_copy_end = end;
    }

    fn ops(self: *MockBackend) BackendOps {
        return .{
            .ctx = self,
            .reserveSeq = reserve,
            .releaseSeq = release,
            .copySeqRange = copy,
        };
    }
};

test "adapter admit/release full cycle" {
    var pool = try paged_kv.PagePool.init(testing.allocator, .{
        .num_pages = 8,
        .page_size = 8,
        .max_requests = 3,
        .max_pages_per_request = 4,
    });
    defer pool.deinit();
    var table = try paged_kv.PageTable.init(testing.allocator, &pool);
    defer table.deinit();
    var mock = MockBackend{};

    var adapter = try PagedKvAdapter.init(testing.allocator, &pool, &table, mock.ops(), .{ .max_seq_ids = 8 });
    defer adapter.deinit();

    const h = try adapter.admit(0, 16, 16); // need 4 pages (32 tokens)
    try testing.expectEqual(@as(i32, 0), h.seq_id);
    try testing.expectEqual(@as(u64, 1), adapter.n_admitted);
    try testing.expectEqual(@as(u32, 8), adapter.freePageCount()); // pages not allocated till write

    try adapter.onTokensWritten(h, 16);
    try testing.expectEqual(@as(u32, 16), table.tokenCount(0));
    try testing.expectEqual(@as(u32, 6), adapter.freePageCount()); // 2 pages used (16 / 8)

    try adapter.release(h);
    try testing.expectEqual(@as(u32, 8), adapter.freePageCount());
    try testing.expectEqual(@as(u32, 1), mock.released_calls);
}

test "adapter rejects when pool full" {
    var pool = try paged_kv.PagePool.init(testing.allocator, .{
        .num_pages = 2,
        .page_size = 8,
        .max_requests = 2,
        .max_pages_per_request = 2,
    });
    defer pool.deinit();
    var table = try paged_kv.PageTable.init(testing.allocator, &pool);
    defer table.deinit();
    var mock = MockBackend{};
    var adapter = try PagedKvAdapter.init(testing.allocator, &pool, &table, mock.ops(), .{ .max_seq_ids = 8 });
    defer adapter.deinit();

    // Request that needs 3 pages but pool has only 2 → rejected.
    try testing.expectError(error.OverCapacity, adapter.admit(0, 16, 8));
    try testing.expectEqual(@as(u64, 1), adapter.n_rejected_capacity);
    // Nothing leaked to backend.
    try testing.expectEqual(@as(u32, 0), mock.released_calls);
}

test "adapter shared prefix bumps refcount and issues backend copy" {
    var pool = try paged_kv.PagePool.init(testing.allocator, .{
        .num_pages = 16,
        .page_size = 8,
        .max_requests = 4,
        .max_pages_per_request = 4,
    });
    defer pool.deinit();
    var table = try paged_kv.PageTable.init(testing.allocator, &pool);
    defer table.deinit();
    var mock = MockBackend{};
    var adapter = try PagedKvAdapter.init(testing.allocator, &pool, &table, mock.ops(), .{ .max_seq_ids = 8 });
    defer adapter.deinit();

    // Parent: 16-token system prompt + 16 gen budget
    const parent = try adapter.admit(0, 16, 16);
    try adapter.onTokensWritten(parent, 16); // 2 pages used
    const pages_after_parent = pool.usedCount();

    // Child: shares parent's 16-token prefix, plus its own 8 tail
    const child = try adapter.admitWithSharedPrefix(1, parent, 16, 8);
    try testing.expect(child.seq_id != parent.seq_id);
    try testing.expectEqual(@as(u32, 1), mock.copy_calls);
    try testing.expectEqual(parent.seq_id, mock.last_copy_src);
    try testing.expectEqual(child.seq_id, mock.last_copy_dst);
    try testing.expectEqual(@as(i32, 0), mock.last_copy_start);
    try testing.expectEqual(@as(i32, 16), mock.last_copy_end);
    // No new PHYSICAL pages yet — child adopted shared pages only.
    try testing.expectEqual(pages_after_parent, pool.usedCount());

    // Child writes its own 8-token tail → 1 new physical page.
    try adapter.onTokensWritten(child, 8);
    try testing.expectEqual(pages_after_parent + 1, pool.usedCount());

    // Refcount on prefix pages = 2 (parent + child).
    const prefix_p0 = table.request_pages[0].pages[0];
    try testing.expectEqual(@as(u32, 2), pool.refCount(prefix_p0));

    // Close child: prefix refcount drops, tail page reclaimed.
    try adapter.release(child);
    try testing.expectEqual(@as(u32, 1), pool.refCount(prefix_p0));
    try testing.expectEqual(pages_after_parent, pool.usedCount());

    try adapter.release(parent);
    try testing.expectEqual(@as(u32, 16), pool.freeCount());
}

test "utilization pct tracks pool" {
    var pool = try paged_kv.PagePool.init(testing.allocator, .{
        .num_pages = 10,
        .page_size = 8,
        .max_requests = 2,
        .max_pages_per_request = 4,
    });
    defer pool.deinit();
    var table = try paged_kv.PageTable.init(testing.allocator, &pool);
    defer table.deinit();
    var mock = MockBackend{};
    var adapter = try PagedKvAdapter.init(testing.allocator, &pool, &table, mock.ops(), .{ .max_seq_ids = 8 });
    defer adapter.deinit();

    try testing.expectEqual(@as(u32, 0), adapter.utilizationPct());
    const h = try adapter.admit(0, 16, 0);
    try adapter.onTokensWritten(h, 16); // 2 / 10 = 20%
    try testing.expectEqual(@as(u32, 20), adapter.utilizationPct());
    try adapter.release(h);
    try testing.expectEqual(@as(u32, 0), adapter.utilizationPct());
}
