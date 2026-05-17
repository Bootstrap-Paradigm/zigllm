// paged_kv.zig — Paged KV-cache bookkeeping (FlashInfer schema).
//
// What this module is:
//   Pure bookkeeping. It owns page IDs, not bytes.
//   The actual KV bytes still live in llama.cpp's context (phase 1)
//   or in a Metal buffer (future phase). This layer only tracks
//   which page belongs to which request and how many are free.
//
// Schema (same triple FlashInfer / vLLM use):
//   indptr[i..i+1]    — slice of page_indices belonging to request i
//   page_indices[...] — physical page IDs
//   last_page_len[i]  — valid tokens in the last page of request i
//
// Reference counting:
//   Each page has a ref_count. free() decrements; page returns to the
//   pool when it hits zero. Shared prefixes (CascadeAttention) bump
//   ref_count so the prefix pages survive as long as any child uses them.
//
// Hot-path rules (matches session.zig / batch_builder.zig conventions):
//   - No per-request heap alloc. PagePool + PageTable are sized at init.
//   - Tables are slices into pool-owned arrays. Reset per tick, not freed.

const std = @import("std");

pub const PageId = u32;
pub const PAGE_ID_NONE: PageId = std.math.maxInt(PageId);

/// Header-only page: we track refcount here, the actual K/V bytes live
/// wherever the backend stores them (llama.cpp context or MTLBuffer).
/// page_size tokens per page.
pub const PageHeader = struct {
    ref_count: u32,
    /// Bytes of K/V this page owns in the backend buffer.
    /// Only meaningful for diagnostics / admission; backends addr by PageId.
    backend_offset: u64,
};

pub const PagePoolConfig = struct {
    /// Total pages in the pool.
    num_pages: u32,
    /// Tokens per page (FlashInfer default 16, vLLM default 16).
    page_size: u16,
    /// Upper bound on concurrent requests.
    max_requests: u32,
    /// Max pages any single request may hold (bounds page_indices capacity).
    max_pages_per_request: u32,
};

pub const PagePoolError = error{
    OutOfPages,
    InvalidPage,
    RefCountUnderflow,
    RequestTableFull,
    PageBudgetExceeded,
};

/// Owns all page headers + the free list.
/// Thread-safety: NOT thread-safe by itself. Scheduler owns it single-threaded.
pub const PagePool = struct {
    alloc: std.mem.Allocator,
    cfg: PagePoolConfig,
    headers: []PageHeader,
    /// Stack of free page IDs. free_top == len(free_stack) - 1; -1 when empty.
    free_stack: []PageId,
    free_top: i32,

    pub fn init(alloc: std.mem.Allocator, cfg: PagePoolConfig) !PagePool {
        std.debug.assert(cfg.num_pages > 0);
        std.debug.assert(cfg.page_size > 0);

        const headers = try alloc.alloc(PageHeader, cfg.num_pages);
        errdefer alloc.free(headers);
        const free_stack = try alloc.alloc(PageId, cfg.num_pages);
        errdefer alloc.free(free_stack);

        for (headers, 0..) |*h, i| {
            h.* = .{ .ref_count = 0, .backend_offset = @as(u64, i) * cfg.page_size };
        }
        // Push all pages onto free stack in reverse so IDs 0..N-1 pop in order.
        var i: u32 = 0;
        while (i < cfg.num_pages) : (i += 1) {
            free_stack[i] = cfg.num_pages - 1 - i;
        }

        return .{
            .alloc = alloc,
            .cfg = cfg,
            .headers = headers,
            .free_stack = free_stack,
            .free_top = @as(i32, @intCast(cfg.num_pages)) - 1,
        };
    }

    pub fn deinit(self: *PagePool) void {
        self.alloc.free(self.headers);
        self.alloc.free(self.free_stack);
    }

    pub fn freeCount(self: *const PagePool) u32 {
        return if (self.free_top < 0) 0 else @intCast(self.free_top + 1);
    }

    pub fn usedCount(self: *const PagePool) u32 {
        return self.cfg.num_pages - self.freeCount();
    }

    /// Pop a page off the free stack with ref_count = 1.
    pub fn acquire(self: *PagePool) PagePoolError!PageId {
        if (self.free_top < 0) return error.OutOfPages;
        const pid = self.free_stack[@intCast(self.free_top)];
        self.free_top -= 1;
        std.debug.assert(self.headers[pid].ref_count == 0);
        self.headers[pid].ref_count = 1;
        return pid;
    }

    /// Bump ref_count (used by CascadeAttention when a child request adopts
    /// a shared-prefix page).
    pub fn retain(self: *PagePool, pid: PageId) PagePoolError!void {
        if (pid >= self.cfg.num_pages) return error.InvalidPage;
        if (self.headers[pid].ref_count == 0) return error.InvalidPage;
        self.headers[pid].ref_count += 1;
    }

    /// Decrement ref_count; return page to free pool when it hits zero.
    pub fn release(self: *PagePool, pid: PageId) PagePoolError!void {
        if (pid >= self.cfg.num_pages) return error.InvalidPage;
        const h = &self.headers[pid];
        if (h.ref_count == 0) return error.RefCountUnderflow;
        h.ref_count -= 1;
        if (h.ref_count == 0) {
            self.free_top += 1;
            self.free_stack[@intCast(self.free_top)] = pid;
        }
    }

    pub fn refCount(self: *const PagePool, pid: PageId) u32 {
        if (pid >= self.cfg.num_pages) return 0;
        return self.headers[pid].ref_count;
    }
};

/// Per-request page list. Fixed-capacity, no alloc on append when under budget.
pub const RequestPages = struct {
    pages: []PageId,
    n_pages: u32,
    last_page_len: u16,

    pub fn empty(self: *const RequestPages) bool {
        return self.n_pages == 0;
    }
};

/// Table of per-request page lists, plus the contiguous indptr/page_indices/
/// last_page_len views that attention kernels consume.
///
/// Allocation policy:
///   - At init, allocate slab = max_requests * max_pages_per_request PageIds.
///   - Each request gets a fixed slice of the slab.
///   - compact() rebuilds the contiguous indptr/page_indices view for kernels.
///
/// This matches FlashInfer's expectation that the attention kernel sees three
/// compact arrays; we don't rearrange memory, we just slice + concatenate on
/// demand into scratch buffers.
pub const PageTable = struct {
    alloc: std.mem.Allocator,
    pool: *PagePool,
    cfg: PagePoolConfig,

    /// Owned per-request page slots. request_pages[r].pages[0..n_pages].
    request_pages: []RequestPages,
    /// Backing slab for all request_pages[*].pages slices.
    slab: []PageId,
    /// Bitmap: request slot in use.
    in_use: []bool,

    /// Scratch built by compact():
    indptr_buf: []u32,
    page_indices_buf: []PageId,
    last_page_len_buf: []u16,
    /// Populated count after compact().
    active_count: u32,

    pub fn init(alloc: std.mem.Allocator, pool: *PagePool) !PageTable {
        const cfg = pool.cfg;
        const slab_len: usize = @as(usize, cfg.max_requests) * cfg.max_pages_per_request;

        const request_pages = try alloc.alloc(RequestPages, cfg.max_requests);
        errdefer alloc.free(request_pages);
        const slab = try alloc.alloc(PageId, slab_len);
        errdefer alloc.free(slab);
        const in_use = try alloc.alloc(bool, cfg.max_requests);
        errdefer alloc.free(in_use);
        const indptr_buf = try alloc.alloc(u32, cfg.max_requests + 1);
        errdefer alloc.free(indptr_buf);
        const page_indices_buf = try alloc.alloc(PageId, slab_len);
        errdefer alloc.free(page_indices_buf);
        const last_page_len_buf = try alloc.alloc(u16, cfg.max_requests);
        errdefer alloc.free(last_page_len_buf);

        for (request_pages, 0..) |*rp, i| {
            const off = i * cfg.max_pages_per_request;
            rp.* = .{
                .pages = slab[off .. off + cfg.max_pages_per_request],
                .n_pages = 0,
                .last_page_len = 0,
            };
        }
        @memset(in_use, false);
        @memset(slab, PAGE_ID_NONE);

        return .{
            .alloc = alloc,
            .pool = pool,
            .cfg = cfg,
            .request_pages = request_pages,
            .slab = slab,
            .in_use = in_use,
            .indptr_buf = indptr_buf,
            .page_indices_buf = page_indices_buf,
            .last_page_len_buf = last_page_len_buf,
            .active_count = 0,
        };
    }

    pub fn deinit(self: *PageTable) void {
        self.alloc.free(self.request_pages);
        self.alloc.free(self.slab);
        self.alloc.free(self.in_use);
        self.alloc.free(self.indptr_buf);
        self.alloc.free(self.page_indices_buf);
        self.alloc.free(self.last_page_len_buf);
    }

    pub fn openRequest(self: *PageTable, slot: u32) PagePoolError!void {
        if (slot >= self.cfg.max_requests) return error.RequestTableFull;
        if (self.in_use[slot]) return error.RequestTableFull;
        self.in_use[slot] = true;
        self.request_pages[slot].n_pages = 0;
        self.request_pages[slot].last_page_len = 0;
    }

    /// Release all pages held by the request and mark the slot free.
    pub fn closeRequest(self: *PageTable, slot: u32) PagePoolError!void {
        if (slot >= self.cfg.max_requests) return error.RequestTableFull;
        if (!self.in_use[slot]) return;
        const rp = &self.request_pages[slot];
        var i: u32 = 0;
        while (i < rp.n_pages) : (i += 1) {
            try self.pool.release(rp.pages[i]);
            rp.pages[i] = PAGE_ID_NONE;
        }
        rp.n_pages = 0;
        rp.last_page_len = 0;
        self.in_use[slot] = false;
    }

    /// Append a freshly-acquired page to a request.
    pub fn appendNewPage(self: *PageTable, slot: u32) PagePoolError!PageId {
        if (slot >= self.cfg.max_requests or !self.in_use[slot]) return error.RequestTableFull;
        const rp = &self.request_pages[slot];
        if (rp.n_pages >= self.cfg.max_pages_per_request) return error.PageBudgetExceeded;
        const pid = try self.pool.acquire();
        rp.pages[rp.n_pages] = pid;
        rp.n_pages += 1;
        rp.last_page_len = 0;
        return pid;
    }

    /// Adopt a prefix page already in the pool (bumps ref_count).
    /// Used by CascadeAttention when a new request shares a system prompt.
    pub fn appendSharedPage(self: *PageTable, slot: u32, pid: PageId) PagePoolError!void {
        if (slot >= self.cfg.max_requests or !self.in_use[slot]) return error.RequestTableFull;
        const rp = &self.request_pages[slot];
        if (rp.n_pages >= self.cfg.max_pages_per_request) return error.PageBudgetExceeded;
        try self.pool.retain(pid);
        rp.pages[rp.n_pages] = pid;
        rp.n_pages += 1;
        rp.last_page_len = self.cfg.page_size; // shared pages are full by convention
    }

    /// Record that `n_new` tokens were written into the current last page of
    /// request `slot`. Advances last_page_len, allocating a new page when full.
    pub fn noteTokensAppended(self: *PageTable, slot: u32, n_new: u16) PagePoolError!void {
        if (slot >= self.cfg.max_requests or !self.in_use[slot]) return error.RequestTableFull;
        const rp = &self.request_pages[slot];
        var remaining: u16 = n_new;
        while (remaining > 0) {
            if (rp.n_pages == 0 or rp.last_page_len == self.cfg.page_size) {
                _ = try self.appendNewPage(slot);
            }
            const space: u16 = self.cfg.page_size - rp.last_page_len;
            const take: u16 = if (remaining < space) remaining else space;
            rp.last_page_len += take;
            remaining -= take;
        }
    }

    /// Total tokens stored for a request = (n_pages-1)*page_size + last_page_len.
    pub fn tokenCount(self: *const PageTable, slot: u32) u32 {
        if (slot >= self.cfg.max_requests or !self.in_use[slot]) return 0;
        const rp = &self.request_pages[slot];
        if (rp.n_pages == 0) return 0;
        return (rp.n_pages - 1) * @as(u32, self.cfg.page_size) + rp.last_page_len;
    }

    /// Build contiguous views over slots whose bit is set in `mask`.
    /// `mask` has length max_requests; true means include that slot.
    /// After compact(), active_count, indptr_buf[0..active_count+1],
    /// page_indices_buf[0..indptr_buf[active_count]], and
    /// last_page_len_buf[0..active_count] are valid.
    pub fn compact(self: *PageTable, mask: []const bool) PagePoolError!void {
        if (mask.len != self.cfg.max_requests) return error.RequestTableFull;
        var active: u32 = 0;
        var off: u32 = 0;
        self.indptr_buf[0] = 0;
        for (mask, 0..) |on, slot| {
            if (!on) continue;
            if (!self.in_use[slot]) continue;
            const rp = &self.request_pages[slot];
            var i: u32 = 0;
            while (i < rp.n_pages) : (i += 1) {
                self.page_indices_buf[off] = rp.pages[i];
                off += 1;
            }
            self.last_page_len_buf[active] = rp.last_page_len;
            active += 1;
            self.indptr_buf[active] = off;
        }
        self.active_count = active;
    }
};

// ================== tests ==================

const testing = std.testing;

test "PagePool acquire / release round trip" {
    var pool = try PagePool.init(testing.allocator, .{
        .num_pages = 4,
        .page_size = 16,
        .max_requests = 2,
        .max_pages_per_request = 4,
    });
    defer pool.deinit();

    try testing.expectEqual(@as(u32, 4), pool.freeCount());
    const a = try pool.acquire();
    const b = try pool.acquire();
    try testing.expect(a != b);
    try testing.expectEqual(@as(u32, 2), pool.freeCount());
    try testing.expectEqual(@as(u32, 1), pool.refCount(a));

    try pool.retain(a);
    try testing.expectEqual(@as(u32, 2), pool.refCount(a));
    try pool.release(a); // still ref=1
    try testing.expectEqual(@as(u32, 2), pool.freeCount());
    try pool.release(a); // now ref=0 → returned
    try testing.expectEqual(@as(u32, 3), pool.freeCount());
    try pool.release(b);
    try testing.expectEqual(@as(u32, 4), pool.freeCount());
}

test "PagePool exhaustion surfaces OutOfPages" {
    var pool = try PagePool.init(testing.allocator, .{
        .num_pages = 2,
        .page_size = 8,
        .max_requests = 1,
        .max_pages_per_request = 2,
    });
    defer pool.deinit();

    const a = try pool.acquire();
    const b = try pool.acquire();
    try testing.expectError(error.OutOfPages, pool.acquire());
    try pool.release(a);
    try pool.release(b);
    try testing.expectEqual(@as(u32, 2), pool.freeCount());
}

test "PagePool release before acquire underflows" {
    var pool = try PagePool.init(testing.allocator, .{
        .num_pages = 1,
        .page_size = 8,
        .max_requests = 1,
        .max_pages_per_request = 1,
    });
    defer pool.deinit();
    try testing.expectError(error.RefCountUnderflow, pool.release(0));
}

test "PageTable lifecycle with token appends" {
    var pool = try PagePool.init(testing.allocator, .{
        .num_pages = 8,
        .page_size = 16,
        .max_requests = 2,
        .max_pages_per_request = 4,
    });
    defer pool.deinit();

    var table = try PageTable.init(testing.allocator, &pool);
    defer table.deinit();

    try table.openRequest(0);
    try table.noteTokensAppended(0, 24); // 16 + 8 → 2 pages, last_page_len=8
    try testing.expectEqual(@as(u32, 2), table.request_pages[0].n_pages);
    try testing.expectEqual(@as(u16, 8), table.request_pages[0].last_page_len);
    try testing.expectEqual(@as(u32, 24), table.tokenCount(0));

    try table.openRequest(1);
    try table.noteTokensAppended(1, 16); // exactly 1 page
    try testing.expectEqual(@as(u32, 1), table.request_pages[1].n_pages);
    try testing.expectEqual(@as(u16, 16), table.request_pages[1].last_page_len);

    const mask = [_]bool{ true, true };
    try table.compact(&mask);
    try testing.expectEqual(@as(u32, 2), table.active_count);
    try testing.expectEqual(@as(u32, 0), table.indptr_buf[0]);
    try testing.expectEqual(@as(u32, 2), table.indptr_buf[1]); // req 0 has 2 pages
    try testing.expectEqual(@as(u32, 3), table.indptr_buf[2]); // req 1 adds 1 page

    // close releases pages back to pool
    try table.closeRequest(0);
    try table.closeRequest(1);
    try testing.expectEqual(@as(u32, 8), pool.freeCount());
}

test "PageTable shared prefix bumps ref count" {
    var pool = try PagePool.init(testing.allocator, .{
        .num_pages = 4,
        .page_size = 8,
        .max_requests = 3,
        .max_pages_per_request = 2,
    });
    defer pool.deinit();

    var table = try PageTable.init(testing.allocator, &pool);
    defer table.deinit();

    // request 0 = parent with 1 full page of system prompt
    try table.openRequest(0);
    const prefix_page = try table.appendNewPage(0);
    try table.noteTokensAppended(0, 8);
    try testing.expectEqual(@as(u32, 1), pool.refCount(prefix_page));

    // requests 1 & 2 share the prefix
    try table.openRequest(1);
    try table.appendSharedPage(1, prefix_page);
    try table.openRequest(2);
    try table.appendSharedPage(2, prefix_page);
    try testing.expectEqual(@as(u32, 3), pool.refCount(prefix_page));
    try testing.expectEqual(@as(u32, 1), pool.usedCount()); // still one physical page, refcount=3

    // closing child keeps page alive for others
    try table.closeRequest(1);
    try testing.expectEqual(@as(u32, 2), pool.refCount(prefix_page));
    try table.closeRequest(2);
    try testing.expectEqual(@as(u32, 1), pool.refCount(prefix_page));
    try table.closeRequest(0);
    try testing.expectEqual(@as(u32, 4), pool.freeCount());
}

test "PageTable compact mask subsets" {
    var pool = try PagePool.init(testing.allocator, .{
        .num_pages = 8,
        .page_size = 4,
        .max_requests = 4,
        .max_pages_per_request = 2,
    });
    defer pool.deinit();
    var table = try PageTable.init(testing.allocator, &pool);
    defer table.deinit();

    for (0..4) |i| {
        try table.openRequest(@intCast(i));
        try table.noteTokensAppended(@intCast(i), 4);
    }
    const mask = [_]bool{ true, false, true, false };
    try table.compact(&mask);
    try testing.expectEqual(@as(u32, 2), table.active_count);
    try testing.expectEqual(@as(u32, 0), table.indptr_buf[0]);
    try testing.expectEqual(@as(u32, 1), table.indptr_buf[1]);
    try testing.expectEqual(@as(u32, 2), table.indptr_buf[2]);

    for (0..4) |i| try table.closeRequest(@intCast(i));
}

test "PageTable page budget enforced" {
    var pool = try PagePool.init(testing.allocator, .{
        .num_pages = 8,
        .page_size = 4,
        .max_requests = 1,
        .max_pages_per_request = 2,
    });
    defer pool.deinit();
    var table = try PageTable.init(testing.allocator, &pool);
    defer table.deinit();

    try table.openRequest(0);
    try table.noteTokensAppended(0, 8); // fills 2 pages exactly
    try testing.expectError(error.PageBudgetExceeded, table.noteTokensAppended(0, 1));
    try table.closeRequest(0);
}
