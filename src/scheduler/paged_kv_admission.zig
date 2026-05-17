// paged_kv_admission.zig — Serve-time Resource Algebra admission gate.
//
// What this module is:
//   A thin coordinator that holds a PagePool + PageTable + PagedKvAdapter +
//   optional llama_paged_backend.State, and exposes one decision API:
//
//       admit(slot, n_prompt, n_expected_gen) -> AdmissionDecision
//       release(slot)
//
//   This is the serve-time analogue of `custom_op_intake_admission.zig`
//   (which is the compile-time admission lane). Same vocabulary:
//     admitted: bool, reason: []const u8, mode descriptor.
//
// What this module is NOT:
//   - Not a replacement for llama.cpp's seq-id-keyed KV. The KV cells still
//     live in llama internal. This module tracks a logical page budget.
//   - Not a closure-ladder witness. It's a boundary admission check.
//   - Not thread-safe. Scheduler owns it single-threaded.
//
// Design notes:
//   - llama_paged_backend is OPTIONAL. For pure admission bookkeeping (no
//     per-request seq_cp) we only need the PagePool invariant. The backend
//     ops slot lets us later plug in a real page-aware backend without
//     changing admission callers.
//   - We own nothing on the llama side. PagedKvAdapter.admit/release manage
//     page refcounts only; the scheduler's existing resident_handle_in_use bitmap
//     continues to own seq_id allocation for llama.

const std = @import("std");
const paged_kv = @import("paged_kv.zig");
const paged_kv_adapter = @import("paged_kv_adapter.zig");

pub const AdmissionReason = enum {
    none,
    admitted,
    over_capacity,
    slot_taken,
    slot_out_of_range,
    internal_error,

    pub fn text(r: AdmissionReason) []const u8 {
        return switch (r) {
            .none => "none",
            .admitted => "within page budget",
            .over_capacity => "page pool at capacity",
            .slot_taken => "request slot already in use",
            .slot_out_of_range => "slot index out of range",
            .internal_error => "internal admission error",
        };
    }
};

pub const AdmissionDecision = struct {
    admitted: bool,
    reason: AdmissionReason,
    pages_requested: u32,
    pages_free_before: u32,
    pages_free_after: u32,
    slot: u32,
};

pub const AdmissionConfig = struct {
    /// Total pages in the pool. Typically `ceil(n_ctx / page_size) * (max_requests + headroom)`.
    num_pages: u32,
    /// Tokens per page (16 matches vLLM / FlashInfer default).
    page_size: u16 = 16,
    /// Upper bound on concurrent requests.
    max_requests: u32,
    /// Max pages any single request may hold — caps prompt+gen.
    max_pages_per_request: u32,
};

/// Mock backend ops that satisfy the adapter without touching llama.cpp.
/// Used when we just want the page budget check and not the seq_cp path.
/// The admission gate doesn't exercise these ops — they're a structural
/// placeholder so the adapter's API shape stays uniform.
const StubBackend = struct {
    next_seq: i32 = 0,

    fn reserve(ctx: *anyopaque) paged_kv_adapter.AdapterError!i32 {
        const self: *StubBackend = @ptrCast(@alignCast(ctx));
        const id = self.next_seq;
        self.next_seq += 1;
        return id;
    }
    fn release(_: *anyopaque, _: i32) void {}
    fn copy(_: *anyopaque, _: i32, _: i32, _: i32, _: i32) void {}
};

/// Heap-allocated because PagedKvAdapter + PageTable hold pointers to the
/// PagePool and PageTable. Returning this struct by value would invalidate
/// those pointers when the caller moves/copies the struct. init() returns
/// a pointer; caller calls destroy(alloc, ptr) to tear down.
pub const PagedAdmission = struct {
    alloc: std.mem.Allocator,
    cfg: AdmissionConfig,
    pool: paged_kv.PagePool,
    table: paged_kv.PageTable,
    stub: StubBackend,
    adapter: paged_kv_adapter.PagedKvAdapter,

    /// Metrics (read-only from outside).
    n_admitted: u64 = 0,
    n_rejected: u64 = 0,
    n_released: u64 = 0,

    pub fn create(alloc: std.mem.Allocator, cfg: AdmissionConfig) !*PagedAdmission {
        const self = try alloc.create(PagedAdmission);
        errdefer alloc.destroy(self);

        self.* = .{
            .alloc = alloc,
            .cfg = cfg,
            .pool = undefined,
            .table = undefined,
            .stub = .{},
            .adapter = undefined,
        };

        self.pool = try paged_kv.PagePool.init(alloc, .{
            .num_pages = cfg.num_pages,
            .page_size = cfg.page_size,
            .max_requests = cfg.max_requests,
            .max_pages_per_request = cfg.max_pages_per_request,
        });
        errdefer self.pool.deinit();
        self.table = try paged_kv.PageTable.init(alloc, &self.pool);
        errdefer self.table.deinit();

        const ops = paged_kv_adapter.BackendOps{
            .ctx = &self.stub,
            .reserveSeq = StubBackend.reserve,
            .releaseSeq = StubBackend.release,
            .copySeqRange = StubBackend.copy,
        };
        self.adapter = try paged_kv_adapter.PagedKvAdapter.init(alloc, &self.pool, &self.table, ops, .{
            .max_seq_ids = cfg.max_requests,
        });
        return self;
    }

    pub fn destroy(self: *PagedAdmission) void {
        const alloc = self.alloc;
        self.adapter.deinit();
        self.table.deinit();
        self.pool.deinit();
        alloc.destroy(self);
    }

    /// Decide whether to accept a new request.
    ///   slot              — caller-assigned request slot (< cfg.max_requests).
    ///   n_prompt          — prompt token count.
    ///   n_expected_gen    — expected generation tokens (reservation bound).
    /// On success, caller should later call release(slot).
    pub fn admit(
        self: *PagedAdmission,
        slot: u32,
        n_prompt: u32,
        n_expected_gen: u32,
    ) AdmissionDecision {
        const ps = self.cfg.page_size;
        const total = n_prompt + n_expected_gen;
        const pages_needed: u32 = (total + ps - 1) / ps;
        const free_before = self.pool.freeCount();

        if (slot >= self.cfg.max_requests) {
            self.n_rejected += 1;
            return .{
                .admitted = false,
                .reason = .slot_out_of_range,
                .pages_requested = pages_needed,
                .pages_free_before = free_before,
                .pages_free_after = free_before,
                .slot = slot,
            };
        }

        // admit() internally checks pool capacity and opens the request.
        _ = self.adapter.admit(slot, n_prompt, n_expected_gen) catch |e| {
            self.n_rejected += 1;
            const reason: AdmissionReason = switch (e) {
                error.OverCapacity => .over_capacity,
                error.NoFreeSlot => .slot_taken,
                error.NoFreeSeqId => .internal_error,
                else => .internal_error,
            };
            return .{
                .admitted = false,
                .reason = reason,
                .pages_requested = pages_needed,
                .pages_free_before = free_before,
                .pages_free_after = free_before,
                .slot = slot,
            };
        };

        self.n_admitted += 1;
        return .{
            .admitted = true,
            .reason = .admitted,
            .pages_requested = pages_needed,
            .pages_free_before = free_before,
            .pages_free_after = self.pool.freeCount(),
            .slot = slot,
        };
    }

    /// Record that `n_new` tokens were written to slot's KV.
    /// Does NOT touch llama; purely updates the page table's last_page_len
    /// and allocates a new page when the current one fills up.
    pub fn onTokensWritten(self: *PagedAdmission, slot: u32, n_new: u16) !void {
        // slot validation happens in adapter.onTokensWritten.
        // Convert handle: we use the adapter's slot_to_seq mapping via a
        // synthetic RequestHandle. adapter stored the seq_id on admit; we
        // can look it up, but since we don't use it in the table update we
        // just pass a dummy.
        _ = self.adapter.onTokensWritten(.{ .slot = slot, .seq_id = 0 }, n_new) catch {};
    }

    pub fn release(self: *PagedAdmission, slot: u32) void {
        const seq = self.adapter.slot_to_seq[slot];
        if (seq < 0) return;
        self.adapter.release(.{ .slot = slot, .seq_id = seq }) catch {};
        self.n_released += 1;
    }

    pub fn freePages(self: *const PagedAdmission) u32 {
        return self.pool.freeCount();
    }

    pub fn totalPages(self: *const PagedAdmission) u32 {
        return self.cfg.num_pages;
    }

    pub fn utilizationPct(self: *const PagedAdmission) u32 {
        const used = self.pool.usedCount();
        return if (self.cfg.num_pages == 0) 0 else (used * 100) / self.cfg.num_pages;
    }
};

// ================== tests ==================

const testing = std.testing;

test "admit under headroom succeeds" {
    const adm = try PagedAdmission.create(testing.allocator, .{
        .num_pages = 16,
        .page_size = 16,
        .max_requests = 4,
        .max_pages_per_request = 8,
    });
    defer adm.destroy();

    const d = adm.admit(0, 32, 16); // 48 tokens → 3 pages
    try testing.expect(d.admitted);
    try testing.expectEqual(AdmissionReason.admitted, d.reason);
    try testing.expectEqual(@as(u32, 3), d.pages_requested);
    try testing.expectEqual(@as(u64, 1), adm.n_admitted);

    adm.release(0);
    try testing.expectEqual(@as(u64, 1), adm.n_released);
    try testing.expectEqual(@as(u32, 16), adm.freePages());
}

test "admit at capacity returns over_capacity" {
    const adm = try PagedAdmission.create(testing.allocator, .{
        .num_pages = 4,
        .page_size = 16,
        .max_requests = 2,
        .max_pages_per_request = 8,
    });
    defer adm.destroy();

    // Needs 5 pages (80 tokens) but only 4 exist → rejected.
    const d = adm.admit(0, 64, 16);
    try testing.expect(!d.admitted);
    try testing.expectEqual(AdmissionReason.over_capacity, d.reason);
    try testing.expectEqual(@as(u64, 1), adm.n_rejected);
    try testing.expectEqual(@as(u64, 0), adm.n_admitted);
}

test "slot out of range rejected" {
    const adm = try PagedAdmission.create(testing.allocator, .{
        .num_pages = 4,
        .page_size = 16,
        .max_requests = 2,
        .max_pages_per_request = 4,
    });
    defer adm.destroy();

    const d = adm.admit(9, 16, 0);
    try testing.expect(!d.admitted);
    try testing.expectEqual(AdmissionReason.slot_out_of_range, d.reason);
}

test "duplicate slot rejected as slot_taken" {
    const adm = try PagedAdmission.create(testing.allocator, .{
        .num_pages = 8,
        .page_size = 16,
        .max_requests = 2,
        .max_pages_per_request = 4,
    });
    defer adm.destroy();

    const admitted = adm.admit(0, 16, 0);
    try testing.expect(admitted.admitted);

    const duplicate = adm.admit(0, 16, 0);
    try testing.expect(!duplicate.admitted);
    try testing.expectEqual(AdmissionReason.slot_taken, duplicate.reason);
}

test "release returns pages" {
    const adm = try PagedAdmission.create(testing.allocator, .{
        .num_pages = 8,
        .page_size = 16,
        .max_requests = 2,
        .max_pages_per_request = 4,
    });
    defer adm.destroy();

    const d1 = adm.admit(0, 32, 0); // 2 pages reserved
    try testing.expect(d1.admitted);
    try adm.onTokensWritten(0, 32); // actually writes → allocates 2 pages
    try testing.expectEqual(@as(u32, 2), adm.pool.usedCount());

    adm.release(0);
    try testing.expectEqual(@as(u32, 8), adm.freePages());

    // And we can admit again afterwards.
    const d2 = adm.admit(0, 16, 0);
    try testing.expect(d2.admitted);
    adm.release(0);
}

test "10 concurrent mixed-length admits stay invariant-consistent" {
    const adm = try PagedAdmission.create(testing.allocator, .{
        .num_pages = 64,
        .page_size = 16,
        .max_requests = 10,
        .max_pages_per_request = 16,
    });
    defer adm.destroy();

    const prompts = [_]u32{ 16, 48, 8, 64, 96, 32, 24, 80, 16, 40 };
    const gens = [_]u32{ 8, 16, 8, 32, 24, 16, 16, 24, 8, 16 };
    var admitted: u32 = 0;
    for (prompts, gens, 0..) |p, g, i| {
        const d = adm.admit(@intCast(i), p, g);
        if (d.admitted) admitted += 1;
    }
    try testing.expect(admitted >= 6); // at 16 pages per 16 tokens, most should fit

    // Verify pool invariant holds across the mix.
    var used_via_refcount: u32 = 0;
    var free_via_refcount: u32 = 0;
    var pid: u32 = 0;
    while (pid < adm.cfg.num_pages) : (pid += 1) {
        if (adm.pool.refCount(pid) == 0) free_via_refcount += 1 else used_via_refcount += 1;
    }
    try testing.expectEqual(adm.pool.freeCount(), free_via_refcount);
    try testing.expectEqual(adm.pool.usedCount(), used_via_refcount);

    // Release everything; pool returns to full.
    var i: u32 = 0;
    while (i < prompts.len) : (i += 1) {
        adm.release(i);
    }
    try testing.expectEqual(@as(u32, 64), adm.freePages());
}

test "utilizationPct reflects allocated pages" {
    const adm = try PagedAdmission.create(testing.allocator, .{
        .num_pages = 10,
        .page_size = 16,
        .max_requests = 2,
        .max_pages_per_request = 4,
    });
    defer adm.destroy();

    try testing.expectEqual(@as(u32, 0), adm.utilizationPct());
    _ = adm.admit(0, 32, 0); // 2 pages reserved
    try adm.onTokensWritten(0, 32); // actually allocates 2
    try testing.expectEqual(@as(u32, 20), adm.utilizationPct());
    adm.release(0);
    try testing.expectEqual(@as(u32, 0), adm.utilizationPct());
}
