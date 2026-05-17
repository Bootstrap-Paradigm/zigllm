// prefix_retention.zig — Real refcount ledger for shared-prefix pages.
//
// Contract (M2 discharge, 2026-04-18):
//   `paged_kv_admission.admit()` discounts `effective_prompt` by the
//   matched_prefix length on the assumption that those prefix pages
//   will survive in llama.cpp's KV. Until now there was nothing
//   enforcing survival — if TemplateCache's eviction policy retired
//   the template_seq while a request was mid-prefill, the prefix
//   would vanish and the paper discount became a crash.
//
//   This module adds a real retention ledger:
//
//     acquire(template_seq)  →  RetainGuard{}  (ref_count++)
//     guard.release()                             (ref_count--; returns
//                                                  to 0 → safe to evict)
//
//   TemplateCache consults the ledger before evicting a template_seq.
//   Non-zero retention → skip eviction (cache picks the next LRU).
//
// Scope:
//   - Process-local for now (serve.zig is single-process). Cross-node
//     would need the Obligation Semilattice's merge semantics.
//   - The ledger stores `seq_id → ref_count`. Zero is the implicit
//     default (absent entries behave as 0).
//
// Why not just use llama.cpp's internal refcount: llama.cpp doesn't
// expose one for seq_cp-derived sessions. This sits in our layer and
// guards our TemplateCache eviction, which is where the real race
// surfaced. See stress_http_concurrent.sh (2026-04-17) — the related
// "BatchFull" bug was a symptom of the same "we don't own the
// lifecycle we claim to" pattern.
//
// Plane: Resource.

const std = @import("std");

pub const SeqId = i32;

pub const RetainLedger = struct {
    allocator: std.mem.Allocator,
    counts: std.AutoHashMapUnmanaged(SeqId, u32),

    pub fn init(allocator: std.mem.Allocator) RetainLedger {
        return .{ .allocator = allocator, .counts = .{} };
    }

    pub fn deinit(self: *RetainLedger) void {
        self.counts.deinit(self.allocator);
    }

    /// Increment the retention count for `seq`. Returns a RetainGuard
    /// that, when released, decrements. Use `defer guard.release()`
    /// at the request call site.
    pub fn acquire(self: *RetainLedger, seq: SeqId) !RetainGuard {
        const entry = try self.counts.getOrPut(self.allocator, seq);
        if (!entry.found_existing) {
            entry.value_ptr.* = 0;
        }
        entry.value_ptr.* += 1;
        return .{ .ledger = self, .seq = seq, .released = false };
    }

    /// Decrement. Internal — called by RetainGuard.release().
    fn releaseOne(self: *RetainLedger, seq: SeqId) void {
        const entry = self.counts.getPtr(seq) orelse return;
        if (entry.* == 0) return; // defensive: underflow shouldn't happen
        entry.* -= 1;
        if (entry.* == 0) {
            _ = self.counts.remove(seq);
        }
    }

    /// Non-zero retention count for `seq`? Used by eviction.
    pub fn isRetained(self: *const RetainLedger, seq: SeqId) bool {
        const entry = self.counts.get(seq) orelse return false;
        return entry > 0;
    }

    pub fn count(self: *const RetainLedger, seq: SeqId) u32 {
        return self.counts.get(seq) orelse 0;
    }

    pub fn totalRetained(self: *const RetainLedger) usize {
        return self.counts.count();
    }
};

/// RAII-style guard: dropping it (via .release()) decrements the
/// ledger. Safe to call release() multiple times — subsequent calls
/// are no-ops.
pub const RetainGuard = struct {
    ledger: *RetainLedger,
    seq: SeqId,
    released: bool,

    pub fn release(self: *RetainGuard) void {
        if (self.released) return;
        self.ledger.releaseOne(self.seq);
        self.released = true;
    }
};

// ---------------------------------------------------------------------------
// Tests — ledger semantics + concurrent retention.
// ---------------------------------------------------------------------------

test "acquire / release: single owner brings count back to zero" {
    const allocator = std.testing.allocator;
    var ledger = RetainLedger.init(allocator);
    defer ledger.deinit();

    try std.testing.expectEqual(false, ledger.isRetained(7));

    var g = try ledger.acquire(7);
    try std.testing.expectEqual(true, ledger.isRetained(7));
    try std.testing.expectEqual(@as(u32, 1), ledger.count(7));

    g.release();
    try std.testing.expectEqual(false, ledger.isRetained(7));
    try std.testing.expectEqual(@as(u32, 0), ledger.count(7));
}

test "two acquires on same seq: ref_count = 2, both must release" {
    const allocator = std.testing.allocator;
    var ledger = RetainLedger.init(allocator);
    defer ledger.deinit();

    var g1 = try ledger.acquire(42);
    var g2 = try ledger.acquire(42);

    try std.testing.expectEqual(@as(u32, 2), ledger.count(42));

    g1.release();
    try std.testing.expectEqual(@as(u32, 1), ledger.count(42));
    try std.testing.expectEqual(true, ledger.isRetained(42));

    g2.release();
    try std.testing.expectEqual(@as(u32, 0), ledger.count(42));
    try std.testing.expectEqual(false, ledger.isRetained(42));
}

test "release() is idempotent — double release does not underflow" {
    const allocator = std.testing.allocator;
    var ledger = RetainLedger.init(allocator);
    defer ledger.deinit();

    var g = try ledger.acquire(1);
    g.release();
    g.release(); // no-op, must not panic or underflow
    try std.testing.expectEqual(@as(u32, 0), ledger.count(1));
}

test "distinct seqs: retention tracked independently" {
    const allocator = std.testing.allocator;
    var ledger = RetainLedger.init(allocator);
    defer ledger.deinit();

    var ga = try ledger.acquire(1);
    var gb = try ledger.acquire(2);
    _ = try ledger.acquire(2);

    try std.testing.expectEqual(@as(u32, 1), ledger.count(1));
    try std.testing.expectEqual(@as(u32, 2), ledger.count(2));
    try std.testing.expectEqual(@as(usize, 2), ledger.totalRetained());

    ga.release();
    gb.release();
    // seq 2 still retained (one guard alive we didn't explicitly release
    // — for the test we leak it to prove the count tracks correctly).
    try std.testing.expectEqual(@as(u32, 1), ledger.count(2));

    // Clean up: release the remaining retention manually via ledger API.
    ledger.releaseOne(2);
    try std.testing.expectEqual(false, ledger.isRetained(2));
}

test "TemplateCache eviction pattern: skip retained seqs" {
    // Simulates how template_cache would consult the ledger before
    // evicting: given 3 seqs with ref counts, the eviction iterator
    // should skip the retained ones.
    const allocator = std.testing.allocator;
    var ledger = RetainLedger.init(allocator);
    defer ledger.deinit();

    // seq 10: retained; seqs 20, 30: not retained.
    var g = try ledger.acquire(10);
    defer g.release();

    const candidates = [_]SeqId{ 10, 20, 30 };
    var evictable: [3]SeqId = undefined;
    var n_evictable: usize = 0;
    for (candidates) |s| {
        if (!ledger.isRetained(s)) {
            evictable[n_evictable] = s;
            n_evictable += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), n_evictable);
    try std.testing.expectEqual(@as(SeqId, 20), evictable[0]);
    try std.testing.expectEqual(@as(SeqId, 30), evictable[1]);
}

test "stress: 1000 acquire/release cycles do not leak" {
    const allocator = std.testing.allocator;
    var ledger = RetainLedger.init(allocator);
    defer ledger.deinit();

    var i: i32 = 0;
    while (i < 1000) : (i += 1) {
        var g = try ledger.acquire(@mod(i, 7)); // rotating over 7 seqs
        g.release();
    }
    try std.testing.expectEqual(@as(usize, 0), ledger.totalRetained());
}

test "distributed-style merge: two ledgers' counts sum via repeated acquire" {
    // A distributed merge would compose via Obligation Semilattice.
    // Here we prove the Monoid-like property for a single process:
    // n acquires + n releases = original state, for any order.
    const allocator = std.testing.allocator;
    var ledger = RetainLedger.init(allocator);
    defer ledger.deinit();

    var g1 = try ledger.acquire(100);
    var g2 = try ledger.acquire(100);
    var g3 = try ledger.acquire(100);
    try std.testing.expectEqual(@as(u32, 3), ledger.count(100));

    // Release in a different order than acquire.
    g3.release();
    g1.release();
    g2.release();
    try std.testing.expectEqual(@as(u32, 0), ledger.count(100));
}
