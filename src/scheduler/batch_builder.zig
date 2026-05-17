// batch_builder.zig — Scheduler-owned batch builder.
//
// Wraps llama.cpp's batch construction with:
//   - Pre-allocated scratch storage (no hot-path alloc)
//   - Per-entry tracking (for post-decode dispatch of logits to sessions)
//   - Decode-priority + prefill-chunking policy
//
// Owned by Scheduler. Reset every tick before rebuilding.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const session_mod = @import("session.zig");

pub const Session = session_mod.Session;
pub const LlamaToken = session_mod.LlamaToken;
pub const BackendResidencyId = session_mod.BackendResidencyId;
pub const LlamaSeqId = BackendResidencyId;

pub const EntryKind = enum { decode_frontier, prefill_chunk };

pub const Entry = struct {
    session: *Session,
    kind: EntryKind,
    /// Index into the llama_batch of this entry's FINAL token (the one with
    /// logits enabled). For a 1-token decode-frontier entry, same as the
    /// entry's only index. For a 256-token prefill chunk, this is the index
    /// of token 255.
    logit_index: i32,
    /// Number of tokens this entry contributed (1 for decode, up to chunk size for prefill).
    n_tokens: u32,
};

pub const BatchBuilder = struct {
    pub const DecodeFrontierAppendError = error{
        BatchTokenCapacityReached,
        BatchEntryCapacityReached,
    };

    /// Underlying C batch. Pre-allocated ONCE by the scheduler.
    /// Uses `llama_batch_init(capacity, 0, 1)` — 6 mallocs, done once at startup.
    c_batch: c.llama_batch,
    /// Max tokens this batch can hold (= n_batch config).
    capacity: u32,
    /// Tracking array for what's in the batch (one entry per contributed (residency, chunk)).
    /// Pre-allocated to max_sessions.
    entries: []Entry,
    /// Current number of valid entries in `entries`.
    n_entries: u32,

    pub fn init(
        alloc: std.mem.Allocator,
        capacity: u32,
        max_entries: u32,
    ) !BatchBuilder {
        const entries = try alloc.alloc(Entry, max_entries);
        errdefer alloc.free(entries);

        const c_batch = c.llama_batch_init(@intCast(capacity), 0, 1);

        return .{
            .c_batch = c_batch,
            .capacity = capacity,
            .entries = entries,
            .n_entries = 0,
        };
    }

    pub fn deinit(self: *BatchBuilder, alloc: std.mem.Allocator) void {
        c.llama_batch_free(self.c_batch);
        alloc.free(self.entries);
    }

    /// Reset the batch to empty. NO alloc/free.
    pub fn reset(self: *BatchBuilder) void {
        self.c_batch.n_tokens = 0;
        self.n_entries = 0;
    }

    pub fn isEmpty(self: *const BatchBuilder) bool {
        return self.c_batch.n_tokens == 0;
    }

    pub fn nTokens(self: *const BatchBuilder) u32 {
        return @intCast(self.c_batch.n_tokens);
    }

    /// Materialize one session's current decode frontier into one llama_batch
    /// slot. Physically this means:
    ///   - read the session's current frontier token (`pending_token`)
    ///   - place it at its current KV position (`n_past`)
    ///   - tag it with the session's resident backend track (`backend_residency_id`)
    ///   - request logits for that one frontier token
    ///
    /// Returns a physically meaningful capacity reason instead of collapsing
    /// all "full" states into one undifferentiated error.
    pub fn appendDecodeFrontierToken(self: *BatchBuilder, session: *Session) DecodeFrontierAppendError!void {
        if (self.c_batch.n_tokens >= self.capacity) return error.BatchTokenCapacityReached;
        if (self.n_entries >= self.entries.len) return error.BatchEntryCapacityReached;

        const i: usize = @intCast(self.c_batch.n_tokens);
        self.c_batch.token[i] = session.pending_token;
        self.c_batch.pos[i] = @intCast(session.n_past);
        self.c_batch.n_seq_id[i] = 1;
        self.c_batch.seq_id[i][0] = session.seq_id;
        self.c_batch.logits[i] = 1;
        self.c_batch.n_tokens += 1;

        self.entries[self.n_entries] = .{
            .session = session,
            .kind = .decode_frontier,
            .logit_index = @intCast(i),
            .n_tokens = 1,
        };
        self.n_entries += 1;
    }

    /// Add a prefill chunk for a session. Copies tokens from session.tokens
    /// starting at session.n_past, up to `chunk_size` or remaining tokens.
    /// Returns the number of tokens actually added (0 if batch is full).
    pub fn addPrefillChunk(self: *BatchBuilder, session: *Session, chunk_size: u32) !u32 {
        const remaining = session.n_tokens - session.n_past;
        if (remaining == 0) return 0;

        const free_slots = self.capacity - @as(u32, @intCast(self.c_batch.n_tokens));
        if (free_slots == 0) return 0;
        if (self.n_entries >= self.entries.len) return error.BatchFull;

        const n = @min(remaining, @min(chunk_size, free_slots));
        const start_pos: c.llama_pos = @intCast(session.n_past);
        const is_last_chunk = (n == remaining);

        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const i: usize = @intCast(self.c_batch.n_tokens);
            const src_idx: usize = @as(usize, session.n_past) + k;
            self.c_batch.token[i] = session.tokens[src_idx];
            self.c_batch.pos[i] = start_pos + @as(c.llama_pos, @intCast(k));
            self.c_batch.n_seq_id[i] = 1;
            self.c_batch.seq_id[i][0] = session.seq_id;
            // Only the last token of the last chunk gets logits (to sample next).
            const is_last_token = is_last_chunk and (k == n - 1);
            self.c_batch.logits[i] = if (is_last_token) 1 else 0;
            self.c_batch.n_tokens += 1;
        }

        const logit_idx: i32 = if (is_last_chunk)
            @intCast(self.c_batch.n_tokens - 1)
        else
            -1;

        self.entries[self.n_entries] = .{
            .session = session,
            .kind = .prefill_chunk,
            .logit_index = logit_idx,
            .n_tokens = n,
        };
        self.n_entries += 1;
        return n;
    }
};

// ============================================================
// Tests — use AllocGuard to prove no alloc after init
// ============================================================

test "BatchBuilder init/reset/appendDecodeFrontierToken are alloc-free on hot path" {
    const engine_mod = @import("engine");
    var guard = engine_mod.AllocGuard.init(std.testing.allocator);
    const a = guard.allocator();

    var pool = try session_mod.SessionPool.init(a, 4, 256);
    defer pool.deinit();

    var bb = try BatchBuilder.init(a, 128, 4);
    defer bb.deinit(a);

    const baseline = guard.stats();

    // Hot path: reset + add several frontier tokens
    bb.reset();

    const s1 = pool.acquire().?;
    s1.seq_id = 0;
    s1.n_past = 10;
    s1.pending_token = 42;

    const s2 = pool.acquire().?;
    s2.seq_id = 1;
    s2.n_past = 20;
    s2.pending_token = 99;

    try bb.appendDecodeFrontierToken(s1);
    try bb.appendDecodeFrontierToken(s2);

    try std.testing.expectEqual(@as(u32, 2), bb.nTokens());
    try std.testing.expectEqual(@as(u32, 2), bb.n_entries);
    // Zero alloc happened since the baseline snapshot
    try std.testing.expectEqual(baseline.alloc_count, guard.stats().alloc_count);
}

test "BatchBuilder addPrefillChunk splits and tracks is_last correctly" {
    var pool = try session_mod.SessionPool.init(std.testing.allocator, 2, 512);
    defer pool.deinit();

    var bb = try BatchBuilder.init(std.testing.allocator, 128, 4);
    defer bb.deinit(std.testing.allocator);

    const s = pool.acquire().?;
    s.seq_id = 0;
    // Fill 300 tokens of prompt
    for (0..300) |i| s.tokens[i] = @intCast(i + 1);
    s.n_tokens = 300;
    s.n_past = 0;

    // First chunk of 128 — not last
    const n1 = try bb.addPrefillChunk(s, 128);
    try std.testing.expectEqual(@as(u32, 128), n1);
    try std.testing.expectEqual(@as(i32, -1), bb.entries[0].logit_index); // not last

    // Advance
    s.n_past += n1;
    bb.reset();

    // Second chunk of 128 — still not last
    const n2 = try bb.addPrefillChunk(s, 128);
    try std.testing.expectEqual(@as(u32, 128), n2);
    try std.testing.expectEqual(@as(i32, -1), bb.entries[0].logit_index);

    s.n_past += n2;
    bb.reset();

    // Third (final) chunk — only 44 tokens left
    const n3 = try bb.addPrefillChunk(s, 128);
    try std.testing.expectEqual(@as(u32, 44), n3);
    try std.testing.expect(bb.entries[0].logit_index >= 0); // last chunk gets logits
}

test "BatchBuilder.appendDecodeFrontierToken returns capacity errors when full" {
    var pool = try session_mod.SessionPool.init(std.testing.allocator, 4, 256);
    defer pool.deinit();

    var bb = try BatchBuilder.init(std.testing.allocator, 2, 4); // cap = 2
    defer bb.deinit(std.testing.allocator);

    const s1 = pool.acquire().?;
    s1.seq_id = 0;
    s1.n_past = 0;
    const s2 = pool.acquire().?;
    s2.seq_id = 1;
    s2.n_past = 0;
    const s3 = pool.acquire().?;
    s3.seq_id = 2;
    s3.n_past = 0;

    try bb.appendDecodeFrontierToken(s1);
    try bb.appendDecodeFrontierToken(s2);
    try std.testing.expectError(error.BatchTokenCapacityReached, bb.appendDecodeFrontierToken(s3));
}

test "BatchBuilder mixed pack: decode frontier then prefill chunks in one batch (u1)" {
    // U1 mixed-batch formation — covers the exact pack shape the scheduler
    // produces from `runDecodePrefillBatch`: decode-frontier entries appear
    // first, then prefill-chunk entries fill remaining capacity. Verifies:
    //   1. Entry ordering (decode_frontier indices < prefill_chunk indices)
    //   2. EntryKind round-trips correctly on each entry
    //   3. `logit_index` is per-token position for decode frontier, and the
    //      LAST token of a prefill chunk (when it completes the prompt)
    //      or `-1` otherwise. This is what serve.zig uses for first-token
    //      sampling after prefill completion.
    //   4. Token count bookkeeping: n_past advance semantics are not tested
    //      here (that is scheduler responsibility); this test only pins the
    //      batch-builder invariants the scheduler relies on.
    var pool = try session_mod.SessionPool.init(std.testing.allocator, 4, 512);
    defer pool.deinit();

    // Capacity 128 tokens, 4 entries. 2 decoders + 2 prefill chunks that
    // combined stay under capacity.
    var bb = try BatchBuilder.init(std.testing.allocator, 128, 4);
    defer bb.deinit(std.testing.allocator);

    // --- Phase 1: decoders ---
    const d1 = pool.acquire().?;
    d1.seq_id = 0;
    d1.n_past = 42;
    d1.pending_token = 101;

    const d2 = pool.acquire().?;
    d2.seq_id = 1;
    d2.n_past = 99;
    d2.pending_token = 202;

    try bb.appendDecodeFrontierToken(d1);
    try bb.appendDecodeFrontierToken(d2);

    // --- Phase 2: prefill chunks ---
    // First prefill session: 50 tokens, n_past=0. This fits in one chunk.
    const p1 = pool.acquire().?;
    p1.seq_id = 2;
    for (0..50) |i| p1.tokens[i] = @intCast(i + 500);
    p1.n_tokens = 50;
    p1.n_past = 0;

    // Second prefill session: 20 tokens. Also fits.
    const p2 = pool.acquire().?;
    p2.seq_id = 3;
    for (0..20) |i| p2.tokens[i] = @intCast(i + 900);
    p2.n_tokens = 20;
    p2.n_past = 0;

    const n1 = try bb.addPrefillChunk(p1, 256);
    try std.testing.expectEqual(@as(u32, 50), n1);
    const n2 = try bb.addPrefillChunk(p2, 256);
    try std.testing.expectEqual(@as(u32, 20), n2);

    // --- Verify entry ordering & kinds ---
    try std.testing.expectEqual(@as(u32, 4), bb.n_entries);
    try std.testing.expectEqual(@as(u32, 2 + 50 + 20), bb.nTokens());

    try std.testing.expectEqual(EntryKind.decode_frontier, bb.entries[0].kind);
    try std.testing.expectEqual(EntryKind.decode_frontier, bb.entries[1].kind);
    try std.testing.expectEqual(EntryKind.prefill_chunk, bb.entries[2].kind);
    try std.testing.expectEqual(EntryKind.prefill_chunk, bb.entries[3].kind);

    // Decode-frontier entries: logit_index is the token position in c_batch,
    // n_tokens == 1.
    try std.testing.expectEqual(@as(u32, 1), bb.entries[0].n_tokens);
    try std.testing.expectEqual(@as(i32, 0), bb.entries[0].logit_index);
    try std.testing.expectEqual(@as(u32, 1), bb.entries[1].n_tokens);
    try std.testing.expectEqual(@as(i32, 1), bb.entries[1].logit_index);

    // Prefill chunks here finish the prompt (p.n_past + added >= p.n_tokens),
    // so logit_index points to the LAST token of each chunk — the position
    // where logits were enabled for first-token sampling after prefill.
    try std.testing.expectEqual(@as(u32, 50), bb.entries[2].n_tokens);
    try std.testing.expectEqual(@as(i32, 2 + 50 - 1), bb.entries[2].logit_index);
    try std.testing.expectEqual(@as(u32, 20), bb.entries[3].n_tokens);
    try std.testing.expectEqual(@as(i32, 2 + 50 + 20 - 1), bb.entries[3].logit_index);
}

test "BatchBuilder mixed pack: prefill chunk clamped by free token slots (u1)" {
    // Sanity: the prefill chunk should be clamped to remaining batch
    // capacity. This is the invariant that lets `runDecodePrefillBatch`
    // rely on phase-2 prefill "filling remaining slots" without needing a
    // separate bookkeeping counter.
    //
    // Setup: batch capacity 10 tokens, 6 entries. Pack 5 distinct-session
    // decoders (5 entries, 5 tokens), then try to pack a 10-token prompt.
    // Expected: prefill clamps to 5 tokens (the remaining capacity).
    var pool = try session_mod.SessionPool.init(std.testing.allocator, 6, 512);
    defer pool.deinit();

    var bb = try BatchBuilder.init(std.testing.allocator, 10, 6);
    defer bb.deinit(std.testing.allocator);

    for (0..5) |i| {
        const d = pool.acquire().?;
        d.seq_id = @intCast(i);
        d.n_past = 0;
        d.pending_token = @intCast(i + 1);
        try bb.appendDecodeFrontierToken(d);
    }

    const p = pool.acquire().?;
    p.seq_id = 99;
    for (0..10) |i| p.tokens[i] = @intCast(i + 1000);
    p.n_tokens = 10;
    p.n_past = 0;

    const added = try bb.addPrefillChunk(p, 256);
    try std.testing.expectEqual(@as(u32, 5), added);
    try std.testing.expectEqual(@as(u32, 10), bb.nTokens());

    // Prefill did NOT complete the prompt (p.n_past + added = 5 < p.n_tokens = 10),
    // so its logit_index should be -1 (no logits emitted for non-final chunks).
    try std.testing.expectEqual(@as(i32, -1), bb.entries[5].logit_index);
}

test "BatchBuilder.appendDecodeFrontierToken distinguishes token capacity from entry capacity" {
    var pool = try session_mod.SessionPool.init(std.testing.allocator, 6, 256);
    defer pool.deinit();

    var token_cap = try BatchBuilder.init(std.testing.allocator, 2, 4);
    defer token_cap.deinit(std.testing.allocator);

    const s1 = pool.acquire().?;
    s1.seq_id = 0;
    const s2 = pool.acquire().?;
    s2.seq_id = 1;
    const s3 = pool.acquire().?;
    s3.seq_id = 2;

    try token_cap.appendDecodeFrontierToken(s1);
    try token_cap.appendDecodeFrontierToken(s2);
    try std.testing.expectError(
        error.BatchTokenCapacityReached,
        token_cap.appendDecodeFrontierToken(s3),
    );

    var entry_cap = try BatchBuilder.init(std.testing.allocator, 8, 2);
    defer entry_cap.deinit(std.testing.allocator);

    const s4 = pool.acquire().?;
    s4.seq_id = 3;
    const s5 = pool.acquire().?;
    s5.seq_id = 4;
    const s6 = pool.acquire().?;
    s6.seq_id = 5;

    try entry_cap.appendDecodeFrontierToken(s4);
    try entry_cap.appendDecodeFrontierToken(s5);
    try std.testing.expectError(
        error.BatchEntryCapacityReached,
        entry_cap.appendDecodeFrontierToken(s6),
    );
}
