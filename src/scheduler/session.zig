// session.zig — Session struct + state machine.
//
// All storage is OWNED BY A SESSION POOL, not heap-allocated per-session.
// This enforces "no hot alloc" at the type level: you can't create a Session
// except by pulling a pre-allocated slot out of the pool.
//
// State machine (see exp 29 PLAN.md):
//   INACTIVE → QUEUED → PROCESSING_PROMPT → GENERATING → IDLE
//                                                          ↓
//                                                       SPILLING → SPILLED
//                                                                    ↓
//                                                                  LOADING → IDLE/GENERATING
//
// Phase 2 scope: we implement the in-memory states (INACTIVE → GENERATING → IDLE).
// SPILLING / SPILLED / LOADING will be added in phase 2c via the spill worker.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

pub const LlamaToken = c.llama_token;
/// Backend residency handle for one live sequence/trajectory inside the
/// engine's KV / state memory. In the current ggml backend this is backed by
/// llama.cpp's `llama_seq_id`, but the scheduler-level concept is "which
/// resident track in backend memory currently owns this session's live state",
/// not "which llama-specific integer is this".
pub const BackendResidencyId = c.llama_seq_id;
/// Compatibility alias for existing ggml/llama-specific call sites.
pub const LlamaSeqId = BackendResidencyId;

pub const SessionId = u64;

pub const SessionState = enum {
    inactive, // free slot in the pool
    queued, // waiting for scheduler to pick up
    processing_prompt, // mid-prefill, may span multiple batches
    generating, // prompt resident + decode frontier installed; ready for steady-state frontier steps
    idle, // still alive but no pending work (e.g., waiting for tool result)
    spilling, // phase 2c: KV being dumped to disk (async)
    spilled, // phase 2c: KV on disk, backend residency freed
    loading, // phase 2c: reading KV back from disk
};

/// One session in the pool. This models the CURRENT autoregressive text lane's
/// scheduler state, not a universal "all generative workloads" object.
/// All buffers here are slices into the pool's arena, sized at pool
/// construction time. No per-session heap alloc.
pub const Session = struct {
    /// Stable scheduler-owned identity for this logical session. This stays
    /// with the session across spill/reload and is what serve/scheduler use to
    /// look it up.
    id: SessionId,
    /// Backend residency handle for this session's CURRENT live state in the
    /// engine. `-1` means the session is not resident right now (fresh,
    /// spilled, or not yet reloaded). The handle may change over time; `id`
    /// does not. Deliberately not called `kv_cache_id`: in the current ggml
    /// backend it is used not only for KV residency, but also for residency
    /// copy/remove, per-sequence state save/load, and other backend-scoped
    /// operations.
    seq_id: BackendResidencyId,
    /// Lifecycle state of the logical session, not of the backend handle.
    state: SessionState,

    /// Full token sequence for this session (prompt + decoded tokens so far).
    /// Storage: slice into the pool's token arena.
    tokens: []LlamaToken,
    /// Number of valid tokens in `tokens` (tokens[0..n_tokens] is the history).
    n_tokens: u32,
    /// Number of tokens actually present in llama's KV cache for this session.
    /// For RESIDENT state, == n_tokens. For spilled/loading, may differ.
    n_past: u32,

    /// Generic lifecycle/access timestamp in monotonic ns. Used for LRU
    /// eviction and residency decisions; not specific to autoregressive text.
    last_access_ns: i64,

    /// Autoregressive-only decode frontier: the single token that will be
    /// consumed on the next decode step. A diffusion lane would not use this
    /// field shape at all; it would track a latent+timestep frontier instead.
    pending_token: LlamaToken,

    /// Fixed-size buffer for the spill file path (e.g., "/tmp/zagent_s42.bin").
    /// Populated when state == .spilled. Zero-valid-length when resident.
    spill_path_buf: [256]u8,
    spill_path_len: u32,

    pub fn reset(self: *Session, new_id: SessionId, tokens_buf: []LlamaToken) void {
        self.id = new_id;
        self.seq_id = -1;
        self.state = .queued;
        self.tokens = tokens_buf;
        self.n_tokens = 0;
        self.n_past = 0;
        self.last_access_ns = @intCast(std.time.nanoTimestamp());
        self.pending_token = 0;
        self.spill_path_len = 0;
    }

    pub fn touch(self: *Session) void {
        self.last_access_ns = @intCast(std.time.nanoTimestamp());
    }

    /// Returns the valid portion of the spill path buffer as a slice.
    pub fn spillPath(self: *const Session) []const u8 {
        return self.spill_path_buf[0..self.spill_path_len];
    }

    /// Write a spill path into the buffer (asserts fits). Returns the slice.
    pub fn setSpillPath(self: *Session, path: []const u8) !void {
        if (path.len >= self.spill_path_buf.len) return error.PathTooLong;
        @memcpy(self.spill_path_buf[0..path.len], path);
        self.spill_path_buf[path.len] = 0; // null-terminated for C APIs
        self.spill_path_len = @intCast(path.len);
    }
};

/// Pool that owns all session storage. Allocate ONCE at scheduler init,
/// then create/destroy sessions by reusing slots.
pub const SessionPool = struct {
    alloc: std.mem.Allocator,
    sessions: []Session,
    /// Per-session token arena: sessions[i].tokens points into tokens_arena[i * max_tokens_per_session ..].
    tokens_arena: []LlamaToken,
    max_sessions: u32,
    max_tokens_per_session: u32,
    /// LRU doubly-linked list indices. For simplicity, we use a pair of sentinel
    /// values + next/prev indices. Not implemented in Phase 2a MVP — linear scan
    /// is fine up to 100 sessions.
    next_id_counter: SessionId,

    pub fn init(
        alloc: std.mem.Allocator,
        max_sessions: u32,
        max_tokens_per_session: u32,
    ) !SessionPool {
        const sessions = try alloc.alloc(Session, max_sessions);
        errdefer alloc.free(sessions);

        const arena_bytes: usize = @as(usize, max_sessions) * @as(usize, max_tokens_per_session);
        const tokens_arena = try alloc.alloc(LlamaToken, arena_bytes);
        errdefer alloc.free(tokens_arena);

        // Initialize all slots as INACTIVE with their pre-sliced token buffer
        var i: u32 = 0;
        while (i < max_sessions) : (i += 1) {
            const start = @as(usize, i) * @as(usize, max_tokens_per_session);
            const end = start + max_tokens_per_session;
            sessions[i] = .{
                .id = 0,
                .seq_id = -1,
                .state = .inactive,
                .tokens = tokens_arena[start..end],
                .n_tokens = 0,
                .n_past = 0,
                .last_access_ns = 0,
                .pending_token = 0,
                .spill_path_buf = undefined,
                .spill_path_len = 0,
            };
        }

        return .{
            .alloc = alloc,
            .sessions = sessions,
            .tokens_arena = tokens_arena,
            .max_sessions = max_sessions,
            .max_tokens_per_session = max_tokens_per_session,
            .next_id_counter = 1,
        };
    }

    pub fn deinit(self: *SessionPool) void {
        self.alloc.free(self.tokens_arena);
        self.alloc.free(self.sessions);
    }

    /// Acquire an INACTIVE slot. Returns null if pool is full.
    /// NO ALLOCATION — just scans for a free slot.
    pub fn acquire(self: *SessionPool) ?*Session {
        for (self.sessions) |*s| {
            if (s.state == .inactive) {
                const new_id = self.next_id_counter;
                self.next_id_counter += 1;
                s.reset(new_id, s.tokens); // reuse pre-sliced buffer
                return s;
            }
        }
        return null;
    }

    /// Release a slot back to INACTIVE.
    pub fn release(self: *SessionPool, s: *Session) void {
        _ = self;
        s.state = .inactive;
        s.seq_id = -1;
        s.n_tokens = 0;
        s.n_past = 0;
    }

    pub fn lookup(self: *SessionPool, id: SessionId) ?*Session {
        for (self.sessions) |*s| {
            if (s.state != .inactive and s.id == id) return s;
        }
        return null;
    }

    /// Find the LRU session in `states` (e.g., .{.idle, .generating}).
    /// Returns null if no session matches.
    pub fn findLru(self: *SessionPool, states: []const SessionState) ?*Session {
        var best: ?*Session = null;
        var oldest: i64 = std.math.maxInt(i64);
        for (self.sessions) |*s| {
            var match = false;
            for (states) |st| {
                if (s.state == st) {
                    match = true;
                    break;
                }
            }
            if (match and s.last_access_ns < oldest) {
                oldest = s.last_access_ns;
                best = s;
            }
        }
        return best;
    }

    /// Count sessions in a specific state.
    pub fn countState(self: *SessionPool, state: SessionState) u32 {
        var n: u32 = 0;
        for (self.sessions) |*s| if (s.state == state) {
            n += 1;
        };
        return n;
    }
};

// ============================================================
// Tests
// ============================================================

test "SessionPool acquire/release cycles without heap alloc" {
    const engine_mod = @import("engine");
    var guard = engine_mod.AllocGuard.init(std.testing.allocator);
    const a = guard.allocator();

    var pool = try SessionPool.init(a, 4, 256);
    defer pool.deinit();

    // Init is allowed to alloc (startup). Record baseline.
    const baseline = guard.stats();

    // Acquire 4 sessions — no alloc should happen.
    const s1 = pool.acquire() orelse return error.PoolFull;
    const s2 = pool.acquire() orelse return error.PoolFull;
    const s3 = pool.acquire() orelse return error.PoolFull;
    const s4 = pool.acquire() orelse return error.PoolFull;
    try std.testing.expectEqual(baseline.alloc_count, guard.stats().alloc_count);

    // 5th acquire fails (full), still no alloc.
    try std.testing.expect(pool.acquire() == null);
    try std.testing.expectEqual(baseline.alloc_count, guard.stats().alloc_count);

    // IDs are unique and increasing
    try std.testing.expectEqual(@as(SessionId, 1), s1.id);
    try std.testing.expectEqual(@as(SessionId, 2), s2.id);
    try std.testing.expectEqual(@as(SessionId, 3), s3.id);
    try std.testing.expectEqual(@as(SessionId, 4), s4.id);

    // Release and re-acquire — no alloc
    pool.release(s2);
    try std.testing.expectEqual(baseline.alloc_count, guard.stats().alloc_count);

    const s5 = pool.acquire() orelse return error.PoolFull;
    try std.testing.expectEqual(@as(SessionId, 5), s5.id);
    try std.testing.expectEqual(baseline.alloc_count, guard.stats().alloc_count);
}

test "SessionPool lookup by id" {
    var pool = try SessionPool.init(std.testing.allocator, 4, 256);
    defer pool.deinit();

    const s1 = pool.acquire().?;
    const s2 = pool.acquire().?;

    try std.testing.expectEqual(@as(?*Session, s1), pool.lookup(s1.id));
    try std.testing.expectEqual(@as(?*Session, s2), pool.lookup(s2.id));
    try std.testing.expectEqual(@as(?*Session, null), pool.lookup(999));
}

test "SessionPool findLru picks oldest last_access" {
    var pool = try SessionPool.init(std.testing.allocator, 4, 256);
    defer pool.deinit();

    const s1 = pool.acquire().?;
    s1.state = .idle;
    s1.last_access_ns = 1000;

    const s2 = pool.acquire().?;
    s2.state = .idle;
    s2.last_access_ns = 500; // oldest

    const s3 = pool.acquire().?;
    s3.state = .generating;
    s3.last_access_ns = 100; // oldest but wrong state

    const lru = pool.findLru(&.{.idle}).?;
    try std.testing.expectEqual(@as(*Session, s2), lru);
}
