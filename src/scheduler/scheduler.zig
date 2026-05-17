// scheduler.zig — Single-threaded scheduler loop (Phase 2 MVP).
//
// Responsibilities:
//   1. Own the Engine + SessionPool + BatchBuilder (no per-tick alloc)
//   2. Each tick: drain pending tasks, build batch, llama_decode, process results
//   3. Dispatch decoded tokens back to per-session callbacks
//   4. Handle state transitions: queued → processing_prompt → generating → idle
//
// Phase 2a MVP scope:
//   ✓ Continuous batching (decode + prefill chunks mixed)
//   ✓ Prefill chunking (prevents starvation of decoders)
//   ✓ Greedy sampling per session
//   ✓ Rollout API: create 1 parent + N-1 seq_cp forks
//   ✗ Async spill worker — phase 2b
//   ✗ Task queue from external threads — phase 2b
//   ✗ Multi-threaded — phase 2c (HTTP workers)

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const session_mod = @import("session.zig");
const batch_builder_mod = @import("batch_builder.zig");
pub const spill_worker_mod = @import("spill_worker.zig");
pub const tool_detect = @import("tool_detect.zig");
pub const ToolCallBuffer = tool_detect.ToolCallBuffer;
pub const template_cache = @import("template_cache.zig");
pub const prefix_retention = @import("prefix_retention.zig");
pub const TemplateCache = template_cache.TemplateCache;
// Short aliases — `scheduler_mod.RetainLedger` / `.RetainGuard`.
// The full namespace `scheduler_mod.prefix_retention.*` stays available
// via the re-export on line 28 (used by serve.zig call-sites + the
// serve_state_machine adapter shims).
pub const RetainLedger = prefix_retention.RetainLedger;
pub const RetainGuard = prefix_retention.RetainGuard;

// Paged KV / cascade attention / ragged batch primitives (FlashInfer schema).
// Pure bookkeeping + numerics; no llama.cpp or Metal dependency. Exposed here
// so downstream code (serve.zig, batch_builder.zig) can opt into paged layout
// without taking a direct dependency on the concrete file paths.
pub const paged_kv = @import("paged_kv.zig");
pub const cascade_attention = @import("cascade_attention.zig");
pub const ragged_batch = @import("ragged_batch.zig");
pub const paged_kv_adapter = @import("paged_kv_adapter.zig");
pub const llama_paged_backend = @import("llama_paged_backend.zig");
pub const paged_kv_admission = @import("paged_kv_admission.zig");
// Named imports — wired via build.zig as `boundaries` /
// `session_handle`. Kept named (not relative) so Wave 6.C5's
// `src/http/pipeline.zig` can also pull them into the same compile
// without triggering Zig 0.15's "file in two modules" rule. See
// build.zig `buildArrowChainDeps` + the scheduler_mod wiring below.
pub const boundaries = @import("boundaries");
pub const EffectivePrefix = boundaries.EffectivePrefix;
pub const PromptBoundary = boundaries.PromptBoundary;
pub const session_handle_mod = @import("session_handle");
pub const SessionHandle = session_handle_mod.Handle(Scheduler);
pub const INVALID_SESSION: session_mod.SessionId = session_handle_mod.INVALID;
pub const live_handles_mod = @import("live_handles.zig");
pub const LiveHandles = live_handles_mod.LiveHandles;
pub const PagePool = paged_kv.PagePool;
pub const PageTable = paged_kv.PageTable;
pub const RaggedBatch = ragged_batch.RaggedBatch;
pub const PagedKvAdapter = paged_kv_adapter.PagedKvAdapter;
pub const PagedAdmission = paged_kv_admission.PagedAdmission;
pub const AdmissionDecision = paged_kv_admission.AdmissionDecision;
pub const AdmissionReason = paged_kv_admission.AdmissionReason;

pub const Engine = engine_mod.Engine;
pub const Session = session_mod.Session;
pub const SessionPool = session_mod.SessionPool;
pub const SessionState = session_mod.SessionState;
pub const SessionId = session_mod.SessionId;
pub const BackendResidencyId = session_mod.BackendResidencyId;
pub const BatchBuilder = batch_builder_mod.BatchBuilder;
/// Re-export so serve.zig can name the per-entry payload of a
/// `GenerationStepBatchResult` without taking a direct dependency on the
/// batch_builder module path. Same namespacing rule as `BatchBuilder`.
pub const BatchEntry = batch_builder_mod.Entry;
pub const LlamaToken = session_mod.LlamaToken;
/// Compatibility alias for existing ggml/llama-specific call sites.
pub const LlamaSeqId = session_mod.LlamaSeqId;

pub const SchedulerConfig = struct {
    max_sessions: u32 = 16,
    /// Max sessions that can be RESIDENT (have a live backend residency
    /// handle) simultaneously. In the current ggml backend this maps to
    /// llama.cpp `seq_id`s and therefore must be <= engine.cfg.n_seq_max.
    /// When exceeded, the oldest IDLE session is spilled to disk.
    max_resident: u32 = 8,
    max_tokens_per_session: u32 = 2048,
    max_batch_tokens: u32 = 512,
    prefill_chunk_size: u32 = 256,
    /// Directory for spill files. Created if it doesn't exist.
    spill_dir: []const u8 = "/tmp/zagent_spill",
    /// Size of pre-allocated scratch buffer for llama_state_seq_get/set_data.
    /// Must be >= worst-case session state size (roughly n_ctx_per_seq * kv_bytes_per_tok).
    /// For Qwen-1.5B at 1024 tokens that's ~28 MB, so 64 MB is safe margin.
    state_scratch_bytes: usize = 64 * 1024 * 1024,
    /// Number of seq_ids to RESERVE at the start of the range for the
    /// template-cache namespace. Session seq_id allocation skips
    /// 0..reserved_seqs-1 so sessions never collide with template slots.
    /// This is a namespace reservation, not a survival guarantee:
    /// template retention is enforced separately by the prefix-retention
    /// ledger when that ledger is wired in.
    reserved_seqs: u32 = 0,
};

pub const SpillWorker = spill_worker_mod.SpillWorker;

pub const BatchFormationStopReason = enum {
    none,
    batch_token_capacity,
    batch_entry_capacity,
};

pub const BatchFormationWitness = struct {
    /// How many session ids the caller asked us to consider for this batch.
    candidate_sessions: u32,
    /// How many candidate ids this pass actually inspected before it either
    /// exhausted the candidate list or hit a physical batch boundary.
    examined_candidates: u32 = 0,
    /// How many candidate sessions actually got one frontier token packed into
    /// this llama_batch before capacity ran out.
    packed_sessions: u32,
    /// How many inspected candidates were skipped because they were not yet in
    /// decode-ready state (`.generating`) at this moment.
    skipped_not_decode_ready: u32 = 0,
    /// Total token entries physically packed into the batch. For the current
    /// decode-frontier path this equals `packed_sessions`; for mixed decode +
    /// prefill paths it can be larger.
    packed_tokens: u32,
    /// Whether we stopped early because a physical batch boundary was reached,
    /// leaving at least one candidate session unpacked for a later pass.
    batch_truncated: bool = false,
    /// Index in the caller-provided candidate array of the first candidate we
    /// could not pack due to a batch boundary.
    first_unpacked_candidate_index: ?u32 = null,
    /// Which physical boundary stopped batch formation, if any.
    stop_reason: BatchFormationStopReason = .none,
    /// True when this batch contains only one-token decode frontier entries,
    /// with no prompt-prefill chunks mixed in.
    decode_frontier_only: bool = true,
    /// Host CPU ns spent inside the `llama_decode()` call itself. Does NOT
    /// include batch-formation CPU cost (that's the caller's loop_iter
    /// budget). On Metal this number is typically small because the CPU
    /// submits and returns while the GPU continues; first CPU read of the
    /// logits (the next sampler call) is where the barrier lands. Surface
    /// both numbers in `/metrics/decode_probe` so the two costs can be
    /// attributed independently (see
    /// docs/decode_probe_plan_research_2026_04_19.md §6).
    llama_decode_ns: u64 = 0,
};

pub const PrefixResidencyWitness = struct {
    session_id: SessionId,
    resident: bool,
    backend_residency_id: BackendResidencyId,
    n_past: u32,
};

pub const GenerationStepBatchResult = struct {
    /// One entry per session frontier that was packed into the shared
    /// llama_batch. Each entry points back to the originating session.
    entries: []const batch_builder_mod.Entry,
    /// Observable formation facts about this one shared batch.
    witness: BatchFormationWitness,
};

pub const PrefillPreparationResult = struct {
    session_id: SessionId,
    final_logit_index: i32,
    n_chunks: u32,
    total_prefilled_tokens: u32,
};

pub const PromptResidencyChunkProgress = struct {
    session_id: SessionId,
    tokens_prefilled: u32,
    completed: bool,
    final_logit_index: ?i32 = null,
};

pub const Scheduler = struct {
    alloc: std.mem.Allocator,
    engine: *Engine,
    pool: SessionPool,
    batch: BatchBuilder,
    cfg: SchedulerConfig,

    /// Pre-allocated scratch for SYNC state serialization.
    /// Used by the sync path and by loadSession (reload is always sync).
    state_scratch: []u8,
    /// Pre-allocated scratch for loadSeqState metadata tokens.
    tokens_scratch: []LlamaToken,
    /// Bitmap of which backend residency handles (0..max_resident) are
    /// currently in use.
    resident_handle_in_use: []bool,

    /// Async spill worker (optional). If non-null, spillSession uses async
    /// path: get_data on scheduler thread → submit write job to worker.
    spill_worker: ?SpillWorker,

    /// Metrics
    n_spills: u64 = 0,
    n_reloads: u64 = 0,
    bytes_spilled: u64 = 0,
    bytes_reloaded: u64 = 0,

    /// Per-session callback hook for decoded tokens. Phase 2a MVP: a single
    /// global callback; phase 2b will be per-session via task queue.
    on_token: ?*const fn (session: *Session, tok: LlamaToken, ctx: *anyopaque) void = null,
    on_token_ctx: *anyopaque = undefined,

    /// Optional serve-time Resource Algebra admission gate. Null by default
    /// (current behaviour); when set, serve consults it before createSession.
    /// Owned by the scheduler: we call destroy() on deinit if set.
    /// Does NOT participate in the hot-path tick loop.
    admission: ?*paged_kv_admission.PagedAdmission = null,

    /// Debug-only set of live SessionHandle ids. Populated by
    /// `acquireSession*` and drained by `destroySession`. Asserts
    /// empty at `deinit` time to catch the "acquire without destroy"
    /// leak class (axis D, bug class 3). In release builds the field
    /// is zero-sized and all ops compile to nothing — see
    /// live_handles.zig for the compile-time gating.
    live_handles: LiveHandles = .{},

    pub fn init(alloc: std.mem.Allocator, engine: *Engine, cfg: SchedulerConfig) !Scheduler {
        const pool = try SessionPool.init(alloc, cfg.max_sessions, cfg.max_tokens_per_session);
        errdefer {
            var p = pool;
            p.deinit();
        }
        // U2: 2× max_sessions so a session contributing BOTH a decode
        // frontier entry AND a prefill-chunk entry in the same mixed-batch
        // tick doesn't exhaust the entry array before the token budget.
        // See docs/u2_batch_capacity_research_2026_04_19.md §1.1.
        const max_batch_entries: u32 = cfg.max_sessions * 2;
        const batch = try BatchBuilder.init(alloc, cfg.max_batch_tokens, max_batch_entries);
        errdefer {
            var b = batch;
            b.deinit(alloc);
        }

        const state_scratch = try alloc.alloc(u8, cfg.state_scratch_bytes);
        errdefer alloc.free(state_scratch);

        const tokens_scratch = try alloc.alloc(LlamaToken, cfg.max_tokens_per_session);
        errdefer alloc.free(tokens_scratch);

        const resident_handle_in_use = try alloc.alloc(bool, cfg.max_resident);
        errdefer alloc.free(resident_handle_in_use);
        @memset(resident_handle_in_use, false);

        // Create spill dir (best effort — llama.cpp mkdir isn't exposed,
        // we use std.fs)
        std.fs.cwd().makePath(cfg.spill_dir) catch {};

        // Async spill worker — DISABLED pending investigation.
        // Isolated tests pass (test-spill-worker) but integration with
        // llama.cpp Metal context + scheduler tick loop hangs.
        // Hypothesis: Metal context synchronization conflict between
        // scheduler thread (llama_decode) and getSeqStateData.
        // Using sync spill path (p99 ~130ms, correct).
        // TODO: investigate by adding getSeqStateData timing + Metal profiler.
        const spill_worker: ?SpillWorker = null;

        return .{
            .alloc = alloc,
            .engine = engine,
            .pool = pool,
            .batch = batch,
            .cfg = cfg,
            .state_scratch = state_scratch,
            .tokens_scratch = tokens_scratch,
            .resident_handle_in_use = resident_handle_in_use,
            .spill_worker = spill_worker,
        };
    }

    pub fn deinit(self: *Scheduler) void {
        if (self.admission) |a| a.destroy();
        if (self.spill_worker) |*w| w.deinit();
        self.alloc.free(self.resident_handle_in_use);
        self.alloc.free(self.tokens_scratch);
        self.alloc.free(self.state_scratch);
        self.batch.deinit(self.alloc);
        self.pool.deinit();

        // Axis D / bug class 3: every acquired handle must have been
        // destroyed. Panic with the leaked ids if not. No-op on
        // release builds (live_handles.zig gates on runtime_safety).
        self.live_handles.assertEmpty();
        self.live_handles.deinit(self.alloc);
    }

    /// Install a page-budget admission policy. Serve calls this at startup
    /// when --admission-policy page-budget is set. Idempotent: calling
    /// twice destroys the prior admission and installs the new one.
    /// Does NOT modify the hot-path tick loop; callers consult
    /// `self.admission` directly before createSession.
    pub fn setAdmissionPolicy(
        self: *Scheduler,
        cfg: paged_kv_admission.AdmissionConfig,
    ) !void {
        if (self.admission) |prev| prev.destroy();
        self.admission = try paged_kv_admission.PagedAdmission.create(self.alloc, cfg);
    }

    /// Populate `out` with one RaggedBatch entry per GENERATING session:
    /// n_query_tokens=1 (the pending token), n_kv_prior=session.n_past,
    /// kind=.decode. In the ragged-batch schema that means "one decode
    /// frontier token for this resident request". This is the
    /// live-observability view of "what a decode-frontier batch would pack
    /// into llama_batch right now." Wraps
    /// `ragged_batch.RaggedBatch.append` so it shares the same schema with
    /// offline consumers. Caller provides `out` with enough capacity.
    pub fn snapshotGeneratingAsRagged(self: *Scheduler, out: *RaggedBatch) !void {
        out.reset();
        for (self.pool.sessions) |*s| {
            if (s.state != .generating) continue;
            const tok_arr = [_]i32{s.pending_token};
            try out.append(.{
                .request_slot = @intCast(s.id),
                .n_query_tokens = 1,
                .n_kv_prior = s.n_past,
                .kind = .decode,
            }, &tok_arr);
        }
    }

    // ============ backend residency handle management ============

    /// Claim a free seq_id from the active pool. If none available, spill
    /// the LRU idle session to free one up. Returns -1 if no session can
    /// be spilled either.
    ///
    /// Session seq_ids skip the first `cfg.reserved_seqs` indices which are
    /// reserved for template-cache slots. Without this, serve.zig's prefix
    /// cache would collide: scheduler allocates seq=0 for a session while
    /// template cache already owns seq=0 for the system prompt template,
    /// resulting in "Prefill failed" on the second request.
    fn acquireSeqId(self: *Scheduler, exclude_session: ?*Session) !LlamaSeqId {
        const start: usize = @intCast(self.cfg.reserved_seqs);
        // Find a free seq_id slot beyond the reserved template range.
        for (self.resident_handle_in_use[start..], start..) |used, i| {
            if (!used) {
                self.resident_handle_in_use[i] = true;
                return @intCast(i);
            }
        }
        // All seq_ids in use — need to spill LRU idle/generating session
        const victim = self.pickVictim(exclude_session) orelse return error.NoVictim;
        try self.spillSession(victim);
        // After spill, victim's seq_id should be free
        std.debug.assert(victim.seq_id == -1);
        // Find the freed slot (also beyond reserved range)
        for (self.resident_handle_in_use[start..], start..) |used, i| {
            if (!used) {
                self.resident_handle_in_use[i] = true;
                return @intCast(i);
            }
        }
        return error.NoVictim;
    }

    fn releaseSeqId(self: *Scheduler, seq_id: LlamaSeqId) void {
        if (seq_id < 0) return;
        const idx: usize = @intCast(seq_id);
        if (idx < self.resident_handle_in_use.len) self.resident_handle_in_use[idx] = false;
    }

    /// Pick the LRU session to evict: prefer .idle, then .generating.
    /// Never pick the one in `exclude`.
    fn pickVictim(self: *Scheduler, exclude: ?*Session) ?*Session {
        var best: ?*Session = null;
        var oldest: i64 = std.math.maxInt(i64);
        // First pass: idle only (skip .spilling — can't spill twice)
        for (self.pool.sessions) |*s| {
            if (exclude != null and exclude.? == s) continue;
            if (s.state != .idle or s.seq_id < 0) continue;
            if (s.last_access_ns < oldest) {
                oldest = s.last_access_ns;
                best = s;
            }
        }
        if (best != null) return best;
        // Second pass: generating (worse — user may be waiting)
        oldest = std.math.maxInt(i64);
        for (self.pool.sessions) |*s| {
            if (exclude != null and exclude.? == s) continue;
            if (s.state != .generating or s.seq_id < 0) continue;
            if (s.last_access_ns < oldest) {
                oldest = s.last_access_ns;
                best = s;
            }
        }
        return best;
    }

    // ============ Spill / Reload ============

    /// Serialize a session's KV state to disk and release its seq_id.
    /// Synchronous: get_data + write_file + seq_rm. In Phase 2c this will
    /// become get_data (sync) + async disk write.
    /// Spill a session's KV to disk.
    /// If async worker is available: get_data (sync) → submit write job (async).
    /// Otherwise: get_data + write (all sync, blocks scheduler).
    pub fn spillSession(self: *Scheduler, s: *Session) !void {
        if (s.seq_id < 0) return;
        const seq_id = s.seq_id;

        // Format path first (no alloc — fixed buffer in Session)
        var path_buf: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/zagent_s{d}.bin", .{ self.cfg.spill_dir, s.id });
        try s.setSpillPath(path);

        if (self.spill_worker) |*worker| {
            // === ASYNC PATH ===
            const scratch = worker.reserveScratch() orelse {
                // All scratch slots busy — fall back to sync
                return self.spillSessionSync(s, seq_id, path);
            };

            const needed = self.engine.getSeqStateSize(seq_id);
            if (needed > worker.slot_bytes) {
                worker.releaseScratch(scratch.idx);
                return self.spillSessionSync(s, seq_id, path);
            }

            // get_data: sync on scheduler thread (fast: GPU sync + memcpy)
            const got = self.engine.getSeqStateData(seq_id, scratch.buf[0..needed]);
            if (got == 0) {
                worker.releaseScratch(scratch.idx);
                return error.StateSaveFailed;
            }

            // Free KV immediately (this is the point: don't wait for disk)
            _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), seq_id, -1, -1);
            self.releaseSeqId(seq_id);
            s.seq_id = -1;
            s.state = .spilling; // not SPILLED yet — write in flight

            // Submit async write job
            var job: spill_worker_mod.SpillJob = .{
                .session_id = s.id,
                .slot_idx = scratch.idx,
                .n_bytes = got,
                .path = undefined,
                .path_len = @intCast(path.len),
            };
            @memcpy(job.path[0..path.len], path);
            worker.submit(job);

            // Stay in .spilling (NOT .spilled) — the file doesn't exist yet.
            // loadSession checks for .spilling and waits for file to appear.
            // Worker has no callback mechanism yet, so we rely on file existence.

            self.n_spills += 1;
            self.bytes_spilled += got;
        } else {
            // === SYNC PATH (Phase 2b fallback) ===
            return self.spillSessionSync(s, seq_id, path);
        }
    }

    fn spillSessionSync(self: *Scheduler, s: *Session, seq_id: LlamaSeqId, path: []const u8) !void {
        const needed = self.engine.getSeqStateSize(seq_id);
        if (needed > self.state_scratch.len) return error.ScratchTooSmall;

        const got = self.engine.getSeqStateData(seq_id, self.state_scratch[0..needed]);
        if (got == 0) return error.StateSaveFailed;

        const f = try std.fs.cwd().createFile(path, .{ .truncate = true });
        defer f.close();
        try f.writeAll(self.state_scratch[0..got]);

        _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), seq_id, -1, -1);
        self.releaseSeqId(seq_id);
        s.seq_id = -1;
        s.state = .spilled;
        s.touch();

        self.n_spills += 1;
        self.bytes_spilled += got;
    }

    /// Load a spilled session back into llama.cpp memory, assigning a
    /// fresh seq_id (which may trigger cascade spill).
    pub fn loadSession(self: *Scheduler, s: *Session) !void {
        // Handle .spilling: async write may still be in flight.
        // Wait for the file to exist (worker writes it, then releases scratch).
        if (s.state == .spilling) {
            const path = s.spillPath();
            var attempts: u32 = 0;
            while (attempts < 2000) : (attempts += 1) { // max ~200 ms wait
                if (std.fs.cwd().access(path, .{})) |_| {
                    s.state = .spilled;
                    break;
                } else |_| {
                    std.Thread.sleep(100_000); // 100 us
                }
            }
            if (s.state != .spilled) return error.SpillStillInFlight;
        }
        if (s.state != .spilled) return;
        std.debug.assert(s.spill_path_len > 0);

        const new_seq = try self.acquireSeqId(s);
        s.seq_id = new_seq;
        s.state = .loading;
        errdefer {
            self.releaseSeqId(new_seq);
            s.seq_id = -1;
            s.state = .spilled;
        }

        // Read the whole file into scratch
        const path = s.spillPath();
        const f = try std.fs.cwd().openFile(path, .{});
        defer f.close();
        const stat = try f.stat();
        const file_size: usize = @intCast(stat.size);
        if (file_size > self.state_scratch.len) return error.ScratchTooSmall;

        const n_read = try f.readAll(self.state_scratch[0..file_size]);
        std.debug.assert(n_read == file_size);

        // Ask llama.cpp to restore the state into the new seq_id
        const consumed = self.engine.setSeqStateData(new_seq, self.state_scratch[0..file_size]);
        if (consumed == 0) return error.StateLoadFailed;

        // IMPORTANT: use seqPosMax to get the ACTUAL position after restore,
        // not n_tokens or n_loaded. The saved state may contain more positions
        // than the metadata token count (if decode steps happened before save).
        // See INSIGHTS.md "loadSeqState pos_max off-by-one" for full analysis.
        const actual_n_past = self.engine.seqPosMax(new_seq) + 1;
        s.n_past = @intCast(actual_n_past);

        // Delete the spill file (transient cache)
        std.fs.cwd().deleteFile(path) catch {};

        s.spill_path_len = 0;
        s.state = .generating; // ready for decode
        s.touch();

        self.n_reloads += 1;
        self.bytes_reloaded += file_size;
    }

    /// Ensure this logical session currently has live backend state attached.
    /// In the current ggml path that means it has a resident `seq_id`; if the
    /// session was spilled, reload its KV/state first.
    pub fn ensureBackendResident(self: *Scheduler, id: SessionId) !*Session {
        const s = self.pool.lookup(id) orelse return error.SessionNotFound;
        if (s.state == .spilled or s.state == .spilling) {
            try self.loadSession(s);
        }
        s.touch();
        return s;
    }

    /// Compatibility wrapper for older call sites. Prefer
    /// `ensureBackendResident` in new code because "resident" is about backend
    /// state, not just logical session existence.
    pub fn ensureResident(self: *Scheduler, id: SessionId) !*Session {
        return self.ensureBackendResident(id);
    }

    pub fn session(self: *Scheduler, id: SessionId) ?*Session {
        return self.pool.lookup(id);
    }

    pub fn prefixResidency(self: *Scheduler, id: SessionId) !PrefixResidencyWitness {
        const s = self.pool.lookup(id) orelse return error.SessionNotFound;
        return .{
            .session_id = s.id,
            .resident = s.seq_id >= 0,
            .backend_residency_id = s.seq_id,
            .n_past = s.n_past,
        };
    }

    // ============ Session lifecycle ============

    /// Adopt a live, already-prefilled request-shaped sequence into scheduler-owned
    /// session truth. This is the minimal merge seam for `serve`: the network shell
    /// may still do HTTP/SSE and per-request sampling, but decode batch formation and
    /// resident session state move under `SessionPool + BatchBuilder`.
    pub fn adoptGeneratingSession(
        self: *Scheduler,
        backend_residency_id: BackendResidencyId,
        tokens: []const LlamaToken,
        n_past: u32,
        pending_token: LlamaToken,
    ) !SessionId {
        if (backend_residency_id < 0) return error.InvalidSeqId;
        const seq_idx: usize = @intCast(backend_residency_id);
        if (seq_idx >= self.resident_handle_in_use.len) return error.InvalidSeqId;
        if (tokens.len > self.cfg.max_tokens_per_session) return error.PromptTooLong;
        if (n_past > tokens.len) return error.InvalidPast;
        if (self.resident_handle_in_use[seq_idx]) return error.SeqIdAlreadyInUse;

        const s = self.pool.acquire() orelse return error.PoolFull;
        errdefer self.pool.release(s);

        self.resident_handle_in_use[seq_idx] = true;
        s.seq_id = backend_residency_id;
        @memcpy(s.tokens[0..tokens.len], tokens);
        s.n_tokens = @intCast(tokens.len);
        s.n_past = n_past;
        s.pending_token = pending_token;
        s.state = .generating;
        s.touch();
        return s.id;
    }

    /// Create a new session from a token list. Copies tokens into the
    /// pre-allocated session buffer. If no free seq_id is available, spills
    /// the LRU idle session to make room. No heap alloc.
    ///
    /// The session enters PROCESSING_PROMPT state. The scheduler will pick
    /// it up on the next tick and start prefilling.
    pub fn createSession(self: *Scheduler, tokens: []const LlamaToken) !SessionId {
        if (tokens.len > self.cfg.max_tokens_per_session) return error.PromptTooLong;

        const s = self.pool.acquire() orelse return error.PoolFull;
        errdefer self.pool.release(s);

        // Acquire a seq_id (may spill LRU)
        s.seq_id = try self.acquireSeqId(s);

        // Make sure llama.cpp's memory for this seq is clean
        _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), s.seq_id, -1, -1);

        // Copy tokens into session buffer
        @memcpy(s.tokens[0..tokens.len], tokens);
        s.n_tokens = @intCast(tokens.len);
        s.n_past = 0;
        s.state = .processing_prompt;
        s.touch();
        return s.id;
    }

    /// Create a session that reuses a template's KV via seq_cp.
    /// Refinement-typed API. See docs/ARCHITECTURAL_MANIFESTO.md axis E.
    ///
    /// `prefix` carries the invariant `prefix.pos < tokens.len` — at
    /// least one suffix token remains for the first-logit decode.
    /// Construct via `EffectivePrefix.fromMatch(matched, tokens.len)`
    /// which saturates correctly. Use `EffectivePrefix.zero()` for
    /// "no cache hit, full prefill".
    ///
    /// No heap alloc. Zero-copy for the prefix part (~25 us for seq_cp).
    pub fn createSessionWithPrefixRefined(
        self: *Scheduler,
        tokens: []const LlamaToken,
        template_seq: LlamaSeqId,
        prefix: EffectivePrefix,
    ) !SessionId {
        if (tokens.len > self.cfg.max_tokens_per_session) return error.PromptTooLong;
        if (tokens.len == 0) return error.EmptyPrompt;
        // Refinement invariant check (debug-mode assert — release builds
        // trust the EffectivePrefix constructor).
        std.debug.assert(prefix.pos < tokens.len);

        const s = self.pool.acquire() orelse return error.PoolFull;
        errdefer self.pool.release(s);

        s.seq_id = try self.acquireSeqId(s);
        _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), s.seq_id, -1, -1);

        // Copy prefix KV from template (bitmap op, ~25 us).
        // llama.cpp's seq_cp asserts on partial [p0,p1) ranges when the buffer
        // has cells outside the range (see prefix_cache_bench.zig:314), so we
        // must use p1=-1 (copy all) and then TRIM positions >= prefix.pos
        // on the destination. Without the trim, the template's full length
        // leaks into the new seq and llama_decode fails (rc=-1) because
        // scheduler tries to write new KV at positions that already have
        // stale cells.
        c.llama_memory_seq_cp(
            c.llama_get_memory(self.engine.ctx),
            template_seq,
            s.seq_id,
            0,
            -1,
        );
        _ = c.llama_memory_seq_rm(
            c.llama_get_memory(self.engine.ctx),
            s.seq_id,
            @intCast(prefix.pos),
            -1,
        );

        // Copy ALL tokens into session buffer (including prefix, for spill metadata)
        @memcpy(s.tokens[0..tokens.len], tokens);
        s.n_tokens = @intCast(tokens.len);
        // Mark prefix as already in KV — only suffix needs prefill
        s.n_past = prefix.pos;
        s.state = .processing_prompt;
        s.touch();
        return s.id;
    }

    /// Legacy raw-u32 API. New code should use
    /// `createSessionWithPrefixRefined` + `EffectivePrefix.fromMatch`.
    /// This wrapper performs the saturation at the boundary.
    pub fn createSessionWithPrefix(
        self: *Scheduler,
        tokens: []const LlamaToken,
        template_seq: LlamaSeqId,
        prefix_len: u32,
    ) !SessionId {
        if (tokens.len == 0) return error.EmptyPrompt;
        const prefix = EffectivePrefix.fromMatch(prefix_len, @intCast(tokens.len));
        return self.createSessionWithPrefixRefined(tokens, template_seq, prefix);
    }

    // ------------------------------------------------------------------
    // Linear SessionHandle API — see docs/ARCHITECTURAL_MANIFESTO.md axis D.
    //
    // These wrap the raw-SessionId methods above. They return a
    // SessionHandle whose `.destroy()` nulls the id so double-destroy
    // and use-after-destroy panic instead of corrupting a re-used pool
    // slot. Raw-SessionId methods stay as the primitive for scheduler-
    // internal use (runDecodeFrontierBatch, pool introspection).
    // ------------------------------------------------------------------

    /// Acquire a session and return a capability handle. Caller owns
    /// exactly one destroy call on the handle.
    pub fn acquireSession(self: *Scheduler, tokens: []const LlamaToken) !SessionHandle {
        const id = try self.createSession(tokens);
        // Register with the leak tracker AFTER the session exists in
        // the pool. If hashmap insert OOMs we tear the session back
        // down so the pool stays consistent with the tracker (both
        // empty for this id).
        self.live_handles.acquire(self.alloc, id) catch |e| {
            self.destroySession(id);
            return e;
        };
        return SessionHandle.wrap(id, self);
    }

    /// Acquire a session that reuses a template KV. Refinement-typed
    /// prefix. Caller owns exactly one destroy call.
    pub fn acquireSessionWithPrefix(
        self: *Scheduler,
        tokens: []const LlamaToken,
        template_seq: LlamaSeqId,
        prefix: EffectivePrefix,
    ) !SessionHandle {
        const id = try self.createSessionWithPrefixRefined(tokens, template_seq, prefix);
        self.live_handles.acquire(self.alloc, id) catch |e| {
            self.destroySession(id);
            return e;
        };
        return SessionHandle.wrap(id, self);
    }

    /// Destroy a session: release its seq_id and pool slot. No alloc/free.
    pub fn destroySession(self: *Scheduler, id: SessionId) void {
        const s = self.pool.lookup(id) orelse return;
        if (s.seq_id >= 0) {
            _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), s.seq_id, -1, -1);
            self.releaseSeqId(s.seq_id);
        }
        if (s.state == .spilled and s.spill_path_len > 0) {
            std.fs.cwd().deleteFile(s.spillPath()) catch {};
        }
        self.pool.release(s);
        // Axis D bug class 3: mark id un-leaked. No-op on release and
        // on ids that were never registered (e.g. legacy direct
        // createSession + destroySession paths that bypass the
        // handle API).
        self.live_handles.release(id);
    }

    /// Advance the caller-provided decode-ready sessions by one frontier step.
    /// Physically this does four things:
    ///   1. make sure each logical session currently has backend-resident KV
    ///   2. take exactly one frontier token from each decode-ready session
    ///   3. pack those frontier tokens into one shared llama_batch
    ///   4. run one shared `llama_decode()` over that packed batch
    ///
    /// The public name stays tied to the physical batch payload
    /// ("decode frontier tokens"), not the overloaded lower
    /// `llama_decode()` API name.
    pub fn runDecodeFrontierBatch(self: *Scheduler, session_ids: []const SessionId) !GenerationStepBatchResult {
        // Delegate to the mixed-pack path with an empty prefill slice.
        // The two paths share one shared-batch + single-llama_decode spine;
        // `runDecodeFrontierBatch` is now the "pure decode frontier" special
        // case. Keeping the name preserves backward compat for tools /
        // tests that never need to mix prefill (u1 research doc §2.2).
        return self.runDecodePrefillBatch(session_ids, &.{});
    }

    /// Pack decode frontier tokens (priority 1) + prefill chunks (priority 2)
    /// into ONE shared llama_batch, run ONE `llama_decode()`, return the
    /// entries and witness.
    ///
    /// Caller supplies two slices:
    ///   - `decode_session_ids`: sessions with `.generating` state that should
    ///     contribute one decode frontier token each. Non-generating ids are
    ///     silently skipped (same semantics as `runDecodeFrontierBatch`).
    ///   - `prefill_session_ids`: sessions with `.processing_prompt` state
    ///     that should contribute a prefill chunk each, in order, until the
    ///     shared batch hits capacity. Non-prompt-processing ids are skipped.
    ///
    /// Entry ordering in the returned slice: all decode-frontier entries come
    /// first, then prefill-chunk entries. This keeps serve's post-decode
    /// sample/SSE loop shape identical for the decode phase; new post-decode
    /// code handles the prefill-chunk tail.
    ///
    /// Zero heap alloc on hot path. Uses `BatchFormationWitness`; when at
    /// least one prefill chunk is packed, `decode_frontier_only` is `false`.
    /// `stop_reason` / `batch_truncated` / `first_unpacked_candidate_index`
    /// apply to whichever pack phase hit the boundary; if decode-phase was
    /// fully packed and prefill hit the boundary, the index refers to the
    /// `prefill_session_ids` slice. See u1 research doc §2.3.
    pub fn runDecodePrefillBatch(
        self: *Scheduler,
        decode_session_ids: []const SessionId,
        prefill_session_ids: []const SessionId,
    ) !GenerationStepBatchResult {
        self.batch.reset();

        var witness: BatchFormationWitness = .{
            .candidate_sessions = @intCast(decode_session_ids.len),
            .packed_sessions = 0,
            .packed_tokens = 0,
        };

        // --- Phase 1: decode frontier tokens ---
        var decode_capped = false;
        for (decode_session_ids, 0..) |session_id, candidate_index| {
            witness.examined_candidates += 1;
            const sess = try self.ensureBackendResident(session_id);
            // `.generating` here means "already prompt-complete and already
            // primed with one decode frontier token", not just "user is
            // generating text" in the loose product sense.
            if (sess.state != .generating) {
                witness.skipped_not_decode_ready += 1;
                continue;
            }
            self.batch.appendDecodeFrontierToken(sess) catch |err| switch (err) {
                error.BatchTokenCapacityReached => {
                    witness.batch_truncated = true;
                    witness.first_unpacked_candidate_index = @intCast(candidate_index);
                    witness.stop_reason = .batch_token_capacity;
                    decode_capped = true;
                    break;
                },
                error.BatchEntryCapacityReached => {
                    witness.batch_truncated = true;
                    witness.first_unpacked_candidate_index = @intCast(candidate_index);
                    witness.stop_reason = .batch_entry_capacity;
                    decode_capped = true;
                    break;
                },
                else => return err,
            };
            witness.packed_sessions += 1;
        }

        // --- Phase 2: prefill chunks (fill remaining capacity) ---
        // Skip entirely if decode phase already hit capacity; otherwise walk
        // prompt-candidates and let `BatchBuilder.addPrefillChunk` clamp
        // each one to `free_slots`.
        if (!decode_capped) {
            for (prefill_session_ids, 0..) |session_id, prefill_index| {
                const sess = try self.ensureBackendResident(session_id);
                if (sess.state != .processing_prompt) {
                    // Silently skip: caller's view of state may be stale.
                    continue;
                }
                const added = self.batch.addPrefillChunk(sess, self.cfg.prefill_chunk_size) catch |err| switch (err) {
                    error.BatchFull => {
                        witness.batch_truncated = true;
                        witness.first_unpacked_candidate_index = @intCast(prefill_index);
                        witness.stop_reason = .batch_entry_capacity;
                        break;
                    },
                    else => return err,
                };
                if (added == 0) {
                    // Token capacity exhausted — cannot pack any more prefill.
                    witness.batch_truncated = true;
                    witness.first_unpacked_candidate_index = @intCast(prefill_index);
                    witness.stop_reason = .batch_token_capacity;
                    break;
                }
                witness.decode_frontier_only = false;
            }
        }

        witness.packed_tokens = self.batch.nTokens();

        if (self.batch.isEmpty()) {
            return .{
                .entries = self.batch.entries[0..0],
                .witness = witness,
            };
        }

        // Time the llama_decode() call itself. Stored in the witness so
        // the serve-side probe can forward it to /metrics/decode_probe
        // without introducing a scheduler → serve/decode_probe dep.
        const t_decode_start = std.time.nanoTimestamp();
        const rc = c.llama_decode(self.engine.ctx, self.batch.c_batch);
        const delta_decode_ns: i128 = std.time.nanoTimestamp() - t_decode_start;
        witness.llama_decode_ns = @intCast(@max(delta_decode_ns, 0));
        if (rc != 0) return error.Decode;

        return .{
            .entries = self.batch.entries[0..self.batch.n_entries],
            .witness = witness,
        };
    }

    /// Compatibility wrapper for older call sites. Prefer
    /// `runDecodeFrontierBatch` in new code because it names the packed object
    /// explicitly instead of describing the phase only.
    pub fn stepGeneratingSessions(self: *Scheduler, session_ids: []const SessionId) !GenerationStepBatchResult {
        return self.runDecodeFrontierBatch(session_ids);
    }

    /// Drive one prompt-bearing session until its prompt is backend-resident
    /// and the session becomes decode-ready. Sampling remains the caller's
    /// responsibility; this function only executes prompt chunks and returns
    /// the final logits index.
    pub fn makePromptResidentUntilDecodeReady(self: *Scheduler, id: SessionId) !PrefillPreparationResult {
        var chunks: u32 = 0;
        var total_prefilled: u32 = 0;
        while (true) {
            const progress = try self.advancePromptResidencyChunk(id);
            chunks += 1;
            total_prefilled += progress.tokens_prefilled;
            if (progress.completed) {
                return .{
                    .session_id = progress.session_id,
                    .final_logit_index = progress.final_logit_index orelse return error.UnexpectedBatchShape,
                    .n_chunks = chunks,
                    .total_prefilled_tokens = total_prefilled,
                };
            }
        }
    }

    /// Advance one prompt-bearing session by at most one prefill chunk. This
    /// is the narrow physical seam the serve loop needs in order to move
    /// prompt residency out of ingress setup and into the scheduler-visible
    /// main loop without rewriting SessionPool or BatchBuilder ownership.
    pub fn advancePromptResidencyChunk(self: *Scheduler, id: SessionId) !PromptResidencyChunkProgress {
        const s = try self.ensureBackendResident(id);
        if (s.state != .processing_prompt) return error.WrongState;

        self.batch.reset();
        const added = try self.batch.addPrefillChunk(s, self.cfg.prefill_chunk_size);
        if (added == 0) return error.BatchFull;
        if (self.batch.n_entries != 1) return error.UnexpectedBatchShape;
        const decode_rc = c.llama_decode(self.engine.ctx, self.batch.c_batch);
        if (decode_rc != 0) {
            const pos_max = c.llama_memory_seq_pos_max(c.llama_get_memory(self.engine.ctx), s.seq_id);
            std.debug.print("[scheduler] llama_decode rc={d} seq={d} n_past={d} n_tokens={d} added={d} seq_pos_max={d}\n", .{ decode_rc, s.seq_id, s.n_past, s.n_tokens, added, pos_max });
            return error.Decode;
        }

        const entry = self.batch.entries[0];
        s.n_past += entry.n_tokens;
        s.touch();
        if (s.n_past >= s.n_tokens) {
            s.state = .generating;
            return .{
                .session_id = s.id,
                .tokens_prefilled = entry.n_tokens,
                .completed = true,
                .final_logit_index = entry.logit_index,
            };
        }
        return .{
            .session_id = s.id,
            .tokens_prefilled = entry.n_tokens,
            .completed = false,
        };
    }

    /// Compatibility wrapper for older call sites. Prefer
    /// `makePromptResidentUntilDecodeReady` in new code because it names the
    /// physical residency objective.
    pub fn prefillSessionUntilGenerating(self: *Scheduler, id: SessionId) !PrefillPreparationResult {
        return self.makePromptResidentUntilDecodeReady(id);
    }

    /// Install the current decode frontier token after prompt residency has
    /// completed and the session has become decode-ready.
    pub fn installDecodeFrontierToken(self: *Scheduler, id: SessionId, tok: LlamaToken) !void {
        const s = self.pool.lookup(id) orelse return error.SessionNotFound;
        if (s.state != .generating) return error.WrongState;
        s.pending_token = tok;
        s.touch();
    }

    /// Compatibility wrapper for older call sites. Prefer
    /// `installDecodeFrontierToken` in new code because "prime" hides the
    /// object being installed.
    pub fn primePendingToken(self: *Scheduler, id: SessionId, tok: LlamaToken) !void {
        return self.installDecodeFrontierToken(id, tok);
    }

    /// Commit the current frontier token into history and queue the externally
    /// sampled next frontier token for the next shared batch.
    /// This mirrors the decode branch of `tick()` but leaves sampling policy
    /// to the caller.
    pub fn commitCurrentFrontierAndQueueNext(self: *Scheduler, id: SessionId, next_tok: LlamaToken) !void {
        const s = self.pool.lookup(id) orelse return error.SessionNotFound;
        if (s.state != .generating) return error.WrongState;
        if (s.n_tokens >= self.cfg.max_tokens_per_session) return error.SessionFull;

        s.n_past += 1;
        s.tokens[s.n_tokens] = s.pending_token;
        s.n_tokens += 1;
        s.pending_token = next_tok;
        s.touch();
    }

    /// Compatibility wrapper for older call sites. Prefer
    /// `commitCurrentFrontierAndQueueNext` in new code because it spells out
    /// the before/after ownership of the frontier token.
    pub fn commitDecodedToken(self: *Scheduler, id: SessionId, next_tok: LlamaToken) !void {
        return self.commitCurrentFrontierAndQueueNext(id, next_tok);
    }

    /// Fork a session into N children (rollout / branching exploration).
    /// Parent gets destroyed (its seq_id freed), N children share the parent's
    /// KV via llama_memory_seq_cp. Each child gets its own SessionId.
    ///
    /// Returns the number of children successfully created. The caller provides
    /// an output buffer `out_ids` of size >= n.
    pub fn rolloutN(
        self: *Scheduler,
        parent_id: SessionId,
        n: u32,
        out_ids: []SessionId,
    ) !u32 {
        if (n > out_ids.len) return error.OutBufferTooSmall;

        const parent = self.pool.lookup(parent_id) orelse return error.SessionNotFound;
        if (parent.state != .generating and parent.state != .idle) return error.WrongState;
        if (parent.seq_id < 0) return error.NotResident;

        var created: u32 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            const child = self.pool.acquire() orelse break;
            child.seq_id = self.acquireSeqId(child) catch {
                self.pool.release(child);
                break;
            };
            // Copy KV cells from parent to child (O(bitmap), zero-copy)
            c.llama_memory_seq_cp(
                c.llama_get_memory(self.engine.ctx),
                parent.seq_id,
                child.seq_id,
                0,
                -1,
            );
            // Copy token history to child buffer
            @memcpy(child.tokens[0..parent.n_tokens], parent.tokens[0..parent.n_tokens]);
            child.n_tokens = parent.n_tokens;
            child.n_past = parent.n_past;
            child.state = .generating;
            child.pending_token = parent.pending_token;
            child.touch();
            out_ids[created] = child.id;
            created += 1;
        }
        return created;
    }

    // ============ Main tick ============

    /// One scheduler tick: build a batch from all active sessions, decode, sample.
    /// Returns the number of tokens processed this tick (useful for bench loops).
    /// NO heap alloc on this hot path.
    pub fn tick(self: *Scheduler) !u32 {
        self.batch.reset();

        // Priority 1: decode steps (low latency — user is waiting per token)
        for (self.pool.sessions) |*s| {
            if (s.state != .generating) continue;
            self.batch.appendDecodeFrontierToken(s) catch |err| switch (err) {
                error.BatchTokenCapacityReached, error.BatchEntryCapacityReached => break,
                else => return err,
            };
        }

        // Priority 2: prefill chunks (fill remaining batch capacity).
        // U2: divide the remaining token budget across pending prefill
        // sessions so a single slow session doesn't hog all 256 static
        // slots while others starve. See
        // docs/u2_batch_capacity_research_2026_04_19.md §2.1.
        const n_pending_prefills = self.pool.countState(.processing_prompt);
        const chunk_size = computeDynamicPrefillChunk(
            self.cfg.max_batch_tokens,
            self.batch.nTokens(),
            n_pending_prefills,
            self.cfg.prefill_chunk_size,
        );
        for (self.pool.sessions) |*s| {
            if (s.state != .processing_prompt) continue;
            const added = self.batch.addPrefillChunk(s, chunk_size) catch |err| switch (err) {
                error.BatchFull => 0,
                else => return err,
            };
            _ = added;
            if (self.batch.nTokens() >= self.cfg.max_batch_tokens) break;
        }

        if (self.batch.isEmpty()) return 0;

        // Decode the combined batch in one llama_decode call
        if (c.llama_decode(self.engine.ctx, self.batch.c_batch) != 0) return error.Decode;

        // Process results: sample for each entry, transition state
        var n_processed: u32 = 0;
        var e: u32 = 0;
        while (e < self.batch.n_entries) : (e += 1) {
            const entry = self.batch.entries[e];
            const s = entry.session;
            s.touch();

            switch (entry.kind) {
                .decode_frontier => {
                    // Advance past, sample next token
                    s.n_past += 1;
                    // Record the decoded token in the session history
                    if (s.n_tokens < self.cfg.max_tokens_per_session) {
                        s.tokens[s.n_tokens] = s.pending_token;
                        s.n_tokens += 1;
                    }
                    const tok = self.engine.sampleGreedy(entry.logit_index);
                    if (self.on_token) |cb| cb(s, tok, self.on_token_ctx);
                    s.pending_token = tok;
                    n_processed += 1;
                },
                .prefill_chunk => {
                    s.n_past += entry.n_tokens;
                    n_processed += entry.n_tokens;
                    if (s.n_past >= s.n_tokens) {
                        // Prefill complete — sample first decoded token and transition
                        const tok = self.engine.sampleGreedy(entry.logit_index);
                        s.pending_token = tok;
                        s.state = .generating;
                    }
                    // Else stay in processing_prompt for next tick
                },
            }
        }
        return n_processed;
    }

    // ============ Utility ============

    pub fn stats(self: *const Scheduler) Stats {
        return .{
            .n_generating = self.pool.countState(.generating),
            .n_processing_prompt = self.pool.countState(.processing_prompt),
            .n_idle = self.pool.countState(.idle),
            .n_inactive = self.pool.countState(.inactive),
        };
    }
};

pub const Stats = struct {
    n_generating: u32,
    n_processing_prompt: u32,
    n_idle: u32,
    n_inactive: u32,
};

/// Helper: find the index of a session pointer in the pool.
/// Assumes the session belongs to this pool.
fn indexOf(pool: *const SessionPool, s: *const Session) u32 {
    const base: [*]const Session = pool.sessions.ptr;
    const offset = @intFromPtr(s) - @intFromPtr(base);
    return @intCast(offset / @sizeOf(Session));
}

/// U2 — Dynamic prefill chunk size. Arithmetic lives in
/// `prefill_chunk.zig` so it can be unit-tested without the full
/// scheduler module graph. See docs/u2_batch_capacity_research_2026_04_19.md.
pub const computeDynamicPrefillChunk = @import("prefill_chunk.zig").computeDynamicPrefillChunk;

// ============================================================
// Tests — pure Zig data structures, no model load
// ============================================================

test "indexOf returns correct position in pool" {
    var pool = try SessionPool.init(std.testing.allocator, 4, 64);
    defer pool.deinit();

    const s0 = &pool.sessions[0];
    const s1 = &pool.sessions[1];
    const s3 = &pool.sessions[3];

    try std.testing.expectEqual(@as(u32, 0), indexOf(&pool, s0));
    try std.testing.expectEqual(@as(u32, 1), indexOf(&pool, s1));
    try std.testing.expectEqual(@as(u32, 3), indexOf(&pool, s3));
}

// U2 — BatchBuilder capacity test. Scheduler.init needs a live llama.cpp
// handle, so we assert the 2× relationship at the BatchBuilder seam.
// Pure arithmetic tests live in src/scheduler/prefill_chunk.zig.
test "U2: BatchBuilder sized with 2x max_sessions admits split-state batch" {
    const max_sessions: u32 = 4;
    var bb = try BatchBuilder.init(std.testing.allocator, 128, max_sessions * 2);
    defer bb.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 8), bb.entries.len);

    // 8 decode-frontier entries fit before hitting entry capacity — the
    // old sizing (max_entries == 4) would have errored on entry #5.
    var pool = try SessionPool.init(std.testing.allocator, 8, 64);
    defer pool.deinit();
    for (0..8) |i| {
        const s = pool.acquire().?;
        s.seq_id = @intCast(i);
        s.n_past = 0;
        s.pending_token = 1;
        try bb.appendDecodeFrontierToken(s);
    }
    try std.testing.expectEqual(@as(u32, 8), bb.n_entries);
    try std.testing.expectEqual(@as(u32, 8), bb.nTokens());
}
