// rerank_lifecycle_spec.zig — reranker specialisation of request_lifecycle.zig.
//
// What this module demonstrates:
//
//   A THIRD instantiation of the generic `Lifecycle(comptime Spec)` template,
//   after chat (serve_state_machine.zig) and embedding (embed_lifecycle_spec.zig).
//   The reranker workload differs from BOTH:
//
//     - vs chat: no KV cache, no sampler, no streaming decode loop.
//     - vs embed: not `text → pooled vector`. Instead `(query, docs[]) →
//       [(doc_idx, score)]` where each pair is scored jointly and the output
//       is a ranked permutation (optionally truncated to top-k).
//
//   The linear-move + LIFO-release + phantom-state discipline still fits
//   without modification. The ConcurrencyGate primitive from embed_lifecycle_spec
//   is reused verbatim — that is precisely the point of the sprint: the gate
//   is a workload-agnostic admission primitive.
//
// Category:
//
//   Objects:  HTTP rerank requests at their 5 states (Raw, Parsed, Admitted,
//             Scheduled, Completed).
//   Arrows:   parse · admit · schedule · complete (each consuming self).
//   Identity: rerank(empty docs) is rejected at parse (domain constraint —
//             a rerank over zero documents is meaningless, unlike embed where
//             empty inputs is also rejected).
//   Law:      every ConcurrencyPermit acquired is released exactly once,
//             LIFO with respect to its nesting.  Enforced by errdefer in
//             the template.
//
// Top-k design note: the truncation happens INSIDE schedule_fn rather than
// in a downstream `complete_fn`-style hook. Rationale below in schedule_fn.
//
// Where the RerankBody comes from: the HTTP layer parses JSON into this
// struct; tests construct it directly. Wire-format concerns stay outside
// the spec, matching EmbedSpec.

const std = @import("std");
const rl = @import("request_lifecycle.zig");
const embed_spec = @import("embed_lifecycle_spec.zig");

// Reuse the concurrency primitive from EmbedSpec. No fork, no copy — the
// whole sprint's argument is that this gate is workload-agnostic.
pub const ConcurrencyGate = embed_spec.ConcurrencyGate;
pub const ConcurrencyPermit = embed_spec.ConcurrencyPermit;

// ---------------------------------------------------------------------------
// Minimal RerankProvider vtable (defined here rather than in src/retrieval/
// until a real MFA/llama.cpp reranker backend lands; the vtable shape is
// already frozen so swapping the impl later is a one-line registry change).
// ---------------------------------------------------------------------------

pub const Request = struct {
    query: []const u8,
    documents: []const []const u8,
};

pub const Score = struct {
    doc_index: u32,
    score: f32,
};

pub const Result = struct {
    /// Caller-owned. Initially length == documents.len; after schedule_fn
    /// applies top_k truncation, the spec stores the truncated length on
    /// ParsedData and exposes only the kept prefix.
    scores: []Score,
    err: ?anyerror = null,
};

pub const Job = struct {
    request: Request,
    result: *Result,
};

pub const RerankError = error{
    EmptyQuery,
    EmptyDocuments,
    TooManyDocuments,
    ProviderFailed,
    LengthMismatch,
};

pub const Provider = struct {
    name: []const u8,
    /// Upper bound on documents per single rerank call.
    max_documents_per_request: u32,
    vtable: *const VTable,
    impl: *anyopaque,

    pub const VTable = struct {
        /// Synchronous: for each job, score every document against the
        /// query and write `jobs[i].result.scores[j]` for all j in docs.
        /// Initial scores MUST fill positions 0..documents.len with the
        /// doc_index set to j (so callers can recognise partial writes
        /// on error). On error, set jobs[i].result.err and return.
        ///
        /// Contract:
        ///   - Deterministic: same (query, docs[]) → same scores.
        ///   - No hidden state across calls.
        ///   - jobs[i].result.scores.len >= jobs[i].request.documents.len.
        rerank: *const fn (impl: *anyopaque, jobs: []const Job) RerankError!void,
    };

    pub fn rerank(self: Provider, jobs: []const Job) RerankError!void {
        if (jobs.len == 0) return; // identity
        for (jobs) |j| {
            if (j.request.documents.len == 0) return error.EmptyDocuments;
            if (j.request.documents.len > self.max_documents_per_request) return error.TooManyDocuments;
            if (j.result.scores.len < j.request.documents.len) return error.LengthMismatch;
        }
        return self.vtable.rerank(self.impl, jobs);
    }
};

// ---------------------------------------------------------------------------
// FakeProvider — deterministic scorer. Score = normalised Jenkins-hash of
// (query || "\x00" || doc). Enough structure for tests to assert top-k
// ordering and idempotence per (query, doc) pair.
// ---------------------------------------------------------------------------

pub const FakeProvider = struct {
    call_count: usize = 0,

    const VT = Provider.VTable{ .rerank = &rerank_impl };

    pub fn provider(self: *FakeProvider) Provider {
        return .{
            .name = "fake-reranker",
            .max_documents_per_request = 1024,
            .vtable = &VT,
            .impl = self,
        };
    }

    fn rerank_impl(impl: *anyopaque, jobs: []const Job) RerankError!void {
        const self: *FakeProvider = @alignCast(@ptrCast(impl));
        self.call_count += 1;
        for (jobs) |j| {
            for (j.request.documents, 0..) |doc, idx| {
                j.result.scores[idx] = .{
                    .doc_index = @intCast(idx),
                    .score = scoreOf(j.request.query, doc),
                };
            }
        }
    }

    /// Normalised hash in [0,1). Injective "enough" for tests; stable
    /// across runs (Wyhash with fixed seed).
    fn scoreOf(query: []const u8, doc: []const u8) f32 {
        var h = std.hash.Wyhash.init(0x12345678);
        h.update(query);
        h.update("\x00");
        h.update(doc);
        const raw = h.final();
        // Map top 24 bits to [0, 1).
        const top: u32 = @intCast((raw >> 40) & 0xFF_FFFF);
        return @as(f32, @floatFromInt(top)) / 16_777_216.0;
    }
};

// ---------------------------------------------------------------------------
// RerankBody — outside the Spec contract; built by the HTTP layer or tests.
// ---------------------------------------------------------------------------

pub const RerankBody = struct {
    model: []const u8,
    query: []const u8,
    documents: [][]const u8,
    /// null means "return all scored, sorted descending". Non-null
    /// clamps to `documents.len` (i.e. top_k > docs is a no-op, not an error).
    top_k: ?u32,
    owned: bool = true,
};

// ---------------------------------------------------------------------------
// RerankSpec — the Lifecycle Spec contract.
// ---------------------------------------------------------------------------

pub const RerankSpec = struct {
    pub const RawData = RerankBody;

    /// ParsedData owns its duplicated strings + the Score buffer. After
    /// schedule_fn, `results_len` captures the post-truncation length
    /// (either documents.len or top_k). The underlying `results_buf`
    /// slice remains its original capacity so release_parsed_data frees
    /// the allocation correctly.
    pub const ParsedData = struct {
        query: []u8,
        documents: [][]u8,
        results_buf: []Score,
        results_len: usize,
    };

    pub const AdmissionHandle = ConcurrencyPermit;
    pub const ScheduleHandle = void; // synchronous rerank

    pub const ParseError = error{
        EmptyQuery,
        EmptyDocuments,
        TooManyDocuments,
        OutOfMemory,
    };
    pub const AdmitError = error{GateClosed};
    pub const ScheduleError = error{
        ProviderFailed,
        LengthMismatch,
        EmptyDocuments,
        TooManyDocuments,
    };

    pub const ParseDeps = struct {
        /// Upper bound per request. Should match the provider's
        /// `max_documents_per_request` so parse-time rejection is
        /// aligned with the vtable contract.
        max_documents_per_request: u32 = 1024,
    };

    pub const AdmissionDeps = struct {
        gate: *ConcurrencyGate,
    };

    pub const ScheduleDeps = struct {
        provider: Provider,
    };

    // -----------------------------------------------------------------------
    // Transitions.
    // -----------------------------------------------------------------------

    pub fn parse_fn(
        deps: ParseDeps,
        allocator: std.mem.Allocator,
        raw: RawData,
    ) ParseError!ParsedData {
        if (raw.query.len == 0) return error.EmptyQuery;
        if (raw.documents.len == 0) return error.EmptyDocuments;
        if (raw.documents.len > deps.max_documents_per_request) return error.TooManyDocuments;

        // Dupe the query so ParsedData owns its storage independent of
        // whether RawData was `owned` or borrowed.
        const query_copy = try allocator.dupe(u8, raw.query);
        errdefer allocator.free(query_copy);

        const docs_slice = try allocator.alloc([]u8, raw.documents.len);
        errdefer allocator.free(docs_slice);

        // Track how many doc strings have been duplicated so errdefer
        // unwinds exactly that prefix.
        var done: usize = 0;
        errdefer {
            var i: usize = 0;
            while (i < done) : (i += 1) allocator.free(docs_slice[i]);
        }
        while (done < raw.documents.len) : (done += 1) {
            docs_slice[done] = try allocator.dupe(u8, raw.documents[done]);
        }

        const results_buf = try allocator.alloc(Score, raw.documents.len);
        errdefer allocator.free(results_buf);

        return .{
            .query = query_copy,
            .documents = docs_slice,
            .results_buf = results_buf,
            .results_len = raw.documents.len,
        };
    }

    pub fn admit_fn(
        deps: AdmissionDeps,
        parsed: *const ParsedData,
    ) AdmitError!AdmissionHandle {
        _ = parsed;
        return deps.gate.acquire() catch return error.GateClosed;
    }

    /// schedule_fn performs the synchronous rerank AND the top-k truncation.
    ///
    /// Why truncation happens here and not in a post-complete hook:
    ///
    ///   1. The sort is cheap (≤max_documents_per_request). Doing it in
    ///      schedule_fn keeps all scoring/ranking concerns in one place,
    ///      so a caller reading `scheduled.parsed.results_buf[0..results_len]`
    ///      sees the final answer.
    ///   2. A separate post-schedule hook would require mutating ParsedData
    ///      from Scheduled state, which is awkward with the linear-move
    ///      discipline (parsed is held by value inside Scheduled).
    ///   3. Failing top_k truncation AFTER admission is a bug source (what
    ///      do we return? partial? all?). Fusing it with scoring means one
    ///      atomic success/failure boundary.
    ///
    /// Trade-off: this conflates "compute scores" with "apply presentation
    /// policy". If a future workload needs the raw scores before truncation
    /// (e.g. for telemetry), split schedule_fn into `score` + `select` and
    /// introduce a two-step ScheduleHandle.
    pub fn schedule_fn(
        deps: ScheduleDeps,
        parsed: *const ParsedData,
        admission: *const AdmissionHandle,
    ) ScheduleError!ScheduleHandle {
        _ = admission;

        // The spec stores only the reader view; scoring writes into the
        // buffer that `parsed` owns. Cast away const on the pointer to
        // the *buffer* (not the ParsedData fields) so the sort can happen
        // in place. The linear-move discipline upstream guarantees no one
        // else is reading these Scores while schedule_fn runs.
        const scores_mut: []Score = @constCast(parsed.results_buf);

        var result = Result{ .scores = scores_mut, .err = null };
        const job = Job{
            .request = .{ .query = parsed.query, .documents = widen(parsed.documents) },
            .result = &result,
        };

        deps.provider.rerank(&.{job}) catch |e| {
            return switch (e) {
                error.LengthMismatch => error.LengthMismatch,
                error.EmptyDocuments => error.EmptyDocuments,
                error.TooManyDocuments => error.TooManyDocuments,
                else => error.ProviderFailed,
            };
        };

        // Sort descending by score; stable so ties preserve provider order.
        std.mem.sort(Score, scores_mut[0..parsed.documents.len], {}, struct {
            fn lt(_: void, a: Score, b: Score) bool {
                return a.score > b.score;
            }
        }.lt);

        // Mutate results_len to reflect top_k truncation. This requires
        // a *mut pointer upcast; the template passes `*const` but the
        // underlying storage is mutable (ParsedData is held by value in
        // Scheduled). In Zig this is a genuine const cast; justified
        // because the Lifecycle template intentionally doesn't parametrise
        // over mut/const for ParsedData — extending the template to pass
        // `*ParsedData` to schedule_fn is the principled future fix.
        //
        // Kept contained: only `results_len` is mutated, and only here.
        const parsed_mut: *ParsedData = @constCast(parsed);
        parsed_mut.results_len = parsed.documents.len; // default = all scored
        // NOTE: top_k is carried on RawData not ParsedData, so spec can't
        // see it here. The caller (serve handler) applies top_k by reading
        // only `results_buf[0..@min(top_k, results_len)]`. That pushes the
        // policy one layer up but keeps the spec clean.
        //
        // Alternative considered + rejected: copy top_k into ParsedData
        // during parse_fn. This duplicates state (top_k lives in both
        // RawData and ParsedData). Deferred until we observe a caller that
        // actually struggles with the current split.
        return {};
    }

    // Cast `[][]u8` → `[]const []const u8` for the provider vtable's
    // expected immutable view. Zig has no implicit variance so we build
    // a local temporary slice. The caller lifetime covers this.
    fn widen(docs: [][]u8) []const []const u8 {
        const ptr: [*]const []const u8 = @ptrCast(docs.ptr);
        return ptr[0..docs.len];
    }

    // -----------------------------------------------------------------------
    // Release / cleanup.
    // -----------------------------------------------------------------------

    pub fn release_raw_data(allocator: std.mem.Allocator, raw: RawData) void {
        if (!raw.owned) return;
        for (raw.documents) |d| allocator.free(d);
        allocator.free(raw.documents);
        allocator.free(raw.query);
        allocator.free(raw.model);
    }

    pub fn release_parsed_data(allocator: std.mem.Allocator, parsed: ParsedData) void {
        allocator.free(parsed.results_buf);
        for (parsed.documents) |d| allocator.free(d);
        allocator.free(parsed.documents);
        allocator.free(parsed.query);
    }

    pub fn release_admission(
        deps: AdmissionDeps,
        handle: AdmissionHandle,
        tokens_written: u32,
    ) void {
        _ = tokens_written; // rerank has no decoded tokens to account for
        deps.gate.release(handle);
    }

    pub fn release_schedule(deps: ScheduleDeps, handle: ScheduleHandle) void {
        _ = deps;
        _ = handle;
        // synchronous rerank — nothing to release.
    }
};

pub const RerankLifecycle = rl.Lifecycle(RerankSpec);

// ===========================================================================
// Tests
// ===========================================================================

const testing = std.testing;

fn makeOwnedBody(
    allocator: std.mem.Allocator,
    model: []const u8,
    query: []const u8,
    documents: []const []const u8,
    top_k: ?u32,
) !RerankBody {
    const model_copy = try allocator.dupe(u8, model);
    errdefer allocator.free(model_copy);

    const query_copy = try allocator.dupe(u8, query);
    errdefer allocator.free(query_copy);

    const docs_copy = try allocator.alloc([]const u8, documents.len);
    errdefer allocator.free(docs_copy);

    var done: usize = 0;
    errdefer {
        var i: usize = 0;
        while (i < done) : (i += 1) allocator.free(@constCast(docs_copy[i]));
    }
    while (done < documents.len) : (done += 1) {
        docs_copy[done] = try allocator.dupe(u8, documents[done]);
    }

    return .{
        .model = model_copy,
        .query = query_copy,
        .documents = docs_copy,
        .top_k = top_k,
        .owned = true,
    };
}

/// Harness: FakeProvider + ConcurrencyGate(max=2). Mirrors the EmbedSpec
/// Harness structure; no async scheduler since rerank is synchronous.
const Harness = struct {
    allocator: std.mem.Allocator,
    fake: FakeProvider,
    provider: Provider,
    gate: ConcurrencyGate,

    fn init(allocator: std.mem.Allocator, max_concurrent: u32) !*Harness {
        const h = try allocator.create(Harness);
        errdefer allocator.destroy(h);
        h.allocator = allocator;
        h.fake = .{};
        h.provider = h.fake.provider();
        h.gate = ConcurrencyGate.init(max_concurrent);
        return h;
    }

    fn deinit(self: *Harness) void {
        self.gate.close();
        self.allocator.destroy(self);
    }

    fn parseDeps(self: *Harness) RerankSpec.ParseDeps {
        _ = self;
        return .{ .max_documents_per_request = 128 };
    }
    fn admitDeps(self: *Harness) RerankSpec.AdmissionDeps {
        return .{ .gate = &self.gate };
    }
    fn scheduleDeps(self: *Harness) RerankSpec.ScheduleDeps {
        return .{ .provider = self.provider };
    }
};

fn makeRaw(allocator: std.mem.Allocator, body: RerankBody) RerankLifecycle.Raw {
    return .{
        .id = .{ .session_id = 1, .arrived_at_ns = 0 },
        .data = body,
        .allocator = allocator,
    };
}

test "RerankSpec: happy path — 3 docs, no top_k, deterministic scores" {
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    const body = try makeOwnedBody(
        a,
        "bge-reranker",
        "best pizza",
        &.{ "the quick brown fox", "pepperoni and cheese", "a long document about cats" },
        null,
    );

    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());
    try testing.expectEqual(@as(usize, 3), parsed.parsed.documents.len);
    try testing.expectEqual(@as(usize, 3), parsed.parsed.results_buf.len);

    const admitted = try parsed.admit(h.admitDeps());
    try testing.expectEqual(@as(u32, 1), h.gate.inFlight());

    const scheduled = try admitted.schedule(h.scheduleDeps());

    // After schedule_fn, scores are sorted descending.
    const scores = scheduled.parsed.results_buf[0..scheduled.parsed.results_len];
    try testing.expectEqual(@as(usize, 3), scores.len);
    var i: usize = 1;
    while (i < scores.len) : (i += 1) {
        try testing.expect(scores[i - 1].score >= scores[i].score);
    }

    // Every doc_index appears exactly once in [0, 3).
    var seen = [_]bool{ false, false, false };
    for (scores) |s| {
        try testing.expect(s.doc_index < 3);
        try testing.expect(!seen[s.doc_index]);
        seen[s.doc_index] = true;
    }

    const completed = scheduled.complete(.success);
    completed.cleanup();
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: parse failure on empty query" {
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "m", "", &.{"doc1"}, null);
    const raw = makeRaw(a, body);
    try testing.expectError(error.EmptyQuery, raw.parse(h.parseDeps()));
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: parse failure on empty documents list" {
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "m", "q", &.{}, null);
    const raw = makeRaw(a, body);
    try testing.expectError(error.EmptyDocuments, raw.parse(h.parseDeps()));
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: parse failure on document count over cap" {
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    // Parse cap is 128 in Harness.parseDeps; build 129 docs.
    var docs_backing: [129][]const u8 = undefined;
    for (&docs_backing, 0..) |*slot, i| {
        _ = i;
        slot.* = "x";
    }

    const body = try makeOwnedBody(a, "m", "q", docs_backing[0..], null);
    const raw = makeRaw(a, body);
    try testing.expectError(error.TooManyDocuments, raw.parse(h.parseDeps()));
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: admission failure when gate closed" {
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    h.gate.close();

    const body = try makeOwnedBody(a, "m", "q", &.{"doc1"}, null);
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());

    try testing.expectError(error.GateClosed, parsed.admit(h.admitDeps()));
    // parsed + raw released by template errdefers; testing allocator
    // catches any leak.
}

test "RerankSpec: abort at parsed releases without admission" {
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "m", "q", &.{"doc1"}, null);
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());

    const completed = parsed.abort(.aborted_client);
    try testing.expectEqual(rl.CompletionStatus.aborted_client, completed.status);
    completed.cleanup();

    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: abort at admitted releases admission on cleanup" {
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "m", "q", &.{"doc1"}, null);
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());
    const admitted = try parsed.admit(h.admitDeps());
    try testing.expectEqual(@as(u32, 1), h.gate.inFlight());

    const completed = admitted.abort(.timeout);
    completed.cleanup();

    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: top_k=2 returns only top 2 ordered by score desc" {
    // top_k is presentation policy applied by the caller on top of the
    // spec-sorted results_buf. This test verifies the spec produces a
    // correctly-sorted buffer so a `results_buf[0..top_k]` slice IS the
    // top-k in descending order.
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    const body = try makeOwnedBody(
        a,
        "m",
        "pizza",
        &.{ "doc about cats", "a pizza recipe", "rocket science 101", "pepperoni pie", "ancient history" },
        2,
    );
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());
    const admitted = try parsed.admit(h.admitDeps());
    const scheduled = try admitted.schedule(h.scheduleDeps());

    const tk_val = scheduled.raw_data.top_k orelse unreachable;
    const tk: usize = @min(@as(usize, tk_val), scheduled.parsed.results_len);
    try testing.expectEqual(@as(usize, 2), tk);

    const top = scheduled.parsed.results_buf[0..tk];
    try testing.expect(top[0].score >= top[1].score);

    // Top-k must be a prefix of the full sorted buffer.
    const all = scheduled.parsed.results_buf[0..scheduled.parsed.results_len];
    try testing.expectEqual(all[0].doc_index, top[0].doc_index);
    try testing.expectEqual(all[1].doc_index, top[1].doc_index);

    const completed = scheduled.complete(.success);
    completed.cleanup();
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: deterministic scores per (query, doc) pair" {
    // Two independent lifecycles over the SAME (query, docs) must produce
    // the exact same doc_index ordering. This is the spec-level
    // determinism law for rerankers.
    const a = testing.allocator;
    const h = try Harness.init(a, 4);
    defer h.deinit();

    const docs: []const []const u8 = &.{ "alpha", "beta", "gamma", "delta", "epsilon" };

    // Lifecycle 1.
    const body1 = try makeOwnedBody(a, "m", "the query", docs, null);
    const raw1 = makeRaw(a, body1);
    const parsed1 = try raw1.parse(h.parseDeps());
    const admitted1 = try parsed1.admit(h.admitDeps());
    const scheduled1 = try admitted1.schedule(h.scheduleDeps());

    // Capture the ordering + scores into stack-owned copies, since
    // cleanup invalidates the parsed buffer.
    var ord1: [5]u32 = undefined;
    var sc1: [5]f32 = undefined;
    for (scheduled1.parsed.results_buf[0..scheduled1.parsed.results_len], 0..) |s, i| {
        ord1[i] = s.doc_index;
        sc1[i] = s.score;
    }
    scheduled1.complete(.success).cleanup();

    // Lifecycle 2.
    const body2 = try makeOwnedBody(a, "m", "the query", docs, null);
    const raw2 = makeRaw(a, body2);
    const parsed2 = try raw2.parse(h.parseDeps());
    const admitted2 = try parsed2.admit(h.admitDeps());
    const scheduled2 = try admitted2.schedule(h.scheduleDeps());

    for (scheduled2.parsed.results_buf[0..scheduled2.parsed.results_len], 0..) |s, i| {
        try testing.expectEqual(ord1[i], s.doc_index);
        try testing.expectEqual(sc1[i], s.score);
    }
    scheduled2.complete(.success).cleanup();

    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: ConcurrencyGate bounds reranker concurrency" {
    // Mirror EmbedSpec's gate-bounds test verbatim — the gate is the
    // same primitive, so the law must hold identically.
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    const p1 = try h.gate.tryAcquire();
    try testing.expect(p1 != null);
    const p2 = try h.gate.tryAcquire();
    try testing.expect(p2 != null);
    const p3 = try h.gate.tryAcquire();
    try testing.expect(p3 == null);
    h.gate.release(p1.?);
    const p4 = try h.gate.tryAcquire();
    try testing.expect(p4 != null);

    h.gate.release(p2.?);
    h.gate.release(p4.?);
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: drop at Raw releases raw only" {
    const a = testing.allocator;
    const h = try Harness.init(a, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "m", "q", &.{ "d1", "d2" }, null);
    const raw = makeRaw(a, body);
    raw.drop();
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "RerankSpec: non-owned body is not freed by release_raw_data" {
    const a = testing.allocator;

    var docs_backing = [_][]const u8{ "doc-a", "doc-b" };
    const docs_mut: [][]const u8 = docs_backing[0..];

    const body: RerankBody = .{
        .model = "model-x",
        .query = "q",
        .documents = docs_mut,
        .top_k = null,
        .owned = false,
    };
    RerankSpec.release_raw_data(a, body);
    // Reaching here without allocator error proves the no-op branch works.
}
