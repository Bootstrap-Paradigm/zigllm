// embed_provider.zig — the `Text → Vector` category, as a vtable.
//
// Category structure (written down so the code and tests can enforce it):
//
//   Objects    : sequences of Request (a Request is text + its sha256 hash)
//   Morphisms  : Provider.embed(batch) → filled Result.vec per Request
//   Identity   : embed(empty) is a no-op
//   Composition: embed(a ++ b) ≡ embed(a); embed(b)  (up to fp16 noise)
//                — every Provider MUST satisfy this. The batched-pool
//                  corruption bug (2026-04-17, `attention_type` missing)
//                  was a violation of this law. We now test it as
//                  `test_associativity` in the provider test suite.
//
// What a Provider ISN'T:
//   - It does not own a cache. Caching is a functor on the scheduler
//     above, not inside providers.
//   - It does not know about profiles, models_root, or file paths.
//     A LlamaCppProvider holds an already-initialised Engine; concerns
//     like "which model to load" live in the composition layer.
//   - It does not batch across calls on its own. Each `embed()` call
//     is a single, complete, self-contained morphism application.
//
// Why this matters: when HTTP / scheduler / cache layers all go through
// the same vtable, all of them inherit the associativity + determinism
// laws for free. Adding a new provider (MFA native, ANE CoreML, remote)
// means implementing ONE vtable and everything downstream works.

const std = @import("std");

pub const Hash = [32]u8;

pub const TokenBudgetWitness = enum {
    none,
    upper_bound,
    exact,

    pub fn asString(self: TokenBudgetWitness) []const u8 {
        return switch (self) {
            .none => "none",
            .upper_bound => "upper_bound",
            .exact => "exact",
        };
    }
};

pub const Request = struct {
    text: []const u8,
    /// sha256(text). Stable across processes. Acts as the cache key and
    /// the "content identity" of this request.
    hash: Hash,
    /// Request-local token-budget datum. The scheduler interprets this
    /// under its configured witness (`none` / `upper_bound` / `exact`).
    /// Keeping the number on the request lets the live path stage it once
    /// and avoid a second exact tokenization pass before provider.embed().
    token_budget_tokens: u32 = 0,

    pub fn of(text: []const u8) Request {
        var h: Hash = undefined;
        std.crypto.hash.sha2.Sha256.hash(text, &h, .{});
        return .{ .text = text, .hash = h };
    }

    pub fn ofBudgeted(text: []const u8, token_budget_tokens: u32) Request {
        var req = of(text);
        req.token_budget_tokens = token_budget_tokens;
        return req;
    }
};

pub const Result = struct {
    /// Caller-owned. Length must equal provider.n_dim.
    vec: []f32,
    tokens: u32 = 0,
    err: ?anyerror = null,
};

pub const Job = struct {
    request: Request,
    /// Points into a caller-owned result slot. The provider writes into
    /// `result.vec`. `done` is set by higher layers (scheduler / async
    /// queue); providers don't touch it — providers are synchronous.
    result: *Result,
};

pub const EmbedError = error{
    NDimMismatch,
    EmptyInput,
    InputTooLong,
    BatchTooLarge,
    ProviderFailed,
    LengthMismatch,
};

pub const Provider = struct {
    /// Human-readable name for logs / witness lines.
    name: []const u8,
    /// Output dimension. Every Result.vec passed to embed() must match.
    n_dim: u32,
    /// Upper bound on `jobs.len` passed to a single `embed()` call. The
    /// scheduler is responsible for chunking.
    max_batch: u32,
    /// Upper bound on tokens across all jobs in one call. Providers that
    /// don't have a sum bound can set this to MAX_U32.
    max_tokens_per_call: u32,
    vtable: *const VTable,
    impl: *anyopaque,

    pub const VTable = struct {
        /// Synchronous: for each job, compute the pooled embedding and
        /// write into job.result.vec; fill job.result.tokens. On error,
        /// set job.result.err and return the error; caller decides
        /// whether to fail the whole batch or continue.
        ///
        /// Contract:
        ///   - Order-commutative: permuting `jobs` must not change any
        ///     individual result vector (up to fp16 noise).
        ///   - Stateless at call boundary: no KV carry-over from prior
        ///     calls affects this call's output.
        ///   - `jobs.len <= max_batch`, sum of text token counts <=
        ///     max_tokens_per_call. Scheduler enforces.
        embed: *const fn (impl: *anyopaque, jobs: []const Job) EmbedError!void,
    };

    pub fn embed(self: Provider, jobs: []const Job) EmbedError!void {
        if (jobs.len == 0) return; // identity
        if (jobs.len > self.max_batch) return error.BatchTooLarge;
        for (jobs) |j| {
            if (j.result.vec.len != self.n_dim) return error.NDimMismatch;
        }
        return self.vtable.embed(self.impl, jobs);
    }
};

// ============================================================================
// Test provider — deterministic fake; used for category-law tests and for
// scheduler tests without pulling in llama.cpp.
// ============================================================================

pub const FakeProvider = struct {
    n_dim: u32,
    max_tokens_per_call: u32 = 1 << 30,
    /// Every call increments this. Used by tests to assert how many
    /// dispatches a scheduler made.
    call_count: usize = 0,

    const VT = Provider.VTable{
        .embed = &embed_impl,
    };

    pub fn provider(self: *FakeProvider) Provider {
        return .{
            .name = "fake",
            .n_dim = self.n_dim,
            .max_batch = 32,
            .max_tokens_per_call = self.max_tokens_per_call,
            .vtable = &VT,
            .impl = self,
        };
    }

    fn embed_impl(impl: *anyopaque, jobs: []const Job) EmbedError!void {
        const self: *FakeProvider = @alignCast(@ptrCast(impl));
        self.call_count += 1;
        // Deterministic: for each job, fill vec with a fingerprint of the
        // hash so identical texts give identical vectors (idempotent),
        // and different texts give different vectors (injective enough
        // for testing).
        for (jobs) |j| {
            if (j.result.vec.len != self.n_dim) return error.NDimMismatch;
            fillDeterministic(j.request.hash, j.result.vec);
            j.result.tokens = @intCast(@min(j.request.text.len, std.math.maxInt(u32)));
        }
    }

    fn fillDeterministic(hash: Hash, out: []f32) void {
        // Seed a LCG from the first 8 bytes of hash; emit a
        // reproducible fp32 sequence. Not a real embedding — just a
        // stable fingerprint per hash.
        var state: u64 = std.mem.readInt(u64, hash[0..8], .little);
        if (state == 0) state = 1; // avoid stuck-zero
        for (out) |*v| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const f: f32 = @as(f32, @floatFromInt((state >> 40) & 0xFFFF)) / 65535.0 - 0.5;
            v.* = f;
        }
    }
};

// ============================================================================
// Category-law tests
// ============================================================================

const testing = std.testing;

fn makeTestJob(
    alloc: std.mem.Allocator,
    text: []const u8,
    n_dim: u32,
    result_store: *std.ArrayList(Result),
) !Job {
    const vec = try alloc.alloc(f32, n_dim);
    try result_store.append(alloc, .{ .vec = vec });
    const result_ptr = &result_store.items[result_store.items.len - 1];
    return .{ .request = Request.of(text), .result = result_ptr };
}

fn freeResultStore(alloc: std.mem.Allocator, rs: *std.ArrayList(Result)) void {
    for (rs.items) |r| alloc.free(r.vec);
    rs.deinit(alloc);
}

test "Provider.embed on empty batch is identity (no-op)" {
    var fake = FakeProvider{ .n_dim = 8 };
    const p = fake.provider();
    try p.embed(&.{});
    try testing.expectEqual(@as(usize, 0), fake.call_count);
}

test "Associativity: embed(a ++ b) ≡ embed(a); embed(b)" {
    const a = testing.allocator;
    var fake = FakeProvider{ .n_dim = 16 };
    const p = fake.provider();

    // Route 1: one call with two jobs.
    var rs1 = std.ArrayList(Result){};
    defer freeResultStore(a, &rs1);
    const j_a = try makeTestJob(a, "first text", 16, &rs1);
    const j_b = try makeTestJob(a, "second text", 16, &rs1);
    try p.embed(&.{ j_a, j_b });

    // Route 2: two calls, one job each.
    var rs2 = std.ArrayList(Result){};
    defer freeResultStore(a, &rs2);
    const j_a2 = try makeTestJob(a, "first text", 16, &rs2);
    const j_b2 = try makeTestJob(a, "second text", 16, &rs2);
    try p.embed(&.{j_a2});
    try p.embed(&.{j_b2});

    // Results must match element-for-element.
    for (rs1.items, rs2.items) |r1, r2| {
        for (r1.vec, r2.vec) |x, y| try testing.expectApproxEqAbs(x, y, 1e-6);
    }
}

test "Order-commutativity: embed(a,b) permutes like embed(b,a)" {
    const a = testing.allocator;
    var fake = FakeProvider{ .n_dim = 8 };
    const p = fake.provider();

    var rs1 = std.ArrayList(Result){};
    defer freeResultStore(a, &rs1);
    const j1a = try makeTestJob(a, "alpha", 8, &rs1);
    const j1b = try makeTestJob(a, "beta", 8, &rs1);
    try p.embed(&.{ j1a, j1b });

    var rs2 = std.ArrayList(Result){};
    defer freeResultStore(a, &rs2);
    const j2a = try makeTestJob(a, "alpha", 8, &rs2);
    const j2b = try makeTestJob(a, "beta", 8, &rs2);
    try p.embed(&.{ j2b, j2a }); // reversed order

    // rs1[0] corresponds to "alpha" (position 0 in first call).
    // rs2[0] also corresponds to "alpha" but was at position 1 in the call.
    for (rs1.items[0].vec, rs2.items[0].vec) |x, y| try testing.expectApproxEqAbs(x, y, 1e-6);
    for (rs1.items[1].vec, rs2.items[1].vec) |x, y| try testing.expectApproxEqAbs(x, y, 1e-6);
}

test "Identity of inputs: same hash → same vector (idempotent)" {
    const a = testing.allocator;
    var fake = FakeProvider{ .n_dim = 16 };
    const p = fake.provider();

    var rs = std.ArrayList(Result){};
    defer freeResultStore(a, &rs);
    const j1 = try makeTestJob(a, "identical", 16, &rs);
    const j2 = try makeTestJob(a, "identical", 16, &rs);
    try p.embed(&.{ j1, j2 });

    for (rs.items[0].vec, rs.items[1].vec) |x, y| try testing.expectEqual(x, y);
}

test "Request.of: hash is content-determined" {
    const r1 = Request.of("hello world");
    const r2 = Request.of("hello world");
    try testing.expectEqual(r1.hash, r2.hash);
    const r3 = Request.of("hello worlx");
    try testing.expect(!std.mem.eql(u8, &r1.hash, &r3.hash));
}

test "NDimMismatch guarded at vtable boundary" {
    const a = testing.allocator;
    var fake = FakeProvider{ .n_dim = 8 };
    const p = fake.provider();
    var rs = std.ArrayList(Result){};
    defer freeResultStore(a, &rs);
    // Intentionally make a result vec with wrong size.
    const vec = try a.alloc(f32, 4); // not 8
    try rs.append(a, .{ .vec = vec });
    const j = Job{ .request = Request.of("x"), .result = &rs.items[0] };
    try testing.expectError(error.NDimMismatch, p.embed(&.{j}));
}

test "BatchTooLarge returned for oversize batch" {
    const a = testing.allocator;
    var fake = FakeProvider{ .n_dim = 4 };
    var p = fake.provider();
    p.max_batch = 2;
    var rs = std.ArrayList(Result){};
    defer freeResultStore(a, &rs);
    const j1 = try makeTestJob(a, "a", 4, &rs);
    const j2 = try makeTestJob(a, "b", 4, &rs);
    const j3 = try makeTestJob(a, "c", 4, &rs);
    try testing.expectError(error.BatchTooLarge, p.embed(&.{ j1, j2, j3 }));
}
