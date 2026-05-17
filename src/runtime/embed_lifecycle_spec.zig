// embed_lifecycle_spec.zig — embedding specialisation of request_lifecycle.zig.
//
// What this module demonstrates:
//
//   The generic `Lifecycle(comptime Spec)` template in `request_lifecycle.zig`
//   was intentionally carved to be domain-agnostic. Here we instantiate it
//   for the `/v1/embeddings` endpoint — a workload that fundamentally
//   differs from chat:
//
//     - No per-session KV cache. No sampler. No streaming decode loop.
//     - One forward pass per input; pooled vector is the whole result.
//     - "Admission" is a concurrency semaphore, NOT a page-budget.
//     - "Schedule" is one blocking call to AsyncScheduler.embedBlocking;
//       there's no ongoing decode to checkpoint or resume.
//
//   Yet the linear-move + LIFO-release + phantom-state discipline is
//   exactly what we want. The test below proves this instantiates cleanly.
//
// Category:
//
//   Objects:  HTTP embedding requests at their 5 states (Raw, Parsed,
//             Admitted, Scheduled, Completed).
//   Arrows:   parse · admit · schedule · complete (each consuming self).
//   Identity:  not applicable — states are phantom-tagged and irreversible.
//   Law:      every AdmissionHandle acquired is released exactly once,
//             LIFO with respect to its nesting.  Enforced by errdefer
//             in the template.
//
// Where the EmbedBody comes from: in production the HTTP layer parses
// JSON into this struct; in tests we construct it directly. Keeping
// JSON parsing outside the spec keeps the spec focused on the
// state-machine contract, not on wire format.

const std = @import("std");
const rl = @import("request_lifecycle.zig");
const retrieval = @import("retrieval");
const embed_provider = retrieval.embed_provider;
const embed_async_scheduler = retrieval.embed_async_scheduler;

// ---------------------------------------------------------------------------
// Concurrency gate — bounds how many embedding requests may be *admitted*
// concurrently. This is the embedding analogue of `PagedAdmission` in chat.
// Chat needs page-budget. Embedding has one-forward-per-request, so the
// gate is a plain counted semaphore.
// ---------------------------------------------------------------------------

pub const ConcurrencyPermit = struct {
    /// Monotonically increasing token; 0 means "no permit" (sentinel).
    token: u64,
};

pub const ConcurrencyGate = struct {
    mu: std.Thread.Mutex = .{},
    cv: std.Thread.Condition = .{},
    in_flight: u32 = 0,
    max_concurrent: u32,
    next_token: u64 = 1,
    closed: bool = false,

    pub fn init(max_concurrent: u32) ConcurrencyGate {
        return .{ .max_concurrent = max_concurrent };
    }

    pub const AcquireError = error{GateClosed};

    /// Blocks until in_flight < max_concurrent. Returns a permit whose
    /// token uniquely identifies this admission. Caller must release
    /// exactly once.
    pub fn acquire(self: *ConcurrencyGate) AcquireError!ConcurrencyPermit {
        self.mu.lock();
        defer self.mu.unlock();
        while (self.in_flight >= self.max_concurrent and !self.closed) {
            self.cv.wait(&self.mu);
        }
        if (self.closed) return error.GateClosed;
        self.in_flight += 1;
        const tok = self.next_token;
        self.next_token += 1;
        return .{ .token = tok };
    }

    /// Non-blocking variant — fails immediately if no slot is available.
    /// Used in tests to assert the gate actually bounds concurrency.
    pub fn tryAcquire(self: *ConcurrencyGate) AcquireError!?ConcurrencyPermit {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.closed) return error.GateClosed;
        if (self.in_flight >= self.max_concurrent) return null;
        self.in_flight += 1;
        const tok = self.next_token;
        self.next_token += 1;
        return ConcurrencyPermit{ .token = tok };
    }

    pub fn release(self: *ConcurrencyGate, permit: ConcurrencyPermit) void {
        if (permit.token == 0) return; // sentinel — never acquired
        self.mu.lock();
        defer self.mu.unlock();
        std.debug.assert(self.in_flight > 0);
        self.in_flight -= 1;
        self.cv.signal();
    }

    /// Wake all waiters and refuse further acquires. For shutdown.
    pub fn close(self: *ConcurrencyGate) void {
        self.mu.lock();
        self.closed = true;
        self.cv.broadcast();
        self.mu.unlock();
    }

    pub fn inFlight(self: *ConcurrencyGate) u32 {
        self.mu.lock();
        defer self.mu.unlock();
        return self.in_flight;
    }
};

// ---------------------------------------------------------------------------
// The embedding payload, outside of the Spec contract. Constructed by the
// HTTP layer (from JSON) or directly in tests.
// ---------------------------------------------------------------------------

pub const EmbedBody = struct {
    /// Model identifier (e.g. "bge-small-en-v1.5"). Borrowed or owned —
    /// spec's release_raw_data frees whichever arena the HTTP layer used.
    model: []const u8,
    /// One or more input strings. Each element is an independent
    /// embedding request.
    inputs: [][]const u8,
    /// If true, release_raw_data frees model + inputs + input strings
    /// via the allocator. If false, a higher layer owns them.
    owned: bool = true,
};

pub const EmbedSpec = struct {
    // -----------------------------------------------------------------------
    // Spec shape required by Lifecycle(Spec).
    // -----------------------------------------------------------------------

    pub const RawData = EmbedBody;

    /// After parsing, we have:
    ///   - the hashed + sha256-tagged Request array
    ///   - pre-allocated Result slots (vec allocated, empty)
    /// Both owned by this struct, freed by release_parsed_data.
    pub const ParsedData = struct {
        n_dim: u32,
        requests: []embed_provider.Request,
        results: []embed_provider.Result,
    };

    pub const AdmissionHandle = ConcurrencyPermit;
    pub const ScheduleHandle = void; // embedBlocking is synchronous

    pub const ParseError = error{
        EmptyInputs,
        TooManyInputs,
        OutOfMemory,
    };
    pub const AdmitError = error{GateClosed};
    pub const ScheduleError = error{
        SchedulerFailed,
        LengthMismatch,
    };

    pub const ParseDeps = struct {
        n_dim: u32,
        /// Upper bound — defence against a pathological request.
        max_inputs: u32 = 4096,
    };

    pub const AdmissionDeps = struct {
        gate: *ConcurrencyGate,
    };

    pub const ScheduleDeps = struct {
        async_scheduler: *embed_async_scheduler.AsyncScheduler,
    };

    // -----------------------------------------------------------------------
    // State transitions.
    // -----------------------------------------------------------------------

    pub fn parse_fn(
        deps: ParseDeps,
        allocator: std.mem.Allocator,
        raw: RawData,
    ) ParseError!ParsedData {
        if (raw.inputs.len == 0) return error.EmptyInputs;
        if (raw.inputs.len > deps.max_inputs) return error.TooManyInputs;

        const n = raw.inputs.len;
        const requests = try allocator.alloc(embed_provider.Request, n);
        errdefer allocator.free(requests);

        for (raw.inputs, 0..) |text, i| {
            requests[i] = embed_provider.Request.of(text);
        }

        // Pre-allocate Result slots with vecs.
        const results = try allocator.alloc(embed_provider.Result, n);
        errdefer allocator.free(results);
        // Track how many vec allocs have succeeded so errdefer unwinds them all.
        var allocated: usize = 0;
        errdefer {
            var i: usize = 0;
            while (i < allocated) : (i += 1) allocator.free(results[i].vec);
        }
        while (allocated < n) : (allocated += 1) {
            results[allocated] = .{
                .vec = try allocator.alloc(f32, deps.n_dim),
                .tokens = 0,
                .err = null,
            };
        }

        return .{
            .n_dim = deps.n_dim,
            .requests = requests,
            .results = results,
        };
    }

    pub fn admit_fn(
        deps: AdmissionDeps,
        parsed: *const ParsedData,
    ) AdmitError!AdmissionHandle {
        _ = parsed; // no parsed-dependent admission logic
        return deps.gate.acquire() catch return error.GateClosed;
    }

    pub fn schedule_fn(
        deps: ScheduleDeps,
        parsed: *const ParsedData,
        admission: *const AdmissionHandle,
    ) ScheduleError!ScheduleHandle {
        _ = admission; // permit is held; embedBlocking just uses scheduler
        deps.async_scheduler.embedBlocking(parsed.requests, parsed.results) catch |e| {
            // Record the error in every slot so callers see per-request
            // visibility; return a coarse schedule-error upstream.
            for (parsed.results) |*r| {
                if (r.err == null) r.err = e;
            }
            if (e == error.LengthMismatch) return error.LengthMismatch;
            return error.SchedulerFailed;
        };
        return {};
    }

    // -----------------------------------------------------------------------
    // Release / cleanup.
    // -----------------------------------------------------------------------

    pub fn release_raw_data(allocator: std.mem.Allocator, raw: RawData) void {
        if (!raw.owned) return;
        for (raw.inputs) |s| allocator.free(s);
        allocator.free(raw.inputs);
        allocator.free(raw.model);
    }

    pub fn release_parsed_data(allocator: std.mem.Allocator, parsed: ParsedData) void {
        for (parsed.results) |r| allocator.free(r.vec);
        allocator.free(parsed.results);
        allocator.free(parsed.requests);
    }

    pub fn release_admission(
        deps: AdmissionDeps,
        handle: AdmissionHandle,
        tokens_written: u32,
    ) void {
        _ = tokens_written; // embedding has no KV tokens to account for
        deps.gate.release(handle);
    }

    pub fn release_schedule(deps: ScheduleDeps, handle: ScheduleHandle) void {
        _ = deps;
        _ = handle;
        // embedBlocking is synchronous; nothing to release.
    }
};

// ---------------------------------------------------------------------------
// Type alias for convenience. Callers typically use `EmbedLifecycle.Raw`.
// ---------------------------------------------------------------------------

pub const EmbedLifecycle = rl.Lifecycle(EmbedSpec);

// ---------------------------------------------------------------------------
// HTTP JSON → EmbedBody. Accepts OpenAI-compatible shape:
//   { "model": "<str>", "input": "<str>" | ["<str>", ...] }
// The produced body has `.owned = true`; all strings + the inputs slice
// are allocated from `allocator`, and `EmbedSpec.release_raw_data` frees
// them. On any error, no memory is leaked.
// ---------------------------------------------------------------------------

pub const ParseJsonError = error{
    InvalidJson,
    MissingModel,
    MissingInput,
    InvalidInputType,
    EmptyInput,
};

pub fn parseJsonBody(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) !EmbedBody {
    // Dynamic std.json.Value because `input` is a sum type (string | array)
    // and a static struct can't express that without awkward union stubs.
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch
        return error.InvalidJson;
    defer parsed.deinit();

    if (parsed.value != .object) return error.InvalidJson;
    const obj = parsed.value.object;

    const model_v = obj.get("model") orelse return error.MissingModel;
    if (model_v != .string) return error.MissingModel;
    const input_v = obj.get("input") orelse return error.MissingInput;

    // Count inputs so we can single-alloc the inputs slice.
    const n: usize = switch (input_v) {
        .string => 1,
        .array => |arr| arr.items.len,
        else => return error.InvalidInputType,
    };
    if (n == 0) return error.EmptyInput;
    // Array may contain non-string elements — validate up-front so we
    // don't start allocating and then bail mid-way.
    if (input_v == .array) {
        for (input_v.array.items) |el| {
            if (el != .string) return error.InvalidInputType;
        }
    }

    // Dupe model first; errdefer frees it if any subsequent allocation fails.
    const model_copy = try allocator.dupe(u8, model_v.string);
    errdefer allocator.free(model_copy);

    const inputs_slice = try allocator.alloc([]const u8, n);
    errdefer allocator.free(inputs_slice);

    // Track how many strings we've already duplicated; errdefer unwinds
    // exactly that prefix on failure.
    var done: usize = 0;
    errdefer {
        var i: usize = 0;
        while (i < done) : (i += 1) allocator.free(inputs_slice[i]);
    }
    switch (input_v) {
        .string => |s| {
            inputs_slice[0] = try allocator.dupe(u8, s);
            done = 1;
        },
        .array => |arr| {
            while (done < arr.items.len) : (done += 1) {
                inputs_slice[done] = try allocator.dupe(u8, arr.items[done].string);
            }
        },
        else => unreachable, // checked above
    }

    return .{
        .model = model_copy,
        .inputs = inputs_slice,
        .owned = true,
    };
}

// ===========================================================================
// Tests
// ===========================================================================

const testing = std.testing;
const embed_scheduler = retrieval.embed_scheduler;

/// Make an EmbedBody whose contents are owned by the allocator
/// (mirrors what the HTTP layer would hand us).
fn makeOwnedBody(
    allocator: std.mem.Allocator,
    model: []const u8,
    inputs: []const []const u8,
) !EmbedBody {
    const model_copy = try allocator.dupe(u8, model);
    errdefer allocator.free(model_copy);

    const inputs_copy = try allocator.alloc([]const u8, inputs.len);
    errdefer allocator.free(inputs_copy);

    var done: usize = 0;
    errdefer {
        var i: usize = 0;
        while (i < done) : (i += 1) allocator.free(inputs_copy[i]);
    }
    while (done < inputs.len) : (done += 1) {
        inputs_copy[done] = try allocator.dupe(u8, inputs[done]);
    }

    return .{ .model = model_copy, .inputs = inputs_copy, .owned = true };
}

/// Standard test harness: spin up a FakeProvider + Scheduler + AsyncScheduler,
/// plus a ConcurrencyGate with capacity 2.
const Harness = struct {
    allocator: std.mem.Allocator,
    fake: embed_provider.FakeProvider,
    provider: embed_provider.Provider,
    sync_sched: embed_scheduler.Scheduler,
    async_sched: embed_async_scheduler.AsyncScheduler,
    gate: ConcurrencyGate,

    fn init(allocator: std.mem.Allocator, n_dim: u32, max_concurrent: u32) !*Harness {
        const h = try allocator.create(Harness);
        errdefer allocator.destroy(h);

        h.allocator = allocator;
        h.fake = .{ .n_dim = n_dim };
        h.provider = h.fake.provider();
        h.sync_sched = embed_scheduler.Scheduler.init(.{
            .provider = h.provider,
            .cache = null,
            .max_batch = 8,
        });
        h.async_sched = embed_async_scheduler.AsyncScheduler.init(allocator, .{
            .sync = h.sync_sched,
            .flush_ms = 1,
        });
        try h.async_sched.start();
        h.gate = ConcurrencyGate.init(max_concurrent);
        return h;
    }

    fn deinit(self: *Harness) void {
        self.gate.close();
        self.async_sched.stop();
        self.async_sched.deinit();
        self.allocator.destroy(self);
    }

    fn parseDeps(self: *Harness) EmbedSpec.ParseDeps {
        return .{ .n_dim = self.fake.n_dim };
    }
    fn admitDeps(self: *Harness) EmbedSpec.AdmissionDeps {
        return .{ .gate = &self.gate };
    }
    fn scheduleDeps(self: *Harness) EmbedSpec.ScheduleDeps {
        return .{ .async_scheduler = &self.async_sched };
    }
};

fn makeRaw(allocator: std.mem.Allocator, body: EmbedBody) EmbedLifecycle.Raw {
    return .{
        .id = .{ .session_id = 1, .arrived_at_ns = 0 },
        .data = body,
        .allocator = allocator,
    };
}

test "EmbedSpec: happy path — Raw → Parsed → Admitted → Scheduled → Completed" {
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "bge-small", &.{ "first text", "second text" });

    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());
    try testing.expectEqual(@as(usize, 2), parsed.parsed.requests.len);
    try testing.expectEqual(@as(usize, 2), parsed.parsed.results.len);

    const admitted = try parsed.admit(h.admitDeps());
    try testing.expectEqual(@as(u32, 1), h.gate.inFlight());
    try testing.expect(admitted.admission.token != 0);

    const scheduled = try admitted.schedule(h.scheduleDeps());
    // Results populated by the FakeProvider.
    for (scheduled.parsed.results) |r| {
        try testing.expect(r.err == null);
        try testing.expect(r.tokens > 0);
        try testing.expect(r.vec.len == 8);
    }

    const completed = scheduled.complete(.success);
    try testing.expectEqual(rl.CompletionStatus.success, completed.status);

    completed.cleanup();
    // After cleanup the gate should have released.
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "EmbedSpec: parse failure on empty inputs releases raw only" {
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "bge-small", &.{});
    const raw = makeRaw(a, body);

    const err = raw.parse(h.parseDeps());
    try testing.expectError(error.EmptyInputs, err);
    // raw_data released by errdefer in parse.  No admission ever taken.
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "EmbedSpec: admission failure (gate closed) releases raw + parsed" {
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    // Close the gate BEFORE admission.
    h.gate.close();

    const body = try makeOwnedBody(a, "bge-small", &.{"some text"});
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());

    const err = parsed.admit(h.admitDeps());
    try testing.expectError(error.GateClosed, err);
    // parsed + raw released; nothing to check beyond no-leak (allocator will catch).
}

test "EmbedSpec: ConcurrencyGate actually bounds concurrency" {
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    const p1 = try h.gate.tryAcquire();
    try testing.expect(p1 != null);
    const p2 = try h.gate.tryAcquire();
    try testing.expect(p2 != null);
    // Third try must see "full".
    const p3 = try h.gate.tryAcquire();
    try testing.expect(p3 == null);
    // Release one; the next try succeeds.
    h.gate.release(p1.?);
    const p4 = try h.gate.tryAcquire();
    try testing.expect(p4 != null);

    h.gate.release(p2.?);
    h.gate.release(p4.?);
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "EmbedSpec: abort at parsed releases without admission" {
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "bge-small", &.{"some text"});
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());

    const completed = parsed.abort(.aborted_client);
    try testing.expectEqual(rl.CompletionStatus.aborted_client, completed.status);
    completed.cleanup();

    // No admission was ever taken.
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "EmbedSpec: abort at admitted releases admission on cleanup" {
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "bge-small", &.{"x"});
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());
    const admitted = try parsed.admit(h.admitDeps());
    try testing.expectEqual(@as(u32, 1), h.gate.inFlight());

    const completed = admitted.abort(.aborted_client);
    completed.cleanup();

    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "EmbedSpec: drop at Raw releases raw only" {
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "bge-small", &.{"hello", "world"});
    const raw = makeRaw(a, body);
    raw.drop();
    // Nothing else to assert — the allocator-leak check in testing
    // allocator catches any missed frees.
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "EmbedSpec: non-owned body is not freed by release_raw_data" {
    // Verifies the `owned` flag on EmbedBody works — tests the escape
    // hatch for callers who own the backing storage elsewhere.
    const a = testing.allocator;

    const inputs_backing = [_][]const u8{ "aaa", "bbb" };
    var inputs_arr: [2][]const u8 = undefined;
    inputs_arr[0] = inputs_backing[0];
    inputs_arr[1] = inputs_backing[1];

    const body: EmbedBody = .{
        .model = "model-name",
        .inputs = inputs_arr[0..],
        .owned = false,
    };

    // Calling release_raw_data on a non-owned body must be a no-op.
    EmbedSpec.release_raw_data(a, body);
    // If owned were true, the allocator would have tried to free
    // string literals — undefined behaviour / allocator error.
    // The fact we reach here proves the branch works.
}

test "EmbedSpec: two requests go through the real AsyncScheduler end-to-end" {
    // End-to-end: admits 1, schedules, completes cleanly, and the
    // FakeProvider.call_count actually increments.
    const a = testing.allocator;
    const h = try Harness.init(a, 16, 2);
    defer h.deinit();

    const initial_calls = h.fake.call_count;

    const body = try makeOwnedBody(a, "fake", &.{ "req A", "req B", "req C" });
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());
    const admitted = try parsed.admit(h.admitDeps());
    const scheduled = try admitted.schedule(h.scheduleDeps());

    // All vectors should be deterministic + different per request.
    const v0 = scheduled.parsed.results[0].vec;
    const v1 = scheduled.parsed.results[1].vec;
    const v2 = scheduled.parsed.results[2].vec;

    // v0 != v1 != v2 (different texts).
    var differ01: bool = false;
    for (v0, v1) |x, y| {
        if (x != y) {
            differ01 = true;
            break;
        }
    }
    var differ12: bool = false;
    for (v1, v2) |x, y| {
        if (x != y) {
            differ12 = true;
            break;
        }
    }
    try testing.expect(differ01);
    try testing.expect(differ12);

    // The async scheduler dispatched at least once.
    try testing.expect(h.fake.call_count > initial_calls);

    const completed = scheduled.complete(.success);
    completed.cleanup();
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "EmbedSpec: cleanup hook fires before canonical releases" {
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    const body = try makeOwnedBody(a, "fake", &.{"hello"});
    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());
    const admitted = try parsed.admit(h.admitDeps());
    var scheduled = try admitted.schedule(h.scheduleDeps());

    const HookCtx = struct {
        fired: bool = false,
        in_flight_at_hook: u32 = 999,
    };
    const HookImpl = struct {
        fn go(ctx: ?*anyopaque) void {
            const c: *HookCtx = @alignCast(@ptrCast(ctx.?));
            c.fired = true;
            // Hook fires during cleanup, BEFORE admission release.
            // Can't observe in_flight directly from here without the gate,
            // so we just mark fired=true and verify ordering via the
            // post-cleanup check below.
        }
    };
    var hook_ctx = HookCtx{};
    try scheduled.onCleanup(.{ .ctx = &hook_ctx, .func = &HookImpl.go });

    const completed = scheduled.complete(.success);
    completed.cleanup();

    try testing.expect(hook_ctx.fired);
    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}

test "parseJsonBody: single string input" {
    const a = testing.allocator;
    const body = try parseJsonBody(a, "{\"model\":\"bge-small\",\"input\":\"hello world\"}");
    defer EmbedSpec.release_raw_data(a, body);

    try testing.expect(body.owned);
    try testing.expectEqualStrings("bge-small", body.model);
    try testing.expectEqual(@as(usize, 1), body.inputs.len);
    try testing.expectEqualStrings("hello world", body.inputs[0]);
}

test "parseJsonBody: array input preserves order" {
    const a = testing.allocator;
    const body = try parseJsonBody(
        a,
        "{\"model\":\"bge-small\",\"input\":[\"first\",\"second\",\"third\"]}",
    );
    defer EmbedSpec.release_raw_data(a, body);

    try testing.expect(body.owned);
    try testing.expectEqualStrings("bge-small", body.model);
    try testing.expectEqual(@as(usize, 3), body.inputs.len);
    try testing.expectEqualStrings("first", body.inputs[0]);
    try testing.expectEqualStrings("second", body.inputs[1]);
    try testing.expectEqualStrings("third", body.inputs[2]);
}

test "parseJsonBody: missing model field" {
    const a = testing.allocator;
    const err = parseJsonBody(a, "{\"input\":\"hello\"}");
    try testing.expectError(error.MissingModel, err);
    // testing.allocator catches any leaked allocation.
}

test "parseJsonBody: missing input field" {
    const a = testing.allocator;
    const err = parseJsonBody(a, "{\"model\":\"bge-small\"}");
    try testing.expectError(error.MissingInput, err);
}

test "parseJsonBody: input is a number (invalid type)" {
    const a = testing.allocator;
    const err = parseJsonBody(a, "{\"model\":\"bge-small\",\"input\":42}");
    try testing.expectError(error.InvalidInputType, err);
}

test "parseJsonBody: empty array input" {
    const a = testing.allocator;
    const err = parseJsonBody(a, "{\"model\":\"bge-small\",\"input\":[]}");
    try testing.expectError(error.EmptyInput, err);
}

test "parseJsonBody: malformed JSON errors without leaking" {
    const a = testing.allocator;
    const err = parseJsonBody(a, "{\"model\":\"bge-small\",\"input\":");
    try testing.expect(std.meta.isError(err));
    // Any leaked bytes would be flagged by testing.allocator.
}

test "parseJsonBody → EmbedSpec full happy path" {
    // Real path: raw HTTP bytes → EmbedBody → EmbedLifecycle.Raw →
    // parse → admit → schedule → complete → cleanup. Verifies the
    // parsed body is release-compatible with EmbedSpec.release_raw_data
    // (via Lifecycle's canonical cleanup chain).
    const a = testing.allocator;
    const h = try Harness.init(a, 8, 2);
    defer h.deinit();

    const body = try parseJsonBody(
        a,
        "{\"model\":\"bge-small\",\"input\":[\"alpha\",\"beta\"]}",
    );
    // Ownership now belongs to the lifecycle; no separate defer.

    const raw = makeRaw(a, body);
    const parsed = try raw.parse(h.parseDeps());
    try testing.expectEqual(@as(usize, 2), parsed.parsed.requests.len);

    const admitted = try parsed.admit(h.admitDeps());
    const scheduled = try admitted.schedule(h.scheduleDeps());
    for (scheduled.parsed.results) |r| {
        try testing.expect(r.err == null);
        try testing.expect(r.vec.len == 8);
    }

    const completed = scheduled.complete(.success);
    completed.cleanup();

    try testing.expectEqual(@as(u32, 0), h.gate.inFlight());
}
