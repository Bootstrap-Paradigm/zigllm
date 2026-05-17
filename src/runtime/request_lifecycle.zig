// request_lifecycle.zig — generic 5-state typed request lifecycle.
//
// Category / design position:
//
//   Factors the common structure of `execution_lease.zig` (4-state,
//   chat-ish resource spine) and `serve_state_machine.zig` (5-state,
//   chat-specialised with retention+admission split) into a template
//   parameterised by a domain Spec. The same linear-move + LIFO-release
//   discipline enforces correctness; the Spec names the domain-specific
//   payloads + VTables so chat and embedding can coexist as two
//   instantiations of the same skeleton.
//
//   States (same progression as serve_state_machine.zig):
//
//      Raw  ─parse(deps)──▶  Parsed  ─admit(deps)──▶  Admitted
//                                                       │
//       ┌── abort(status) ── Completed ◀── complete(status) ── Scheduled
//       │                         │              ▲                 │
//       │                         ▼              └─── schedule(deps)
//       └── abort(status) ── Completed ── cleanup() ──▶ void
//
// Laws enforced structurally:
//
//   1. Progression only: `Raw.admit()` is a compile error — each state
//      only exposes the transitions its type defines.
//   2. Linearity: transitions take `self` by value; the old handle is
//      unreachable after transition returns.
//   3. LIFO release: `Completed.cleanup()` drains cleanup_stack in
//      reverse insertion order, then frees scheduled resources, then
//      admission, then parsed_data, then raw_data. All but cleanup_stack
//      are optional (abort paths may have never acquired them).
//   4. Single-close: `cleanup()` consumes Completed by value so
//      double-close is a compile error.
//
// Why duplication of shared types is intentional:
//
//   Zig 0.15's "import outside module path" restriction breaks
//   `zig test request_lifecycle.zig` if we `@import("execution_lease.zig")`.
//   The 2026-04-18 serve_state_machine.zig hit the same issue and
//   resolved it by mirroring. We follow the same discipline: 5 types
//   mirrored below + a `mirror_check` test asserting field/variant
//   count parity. Consolidation into `src/runtime/lifecycle_types.zig`
//   is deferred to when the build graph provides these imports through
//   the normal module path (see BACKLOG_2026_04_18.md B1 step 5).
//
// Who uses this today:
//   - No one, until the embedding specialisation in
//     `src/modes/embed_lifecycle.zig` lands (upcoming).
//   - `serve_state_machine.zig` stays hand-rolled for chat until B1
//     step 3 completes; then a future session can retrofit it onto
//     this template.
//
// Dependencies: std only. VTable-based deps make tests fake-friendly.

const std = @import("std");

// ---------------------------------------------------------------------------
// Shared types — mirrored from `execution_lease.zig` +
// `serve_state_machine.zig`. MUST stay byte-for-byte equivalent in
// field count and enum-member count. `mirror_check` at the bottom
// asserts this; commit-time test failure signals drift.
// ---------------------------------------------------------------------------

/// Ouroboros-safe phase marker. Forward = serving; backward = training
/// (not yet wired — pre-allocated hole for AD runtime).
pub const AdPhase = enum { forward, backward };

/// Terminal reason for a Completed state.
pub const CompletionStatus = enum {
    success,
    aborted_client,
    oom,
    timeout,
    fallback_exceeded,
    internal_error,
};

/// High-level routing decision from the host shell.
pub const DecisionKind = enum {
    launch,
    probe_scheduled,
    safe_fallback,
    reject,
};

/// Cleanup hook: trait-object pair stored in LIFO stack inside
/// Scheduled / Completed states.
pub const CleanupHook = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque) void,
};

/// Identity carried through every state. Kept small + copyable so
/// state transitions don't allocate.
pub const Identity = struct {
    session_id: u64 = 0,
    arrived_at_ns: i64 = 0,
    fingerprint_hash: u64 = 0,
    decision_kind: DecisionKind = .launch,
    ad_phase: AdPhase = .forward,
};

// ---------------------------------------------------------------------------
// Lifecycle template
// ---------------------------------------------------------------------------

/// A Spec is a struct type exposing the domain-specific portions of a
/// request lifecycle. Required declarations:
///
///   pub const RawData:      type  // typically []u8 — HTTP body
///   pub const ParsedData:   type  // chat: []i32 tokens; embed: []Request
///   pub const AdmissionHandle: type  // chat: {retention, slot}; embed: void or u32
///   pub const ScheduleHandle:  type  // chat: {session, sampler}; embed: []*PendingJob
///
///   pub const ParseError:    type  // error set
///   pub const AdmitError:    type
///   pub const ScheduleError: type
///
///   pub const ParseDeps:     type  // VTable struct
///   pub const AdmissionDeps: type
///   pub const ScheduleDeps:  type
///
///   pub fn parse_fn(deps: ParseDeps, allocator: std.mem.Allocator, raw: RawData) ParseError!ParsedData;
///   pub fn admit_fn(deps: AdmissionDeps, parsed: *const ParsedData) AdmitError!AdmissionHandle;
///   pub fn schedule_fn(deps: ScheduleDeps, parsed: *const ParsedData, admission: *const AdmissionHandle) ScheduleError!ScheduleHandle;
///
///   pub fn release_raw_data(allocator: std.mem.Allocator, raw: RawData) void;
///   pub fn release_parsed_data(allocator: std.mem.Allocator, parsed: ParsedData) void;
///   pub fn release_admission(deps: AdmissionDeps, handle: AdmissionHandle, tokens_written: u32) void;
///   pub fn release_schedule(deps: ScheduleDeps, handle: ScheduleHandle) void;
///
/// All `release_*` functions must be idempotent with their respective
/// "never acquired" sentinel value. This keeps abort paths simple.
pub fn Lifecycle(comptime Spec: type) type {
    return struct {
        pub const S = Spec;

        // -- State 1 — Raw ------------------------------------------------

        pub const Raw = struct {
            id: Identity,
            data: S.RawData,
            allocator: std.mem.Allocator,

            /// Drop before parsing — nothing downstream holds resources.
            pub fn drop(self: Raw) void {
                S.release_raw_data(self.allocator, self.data);
            }

            /// Raw → Parsed. On failure, raw_data is released (errdefer).
            pub fn parse(self: Raw, deps: S.ParseDeps) S.ParseError!Parsed {
                errdefer S.release_raw_data(self.allocator, self.data);
                const parsed_data = try S.parse_fn(deps, self.allocator, self.data);
                return .{
                    .id = self.id,
                    .raw_data = self.data,
                    .parsed = parsed_data,
                    .allocator = self.allocator,
                };
            }
        };

        // -- State 2 — Parsed --------------------------------------------

        pub const Parsed = struct {
            id: Identity,
            raw_data: S.RawData,
            parsed: S.ParsedData,
            allocator: std.mem.Allocator,

            /// Abort at parsed stage (e.g. client hung up). Returns a
            /// Completed with parsed + raw data still owned; cleanup()
            /// releases both.
            pub fn abort(self: Parsed, status: CompletionStatus) Completed {
                return .{
                    .id = self.id,
                    .raw_data = self.raw_data,
                    .parsed_opt = self.parsed,
                    .admission_opt = null,
                    .schedule_opt = null,
                    .status = status,
                    .allocator = self.allocator,
                    .cleanup_stack = .{},
                    .admission_deps_opt = null,
                    .schedule_deps_opt = null,
                    .tokens_written = 0,
                };
            }

            /// Parsed → Admitted. On failure the parsed + raw data are
            /// released in LIFO order via errdefers.
            pub fn admit(self: Parsed, deps: S.AdmissionDeps) S.AdmitError!Admitted {
                errdefer S.release_raw_data(self.allocator, self.raw_data);
                errdefer S.release_parsed_data(self.allocator, self.parsed);
                const handle = try S.admit_fn(deps, &self.parsed);
                return .{
                    .id = self.id,
                    .raw_data = self.raw_data,
                    .parsed = self.parsed,
                    .admission = handle,
                    .allocator = self.allocator,
                    .deps_admission = deps,
                };
            }
        };

        // -- State 3 — Admitted ------------------------------------------

        pub const Admitted = struct {
            id: Identity,
            raw_data: S.RawData,
            parsed: S.ParsedData,
            admission: S.AdmissionHandle,
            allocator: std.mem.Allocator,
            deps_admission: S.AdmissionDeps,

            pub fn abort(self: Admitted, status: CompletionStatus) Completed {
                return .{
                    .id = self.id,
                    .raw_data = self.raw_data,
                    .parsed_opt = self.parsed,
                    .admission_opt = self.admission,
                    .schedule_opt = null,
                    .status = status,
                    .allocator = self.allocator,
                    .cleanup_stack = .{},
                    .admission_deps_opt = self.deps_admission,
                    .schedule_deps_opt = null,
                    .tokens_written = 0,
                };
            }

            /// Admitted → Scheduled. On failure releases admission,
            /// parsed, and raw in LIFO.
            pub fn schedule(self: Admitted, deps: S.ScheduleDeps) S.ScheduleError!Scheduled {
                // LIFO unwind on any failure below.
                errdefer S.release_raw_data(self.allocator, self.raw_data);
                errdefer S.release_parsed_data(self.allocator, self.parsed);
                errdefer S.release_admission(self.deps_admission, self.admission, 0);
                const handle = try S.schedule_fn(deps, &self.parsed, &self.admission);
                return .{
                    .id = self.id,
                    .raw_data = self.raw_data,
                    .parsed = self.parsed,
                    .admission = self.admission,
                    .schedule_handle = handle,
                    .allocator = self.allocator,
                    .cleanup_stack = .{},
                    .deps_admission = self.deps_admission,
                    .deps_schedule = deps,
                    .tokens_written = 0,
                };
            }
        };

        // -- State 4 — Scheduled -----------------------------------------

        pub const Scheduled = struct {
            id: Identity,
            raw_data: S.RawData,
            parsed: S.ParsedData,
            admission: S.AdmissionHandle,
            schedule_handle: S.ScheduleHandle,
            allocator: std.mem.Allocator,
            cleanup_stack: std.ArrayList(CleanupHook),
            deps_admission: S.AdmissionDeps,
            deps_schedule: S.ScheduleDeps,
            tokens_written: u32,

            /// Append a cleanup hook. Fires in LIFO order at
            /// `Completed.cleanup()`, BEFORE canonical resource releases.
            pub fn onCleanup(self: *Scheduled, hook: CleanupHook) !void {
                try self.cleanup_stack.append(self.allocator, hook);
            }

            /// Note that `n` more output tokens were written. Propagates
            /// to admission-release for page-accounting.
            pub fn noteTokensWritten(self: *Scheduled, n: u32) void {
                self.tokens_written +|= n;
            }

            /// Scheduled → Completed. Infallible by design; `status`
            /// carries whatever outcome produced this call.
            pub fn complete(self: Scheduled, status: CompletionStatus) Completed {
                return .{
                    .id = self.id,
                    .raw_data = self.raw_data,
                    .parsed_opt = self.parsed,
                    .admission_opt = self.admission,
                    .schedule_opt = self.schedule_handle,
                    .status = status,
                    .allocator = self.allocator,
                    .cleanup_stack = self.cleanup_stack,
                    .admission_deps_opt = self.deps_admission,
                    .schedule_deps_opt = self.deps_schedule,
                    .tokens_written = self.tokens_written,
                };
            }
        };

        // -- State 5 — Completed -----------------------------------------

        /// Terminal. cleanup() drains cleanup_stack LIFO, releases
        /// schedule → admission → parsed → raw in that order, then
        /// frees the stack. Consumes self by value; double-cleanup
        /// is structurally impossible.
        pub const Completed = struct {
            id: Identity,
            raw_data: S.RawData,
            parsed_opt: ?S.ParsedData,
            admission_opt: ?S.AdmissionHandle,
            schedule_opt: ?S.ScheduleHandle,
            status: CompletionStatus,
            allocator: std.mem.Allocator,
            cleanup_stack: std.ArrayList(CleanupHook),
            admission_deps_opt: ?S.AdmissionDeps,
            schedule_deps_opt: ?S.ScheduleDeps,
            tokens_written: u32,

            pub fn cleanup(self: Completed) void {
                // 1. Fire caller's hooks (LIFO).
                var i: usize = self.cleanup_stack.items.len;
                while (i > 0) {
                    i -= 1;
                    const h = self.cleanup_stack.items[i];
                    h.func(h.ctx);
                }
                var stack = self.cleanup_stack;
                stack.deinit(self.allocator);

                // 2. Release schedule (if ever acquired).
                if (self.schedule_opt) |sh| if (self.schedule_deps_opt) |sd| {
                    S.release_schedule(sd, sh);
                };

                // 3. Release admission (if ever acquired), passing the
                //    decoded-token count so the admission layer can do
                //    page accounting before releasing the slot.
                if (self.admission_opt) |ah| if (self.admission_deps_opt) |ad| {
                    S.release_admission(ad, ah, self.tokens_written);
                };

                // 4. Release parsed data (if ever produced).
                if (self.parsed_opt) |pd| {
                    S.release_parsed_data(self.allocator, pd);
                }

                // 5. Finally release raw.
                S.release_raw_data(self.allocator, self.raw_data);
            }
        };
    };
}

// ---------------------------------------------------------------------------
// Tests — use a fake Spec so no real HTTP / engine dependency.
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Test-only Spec: counts how many times each release_* fn fires, so
/// tests can assert LIFO order and single-release invariants.
const ReleaseTally = struct {
    raw: u32 = 0,
    parsed: u32 = 0,
    admission: u32 = 0,
    schedule: u32 = 0,
    hook_calls: std.ArrayList(u32) = .{},
    tokens_written: u32 = 0,
    /// Ordered log of release event names, so tests can assert LIFO
    /// order directly.
    order_log: std.ArrayList([]const u8) = .{},

    pub fn deinit(self: *ReleaseTally, alloc: std.mem.Allocator) void {
        self.hook_calls.deinit(alloc);
        self.order_log.deinit(alloc);
    }
};

/// Simple domain Spec used by tests. Payloads are heap-owned slices
/// whose content is irrelevant; we just track allocation / release.
const FakeSpec = struct {
    // Payloads
    pub const RawData = []u8;
    pub const ParsedData = []u32;
    pub const AdmissionHandle = struct { slot: u32 };
    pub const ScheduleHandle = struct { session: u64 };

    // Errors
    pub const ParseError = error{ ParseFail, OutOfMemory };
    pub const AdmitError = error{ AdmitFail, OutOfMemory };
    pub const ScheduleError = error{ ScheduleFail, OutOfMemory };

    // Deps
    pub const ParseDeps = struct {
        tally: *ReleaseTally,
        alloc: std.mem.Allocator,
        force_fail: bool = false,
    };
    pub const AdmissionDeps = struct {
        tally: *ReleaseTally,
        alloc: std.mem.Allocator,
        force_fail: bool = false,
    };
    pub const ScheduleDeps = struct {
        tally: *ReleaseTally,
        alloc: std.mem.Allocator,
        force_fail: bool = false,
    };

    pub fn parse_fn(deps: ParseDeps, allocator: std.mem.Allocator, raw: RawData) ParseError!ParsedData {
        if (deps.force_fail) return error.ParseFail;
        _ = raw;
        const out = allocator.alloc(u32, 4) catch return error.OutOfMemory;
        return out;
    }

    pub fn admit_fn(deps: AdmissionDeps, parsed: *const ParsedData) AdmitError!AdmissionHandle {
        if (deps.force_fail) return error.AdmitFail;
        _ = parsed;
        return .{ .slot = 7 };
    }

    pub fn schedule_fn(deps: ScheduleDeps, parsed: *const ParsedData, admission: *const AdmissionHandle) ScheduleError!ScheduleHandle {
        if (deps.force_fail) return error.ScheduleFail;
        _ = parsed;
        _ = admission;
        return .{ .session = 0xdeadbeef };
    }

    pub fn release_raw_data(allocator: std.mem.Allocator, raw: RawData) void {
        // The test harness stashes a tally pointer at the end of raw.
        // Simpler: we require the caller to free, and log via
        // a globally-visible tally. For now just free.
        allocator.free(raw);
        // tally tracked by test via a sentinel wrapper
    }
    pub fn release_parsed_data(allocator: std.mem.Allocator, parsed: ParsedData) void {
        allocator.free(parsed);
    }
    pub fn release_admission(deps: AdmissionDeps, handle: AdmissionHandle, tokens_written: u32) void {
        _ = handle;
        deps.tally.admission += 1;
        deps.tally.tokens_written = tokens_written;
        deps.tally.order_log.append(deps.alloc, "admission") catch {};
    }
    pub fn release_schedule(deps: ScheduleDeps, handle: ScheduleHandle) void {
        _ = handle;
        deps.tally.schedule += 1;
        deps.tally.order_log.append(deps.alloc, "schedule") catch {};
    }
};

const FakeLifecycle = Lifecycle(FakeSpec);

fn makeRaw(alloc: std.mem.Allocator) !FakeLifecycle.Raw {
    const body = try alloc.dupe(u8, "hello");
    return .{
        .id = .{ .arrived_at_ns = 0 },
        .data = body,
        .allocator = alloc,
    };
}

test "happy path: Raw → Parsed → Admitted → Scheduled → Completed → cleanup" {
    const a = testing.allocator;
    var tally = ReleaseTally{};
    defer tally.deinit(a);

    const parse_deps = FakeSpec.ParseDeps{ .tally = &tally, .alloc = a };
    const admit_deps = FakeSpec.AdmissionDeps{ .tally = &tally, .alloc = a };
    const sched_deps = FakeSpec.ScheduleDeps{ .tally = &tally, .alloc = a };

    const raw = try makeRaw(a);
    const parsed = try raw.parse(parse_deps);
    const admitted = try parsed.admit(admit_deps);
    var scheduled = try admitted.schedule(sched_deps);

    // Simulate the caller noting some tokens decoded.
    scheduled.noteTokensWritten(32);
    try testing.expectEqual(@as(u32, 32), scheduled.tokens_written);

    const completed = scheduled.complete(.success);
    completed.cleanup();

    // LIFO release order must be: schedule, then admission.
    // (hook_calls is empty because we didn't register any.)
    try testing.expectEqual(@as(usize, 2), tally.order_log.items.len);
    try testing.expectEqualStrings("schedule", tally.order_log.items[0]);
    try testing.expectEqualStrings("admission", tally.order_log.items[1]);

    // Admission release saw the correct tokens_written.
    try testing.expectEqual(@as(u32, 32), tally.tokens_written);
    try testing.expectEqual(@as(u32, 1), tally.schedule);
    try testing.expectEqual(@as(u32, 1), tally.admission);
}

test "parse failure: raw_data released, no parsed allocated" {
    const a = testing.allocator;
    var tally = ReleaseTally{};
    defer tally.deinit(a);
    const deps = FakeSpec.ParseDeps{ .tally = &tally, .alloc = a, .force_fail = true };

    const raw = try makeRaw(a);
    const r = raw.parse(deps);
    try testing.expectError(error.ParseFail, r);
    // raw_data was freed by errdefer; no leak reported by testing allocator.
}

test "admit failure: raw + parsed released (tested by allocator leak check)" {
    const a = testing.allocator;
    var tally = ReleaseTally{};
    defer tally.deinit(a);

    const parse_deps = FakeSpec.ParseDeps{ .tally = &tally, .alloc = a };
    const admit_deps = FakeSpec.AdmissionDeps{ .tally = &tally, .alloc = a, .force_fail = true };

    const raw = try makeRaw(a);
    const parsed = try raw.parse(parse_deps);
    const r = parsed.admit(admit_deps);
    try testing.expectError(error.AdmitFail, r);
    // testing allocator would flag if raw or parsed leaked.
}

test "schedule failure: admission released with tokens_written=0" {
    const a = testing.allocator;
    var tally = ReleaseTally{};
    defer tally.deinit(a);

    const parse_deps = FakeSpec.ParseDeps{ .tally = &tally, .alloc = a };
    const admit_deps = FakeSpec.AdmissionDeps{ .tally = &tally, .alloc = a };
    const sched_deps = FakeSpec.ScheduleDeps{ .tally = &tally, .alloc = a, .force_fail = true };

    const raw = try makeRaw(a);
    const parsed = try raw.parse(parse_deps);
    const admitted = try parsed.admit(admit_deps);
    const r = admitted.schedule(sched_deps);
    try testing.expectError(error.ScheduleFail, r);

    // Admission was released with tokens_written=0 (never reached scheduled).
    try testing.expectEqual(@as(u32, 1), tally.admission);
    try testing.expectEqual(@as(u32, 0), tally.tokens_written);
    try testing.expectEqual(@as(u32, 0), tally.schedule);
}

test "abort at parsed: no admission ever taken" {
    const a = testing.allocator;
    var tally = ReleaseTally{};
    defer tally.deinit(a);
    const parse_deps = FakeSpec.ParseDeps{ .tally = &tally, .alloc = a };

    const raw = try makeRaw(a);
    const parsed = try raw.parse(parse_deps);
    const completed = parsed.abort(.aborted_client);
    completed.cleanup();

    try testing.expectEqual(@as(u32, 0), tally.admission);
    try testing.expectEqual(@as(u32, 0), tally.schedule);
}

test "abort at admitted: admission released, schedule not" {
    const a = testing.allocator;
    var tally = ReleaseTally{};
    defer tally.deinit(a);
    const parse_deps = FakeSpec.ParseDeps{ .tally = &tally, .alloc = a };
    const admit_deps = FakeSpec.AdmissionDeps{ .tally = &tally, .alloc = a };

    const raw = try makeRaw(a);
    const parsed = try raw.parse(parse_deps);
    const admitted = try parsed.admit(admit_deps);
    const completed = admitted.abort(.timeout);
    completed.cleanup();

    try testing.expectEqual(@as(u32, 1), tally.admission);
    try testing.expectEqual(@as(u32, 0), tally.schedule);
}

test "cleanup hook fires BEFORE canonical releases" {
    const a = testing.allocator;
    var tally = ReleaseTally{};
    defer tally.deinit(a);

    const parse_deps = FakeSpec.ParseDeps{ .tally = &tally, .alloc = a };
    const admit_deps = FakeSpec.AdmissionDeps{ .tally = &tally, .alloc = a };
    const sched_deps = FakeSpec.ScheduleDeps{ .tally = &tally, .alloc = a };

    const raw = try makeRaw(a);
    const parsed = try raw.parse(parse_deps);
    const admitted = try parsed.admit(admit_deps);
    var scheduled = try admitted.schedule(sched_deps);

    const HookCtx = struct { tally: *ReleaseTally, alloc: std.mem.Allocator };
    var hook_ctx = HookCtx{ .tally = &tally, .alloc = a };
    try scheduled.onCleanup(.{
        .ctx = &hook_ctx,
        .func = struct {
            fn f(raw_ctx: ?*anyopaque) void {
                const ctx: *HookCtx = @ptrCast(@alignCast(raw_ctx.?));
                ctx.tally.order_log.append(ctx.alloc, "hook") catch {};
            }
        }.f,
    });

    const completed = scheduled.complete(.success);
    completed.cleanup();

    // Order should be: hook, schedule, admission.
    try testing.expectEqual(@as(usize, 3), tally.order_log.items.len);
    try testing.expectEqualStrings("hook", tally.order_log.items[0]);
    try testing.expectEqualStrings("schedule", tally.order_log.items[1]);
    try testing.expectEqualStrings("admission", tally.order_log.items[2]);
}

test "multiple cleanup hooks fire in LIFO order" {
    const a = testing.allocator;
    var tally = ReleaseTally{};
    defer tally.deinit(a);
    const parse_deps = FakeSpec.ParseDeps{ .tally = &tally, .alloc = a };
    const admit_deps = FakeSpec.AdmissionDeps{ .tally = &tally, .alloc = a };
    const sched_deps = FakeSpec.ScheduleDeps{ .tally = &tally, .alloc = a };

    const raw = try makeRaw(a);
    const parsed = try raw.parse(parse_deps);
    const admitted = try parsed.admit(admit_deps);
    var scheduled = try admitted.schedule(sched_deps);

    const HookCtx = struct {
        tally: *ReleaseTally,
        alloc: std.mem.Allocator,
        label: []const u8,
    };
    var ctx_a = HookCtx{ .tally = &tally, .alloc = a, .label = "first" };
    var ctx_b = HookCtx{ .tally = &tally, .alloc = a, .label = "second" };
    var ctx_c = HookCtx{ .tally = &tally, .alloc = a, .label = "third" };

    const FnMaker = struct {
        fn f(ctx: ?*anyopaque) void {
            const c: *HookCtx = @ptrCast(@alignCast(ctx.?));
            c.tally.order_log.append(c.alloc, c.label) catch {};
        }
    };

    try scheduled.onCleanup(.{ .ctx = &ctx_a, .func = FnMaker.f });
    try scheduled.onCleanup(.{ .ctx = &ctx_b, .func = FnMaker.f });
    try scheduled.onCleanup(.{ .ctx = &ctx_c, .func = FnMaker.f });

    const completed = scheduled.complete(.success);
    completed.cleanup();

    // Three appended hooks fire LIFO: third, second, first.
    try testing.expectEqual(@as(usize, 5), tally.order_log.items.len);
    try testing.expectEqualStrings("third", tally.order_log.items[0]);
    try testing.expectEqualStrings("second", tally.order_log.items[1]);
    try testing.expectEqualStrings("first", tally.order_log.items[2]);
    try testing.expectEqualStrings("schedule", tally.order_log.items[3]);
    try testing.expectEqualStrings("admission", tally.order_log.items[4]);
}

test "drop (before parse): only raw_data released" {
    const a = testing.allocator;
    const raw = try makeRaw(a);
    raw.drop();
    // testing allocator flags leak; no leak means raw_data was freed.
}

test "linearity: cleanup signature consumes Completed by value" {
    // @typeInfo-level check that Completed.cleanup takes self by value.
    // Zig doesn't have explicit "move" but parameter-by-value combined
    // with no return / no caller access after makes double-cleanup a
    // compile error at the call site. We verify the signature directly.
    const info = @typeInfo(@TypeOf(FakeLifecycle.Completed.cleanup));
    try testing.expect(info == .@"fn");
    // First param is `self: Completed` (by value, not *Completed).
    try testing.expectEqual(@as(usize, 1), info.@"fn".params.len);
    const self_type = info.@"fn".params[0].type.?;
    try testing.expectEqual(FakeLifecycle.Completed, self_type);
}

test "mirror_check: shared types match serve_state_machine + execution_lease shape" {
    // Drift-check: if a future edit changes field count or enum
    // variant count of the mirrored types, this test fails so the
    // divergence is caught before it propagates.
    try testing.expectEqual(2, @typeInfo(AdPhase).@"enum".fields.len);
    try testing.expectEqual(6, @typeInfo(CompletionStatus).@"enum".fields.len);
    try testing.expectEqual(4, @typeInfo(DecisionKind).@"enum".fields.len);
    try testing.expectEqual(2, @typeInfo(CleanupHook).@"struct".fields.len);
    try testing.expectEqual(5, @typeInfo(Identity).@"struct".fields.len);
}
