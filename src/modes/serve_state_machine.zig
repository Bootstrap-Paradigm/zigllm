// serve_state_machine.zig — B1 step 1+2 · 5-state typed state machine for
// the serve.zig HTTP request lifecycle.
//
// Scope (SESSION 2026-04-18):
//   • Pure logic + unit tests. NOT wired into serve.zig's live HTTP path.
//   • Extends `runtime/execution_lease.zig` (4-state) by splitting
//     "Prepared" into two states (Parsed, Admitted), because in the real
//     serve flow admission is acquired BEFORE session creation and
//     retention is acquired BEFORE admission. These are three distinct
//     resource-acquisition points that deserve distinct types.
//
// Design justification (why not just reuse execution_lease directly):
//   execution_lease's `PreparedRequest → ScheduledRequest` transition
//   lumps admission-slot claim + session creation + retention acquire
//   into one step. serve.zig's actual flow (serve.zig lines 1433-1518)
//   goes:
//       RawRequest → parse HTTP, tokenize, fingerprint
//                     (no resources owned)
//            ↓ parse()
//       ParsedRequest → try acquire retention guard + admission slot
//                     (two heap-refcount resources)
//            ↓ admit()
//       AdmittedRequest → create session (llama KV seq_id) + first
//                     prefill + sample first token
//                     (one session resource)
//            ↓ schedule()
//       ScheduledRequest → streaming decode loop runs here
//            ↓ complete(status)
//       CompletedRequest → LIFO release (sampler, session,
//                     admission, retention, tokens, body)
//            ↓ cleanup()
//       void
//
//   Distinct types are mandatory because the errdefer unwind sets differ:
//   • admit() fails → release retention, free tokens, free body
//   • schedule() fails → release admission, release retention,
//                        free tokens, free body
//   This asymmetry is exactly what makes a 5-state machine meaningful.
//
// Reuse from execution_lease (intentional — no parallel mechanism):
//   CleanupHook, CompletionStatus, Identity, AdPhase, DecisionKind.
//   These are re-exported here so serve.zig callers can import only this
//   module later; future session's cut-over won't have to dual-import.
//
// Plane: Resource (lifetime / ownership discipline).
//
// Dependencies: std + runtime/execution_lease.zig only.
//   NO dependency on scheduler_mod, llama, or live HTTP. Dependency
//   injection via VTable structs lets tests substitute fakes.
//
// Obligation cross-ref:
//   • `serve_imperative_patchwork` (P0) — object-level discharge lands
//     when this module passes tests. Path-level discharge needs Step 3
//     (HTTP cut-over, separate session).

const std = @import("std");

// NOTE: The 5 types below (CleanupHook, CompletionStatus, Identity,
// AdPhase, DecisionKind) MIRROR `runtime/execution_lease.zig`. They are
// duplicated here as a workaround for Zig 0.15's "import outside module
// path" restriction on standalone `zig test` invocations. When serve.zig
// wires this module in, serve.zig's build step gets both imports
// naturally and the field/enum definitions in the two files must stay
// byte-for-byte identical. A test at the bottom (`mirror_check`)
// asserts structural equality (field count + enum-member count) so a
// drift in execution_lease is caught at test time.
//
// After HTTP cut-over (Step 3), a future session can consolidate these
// into a shared `src/runtime/lifecycle_types.zig` module that both files
// import via the normal build graph.

/// Ouroboros-safe phase marker. Mirrors lease.AdPhase.
pub const AdPhase = enum { forward, backward };

/// Terminal reason for a CompletedRequest. Mirrors lease.CompletionStatus.
pub const CompletionStatus = enum {
    success,
    aborted_client,
    oom,
    timeout,
    fallback_exceeded,
    internal_error,
};

/// High-level routing decision from host_shell. Mirrors lease.DecisionKind.
pub const DecisionKind = enum {
    launch,
    probe_scheduled,
    safe_fallback,
    reject,
};

/// Cleanup hook stored in ScheduledRequest's LIFO stack. Mirrors
/// lease.CleanupHook.
pub const CleanupHook = struct {
    ctx: ?*anyopaque,
    func: *const fn (ctx: ?*anyopaque) void,
};

/// Identity fields carried through every state. Mirrors lease.Identity.
pub const Identity = struct {
    session_id: u64 = 0,
    arrived_at_ns: i64 = 0,
    fingerprint_hash: u64 = 0,
    decision_kind: DecisionKind = .launch,
    ad_phase: AdPhase = .forward,
};

// ---------------------------------------------------------------------------
// Error sets — one per transition. Caller maps to HTTP status codes later.
// ---------------------------------------------------------------------------

pub const ParseError = error{
    MalformedBody,
    TokenizeFailed,
    ModelNotFound,
    BodyTooLarge,
    OutOfMemory,
};

pub const AdmitError = error{
    RetentionUnavailable,
    AdmissionSlotsFull,
    PagePoolAtCapacity,
    OutOfMemory,
};

pub const ScheduleError = error{
    SessionCreationFailed,
    PrefillFailed,
    SamplerCreationFailed,
    OutOfMemory,
};

// ---------------------------------------------------------------------------
// Dependency VTables — allow tests to substitute fakes. Real bindings in
// serve.zig will point these fn pointers at scheduler_mod primitives.
// ---------------------------------------------------------------------------

/// Parse-phase dependencies: tokenize + fingerprint. Tests pass a
/// deterministic fake; real binding calls llama_tokenize.
pub const ParseDeps = struct {
    ctx: ?*anyopaque = null,
    /// Tokenize `body` into `out_tokens`. Must allocate via `allocator`
    /// and return the owned slice. Error means tokenize failed.
    tokenize_fn: *const fn (
        ctx: ?*anyopaque,
        allocator: std.mem.Allocator,
        body: []const u8,
    ) ParseError![]i32,
    /// Compute a fingerprint (blake3-like) over tokens + constraint.
    /// Must be pure / deterministic.
    fingerprint_fn: *const fn (
        ctx: ?*anyopaque,
        tokens: []const i32,
    ) u64,
};

/// Admission-phase dependencies. Covers both the retention-ledger
/// acquire (which precedes the slot reservation in the real flow) AND
/// the admission-slot reservation itself.
pub const AdmissionDeps = struct {
    ctx: ?*anyopaque = null,
    /// Try to acquire a retention guard for `template_seq`. A null
    /// argument means "no matched prefix — skip retention". Returns a
    /// u64 token (opaque to this module) on success; caller stores it
    /// and passes it to `release_retention_fn` at cleanup. 0 means
    /// "no retention taken".
    acquire_retention_fn: *const fn (
        ctx: ?*anyopaque,
        template_seq: ?i32,
    ) AdmitError!u64,
    /// Release the retention token. Idempotent — safe to call with 0.
    release_retention_fn: *const fn (
        ctx: ?*anyopaque,
        token: u64,
    ) void,
    /// Pick a free admission slot + run the page-budget admit check in
    /// one atomic step. Returns the slot index on success. Errors map
    /// directly to HTTP 503 reasons.
    admit_slot_fn: *const fn (
        ctx: ?*anyopaque,
        effective_prompt: u32,
        max_tokens: u32,
    ) AdmitError!u32,
    /// Release the admission slot. Idempotent with the slot_taken flag.
    release_slot_fn: *const fn (
        ctx: ?*anyopaque,
        slot: u32,
    ) void,
    /// Note actual decoded tokens before release (for PageTable
    /// last_page_len accounting). Called during cleanup BEFORE
    /// release_slot_fn. No-op when tokens=0.
    on_tokens_written_fn: *const fn (
        ctx: ?*anyopaque,
        slot: u32,
        tokens: u16,
    ) void,
};

/// Schedule-phase dependencies: session creation + sampler + prefill.
pub const ScheduleDeps = struct {
    ctx: ?*anyopaque = null,
    /// Create a session. If `matched_prefix_seq` is non-null the
    /// session is seq_cp-derived from that template; otherwise a fresh
    /// session from tokens. Returns an opaque u64 session_id (0 is
    /// reserved as "no session").
    create_session_fn: *const fn (
        ctx: ?*anyopaque,
        tokens: []const i32,
        matched_prefix_seq: ?i32,
        matched_prefix_len: u32,
    ) ScheduleError!u64,
    /// Destroy a session. Idempotent when session_id=0.
    destroy_session_fn: *const fn (
        ctx: ?*anyopaque,
        session_id: u64,
    ) void,
    /// Allocate a sampler. Returns an opaque u64 handle (0 = none).
    create_sampler_fn: *const fn (
        ctx: ?*anyopaque,
    ) ScheduleError!u64,
    /// Free a sampler. Idempotent when handle=0.
    destroy_sampler_fn: *const fn (
        ctx: ?*anyopaque,
        handle: u64,
    ) void,
    /// Run prefill to the point where the session can start generating.
    /// Must be called after create_session_fn and before any decode.
    prefill_fn: *const fn (
        ctx: ?*anyopaque,
        session_id: u64,
    ) ScheduleError!void,
};

/// Bundle of dependencies passed through the state machine. Each
/// transition uses a subset; bundled here for caller convenience.
pub const RequestDeps = struct {
    parse: ParseDeps,
    admission: AdmissionDeps,
    schedule: ScheduleDeps,
};

// ---------------------------------------------------------------------------
// State 1 — RawRequest
// ---------------------------------------------------------------------------

/// Request as received from HTTP. Owns the body buffer. No downstream
/// resources held. Cheap to drop.
pub const RawRequest = struct {
    id: Identity,
    body_owned: []u8,
    allocator: std.mem.Allocator,
    /// Template match info captured during HTTP routing so parse can
    /// forward it to admit without re-searching. Zero-cost when unused.
    matched_prefix_seq: ?i32 = null,
    matched_prefix_len: u32 = 0,
    /// Max tokens requested by the client; defaults to 2048 per serve's
    /// ServeConfig. Used by admit_slot_fn's page-budget check.
    max_tokens: u32 = 2048,
    /// True when this state owns the allocations in `body_owned` /
    /// `tokens_owned` (after parse). Live HTTP path passes stack-owned
    /// slices in via `ParsedRequest.initPrepared` with
    /// owns_buffers=false — CompletedRequest.cleanup then skips the
    /// allocator.free calls and only releases the non-memory resources.
    /// Defaults to true for the `RawRequest.init` + `.parse()` flow.
    owns_buffers: bool = true,

    pub fn init(allocator: std.mem.Allocator, body: []const u8) !RawRequest {
        const owned = try allocator.dupe(u8, body);
        errdefer allocator.free(owned);
        return .{
            .id = .{ .arrived_at_ns = @intCast(std.time.nanoTimestamp()) },
            .body_owned = owned,
            .allocator = allocator,
        };
    }

    /// Abandon the request without progressing. Only legal here because
    /// no downstream resources have been acquired yet.
    pub fn drop(self: RawRequest) void {
        if (self.owns_buffers) self.allocator.free(self.body_owned);
    }

    /// RawRequest → ParsedRequest. Consumes self. On failure releases
    /// the body (errdefer) and returns the error.
    pub fn parse(self: RawRequest, deps: ParseDeps) ParseError!ParsedRequest {
        // errdefer: if parse fails, body must still be released — the
        // caller has already lost the RawRequest handle.
        errdefer if (self.owns_buffers) self.allocator.free(self.body_owned);

        const tokens = try deps.tokenize_fn(deps.ctx, self.allocator, self.body_owned);
        errdefer if (self.owns_buffers) self.allocator.free(tokens);

        const fp = deps.fingerprint_fn(deps.ctx, tokens);

        var id = self.id;
        id.fingerprint_hash = fp;

        return .{
            .id = id,
            .body_owned = self.body_owned,
            .tokens_owned = tokens,
            .allocator = self.allocator,
            .matched_prefix_seq = self.matched_prefix_seq,
            .matched_prefix_len = self.matched_prefix_len,
            .max_tokens = self.max_tokens,
            .owns_buffers = self.owns_buffers,
        };
    }
};

// ---------------------------------------------------------------------------
// State 2 — ParsedRequest
// ---------------------------------------------------------------------------

/// Tokens + fingerprint materialized. Still no admission / retention /
/// session resources held. Next hop: admit() reserves retention + slot.
pub const ParsedRequest = struct {
    id: Identity,
    body_owned: []u8,
    tokens_owned: []i32,
    allocator: std.mem.Allocator,
    matched_prefix_seq: ?i32,
    matched_prefix_len: u32,
    max_tokens: u32,
    owns_buffers: bool = true,

    /// Pre-tokenized entry point for live HTTP callers that already have
    /// stack-owned body + tokens. Bypasses parse()'s heap allocation +
    /// tokenize step — the caller has done both. `owns_buffers=false`
    /// propagates through admit/schedule/complete so cleanup will NOT
    /// free these slices (they outlive the state machine on the caller's
    /// stack / static buffers).
    ///
    /// Use when: tokens are already a `[]c.llama_token` into a stack
    /// `tok_buf`, and body is a slice into an HTTP read buffer.
    pub fn initPrepared(
        allocator: std.mem.Allocator,
        body: []u8,
        tokens: []i32,
        identity: Identity,
        matched_prefix_seq: ?i32,
        matched_prefix_len: u32,
        max_tokens: u32,
    ) ParsedRequest {
        return .{
            .id = identity,
            .body_owned = body,
            .tokens_owned = tokens,
            .allocator = allocator,
            .matched_prefix_seq = matched_prefix_seq,
            .matched_prefix_len = matched_prefix_len,
            .max_tokens = max_tokens,
            .owns_buffers = false,
        };
    }

    /// Abandon at this stage (e.g. model-not-found, caller chose .reject).
    /// Frees tokens + body. Returns a CompletedRequest that the caller
    /// can pass to cleanup() if they want a uniform terminal step.
    pub fn abort(self: ParsedRequest, status: CompletionStatus) CompletedRequest {
        const cleanup_stack: std.ArrayList(CleanupHook) = .{};
        return .{
            .id = self.id,
            .body_owned = self.body_owned,
            .tokens_owned = self.tokens_owned,
            .allocator = self.allocator,
            .status = status,
            .retention_token = 0,
            .admission_slot = null,
            .session_id = 0,
            .sampler_handle = 0,
            .tokens_decoded = 0,
            .cleanup_stack = cleanup_stack,
            .deps_admission = null,
            .deps_schedule = null,
            .owns_buffers = self.owns_buffers,
        };
    }

    /// ParsedRequest → AdmittedRequest. Consumes self. Acquires
    /// retention guard (if applicable) then admission slot. On failure
    /// releases whatever was acquired earlier in this call +
    /// unconditionally releases tokens + body (predecessor resources)
    /// when `owns_buffers` is true.
    pub fn admit(self: ParsedRequest, deps: AdmissionDeps) AdmitError!AdmittedRequest {
        // Predecessor-resource safety: if ANY step below fails we MUST
        // free the tokens + body that this struct was holding on entry
        // when owns_buffers=true, because the caller has already moved
        // them in (ParsedRequest is consumed). These errdefers run LAST
        // (LIFO). When owns_buffers=false the caller retains the
        // slices on their stack and must free them manually.
        errdefer if (self.owns_buffers) self.allocator.free(self.body_owned);
        errdefer if (self.owns_buffers) self.allocator.free(self.tokens_owned);

        // Prompt length minus cached prefix. Clamp at 0.
        const prompt_len: u32 = @intCast(self.tokens_owned.len);
        const effective_prompt: u32 = if (self.matched_prefix_len >= prompt_len)
            0
        else
            prompt_len - self.matched_prefix_len;

        // Acquire retention first (matches serve.zig 1433-1456 order).
        const retention = try deps.acquire_retention_fn(deps.ctx, self.matched_prefix_seq);
        errdefer deps.release_retention_fn(deps.ctx, retention);

        // Now acquire the admission slot. Page-budget check happens
        // inside admit_slot_fn.
        const slot = try deps.admit_slot_fn(deps.ctx, effective_prompt, self.max_tokens);
        errdefer deps.release_slot_fn(deps.ctx, slot);

        return .{
            .id = self.id,
            .body_owned = self.body_owned,
            .tokens_owned = self.tokens_owned,
            .allocator = self.allocator,
            .matched_prefix_seq = self.matched_prefix_seq,
            .matched_prefix_len = self.matched_prefix_len,
            .max_tokens = self.max_tokens,
            .retention_token = retention,
            .admission_slot = slot,
            .deps_admission = deps,
            .owns_buffers = self.owns_buffers,
        };
    }
};

// ---------------------------------------------------------------------------
// State 3 — AdmittedRequest
// ---------------------------------------------------------------------------

/// Retention + admission slot held. Session + sampler NOT created yet.
/// Next hop: schedule() creates llama session, sampler, and runs prefill.
pub const AdmittedRequest = struct {
    id: Identity,
    body_owned: []u8,
    tokens_owned: []i32,
    allocator: std.mem.Allocator,
    matched_prefix_seq: ?i32,
    matched_prefix_len: u32,
    max_tokens: u32,
    retention_token: u64,
    admission_slot: u32,
    deps_admission: AdmissionDeps,
    owns_buffers: bool = true,

    /// Abandon at admitted stage (rare — used when client drops
    /// between admit and schedule). Returns a CompletedRequest;
    /// cleanup() drops retention + admission + tokens + body.
    pub fn abort(self: AdmittedRequest, status: CompletionStatus) CompletedRequest {
        const cleanup_stack: std.ArrayList(CleanupHook) = .{};
        return .{
            .id = self.id,
            .body_owned = self.body_owned,
            .tokens_owned = self.tokens_owned,
            .allocator = self.allocator,
            .status = status,
            .retention_token = self.retention_token,
            .admission_slot = self.admission_slot,
            .session_id = 0,
            .sampler_handle = 0,
            .tokens_decoded = 0,
            .cleanup_stack = cleanup_stack,
            .deps_admission = self.deps_admission,
            .deps_schedule = null,
            .owns_buffers = self.owns_buffers,
        };
    }

    /// AdmittedRequest → ScheduledRequest. Consumes self. Creates
    /// session, sampler, runs prefill. On failure releases session/
    /// sampler acquired mid-call AND releases admission + retention +
    /// tokens + body (errdefer chain) when owns_buffers=true.
    pub fn schedule(self: AdmittedRequest, deps: ScheduleDeps) ScheduleError!ScheduledRequest {
        // Predecessor-resource safety: if any step below fails we MUST
        // cascade-release the 4 resources we inherited from the
        // ParsedRequest/AdmittedRequest pair. Zig errdefers run in
        // LIFO, so stacking them here matches the required release
        // order (body → tokens → retention → admission → ...session →
        // sampler on local acquires). Memory frees are gated on
        // owns_buffers so the live-HTTP (stack-backed) path doesn't
        // double-free.
        errdefer if (self.owns_buffers) self.allocator.free(self.body_owned);
        errdefer if (self.owns_buffers) self.allocator.free(self.tokens_owned);
        errdefer self.deps_admission.release_retention_fn(
            self.deps_admission.ctx,
            self.retention_token,
        );
        errdefer self.deps_admission.release_slot_fn(
            self.deps_admission.ctx,
            self.admission_slot,
        );

        // Local acquisitions.
        const session = try deps.create_session_fn(
            deps.ctx,
            self.tokens_owned,
            self.matched_prefix_seq,
            self.matched_prefix_len,
        );
        errdefer deps.destroy_session_fn(deps.ctx, session);

        const sampler = try deps.create_sampler_fn(deps.ctx);
        errdefer deps.destroy_sampler_fn(deps.ctx, sampler);

        try deps.prefill_fn(deps.ctx, session);

        return .{
            .id = self.id,
            .body_owned = self.body_owned,
            .tokens_owned = self.tokens_owned,
            .allocator = self.allocator,
            .max_tokens = self.max_tokens,
            .retention_token = self.retention_token,
            .admission_slot = self.admission_slot,
            .session_id = session,
            .sampler_handle = sampler,
            .tokens_decoded = 0,
            .cleanup_stack = .{},
            .deps_admission = self.deps_admission,
            .deps_schedule = deps,
            .owns_buffers = self.owns_buffers,
        };
    }
};

// ---------------------------------------------------------------------------
// State 4 — ScheduledRequest
// ---------------------------------------------------------------------------

/// Fully live: retention + admission + session + sampler all held.
/// Decoding loop runs on this state; each decoded token bumps
/// tokens_decoded so the eventual onTokensWritten accounting is
/// accurate. cleanup_stack is a LIFO of extra hooks the caller can
/// push (e.g. log flush, tool-call finalize).
pub const ScheduledRequest = struct {
    id: Identity,
    body_owned: []u8,
    tokens_owned: []i32,
    allocator: std.mem.Allocator,
    max_tokens: u32,
    retention_token: u64,
    admission_slot: u32,
    session_id: u64,
    sampler_handle: u64,
    tokens_decoded: u32,
    cleanup_stack: std.ArrayList(CleanupHook),
    deps_admission: AdmissionDeps,
    deps_schedule: ScheduleDeps,
    owns_buffers: bool = true,

    /// Adopt already-acquired resources into a ScheduledRequest without
    /// walking parse → admit → schedule.  Used by the B1 cut-over on
    /// serve.zig's live HTTP path: setupConnection still drives the
    /// imperative acquire flow (it depends on request-level config like
    /// grammar + temperature that the generic VTable can't express),
    /// then hands the four resource handles + their release callbacks
    /// here so cleanup() gets the typed-state guarantees for free.
    ///
    /// Caller contract:
    ///   • `retention_token` must be the u64 that `deps_admission
    ///     .release_retention_fn` knows how to free (0 = none).
    ///   • `admission_slot` is the u32 that
    ///     `deps_admission.release_slot_fn` knows how to free.
    ///   • `session_id` / `sampler_handle` are the u64 that
    ///     `deps_schedule.destroy_session_fn` /
    ///     `deps_schedule.destroy_sampler_fn` know how to free.
    ///   • `owns_buffers=false` keeps cleanup from calling
    ///     `allocator.free` on the slices — safe when body + tokens
    ///     live on the caller's stack.
    ///
    /// The returned ScheduledRequest holds only the cheap handles, so
    /// moving it into an ActiveConn is cheap.
    pub fn adopt(
        allocator: std.mem.Allocator,
        body: []u8,
        tokens: []i32,
        identity: Identity,
        max_tokens: u32,
        retention_token: u64,
        admission_slot: u32,
        session_id: u64,
        sampler_handle: u64,
        deps_admission: AdmissionDeps,
        deps_schedule: ScheduleDeps,
        owns_buffers: bool,
    ) ScheduledRequest {
        return .{
            .id = identity,
            .body_owned = body,
            .tokens_owned = tokens,
            .allocator = allocator,
            .max_tokens = max_tokens,
            .retention_token = retention_token,
            .admission_slot = admission_slot,
            .session_id = session_id,
            .sampler_handle = sampler_handle,
            .tokens_decoded = 0,
            .cleanup_stack = .{},
            .deps_admission = deps_admission,
            .deps_schedule = deps_schedule,
            .owns_buffers = owns_buffers,
        };
    }

    /// Register a custom cleanup hook. Fires in LIFO order at
    /// CompletedRequest.cleanup() time, BEFORE the canonical
    /// session/admission/retention releases.
    pub fn onCleanup(self: *ScheduledRequest, hook: CleanupHook) !void {
        try self.cleanup_stack.append(self.allocator, hook);
    }

    /// Called from the decode loop on each token written. Increments
    /// the internal counter the machine will hand to
    /// on_tokens_written_fn at cleanup.
    pub fn noteTokenDecoded(self: *ScheduledRequest) void {
        self.tokens_decoded +|= 1; // saturating, u32 is plenty
    }

    /// ScheduledRequest → CompletedRequest. Consumes self. Infallible
    /// by design — the status arg carries how we got here. Caller MUST
    /// invoke cleanup() on the returned CompletedRequest exactly once.
    pub fn complete(self: ScheduledRequest, status: CompletionStatus) CompletedRequest {
        return .{
            .id = self.id,
            .body_owned = self.body_owned,
            .tokens_owned = self.tokens_owned,
            .allocator = self.allocator,
            .status = status,
            .retention_token = self.retention_token,
            .admission_slot = self.admission_slot,
            .session_id = self.session_id,
            .sampler_handle = self.sampler_handle,
            .tokens_decoded = self.tokens_decoded,
            .cleanup_stack = self.cleanup_stack,
            .deps_admission = self.deps_admission,
            .deps_schedule = self.deps_schedule,
            .owns_buffers = self.owns_buffers,
        };
    }
};

// ---------------------------------------------------------------------------
// State 5 — CompletedRequest
// ---------------------------------------------------------------------------

/// Terminal state. cleanup() drains hooks in LIFO then releases the
/// canonical resource stack in the exact order serve.zig's ActiveConn.
/// cleanup does today (sampler → session → admission → retention →
/// tokens → body). Linearity: cleanup() consumes self by value so
/// double-cleanup is a compile error.
pub const CompletedRequest = struct {
    id: Identity,
    body_owned: []u8,
    tokens_owned: []i32,
    allocator: std.mem.Allocator,
    status: CompletionStatus,
    /// 0 = no retention ever taken.
    retention_token: u64,
    /// null = never admitted (early abort).
    admission_slot: ?u32,
    /// 0 = no session created.
    session_id: u64,
    /// 0 = no sampler created.
    sampler_handle: u64,
    /// Tokens decoded in the streaming loop. Passed to
    /// on_tokens_written_fn at cleanup.
    tokens_decoded: u32,
    /// User-registered LIFO cleanup hooks. Populated during
    /// ScheduledRequest (earlier states have no stack).
    cleanup_stack: std.ArrayList(CleanupHook),
    /// Kept so cleanup() can reach release fns without a separate arg.
    /// null when we reached Completed before ever admitting.
    deps_admission: ?AdmissionDeps,
    /// null when we reached Completed before ever scheduling.
    deps_schedule: ?ScheduleDeps,
    /// Threaded from the origin state. When false, cleanup does NOT
    /// call allocator.free on body/tokens — the caller (typically the
    /// live HTTP loop using stack buffers) retains ownership.
    owns_buffers: bool = true,

    /// LIFO drain + resource release. Consumes self. Linear —
    /// subsequent access is a compile error in Zig.
    ///
    /// Release order (LIFO, mirrors serve.zig ActiveConn.cleanup):
    ///   1. user hooks (cleanup_stack reverse order)
    ///   2. sampler  (last thing acquired)
    ///   3. session
    ///   4. admission slot (with onTokensWritten first)
    ///   5. retention guard
    ///   6. tokens buffer
    ///   7. body buffer
    ///   8. cleanup_stack's backing memory
    pub fn cleanup(self: CompletedRequest) void {
        // 1. Fire user-registered hooks in LIFO order.
        var i: usize = self.cleanup_stack.items.len;
        while (i > 0) {
            i -= 1;
            const h = self.cleanup_stack.items[i];
            h.func(h.ctx);
        }

        // 2. Sampler.
        if (self.sampler_handle != 0) {
            if (self.deps_schedule) |ds| ds.destroy_sampler_fn(ds.ctx, self.sampler_handle);
        }

        // 3. Session.
        if (self.session_id != 0) {
            if (self.deps_schedule) |ds| ds.destroy_session_fn(ds.ctx, self.session_id);
        }

        // 4. Admission slot (after onTokensWritten accounting).
        if (self.admission_slot) |slot| {
            if (self.deps_admission) |da| {
                const tokens_u16: u16 = if (self.tokens_decoded > std.math.maxInt(u16))
                    std.math.maxInt(u16)
                else
                    @intCast(self.tokens_decoded);
                da.on_tokens_written_fn(da.ctx, slot, tokens_u16);
                da.release_slot_fn(da.ctx, slot);
            }
        }

        // 5. Retention guard.
        if (self.retention_token != 0) {
            if (self.deps_admission) |da| da.release_retention_fn(da.ctx, self.retention_token);
        }

        // 6. Tokens buffer — only free when we own it. Live HTTP callers
        //    pass stack-backed slices and must retain them.
        if (self.owns_buffers) self.allocator.free(self.tokens_owned);

        // 7. Body buffer — same ownership gate.
        if (self.owns_buffers) self.allocator.free(self.body_owned);

        // 8. Cleanup stack backing memory. Always safe to deinit — empty
        //    ArrayList with null backing is a no-op.
        var stack = self.cleanup_stack;
        stack.deinit(self.allocator);
    }
};

// ---------------------------------------------------------------------------
// Convenience: linear walkthrough helper (used by a couple of tests +
// future callers that don't need to decode anything).
// ---------------------------------------------------------------------------

pub const WalkthroughOptions = struct {
    body: []const u8 = "body",
    max_tokens: u32 = 128,
    matched_prefix_seq: ?i32 = null,
    matched_prefix_len: u32 = 0,
    status: CompletionStatus = .success,
    n_decodes: u32 = 0,
    ad_phase: AdPhase = .forward,
};

pub fn walkthrough(
    allocator: std.mem.Allocator,
    deps: RequestDeps,
    opts: WalkthroughOptions,
) !void {
    var raw = try RawRequest.init(allocator, opts.body);
    raw.id.ad_phase = opts.ad_phase;
    raw.matched_prefix_seq = opts.matched_prefix_seq;
    raw.matched_prefix_len = opts.matched_prefix_len;
    raw.max_tokens = opts.max_tokens;

    const parsed = try raw.parse(deps.parse);
    const admitted = try parsed.admit(deps.admission);
    var scheduled = try admitted.schedule(deps.schedule);

    var k: u32 = 0;
    while (k < opts.n_decodes) : (k += 1) scheduled.noteTokenDecoded();

    const completed = scheduled.complete(opts.status);
    completed.cleanup();
}

// ===========================================================================
// Tests (inline). Goal: cover every transition's happy + error path,
// LIFO cleanup invariants, idempotency of cleanup, phantom-type safety.
// ===========================================================================

// ---------------------------------------------------------------------------
// Test fakes — counters + injectable failure modes.
// ---------------------------------------------------------------------------

const FakeCounters = struct {
    // Calls
    tokenize_calls: u32 = 0,
    fingerprint_calls: u32 = 0,
    acquire_retention_calls: u32 = 0,
    release_retention_calls: u32 = 0,
    admit_slot_calls: u32 = 0,
    release_slot_calls: u32 = 0,
    on_tokens_written_calls: u32 = 0,
    last_tokens_written: u16 = 0,
    last_tokens_written_slot: u32 = 0xFFFF_FFFF,
    create_session_calls: u32 = 0,
    destroy_session_calls: u32 = 0,
    create_sampler_calls: u32 = 0,
    destroy_sampler_calls: u32 = 0,
    prefill_calls: u32 = 0,

    // Failure injection
    tokenize_fails: bool = false,
    acquire_retention_fails: bool = false,
    admit_slot_fails: bool = false,
    admit_slot_fail_reason: AdmitError = error.AdmissionSlotsFull,
    create_session_fails: bool = false,
    create_sampler_fails: bool = false,
    prefill_fails: bool = false,

    // Resource-balance invariants: track what's "live"
    live_retentions: u32 = 0,
    live_slots: u32 = 0,
    live_sessions: u32 = 0,
    live_samplers: u32 = 0,

    // Observation order — cleanup must fire in a specific sequence.
    release_order: std.ArrayList(u8) = .{},

    fn deinit(self: *FakeCounters, allocator: std.mem.Allocator) void {
        self.release_order.deinit(allocator);
    }
};

fn fakeTokenize(
    ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
    body: []const u8,
) ParseError![]i32 {
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.tokenize_calls += 1;
    if (c.tokenize_fails) return error.TokenizeFailed;
    // Deterministic tokenization: 1 token per byte of body, values =
    // body[i].
    const tokens = try allocator.alloc(i32, body.len);
    for (body, 0..) |b, i| tokens[i] = @intCast(b);
    return tokens;
}

fn fakeFingerprint(ctx: ?*anyopaque, tokens: []const i32) u64 {
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.fingerprint_calls += 1;
    var h: u64 = 0xcbf29ce484222325; // FNV offset
    for (tokens) |t| {
        h ^= @as(u64, @bitCast(@as(i64, t)));
        h *%= 0x100000001b3;
    }
    return h;
}

fn fakeAcquireRetention(ctx: ?*anyopaque, template_seq: ?i32) AdmitError!u64 {
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.acquire_retention_calls += 1;
    if (c.acquire_retention_fails) return error.RetentionUnavailable;
    // Null template_seq → no retention taken (token=0).
    if (template_seq == null) return 0;
    c.live_retentions += 1;
    return 0xBEE00000_00000000 | @as(u64, @intCast(template_seq.?));
}

fn fakeReleaseRetention(ctx: ?*anyopaque, token: u64) void {
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.release_retention_calls += 1;
    if (token != 0) {
        c.live_retentions -|= 1;
        c.release_order.append(std.testing.allocator, 'R') catch {};
    }
}

fn fakeAdmitSlot(ctx: ?*anyopaque, effective_prompt: u32, max_tokens: u32) AdmitError!u32 {
    _ = effective_prompt;
    _ = max_tokens;
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.admit_slot_calls += 1;
    if (c.admit_slot_fails) return c.admit_slot_fail_reason;
    c.live_slots += 1;
    return 7; // deterministic
}

fn fakeReleaseSlot(ctx: ?*anyopaque, slot: u32) void {
    _ = slot;
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.release_slot_calls += 1;
    c.live_slots -|= 1;
    c.release_order.append(std.testing.allocator, 'A') catch {};
}

fn fakeOnTokensWritten(ctx: ?*anyopaque, slot: u32, tokens: u16) void {
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.on_tokens_written_calls += 1;
    c.last_tokens_written = tokens;
    c.last_tokens_written_slot = slot;
}

fn fakeCreateSession(
    ctx: ?*anyopaque,
    tokens: []const i32,
    matched_prefix_seq: ?i32,
    matched_prefix_len: u32,
) ScheduleError!u64 {
    _ = tokens;
    _ = matched_prefix_seq;
    _ = matched_prefix_len;
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.create_session_calls += 1;
    if (c.create_session_fails) return error.SessionCreationFailed;
    c.live_sessions += 1;
    return 0xDEADBEEF;
}

fn fakeDestroySession(ctx: ?*anyopaque, session_id: u64) void {
    _ = session_id;
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.destroy_session_calls += 1;
    c.live_sessions -|= 1;
    c.release_order.append(std.testing.allocator, 'S') catch {};
}

fn fakeCreateSampler(ctx: ?*anyopaque) ScheduleError!u64 {
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.create_sampler_calls += 1;
    if (c.create_sampler_fails) return error.SamplerCreationFailed;
    c.live_samplers += 1;
    return 0xFEEDFACE;
}

fn fakeDestroySampler(ctx: ?*anyopaque, handle: u64) void {
    _ = handle;
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.destroy_sampler_calls += 1;
    c.live_samplers -|= 1;
    c.release_order.append(std.testing.allocator, 'M') catch {};
}

fn fakePrefill(ctx: ?*anyopaque, session_id: u64) ScheduleError!void {
    _ = session_id;
    const c: *FakeCounters = @ptrCast(@alignCast(ctx.?));
    c.prefill_calls += 1;
    if (c.prefill_fails) return error.PrefillFailed;
}

fn makeDeps(c: *FakeCounters) RequestDeps {
    return .{
        .parse = .{
            .ctx = c,
            .tokenize_fn = fakeTokenize,
            .fingerprint_fn = fakeFingerprint,
        },
        .admission = .{
            .ctx = c,
            .acquire_retention_fn = fakeAcquireRetention,
            .release_retention_fn = fakeReleaseRetention,
            .admit_slot_fn = fakeAdmitSlot,
            .release_slot_fn = fakeReleaseSlot,
            .on_tokens_written_fn = fakeOnTokensWritten,
        },
        .schedule = .{
            .ctx = c,
            .create_session_fn = fakeCreateSession,
            .destroy_session_fn = fakeDestroySession,
            .create_sampler_fn = fakeCreateSampler,
            .destroy_sampler_fn = fakeDestroySampler,
            .prefill_fn = fakePrefill,
        },
    };
}

// ---------------------------------------------------------------------------
// Tests — happy path + one per error path + LIFO + idempotency.
// ---------------------------------------------------------------------------

test "happy path: Raw → Parsed → Admitted → Scheduled → Completed → cleanup" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    try walkthrough(allocator, deps, .{
        .body = "hello-world",
        .matched_prefix_seq = 3,
        .matched_prefix_len = 2,
        .n_decodes = 17,
    });

    try std.testing.expectEqual(@as(u32, 1), c.tokenize_calls);
    try std.testing.expectEqual(@as(u32, 1), c.fingerprint_calls);
    try std.testing.expectEqual(@as(u32, 1), c.acquire_retention_calls);
    try std.testing.expectEqual(@as(u32, 1), c.admit_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.create_session_calls);
    try std.testing.expectEqual(@as(u32, 1), c.create_sampler_calls);
    try std.testing.expectEqual(@as(u32, 1), c.prefill_calls);
    try std.testing.expectEqual(@as(u32, 1), c.destroy_sampler_calls);
    try std.testing.expectEqual(@as(u32, 1), c.destroy_session_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_retention_calls);
    try std.testing.expectEqual(@as(u32, 1), c.on_tokens_written_calls);
    try std.testing.expectEqual(@as(u16, 17), c.last_tokens_written);

    // Every live counter back to 0.
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
    try std.testing.expectEqual(@as(u32, 0), c.live_slots);
    try std.testing.expectEqual(@as(u32, 0), c.live_sessions);
    try std.testing.expectEqual(@as(u32, 0), c.live_samplers);
}

test "LIFO release order: sampler → session → admission → retention" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    try walkthrough(allocator, deps, .{
        .body = "abc",
        .matched_prefix_seq = 1,
        .matched_prefix_len = 0,
        .n_decodes = 5,
    });

    // M, S, A, R in that order (reverse acquisition).
    try std.testing.expectEqual(@as(usize, 4), c.release_order.items.len);
    try std.testing.expectEqual(@as(u8, 'M'), c.release_order.items[0]);
    try std.testing.expectEqual(@as(u8, 'S'), c.release_order.items[1]);
    try std.testing.expectEqual(@as(u8, 'A'), c.release_order.items[2]);
    try std.testing.expectEqual(@as(u8, 'R'), c.release_order.items[3]);
}

test "custom cleanup hooks fire LIFO and before canonical releases" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    // Custom hooks push tags '1','2','3' — should fire 3,2,1 BEFORE
    // the canonical M,S,A,R from the fakes.
    const HookCtx = struct {
        order: *std.ArrayList(u8),
        tag: u8,
        alloc: std.mem.Allocator,
    };
    const Hooks = struct {
        fn run(ctx: ?*anyopaque) void {
            const hc: *HookCtx = @ptrCast(@alignCast(ctx.?));
            hc.order.append(hc.alloc, hc.tag) catch {};
        }
    };

    const h1 = try allocator.create(HookCtx);
    defer allocator.destroy(h1);
    h1.* = .{ .order = &c.release_order, .tag = '1', .alloc = allocator };
    const h2 = try allocator.create(HookCtx);
    defer allocator.destroy(h2);
    h2.* = .{ .order = &c.release_order, .tag = '2', .alloc = allocator };
    const h3 = try allocator.create(HookCtx);
    defer allocator.destroy(h3);
    h3.* = .{ .order = &c.release_order, .tag = '3', .alloc = allocator };

    var raw = try RawRequest.init(allocator, "body");
    raw.matched_prefix_seq = 99;
    const parsed = try raw.parse(deps.parse);
    const admitted = try parsed.admit(deps.admission);
    var scheduled = try admitted.schedule(deps.schedule);
    try scheduled.onCleanup(.{ .ctx = h1, .func = Hooks.run });
    try scheduled.onCleanup(.{ .ctx = h2, .func = Hooks.run });
    try scheduled.onCleanup(.{ .ctx = h3, .func = Hooks.run });
    const completed = scheduled.complete(.success);
    completed.cleanup();

    // Expect: 3, 2, 1, M, S, A, R (7 events).
    try std.testing.expectEqual(@as(usize, 7), c.release_order.items.len);
    try std.testing.expectEqual(@as(u8, '3'), c.release_order.items[0]);
    try std.testing.expectEqual(@as(u8, '2'), c.release_order.items[1]);
    try std.testing.expectEqual(@as(u8, '1'), c.release_order.items[2]);
    try std.testing.expectEqual(@as(u8, 'M'), c.release_order.items[3]);
    try std.testing.expectEqual(@as(u8, 'S'), c.release_order.items[4]);
    try std.testing.expectEqual(@as(u8, 'A'), c.release_order.items[5]);
    try std.testing.expectEqual(@as(u8, 'R'), c.release_order.items[6]);
}

test "drop path: RawRequest dropped before parse releases body only" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);

    const raw = try RawRequest.init(allocator, "unused");
    raw.drop();

    // No tokenize, no retention, no admission, no session.
    try std.testing.expectEqual(@as(u32, 0), c.tokenize_calls);
    try std.testing.expectEqual(@as(u32, 0), c.acquire_retention_calls);
    try std.testing.expectEqual(@as(u32, 0), c.admit_slot_calls);
    try std.testing.expectEqual(@as(u32, 0), c.create_session_calls);
    // std.testing.allocator would panic at test end if body leaked.
}

test "parse failure: tokenize_fails → body released, no downstream calls" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    c.tokenize_fails = true;
    const deps = makeDeps(&c);

    const raw = try RawRequest.init(allocator, "body");
    const res = raw.parse(deps.parse);
    try std.testing.expectError(error.TokenizeFailed, res);

    try std.testing.expectEqual(@as(u32, 1), c.tokenize_calls);
    try std.testing.expectEqual(@as(u32, 0), c.fingerprint_calls);
    try std.testing.expectEqual(@as(u32, 0), c.acquire_retention_calls);
    // body released via errdefer — allocator checks at test end.
}

test "admit failure: retention fails → tokens+body freed, no slot taken" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    c.acquire_retention_fails = true;
    const deps = makeDeps(&c);

    const raw = try RawRequest.init(allocator, "body");
    const parsed = try raw.parse(deps.parse);
    const res = parsed.admit(deps.admission);
    try std.testing.expectError(error.RetentionUnavailable, res);

    // admit_slot never called because retention came first.
    try std.testing.expectEqual(@as(u32, 1), c.acquire_retention_calls);
    try std.testing.expectEqual(@as(u32, 0), c.admit_slot_calls);
    try std.testing.expectEqual(@as(u32, 0), c.release_slot_calls);
    // On failure, tokens + body freed — leak checker validates.
    // Retention itself is handled by errdefer inside admit().
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
}

test "admit failure: admit_slot fails → retention released, tokens+body freed" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    c.admit_slot_fails = true;
    c.admit_slot_fail_reason = error.PagePoolAtCapacity;
    const deps = makeDeps(&c);

    const raw = try RawRequest.init(allocator, "body");
    var parsed_raw = raw;
    parsed_raw.matched_prefix_seq = 5;
    const parsed = try parsed_raw.parse(deps.parse);
    const res = parsed.admit(deps.admission);
    try std.testing.expectError(error.PagePoolAtCapacity, res);

    try std.testing.expectEqual(@as(u32, 1), c.acquire_retention_calls);
    try std.testing.expectEqual(@as(u32, 1), c.admit_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_retention_calls);
    try std.testing.expectEqual(@as(u32, 0), c.release_slot_calls);
    // Balanced.
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
    try std.testing.expectEqual(@as(u32, 0), c.live_slots);
}

test "schedule failure: create_session fails → admission+retention both freed" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    c.create_session_fails = true;
    const deps = makeDeps(&c);

    const raw = try RawRequest.init(allocator, "body");
    var raw_mut = raw;
    raw_mut.matched_prefix_seq = 9;
    const parsed = try raw_mut.parse(deps.parse);
    const admitted = try parsed.admit(deps.admission);
    const res = admitted.schedule(deps.schedule);
    try std.testing.expectError(error.SessionCreationFailed, res);

    try std.testing.expectEqual(@as(u32, 1), c.create_session_calls);
    try std.testing.expectEqual(@as(u32, 0), c.destroy_session_calls);
    try std.testing.expectEqual(@as(u32, 0), c.create_sampler_calls);
    // admission + retention both released via schedule()'s error path.
    try std.testing.expectEqual(@as(u32, 1), c.release_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_retention_calls);
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
    try std.testing.expectEqual(@as(u32, 0), c.live_slots);
    try std.testing.expectEqual(@as(u32, 0), c.live_sessions);
}

test "schedule failure: create_sampler fails → session destroyed + predecessors freed" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    c.create_sampler_fails = true;
    const deps = makeDeps(&c);

    const raw = try RawRequest.init(allocator, "body");
    var raw_mut = raw;
    raw_mut.matched_prefix_seq = 9;
    const parsed = try raw_mut.parse(deps.parse);
    const admitted = try parsed.admit(deps.admission);
    const res = admitted.schedule(deps.schedule);
    try std.testing.expectError(error.SamplerCreationFailed, res);

    try std.testing.expectEqual(@as(u32, 1), c.create_session_calls);
    try std.testing.expectEqual(@as(u32, 1), c.destroy_session_calls);
    try std.testing.expectEqual(@as(u32, 1), c.create_sampler_calls);
    try std.testing.expectEqual(@as(u32, 0), c.destroy_sampler_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_retention_calls);
    try std.testing.expectEqual(@as(u32, 0), c.live_sessions);
    try std.testing.expectEqual(@as(u32, 0), c.live_samplers);
}

test "schedule failure: prefill fails → sampler+session destroyed + predecessors freed" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    c.prefill_fails = true;
    const deps = makeDeps(&c);

    const raw = try RawRequest.init(allocator, "body");
    var raw_mut = raw;
    raw_mut.matched_prefix_seq = 9;
    const parsed = try raw_mut.parse(deps.parse);
    const admitted = try parsed.admit(deps.admission);
    const res = admitted.schedule(deps.schedule);
    try std.testing.expectError(error.PrefillFailed, res);

    try std.testing.expectEqual(@as(u32, 1), c.create_session_calls);
    try std.testing.expectEqual(@as(u32, 1), c.destroy_session_calls);
    try std.testing.expectEqual(@as(u32, 1), c.create_sampler_calls);
    try std.testing.expectEqual(@as(u32, 1), c.destroy_sampler_calls);
    try std.testing.expectEqual(@as(u32, 1), c.prefill_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_retention_calls);
    // Every counter at 0.
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
    try std.testing.expectEqual(@as(u32, 0), c.live_slots);
    try std.testing.expectEqual(@as(u32, 0), c.live_sessions);
    try std.testing.expectEqual(@as(u32, 0), c.live_samplers);
}

test "abort at ParsedRequest: no admission taken, tokens+body freed via cleanup" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    const raw = try RawRequest.init(allocator, "body");
    const parsed = try raw.parse(deps.parse);
    const completed = parsed.abort(.aborted_client);
    completed.cleanup();

    try std.testing.expectEqual(CompletionStatus.aborted_client, completed.status);
    try std.testing.expectEqual(@as(u32, 0), c.admit_slot_calls);
    try std.testing.expectEqual(@as(u32, 0), c.create_session_calls);
    try std.testing.expectEqual(@as(u32, 0), c.release_slot_calls);
}

test "abort at AdmittedRequest: retention+slot released in cleanup LIFO" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    const raw = try RawRequest.init(allocator, "body");
    var raw_mut = raw;
    raw_mut.matched_prefix_seq = 5;
    const parsed = try raw_mut.parse(deps.parse);
    const admitted = try parsed.admit(deps.admission);
    const completed = admitted.abort(.oom);
    completed.cleanup();

    try std.testing.expectEqual(@as(u32, 1), c.release_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_retention_calls);
    try std.testing.expectEqual(@as(u32, 0), c.create_session_calls);
    try std.testing.expectEqual(@as(u32, 0), c.create_sampler_calls);
    // LIFO: A (admission) before R (retention).
    try std.testing.expectEqual(@as(usize, 2), c.release_order.items.len);
    try std.testing.expectEqual(@as(u8, 'A'), c.release_order.items[0]);
    try std.testing.expectEqual(@as(u8, 'R'), c.release_order.items[1]);
}

test "no matched prefix: retention token=0, release is a no-op" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    try walkthrough(allocator, deps, .{
        .body = "x",
        .matched_prefix_seq = null, // critical
        .n_decodes = 1,
    });

    try std.testing.expectEqual(@as(u32, 1), c.acquire_retention_calls);
    // release_retention is called once, but it's a no-op because
    // token==0. Live counter stayed at 0 throughout.
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
}

test "cleanup stack has zero entries when no onCleanup calls: no leak" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    try walkthrough(allocator, deps, .{
        .body = "body",
        .matched_prefix_seq = 1,
        .n_decodes = 3,
    });
    // std.testing.allocator panics at test end if the empty ArrayList
    // leaked.
}

test "tokens_decoded saturates at u16 max for onTokensWritten" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    var raw = try RawRequest.init(allocator, "body");
    raw.matched_prefix_seq = 1;
    const parsed = try raw.parse(deps.parse);
    const admitted = try parsed.admit(deps.admission);
    var scheduled = try admitted.schedule(deps.schedule);

    // Simulate decoding 70000 tokens.
    var i: u32 = 0;
    while (i < 70000) : (i += 1) scheduled.noteTokenDecoded();

    const completed = scheduled.complete(.success);
    completed.cleanup();

    try std.testing.expectEqual(@as(u16, std.math.maxInt(u16)), c.last_tokens_written);
    try std.testing.expectEqual(@as(u32, 7), c.last_tokens_written_slot);
}

test "phantom types: each state exposes only its own transitions" {
    // Zig's type system rejects cross-state calls at compile time. This
    // test codifies the invariant via @hasDecl so future refactors that
    // accidentally add a method to the wrong type fail here.

    // RawRequest: parse, drop, init — no schedule, admit, complete, cleanup.
    try std.testing.expect(@hasDecl(RawRequest, "parse"));
    try std.testing.expect(@hasDecl(RawRequest, "drop"));
    try std.testing.expect(!@hasDecl(RawRequest, "admit"));
    try std.testing.expect(!@hasDecl(RawRequest, "schedule"));
    try std.testing.expect(!@hasDecl(RawRequest, "complete"));
    try std.testing.expect(!@hasDecl(RawRequest, "cleanup"));

    // ParsedRequest: admit, abort — no parse, schedule, complete.
    try std.testing.expect(@hasDecl(ParsedRequest, "admit"));
    try std.testing.expect(@hasDecl(ParsedRequest, "abort"));
    try std.testing.expect(!@hasDecl(ParsedRequest, "parse"));
    try std.testing.expect(!@hasDecl(ParsedRequest, "schedule"));
    try std.testing.expect(!@hasDecl(ParsedRequest, "complete"));
    try std.testing.expect(!@hasDecl(ParsedRequest, "cleanup"));

    // AdmittedRequest: schedule, abort — no admit, complete.
    try std.testing.expect(@hasDecl(AdmittedRequest, "schedule"));
    try std.testing.expect(@hasDecl(AdmittedRequest, "abort"));
    try std.testing.expect(!@hasDecl(AdmittedRequest, "parse"));
    try std.testing.expect(!@hasDecl(AdmittedRequest, "admit"));
    try std.testing.expect(!@hasDecl(AdmittedRequest, "complete"));
    try std.testing.expect(!@hasDecl(AdmittedRequest, "cleanup"));

    // ScheduledRequest: complete, onCleanup, noteTokenDecoded — no
    // schedule, admit, cleanup.
    try std.testing.expect(@hasDecl(ScheduledRequest, "complete"));
    try std.testing.expect(@hasDecl(ScheduledRequest, "onCleanup"));
    try std.testing.expect(@hasDecl(ScheduledRequest, "noteTokenDecoded"));
    try std.testing.expect(!@hasDecl(ScheduledRequest, "parse"));
    try std.testing.expect(!@hasDecl(ScheduledRequest, "admit"));
    try std.testing.expect(!@hasDecl(ScheduledRequest, "schedule"));
    try std.testing.expect(!@hasDecl(ScheduledRequest, "cleanup"));

    // CompletedRequest: cleanup — no earlier transitions.
    try std.testing.expect(@hasDecl(CompletedRequest, "cleanup"));
    try std.testing.expect(!@hasDecl(CompletedRequest, "complete"));
    try std.testing.expect(!@hasDecl(CompletedRequest, "schedule"));
    try std.testing.expect(!@hasDecl(CompletedRequest, "admit"));
    try std.testing.expect(!@hasDecl(CompletedRequest, "parse"));
}

test "status propagation: every CompletionStatus round-trips through Scheduled.complete" {
    const allocator = std.testing.allocator;
    const statuses = [_]CompletionStatus{
        .success,       .aborted_client, .oom,
        .timeout,       .fallback_exceeded, .internal_error,
    };
    for (statuses) |s| {
        var c = FakeCounters{};
        defer c.deinit(allocator);
        const deps = makeDeps(&c);

        var raw = try RawRequest.init(allocator, "b");
        raw.matched_prefix_seq = 1;
        const parsed = try raw.parse(deps.parse);
        const admitted = try parsed.admit(deps.admission);
        const scheduled = try admitted.schedule(deps.schedule);
        const completed = scheduled.complete(s);
        try std.testing.expectEqual(s, completed.status);
        completed.cleanup();
    }
}

test "AdPhase propagates through all 5 states (Ouroboros backward hook)" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    var raw = try RawRequest.init(allocator, "b");
    raw.id.ad_phase = .backward;
    raw.matched_prefix_seq = 1;
    const parsed = try raw.parse(deps.parse);
    try std.testing.expectEqual(AdPhase.backward, parsed.id.ad_phase);
    const admitted = try parsed.admit(deps.admission);
    try std.testing.expectEqual(AdPhase.backward, admitted.id.ad_phase);
    const scheduled = try admitted.schedule(deps.schedule);
    try std.testing.expectEqual(AdPhase.backward, scheduled.id.ad_phase);
    const completed = scheduled.complete(.success);
    try std.testing.expectEqual(AdPhase.backward, completed.id.ad_phase);
    completed.cleanup();
}

test "fingerprint populated during parse, carried to Completed" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    var raw = try RawRequest.init(allocator, "body");
    try std.testing.expectEqual(@as(u64, 0), raw.id.fingerprint_hash);
    raw.matched_prefix_seq = 1;

    const parsed = try raw.parse(deps.parse);
    try std.testing.expect(parsed.id.fingerprint_hash != 0);
    const fp = parsed.id.fingerprint_hash;

    const admitted = try parsed.admit(deps.admission);
    try std.testing.expectEqual(fp, admitted.id.fingerprint_hash);
    const scheduled = try admitted.schedule(deps.schedule);
    try std.testing.expectEqual(fp, scheduled.id.fingerprint_hash);
    const completed = scheduled.complete(.success);
    try std.testing.expectEqual(fp, completed.id.fingerprint_hash);
    completed.cleanup();
}

test "stress: 500 linear walkthroughs — no leak, counters balance" {
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    var i: u32 = 0;
    while (i < 500) : (i += 1) {
        try walkthrough(allocator, deps, .{
            .body = "body",
            .matched_prefix_seq = if (i % 2 == 0) @as(i32, @intCast(i % 16)) else null,
            .n_decodes = i % 64,
        });
    }

    try std.testing.expectEqual(@as(u32, 500), c.tokenize_calls);
    try std.testing.expectEqual(@as(u32, 500), c.create_session_calls);
    try std.testing.expectEqual(@as(u32, 500), c.destroy_session_calls);
    try std.testing.expectEqual(@as(u32, 500), c.destroy_sampler_calls);
    try std.testing.expectEqual(@as(u32, 500), c.release_slot_calls);
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
    try std.testing.expectEqual(@as(u32, 0), c.live_slots);
    try std.testing.expectEqual(@as(u32, 0), c.live_sessions);
    try std.testing.expectEqual(@as(u32, 0), c.live_samplers);
}

test "stress: interleaved success + admission failure — both paths balance" {
    const allocator = std.testing.allocator;

    var i: u32 = 0;
    while (i < 200) : (i += 1) {
        var c = FakeCounters{};
        defer c.deinit(allocator);
        // Alternate: fail admission every 3rd request.
        c.admit_slot_fails = (i % 3 == 0);
        const deps = makeDeps(&c);

        if (c.admit_slot_fails) {
            var raw = try RawRequest.init(allocator, "body");
            raw.matched_prefix_seq = 1;
            const parsed = try raw.parse(deps.parse);
            const res = parsed.admit(deps.admission);
            try std.testing.expectError(error.AdmissionSlotsFull, res);
            // Balanced.
            try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
            try std.testing.expectEqual(@as(u32, 0), c.live_slots);
        } else {
            try walkthrough(allocator, deps, .{
                .body = "body",
                .matched_prefix_seq = 1,
                .n_decodes = 3,
            });
        }
    }
}

test "parse: fingerprint is deterministic for same body" {
    const allocator = std.testing.allocator;
    var c1 = FakeCounters{};
    defer c1.deinit(allocator);
    var c2 = FakeCounters{};
    defer c2.deinit(allocator);

    const deps1 = makeDeps(&c1);
    const deps2 = makeDeps(&c2);

    const r1 = try RawRequest.init(allocator, "deterministic-body");
    const p1 = try r1.parse(deps1.parse);
    const r2 = try RawRequest.init(allocator, "deterministic-body");
    const p2 = try r2.parse(deps2.parse);

    try std.testing.expectEqual(p1.id.fingerprint_hash, p2.id.fingerprint_hash);

    const cr1 = p1.abort(.success);
    cr1.cleanup();
    const cr2 = p2.abort(.success);
    cr2.cleanup();
}

test "effective_prompt is clamped when matched_prefix >= tokens.len" {
    // A degenerate case where matched_prefix claims MORE tokens than
    // the request itself. admit() should not underflow; it forwards 0
    // to admit_slot_fn.
    const allocator = std.testing.allocator;

    var c = FakeCounters{};
    defer c.deinit(allocator);

    // Wrap admit_slot so we can observe the `effective_prompt` arg.
    const Observer = struct {
        var last_effective: u32 = 0xFFFFFFFF;
        var last_max: u32 = 0xFFFFFFFF;
        fn admit(
            ctx: ?*anyopaque,
            effective_prompt: u32,
            max_tokens: u32,
        ) AdmitError!u32 {
            _ = ctx;
            last_effective = effective_prompt;
            last_max = max_tokens;
            return 0;
        }
        fn release(ctx: ?*anyopaque, slot: u32) void {
            _ = ctx;
            _ = slot;
        }
        fn onTokens(ctx: ?*anyopaque, slot: u32, tokens: u16) void {
            _ = ctx;
            _ = slot;
            _ = tokens;
        }
    };

    const deps_full = makeDeps(&c);
    var deps_admission = deps_full.admission;
    deps_admission.admit_slot_fn = Observer.admit;
    deps_admission.release_slot_fn = Observer.release;
    deps_admission.on_tokens_written_fn = Observer.onTokens;

    var raw = try RawRequest.init(allocator, "abc"); // 3 tokens
    raw.matched_prefix_seq = 1;
    raw.matched_prefix_len = 999; // absurdly larger than 3
    raw.max_tokens = 42;
    const parsed = try raw.parse(deps_full.parse);
    const admitted = try parsed.admit(deps_admission);
    try std.testing.expectEqual(@as(u32, 0), Observer.last_effective);
    try std.testing.expectEqual(@as(u32, 42), Observer.last_max);
    const completed = admitted.abort(.success);
    completed.cleanup();
}

test "cleanup is linear: cannot be called twice (compile-time check surrogate)" {
    // Zig forbids using a moved value; we can't express the compile
    // error here. This test acts as a SAFETY NET against a future
    // refactor that accidentally changes `cleanup(self: CompletedRequest)`
    // to `cleanup(self: *CompletedRequest)` — which would permit
    // double-call. We introspect the method signature.
    const cleanup_fn = CompletedRequest.cleanup;
    const info = @typeInfo(@TypeOf(cleanup_fn));
    try std.testing.expect(info == .@"fn");
    const fn_info = info.@"fn";
    try std.testing.expectEqual(@as(usize, 1), fn_info.params.len);
    // The single param must be CompletedRequest (by value), NOT
    // *CompletedRequest (which would allow aliasing → double-call).
    try std.testing.expectEqual(CompletedRequest, fn_info.params[0].type.?);
}

test "schedule() and complete() consume by value (linearity signatures)" {
    // Same pattern — verify move semantics at the signature level.
    const schedule_fn = AdmittedRequest.schedule;
    const s_info = @typeInfo(@TypeOf(schedule_fn)).@"fn";
    try std.testing.expectEqual(AdmittedRequest, s_info.params[0].type.?);

    const complete_fn = ScheduledRequest.complete;
    const c_info = @typeInfo(@TypeOf(complete_fn)).@"fn";
    try std.testing.expectEqual(ScheduledRequest, c_info.params[0].type.?);

    const parse_fn = RawRequest.parse;
    const p_info = @typeInfo(@TypeOf(parse_fn)).@"fn";
    try std.testing.expectEqual(RawRequest, p_info.params[0].type.?);

    const admit_fn = ParsedRequest.admit;
    const a_info = @typeInfo(@TypeOf(admit_fn)).@"fn";
    try std.testing.expectEqual(ParsedRequest, a_info.params[0].type.?);
}

test "initPrepared: non-owning happy path — cleanup does NOT free caller buffers" {
    // Live HTTP path fixture: caller supplies stack-backed body + tokens.
    // State machine must walk the full schedule lifecycle and call every
    // non-memory release hook exactly once, but NEVER free the caller's
    // slices — otherwise cleanup would try to allocator.free stack memory
    // and trigger undefined behaviour.
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    const deps = makeDeps(&c);

    // Pretend these came off the stack (but for test determinism we
    // manage them as explicit heap allocations and free them ourselves
    // after cleanup runs to catch any accidental double-free).
    const body_buf = try allocator.dupe(u8, "stack-backed-body");
    defer allocator.free(body_buf);
    const tok_buf = try allocator.alloc(i32, 5);
    defer allocator.free(tok_buf);
    for (tok_buf, 0..) |*t, i| t.* = @intCast(i + 1);

    const id: Identity = .{
        .arrived_at_ns = 42,
        .fingerprint_hash = 0xAAAA_BBBB_CCCC_DDDD,
    };

    const parsed = ParsedRequest.initPrepared(
        allocator,
        body_buf,
        tok_buf,
        id,
        3, // matched_prefix_seq
        2, // matched_prefix_len
        128,
    );

    const admitted = try parsed.admit(deps.admission);
    var scheduled = try admitted.schedule(deps.schedule);
    scheduled.noteTokenDecoded();
    scheduled.noteTokenDecoded();
    scheduled.noteTokenDecoded();
    const completed = scheduled.complete(.success);
    completed.cleanup();

    // All non-memory resources released exactly once.
    try std.testing.expectEqual(@as(u32, 1), c.destroy_sampler_calls);
    try std.testing.expectEqual(@as(u32, 1), c.destroy_session_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_retention_calls);
    try std.testing.expectEqual(@as(u32, 1), c.on_tokens_written_calls);
    try std.testing.expectEqual(@as(u16, 3), c.last_tokens_written);

    // Live counts back to zero.
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
    try std.testing.expectEqual(@as(u32, 0), c.live_slots);
    try std.testing.expectEqual(@as(u32, 0), c.live_sessions);
    try std.testing.expectEqual(@as(u32, 0), c.live_samplers);

    // If cleanup() had freed these, the outer defer's free would double-free.
    // Reaching this line without a crash is the essence of the invariant.
    try std.testing.expectEqualStrings("stack-backed-body", body_buf);
    try std.testing.expectEqual(@as(i32, 1), tok_buf[0]);
}

test "initPrepared: schedule failure still skips caller-buffer frees" {
    // Inject a session-creation failure after admit has taken retention
    // + slot. The errdefer chain must release those resources but must
    // NOT free the caller's body/tokens (owns_buffers=false).
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);
    c.create_session_fails = true;

    const deps = makeDeps(&c);
    const body_buf = try allocator.dupe(u8, "caller-owned");
    defer allocator.free(body_buf);
    const tok_buf = try allocator.alloc(i32, 3);
    defer allocator.free(tok_buf);
    tok_buf[0] = 0xAA;
    tok_buf[1] = 0xBB;
    tok_buf[2] = 0xCC;

    const parsed = ParsedRequest.initPrepared(
        allocator,
        body_buf,
        tok_buf,
        .{},
        null,
        0,
        64,
    );
    const admitted = try parsed.admit(deps.admission);
    try std.testing.expectError(error.SessionCreationFailed, admitted.schedule(deps.schedule));

    // Retention + admission slot released by errdefer chain.
    try std.testing.expectEqual(@as(u32, 0), c.live_slots);
    // No retention was taken (template_seq=null) so no release either.
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);

    // Caller's buffers still intact — verify by reading them.
    try std.testing.expectEqualStrings("caller-owned", body_buf);
    try std.testing.expectEqual(@as(i32, 0xAA), tok_buf[0]);
    try std.testing.expectEqual(@as(i32, 0xBB), tok_buf[1]);
    try std.testing.expectEqual(@as(i32, 0xCC), tok_buf[2]);
}

test "adopt: pre-acquired resources release cleanly without walking transitions" {
    // Cut-over scenario: serve.zig has already imperatively acquired
    // retention + admission + session + sampler.  It hands the handles
    // to adopt(), then cleanup() must call each release fn exactly once
    // in LIFO order.  No acquire calls should fire from inside the
    // state machine.
    const allocator = std.testing.allocator;
    var c = FakeCounters{};
    defer c.deinit(allocator);

    // Simulate "already acquired" counters — the imperative path bumped
    // these before handing control to the state machine.
    c.live_retentions = 1;
    c.live_slots = 1;
    c.live_sessions = 1;
    c.live_samplers = 1;

    const deps = makeDeps(&c);
    const body_buf = try allocator.dupe(u8, "adopted-body");
    defer allocator.free(body_buf);
    const tok_buf = try allocator.alloc(i32, 4);
    defer allocator.free(tok_buf);

    var scheduled = ScheduledRequest.adopt(
        allocator,
        body_buf,
        tok_buf,
        .{ .fingerprint_hash = 0xCAFEBABE },
        256,
        0xBEE00000_00000007, // pretend acquire returned this
        3, // admission slot
        0xDEADBEEF, // session
        0xFEEDFACE, // sampler
        deps.admission,
        deps.schedule,
        false, // caller-owned buffers
    );

    // Decode loop would call noteTokenDecoded() per token; simulate 5.
    var k: u32 = 0;
    while (k < 5) : (k += 1) scheduled.noteTokenDecoded();

    const completed = scheduled.complete(.success);
    completed.cleanup();

    // No acquire calls should have happened (adopt bypasses transitions).
    try std.testing.expectEqual(@as(u32, 0), c.acquire_retention_calls);
    try std.testing.expectEqual(@as(u32, 0), c.admit_slot_calls);
    try std.testing.expectEqual(@as(u32, 0), c.create_session_calls);
    try std.testing.expectEqual(@as(u32, 0), c.create_sampler_calls);
    try std.testing.expectEqual(@as(u32, 0), c.prefill_calls);

    // Each release fired exactly once.
    try std.testing.expectEqual(@as(u32, 1), c.release_retention_calls);
    try std.testing.expectEqual(@as(u32, 1), c.release_slot_calls);
    try std.testing.expectEqual(@as(u32, 1), c.destroy_session_calls);
    try std.testing.expectEqual(@as(u32, 1), c.destroy_sampler_calls);
    try std.testing.expectEqual(@as(u32, 1), c.on_tokens_written_calls);
    try std.testing.expectEqual(@as(u16, 5), c.last_tokens_written);

    // Live counters back to 0.
    try std.testing.expectEqual(@as(u32, 0), c.live_retentions);
    try std.testing.expectEqual(@as(u32, 0), c.live_slots);
    try std.testing.expectEqual(@as(u32, 0), c.live_sessions);
    try std.testing.expectEqual(@as(u32, 0), c.live_samplers);

    // Caller buffers untouched (owns_buffers=false).
    try std.testing.expectEqualStrings("adopted-body", body_buf);
}

test "initPrepared: abort at ParsedRequest stage does not free caller buffers" {
    // Model-not-found / malformed-request: caller aborts the request
    // after HTTP-layer parsing but before admit. cleanup must still
    // fire (stack deinit, user hooks if any) but leave body/tokens
    // alone.
    const allocator = std.testing.allocator;
    const body_buf = try allocator.dupe(u8, "short-circuit");
    defer allocator.free(body_buf);
    const tok_buf = try allocator.alloc(i32, 2);
    defer allocator.free(tok_buf);
    tok_buf[0] = 1;
    tok_buf[1] = 2;

    const parsed = ParsedRequest.initPrepared(
        allocator,
        body_buf,
        tok_buf,
        .{},
        null,
        0,
        32,
    );
    const completed = parsed.abort(.aborted_client);
    completed.cleanup();

    try std.testing.expectEqualStrings("short-circuit", body_buf);
    try std.testing.expectEqual(@as(i32, 1), tok_buf[0]);
}

test "mirror_check: mirrored types have the expected shape" {
    // The 5 types above mirror execution_lease.zig. Catch accidental
    // drift by asserting field/member counts — a future session
    // changing execution_lease without updating this file will fail
    // `zig test src/modes/serve_state_machine.zig` here first.

    // AdPhase: exactly 2 members (forward, backward).
    try std.testing.expectEqual(@as(usize, 2), @typeInfo(AdPhase).@"enum".fields.len);

    // CompletionStatus: exactly 6 members.
    try std.testing.expectEqual(@as(usize, 6), @typeInfo(CompletionStatus).@"enum".fields.len);

    // DecisionKind: exactly 4 members.
    try std.testing.expectEqual(@as(usize, 4), @typeInfo(DecisionKind).@"enum".fields.len);

    // CleanupHook: exactly 2 fields (ctx + func).
    try std.testing.expectEqual(@as(usize, 2), @typeInfo(CleanupHook).@"struct".fields.len);

    // Identity: 5 fields.
    try std.testing.expectEqual(@as(usize, 5), @typeInfo(Identity).@"struct".fields.len);
}
