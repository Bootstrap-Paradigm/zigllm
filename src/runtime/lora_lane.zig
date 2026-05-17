// lora_lane.zig — WT-C2 · Per-user LoRA lane runtime activation.
//
// Contract (plan B4 multi-tenant personalization, 2026-04-18):
//   A serving request arrives with an optional `user_id`. A per-user
//   LoRA adapter may exist on disk at `<root>/<user_id>/adapter.gguf`.
//   Before the request enters the decode loop, the lane:
//     1. Looks up or loads the adapter for that user (cached).
//     2. Returns a `LoraHandle` that the dispatch path can use to flip
//        llama_set_adapters_lora (or, with a NULL loader, logs the
//        intent for scaffold callers).
//     3. On session end, `releaseForUser` drops the handle (LRU-aware);
//        `dropUser` force-evicts.
//
// Scope (WT-C2, ADDITIVE ONLY):
//   • serve.zig already has its own UserLoraEntry table (src/modes/
//     serve.zig:412-476). That path loads via llama.cpp's native
//     adapter_lora_init but discards the handle without activating —
//     see line 1643 `_ = getUserLoraAdapter(...)`. This module is the
//     replacement shape, sitting behind a typed VTable so serve.zig
//     can call it as a pre-hook BEFORE prefill without rewriting its
//     own table.
//   • No edits to serve.zig here. The plan is: next session adds one
//     line of wiring in setupConnection that threads the handle into
//     the session, OR the state-machine cut-over does it at admit().
//   • When adapter_loader_fn is null (fake/NULL loader), applyForUser
//     returns a `LoraHandle.null_sentinel` and logs "[lora-lane] would
//     apply lora for user=<id>". This is deliberate — scaffold mode
//     for tests that run without a live llama.cpp context.
//
// Design justification (why not extend serve.zig's UserLoraEntry):
//   UserLoraEntry is a fixed 16-slot array hardcoded to llama.cpp
//   types. It leaks C pointers into serve.zig's request path. A
//   standalone LoraRegistry behind a VTable gives us:
//     • Testable without llama.cpp linked (unit tests use fake loader).
//     • LRU eviction for N > 16 users.
//     • Refcount-based release (so a streaming decode loop can hold
//       the handle across multiple scheduler ticks without races).
//     • Swap target for MFA-lora or IREE-lora backends later — the
//       VTable is the seam.
//
// Plane: Control (per-request dispatch decision) + Resource (adapter
//        lifetime, refcount).
// Dependencies: std only. No llama.cpp, no serve.zig.
//
// Obligation cross-ref:
//   • `per_user_lora_activation` (P1, covered by this module's tests
//     at object level; path-level discharge requires serve.zig wire-
//     in, out of scope for WT-C2).

const std = @import("std");

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Opaque adapter handle returned by a loader. Real impl: `*c
/// .llama_adapter_lora`. Fake impl: a cookie the test controls.
/// `null_sentinel` means "no adapter; log-only lane".
pub const LoraHandle = extern struct {
    /// 0 means no adapter (null lane).
    raw: u64 = 0,

    pub const null_sentinel: LoraHandle = .{ .raw = 0 };

    pub fn isNull(self: LoraHandle) bool {
        return self.raw == 0;
    }
};

/// VTable for adapter backends. The registry is backend-agnostic; a
/// real serve binding passes a vtable wrapping llama.cpp calls. Tests
/// pass a fake that counts invocations.
pub const LoraBackend = struct {
    ctx: ?*anyopaque = null,

    /// Attempt to load an adapter from disk path. MUST return
    /// `LoraHandle.null_sentinel` on failure — never error — so the
    /// lane can silently fall through to the base model. Loggers
    /// belong inside the impl, not here.
    load_fn: *const fn (ctx: ?*anyopaque, path: []const u8) LoraHandle,

    /// Free a previously-loaded adapter. Must be idempotent vs the
    /// null sentinel (no-op when handle.isNull()).
    free_fn: *const fn (ctx: ?*anyopaque, handle: LoraHandle) void,

    /// Apply the adapter to the next decode on the live context.
    /// Optional — if null, the registry skips application but still
    /// tracks the handle (scaffold mode). Tests use this hook to
    /// assert "apply was called for user X with handle Y".
    apply_fn: ?*const fn (ctx: ?*anyopaque, handle: LoraHandle, scale: f32) void = null,
};

/// Config knobs for the registry.
pub const RegistryConfig = struct {
    /// Max users cached. LRU-evicted beyond this. Matches serve.zig's
    /// MAX_USER_LORAS (16) by default.
    max_entries: u32 = 16,
    /// Max length of a user_id string. Keeps the entry POD-sized.
    max_user_id: u32 = 64,
    /// Max length of a path string. 256 matches serve.zig's
    /// lora_path_buf.
    max_path: u32 = 256,
    /// Scale multiplier passed to apply_fn. 1.0 = full adapter.
    default_scale: f32 = 1.0,
};

/// Per-user registry entry. Owns the handle; arena-allocated id/path
/// so iteration is cheap and no extra free paths are needed.
pub const Entry = struct {
    user_id: []const u8,
    path: []const u8,
    handle: LoraHandle,
    /// Monotonic counter bumped on every applyForUser hit. Used by
    /// LRU eviction to pick the oldest-used entry.
    last_used_tick: u64,
    /// Live references held by active decode sessions. Eviction is
    /// blocked until this drops to zero. dropUser force-frees even
    /// with live refs (caller asserts safety).
    refcount: u32,
};

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

/// The per-user LoRA registry. One instance per serve process.
///
/// Lifecycle:
///   var reg = LoraRegistry.init(allocator, backend, root_dir, cfg);
///   defer reg.deinit();
///   ...
///   const handle = reg.applyForUser("alice") catch .null_sentinel;
///   // decode with handle...
///   reg.releaseForUser("alice");
pub const LoraRegistry = struct {
    allocator: std.mem.Allocator,
    backend: LoraBackend,
    root_dir: []const u8,
    cfg: RegistryConfig,
    entries: std.ArrayList(Entry),
    tick: u64,

    /// Diagnostic counters. Tests read these directly.
    stats: Stats = .{},

    pub const Stats = struct {
        applies_total: u64 = 0,
        cache_hits: u64 = 0,
        loads_ok: u64 = 0,
        loads_failed: u64 = 0,
        evictions: u64 = 0,
        drops: u64 = 0,
    };

    pub fn init(
        allocator: std.mem.Allocator,
        backend: LoraBackend,
        root_dir: []const u8,
        cfg: RegistryConfig,
    ) !LoraRegistry {
        return .{
            .allocator = allocator,
            .backend = backend,
            .root_dir = try allocator.dupe(u8, root_dir),
            .cfg = cfg,
            .entries = .{},
            .tick = 0,
        };
    }

    pub fn deinit(self: *LoraRegistry) void {
        // Free every loaded handle through the backend; then free the
        // arena-duped strings.
        for (self.entries.items) |*e| {
            self.backend.free_fn(self.backend.ctx, e.handle);
            self.allocator.free(e.user_id);
            self.allocator.free(e.path);
        }
        self.entries.deinit(self.allocator);
        self.allocator.free(self.root_dir);
    }

    /// Primary entry: look up the adapter for `user_id`, loading on
    /// cache miss. Returns `.null_sentinel` when no adapter file is
    /// available OR the backend declined — callers MUST treat this as
    /// "run without adapter", never as a fatal error.
    ///
    /// Bumps refcount; pair with `releaseForUser`.
    pub fn applyForUser(self: *LoraRegistry, user_id: []const u8) !LoraHandle {
        self.stats.applies_total += 1;

        if (user_id.len == 0 or user_id.len > self.cfg.max_user_id) {
            return .null_sentinel;
        }

        self.tick += 1;

        // Cache hit fast-path.
        if (self.findIndex(user_id)) |idx| {
            const e = &self.entries.items[idx];
            e.last_used_tick = self.tick;
            e.refcount += 1;
            self.stats.cache_hits += 1;
            if (self.backend.apply_fn) |f| {
                f(self.backend.ctx, e.handle, self.cfg.default_scale);
            } else {
                std.log.scoped(.lora_lane).debug(
                    "[lora-lane] would apply lora for user={s} (null apply_fn)",
                    .{user_id},
                );
            }
            return e.handle;
        }

        // Cache miss: ensure room, then load.
        try self.ensureCapacityForOne();

        // Build path: "<root>/<user_id>/adapter.gguf"
        var path_buf: [512]u8 = undefined;
        const path_slice = std.fmt.bufPrint(
            &path_buf,
            "{s}/{s}/adapter.gguf",
            .{ self.root_dir, user_id },
        ) catch return .null_sentinel;
        if (path_slice.len > self.cfg.max_path) return .null_sentinel;

        const handle = self.backend.load_fn(self.backend.ctx, path_slice);
        if (handle.isNull()) {
            self.stats.loads_failed += 1;
            std.log.scoped(.lora_lane).debug(
                "[lora-lane] load declined for user={s} path={s} — continuing without adapter",
                .{ user_id, path_slice },
            );
            return .null_sentinel;
        }
        self.stats.loads_ok += 1;

        const id_owned = try self.allocator.dupe(u8, user_id);
        errdefer self.allocator.free(id_owned);
        const path_owned = try self.allocator.dupe(u8, path_slice);
        errdefer self.allocator.free(path_owned);

        try self.entries.append(self.allocator, .{
            .user_id = id_owned,
            .path = path_owned,
            .handle = handle,
            .last_used_tick = self.tick,
            .refcount = 1,
        });

        if (self.backend.apply_fn) |f| {
            f(self.backend.ctx, handle, self.cfg.default_scale);
        } else {
            std.log.scoped(.lora_lane).debug(
                "[lora-lane] would apply lora for user={s} (null apply_fn, freshly loaded)",
                .{user_id},
            );
        }

        return handle;
    }

    /// Drop one reference taken by `applyForUser`. Entry stays cached
    /// (LRU will reclaim later) unless refcount was already at 0, in
    /// which case this is a no-op (defensive — double-release is
    /// allowed, it just signals a caller bug via a debug log).
    pub fn releaseForUser(self: *LoraRegistry, user_id: []const u8) void {
        if (self.findIndex(user_id)) |idx| {
            const e = &self.entries.items[idx];
            if (e.refcount == 0) {
                std.log.scoped(.lora_lane).debug(
                    "[lora-lane] releaseForUser({s}): refcount already 0 — double-release?",
                    .{user_id},
                );
                return;
            }
            e.refcount -= 1;
        }
    }

    /// Force-evict a user's adapter immediately, regardless of
    /// refcount. Used when the admin rotates a user's adapter file.
    /// Caller is responsible for ensuring no session is mid-decode
    /// against the handle (serve.zig would quiesce first).
    pub fn dropUser(self: *LoraRegistry, user_id: []const u8) bool {
        if (self.findIndex(user_id)) |idx| {
            self.evictAt(idx);
            self.stats.drops += 1;
            return true;
        }
        return false;
    }

    /// Number of live cached entries.
    pub fn size(self: *const LoraRegistry) usize {
        return self.entries.items.len;
    }

    /// Peek a handle without bumping refcount or LRU. For metrics /
    /// diagnostics only.
    pub fn peek(self: *const LoraRegistry, user_id: []const u8) ?LoraHandle {
        if (self.findIndex(user_id)) |idx| return self.entries.items[idx].handle;
        return null;
    }

    // -------------------- internals --------------------

    fn findIndex(self: *const LoraRegistry, user_id: []const u8) ?usize {
        for (self.entries.items, 0..) |e, i| {
            if (std.mem.eql(u8, e.user_id, user_id)) return i;
        }
        return null;
    }

    /// Make sure adding one more entry is legal. Evicts LRU when at
    /// capacity. Fails silently (no error) — if every entry has a
    /// live refcount we refuse to evict, and the caller's load will
    /// just run uncached next time. (Callers treat null_sentinel as
    /// "no adapter" anyway.)
    fn ensureCapacityForOne(self: *LoraRegistry) !void {
        if (self.entries.items.len < self.cfg.max_entries) return;

        // Find oldest with refcount==0.
        var victim_idx: ?usize = null;
        var victim_tick: u64 = std.math.maxInt(u64);
        for (self.entries.items, 0..) |e, i| {
            if (e.refcount == 0 and e.last_used_tick < victim_tick) {
                victim_tick = e.last_used_tick;
                victim_idx = i;
            }
        }
        if (victim_idx) |i| {
            self.evictAt(i);
            self.stats.evictions += 1;
        }
        // If victim_idx is null, capacity is saturated with live
        // refs. We let entries.append below grow beyond max_entries
        // temporarily — better than silently dropping a user. The
        // next release_for_user cycle will bring us back under.
    }

    fn evictAt(self: *LoraRegistry, idx: usize) void {
        const e = self.entries.items[idx];
        self.backend.free_fn(self.backend.ctx, e.handle);
        self.allocator.free(e.user_id);
        self.allocator.free(e.path);
        _ = self.entries.swapRemove(idx);
    }
};

// ---------------------------------------------------------------------------
// Null backend — logs "would apply" and never actually loads anything.
// Useful when serve.zig wants the registry active but the binary wasn't
// linked against llama.cpp (tests, calibration tools, embed-only modes).
// ---------------------------------------------------------------------------

pub const NullBackend = struct {
    pub fn backend() LoraBackend {
        return .{
            .ctx = null,
            .load_fn = loadNoop,
            .free_fn = freeNoop,
            .apply_fn = null,
        };
    }

    fn loadNoop(_: ?*anyopaque, path: []const u8) LoraHandle {
        _ = path;
        // Refuse — null lane. Registry will log and return null.
        return .null_sentinel;
    }

    fn freeNoop(_: ?*anyopaque, _: LoraHandle) void {}
};

// ---------------------------------------------------------------------------
// Tests — fake backend, exhaustive.
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Fake backend used by tests: maintains a call log + can be configured
/// to decline specific paths.
const FakeBackend = struct {
    load_calls: u32 = 0,
    free_calls: u32 = 0,
    apply_calls: u32 = 0,
    next_handle: u64 = 1,
    last_applied_handle: LoraHandle = .null_sentinel,
    last_applied_scale: f32 = 0.0,
    /// If non-empty, load returns null for paths containing any of
    /// these substrings.
    decline_substrs: []const []const u8 = &.{},

    fn vtable(self: *FakeBackend) LoraBackend {
        return .{
            .ctx = self,
            .load_fn = loadImpl,
            .free_fn = freeImpl,
            .apply_fn = applyImpl,
        };
    }

    fn loadImpl(ctx: ?*anyopaque, path: []const u8) LoraHandle {
        const self: *FakeBackend = @ptrCast(@alignCast(ctx.?));
        self.load_calls += 1;
        for (self.decline_substrs) |s| {
            if (std.mem.indexOf(u8, path, s) != null) return .null_sentinel;
        }
        const h = LoraHandle{ .raw = self.next_handle };
        self.next_handle += 1;
        return h;
    }

    fn freeImpl(ctx: ?*anyopaque, handle: LoraHandle) void {
        const self: *FakeBackend = @ptrCast(@alignCast(ctx.?));
        if (!handle.isNull()) self.free_calls += 1;
    }

    fn applyImpl(ctx: ?*anyopaque, handle: LoraHandle, scale: f32) void {
        const self: *FakeBackend = @ptrCast(@alignCast(ctx.?));
        self.apply_calls += 1;
        self.last_applied_handle = handle;
        self.last_applied_scale = scale;
    }
};

test "lora_lane: null backend returns null_sentinel and logs" {
    var reg = try LoraRegistry.init(
        testing.allocator,
        NullBackend.backend(),
        "/tmp/zigllm_lora_test",
        .{},
    );
    defer reg.deinit();

    const h = try reg.applyForUser("alice");
    try testing.expect(h.isNull());
    try testing.expectEqual(@as(u64, 1), reg.stats.applies_total);
    try testing.expectEqual(@as(u64, 1), reg.stats.loads_failed);
    try testing.expectEqual(@as(usize, 0), reg.size());
}

test "lora_lane: fake backend caches first load, reuses on second call" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{},
    );
    defer reg.deinit();

    const h1 = try reg.applyForUser("alice");
    try testing.expect(!h1.isNull());
    try testing.expectEqual(@as(u32, 1), fake.load_calls);
    try testing.expectEqual(@as(usize, 1), reg.size());

    const h2 = try reg.applyForUser("alice");
    try testing.expectEqual(h1.raw, h2.raw);
    try testing.expectEqual(@as(u32, 1), fake.load_calls); // no second load
    try testing.expectEqual(@as(u64, 1), reg.stats.cache_hits);
    try testing.expectEqual(@as(u32, 2), fake.apply_calls); // apply on both
}

test "lora_lane: different users get different handles" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{},
    );
    defer reg.deinit();

    const ha = try reg.applyForUser("alice");
    const hb = try reg.applyForUser("bob");
    try testing.expect(ha.raw != hb.raw);
    try testing.expectEqual(@as(usize, 2), reg.size());
    try testing.expectEqual(@as(u32, 2), fake.load_calls);
}

test "lora_lane: backend decline keeps entry out of cache" {
    var fake = FakeBackend{
        .decline_substrs = &.{"alice"},
    };
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{},
    );
    defer reg.deinit();

    const h = try reg.applyForUser("alice");
    try testing.expect(h.isNull());
    try testing.expectEqual(@as(usize, 0), reg.size());
    try testing.expectEqual(@as(u64, 1), reg.stats.loads_failed);

    // Bob still works.
    const hb = try reg.applyForUser("bob");
    try testing.expect(!hb.isNull());
}

test "lora_lane: dropUser frees the entry and calls backend free" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{},
    );
    defer reg.deinit();

    _ = try reg.applyForUser("alice");
    try testing.expectEqual(@as(usize, 1), reg.size());
    try testing.expectEqual(@as(u32, 0), fake.free_calls);

    try testing.expect(reg.dropUser("alice"));
    try testing.expectEqual(@as(usize, 0), reg.size());
    try testing.expectEqual(@as(u32, 1), fake.free_calls);
    try testing.expectEqual(@as(u64, 1), reg.stats.drops);

    // Drop of non-existent user is false.
    try testing.expect(!reg.dropUser("nobody"));
}

test "lora_lane: releaseForUser decrements refcount, double-release no-ops" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{},
    );
    defer reg.deinit();

    _ = try reg.applyForUser("alice"); // ref=1
    _ = try reg.applyForUser("alice"); // ref=2
    reg.releaseForUser("alice"); // ref=1
    reg.releaseForUser("alice"); // ref=0
    reg.releaseForUser("alice"); // no-op, not a crash

    try testing.expectEqual(@as(usize, 1), reg.size());
}

test "lora_lane: LRU evicts oldest idle when capacity full" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{ .max_entries = 2 },
    );
    defer reg.deinit();

    _ = try reg.applyForUser("alice"); // tick=1 ref=1
    _ = try reg.applyForUser("bob"); // tick=2 ref=1
    reg.releaseForUser("alice"); // ref=0 — eligible
    reg.releaseForUser("bob"); // ref=0 — eligible

    _ = try reg.applyForUser("alice"); // tick=3 → alice newer than bob now
    _ = try reg.applyForUser("carol"); // forces LRU eviction → bob goes

    try testing.expectEqual(@as(usize, 2), reg.size());
    try testing.expect(reg.peek("alice") != null);
    try testing.expect(reg.peek("bob") == null); // evicted
    try testing.expect(reg.peek("carol") != null);
    try testing.expectEqual(@as(u64, 1), reg.stats.evictions);
    try testing.expectEqual(@as(u32, 1), fake.free_calls); // bob's handle freed
}

test "lora_lane: LRU refuses to evict pinned entries (grows beyond max)" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{ .max_entries = 2 },
    );
    defer reg.deinit();

    _ = try reg.applyForUser("alice"); // ref=1 — pinned
    _ = try reg.applyForUser("bob"); // ref=1 — pinned

    // carol arrives — no victim available. Registry grows beyond
    // max_entries rather than drop a user. This is deliberate; a
    // future session can tighten to "reject" if pressure demands.
    _ = try reg.applyForUser("carol");
    try testing.expectEqual(@as(usize, 3), reg.size());
    try testing.expectEqual(@as(u64, 0), reg.stats.evictions);
}

test "lora_lane: empty user_id rejected without load" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{},
    );
    defer reg.deinit();

    const h = try reg.applyForUser("");
    try testing.expect(h.isNull());
    try testing.expectEqual(@as(u32, 0), fake.load_calls);
    try testing.expectEqual(@as(u64, 1), reg.stats.applies_total);
}

test "lora_lane: oversized user_id rejected without load" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{ .max_user_id = 8 },
    );
    defer reg.deinit();

    const h = try reg.applyForUser("this_is_way_too_long_to_pass");
    try testing.expect(h.isNull());
    try testing.expectEqual(@as(u32, 0), fake.load_calls);
}

test "lora_lane: apply_fn null still tracks handle and refcount" {
    // Build a fake that leaves apply_fn null.
    const Local = struct {
        load_count: u32 = 0,
        free_count: u32 = 0,
        fn load(ctx: ?*anyopaque, path: []const u8) LoraHandle {
            _ = path;
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.load_count += 1;
            return .{ .raw = 0xCAFE };
        }
        fn freef(ctx: ?*anyopaque, h: LoraHandle) void {
            _ = h;
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.free_count += 1;
        }
    };
    var l = Local{};
    const backend = LoraBackend{
        .ctx = &l,
        .load_fn = Local.load,
        .free_fn = Local.freef,
        .apply_fn = null,
    };
    var reg = try LoraRegistry.init(testing.allocator, backend, "/x", .{});
    defer reg.deinit();

    const h = try reg.applyForUser("alice");
    try testing.expectEqual(@as(u64, 0xCAFE), h.raw);
    try testing.expectEqual(@as(u32, 1), l.load_count);
    try testing.expectEqual(@as(usize, 1), reg.size());
}

test "lora_lane: peek does not bump tick or refcount" {
    var fake = FakeBackend{};
    var reg = try LoraRegistry.init(
        testing.allocator,
        fake.vtable(),
        "/tmp/zigllm_lora_test",
        .{ .max_entries = 2 },
    );
    defer reg.deinit();

    _ = try reg.applyForUser("alice"); // tick=1
    _ = try reg.applyForUser("bob"); // tick=2
    reg.releaseForUser("alice");
    reg.releaseForUser("bob");

    // peek alice — should NOT refresh her LRU position.
    _ = reg.peek("alice");

    _ = try reg.applyForUser("carol"); // should evict alice (oldest)
    try testing.expect(reg.peek("alice") == null);
    try testing.expect(reg.peek("bob") != null);
}
