// metrics.zig — typed-metrics receiver module (WT-8).
//
// Purpose: give today's Policy-plane primitives (ConcurrencyGate,
// Closure-Ladder state, boot-diagnostics) a canonical "publish my
// state" contract that a future HTTP /metrics endpoint can read
// without reaching into each subsystem's internals.
//
// Contract direction (important):
//
//   subsystem ─► adapter ─► Metric records ─► MetricsRegistry.publish
//
// The registry is a passive RECEIVER. It never pulls. Nothing in this
// module imports from src/runtime/ or src/tools/ — keeps the import
// graph a DAG rooted at metrics.zig, which makes `/metrics` endpoint
// wiring a pure addition on the consumer side later.
//
// Prometheus text format is implemented here (not in the HTTP layer)
// because the rendering is a pure function of the Metric list — and
// having it live with the tests makes regressions loud.

const std = @import("std");

// ---------------------------------------------------------------------------
// MetricValue + Metric
// ---------------------------------------------------------------------------

pub const MetricKind = enum { counter, gauge, info };

pub const MetricValue = union(enum) {
    /// Integer counters / gauges (in-flight count, packets written, ...).
    scalar_u64: u64,
    /// Float gauges (latency ms, throughput tokens/sec, ...).
    scalar_f64: f64,
    /// A ladder-style categorical state. Rendered as `name{state="green"} 1`.
    /// The string is BORROWED — the publisher must keep it alive at least
    /// until the registry is deinit'd or the metric is overwritten by a
    /// later publish with the same `name`.
    labelled_enum: []const u8,
};

pub const Metric = struct {
    /// Canonical metric identifier (e.g. "zigllm_embed_in_flight").
    /// BORROWED — publisher-owned, stable for the registry's lifetime.
    name: []const u8,
    /// One-line human-readable description (Prometheus `# HELP`).
    /// BORROWED.
    help: []const u8,
    kind: MetricKind = .gauge,
    value: MetricValue,
};

// ---------------------------------------------------------------------------
// MetricsRegistry
// ---------------------------------------------------------------------------

pub const PublishError = error{OutOfMemory};

/// Thread-safe, insertion-ordered typed-metric receiver.
///
/// Semantics:
///   - publish(m) with a new `name`    → appends.
///   - publish(m) with an existing name → overwrites the value AND the
///                                        (help, kind) fields (they are
///                                        static per publisher so this is
///                                        almost always a no-op; we still
///                                        overwrite so a misuse is visible
///                                        via renderPrometheus).
///   - list() returns the metrics in PUBLISH-FIRST-SEEN order — deterministic
///                                        across a series of publishes as
///                                        long as the publisher order is
///                                        stable. Tests lean on this.
pub const MetricsRegistry = struct {
    allocator: std.mem.Allocator,
    items: std.ArrayListUnmanaged(Metric) = .{},
    /// name → index into items. All keys are SLICES into `Metric.name`;
    /// the publisher owns the memory. We never dupe the keys — zero-copy
    /// by design. Iterator ordering in this map is NOT deterministic; we
    /// use it only for lookup, never for rendering.
    index: std.StringHashMapUnmanaged(usize) = .{},
    mu: std.Thread.Mutex = .{},

    pub fn init(allocator: std.mem.Allocator) MetricsRegistry {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *MetricsRegistry) void {
        self.items.deinit(self.allocator);
        self.index.deinit(self.allocator);
        self.* = undefined;
    }

    /// Append a new metric, or update an existing one by `name`.
    pub fn publish(self: *MetricsRegistry, m: Metric) PublishError!void {
        self.mu.lock();
        defer self.mu.unlock();

        if (self.index.get(m.name)) |idx| {
            self.items.items[idx] = m;
            return;
        }
        const idx = self.items.items.len;
        try self.items.append(self.allocator, m);
        // key borrows from the stored metric's `name` — stable lifetime
        // because items is an ArrayList (pointers stable until realloc,
        // but we always compare by VALUE via StringHashMap — realloc
        // moves the backing array but the `[]const u8` still points at
        // publisher-owned memory, not at the list storage).
        errdefer _ = self.items.pop();
        try self.index.put(self.allocator, m.name, idx);
    }

    /// Return a borrowed, insertion-ordered view of the metrics.
    /// The slice is valid until the next publish.
    pub fn list(self: *MetricsRegistry) []const Metric {
        // No mutex here — the hot read path is renderPrometheus which
        // locks. For diagnostics / tests we accept the momentary race;
        // the concurrent-publish test asserts count after all publishers
        // have joined, which makes that test deterministic.
        return self.items.items;
    }

    /// Lookup a single metric by name. Returns null when no metric with
    /// that name has been published.
    pub fn listByName(self: *MetricsRegistry, name: []const u8) ?Metric {
        self.mu.lock();
        defer self.mu.unlock();
        const idx = self.index.get(name) orelse return null;
        return self.items.items[idx];
    }

    /// Render the registry as a Prometheus text-exposition v0.0.4 payload.
    /// Writes `# HELP` + `# TYPE` headers for each metric followed by the
    /// sample line(s).
    pub fn renderPrometheus(self: *MetricsRegistry, writer: anytype) !void {
        self.mu.lock();
        defer self.mu.unlock();

        for (self.items.items) |m| {
            try writer.print("# HELP {s} {s}\n", .{ m.name, m.help });
            try writer.print("# TYPE {s} {s}\n", .{ m.name, kindString(m.kind) });
            switch (m.value) {
                .scalar_u64 => |v| try writer.print("{s} {d}\n", .{ m.name, v }),
                .scalar_f64 => |v| try writer.print("{s} {d}\n", .{ m.name, v }),
                .labelled_enum => |s| try writer.print("{s}{{state=\"{s}\"}} 1\n", .{ m.name, s }),
            }
        }
    }
};

fn kindString(k: MetricKind) []const u8 {
    return switch (k) {
        .counter => "counter",
        .gauge => "gauge",
        .info => "gauge", // Prometheus has no `info` primitive; gauge=1 is idiomatic.
    };
}

// ===========================================================================
// Tests
// ===========================================================================

const testing = std.testing;

test "publish + list round-trip preserves fields" {
    var reg = MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    try reg.publish(.{
        .name = "zigllm_in_flight",
        .help = "Current admitted embedding requests",
        .kind = .gauge,
        .value = .{ .scalar_u64 = 3 },
    });

    const list = reg.list();
    try testing.expectEqual(@as(usize, 1), list.len);
    try testing.expectEqualStrings("zigllm_in_flight", list[0].name);
    try testing.expectEqualStrings("Current admitted embedding requests", list[0].help);
    try testing.expectEqual(MetricKind.gauge, list[0].kind);
    try testing.expectEqual(@as(u64, 3), list[0].value.scalar_u64);
}

test "renderPrometheus emits HELP + TYPE headers for every metric" {
    var reg = MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    try reg.publish(.{
        .name = "a_gauge",
        .help = "alpha",
        .kind = .gauge,
        .value = .{ .scalar_u64 = 1 },
    });
    try reg.publish(.{
        .name = "b_counter",
        .help = "beta",
        .kind = .counter,
        .value = .{ .scalar_u64 = 7 },
    });

    var buf = std.ArrayList(u8){};
    defer buf.deinit(testing.allocator);
    try reg.renderPrometheus(buf.writer(testing.allocator));

    const out = buf.items;
    // Each metric produces its own HELP and TYPE.
    try testing.expect(std.mem.indexOf(u8, out, "# HELP a_gauge alpha\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE a_gauge gauge\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "a_gauge 1\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "# HELP b_counter beta\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "# TYPE b_counter counter\n") != null);
    try testing.expect(std.mem.indexOf(u8, out, "b_counter 7\n") != null);
}

test "listByName: unknown name returns null; known name returns the metric" {
    var reg = MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    try reg.publish(.{
        .name = "known",
        .help = "h",
        .value = .{ .scalar_u64 = 42 },
    });

    try testing.expectEqual(@as(?Metric, null), reg.listByName("missing"));
    const got = reg.listByName("known");
    try testing.expect(got != null);
    try testing.expectEqual(@as(u64, 42), got.?.value.scalar_u64);
}

test "concurrent publish from 4 threads: no corruption, final count equals threads * per_thread" {
    var reg = MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    // Each thread publishes N disjoint names. We keep the name strings
    // alive in a single big arena so the test allocator sees one free.
    const n_threads: usize = 4;
    const per_thread: usize = 25;
    const total = n_threads * per_thread;

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Pre-allocate ALL name strings so threads don't race on the arena.
    // Names are "m_<tid>_<i>" — unique per (tid, i).
    const names = try a.alloc([]u8, total);
    for (0..n_threads) |t| {
        for (0..per_thread) |i| {
            names[t * per_thread + i] = try std.fmt.allocPrint(a, "m_{d}_{d}", .{ t, i });
        }
    }

    const ThreadCtx = struct {
        reg: *MetricsRegistry,
        names: []const []u8,
        tid: usize,
        per_thread: usize,
    };
    const WorkerImpl = struct {
        fn go(ctx: ThreadCtx) void {
            for (0..ctx.per_thread) |i| {
                ctx.reg.publish(.{
                    .name = ctx.names[ctx.tid * ctx.per_thread + i],
                    .help = "t",
                    .value = .{ .scalar_u64 = @intCast(ctx.tid * 1000 + i) },
                }) catch unreachable;
            }
        }
    };

    var threads: [4]std.Thread = undefined;
    for (0..n_threads) |t| {
        threads[t] = try std.Thread.spawn(.{}, WorkerImpl.go, .{ThreadCtx{
            .reg = &reg,
            .names = names,
            .tid = t,
            .per_thread = per_thread,
        }});
    }
    for (&threads) |th| th.join();

    try testing.expectEqual(total, reg.list().len);
    // Spot-check: every name is findable via listByName.
    for (names) |n| {
        try testing.expect(reg.listByName(n) != null);
    }
}

test "scalar_u64 renders as `<name> <n>`" {
    var reg = MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    try reg.publish(.{
        .name = "widgets_total",
        .help = "Total widgets observed",
        .kind = .counter,
        .value = .{ .scalar_u64 = 12345 },
    });

    var buf = std.ArrayList(u8){};
    defer buf.deinit(testing.allocator);
    try reg.renderPrometheus(buf.writer(testing.allocator));
    try testing.expect(std.mem.indexOf(u8, buf.items, "widgets_total 12345\n") != null);
}

test "labelled_enum renders as `name{state=\"green\"} 1`" {
    var reg = MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    try reg.publish(.{
        .name = "ladder_meet",
        .help = "Closure-ladder meet state",
        .kind = .info,
        .value = .{ .labelled_enum = "runtime" },
    });

    var buf = std.ArrayList(u8){};
    defer buf.deinit(testing.allocator);
    try reg.renderPrometheus(buf.writer(testing.allocator));
    try testing.expect(std.mem.indexOf(u8, buf.items, "ladder_meet{state=\"runtime\"} 1\n") != null);
}

test "registry deinit frees all captured allocations (testing.allocator catches leaks)" {
    // The body of THIS test IS the assertion. If deinit misses a free,
    // testing.allocator at scope-exit will flag the leak.
    var reg = MetricsRegistry.init(testing.allocator);
    for (0..50) |i| {
        var buf: [32]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "m_{d}", .{i});
        // We must dupe the name into a longer-lived buffer so the metric
        // outlives the bufPrint scope. Use a side arena.
        _ = name;
    }
    // Publish with static names (literals live forever).
    try reg.publish(.{ .name = "a", .help = "h", .value = .{ .scalar_u64 = 1 } });
    try reg.publish(.{ .name = "b", .help = "h", .value = .{ .scalar_u64 = 2 } });
    try reg.publish(.{ .name = "c", .help = "h", .value = .{ .scalar_u64 = 3 } });
    reg.deinit();
}

test "list() ordering is stable: first-seen publish order preserved across overwrites" {
    var reg = MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    try reg.publish(.{ .name = "first", .help = "h", .value = .{ .scalar_u64 = 1 } });
    try reg.publish(.{ .name = "second", .help = "h", .value = .{ .scalar_u64 = 2 } });
    try reg.publish(.{ .name = "third", .help = "h", .value = .{ .scalar_u64 = 3 } });

    // Overwrite `first` — its position in list() must NOT move.
    try reg.publish(.{ .name = "first", .help = "h", .value = .{ .scalar_u64 = 99 } });

    const items = reg.list();
    try testing.expectEqual(@as(usize, 3), items.len);
    try testing.expectEqualStrings("first", items[0].name);
    try testing.expectEqualStrings("second", items[1].name);
    try testing.expectEqualStrings("third", items[2].name);
    try testing.expectEqual(@as(u64, 99), items[0].value.scalar_u64);
}

test "scalar_f64 renders without type tag confusion" {
    var reg = MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    try reg.publish(.{
        .name = "p50_ms",
        .help = "p50 latency in ms",
        .kind = .gauge,
        .value = .{ .scalar_f64 = 12.5 },
    });

    var buf = std.ArrayList(u8){};
    defer buf.deinit(testing.allocator);
    try reg.renderPrometheus(buf.writer(testing.allocator));
    // Prometheus format: `<name> <float>`; we don't mandate precise
    // formatting of the float, just that the name + a number appear on
    // a line together.
    try testing.expect(std.mem.indexOf(u8, buf.items, "# TYPE p50_ms gauge\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf.items, "p50_ms ") != null);
}
