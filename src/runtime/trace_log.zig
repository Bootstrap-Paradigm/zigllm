// trace_log.zig — structured JSONL trace buffer (WT-D2).
//
// Replaces scattered `std.debug.print("[tag] ...")` calls in serve.zig +
// scheduler.zig with a single, structured, parseable record format:
//
//   {"ts_ns":123,"lvl":"INFO","event":"prefix_cache_hit","req":42,"k":"v"}
//
// Design choices (not full OpenTelemetry — deliberately lightweight):
//
//   * Fixed-capacity ring buffer. Overflow drops the OLDEST event; we bump
//     a `dropped` counter so draining sees how much observability was lost.
//   * Field values are BORROWED. Callers must either pass static strings or
//     keep the source memory alive until drainJsonl runs. The buffer never
//     dupes strings on the hot path — that keeps emit() O(1) and malloc-free.
//   * Mutex on emit. The task brief says "lock-free single-writer", but
//     serve.zig is multi-threaded (the HTTP loop + scheduler tick + LoRA
//     reload watcher all emit concurrently). A short mutex under ~4 KB of
//     struct copy is the honest implementation; callers get serialized
//     append semantics and no torn reads in drainJsonl. A truly lock-free
//     SPSC design would force a single-producer discipline the callers
//     cannot guarantee today.
//   * Format matches evidence_archive.zig's jsonLine() shape (one JSON
//     object per line, \n terminated). Log aggregators + the existing
//     evidence post-processors can share one JSONL parser.
//
// Intentional non-goals for this cut:
//   - No sampling / rate-limiting (add later; right now every emit lands).
//   - No async flush thread. drainJsonl runs synchronously on the caller.
//   - No wire-up to serve.zig / scheduler.zig. That is a follow-up cut.
//
// Correlation with evidence_archive:
//   Evidence packets describe WHAT the runtime decided (causal record);
//   trace events describe WHAT HAPPENED AT THE EDGE (operational record).
//   Both use JSONL + ts_ns + request_id so an aggregator can interleave.

const std = @import("std");

// ---------------------------------------------------------------------------
// Event types
// ---------------------------------------------------------------------------

pub const Level = enum(u8) {
    info = 0,
    warn = 1,
    err = 2,

    pub fn asStr(self: Level) []const u8 {
        return switch (self) {
            .info => "INFO",
            .warn => "WARN",
            .err => "ERROR",
        };
    }
};

/// Single key-value pair attached to a trace event. Values are
/// BORROWED — publisher keeps memory alive at least until drain.
pub const KeyVal = struct {
    key: []const u8,
    value: Value,

    pub const Value = union(enum) {
        str: []const u8,
        int: i64,
        uint: u64,
        float: f64,
        boolean: bool,
    };
};

/// Compile-time cap on fields per event. Exceeding this in emit() silently
/// truncates — we prefer bounded allocation to an OOM path on the log hot path.
pub const MAX_FIELDS_PER_EVENT: usize = 8;

pub const TraceEvent = struct {
    ts_ns: i128,
    level: Level,
    /// Short event name (e.g. "prefix_cache_hit", "decode_error").
    /// BORROWED. Callers should pass string literals.
    event: []const u8,
    /// Optional request correlation id. 0 is a sentinel for "no request".
    request_id: ?u64 = null,
    /// Number of valid entries in `fields_buf`.
    field_count: u8 = 0,
    /// Inline storage — avoids heap alloc on emit.
    fields_buf: [MAX_FIELDS_PER_EVENT]KeyVal = undefined,

    pub fn fields(self: *const TraceEvent) []const KeyVal {
        return self.fields_buf[0..self.field_count];
    }

    /// Emit this event as one JSON object followed by a newline.
    pub fn jsonLine(self: *const TraceEvent, writer: anytype) !void {
        try writer.writeAll("{\"ts_ns\":");
        try writer.print("{d}", .{self.ts_ns});
        try writer.writeAll(",\"lvl\":\"");
        try writer.writeAll(self.level.asStr());
        try writer.writeAll("\",\"event\":\"");
        try writeJsonString(writer, self.event);
        try writer.writeAll("\"");
        if (self.request_id) |rid| {
            try writer.print(",\"req\":{d}", .{rid});
        }
        for (self.fields()) |kv| {
            try writer.writeAll(",\"");
            try writeJsonString(writer, kv.key);
            try writer.writeAll("\":");
            try writeJsonValue(writer, kv.value);
        }
        try writer.writeAll("}\n");
    }
};

fn writeJsonString(writer: anytype, s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            0x00...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                try writer.print("\\u{x:0>4}", .{c});
            },
            else => try writer.writeByte(c),
        }
    }
}

fn writeJsonValue(writer: anytype, v: KeyVal.Value) !void {
    switch (v) {
        .str => |s| {
            try writer.writeAll("\"");
            try writeJsonString(writer, s);
            try writer.writeAll("\"");
        },
        .int => |n| try writer.print("{d}", .{n}),
        .uint => |n| try writer.print("{d}", .{n}),
        .float => |f| try writer.print("{d}", .{f}),
        .boolean => |b| try writer.writeAll(if (b) "true" else "false"),
    }
}

// ---------------------------------------------------------------------------
// TraceBuffer
// ---------------------------------------------------------------------------

pub const DEFAULT_CAPACITY: usize = 2048;

/// Fixed-capacity ring buffer. Writes are mutex-serialized; reads via
/// drainJsonl() take a snapshot under the same mutex. Overflow drops
/// the oldest entry and bumps `dropped`.
pub fn TraceBuffer(comptime CAP: usize) type {
    comptime {
        if (CAP == 0) @compileError("TraceBuffer capacity must be > 0");
        // Not strictly required, but a power-of-two keeps the index wrap free.
        // We don't enforce it — just optimise the common case.
    }
    return struct {
        const Self = @This();

        buf: [CAP]TraceEvent = undefined,
        /// Index of the oldest event (read cursor).
        head: usize = 0,
        /// Count of valid events in `buf` (0..CAP).
        len: usize = 0,
        /// Number of events dropped due to overflow since construction.
        dropped: u64 = 0,
        /// Total events ever emitted (includes dropped + live).
        emitted_total: u64 = 0,
        mu: std.Thread.Mutex = .{},
        /// When true, emit() also writes a line to stderr. Intended for
        /// interactive debugging ONLY — the ring buffer is still the
        /// canonical record.
        debug_print: bool = false,

        pub fn init() Self {
            return .{};
        }

        /// Return the capacity of this buffer (compile-time constant).
        pub fn capacity(_: *const Self) usize {
            return CAP;
        }

        /// Set whether emit() mirrors each event to stderr. Safe to call
        /// from any thread.
        pub fn enableDebugPrint(self: *Self, on: bool) void {
            self.mu.lock();
            defer self.mu.unlock();
            self.debug_print = on;
        }

        /// Append one event. `kvs` is copied by value into the event's
        /// inline field storage; the string/slice values inside KeyVal
        /// are NOT duped (see module doc — borrowed semantics).
        ///
        /// If `kvs.len > MAX_FIELDS_PER_EVENT`, extra fields are dropped
        /// silently (we prefer that over failing the log call).
        pub fn emit(
            self: *Self,
            level: Level,
            event: []const u8,
            request_id: ?u64,
            kvs: []const KeyVal,
        ) void {
            var ev: TraceEvent = .{
                .ts_ns = std.time.nanoTimestamp(),
                .level = level,
                .event = event,
                .request_id = request_id,
            };
            const n: u8 = @intCast(@min(kvs.len, MAX_FIELDS_PER_EVENT));
            var i: u8 = 0;
            while (i < n) : (i += 1) {
                ev.fields_buf[i] = kvs[i];
            }
            ev.field_count = n;

            self.mu.lock();
            defer self.mu.unlock();

            self.emitted_total += 1;

            if (self.len < CAP) {
                const slot = (self.head + self.len) % CAP;
                self.buf[slot] = ev;
                self.len += 1;
            } else {
                // Overflow: drop oldest, advance head, write in freed slot.
                self.buf[self.head] = ev;
                self.head = (self.head + 1) % CAP;
                self.dropped += 1;
            }

            if (self.debug_print) {
                // Mirror to stderr using std.debug.print; we let it drop on
                // error since debug mirroring is opportunistic.
                var buf: [1024]u8 = undefined;
                var fbs = std.io.fixedBufferStream(&buf);
                ev.jsonLine(fbs.writer()) catch {};
                const line = fbs.getWritten();
                std.debug.print("{s}", .{line});
            }
        }

        /// Drain the buffer: write every currently-live event as a
        /// JSONL line, oldest first. After draining, the buffer is
        /// empty (len = 0). `dropped` is PRESERVED so the next drain
        /// can still see historical loss.
        pub fn drainJsonl(self: *Self, writer: anytype) !void {
            self.mu.lock();
            defer self.mu.unlock();

            var i: usize = 0;
            while (i < self.len) : (i += 1) {
                const slot = (self.head + i) % CAP;
                try self.buf[slot].jsonLine(writer);
            }
            self.head = 0;
            self.len = 0;
        }

        /// Drain the buffer into a caller-owned ArrayList. Convenience
        /// wrapper around drainJsonl().
        pub fn drainToArrayList(
            self: *Self,
            allocator: std.mem.Allocator,
            out: *std.ArrayListUnmanaged(u8),
        ) !void {
            try self.drainJsonl(out.writer(allocator));
        }

        /// Snapshot of the current buffer state. Useful for tests /
        /// health endpoints without consuming the contents.
        pub const Stats = struct {
            live: usize,
            capacity: usize,
            dropped: u64,
            emitted_total: u64,
        };

        pub fn stats(self: *Self) Stats {
            self.mu.lock();
            defer self.mu.unlock();
            return .{
                .live = self.len,
                .capacity = CAP,
                .dropped = self.dropped,
                .emitted_total = self.emitted_total,
            };
        }
    };
}

/// Default-capacity TraceBuffer alias. Most callers should use this
/// rather than instantiating `TraceBuffer(N)` directly.
pub const DefaultTraceBuffer = TraceBuffer(DEFAULT_CAPACITY);

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "level asStr: all levels render expected strings" {
    try testing.expectEqualStrings("INFO", Level.info.asStr());
    try testing.expectEqualStrings("WARN", Level.warn.asStr());
    try testing.expectEqualStrings("ERROR", Level.err.asStr());
}

test "TraceEvent.jsonLine: basic event without request_id or fields" {
    const ev = TraceEvent{
        .ts_ns = 1000,
        .level = .info,
        .event = "server_start",
    };
    var buf: [256]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try ev.jsonLine(fbs.writer());
    const line = fbs.getWritten();
    try testing.expectEqualStrings(
        "{\"ts_ns\":1000,\"lvl\":\"INFO\",\"event\":\"server_start\"}\n",
        line,
    );
}

test "TraceEvent.jsonLine: with request_id and mixed-type fields" {
    var ev = TraceEvent{
        .ts_ns = 42,
        .level = .warn,
        .event = "cache_miss",
        .request_id = 7,
    };
    ev.fields_buf[0] = .{ .key = "hash", .value = .{ .uint = 0xdeadbeef } };
    ev.fields_buf[1] = .{ .key = "tokens", .value = .{ .int = -12 } };
    ev.fields_buf[2] = .{ .key = "model", .value = .{ .str = "qwen" } };
    ev.fields_buf[3] = .{ .key = "stream", .value = .{ .boolean = true } };
    ev.field_count = 4;

    var buf: [512]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try ev.jsonLine(fbs.writer());
    const line = fbs.getWritten();

    try testing.expect(std.mem.indexOf(u8, line, "\"ts_ns\":42") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"lvl\":\"WARN\"") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"event\":\"cache_miss\"") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"req\":7") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"hash\":3735928559") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"tokens\":-12") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"model\":\"qwen\"") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"stream\":true") != null);
    try testing.expect(std.mem.endsWith(u8, line, "}\n"));
}

test "TraceEvent.jsonLine: escapes quotes / backslashes / control chars" {
    const ev = TraceEvent{
        .ts_ns = 1,
        .level = .err,
        .event = "bad\"event\\name",
    };
    var buf: [256]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try ev.jsonLine(fbs.writer());
    const line = fbs.getWritten();
    try testing.expect(std.mem.indexOf(u8, line, "bad\\\"event\\\\name") != null);
    // Round-trip through std.json.parse to prove it's valid JSON.
    const parsed = try std.json.parseFromSlice(
        std.json.Value,
        testing.allocator,
        std.mem.trimRight(u8, line, "\n"),
        .{},
    );
    defer parsed.deinit();
}

test "TraceBuffer: emit then drain yields events in FIFO order" {
    var tb = TraceBuffer(4).init();

    tb.emit(.info, "a", null, &.{});
    tb.emit(.warn, "b", 100, &.{});
    tb.emit(.err, "c", 101, &.{
        .{ .key = "k", .value = .{ .int = 9 } },
    });

    var buf: std.ArrayListUnmanaged(u8) = .{};
    defer buf.deinit(testing.allocator);
    try tb.drainJsonl(buf.writer(testing.allocator));

    var line_iter = std.mem.splitScalar(u8, buf.items, '\n');
    const l0 = line_iter.next().?;
    const l1 = line_iter.next().?;
    const l2 = line_iter.next().?;

    try testing.expect(std.mem.indexOf(u8, l0, "\"event\":\"a\"") != null);
    try testing.expect(std.mem.indexOf(u8, l1, "\"event\":\"b\"") != null);
    try testing.expect(std.mem.indexOf(u8, l1, "\"req\":100") != null);
    try testing.expect(std.mem.indexOf(u8, l2, "\"event\":\"c\"") != null);
    try testing.expect(std.mem.indexOf(u8, l2, "\"k\":9") != null);

    // Drain empties the buffer.
    const s = tb.stats();
    try testing.expectEqual(@as(usize, 0), s.live);
    try testing.expectEqual(@as(u64, 3), s.emitted_total);
    try testing.expectEqual(@as(u64, 0), s.dropped);
}

test "TraceBuffer: overflow drops oldest and bumps dropped" {
    var tb = TraceBuffer(3).init();

    // Capacity 3. Emit 5 — first two should be dropped.
    tb.emit(.info, "e0", null, &.{});
    tb.emit(.info, "e1", null, &.{});
    tb.emit(.info, "e2", null, &.{});
    tb.emit(.info, "e3", null, &.{});
    tb.emit(.info, "e4", null, &.{});

    const s = tb.stats();
    try testing.expectEqual(@as(usize, 3), s.live);
    try testing.expectEqual(@as(u64, 2), s.dropped);
    try testing.expectEqual(@as(u64, 5), s.emitted_total);

    var buf: std.ArrayListUnmanaged(u8) = .{};
    defer buf.deinit(testing.allocator);
    try tb.drainJsonl(buf.writer(testing.allocator));

    // Only e2, e3, e4 survive, in that order.
    try testing.expect(std.mem.indexOf(u8, buf.items, "\"event\":\"e2\"") != null);
    try testing.expect(std.mem.indexOf(u8, buf.items, "\"event\":\"e3\"") != null);
    try testing.expect(std.mem.indexOf(u8, buf.items, "\"event\":\"e4\"") != null);
    try testing.expect(std.mem.indexOf(u8, buf.items, "\"event\":\"e0\"") == null);
    try testing.expect(std.mem.indexOf(u8, buf.items, "\"event\":\"e1\"") == null);
}

test "TraceBuffer: more than MAX_FIELDS_PER_EVENT fields are truncated, not errored" {
    var tb = TraceBuffer(2).init();

    var many: [MAX_FIELDS_PER_EVENT + 4]KeyVal = undefined;
    for (&many, 0..) |*kv, i| {
        kv.* = .{ .key = "x", .value = .{ .uint = @intCast(i) } };
    }

    tb.emit(.info, "overflow_fields", null, &many);

    var buf: std.ArrayListUnmanaged(u8) = .{};
    defer buf.deinit(testing.allocator);
    try tb.drainJsonl(buf.writer(testing.allocator));

    // Count ":" occurrences on a single line — 1 for ts_ns, 1 for lvl, 1
    // for event, then one per field. Total = 3 + MAX_FIELDS_PER_EVENT.
    var colon_count: usize = 0;
    for (buf.items) |c| {
        if (c == ':') colon_count += 1;
    }
    try testing.expectEqual(@as(usize, 3 + MAX_FIELDS_PER_EVENT), colon_count);
}

test "TraceBuffer: determinism — identical emit sequences produce identical output modulo ts_ns" {
    var a = TraceBuffer(8).init();
    var b = TraceBuffer(8).init();

    a.emit(.info, "x", 1, &.{.{ .key = "n", .value = .{ .int = 1 } }});
    a.emit(.warn, "y", 2, &.{});
    b.emit(.info, "x", 1, &.{.{ .key = "n", .value = .{ .int = 1 } }});
    b.emit(.warn, "y", 2, &.{});

    var ba: std.ArrayListUnmanaged(u8) = .{};
    defer ba.deinit(testing.allocator);
    var bb: std.ArrayListUnmanaged(u8) = .{};
    defer bb.deinit(testing.allocator);
    try a.drainJsonl(ba.writer(testing.allocator));
    try b.drainJsonl(bb.writer(testing.allocator));

    // Strip the ts_ns field from each line — timestamps will differ by
    // a few ns even within a single-threaded test.
    const stripped_a = try stripTsField(testing.allocator, ba.items);
    defer testing.allocator.free(stripped_a);
    const stripped_b = try stripTsField(testing.allocator, bb.items);
    defer testing.allocator.free(stripped_b);

    try testing.expectEqualStrings(stripped_a, stripped_b);
}

/// Strip the `"ts_ns":<num>,` prefix from every JSONL line. Used only by
/// the determinism test above.
fn stripTsField(allocator: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .{};
    defer out.deinit(allocator);
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        // "{ts_ns":<digits>,<rest>
        const prefix = "{\"ts_ns\":";
        if (std.mem.startsWith(u8, line, prefix)) {
            const rest = line[prefix.len..];
            if (std.mem.indexOfScalar(u8, rest, ',')) |comma| {
                try out.append(allocator, '{');
                try out.appendSlice(allocator, rest[comma + 1 ..]);
                try out.append(allocator, '\n');
                continue;
            }
        }
        try out.appendSlice(allocator, line);
        try out.append(allocator, '\n');
    }
    return try out.toOwnedSlice(allocator);
}

test "TraceBuffer: drainJsonl on empty buffer writes nothing and doesn't error" {
    var tb = TraceBuffer(4).init();
    var buf: std.ArrayListUnmanaged(u8) = .{};
    defer buf.deinit(testing.allocator);
    try tb.drainJsonl(buf.writer(testing.allocator));
    try testing.expectEqual(@as(usize, 0), buf.items.len);
}

test "TraceBuffer: stats reports accurate live/capacity/dropped/emitted_total" {
    var tb = TraceBuffer(2).init();
    try testing.expectEqual(@as(usize, 2), tb.capacity());

    tb.emit(.info, "a", null, &.{});
    try testing.expectEqual(@as(usize, 1), tb.stats().live);
    tb.emit(.info, "b", null, &.{});
    tb.emit(.info, "c", null, &.{}); // forces drop

    const s = tb.stats();
    try testing.expectEqual(@as(usize, 2), s.live);
    try testing.expectEqual(@as(u64, 1), s.dropped);
    try testing.expectEqual(@as(u64, 3), s.emitted_total);
    try testing.expectEqual(@as(usize, 2), s.capacity);
}

test "TraceBuffer: enableDebugPrint toggles without affecting ring buffer semantics" {
    var tb = TraceBuffer(2).init();
    tb.enableDebugPrint(true);
    tb.emit(.info, "dbg", null, &.{});
    tb.enableDebugPrint(false);
    tb.emit(.info, "silent", null, &.{});

    const s = tb.stats();
    try testing.expectEqual(@as(usize, 2), s.live);
    try testing.expectEqual(@as(u64, 2), s.emitted_total);
    try testing.expectEqual(@as(u64, 0), s.dropped);
}

test "TraceBuffer: concurrent emits from multiple threads preserve emitted_total invariant" {
    var tb = TraceBuffer(64).init();

    const N_THREADS = 4;
    const OPS_PER_THREAD = 500;

    const Ctx = struct {
        tb: *TraceBuffer(64),
        fn worker(self: *@This()) void {
            var i: usize = 0;
            while (i < OPS_PER_THREAD) : (i += 1) {
                self.tb.emit(
                    .info,
                    "concurrent",
                    @intCast(i),
                    &.{.{ .key = "n", .value = .{ .uint = @intCast(i) } }},
                );
            }
        }
    };

    var ctx = Ctx{ .tb = &tb };
    var threads: [N_THREADS]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Ctx.worker, .{&ctx});
    }
    for (threads) |t| t.join();

    const s = tb.stats();
    try testing.expectEqual(@as(u64, N_THREADS * OPS_PER_THREAD), s.emitted_total);
    // live ≤ capacity; dropped = emitted_total - live.
    try testing.expect(s.live <= s.capacity);
    try testing.expectEqual(@as(u64, s.emitted_total - @as(u64, s.live)), s.dropped);
}

test "DefaultTraceBuffer alias has 2048 capacity" {
    var tb = DefaultTraceBuffer.init();
    try testing.expectEqual(@as(usize, DEFAULT_CAPACITY), tb.capacity());
    try testing.expectEqual(@as(usize, 2048), tb.capacity());
}

test "drainJsonl output is line-by-line JSON-parseable" {
    var tb = TraceBuffer(8).init();
    tb.emit(.info, "a", 1, &.{.{ .key = "msg", .value = .{ .str = "hello \"world\"" } }});
    tb.emit(.warn, "b", null, &.{.{ .key = "ratio", .value = .{ .float = 0.75 } }});
    tb.emit(.err, "c", 99, &.{});

    var buf: std.ArrayListUnmanaged(u8) = .{};
    defer buf.deinit(testing.allocator);
    try tb.drainJsonl(buf.writer(testing.allocator));

    var it = std.mem.splitScalar(u8, buf.items, '\n');
    var parsed_count: usize = 0;
    while (it.next()) |line| {
        if (line.len == 0) continue;
        const parsed = try std.json.parseFromSlice(
            std.json.Value,
            testing.allocator,
            line,
            .{},
        );
        defer parsed.deinit();
        parsed_count += 1;
    }
    try testing.expectEqual(@as(usize, 3), parsed_count);
}
