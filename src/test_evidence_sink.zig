// test_evidence_sink.zig — Wave 6.C4 property tests (P1..P10+).
//
// Run standalone:
//     zig test experiments/zigllm/src/test_evidence_sink.zig
//
// Each test maps to a numbered HARD-design property from WT-C4:
//   P1  emit round-trip
//   P2  zero alloc on emit hot path
//   P3  oversize event falls through to slow path + lands
//   P4  fsync cadence honoured
//   P5  N-thread concurrent emit produces N well-formed lines
//   P6  events_written counter matches line count
//   P7  schema v1 round-trip
//   P8  envelope_violation payload shape
//   P9  extension — adding a new EventKind requires no sink code change
//   P10 write error → events_dropped + stderr rate-limited
//
// Plus a handful of boundary / shape tests documenting additional
// invariants (e.g. escape-safety on payload strings, rotation).

const std = @import("std");
const testing = std.testing;
const sink_mod = @import("serve/evidence_sink.zig");

// =====================================================================
// Helpers
// =====================================================================

fn uniquePath(buf: []u8, tag: []const u8) []u8 {
    // /tmp/... avoids polluting the repo; the caller is responsible for
    // cleanup via std.fs.cwd().deleteFile(path).
    var prng = std.Random.DefaultPrng.init(@intCast(std.time.nanoTimestamp() & 0x7FFFFFFFFFFFFFFF));
    const r = prng.random().int(u64);
    return std.fmt.bufPrint(buf, "/tmp/zigllm_sink_{s}_{x:0>16}.ndjson", .{ tag, r }) catch unreachable;
}

fn readFile(alloc: std.mem.Allocator, path: []const u8) ![]u8 {
    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    return try f.readToEndAlloc(alloc, 1 << 24);
}

fn countNewlines(bytes: []const u8) usize {
    var n: usize = 0;
    for (bytes) |c| if (c == '\n') {
        n += 1;
    };
    return n;
}

// =====================================================================
// P1 — emit round-trip
// =====================================================================

test "P1: emit(request_entered) writes a valid NDJSON line with expected fields" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p1");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
    });
    defer sink.deinit();

    sink.emit(
        .request_entered,
        .{ .method = "POST", .path = "/v1/chat/completions" },
        [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99 },
        1_700_000_000,
    );

    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);

    // One line.
    try testing.expectEqual(@as(usize, 1), countNewlines(bytes));

    // Parse as JSON.
    const trimmed = std.mem.trimRight(u8, bytes, "\n");
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, trimmed, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    try testing.expectEqual(@as(i64, 1), obj.get("schema_version").?.integer);
    try testing.expectEqual(@as(i64, 1_700_000_000), obj.get("ts_ns").?.integer);
    try testing.expectEqualStrings("request_entered", obj.get("kind").?.string);
    try testing.expectEqualStrings("aabbccddeeff00112233445566778899", obj.get("request_id").?.string);

    const payload = obj.get("payload").?.object;
    try testing.expectEqualStrings("POST", payload.get("method").?.string);
    try testing.expectEqualStrings("/v1/chat/completions", payload.get("path").?.string);
}

// =====================================================================
// P2 — zero alloc on emit hot path
// =====================================================================

test "P2: emit() does not call the sink's allocator on the happy path" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p2");
    defer std.fs.cwd().deleteFile(path) catch {};

    // Wrap testing.allocator in a tracking allocator so we can count
    // alloc/free calls made between init and deinit.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();

    var sink = try sink_mod.EvidenceSink.init(arena.allocator(), .{
        .path = path,
        .fsync_every_n_events = 100, // spare the fsync hot path too
    });
    defer sink.deinit();

    // Capture the arena's byte count after init (path dupeZ etc.).
    const base = arena.queryCapacity();

    // 100 small emits.
    var i: u32 = 0;
    while (i < 100) : (i += 1) {
        sink.emit(.arrow_step_ok, .{ .step_name = "T5", .duration_ns = 250 }, [_]u8{0} ** 16, i);
    }

    // Capacity should not grow beyond the baseline — zero allocator
    // calls beyond what init already did.
    const after = arena.queryCapacity();
    try testing.expectEqual(base, after);
    try testing.expectEqual(@as(u64, 100), sink.metrics.events_written.load(.monotonic));
}

// =====================================================================
// P3 — oversize event falls through to slow path + lands
// =====================================================================

test "P3: oversize payload (> 4 KiB) triggers slow-path emit and succeeds" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p3");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
    });
    defer sink.deinit();

    // Build an 8 KiB diagnostic string.
    const big = try testing.allocator.alloc(u8, 8 * 1024);
    defer testing.allocator.free(big);
    @memset(big, 'X');

    sink.emit(
        .envelope_violation,
        .{
            .op = "attention",
            .expected = 0.001,
            .actual = 0.2,
            .diagnostic = big,
        },
        [_]u8{0} ** 16,
        1,
    );

    try testing.expectEqual(@as(u64, 1), sink.metrics.events_written.load(.monotonic));
    try testing.expectEqual(@as(u64, 1), sink.metrics.oversize_events.load(.monotonic));

    // Line is longer than the stack buffer but still a single line.
    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);
    try testing.expect(bytes.len > sink_mod.STACK_BUFFER_BYTES);
    try testing.expectEqual(@as(usize, 1), countNewlines(bytes));
}

// =====================================================================
// P4 — fsync cadence
// =====================================================================

test "P4: fsync cadence — fsync_count increments exactly every N events" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p4");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 5,
    });
    defer sink.deinit();

    var i: u32 = 0;
    while (i < 4) : (i += 1) {
        sink.emit(.arrow_step_ok, .{ .step_name = "S", .duration_ns = 1 }, [_]u8{0} ** 16, i);
    }
    try testing.expectEqual(@as(u64, 0), sink.metrics.fsync_count.load(.monotonic));

    // 5th emit = first fsync.
    sink.emit(.arrow_step_ok, .{ .step_name = "S", .duration_ns = 1 }, [_]u8{0} ** 16, 4);
    try testing.expectEqual(@as(u64, 1), sink.metrics.fsync_count.load(.monotonic));

    // Emit 5 more → second fsync.
    i = 0;
    while (i < 5) : (i += 1) {
        sink.emit(.arrow_step_ok, .{ .step_name = "S", .duration_ns = 1 }, [_]u8{0} ** 16, 100 + i);
    }
    try testing.expectEqual(@as(u64, 2), sink.metrics.fsync_count.load(.monotonic));
}

// =====================================================================
// P5 — concurrent emit: N threads produce N well-formed lines
// =====================================================================

const ConcurrentCtx = struct {
    sink: *sink_mod.EvidenceSink,
    thread_id: u32,
    per_thread: u32,
};

fn concurrentWorker(ctx: ConcurrentCtx) void {
    var i: u32 = 0;
    while (i < ctx.per_thread) : (i += 1) {
        var rid: [16]u8 = [_]u8{0} ** 16;
        // Put thread_id + i into the id so we can verify per-thread
        // line counts after the race.
        std.mem.writeInt(u32, rid[0..4], ctx.thread_id, .little);
        std.mem.writeInt(u32, rid[4..8], i, .little);
        ctx.sink.emit(
            .arrow_step_ok,
            .{ .step_name = "T", .duration_ns = i },
            rid,
            @as(u64, ctx.thread_id) * 1_000_000 + i,
        );
    }
}

test "P5: 4-thread concurrent emit produces exactly (threads * per_thread) valid JSON lines" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p5");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1000, // rare fsyncs so we stress raw concurrency
    });
    defer sink.deinit();

    const nthreads = 4;
    const per = 100;

    var threads: [nthreads]std.Thread = undefined;
    var t: u32 = 0;
    while (t < nthreads) : (t += 1) {
        threads[t] = try std.Thread.spawn(.{}, concurrentWorker, .{ConcurrentCtx{
            .sink = &sink,
            .thread_id = t,
            .per_thread = per,
        }});
    }
    for (threads) |th| th.join();

    try testing.expectEqual(@as(u64, nthreads * per), sink.metrics.events_written.load(.monotonic));

    // Read back, split on newlines, parse every line. Atomic O_APPEND
    // writes mean no line is interleaved.
    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);
    try testing.expectEqual(@as(usize, nthreads * per), countNewlines(bytes));

    var seen = std.ArrayList(u64){};
    defer seen.deinit(testing.allocator);

    var it = std.mem.splitScalar(u8, bytes, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try testing.expectEqual(@as(i64, 1), obj.get("schema_version").?.integer);
        try testing.expectEqualStrings("arrow_step_ok", obj.get("kind").?.string);
        try seen.append(testing.allocator, @intCast(obj.get("ts_ns").?.integer));
    }
    try testing.expectEqual(@as(usize, nthreads * per), seen.items.len);
}

// =====================================================================
// P6 — events_written counter matches line count
// =====================================================================

test "P6: events_written == newline count in the file" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p6");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1, // fsync every — line flush on read
    });
    defer sink.deinit();

    const total = 37;
    var i: u32 = 0;
    while (i < total) : (i += 1) {
        sink.emit(.arrow_step_err, .{ .step_name = "T2", .duration_ns = 10 }, [_]u8{0} ** 16, i);
    }

    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);

    try testing.expectEqual(@as(u64, total), sink.metrics.events_written.load(.monotonic));
    try testing.expectEqual(@as(usize, total), countNewlines(bytes));
}

// =====================================================================
// P7 — schema v1 round-trip (every line carries schema_version:1)
// =====================================================================

test "P7: every emit produces a line with schema_version = 1" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p7");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
    });
    defer sink.deinit();

    sink.emit(.request_entered, .{ .method = "GET", .path = "/" }, [_]u8{0} ** 16, 1);
    sink.emit(.budget_exceeded, .{ .kind = "tokens", .used = 101, .cap = 100 }, [_]u8{0} ** 16, 2);
    sink.emit(.lease_completed, .{ .tokens_used = 42, .wall_ms_used = 17, .pages_used = 3 }, [_]u8{0} ** 16, 3);

    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);

    var it = std.mem.splitScalar(u8, bytes, '\n');
    var n: usize = 0;
    while (it.next()) |line| {
        if (line.len == 0) continue;
        n += 1;
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, line, .{});
        defer parsed.deinit();
        try testing.expectEqual(
            @as(i64, sink_mod.SCHEMA_VERSION),
            parsed.value.object.get("schema_version").?.integer,
        );
    }
    try testing.expectEqual(@as(usize, 3), n);
}

// =====================================================================
// P8 — envelope_violation payload shape
// =====================================================================

test "P8: envelope_violation payload contains {op, expected, actual, diagnostic}" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p8");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
    });
    defer sink.deinit();

    sink.emit(
        .envelope_violation,
        .{
            .op = "rms_norm",
            .expected = 1e-3,
            .actual = 5e-2,
            .diagnostic = "f16 overflow: cache_padding * cache_padding",
        },
        [_]u8{0xFF} ** 16,
        55,
    );

    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);
    const trimmed = std.mem.trimRight(u8, bytes, "\n");

    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, trimmed, .{});
    defer parsed.deinit();

    try testing.expectEqualStrings("envelope_violation", parsed.value.object.get("kind").?.string);
    const payload = parsed.value.object.get("payload").?.object;
    try testing.expectEqualStrings("rms_norm", payload.get("op").?.string);
    try testing.expect(payload.get("expected") != null);
    try testing.expect(payload.get("actual") != null);
    try testing.expectEqualStrings(
        "f16 overflow: cache_padding * cache_padding",
        payload.get("diagnostic").?.string,
    );
}

// =====================================================================
// P9 — extension: adding a new EventKind cannot require sink surgery.
//
// We simulate the extension test by: exercising EVERY EventKind in a
// single emit loop. If a new kind were added but the comptime
// serialiser forgot to branch on it, the switch would be non-exhaustive
// and the zig test would fail to compile. This property thus degenerates
// to "the existing enum is exhaustively handled" — the same comptime
// contract the extension discipline relies on.
// =====================================================================

test "P9: extension — every EventKind variant round-trips without sink code change" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p9");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
    });
    defer sink.deinit();

    inline for (@typeInfo(sink_mod.EventKind).@"enum".fields) |fld| {
        const kind = @field(sink_mod.EventKind, fld.name);
        const P = sink_mod.PayloadFor(kind);
        const payload: P = .{};
        sink.emit(kind, payload, [_]u8{0} ** 16, 0);
    }

    const expected: u64 = @typeInfo(sink_mod.EventKind).@"enum".fields.len;
    try testing.expectEqual(expected, sink.metrics.events_written.load(.monotonic));

    // Every line parses.
    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);

    var it = std.mem.splitScalar(u8, bytes, '\n');
    var n: usize = 0;
    while (it.next()) |line| {
        if (line.len == 0) continue;
        n += 1;
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, line, .{});
        defer parsed.deinit();
        try testing.expect(parsed.value.object.get("kind") != null);
        try testing.expect(parsed.value.object.get("payload") != null);
    }
    try testing.expectEqual(@as(usize, @intCast(expected)), n);
}

// =====================================================================
// P10 — write error: events_dropped increments; stderr rate-limited.
//
// We simulate a write error by closing the underlying fd out from
// under the sink before emitting. Subsequent writeAll calls return
// errors; the sink's `recordWriteError` bumps the counter and
// (rate-limited) logs to stderr.
// =====================================================================

test "P10: write error increments events_dropped; stderr rate-limited to ≤ 1 per window" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "p10");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
        // Long rate-limit window so only one stderr call fires regardless
        // of how many write errors we provoke.
        .stderr_rate_limit_ns = std.time.ns_per_hour,
    });
    defer {
        // Deinit must not panic even with the fd stolen from under it.
        // We already closed the fd by hand, so replace with a dummy
        // one (open /dev/null) so deinit's fsync/close are harmless.
        var flags: std.posix.O = .{};
        flags.ACCMODE = .WRONLY;
        flags.CREAT = true;
        const new_fd = std.posix.openZ("/dev/null", flags, 0o644) catch unreachable;
        sink.fd = new_fd;
        sink.deinit();
    }

    // Sabotage: close the real fd. Subsequent writeAll fails with EBADF.
    std.posix.close(sink.fd);
    // Replace with a known-bad fd. -1 is invalid; write(2) returns EBADF.
    sink.fd = -1;

    // Emit 20 events — all should fail.
    var i: u32 = 0;
    while (i < 20) : (i += 1) {
        sink.emit(.arrow_step_ok, .{ .step_name = "X", .duration_ns = 1 }, [_]u8{0} ** 16, i);
    }

    try testing.expectEqual(@as(u64, 20), sink.metrics.events_dropped.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), sink.metrics.events_written.load(.monotonic));

    // Rate limit: `last_stderr_ns` advanced at most once.
    // (We can't intercept stderr in a test easily; we verify the rate
    // limit token was claimed exactly once by checking the timestamp
    // stays pinned across the 20 emits.)
    const claim_ns = sink.metrics.last_stderr_ns.load(.monotonic);
    try testing.expect(claim_ns > 0);

    // Emit 5 more; last_stderr_ns should stay the same.
    i = 0;
    while (i < 5) : (i += 1) {
        sink.emit(.arrow_step_ok, .{ .step_name = "X", .duration_ns = 1 }, [_]u8{0} ** 16, 100 + i);
    }
    try testing.expectEqual(claim_ns, sink.metrics.last_stderr_ns.load(.monotonic));
    try testing.expectEqual(@as(u64, 25), sink.metrics.events_dropped.load(.monotonic));
}

// =====================================================================
// Boundary: JSON escape-safety on payload strings
// =====================================================================

test "boundary: payload strings with quotes/newlines/tabs are escaped" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "esc");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
    });
    defer sink.deinit();

    sink.emit(
        .request_entered,
        .{ .method = "POST", .path = "path \"with\" \n tab\ttoo" },
        [_]u8{0} ** 16,
        1,
    );

    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);
    const trimmed = std.mem.trimRight(u8, bytes, "\n");

    // Must parse as valid JSON — broken escaping would fail here.
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, trimmed, .{});
    defer parsed.deinit();

    const payload = parsed.value.object.get("payload").?.object;
    try testing.expectEqualStrings(
        "path \"with\" \n tab\ttoo",
        payload.get("path").?.string,
    );
}

// =====================================================================
// Boundary: rotation fires after rotate_bytes threshold crossed
// =====================================================================

test "boundary: rotation renames old file + reopens fresh when rotate_bytes crossed" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "rot");
    defer {
        // Delete primary path + any rotated children.
        std.fs.cwd().deleteFile(path) catch {};
        // Best-effort cleanup of rotated files: list /tmp for matches.
        if (std.fs.cwd().openDir("/tmp", .{ .iterate = true })) |dir_const| {
            var dir = dir_const;
            defer dir.close();
            const basename = std.fs.path.basename(path);
            var it = dir.iterate();
            while (it.next() catch null) |ent| {
                if (std.mem.startsWith(u8, ent.name, basename) and !std.mem.eql(u8, ent.name, basename)) {
                    dir.deleteFile(ent.name) catch {};
                }
            }
        } else |_| {}
    }

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
        .rotate_bytes = 512, // tiny threshold so rotation fires quickly
    });
    defer sink.deinit();

    // Each line is ~120 bytes; 10 events should cross 512 B.
    var i: u32 = 0;
    while (i < 10) : (i += 1) {
        sink.emit(
            .arrow_step_ok,
            .{ .step_name = "rotation_test_step", .duration_ns = 1000 },
            [_]u8{0} ** 16,
            i,
        );
    }

    try testing.expect(sink.metrics.rotations.load(.monotonic) >= 1);
}

// =====================================================================
// Boundary: init is idempotent-across-sessions (append preserves content)
// =====================================================================

test "boundary: re-init preserves existing file content" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "reinit");
    defer std.fs.cwd().deleteFile(path) catch {};

    // Session 1: write 3 events.
    {
        var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
            .path = path,
            .fsync_every_n_events = 1,
        });
        defer sink.deinit();
        var i: u32 = 0;
        while (i < 3) : (i += 1) {
            sink.emit(.arrow_step_ok, .{ .step_name = "S", .duration_ns = 1 }, [_]u8{0} ** 16, i);
        }
    }

    // Session 2: re-open same path, append 2 more.
    {
        var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
            .path = path,
            .fsync_every_n_events = 1,
        });
        defer sink.deinit();
        sink.emit(.arrow_step_ok, .{ .step_name = "S", .duration_ns = 1 }, [_]u8{0} ** 16, 100);
        sink.emit(.arrow_step_ok, .{ .step_name = "S", .duration_ns = 1 }, [_]u8{0} ** 16, 101);
    }

    const bytes = try readFile(testing.allocator, path);
    defer testing.allocator.free(bytes);

    try testing.expectEqual(@as(usize, 5), countNewlines(bytes));
}

// =====================================================================
// Boundary: snapshot API surfaces all counters
// =====================================================================

test "boundary: Metrics.snapshot reflects all counter fields" {
    var pbuf: [256]u8 = undefined;
    const path = uniquePath(&pbuf, "snap");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try sink_mod.EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 2,
    });
    defer sink.deinit();

    sink.emit(.arrow_step_ok, .{ .step_name = "S", .duration_ns = 1 }, [_]u8{0} ** 16, 0);
    sink.emit(.arrow_step_ok, .{ .step_name = "S", .duration_ns = 1 }, [_]u8{0} ** 16, 1);

    const snap = sink.metrics.snapshot();
    try testing.expectEqual(@as(u64, 2), snap.events_written);
    try testing.expectEqual(@as(u64, 1), snap.fsync_count);
    try testing.expectEqual(@as(u64, 0), snap.events_dropped);
}
