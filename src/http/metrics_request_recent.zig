// metrics_request_recent.zig — JSON serialization for /metrics/request_recent.
//
// T7, 2026-04-18. See BACKLOG_MANIFESTO_INTEGRATION.md + axis F
// (docs/ARCHITECTURAL_MANIFESTO.md).
//
// Why a separate file:
//   The HTTP endpoint handler in serve.zig writes to a live std.net.Stream,
//   which is hard to unit-test. This helper takes a writer (or allocates a
//   buffer) and produces identical bytes from a slice of events, so the
//   schema can be exercised without a socket. Pure logic — no allocations
//   for stateless writers; allocator only used by `toOwnedSlice` for
//   test convenience.
//
// Wire schema (version "1.0"):
//
//   {
//     "kind": "request_recent",
//     "version": "1.0",
//     "count": <usize>,       // events actually emitted (≤ requested n)
//     "requested": <usize>,   // n parsed from query (after clamp)
//     "capacity": <usize>,    // TraceBuffer capacity
//     "wrapped": <bool>,      // has the ring overflowed since start?
//     "total": <u64>,         // monotonic event counter (total pushes)
//     "events": [
//       { "ts_ns": <i128>, "span_id": <u64>, "parent": <u64?>,
//         "kind": "<EventKind name>",
//         "data": { "tag": "<u64|i64|str|none>", "value": ... } },
//       ...
//     ]
//   }
//
// Clamp rules for `n` in ?n=N:
//   - absent       → DEFAULT_N (32)
//   - parse failure → DEFAULT_N
//   - N == 0       → 0 events, well-formed object (test case)
//   - N >  MAX_N   → clamped to MAX_N
//   - N >  buffer  → returns min(N, buffer.count())
//
// The schema deliberately encodes `data` as a tagged object so a later
// reducer can round-trip events losslessly. `EventKind` is serialised by
// its Zig enum name to keep the wire format self-describing — if we ever
// add a new kind, old clients see the string and can ignore it.

const std = @import("std");
const trace = @import("trace.zig");

pub const VERSION: []const u8 = "1.0";
pub const KIND: []const u8 = "request_recent";

/// Default value of `?n=N` when the query parameter is missing or malformed.
pub const DEFAULT_N: usize = 32;

/// Upper bound on `?n=N` to cap memory/bandwidth per request. Any value
/// above this is silently clamped down.
pub const MAX_N: usize = 256;

/// Parse `?n=N` out of a raw request line like
/// `GET /metrics/request_recent?n=16 HTTP/1.1`. Robust to:
///   - missing ?n=           → DEFAULT_N
///   - ?n= with empty value  → DEFAULT_N
///   - ?n=<non-digits>       → DEFAULT_N
///   - ?n=<very large>       → MAX_N (saturate on overflow)
///   - ?n=0                  → 0 (caller should honour; emits empty list)
///   - ?n=N for N > MAX_N    → MAX_N
///
/// Returns a usize in `[0, MAX_N]`. Never errors — worst case falls back
/// to DEFAULT_N. Keeping this infallible lets the endpoint skip a layer
/// of error-translation in the hot path.
pub fn parseN(request_line: []const u8) usize {
    // Locate the query substring after the `?`. The sentinel is `n=`
    // specifically so a future extra param like `?foo=bar&n=16` still
    // parses, but plain `?n=16` is the tested shape.
    const key = "n=";
    var p: usize = 0;
    while (p < request_line.len) {
        if (request_line[p] == '?' or request_line[p] == '&') {
            p += 1;
            if (p + key.len <= request_line.len and
                std.mem.startsWith(u8, request_line[p..], key))
            {
                p += key.len;
                // Consume digits until a terminator.
                var end = p;
                while (end < request_line.len) : (end += 1) {
                    const ch = request_line[end];
                    if (ch < '0' or ch > '9') break;
                }
                if (end == p) return DEFAULT_N; // ?n= with no digits
                const val = std.fmt.parseInt(usize, request_line[p..end], 10) catch return MAX_N;
                return @min(val, MAX_N);
            }
            continue;
        }
        p += 1;
    }
    return DEFAULT_N;
}

/// Map an `EventKind` to its Zig enum name for on-the-wire encoding.
/// Done with @tagName so adding a new kind in trace.zig is automatically
/// picked up (no switch to keep in sync).
fn kindName(k: trace.EventKind) []const u8 {
    return @tagName(k);
}

/// Emit one event as a JSON object. Internal helper.
fn writeEvent(writer: anytype, e: trace.Event) !void {
    try writer.writeAll("{\"ts_ns\":");
    try std.fmt.format(writer, "{d}", .{e.ts_ns});
    try writer.writeAll(",\"span_id\":");
    try std.fmt.format(writer, "{d}", .{e.span_id});
    try writer.writeAll(",\"parent\":");
    if (e.parent) |p| {
        try std.fmt.format(writer, "{d}", .{p});
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"kind\":\"");
    try writer.writeAll(kindName(e.kind));
    try writer.writeAll("\",\"data\":");
    switch (e.data) {
        .none => try writer.writeAll("{\"tag\":\"none\"}"),
        .u64 => |v| {
            try writer.writeAll("{\"tag\":\"u64\",\"value\":");
            try std.fmt.format(writer, "{d}", .{v});
            try writer.writeAll("}");
        },
        .i64 => |v| {
            try writer.writeAll("{\"tag\":\"i64\",\"value\":");
            try std.fmt.format(writer, "{d}", .{v});
            try writer.writeAll("}");
        },
        .str => |s| {
            try writer.writeAll("{\"tag\":\"str\",\"value\":\"");
            try writeJsonEscaped(writer, s);
            try writer.writeAll("\"}");
        },
    }
    try writer.writeAll("}");
}

/// Minimal JSON string escaper: handles `"`, `\`, and control chars.
/// Enough for our event payloads — we deliberately avoid adding Unicode
/// escape logic here, since event `.str` values are authored inside the
/// server (no untrusted input crosses this boundary).
fn writeJsonEscaped(writer: anytype, s: []const u8) !void {
    for (s) |ch| switch (ch) {
        '"' => try writer.writeAll("\\\""),
        '\\' => try writer.writeAll("\\\\"),
        '\n' => try writer.writeAll("\\n"),
        '\r' => try writer.writeAll("\\r"),
        '\t' => try writer.writeAll("\\t"),
        0x00...0x07, 0x0b, 0x0c, 0x0e...0x1f => {
            try std.fmt.format(writer, "\\u{x:0>4}", .{ch});
        },
        else => try writer.writeAll(&[_]u8{ch}),
    };
}

/// Render the full response body into `writer`. Caller is responsible
/// for HTTP framing (status line + Content-Length). Uses buf.recent()
/// to extract the last `requested` events (already bounded to buffer
/// capacity). `requested` should be the post-clamp value from `parseN`.
pub fn writeBody(
    writer: anytype,
    buf: trace.TraceBuffer,
    requested: usize,
    tmp_slice: []trace.Event,
) !void {
    // Copy up to min(requested, tmp_slice.len) events out of the ring.
    // `tmp_slice` must have length ≥ min(requested, buf.capacity) so
    // wraparound math has somewhere to write. Endpoint stack-allocates
    // MAX_N so this never trips at runtime.
    const want = @min(requested, tmp_slice.len);
    const out = tmp_slice[0..want];
    const n = if (want == 0) 0 else buf.recent(out);

    try writer.writeAll("{\"kind\":\"");
    try writer.writeAll(KIND);
    try writer.writeAll("\",\"version\":\"");
    try writer.writeAll(VERSION);
    try writer.writeAll("\",\"count\":");
    try std.fmt.format(writer, "{d}", .{n});
    try writer.writeAll(",\"requested\":");
    try std.fmt.format(writer, "{d}", .{requested});
    try writer.writeAll(",\"capacity\":");
    try std.fmt.format(writer, "{d}", .{buf.events.len});
    try writer.writeAll(",\"wrapped\":");
    try writer.writeAll(if (buf.hasWrapped()) "true" else "false");
    try writer.writeAll(",\"total\":");
    try std.fmt.format(writer, "{d}", .{buf.total});
    try writer.writeAll(",\"events\":[");
    var i: usize = 0;
    while (i < n) : (i += 1) {
        if (i > 0) try writer.writeAll(",");
        try writeEvent(writer, out[i]);
    }
    try writer.writeAll("]}");
}

// ---------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------

const testing = std.testing;

fn renderToOwned(alloc: std.mem.Allocator, buf: trace.TraceBuffer, requested: usize) ![]u8 {
    var list = std.ArrayList(u8){};
    defer list.deinit(alloc);
    var tmp: [MAX_N]trace.Event = undefined;
    try writeBody(list.writer(alloc), buf, requested, tmp[0..]);
    return list.toOwnedSlice(alloc);
}

test "parseN: missing param → DEFAULT_N" {
    try testing.expectEqual(DEFAULT_N, parseN("GET /metrics/request_recent HTTP/1.1"));
    try testing.expectEqual(DEFAULT_N, parseN("GET /metrics/request_recent?foo=bar HTTP/1.1"));
}

test "parseN: happy path" {
    try testing.expectEqual(@as(usize, 16), parseN("GET /metrics/request_recent?n=16 HTTP/1.1"));
    try testing.expectEqual(@as(usize, 1), parseN("GET /metrics/request_recent?n=1 HTTP/1.1"));
    try testing.expectEqual(@as(usize, 0), parseN("GET /metrics/request_recent?n=0 HTTP/1.1"));
}

test "parseN: clamped to MAX_N" {
    try testing.expectEqual(MAX_N, parseN("GET /metrics/request_recent?n=9999 HTTP/1.1"));
    try testing.expectEqual(MAX_N, parseN("GET /metrics/request_recent?n=257 HTTP/1.1"));
    try testing.expectEqual(MAX_N, parseN("GET /metrics/request_recent?n=256 HTTP/1.1"));
}

test "parseN: malformed values fall back safely" {
    // Empty value → DEFAULT_N.
    try testing.expectEqual(DEFAULT_N, parseN("GET /metrics/request_recent?n= HTTP/1.1"));
    // Non-numeric → DEFAULT_N (no digits consumed).
    try testing.expectEqual(DEFAULT_N, parseN("GET /metrics/request_recent?n=abc HTTP/1.1"));
    // Integer overflow → MAX_N (saturating).
    try testing.expectEqual(MAX_N, parseN("GET /metrics/request_recent?n=999999999999999999999 HTTP/1.1"));
}

test "parseN: picks up n=N after another param" {
    try testing.expectEqual(@as(usize, 8), parseN("GET /metrics/request_recent?foo=bar&n=8 HTTP/1.1"));
}

test "writeBody: empty buffer emits wellformed shell" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 4);
    defer buf.deinit(testing.allocator);

    const json = try renderToOwned(testing.allocator, buf, DEFAULT_N);
    defer testing.allocator.free(json);

    // Spot-check required keys + events:[] empty.
    try testing.expect(std.mem.indexOf(u8, json, "\"kind\":\"request_recent\"") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"version\":\"1.0\"") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"count\":0") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"capacity\":4") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"wrapped\":false") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"total\":0") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"events\":[]") != null);

    // And the thing parses as valid JSON.
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    try testing.expect(parsed.value == .object);
}

test "writeBody: n=0 returns zero events but valid structure" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 4);
    defer buf.deinit(testing.allocator);
    buf.push(.{ .ts_ns = 1, .span_id = 1, .parent = null, .kind = .span_start, .data = .{ .none = {} } });
    buf.push(.{ .ts_ns = 2, .span_id = 1, .parent = null, .kind = .span_end, .data = .{ .none = {} } });

    const json = try renderToOwned(testing.allocator, buf, 0);
    defer testing.allocator.free(json);
    try testing.expect(std.mem.indexOf(u8, json, "\"count\":0") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"requested\":0") != null);
    try testing.expect(std.mem.indexOf(u8, json, "\"events\":[]") != null);
    // total stays monotonic regardless of read n.
    try testing.expect(std.mem.indexOf(u8, json, "\"total\":2") != null);
}

test "writeBody: round-trips events in chronological order" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 8);
    defer buf.deinit(testing.allocator);
    buf.push(.{ .ts_ns = 100, .span_id = 7, .parent = null, .kind = .admission_accept, .data = .{ .u64 = 42 } });
    buf.push(.{ .ts_ns = 200, .span_id = 7, .parent = 7, .kind = .decode_step, .data = .{ .i64 = -5 } });
    buf.push(.{ .ts_ns = 300, .span_id = 7, .parent = 7, .kind = .response_chunk, .data = .{ .str = "hi\"\n" } });

    const json = try renderToOwned(testing.allocator, buf, DEFAULT_N);
    defer testing.allocator.free(json);

    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    try testing.expectEqual(@as(i64, 3), obj.get("count").?.integer);
    const events = obj.get("events").?.array.items;
    try testing.expectEqual(@as(usize, 3), events.len);

    try testing.expectEqual(@as(i64, 100), events[0].object.get("ts_ns").?.integer);
    try testing.expectEqualStrings("admission_accept", events[0].object.get("kind").?.string);
    try testing.expectEqualStrings("u64", events[0].object.get("data").?.object.get("tag").?.string);

    try testing.expectEqual(@as(i64, 200), events[1].object.get("ts_ns").?.integer);
    try testing.expectEqualStrings("decode_step", events[1].object.get("kind").?.string);
    try testing.expectEqualStrings("i64", events[1].object.get("data").?.object.get("tag").?.string);
    try testing.expectEqual(@as(i64, -5), events[1].object.get("data").?.object.get("value").?.integer);

    try testing.expectEqual(@as(i64, 300), events[2].object.get("ts_ns").?.integer);
    try testing.expectEqualStrings("response_chunk", events[2].object.get("kind").?.string);
    try testing.expectEqualStrings("str", events[2].object.get("data").?.object.get("tag").?.string);
    // JSON escaping survives the roundtrip: `"` and `\n` come back intact.
    try testing.expectEqualStrings("hi\"\n", events[2].object.get("data").?.object.get("value").?.string);
}

test "writeBody: capacity-bound — wrapped ring returns only last N" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 3);
    defer buf.deinit(testing.allocator);
    var i: i128 = 1;
    while (i <= 7) : (i += 1) {
        buf.push(.{ .ts_ns = i, .span_id = 1, .parent = null, .kind = .decode_step, .data = .{ .none = {} } });
    }

    const json = try renderToOwned(testing.allocator, buf, DEFAULT_N);
    defer testing.allocator.free(json);

    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    // Ring capacity 3, 7 pushes → only last 3 retained (5, 6, 7).
    try testing.expectEqual(@as(i64, 3), obj.get("count").?.integer);
    try testing.expectEqual(@as(i64, 3), obj.get("capacity").?.integer);
    try testing.expectEqual(@as(i64, 7), obj.get("total").?.integer);
    try testing.expect(obj.get("wrapped").?.bool);

    const events = obj.get("events").?.array.items;
    try testing.expectEqual(@as(usize, 3), events.len);
    try testing.expectEqual(@as(i64, 5), events[0].object.get("ts_ns").?.integer);
    try testing.expectEqual(@as(i64, 6), events[1].object.get("ts_ns").?.integer);
    try testing.expectEqual(@as(i64, 7), events[2].object.get("ts_ns").?.integer);
}

test "writeBody: n larger than stored returns just what's available" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 64);
    defer buf.deinit(testing.allocator);
    buf.push(.{ .ts_ns = 1, .span_id = 1, .parent = null, .kind = .span_start, .data = .{ .none = {} } });
    buf.push(.{ .ts_ns = 2, .span_id = 1, .parent = null, .kind = .span_end, .data = .{ .none = {} } });

    const json = try renderToOwned(testing.allocator, buf, MAX_N);
    defer testing.allocator.free(json);

    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try testing.expectEqual(@as(i64, 2), obj.get("count").?.integer);
    try testing.expectEqual(@as(i64, @intCast(MAX_N)), obj.get("requested").?.integer);
}

test "writeBody: all EventKind values serialize (no switch drift)" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 32);
    defer buf.deinit(testing.allocator);
    // Push one event of every kind. If a new kind is added to trace.zig,
    // @typeInfo below picks it up automatically; the assert ensures it
    // shows up in the rendered JSON.
    const fields = @typeInfo(trace.EventKind).@"enum".fields;
    inline for (fields, 0..) |f, idx| {
        const k: trace.EventKind = @enumFromInt(f.value);
        buf.push(.{
            .ts_ns = @intCast(idx + 1),
            .span_id = 1,
            .parent = null,
            .kind = k,
            .data = .{ .none = {} },
        });
    }

    const json = try renderToOwned(testing.allocator, buf, MAX_N);
    defer testing.allocator.free(json);

    inline for (fields) |f| {
        // Every @tagName must appear somewhere in the output.
        const needle_buf = "\"kind\":\"" ++ f.name ++ "\"";
        try testing.expect(std.mem.indexOf(u8, json, needle_buf) != null);
    }
}
