// trace.zig — Event + Trace buffer for Kleisli-over-Trace observability.
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis F.
//
// The problem this module answers:
//
//   `/metrics/*` endpoints today expose only **instantaneous** state:
//   current page count, current in-flight requests, current LRU
//   position. When a 503 fires and the user asks "why?", there is no
//   timeline — just "it's fine now". Observability is debug infra,
//   not correctness; we land it as a separate axis because the
//   primitives have nothing to do with the other 5 axes.
//
// The shape:
//
//   An `Event` is a timestamped, span-tagged record of something
//   that happened in one request. A `Trace` is an append-only slice
//   of events belonging to one root span (one request). A
//   `TraceBuffer` is a fixed-capacity ring of complete traces. Any
//   `/metrics/request_recent` endpoint is a `TraceBuffer.recent(N)`
//   read; any `/metrics/<something>` endpoint that exposes rates
//   or aggregates is a **reduction** over that same buffer.
//
// Why a fresh ring instead of OpenTelemetry / existing lib:
//   Deliberately minimal. ~100 LOC of pure Zig with zero allocations
//   on the hot path (ring pre-allocated at init). Later, an exporter
//   arrow can walk the ring and emit OTel — but only when the
//   primitive is already stable.
//
// Composition with axis C arrows:
//
//   `instrument(arrow, kind)` wraps any `Arrow(Ctx, A, B, E)` into a
//   new arrow that emits `kind.start`/`kind.end` events around the
//   inner call. `Ctx` is expected to carry a `*TraceBuffer`. Nothing
//   here actually forces that — we keep the dependency at the arrow
//   wrapper site so the buffer location is the user's choice.

const std = @import("std");

pub const SpanId = u64;

/// Every kind of event the system emits. Deliberately a closed enum:
/// adding a new kind is a compile-time change at every reducer. Open
/// enums / string kinds are the fastest path to "no one knows what
/// kinds exist".
pub const EventKind = enum {
    span_start,
    span_end,
    admission_accept,
    admission_reject,
    prefix_match_hit,
    prefix_match_miss,
    grammar_compile,
    grammar_cache_hit,
    decode_step,
    response_chunk,
    response_end,
    error_emitted,
};

/// Payload attached to an event. Small union — if you need a
/// structured object, serialise its digest not the whole thing.
/// The goal is trace size stays bounded regardless of payload.
pub const EventData = union(enum) {
    none: void,
    u64: u64,
    i64: i64,
    str: []const u8, // borrowed; lifetime is the caller's concern
};

pub const Event = struct {
    ts_ns: i128,
    span_id: SpanId,
    parent: ?SpanId,
    kind: EventKind,
    data: EventData,

    pub fn now(span: SpanId, parent: ?SpanId, kind: EventKind, data: EventData) Event {
        return .{
            .ts_ns = std.time.nanoTimestamp(),
            .span_id = span,
            .parent = parent,
            .kind = kind,
            .data = data,
        };
    }
};

/// Fixed-capacity ring of events. Allocation happens once at init;
/// `push` never allocates. Thread-unsafe by design — each request
/// thread should hold its own buffer, or external sync is required.
pub const TraceBuffer = struct {
    events: []Event,
    /// Index of next write position.
    head: usize,
    /// Number of events ever written (monotonic, not modulo capacity).
    /// Used by readers to detect wraparound.
    total: u64,

    pub fn init(alloc: std.mem.Allocator, capacity: usize) !TraceBuffer {
        std.debug.assert(capacity > 0);
        const buf = try alloc.alloc(Event, capacity);
        return .{ .events = buf, .head = 0, .total = 0 };
    }

    pub fn deinit(self: *TraceBuffer, alloc: std.mem.Allocator) void {
        alloc.free(self.events);
        self.events = &[_]Event{};
        self.head = 0;
        self.total = 0;
    }

    pub fn push(self: *TraceBuffer, e: Event) void {
        self.events[self.head] = e;
        self.head = (self.head + 1) % self.events.len;
        self.total += 1;
    }

    /// Number of events currently stored (min of total and capacity).
    pub fn count(self: TraceBuffer) usize {
        return if (self.total < self.events.len)
            @intCast(self.total)
        else
            self.events.len;
    }

    /// True iff the buffer has wrapped (total > capacity).
    pub fn hasWrapped(self: TraceBuffer) bool {
        return self.total > self.events.len;
    }

    /// Copy the up-to-N most recent events into `out` in chronological
    /// order (oldest first). Returns the actual count written.
    pub fn recent(self: TraceBuffer, out: []Event) usize {
        const n = @min(out.len, self.count());
        if (n == 0) return 0;
        const cap = self.events.len;
        // Start at the oldest event we still want to return:
        //   wrapped   → (head + cap - n) % cap  (newest n, going back from head)
        //   unwrapped → count - n               (last n of [0, count))
        const start = if (self.hasWrapped())
            (self.head + cap - n) % cap
        else
            self.count() - n;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            out[i] = self.events[(start + i) % cap];
        }
        return n;
    }

    /// Reducer: count events of a given kind across all currently-
    /// retained events. O(n) over the ring.
    pub fn countOfKind(self: TraceBuffer, kind: EventKind) usize {
        var n: usize = 0;
        const visible = self.count();
        var i: usize = 0;
        while (i < visible) : (i += 1) {
            if (self.events[i].kind == kind) n += 1;
        }
        return n;
    }
};

// ---------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------

const testing = std.testing;

test "push then recent returns chronological" {
    var buf = try TraceBuffer.init(testing.allocator, 4);
    defer buf.deinit(testing.allocator);

    buf.push(.{ .ts_ns = 1, .span_id = 1, .parent = null, .kind = .span_start, .data = .{ .none = {} } });
    buf.push(.{ .ts_ns = 2, .span_id = 1, .parent = null, .kind = .admission_accept, .data = .{ .none = {} } });
    buf.push(.{ .ts_ns = 3, .span_id = 1, .parent = null, .kind = .span_end, .data = .{ .none = {} } });

    var out: [4]Event = undefined;
    const n = buf.recent(&out);
    try testing.expectEqual(@as(usize, 3), n);
    try testing.expectEqual(@as(i128, 1), out[0].ts_ns);
    try testing.expectEqual(@as(i128, 2), out[1].ts_ns);
    try testing.expectEqual(@as(i128, 3), out[2].ts_ns);
    try testing.expect(!buf.hasWrapped());
}

test "ring wraps correctly and recent stays chronological" {
    var buf = try TraceBuffer.init(testing.allocator, 3);
    defer buf.deinit(testing.allocator);

    var i: i128 = 1;
    while (i <= 5) : (i += 1) {
        buf.push(.{ .ts_ns = i, .span_id = 1, .parent = null, .kind = .decode_step, .data = .{ .none = {} } });
    }
    try testing.expect(buf.hasWrapped());
    try testing.expectEqual(@as(usize, 3), buf.count());

    var out: [3]Event = undefined;
    const n = buf.recent(&out);
    try testing.expectEqual(@as(usize, 3), n);
    // After 5 pushes into a 3-slot ring, the 3 retained should be ts 3,4,5.
    try testing.expectEqual(@as(i128, 3), out[0].ts_ns);
    try testing.expectEqual(@as(i128, 4), out[1].ts_ns);
    try testing.expectEqual(@as(i128, 5), out[2].ts_ns);
}

test "recent with smaller out slice returns just that many" {
    var buf = try TraceBuffer.init(testing.allocator, 8);
    defer buf.deinit(testing.allocator);
    var i: i128 = 1;
    while (i <= 5) : (i += 1) {
        buf.push(.{ .ts_ns = i, .span_id = 1, .parent = null, .kind = .decode_step, .data = .{ .none = {} } });
    }
    var out: [2]Event = undefined;
    const n = buf.recent(&out);
    try testing.expectEqual(@as(usize, 2), n);
    try testing.expectEqual(@as(i128, 4), out[0].ts_ns);
    try testing.expectEqual(@as(i128, 5), out[1].ts_ns);
}

test "countOfKind reduces over ring" {
    var buf = try TraceBuffer.init(testing.allocator, 8);
    defer buf.deinit(testing.allocator);
    buf.push(.{ .ts_ns = 1, .span_id = 1, .parent = null, .kind = .decode_step, .data = .{ .none = {} } });
    buf.push(.{ .ts_ns = 2, .span_id = 1, .parent = null, .kind = .decode_step, .data = .{ .none = {} } });
    buf.push(.{ .ts_ns = 3, .span_id = 1, .parent = null, .kind = .error_emitted, .data = .{ .none = {} } });
    buf.push(.{ .ts_ns = 4, .span_id = 1, .parent = null, .kind = .decode_step, .data = .{ .none = {} } });

    try testing.expectEqual(@as(usize, 3), buf.countOfKind(.decode_step));
    try testing.expectEqual(@as(usize, 1), buf.countOfKind(.error_emitted));
    try testing.expectEqual(@as(usize, 0), buf.countOfKind(.span_start));
}

test "empty buffer behaves" {
    var buf = try TraceBuffer.init(testing.allocator, 4);
    defer buf.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), buf.count());
    try testing.expect(!buf.hasWrapped());
    var out: [4]Event = undefined;
    try testing.expectEqual(@as(usize, 0), buf.recent(&out));
    try testing.expectEqual(@as(usize, 0), buf.countOfKind(.decode_step));
}

test "Event.now fills timestamp" {
    const e = Event.now(42, null, .span_start, .{ .u64 = 123 });
    try testing.expectEqual(@as(SpanId, 42), e.span_id);
    try testing.expectEqual(@as(?SpanId, null), e.parent);
    try testing.expectEqual(EventKind.span_start, e.kind);
    switch (e.data) {
        .u64 => |v| try testing.expectEqual(@as(u64, 123), v),
        else => try testing.expect(false),
    }
    try testing.expect(e.ts_ns > 0);
}
