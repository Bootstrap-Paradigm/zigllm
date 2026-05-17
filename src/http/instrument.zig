// instrument.zig — bridge between arrow.zig (axis C) and trace.zig (axis F).
//
// See docs/ARCHITECTURAL_MANIFESTO.md axes C and F.
//
// This is the first composition of two manifesto axes. It's the
// smallest test that the foundations are actually **orthogonal** —
// i.e., that neither primitive is secretly coupled to the other, and
// that combining them produces a useful third thing.
//
// What it does:
//   Given an existing `Arrow(Ctx, A, B, E)` and two event kinds
//   `kind_ok` / `kind_err`, `instrument` returns a new arrow that
//   runs the inner arrow and emits exactly one trace event on
//   completion — kind_ok on success, kind_err on failure. The
//   timestamp is captured at event-push time (end of the inner
//   call) so a downstream reducer can derive per-step durations by
//   pairing consecutive events.
//
// Structural constraint on Ctx:
//   The Ctx type must expose `.trace: *trace.TraceBuffer` and
//   `.span_id: trace.SpanId`. Enforced at comptime by field access;
//   a Ctx missing either field fails to compile with a clear error.
//   Deliberately no interface/vtable — this is structural typing
//   via duck-shape, matching Zig's comptime generics style.
//
// Why this isn't wired into serve.zig yet:
//   Integration into setupConnection is the manifesto's week-level
//   work per axis C's landing cadence. This file is the glue that
//   proves the foundations compose; integration is separate.

const std = @import("std");
const arrow = @import("arrow.zig");
const trace = @import("trace.zig");

/// Wrap `inner` so that every call emits one trace event:
///   - `kind_ok`  if the inner arrow returns `.ok`
///   - `kind_err` if the inner arrow returns `.err`
///
/// The wrapped arrow is semantically identical to the inner one
/// (same input/output types, same error short-circuit behavior under
/// `andThen`). Only observability changes.
pub fn instrument(
    comptime Ctx: type,
    comptime A: type,
    comptime B: type,
    comptime E: type,
    comptime kind_ok: trace.EventKind,
    comptime kind_err: trace.EventKind,
    comptime inner: arrow.Arrow(Ctx, A, B, E),
) arrow.Arrow(Ctx, A, B, E) {
    // Structural shape check — fails with a readable error if Ctx
    // doesn't have the expected fields. The assertion runs at
    // comptime; no runtime cost.
    comptime {
        if (!@hasField(Ctx, "trace") or !@hasField(Ctx, "span_id")) {
            @compileError("instrument: Ctx must have fields `trace: *trace.TraceBuffer` and `span_id: trace.SpanId`");
        }
    }
    return struct {
        fn wrapped(ctx: *Ctx, a: A) arrow.Result(B, E) {
            const r = inner(ctx, a);
            const kind = switch (r) {
                .ok => kind_ok,
                .err => kind_err,
            };
            ctx.trace.push(trace.Event.now(ctx.span_id, null, kind, .{ .none = {} }));
            return r;
        }
    }.wrapped;
}

// ---------------------------------------------------------------
// Tests — prove the two axes compose cleanly.
// ---------------------------------------------------------------

const testing = std.testing;

const ICtx = struct {
    trace: *trace.TraceBuffer,
    span_id: trace.SpanId,
};

const IErr = enum { boom };

fn iPass(ctx: *ICtx, a: u32) arrow.Result(u32, IErr) {
    _ = ctx;
    return .{ .ok = a + 100 };
}

fn iFail(ctx: *ICtx, a: u32) arrow.Result(u32, IErr) {
    _ = ctx;
    _ = a;
    return .{ .err = .boom };
}

test "instrument emits kind_ok on success" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 4);
    defer buf.deinit(testing.allocator);
    var ctx = ICtx{ .trace = &buf, .span_id = 1 };

    const wrapped = comptime instrument(ICtx, u32, u32, IErr, .admission_accept, .admission_reject, iPass);
    const r = wrapped(&ctx, 5);

    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 105), r.unwrap());
    try testing.expectEqual(@as(usize, 1), buf.count());
    try testing.expectEqual(@as(usize, 1), buf.countOfKind(.admission_accept));
    try testing.expectEqual(@as(usize, 0), buf.countOfKind(.admission_reject));
}

test "instrument emits kind_err on failure" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 4);
    defer buf.deinit(testing.allocator);
    var ctx = ICtx{ .trace = &buf, .span_id = 2 };

    const wrapped = comptime instrument(ICtx, u32, u32, IErr, .admission_accept, .admission_reject, iFail);
    const r = wrapped(&ctx, 5);

    try testing.expect(!r.isOk());
    try testing.expectEqual(@as(usize, 1), buf.count());
    try testing.expectEqual(@as(usize, 0), buf.countOfKind(.admission_accept));
    try testing.expectEqual(@as(usize, 1), buf.countOfKind(.admission_reject));
}

test "instrumented arrows compose under andThen" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 8);
    defer buf.deinit(testing.allocator);
    var ctx = ICtx{ .trace = &buf, .span_id = 7 };

    const a1 = comptime instrument(ICtx, u32, u32, IErr, .admission_accept, .admission_reject, iPass);
    const a2 = comptime instrument(ICtx, u32, u32, IErr, .prefix_match_hit, .prefix_match_miss, iPass);
    const pipe = comptime arrow.andThen(ICtx, u32, u32, u32, IErr, a1, a2);

    const r = pipe(&ctx, 1);
    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 1 + 100 + 100), r.unwrap());

    // Two events, one per arrow, both ok-flavored.
    try testing.expectEqual(@as(usize, 2), buf.count());
    try testing.expectEqual(@as(usize, 1), buf.countOfKind(.admission_accept));
    try testing.expectEqual(@as(usize, 1), buf.countOfKind(.prefix_match_hit));

    // Chronological order: admission_accept came first, prefix_match_hit second.
    var events: [2]trace.Event = undefined;
    const n = buf.recent(&events);
    try testing.expectEqual(@as(usize, 2), n);
    try testing.expectEqual(trace.EventKind.admission_accept, events[0].kind);
    try testing.expectEqual(trace.EventKind.prefix_match_hit, events[1].kind);
    try testing.expect(events[0].ts_ns <= events[1].ts_ns);
}

test "err short-circuit: second instrumented arrow never runs" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 8);
    defer buf.deinit(testing.allocator);
    var ctx = ICtx{ .trace = &buf, .span_id = 9 };

    const a1 = comptime instrument(ICtx, u32, u32, IErr, .admission_accept, .admission_reject, iFail);
    const a2 = comptime instrument(ICtx, u32, u32, IErr, .prefix_match_hit, .prefix_match_miss, iPass);
    const pipe = comptime arrow.andThen(ICtx, u32, u32, u32, IErr, a1, a2);

    const r = pipe(&ctx, 1);
    try testing.expect(!r.isOk());

    // Only a1 ran → one event, admission_reject.
    try testing.expectEqual(@as(usize, 1), buf.count());
    try testing.expectEqual(@as(usize, 1), buf.countOfKind(.admission_reject));
    try testing.expectEqual(@as(usize, 0), buf.countOfKind(.prefix_match_hit));
    try testing.expectEqual(@as(usize, 0), buf.countOfKind(.prefix_match_miss));
}

test "span_id from Ctx is recorded in event" {
    var buf = try trace.TraceBuffer.init(testing.allocator, 4);
    defer buf.deinit(testing.allocator);
    var ctx = ICtx{ .trace = &buf, .span_id = 0xdeadbeef };

    const wrapped = comptime instrument(ICtx, u32, u32, IErr, .admission_accept, .admission_reject, iPass);
    _ = wrapped(&ctx, 1);

    var events: [1]trace.Event = undefined;
    _ = buf.recent(&events);
    try testing.expectEqual(@as(trace.SpanId, 0xdeadbeef), events[0].span_id);
}
