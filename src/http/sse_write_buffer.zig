// sse_write_buffer.zig — U8 foundation primitive.
//
// See `docs/u8_sse_buffer_research_2026_04_19.md` for design rationale,
// flush semantics, and the honesty pass on claimed savings.
//
// Purpose.
//   Today the streaming decode loop issues one `std.net.Stream.write()`
//   syscall per SSE frame (serve.zig:5594 `writeSseToken` → :3797
//   `writeSseEvent` → :3801 `stream.write(event)`). For an N-token
//   response that is N syscalls on the hot path. This primitive
//   aggregates frames in a fixed-size stack buffer and flushes once
//   when the buffer fills or the caller explicitly asks.
//
//   The primary win is architectural — a single byte-aggregation
//   vocabulary with deterministic flush semantics, zero heap, and
//   testability without a socket. The syscall-savings win is real but
//   small on a Mac decode workload (<0.1% of request time at typical
//   decode rates). See research doc §2 for the honest framing.
//
// What this file is NOT.
//   Not an SSE parser. Not an HTTP-layer component. Not a multiplexer
//   for multiple streams. It is a single-threaded byte aggregator with
//   exactly one sink.
//
// Contract (summarised; full text in research doc §3-5).
//   - `SseWriteBuffer(comptime buf_size)` is a comptime-sized value
//     type. All state on the stack.
//   - `emit(bytes)` appends bytes; auto-flushes on overflow; degrades
//     to direct-sink write for oversized events (bytes.len >
//     buf_size).
//   - `flush()` drains the buffer via one sink `writeAll`; drops
//     pending bytes on sink error (§4.2).
//   - `deinit()` asserts the buffer is empty — forces callers to
//     flush explicitly at the end of a session. Debug-only; elided in
//     ReleaseFast.
//
// Axis placement (per kernel-algebra canon).
//   Axis C (arrow pipeline): below the arrow trait; used by the
//   response_emit sink implementation at integration time.
//   Axis E (effect boundary): the single write-site where accumulated
//   bytes cross into the kernel. Explicitly *the* syscall edge.
//   Axis F (trace): none. Trace events stay on the arrow layer.
//
// Integration.
//   Deferred to the next session's commit (foundation-before-
//   integration discipline). No edits to serve.zig or
//   response_emit.zig in this commit.

const std = @import("std");

// ---------------------------------------------------------------
// Sink trait.
//
// The buffer writes aggregated bytes to a Sink. In production this
// wraps `std.net.Stream.write`; in tests it wraps an `ArrayList` or
// a counting test double. We deliberately mirror the trait shape
// used by `src/http/arrows/response_emit.zig:Writer` (ctx + writeFn)
// so that at T-next's integration the two types can be adapted with
// one thin forwarder.
// ---------------------------------------------------------------

pub const WriteError = error{ClientDisconnected};

pub const Sink = struct {
    ctx: *anyopaque,
    writeFn: *const fn (ctx: *anyopaque, bytes: []const u8) WriteError!usize,

    /// Write all bytes or return ClientDisconnected. A short write
    /// with n == 0 is treated as a disconnect.
    pub fn writeAll(self: *Sink, bytes: []const u8) WriteError!void {
        var remaining = bytes;
        while (remaining.len > 0) {
            const n = try self.writeFn(self.ctx, remaining);
            if (n == 0) return error.ClientDisconnected;
            remaining = remaining[n..];
        }
    }
};

// ---------------------------------------------------------------
// Adapter: wrap a `*std.net.Stream` as a Sink.
//
// Production integration uses this adapter. Kept here so the
// primitive can be dropped into serve.zig without any extra glue.
// Note: the adapter stores the stream pointer and presents writeFn
// that calls `stream.write`. That matches serve.zig:3801's usage.
// ---------------------------------------------------------------

pub const NetStreamSink = struct {
    stream: *const std.net.Stream,

    fn writeImpl(ctx: *anyopaque, bytes: []const u8) WriteError!usize {
        const self: *NetStreamSink = @ptrCast(@alignCast(ctx));
        return self.stream.write(bytes) catch return error.ClientDisconnected;
    }

    pub fn sink(self: *NetStreamSink) Sink {
        return .{ .ctx = self, .writeFn = writeImpl };
    }
};

// ---------------------------------------------------------------
// The primitive.
//
// Generic over buf_size. 4 KiB (`SseWriteBuffer(4096)`) is the
// recommended default per research doc §1.3 — it holds ~45-80
// typical 50-90 B SSE frames before a forced flush, which is the
// 4-8x syscall-reduction target the plan states.
// ---------------------------------------------------------------

pub fn SseWriteBuffer(comptime buf_size: usize) type {
    if (buf_size == 0) @compileError("SseWriteBuffer: buf_size must be > 0");
    return struct {
        const Self = @This();

        buf: [buf_size]u8 = undefined,
        len: usize = 0,
        sink: *Sink,

        pub fn init(sink_ptr: *Sink) Self {
            return .{ .sink = sink_ptr };
        }

        /// Append `event` bytes, auto-flushing if it wouldn't fit.
        /// An oversized event (> buf_size) bypasses the buffer: we
        /// flush any pending bytes and then write the event directly
        /// via the sink. Empty events are no-ops.
        pub fn emit(self: *Self, event: []const u8) WriteError!void {
            if (event.len == 0) return;
            if (event.len > buf_size) {
                try self.flush();
                try self.sink.writeAll(event);
                return;
            }
            if (self.len + event.len > buf_size) try self.flush();
            @memcpy(self.buf[self.len .. self.len + event.len], event);
            self.len += event.len;
        }

        /// Drain the buffer via one sink writeAll. No-op if empty.
        /// Pending bytes are dropped on sink error — retaining them
        /// invites double-delivery on reconnect, and we cannot
        /// deliver to a gone peer.
        pub fn flush(self: *Self) WriteError!void {
            if (self.len == 0) return;
            const pending_bytes = self.buf[0..self.len];
            self.len = 0; // drop-on-error: clean post-state
            try self.sink.writeAll(pending_bytes);
        }

        /// Convenience: emit + flush for the final-token / [DONE]
        /// site where bytes must hit the wire immediately.
        pub fn emitAndFlush(self: *Self, event: []const u8) WriteError!void {
            try self.emit(event);
            try self.flush();
        }

        /// Debug-only: asserts the caller flushed before drop.
        /// Elided in ReleaseFast via `std.debug.assert`.
        pub fn deinit(self: *Self) void {
            std.debug.assert(self.len == 0);
        }

        /// Pending byte count — for tests and diagnostics.
        pub fn pending(self: *const Self) usize {
            return self.len;
        }
    };
}

// ---------------------------------------------------------------
// Minimal in-tree tests. The full property battery lives in
// src/test_sse_write_buffer.zig (runs under `zig build
// test-sse-write-buffer`). The tests here are the bare-minimum
// smoke that `zig test` on this file alone passes.
// ---------------------------------------------------------------

const testing = std.testing;

const RecordingSink = struct {
    buf: std.ArrayList(u8) = .{},
    alloc: std.mem.Allocator,
    write_count: u32 = 0,
    force_disconnect: bool = false,

    fn init(alloc: std.mem.Allocator) RecordingSink {
        return .{ .alloc = alloc };
    }

    fn deinit(self: *RecordingSink) void {
        self.buf.deinit(self.alloc);
    }

    fn writeImpl(ctx: *anyopaque, bytes: []const u8) WriteError!usize {
        const self: *RecordingSink = @ptrCast(@alignCast(ctx));
        if (self.force_disconnect) return error.ClientDisconnected;
        self.buf.appendSlice(self.alloc, bytes) catch return error.ClientDisconnected;
        self.write_count += 1;
        return bytes.len;
    }

    fn sink(self: *RecordingSink) Sink {
        return .{ .ctx = self, .writeFn = writeImpl };
    }
};

test "smoke: empty emit is a no-op" {
    var rs = RecordingSink.init(testing.allocator);
    defer rs.deinit();
    var s = rs.sink();
    var b = SseWriteBuffer(64).init(&s);

    try b.emit("");
    try testing.expectEqual(@as(usize, 0), b.pending());
    try testing.expectEqual(@as(u32, 0), rs.write_count);
    b.deinit();
}

test "smoke: single small emit + flush = 1 syscall" {
    var rs = RecordingSink.init(testing.allocator);
    defer rs.deinit();
    var s = rs.sink();
    var b = SseWriteBuffer(64).init(&s);

    try b.emit("hello");
    try testing.expectEqual(@as(u32, 0), rs.write_count); // not flushed yet
    try b.flush();
    try testing.expectEqualStrings("hello", rs.buf.items);
    try testing.expectEqual(@as(u32, 1), rs.write_count);
    b.deinit();
}
