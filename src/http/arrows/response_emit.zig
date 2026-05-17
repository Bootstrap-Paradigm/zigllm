// response_emit.zig — the SSE token-stream arrow (axis C × F, T6 of the
// BACKLOG_MANIFESTO_INTEGRATION plan).
//
// See docs/ARCHITECTURAL_MANIFESTO.md axes C (arrow pipeline) and F
// (trace) and experiments/zigllm/BACKLOG_MANIFESTO_INTEGRATION.md row T6.
//
// This is the biggest arrow in the 6-step HTTP pipeline. Where the
// other arrows (request_parse, admission, chat_template, prefix_match,
// grammar) are straight `A → Result(B, E)` transformers, Response-Emit
// is the terminal side-effect: it consumes the upstream `(SessionHandle,
// ?Sampler)` and drives the scheduler decode loop, writing SSE frames
// to the wire token-by-token until EOS / max-tokens / client-disconnect.
//
// Arrow signature (axis C conformant):
//
//     Arrow(StreamCtx, EmitInput, EmitResult, EmitErr)
//
//   - `EmitInput`  carries the upstream result: `{ handle, sampler }`.
//   - `EmitResult` is the post-stream summary: `{ tokens_emitted,
//                  done_reason }`. Mostly used by the metric reducer.
//   - `EmitErr`    is a closed coproduct of termination modes that are
//                  *failures* (distinct from graceful EOS / max-tokens).
//
// Cross-axis composition with trace.zig (axis F):
//
//   The wrapping `instrument(response_emit, .response_end,
//   .error_emitted)` fires one end-of-span event per request. In
//   addition, the inner decode loop pushes a `.decode_step` event
//   **per token** directly via `ctx.trace.push(...)`. This is a
//   deliberate departure from the single-event-per-arrow pattern:
//   streaming arrows fan out a Kleisli-trace of sub-events. The test
//   `decode_step events fire per token emitted` proves this.
//
// Why the scheduler is an *interface* (trait), not a concrete import:
//
//   `zig build test-properties` must stay dep-free (no llama.cpp
//   linkage). We therefore abstract the decode driver behind a tiny
//   vtable-like struct `DecodeDriver` with a single `step()` method.
//   Production code fills it with a closure over the real scheduler;
//   tests fill it with a scripted `FakeDriver` that replays a fixed
//   sequence of tokens. This mirrors how `session_handle.zig`
//   parameterises `Handle(Scheduler)` to avoid circular imports.
//
// Why we do NOT edit serve.zig in this commit:
//
//   Integration into `setupConnection` is the T8 row of the backlog;
//   landing it here would couple two unrelated changes. Per
//   `feedback_abstraction_discipline_hard_lessons.md`, the arrow's
//   contract is the commit boundary — wiring is its own commit.
//
// ---------------------------------------------------------------
// Ctx requirements (enforced by `instrument` at comptime):
//
//   StreamCtx {
//       writer: *Writer,             // SSE bytes sink
//       driver: *DecodeDriver,       // scheduler abstraction
//       trace: *trace.TraceBuffer,   // axis F
//       span_id: trace.SpanId,       // axis F
//       max_tokens: u32,             // termination bound
//       vocab: *const anyopaque = stub,  // passed through to driver
//   }

const std = @import("std");
const arrow = @import("arrow");
const trace = @import("trace");
const session_handle = @import("session_handle");

// ---------------------------------------------------------------
// Public types.
// ---------------------------------------------------------------

/// Minimal writer interface. `writeFn` returns bytes written on success
/// or `error.ClientDisconnected` on broken pipe. Keeping the interface
/// tiny means the arrow can drive `std.net.Stream`, an in-memory
/// `std.ArrayList(u8)` for tests, or any other byte sink without
/// pulling in `std.Io.Writer`'s generic machinery.
pub const Writer = struct {
    ctx: *anyopaque,
    writeFn: *const fn (ctx: *anyopaque, bytes: []const u8) WriteError!usize,

    pub const WriteError = error{ClientDisconnected};

    pub fn write(self: *Writer, bytes: []const u8) WriteError!usize {
        return self.writeFn(self.ctx, bytes);
    }

    /// Write all bytes or return ClientDisconnected. Convenience.
    pub fn writeAll(self: *Writer, bytes: []const u8) WriteError!void {
        var remaining = bytes;
        while (remaining.len > 0) {
            const n = try self.write(remaining);
            if (n == 0) return error.ClientDisconnected;
            remaining = remaining[n..];
        }
    }
};

/// One decoded-then-sampled step from the scheduler. Mirrors the shape
/// of serve.zig's per-iteration state inside the decode loop (sampled
/// next token + rendered text of the *current* pending token).
pub const DecodeStep = struct {
    /// Rendered UTF-8 piece for the token we're about to emit. Borrowed
    /// from a scratch buffer the driver owns; must be copied / written
    /// before the next `step()` call.
    piece: []const u8,
    /// True when this piece is the last one (EOS token, or the driver
    /// otherwise signals no more steps will follow).
    is_eos: bool,
};

/// Tagged coproduct over what a step may return. Mirrors serve.zig's
/// informal distinction between "normal token", "EOS", and "decode
/// error". Elevated to a sum type so the arrow body pattern-matches
/// it rather than relying on sentinel values.
pub const StepOutcome = union(enum) {
    step: DecodeStep,
    decode_error: void,
};

/// Abstraction over scheduler.decodeReadySessions + llama_sampler_sample.
/// Passing an interface keeps test-properties free of llama.cpp.
pub const DecodeDriver = struct {
    ctx: *anyopaque,
    stepFn: *const fn (ctx: *anyopaque, session_id: session_handle.SessionId, sampler: ?*anyopaque) StepOutcome,

    pub fn step(
        self: *DecodeDriver,
        session_id: session_handle.SessionId,
        sampler: ?*anyopaque,
    ) StepOutcome {
        return self.stepFn(self.ctx, session_id, sampler);
    }
};

/// Why a stream terminated. Terminal successes are distinct from errors;
/// `EmitErr` below carries the failure cases. This split mirrors axis
/// B's SetupOutcome coproduct: success modes are values, failures are
/// errors.
pub const DoneReason = enum {
    eos,
    max_tokens,
};

/// Upstream payload: what the previous arrow passed in. `SessionHandle`
/// is the axis-D linear handle; `sampler` is `?*anyopaque` to avoid a
/// hard dep on llama.cpp types in the test build.
pub fn EmitInput(comptime Scheduler: type) type {
    return struct {
        handle: session_handle.Handle(Scheduler),
        sampler: ?*anyopaque,
    };
}

/// Post-stream summary. `tokens_emitted` is the count of pieces actually
/// written to the wire (after tool-call / empty-piece filtering — which
/// this arrow doesn't do yet; 1:1 in v1). `done_reason` is the terminal
/// success mode.
pub const EmitResult = struct {
    tokens_emitted: u32,
    done_reason: DoneReason,
};

/// Closed coproduct of failure modes. `client_disconnected` fires when
/// the writer returns a broken pipe; `decode_failed` fires on a
/// scheduler decode error; `sampler_null` is the invariant violation
/// where upstream handed us a null sampler but we had no grammar
/// fallback (the chat/completions path requires a sampler).
pub const EmitErr = enum {
    client_disconnected,
    decode_failed,
    sampler_null,
};

// ---------------------------------------------------------------
// The arrow.
// ---------------------------------------------------------------
//
// `StreamCtx` is generic over `Scheduler` so callers can plug in the
// real one. The `instrument` wrapper will see `.trace` and `.span_id`
// at their required positions and happily compile.

pub fn StreamCtx(comptime Scheduler: type) type {
    return struct {
        writer: *Writer,
        driver: *DecodeDriver,
        trace: *trace.TraceBuffer,
        span_id: trace.SpanId,
        max_tokens: u32,

        // Filled in by the arrow as it runs. Not strictly part of the
        // "ctx contract" — these are output sinks the test can inspect
        // without walking the trace buffer.
        last_error: ?EmitErr = null,

        _phantom: ?*Scheduler = null,
    };
}

/// Factory: instantiate `response_emit` for a concrete Scheduler type.
/// Returns a classic `Arrow(Ctx, EmitInput, EmitResult, EmitErr)`.
///
/// The loop copied (verbatim in shape, thinned of tool-call / logging
/// side-effects) from `src/modes/serve.zig` around line 962:
///
///   for each batch entry:
///       sample next_tok
///       render pending_token piece
///       if piece non-empty: write SSE frame + bump counter
///       if EOS or max_tokens: break with reason
///       commit next_tok
///
/// Divergences from serve.zig:
///   - No tool_detect filtering (yet).
///   - No non-streaming-mode branch (yet — ctx.stream_mode will land
///     as a sibling variant).
///   - No log accumulation (cleanup() in serve.zig owns that).
///   - No admission_slot / retention_guard release (caller owns those;
///     an arrow is just the stream driver).
///
pub fn responseEmit(comptime Scheduler: type) arrow.Arrow(
    StreamCtx(Scheduler),
    EmitInput(Scheduler),
    EmitResult,
    EmitErr,
) {
    const Ctx = StreamCtx(Scheduler);
    const In = EmitInput(Scheduler);
    return struct {
        fn run(ctx: *Ctx, in: In) arrow.Result(EmitResult, EmitErr) {
            if (in.sampler == null) {
                ctx.last_error = .sampler_null;
                return .{ .err = .sampler_null };
            }

            var tokens_emitted: u32 = 0;
            var done: DoneReason = .max_tokens;
            const session_id = in.handle.id(); // axis D: panics on use-after-destroy

            while (tokens_emitted < ctx.max_tokens) {
                const outcome = ctx.driver.step(session_id, in.sampler);
                switch (outcome) {
                    .decode_error => {
                        ctx.last_error = .decode_failed;
                        return .{ .err = .decode_failed };
                    },
                    .step => |st| {
                        // Emit SSE frame for a non-empty piece. Empty
                        // pieces (rare but possible for some BPE vocabs)
                        // are counted as non-events: trace nothing, no
                        // bytes on the wire.
                        if (st.piece.len > 0) {
                            writeSseFrame(ctx.writer, st.piece) catch {
                                ctx.last_error = .client_disconnected;
                                return .{ .err = .client_disconnected };
                            };
                            // Per-token trace event. One per emitted
                            // piece so reducers can chart
                            // tokens/second over a request.
                            ctx.trace.push(trace.Event.now(
                                ctx.span_id,
                                null,
                                .decode_step,
                                .{ .u64 = tokens_emitted },
                            ));
                            tokens_emitted += 1;
                        }
                        if (st.is_eos) {
                            done = .eos;
                            break;
                        }
                    },
                }
            }

            // Write the terminator SSE frame. Distinct from the
            // instrument-emitted response_end event; this is what the
            // OpenAI spec requires on the wire.
            ctx.writer.writeAll("data: [DONE]\n\n") catch {
                ctx.last_error = .client_disconnected;
                return .{ .err = .client_disconnected };
            };

            // response_chunk trace event on final flush — distinct
            // from decode_step; marks "stream flushed, not yet closed".
            ctx.trace.push(trace.Event.now(
                ctx.span_id,
                null,
                .response_chunk,
                .{ .u64 = tokens_emitted },
            ));

            return .{ .ok = .{
                .tokens_emitted = tokens_emitted,
                .done_reason = done,
            } };
        }
    }.run;
}

// ---------------------------------------------------------------
// SSE frame formatter — byte-for-byte identical to serve.zig's
// emitSseToken (line ~2533), extracted for testability.
// ---------------------------------------------------------------

fn writeSseFrame(w: *Writer, piece: []const u8) Writer.WriteError!void {
    // JSON-escape the piece. Fixed-capacity scratch buffer, matches
    // serve.zig's 512-byte limit.
    var json_content: [512]u8 = undefined;
    var json_len: usize = 0;
    for (piece) |ch| {
        // Bounds-safety: reserve 2 bytes for any escape expansion.
        if (json_len + 2 > json_content.len) break;
        switch (ch) {
            '"' => {
                json_content[json_len] = '\\';
                json_content[json_len + 1] = '"';
                json_len += 2;
            },
            '\\' => {
                json_content[json_len] = '\\';
                json_content[json_len + 1] = '\\';
                json_len += 2;
            },
            '\n' => {
                json_content[json_len] = '\\';
                json_content[json_len + 1] = 'n';
                json_len += 2;
            },
            '\r' => {
                json_content[json_len] = '\\';
                json_content[json_len + 1] = 'r';
                json_len += 2;
            },
            else => {
                json_content[json_len] = ch;
                json_len += 1;
            },
        }
    }
    var sse_buf: [640]u8 = undefined;
    const sse = std.fmt.bufPrint(
        &sse_buf,
        "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{s}\"}}}}]}}\n\n",
        .{json_content[0..json_len]},
    ) catch return; // piece too big for the static buffer; silently drop
    try w.writeAll(sse);
}

// ---------------------------------------------------------------
// Tests.
//
// We instantiate the arrow over a minimal `FakeScheduler` to satisfy
// the SessionHandle dependency, and a `FakeDriver` that scripts a
// token sequence so the arrow's control flow is deterministic.
// ---------------------------------------------------------------

const testing = std.testing;

const FakeScheduler = struct {
    destroy_count: u32 = 0,
    pub fn destroySession(self: *FakeScheduler, id: session_handle.SessionId) void {
        _ = id;
        self.destroy_count += 1;
    }
};

const FakeHandle = session_handle.Handle(FakeScheduler);
const FakeCtx = StreamCtx(FakeScheduler);
const FakeIn = EmitInput(FakeScheduler);

/// A byte-buffer writer backed by a fixed-capacity slice. Fits test
/// scenarios up to ~4 KiB. If writes overflow, it returns
/// ClientDisconnected — simulating broken-pipe for negative tests.
const BufWriter = struct {
    buf: []u8,
    len: usize = 0,
    force_disconnect: bool = false,

    fn writeImpl(ctx: *anyopaque, bytes: []const u8) Writer.WriteError!usize {
        const self: *BufWriter = @ptrCast(@alignCast(ctx));
        if (self.force_disconnect) return error.ClientDisconnected;
        const space = self.buf.len - self.len;
        if (space == 0) return error.ClientDisconnected;
        const n = @min(space, bytes.len);
        @memcpy(self.buf[self.len .. self.len + n], bytes[0..n]);
        self.len += n;
        return n;
    }

    fn writer(self: *BufWriter) Writer {
        return .{ .ctx = self, .writeFn = writeImpl };
    }

    fn view(self: *const BufWriter) []const u8 {
        return self.buf[0..self.len];
    }
};

/// A scripted driver: returns pre-recorded steps one by one. When the
/// script runs out, returns `.decode_error`. Mirrors how a recorded
/// llama.cpp trace would drive the arrow offline.
const FakeDriver = struct {
    script: []const StepOutcome,
    index: usize = 0,
    calls: u32 = 0,

    fn stepImpl(
        ctx: *anyopaque,
        session_id: session_handle.SessionId,
        sampler: ?*anyopaque,
    ) StepOutcome {
        _ = session_id;
        _ = sampler;
        const self: *FakeDriver = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        if (self.index >= self.script.len) {
            return .{ .decode_error = {} };
        }
        const out = self.script[self.index];
        self.index += 1;
        return out;
    }

    fn driver(self: *FakeDriver) DecodeDriver {
        return .{ .ctx = self, .stepFn = stepImpl };
    }
};

fn makeCtx(
    buf_writer: *Writer,
    driver: *DecodeDriver,
    buf: *trace.TraceBuffer,
    max_tokens: u32,
) FakeCtx {
    return .{
        .writer = buf_writer,
        .driver = driver,
        .trace = buf,
        .span_id = 0xbeef,
        .max_tokens = max_tokens,
    };
}

// ---- 1. Single-token emit + done-reason=eos ----

test "single token emit: piece written + eos done reason" {
    var tbuf = try trace.TraceBuffer.init(testing.allocator, 16);
    defer tbuf.deinit(testing.allocator);

    var write_storage: [2048]u8 = undefined;
    var bw = BufWriter{ .buf = &write_storage };
    var w = bw.writer();

    var sched = FakeScheduler{};
    const handle = FakeHandle.wrap(1, &sched);

    const script = [_]StepOutcome{
        .{ .step = .{ .piece = "Hello", .is_eos = true } },
    };
    var fd = FakeDriver{ .script = &script };
    var drv = fd.driver();

    var ctx = makeCtx(&w, &drv, &tbuf, 32);

    const emit = comptime responseEmit(FakeScheduler);
    // Fake sampler is just a non-null opaque pointer.
    var sampler_sentinel: u8 = 0;
    const r = emit(&ctx, FakeIn{ .handle = handle, .sampler = &sampler_sentinel });

    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 1), r.unwrap().tokens_emitted);
    try testing.expectEqual(DoneReason.eos, r.unwrap().done_reason);

    // Wire should contain exactly one frame + DONE marker.
    const out = bw.view();
    try testing.expect(std.mem.indexOf(u8, out, "\"content\":\"Hello\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "data: [DONE]") != null);

    // Trace: 1 decode_step + 1 response_chunk.
    try testing.expectEqual(@as(usize, 1), tbuf.countOfKind(.decode_step));
    try testing.expectEqual(@as(usize, 1), tbuf.countOfKind(.response_chunk));
}

// ---- 2. Multi-token stream + max_tokens done reason ----

test "multi-token stream: 5 tokens fire 5 decode_step events" {
    var tbuf = try trace.TraceBuffer.init(testing.allocator, 32);
    defer tbuf.deinit(testing.allocator);

    var write_storage: [4096]u8 = undefined;
    var bw = BufWriter{ .buf = &write_storage };
    var w = bw.writer();

    var sched = FakeScheduler{};
    const handle = FakeHandle.wrap(2, &sched);

    // 5 non-EOS steps; arrow should stop when tokens_emitted >= max_tokens(=5).
    const script = [_]StepOutcome{
        .{ .step = .{ .piece = "a", .is_eos = false } },
        .{ .step = .{ .piece = "b", .is_eos = false } },
        .{ .step = .{ .piece = "c", .is_eos = false } },
        .{ .step = .{ .piece = "d", .is_eos = false } },
        .{ .step = .{ .piece = "e", .is_eos = false } },
    };
    var fd = FakeDriver{ .script = &script };
    var drv = fd.driver();

    var ctx = makeCtx(&w, &drv, &tbuf, 5);

    const emit = comptime responseEmit(FakeScheduler);
    var sampler_sentinel: u8 = 0;
    const r = emit(&ctx, FakeIn{ .handle = handle, .sampler = &sampler_sentinel });

    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 5), r.unwrap().tokens_emitted);
    try testing.expectEqual(DoneReason.max_tokens, r.unwrap().done_reason);

    // Per-token trace fan-out: this is THE test that proves
    // decode_step composes with axis F.
    try testing.expectEqual(@as(usize, 5), tbuf.countOfKind(.decode_step));
    try testing.expectEqual(@as(usize, 1), tbuf.countOfKind(.response_chunk));

    // Events are chronological (monotonic ts) and carry the per-token
    // index as payload.
    var events: [8]trace.Event = undefined;
    const n = tbuf.recent(&events);
    try testing.expectEqual(@as(usize, 6), n); // 5 steps + 1 chunk
    var last_ts: i128 = 0;
    for (events[0..n]) |ev| {
        try testing.expect(ev.ts_ns >= last_ts);
        last_ts = ev.ts_ns;
    }
}

// ---- 3. Done-reason propagation: EOS short-circuits ----

test "eos short-circuits: later script entries never run" {
    var tbuf = try trace.TraceBuffer.init(testing.allocator, 16);
    defer tbuf.deinit(testing.allocator);

    var write_storage: [2048]u8 = undefined;
    var bw = BufWriter{ .buf = &write_storage };
    var w = bw.writer();

    var sched = FakeScheduler{};
    const handle = FakeHandle.wrap(3, &sched);

    // is_eos=true on the 2nd step — 3rd and 4th must be untouched.
    const script = [_]StepOutcome{
        .{ .step = .{ .piece = "x", .is_eos = false } },
        .{ .step = .{ .piece = "y", .is_eos = true } },
        .{ .step = .{ .piece = "never", .is_eos = false } },
        .{ .step = .{ .piece = "seen", .is_eos = false } },
    };
    var fd = FakeDriver{ .script = &script };
    var drv = fd.driver();

    var ctx = makeCtx(&w, &drv, &tbuf, 100);

    const emit = comptime responseEmit(FakeScheduler);
    var sampler_sentinel: u8 = 0;
    const r = emit(&ctx, FakeIn{ .handle = handle, .sampler = &sampler_sentinel });

    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 2), r.unwrap().tokens_emitted);
    try testing.expectEqual(DoneReason.eos, r.unwrap().done_reason);
    try testing.expectEqual(@as(u32, 2), fd.calls);
    try testing.expect(std.mem.indexOf(u8, bw.view(), "never") == null);
    try testing.expect(std.mem.indexOf(u8, bw.view(), "seen") == null);
}

// ---- 4. Error path: decode failure propagates as EmitErr ----

test "decode failure returns EmitErr.decode_failed" {
    var tbuf = try trace.TraceBuffer.init(testing.allocator, 8);
    defer tbuf.deinit(testing.allocator);

    var storage: [2048]u8 = undefined;
    var bw = BufWriter{ .buf = &storage };
    var w = bw.writer();

    var sched = FakeScheduler{};
    const handle = FakeHandle.wrap(5, &sched);

    const script = [_]StepOutcome{
        .{ .decode_error = {} },
    };
    var fd = FakeDriver{ .script = &script };
    var drv = fd.driver();

    var ctx = makeCtx(&w, &drv, &tbuf, 100);

    const emit = comptime responseEmit(FakeScheduler);
    var sampler_sentinel: u8 = 0;
    const r = emit(&ctx, FakeIn{ .handle = handle, .sampler = &sampler_sentinel });

    try testing.expect(!r.isOk());
    try testing.expectEqual(EmitErr.decode_failed, r.err);
}

// ---- 5. End-to-end: andThen(dummy_T4_stub, response_emit) ----
//
// Demonstrates the arrow composes under `andThen`. The stub stands in
// for what T4 (PrefixMatch) would produce: it takes a `[]const u8`
// prompt, fabricates a (handle, sampler) pair, and hands it to
// response_emit. The pipeline therefore has the full prompt→stream
// shape you'd expect after T1..T5 land and wire up properly.

const PipeErr = EmitErr; // unify error types for the andThen seam

const Prompt = []const u8;

fn dummyT4(ctx: *FakeCtx, prompt: Prompt) arrow.Result(FakeIn, PipeErr) {
    _ = prompt;
    // Pretend we did PrefixMatch work and now have a session. In real
    // code this would be scheduler.acquireSessionWithPrefix(...). Here
    // we fabricate a handle pointing at a scheduler that lives on the
    // ctx's `_phantom` pointer.
    const sched = ctx._phantom.?;
    const h = FakeHandle.wrap(99, sched);
    // Sampler: non-null sentinel. Same as the unit tests.
    const sampler_opaque: *anyopaque = @ptrCast(ctx); // any non-null ptr
    return .{ .ok = .{ .handle = h, .sampler = sampler_opaque } };
}

test "end-to-end: andThen(dummy_T4, response_emit) pipes through cleanly" {
    var tbuf = try trace.TraceBuffer.init(testing.allocator, 32);
    defer tbuf.deinit(testing.allocator);

    var storage: [4096]u8 = undefined;
    var bw = BufWriter{ .buf = &storage };
    var w = bw.writer();

    var sched = FakeScheduler{};

    const script = [_]StepOutcome{
        .{ .step = .{ .piece = "tok1", .is_eos = false } },
        .{ .step = .{ .piece = "tok2", .is_eos = false } },
        .{ .step = .{ .piece = "tok3", .is_eos = true } },
    };
    var fd = FakeDriver{ .script = &script };
    var drv = fd.driver();

    var ctx = FakeCtx{
        .writer = &w,
        .driver = &drv,
        .trace = &tbuf,
        .span_id = 0xcafe,
        .max_tokens = 100,
        ._phantom = &sched,
    };

    const emit = comptime responseEmit(FakeScheduler);
    const pipeline = comptime arrow.andThen(
        FakeCtx,
        Prompt,
        FakeIn,
        EmitResult,
        PipeErr,
        dummyT4,
        emit,
    );

    const r = pipeline(&ctx, "hello world");
    try testing.expect(r.isOk());
    try testing.expectEqual(@as(u32, 3), r.unwrap().tokens_emitted);
    try testing.expectEqual(DoneReason.eos, r.unwrap().done_reason);

    // Three decode_step events — one per emitted token — prove the
    // axis-F Kleisli-over-Trace fan-out is intact through andThen.
    try testing.expectEqual(@as(usize, 3), tbuf.countOfKind(.decode_step));

    // Output ordering: tok1, tok2, tok3, [DONE].
    const out = bw.view();
    const idx1 = std.mem.indexOf(u8, out, "tok1").?;
    const idx2 = std.mem.indexOf(u8, out, "tok2").?;
    const idx3 = std.mem.indexOf(u8, out, "tok3").?;
    const idxD = std.mem.indexOf(u8, out, "[DONE]").?;
    try testing.expect(idx1 < idx2);
    try testing.expect(idx2 < idx3);
    try testing.expect(idx3 < idxD);
}

// ---- 7. Instrument composition: cross-axis C × F proof ----
//
// This is the "each token emission can be traced as a decode_step event"
// proof from the task brief. We additionally wrap the whole arrow with
// instrument(kind_ok=response_end, kind_err=error_emitted). The outer
// response_end event fires once; the inner decode_step events fire per
// token. A downstream reducer gets the full hierarchy.

const instrument_mod = @import("instrument");

test "instrument + response_emit: response_end fires once, decode_step fires per token" {
    var tbuf = try trace.TraceBuffer.init(testing.allocator, 32);
    defer tbuf.deinit(testing.allocator);
    var storage: [2048]u8 = undefined;
    var bw = BufWriter{ .buf = &storage };
    var w = bw.writer();
    var sched = FakeScheduler{};
    const handle = FakeHandle.wrap(8, &sched);

    const script = [_]StepOutcome{
        .{ .step = .{ .piece = "x", .is_eos = false } },
        .{ .step = .{ .piece = "y", .is_eos = false } },
        .{ .step = .{ .piece = "z", .is_eos = true } },
    };
    var fd = FakeDriver{ .script = &script };
    var drv = fd.driver();
    var ctx = makeCtx(&w, &drv, &tbuf, 100);

    const emit = comptime responseEmit(FakeScheduler);
    const instrumented = comptime instrument_mod.instrument(
        FakeCtx,
        FakeIn,
        EmitResult,
        EmitErr,
        .response_end,
        .error_emitted,
        emit,
    );

    var sampler_sentinel: u8 = 0;
    const r = instrumented(&ctx, FakeIn{ .handle = handle, .sampler = &sampler_sentinel });
    try testing.expect(r.isOk());

    // decode_step × 3 (per-token fan-out)
    try testing.expectEqual(@as(usize, 3), tbuf.countOfKind(.decode_step));
    // response_chunk × 1 (flush marker)
    try testing.expectEqual(@as(usize, 1), tbuf.countOfKind(.response_chunk));
    // response_end × 1 (instrument ok kind)
    try testing.expectEqual(@as(usize, 1), tbuf.countOfKind(.response_end));
    // error_emitted × 0 — success path
    try testing.expectEqual(@as(usize, 0), tbuf.countOfKind(.error_emitted));
}

test "instrument + response_emit: error_emitted fires on decode failure" {
    var tbuf = try trace.TraceBuffer.init(testing.allocator, 8);
    defer tbuf.deinit(testing.allocator);
    var storage: [2048]u8 = undefined;
    var bw = BufWriter{ .buf = &storage };
    var w = bw.writer();
    var sched = FakeScheduler{};
    const handle = FakeHandle.wrap(9, &sched);

    const script = [_]StepOutcome{.{ .decode_error = {} }};
    var fd = FakeDriver{ .script = &script };
    var drv = fd.driver();
    var ctx = makeCtx(&w, &drv, &tbuf, 100);

    const emit = comptime responseEmit(FakeScheduler);
    const instrumented = comptime instrument_mod.instrument(
        FakeCtx,
        FakeIn,
        EmitResult,
        EmitErr,
        .response_end,
        .error_emitted,
        emit,
    );

    var sampler_sentinel: u8 = 0;
    const r = instrumented(&ctx, FakeIn{ .handle = handle, .sampler = &sampler_sentinel });
    try testing.expect(!r.isOk());

    try testing.expectEqual(@as(usize, 0), tbuf.countOfKind(.response_end));
    try testing.expectEqual(@as(usize, 1), tbuf.countOfKind(.error_emitted));
}
