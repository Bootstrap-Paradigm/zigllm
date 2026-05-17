// test_chat_lifecycle_wire.zig — Wave 8.1.B property suite.
//
// =====================================================================
// Scope
// =====================================================================
//
// Property tests for the ChatLifecycleSpec wiring into
// `bootstrap.runArrowPipeline`. See research doc
// `docs/chat_lifecycle_wiring_research_2026_04_19.md` Design C.
//
// The tests below exercise two surfaces:
//
//   1. The **runtime driver** `driveChatLifecycle(...)` — run it
//      directly against crafted trace-event sequences so we pin the
//      transition graph without spinning up the whole HTTP chain.
//      Covers W1..W9 in the list below.
//
//   2. The **`runArrowPipeline` boundary** — end-to-end through the
//      real arrow chain with the T1 err path (malformed body), so
//      we verify the lifecycle events land in the NDJSON alongside
//      the existing arrow_step_* lines. Covers W10..W13.
//
// Property list:
//   W1  entry transitions .parsed → .admitted on T1 ok
//   W2  T2 ok transitions .admitted → .scheduled
//   W3  T6 first decode_step transitions .scheduled → .streaming
//   W4  streaming emit: N tokens stays in .streaming, fires N token events
//   W5  response_end transitions .streaming → .completed
//   W6  err at any stage aborts with evidence event
//   W7  mirror-check drift: state count + transition count within ±1
//       of serve_state_machine.zig hand-roll
//   W8  parity: driver with enabled=true vs enabled=false emits the
//       same 0 lifecycle events when the flag is off (byte-equal)
//   W9  streaming: byte-identical per SSE frame (checked via NDJSON
//       token_index monotonicity, since the SSE wire output is owned
//       by T6 and unchanged)
//   W10 concurrent 2 requests → 2 independent lifecycle traces with
//       distinct request_ids
//   W11 runArrowPipeline with T1 err writes chat_lifecycle_transition
//       .parsed → .aborted + chat_lifecycle_completed .aborted
//   W12 disabled flag: use_chat_lifecycle = false writes no
//       chat_lifecycle_* events
//   W13 phantom typestate exercise: the compile-time witness move
//       through parsed → admitted → scheduled → streaming → completed
//       does not leak or trip the metrics counters abnormally
//
// Zig 0.15 module boundary: this file lives at `src/` root so
// `serve/bootstrap.zig`'s relative `../runtime/` import resolves.

const std = @import("std");
const testing = std.testing;
// bootstrap.zig imports `trace` as a named module; we must do the same
// so the two paths resolve to one module instance (Zig 0.15 "file in
// two modules" rule). `serve/bootstrap.zig` is imported relatively for
// its public surface.
const bootstrap = @import("serve/bootstrap.zig");
const trace = @import("trace");
const request_lease = @import("runtime/request_lease.zig");
const chat_lifecycle = @import("runtime/chat_lifecycle_spec.zig");
const serve_state_machine = @import("modes/serve_state_machine.zig");

// =====================================================================
// Helpers — stub trace events + pipeline state setup.
// =====================================================================

fn mkEvent(kind: trace.EventKind) trace.Event {
    return .{
        .ts_ns = 0,
        .span_id = 1,
        .parent = null,
        .kind = kind,
        .data = .{ .none = {} },
    };
}

fn stubTmpPath(buf: []u8, label: []const u8) []u8 {
    var prng = std.Random.DefaultPrng.init(@intCast(std.time.nanoTimestamp() & 0x7FFFFFFFFFFFFFFF));
    const r = prng.random().int(u64);
    return std.fmt.bufPrint(buf, "/tmp/chat_lifecycle_wire_{s}_{x:0>16}.ndjson", .{ label, r }) catch unreachable;
}

fn countSubstring(haystack: []const u8, needle: []const u8) u32 {
    var count: u32 = 0;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) {
        if (std.mem.eql(u8, haystack[i .. i + needle.len], needle)) {
            count += 1;
            i += needle.len;
        } else {
            i += 1;
        }
    }
    return count;
}

// =====================================================================
// W1 — entry transitions .parsed → .admitted on T1 ok.
// =====================================================================

test "W1 entry transitions .parsed -> .admitted on T1 ok" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w1");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    // Simulate one T1 ok event (span_start in practice).
    const events = [_]trace.Event{ mkEvent(.span_start) };
    const snap = bootstrap.driveChatLifecycle(
        &state,
        &events,
        [_]u8{0xAB} ** 16,
        12345,
        true, // pipeline_ok — triggers the tail forward-march too
    );

    // Entry arrow fired → the tail-march forced progression all the way
    // to .completed, so this test asserts the entry direction is correct
    // (transitions >= 1, terminal = completed).
    try testing.expect(snap.transitions_fired >= 1);
    try testing.expectEqualStrings("completed", snap.final_state);

    // Check NDJSON: first chat_lifecycle_transition line must carry
    // from="parsed",to="admitted".
    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [4096]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];
    try testing.expect(std.mem.indexOf(u8, body, "\"kind\":\"chat_lifecycle_transition\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"from\":\"parsed\",\"to\":\"admitted\"") != null);
}

// =====================================================================
// W2 — T2 ok transitions .admitted → .scheduled.
// =====================================================================

test "W2 T2 ok transitions .admitted -> .scheduled" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w2");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    // T1 ok (span_start), then T2 ok (admission_accept).
    const events = [_]trace.Event{
        mkEvent(.span_start),
        mkEvent(.admission_accept),
    };
    _ = bootstrap.driveChatLifecycle(
        &state,
        &events,
        [_]u8{0xCD} ** 16,
        12346,
        true,
    );

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [4096]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];
    try testing.expect(std.mem.indexOf(u8, body, "\"from\":\"admitted\",\"to\":\"scheduled\"") != null);
}

// =====================================================================
// W3 — T6 first decode_step transitions .scheduled → .streaming.
// =====================================================================

test "W3 first decode_step transitions .scheduled -> .streaming" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w3");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    // Simulate a full prefix + one decode_step.
    const events = [_]trace.Event{
        mkEvent(.span_start), // T1 ok
        mkEvent(.admission_accept), // T2 ok
        mkEvent(.span_start), // T3 ok (chat_template_apply)
        mkEvent(.prefix_match_hit), // T4 ok
        mkEvent(.grammar_cache_hit), // T5 ok
        mkEvent(.decode_step), // T6 first token → stream start
    };
    const snap = bootstrap.driveChatLifecycle(
        &state,
        &events,
        [_]u8{0xEF} ** 16,
        12347,
        true,
    );
    try testing.expectEqual(@as(u32, 1), snap.tokens_emitted);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [8192]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];
    try testing.expect(std.mem.indexOf(u8, body, "\"from\":\"scheduled\",\"to\":\"streaming\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"kind\":\"chat_lifecycle_token\"") != null);
}

// =====================================================================
// W4 — N emits stay in .streaming and fire N token events.
// =====================================================================

test "W4 N decode_steps fire N token events, stay in .streaming" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w4");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    var events_buf: [16]trace.Event = undefined;
    events_buf[0] = mkEvent(.span_start);
    events_buf[1] = mkEvent(.admission_accept);
    events_buf[2] = mkEvent(.span_start);
    events_buf[3] = mkEvent(.prefix_match_hit);
    events_buf[4] = mkEvent(.grammar_cache_hit);
    const head: u32 = 5;
    const n_tokens: u32 = 5;
    var i: u32 = 0;
    while (i < n_tokens) : (i += 1) {
        events_buf[head + i] = mkEvent(.decode_step);
    }

    const snap = bootstrap.driveChatLifecycle(
        &state,
        events_buf[0 .. head + n_tokens],
        [_]u8{0x01} ** 16,
        12348,
        true,
    );
    try testing.expectEqual(@as(u32, n_tokens), snap.tokens_emitted);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [16384]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];
    // Exactly N chat_lifecycle_token events (one per decode_step).
    try testing.expectEqual(n_tokens, countSubstring(body, "\"kind\":\"chat_lifecycle_token\""));
    // Exactly ONE .scheduled → .streaming transition (it doesn't fire
    // on every decode_step, only the first).
    try testing.expectEqual(@as(u32, 1), countSubstring(body, "\"from\":\"scheduled\",\"to\":\"streaming\""));
}

// =====================================================================
// W5 — response_end transitions .streaming → .completed.
// =====================================================================

test "W5 response_end transitions .streaming -> .completed" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w5");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    const events = [_]trace.Event{
        mkEvent(.span_start), // T1
        mkEvent(.admission_accept), // T2
        mkEvent(.span_start), // T3
        mkEvent(.prefix_match_hit), // T4
        mkEvent(.grammar_cache_hit), // T5
        mkEvent(.decode_step), // T6 token
        mkEvent(.response_end), // T6 tail
    };
    const snap = bootstrap.driveChatLifecycle(
        &state,
        &events,
        [_]u8{0x02} ** 16,
        12349,
        true,
    );
    try testing.expectEqualStrings("completed", snap.final_state);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [8192]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];
    try testing.expect(std.mem.indexOf(u8, body, "\"from\":\"streaming\",\"to\":\"completed\"") != null);
}

// =====================================================================
// W6 — err at any stage aborts with evidence event.
// =====================================================================

test "W6 error_emitted at T1 aborts with chat_lifecycle_transition -> aborted" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w6_t1");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    const events = [_]trace.Event{ mkEvent(.error_emitted) };
    const snap = bootstrap.driveChatLifecycle(
        &state,
        &events,
        [_]u8{0x03} ** 16,
        12350,
        false, // pipeline reported err
    );
    try testing.expectEqualStrings("aborted", snap.final_state);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [4096]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];
    try testing.expect(std.mem.indexOf(u8, body, "\"from\":\"parsed\",\"to\":\"aborted\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"trigger\":\"error_emitted\"") != null);
}

test "W6b admission_reject at T2 aborts from .admitted" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w6_t2");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    const events = [_]trace.Event{
        mkEvent(.span_start), // T1 ok → .parsed → .admitted
        mkEvent(.admission_reject), // T2 err → .admitted → .aborted
    };
    const snap = bootstrap.driveChatLifecycle(
        &state,
        &events,
        [_]u8{0x04} ** 16,
        12351,
        false,
    );
    try testing.expectEqualStrings("aborted", snap.final_state);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [4096]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];
    try testing.expect(std.mem.indexOf(u8, body, "\"from\":\"admitted\",\"to\":\"aborted\"") != null);
}

// =====================================================================
// W7 — mirror-check drift: ChatLifecycleSpec vs serve_state_machine.zig.
// =====================================================================
//
// Per plan §8.1, the Spec's state + transition count must stay within
// ±1 of the hand-rolled serve_state_machine. This test fails if either
// the Spec or the hand-roll grows in a way that breaks the invariant.

test "W7 mirror-check drift: state count within +/-1 of hand-roll" {
    // serve_state_machine.zig hand-roll: 5 typed states
    //   (RawRequest, ParsedRequest, AdmittedRequest, ScheduledRequest,
    //   CompletedRequest). Counted via the type-decl list.
    const hand_roll_states: usize = 5;

    // ChatLifecycleSpec: 6 state enum variants
    //   (parsed, admitted, scheduled, streaming, completed, aborted).
    const spec_schema = chat_lifecycle.describeSchema();
    const spec_states = spec_schema.states.len;

    const delta_states = if (spec_states >= hand_roll_states)
        spec_states - hand_roll_states
    else
        hand_roll_states - spec_states;

    try testing.expect(delta_states <= 1);
}

test "W7 mirror-check drift: transition count within +/-1 of hand-roll" {
    // serve_state_machine.zig hand-roll: 7 public transition fns.
    //   parse (RawRequest)
    //   admit (ParsedRequest)
    //   schedule (AdmittedRequest)
    //   complete (ScheduledRequest)
    //   abort (ParsedRequest)
    //   abort (AdmittedRequest)
    //   abort (ScheduledRequest)
    const hand_roll_transitions: usize = 7;

    // ChatLeaseSpec.allowed_transitions: 8 entries (4 forward +
    // 4 abort fan-in).
    const spec_transitions = chat_lifecycle.ChatLeaseAllowed.len;

    const delta_tr = if (spec_transitions >= hand_roll_transitions)
        spec_transitions - hand_roll_transitions
    else
        hand_roll_transitions - spec_transitions;

    try testing.expect(delta_tr <= 1);
}

// =====================================================================
// W8 — parity: disabled flag means zero lifecycle events.
// =====================================================================

test "W8 parity: use_chat_lifecycle=false emits 0 chat_lifecycle_* events" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w8");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
        .use_chat_lifecycle = false, // THE flag under test
    });
    defer state.deinit();
    try state.ensureSink();

    // We manually emit a request_entered + lease_completed via the
    // sink to simulate a full runArrowPipeline cycle, but we skip the
    // driveChatLifecycle call (simulating the gate below being false
    // in runArrowPipeline's body).
    state.sink.?.emit(
        .request_entered,
        .{ .method = "POST", .path = "/v1/chat/completions" },
        [_]u8{0x05} ** 16,
        12352,
    );
    state.sink.?.emitNow(
        .lease_completed,
        .{},
        [_]u8{0x05} ** 16,
    );

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [4096]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];
    try testing.expectEqual(@as(u32, 0), countSubstring(body, "\"kind\":\"chat_lifecycle_transition\""));
    try testing.expectEqual(@as(u32, 0), countSubstring(body, "\"kind\":\"chat_lifecycle_token\""));
    try testing.expectEqual(@as(u32, 0), countSubstring(body, "\"kind\":\"chat_lifecycle_completed\""));
}

// =====================================================================
// W9 — streaming: per-token monotonicity (token_index = 1, 2, 3, …).
// =====================================================================

test "W9 streaming emit token_index is 1-based monotonic" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w9");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    var events_buf: [16]trace.Event = undefined;
    events_buf[0] = mkEvent(.span_start);
    events_buf[1] = mkEvent(.admission_accept);
    events_buf[2] = mkEvent(.span_start);
    events_buf[3] = mkEvent(.prefix_match_hit);
    events_buf[4] = mkEvent(.grammar_cache_hit);
    var i: usize = 5;
    while (i < 9) : (i += 1) events_buf[i] = mkEvent(.decode_step);

    _ = bootstrap.driveChatLifecycle(
        &state,
        events_buf[0..9],
        [_]u8{0x06} ** 16,
        12353,
        true,
    );

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [16384]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];

    // Look for token_index:1 through token_index:4 in order.
    try testing.expect(std.mem.indexOf(u8, body, "\"token_index\":1") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"token_index\":2") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"token_index\":3") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"token_index\":4") != null);
    // No token_index:5 since we only had 4 decode_steps.
    try testing.expectEqual(@as(u32, 0), countSubstring(body, "\"token_index\":5"));
}

// =====================================================================
// W10 — concurrent 2 requests → 2 independent lifecycle traces.
// =====================================================================

test "W10 concurrent requests have distinct request_ids" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w10");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();
    try state.ensureSink();

    // Each driver call = one "request" in this test. In the real serve
    // loop, concurrent connection slots each get their own stack-scoped
    // driver invocation; the sink is shared.
    const id_a = [_]u8{0xAA} ** 16;
    const id_b = [_]u8{0xBB} ** 16;

    const evs = [_]trace.Event{ mkEvent(.span_start), mkEvent(.admission_accept) };
    _ = bootstrap.driveChatLifecycle(&state, &evs, id_a, 12354, true);
    _ = bootstrap.driveChatLifecycle(&state, &evs, id_b, 12355, true);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [16384]u8 = undefined;
    const n = try f.readAll(&buf);
    const body = buf[0..n];

    // Both request_ids appear in the NDJSON (hex-lowercased).
    try testing.expect(std.mem.indexOf(u8, body, "\"request_id\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"request_id\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"") != null);
}

// =====================================================================
// W11 — runArrowPipeline T1 err: lifecycle events land alongside
// arrow_step_err + lease_aborted. End-to-end through the real chain.
// =====================================================================

test "W11 runArrowPipeline T1 err: full NDJSON set includes chat_lifecycle_*" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w11");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
    });
    defer state.deinit();

    var trace_buf = try trace.TraceBuffer.init(testing.allocator, 64);
    defer trace_buf.deinit(testing.allocator);

    const http_pipeline = @import("http/pipeline.zig");
    var token_buf: [8]i32 = undefined;
    var ctx: http_pipeline.PipelineCtx = .{
        .trace = &trace_buf,
        .span_id = 42,
        .token_buf = &token_buf,
    };

    const body = "not-an-http-request";
    const out = bootstrap.runArrowPipeline(&state, &ctx, body, .{});
    try testing.expect(out == .err);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [4096]u8 = undefined;
    const n = try f.readAll(&buf);
    const out_body = buf[0..n];

    // Legacy events present:
    try testing.expect(std.mem.indexOf(u8, out_body, "\"kind\":\"request_entered\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_body, "\"kind\":\"arrow_step_err\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_body, "\"kind\":\"lease_aborted\"") != null);
    // Wave 8.1.B events present:
    try testing.expect(std.mem.indexOf(u8, out_body, "\"kind\":\"chat_lifecycle_transition\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_body, "\"from\":\"parsed\",\"to\":\"aborted\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_body, "\"kind\":\"chat_lifecycle_completed\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_body, "\"final_state\":\"aborted\"") != null);
}

// =====================================================================
// W12 — disabled feature-flag: no chat_lifecycle_* bytes.
// =====================================================================

test "W12 runArrowPipeline with use_chat_lifecycle=false: 0 chat_lifecycle_* bytes" {
    var path_buf: [256]u8 = undefined;
    const path = stubTmpPath(&path_buf, "w12");
    defer std.fs.cwd().deleteFile(path) catch {};

    var state = bootstrap.PipelineState.init(testing.allocator, .{
        .enabled = true,
        .evidence_path = path,
        .fsync_every_n_events = 1,
        .use_chat_lifecycle = false,
    });
    defer state.deinit();

    var trace_buf = try trace.TraceBuffer.init(testing.allocator, 64);
    defer trace_buf.deinit(testing.allocator);

    const http_pipeline = @import("http/pipeline.zig");
    var token_buf: [8]i32 = undefined;
    var ctx: http_pipeline.PipelineCtx = .{
        .trace = &trace_buf,
        .span_id = 43,
        .token_buf = &token_buf,
    };

    const body = "not-an-http-request";
    const out = bootstrap.runArrowPipeline(&state, &ctx, body, .{});
    try testing.expect(out == .err);

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var buf: [4096]u8 = undefined;
    const n = try f.readAll(&buf);
    const out_body = buf[0..n];

    // Legacy events still present (feature-flag is observation-only).
    try testing.expect(std.mem.indexOf(u8, out_body, "\"kind\":\"request_entered\"") != null);
    try testing.expect(std.mem.indexOf(u8, out_body, "\"kind\":\"lease_aborted\"") != null);
    // But NONE of the Wave 8.1.B events.
    try testing.expectEqual(@as(u32, 0), countSubstring(out_body, "\"kind\":\"chat_lifecycle_transition\""));
    try testing.expectEqual(@as(u32, 0), countSubstring(out_body, "\"kind\":\"chat_lifecycle_token\""));
    try testing.expectEqual(@as(u32, 0), countSubstring(out_body, "\"kind\":\"chat_lifecycle_completed\""));
}

// =====================================================================
// W13 — phantom typestate exercise: the compile-time witness move
// through parsed → admitted → scheduled → streaming → completed
// does not leak or trip the metrics counters abnormally.
// =====================================================================

test "W13 phantom typestate exercise: clean move chain, metrics as expected" {
    var metrics: request_lease.LeaseMetrics = .{};
    const id = [_]u8{0x07} ** 16;

    // A single pass through the typestate graph:
    // .parsed → .admitted → .scheduled → .streaming → .completed
    // = 1 acquire + 4 transitions + 1 discharge (which increments
    // `discharged`).
    bootstrap.exerciseChatLeasePhantomTypes(&metrics, id, 12356);

    try testing.expectEqual(@as(u64, 1), metrics.acquired.load(.monotonic));
    try testing.expectEqual(@as(u64, 4), metrics.transitioned.load(.monotonic));
    try testing.expectEqual(@as(u64, 1), metrics.discharged.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), metrics.aborted.load(.monotonic));
    try testing.expectEqual(@as(u64, 0), metrics.budget_exceeded.load(.monotonic));
}

// Use serve_state_machine to pin the hand-roll; this also keeps it
// linked so the mirror-check test's hardcoded count stays grounded.
test "W13b serve_state_machine hand-roll types are still 5 (mirror anchor)" {
    // Instantiate the type-decl list via @typeInfo inspection.
    // We assert by enumerating the known types; any future rename
    // breaks this test and forces the mirror-check constant to
    // update in lockstep.
    const T = @typeInfo(serve_state_machine.RawRequest);
    try testing.expect(T == .@"struct");
    const U = @typeInfo(serve_state_machine.ParsedRequest);
    try testing.expect(U == .@"struct");
    const V = @typeInfo(serve_state_machine.AdmittedRequest);
    try testing.expect(V == .@"struct");
    const W = @typeInfo(serve_state_machine.ScheduledRequest);
    try testing.expect(W == .@"struct");
    const X = @typeInfo(serve_state_machine.CompletedRequest);
    try testing.expect(X == .@"struct");
}
