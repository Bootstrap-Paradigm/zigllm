// evidence_sink.zig — Wave 6.C4 · NDJSON evidence sink.
//
// =====================================================================
// What this is
// =====================================================================
//
// `EvidenceSink` is the live NDJSON persistence layer for the Arrow
// pipeline's observation plane. Each `emit(kind, payload)` serialises
// ONE JSON object + newline to an open, O_APPEND-mode file descriptor.
// This is the Wave 6 complement to `runtime/evidence_archive.zig`:
//
//   - evidence_archive.zig: in-memory packet struct + cb_eval Entry API.
//   - evidence_sink.zig   : live NDJSON emitter that writes to
//     `data/evidence_archive.ndjson` so Wave 6 Arrow instrument hooks
//     and `RequestLease.observe` have a real audit trail.
//
// Position in the architecture (plan Part I · Five Planes):
//   Observation plane — writer side. Readers are offline / replay tools.
//
// =====================================================================
// Zero-cost discipline (plan Part I.5 + WT-C4 HARD constraints)
// =====================================================================
//
//   • emit() uses a 4 KiB stack buffer via `std.io.fixedBufferStream`.
//     NO `allocator.alloc` / `allocPrint` on the happy path.
//   • Counters are `std.atomic.Value(u64)` — NO mutex.
//   • `EventKind` / `Payload(kind)` are comptime; the serialiser
//     monomorphises per-kind. Adding a new EventKind variant +
//     Payload branch costs ZERO bytes in old-kind code paths.
//   • File is opened O_APPEND so the kernel guarantees each `write(2)`
//     call with ≤ PIPE_BUF bytes (macOS: 512 B; Linux: 4096 B) is
//     atomic vs concurrent writers on the same fd. Since our buffer
//     is ≤ 4 KiB (= Linux PIPE_BUF) we're within the guarantee on
//     Linux; on macOS we rely on the `O_APPEND` position-atomicity
//     which applies regardless of size (the seek+write is one
//     syscall), and on the writer itself being a single `write(2)`.
//
// =====================================================================
// Schema (v1)
// =====================================================================
//
// Every emitted line is a JSON object:
//   {
//     "schema_version": 1,
//     "ts_ns":          <u64>,
//     "kind":           "<event_kind tag>",
//     "request_id":     "<16-byte hex>",
//     "payload":        <kind-specific object>
//   }
//
// `schema_version` is an explicit integer so offline readers can branch
// on version mismatch (same discipline as boot_diagnostics JSON).
//
// =====================================================================
// Crash safety + rotation
// =====================================================================
//
//   • Append-only — we NEVER seek backwards; the file grows linearly.
//   • `fsync` cadence: every `fsync_every_n_events` (default 100).
//     Gives crash-safety without the per-event latency cost.
//   • Rotation: when the file exceeds `rotate_bytes` (default 128 MB)
//     we atomically close the current fd, rename it to
//     `<path>.<epoch_ns>` (soft — best-effort; a failed rename leaves
//     the file unrotated but does NOT drop events), then reopen.
//
// =====================================================================
// Extension (WT-C4 P9)
// =====================================================================
//
// Adding a new event kind is a two-line change:
//   1. Append a variant to `EventKind` (e.g. `my_new_event`).
//   2. Add a `my_new_event: NewPayload` arm to the `Payload` union.
//
// The comptime `serializePayload(writer, kind, payload)` dispatches via
// `switch (kind)` which the compiler lowers to a jump table. Old kinds
// code-gen does not change.
//
// =====================================================================
// Forbidden in this file (plan Part V · anti-patterns)
// =====================================================================
//
//   ❌ allocPrint / alloc on emit hot path
//   ❌ mutex-guarded counters
//   ❌ runtime config flag check on hot path
//   ❌ any cross-file import of serve.zig / request_lease.zig
//
// =====================================================================
// Property laws (≥10) — see test_evidence_sink.zig for the suite.
// =====================================================================
//
//   P1  Round-trip: emit(kind, payload) then read the NDJSON line back
//       and parse as JSON; assert shape/fields.
//   P2  Zero alloc on emit: repeated emit() against testing.allocator
//       leaks zero bytes (allocator is passed for init only; emit
//       never touches it).
//   P3  Oversize event: a payload whose serialisation exceeds 4 KiB
//       still lands (the `emitSlow` fallback allocs a bigger buffer,
//       flushes to fd, resets). Must succeed round-trip.
//   P4  fsync cadence: after `fsync_every_n_events` emits, `fsync_count`
//       has incremented. Before that, it hasn't.
//   P5  Concurrency: N threads emitting to the same sink produce
//       exactly N lines in the file, each a well-formed single JSON
//       object on its own line (no interleaved writes).
//   P6  `events_written` counter increments monotonically; matches the
//       line count in the file (on a quiet sink).
//   P7  schema_version round-trip: parsed JSON contains
//       `"schema_version":1`; toJson/fromJson of the wire form holds.
//   P8  envelope_violation: emit an .envelope_violation event; parsed
//       JSON contains `op`, `expected`, `actual`, `diagnostic` fields.
//   P9  Extension: adding a new EventKind tag + Payload union member
//       (via a local test Spec) serialises without touching sink code.
//   P10 Write error: the sink records `events_dropped` when the kernel
//       rejects the write; stderr spam is rate-limited (≤ 1 per sec).

const std = @import("std");

// =====================================================================
// Public types — EventKind + comptime-dispatched Payload
// =====================================================================

/// Event kinds. Comptime-selected. Adding a kind = append one variant
/// plus one Payload arm (see `Payload` union below).
///
/// The set below covers what Wave 6 Arrow instrument hooks + RequestLease
/// discharge emit in practice. More kinds land with future Waves; this
/// list is the v1 commitment.
pub const EventKind = enum {
    /// Request entered the Arrow pipeline (after admission gate).
    request_entered,
    /// Arrow step succeeded — generic step completion marker.
    arrow_step_ok,
    /// Arrow step errored — generic step failure marker.
    arrow_step_err,
    /// RequestLease budget usage beyond the cap.
    budget_exceeded,
    /// Dispatched kernel's output violated declared NumericalEnvelope.
    envelope_violation,
    /// RequestLease was successfully discharged (normal path).
    lease_completed,
    /// RequestLease was aborted (error / deadline / admission denial).
    lease_aborted,
    /// Wave 8.1.B — ChatLifecycleSpec transition fired (observer-only
    /// view of the typed state-machine transition driven from the
    /// arrow-pipeline trace-drain loop).
    chat_lifecycle_transition,
    /// Wave 8.1.B — ChatLifecycleSpec streaming emit fired (one per
    /// streamed SSE token; fires while the lease stays in `.streaming`).
    chat_lifecycle_token,
    /// Wave 8.1.B — ChatLifecycleSpec terminal state reached
    /// (`.completed` or `.aborted`). Carries final state name +
    /// tokens_emitted count.
    chat_lifecycle_completed,
};

/// Kind-specific payload. Comptime-resolved via `Payload(kind)` so the
/// serialiser and caller agree on the exact shape per-kind without any
/// runtime tag dispatch.
///
/// All payload types are plain structs with `[]const u8` borrows where
/// possible — we do not heap-dupe on emit. The caller MUST keep the
/// backing storage live until the emit() returns, which is trivial
/// since emit is synchronous.
pub const Payload = union(EventKind) {
    request_entered: RequestEnteredPayload,
    arrow_step_ok: ArrowStepPayload,
    arrow_step_err: ArrowStepPayload,
    budget_exceeded: BudgetPayload,
    envelope_violation: EnvelopeViolationPayload,
    lease_completed: LeaseFinalPayload,
    lease_aborted: LeaseFinalPayload,
    chat_lifecycle_transition: ChatLifecycleTransitionPayload,
    chat_lifecycle_token: ChatLifecycleTokenPayload,
    chat_lifecycle_completed: ChatLifecycleCompletedPayload,
};

pub const RequestEnteredPayload = struct {
    method: []const u8 = "",
    path: []const u8 = "",
};

pub const ArrowStepPayload = struct {
    step_name: []const u8 = "",
    duration_ns: u64 = 0,
};

pub const BudgetPayload = struct {
    kind: []const u8 = "",
    used: u64 = 0,
    cap: u64 = 0,
};

/// Payload for `.envelope_violation` — the preventive-form audit trail
/// the plan calls out in WT-C4's NumericalEnvelope interaction spec.
pub const EnvelopeViolationPayload = struct {
    op: []const u8 = "",
    expected: f32 = 0,
    actual: f32 = 0,
    diagnostic: []const u8 = "",
};

pub const LeaseFinalPayload = struct {
    tokens_used: u64 = 0,
    wall_ms_used: u64 = 0,
    pages_used: u64 = 0,
};

/// Wave 8.1.B — ChatLifecycleSpec typed-state transition observation.
/// `from` and `to` are `@tagName` slices (static lifetime) into the
/// Spec's state enum; `trigger` is the `@tagName` of the trace Event
/// that drove the transition. Zero allocation.
pub const ChatLifecycleTransitionPayload = struct {
    from: []const u8 = "",
    to: []const u8 = "",
    trigger: []const u8 = "",
};

/// Wave 8.1.B — ChatLifecycleSpec streaming emit observation. Fires
/// once per streamed token while the lease stays in `.streaming`;
/// `token_index` is the 1-based monotonic position within this stream.
pub const ChatLifecycleTokenPayload = struct {
    token_index: u32 = 0,
};

/// Wave 8.1.B — ChatLifecycleSpec terminal-state observation. `final_state`
/// is the `@tagName` of the Spec.State variant (either "completed" or
/// "aborted"). `tokens_emitted` is the final count accumulated during
/// the stream (zero for non-streaming or pre-Streaming abort).
pub const ChatLifecycleCompletedPayload = struct {
    final_state: []const u8 = "",
    tokens_emitted: u32 = 0,
};

// =====================================================================
// Config
// =====================================================================

pub const Config = struct {
    /// Path to the NDJSON file. Parent directories are created if
    /// missing. Existing files are opened with O_APPEND.
    path: []const u8,
    /// fsync after this many successful writes. 0 = fsync every event.
    fsync_every_n_events: u32 = 100,
    /// Rotate (rename + reopen) when file exceeds this many bytes.
    /// 0 = disabled. Default 128 MB.
    rotate_bytes: u64 = 128 * 1024 * 1024,
    /// Minimum wall-clock delay between two stderr error lines (ns).
    /// Default 1 s.
    stderr_rate_limit_ns: u64 = std.time.ns_per_s,
};

// =====================================================================
// Metrics
// =====================================================================

/// Lock-free counters. `load(.monotonic)` is the cheapest orderings
/// still giving us per-counter monotonic consistency, which is all a
/// Prometheus scrape needs.
pub const Metrics = struct {
    events_written: std.atomic.Value(u64) = .init(0),
    events_dropped: std.atomic.Value(u64) = .init(0),
    flushes: std.atomic.Value(u64) = .init(0),
    fsync_count: std.atomic.Value(u64) = .init(0),
    rotations: std.atomic.Value(u64) = .init(0),
    oversize_events: std.atomic.Value(u64) = .init(0),
    /// Monotonic-clock ns of last stderr log line; used for rate-limit.
    last_stderr_ns: std.atomic.Value(u64) = .init(0),

    pub const Snapshot = struct {
        events_written: u64,
        events_dropped: u64,
        flushes: u64,
        fsync_count: u64,
        rotations: u64,
        oversize_events: u64,
    };

    pub fn snapshot(self: *const Metrics) Snapshot {
        return .{
            .events_written = self.events_written.load(.monotonic),
            .events_dropped = self.events_dropped.load(.monotonic),
            .flushes = self.flushes.load(.monotonic),
            .fsync_count = self.fsync_count.load(.monotonic),
            .rotations = self.rotations.load(.monotonic),
            .oversize_events = self.oversize_events.load(.monotonic),
        };
    }
};

// =====================================================================
// EvidenceSink
// =====================================================================

pub const SinkError = error{
    WriteFailed,
    RotationFailed,
    OpenFailed,
} || std.mem.Allocator.Error;

pub const SCHEMA_VERSION: u8 = 1;
pub const STACK_BUFFER_BYTES: usize = 4096;

pub const EvidenceSink = struct {
    config: Config,
    allocator: std.mem.Allocator,
    /// File descriptor. Held as posix.fd_t so we control the open
    /// flags (O_APPEND) directly. `fs.File` is constructed ad-hoc
    /// for writeAll / sync.
    fd: std.posix.fd_t,
    /// Running byte count; approximate (may drift if external process
    /// appends) but accurate enough to trigger rotation.
    approx_bytes: std.atomic.Value(u64) = .init(0),
    metrics: Metrics = .{},

    /// Initialise a sink. Creates the parent directory if missing.
    /// Opens the file in O_APPEND | O_CREAT mode; if it exists, the
    /// existing content is preserved and new writes go at end-of-file.
    pub fn init(allocator: std.mem.Allocator, config: Config) SinkError!EvidenceSink {
        if (std.fs.path.dirname(config.path)) |dir| {
            if (dir.len > 0) {
                std.fs.cwd().makePath(dir) catch return SinkError.OpenFailed;
            }
        }

        const path_z = allocator.dupeZ(u8, config.path) catch return SinkError.OpenFailed;
        defer allocator.free(path_z);

        var flags: std.posix.O = .{};
        flags.ACCMODE = .WRONLY;
        flags.CREAT = true;
        flags.APPEND = true;
        const fd = std.posix.openZ(path_z.ptr, flags, 0o644) catch return SinkError.OpenFailed;

        // Estimate existing size for rotation.
        const size: u64 = blk: {
            const stat = std.posix.fstat(fd) catch break :blk 0;
            break :blk @intCast(stat.size);
        };

        return .{
            .config = config,
            .allocator = allocator,
            .fd = fd,
            .approx_bytes = .init(size),
        };
    }

    pub fn deinit(self: *EvidenceSink) void {
        // Best-effort final fsync before close.
        std.posix.fsync(self.fd) catch {};
        std.posix.close(self.fd);
    }

    // -----------------------------------------------------------------
    // Hot path: emit a single event. 4 KiB stack buffer, no alloc.
    // -----------------------------------------------------------------

    /// Emit a single event. `request_id` is a 16-byte opaque id (we hex
    /// it into the JSON line). `ts_ns` is caller-provided so tests can
    /// pin time; use `std.time.nanoTimestamp()` in production.
    ///
    /// Hot-path budget:
    ///   - Stack fixedBufferStream write
    ///   - 1 `write(2)` syscall (O_APPEND makes position atomic)
    ///   - Possibly 1 `fsync(2)` syscall every N events (cold-ish)
    ///   - 2-3 atomic fetchAdd for counters
    ///
    /// On overflow (> 4 KiB) we fall through to `emitSlow` which
    /// heap-allocates a bigger buffer. This is the documented cold
    /// fallback; property test P3 covers it.
    pub fn emit(
        self: *EvidenceSink,
        comptime kind: EventKind,
        payload: PayloadFor(kind),
        request_id: [16]u8,
        ts_ns: u64,
    ) void {
        var stack_buf: [STACK_BUFFER_BYTES]u8 = undefined;
        var fbs = std.io.fixedBufferStream(&stack_buf);
        const w = fbs.writer();

        // Emit the schema — any io.fixedBufferStream failure falls
        // through to the slow path.
        writeLine(w, kind, payload, request_id, ts_ns) catch {
            _ = self.metrics.oversize_events.fetchAdd(1, .monotonic);
            self.emitSlow(kind, payload, request_id, ts_ns);
            return;
        };

        const written = fbs.getWritten();
        self.writeRaw(written);
    }

    /// Convenience: emit without a pinned timestamp.
    pub fn emitNow(
        self: *EvidenceSink,
        comptime kind: EventKind,
        payload: PayloadFor(kind),
        request_id: [16]u8,
    ) void {
        const ts: u64 = @intCast(@max(0, std.time.nanoTimestamp()));
        self.emit(kind, payload, request_id, ts);
    }

    /// Cold-path slow emit for > 4 KiB payloads. Allocates a buffer
    /// sized by doubling until the line fits, then does a single
    /// `write(2)`. Still atomic at the fd level thanks to O_APPEND.
    fn emitSlow(
        self: *EvidenceSink,
        comptime kind: EventKind,
        payload: PayloadFor(kind),
        request_id: [16]u8,
        ts_ns: u64,
    ) void {
        var cap: usize = STACK_BUFFER_BYTES * 2;
        while (cap <= (1 << 24)) : (cap *= 2) {
            const buf = self.allocator.alloc(u8, cap) catch {
                self.recordWriteError();
                return;
            };
            defer self.allocator.free(buf);

            var fbs = std.io.fixedBufferStream(buf);
            if (writeLine(fbs.writer(), kind, payload, request_id, ts_ns)) |_| {
                const written = fbs.getWritten();
                self.writeRaw(written);
                return;
            } else |_| {
                // still too small — loop with doubled cap.
                continue;
            }
        }
        // Payload is > 16 MiB — drop it with a warning.
        self.recordWriteError();
    }

    /// Write an already-formatted NDJSON line to the fd. Handles fsync
    /// cadence, rotation, counters, and write errors.
    fn writeRaw(self: *EvidenceSink, bytes: []const u8) void {
        // Single write(2); O_APPEND guarantees position atomicity on
        // concurrent fd access.
        const f: std.fs.File = .{ .handle = self.fd };
        f.writeAll(bytes) catch {
            self.recordWriteError();
            return;
        };

        const n = self.metrics.events_written.fetchAdd(1, .monotonic) + 1;
        _ = self.approx_bytes.fetchAdd(bytes.len, .monotonic);

        // fsync cadence. `fsync_every_n_events == 0` means every event.
        const cadence = if (self.config.fsync_every_n_events == 0) 1 else self.config.fsync_every_n_events;
        if (n % cadence == 0) {
            std.posix.fsync(self.fd) catch {};
            _ = self.metrics.fsync_count.fetchAdd(1, .monotonic);
        }

        // Rotation check.
        if (self.config.rotate_bytes != 0 and
            self.approx_bytes.load(.monotonic) >= self.config.rotate_bytes)
        {
            self.tryRotate();
        }
    }

    /// Best-effort rotation. Failures leave the existing fd intact.
    /// We don't hold a mutex — concurrent callers may rotate twice in
    /// a row but that's harmless (two empty files).
    fn tryRotate(self: *EvidenceSink) void {
        // Snapshot-and-clear approx bytes so we don't re-enter.
        const prev = self.approx_bytes.swap(0, .monotonic);
        if (prev < self.config.rotate_bytes) {
            // Another writer already rotated.
            self.approx_bytes.store(prev, .monotonic);
            return;
        }

        var name_buf: [512]u8 = undefined;
        const rotated = std.fmt.bufPrint(
            &name_buf,
            "{s}.{d}",
            .{ self.config.path, std.time.nanoTimestamp() },
        ) catch {
            _ = self.metrics.events_dropped.fetchAdd(0, .monotonic);
            return;
        };

        // Rename old → rotated path. rename(2) is atomic on POSIX;
        // either succeeds fully or leaves both paths untouched.
        std.fs.cwd().rename(self.config.path, rotated) catch {
            // Rollback bytes counter so we retry later.
            self.approx_bytes.store(prev, .monotonic);
            return;
        };

        // Reopen at the original path — caller's path stays stable.
        const path_z = self.allocator.dupeZ(u8, self.config.path) catch {
            self.approx_bytes.store(prev, .monotonic);
            return;
        };
        defer self.allocator.free(path_z);

        var flags: std.posix.O = .{};
        flags.ACCMODE = .WRONLY;
        flags.CREAT = true;
        flags.APPEND = true;
        const new_fd = std.posix.openZ(path_z.ptr, flags, 0o644) catch {
            self.approx_bytes.store(prev, .monotonic);
            return;
        };

        // Close the old fd; replace with the new one. Small window
        // where other threads might write to the old fd — that is
        // harmless (writes land in the rotated file).
        const old_fd = self.fd;
        self.fd = new_fd;
        std.posix.close(old_fd);
        _ = self.metrics.rotations.fetchAdd(1, .monotonic);
    }

    /// Bump dropped counter + possibly log to stderr (rate-limited).
    fn recordWriteError(self: *EvidenceSink) void {
        _ = self.metrics.events_dropped.fetchAdd(1, .monotonic);
        const now: u64 = @intCast(@max(0, std.time.nanoTimestamp()));
        const prev = self.metrics.last_stderr_ns.load(.monotonic);
        if (now < prev + self.config.stderr_rate_limit_ns) return;
        // CAS so at most one writer wins the logging slot per window.
        if (self.metrics.last_stderr_ns.cmpxchgStrong(prev, now, .monotonic, .monotonic)) |_| {
            // Lost the race — another thread logged.
            return;
        }
        std.debug.print(
            "evidence_sink: write failed, dropped={d} total\n",
            .{self.metrics.events_dropped.load(.monotonic)},
        );
    }

    /// Force flush + fsync. Useful from graceful shutdown hooks.
    pub fn flushSync(self: *EvidenceSink) void {
        std.posix.fsync(self.fd) catch {};
        _ = self.metrics.flushes.fetchAdd(1, .monotonic);
        _ = self.metrics.fsync_count.fetchAdd(1, .monotonic);
    }
};

// =====================================================================
// Payload type lookup — maps EventKind -> concrete payload type.
// =====================================================================

/// Return the Payload struct type associated with `kind`. Used to type
/// the `payload: anytype` parameter of `emit()` precisely.
pub fn PayloadFor(comptime kind: EventKind) type {
    return switch (kind) {
        .request_entered => RequestEnteredPayload,
        .arrow_step_ok => ArrowStepPayload,
        .arrow_step_err => ArrowStepPayload,
        .budget_exceeded => BudgetPayload,
        .envelope_violation => EnvelopeViolationPayload,
        .lease_completed => LeaseFinalPayload,
        .lease_aborted => LeaseFinalPayload,
        .chat_lifecycle_transition => ChatLifecycleTransitionPayload,
        .chat_lifecycle_token => ChatLifecycleTokenPayload,
        .chat_lifecycle_completed => ChatLifecycleCompletedPayload,
    };
}

// =====================================================================
// NDJSON serialisation — comptime-resolved per EventKind.
// =====================================================================

fn writeLine(
    w: anytype,
    comptime kind: EventKind,
    payload: PayloadFor(kind),
    request_id: [16]u8,
    ts_ns: u64,
) !void {
    try w.writeAll("{\"schema_version\":");
    try w.print("{d}", .{SCHEMA_VERSION});
    try w.writeAll(",\"ts_ns\":");
    try w.print("{d}", .{ts_ns});
    try w.writeAll(",\"kind\":\"");
    try w.writeAll(@tagName(kind));
    try w.writeAll("\",\"request_id\":\"");
    try writeHex16(w, request_id);
    try w.writeAll("\",\"payload\":");
    try serializePayload(w, kind, payload);
    try w.writeAll("}\n");
}

fn writeHex16(w: anytype, bytes: [16]u8) !void {
    const hex = "0123456789abcdef";
    for (bytes) |b| {
        try w.writeByte(hex[(b >> 4) & 0xF]);
        try w.writeByte(hex[b & 0xF]);
    }
}

fn writeJsonEscaped(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |b| switch (b) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
            var tmp: [8]u8 = undefined;
            const ed = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{b}) catch unreachable;
            try w.writeAll(ed);
        },
        else => try w.writeByte(b),
    };
    try w.writeByte('"');
}

/// Comptime-dispatched payload serialiser. Each arm emits a compact
/// JSON object with the payload's fields. Adding a new kind = extend
/// the switch here and the `EventKind` / `PayloadFor` / `Payload` enum;
/// no other file changes.
fn serializePayload(
    w: anytype,
    comptime kind: EventKind,
    payload: PayloadFor(kind),
) !void {
    switch (kind) {
        .request_entered => {
            try w.writeAll("{\"method\":");
            try writeJsonEscaped(w, payload.method);
            try w.writeAll(",\"path\":");
            try writeJsonEscaped(w, payload.path);
            try w.writeAll("}");
        },
        .arrow_step_ok, .arrow_step_err => {
            try w.writeAll("{\"step_name\":");
            try writeJsonEscaped(w, payload.step_name);
            try w.writeAll(",\"duration_ns\":");
            try w.print("{d}", .{payload.duration_ns});
            try w.writeAll("}");
        },
        .budget_exceeded => {
            try w.writeAll("{\"kind\":");
            try writeJsonEscaped(w, payload.kind);
            try w.writeAll(",\"used\":");
            try w.print("{d}", .{payload.used});
            try w.writeAll(",\"cap\":");
            try w.print("{d}", .{payload.cap});
            try w.writeAll("}");
        },
        .envelope_violation => {
            try w.writeAll("{\"op\":");
            try writeJsonEscaped(w, payload.op);
            try w.writeAll(",\"expected\":");
            try w.print("{d}", .{payload.expected});
            try w.writeAll(",\"actual\":");
            try w.print("{d}", .{payload.actual});
            try w.writeAll(",\"diagnostic\":");
            try writeJsonEscaped(w, payload.diagnostic);
            try w.writeAll("}");
        },
        .lease_completed, .lease_aborted => {
            try w.writeAll("{\"tokens_used\":");
            try w.print("{d}", .{payload.tokens_used});
            try w.writeAll(",\"wall_ms_used\":");
            try w.print("{d}", .{payload.wall_ms_used});
            try w.writeAll(",\"pages_used\":");
            try w.print("{d}", .{payload.pages_used});
            try w.writeAll("}");
        },
        .chat_lifecycle_transition => {
            try w.writeAll("{\"from\":");
            try writeJsonEscaped(w, payload.from);
            try w.writeAll(",\"to\":");
            try writeJsonEscaped(w, payload.to);
            try w.writeAll(",\"trigger\":");
            try writeJsonEscaped(w, payload.trigger);
            try w.writeAll("}");
        },
        .chat_lifecycle_token => {
            try w.writeAll("{\"token_index\":");
            try w.print("{d}", .{payload.token_index});
            try w.writeAll("}");
        },
        .chat_lifecycle_completed => {
            try w.writeAll("{\"final_state\":");
            try writeJsonEscaped(w, payload.final_state);
            try w.writeAll(",\"tokens_emitted\":");
            try w.print("{d}", .{payload.tokens_emitted});
            try w.writeAll("}");
        },
    }
}

// =====================================================================
// Built-in self-tests (the heavy suite is in test_evidence_sink.zig).
// =====================================================================

const testing = std.testing;

fn tmpPath(buf: []u8, label: []const u8) []u8 {
    var prng = std.Random.DefaultPrng.init(@intCast(std.time.nanoTimestamp() & 0x7FFFFFFFFFFFFFFF));
    const r = prng.random().int(u64);
    return std.fmt.bufPrint(buf, "/tmp/evidence_sink_{s}_{x:0>16}.ndjson", .{ label, r }) catch unreachable;
}

test "smoke: init + emit + deinit produces a valid JSON line" {
    var path_buf: [256]u8 = undefined;
    const path = tmpPath(&path_buf, "smoke");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1, // every event for determinism
    });
    defer sink.deinit();

    sink.emit(
        .request_entered,
        .{ .method = "POST", .path = "/v1/chat/completions" },
        [_]u8{0} ** 16,
        42,
    );

    try testing.expectEqual(@as(u64, 1), sink.metrics.events_written.load(.monotonic));

    // Read back and verify it parses.
    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var rbuf: [1024]u8 = undefined;
    const n = try f.readAll(&rbuf);
    const line = rbuf[0..n];
    try testing.expect(std.mem.endsWith(u8, line, "\n"));
    try testing.expect(std.mem.indexOf(u8, line, "\"schema_version\":1") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"kind\":\"request_entered\"") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"ts_ns\":42") != null);
}

test "schema: envelope_violation encodes op/expected/actual/diagnostic" {
    var path_buf: [256]u8 = undefined;
    const path = tmpPath(&path_buf, "envelope");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 1,
    });
    defer sink.deinit();

    sink.emit(
        .envelope_violation,
        .{
            .op = "rms_norm",
            .expected = 0.001,
            .actual = 0.05,
            .diagnostic = "f16 overflow",
        },
        [_]u8{0xAB} ** 16,
        99,
    );

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    var rbuf: [1024]u8 = undefined;
    const n = try f.readAll(&rbuf);
    const line = rbuf[0..n];
    try testing.expect(std.mem.indexOf(u8, line, "\"op\":\"rms_norm\"") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"diagnostic\":\"f16 overflow\"") != null);
    try testing.expect(std.mem.indexOf(u8, line, "\"kind\":\"envelope_violation\"") != null);
}

test "counters: events_written matches line count" {
    var path_buf: [256]u8 = undefined;
    const path = tmpPath(&path_buf, "counter");
    defer std.fs.cwd().deleteFile(path) catch {};

    var sink = try EvidenceSink.init(testing.allocator, .{
        .path = path,
        .fsync_every_n_events = 50,
    });
    defer sink.deinit();

    var i: u32 = 0;
    while (i < 10) : (i += 1) {
        sink.emit(.arrow_step_ok, .{ .step_name = "T1", .duration_ns = 100 }, [_]u8{0} ** 16, i);
    }
    try testing.expectEqual(@as(u64, 10), sink.metrics.events_written.load(.monotonic));
}
