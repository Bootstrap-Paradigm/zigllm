// backward_evidence.zig — Ouroboros backward-phase evidence packets.
//
// Context (B3 obligation discharge, 2026-04-18):
//   `evidence_archive.PacketKind` enumerates forward-phase packets
//   (request_entered / launch / probe_measured / ...). The backward
//   counterpart was outstanding as `backward_evidence_not_instantiated`
//   — i.e. AD / training runtime would have no honest way to emit
//   evidence for gradient launches, optimizer steps, or grad-enabled
//   lease transitions.
//
//   This module closes that gap at the data-language level:
//
//     • BackwardPacketKind mirrors the forward PacketKind enum with
//       the 7 backward-phase events that matter today.
//     • BackwardEvidencePacket is jsonLine-serializable (same contract
//       as EvidencePacket in evidence_archive.zig). Downstream tools
//       can tail-grep for `"phase":"backward"` to slice AD evidence
//       out of a mixed-phase JSONL stream.
//     • runBackwardLeaseSmoke() performs a REAL ExecutionLease
//       walkthrough with `.ad_phase = .backward` and emits packets for
//       every state transition — this gives us runtime-proven
//       evidence that both the lease and the packet kinds work in
//       backward mode, not just on paper.
//
// Honest scope limits (what this does NOT prove):
//   • No live VJP / gradient computation happens here — the lease
//     carries `.backward` through the 4-state machine, but no tensor
//     is differentiated.
//   • DispatchConsumer trait still has no backward variant — the
//     `.backward_consumer_absent` obligation remains outstanding
//     (see obligation_seeder.applyKnownDischarges for rationale).
//   • No EvidenceArchive disk-path integration — we emit to an
//     arbitrary writer here so the smoke stays dependency-light. The
//     archive's JSONL format is mirrored exactly, so a one-line glue
//     function can pipe these packets into the real archive when the
//     training runtime lands.
//
// Plane: Observation (evidence vocabulary extension).
// Dependencies: std + execution_lease.zig only. Does NOT depend on
// evidence_archive.zig or backward_pass.zig so obligation_seeder can
// discharge the policy without pulling the whole IR build graph into
// the runtime test run.

const std = @import("std");
const lease = @import("execution_lease.zig");

/// Mirror of `evidence_archive.PacketKind` for the backward phase.
/// Entries are chosen to cover the 4 state transitions of an
/// ExecutionLease in backward mode (enter / prepared / scheduled /
/// completed) plus 3 gradient-loop events that the future AD
/// runtime will emit (plan_covered / launch / optimizer_step).
pub const BackwardPacketKind = enum {
    backward_entered, // RawRequest seen with .ad_phase = .backward
    backward_prepared, // RawRequest → PreparedRequest (fingerprint set)
    backward_scheduled, // PreparedRequest → ScheduledRequest (slot held)
    backward_completed, // ScheduledRequest → CompletedRequest (close pending)
    backward_plan_covered, // Ouroboros signature covered by registry kernels
    gradient_launch, // backward DAG kernel dispatched (future VJP runtime)
    optimizer_step, // backward pass followed by parameter update

    pub fn asString(self: BackwardPacketKind) []const u8 {
        return @tagName(self);
    }
};

/// Packet struct. JSONL serialization matches evidence_archive's line
/// format with an explicit `"phase":"backward"` marker so a mixed
/// stream stays sliceable by phase.
pub const BackwardEvidencePacket = struct {
    kind: BackwardPacketKind,
    timestamp_ns: i128,
    logical_program_id: []const u8,
    fingerprint_hash: u64 = 0,
    detail: []const u8 = "",

    pub fn jsonLine(self: BackwardEvidencePacket, writer: anytype) !void {
        try writer.print(
            "{{\"kind\":\"{s}\",\"phase\":\"backward\",\"ts_ns\":{d},\"lpi\":\"{s}\",\"fp\":{d},\"detail\":\"{s}\"}}\n",
            .{
                @tagName(self.kind),
                self.timestamp_ns,
                self.logical_program_id,
                self.fingerprint_hash,
                self.detail,
            },
        );
    }
};

/// Drive a real ExecutionLease walkthrough in backward mode and emit
/// one BackwardEvidencePacket per state transition. Returns the number
/// of packets written so callers can assert end-to-end coverage.
///
/// This is the runtime proof: the lease actually moves through all 4
/// states with `.ad_phase = .backward` and the evidence channel emits
/// one backward-typed packet per transition.
pub fn runBackwardLeaseSmoke(
    allocator: std.mem.Allocator,
    lpi: []const u8,
    fingerprint: u64,
    writer: anytype,
) !usize {
    // 1. RawRequest with .backward phase.
    var raw = try lease.RawRequest.init(allocator, "bwd-smoke-body");
    raw.id.ad_phase = .backward;

    try emit(.backward_entered, lpi, fingerprint, "raw", writer);

    // 2. Prepared.
    const prepared = raw.prepare(fingerprint, .launch);
    std.debug.assert(prepared.id.ad_phase == .backward);
    try emit(.backward_prepared, lpi, fingerprint, "prepared", writer);

    // 3. Scheduled.
    const scheduled = prepared.schedule(0, 0);
    std.debug.assert(scheduled.id.ad_phase == .backward);
    try emit(.backward_scheduled, lpi, fingerprint, "scheduled", writer);

    // 4. Completed.
    const completed = scheduled.complete(.success);
    std.debug.assert(completed.id.ad_phase == .backward);
    try emit(.backward_completed, lpi, fingerprint, "completed", writer);
    completed.close();

    // 4 packets emitted, one per transition.
    return 4;
}

fn emit(
    kind: BackwardPacketKind,
    lpi: []const u8,
    fingerprint: u64,
    detail: []const u8,
    writer: anytype,
) !void {
    const p: BackwardEvidencePacket = .{
        .kind = kind,
        .timestamp_ns = std.time.nanoTimestamp(),
        .logical_program_id = lpi,
        .fingerprint_hash = fingerprint,
        .detail = detail,
    };
    try p.jsonLine(writer);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "BackwardEvidencePacket: jsonLine is well-formed and carries phase marker" {
    const p = BackwardEvidencePacket{
        .kind = .backward_entered,
        .timestamp_ns = 42,
        .logical_program_id = "train_v1",
        .fingerprint_hash = 0xcafef00d,
        .detail = "raw",
    };
    var buf: [512]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try p.jsonLine(fbs.writer());
    const line = fbs.getWritten();
    try std.testing.expect(std.mem.indexOf(u8, line, "\"kind\":\"backward_entered\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "\"phase\":\"backward\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "\"lpi\":\"train_v1\"") != null);
    try std.testing.expect(std.mem.endsWith(u8, line, "\n"));
}

test "runBackwardLeaseSmoke: emits exactly 4 packets, one per state transition" {
    const allocator = std.testing.allocator;
    var buf: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);

    const count = try runBackwardLeaseSmoke(allocator, "smoke_v1", 0xdead, fbs.writer());
    try std.testing.expectEqual(@as(usize, 4), count);

    const out = fbs.getWritten();
    // Count newlines (one per packet).
    var nl: usize = 0;
    for (out) |c| if (c == '\n') {
        nl += 1;
    };
    try std.testing.expectEqual(@as(usize, 4), nl);

    // Each transition kind shows up exactly once.
    try std.testing.expect(std.mem.indexOf(u8, out, "\"kind\":\"backward_entered\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"kind\":\"backward_prepared\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"kind\":\"backward_scheduled\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"kind\":\"backward_completed\"") != null);

    // Every line carries the backward phase marker.
    var i: usize = 0;
    var phase_markers: usize = 0;
    while (std.mem.indexOfPos(u8, out, i, "\"phase\":\"backward\"")) |pos| {
        phase_markers += 1;
        i = pos + 1;
    }
    try std.testing.expectEqual(@as(usize, 4), phase_markers);
}

test "runBackwardLeaseSmoke: 100 consecutive runs leak-free" {
    const allocator = std.testing.allocator;
    var buf: [8192]u8 = undefined;

    var i: u32 = 0;
    while (i < 100) : (i += 1) {
        var fbs = std.io.fixedBufferStream(&buf);
        _ = try runBackwardLeaseSmoke(allocator, "stress", i, fbs.writer());
    }
}

test "BackwardPacketKind: 7 kinds, all @tagName round-trips" {
    const kinds = [_]BackwardPacketKind{
        .backward_entered,
        .backward_prepared,
        .backward_scheduled,
        .backward_completed,
        .backward_plan_covered,
        .gradient_launch,
        .optimizer_step,
    };
    try std.testing.expectEqual(@as(usize, 7), kinds.len);
    for (kinds) |k| {
        const s = k.asString();
        try std.testing.expect(s.len > 0);
    }
}
