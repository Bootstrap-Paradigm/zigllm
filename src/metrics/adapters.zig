// adapters.zig — plain-data constructors for Metric records.
//
// Design stance:
//
//   This file does NOT import from src/runtime/ or src/tools/. Each
//   adapter takes the *already-extracted scalar state* (integers, enum
//   name strings) and produces a fixed-size array of `Metric` records.
//
//   The caller pattern is:
//
//       const gate_m = adapters.metricsForConcurrencyGate(.{
//           .in_flight = my_gate.inFlight(),
//           .max_concurrent = my_gate.max_concurrent,
//       });
//       for (&gate_m) |m| try registry.publish(m);
//
//   This keeps the import graph a DAG: subsystem → (caller glue) → metrics.
//   If we pulled `*ConcurrencyGate` in here we'd create a circular
//   import path between metrics and retrieval/runtime that serves no
//   purpose — this layer is cosmetic, naming only.
//
//   Metric-name strings are STATIC (string literals), so their lifetime
//   is the binary. Enum-label strings for labelled_enum metrics are
//   passed in by the caller — caller owns lifetime.

const std = @import("std");
const m = @import("metrics.zig");

// ---------------------------------------------------------------------------
// ConcurrencyGate — in-flight / capacity gauges.
// ---------------------------------------------------------------------------

pub const ConcurrencyGateSnapshot = struct {
    in_flight: u32,
    max_concurrent: u32,
};

pub fn metricsForConcurrencyGate(snap: ConcurrencyGateSnapshot) [2]m.Metric {
    return .{
        .{
            .name = "zigllm_embed_in_flight",
            .help = "Embedding requests currently admitted by the ConcurrencyGate",
            .kind = .gauge,
            .value = .{ .scalar_u64 = snap.in_flight },
        },
        .{
            .name = "zigllm_embed_max_concurrent",
            .help = "ConcurrencyGate capacity (upper bound on in-flight)",
            .kind = .gauge,
            .value = .{ .scalar_u64 = snap.max_concurrent },
        },
    };
}

// ---------------------------------------------------------------------------
// Closure-Ladder state — meet_over_all categorical gauge + obligation count.
// ---------------------------------------------------------------------------

pub const LadderStateSnapshot = struct {
    /// The meet_over_all ClosureLevel rendered to its canonical string
    /// form (e.g. "absent" / "declared_w_obligations" / "ordinary_live" /
    /// "object" / "artifact" / "runtime"). Caller computes via
    /// `ClosureLevel.asString()`; we don't import the enum.
    meet_state: []const u8,
    /// Total obligations in the seeded registry.
    obligation_count: u32,
    /// Of those, how many are discharged.
    discharged_count: u32,
};

pub fn metricsForLadderState(snap: LadderStateSnapshot) [3]m.Metric {
    return .{
        .{
            .name = "zigllm_ladder_meet",
            .help = "Closure-Ladder meet_over_all (greatest lower bound over all obligations)",
            .kind = .info,
            .value = .{ .labelled_enum = snap.meet_state },
        },
        .{
            .name = "zigllm_ladder_obligations_total",
            .help = "Total obligations seeded into the registry",
            .kind = .gauge,
            .value = .{ .scalar_u64 = snap.obligation_count },
        },
        .{
            .name = "zigllm_ladder_obligations_discharged",
            .help = "Discharged obligations (bearer has reached its expected_closure)",
            .kind = .gauge,
            .value = .{ .scalar_u64 = snap.discharged_count },
        },
    };
}

// ---------------------------------------------------------------------------
// Boot-diagnostic state — each Policy-plane object's runtime touch count.
// ---------------------------------------------------------------------------

pub const BootDiagSnapshot = struct {
    program_state_table_created: bool,
    host_shell_decisions_made: u32,
    evidence_packets_written: u32,
    probes_observed: u32,
};

pub fn metricsForBootDiag(snap: BootDiagSnapshot) [4]m.Metric {
    return .{
        .{
            .name = "zigllm_boot_program_state_table_created",
            .help = "1 if ProgramStateTable was successfully constructed at boot",
            .kind = .info,
            .value = .{ .scalar_u64 = if (snap.program_state_table_created) 1 else 0 },
        },
        .{
            .name = "zigllm_boot_host_shell_decisions",
            .help = "Count of decideRequestPath calls fired during boot diagnostic",
            .kind = .counter,
            .value = .{ .scalar_u64 = snap.host_shell_decisions_made },
        },
        .{
            .name = "zigllm_boot_evidence_packets",
            .help = "Evidence packets written during boot diagnostic",
            .kind = .counter,
            .value = .{ .scalar_u64 = snap.evidence_packets_written },
        },
        .{
            .name = "zigllm_boot_probes_observed",
            .help = "Probe state machine transitions observed during boot diagnostic",
            .kind = .counter,
            .value = .{ .scalar_u64 = snap.probes_observed },
        },
    };
}

// ===========================================================================
// Tests
// ===========================================================================

const testing = std.testing;

test "metricsForConcurrencyGate: 2 metrics with correct names + values" {
    const ms = metricsForConcurrencyGate(.{ .in_flight = 3, .max_concurrent = 8 });
    try testing.expectEqual(@as(usize, 2), ms.len);
    try testing.expectEqualStrings("zigllm_embed_in_flight", ms[0].name);
    try testing.expectEqual(@as(u64, 3), ms[0].value.scalar_u64);
    try testing.expectEqualStrings("zigllm_embed_max_concurrent", ms[1].name);
    try testing.expectEqual(@as(u64, 8), ms[1].value.scalar_u64);
}

test "metricsForLadderState: 3 metrics, meet rendered as labelled_enum" {
    const ms = metricsForLadderState(.{
        .meet_state = "runtime",
        .obligation_count = 42,
        .discharged_count = 35,
    });
    try testing.expectEqual(@as(usize, 3), ms.len);
    try testing.expectEqualStrings("zigllm_ladder_meet", ms[0].name);
    try testing.expectEqualStrings("runtime", ms[0].value.labelled_enum);
    try testing.expectEqual(@as(u64, 42), ms[1].value.scalar_u64);
    try testing.expectEqual(@as(u64, 35), ms[2].value.scalar_u64);
}

test "metricsForBootDiag: 4 metrics, bool field becomes 0/1 gauge" {
    const ms_ok = metricsForBootDiag(.{
        .program_state_table_created = true,
        .host_shell_decisions_made = 1,
        .evidence_packets_written = 1,
        .probes_observed = 1,
    });
    try testing.expectEqual(@as(usize, 4), ms_ok.len);
    try testing.expectEqual(@as(u64, 1), ms_ok[0].value.scalar_u64);

    const ms_bad = metricsForBootDiag(.{
        .program_state_table_created = false,
        .host_shell_decisions_made = 0,
        .evidence_packets_written = 0,
        .probes_observed = 0,
    });
    try testing.expectEqual(@as(u64, 0), ms_bad[0].value.scalar_u64);
}

test "adapter output is registry-compatible: full publish round-trip" {
    var reg = m.MetricsRegistry.init(testing.allocator);
    defer reg.deinit();

    const gate_m = metricsForConcurrencyGate(.{ .in_flight = 2, .max_concurrent = 4 });
    for (&gate_m) |mm| try reg.publish(mm);

    const ladder_m = metricsForLadderState(.{
        .meet_state = "ordinary_live",
        .obligation_count = 10,
        .discharged_count = 7,
    });
    for (&ladder_m) |mm| try reg.publish(mm);

    const boot_m = metricsForBootDiag(.{
        .program_state_table_created = true,
        .host_shell_decisions_made = 1,
        .evidence_packets_written = 1,
        .probes_observed = 2,
    });
    for (&boot_m) |mm| try reg.publish(mm);

    // 2 + 3 + 4 = 9 total.
    try testing.expectEqual(@as(usize, 9), reg.list().len);

    // Renderable without error.
    var buf = std.ArrayList(u8){};
    defer buf.deinit(testing.allocator);
    try reg.renderPrometheus(buf.writer(testing.allocator));
    try testing.expect(std.mem.indexOf(u8, buf.items, "zigllm_embed_in_flight 2\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf.items, "zigllm_ladder_meet{state=\"ordinary_live\"} 1\n") != null);
    try testing.expect(std.mem.indexOf(u8, buf.items, "zigllm_boot_probes_observed 2\n") != null);
}
