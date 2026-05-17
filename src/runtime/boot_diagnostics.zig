// boot_diagnostics.zig — M2/M4 · single-shot startup diagnostic.
//
// Contract: exercise every "Policy plane" runtime object at least
// once during serve boot so the objects go from "compile truth" to
// "runtime proven to fire". Not wired into the request hot path —
// that is a bigger refactor (plan v4.2 M2 Phase 2-d serve wiring).
//
// This module discharges at *startup-runtime* level:
//   • program_state_table_uninstantiated — we create a ProgramStateTable
//   • host_shell_unlive                  — we call decideRequestPath once
//   • evidence_not_written               — we append a "serve_started" packet
//   • probe_inert                        — we kick the probe state machine once
//
// Not full ordinary-live, but real end-to-end touches of each object.
// The output is a BootReport the caller (serve.run) can log / expose
// via /metrics.
//
// Plane: Policy (boundary / startup). Read-only to Control path.

const std = @import("std");
const pst_mod = @import("program_state_table.zig");
const host_shell = @import("../host_shell.zig");
const host_shell_spine = @import("../host_shell_spine.zig");
const admission_spine = @import("../admission_spine.zig");
const decision_mod = @import("../kernel_decision_plan.zig");
const bucket = @import("bucket_runtime.zig");
const evidence_archive = @import("evidence_archive.zig");
const binding_mod = @import("execution_binding.zig");
const bridge = @import("execution_binding_bridge.zig");
const dc = @import("dispatch_consumer.zig");
const consumers = @import("consumers.zig");

pub const BootReport = struct {
    program_state_table_created: bool = false,
    host_shell_decisions_made: u32 = 0,
    kernel_decision_plans_built: u32 = 0,
    dispatch_consumers_validated: u32 = 0,
    live_consumer_executions: u32 = 0,
    evidence_packets_written: u32 = 0,
    probes_observed: u32 = 0,
    last_plan_state: ?decision_mod.DecisionState = null,
    last_truth_class: ?dc.TruthClass = null,
    /// Any error captured during the diagnostic. Non-fatal — caller
    /// logs and proceeds with normal serve boot.
    first_error: ?anyerror = null,
};

pub const BootConfig = struct {
    /// Use this logical-program id for the smoke probe. Matches the
    /// model's lpid in ordinary serve.
    logical_program_id: []const u8 = "boot_smoke",
    /// Root dir for evidence archive. Usually `~/.zigllm/evidence`.
    /// Caller supplies — we keep this module filesystem-agnostic.
    evidence_root: []const u8 = "/tmp/zigllm_boot_evidence",
    /// Backend tag passed to host_shell.
    backend_tag: []const u8 = "metal-m1max",
};

/// Run the boot diagnostic once and return a BootReport. Allocator is
/// caller-owned — nothing leaks between calls.
pub fn runBootDiagnostic(
    allocator: std.mem.Allocator,
    config: BootConfig,
) BootReport {
    var report = BootReport{};

    // 1. Construct ProgramStateTable + a ProgramState entry for the
    //    bootstrap program id. This is `program_state_table_uninstantiated`
    //    runtime proof.
    var pst_table = pst_mod.ProgramStateTable.init(allocator);
    defer pst_table.deinit();
    report.program_state_table_created = true;

    // Construct a ProgramState with a minimal bucket runtime.
    // Bucket set covers the decode smoke shape exactly; real serve would
    // seed a larger set from the model config.
    const bucket_set = [_]bucket.Shape{
        .{ .batch = 1, .seq = 256 },
    };
    const ps = pst_table.getOrCreate(config.logical_program_id, &bucket_set) catch |e| {
        report.first_error = e;
        return report;
    };

    // 2. Fire host_shell_spine.decideAndPlan once against the bootstrap
    //    ProgramState. This keeps the boot proof aligned with the
    //    compiler-owned KernelDecisionPlan seam.
    const fp: host_shell.RequestFingerprint = .{
        .logical_program_id = config.logical_program_id,
        .model_hash = 0,
        .quant_layout = 0, // 0 = generic / unspecified
        .prefix_hash = 0,
        .kv_layout = 0,
        .shape = .{ .batch = 1, .seq = 128 },
        .effect_hint = .plain,
    };
    var probe_budget: u8 = 2;
    var cold_result = host_shell_spine.decideAndPlan(
        ps,
        fp,
        .{ .backend_tag = config.backend_tag },
        &probe_budget,
        allocator,
    ) catch |err| {
        report.first_error = err;
        return report;
    };
    defer cold_result.deinit();
    report.host_shell_decisions_made = 1;
    report.kernel_decision_plans_built = 1;
    report.last_plan_state = cold_result.plan.state();
    // probe_budget changed from 2 → ≤2 if a probe was enqueued.
    // That's our `probe_inert` discharge evidence.
    report.probes_observed = 2 - @as(u32, probe_budget);

    // 3. Exercise the ordinary-dense admission -> decision -> dispatch
    //    bridge once with a live llama.cpp consumer stub.
    var live_consumer = consumers.LlamaCppConsumer.init(testLiveExec);
    var registry = dc.ConsumerRegistry.init(allocator);
    defer registry.deinit();
    registry.register(live_consumer.consumer()) catch |e| {
        if (report.first_error == null) report.first_error = e;
        return report;
    };

    var admission_result = admission_spine.decideFrontDoor(allocator, .{
        .logical_program_id = config.logical_program_id,
        .route = .{},
        .facts = .{
            .has_token_ids = true,
            .token_count = 8,
        },
        .bucket = .{
            .request_batch = 1,
            .request_seq = 8,
            .bucket_batch = 1,
            .bucket_seq = 256,
            .exact = false,
        },
        .fingerprint_hash = fp.stableHash(),
        .candidates = &.{
            .{
                .binding = binding_mod.ExecutionBinding{
                    .kernel_name = "flash_attention_fused",
                    .backend = config.backend_tag,
                    .consumer = "llamacpp",
                },
            },
        },
    }) catch |e| {
        if (report.first_error == null) report.first_error = e;
        return report;
    };
    defer admission_result.deinit();
    report.kernel_decision_plans_built += 1;
    report.last_plan_state = admission_result.plan.state();

    const bound = bridge.bindSelectedExecution(&registry, &admission_result.plan, null) catch |e| {
        if (report.first_error == null) report.first_error = e;
        return report;
    };
    report.dispatch_consumers_validated = 1;
    report.last_truth_class = bound.truth_class;
    _ = bound.execute() catch |e| {
        if (report.first_error == null) report.first_error = e;
        return report;
    };
    report.live_consumer_executions = 1;

    // 4. Write a "serve_started" evidence packet. This is
    //    `evidence_not_written` runtime proof.
    var archive = evidence_archive.EvidenceArchive.init(
        allocator,
        config.evidence_root,
    ) catch |e| {
        if (report.first_error == null) report.first_error = e;
        return report;
    };
    defer archive.deinit();

    const detail = std.fmt.allocPrint(
        allocator,
        "serve_started: host_plan={s} admission_plan={s} truth_class={s} probes={d}",
        .{
            @tagName(cold_result.plan.state()),
            @tagName(admission_result.plan.state()),
            if (report.last_truth_class) |truth| truth.asString() else "none",
            report.probes_observed,
        },
    ) catch "serve_started: boot_diagnostic fired shared constitution once";
    defer if (detail.ptr != "serve_started: boot_diagnostic fired shared constitution once".ptr) allocator.free(detail);

    const packet: evidence_archive.EvidencePacket = .{
        .kind = .launch,
        .timestamp_ns = @intCast(std.time.nanoTimestamp()),
        .logical_program_id = config.logical_program_id,
        .fingerprint_hash = fp.stableHash(),
        .detail = detail,
    };
    archive.append(packet, 0) catch |e| {
        if (report.first_error == null) report.first_error = e;
        return report;
    };
    report.evidence_packets_written = 1;

    return report;
}

/// Pretty-print the report for `/metrics/boot` / log output.
pub fn writeHuman(report: BootReport, writer: anytype) !void {
    try writer.print("[boot_diagnostic]\n", .{});
    try writer.print("  program_state_table: {s}\n", .{if (report.program_state_table_created) "created" else "FAILED"});
    try writer.print("  host_shell decisions: {d}\n", .{report.host_shell_decisions_made});
    try writer.print("  kernel_decision_plans: {d}\n", .{report.kernel_decision_plans_built});
    try writer.print("  dispatch validations:  {d}\n", .{report.dispatch_consumers_validated});
    try writer.print("  live executions:       {d}\n", .{report.live_consumer_executions});
    try writer.print("  evidence packets:     {d}\n", .{report.evidence_packets_written});
    try writer.print("  probes observed:      {d}\n", .{report.probes_observed});
    if (report.last_plan_state) |state| {
        try writer.print("  last plan state:      {s}\n", .{@tagName(state)});
    }
    if (report.last_truth_class) |truth| {
        try writer.print("  last truth class:     {s}\n", .{truth.asString()});
    }
    if (report.first_error) |err| {
        try writer.print("  error: {any}\n", .{err});
    }
}

// ---------------------------------------------------------------------------
// Additive JSON I/O — supports the `zigllm-boot-diag-diff` CI tool (Tier A5).
// Format intentionally flat + stable: adding fields is safe, renaming/removing
// is a breaking change. `schema_version` guards the reader.
// ---------------------------------------------------------------------------

pub const SCHEMA_VERSION: u32 = 1;

/// Parsed mirror of BootReport used by the diff tool. `first_error` is a
/// best-effort stringified `anyerror`; the reader stores whatever string the
/// writer emitted, without re-projecting to the `anyerror` set.
pub const ParsedReport = struct {
    schema_version: u32 = SCHEMA_VERSION,
    program_state_table_created: bool = false,
    host_shell_decisions_made: u32 = 0,
    evidence_packets_written: u32 = 0,
    probes_observed: u32 = 0,
    first_error: ?[]const u8 = null,
};

/// Serialize a BootReport to flat JSON. Emits `"first_error": null` when the
/// report is error-free so downstream tooling can distinguish "never ran" from
/// "ran clean".
pub fn writeReportJson(report: BootReport, writer: anytype) !void {
    try writer.print(
        "{{\"schema_version\":{d},\"program_state_table_created\":{s},\"host_shell_decisions_made\":{d},\"evidence_packets_written\":{d},\"probes_observed\":{d},\"first_error\":",
        .{
            SCHEMA_VERSION,
            if (report.program_state_table_created) "true" else "false",
            report.host_shell_decisions_made,
            report.evidence_packets_written,
            report.probes_observed,
        },
    );
    if (report.first_error) |err| {
        try writer.print("\"{s}\"}}\n", .{@errorName(err)});
    } else {
        try writer.writeAll("null}\n");
    }
}

/// Parse a boot-diagnostic JSON blob produced by `writeReportJson`. Returned
/// string (if any) is owned by `allocator`. Caller frees via
/// `freeParsed(allocator, parsed)`.
///
/// We use `std.json.parseFromSlice` on an anonymous struct so reader validation
/// is compiler-checked and unknown fields are ignored (forward-compat).
pub fn parseReportJson(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) !ParsedReport {
    const Intermediate = struct {
        schema_version: u32 = SCHEMA_VERSION,
        program_state_table_created: bool = false,
        host_shell_decisions_made: u32 = 0,
        evidence_packets_written: u32 = 0,
        probes_observed: u32 = 0,
        first_error: ?[]const u8 = null,
    };
    const parsed = try std.json.parseFromSlice(
        Intermediate,
        allocator,
        bytes,
        .{ .ignore_unknown_fields = true, .allocate = .alloc_always },
    );
    defer parsed.deinit();

    // Dup fields so the caller's lifetime is independent of the
    // arena parseFromSlice allocated.
    const err_copy = if (parsed.value.first_error) |s| try allocator.dupe(u8, s) else null;
    return .{
        .schema_version = parsed.value.schema_version,
        .program_state_table_created = parsed.value.program_state_table_created,
        .host_shell_decisions_made = parsed.value.host_shell_decisions_made,
        .evidence_packets_written = parsed.value.evidence_packets_written,
        .probes_observed = parsed.value.probes_observed,
        .first_error = err_copy,
    };
}

pub fn freeParsed(allocator: std.mem.Allocator, p: ParsedReport) void {
    if (p.first_error) |s| allocator.free(s);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "runBootDiagnostic: creates PST, fires host_shell, writes evidence" {
    const allocator = std.testing.allocator;
    // Use a unique tmp dir so parallel tests don't race.
    const tmp_dir = "/tmp/zigllm_boot_diag_test_a";
    defer std.fs.cwd().deleteTree(tmp_dir) catch {};

    const report = runBootDiagnostic(allocator, .{
        .logical_program_id = "unit_test_lpid",
        .evidence_root = tmp_dir,
    });

    try std.testing.expect(report.program_state_table_created);
    try std.testing.expectEqual(@as(u32, 1), report.host_shell_decisions_made);
    try std.testing.expectEqual(@as(u32, 2), report.kernel_decision_plans_built);
    try std.testing.expectEqual(@as(u32, 1), report.dispatch_consumers_validated);
    try std.testing.expectEqual(@as(u32, 1), report.live_consumer_executions);
    try std.testing.expectEqual(@as(u32, 1), report.evidence_packets_written);
    // probes_observed may be 0 (cache hit, no new probe needed) or
    // 1-2 (new probe enqueued). Both are valid for a bootstrap PST
    // with an empty probe table — most likely new probes enqueued.
    try std.testing.expect(report.probes_observed <= 2);
    try std.testing.expectEqual(decision_mod.DecisionState.selected, report.last_plan_state.?);
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, report.last_truth_class.?);
}

test "runBootDiagnostic: first_error is null on happy path" {
    const allocator = std.testing.allocator;
    const tmp_dir = "/tmp/zigllm_boot_diag_test_b";
    defer std.fs.cwd().deleteTree(tmp_dir) catch {};

    const report = runBootDiagnostic(allocator, .{
        .logical_program_id = "happy_path",
        .evidence_root = tmp_dir,
    });
    try std.testing.expectEqual(@as(?anyerror, null), report.first_error);
}

test "writeReportJson/parseReportJson: round-trips happy path" {
    const allocator = std.testing.allocator;
    const r: BootReport = .{
        .program_state_table_created = true,
        .host_shell_decisions_made = 1,
        .evidence_packets_written = 2,
        .probes_observed = 1,
        .first_error = null,
    };
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(allocator);
    try writeReportJson(r, buf.writer(allocator));

    const parsed = try parseReportJson(allocator, buf.items);
    defer freeParsed(allocator, parsed);

    try std.testing.expectEqual(SCHEMA_VERSION, parsed.schema_version);
    try std.testing.expect(parsed.program_state_table_created);
    try std.testing.expectEqual(@as(u32, 1), parsed.host_shell_decisions_made);
    try std.testing.expectEqual(@as(u32, 2), parsed.evidence_packets_written);
    try std.testing.expectEqual(@as(u32, 1), parsed.probes_observed);
    try std.testing.expectEqual(@as(?[]const u8, null), parsed.first_error);
}

test "writeReportJson: serializes first_error by name when set" {
    const allocator = std.testing.allocator;
    const r: BootReport = .{
        .program_state_table_created = false,
        .first_error = error.OutOfMemory,
    };
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(allocator);
    try writeReportJson(r, buf.writer(allocator));

    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"first_error\":\"OutOfMemory\"") != null);

    const parsed = try parseReportJson(allocator, buf.items);
    defer freeParsed(allocator, parsed);
    try std.testing.expect(parsed.first_error != null);
    try std.testing.expectEqualStrings("OutOfMemory", parsed.first_error.?);
}

test "writeHuman: produces readable output" {
    const allocator = std.testing.allocator;
    const tmp_dir = "/tmp/zigllm_boot_diag_test_c";
    defer std.fs.cwd().deleteTree(tmp_dir) catch {};

    const report = runBootDiagnostic(allocator, .{
        .logical_program_id = "readable_test",
        .evidence_root = tmp_dir,
    });

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(allocator);
    try writeHuman(report, buf.writer(allocator));

    try std.testing.expect(std.mem.indexOf(u8, buf.items, "boot_diagnostic") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "program_state_table") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "kernel_decision_plans") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "last truth class") != null);
}

fn testLiveExec(plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
    _ = plan;
    return .{ .live = .{ .tokens_emitted = 1 } };
}
