const std = @import("std");
const onboarding_mod = @import("onboarding_shell");
const preflight_mod = @import("import_preflight");
const registry_mod = @import("kernel_registry");

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\onboarding-shell - bounded Zig-owned compiler/model onboarding shell
        \\
        \\Usage:
        \\  onboarding-shell [--json] [--include-moe] [--preflight-patterns a,b] [--custom-op] [--custom-op-spec <path>] --model <name> [--artifact <path>]
        \\
        \\Examples:
        \\  onboarding-shell --model Qwen/Qwen2.5-0.5B
        \\  onboarding-shell --model deepseek-ai/DeepSeek-V3
        \\  onboarding-shell --model Qwen/Qwen2.5-0.5B --artifact ../11_torch_export_verify/topk_variants/topk_k8_then_gather.mlir
        \\  onboarding-shell --custom-op
        \\  onboarding-shell --custom-op-spec /tmp/custom_op_spec.json
        \\  onboarding-shell --json --model Qwen/Qwen2.5-0.5B
        \\  onboarding-shell --json --model Qwen/Qwen2.5-0.5B --preflight-patterns topk,sorted_false
        \\
    , .{}) catch {};
}

fn printJsonString(writer: anytype, value: []const u8) !void {
    try writer.writeByte('"');
    for (value) |c| {
        switch (c) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            else => try writer.writeByte(c),
        }
    }
    try writer.writeByte('"');
}

fn printJsonAction(writer: anytype, action: anytype) !void {
    try writer.writeAll("{\"kind\":");
    try printJsonString(writer, action.kind);
    try writer.print(",\"priority\":{d},\"confidence_pct\":{d},\"frontier\":", .{
        action.priority,
        action.confidence_pct,
    });
    try printJsonString(writer, @tagName(action.frontier));
    try writer.writeAll(",\"reason\":");
    try printJsonString(writer, action.reason);
    try writer.writeByte('}');
}

fn printJsonPacket(writer: anytype, packet: anytype) !void {
    try writer.writeAll("{\"frontier\":");
    try printJsonString(writer, @tagName(packet.frontier));
    try writer.writeAll(",\"name\":");
    try printJsonString(writer, packet.name);
    try writer.writeAll(",\"compile_status\":");
    try printJsonString(writer, @tagName(packet.compile_status));
    try writer.writeAll(",\"import_status\":");
    try printJsonString(writer, @tagName(packet.import_status));
    try writer.writeAll(",\"runtime_status\":");
    try printJsonString(writer, @tagName(packet.runtime_status));
    try writer.writeAll(",\"compile_evidence\":");
    try printJsonString(writer, @tagName(packet.compile_evidence));
    try writer.writeAll(",\"import_evidence\":");
    try printJsonString(writer, @tagName(packet.import_evidence));
    try writer.writeAll(",\"runtime_evidence\":");
    try printJsonString(writer, @tagName(packet.runtime_evidence));
    try writer.print(
        ",\"required_kernel_count\":{d},\"available_kernel_count\":{d},\"bounded_contract_attached\":{},\"requires_router_runtime_object\":{},\"requires_process_isolation\":{}",
        .{
            packet.required_kernel_count,
            packet.available_kernel_count,
            packet.bounded_contract_attached,
            packet.requires_router_runtime_object,
            packet.requires_process_isolation,
        },
    );
    try writer.writeAll(",\"next_action\":");
    try printJsonString(writer, packet.next_action);
    try writer.writeAll(",\"dominant_risk\":");
    try printJsonString(writer, packet.dominant_risk);
    try writer.writeAll(",\"summary\":");
    try printJsonString(writer, packet.summary);
    if (packet.measured_dispatches) |value| {
        try writer.print(",\"measured_dispatches\":{d}", .{value});
    } else {
        try writer.writeAll(",\"measured_dispatches\":null");
    }
    if (packet.measured_match_rate_pct) |value| {
        try writer.print(",\"measured_match_rate_pct\":{}", .{value});
    } else {
        try writer.writeAll(",\"measured_match_rate_pct\":null");
    }
    if (packet.measured_arena_mb) |value| {
        try writer.print(",\"measured_arena_mb\":{}", .{value});
    } else {
        try writer.writeAll(",\"measured_arena_mb\":null");
    }
    if (packet.measured_total_allreduce) |value| {
        try writer.print(",\"measured_total_allreduce\":{d}", .{value});
    } else {
        try writer.writeAll(",\"measured_total_allreduce\":null");
    }
    if (packet.measured_actionable_near_miss_count) |value| {
        try writer.print(",\"measured_actionable_near_miss_count\":{d}", .{value});
    } else {
        try writer.writeAll(",\"measured_actionable_near_miss_count\":null");
    }
    if (packet.bounded_step_count) |value| {
        try writer.print(",\"bounded_step_count\":{d}", .{value});
    } else {
        try writer.writeAll(",\"bounded_step_count\":null");
    }
    try writer.writeByte('}');
}

fn printJsonArtifactInventory(writer: anytype, inventory: anytype) !void {
    try writer.writeAll("{\"path\":");
    try printJsonString(writer, inventory.path);
    try writer.writeAll(",\"format\":");
    try printJsonString(writer, @tagName(inventory.format));
    try writer.writeAll(",\"level\":");
    try printJsonString(writer, @tagName(inventory.level));
    try writer.writeAll(",\"finding\":");
    try printJsonString(writer, @tagName(inventory.finding));
    try writer.print(
        ",\"op_counts\":{{\"onnx_topk\":{d},\"onnx_gather_elements\":{d},\"onnx_scatter_elements\":{d}}}",
        .{
            inventory.op_counts.onnx_topk,
            inventory.op_counts.onnx_gather_elements,
            inventory.op_counts.onnx_scatter_elements,
        },
    );
    try writer.writeAll(",\"detected_patterns\":[");
    for (inventory.detected_patterns, 0..) |pattern, idx| {
        if (idx != 0) try writer.writeByte(',');
        try printJsonString(writer, pattern);
    }
    try writer.writeByte(']');
    try writer.print(
        ",\"topk_nodes\":{d},\"topk_sorted_false_nodes\":{d},\"gather_elements_nodes\":{d},\"scatter_elements_nodes\":{d},\"topk_sorted_false_then_gather\":{}",
        .{
            inventory.topk_nodes,
            inventory.topk_sorted_false_nodes,
            inventory.gather_elements_nodes,
            inventory.scatter_elements_nodes,
            inventory.topk_sorted_false_then_gather,
        },
    );
    try writer.writeAll(",\"summary\":");
    try printJsonString(writer, inventory.summary);
    try writer.writeAll(",\"notes\":[");
    for (inventory.notes, 0..) |note, idx| {
        if (idx != 0) try writer.writeByte(',');
        try printJsonString(writer, note);
    }
    try writer.writeAll("]}");
}

fn printJsonPatternList(writer: anytype, patterns: anytype) !void {
    try writer.writeByte('[');
    for (patterns.slice(), 0..) |pattern, idx| {
        if (idx != 0) try writer.writeByte(',');
        try printJsonString(writer, pattern);
    }
    try writer.writeByte(']');
}

fn printJsonPreflightFinding(writer: anytype, finding: anytype) !void {
    try writer.writeAll("{\"kind\":");
    try printJsonString(writer, finding.kind);
    try writer.writeAll(",\"severity\":");
    try printJsonString(writer, @tagName(finding.severity));
    try writer.writeAll(",\"matched_patterns\":[");
    for (finding.matched_patterns, 0..) |pattern, idx| {
        if (idx != 0) try writer.writeByte(',');
        try printJsonString(writer, pattern);
    }
    try writer.writeAll("],\"reason\":");
    try printJsonString(writer, finding.reason);
    try writer.writeAll(",\"fix\":");
    try printJsonString(writer, finding.fix);
    try writer.writeAll(",\"evidence_files\":[");
    for (finding.evidence_files, 0..) |path, idx| {
        if (idx != 0) try writer.writeByte(',');
        try printJsonString(writer, path);
    }
    try writer.writeAll("]}");
}

fn printJsonPreflightAction(writer: anytype, action: anytype) !void {
    try writer.writeAll("{\"kind\":");
    try printJsonString(writer, action.kind);
    try writer.print(",\"priority\":{d},\"confidence_pct\":{d},\"reason\":", .{
        action.priority,
        action.confidence_pct,
    });
    try printJsonString(writer, action.reason);
    try writer.writeByte('}');
}

fn printJsonPreflightReport(writer: anytype, report: anytype) !void {
    try writer.writeAll("{\"model_name\":");
    if (report.model_name) |name| {
        try printJsonString(writer, name);
    } else {
        try writer.writeAll("null");
    }
    try writer.writeAll(",\"inferred_patterns\":");
    try printJsonPatternList(writer, report.inferred_patterns);
    try writer.writeAll(",\"declared_patterns\":");
    try printJsonPatternList(writer, report.declared_patterns);
    try writer.writeAll(",\"effective_patterns\":");
    try printJsonPatternList(writer, report.effective_patterns);
    try writer.writeAll(",\"level\":");
    try printJsonString(writer, @tagName(report.level));
    try writer.print(",\"allow_compile\":{},\"summary\":", .{report.allow_compile});
    try printJsonString(writer, report.summary);
    try writer.writeAll(",\"findings\":[");
    for (report.findingsSlice(), 0..) |finding, idx| {
        if (idx != 0) try writer.writeByte(',');
        try printJsonPreflightFinding(writer, finding);
    }
    try writer.writeAll("],\"actions\":[");
    for (report.actionsSlice(), 0..) |action, idx| {
        if (idx != 0) try writer.writeByte(',');
        try printJsonPreflightAction(writer, action);
    }
    try writer.writeAll("],\"evidence_files\":[");
    for (report.evidence_files.slice(), 0..) |path, idx| {
        if (idx != 0) try writer.writeByte(',');
        try printJsonString(writer, path);
    }
    try writer.writeAll("]}");
}

fn printJsonReport(report: *const onboarding_mod.Report) !void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    try stdout.writeAll("{\n  \"gate\": {\"level\": ");
    try printJsonString(stdout, @tagName(report.gate.level));
    try stdout.print(", \"allow_compile\": {}, \"reason\": ", .{report.gate.allow_compile});
    try printJsonString(stdout, report.gate.reason);
    try stdout.writeAll("},\n  \"lane_hint\": ");
    if (report.lane_hint) |hint| {
        try stdout.writeAll("{\"lane\": ");
        try printJsonString(stdout, hint.lane);
        try stdout.writeAll(", \"kind\": ");
        try printJsonString(stdout, @tagName(hint.kind));
        try stdout.writeAll(", \"maturity\": ");
        try printJsonString(stdout, @tagName(hint.maturity));
        try stdout.print(", \"ordinary_compile_allowed\": {}, \"reason\": ", .{hint.ordinary_compile_allowed});
        try printJsonString(stdout, hint.reason);
        try stdout.writeAll(", \"next_action\": ");
        try printJsonString(stdout, hint.next_action);
        try stdout.writeByte('}');
    } else {
        try stdout.writeAll("null");
    }
    try stdout.writeAll(",\n  \"digest\": {");
    try stdout.print(
        "\"total_packets\": {d}, \"compile_solved\": {d}, \"compile_object_pending\": {d}, \"compile_unsolved\": {d}, \"import_solved\": {d}, \"import_object_pending\": {d}, \"import_unsolved\": {d}, \"runtime_solved\": {d}, \"runtime_object_pending\": {d}, \"runtime_unsolved\": {d}, \"highest_ready_frontier\": ",
        .{
            report.digest.total_packets,
            report.digest.compile_solved,
            report.digest.compile_object_pending,
            report.digest.compile_unsolved,
            report.digest.import_solved,
            report.digest.import_object_pending,
            report.digest.import_unsolved,
            report.digest.runtime_solved,
            report.digest.runtime_object_pending,
            report.digest.runtime_unsolved,
        },
    );
    if (report.digest.highest_ready_frontier) |frontier| {
        try printJsonString(stdout, @tagName(frontier));
    } else {
        try stdout.writeAll("null");
    }
    try stdout.writeAll("},\n  \"packets\": [");
    for (report.packetsSlice(), 0..) |packet, idx| {
        if (idx != 0) try stdout.writeAll(", ");
        try printJsonPacket(stdout, packet);
    }
    try stdout.writeAll("],\n  \"actions\": [");
    for (report.actions.slice(), 0..) |action, idx| {
        if (idx != 0) try stdout.writeAll(", ");
        try printJsonAction(stdout, action);
    }
    try stdout.writeAll("],\n  \"preflight_report\": ");
    try printJsonPreflightReport(stdout, report.preflight_report);
    try stdout.writeAll(",\n  \"artifact_inventory\": ");
    if (report.artifact_inventory) |inventory| {
        try printJsonArtifactInventory(stdout, inventory);
    } else {
        try stdout.writeAll("null");
    }
    try stdout.writeAll(",\n  \"artifact_action\": ");
    if (report.artifact_action) |action| {
        try printJsonAction(stdout, action);
    } else {
        try stdout.writeAll("null");
    }
    try stdout.writeAll(",\n  \"custom_op_report\": ");
    if (report.custom_op_report) |custom_report| {
        try stdout.writeAll("{\"spec\":{");
        try stdout.writeAll("\"name\":");
        try printJsonString(stdout, custom_report.spec.name);
        try stdout.writeAll(",\"requested_mode\":");
        try printJsonString(stdout, @tagName(custom_report.spec.requested_mode));
        try stdout.print(
            ",\"envelope\":{{\"scratch_bytes\":{d},\"latency_variance_ns\":{d},\"max_scratch_bytes\":{d},\"max_latency_variance_ns\":{d}}},\"numerics_known\":{},\"effects_known\":{},\"has_stateful_effects\":{}",
            .{
                custom_report.spec.envelope.scratch_bytes,
                custom_report.spec.envelope.latency_variance_ns,
                custom_report.spec.envelope.max_scratch_bytes,
                custom_report.spec.envelope.max_latency_variance_ns,
                custom_report.spec.numerics_known,
                custom_report.spec.effects_known,
                custom_report.spec.has_stateful_effects,
            },
        );
        try stdout.writeAll("},\"decision\":{");
        try stdout.print("\"admitted\":{},\"mode\":", .{custom_report.decision.admitted});
        if (custom_report.decision.mode) |mode| {
            try printJsonString(stdout, @tagName(mode));
        } else {
            try stdout.writeAll("null");
        }
        try stdout.writeAll(",\"reason\":");
        try printJsonString(stdout, custom_report.decision.reason);
        try stdout.writeAll("},\"actions\":[");
        for (custom_report.actionsSlice(), 0..) |action, idx| {
            if (idx != 0) try stdout.writeByte(',');
            try stdout.writeAll("{\"kind\":");
            try printJsonString(stdout, action.kind);
            try stdout.print(",\"priority\":{d},\"confidence_pct\":{d},\"reason\":", .{
                action.priority,
                action.confidence_pct,
            });
            try printJsonString(stdout, action.reason);
            try stdout.writeByte('}');
        }
        try stdout.writeAll("]}");
    } else {
        try stdout.writeAll("null");
    }
    try stdout.print(",\n  \"unknown_model\": {}\n}}\n", .{report.unknown_model});
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const args = try std.process.argsAlloc(allocator);
    var model_name: ?[]const u8 = null;
    var artifact_path: ?[]const u8 = null;
    var preflight_patterns_raw: ?[]const u8 = null;
    var custom_op_spec_path: ?[]const u8 = null;
    var include_custom_op = false;
    var include_moe = false;
    var emit_json = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help")) {
            printHelp();
            return;
        } else if (std.mem.eql(u8, arg, "--json")) {
            emit_json = true;
        } else if (std.mem.eql(u8, arg, "--model")) {
            i += 1;
            if (i >= args.len) return error.MissingModelName;
            model_name = args[i];
        } else if (std.mem.eql(u8, arg, "--artifact")) {
            i += 1;
            if (i >= args.len) return error.MissingArtifactPath;
            artifact_path = args[i];
        } else if (std.mem.eql(u8, arg, "--preflight-patterns")) {
            i += 1;
            if (i >= args.len) return error.MissingPreflightPatterns;
            preflight_patterns_raw = args[i];
        } else if (std.mem.eql(u8, arg, "--custom-op-spec")) {
            i += 1;
            if (i >= args.len) return error.MissingCustomOpSpecPath;
            custom_op_spec_path = args[i];
        } else if (std.mem.eql(u8, arg, "--include-moe")) {
            include_moe = true;
        } else if (std.mem.eql(u8, arg, "--custom-op")) {
            include_custom_op = true;
        } else {
            return error.UnexpectedArgument;
        }
    }

    if (model_name == null and !include_custom_op and custom_op_spec_path == null and artifact_path == null) {
        return error.OnboardingShellNeedsInput;
    }

    var registry = try registry_mod.loadBundled(allocator);
    defer registry.deinit();

    const declared_patterns = preflight_mod.parseDeclaredPatterns(preflight_patterns_raw);
    var report = try onboarding_mod.buildReport(
        allocator,
        registry,
        model_name,
        artifact_path,
        include_moe,
        custom_op_spec_path,
        include_custom_op,
        declared_patterns.slice(),
    );
    defer report.deinit(allocator);

    if (emit_json) {
        try printJsonReport(&report);
        return;
    }

    const stdout = std.fs.File.stdout().deprecatedWriter();
    try stdout.writeAll("Onboarding shell report\n");
    if (model_name) |name| {
        try stdout.print("  model: {s}\n", .{name});
    } else {
        try stdout.writeAll("  model: none\n");
    }
    try stdout.print(
        "  gate: {s} allow_compile={any}\n  reason: {s}\n",
        .{ @tagName(report.gate.level), report.gate.allow_compile, report.gate.reason },
    );

    if (report.lane_hint) |hint| {
        try stdout.print(
            "  lane hint: {s} kind={s} maturity={s} ordinary_compile_allowed={any}\n    next={s}\n    {s}\n",
            .{
                hint.lane,
                @tagName(hint.kind),
                @tagName(hint.maturity),
                hint.ordinary_compile_allowed,
                hint.next_action,
                hint.reason,
            },
        );
    } else {
        try stdout.writeAll("  lane hint: none\n");
    }

    try stdout.print(
        "\nDigest:\n  compile solved={d} object_pending={d} unsolved={d}\n  import solved={d} object_pending={d} unsolved={d}\n",
        .{
            report.digest.compile_solved,
            report.digest.compile_object_pending,
            report.digest.compile_unsolved,
            report.digest.import_solved,
            report.digest.import_object_pending,
            report.digest.import_unsolved,
        },
    );

    try stdout.writeAll("\nPackets:\n");
    for (report.packetsSlice()) |packet| {
        try stdout.print(
            "  {s} frontier={s} compile={s} import={s} runtime={s} next={s}\n",
            .{
                packet.name,
                @tagName(packet.frontier),
                @tagName(packet.compile_status),
                @tagName(packet.import_status),
                @tagName(packet.runtime_status),
                packet.next_action,
            },
        );
    }

    try stdout.writeAll("\nActions:\n");
    for (report.actions.slice()) |action| {
        try stdout.print(
            "  [{d}] {s} frontier={s} confidence={d}%\n    {s}\n",
            .{
                action.priority,
                action.kind,
                @tagName(action.frontier),
                action.confidence_pct,
                action.reason,
            },
        );
    }

    try stdout.print(
        "\nPreflight:\n  level={s} allow_compile={any}\n  {s}\n",
        .{
            @tagName(report.preflight_report.level),
            report.preflight_report.allow_compile,
            report.preflight_report.summary,
        },
    );

    if (report.artifact_inventory) |inventory| {
        try stdout.print(
            "\nArtifact:\n  level={s} finding={s}\n  summary={s}\n",
            .{ @tagName(inventory.level), @tagName(inventory.finding), inventory.summary },
        );
    }
}
