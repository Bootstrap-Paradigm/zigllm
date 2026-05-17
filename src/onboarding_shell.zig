const std = @import("std");
const intake_mod = @import("intake_substrate");
const artifact_mod = @import("artifact_preflight");
const custom_mod = @import("custom_op_intake_admission");
const preflight_mod = @import("import_preflight");
const registry_mod = @import("kernel_registry");

pub const GateLevel = enum {
    green,
    amber,
    red,
};

pub const Gate = struct {
    level: GateLevel,
    allow_compile: bool,
    reason: []const u8,
};

pub const LaneKind = enum {
    dense_mainline,
    moe_bounded_lane,
    custom_op_bounded_lane,
};

pub const LaneHint = struct {
    lane: []const u8,
    kind: LaneKind,
    maturity: intake_mod.ClosureStatus,
    ordinary_compile_allowed: bool,
    reason: []const u8,
    next_action: []const u8,
};

pub const Report = struct {
    packets: [3]intake_mod.Packet,
    packet_len: usize,
    digest: intake_mod.Digest,
    actions: intake_mod.ActionList,
    gate: Gate,
    lane_hint: ?LaneHint,
    custom_op_report: ?custom_mod.IntakeAdmissionReport,
    preflight_report: preflight_mod.Report,
    artifact_inventory: ?artifact_mod.ArtifactInventory,
    artifact_action: ?intake_mod.Action,
    unknown_model: bool,

    pub fn packetsSlice(self: *const Report) []const intake_mod.Packet {
        return self.packets[0..self.packet_len];
    }

    pub fn deinit(self: *Report, alloc: std.mem.Allocator) void {
        if (self.artifact_inventory) |inventory| {
            inventory.deinit(alloc);
            self.artifact_inventory = null;
        }
    }
};

pub fn buildReport(
    alloc: std.mem.Allocator,
    registry: registry_mod.Registry,
    model_name: ?[]const u8,
    artifact_path: ?[]const u8,
    include_moe: bool,
    custom_op_spec_path: ?[]const u8,
    include_custom_op: bool,
    declared_patterns: []const []const u8,
) !Report {
    const base_packets = intake_mod.buildPackets(registry);
    var selected: [3]intake_mod.Packet = undefined;
    var packet_len: usize = 0;
    var lane_hint: ?LaneHint = null;
    var unknown_model = false;
    var custom_report_opt: ?custom_mod.IntakeAdmissionReport = null;
    var merged_patterns = preflight_mod.PatternList{};
    for (declared_patterns) |pattern| merged_patterns.appendUnique(pattern);
    if (custom_op_spec_path != null or include_custom_op) {
        merged_patterns.appendUnique("custom_op");
    }
    const preflight_report = preflight_mod.evaluatePatterns(model_name, merged_patterns.slice());

    if (model_name) |name| {
        const family = classifyModel(name);
        switch (family.kind) {
            .dense_mainline => {
                selected[packet_len] = base_packets[0];
                packet_len += 1;
                lane_hint = .{
                    .lane = "qwen_dense_mainline",
                    .kind = .dense_mainline,
                    .maturity = base_packets[0].compile_status,
                    .ordinary_compile_allowed = true,
                    .reason = "Known dense family with a measured intake witness and no frontier-only entry requirement.",
                    .next_action = "compile_dense_mainline",
                };
            },
            .moe_bounded_frontier => {
                selected[packet_len] = base_packets[1];
                packet_len += 1;
                lane_hint = .{
                    .lane = "router_topk_permute_lane",
                    .kind = .moe_bounded_lane,
                    .maturity = base_packets[1].import_status,
                    .ordinary_compile_allowed = false,
                    .reason = "Known MoE family should enter as the bounded router/topk/permute lane, not as a dense ordinary compile route.",
                    .next_action = base_packets[1].next_action,
                };
            },
            .unknown => {
                unknown_model = true;
            },
        }
    }

    if (include_moe and !(packet_len > 0 and selected[packet_len - 1].frontier == .moe_bounded_frontier)) {
        var already_has_moe = false;
        for (selected[0..packet_len]) |packet| {
            if (packet.frontier == .moe_bounded_frontier) {
                already_has_moe = true;
                break;
            }
        }
        if (!already_has_moe) {
            selected[packet_len] = base_packets[1];
            packet_len += 1;
        }
    }

    if (custom_op_spec_path != null or include_custom_op) {
        selected[packet_len] = base_packets[2];
        packet_len += 1;
        const spec = if (custom_op_spec_path) |path|
            try custom_mod.parseSpec(alloc, path)
        else
            custom_mod.defaultSpec();
        const custom_report = custom_mod.buildReport(spec);
        overrideCustomPacket(&selected[packet_len - 1], custom_report);
        custom_report_opt = custom_report;
        lane_hint = .{
            .lane = "custom_op_admission_lane",
            .kind = .custom_op_bounded_lane,
            .maturity = selected[packet_len - 1].import_status,
            .ordinary_compile_allowed = false,
            .reason = "A custom-op admission spec entered the compile front door. This request now belongs to the bounded custom-op admission lane, not the ordinary dense compile path.",
            .next_action = customNextAction(custom_report.decision),
        };
    }

    const digest = intake_mod.computeDigest(selected[0..packet_len]);
    var actions = intake_mod.computeActions(selected[0..packet_len], digest);
    if (custom_report_opt) |custom_report| {
        appendCustomActions(&actions, &custom_report);
    }

    var artifact_inventory: ?artifact_mod.ArtifactInventory = null;
    var artifact_action: ?intake_mod.Action = null;
    var artifact_level: ?artifact_mod.Level = null;

    if (artifact_path) |path| {
        const inventory = try artifact_mod.inventoryArtifact(alloc, path);
        artifact_level = inventory.level;
        artifact_action = intake_mod.actionForArtifactFindingTag(@tagName(inventory.finding));
        artifact_inventory = inventory;

        if (artifact_action) |action| {
            actions.append(action);
        }
    }

    appendPreflightActions(&actions, &preflight_report);

    if (unknown_model) {
        actions.append(.{
            .kind = "author_model_family_packet",
            .priority = 0,
            .confidence_pct = 91,
            .frontier = .dense_mainline,
            .reason = "An unknown model entered onboarding without a lawful family packet. The next move is to define the smallest bounded family/witness object, not to guess importer policy.",
        });
    }

    const gate = computeGate(selected[0..packet_len], unknown_model, artifact_level, preflight_report.level);
    if (lane_hint) |hint| {
        lane_hint = .{
            .lane = hint.lane,
            .kind = hint.kind,
            .maturity = hint.maturity,
            .ordinary_compile_allowed = gate.allow_compile and hint.ordinary_compile_allowed,
            .reason = hint.reason,
            .next_action = hint.next_action,
        };
    }

    return .{
        .packets = selected,
        .packet_len = packet_len,
        .digest = digest,
        .actions = actions,
        .gate = gate,
        .lane_hint = lane_hint,
        .custom_op_report = custom_report_opt,
        .preflight_report = preflight_report,
        .artifact_inventory = artifact_inventory,
        .artifact_action = artifact_action,
        .unknown_model = unknown_model,
    };
}

pub fn computeGate(
    packets: []const intake_mod.Packet,
    unknown_model: bool,
    artifact_level: ?artifact_mod.Level,
    preflight_level: preflight_mod.Level,
) Gate {
    if (unknown_model) {
        return .{
            .level = .red,
            .allow_compile = false,
            .reason = "Model family has no lawful intake packet yet.",
        };
    }

    if (artifact_level == .red) {
        return .{
            .level = .red,
            .allow_compile = false,
            .reason = "Artifact preflight found a red importer contradiction before heavy compile.",
        };
    }

    if (preflight_level == .red) {
        return .{
            .level = .red,
            .allow_compile = false,
            .reason = "Importer preflight found a red contradiction before heavy compile.",
        };
    }

    for (packets) |packet| {
        if (packet.compile_status == .unsolved or packet.import_status == .unsolved) {
            return .{
                .level = .red,
                .allow_compile = false,
                .reason = "At least one requested frontier is unsolved at compile/import time.",
            };
        }
    }

    if (artifact_level == .amber) {
        return .{
            .level = .amber,
            .allow_compile = false,
            .reason = "Artifact preflight found an amber importer risk pattern that should stay bounded.",
        };
    }

    if (preflight_level == .amber) {
        return .{
            .level = .amber,
            .allow_compile = false,
            .reason = "Importer preflight found a known amber pattern risk that should stay bounded.",
        };
    }

    for (packets) |packet| {
        if (packet.compile_status == .object_pending or packet.import_status == .object_pending) {
            return .{
                .level = .amber,
                .allow_compile = false,
                .reason = "No frontier is fully broken, but at least one remains object-solved/system-pending.",
            };
        }
    }

    return .{
        .level = .green,
        .allow_compile = true,
        .reason = "All requested frontiers are compile/import solved for this bounded shell.",
    };
}

fn appendPreflightActions(actions: *intake_mod.ActionList, preflight_report: *const preflight_mod.Report) void {
    const frontier: intake_mod.Frontier = if (hasMoePattern(preflight_report.effective_patterns.slice()))
        .moe_bounded_frontier
    else
        .dense_mainline;

    for (preflight_report.actionsSlice()) |action| {
        actions.append(.{
            .kind = action.kind,
            .priority = action.priority,
            .confidence_pct = action.confidence_pct,
            .frontier = frontier,
            .reason = action.reason,
        });
    }
}

fn appendCustomActions(actions: *intake_mod.ActionList, report: *const custom_mod.IntakeAdmissionReport) void {
    for (report.actionsSlice()) |action| {
        actions.append(.{
            .kind = action.kind,
            .priority = action.priority,
            .confidence_pct = action.confidence_pct,
            .frontier = .custom_op_frontier,
            .reason = action.reason,
        });
    }
}

fn overrideCustomPacket(packet: *intake_mod.Packet, report: custom_mod.IntakeAdmissionReport) void {
    packet.name = "Custom-op intake frontier";
    packet.compile_status = .object_pending;
    packet.import_status = if (report.decision.admitted) .object_pending else .unsolved;
    packet.runtime_status = .unsolved;
    packet.next_action = customNextAction(report.decision);
    packet.dominant_risk = "custom op has not yet been attached to the real importer callsite";
    packet.summary = customSummary(report);
}

fn customNextAction(decision: custom_mod.AdmissionDecision) []const u8 {
    if (!decision.admitted) return "reject_until_budget_reduced";
    const mode = decision.mode orelse unreachable;
    return switch (mode) {
        .@"inline" => "preserve_inline_fast_path",
        .isolated_stream => "route_to_isolated_stream",
        .isolated_process => "route_to_isolated_process",
    };
}

fn customSummary(report: custom_mod.IntakeAdmissionReport) []const u8 {
    if (!report.decision.admitted) {
        return "Custom op was rejected at onboarding because the declared resource envelope already exceeds the importer budget.";
    }
    const mode = report.decision.mode orelse unreachable;
    return switch (mode) {
        .@"inline" => "Custom op passed through the Zig onboarding shell and stays on the inline fast path because the declared contracts are known and within budget.",
        .isolated_stream => "Custom op passed through the Zig onboarding shell but was downgraded to isolated stream mode because inline admission is not yet lawful.",
        .isolated_process => "Custom op passed through the Zig onboarding shell and was routed to process isolation because effects are unknown or stateful.",
    };
}

fn hasMoePattern(patterns: []const []const u8) bool {
    for (patterns) |pattern| {
        if (std.mem.eql(u8, pattern, "moe_router")) return true;
    }
    return false;
}

const ClassifiedModel = struct {
    kind: enum {
        dense_mainline,
        moe_bounded_frontier,
        unknown,
    },
};

pub fn classifyModel(name: []const u8) ClassifiedModel {
    var lower_buf: [256]u8 = undefined;
    const clipped = if (name.len > lower_buf.len) name[0..lower_buf.len] else name;
    for (clipped, 0..) |c, i| lower_buf[i] = std.ascii.toLower(c);
    const lower = lower_buf[0..clipped.len];

    if (
        std.mem.indexOf(u8, lower, "deepseek") != null or
        std.mem.indexOf(u8, lower, "mixtral") != null or
        std.mem.indexOf(u8, lower, "qwen-moe") != null or
        std.mem.indexOf(u8, lower, "qwen_moe") != null or
        std.mem.indexOf(u8, lower, "moe") != null
    ) {
        return .{ .kind = .moe_bounded_frontier };
    }

    if (
        std.mem.indexOf(u8, lower, "qwen") != null or
        std.mem.indexOf(u8, lower, "llama") != null or
        std.mem.indexOf(u8, lower, "mistral") != null
    ) {
        return .{ .kind = .dense_mainline };
    }

    return .{ .kind = .unknown };
}

test "dense known model gets green compile gate" {
    var registry = try registry_mod.loadBundled(std.testing.allocator);
    defer registry.deinit();

    var report = try buildReport(std.testing.allocator, registry, "Qwen/Qwen2.5-0.5B", null, false, null, false, &.{});
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(GateLevel.green, report.gate.level);
    try std.testing.expect(report.gate.allow_compile);
    try std.testing.expect(report.lane_hint != null);
    try std.testing.expectEqual(LaneKind.dense_mainline, report.lane_hint.?.kind);
}

test "moe family stays red and bounded" {
    var registry = try registry_mod.loadBundled(std.testing.allocator);
    defer registry.deinit();

    var report = try buildReport(std.testing.allocator, registry, "deepseek-ai/DeepSeek-V3", null, false, null, false, &.{});
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(GateLevel.red, report.gate.level);
    try std.testing.expect(!report.gate.allow_compile);
    try std.testing.expect(report.lane_hint != null);
    try std.testing.expectEqual(LaneKind.moe_bounded_lane, report.lane_hint.?.kind);
}

test "artifact red finding downgrades dense compile gate" {
    var registry = try registry_mod.loadBundled(std.testing.allocator);
    defer registry.deinit();

    var report = try buildReport(
        std.testing.allocator,
        registry,
        "Qwen/Qwen2.5-0.5B",
        "../11_torch_export_verify/topk_variants/topk_k8_then_gather.mlir",
        false,
        null,
        false,
        &.{},
    );
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(GateLevel.red, report.gate.level);
    try std.testing.expect(!report.gate.allow_compile);
    try std.testing.expect(report.artifact_action != null);
    try std.testing.expectEqualStrings("flip_sorted_true_or_isolate_router_path", report.artifact_action.?.kind);
}

test "unknown model asks for family packet instead of pretending compile support" {
    var registry = try registry_mod.loadBundled(std.testing.allocator);
    defer registry.deinit();

    var report = try buildReport(std.testing.allocator, registry, "mamba-special", null, false, null, false, &.{});
    defer report.deinit(std.testing.allocator);

    try std.testing.expect(report.unknown_model);
    try std.testing.expectEqual(GateLevel.red, report.gate.level);
    try std.testing.expectEqual(@as(usize, 1), report.actions.len);
    try std.testing.expectEqualStrings("author_model_family_packet", report.actions.get(0).kind);
}

test "declared preflight patterns downgrade dense compile gate to amber" {
    var registry = try registry_mod.loadBundled(std.testing.allocator);
    defer registry.deinit();

    var report = try buildReport(
        std.testing.allocator,
        registry,
        "Qwen/Qwen2.5-0.5B",
        null,
        false,
        null,
        false,
        &.{"topk", "sorted_false"},
    );
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(GateLevel.amber, report.gate.level);
    try std.testing.expect(!report.gate.allow_compile);
    try std.testing.expect(report.preflight_report.findings_len >= 1);
}

test "include moe keeps dense request bounded instead of pretending green" {
    var registry = try registry_mod.loadBundled(std.testing.allocator);
    defer registry.deinit();

    var report = try buildReport(
        std.testing.allocator,
        registry,
        "Qwen/Qwen2.5-0.5B",
        null,
        true,
        null,
        false,
        &.{},
    );
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(GateLevel.red, report.gate.level);
    try std.testing.expect(!report.gate.allow_compile);
    try std.testing.expectEqual(@as(usize, 2), report.packet_len);
}

test "custom op default enters bounded packet and stays amber" {
    var registry = try registry_mod.loadBundled(std.testing.allocator);
    defer registry.deinit();

    var report = try buildReport(
        std.testing.allocator,
        registry,
        null,
        null,
        false,
        null,
        true,
        &.{},
    );
    defer report.deinit(std.testing.allocator);

    try std.testing.expectEqual(GateLevel.amber, report.gate.level);
    try std.testing.expect(report.packet_len >= 1);
    try std.testing.expect(report.lane_hint != null);
    try std.testing.expectEqual(LaneKind.custom_op_bounded_lane, report.lane_hint.?.kind);
    try std.testing.expect(!report.lane_hint.?.ordinary_compile_allowed);
    try std.testing.expect(report.custom_op_report != null);
    try std.testing.expect(report.custom_op_report.?.decision.admitted);
}
