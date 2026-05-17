const std = @import("std");
const registry_mod = @import("kernel_registry");

pub const Frontier = enum {
    dense_mainline,
    moe_bounded_frontier,
    custom_op_frontier,
};

pub const ClosureStatus = enum {
    solved,
    object_pending,
    unsolved,
};

pub const EvidenceLevel = enum {
    zig_live,
    repo_evidence,
    bounded_contract,
};

pub const Packet = struct {
    frontier: Frontier,
    name: []const u8,
    compile_status: ClosureStatus,
    import_status: ClosureStatus,
    runtime_status: ClosureStatus,
    compile_evidence: EvidenceLevel,
    import_evidence: EvidenceLevel,
    runtime_evidence: EvidenceLevel,
    required_kernel_count: usize,
    available_kernel_count: usize,
    bounded_contract_attached: bool,
    requires_router_runtime_object: bool,
    requires_process_isolation: bool,
    next_action: []const u8,
    dominant_risk: []const u8,
    summary: []const u8,
    measured_dispatches: ?u32 = null,
    measured_match_rate_pct: ?f32 = null,
    measured_arena_mb: ?f32 = null,
    measured_total_allreduce: ?u32 = null,
    measured_actionable_near_miss_count: ?u32 = null,
    bounded_step_count: ?u8 = null,
};

pub const Digest = struct {
    total_packets: usize = 0,
    compile_solved: usize = 0,
    compile_object_pending: usize = 0,
    compile_unsolved: usize = 0,
    import_solved: usize = 0,
    import_object_pending: usize = 0,
    import_unsolved: usize = 0,
    runtime_solved: usize = 0,
    runtime_object_pending: usize = 0,
    runtime_unsolved: usize = 0,
    highest_ready_frontier: ?Frontier = null,
};

pub const Action = struct {
    kind: []const u8,
    priority: u8,
    confidence_pct: u8,
    frontier: Frontier,
    reason: []const u8,
};

pub const ActionList = struct {
    items: [6]Action = undefined,
    len: usize = 0,

    pub fn append(self: *ActionList, value: Action) void {
        std.debug.assert(self.len < self.items.len);
        self.items[self.len] = value;
        self.len += 1;
    }

    pub fn get(self: ActionList, index: usize) Action {
        std.debug.assert(index < self.len);
        return self.items[index];
    }

    pub fn slice(self: *const ActionList) []const Action {
        return self.items[0..self.len];
    }
};

const dense_required_kernels = [_][]const u8{
    "embedding",
    "gemm",
    "flash_attention",
    "rms_norm",
    "rotary_embedding",
    "swiglu",
};

const moe_required_kernels = [_][]const u8{
    "gemm",
    "topk",
    "scatter_gather",
    "allreduce",
};

const custom_required_kernels = [_][]const u8{
    "cast",
    "paged_attention",
};

pub fn buildPackets(registry: registry_mod.Registry) [3]Packet {
    return .{
        buildDensePacket(registry),
        buildMoePacket(registry),
        buildCustomOpPacket(registry),
    };
}

pub fn computeDigest(packets: []const Packet) Digest {
    var digest = Digest{
        .total_packets = packets.len,
    };

    for (packets) |packet| {
        countStatus(&digest.compile_solved, &digest.compile_object_pending, &digest.compile_unsolved, packet.compile_status);
        countStatus(&digest.import_solved, &digest.import_object_pending, &digest.import_unsolved, packet.import_status);
        countStatus(&digest.runtime_solved, &digest.runtime_object_pending, &digest.runtime_unsolved, packet.runtime_status);

        if (packet.compile_status == .solved and packet.import_status == .solved and digest.highest_ready_frontier == null) {
            digest.highest_ready_frontier = packet.frontier;
        }
    }

    return digest;
}

pub fn computeActions(packets: []const Packet, digest: Digest) ActionList {
    _ = digest;

    var actions = ActionList{};
    for (packets) |packet| {
        switch (packet.frontier) {
            .dense_mainline => if (packet.runtime_status == .object_pending) {
                actions.append(.{
                    .kind = "promote_dense_intake_to_live_shell",
                    .priority = 0,
                    .confidence_pct = 90,
                    .frontier = packet.frontier,
                    .reason = "Dense mainline already has measured compile/import evidence and live kernel-family truth. The next honest move is to attach this packet family to the live onboarding shell instead of leaving it in spike-only control surfaces.",
                });
            },
            .moe_bounded_frontier => if (packet.compile_status != .unsolved) {
                actions.append(.{
                    .kind = "keep_moe_bounded_attach_router_seam",
                    .priority = 1,
                    .confidence_pct = 82,
                    .frontier = packet.frontier,
                    .reason = "MoE has a lawful bounded frontier contract and kernel-family coverage, but import/runtime closure still depends on a router/topk/permute host seam. Keep it parallel and bounded instead of letting it replace the dense spine.",
                });
            },
            .custom_op_frontier => {
                actions.append(.{
                    .kind = "wire_custom_op_admission_lane",
                    .priority = 1,
                    .confidence_pct = 84,
                    .frontier = packet.frontier,
                    .reason = "Custom-op onboarding already has a lawful isolation contract in repo evidence. Promote it into the same intake packet family so unknown numerics/effects route through one explicit admission lane rather than ad hoc fallback.",
                });
            },
        }
    }

    return actions;
}

pub fn actionForArtifactFindingTag(tag: []const u8) ?Action {
    if (std.mem.eql(u8, tag, "topk_sorted_false_then_gather")) {
        return .{
            .kind = "flip_sorted_true_or_isolate_router_path",
            .priority = 0,
            .confidence_pct = 88,
            .frontier = .moe_bounded_frontier,
            .reason = "TopK(sorted=0) together with GatherElements is already a known red importer condition in repo evidence. The honest next move is to flip sorted semantics where lawful or isolate router/topk/permute onto its own bounded lane.",
        };
    }
    if (std.mem.eql(u8, tag, "topk_sorted_false")) {
        return .{
            .kind = "keep_router_sorting_explicit",
            .priority = 1,
            .confidence_pct = 80,
            .frontier = .moe_bounded_frontier,
            .reason = "TopK(sorted=0) is an amber importer condition for routing-heavy graphs. Preserve it as an explicit frontier constraint instead of letting it disappear into generic importer optimism.",
        };
    }
    return null;
}

fn buildDensePacket(registry: registry_mod.Registry) Packet {
    const coverage = kernelCoverage(registry, &dense_required_kernels);
    return .{
        .frontier = .dense_mainline,
        .name = "Qwen dense mainline",
        .compile_status = if (coverage.complete) .solved else .unsolved,
        .import_status = .solved,
        .runtime_status = .object_pending,
        .compile_evidence = .repo_evidence,
        .import_evidence = .repo_evidence,
        .runtime_evidence = .bounded_contract,
        .required_kernel_count = coverage.required,
        .available_kernel_count = coverage.available,
        .bounded_contract_attached = true,
        .requires_router_runtime_object = false,
        .requires_process_isolation = false,
        .next_action = "promote_dense_intake_to_live_shell",
        .dominant_risk = "Compile/import truth is strong, but the live onboarding shell still does not own this packet family as the canonical entry surface.",
        .summary = "Dense transformer mainline is the current highest-ready frontier: repo evidence already shows 291 dispatches, 100% kernel match, 31 MB arena, and 48 AllReduce at TP=2, while the live Zig registry now confirms the required dense kernel family exists.",
        .measured_dispatches = 291,
        .measured_match_rate_pct = 100.0,
        .measured_arena_mb = 31.0,
        .measured_total_allreduce = 48,
        .measured_actionable_near_miss_count = 0,
    };
}

fn buildMoePacket(registry: registry_mod.Registry) Packet {
    const coverage = kernelCoverage(registry, &moe_required_kernels);
    return .{
        .frontier = .moe_bounded_frontier,
        .name = "MoE bounded frontier",
        .compile_status = if (coverage.complete) .object_pending else .unsolved,
        .import_status = .unsolved,
        .runtime_status = .unsolved,
        .compile_evidence = .bounded_contract,
        .import_evidence = .bounded_contract,
        .runtime_evidence = .bounded_contract,
        .required_kernel_count = coverage.required,
        .available_kernel_count = coverage.available,
        .bounded_contract_attached = true,
        .requires_router_runtime_object = true,
        .requires_process_isolation = false,
        .next_action = "attach_router_topk_permute_runtime_object",
        .dominant_risk = "MoE can be described and bounded, but the live importer/runtime seam for router/topk/permute and expert dispatch still is not closed.",
        .summary = "MoE is no longer a vague future lane: the repo now has a bounded router -> topk -> permute -> dispatch -> expert -> combine contract, and the Zig registry confirms the core bridge kernels exist. The missing closure is the host/runtime seam, not the abstract plan.",
        .bounded_step_count = 10,
    };
}

fn buildCustomOpPacket(registry: registry_mod.Registry) Packet {
    const coverage = kernelCoverage(registry, &custom_required_kernels);
    return .{
        .frontier = .custom_op_frontier,
        .name = "Custom-op admission frontier",
        .compile_status = .object_pending,
        .import_status = .object_pending,
        .runtime_status = .unsolved,
        .compile_evidence = .bounded_contract,
        .import_evidence = .repo_evidence,
        .runtime_evidence = .bounded_contract,
        .required_kernel_count = coverage.required,
        .available_kernel_count = coverage.available,
        .bounded_contract_attached = true,
        .requires_router_runtime_object = false,
        .requires_process_isolation = true,
        .next_action = "route_custom_op_through_admission_seam",
        .dominant_risk = "Unknown numerics and side effects are already lawfully isolated in repo evidence, but the live importer/shell still needs one explicit admission lane instead of scattered fallback behavior.",
        .summary = "Custom ops should not pretend to belong to the dense mainline. The bounded intake law already says over-budget, unknown-numeric, or stateful ops must route through isolated admission. The next move is to surface that lane as a first-class intake packet.",
    };
}

fn kernelCoverage(registry: registry_mod.Registry, required_names: []const []const u8) struct {
    required: usize,
    available: usize,
    complete: bool,
} {
    var available: usize = 0;
    for (required_names) |name| {
        if (registry.findByName(name) != null) available += 1;
    }
    return .{
        .required = required_names.len,
        .available = available,
        .complete = available == required_names.len,
    };
}

fn countStatus(solved: *usize, object_pending: *usize, unsolved: *usize, status: ClosureStatus) void {
    switch (status) {
        .solved => solved.* += 1,
        .object_pending => object_pending.* += 1,
        .unsolved => unsolved.* += 1,
    }
}

test "dense packet remains highest ready frontier under current bounded truth" {
    var registry = try loadRegistryForTest();
    defer registry.deinit();

    const packets = buildPackets(registry);
    const digest = computeDigest(&packets);

    try std.testing.expectEqual(@as(usize, 3), digest.total_packets);
    try std.testing.expectEqual(@as(usize, 1), digest.compile_solved);
    try std.testing.expectEqual(@as(usize, 2), digest.compile_object_pending);
    try std.testing.expectEqual(@as(usize, 0), digest.compile_unsolved);
    try std.testing.expectEqual(@as(Frontier, .dense_mainline), digest.highest_ready_frontier.?);
}

test "packets surface bounded MoE and custom lanes without over-claiming runtime closure" {
    var registry = try loadRegistryForTest();
    defer registry.deinit();

    const packets = buildPackets(registry);
    try std.testing.expectEqual(ClosureStatus.object_pending, packets[1].compile_status);
    try std.testing.expectEqual(ClosureStatus.unsolved, packets[1].runtime_status);
    try std.testing.expect(packets[1].requires_router_runtime_object);

    try std.testing.expectEqual(ClosureStatus.object_pending, packets[2].compile_status);
    try std.testing.expectEqual(ClosureStatus.object_pending, packets[2].import_status);
    try std.testing.expectEqual(ClosureStatus.unsolved, packets[2].runtime_status);
    try std.testing.expect(packets[2].requires_process_isolation);
}

test "actions prioritize dense shell promotion before frontier expansion" {
    var registry = try loadRegistryForTest();
    defer registry.deinit();

    const packets = buildPackets(registry);
    const digest = computeDigest(&packets);
    const actions = computeActions(&packets, digest);

    try std.testing.expectEqual(@as(usize, 3), actions.len);
    try std.testing.expectEqualStrings("promote_dense_intake_to_live_shell", actions.get(0).kind);
    try std.testing.expectEqual(@as(u8, 0), actions.get(0).priority);
    try std.testing.expectEqualStrings("keep_moe_bounded_attach_router_seam", actions.get(1).kind);
    try std.testing.expectEqualStrings("wire_custom_op_admission_lane", actions.get(2).kind);
}

test "artifact finding tags map to bounded intake actions" {
    const red = actionForArtifactFindingTag("topk_sorted_false_then_gather") orelse return error.ExpectedAction;
    try std.testing.expectEqual(Frontier.moe_bounded_frontier, red.frontier);
    try std.testing.expectEqualStrings("flip_sorted_true_or_isolate_router_path", red.kind);

    const amber = actionForArtifactFindingTag("topk_sorted_false") orelse return error.ExpectedAction;
    try std.testing.expectEqualStrings("keep_router_sorting_explicit", amber.kind);
    try std.testing.expect(actionForArtifactFindingTag("none") == null);
}

fn loadRegistryForTest() !registry_mod.Registry {
    return registry_mod.loadBundled(std.testing.allocator);
}
