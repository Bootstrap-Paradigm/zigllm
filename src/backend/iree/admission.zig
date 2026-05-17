const std = @import("std");
const backend_mod = @import("backend.zig");

pub const RouteTensor = struct {
    logits: []const f32,
    num_experts: u32,
};

pub const RouteFrontierInput = struct {
    num_experts: u32,
    router_logits: []const f32,
    position: u32 = 0,
};

pub const IngressPayloadKind = enum {
    token_ids,
    route_tensor,
    custom_op_isolated,
    missing,
};

pub const MissingRequirement = enum {
    none,
    token_ids,
    route_tensor,
    isolated_runtime,
};

pub const RouteTensorSource = enum {
    front_door_route_tensor,
    derived_stage_output,
    explicit_runtime_frontier,
};

pub const OrdinaryDensePlan = struct {
    lane: []const u8,
    route_kind: []const u8,
    can_enter_live_shell: bool = true,
    ingress_payload_kind: IngressPayloadKind = .token_ids,
    next_action: []const u8 = "enter_dense_live_shell",
};

pub const MoeRouteTensorPlan = struct {
    lane: []const u8,
    route_kind: []const u8,
    can_enter_live_shell: bool = true,
    ingress_payload_kind: IngressPayloadKind = .route_tensor,
    frontier: RouteFrontierInput,
    source: RouteTensorSource,
    next_action: []const u8 = "enter_moe_live_shell",
};

pub const CustomOpIsolatedPlan = struct {
    lane: []const u8,
    route_kind: []const u8,
    can_enter_live_shell: bool = false,
    ingress_payload_kind: IngressPayloadKind = .custom_op_isolated,
    next_action: []const u8,
    reason: []const u8,
    requires_process_isolation: bool = true,
    custom_op_admission_lane: bool = true,
};

pub const BlockedPlan = struct {
    lane: []const u8,
    route_kind: []const u8,
    can_enter_live_shell: bool = false,
    ingress_payload_kind: IngressPayloadKind,
    next_action: []const u8,
    reason: []const u8,
    missing_requirement: MissingRequirement,
    requires_route_tensor: bool,
    requires_process_isolation: bool,
    custom_op_admission_lane: bool,
    raw_text_present: bool = false,
    has_token_ids: bool = false,
    token_count: usize = 0,
    can_derive_from_stage_output: bool = false,
    route_top_k: u32 = 0,
    route_sorted: bool = false,
    route_uses_gather: bool = false,
    route_uses_scatter: bool = false,
};

pub const AdmissionPlan = union(enum) {
    ordinary_dense: OrdinaryDensePlan,
    moe_route_tensor: MoeRouteTensorPlan,
    custom_op_isolated: CustomOpIsolatedPlan,
    blocked: BlockedPlan,

    pub fn canEnterLiveShell(self: AdmissionPlan) bool {
        return switch (self) {
            .ordinary_dense => |plan| plan.can_enter_live_shell,
            .moe_route_tensor => |plan| plan.can_enter_live_shell,
            .custom_op_isolated => |plan| plan.can_enter_live_shell,
            .blocked => |plan| plan.can_enter_live_shell,
        };
    }

    pub fn ingressPayloadKind(self: AdmissionPlan) IngressPayloadKind {
        return switch (self) {
            .ordinary_dense => |plan| plan.ingress_payload_kind,
            .moe_route_tensor => |plan| plan.ingress_payload_kind,
            .custom_op_isolated => |plan| plan.ingress_payload_kind,
            .blocked => |plan| plan.ingress_payload_kind,
        };
    }

    pub fn nextAction(self: AdmissionPlan) []const u8 {
        return switch (self) {
            .ordinary_dense => |plan| plan.next_action,
            .moe_route_tensor => |plan| plan.next_action,
            .custom_op_isolated => |plan| plan.next_action,
            .blocked => |plan| plan.next_action,
        };
    }

    pub fn lane(self: AdmissionPlan) []const u8 {
        return switch (self) {
            .ordinary_dense => |plan| plan.lane,
            .moe_route_tensor => |plan| plan.lane,
            .custom_op_isolated => |plan| plan.lane,
            .blocked => |plan| plan.lane,
        };
    }

    pub fn routeKind(self: AdmissionPlan) []const u8 {
        return switch (self) {
            .ordinary_dense => |plan| plan.route_kind,
            .moe_route_tensor => |plan| plan.route_kind,
            .custom_op_isolated => |plan| plan.route_kind,
            .blocked => |plan| plan.route_kind,
        };
    }
};

pub const FrontDoorFacts = struct {
    has_token_ids: bool,
    token_count: usize,
    raw_text_present: bool = false,
    route_tensor: ?RouteTensor = null,
};

pub const StageFacts = struct {
    data: []const f32,
    shape: [4]u32,
    tokens: ?[]const i64 = null,
    route_frontier_input: ?RouteFrontierInput = null,
};

pub fn validateRouteTensor(token_count: usize, route_tensor: RouteTensor) !void {
    if (token_count == 0) return error.InvalidTokenCount;
    if (route_tensor.num_experts == 0) return error.InvalidExpertCount;
    if (route_tensor.logits.len != token_count * route_tensor.num_experts) {
        return error.InvalidRouteTensorLength;
    }
}

pub fn planFrontDoor(route: backend_mod.RouteWitness, facts: FrontDoorFacts) !AdmissionPlan {
    if (!facts.has_token_ids) {
        return .{
            .blocked = .{
                .lane = route.lane,
                .route_kind = routeKindString(route),
                .ingress_payload_kind = .missing,
                .next_action = "derive_token_ids_or_supply_pretokenized_input",
                .reason = if (facts.raw_text_present)
                    "raw text front door is present, but tokenization has not yet been embedded into this endpoint path"
                else
                    "front door needs token ids before pipeline admission can be evaluated",
                .missing_requirement = .token_ids,
                .requires_route_tensor = false,
                .requires_process_isolation = false,
                .custom_op_admission_lane = false,
                .raw_text_present = facts.raw_text_present,
                .has_token_ids = false,
                .token_count = 0,
                .route_top_k = route.router.top_k,
                .route_sorted = route.router.sorted,
                .route_uses_gather = route.router.uses_gather,
                .route_uses_scatter = route.router.uses_scatter,
            },
        };
    }

    if (!route.blocksOrdinaryForward()) {
        return .{
            .ordinary_dense = .{
                .lane = route.lane,
                .route_kind = routeKindString(route),
            },
        };
    }

    if (route.requiresProcessIsolation()) {
        return .{
            .custom_op_isolated = .{
                .lane = route.lane,
                .route_kind = routeKindString(route),
                .next_action = route.next_action,
                .reason = route.frontDoorBlockedReason(),
            },
        };
    }

    if (route.requiresRouteFrontierInput()) {
        if (facts.route_tensor) |route_tensor| {
            try validateRouteTensor(facts.token_count, route_tensor);
            return .{
                .moe_route_tensor = .{
                    .lane = route.lane,
                    .route_kind = routeKindString(route),
                    .frontier = .{
                        .num_experts = route_tensor.num_experts,
                        .router_logits = route_tensor.logits,
                        .position = 0,
                    },
                    .source = .front_door_route_tensor,
                },
            };
        }

        return .{
            .blocked = .{
                .lane = route.lane,
                .route_kind = routeKindString(route),
                .ingress_payload_kind = .route_tensor,
                .next_action = route.next_action,
                .reason = route.frontDoorBlockedReason(),
                .missing_requirement = .route_tensor,
                .requires_route_tensor = true,
                .requires_process_isolation = false,
                .custom_op_admission_lane = false,
                .raw_text_present = facts.raw_text_present,
                .has_token_ids = facts.has_token_ids,
                .token_count = facts.token_count,
                .route_top_k = route.router.top_k,
                .route_sorted = route.router.sorted,
                .route_uses_gather = route.router.uses_gather,
                .route_uses_scatter = route.router.uses_scatter,
            },
        };
    }

    return .{
        .blocked = .{
            .lane = route.lane,
            .route_kind = routeKindString(route),
            .ingress_payload_kind = .missing,
            .next_action = route.next_action,
            .reason = route.frontDoorBlockedReason(),
            .missing_requirement = .none,
            .requires_route_tensor = false,
            .requires_process_isolation = route.requiresProcessIsolation(),
            .custom_op_admission_lane = route.isCustomOpLane(),
            .raw_text_present = facts.raw_text_present,
            .has_token_ids = facts.has_token_ids,
            .token_count = facts.token_count,
            .route_top_k = route.router.top_k,
            .route_sorted = route.router.sorted,
            .route_uses_gather = route.router.uses_gather,
            .route_uses_scatter = route.router.uses_scatter,
        },
    };
}

pub fn planStage(route: backend_mod.RouteWitness, facts: StageFacts) AdmissionPlan {
    if (!route.blocksOrdinaryForward()) {
        return .{
            .ordinary_dense = .{
                .lane = route.lane,
                .route_kind = routeKindString(route),
            },
        };
    }

    if (route.requiresProcessIsolation()) {
        return .{
            .custom_op_isolated = .{
                .lane = route.lane,
                .route_kind = routeKindString(route),
                .next_action = route.next_action,
                .reason = route.blockedReason(),
            },
        };
    }

    if (route.requiresRouteFrontierInput()) {
        if (deriveRouteFrontierInput(route, facts)) |frontier| {
            return .{
                .moe_route_tensor = .{
                    .lane = route.lane,
                    .route_kind = routeKindString(route),
                    .frontier = frontier,
                    .source = if (facts.route_frontier_input != null)
                        .explicit_runtime_frontier
                    else
                        .derived_stage_output,
                },
            };
        }

        return .{
            .blocked = .{
                .lane = route.lane,
                .route_kind = routeKindString(route),
                .ingress_payload_kind = .route_tensor,
                .next_action = route.next_action,
                .reason = route.blockedReason(),
                .missing_requirement = .route_tensor,
                .requires_route_tensor = true,
                .requires_process_isolation = false,
                .custom_op_admission_lane = false,
                .has_token_ids = facts.tokens != null,
                .token_count = if (facts.tokens) |tokens| tokens.len else 0,
                .can_derive_from_stage_output = canDeriveRouteFrontierInput(route, facts),
                .route_top_k = route.router.top_k,
                .route_sorted = route.router.sorted,
                .route_uses_gather = route.router.uses_gather,
                .route_uses_scatter = route.router.uses_scatter,
            },
        };
    }

    return .{
        .blocked = .{
            .lane = route.lane,
            .route_kind = routeKindString(route),
            .ingress_payload_kind = .missing,
            .next_action = route.next_action,
            .reason = route.blockedReason(),
            .missing_requirement = .none,
            .requires_route_tensor = false,
            .requires_process_isolation = route.requiresProcessIsolation(),
            .custom_op_admission_lane = route.isCustomOpLane(),
            .has_token_ids = facts.tokens != null,
            .token_count = if (facts.tokens) |tokens| tokens.len else 0,
            .can_derive_from_stage_output = false,
            .route_top_k = route.router.top_k,
            .route_sorted = route.router.sorted,
            .route_uses_gather = route.router.uses_gather,
            .route_uses_scatter = route.router.uses_scatter,
        },
    };
}

pub fn deriveRouteFrontierInput(route: backend_mod.RouteWitness, facts: StageFacts) ?RouteFrontierInput {
    if (facts.route_frontier_input) |frontier| return frontier;
    if (!canDeriveRouteFrontierInput(route, facts)) return null;

    const seq = facts.shape[1];
    const experts = facts.shape[2];
    return .{
        .num_experts = experts,
        .router_logits = facts.data[0 .. seq * experts],
        .position = 0,
    };
}

pub fn canDeriveRouteFrontierInput(route: backend_mod.RouteWitness, facts: StageFacts) bool {
    if (!route.router.enabled) return false;
    if (!route.requiresRouteFrontierInput()) return false;
    if (facts.route_frontier_input != null) return false;
    if (facts.tokens == null) return false;

    const seq = facts.shape[1];
    const experts = facts.shape[2];
    if (seq == 0 or experts == 0) return false;
    if (facts.data.len < seq * experts) return false;
    if (facts.tokens.?.len != seq) return false;
    if (route.router.top_k == 0 or route.router.top_k > experts) return false;
    return true;
}

fn routeKindString(route: backend_mod.RouteWitness) []const u8 {
    return switch (route.kind) {
        .dense_mainline => "dense_mainline",
        .named_frontier_lane => "named_frontier_lane",
        .bounded_frontier => "bounded_frontier",
        .unknown => "unknown",
    };
}

test "front door plan returns dense admission for ordinary lane" {
    const plan = try planFrontDoor(.{}, .{
        .has_token_ids = true,
        .token_count = 2,
    });
    try std.testing.expect(plan == .ordinary_dense);
    try std.testing.expect(plan.canEnterLiveShell());
    try std.testing.expectEqual(IngressPayloadKind.token_ids, plan.ingressPayloadKind());
}

test "front door plan returns moe route tensor admission" {
    const plan = try planFrontDoor(.{
        .lane = "deepseek_noaux_sorted_true",
        .kind = .named_frontier_lane,
        .ordinary_dense_runtime_allowed = false,
        .requires_router_runtime_object = true,
        .router = .{
            .enabled = true,
            .top_k = 4,
            .sorted = true,
            .uses_gather = true,
            .uses_scatter = true,
        },
    }, .{
        .has_token_ids = true,
        .token_count = 2,
        .route_tensor = .{
            .logits = &.{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0 },
            .num_experts = 6,
        },
    });
    switch (plan) {
        .moe_route_tensor => |moe| {
            try std.testing.expectEqual(RouteTensorSource.front_door_route_tensor, moe.source);
            try std.testing.expectEqual(@as(u32, 6), moe.frontier.num_experts);
        },
        else => return error.ExpectedMoeRouteTensorPlan,
    }
}

test "front door plan returns isolated custom op plan" {
    const plan = try planFrontDoor(.{
        .lane = "custom_op_admission_lane",
        .kind = .bounded_frontier,
        .ordinary_dense_runtime_allowed = false,
        .next_action = "route_to_isolated_stream",
        .requires_process_isolation = true,
        .custom_op_admission_lane = true,
    }, .{
        .has_token_ids = true,
        .token_count = 2,
    });
    switch (plan) {
        .custom_op_isolated => |isolated| {
            try std.testing.expect(!isolated.can_enter_live_shell);
            try std.testing.expectEqualStrings("route_to_isolated_stream", isolated.next_action);
        },
        else => return error.ExpectedCustomOpIsolatedPlan,
    }
}

test "stage plan derives route tensor from stage output" {
    const plan = planStage(.{
        .lane = "deepseek_noaux_sorted_true",
        .kind = .named_frontier_lane,
        .ordinary_dense_runtime_allowed = false,
        .requires_router_runtime_object = true,
        .router = .{
            .enabled = true,
            .top_k = 4,
            .sorted = true,
            .uses_gather = true,
            .uses_scatter = true,
        },
    }, .{
        .data = &.{
            1.0, 3.0, 2.0, 0.0, 6.0, 7.0,
            4.0, 1.0, 5.0, 0.0, 9.0, 2.0,
        },
        .shape = .{ 1, 2, 6, 0 },
        .tokens = &.{ 11, 22 },
    });
    switch (plan) {
        .moe_route_tensor => |moe| {
            try std.testing.expectEqual(RouteTensorSource.derived_stage_output, moe.source);
            try std.testing.expectEqual(@as(u32, 6), moe.frontier.num_experts);
        },
        else => return error.ExpectedMoeRouteTensorPlan,
    }
}
