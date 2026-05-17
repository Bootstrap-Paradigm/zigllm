// backend.zig — IREE backend for zigllm
//
// Principles:
//   1. Graph/Value separation: vmfb (graph) + irpa (values), never mixed
//   2. Declarative: manifest says WHAT, backend does HOW
//   3. Composable: backend doesn't know about placement/FL/cost — those are separate layers
//   4. External params: same vmfb + different irpa = different model version
//
// Layers (each independent, composable):
//   manifest.zig — parse manifest.json (model metadata, artifacts, cost, placement)
//   backend.zig  — load vmfb + irpa, invoke forward (THIS FILE)
//   cost.zig     — query CostStore, select best vmfb for current past_seq
//   collective.zig — AllReduce/P2P via NCCL/gloo C API (for TP/PP)
//
// FL/LoRA/weight-update all work through the same mechanism:
//   swap irpa → next invoke uses new weights → no recompile

const std = @import("std");
const manifest_mod = @import("manifest.zig");

pub const RouteWitness = struct {
    lane: []const u8 = "dense_mainline",
    kind: Kind = .dense_mainline,
    intake_kind: []const u8 = "dense_mainline",
    maturity: []const u8 = "Solved",
    reason: []const u8 = "",
    ordinary_dense_runtime_allowed: bool = true,
    next_action: []const u8 = "compile_dense_mainline",
    requires_router_runtime_object: bool = false,
    requires_process_isolation: bool = false,
    custom_op_admission_lane: bool = false,
    route_local_witness_attached: bool = false,
    router: RouterWitness = .{},

    pub const Kind = enum {
        dense_mainline,
        named_frontier_lane,
        bounded_frontier,
        unknown,

        pub fn fromString(kind: []const u8) Kind {
            if (std.mem.eql(u8, kind, "dense_mainline")) return .dense_mainline;
            if (std.mem.eql(u8, kind, "named_frontier_lane")) return .named_frontier_lane;
            if (std.mem.eql(u8, kind, "bounded_frontier")) return .bounded_frontier;
            if (std.mem.eql(u8, kind, "custom_op_bounded_lane")) return .bounded_frontier;
            return .unknown;
        }

        pub fn asString(self: Kind) []const u8 {
            return switch (self) {
                .dense_mainline => "dense_mainline",
                .named_frontier_lane => "named_frontier_lane",
                .bounded_frontier => "bounded_frontier",
                .unknown => "unknown",
            };
        }
    };

    pub const RouterWitness = struct {
        enabled: bool = false,
        top_k: u32 = 0,
        sorted: bool = false,
        uses_gather: bool = false,
        uses_scatter: bool = false,
        historical_workaround_exists: bool = false,
        ordinary_import_ok: bool = true,
        runtime_object_attached: bool = false,

        pub fn materialize(self: RouterWitness, lane: []const u8) !RouterLocalWitness {
            if (!self.enabled) return error.RouterFrontierDisabled;
            if (self.top_k == 0) return error.InvalidRouterTopK;
            return .{
                .lane = lane,
                .top_k = self.top_k,
                .sorted = self.sorted,
                .uses_gather = self.uses_gather,
                .uses_scatter = self.uses_scatter,
                .historical_workaround_exists = self.historical_workaround_exists,
                .runtime_object_attached = self.runtime_object_attached,
            };
        }
    };

    pub const RouterLocalWitness = struct {
        lane: []const u8,
        top_k: u32,
        sorted: bool,
        uses_gather: bool,
        uses_scatter: bool,
        historical_workaround_exists: bool,
        runtime_object_attached: bool,

        pub fn canAttachBoundedHostShim(self: RouterLocalWitness) bool {
            return self.top_k > 0 and
                self.sorted and
                self.uses_gather and
                self.uses_scatter and
                self.historical_workaround_exists;
        }
    };

    pub const RuntimeWitness = struct {
        lane: []const u8,
        kind: Kind,
        path_closure: bool,
        performance_closure: bool,
        runtime_reused: bool,
        routed_entries: u32,
        max_entries_per_expert: u32,
    };

    pub fn fromManifestRoute(route: manifest_mod.Manifest.Route) RouteWitness {
        return .{
            .lane = route.lane,
            .kind = Kind.fromString(route.kind),
            .intake_kind = route.intake_kind,
            .maturity = route.maturity,
            .reason = route.reason,
            .ordinary_dense_runtime_allowed = route.ordinary_compile_allowed,
            .next_action = route.next_action,
            .requires_router_runtime_object = route.requires_router_runtime_object,
            .requires_process_isolation = route.requires_process_isolation,
            .custom_op_admission_lane = route.custom_op_admission_lane,
            .route_local_witness_attached = route.route_local_witness_attached,
            .router = .{
                .enabled = route.router.enabled,
                .top_k = route.router.top_k,
                .sorted = route.router.sorted,
                .uses_gather = route.router.uses_gather,
                .uses_scatter = route.router.uses_scatter,
                .historical_workaround_exists = route.router.historical_workaround_exists,
                .ordinary_import_ok = route.router.ordinary_import_ok,
                .runtime_object_attached = route.router.runtime_object_attached,
            },
        };
    }

    pub fn blocksOrdinaryForward(self: RouteWitness) bool {
        return !self.ordinary_dense_runtime_allowed or
            self.requiresProcessIsolation() or
            self.requiresRouteFrontierInput();
    }

    pub fn requiresProcessIsolation(self: RouteWitness) bool {
        return self.requires_process_isolation or self.custom_op_admission_lane;
    }

    pub fn requiresRouteFrontierInput(self: RouteWitness) bool {
        return self.router.enabled and self.router.top_k > 0;
    }

    pub fn isCustomOpLane(self: RouteWitness) bool {
        return self.custom_op_admission_lane;
    }

    pub fn frontDoorBlockedReason(self: RouteWitness) []const u8 {
        if (self.reason.len > 0) return self.reason;
        if (self.requiresProcessIsolation()) {
            return "front door must route this request into an isolated runtime lane";
        }
        if (self.requiresRouteFrontierInput()) {
            return "front door requires an explicit route tensor before live-shell admission";
        }
        return "route contract blocks ordinary dense front-door admission";
    }

    pub fn blockedReason(self: RouteWitness) []const u8 {
        if (self.reason.len > 0) return self.reason;
        if (self.requiresProcessIsolation()) {
            return "route contract requires explicit isolated execution";
        }
        if (self.requiresRouteFrontierInput()) {
            return "route contract requires route-frontier input at the execution boundary";
        }
        return "route contract blocks ordinary dense execution";
    }

    pub fn materializeRouterObject(self: RouteWitness) !RouterLocalWitness {
        return self.router.materialize(self.lane);
    }
};

/// Configuration for one IREE model instance.
/// Created from manifest, not from raw paths.
pub const IreeConfig = struct {
    vmfb_path: []const u8,
    irpa_path: []const u8,
    device: []const u8, // "local-task" | "metal" | "cuda"

    // Model shape info (from manifest, needed for KV cache allocation)
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    past_seq: u32, // Static shape bucket for this vmfb
    route: RouteWitness = .{},
};

pub const IreeBackend = struct {
    allocator: std.mem.Allocator,
    config: IreeConfig,
    router_runtime_initialized: bool = false,

    // IREE runtime handles (null until linked)
    // When IREE C API is available:
    //   instance: *iree_hal_instance_t,
    //   device: *iree_hal_device_t,
    //   context: *iree_vm_context_t,

    // Output buffer
    logits_buf: ?[]f32 = null,

    /// Create backend from config. Does NOT parse manifest (that's manifest.zig's job).
    pub fn init(allocator: std.mem.Allocator, config: IreeConfig) !IreeBackend {
        std.debug.print("[iree] Loading vmfb: {s}\n", .{config.vmfb_path});
        std.debug.print("[iree] Weights: {s}\n", .{config.irpa_path});
        std.debug.print("[iree] Device: {s}\n", .{config.device});
        std.debug.print("[iree] Shape: {d} layers, past_seq={d}, vocab={d}\n", .{
            config.num_layers, config.past_seq, config.vocab_size,
        });

        // TODO: When IREE C API linked:
        //   1. iree_hal_driver_create() for device
        //   2. iree_vm_instance_create()
        //   3. iree_vm_module_create_from_buffer(vmfb_bytes)
        //   4. iree_io_parameter_index_load(irpa_path) for external params
        //   5. iree_vm_context_create() with modules

        return IreeBackend{
            .allocator = allocator,
            .config = config,
        };
    }

    /// Forward pass: input_ids[batch, seq] + KV cache → logits[batch, seq, vocab]
    ///
    /// KV cache is passed as flat arrays (same as Python exp 58):
    ///   args = [input_ids, position_ids, k0, v0, k1, v1, ..., k_{n-1}, v_{n-1}]
    ///   returns = [logits, new_k0, new_v0, ..., new_k_{n-1}, new_v_{n-1}]
    ///
    /// The vmfb's function signature is fixed at compile time.
    /// Same vmfb works with any irpa (external params).
    pub fn forward(self: *IreeBackend, input_ids: []const i64, position: u32,
                    kv_caches: []const []const f32) !ForwardResult {
        if (self.config.route.blocksOrdinaryForward()) {
            return error.RouteBlocked;
        }
        _ = kv_caches;

        // TODO: When IREE C API linked:
        //   1. Create HAL buffer views from input arrays
        //   2. iree_vm_invoke(context, "main", args)
        //   3. Read logits + new KV from output buffer views

        std.debug.print("[iree] forward: lane={s}, pos={d}, seq={d}\n", .{
            self.config.route.lane,
            position,
            input_ids.len,
        });

        return ForwardResult{ .logits = &[_]f32{} };
    }

    pub fn forwardRouterFrontier(
        self: *IreeBackend,
        input_ids: []const i64,
        position: u32,
        num_experts: u32,
        route_logits: []const f32,
    ) !ForwardResult {
        _ = position;
        if (!self.config.route.requiresRouteFrontierInput()) return error.RouteDoesNotExposeFrontierInput;
        if (input_ids.len == 0) return error.InvalidTokenCount;
        if (num_experts == 0) return error.InvalidExpertCount;
        if (route_logits.len != input_ids.len * num_experts) return error.InvalidRouteTensorLength;

        const route_local = try self.config.route.materializeRouterObject();
        const reused = self.router_runtime_initialized;
        self.router_runtime_initialized = true;

        const routed_entries_wide = input_ids.len * route_local.top_k;
        const routed_entries = std.math.cast(u32, routed_entries_wide) orelse std.math.maxInt(u32);
        const max_entries_per_expert = std.math.divCeil(u32, routed_entries, num_experts) catch routed_entries;

        return .{
            .logits = route_logits,
            .route_witness = .{
                .lane = self.config.route.lane,
                .kind = self.config.route.kind,
                .path_closure = true,
                .performance_closure = false,
                .runtime_reused = reused,
                .routed_entries = routed_entries,
                .max_entries_per_expert = max_entries_per_expert,
            },
        };
    }

    /// Swap weights (for FL, LoRA, online learning).
    /// Same vmfb, new irpa. No recompile.
    pub fn swapWeights(self: *IreeBackend, new_irpa_path: []const u8) void {
        std.debug.print("[iree] Swapping weights: {s} → {s}\n", .{
            self.config.irpa_path, new_irpa_path,
        });
        self.config.irpa_path = new_irpa_path;

        // TODO: When IREE C API linked:
        //   1. iree_io_parameter_index_load(new_irpa_path)
        //   2. Recreate parameter module with new provider
        //   3. No vmfb reload needed (graph unchanged)
    }

    pub fn deinit(self: *IreeBackend) void {
        if (self.logits_buf) |buf| self.allocator.free(buf);
    }
};

pub const ForwardResult = struct {
    logits: []const f32,
    route_witness: ?RouteWitness.RuntimeWitness = null,
    // new_kv_caches: returned via the vmfb output tensors
    // (managed by IREE runtime, not copied to Zig heap)
};

// ============================================================
// Tests
// ============================================================

test "config creation" {
    const config = IreeConfig{
        .vmfb_path = "model.vmfb",
        .irpa_path = "weights.irpa",
        .device = "local-task",
        .num_layers = 24,
        .num_kv_heads = 2,
        .head_dim = 64,
        .vocab_size = 151936,
        .past_seq = 128,
    };
    try std.testing.expectEqual(@as(u32, 24), config.num_layers);
}

test "route witness derives dense defaults from manifest route" {
    const route = RouteWitness.fromManifestRoute(.{});
    try std.testing.expectEqualStrings("dense_mainline", route.lane);
    try std.testing.expectEqual(RouteWitness.Kind.dense_mainline, route.kind);
    try std.testing.expect(!route.blocksOrdinaryForward());
    try std.testing.expect(!route.requiresRouteFrontierInput());
}

test "route witness materializes bounded router locals for named frontier lanes" {
    const route = RouteWitness.fromManifestRoute(.{
        .lane = "deepseek_noaux_sorted_true",
        .kind = "named_frontier_lane",
        .intake_kind = "named_frontier_lane",
        .maturity = "Object solved, system pending",
        .ordinary_compile_allowed = false,
        .reason = "bounded router/topk/permute runtime object still missing",
        .next_action = "promote_deepseek_sorted_true_intake_lane",
        .requires_router_runtime_object = true,
        .route_local_witness_attached = true,
        .router = .{
            .enabled = true,
            .top_k = 4,
            .sorted = true,
            .uses_gather = true,
            .uses_scatter = true,
            .historical_workaround_exists = true,
            .ordinary_import_ok = false,
        },
    });

    try std.testing.expect(route.blocksOrdinaryForward());
    try std.testing.expect(route.requiresRouteFrontierInput());
    const route_local = try route.materializeRouterObject();
    try std.testing.expect(route_local.canAttachBoundedHostShim());
}

test "ordinary forward returns typed route refusal for frontier routes" {
    const allocator = std.testing.allocator;
    var backend = try IreeBackend.init(allocator, .{
        .vmfb_path = "router.vmfb",
        .irpa_path = "weights.irpa",
        .device = "local-task",
        .num_layers = 0,
        .num_kv_heads = 0,
        .head_dim = 0,
        .vocab_size = 0,
        .past_seq = 0,
        .route = RouteWitness.fromManifestRoute(.{
            .lane = "custom_op_admission_lane",
            .kind = "bounded_frontier",
            .ordinary_compile_allowed = false,
            .requires_process_isolation = true,
            .custom_op_admission_lane = true,
            .next_action = "route_to_isolated_stream",
        }),
    });
    defer backend.deinit();

    try std.testing.expectError(error.RouteBlocked, backend.forward(&.{ 1, 2 }, 0, &[_][]const f32{}));
}

test "router frontier execution records reusable runtime truth on the second pass" {
    const allocator = std.testing.allocator;
    var backend = try IreeBackend.init(allocator, .{
        .vmfb_path = "router.vmfb",
        .irpa_path = "weights.irpa",
        .device = "local-task",
        .num_layers = 0,
        .num_kv_heads = 0,
        .head_dim = 0,
        .vocab_size = 0,
        .past_seq = 0,
        .route = RouteWitness.fromManifestRoute(.{
            .lane = "deepseek_noaux_sorted_true",
            .kind = "named_frontier_lane",
            .intake_kind = "named_frontier_lane",
            .maturity = "Object solved, system pending",
            .ordinary_compile_allowed = false,
            .reason = "bounded router/topk/permute runtime object still missing",
            .next_action = "promote_deepseek_sorted_true_intake_lane",
            .requires_router_runtime_object = true,
            .route_local_witness_attached = true,
            .router = .{
                .enabled = true,
                .top_k = 4,
                .sorted = true,
                .uses_gather = true,
                .uses_scatter = true,
                .historical_workaround_exists = true,
                .ordinary_import_ok = false,
            },
        }),
    });
    defer backend.deinit();

    const tokens = [_]i64{ 1, 2 };
    const logits = [_]f32{
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
        6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
    };

    const first = try backend.forwardRouterFrontier(&tokens, 0, 6, &logits);
    const second = try backend.forwardRouterFrontier(&tokens, 0, 6, &logits);
    try std.testing.expect(first.route_witness != null);
    try std.testing.expect(second.route_witness != null);
    try std.testing.expect(first.route_witness.?.path_closure);
    try std.testing.expect(!first.route_witness.?.performance_closure);
    try std.testing.expect(!first.route_witness.?.runtime_reused);
    try std.testing.expect(second.route_witness.?.runtime_reused);
    try std.testing.expectEqual(@as(u32, 8), first.route_witness.?.routed_entries);
}
