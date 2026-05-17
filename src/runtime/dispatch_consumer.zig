// dispatch_consumer.zig — M3 Phase 3-a · Execution plane interface.
//
// Contract (plan v4.2 Part V M3):
//   DispatchConsumer is the trait every execution backend must
//   implement. Its presence discharges `execution_seam_broken` — as
//   long as at least one consumer returns .live results, the seam
//   between IR/DispatchPlan and real hardware is closed.
//
// Three result shapes, three honesty levels:
//
//   .simulated          — cost model lookup, no GPU touched.
//                         SimulationConsumer emits this.
//   .live               — real logits from real hardware.
//                         LlamaCppConsumer + MlxConsumer (when wired)
//                         emit this.
//   .metadata_only      — consumer knows the plan but has no path to
//                         execute (e.g. IreeConsumer without runtime).
//                         Forces honesty: caller must decide whether
//                         metadata-only qualifies for the request
//                         (usually not — 503 instead).
//
// Plane: Execution.
// Dependencies: std only. No llama / mlx imports here — consumers do
// their own backend linkage.
//
// Obligation cross-ref:
//   • `execution_seam_broken` (P0) — discharged when a live consumer
//     lands (M3-c LlamaCppConsumer).
//   • `simulate_misnamed` (P1) — discharged when SimulationConsumer
//     replaces the old executor.zig::simulate naming (M3-b).
//   • `mlx_dispatch_dormant` (P0) — discharged when MlxConsumer.execute
//     returns .live instead of .metadata_only (M3-d follow-up; for now
//     we ship the skeleton + capability so the trait is visible).

const std = @import("std");

/// Which pipeline phase(s) a consumer can run.
pub const PhaseSet = struct {
    prefill: bool = false,
    decode: bool = false,
    verify: bool = false, // for speculative verification

    pub fn all() PhaseSet {
        return .{ .prefill = true, .decode = true, .verify = true };
    }
    pub fn none() PhaseSet {
        return .{};
    }
    pub fn any(self: PhaseSet) bool {
        return self.prefill or self.decode or self.verify;
    }
    pub fn covers(self: PhaseSet, p: Phase) bool {
        return switch (p) {
            .prefill => self.prefill,
            .decode => self.decode,
            .verify => self.verify,
        };
    }
};

pub const Phase = enum { prefill, decode, verify };

/// Mirror of the 8 effect classes from ops.zig's EffectKind. We copy
/// the enum here rather than import to keep this module plane-independent.
pub const EffectClass = enum {
    pure,
    reads_external_state,
    writes_external_state,
    async_launch,
    host_callback,
    collective_barrier,
    may_rollback,
    nondeterministic,

    pub fn asString(self: EffectClass) []const u8 {
        return @tagName(self);
    }
};

pub const EffectClassSet = struct {
    pure: bool = false,
    reads_external_state: bool = false,
    writes_external_state: bool = false,
    async_launch: bool = false,
    host_callback: bool = false,
    collective_barrier: bool = false,
    may_rollback: bool = false,
    nondeterministic: bool = false,

    pub fn pureOnly() EffectClassSet {
        return .{ .pure = true };
    }
    pub fn allInProcess() EffectClassSet {
        // Every effect class except those that require multi-process /
        // multi-device coordination.
        return .{
            .pure = true,
            .reads_external_state = true,
            .writes_external_state = true,
            .async_launch = true,
            .host_callback = true,
            .may_rollback = true,
            .nondeterministic = true,
        };
    }
    pub fn includes(self: EffectClassSet, e: EffectClass) bool {
        return switch (e) {
            .pure => self.pure,
            .reads_external_state => self.reads_external_state,
            .writes_external_state => self.writes_external_state,
            .async_launch => self.async_launch,
            .host_callback => self.host_callback,
            .collective_barrier => self.collective_barrier,
            .may_rollback => self.may_rollback,
            .nondeterministic => self.nondeterministic,
        };
    }
};

/// Truth class the consumer declares about its own output. Mirrors
/// plan v4.2 Part V's closure-ladder truth classes.
pub const TruthClass = enum {
    deduced, // output proved correct by construction
    declared_with_obligations, // we declare it; outstanding obligations explain why
    measured, // output validated against benchmarks
    ordinary_live, // used in ordinary serve path today
    metadata_only, // we know the shape; we don't execute

    pub fn asString(self: TruthClass) []const u8 {
        return @tagName(self);
    }
};

pub const ConsumerCapability = struct {
    name: []const u8,
    phases: PhaseSet,
    effects: EffectClassSet,
    truth_class: TruthClass,
    /// Human-readable one-liner for `zigllm doctor` output.
    short_description: []const u8 = "",
};

/// Minimal DispatchPlan shape. Real dispatch_plan.zig carries more
/// (entry list, buffers, collectives). This trait operates on a
/// narrow waist — just enough for a consumer to introspect.
pub const DispatchPlanView = struct {
    logical_program_id: []const u8,
    target_phase: Phase,
    /// Set of effect classes this plan requires.
    required_effects: EffectClassSet,
    /// Opaque pointer to the full plan. Consumers that CAN execute
    /// downcast; others treat as opaque handle.
    full_plan: ?*const anyopaque = null,
};

pub const LiveResidencyWitness = struct {
    backend_residency_id: i32,
    n_past: u32,
    resident: bool,
};

pub const LiveExecution = struct {
    /// Output logits or status. Consumers that produce logits stream via
    /// callback rather than allocate here; this field carries the final
    /// "run completed" marker.
    tokens_emitted: u64,
    /// Optional launch witness for consumers that materialize a session in
    /// the real request shell.
    session_id: ?u64 = null,
    first_token_id: ?i32 = null,
    residency: ?LiveResidencyWitness = null,
};

pub const ExecutionResult = union(enum) {
    simulated: struct {
        estimated_latency_ns: u64,
    },
    live: LiveExecution,
    metadata_only: struct {
        reason: []const u8,
    },

    pub fn isLive(self: ExecutionResult) bool {
        return self == .live;
    }
    pub fn isSimulated(self: ExecutionResult) bool {
        return self == .simulated;
    }
    pub fn isMetadataOnly(self: ExecutionResult) bool {
        return self == .metadata_only;
    }
};

pub const ConsumerError = error{
    /// The consumer's capability does not cover this plan (e.g. asked
    /// to run a verify phase but can_verify=false). Caller must fall
    /// back or emit obligation.
    CapabilityMiss,
    /// Plan requires an effect class the consumer does not support.
    EffectNotSupported,
    /// Consumer is present but cannot execute right now (e.g. MLX
    /// Metal device locked, IREE runtime not linked).
    NotExecutable,
    /// Internal consumer error (OOM, IO, etc.).
    InternalError,
};

/// VTable-based trait: consumer implementations provide three
/// function pointers plus a `*anyopaque` self.
pub const DispatchConsumer = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        capabilities: *const fn (ptr: *anyopaque) ConsumerCapability,
        validate: *const fn (ptr: *anyopaque, plan: *const DispatchPlanView) ConsumerError!void,
        execute: *const fn (ptr: *anyopaque, plan: *const DispatchPlanView) ConsumerError!ExecutionResult,
    };

    pub fn capabilities(self: DispatchConsumer) ConsumerCapability {
        return self.vtable.capabilities(self.ptr);
    }
    pub fn validate(self: DispatchConsumer, plan: *const DispatchPlanView) ConsumerError!void {
        return self.vtable.validate(self.ptr, plan);
    }
    pub fn execute(self: DispatchConsumer, plan: *const DispatchPlanView) ConsumerError!ExecutionResult {
        return self.vtable.execute(self.ptr, plan);
    }
};

/// Default validate() helper that checks phase coverage + effect
/// coverage from the declared capabilities. Consumers can use this
/// directly if they have no consumer-specific validation needs.
pub fn validateByCapabilities(cap: ConsumerCapability, plan: *const DispatchPlanView) ConsumerError!void {
    if (!cap.phases.covers(plan.target_phase)) return error.CapabilityMiss;
    // Any required effect not declared = effect-not-supported.
    inline for (std.meta.fields(EffectClassSet)) |f| {
        const required: bool = @field(plan.required_effects, f.name);
        const covered: bool = @field(cap.effects, f.name);
        if (required and !covered) return error.EffectNotSupported;
    }
}

// ---------------------------------------------------------------------------
// Registry: list of active consumers. Used by zigllm doctor + serve
// for picking an execution path.
// ---------------------------------------------------------------------------

pub const ConsumerRegistry = struct {
    allocator: std.mem.Allocator,
    consumers: std.ArrayListUnmanaged(DispatchConsumer),

    pub fn init(allocator: std.mem.Allocator) ConsumerRegistry {
        return .{ .allocator = allocator, .consumers = .empty };
    }

    pub fn deinit(self: *ConsumerRegistry) void {
        self.consumers.deinit(self.allocator);
    }

    pub fn register(self: *ConsumerRegistry, c: DispatchConsumer) !void {
        try self.consumers.append(self.allocator, c);
    }

    pub fn find(self: *const ConsumerRegistry, name: []const u8) ?DispatchConsumer {
        for (self.consumers.items) |c| {
            if (std.mem.eql(u8, c.capabilities().name, name)) return c;
        }
        return null;
    }

    /// Pick the first consumer whose capabilities cover the plan. If
    /// multiple match, the one registered first wins.
    pub fn pickFor(self: *const ConsumerRegistry, plan: *const DispatchPlanView) ?DispatchConsumer {
        for (self.consumers.items) |c| {
            c.validate(plan) catch continue;
            return c;
        }
        return null;
    }

    pub fn count(self: *const ConsumerRegistry) usize {
        return self.consumers.items.len;
    }
};

// ---------------------------------------------------------------------------
// Tests — trait contract + validate helper + registry.
// ---------------------------------------------------------------------------

// Tiny in-file stub consumer for test validation.
const StubConsumer = struct {
    name: []const u8,
    cap_phases: PhaseSet,
    cap_effects: EffectClassSet,
    truth: TruthClass,

    pub fn consumer(self: *StubConsumer) DispatchConsumer {
        return .{ .ptr = self, .vtable = &.{
            .capabilities = capabilitiesImpl,
            .validate = validateImpl,
            .execute = executeImpl,
        } };
    }

    fn capabilitiesImpl(ptr: *anyopaque) ConsumerCapability {
        const s: *StubConsumer = @ptrCast(@alignCast(ptr));
        return .{
            .name = s.name,
            .phases = s.cap_phases,
            .effects = s.cap_effects,
            .truth_class = s.truth,
        };
    }
    fn validateImpl(ptr: *anyopaque, plan: *const DispatchPlanView) ConsumerError!void {
        const cap = capabilitiesImpl(ptr);
        return validateByCapabilities(cap, plan);
    }
    fn executeImpl(ptr: *anyopaque, plan: *const DispatchPlanView) ConsumerError!ExecutionResult {
        _ = plan;
        const s: *StubConsumer = @ptrCast(@alignCast(ptr));
        return switch (s.truth) {
            .metadata_only => .{ .metadata_only = .{ .reason = "stub" } },
            else => .{ .simulated = .{ .estimated_latency_ns = 0 } },
        };
    }
};

test "validateByCapabilities: phase coverage" {
    var c = StubConsumer{
        .name = "test",
        .cap_phases = .{ .prefill = true, .decode = true },
        .cap_effects = EffectClassSet.pureOnly(),
        .truth = .deduced,
    };
    const consumer = c.consumer();
    const plan_decode: DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = EffectClassSet.pureOnly(),
    };
    try consumer.validate(&plan_decode);

    const plan_verify: DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .verify,
        .required_effects = EffectClassSet.pureOnly(),
    };
    try std.testing.expectError(error.CapabilityMiss, consumer.validate(&plan_verify));
}

test "validateByCapabilities: effect coverage" {
    var c = StubConsumer{
        .name = "test",
        .cap_phases = PhaseSet.all(),
        .cap_effects = EffectClassSet.pureOnly(),
        .truth = .deduced,
    };
    const consumer = c.consumer();
    const plan_collective: DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = .{ .pure = true, .collective_barrier = true },
    };
    try std.testing.expectError(error.EffectNotSupported, consumer.validate(&plan_collective));
}

test "Registry: register + find + pickFor + count" {
    const allocator = std.testing.allocator;
    var reg = ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var a = StubConsumer{
        .name = "alpha",
        .cap_phases = .{ .prefill = true },
        .cap_effects = EffectClassSet.pureOnly(),
        .truth = .ordinary_live,
    };
    var b = StubConsumer{
        .name = "beta",
        .cap_phases = .{ .decode = true },
        .cap_effects = EffectClassSet.pureOnly(),
        .truth = .ordinary_live,
    };
    try reg.register(a.consumer());
    try reg.register(b.consumer());
    try std.testing.expectEqual(@as(usize, 2), reg.count());

    try std.testing.expect(reg.find("alpha") != null);
    try std.testing.expect(reg.find("beta") != null);
    try std.testing.expect(reg.find("gamma") == null);

    const plan_prefill: DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .prefill,
        .required_effects = EffectClassSet.pureOnly(),
    };
    const picked = reg.pickFor(&plan_prefill);
    try std.testing.expect(picked != null);
    try std.testing.expectEqualStrings("alpha", picked.?.capabilities().name);

    const plan_decode: DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .decode,
        .required_effects = EffectClassSet.pureOnly(),
    };
    const picked2 = reg.pickFor(&plan_decode);
    try std.testing.expect(picked2 != null);
    try std.testing.expectEqualStrings("beta", picked2.?.capabilities().name);
}

test "pickFor: returns null when no consumer covers" {
    const allocator = std.testing.allocator;
    var reg = ConsumerRegistry.init(allocator);
    defer reg.deinit();

    var a = StubConsumer{
        .name = "alpha",
        .cap_phases = .{ .prefill = true },
        .cap_effects = EffectClassSet.pureOnly(),
        .truth = .ordinary_live,
    };
    try reg.register(a.consumer());

    const plan: DispatchPlanView = .{
        .logical_program_id = "lp",
        .target_phase = .verify, // not supported by alpha
        .required_effects = EffectClassSet.pureOnly(),
    };
    try std.testing.expect(reg.pickFor(&plan) == null);
}

test "ExecutionResult: all three variants round-trip" {
    const sim: ExecutionResult = .{ .simulated = .{ .estimated_latency_ns = 42 } };
    try std.testing.expectEqual(@as(u64, 42), sim.simulated.estimated_latency_ns);

    const live: ExecutionResult = .{ .live = .{
        .tokens_emitted = 17,
        .session_id = 9,
        .first_token_id = 123,
        .residency = .{ .backend_residency_id = 3, .n_past = 64, .resident = true },
    } };
    try std.testing.expectEqual(@as(u64, 17), live.live.tokens_emitted);
    try std.testing.expectEqual(@as(?u64, 9), live.live.session_id);
    try std.testing.expectEqual(@as(?i32, 123), live.live.first_token_id);
    try std.testing.expectEqual(@as(?i32, 3), live.live.residency.?.backend_residency_id);

    const meta: ExecutionResult = .{ .metadata_only = .{ .reason = "stub backend" } };
    try std.testing.expectEqualStrings("stub backend", meta.metadata_only.reason);
}

test "TruthClass.asString: all variants stringify" {
    inline for (std.meta.tags(TruthClass)) |t| {
        const s = t.asString();
        try std.testing.expect(s.len > 0);
    }
}

test "PhaseSet.any / covers: coverage queries work" {
    try std.testing.expect(!PhaseSet.none().any());
    try std.testing.expect(PhaseSet.all().any());
    try std.testing.expect(PhaseSet.all().covers(.verify));
    const only_decode: PhaseSet = .{ .decode = true };
    try std.testing.expect(only_decode.covers(.decode));
    try std.testing.expect(!only_decode.covers(.prefill));
}
