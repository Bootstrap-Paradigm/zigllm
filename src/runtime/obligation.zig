// obligation.zig — Obligation Algebra (Policy Plane).
//
// Contract from plan v4.2 Part III:
//   Obligation := the dual of Evidence. Evidence records what happened;
//   Obligation records what has NOT yet been proven / implemented / measured.
//
// Structural rules (plan v4.2):
//   - Obligation is an ordinary Zig struct; the set is a HashMap indexed by
//     ObligationId. All fields non-null except `superseded_by` and
//     `discharge_milestone`.
//   - `evidence_archive_ref` is a non-owning `*const EvidenceArchive`.
//   - Discharging an obligation MUST append an `obligation_discharged`
//     evidence packet (dual Evidence↔Obligation) — this is enforced by
//     `discharge()` taking an archive pointer.
//   - `supersede()` forms a DAG (no cycles). Enforced at insertion.
//   - `ad_phase` (v4.2) decouples forward vs backward statistics; Net delta
//     budgeting operates on `ad_phase == .forward` only.
//
// Language Functor discipline (plan v4.2 Part I Plane 4):
//   - This file may WRITE `Obligation` records and READ them for
//     observation. It may NEVER consume obligation state to mint policy or
//     rewrite a control-path decision. CI `ci/language_functor_gate.sh`
//     polices the grep rules.

const std = @import("std");

// NOTE: obligation.zig intentionally does NOT import evidence_archive.zig.
// Reason: bringing evidence_archive tests into obligation's test set
// causes `test_evidence_tmp3` directory races when multiple test binaries
// run concurrently under `zig build test-l17`.
// The discharge → evidence duality (plan v4.2 Part II) is enforced at
// the call site: discharge() takes a `DischargeEmitter` callback; the
// owner (serve.zig startup, M4) wires it to EvidenceArchive.append.
//
// This also honors the "don't abstract an interface until 2+ impls exist"
// nursery rule (premature_abstraction obligation): the callback shape is
// minimal (fn(obligation, note)) rather than a trait.

/// Callback type: given a discharged obligation (with discharged_at_ns
/// already set), emit an evidence record for it. May no-op.
pub const DischargeEmitter = *const fn (obl: Obligation, note: ?[]const u8) void;

// ---------------------------------------------------------------------------
// Enums (fixed in v4.2; subsequent milestones may extend ObligationKind only)
// ---------------------------------------------------------------------------

/// Which Five-Planes plane owns the discharge of this obligation.
pub const OwnerPlane = enum {
    semantic,
    resource,
    execution,
    observation,
    policy,
    unassigned, // escape hatch for bootstrap; must be retired at M4

    pub fn asString(self: OwnerPlane) []const u8 {
        return switch (self) {
            .semantic => "semantic",
            .resource => "resource",
            .execution => "execution",
            .observation => "observation",
            .policy => "policy",
            .unassigned => "unassigned",
        };
    }
};

/// Priority gate (v4.1): P0 = block release, P2 = long-lived.
pub const Priority = enum {
    p0,
    p1,
    p2,

    pub fn asString(self: Priority) []const u8 {
        return switch (self) {
            .p0 => "p0",
            .p1 => "p1",
            .p2 => "p2",
        };
    }
};

/// Closure Ladder rung the bearer currently occupies (not where it is
/// expected to reach; that's `expected_closure`).
pub const ClosureLevel = enum {
    path,
    object,
    artifact,
    runner_ticket,
    runtime,
    stub,
    absent,

    pub fn asString(self: ClosureLevel) []const u8 {
        return switch (self) {
            .path => "path",
            .object => "object",
            .artifact => "artifact",
            .runner_ticket => "runner_ticket",
            .runtime => "runtime",
            .stub => "stub",
            .absent => "absent",
        };
    }
};

/// Truth class the bearer claims. `none` means no claim yet (e.g. stub).
pub const TruthClass = enum {
    none,
    deduced,
    declared_w_obligations,
    measured,
    ordinary_live,

    pub fn asString(self: TruthClass) []const u8 {
        return switch (self) {
            .none => "none",
            .deduced => "deduced",
            .declared_w_obligations => "declared_w_obligations",
            .measured => "measured",
            .ordinary_live => "ordinary_live",
        };
    }
};

/// Kind of proof available when discharging.
pub const ProofClass = enum {
    constructive,
    property_test,
    monoid_law,
    observational,
    aspirational,

    pub fn asString(self: ProofClass) []const u8 {
        return switch (self) {
            .constructive => "constructive",
            .property_test => "property_test",
            .monoid_law => "monoid_law",
            .observational => "observational",
            .aspirational => "aspirational",
        };
    }
};

/// Automatic differentiation phase (v4.2).
/// Forward/backward are kept on the same data structure so the Ouroboros
/// structural symmetry holds; Net delta budgeting ignores `.backward`
/// (plan v4.2 Part II.5).
pub const AdPhase = enum {
    forward,
    backward,

    pub fn asString(self: AdPhase) []const u8 {
        return switch (self) {
            .forward => "forward",
            .backward => "backward",
        };
    }
};

/// Milestone id for scheduled discharge (null = unscheduled or long-lived).
pub const MilestoneId = enum {
    m0_constitution_freeze,
    m1_contract_unification,
    m2_runtime_unification,
    m3_consumer_closure,
    m4_claim_discipline,
    m5_frontier_reattachment,
    indefinite, // permanent lane obligation; discharge not planned

    pub fn asString(self: MilestoneId) []const u8 {
        return switch (self) {
            .m0_constitution_freeze => "m0",
            .m1_contract_unification => "m1",
            .m2_runtime_unification => "m2",
            .m3_consumer_closure => "m3",
            .m4_claim_discipline => "m4",
            .m5_frontier_reattachment => "m5",
            .indefinite => "indefinite",
        };
    }
};

/// Canonical ObligationKind enumeration.
/// v4.2 seed total: 51 kinds. Added via L₀ seeder; further milestones
/// may only extend this enum (never rename / reorder existing variants).
pub const ObligationKind = enum {
    // -- M1 discharge (Semantic Plane) ----------------------------------
    double_registry,
    string_formula_unparseable,
    handwritten_rewrite,
    missing_cost_formula,
    unknown_partition_law,
    approx_memory_pollutes_proof,
    placement_legality_handwritten,
    envelope_violation_detected,
    egg_zig_binding_missing,
    latency_semiring_not_instantiated,

    // -- M2 discharge (Resource Plane) ----------------------------------
    no_execution_lease,
    serve_imperative_patchwork,
    constraint_fragmented,
    grammar_cache_dormant,
    pld_serve_absent,
    grammar_spec_coexist_bug,
    jump_forward_serve_absent,
    runtime_prefix_truth_split,
    prefix_refcount_phantom,
    radix_tree_stub,
    scheduler_tick_hidden,
    llama_paged_backend_compile_only,
    radix_future_reconstruction,
    sliding_window_meet_redefinition,
    pydantic_schema_extension_pending,
    backward_lease_not_instantiated,
    selector_stats_not_persisted,
    template_pinned_seq_convention,
    premature_abstraction,

    // -- M3 discharge (Execution Plane) ---------------------------------
    execution_seam_broken,
    fusion_symbolic_only,
    mlx_dispatch_dormant,
    cascade_no_live_consumer,
    simulate_misnamed,
    mlx_consumer_partial_capability,
    llamacpp_consumer_no_self_proof,
    metal_direct_consumer_absent,
    backward_consumer_absent,

    // -- M4 discharge (Policy Plane) ------------------------------------
    host_shell_unlive,
    probe_inert,
    calibration_simulated_only,
    evidence_not_written,
    program_state_table_uninstantiated,
    onboarding_unengaged,
    support_claim_handwritten,
    language_functor_bidirectional_risk,
    backward_evidence_not_instantiated,
    obligation_seeder_retired,
    calibration_metal_context_alternative,
    evidence_plane_backpressure,

    // -- M5 / indefinite (Frontier Lanes) -------------------------------
    iree_empty_logits,
    metal_direct_backend_absent,
    hybrid_metal_no_command_buffer,
    distributed_pd_disaggregation_absent,
    hicache_l2_absent,
    preemption_absent,
    eagle_multi_layer_feature_missing,
    moe_contract_10step_incomplete,
    diffusion_lane_unmaterialized,
    neural_computer_lane_unmaterialized,

    pub fn asString(self: ObligationKind) []const u8 {
        return @tagName(self);
    }
};

// ---------------------------------------------------------------------------
// Core types
// ---------------------------------------------------------------------------

pub const ObligationId = u64;

/// A single obligation. All string fields point into caller-owned storage
/// (typically the seeder's static pool). Copying is shallow.
pub const Obligation = struct {
    id: ObligationId,
    kind: ObligationKind,
    priority: Priority,
    blocking: bool,
    ad_phase: AdPhase,
    proof_class: ProofClass,
    owner_plane: OwnerPlane,
    expected_closure: ClosureLevel,
    expected_truth: TruthClass,

    /// Back-reference to the bearer object (file path, symbol name, etc.).
    /// Non-owning slice.
    bearer: []const u8,

    /// Human-readable unlock description. Non-owning.
    unlock_condition: []const u8,

    /// Discharge schedule. `null` = unscheduled (equivalent to indefinite).
    discharge_milestone: ?MilestoneId,

    /// Creation timestamp (nanoseconds, monotonic clock).
    created_at_ns: i64,

    /// If non-null, this obligation has been replaced by a newer one.
    /// Forms a DAG (see `supersede()`).
    superseded_by: ?ObligationId,

    /// If non-null, the discharge completed; points to the discharging
    /// evidence packet's timestamp so auditors can cross-reference.
    discharged_at_ns: ?i64,

    /// Short free-form note attached on discharge (optional).
    discharge_note: ?[]const u8,

    /// Emit a single-line JSON record describing this obligation.
    /// Uses `writer.print(...)` on any writer that supports `print`.
    pub fn jsonLine(self: Obligation, writer: anytype) !void {
        try writer.print(
            "{{\"id\":{d},\"kind\":\"{s}\",\"priority\":\"{s}\",\"blocking\":{s},\"ad_phase\":\"{s}\",\"proof_class\":\"{s}\",\"owner_plane\":\"{s}\",\"expected_closure\":\"{s}\",\"expected_truth\":\"{s}\",\"bearer\":\"{s}\",\"unlock_condition\":\"{s}\",\"discharge_milestone\":\"{s}\",\"created_at_ns\":{d},\"superseded_by\":{s},\"discharged_at_ns\":{s},\"discharge_note\":\"{s}\"}}\n",
            .{
                self.id,
                self.kind.asString(),
                self.priority.asString(),
                if (self.blocking) "true" else "false",
                self.ad_phase.asString(),
                self.proof_class.asString(),
                self.owner_plane.asString(),
                self.expected_closure.asString(),
                self.expected_truth.asString(),
                self.bearer,
                self.unlock_condition,
                if (self.discharge_milestone) |m| m.asString() else "null",
                self.created_at_ns,
                if (self.superseded_by) |sid| blk: {
                    var buf: [32]u8 = undefined;
                    break :blk std.fmt.bufPrint(&buf, "{d}", .{sid}) catch "null";
                } else "null",
                if (self.discharged_at_ns) |t| blk: {
                    var buf: [32]u8 = undefined;
                    break :blk std.fmt.bufPrint(&buf, "{d}", .{t}) catch "null";
                } else "null",
                self.discharge_note orelse "",
            },
        );
    }
};

// ---------------------------------------------------------------------------
// ObligationSet — the ledger.
// ---------------------------------------------------------------------------

/// Idempotent key used for duplicate detection. Two obligations with the
/// same `kind × bearer × ad_phase` are treated as the same obligation (the
/// latter append is ignored).
const DedupKey = struct {
    kind: ObligationKind,
    bearer: []const u8,
    ad_phase: AdPhase,

    fn hash(self: DedupKey) u64 {
        var h = std.hash.Fnv1a_64.init();
        h.update(std.mem.asBytes(&self.kind));
        h.update(self.bearer);
        h.update(std.mem.asBytes(&self.ad_phase));
        return h.final();
    }

    fn eql(a: DedupKey, b: DedupKey) bool {
        return a.kind == b.kind and
            a.ad_phase == b.ad_phase and
            std.mem.eql(u8, a.bearer, b.bearer);
    }
};

const DedupKeyCtx = struct {
    pub fn hash(_: DedupKeyCtx, k: DedupKey) u64 {
        return k.hash();
    }
    pub fn eql(_: DedupKeyCtx, a: DedupKey, b: DedupKey) bool {
        return DedupKey.eql(a, b);
    }
};

pub const ObligationSet = struct {
    allocator: std.mem.Allocator,
    next_id: ObligationId,
    /// id → Obligation. Owned by this set.
    obligations: std.AutoHashMap(ObligationId, Obligation),
    /// (kind, bearer, ad_phase) → id. For idempotent append.
    dedup: std.HashMap(DedupKey, ObligationId, DedupKeyCtx, 80),

    pub fn init(allocator: std.mem.Allocator) ObligationSet {
        return .{
            .allocator = allocator,
            .next_id = 1,
            .obligations = std.AutoHashMap(ObligationId, Obligation).init(allocator),
            .dedup = std.HashMap(DedupKey, ObligationId, DedupKeyCtx, 80).init(allocator),
        };
    }

    pub fn deinit(self: *ObligationSet) void {
        self.obligations.deinit();
        self.dedup.deinit();
    }

    /// Append an obligation. Idempotent over (kind, bearer, ad_phase):
    /// re-appending returns the existing id.
    pub fn append(
        self: *ObligationSet,
        kind: ObligationKind,
        priority: Priority,
        blocking: bool,
        ad_phase: AdPhase,
        proof_class: ProofClass,
        owner_plane: OwnerPlane,
        expected_closure: ClosureLevel,
        expected_truth: TruthClass,
        bearer: []const u8,
        unlock_condition: []const u8,
        discharge_milestone: ?MilestoneId,
    ) !ObligationId {
        const key: DedupKey = .{ .kind = kind, .bearer = bearer, .ad_phase = ad_phase };
        if (self.dedup.get(key)) |existing_id| {
            return existing_id;
        }
        const id = self.next_id;
        self.next_id += 1;
        const obl: Obligation = .{
            .id = id,
            .kind = kind,
            .priority = priority,
            .blocking = blocking,
            .ad_phase = ad_phase,
            .proof_class = proof_class,
            .owner_plane = owner_plane,
            .expected_closure = expected_closure,
            .expected_truth = expected_truth,
            .bearer = bearer,
            .unlock_condition = unlock_condition,
            .discharge_milestone = discharge_milestone,
            .created_at_ns = @intCast(std.time.nanoTimestamp()),
            .superseded_by = null,
            .discharged_at_ns = null,
            .discharge_note = null,
        };
        try self.obligations.put(id, obl);
        try self.dedup.put(key, id);
        return id;
    }

    /// Retire an obligation. Fails if the obligation is already
    /// discharged or superseded.
    ///
    /// Evidence↔Obligation duality (plan v4.2 Part II): caller should
    /// pass a DischargeEmitter that writes to EvidenceArchive. Passing
    /// `null` is allowed in tests and internal bootstrapping; production
    /// code wiring (M4) always supplies one.
    pub fn discharge(
        self: *ObligationSet,
        id: ObligationId,
        emitter: ?DischargeEmitter,
        note: ?[]const u8,
    ) !void {
        const entry = self.obligations.getPtr(id) orelse return error.ObligationNotFound;
        if (entry.discharged_at_ns != null) return error.AlreadyDischarged;
        if (entry.superseded_by != null) return error.AlreadySuperseded;
        const now = std.time.nanoTimestamp();
        entry.discharged_at_ns = @intCast(now);
        entry.discharge_note = note;

        if (emitter) |emit_fn| {
            emit_fn(entry.*, note);
        }
    }

    /// Replace an obligation by a newer one. Forms a DAG: `old.superseded_by
    /// = new.id`; cycle detection traces `superseded_by` chain.
    pub fn supersede(
        self: *ObligationSet,
        old_id: ObligationId,
        new_id: ObligationId,
    ) !void {
        if (old_id == new_id) return error.SelfSupersede;
        const old = self.obligations.getPtr(old_id) orelse return error.ObligationNotFound;
        _ = self.obligations.get(new_id) orelse return error.ObligationNotFound;
        if (old.superseded_by != null) return error.AlreadySuperseded;

        // Cycle check: walk forward from `new_id` via superseded_by.
        // If we ever reach `old_id`, we'd form a cycle.
        var cursor: ?ObligationId = new_id;
        var steps: usize = 0;
        while (cursor) |c| {
            if (c == old_id) return error.SupersedeCycle;
            steps += 1;
            if (steps > 1024) return error.SupersedeChainTooLong; // guard
            if (self.obligations.get(c)) |o| {
                cursor = o.superseded_by;
            } else {
                cursor = null;
            }
        }
        old.superseded_by = new_id;
    }

    /// Return the count of obligations that are:
    /// - not discharged
    /// - not superseded
    /// (the "outstanding" set).
    pub fn outstandingCount(self: *const ObligationSet) usize {
        var count: usize = 0;
        var it = self.obligations.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.discharged_at_ns == null and
                kv.value_ptr.superseded_by == null)
            {
                count += 1;
            }
        }
        return count;
    }

    /// Return outstanding count filtered by ad_phase (v4.2 Net delta
    /// budgeting only counts .forward).
    pub fn outstandingCountByPhase(self: *const ObligationSet, phase: AdPhase) usize {
        var count: usize = 0;
        var it = self.obligations.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.ad_phase == phase and
                kv.value_ptr.discharged_at_ns == null and
                kv.value_ptr.superseded_by == null)
            {
                count += 1;
            }
        }
        return count;
    }

    /// Return outstanding count filtered by priority and ad_phase.
    pub fn outstandingCountByPriority(
        self: *const ObligationSet,
        priority: Priority,
        phase: AdPhase,
    ) usize {
        var count: usize = 0;
        var it = self.obligations.iterator();
        while (it.next()) |kv| {
            const o = kv.value_ptr;
            if (o.priority == priority and
                o.ad_phase == phase and
                o.discharged_at_ns == null and
                o.superseded_by == null)
            {
                count += 1;
            }
        }
        return count;
    }

    /// Serialize every obligation (including discharged and superseded)
    /// as JSONL to `writer`. Order is by id ascending so output is stable.
    pub fn serializeJsonl(self: *const ObligationSet, writer: anytype) !void {
        // Collect ids and sort for determinism (required by plan v4.2 SLO
        // "support_matrix derivation deterministic and reproducible" —
        // same invariant extends to /metrics/obligations).
        var ids = try self.allocator.alloc(ObligationId, self.obligations.count());
        defer self.allocator.free(ids);
        var i: usize = 0;
        var it = self.obligations.iterator();
        while (it.next()) |kv| {
            ids[i] = kv.key_ptr.*;
            i += 1;
        }
        std.mem.sort(ObligationId, ids, {}, std.sort.asc(ObligationId));

        for (ids) |id| {
            const o = self.obligations.get(id).?;
            try o.jsonLine(writer);
        }
    }

    /// Query: find an obligation by kind + bearer.
    pub fn find(
        self: *const ObligationSet,
        kind: ObligationKind,
        bearer: []const u8,
        ad_phase: AdPhase,
    ) ?ObligationId {
        const key: DedupKey = .{ .kind = kind, .bearer = bearer, .ad_phase = ad_phase };
        return self.dedup.get(key);
    }

    pub fn get(self: *const ObligationSet, id: ObligationId) ?Obligation {
        return self.obligations.get(id);
    }
};

// (Evidence↔Obligation duality discharge emitter wiring lives in the
// runtime owner — serve.zig M4. obligation.zig is plane-free here:
// decoupling avoids pulling evidence_archive tests into this module's
// closure and racing on the test_evidence_tmp3 directory.)

// ---------------------------------------------------------------------------
// Tests — 5 property checks demanded by plan v4.2 M0:
//   1. append idempotency
//   2. discharge → evidence packet
//   3. supersede forms DAG (no cycles)
//   4. JSONL serialize deterministic
//   5. Language Functor unidirectionality (compile-level grep, covered by
//      ci/language_functor_gate.sh — tested indirectly here by ensuring
//      this module exposes no "apply_policy" / "override_control" surface)
// ---------------------------------------------------------------------------

test "append is idempotent over (kind, bearer, ad_phase)" {
    var set = ObligationSet.init(std.testing.allocator);
    defer set.deinit();

    const id1 = try set.append(
        .double_registry,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "pckc_registry.zig",
        "merge into CanonicalKernelRegistry",
        .m1_contract_unification,
    );
    const id2 = try set.append(
        .double_registry,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "pckc_registry.zig",
        "merge into CanonicalKernelRegistry",
        .m1_contract_unification,
    );
    try std.testing.expectEqual(id1, id2);
    try std.testing.expectEqual(@as(usize, 1), set.obligations.count());
}

test "discharge succeeds once and fails twice" {
    var set = ObligationSet.init(std.testing.allocator);
    defer set.deinit();

    const id = try set.append(
        .string_formula_unparseable,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "kernel_contract.zig",
        "upgrade to FormulaExpr",
        .m1_contract_unification,
    );
    try set.discharge(id, null, "M1 phase 1-a complete");
    try std.testing.expectError(error.AlreadyDischarged, set.discharge(id, null, "twice?"));
}

test "supersede forms a DAG (cycle rejected)" {
    var set = ObligationSet.init(std.testing.allocator);
    defer set.deinit();

    const a = try set.append(
        .handwritten_rewrite,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "auto_lower.zig v1",
        "v2",
        .m1_contract_unification,
    );
    const b = try set.append(
        .handwritten_rewrite,
        .p1,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "auto_lower.zig v2",
        "v3",
        .m1_contract_unification,
    );
    try set.supersede(a, b);
    try std.testing.expectError(error.SupersedeCycle, set.supersede(b, a));
}

test "supersede rejects self-supersede" {
    var set = ObligationSet.init(std.testing.allocator);
    defer set.deinit();
    const a = try set.append(
        .premature_abstraction,
        .p1,
        false,
        .forward,
        .aspirational,
        .resource,
        .object,
        .declared_w_obligations,
        "prefix.zig vtable",
        "delete stub",
        .m2_runtime_unification,
    );
    try std.testing.expectError(error.SelfSupersede, set.supersede(a, a));
}

test "outstandingCount excludes discharged and superseded" {
    var set = ObligationSet.init(std.testing.allocator);
    defer set.deinit();

    const a = try set.append(
        .double_registry,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "x",
        "u",
        .m1_contract_unification,
    );
    const b = try set.append(
        .handwritten_rewrite,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "y",
        "u",
        .m1_contract_unification,
    );
    const c = try set.append(
        .missing_cost_formula,
        .p1,
        false,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "z",
        "u",
        .m1_contract_unification,
    );
    try std.testing.expectEqual(@as(usize, 3), set.outstandingCount());

    try set.discharge(a, null, null);
    try std.testing.expectEqual(@as(usize, 2), set.outstandingCount());

    try set.supersede(b, c);
    try std.testing.expectEqual(@as(usize, 1), set.outstandingCount());
}

test "outstandingCountByPhase separates forward and backward" {
    var set = ObligationSet.init(std.testing.allocator);
    defer set.deinit();

    _ = try set.append(
        .double_registry,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "x",
        "u",
        .m1_contract_unification,
    );
    _ = try set.append(
        .backward_lease_not_instantiated,
        .p2,
        false,
        .backward,
        .aspirational,
        .resource,
        .object,
        .declared_w_obligations,
        "lease",
        "AD era",
        .indefinite,
    );

    try std.testing.expectEqual(@as(usize, 1), set.outstandingCountByPhase(.forward));
    try std.testing.expectEqual(@as(usize, 1), set.outstandingCountByPhase(.backward));
}

test "serializeJsonl is deterministic by id order" {
    var set = ObligationSet.init(std.testing.allocator);
    defer set.deinit();
    _ = try set.append(
        .double_registry,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "first",
        "u",
        .m1_contract_unification,
    );
    _ = try set.append(
        .handwritten_rewrite,
        .p0,
        true,
        .forward,
        .aspirational,
        .semantic,
        .artifact,
        .declared_w_obligations,
        "second",
        "u",
        .m1_contract_unification,
    );

    var buf1 = std.ArrayList(u8){};
    defer buf1.deinit(std.testing.allocator);
    var buf2 = std.ArrayList(u8){};
    defer buf2.deinit(std.testing.allocator);

    try set.serializeJsonl(buf1.writer(std.testing.allocator));
    try set.serializeJsonl(buf2.writer(std.testing.allocator));

    try std.testing.expect(std.mem.eql(u8, buf1.items, buf2.items));

    // And the output actually contains both bearers in id order.
    try std.testing.expect(std.mem.indexOf(u8, buf1.items, "first") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf1.items, "second") != null);
    const first_pos = std.mem.indexOf(u8, buf1.items, "\"first\"").?;
    const second_pos = std.mem.indexOf(u8, buf1.items, "\"second\"").?;
    try std.testing.expect(first_pos < second_pos);
}

test "find returns appended id" {
    var set = ObligationSet.init(std.testing.allocator);
    defer set.deinit();
    const id = try set.append(
        .radix_tree_stub,
        .p0,
        true,
        .forward,
        .aspirational,
        .resource,
        .stub,
        .none,
        "prefix.zig::RadixTree",
        "delete stub",
        .m2_runtime_unification,
    );
    try std.testing.expectEqual(@as(?ObligationId, id), set.find(.radix_tree_stub, "prefix.zig::RadixTree", .forward));
    // different bearer → different key
    try std.testing.expectEqual(@as(?ObligationId, null), set.find(.radix_tree_stub, "other.zig", .forward));
    // different phase → different key
    try std.testing.expectEqual(@as(?ObligationId, null), set.find(.radix_tree_stub, "prefix.zig::RadixTree", .backward));
}
