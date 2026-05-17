const std = @import("std");
const backend_mod = @import("backend/iree/backend.zig");
const admission_mod = @import("backend/iree/admission.zig");
const decision_mod = @import("kernel_decision_plan.zig");
const request_mod = @import("request_witness.zig");
const family_mod = @import("ir/family_witness.zig");
const ops = @import("ir/ops.zig");
const binding_mod = @import("runtime/execution_binding.zig");
const numerics_mod = @import("runtime/numerics_witness.zig");
const cost_mod = @import("runtime/cost_witness.zig");
const coststore = @import("runtime/coststore.zig");
const bucket_mod = @import("runtime/bucket_runtime.zig");
const pst = @import("runtime/program_state_table.zig");
const evidence = @import("runtime/evidence_archive.zig");
const detect = @import("intake/arch/detect.zig");
const gguf = @import("intake/gguf_reader.zig");
const bridge = @import("runtime/execution_binding_bridge.zig");
const dc = @import("runtime/dispatch_consumer.zig");
const consumers = @import("runtime/consumers.zig");

pub const IdentityTruth = enum {
    compiler_derived,
    serve_fallback,

    pub fn asString(self: IdentityTruth) []const u8 {
        return switch (self) {
            .compiler_derived => "compiler_derived",
            .serve_fallback => "serve_fallback",
        };
    }
};

pub const RuntimeConfig = struct {
    model_path: []const u8,
    n_ctx: u32,
    backend: []const u8 = "llamacpp",
    consumer: []const u8 = "llamacpp",
    route: backend_mod.RouteWitness = .{},
    evidence_root: []const u8 = "/tmp/zigllm_serve_evidence",
};

pub const Runtime = struct {
    allocator: std.mem.Allocator,
    logical_program_id: []const u8,
    identity_truth: IdentityTruth,
    backend: []const u8,
    consumer: []const u8,
    route: backend_mod.RouteWitness,
    bucket_catalog: BucketCatalog,
    program_state_table: pst.ProgramStateTable,
    program_state: *pst.ProgramState,
    evidence_archive: evidence.EvidenceArchive,
    evidence_epoch: u32 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        config: RuntimeConfig,
    ) !Runtime {
        const identity = try deriveIdentity(allocator, config.model_path);
        var runtime = Runtime{
            .allocator = allocator,
            .logical_program_id = identity.logical_program_id,
            .identity_truth = identity.truth,
            .backend = config.backend,
            .consumer = config.consumer,
            .route = config.route,
            .bucket_catalog = BucketCatalog.init(config.n_ctx),
            .program_state_table = pst.ProgramStateTable.init(allocator),
            .program_state = undefined,
            .evidence_archive = try evidence.EvidenceArchive.init(allocator, config.evidence_root),
        };
        errdefer runtime.evidence_archive.deinit();
        errdefer runtime.program_state_table.deinit();
        runtime.program_state = try runtime.program_state_table.getOrCreate(
            runtime.logical_program_id,
            runtime.bucket_catalog.shapes[0..runtime.bucket_catalog.len],
        );
        return runtime;
    }

    pub fn initForTesting(
        allocator: std.mem.Allocator,
        logical_program_id: []const u8,
        n_ctx: u32,
        evidence_root: []const u8,
    ) !Runtime {
        var runtime = Runtime{
            .allocator = allocator,
            .logical_program_id = try allocator.dupe(u8, logical_program_id),
            .identity_truth = .compiler_derived,
            .backend = "llamacpp",
            .consumer = "llamacpp",
            .route = .{},
            .bucket_catalog = BucketCatalog.init(n_ctx),
            .program_state_table = pst.ProgramStateTable.init(allocator),
            .program_state = undefined,
            .evidence_archive = try evidence.EvidenceArchive.init(allocator, evidence_root),
        };
        errdefer runtime.evidence_archive.deinit();
        errdefer runtime.program_state_table.deinit();
        runtime.program_state = try runtime.program_state_table.getOrCreate(
            runtime.logical_program_id,
            runtime.bucket_catalog.shapes[0..runtime.bucket_catalog.len],
        );
        return runtime;
    }

    pub fn deinit(self: *Runtime) void {
        self.evidence_archive.deinit();
        self.program_state_table.deinit();
        self.allocator.free(self.logical_program_id);
    }

    pub fn notePreparedRequest(
        self: *Runtime,
        prepared: *const PreparedRequest,
        facts: RequestFacts,
    ) !void {
        try self.appendObservedPacket(.request_entered, prepared, facts, "");
        if (facts.prefix_hash != 0 and facts.matched_prefix > 0) {
            try self.program_state.recordPrefix(facts.prefix_hash, facts.matched_prefix);
        }
        const kind: evidence.PacketKind = switch (prepared.plan.state()) {
            .selected => .launch,
            .deferred => .probe_scheduled,
            .fallback => .safe_fallback,
            .blocked, .unresolved => .rejected,
        };
        var detail_buf: [384]u8 = undefined;
        const detail = try std.fmt.bufPrint(
            &detail_buf,
            "plan={s} kernel={s} lane={s} truth={s} identity={s} prefix={s} exact={any} candidates={d}",
            .{
                @tagName(prepared.plan.state()),
                prepared.selectedKernelName(),
                prepared.admission.lane(),
                if (prepared.plan.selectedTruthClass()) |truth| truth.asString() else "none",
                prepared.identity_truth.asString(),
                @tagName(prepared.prefix_status),
                prepared.exact,
                prepared.plan.candidates.items.len,
            },
        );
        try self.appendObservedPacket(kind, prepared, facts, detail);
    }

    pub fn noteRegisteredPrefix(
        self: *Runtime,
        prepared: *const PreparedRequest,
        facts: RegistrationFacts,
    ) !void {
        if (facts.full_prefix_hash == 0 or facts.token_count == 0) return;
        try self.program_state.recordPrefix(facts.full_prefix_hash, facts.token_count);

        var detail_buf: [320]u8 = undefined;
        const detail = try std.fmt.bufPrint(
            &detail_buf,
            "registered_tokens={d} prior_matched_prefix={d} full_prefix_hash={x} plan={s} kernel={s}",
            .{
                facts.token_count,
                facts.prior_matched_prefix,
                facts.full_prefix_hash,
                @tagName(prepared.plan.state()),
                prepared.selectedKernelName(),
            },
        );
        try self.evidence_archive.append(.{
            .kind = .prefix_registered,
            .timestamp_ns = std.time.nanoTimestamp(),
            .logical_program_id = prepared.plan.request.logical_program_id,
            .fingerprint_hash = prepared.fingerprint_hash,
            .detail = detail,
        }, self.evidence_epoch);
    }

    pub fn noteLiveRequestFailure(
        self: *Runtime,
        prepared: *const PreparedRequest,
        facts: RequestFacts,
        failure: bridge.LiveRequestFailure,
    ) !void {
        try self.appendObservedPacket(.request_entered, prepared, facts, "");
        try self.appendObservedPacket(.rejected, prepared, facts, failure.failureDetail());
    }

    fn appendObservedPacket(
        self: *Runtime,
        kind: evidence.PacketKind,
        prepared: *const PreparedRequest,
        facts: RequestFacts,
        detail_override: []const u8,
    ) !void {
        var detail_buf: [384]u8 = undefined;
        const detail = if (detail_override.len > 0)
            detail_override
        else
            try std.fmt.bufPrint(
                &detail_buf,
                "tokens={d} matched_prefix={d} prefix_hash={x} prefix={s} exact={any} stream={any} cache_control={any}",
                .{
                    facts.token_count,
                    facts.matched_prefix,
                    facts.prefix_hash,
                    @tagName(prepared.prefix_status),
                    prepared.exact,
                    prepared.stream,
                    prepared.cache_control,
                },
            );
        try self.evidence_archive.append(.{
            .kind = kind,
            .timestamp_ns = std.time.nanoTimestamp(),
            .logical_program_id = prepared.plan.request.logical_program_id,
            .fingerprint_hash = prepared.fingerprint_hash,
            .detail = detail,
        }, self.evidence_epoch);
    }
};

pub const RequestFacts = struct {
    token_count: usize,
    prompt_hash: u64,
    prefix_hash: u64 = 0,
    matched_prefix: u32 = 0,
    raw_text_present: bool = true,
    requires_exact: bool = false,
    stream: bool = true,
    cache_control: bool = false,
};

pub const RegistrationFacts = struct {
    full_prefix_hash: u64,
    token_count: u32,
    prior_matched_prefix: u32 = 0,
};

pub const PreflightFailure = union(enum) {
    deferred: decision_mod.RejectReason,
    fallback: decision_mod.RejectReason,
    blocked: decision_mod.RejectReason,
    unresolved,

    pub fn detail(self: PreflightFailure) []const u8 {
        return switch (self) {
            .deferred => |reason| reason.detail,
            .fallback => |reason| reason.detail,
            .blocked => |reason| reason.detail,
            .unresolved => "serve request spine did not produce a lawful dense live selection",
        };
    }

    pub fn statusCode(self: PreflightFailure) u16 {
        _ = self;
        return 503;
    }

    pub fn retryAfterSeconds(self: PreflightFailure) ?u32 {
        _ = self;
        return 1;
    }

    pub fn clientMessage(self: PreflightFailure, buffer: []u8) []const u8 {
        return std.fmt.bufPrint(
            buffer,
            "compiler preflight blocked request: {s}",
            .{self.detail()},
        ) catch "compiler preflight blocked request";
    }
};

pub const PreparedRequest = struct {
    admission: admission_mod.AdmissionPlan,
    plan: decision_mod.KernelDecisionPlan,
    fingerprint_hash: u64,
    identity_truth: IdentityTruth,
    exact: bool,
    prefix_resident: bool,
    prefix_status: pst.PrefixStatus,
    stream: bool,
    cache_control: bool,

    pub fn deinit(self: *PreparedRequest) void {
        self.plan.deinit();
    }

    pub fn selectedKernelName(self: *const PreparedRequest) []const u8 {
        return if (self.plan.selectedCandidate()) |candidate| candidate.kernel_name else "";
    }

    pub fn preflightFailure(self: *const PreparedRequest) ?PreflightFailure {
        return switch (self.plan.state()) {
            .selected => null,
            .deferred => .{ .deferred = self.plan.deferred.?.reason },
            .fallback => .{ .fallback = self.plan.fallback.?.reason },
            .blocked => .{ .blocked = self.plan.blocked.?.reason },
            .unresolved => .unresolved,
        };
    }
};

pub fn prepareDenseRequest(
    allocator: std.mem.Allocator,
    runtime: *Runtime,
    facts: RequestFacts,
) !PreparedRequest {
    const admission = try admission_mod.planFrontDoor(runtime.route, .{
        .has_token_ids = facts.token_count > 0,
        .token_count = facts.token_count,
        .raw_text_present = facts.raw_text_present,
    });
    const bucket = runtime.bucket_catalog.select(facts.token_count);
    const fingerprint_hash = requestFingerprint(runtime.logical_program_id, facts);
    const prefix_status = runtime.program_state.classifyPrefix(facts.prefix_hash);
    const request = buildRequestWitness(runtime, facts, bucket, admission, fingerprint_hash);
    var plan = decision_mod.KernelDecisionPlan.init(allocator, request);

    if (bucket) |bucket_info| {
        const live_kernel = liveKernelName(facts);
        const family = request.family;
        const numerics = request.numerics;
        const binding = binding_mod.ExecutionBinding{
            .kernel_name = live_kernel,
            .backend = runtime.backend,
            .consumer = runtime.consumer,
            .effect = .pure,
        };
        const cost = declaredCost(live_kernel, runtime.backend, bucket_info);
        _ = try plan.considerCandidate(
            live_kernel,
            binding,
            family,
            numerics,
            cost,
        );
    }

    switch (admission) {
        .ordinary_dense => {
            if (bucket == null) {
                plan.setBlocked(.{
                    .code = .bucket_unavailable,
                    .detail = "serve dense bucket catalog cannot cover this request shape",
                });
            } else if (plan.chooseBestAdmissible() == null) {
                plan.setBlocked(.{
                    .code = .operational_fallback,
                    .detail = "serve request spine found no admissible dense live binding",
                });
            }
        },
        .moe_route_tensor => {
            plan.setBlocked(.{
                .code = .missing_ingress_payload,
                .detail = "serve request spine currently exposes only the ordinary dense lane",
            });
        },
        .custom_op_isolated => |isolated| {
            plan.setFallback(.{
                .code = .process_isolation_required,
                .detail = isolated.reason,
            }, null);
        },
        .blocked => |blocked| {
            plan.setBlocked(mapBlockedReason(blocked));
        },
    }

    return .{
        .admission = admission,
        .plan = plan,
        .fingerprint_hash = fingerprint_hash,
        .identity_truth = runtime.identity_truth,
        .exact = facts.requires_exact,
        .prefix_resident = facts.matched_prefix > 0,
        .prefix_status = prefix_status,
        .stream = facts.stream,
        .cache_control = facts.cache_control,
    };
}

const DerivedIdentity = struct {
    logical_program_id: []const u8,
    truth: IdentityTruth,
};

fn deriveIdentity(
    allocator: std.mem.Allocator,
    model_path: []const u8,
) !DerivedIdentity {
    var meta = gguf.readFile(model_path, allocator) catch {
        return fallbackIdentity(allocator, model_path);
    };
    defer meta.deinit();

    const cfg = detect.fromGguf(&meta) catch {
        return fallbackIdentity(allocator, model_path);
    };
    return .{
        .logical_program_id = try cfg.logicalProgramId(allocator),
        .truth = .compiler_derived,
    };
}

fn fallbackIdentity(
    allocator: std.mem.Allocator,
    model_path: []const u8,
) !DerivedIdentity {
    const basename = std.fs.path.basename(model_path);
    const stem = std.fs.path.stem(basename);
    return .{
        .logical_program_id = try std.fmt.allocPrint(
            allocator,
            "serve_fallback::{s}",
            .{stem},
        ),
        .truth = .serve_fallback,
    };
}

const BucketCatalog = struct {
    shapes: [4]bucket_mod.Shape = undefined,
    len: usize = 0,

    pub fn init(max_seq: u32) BucketCatalog {
        var out = BucketCatalog{};
        const capped_max = @max(@as(usize, 1), @as(usize, @intCast(max_seq)));
        const seq_candidates = [_]usize{ 128, 512, 2048, capped_max };
        for (seq_candidates) |seq| appendBucket(&out, seq, capped_max);
        return out;
    }

    pub fn select(self: *const BucketCatalog, token_count: usize) ?request_mod.BucketWitness {
        const runtime = bucket_mod.BucketRuntime.init(self.shapes[0..self.len]);
        return switch (runtime.select(.{ .batch = 1, .seq = token_count })) {
            .choose => |meta| .{
                .request_batch = @intCast(meta.request.batch),
                .request_seq = @intCast(meta.request.seq),
                .bucket_batch = @intCast(meta.bucket.batch),
                .bucket_seq = @intCast(meta.bucket.seq),
                .exact = meta.exact,
            },
            .no_feasible_bucket => null,
        };
    }
};

fn appendBucket(out: *BucketCatalog, seq: usize, capped_max: usize) void {
    if (seq > capped_max) return;
    if (out.len > 0 and out.shapes[out.len - 1].seq == seq) return;
    out.shapes[out.len] = .{ .batch = 1, .seq = seq };
    out.len += 1;
}

fn requestFingerprint(logical_program_id: []const u8, facts: RequestFacts) u64 {
    var h: u64 = 0xcbf29ce484222325;
    const p: u64 = 0x100000001b3;
    for (logical_program_id) |byte| {
        h ^= byte;
        h *%= p;
    }
    h ^= facts.prompt_hash;
    h *%= p;
    h ^= facts.matched_prefix;
    h *%= p;
    h ^= @as(u64, @intCast(facts.token_count));
    h *%= p;
    h ^= @intFromBool(facts.requires_exact);
    h *%= p;
    h ^= @intFromBool(facts.stream);
    h *%= p;
    return h;
}

fn buildRequestWitness(
    runtime: *const Runtime,
    facts: RequestFacts,
    bucket: ?request_mod.BucketWitness,
    admission: admission_mod.AdmissionPlan,
    fingerprint_hash: u64,
) request_mod.RequestWitness {
    const family = family_mod.FamilyWitness{ .decode_lane = .{
        .causal = true,
        .exact = facts.requires_exact,
        .effect = .pure,
        .prefix_resident = facts.matched_prefix > 0,
    } };
    const numerics = numerics_mod.NumericsWitness{
        .input_dtype = .f16,
        .output_dtype = .f16,
        .accumulation_dtype = .f32,
        .deterministic = true,
        .stable_reduction_order = facts.requires_exact,
        .tolerance_class = if (facts.requires_exact) .floating_stable else .reduction_sensitive,
        .source = .declared_contract,
    };
    const partition = request_mod.PartitionRequirements{
        .requires_mesh = false,
        .requires_process_isolation = switch (admission) {
            .custom_op_isolated => true,
            else => false,
        },
        .tp_group = 0,
    };

    return .{
        .logical_program_id = runtime.logical_program_id,
        .node_id = std.math.maxInt(u32),
        .phase = .prefill,
        .request_class = switch (admission) {
            .ordinary_dense => .ordinary_dense,
            .moe_route_tensor => .frontier_effectful,
            .custom_op_isolated => .custom_opaque,
            .blocked => .frontier_effectful,
        },
        .shape = .{
            .input_rank = 2,
            .output_rank = 2,
            .batch = 1,
            .seq = @intCast(facts.token_count),
            .has_dynamic_dims = false,
        },
        .bucket = bucket,
        .family = family,
        .numerics = numerics,
        .effects = .{
            .strongest_effect = ops.EffectKind.pure,
            .needs_external_state = false,
            .needs_collective = false,
            .needs_host_callback = false,
            .may_rollback = false,
            .nondeterministic = false,
        },
        .partition = partition,
        .fingerprint_hash = fingerprint_hash,
    };
}

fn liveKernelName(facts: RequestFacts) []const u8 {
    if (facts.requires_exact and facts.matched_prefix > 0) return "llamacpp_dense_exact_prefill_cached";
    if (facts.requires_exact) return "llamacpp_dense_exact";
    if (facts.matched_prefix > 0) return "llamacpp_dense_prefill_cached";
    return "llamacpp_dense";
}

fn declaredCost(
    kernel_name: []const u8,
    backend: []const u8,
    bucket_info: request_mod.BucketWitness,
) cost_mod.CostWitness {
    return .{
        .kernel_name = kernel_name,
        .backend = backend,
        .shape = coststore.ShapeKey{
            .batch = bucket_info.bucket_batch,
            .seq = bucket_info.bucket_seq,
        },
        .time_us = null,
        .source_class = .declared,
        .specificity = .exact_shape,
        .confidence = 0.2,
    };
}

fn mapBlockedReason(blocked: admission_mod.BlockedPlan) decision_mod.RejectReason {
    return switch (blocked.missing_requirement) {
        .token_ids, .route_tensor, .isolated_runtime => .{
            .code = .missing_ingress_payload,
            .detail = blocked.reason,
        },
        .none => .{
            .code = .operational_fallback,
            .detail = blocked.reason,
        },
    };
}

test "serve_request_spine selects a dense live candidate and preserves exact/prefix facts" {
    const allocator = std.testing.allocator;
    const root = "test_serve_request_spine_dense";
    defer std.fs.cwd().deleteTree(root) catch {};
    var runtime = try Runtime.initForTesting(allocator, "qwen2_h896_l24_nh14_kv2_d64_v151936_v1", 4096, root);
    defer runtime.deinit();

    var prepared = try prepareDenseRequest(allocator, &runtime, .{
        .token_count = 96,
        .prompt_hash = 0xabc,
        .prefix_hash = 0x55,
        .matched_prefix = 64,
        .requires_exact = true,
        .stream = false,
        .cache_control = true,
    });
    defer prepared.deinit();

    try std.testing.expect(prepared.admission == .ordinary_dense);
    try std.testing.expectEqual(decision_mod.DecisionState.selected, prepared.plan.state());
    try std.testing.expectEqualStrings("llamacpp_dense_exact_prefill_cached", prepared.selectedKernelName());
    try std.testing.expectEqual(@as(?PreflightFailure, null), prepared.preflightFailure());
    try std.testing.expect(prepared.exact);
    try std.testing.expect(prepared.prefix_resident);
    try std.testing.expectEqual(pst.PrefixStatus.none, prepared.prefix_status);
    try std.testing.expectEqual(@as(?u32, 96), prepared.plan.request.shape.seq);
    try std.testing.expect(prepared.plan.request.bucket != null);
    try std.testing.expectEqualStrings(runtime.logical_program_id, prepared.plan.request.logical_program_id);
    try std.testing.expectEqual(@as(?u64, prepared.fingerprint_hash), prepared.plan.request.fingerprint_hash);
}

test "serve_request_spine blocks requests outside the dense bucket catalog" {
    const allocator = std.testing.allocator;
    const root = "test_serve_request_spine_blocked";
    defer std.fs.cwd().deleteTree(root) catch {};
    var runtime = try Runtime.initForTesting(allocator, "tiny_dense", 256, root);
    defer runtime.deinit();

    var prepared = try prepareDenseRequest(allocator, &runtime, .{
        .token_count = 300,
        .prompt_hash = 7,
    });
    defer prepared.deinit();

    try std.testing.expectEqual(decision_mod.DecisionState.blocked, prepared.plan.state());
    try std.testing.expectEqual(decision_mod.RejectCode.bucket_unavailable, prepared.plan.blocked.?.reason.code);
    const failure = prepared.preflightFailure().?;
    try std.testing.expectEqualStrings(
        "serve dense bucket catalog cannot cover this request shape",
        failure.detail(),
    );
    try std.testing.expectEqual(@as(u16, 503), failure.statusCode());
    try std.testing.expectEqual(@as(?u32, 1), failure.retryAfterSeconds());
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        "compiler preflight blocked request: serve dense bucket catalog cannot cover this request shape",
        failure.clientMessage(buf[0..]),
    );
}

test "serve_request_spine falls back to an explicit serve-owned logical program id when compiler identity is unavailable" {
    const allocator = std.testing.allocator;
    const identity = try fallbackIdentity(allocator, "/tmp/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf");
    defer allocator.free(identity.logical_program_id);

    try std.testing.expectEqual(IdentityTruth.serve_fallback, identity.truth);
    try std.testing.expectEqualStrings("serve_fallback::Qwen2.5-0.5B-Instruct-Q4_K_M", identity.logical_program_id);
}

test "serve_request_spine bucket catalog preserves a live max-seq bucket" {
    const catalog = BucketCatalog.init(4096);
    try std.testing.expect(catalog.len >= 3);
    try std.testing.expectEqual(@as(usize, 4096), catalog.shapes[catalog.len - 1].seq);
    try std.testing.expect(catalog.select(2048) != null);
    try std.testing.expect(catalog.select(4096) != null);
}

test "serve_request_spine notes prefix history and appends request evidence without feeding policy" {
    const allocator = std.testing.allocator;
    const root = "test_serve_request_spine_observed";
    defer std.fs.cwd().deleteTree(root) catch {};
    var runtime = try Runtime.initForTesting(allocator, "observed_dense", 4096, root);
    defer runtime.deinit();

    var prepared = try prepareDenseRequest(allocator, &runtime, .{
        .token_count = 128,
        .prompt_hash = 0x111,
        .prefix_hash = 0x222,
        .matched_prefix = 96,
    });
    defer prepared.deinit();

    try runtime.notePreparedRequest(&prepared, .{
        .token_count = 128,
        .prompt_hash = 0x111,
        .prefix_hash = 0x222,
        .matched_prefix = 96,
    });

    try std.testing.expectEqual(pst.PrefixStatus.hit, runtime.program_state.classifyPrefix(0x222));
    try std.testing.expectEqual(@as(usize, 2), try runtime.evidence_archive.countLinesFor("observed_dense", 0));
}

test "serve_request_spine records successful full-prefix registration for later requests" {
    const allocator = std.testing.allocator;
    const root = "test_serve_request_spine_registered";
    defer std.fs.cwd().deleteTree(root) catch {};
    var runtime = try Runtime.initForTesting(allocator, "registered_dense", 4096, root);
    defer runtime.deinit();

    var first = try prepareDenseRequest(allocator, &runtime, .{
        .token_count = 128,
        .prompt_hash = 0xaaa,
    });
    defer first.deinit();

    try runtime.notePreparedRequest(&first, .{
        .token_count = 128,
        .prompt_hash = 0xaaa,
    });
    try runtime.noteRegisteredPrefix(&first, .{
        .full_prefix_hash = 0x333,
        .token_count = 128,
    });

    var second = try prepareDenseRequest(allocator, &runtime, .{
        .token_count = 128,
        .prompt_hash = 0xbbb,
        .prefix_hash = 0x333,
        .matched_prefix = 128,
    });
    defer second.deinit();

    try std.testing.expectEqual(pst.PrefixStatus.hit, second.prefix_status);
    try std.testing.expectEqualStrings("llamacpp_dense_prefill_cached", second.selectedKernelName());
    try std.testing.expectEqual(@as(usize, 3), try runtime.evidence_archive.countLinesFor("registered_dense", 0));
}

test "serve_request_spine selected dense candidate binds to live consumer truth" {
    const allocator = std.testing.allocator;
    const root = "test_serve_request_spine_consumer_bind";
    defer std.fs.cwd().deleteTree(root) catch {};
    var runtime = try Runtime.initForTesting(allocator, "bind_dense", 4096, root);
    defer runtime.deinit();

    var prepared = try prepareDenseRequest(allocator, &runtime, .{
        .token_count = 96,
        .prompt_hash = 0x444,
    });
    defer prepared.deinit();

    var live_consumer = consumers.LlamaCppConsumer.init(testLiveConsumerExec);
    var registry = dc.ConsumerRegistry.init(allocator);
    defer registry.deinit();
    try registry.register(live_consumer.consumer());

    const bound = try bridge.bindSelectedExecution(&registry, &prepared.plan, null);
    try std.testing.expectEqualStrings("llamacpp", bound.consumer.capabilities().name);
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, bound.truth_class);
    try std.testing.expectEqual(dc.TruthClass.ordinary_live, prepared.plan.selectedTruthClass().?);
}

test "serve_request_spine records live request failure without mutating policy" {
    const allocator = std.testing.allocator;
    const root = "test_serve_request_spine_execution_failure";
    defer std.fs.cwd().deleteTree(root) catch {};
    var runtime = try Runtime.initForTesting(allocator, "execution_failure_dense", 4096, root);
    defer runtime.deinit();

    var prepared = try prepareDenseRequest(allocator, &runtime, .{
        .token_count = 64,
        .prompt_hash = 0x999,
    });
    defer prepared.deinit();

    try runtime.noteLiveRequestFailure(&prepared, .{
        .token_count = 64,
        .prompt_hash = 0x999,
    }, .{ .live_shell = .{ .internal_launch = .prefill } });

    try std.testing.expectEqual(decision_mod.DecisionState.selected, prepared.plan.state());
    try std.testing.expectEqual(@as(usize, 2), try runtime.evidence_archive.countLinesFor("execution_failure_dense", 0));
}

fn testLiveConsumerExec(plan: *const dc.DispatchPlanView) dc.ConsumerError!dc.ExecutionResult {
    _ = plan;
    return .{ .live = .{ .tokens_emitted = 1 } };
}
