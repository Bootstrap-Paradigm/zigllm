const std = @import("std");

pub const IsolationMode = enum {
    @"inline",
    isolated_stream,
    isolated_process,
};

pub const ResourceEnvelope = struct {
    scratch_bytes: usize,
    latency_variance_ns: usize,
    max_scratch_bytes: usize,
    max_latency_variance_ns: usize,
};

pub const CustomOpSpec = struct {
    name: []const u8,
    requested_mode: IsolationMode,
    envelope: ResourceEnvelope,
    numerics_known: bool,
    effects_known: bool,
    has_stateful_effects: bool,
};

pub const AdmissionDecision = struct {
    admitted: bool,
    mode: ?IsolationMode,
    reason: []const u8,
};

pub const IntakeAction = struct {
    kind: []const u8,
    priority: u8,
    confidence_pct: u8,
    reason: []const u8,
};

pub const IntakeAdmissionReport = struct {
    spec: CustomOpSpec,
    decision: AdmissionDecision,
    actions: [3]IntakeAction = undefined,
    actions_len: usize = 0,

    pub fn actionsSlice(self: *const IntakeAdmissionReport) []const IntakeAction {
        return self.actions[0..self.actions_len];
    }
};

pub fn overBudget(envelope: ResourceEnvelope) bool {
    return envelope.scratch_bytes > envelope.max_scratch_bytes or
        envelope.latency_variance_ns > envelope.max_latency_variance_ns;
}

pub fn admitCustomOp(spec: CustomOpSpec) AdmissionDecision {
    if (overBudget(spec.envelope)) {
        return .{
            .admitted = false,
            .mode = null,
            .reason = "resource envelope exceeds importer budget",
        };
    }

    if (!spec.numerics_known) {
        const forced_mode: IsolationMode = if (spec.requested_mode == .@"inline")
            .isolated_stream
        else
            spec.requested_mode;
        return .{
            .admitted = true,
            .mode = forced_mode,
            .reason = "unknown numerics forbid inline admission",
        };
    }

    if (!spec.effects_known or spec.has_stateful_effects) {
        return .{
            .admitted = true,
            .mode = .isolated_process,
            .reason = "unknown or stateful effects require process isolation",
        };
    }

    return .{
        .admitted = true,
        .mode = spec.requested_mode,
        .reason = "all admission contracts are known and within budget",
    };
}

pub fn computeActions(spec: CustomOpSpec, decision: AdmissionDecision) [3]IntakeAction {
    var actions: [3]IntakeAction = undefined;
    if (!decision.admitted) {
        actions[0] = .{
            .kind = "reject_until_budget_reduced",
            .priority = 0,
            .confidence_pct = 96,
            .reason = "The importer should reject this op before graph admission because the declared scratch or latency variance already exceeds the allowed envelope.",
        };
        return actions;
    }

    if (decision.mode == .@"inline") {
        actions[0] = .{
            .kind = "preserve_inline_fast_path",
            .priority = 1,
            .confidence_pct = 90,
            .reason = "This op can stay on the inline fast path because numerics/effects are known and the envelope is within budget.",
        };
        actions[1] = undefined;
        actions[2] = undefined;
        return actions;
    }

    var index: usize = 0;
    if (!spec.numerics_known) {
        actions[index] = .{
            .kind = "recover_fast_path_admission",
            .priority = 0,
            .confidence_pct = 88,
            .reason = "Unknown numerics forced the op off the inline path. The next move is to add a numerics contract or golden reference harness so lawful inline admission can be reconsidered.",
        };
        index += 1;
    }

    if (!spec.effects_known or spec.has_stateful_effects) {
        actions[index] = .{
            .kind = "route_to_isolated_process",
            .priority = 0,
            .confidence_pct = 92,
            .reason = "Unknown/stateful effects mean the importer should preserve system integrity by routing this op into process isolation instead of contaminating the compiler core.",
        };
    } else {
        actions[index] = .{
            .kind = "route_to_isolated_stream",
            .priority = 1,
            .confidence_pct = 85,
            .reason = "The op is lawful enough to admit, but not lawful enough to inline. Stream isolation is the narrowest safe downgrade.",
        };
    }
    return actions;
}

pub fn buildReport(spec: CustomOpSpec) IntakeAdmissionReport {
    const decision = admitCustomOp(spec);
    const actions = computeActions(spec, decision);

    var report = IntakeAdmissionReport{
        .spec = spec,
        .decision = decision,
    };

    if (!decision.admitted) {
        report.actions[0] = actions[0];
        report.actions_len = 1;
        return report;
    }

    if (decision.mode == .@"inline") {
        report.actions[0] = actions[0];
        report.actions_len = 1;
        return report;
    }

    report.actions[0] = actions[0];
    report.actions[1] = actions[1];
    report.actions_len = if (!spec.numerics_known) 2 else 1;
    return report;
}

pub fn parseSpec(alloc: std.mem.Allocator, path: []const u8) !CustomOpSpec {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    defer alloc.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, text, .{});
    defer parsed.deinit();
    const root = parsed.value;

    const obj = root.object;
    const env = obj.get("envelope").?.object;

    return .{
        .name = try alloc.dupe(u8, obj.get("name").?.string),
        .requested_mode = try parseIsolationMode(obj.get("requested_mode").?.string),
        .envelope = .{
            .scratch_bytes = @intCast(env.get("scratch_bytes").?.integer),
            .latency_variance_ns = @intCast(env.get("latency_variance_ns").?.integer),
            .max_scratch_bytes = @intCast(env.get("max_scratch_bytes").?.integer),
            .max_latency_variance_ns = @intCast(env.get("max_latency_variance_ns").?.integer),
        },
        .numerics_known = obj.get("numerics_known").?.bool,
        .effects_known = obj.get("effects_known").?.bool,
        .has_stateful_effects = obj.get("has_stateful_effects").?.bool,
    };
}

pub fn defaultSpec() CustomOpSpec {
    return .{
        .name = "paged_attention_custom",
        .requested_mode = .@"inline",
        .envelope = .{
            .scratch_bytes = 32 * 1024,
            .latency_variance_ns = 600,
            .max_scratch_bytes = 64 * 1024,
            .max_latency_variance_ns = 800,
        },
        .numerics_known = false,
        .effects_known = true,
        .has_stateful_effects = false,
    };
}

fn parseIsolationMode(raw: []const u8) !IsolationMode {
    if (std.mem.eql(u8, raw, "inline")) return .@"inline";
    if (std.mem.eql(u8, raw, "isolated_stream")) return .isolated_stream;
    if (std.mem.eql(u8, raw, "isolated_process")) return .isolated_process;
    return error.UnknownIsolationMode;
}

test "unknown numerics force isolated stream when inline requested" {
    const report = buildReport(defaultSpec());
    try std.testing.expect(report.decision.admitted);
    try std.testing.expectEqual(IsolationMode.isolated_stream, report.decision.mode.?);
}

test "over budget custom op is rejected" {
    const spec = CustomOpSpec{
        .name = "too_big",
        .requested_mode = .@"inline",
        .envelope = .{
            .scratch_bytes = 128 * 1024,
            .latency_variance_ns = 600,
            .max_scratch_bytes = 64 * 1024,
            .max_latency_variance_ns = 800,
        },
        .numerics_known = true,
        .effects_known = true,
        .has_stateful_effects = false,
    };
    const report = buildReport(spec);
    try std.testing.expect(!report.decision.admitted);
}
