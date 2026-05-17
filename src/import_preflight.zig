const std = @import("std");

pub const MAX_PATTERNS = 16;
pub const MAX_FINDINGS = 8;
pub const MAX_ACTIONS = 8;

pub const Level = enum {
    green,
    amber,
    red,
};

pub const Severity = enum {
    info,
    warn,
    block,
};

pub const PatternList = struct {
    items: [MAX_PATTERNS][]const u8 = undefined,
    len: usize = 0,

    pub fn appendUnique(self: *PatternList, value: []const u8) void {
        for (self.items[0..self.len]) |existing| {
            if (std.mem.eql(u8, existing, value)) return;
        }
        if (self.len < self.items.len) {
            self.items[self.len] = value;
            self.len += 1;
        }
    }

    pub fn slice(self: *const PatternList) []const []const u8 {
        return self.items[0..self.len];
    }
};

pub const Finding = struct {
    kind: []const u8,
    severity: Severity,
    matched_patterns: []const []const u8,
    reason: []const u8,
    fix: []const u8,
    evidence_files: []const []const u8,
};

pub const Action = struct {
    kind: []const u8,
    priority: u8,
    confidence_pct: u8,
    reason: []const u8,
};

pub const Report = struct {
    model_name: ?[]const u8,
    inferred_patterns: PatternList,
    declared_patterns: PatternList,
    effective_patterns: PatternList,
    level: Level,
    allow_compile: bool,
    summary: []const u8,
    findings: [MAX_FINDINGS]Finding = undefined,
    findings_len: usize = 0,
    actions: [MAX_ACTIONS]Action = undefined,
    actions_len: usize = 0,
    evidence_files: PatternList,

    pub fn findingsSlice(self: *const Report) []const Finding {
        return self.findings[0..self.findings_len];
    }

    pub fn actionsSlice(self: *const Report) []const Action {
        return self.actions[0..self.actions_len];
    }
};

const evidence_results_final = [_][]const u8{
    "experiments/11_torch_export_verify/RESULTS_FINAL.md",
};

const evidence_results_corrected = [_][]const u8{
    "experiments/11_torch_export_verify/RESULTS_CORRECTED.md",
    "experiments/11_torch_export_verify/MILESTONE_END_TO_END.md",
};

const evidence_topk_gather = [_][]const u8{
    "experiments/11_torch_export_verify/18_topk_with_gather.py",
    "experiments/11_torch_export_verify/19_real_noaux_tc_fix.py",
};

const evidence_topk_sorted_false = [_][]const u8{
    "experiments/11_torch_export_verify/11_topk_minimal.py",
    "experiments/11_torch_export_verify/18_topk_with_gather.py",
    "experiments/11_torch_export_verify/19_real_noaux_tc_fix.py",
};

const evidence_topk_composed = [_][]const u8{
    "experiments/11_torch_export_verify/11_topk_minimal.py",
    "experiments/11_torch_export_verify/18_topk_with_gather.py",
};

const evidence_moe_lane = [_][]const u8{
    "151_moe_frontier_bounded_plan.md",
    "153_applicable_research_map_current_stage.md",
    "78_research_journal_placement_and_parallelism.md",
};

const evidence_small_external = [_][]const u8{
    "experiments/11_torch_export_verify/MILESTONE_END_TO_END.md",
};

const evidence_shape_locked = [_][]const u8{
    "experiments/11_torch_export_verify/10_deepseek_v3_static.log",
    "experiments/11_torch_export_verify/17_bypass_noaux_tc.log",
};

const evidence_custom_op = [_][]const u8{
    "142_comparative_spike_program.md",
    "experiments/zigllm/custom_op_intake_admission.py",
};

pub fn parseDeclaredPatterns(raw: ?[]const u8) PatternList {
    var out = PatternList{};
    const value = raw orelse return out;
    var iter = std.mem.splitScalar(u8, value, ',');
    while (iter.next()) |part| {
        if (canonicalPattern(part)) |pattern| out.appendUnique(pattern);
    }
    return out;
}

pub fn evaluatePatterns(model_name: ?[]const u8, declared: []const []const u8) Report {
    const inferred = inferPatternsFromModelName(model_name);
    var declared_norm = PatternList{};
    for (declared) |pattern| {
        if (canonicalPattern(pattern)) |canon| declared_norm.appendUnique(canon);
    }

    var effective = inferred;
    for (declared_norm.slice()) |pattern| effective.appendUnique(pattern);

    var report = Report{
        .model_name = model_name,
        .inferred_patterns = inferred,
        .declared_patterns = declared_norm,
        .effective_patterns = effective,
        .level = .green,
        .allow_compile = true,
        .summary = "No importer-side bounded risk patterns were detected from the current model family hints and declared patterns. This is only a preflight green; it does not replace real export/import execution evidence.",
        .evidence_files = PatternList{},
    };

    const set = effective.slice();

    if (hasPattern(set, "raw_dynamic_cache_output")) {
        addFinding(&report, .{
            .kind = "raw_dynamic_cache_route",
            .severity = .block,
            .matched_patterns = &.{"raw_dynamic_cache_output"},
            .reason = "Repo evidence already shows that the raw HuggingFace torch.export route leaves DynamicCache in the graph boundary and does not yield the standalone incremental decode object we need. This is a route error, not a small graph quirk.",
            .fix = "Reroute to the proven optimum-onnx text-generation-with-past path instead of continuing on the raw dynamic-cache export route.",
            .evidence_files = &evidence_results_final,
        });
    }

    if (hasPattern(set, "stateful_external_runtime_model")) {
        addFinding(&report, .{
            .kind = "stateful_external_runtime_model",
            .severity = .block,
            .matched_patterns = &.{"stateful_external_runtime_model"},
            .reason = "The requested model route depends on an external serving runtime and is not a lawful standalone importer object. This should not enter the generic import spine.",
            .fix = "Treat this as an external-runtime adapter lane, not as a normal importer route.",
            .evidence_files = &evidence_results_final,
        });
    }

    if (hasPattern(set, "missing_explicit_kv_io")) {
        addFinding(&report, .{
            .kind = "missing_explicit_kv_io",
            .severity = .block,
            .matched_patterns = &.{"missing_explicit_kv_io"},
            .reason = "The graph signature does not expose explicit KV-cache inputs/outputs. Repo evidence says this is the wrong route for incremental decode import.",
            .fix = "Require an export route that makes past/present KV explicit before allowing import.",
            .evidence_files = &evidence_results_corrected,
        });
    }

    if (hasAll(set, &.{"topk", "gather", "sorted_false"})) {
        addFinding(&report, .{
            .kind = "topk_sorted_false_gather",
            .severity = .block,
            .matched_patterns = &.{"gather", "sorted_false", "topk"},
            .reason = "Repo evidence shows that topk itself can compile, but the composition topk(k=8, sorted=False) followed by gather is the known import/compile failure surface.",
            .fix = "Prefer sorted=True where semantics allow, or route router/topk/permute through a bounded custom seam instead of pretending the default importer already owns this pattern.",
            .evidence_files = &evidence_topk_gather,
        });
    } else if (hasAll(set, &.{"topk", "sorted_false"})) {
        addFinding(&report, .{
            .kind = "topk_sorted_false",
            .severity = .warn,
            .matched_patterns = &.{"sorted_false", "topk"},
            .reason = "The repo already proved that topk is not universally broken, but sorted=False is the exact flag that later turns into the failing path when combined with gather/router logic.",
            .fix = "Keep this path under explicit review, prefer sorted=True if legal, and do not call the importer green until the composed use-site is owned.",
            .evidence_files = &evidence_topk_sorted_false,
        });
    } else if (hasAll(set, &.{"topk", "gather"})) {
        addFinding(&report, .{
            .kind = "topk_gather_composition",
            .severity = .warn,
            .matched_patterns = &.{"gather", "topk"},
            .reason = "The repo has explicit evidence that topk alone is not the problem; the composed topk->gather family is where importer confidence drops.",
            .fix = "Promote this into a tracked importer seam and validate the composed pattern explicitly before claiming general support.",
            .evidence_files = &evidence_topk_composed,
        });
    }

    if (hasAll(set, &.{"moe_router", "topk"})) {
        addFinding(&report, .{
            .kind = "router_topk_permute_frontier",
            .severity = .warn,
            .matched_patterns = &.{"moe_router", "topk"},
            .reason = "MoE routing is already recognized in-repo as the bounded frontier router/topk/permute seam. The right next move is to keep this as a named parallel lane with explicit host/runtime ownership work.",
            .fix = "Keep MoE on the bounded frontier and attach router/topk/permute as its own host/runtime seam before promoting it into the dense compile spine.",
            .evidence_files = &evidence_moe_lane,
        });
    }

    if (hasPattern(set, "small_external_initializer")) {
        addFinding(&report, .{
            .kind = "small_external_initializer",
            .severity = .warn,
            .matched_patterns = &.{"small_external_initializer"},
            .reason = "Repo evidence already captured an ONNX packaging edge where tiny constants were externalized and then confused the IREE import path.",
            .fix = "Repack ONNX external data with a size threshold or inline tiny initializers before calling the importer.",
            .evidence_files = &evidence_small_external,
        });
    }

    if (hasAny(set, &.{"fixed_user_dims", "shape_locked"})) {
        addFinding(&report, .{
            .kind = "shape_locked_export",
            .severity = .warn,
            .matched_patterns = if (hasPattern(set, "fixed_user_dims") and hasPattern(set, "shape_locked"))
                &.{"fixed_user_dims", "shape_locked"}
            else if (hasPattern(set, "fixed_user_dims"))
                &.{"fixed_user_dims"}
            else
                &.{"shape_locked"},
            .reason = "Exporter signals indicate this graph may be shape-locked or traced through Python-side assumptions. It should not silently enter the mainline as if it were a general dynamic route.",
            .fix = "Treat it as a bucketed/static route and keep dynamic claims behind explicit witness data.",
            .evidence_files = &evidence_shape_locked,
        });
    }

    if (hasPattern(set, "custom_op")) {
        addFinding(&report, .{
            .kind = "custom_op_requires_admission",
            .severity = .info,
            .matched_patterns = &.{"custom_op"},
            .reason = "A custom or opaque op entered the compile request. The repo already has a lawful custom-op admission seam, so this should route through that seam instead of being silently absorbed into generic importer confidence.",
            .fix = "Feed the op through custom_op_intake_admission and keep admission mode explicit.",
            .evidence_files = &evidence_custom_op,
        });
    }

    finalize(&report);
    return report;
}

fn inferPatternsFromModelName(model_name: ?[]const u8) PatternList {
    var out = PatternList{};
    const name = model_name orelse return out;

    var lower_buf: [256]u8 = undefined;
    const clipped = if (name.len > lower_buf.len) name[0..lower_buf.len] else name;
    for (clipped, 0..) |c, i| lower_buf[i] = std.ascii.toLower(c);
    const lower = lower_buf[0..clipped.len];

    if (std.mem.indexOf(u8, lower, "vllm") != null or std.mem.indexOf(u8, lower, "sglang") != null) {
        out.appendUnique("stateful_external_runtime_model");
    }

    if (
        std.mem.indexOf(u8, lower, "qwen") != null or
        std.mem.indexOf(u8, lower, "llama") != null or
        std.mem.indexOf(u8, lower, "mistral") != null
    ) {
        return out;
    }

    if (std.mem.indexOf(u8, lower, "deepseek") != null) {
        out.appendUnique("moe_router");
        out.appendUnique("topk");
        out.appendUnique("gather");
        out.appendUnique("sorted_false");
        out.appendUnique("noaux_tc");
    }

    if (std.mem.indexOf(u8, lower, "mixtral") != null) {
        out.appendUnique("moe_router");
        out.appendUnique("topk");
        out.appendUnique("gather");
    }

    if (std.mem.indexOf(u8, lower, "moe") != null and !hasPattern(out.slice(), "moe_router")) {
        out.appendUnique("moe_router");
        out.appendUnique("topk");
    }

    if (std.mem.indexOf(u8, lower, "custom") != null) {
        out.appendUnique("custom_op");
    }

    return out;
}

fn canonicalPattern(raw: []const u8) ?[]const u8 {
    var buf: [64]u8 = undefined;
    const clipped = if (raw.len > buf.len) raw[0..buf.len] else raw;
    var len: usize = 0;
    for (clipped) |c| {
        if (std.ascii.isWhitespace(c)) continue;
        buf[len] = if (c == '-') '_' else std.ascii.toLower(c);
        len += 1;
    }
    const token = buf[0..len];

    inline for (.{
        "topk",
        "gather",
        "sorted_false",
        "moe_router",
        "custom_op",
        "raw_dynamic_cache_output",
        "missing_explicit_kv_io",
        "stateful_external_runtime_model",
        "small_external_initializer",
        "fixed_user_dims",
        "shape_locked",
        "noaux_tc",
    }) |known| {
        if (std.mem.eql(u8, token, known)) return known;
    }
    return null;
}

fn hasPattern(patterns: []const []const u8, needle: []const u8) bool {
    for (patterns) |pattern| {
        if (std.mem.eql(u8, pattern, needle)) return true;
    }
    return false;
}

fn hasAll(patterns: []const []const u8, needles: []const []const u8) bool {
    for (needles) |needle| {
        if (!hasPattern(patterns, needle)) return false;
    }
    return true;
}

fn hasAny(patterns: []const []const u8, needles: []const []const u8) bool {
    for (needles) |needle| {
        if (hasPattern(patterns, needle)) return true;
    }
    return false;
}

fn findingLevel(severity: Severity) Level {
    return switch (severity) {
        .block => .red,
        .warn => .amber,
        .info => .green,
    };
}

fn actionForFinding(finding: Finding) ?Action {
    if (std.mem.eql(u8, finding.kind, "topk_sorted_false_gather")) {
        return .{
            .kind = "flip_sorted_true_or_isolate_router_path",
            .priority = 0,
            .confidence_pct = 95,
            .reason = "This is the strongest known importer-side contradiction in repo evidence. Do not spend full compile time rediscovering it.",
        };
    }
    if (std.mem.eql(u8, finding.kind, "raw_dynamic_cache_route") or std.mem.eql(u8, finding.kind, "missing_explicit_kv_io")) {
        return .{
            .kind = "reroute_to_optimum_with_past",
            .priority = 0,
            .confidence_pct = 94,
            .reason = "This is a route/signature contradiction. Use the proven explicit-KV export path instead of trying to salvage the wrong route.",
        };
    }
    if (std.mem.eql(u8, finding.kind, "stateful_external_runtime_model")) {
        return .{
            .kind = "treat_as_external_runtime_adapter",
            .priority = 0,
            .confidence_pct = 92,
            .reason = "This model family depends on runtime-owned state/custom ops outside the generic importer contract.",
        };
    }
    if (std.mem.eql(u8, finding.kind, "router_topk_permute_frontier")) {
        return .{
            .kind = "keep_moe_on_router_topk_permute_lane",
            .priority = 1,
            .confidence_pct = 90,
            .reason = "MoE is required, but it should enter as a bounded frontier seam instead of hijacking the dense compile spine.",
        };
    }
    if (std.mem.eql(u8, finding.kind, "small_external_initializer")) {
        return .{
            .kind = "repack_small_external_initializers",
            .priority = 1,
            .confidence_pct = 87,
            .reason = "This is a cheap packaging repair and should happen before heavy compile.",
        };
    }
    if (std.mem.eql(u8, finding.kind, "shape_locked_export")) {
        return .{
            .kind = "downgrade_to_bucketed_static_route",
            .priority = 1,
            .confidence_pct = 84,
            .reason = "Exporter evidence says this route may not generalize across user shapes; keep it explicit and bounded.",
        };
    }
    if (std.mem.eql(u8, finding.kind, "custom_op_requires_admission")) {
        return .{
            .kind = "route_custom_op_through_admission_seam",
            .priority = 1,
            .confidence_pct = 93,
            .reason = "The repo already has an executable admission law. Use it instead of implicit importer optimism.",
        };
    }
    if (std.mem.eql(u8, finding.kind, "topk_sorted_false") or std.mem.eql(u8, finding.kind, "topk_gather_composition")) {
        return .{
            .kind = "promote_composed_topk_path_to_named_importer_test",
            .priority = 1,
            .confidence_pct = 86,
            .reason = "The failing surface is compositional, so the importer should test the composed path explicitly, not just topk in isolation.",
        };
    }
    return null;
}

fn addEvidenceFiles(dst: *PatternList, files: []const []const u8) void {
    for (files) |file| dst.appendUnique(file);
}

fn appendActionUnique(report: *Report, action: Action) void {
    for (report.actions[0..report.actions_len]) |existing| {
        if (std.mem.eql(u8, existing.kind, action.kind) and std.mem.eql(u8, existing.reason, action.reason)) return;
    }
    if (report.actions_len < report.actions.len) {
        report.actions[report.actions_len] = action;
        report.actions_len += 1;
    }
}

fn addFinding(report: *Report, finding: Finding) void {
    if (report.findings_len < report.findings.len) {
        report.findings[report.findings_len] = finding;
        report.findings_len += 1;
    }
}

fn finalize(report: *Report) void {
    var saw_block = false;
    var saw_warn = false;

    for (report.findingsSlice()) |finding| {
        addEvidenceFiles(&report.evidence_files, finding.evidence_files);
        switch (finding.severity) {
            .block => saw_block = true,
            .warn => saw_warn = true,
            .info => {},
        }
        if (actionForFinding(finding)) |action| appendActionUnique(report, action);
    }

    if (saw_block) {
        report.level = .red;
        report.allow_compile = false;
    } else if (saw_warn) {
        report.level = .amber;
        report.allow_compile = false;
    } else {
        report.level = .green;
        report.allow_compile = true;
    }

    if (report.findings_len == 0) {
        report.summary = "No importer-side bounded risk patterns were detected from the current model family hints and declared patterns. This is only a preflight green; it does not replace real export/import execution evidence.";
    } else {
        report.summary = switch (report.level) {
            .green => "Importer preflight found informational patterns only. This does not block compile, but it should keep the route explicit.",
            .amber => "Importer preflight found known amber pattern risk(s). This should stay bounded until the composed importer route is owned.",
            .red => "Importer preflight found a red contradiction before heavy compile. Do not rediscover this failure through the full importer path.",
        };
    }
}

test "declared topk+sorted_false becomes amber" {
    const report = evaluatePatterns("Qwen/Qwen2.5-0.5B", &.{"topk", "sorted_false"});
    try std.testing.expectEqual(Level.amber, report.level);
    try std.testing.expect(!report.allow_compile);
    try std.testing.expect(report.findings_len >= 1);
}

test "declared topk+sorted_false+gather becomes red" {
    const report = evaluatePatterns("Qwen/Qwen2.5-0.5B", &.{"topk", "sorted_false", "gather"});
    try std.testing.expectEqual(Level.red, report.level);
    try std.testing.expect(!report.allow_compile);
}

test "deepseek infers moe/router risk patterns" {
    const report = evaluatePatterns("deepseek-ai/DeepSeek-V3", &.{});
    try std.testing.expect(report.inferred_patterns.len > 0);
    try std.testing.expect(hasPattern(report.effective_patterns.slice(), "moe_router"));
    try std.testing.expect(report.findings_len >= 1);
}
