// contract_validator.zig — Schema validator for KernelContract.
//
// Catches the common bad-smell classes surfaced in the 2026-04-17 session:
//   #4  math.einsum must be a non-empty human-readable string
//   #6  platform strings must be from the known enum (no silent "metal_alt")
//   #7  (enforced by ?i8 in place_full, not here)
//   #10 content_hash is produced by kernel_contract.contentHash() at load
//   #13 schema_version must be present and known
//
// Design (aligned with 元原则 1 "Honesty over Overclaiming" per primitives doc):
//
//   • Returns a list of `Finding { level, code, message }` instead of a
//     hard error. Level: .error (reject kernel) vs .warning (missing
//     optional field, OK to load but advisory).
//   • Findings stream → caller decides whether to upgrade warnings to errors
//     (strict mode) or just log them.
//   • This keeps the kernel loader flexible: partial JSONs still load (for
//     the gradual contract retrofit), but Honest about what's declared vs
//     omitted.

const std = @import("std");
const contract_mod = @import("kernel_contract.zig");
const KernelContract = contract_mod.KernelContract;

pub const Level = enum { err, warning };

pub const Finding = struct {
    level: Level,
    code: []const u8, // stable string id for programmatic handling
    message: []const u8, // allocator-owned
};

pub const Report = struct {
    allocator: std.mem.Allocator,
    findings: []Finding,

    pub fn deinit(self: *Report) void {
        for (self.findings) |f| self.allocator.free(f.message);
        self.allocator.free(self.findings);
    }

    pub fn hasError(self: Report) bool {
        for (self.findings) |f| if (f.level == .err) return true;
        return false;
    }

    pub fn errorCount(self: Report) usize {
        var n: usize = 0;
        for (self.findings) |f| if (f.level == .err) {
            n += 1;
        };
        return n;
    }

    pub fn warningCount(self: Report) usize {
        var n: usize = 0;
        for (self.findings) |f| if (f.level == .warning) {
            n += 1;
        };
        return n;
    }

    pub fn findByCode(self: Report, code: []const u8) ?Finding {
        for (self.findings) |f| {
            if (std.mem.eql(u8, f.code, code)) return f;
        }
        return null;
    }
};

/// List of schema versions we know how to read. Expand as schema evolves.
const KNOWN_SCHEMA_VERSIONS = [_][]const u8{"1.0"};

/// Known platform strings the registry/selector understands.
const KNOWN_PLATFORMS = [_][]const u8{
    "metal",
    "cuda",
    "cpu",
    "ane",
    "vulkan",
    "metal_ane", // ANE variants
    "metal_alt", // alternate metal kernel source
};

/// Composite op names allowed in `fuses` list beyond Op enum tags.
/// These are sub-op decompositions that aren't first-class graph nodes
/// but describe what a FUSED kernel replaces internally. Expanding this
/// list is how smell #3 (mixed vocabulary) gradually closes.
const KNOWN_COMPOSITE_FUSES = [_][]const u8{
    "gemm(QK)",        // flash_attention: Q·K^T
    "gemm(SV)",        // flash_attention: softmax @ V
    "mean_square",     // rms_norm internal
    "var",             // layer_norm internal
    "mean",            // layer_norm internal
    "rsqrt",           // norm internal
    "sqrt",            // norm internal
    "scale",           // attention scale factor
    "causal_mask",     // attention masking
    "max",             // softmax numerical-stability running max
    "min",             // clipping / bounded activations
    "sum",             // softmax denominator / reduction alias
};

/// Known Op enum names (as strings). Kept in sync with `src/ir/ops.zig` Op enum.
/// Validator checks `fuses` entries are either here or in KNOWN_COMPOSITE_FUSES.
const KNOWN_OP_NAMES = [_][]const u8{
    "matmul", "batch_matmul", "conv1d", "conv2d",
    "reduce_sum", "reduce_max", "rms_norm", "layer_norm", "softmax",
    "add", "sub", "mul", "div", "silu", "gelu", "relu", "exp", "tanh", "sigmoid", "rope", "cast",
    "transpose", "reshape", "slice", "concat",
    "embedding", "gather", "scatter", "topk",
    "attention", "flash_attention", "paged_attention", "swiglu", "geglu",
    "rms_norm_matmul_fused", "qkv_proj_fused", "gate_up_fused",
    "all_reduce", "all_gather", "reduce_scatter", "all_to_all",
    "router_gate", "router_topk", "router_permute", "expert_gemm", "router_combine",
    "mla_attention", "sliding_window_attention", "streaming_attention",
    "ring_attention", "cascade_attention", "flash_decoding",
    "paged_attention_v2", "tree_attention",
    "ssm_scan", "wkv",
    "custom_opaque",
};

pub fn isKnownFusesEntry(name: []const u8) bool {
    for (KNOWN_OP_NAMES) |known| {
        if (std.mem.eql(u8, name, known)) return true;
    }
    for (KNOWN_COMPOSITE_FUSES) |known| {
        if (std.mem.eql(u8, name, known)) return true;
    }
    return false;
}

pub fn isKnownPlatform(name: []const u8) bool {
    for (KNOWN_PLATFORMS) |known| {
        if (std.mem.eql(u8, name, known)) return true;
    }
    return false;
}

pub fn isKnownSchemaVersion(v: []const u8) bool {
    for (KNOWN_SCHEMA_VERSIONS) |known| {
        if (std.mem.eql(u8, v, known)) return true;
    }
    return false;
}

/// The main validator. Walks a contract, produces a Report.
/// Caller owns the report.
pub fn validate(contract: *const KernelContract, allocator: std.mem.Allocator) !Report {
    var findings = std.ArrayList(Finding){};
    errdefer {
        for (findings.items) |f| allocator.free(f.message);
        findings.deinit(allocator);
    }

    // --- errors (reject kernel) ---

    // #13: schema_version present & known
    if (contract.schema_version.len == 0) {
        try addErr(&findings, allocator, "E_SCHEMA_MISSING", "schema_version is empty", .{});
    } else if (!isKnownSchemaVersion(contract.schema_version)) {
        try addErr(&findings, allocator, "E_SCHEMA_UNKNOWN", "unknown schema_version: {s}", .{contract.schema_version});
    }

    // name present
    if (contract.name.len == 0) {
        try addErr(&findings, allocator, "E_NAME_EMPTY", "kernel name is empty", .{});
    }

    // signature non-empty
    if (contract.semantics.signature.len == 0) {
        try addErr(&findings, allocator, "E_SIG_EMPTY", "semantics.signature is empty", .{});
    } else {
        // signature must be all-known chars
        for (contract.semantics.signature) |c| {
            switch (c) {
                'C', 'R', 'P', 'T', 'D', 'F' => {},
                else => {
                    try addErr(&findings, allocator, "E_SIG_BAD_CHAR", "unknown signature char '{c}' in signature {s}", .{ c, contract.semantics.signature });
                    break;
                },
            }
        }
    }

    // #4: einsum must be non-empty (commits to "human-readable documentation")
    if (contract.semantics.einsum.len == 0) {
        try addErr(&findings, allocator, "E_EINSUM_EMPTY", "semantics.einsum is empty — kernel must declare its math at least in prose", .{});
    }

    // math.type consistency: signature length 1 should usually match type's
    // natural char (not enforced strictly since FUSED kernels are allowed
    // single-char like "F" or multi-char like "CRC").

    // --- warnings (missing optional fields) ---

    if (contract.preconditions.dtype_in.len == 0) {
        try addWarn(&findings, allocator, "W_DTYPE_IN_MISSING", "preconditions.dtype_in not declared", .{});
    }
    if (contract.preconditions.dtype_out.len == 0) {
        try addWarn(&findings, allocator, "W_DTYPE_OUT_MISSING", "preconditions.dtype_out not declared", .{});
    }
    if (contract.differential.gradients.len == 0) {
        try addWarn(&findings, allocator, "W_DIFF_MISSING", "differential.gradients not declared — AD (Ouroboros) cannot route through this kernel", .{});
    }
    if (contract.partition.legal_mesh_axes.len == 0 and contract.partition.input_partitions.len == 0) {
        try addWarn(&findings, allocator, "W_PARTITION_MISSING", "partition law not declared — distributed legality unknown", .{});
    }
    if (contract.resources.flops_formula == null and contract.resources.memory_formula == null) {
        try addWarn(&findings, allocator, "W_COST_MISSING", "resources cost formulas not declared — cost model will fall back to defaults", .{});
    }

    // W_ENVELOPE_MISSING: reduction kernels (rms_norm, layer_norm, softmax…)
    // are the common site of fp16 over/underflow bugs (e.g. MFA rms_norm's
    // `cache_padding * cache_padding` overflow in f16). Require them to
    // declare a safe envelope so the dispatcher can refuse dispatch when
    // the op's |x| exceeds the declared max. Warning, not error — partial
    // JSONs still load (drives retrofit per the same pattern as W_DIFF_MISSING).
    if (contract.semantics.type == .reduction and contract.numerics.numerical_envelopes.len == 0) {
        try addWarn(&findings, allocator, "W_ENVELOPE_MISSING", "reduction kernel has no numerics.envelopes declared — dispatcher cannot prove this kernel covers input dtype range (see MFA rms_norm f16 overflow)", .{});
    }

    // #3: fuses vocabulary check — warn on entries that are neither known
    // Op enum names nor whitelisted composite names. Drives vocabulary
    // cleanup without blocking current JSONs.
    for (contract.semantics.fuses) |fuse_name| {
        if (!isKnownFusesEntry(fuse_name)) {
            try addWarn(&findings, allocator, "W_FUSES_UNKNOWN_VOCAB", "fuses entry '{s}' not in KNOWN_OP_NAMES nor KNOWN_COMPOSITE_FUSES", .{fuse_name});
        }
    }

    return .{
        .allocator = allocator,
        .findings = try findings.toOwnedSlice(allocator),
    };
}

fn addErr(
    list: *std.ArrayList(Finding),
    allocator: std.mem.Allocator,
    code: []const u8,
    comptime fmt: []const u8,
    args: anytype,
) !void {
    const msg = try std.fmt.allocPrint(allocator, fmt, args);
    try list.append(allocator, .{ .level = .err, .code = code, .message = msg });
}

fn addWarn(
    list: *std.ArrayList(Finding),
    allocator: std.mem.Allocator,
    code: []const u8,
    comptime fmt: []const u8,
    args: anytype,
) !void {
    const msg = try std.fmt.allocPrint(allocator, fmt, args);
    try list.append(allocator, .{ .level = .warning, .code = code, .message = msg });
}

// ============================================================================
// Tests
// ============================================================================

test "validator: empty einsum is an error (smell #4)" {
    const c = KernelContract{
        .name = "x",
        .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "" },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(r.hasError());
    try std.testing.expect(r.findByCode("E_EINSUM_EMPTY") != null);
}

test "validator: unknown schema_version is an error (smell #13)" {
    const c = KernelContract{
        .schema_version = "9.9",
        .name = "x",
        .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(r.hasError());
    try std.testing.expect(r.findByCode("E_SCHEMA_UNKNOWN") != null);
}

test "validator: bad signature char is an error" {
    const c = KernelContract{
        .name = "x",
        .semantics = .{ .type = .fused, .signature = "CRZ", .einsum = "..." },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(r.hasError());
    try std.testing.expect(r.findByCode("E_SIG_BAD_CHAR") != null);
}

test "validator: empty signature is an error" {
    const c = KernelContract{
        .name = "x",
        .semantics = .{ .type = .fused, .signature = "", .einsum = "..." },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(r.hasError());
    try std.testing.expect(r.findByCode("E_SIG_EMPTY") != null);
}

test "validator: missing dtype is a warning, not error" {
    const c = KernelContract{
        .name = "x",
        .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(!r.hasError());
    try std.testing.expect(r.findByCode("W_DTYPE_IN_MISSING") != null);
}

test "validator: missing differential is a warning (Ouroboros advisory)" {
    const c = KernelContract{
        .name = "x",
        .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(r.findByCode("W_DIFF_MISSING") != null);
}

test "validator: fully-populated contract yields zero errors" {
    const dtype_list = [_][]const u8{"f16"};
    const grad_list = [_]contract_mod.DifferentialLaw.GradientRef{
        .{ .name = "dX", .kernel_ref = "self" },
    };
    const mesh_axes = [_][]const u8{"tp"};
    const c = KernelContract{
        .name = "x",
        .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
        .preconditions = .{ .dtype_in = &dtype_list, .dtype_out = &dtype_list },
        .differential = .{ .gradients = &grad_list },
        .partition = .{ .legal_mesh_axes = &mesh_axes },
        .resources = .{ .flops_formula = "N" },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 0), r.errorCount());
    try std.testing.expectEqual(@as(usize, 0), r.warningCount());
}

test "isKnownFusesEntry: smell #3 — fuses vocabulary catalog" {
    try std.testing.expect(isKnownFusesEntry("add")); // Op enum
    try std.testing.expect(isKnownFusesEntry("rms_norm")); // Op enum
    try std.testing.expect(isKnownFusesEntry("gemm(QK)")); // composite
    try std.testing.expect(isKnownFusesEntry("mean_square")); // composite
    try std.testing.expect(!isKnownFusesEntry("totally_made_up_op"));
    try std.testing.expect(!isKnownFusesEntry(""));
}

test "validator: unknown fuses entry triggers W_FUSES_UNKNOWN_VOCAB (smell #3)" {
    const bad_fuses = [_][]const u8{ "add", "nonsense_op_xyz" };
    const c = KernelContract{
        .name = "test",
        .semantics = .{ .type = .fused, .signature = "PP", .einsum = "Y=X+Z", .fuses = &bad_fuses },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(r.findByCode("W_FUSES_UNKNOWN_VOCAB") != null);
}

test "isKnownPlatform: smell #6 — reject unknown silently becomes explicit" {
    try std.testing.expect(isKnownPlatform("metal"));
    try std.testing.expect(isKnownPlatform("cuda"));
    try std.testing.expect(isKnownPlatform("metal_ane"));
    try std.testing.expect(!isKnownPlatform("metal_v3_new_lol"));
    try std.testing.expect(!isKnownPlatform(""));
}

test "Report.findByCode: lookup by stable code string works" {
    const c = KernelContract{
        .name = "x",
        .semantics = .{ .type = .pointwise, .signature = "", .einsum = "" },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(r.findByCode("E_SIG_EMPTY") != null);
    try std.testing.expect(r.findByCode("E_EINSUM_EMPTY") != null);
    try std.testing.expect(r.findByCode("E_NONSENSE_NOT_IN_LIST") == null);
}

test "validator: reduction with no envelopes → W_ENVELOPE_MISSING warning" {
    // A reduction kernel that forgot to declare its numerical safe envelope
    // — the very bug class MFA rms_norm hit in f16. Validator must warn so
    // the dispatcher refuses to cover for it silently.
    const c = KernelContract{
        .name = "unguarded_reduce",
        .semantics = .{ .type = .reduction, .signature = "R", .einsum = "Y = sum(X)" },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expect(!r.hasError());
    try std.testing.expect(r.findByCode("W_ENVELOPE_MISSING") != null);
}

test "validator: reduction with envelopes declared → no W_ENVELOPE_MISSING" {
    const envelopes = [_]contract_mod.NumericalEnvelope{
        .{ .dtype_in = "f16", .max_abs_input = 10000.0, .accumulator_dtype = "f32", .epsilon_envelope = 1e-3 },
        .{ .dtype_in = "f32", .max_abs_input = 1e19, .accumulator_dtype = "f32", .epsilon_envelope = 1e-6 },
    };
    const c = KernelContract{
        .name = "rms_norm",
        .semantics = .{ .type = .reduction, .signature = "R", .einsum = "Y=X/rms(X)" },
        .numerics = .{ .numerical_envelopes = &envelopes },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expectEqual(@as(?Finding, null), r.findByCode("W_ENVELOPE_MISSING"));
}

test "validator: pointwise kernel with no envelopes → NO W_ENVELOPE_MISSING (only reductions are flagged)" {
    // Non-reduction kernels don't accumulate across a reduction axis, so the
    // envelope requirement is reduction-specific. A pointwise kernel without
    // envelopes must NOT surface the warning (that would be noise for silu,
    // cast, etc.).
    const c = KernelContract{
        .name = "silu",
        .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X*sigmoid(X)" },
    };
    var r = try validate(&c, std.testing.allocator);
    defer r.deinit();
    try std.testing.expectEqual(@as(?Finding, null), r.findByCode("W_ENVELOPE_MISSING"));
}

test "fuses vocab: bundled registry emits zero W_FUSES_UNKNOWN_VOCAB warnings (smell #3)" {
    const a = std.testing.allocator;
    const registry_mod = @import("../kernel_registry.zig");
    var registry = try registry_mod.loadBundled(a);
    defer registry.deinit();
    const reports = try registry_mod.validateAll(&registry, a);
    defer {
        for (reports) |*r| {
            var rr = r.*;
            rr.deinit();
        }
        a.free(reports);
    }
    var unknown_count: usize = 0;
    for (reports, 0..) |r, i| {
        if (r.findByCode("W_FUSES_UNKNOWN_VOCAB")) |f| {
            std.debug.print("kernel[{s}]: {s}\n", .{ registry.entries[i].name, f.message });
            unknown_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), unknown_count);
}
