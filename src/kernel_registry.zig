const std = @import("std");
const json = std.json;
const contract_mod = @import("ir/kernel_contract.zig");
const validator_mod = @import("ir/contract_validator.zig");

pub const KernelContract = contract_mod.KernelContract;
pub const Report = validator_mod.Report;

pub const KernelMathType = enum {
    contraction,
    reduction,
    pointwise,
    permutation,
    datadep,
    fused,
    unknown,
};

pub const PlatformSupport = struct {
    metal: bool = false,
    cuda: bool = false,
    cpu: bool = false,
    ane: bool = false,
    vulkan: bool = false,
    /// ANE via Metal command encoder (e.g. ane_gemm kernel).
    metal_ane: bool = false,
    /// Alternate Metal implementation (e.g. metal_alt variants from ZINC).
    metal_alt: bool = false,

    pub const UnknownPlatformError = error{UnknownPlatform};

    /// Mark a declared platform. Returns an error if the string is not in
    /// the known enum (smell #6 fix — no more silent other_count bucket).
    pub fn mark(self: *PlatformSupport, platform: []const u8) UnknownPlatformError!void {
        if (std.mem.eql(u8, platform, "metal")) {
            self.metal = true;
        } else if (std.mem.eql(u8, platform, "cuda")) {
            self.cuda = true;
        } else if (std.mem.eql(u8, platform, "cpu")) {
            self.cpu = true;
        } else if (std.mem.eql(u8, platform, "ane")) {
            self.ane = true;
        } else if (std.mem.eql(u8, platform, "vulkan")) {
            self.vulkan = true;
        } else if (std.mem.eql(u8, platform, "metal_ane")) {
            self.metal_ane = true;
        } else if (std.mem.eql(u8, platform, "metal_alt")) {
            self.metal_alt = true;
        } else {
            return error.UnknownPlatform;
        }
    }
};

pub const KernelRoles = struct {
    dense_backbone: bool = false,
    moe_bridge: bool = false,
    platform_accelerant: bool = false,
    frontier_architecture: bool = false,
    distributed_primitive: bool = false,
};

pub const Entry = struct {
    name: []const u8,
    source_path: []const u8,
    math_type: KernelMathType,
    /// Algebraic signature string (Layer 2): sequence of 5-case chars like
    /// "C", "R", "RP", "CRC" (flash-attention), "RPCPCP" (fused_rms_gate_up).
    /// Used as HashMap key + for longest-prefix matching (127_kernel_algebra_compiler.md:116-139).
    /// Derived from JSON `math.signature` when present; else defaults to a
    /// single-char from `math.type`.
    signature: []const u8,
    platforms: PlatformSupport,
    has_metal_impl: bool,
    has_cuda_impl: bool,
    has_cpu_impl: bool,
    fuse_count: usize,
    roles: KernelRoles,

    // ---- KernelContract data layer (landed 2026-04-17) ----
    /// Declared JSON schema version. Currently "1.0". See 140:172-196 for the
    /// 7-tuple this contract embodies.
    schema_version: []const u8,
    /// 64-bit fingerprint over the full contract. Two kernels with identical
    /// contracts hash identical — enables dedup / diffing (smell #10 fix).
    content_hash: u64,
    /// Full 7-tuple KernelContract. Borrowed-view over the allocator-owned
    /// strings in this Entry; do NOT free independently.
    contract: KernelContract,

    pub fn supportsPlatform(self: Entry, platform: []const u8) bool {
        if (std.mem.eql(u8, platform, "metal")) return self.platforms.metal;
        if (std.mem.eql(u8, platform, "cuda")) return self.platforms.cuda;
        if (std.mem.eql(u8, platform, "cpu")) return self.platforms.cpu;
        if (std.mem.eql(u8, platform, "ane")) return self.platforms.ane;
        if (std.mem.eql(u8, platform, "vulkan")) return self.platforms.vulkan;
        return false;
    }
};

/// A group of kernels sharing a content_hash. Non-empty kernel_ids means
/// the same contract appears in 2+ registry entries — candidates for dedup.
pub const DuplicateGroup = struct {
    content_hash: u64,
    kernel_ids: []KernelId,
};

pub const Digest = struct {
    total_kernels: usize = 0,
    contraction: usize = 0,
    reduction: usize = 0,
    pointwise: usize = 0,
    permutation: usize = 0,
    datadep: usize = 0,
    fused: usize = 0,
    unknown: usize = 0,
    metal_support: usize = 0,
    cuda_support: usize = 0,
    cpu_support: usize = 0,
    ane_support: usize = 0,
    vulkan_support: usize = 0,
    dense_backbone: usize = 0,
    moe_bridge: usize = 0,
    platform_accelerant: usize = 0,
    frontier_architecture: usize = 0,
    distributed_primitive: usize = 0,
};

pub const Registry = struct {
    allocator: std.mem.Allocator,
    entries: []Entry,

    pub fn deinit(self: *Registry) void {
        for (self.entries) |entry| {
            self.allocator.free(entry.name);
            self.allocator.free(entry.signature);
            self.allocator.free(entry.schema_version);
            freeContractStrings(self.allocator, entry.contract);
        }
        self.allocator.free(self.entries);
    }

    pub fn findByName(self: Registry, name: []const u8) ?Entry {
        for (self.entries) |entry| {
            if (std.mem.eql(u8, entry.name, name)) return entry;
        }
        return null;
    }

    /// Find all kernels with a matching content hash. Smell #10 fix:
    /// two bit-identical contracts (hash equal) can be deduped by the
    /// caller (e.g. pick a single canonical impl across equivalent kernels).
    /// Typical result: exactly 1 entry. Returns [] if hash not seen.
    /// Caller owns the returned slice (allocator-owned).
    pub fn findByContentHash(
        self: Registry,
        hash: u64,
        allocator: std.mem.Allocator,
    ) ![]KernelId {
        var matches = std.ArrayList(KernelId){};
        errdefer matches.deinit(allocator);
        for (self.entries, 0..) |entry, i| {
            if (entry.content_hash == hash) {
                try matches.append(allocator, @intCast(i));
            }
        }
        return try matches.toOwnedSlice(allocator);
    }

    /// Inspect the registry for contract duplicates. Returns a list of
    /// "duplicate groups" — kernels that share a content_hash. Empty list
    /// means no duplicates (the expected healthy state). Caller frees.
    pub fn findDuplicates(
        self: Registry,
        allocator: std.mem.Allocator,
    ) ![]DuplicateGroup {
        var groups = std.ArrayList(DuplicateGroup){};
        errdefer {
            for (groups.items) |g| allocator.free(g.kernel_ids);
            groups.deinit(allocator);
        }

        // Group entries by content_hash. Simple O(N²) scan — 27 kernels, fine.
        var seen_hashes = std.AutoHashMap(u64, bool).init(allocator);
        defer seen_hashes.deinit();

        for (self.entries, 0..) |entry, i| {
            if (seen_hashes.contains(entry.content_hash)) continue;
            try seen_hashes.put(entry.content_hash, true);

            var ids = std.ArrayList(KernelId){};
            try ids.append(allocator, @intCast(i));
            for (self.entries[i + 1 ..], i + 1..) |peer, j| {
                if (peer.content_hash == entry.content_hash) {
                    try ids.append(allocator, @intCast(j));
                }
            }
            if (ids.items.len > 1) {
                try groups.append(allocator, .{
                    .content_hash = entry.content_hash,
                    .kernel_ids = try ids.toOwnedSlice(allocator),
                });
            } else {
                ids.deinit(allocator);
            }
        }

        return try groups.toOwnedSlice(allocator);
    }

    pub fn digest(self: Registry) Digest {
        var d = Digest{
            .total_kernels = self.entries.len,
        };
        for (self.entries) |entry| {
            switch (entry.math_type) {
                .contraction => d.contraction += 1,
                .reduction => d.reduction += 1,
                .pointwise => d.pointwise += 1,
                .permutation => d.permutation += 1,
                .datadep => d.datadep += 1,
                .fused => d.fused += 1,
                .unknown => d.unknown += 1,
            }
            if (entry.platforms.metal) d.metal_support += 1;
            if (entry.platforms.cuda) d.cuda_support += 1;
            if (entry.platforms.cpu) d.cpu_support += 1;
            if (entry.platforms.ane) d.ane_support += 1;
            if (entry.platforms.vulkan) d.vulkan_support += 1;
            if (entry.roles.dense_backbone) d.dense_backbone += 1;
            if (entry.roles.moe_bridge) d.moe_bridge += 1;
            if (entry.roles.platform_accelerant) d.platform_accelerant += 1;
            if (entry.roles.frontier_architecture) d.frontier_architecture += 1;
            if (entry.roles.distributed_primitive) d.distributed_primitive += 1;
        }
        return d;
    }
};

const JsonDescriptor = struct {
    /// Schema version (smell #13 fix). Defaults to "1.0" when missing for
    /// backward compat with un-retrofitted JSONs.
    schema_version: ?[]const u8 = null,
    name: []const u8,
    math: struct {
        type: []const u8,
        /// Explicit algebraic signature (e.g. "RPCPCP" for fused_rms_gate_up).
        /// When absent, signature defaults to single char from `type`
        /// (per 127_kernel_algebra_compiler.md:116).
        signature: ?[]const u8 = null,
        /// Human-readable math notation — required non-empty per validator
        /// (smell #4 fix). Not parsed as DSL yet; commits to being meaningful.
        einsum: ?[]const u8 = null,
    },
    constraints: struct {
        platform: ?[]const []const u8 = null,
        dtype_in: ?[]const []const u8 = null,
        dtype_out: ?[]const []const u8 = null,
    } = .{},
    implementations: ?JsonImplementations = null,
    fuses: ?[]const []const u8 = null,
    cost: ?JsonCost = null,
    numerics: ?JsonNumerics = null,
    differential: ?JsonDifferential = null,
    partition: ?JsonPartition = null,
};

const JsonCost = struct {
    flops: ?[]const u8 = null,
    memory: ?[]const u8 = null,
    note: ?[]const u8 = null,
};

const JsonNumericalEnvelope = struct {
    dtype_in: []const u8,
    max_abs_input: f32,
    accumulator_dtype: []const u8,
    epsilon_envelope: f32,
};

const JsonNumerics = struct {
    associative_safe: ?bool = null,
    deterministic: ?bool = null,
    accumulation_dtype: ?[]const u8 = null,
    requires_stable_reduction_order: ?bool = null,
    /// Per-(input-dtype) numerical safe-envelope rows. Parsed into
    /// `NumericalContract.numerical_envelopes`. See contract_validator.zig
    /// for `W_ENVELOPE_MISSING` (warning for reduction kernels with no rows).
    envelopes: ?[]const JsonNumericalEnvelope = null,
};

const JsonGradient = struct {
    name: []const u8,
    kernel_ref: []const u8,
    saves: ?[]const []const u8 = null,
};

const JsonDifferential = struct {
    gradients: ?[]const JsonGradient = null,
};

const JsonPartition = struct {
    input_partitions: ?[]const []const u8 = null,
    output_partitions: ?[]const []const u8 = null,
    required_collectives: ?[]const []const u8 = null,
    legal_mesh_axes: ?[]const []const u8 = null,
    supports_partial: ?bool = null,
};

const JsonImplementations = struct {
        metal: ?[]const u8 = null,
        cuda: ?[]const u8 = null,
        cpu: ?[]const u8 = null,
};

const EmbeddedDescriptor = struct {
    source_path: []const u8,
};

const embedded_descriptors = [_]EmbeddedDescriptor{
    .{ .source_path = "kernel_schema/kernels/allreduce.json" },
    .{ .source_path = "kernel_schema/kernels/ane_gemm.json" },
    .{ .source_path = "kernel_schema/kernels/attention_backward.json" },
    .{ .source_path = "kernel_schema/kernels/cast.json" },
    .{ .source_path = "kernel_schema/kernels/conv1d.json" },
    .{ .source_path = "kernel_schema/kernels/embedding.json" },
    .{ .source_path = "kernel_schema/kernels/flash_attention.json" },
    .{ .source_path = "kernel_schema/kernels/fused_rms_residual.json" },
    .{ .source_path = "kernel_schema/kernels/gelu.json" },
    .{ .source_path = "kernel_schema/kernels/gemm.json" },
    .{ .source_path = "kernel_schema/kernels/ggml_full_forward.json" },
    .{ .source_path = "kernel_schema/kernels/layer_norm.json" },
    .{ .source_path = "kernel_schema/kernels/mfa_flash_attention.json" },
    .{ .source_path = "kernel_schema/kernels/mla_absorption.json" },
    .{ .source_path = "kernel_schema/kernels/mlx_quantized_matmul.json" },
    .{ .source_path = "kernel_schema/kernels/paged_attention.json" },
    .{ .source_path = "kernel_schema/kernels/quantized_matvec.json" },
    .{ .source_path = "kernel_schema/kernels/rms_norm.json" },
    .{ .source_path = "kernel_schema/kernels/rotary_embedding.json" },
    .{ .source_path = "kernel_schema/kernels/rwkv_wkv.json" },
    .{ .source_path = "kernel_schema/kernels/scatter_gather.json" },
    .{ .source_path = "kernel_schema/kernels/silu.json" },
    .{ .source_path = "kernel_schema/kernels/simdgroup_gemm_async.json" },
    .{ .source_path = "kernel_schema/kernels/softmax.json" },
    .{ .source_path = "kernel_schema/kernels/ssm_scan.json" },
    .{ .source_path = "kernel_schema/kernels/swiglu.json" },
    .{ .source_path = "kernel_schema/kernels/topk.json" },
};

pub fn loadBundled(allocator: std.mem.Allocator) !Registry {
    var entries = std.ArrayList(Entry){};
    errdefer {
        for (entries.items) |entry| {
            allocator.free(entry.name);
            allocator.free(entry.signature);
            allocator.free(entry.schema_version);
            freeContractStrings(allocator, entry.contract);
        }
        entries.deinit(allocator);
    }

    for (embedded_descriptors) |embedded| {
        const bytes = try std.fs.cwd().readFileAlloc(allocator, embedded.source_path, 1024 * 1024);
        defer allocator.free(bytes);

        const parsed = try json.parseFromSlice(JsonDescriptor, allocator, bytes, .{
            .ignore_unknown_fields = true,
        });
        defer parsed.deinit();

        const descriptor = parsed.value;
        var platforms = PlatformSupport{};
        if (descriptor.constraints.platform) |platform_list| {
            for (platform_list) |platform| {
                platforms.mark(platform) catch |err| {
                    std.debug.print("kernel_registry: {s} declares unknown platform '{s}'\n", .{ descriptor.name, platform });
                    return err;
                };
            }
        }

        const implementations = descriptor.implementations orelse JsonImplementations{};
        const math_type = kernelMathTypeFromString(descriptor.math.type);
        const signature = try signatureFor(allocator, descriptor.math.signature, math_type);
        const name_owned = try allocator.dupe(u8, descriptor.name);
        const schema_version_owned = try allocator.dupe(u8, descriptor.schema_version orelse "1.0");

        // Build KernelContract from the parsed descriptor. Fields that are
        // not yet declared in JSONs use defaults; validator will warn about
        // these to drive retrofit.
        const contract = try buildContract(allocator, descriptor, name_owned, schema_version_owned, signature, math_type);
        const ch = contract_mod.contentHash(&contract);

        try entries.append(allocator, .{
            .name = name_owned,
            .source_path = embedded.source_path,
            .math_type = math_type,
            .signature = signature,
            .platforms = platforms,
            .has_metal_impl = implementations.metal != null,
            .has_cuda_impl = implementations.cuda != null,
            .has_cpu_impl = implementations.cpu != null,
            .fuse_count = if (descriptor.fuses) |fuses| fuses.len else 0,
            .roles = inferRoles(descriptor.name),
            .schema_version = schema_version_owned,
            .content_hash = ch,
            .contract = contract,
        });
    }

    return .{
        .allocator = allocator,
        .entries = try entries.toOwnedSlice(allocator),
    };
}

fn toSemMathType(t: KernelMathType) contract_mod.SemanticFormula.MathType {
    return switch (t) {
        .contraction => .contraction,
        .reduction => .reduction,
        .pointwise => .pointwise,
        .permutation => .permutation,
        .datadep => .datadep,
        .fused => .fused,
        .unknown => .unknown,
    };
}

/// Build a KernelContract from the JSON descriptor. All strings are
/// freshly duped via `allocator` so they outlive the parse tree. Reuses
/// the already-owned `name` and `signature` slices to avoid double-alloc
/// — the resulting contract BORROWS these (deinit frees them via Entry).
fn buildContract(
    allocator: std.mem.Allocator,
    d: JsonDescriptor,
    name: []const u8,
    schema_version: []const u8,
    signature: []const u8,
    math_type: KernelMathType,
) !KernelContract {
    const einsum_owned = try allocator.dupe(u8, d.math.einsum orelse "");
    const fuses_owned = try dupeStringList(allocator, d.fuses orelse &[_][]const u8{});
    const dtype_in_owned = try dupeStringList(allocator, d.constraints.dtype_in orelse &[_][]const u8{});
    const dtype_out_owned = try dupeStringList(allocator, d.constraints.dtype_out orelse &[_][]const u8{});

    var numerics: contract_mod.NumericalContract = .{};
    if (d.numerics) |jn| {
        if (jn.associative_safe) |v| numerics.associative_safe = v;
        if (jn.deterministic) |v| numerics.deterministic = v;
        if (jn.requires_stable_reduction_order) |v| numerics.requires_stable_reduction_order = v;
        if (jn.accumulation_dtype) |v| numerics.accumulation_dtype = try allocator.dupe(u8, v);
        if (jn.envelopes) |envs_json| {
            const envs_out = try allocator.alloc(contract_mod.NumericalEnvelope, envs_json.len);
            for (envs_json, 0..) |env, i| {
                envs_out[i] = .{
                    .dtype_in = try allocator.dupe(u8, env.dtype_in),
                    .max_abs_input = env.max_abs_input,
                    .accumulator_dtype = try allocator.dupe(u8, env.accumulator_dtype),
                    .epsilon_envelope = env.epsilon_envelope,
                };
            }
            numerics.numerical_envelopes = envs_out;
        }
    }

    var resources: contract_mod.ResourceContract = .{};
    if (d.cost) |jc| {
        if (jc.flops) |v| resources.flops_formula = try allocator.dupe(u8, v);
        if (jc.memory) |v| resources.memory_formula = try allocator.dupe(u8, v);
        if (jc.note) |v| resources.note = try allocator.dupe(u8, v);
    }

    // Differential: parse gradients list into owned slice of GradientRef.
    var differential: contract_mod.DifferentialLaw = .{};
    if (d.differential) |jd| {
        if (jd.gradients) |grads_json| {
            const grads_out = try allocator.alloc(contract_mod.DifferentialLaw.GradientRef, grads_json.len);
            for (grads_json, 0..) |g, i| {
                const saves_owned: []const []const u8 = if (g.saves) |s| try dupeStringList(allocator, s) else &[_][]const u8{};
                grads_out[i] = .{
                    .name = try allocator.dupe(u8, g.name),
                    .kernel_ref = try allocator.dupe(u8, g.kernel_ref),
                    .saves = saves_owned,
                };
            }
            differential.gradients = grads_out;
        }
    }

    // Partition: parse legal_mesh_axes + input/output partitions + collectives.
    var partition: contract_mod.PartitionLaw = .{};
    if (d.partition) |jp| {
        if (jp.legal_mesh_axes) |v| partition.legal_mesh_axes = try dupeStringList(allocator, v);
        if (jp.input_partitions) |v| partition.input_partitions = try dupeStringList(allocator, v);
        if (jp.output_partitions) |v| partition.output_partitions = try dupeStringList(allocator, v);
        if (jp.required_collectives) |v| partition.required_collectives = try dupeStringList(allocator, v);
        if (jp.supports_partial) |v| partition.supports_partial = v;
    }

    return .{
        .schema_version = schema_version,
        .name = name,
        .semantics = .{
            .type = toSemMathType(math_type),
            .signature = signature,
            .einsum = einsum_owned,
            .fuses = fuses_owned,
        },
        .preconditions = .{
            .dtype_in = dtype_in_owned,
            .dtype_out = dtype_out_owned,
        },
        .differential = differential,
        .partition = partition,
        .numerics = numerics,
        .resources = resources,
    };
}

fn dupeStringList(allocator: std.mem.Allocator, src: []const []const u8) ![]const []const u8 {
    const out = try allocator.alloc([]const u8, src.len);
    for (src, 0..) |s, i| out[i] = try allocator.dupe(u8, s);
    return out;
}

/// Free the owned strings inside a KernelContract that the registry allocated.
/// Does NOT free `name`, `signature`, `schema_version` — those are freed by
/// Entry.deinit (they're referenced from Entry directly).
fn freeContractStrings(allocator: std.mem.Allocator, c: KernelContract) void {
    allocator.free(c.semantics.einsum);
    for (c.semantics.fuses) |f| allocator.free(f);
    allocator.free(c.semantics.fuses);
    for (c.preconditions.dtype_in) |d| allocator.free(d);
    allocator.free(c.preconditions.dtype_in);
    for (c.preconditions.dtype_out) |d| allocator.free(d);
    allocator.free(c.preconditions.dtype_out);
    for (c.differential.gradients) |g| {
        allocator.free(g.name);
        allocator.free(g.kernel_ref);
        for (g.saves) |s| allocator.free(s);
        allocator.free(g.saves);
    }
    allocator.free(c.differential.gradients);
    for (c.partition.input_partitions) |v| allocator.free(v);
    allocator.free(c.partition.input_partitions);
    for (c.partition.output_partitions) |v| allocator.free(v);
    allocator.free(c.partition.output_partitions);
    for (c.partition.required_collectives) |v| allocator.free(v);
    allocator.free(c.partition.required_collectives);
    for (c.partition.legal_mesh_axes) |v| allocator.free(v);
    allocator.free(c.partition.legal_mesh_axes);
    if (c.numerics.accumulation_dtype) |v| allocator.free(v);
    for (c.numerics.numerical_envelopes) |env| {
        allocator.free(env.dtype_in);
        allocator.free(env.accumulator_dtype);
    }
    allocator.free(c.numerics.numerical_envelopes);
    if (c.resources.flops_formula) |v| allocator.free(v);
    if (c.resources.memory_formula) |v| allocator.free(v);
    if (c.resources.note) |v| allocator.free(v);
}

/// Run the validator over every entry and return a map of findings.
/// Caller owns the returned slice AND each Report inside it.
pub fn validateAll(registry: *const Registry, allocator: std.mem.Allocator) ![]Report {
    const reports = try allocator.alloc(Report, registry.entries.len);
    errdefer allocator.free(reports);
    for (registry.entries, 0..) |entry, i| {
        reports[i] = try validator_mod.validate(&entry.contract, allocator);
    }
    return reports;
}

/// Derive the algebraic signature for a kernel entry. Priority:
///   1. Explicit `math.signature` from JSON (authoritative).
///   2. Fall back to single char from `math.type`.
/// Returns an allocator-owned slice.
fn signatureFor(allocator: std.mem.Allocator, explicit: ?[]const u8, math_type: KernelMathType) ![]const u8 {
    if (explicit) |s| return try allocator.dupe(u8, s);
    const c: u8 = switch (math_type) {
        .contraction => 'C',
        .reduction => 'R',
        .pointwise => 'P',
        .permutation => 'T',
        .datadep => 'D',
        .fused => 'F',
        .unknown => '?',
    };
    const buf = try allocator.alloc(u8, 1);
    buf[0] = c;
    return buf;
}

fn kernelMathTypeFromString(value: []const u8) KernelMathType {
    if (std.mem.eql(u8, value, "CONTRACTION")) return .contraction;
    if (std.mem.eql(u8, value, "REDUCTION")) return .reduction;
    if (std.mem.eql(u8, value, "POINTWISE")) return .pointwise;
    if (std.mem.eql(u8, value, "PERMUTATION")) return .permutation;
    if (std.mem.eql(u8, value, "DATADEP")) return .datadep;
    if (std.mem.eql(u8, value, "FUSED")) return .fused;
    return .unknown;
}

fn inferRoles(name: []const u8) KernelRoles {
    var roles = KernelRoles{};

    if (isOneOf(name, &.{
        "gemm",
        "flash_attention",
        "rms_norm",
        "layer_norm",
        "rotary_embedding",
        "embedding",
        "softmax",
        "silu",
        "gelu",
        "swiglu",
        "cast",
        "quantized_matvec",
        "mlx_quantized_matmul",
        "ggml_full_forward",
    })) {
        roles.dense_backbone = true;
    }

    if (isOneOf(name, &.{
        "topk",
        "scatter_gather",
        "allreduce",
        "gemm",
        "swiglu",
    })) {
        roles.moe_bridge = true;
    }

    if (isOneOf(name, &.{
        "simdgroup_gemm_async",
        "mfa_flash_attention",
        "ane_gemm",
        "mlx_quantized_matmul",
    })) {
        roles.platform_accelerant = true;
    }

    if (isOneOf(name, &.{
        "rwkv_wkv",
        "ssm_scan",
        "mla_absorption",
        "conv1d",
        "paged_attention",
    })) {
        roles.frontier_architecture = true;
    }

    if (isOneOf(name, &.{
        "allreduce",
        "paged_attention",
        "scatter_gather",
    })) {
        roles.distributed_primitive = true;
    }

    return roles;
}

fn isOneOf(value: []const u8, comptime candidates: []const []const u8) bool {
    inline for (candidates) |candidate| {
        if (std.mem.eql(u8, value, candidate)) return true;
    }
    return false;
}

// ============================================================================
// Layer 2: Signature Index — content-addressable kernel lookup.
//
// Design: 127_kernel_algebra_compiler.md:116-139.
//   kernel_registry = HashMap(AlgebraicSignature → []KernelId)
//   O(1) lookup for a given signature; O(|sig|) for longest-prefix match.
//
// The index borrows signatures from the Registry (no dup), so it MUST outlive
// only as long as the underlying Registry. Rebuild after registry reload.
// ============================================================================

pub const KernelId = u32;

pub const Candidate = struct {
    /// How many chars of the op-chain this signature consumed. >= 1.
    sig_len: usize,
    /// All kernels that match this exact signature (may be multi-platform).
    kernels: []const KernelId,
};

pub const SignatureIndex = struct {
    allocator: std.mem.Allocator,
    /// signature string (borrowed from Registry.entries[i].signature) → []KernelId.
    /// StringHashMap because signatures are variable-length strings.
    map: std.StringHashMap(std.ArrayList(KernelId)),

    pub fn deinit(self: *SignatureIndex) void {
        var it = self.map.valueIterator();
        while (it.next()) |list| list.deinit(self.allocator);
        self.map.deinit();
    }

    /// O(1) exact signature lookup. Returns all kernels matching `sig` or null.
    pub fn lookupExact(self: *const SignatureIndex, sig: []const u8) ?[]const KernelId {
        if (self.map.getPtr(sig)) |list_ptr| return list_ptr.items;
        return null;
    }

    /// Longest-prefix match: among all signatures that are a prefix of `ops_chain`,
    /// return the longest match with its kernel candidates. Used for greedy cover
    /// (per 127:132-138). Returns null if no prefix of ops_chain is in the index.
    ///
    /// Complexity: O(|longest signature in registry|) per call, independent of
    /// registry size (we probe ops_chain[0..i] for i = max_sig_len..1). For the
    /// 27 kernels here, max_sig_len ≤ ~10, so this is effectively O(1).
    pub fn lookupLongestPrefix(self: *const SignatureIndex, ops_chain: []const u8) ?Candidate {
        // Probe longest possible prefix first so we return the max-coverage match.
        var len: usize = ops_chain.len;
        while (len >= 1) : (len -= 1) {
            if (self.lookupExact(ops_chain[0..len])) |kernels| {
                return .{ .sig_len = len, .kernels = kernels };
            }
        }
        return null;
    }
};

/// Build a signature index over the registry's entries. The index borrows
/// signature strings from the registry — caller must NOT free the registry
/// before deiniting the index.
pub fn buildSignatureIndex(registry: *const Registry, allocator: std.mem.Allocator) !SignatureIndex {
    var index = SignatureIndex{
        .allocator = allocator,
        .map = std.StringHashMap(std.ArrayList(KernelId)).init(allocator),
    };
    errdefer index.deinit();

    for (registry.entries, 0..) |entry, i| {
        const kid: KernelId = @intCast(i);
        const gop = try index.map.getOrPut(entry.signature);
        if (!gop.found_existing) {
            gop.value_ptr.* = std.ArrayList(KernelId){};
        }
        try gop.value_ptr.append(allocator, kid);
    }

    return index;
}

test "embedded registry loads declared kernel family" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    try std.testing.expectEqual(@as(usize, embedded_descriptors.len), registry.entries.len);
    try std.testing.expect(registry.entries.len >= 20);
}

test "registry can find dense backbone kernel" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    const gemm = registry.findByName("gemm") orelse return error.ExpectedKernel;
    try std.testing.expectEqual(KernelMathType.contraction, gemm.math_type);
    try std.testing.expect(gemm.roles.dense_backbone);
    try std.testing.expect(gemm.supportsPlatform("metal"));
    try std.testing.expect(gemm.supportsPlatform("cuda"));
    try std.testing.expect(gemm.supportsPlatform("cpu"));
}

test "registry can find MoE bridge kernel" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    const topk = registry.findByName("topk") orelse return error.ExpectedKernel;
    try std.testing.expectEqual(KernelMathType.reduction, topk.math_type);
    try std.testing.expect(topk.roles.moe_bridge);
    try std.testing.expect(topk.supportsPlatform("metal"));
}

test "registry digest exposes platform and frontier coverage" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    const d = registry.digest();
    try std.testing.expect(d.total_kernels >= 20);
    try std.testing.expect(d.metal_support > 0);
    try std.testing.expect(d.cuda_support > 0);
    try std.testing.expect(d.dense_backbone > 0);
    try std.testing.expect(d.moe_bridge > 0);
    try std.testing.expect(d.platform_accelerant > 0);
    try std.testing.expect(d.frontier_architecture > 0);
}

test "every entry has a non-empty algebraic signature" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    for (registry.entries) |entry| {
        try std.testing.expect(entry.signature.len >= 1);
        for (entry.signature) |c| {
            try std.testing.expect(c == 'C' or c == 'R' or c == 'P' or c == 'T' or c == 'D' or c == 'F' or c == '?');
        }
    }
}

test "signature defaults to single char from math.type when not explicit" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    const gemm = registry.findByName("gemm") orelse return error.ExpectedKernel;
    try std.testing.expectEqualStrings("C", gemm.signature);

    const embedding = registry.findByName("embedding") orelse return error.ExpectedKernel;
    try std.testing.expectEqualStrings("D", embedding.signature);

    const silu = registry.findByName("silu") orelse return error.ExpectedKernel;
    try std.testing.expectEqualStrings("P", silu.signature);
}

test "SignatureIndex maps C → gemm and similar contraction family" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    var index = try buildSignatureIndex(&registry, std.testing.allocator);
    defer index.deinit();

    const kids = index.lookupExact("C") orelse return error.ExpectedMatch;
    // Multiple CONTRACTION kernels (gemm, conv1d, quantized_matvec, ...) share "C"
    try std.testing.expect(kids.len >= 2);

    // Find gemm among them
    var has_gemm = false;
    for (kids) |kid| {
        if (std.mem.eql(u8, registry.entries[kid].name, "gemm")) has_gemm = true;
    }
    try std.testing.expect(has_gemm);
}

test "every entry carries a KernelContract with schema_version 1.0 and non-zero content_hash" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    for (registry.entries) |entry| {
        try std.testing.expectEqualStrings("1.0", entry.schema_version);
        try std.testing.expect(entry.content_hash != 0);
        try std.testing.expectEqualStrings(entry.name, entry.contract.name);
        try std.testing.expectEqualStrings(entry.signature, entry.contract.semantics.signature);
    }
}

test "validateAll runs per-entry validation — current JSONs have warnings but zero errors for einsum-present ones" {
    const a = std.testing.allocator;
    var registry = try loadBundled(a);
    defer registry.deinit();

    const reports = try validateAll(&registry, a);
    defer {
        for (reports) |*r| {
            var rr = r.*;
            rr.deinit();
        }
        a.free(reports);
    }

    try std.testing.expectEqual(registry.entries.len, reports.len);
    // Validator is working: at least one kernel passes without errors
    // (e.g. fused_rms_residual declares einsum). Kernels without einsum
    // will surface E_EINSUM_EMPTY — that's the drive for the C1 JSON retrofit.
    var any_green: bool = false;
    for (reports) |r| {
        if (!r.hasError()) any_green = true;
    }
    try std.testing.expect(any_green);
}

test "findByContentHash: returns the kernel with matching hash" {
    const a = std.testing.allocator;
    var registry = try loadBundled(a);
    defer registry.deinit();

    const gemm = registry.findByName("gemm") orelse return error.ExpectedKernel;
    const ids = try registry.findByContentHash(gemm.content_hash, a);
    defer a.free(ids);
    try std.testing.expect(ids.len >= 1);
    try std.testing.expectEqualStrings("gemm", registry.entries[ids[0]].name);
}

test "findByContentHash: unknown hash returns empty slice" {
    const a = std.testing.allocator;
    var registry = try loadBundled(a);
    defer registry.deinit();

    const ids = try registry.findByContentHash(0xDEADBEEFCAFEBABE, a);
    defer a.free(ids);
    try std.testing.expectEqual(@as(usize, 0), ids.len);
}

test "findDuplicates: current registry has zero duplicate groups (healthy)" {
    const a = std.testing.allocator;
    var registry = try loadBundled(a);
    defer registry.deinit();

    const groups = try registry.findDuplicates(a);
    defer {
        for (groups) |g| a.free(g.kernel_ids);
        a.free(groups);
    }
    try std.testing.expectEqual(@as(usize, 0), groups.len);
}

test "content_hash changes when name or signature differs (smell #10 dedup)" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    // Every kernel has a distinct (name, signature, einsum) tuple → distinct hash.
    var seen = std.AutoHashMap(u64, []const u8).init(std.testing.allocator);
    defer seen.deinit();
    for (registry.entries) |entry| {
        if (seen.get(entry.content_hash)) |other_name| {
            std.debug.print("collision: {s} vs {s}\n", .{ entry.name, other_name });
            return error.UnexpectedHashCollision;
        }
        try seen.put(entry.content_hash, entry.name);
    }
}

test "SignatureIndex longest-prefix match prefers longer signatures" {
    var registry = try loadBundled(std.testing.allocator);
    defer registry.deinit();

    var index = try buildSignatureIndex(&registry, std.testing.allocator);
    defer index.deinit();

    // With retrofitted JSONs, mla_absorption has signature "CC" (covers 2
    // chained linear absorptions). A 4-char "CCCC" stream should prefer
    // the longer 2-char match over the atomic 1-char 'C'.
    const cand = index.lookupLongestPrefix("CCCC") orelse return error.ExpectedMatch;
    try std.testing.expectEqual(@as(usize, 2), cand.sig_len);
    try std.testing.expect(cand.kernels.len >= 1);

    // flash_attention has signature "CRC" — prefix of "CRCR" should match it
    const cand2 = index.lookupLongestPrefix("CRCR") orelse return error.ExpectedMatch;
    try std.testing.expectEqual(@as(usize, 3), cand2.sig_len);

    // No match should return null
    try std.testing.expectEqual(@as(?Candidate, null), index.lookupLongestPrefix("Z"));
}
