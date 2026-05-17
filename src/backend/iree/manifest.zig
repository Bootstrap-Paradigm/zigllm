// manifest.zig — Read manifest.json, select best artifacts
//
// Manifest is the DECLARATIVE interface between Python build-time and Zig runtime.
// Python produces manifest.json; Zig reads it. Neither knows the other's implementation.
//
// manifest.json contains:
//   model: metadata (layers, heads, vocab, dtype)
//   artifacts: paths to vmfbs (per backend) + irpa
//   cost: measured latency (per backend × past_seq)
//   placement: AllReduce positions, sharding spec
//   feature_check: errors/warnings from compile-time analysis

const std = @import("std");
const json = std.json;

pub const Manifest = struct {
    version: []const u8 = "1.0",
    model: ModelMeta = .{},
    deployment: Deployment = .{},
    artifacts: Artifacts = .{},
    shape_buckets: ShapeBuckets = .{},
    cost_measurements: []const CostEntry = &.{},
    placement: Placement = .{},
    feature_check: FeatureCheck = .{},
    // Route metadata for MoE / router-based topologies. Present so the
    // witness tools under src/tools/router_*_witness.zig compile without
    // a separate IREE manifest. Defaults keep all dense paths in tact —
    // `requires_router_runtime_object=false` means nothing bolts on.
    // (T档, 2026-04-17: fixes pre-existing build errors.)
    route: Route = .{},

    pub const Route = struct {
        lane: []const u8 = "dense_mainline",
        kind: []const u8 = "dense_mainline",
        intake_kind: []const u8 = "dense_mainline",
        maturity: []const u8 = "Solved",
        ordinary_compile_allowed: bool = true,
        reason: []const u8 = "",
        next_action: []const u8 = "compile_dense_mainline",
        requires_router_runtime_object: bool = false,
        requires_process_isolation: bool = false,
        custom_op_admission_lane: bool = false,
        route_local_witness_attached: bool = false,
        router: Router = .{},

        pub const Router = struct {
            enabled: bool = false,
            top_k: u32 = 0,
            sorted: bool = false,
            uses_gather: bool = false,
            uses_scatter: bool = false,
            ordinary_import_ok: bool = true,
            historical_workaround_exists: bool = false,
            runtime_object_attached: bool = false,
        };
    };

    pub const ModelMeta = struct {
        name: []const u8 = "",
        model_type: []const u8 = "llama",
        hidden_size: u32 = 0,
        num_layers: u32 = 0,
        vocab_size: u32 = 0,
        num_attention_heads: u32 = 0,
        num_kv_heads: u32 = 0,
        head_dim: u32 = 0,
        intermediate_size: u32 = 0,
        dtype: []const u8 = "float32",
    };

    pub const Deployment = struct {
        tp: u32 = 1,
        ep: u32 = 1,
        pp: u32 = 1,
        platform: []const u8 = "cpu",
        quantization: ?[]const u8 = null,
    };

    pub const Artifacts = struct {
        target_vmfbs: ?json.Value = null,  // Parsed lazily
        draft_vmfbs: ?json.Value = null,
        weight_files: ?json.Value = null,
    };

    pub const ShapeBuckets = struct {
        batch: []const u32 = &.{ 1, 4, 8 },
        seq_prefill: []const u32 = &.{ 128, 512, 2048 },
    };

    pub const CostEntry = struct {
        backend: []const u8,
        past_seq: u32,
        latency_ms: f32,
        vmfb_path: []const u8 = "",
        /// Restored 2026-04-17 M0: test_l1_complete expects this field.
        /// Values: "measured" (default), "native_metal", "roofline_derived", etc.
        source: []const u8 = "measured",
    };

    pub const Placement = struct {
        allreduce_count: u32 = 0,
        sharded_params: u32 = 0,
        replicated_params: u32 = 0,
    };

    pub const FeatureCheck = struct {
        passed: bool = true,
        errors: u32 = 0,
        warnings: u32 = 0,
    };
};

/// Load manifest from file.
pub fn loadManifest(allocator: std.mem.Allocator, path: []const u8) !json.Parsed(Manifest) {
    const bytes = try std.fs.cwd().readFileAlloc(allocator, path, 10 * 1024 * 1024);
    defer allocator.free(bytes);
    return try json.parseFromSlice(Manifest, allocator, bytes, .{ .ignore_unknown_fields = true });
}

/// Select best vmfb path for given backend + past_seq.
/// Returns the path string, or null if not found.
pub fn selectVmfb(manifest: Manifest, target_backend: []const u8, past_seq: u32) ?[]const u8 {
    // Look through cost measurements for best match
    var best_path: ?[]const u8 = null;
    var best_latency: f32 = std.math.inf(f32);

    for (manifest.cost_measurements) |entry| {
        if (std.mem.eql(u8, entry.backend, target_backend) and
            entry.past_seq == past_seq and
            entry.latency_ms < best_latency)
        {
            best_latency = entry.latency_ms;
            best_path = entry.vmfb_path;
        }
    }
    return best_path;
}

/// Select best backend for given past_seq (lowest latency).
pub fn selectBestBackend(manifest: Manifest, past_seq: u32) struct { backend: []const u8, latency_ms: f32 } {
    var best_backend: []const u8 = "local-task";
    var best_latency: f32 = std.math.inf(f32);

    for (manifest.cost_measurements) |entry| {
        if (entry.past_seq == past_seq and entry.latency_ms < best_latency) {
            best_latency = entry.latency_ms;
            best_backend = entry.backend;
        }
    }
    return .{ .backend = best_backend, .latency_ms = best_latency };
}
