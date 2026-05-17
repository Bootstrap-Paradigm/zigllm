// placement.zig — Runtime placement execution for distributed inference
//
// Reads the PlacementPlan (derived from manifest.json) and executes the
// distributed forward pass using Approach A: host-side collective calls
// between per-layer vmfb invocations.
//
// Placement modes:
//   TP (tp > 1): each rank holds a column/row shard of each layer.
//     After every row-parallel layer (o_proj, down_proj), host calls
//     comm.allReduce() to sum partial results across ranks.
//
//   PP (pp > 1): model split at pp_split_layer. Stage 0 runs layers
//     [0, split), sends hidden state to stage 1 via comm.send/recv.
//     Stage 1 runs layers [split, num_layers) and produces logits.
//
//   Draft TP != Target TP (spec decode): draft model runs on rank 0
//     only (draft_tp=1 while target tp=N). After drafting, rank 0
//     broadcasts draft tokens to all ranks for parallel verification.
//
// This module is Approach A only. For Approach B (collective baked into
// vmfb via IREE flow.collective), this module is unused.

const std = @import("std");
const backend_mod = @import("backend.zig");
const collective_mod = @import("collective.zig");
const manifest_mod = @import("manifest.zig");

const IreeBackend = backend_mod.IreeBackend;
const ForwardResult = backend_mod.ForwardResult;
const Collective = collective_mod.Collective;
const Manifest = manifest_mod.Manifest;

// ============================================================
// PlacementPlan
// ============================================================

/// Describes how the model is distributed across ranks.
/// Built from manifest.json at startup; immutable during inference.
pub const PlacementPlan = struct {
    tp: u32, // Tensor parallelism degree
    pp: u32, // Pipeline parallelism degree
    rank: u32, // This rank's index (0-based)
    world_size: u32, // Total number of ranks (tp * pp)
    num_layers: u32, // Total layers in the model

    /// Module names after which to call AllReduce.
    /// Each inner slice contains the names for one layer (e.g., ["o_proj", "down_proj"]).
    /// Indexed by layer: allreduce_positions[layer_idx] = list of module names.
    allreduce_positions: []const []const []const u8,

    /// For PP: layers [0, pp_split_layer) run on stage 0,
    ///         layers [pp_split_layer, num_layers) run on stage 1.
    /// Ignored when pp == 1.
    pp_split_layer: u32,

    /// For speculative decoding: draft model may use different TP degree.
    /// If draft_tp < tp, draft runs only on ranks [0, draft_tp).
    /// After drafting, rank 0 broadcasts draft token ids to all ranks.
    draft_tp: u32,

    /// Size of hidden state activation (floats) for PP activation transfer.
    /// Typically batch * seq * hidden_size.
    activation_size: u32,

    /// Build a PlacementPlan from manifest + runtime rank info.
    pub fn fromManifest(manifest: Manifest, rank: u32, world_size: u32) PlacementPlan {
        return PlacementPlan{
            .tp = manifest.deployment.tp,
            .pp = manifest.deployment.pp,
            .rank = rank,
            .world_size = world_size,
            .num_layers = manifest.model.num_layers,
            .allreduce_positions = &.{},
            .pp_split_layer = manifest.model.num_layers / 2,
            .draft_tp = 1,
            .activation_size = manifest.model.hidden_size,
        };
    }

    /// Which PP stage does this rank belong to?
    /// Stage 0: ranks [0, tp)
    /// Stage 1: ranks [tp, 2*tp) (for pp=2)
    pub fn ppStage(self: PlacementPlan) u32 {
        if (self.pp <= 1) return 0;
        return self.rank / self.tp;
    }

    /// First layer index this rank should execute.
    pub fn firstLayer(self: PlacementPlan) u32 {
        if (self.pp <= 1) return 0;
        if (self.ppStage() == 0) return 0;
        return self.pp_split_layer;
    }

    /// One-past-last layer index this rank should execute.
    pub fn lastLayer(self: PlacementPlan) u32 {
        if (self.pp <= 1) return self.num_layers;
        if (self.ppStage() == 0) return self.pp_split_layer;
        return self.num_layers;
    }

    /// Whether this rank participates in drafting.
    pub fn isDraftRank(self: PlacementPlan) bool {
        return self.rank < self.draft_tp;
    }
};

// ============================================================
// Distributed forward execution
// ============================================================

/// Result of a distributed forward pass.
/// Contains logits only on the final PP stage (or all ranks for TP-only).
pub const DistributedResult = struct {
    /// Logits from the forward pass. Only valid on the last PP stage.
    logits: []const f32,
    /// Whether this rank produced logits (last PP stage).
    has_logits: bool,
};

/// Execute a distributed forward pass according to the placement plan.
///
/// For TP: runs all layers on every rank, inserting AllReduce between
///         row-parallel modules within each layer.
/// For PP: runs only this stage's layers, then sends/receives activations.
/// Combines naturally: TP within a stage, PP across stages.
pub fn executeDistributedForward(
    plan: PlacementPlan,
    backends: []const *IreeBackend,
    comm: *Collective,
    input_ids: []const i64,
    position: u32,
    kv_caches: []const []const f32,
    activation_buf: []f32,
) !DistributedResult {
    const first = plan.firstLayer();
    const last = plan.lastLayer();

    // --- PP recv: if we are stage > 0, receive activation from previous stage ---
    if (plan.pp > 1 and plan.ppStage() > 0) {
        const src_rank = plan.rank - plan.tp; // sender is same TP-local position in prev stage
        comm.recv(activation_buf, src_rank);
        std.debug.print("[placement] PP stage {d}: recv activation from rank {d}\n", .{
            plan.ppStage(), src_rank,
        });
    }

    // --- Layer-by-layer execution with AllReduce ---
    var result: ForwardResult = ForwardResult{ .logits = &[_]f32{} };

    for (first..last) |layer_idx| {
        // Select the per-layer backend (or single backend for whole-model vmfb)
        const backend_idx = if (backends.len > 1) layer_idx else 0;
        const be = backends[backend_idx];

        // Build per-layer KV cache slice
        // Convention: kv_caches[2*layer + 0] = K, kv_caches[2*layer + 1] = V
        const kv_start = layer_idx * 2;
        const kv_end = kv_start + 2;
        const layer_kv = if (kv_end <= kv_caches.len)
            kv_caches[kv_start..kv_end]
        else
            &[_][]const f32{};

        result = try be.forward(input_ids, position, layer_kv);

        // AllReduce after row-parallel modules
        if (plan.tp > 1) {
            executeLayerAllReduce(plan, comm, activation_buf, @intCast(layer_idx));
        }
    }

    // --- PP send: if we are not the last stage, send activation to next stage ---
    if (plan.pp > 1 and plan.ppStage() < plan.pp - 1) {
        const dst_rank = plan.rank + plan.tp;
        comm.send(activation_buf, dst_rank);
        std.debug.print("[placement] PP stage {d}: send activation to rank {d}\n", .{
            plan.ppStage(), dst_rank,
        });
        return DistributedResult{ .logits = &[_]f32{}, .has_logits = false };
    }

    return DistributedResult{ .logits = result.logits, .has_logits = true };
}

/// Call AllReduce for a given layer, once per allreduce position.
/// In a typical transformer, this is 2 AllReduces per layer:
///   1. After attention o_proj (row-parallel)
///   2. After MLP down_proj (row-parallel)
fn executeLayerAllReduce(
    plan: PlacementPlan,
    comm: *Collective,
    activation_buf: []f32,
    layer_idx: u32,
) void {
    if (layer_idx < plan.allreduce_positions.len) {
        const positions = plan.allreduce_positions[layer_idx];
        for (positions) |module_name| {
            std.debug.print("[placement] AllReduce layer {d} after {s}\n", .{
                layer_idx, module_name,
            });
            comm.allReduce(activation_buf);
        }
    } else {
        // Default: 2 AllReduces per transformer layer (attention + MLP)
        comm.allReduce(activation_buf);
        comm.allReduce(activation_buf);
    }
}

// ============================================================
// Speculative decoding with asymmetric TP
// ============================================================

/// Execute speculative decoding when draft and target have different TP.
///
/// Typical scenario: draft_tp=1, target_tp=4.
///   1. Rank 0 runs the draft model to produce K draft tokens.
///   2. Rank 0 broadcasts draft tokens to all ranks.
///   3. All ranks run target model verification in parallel (TP=4).
///
/// draft_backend: the draft model's IreeBackend (only used on draft ranks)
/// target_backends: the target model's per-layer backends (used on all ranks)
pub fn executeSpeculativeDraft(
    plan: PlacementPlan,
    draft_backend: *IreeBackend,
    comm: *Collective,
    input_ids: []const i64,
    position: u32,
    kv_caches: []const []const f32,
    draft_tokens_buf: []i64,
    max_draft_len: u32,
) !u32 {
    // Only draft ranks run the draft model
    if (!plan.isDraftRank()) {
        // Non-draft ranks wait for broadcast
        var f32_buf = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(draft_tokens_buf));
        comm.broadcast(f32_buf, 0);
        return max_draft_len;
    }

    // --- Draft on rank 0 (or ranks < draft_tp) ---
    var num_drafted: u32 = 0;
    var current_pos = position;

    for (0..max_draft_len) |i| {
        const result = try draft_backend.forward(input_ids, current_pos, kv_caches);

        // Greedy: pick argmax from logits
        const token = argmaxToken(result.logits);
        draft_tokens_buf[i] = token;
        num_drafted += 1;
        current_pos += 1;

        // Early stop on EOS (token_id 0 as sentinel)
        if (token == 0) break;
    }

    std.debug.print("[placement] Draft: {d} tokens from rank {d}\n", .{
        num_drafted, plan.rank,
    });

    // Broadcast draft tokens to all ranks for parallel verification
    if (plan.tp > plan.draft_tp) {
        var f32_buf = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(draft_tokens_buf));
        comm.broadcast(f32_buf, 0);
    }

    return num_drafted;
}

/// Argmax over a logits slice. Returns the token id with highest logit.
fn argmaxToken(logits: []const f32) i64 {
    if (logits.len == 0) return 0;

    var best_idx: usize = 0;
    var best_val: f32 = logits[0];
    for (logits[1..], 1..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

// ============================================================
// Full speculative decoding step (draft + verify)
// ============================================================

/// One complete speculative decoding iteration:
///   1. Draft tokens (on draft ranks)
///   2. Broadcast draft tokens
///   3. Verify with target model (TP-parallel)
///   4. Return accepted tokens
pub fn executeSpeculativeStep(
    plan: PlacementPlan,
    draft_backend: *IreeBackend,
    target_backends: []const *IreeBackend,
    comm: *Collective,
    input_ids: []const i64,
    position: u32,
    kv_caches: []const []const f32,
    draft_tokens_buf: []i64,
    activation_buf: []f32,
    max_draft_len: u32,
) !DistributedResult {
    // Step 1+2: Draft and broadcast
    const num_drafted = try executeSpeculativeDraft(
        plan,
        draft_backend,
        comm,
        input_ids,
        position,
        kv_caches,
        draft_tokens_buf,
        max_draft_len,
    );
    _ = num_drafted;

    // Step 3: Verify with target model (all ranks participate with full TP)
    // Feed draft tokens through target model in one batched forward
    const verify_result = try executeDistributedForward(
        plan,
        target_backends,
        comm,
        draft_tokens_buf,
        position,
        kv_caches,
        activation_buf,
    );

    return verify_result;
}

// ============================================================
// Plan validation
// ============================================================

/// Validate that a PlacementPlan is internally consistent.
pub fn validatePlan(plan: PlacementPlan) !void {
    // world_size must equal tp * pp
    if (plan.world_size != plan.tp * plan.pp) {
        std.debug.print("[placement] ERROR: world_size ({d}) != tp ({d}) * pp ({d})\n", .{
            plan.world_size, plan.tp, plan.pp,
        });
        return error.InvalidPlan;
    }

    // rank must be < world_size
    if (plan.rank >= plan.world_size) {
        std.debug.print("[placement] ERROR: rank ({d}) >= world_size ({d})\n", .{
            plan.rank, plan.world_size,
        });
        return error.InvalidPlan;
    }

    // pp_split_layer must be within [1, num_layers) for pp > 1
    if (plan.pp > 1) {
        if (plan.pp_split_layer == 0 or plan.pp_split_layer >= plan.num_layers) {
            std.debug.print("[placement] ERROR: pp_split_layer ({d}) out of range [1, {d})\n", .{
                plan.pp_split_layer, plan.num_layers,
            });
            return error.InvalidPlan;
        }
    }

    // draft_tp must divide tp evenly (or be equal)
    if (plan.draft_tp > plan.tp) {
        std.debug.print("[placement] ERROR: draft_tp ({d}) > tp ({d})\n", .{
            plan.draft_tp, plan.tp,
        });
        return error.InvalidPlan;
    }

    // num_layers must be > 0
    if (plan.num_layers == 0) {
        return error.InvalidPlan;
    }
}

// ============================================================
// Tests
// ============================================================

test "plan from manifest defaults" {
    const manifest = Manifest{
        .model = .{
            .num_layers = 24,
            .hidden_size = 896,
        },
        .deployment = .{
            .tp = 2,
            .pp = 1,
        },
    };

    const plan = PlacementPlan.fromManifest(manifest, 0, 2);

    try std.testing.expectEqual(@as(u32, 2), plan.tp);
    try std.testing.expectEqual(@as(u32, 1), plan.pp);
    try std.testing.expectEqual(@as(u32, 0), plan.rank);
    try std.testing.expectEqual(@as(u32, 2), plan.world_size);
    try std.testing.expectEqual(@as(u32, 24), plan.num_layers);
    try std.testing.expectEqual(@as(u32, 12), plan.pp_split_layer);
    try std.testing.expectEqual(@as(u32, 1), plan.draft_tp);
}

test "pp stage assignment" {
    // 4 ranks: tp=2, pp=2 → stage 0 = ranks {0,1}, stage 1 = ranks {2,3}
    const plan_r0 = PlacementPlan{
        .tp = 2, .pp = 2, .rank = 0, .world_size = 4,
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 1, .activation_size = 896,
    };
    const plan_r2 = PlacementPlan{
        .tp = 2, .pp = 2, .rank = 2, .world_size = 4,
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 1, .activation_size = 896,
    };
    const plan_r3 = PlacementPlan{
        .tp = 2, .pp = 2, .rank = 3, .world_size = 4,
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 1, .activation_size = 896,
    };

    try std.testing.expectEqual(@as(u32, 0), plan_r0.ppStage());
    try std.testing.expectEqual(@as(u32, 1), plan_r2.ppStage());
    try std.testing.expectEqual(@as(u32, 1), plan_r3.ppStage());

    // Stage 0 runs layers [0, 12), stage 1 runs layers [12, 24)
    try std.testing.expectEqual(@as(u32, 0), plan_r0.firstLayer());
    try std.testing.expectEqual(@as(u32, 12), plan_r0.lastLayer());
    try std.testing.expectEqual(@as(u32, 12), plan_r2.firstLayer());
    try std.testing.expectEqual(@as(u32, 24), plan_r2.lastLayer());
}

test "tp only - all layers on every rank" {
    const plan = PlacementPlan{
        .tp = 4, .pp = 1, .rank = 2, .world_size = 4,
        .num_layers = 32, .allreduce_positions = &.{},
        .pp_split_layer = 16, .draft_tp = 1, .activation_size = 1024,
    };

    try std.testing.expectEqual(@as(u32, 0), plan.firstLayer());
    try std.testing.expectEqual(@as(u32, 32), plan.lastLayer());
    try std.testing.expectEqual(@as(u32, 0), plan.ppStage());
}

test "draft rank detection" {
    const plan_rank0 = PlacementPlan{
        .tp = 4, .pp = 1, .rank = 0, .world_size = 4,
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 1, .activation_size = 896,
    };
    const plan_rank1 = PlacementPlan{
        .tp = 4, .pp = 1, .rank = 1, .world_size = 4,
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 1, .activation_size = 896,
    };

    // draft_tp=1 → only rank 0 is a draft rank
    try std.testing.expect(plan_rank0.isDraftRank());
    try std.testing.expect(!plan_rank1.isDraftRank());
}

test "plan validation - valid" {
    const plan = PlacementPlan{
        .tp = 2, .pp = 2, .rank = 0, .world_size = 4,
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 1, .activation_size = 896,
    };
    try validatePlan(plan);
}

test "plan validation - world_size mismatch" {
    const plan = PlacementPlan{
        .tp = 2, .pp = 2, .rank = 0, .world_size = 3, // 3 != 2*2
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 1, .activation_size = 896,
    };
    try std.testing.expectError(error.InvalidPlan, validatePlan(plan));
}

test "plan validation - rank out of range" {
    const plan = PlacementPlan{
        .tp = 2, .pp = 1, .rank = 5, .world_size = 2, // rank >= world_size
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 1, .activation_size = 896,
    };
    try std.testing.expectError(error.InvalidPlan, validatePlan(plan));
}

test "plan validation - bad pp_split_layer" {
    const plan = PlacementPlan{
        .tp = 2, .pp = 2, .rank = 0, .world_size = 4,
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 0, // invalid: must be >= 1 for pp > 1
        .draft_tp = 1, .activation_size = 896,
    };
    try std.testing.expectError(error.InvalidPlan, validatePlan(plan));
}

test "plan validation - draft_tp > tp" {
    const plan = PlacementPlan{
        .tp = 2, .pp = 1, .rank = 0, .world_size = 2,
        .num_layers = 24, .allreduce_positions = &.{},
        .pp_split_layer = 12, .draft_tp = 4, // draft_tp > tp
        .activation_size = 896,
    };
    try std.testing.expectError(error.InvalidPlan, validatePlan(plan));
}

test "argmax basic" {
    const logits = [_]f32{ 0.1, 0.9, 0.3, 0.7 };
    try std.testing.expectEqual(@as(i64, 1), argmaxToken(&logits));
}

test "argmax empty" {
    const logits = [_]f32{};
    try std.testing.expectEqual(@as(i64, 0), argmaxToken(&logits));
}

test "argmax single" {
    const logits = [_]f32{42.0};
    try std.testing.expectEqual(@as(i64, 0), argmaxToken(&logits));
}

test "distributed forward tp only - smoke" {
    // Smoke test: TP=1 (single rank), verify the function runs without error.
    // With real IREE backends, forward() would produce actual logits.
    const allocator = std.testing.allocator;

    var config = backend_mod.IreeConfig{
        .vmfb_path = "test.vmfb",
        .irpa_path = "test.irpa",
        .device = "local-task",
        .num_layers = 4,
        .num_kv_heads = 2,
        .head_dim = 64,
        .vocab_size = 1000,
        .past_seq = 128,
    };
    _ = &config;

    var be = try IreeBackend.init(allocator, config);
    defer be.deinit();

    var comm = Collective.init(.none, 0, 1);
    defer comm.deinit();

    const plan = PlacementPlan{
        .tp = 1, .pp = 1, .rank = 0, .world_size = 1,
        .num_layers = 4, .allreduce_positions = &.{},
        .pp_split_layer = 2, .draft_tp = 1, .activation_size = 128,
    };

    var backends = [_]*IreeBackend{&be};
    const input_ids = [_]i64{ 1, 2, 3 };
    var activation_buf: [128]f32 = undefined;
    @memset(&activation_buf, 0.0);

    const result = try executeDistributedForward(
        plan,
        &backends,
        &comm,
        &input_ids,
        0,
        &.{},
        &activation_buf,
    );

    try std.testing.expect(result.has_logits);
}
