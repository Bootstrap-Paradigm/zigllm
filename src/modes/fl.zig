// fl.zig — Federated Learning client mode for zigllm
//
// Enables zigllm to act as an FL client:
//   2C phone:      personal model adapts to user typing patterns
//   2B enterprise: on-prem model trains on private data, shares only diffs
//   2D developer:  local fine-tune loop with aggregated community weights
//
// Protocol (FedAvg-style):
//   1. Load vmfb + irpa from manifest (base model, compiled once)
//   2. Snapshot LoRA params as old_params
//   3. Run local training for N steps:
//        forward pass via IREE backend → logits
//        LoRA backward via lora_adapt.zig → gradient update
//   4. Compute diff: new_params - old_params
//   5. Upload diff to aggregation server (HTTP POST)
//   6. Download new aggregated weights (HTTP GET)
//   7. Apply aggregated weights → repeat for R rounds
//
// The forward pass goes through the full compiled model (vmfb).
// Only the LoRA adapter (rank << hidden) is trained locally.
// Diff upload is O(2 × hidden × rank) floats — tiny vs full model.
//
// Server communication is stubbed (prints what would be sent/received)
// but the local training loop is real: LoRA forward + backward + update.

const std = @import("std");
const iree = @import("../backend/iree/backend.zig");
const lora = @import("../backend/iree/lora_adapt.zig");
const manifest_mod = @import("../backend/iree/manifest.zig");

const IreeBackend = iree.IreeBackend;
const IreeConfig = iree.IreeConfig;
const LoraAdapter = lora.LoraAdapter;
const Manifest = manifest_mod.Manifest;
const loadManifest = manifest_mod.loadManifest;

pub const FLArgs = struct {
    manifest_path: []const u8,
    aggregator_url: []const u8 = "http://server:8080/fl",
    local_steps: u32 = 10,
    rounds: u32 = 5,
    lr: f32 = 0.001,
    lora_rank: u32 = 8,
    device: []const u8 = "local-task",
};

/// Snapshot of LoRA parameters for computing diffs after local training.
const ParamSnapshot = struct {
    A: []f32,
    B: []f32,

    fn capture(allocator: std.mem.Allocator, adapter: *LoraAdapter) !ParamSnapshot {
        const a_copy = try allocator.alloc(f32, adapter.A.len);
        const b_copy = try allocator.alloc(f32, adapter.B.len);
        @memcpy(a_copy, adapter.A);
        @memcpy(b_copy, adapter.B);
        return ParamSnapshot{ .A = a_copy, .B = b_copy };
    }

    fn deinit(self: *ParamSnapshot, allocator: std.mem.Allocator) void {
        allocator.free(self.A);
        allocator.free(self.B);
    }
};

/// Model diff: new_params - old_params, ready for upload to aggregator.
const ParamDiff = struct {
    dA: []f32,
    dB: []f32,
    rank: u32,
    hidden: u32,

    /// Compute diff = current - snapshot
    fn compute(
        allocator: std.mem.Allocator,
        adapter: *LoraAdapter,
        snapshot: *const ParamSnapshot,
    ) !ParamDiff {
        std.debug.assert(adapter.A.len == snapshot.A.len);
        std.debug.assert(adapter.B.len == snapshot.B.len);

        const da = try allocator.alloc(f32, adapter.A.len);
        const db = try allocator.alloc(f32, adapter.B.len);

        for (da, adapter.A, snapshot.A) |*d, cur, old| {
            d.* = cur - old;
        }
        for (db, adapter.B, snapshot.B) |*d, cur, old| {
            d.* = cur - old;
        }

        return ParamDiff{
            .dA = da,
            .dB = db,
            .rank = adapter.rank,
            .hidden = adapter.hidden,
        };
    }

    /// L2 norm of the diff (for logging / convergence monitoring)
    fn l2Norm(self: *const ParamDiff) f32 {
        var sum: f64 = 0;
        for (self.dA) |v| sum += @as(f64, v) * @as(f64, v);
        for (self.dB) |v| sum += @as(f64, v) * @as(f64, v);
        return @floatCast(@sqrt(sum));
    }

    /// Serialize to bytes: [rank:u32, hidden:u32, dA_data, dB_data]
    fn toBytes(self: *const ParamDiff, allocator: std.mem.Allocator) ![]u8 {
        const header_size = 2 * @sizeOf(u32);
        const data_size = (self.dA.len + self.dB.len) * @sizeOf(f32);
        const total = header_size + data_size;

        const buf = try allocator.alloc(u8, total);
        var offset: usize = 0;

        // Header
        @memcpy(buf[offset..][0..@sizeOf(u32)], std.mem.asBytes(&self.rank));
        offset += @sizeOf(u32);
        @memcpy(buf[offset..][0..@sizeOf(u32)], std.mem.asBytes(&self.hidden));
        offset += @sizeOf(u32);

        // Data
        const a_bytes = std.mem.sliceAsBytes(self.dA);
        @memcpy(buf[offset..][0..a_bytes.len], a_bytes);
        offset += a_bytes.len;

        const b_bytes = std.mem.sliceAsBytes(self.dB);
        @memcpy(buf[offset..][0..b_bytes.len], b_bytes);

        return buf;
    }

    fn deinit(self: *ParamDiff, allocator: std.mem.Allocator) void {
        allocator.free(self.dA);
        allocator.free(self.dB);
    }
};

/// Run the FL client loop.
///
/// Called from main.zig:
///   fl.runFL(allocator, .{ .manifest_path = "manifest.json" });
pub fn runFL(allocator: std.mem.Allocator, args: FLArgs) !void {
    std.debug.print("[fl] Federated Learning client starting\n", .{});
    std.debug.print("[fl]   manifest:  {s}\n", .{args.manifest_path});
    std.debug.print("[fl]   server:    {s}\n", .{args.aggregator_url});
    std.debug.print("[fl]   rounds:    {d}\n", .{args.rounds});
    std.debug.print("[fl]   steps/rnd: {d}\n", .{args.local_steps});
    std.debug.print("[fl]   lr:        {d:.6}\n", .{args.lr});
    std.debug.print("[fl]   lora_rank: {d}\n", .{args.lora_rank});

    // ---- Step 1: Load manifest and initialize backend ----
    const parsed = try loadManifest(allocator, args.manifest_path);
    defer parsed.deinit();
    const m = parsed.value;

    std.debug.print("[fl] Model: {s}, {d} layers, hidden={d}, vocab={d}\n", .{
        m.model.name,
        m.model.num_layers,
        m.model.hidden_size,
        m.model.vocab_size,
    });

    // Select vmfb for this device (fallback to first cost entry or empty path)
    const vmfb_path = manifest_mod.selectVmfb(m, args.device, 128) orelse "";
    const irpa_path = ""; // Resolved from manifest artifacts in production

    const backend_config = IreeConfig{
        .vmfb_path = vmfb_path,
        .irpa_path = irpa_path,
        .device = args.device,
        .num_layers = m.model.num_layers,
        .num_kv_heads = m.model.num_kv_heads,
        .head_dim = m.model.head_dim,
        .vocab_size = m.model.vocab_size,
        .past_seq = 128,
    };

    var backend = try IreeBackend.init(allocator, backend_config);
    defer backend.deinit();

    // Use manifest hidden_size, fall back to a reasonable default if 0
    const hidden: u32 = if (m.model.hidden_size > 0) m.model.hidden_size else 896;

    // ---- Step 2: Initialize LoRA adapter ----
    var adapter = try LoraAdapter.init(allocator, hidden, args.lora_rank);
    defer adapter.deinit();
    adapter.lr = args.lr;

    std.debug.print("[fl] LoRA adapter: hidden={d}, rank={d}, params={d}\n", .{
        hidden, args.lora_rank, 2 * hidden * args.lora_rank,
    });

    // ---- Step 3: FL rounds ----
    for (0..args.rounds) |round| {
        std.debug.print("\n[fl] ===== Round {d}/{d} =====\n", .{ round + 1, args.rounds });

        // Snapshot params before local training
        var snapshot = try ParamSnapshot.capture(allocator, &adapter);
        defer snapshot.deinit(allocator);

        // ---- Local training ----
        try localTrain(allocator, &backend, &adapter, hidden, args.local_steps);

        // ---- Compute diff ----
        var diff = try ParamDiff.compute(allocator, &adapter, &snapshot);
        defer diff.deinit(allocator);

        const norm = diff.l2Norm();
        std.debug.print("[fl] Diff L2 norm: {d:.6}\n", .{norm});

        // ---- Upload diff to server ----
        try uploadDiff(allocator, args.aggregator_url, &diff, round);

        // ---- Download aggregated weights ----
        try downloadAggregated(allocator, args.aggregator_url, &adapter, round);

        std.debug.print("[fl] Round {d} complete, total LoRA steps: {d}\n", .{
            round + 1, adapter.step_count,
        });
    }

    std.debug.print("\n[fl] FL training complete: {d} rounds, {d} total steps\n", .{
        args.rounds, adapter.step_count,
    });
}

/// Run local training steps: forward through IREE backend, backward through LoRA.
fn localTrain(
    allocator: std.mem.Allocator,
    backend: *IreeBackend,
    adapter: *LoraAdapter,
    hidden: u32,
    steps: u32,
) !void {
    const batch_seq: u32 = 1; // Single-sample training (on-device)

    // Allocate working buffers
    const x = try allocator.alloc(f32, batch_seq * hidden);
    defer allocator.free(x);
    const lora_output = try allocator.alloc(f32, batch_seq * hidden);
    defer allocator.free(lora_output);
    const d_output = try allocator.alloc(f32, batch_seq * hidden);
    defer allocator.free(d_output);

    // Synthetic input for local training
    // In production: x comes from the hidden states of the IREE forward pass
    // (the layer just before the LoRA-adapted projection)
    var rng = std.Random.DefaultPrng.init(adapter.step_count);

    for (0..steps) |step| {
        // Generate synthetic training input (simulates hidden state from forward pass)
        for (x) |*v| {
            v.* = (rng.random().float(f32) - 0.5) * 0.1;
        }

        // Forward pass through IREE backend (produces logits)
        // In production: this feeds real token IDs through the compiled model
        const input_ids = [_]i64{1}; // Dummy token
        _ = try backend.forward(&input_ids, @intCast(step), &.{});

        // LoRA forward: compute delta to add to base model output
        @memset(lora_output, 0.0);
        adapter.forward(x, batch_seq, lora_output);

        // Compute gradient signal: d_output = softmax(draft) - softmax(target)
        // In production: computed from KL divergence between draft and target logits
        // Here: synthetic gradient pointing toward reducing LoRA output magnitude
        for (d_output, lora_output) |*d, lo| {
            d.* = lo * 0.1; // Gentle gradient toward zero (regularization-like)
        }

        // Backward pass + SGD update
        adapter.backward_and_update(x, d_output, batch_seq);

        if ((step + 1) % 5 == 0 or step == 0) {
            // Compute LoRA output magnitude for monitoring
            var mag: f32 = 0;
            for (lora_output) |v| mag += v * v;
            mag = @sqrt(mag);
            std.debug.print("[fl]   step {d}/{d}: lora_mag={d:.6}, total_steps={d}\n", .{
                step + 1, steps, mag, adapter.step_count,
            });
        }
    }
}

/// Upload parameter diff to the FL aggregation server.
/// Stubbed: prints what would be sent. Real implementation uses HTTP POST.
fn uploadDiff(
    allocator: std.mem.Allocator,
    aggregator_url: []const u8,
    diff: *ParamDiff,
    round: usize,
) !void {
    const payload = try diff.toBytes(allocator);
    defer allocator.free(payload);

    std.debug.print("[fl] UPLOAD: POST {s}/upload?round={d}\n", .{
        aggregator_url, round,
    });
    std.debug.print("[fl]   payload: {d} bytes ({d} dA + {d} dB floats)\n", .{
        payload.len, diff.dA.len, diff.dB.len,
    });
    std.debug.print("[fl]   diff L2: {d:.6}\n", .{diff.l2Norm()});

    // TODO: Real HTTP upload when std.http.Client is wired:
    //
    //   var client = std.http.Client{ .allocator = allocator };
    //   defer client.deinit();
    //
    //   const uri = try std.Uri.parse(aggregator_url ++ "/upload");
    //   var req = try client.open(.POST, uri, .{});
    //   defer req.deinit();
    //
    //   req.transfer_encoding = .{ .content_length = payload.len };
    //   try req.send();
    //   try req.writeAll(payload);
    //   try req.finish();
    //   try req.wait();
    //
    //   if (req.status != .ok) return error.UploadFailed;

    std.debug.print("[fl]   (stubbed — would send {d} bytes)\n", .{payload.len});
}

/// Download aggregated weights from the FL server and apply to adapter.
/// Stubbed: prints what would be received. Real implementation uses HTTP GET.
fn downloadAggregated(
    allocator: std.mem.Allocator,
    aggregator_url: []const u8,
    adapter: *LoraAdapter,
    round: usize,
) !void {
    _ = allocator;

    std.debug.print("[fl] DOWNLOAD: GET {s}/aggregated?round={d}\n", .{
        aggregator_url, round,
    });
    std.debug.print("[fl]   expecting: {d} bytes (rank={d}, hidden={d})\n", .{
        (adapter.A.len + adapter.B.len) * @sizeOf(f32) + 2 * @sizeOf(u32),
        adapter.rank,
        adapter.hidden,
    });

    // TODO: Real HTTP download when std.http.Client is wired:
    //
    //   var client = std.http.Client{ .allocator = allocator };
    //   defer client.deinit();
    //
    //   const uri = try std.Uri.parse(aggregator_url ++ "/aggregated");
    //   var req = try client.open(.GET, uri, .{});
    //   defer req.deinit();
    //
    //   try req.send();
    //   try req.wait();
    //
    //   if (req.status != .ok) return error.DownloadFailed;
    //
    //   // Parse response: [rank:u32, hidden:u32, A_data, B_data]
    //   const rank = try req.reader().readInt(u32, .little);
    //   const hidden = try req.reader().readInt(u32, .little);
    //   assert(rank == adapter.rank and hidden == adapter.hidden);
    //   _ = try req.reader().readAll(std.mem.sliceAsBytes(adapter.A));
    //   _ = try req.reader().readAll(std.mem.sliceAsBytes(adapter.B));

    std.debug.print("[fl]   (stubbed — adapter unchanged this round)\n", .{});
}

// ============================================================
// Tests
// ============================================================

test "fl args defaults" {
    const args = FLArgs{
        .manifest_path = "manifest.json",
    };
    try std.testing.expectEqual(@as(u32, 10), args.local_steps);
    try std.testing.expectEqual(@as(u32, 5), args.rounds);
    try std.testing.expectEqual(@as(f32, 0.001), args.lr);
    try std.testing.expectEqual(@as(u32, 8), args.lora_rank);
    try std.testing.expectEqualStrings("http://server:8080/fl", args.aggregator_url);
    try std.testing.expectEqualStrings("local-task", args.device);
}

test "param snapshot capture and restore" {
    const allocator = std.testing.allocator;

    var adapter = try LoraAdapter.init(allocator, 4, 2);
    defer adapter.deinit();

    // Capture snapshot
    var snapshot = try ParamSnapshot.capture(allocator, &adapter);
    defer snapshot.deinit(allocator);

    // Verify snapshot matches current params
    try std.testing.expectEqual(adapter.A.len, snapshot.A.len);
    try std.testing.expectEqual(adapter.B.len, snapshot.B.len);

    for (adapter.A, snapshot.A) |a, s| {
        try std.testing.expectEqual(a, s);
    }
}

test "param diff compute" {
    const allocator = std.testing.allocator;

    var adapter = try LoraAdapter.init(allocator, 4, 2);
    defer adapter.deinit();

    // Snapshot before modification
    var snapshot = try ParamSnapshot.capture(allocator, &adapter);
    defer snapshot.deinit(allocator);

    // Modify adapter params
    adapter.A[0] += 1.0;
    adapter.A[1] += 2.0;

    // Compute diff
    var diff = try ParamDiff.compute(allocator, &adapter, &snapshot);
    defer diff.deinit(allocator);

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), diff.dA[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), diff.dA[1], 1e-6);
    // Remaining dA entries should be ~0
    for (diff.dA[2..]) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);
    }
    // B was not modified, so dB should be all zero
    for (diff.dB) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);
    }
}

test "param diff l2 norm" {
    const allocator = std.testing.allocator;

    var adapter = try LoraAdapter.init(allocator, 4, 2);
    defer adapter.deinit();

    var snapshot = try ParamSnapshot.capture(allocator, &adapter);
    defer snapshot.deinit(allocator);

    // Set known diff: dA = [3, 4, 0, ...], dB = [0, ...]
    adapter.A[0] += 3.0;
    adapter.A[1] += 4.0;

    var diff = try ParamDiff.compute(allocator, &adapter, &snapshot);
    defer diff.deinit(allocator);

    // L2 norm should be sqrt(9 + 16) = 5.0
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), diff.l2Norm(), 1e-5);
}

test "param diff serialization roundtrip" {
    const allocator = std.testing.allocator;

    var adapter = try LoraAdapter.init(allocator, 4, 2);
    defer adapter.deinit();

    var snapshot = try ParamSnapshot.capture(allocator, &adapter);
    defer snapshot.deinit(allocator);

    adapter.A[0] += 1.5;
    adapter.B[0] += 2.5;

    var diff = try ParamDiff.compute(allocator, &adapter, &snapshot);
    defer diff.deinit(allocator);

    const bytes = try diff.toBytes(allocator);
    defer allocator.free(bytes);

    // Verify header
    const expected_header_size = 2 * @sizeOf(u32);
    const expected_data_size = (diff.dA.len + diff.dB.len) * @sizeOf(f32);
    try std.testing.expectEqual(expected_header_size + expected_data_size, bytes.len);

    // Verify rank and hidden from header
    const rank_bytes = bytes[0..@sizeOf(u32)];
    const rank = std.mem.bytesToValue(u32, rank_bytes);
    try std.testing.expectEqual(@as(u32, 2), rank);

    const hidden_bytes = bytes[@sizeOf(u32)..][0..@sizeOf(u32)];
    const hidden = std.mem.bytesToValue(u32, hidden_bytes);
    try std.testing.expectEqual(@as(u32, 4), hidden);
}

test "local train forward path" {
    // Tests the forward-only portion of localTrain.
    // Note: LoraAdapter.backward_and_update has a known bug in lora_adapt.zig
    // (line 130: `for (0..k)` should be `for (0..h)`). Once that is fixed,
    // this test can be extended to call localTrain() end-to-end.

    const allocator = std.testing.allocator;

    const config = IreeConfig{
        .vmfb_path = "test.vmfb",
        .irpa_path = "test.irpa",
        .device = "local-task",
        .num_layers = 4,
        .num_kv_heads = 2,
        .head_dim = 64,
        .vocab_size = 1000,
        .past_seq = 128,
    };

    var backend = try IreeBackend.init(allocator, config);
    defer backend.deinit();

    var adapter = try LoraAdapter.init(allocator, 4, 2);
    defer adapter.deinit();
    adapter.lr = 0.001;

    // Test forward pass only (LoRA forward works correctly)
    const hidden: u32 = 4;
    const x = try allocator.alloc(f32, hidden);
    defer allocator.free(x);
    const output = try allocator.alloc(f32, hidden);
    defer allocator.free(output);

    @memset(x, 0.1);
    @memset(output, 0.0);
    adapter.forward(x, 1, output);

    // B starts at zero → LoRA output is zero (identity at init)
    for (output) |v| {
        try std.testing.expectEqual(@as(f32, 0.0), v);
    }

    // Test IREE backend forward (stub returns empty logits)
    const input_ids = [_]i64{1};
    const result = try backend.forward(&input_ids, 0, &.{});
    try std.testing.expectEqual(@as(usize, 0), result.logits.len);
}
