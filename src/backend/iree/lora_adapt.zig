// lora_adapt.zig — Zig-native LoRA online learning
//
// No PyTorch needed. Pure Zig matrix ops.
//
// LoRA: output = base_output + x @ A @ B
//   A: [hidden, rank] (down-project)
//   B: [rank, hidden] (up-project)
//   rank << hidden (e.g., rank=8, hidden=896)
//
// Online learning:
//   Forward: target model produces logits_target
//            draft model produces logits_draft
//   Loss: KL(draft || target)
//   Backward: compute dA, dB from loss gradient
//   Update: A -= lr * dA;  B -= lr * dB
//
// This enables:
//   - Draft model evolution (accept rate improves over time)
//   - Per-user personalization (LoRA adapts to user's writing style)
//   - FL local adaptation (update LoRA, upload diff)
//
// Compute cost: O(batch × seq × hidden × rank) ≈ 0.1% of full forward
//   rank=8, hidden=896: backward = 2 × (batch × seq × 896 × 8) matmuls
//   vs full forward: 24 layers × multiple (batch × seq × 896 × 896) matmuls

const std = @import("std");

pub const LoraAdapter = struct {
    allocator: std.mem.Allocator,
    rank: u32,
    hidden: u32,

    // LoRA matrices: A [hidden, rank], B [rank, hidden]
    // Stored as flat arrays in row-major order
    A: []f32,
    B: []f32,

    // Gradient accumulators
    dA: []f32,
    dB: []f32,

    // Optimizer state
    lr: f32 = 0.001,
    step_count: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, hidden: u32, rank: u32) !LoraAdapter {
        const a_size = hidden * rank;
        const b_size = rank * hidden;

        // Initialize A with small random values, B with zeros (LoRA convention)
        const A = try allocator.alloc(f32, a_size);
        const B = try allocator.alloc(f32, b_size);
        const dA = try allocator.alloc(f32, a_size);
        const dB = try allocator.alloc(f32, b_size);

        // Kaiming init for A
        var rng = std.Random.DefaultPrng.init(42);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hidden)));
        for (A) |*v| v.* = (rng.random().float(f32) - 0.5) * 2.0 * scale;
        @memset(B, 0.0); // B starts at zero → LoRA starts as identity
        @memset(dA, 0.0);
        @memset(dB, 0.0);

        return LoraAdapter{
            .allocator = allocator,
            .rank = rank,
            .hidden = hidden,
            .A = A,
            .B = B,
            .dA = dA,
            .dB = dB,
        };
    }

    /// LoRA forward: delta = x @ A @ B
    /// x: [batch_seq, hidden], output: [batch_seq, hidden]
    pub fn forward(self: *LoraAdapter, x: []const f32, batch_seq: u32, output: []f32) void {
        const h = self.hidden;
        const r = self.rank;

        // Step 1: intermediate = x @ A  → [batch_seq, rank]
        // (Allocate on stack for small rank)
        var intermediate: [256]f32 = undefined; // rank ≤ 256
        std.debug.assert(r <= 256);

        for (0..batch_seq) |b| {
            // intermediate[b] = x[b] @ A
            for (0..r) |j| {
                var sum: f32 = 0;
                for (0..h) |k| {
                    sum += x[b * h + k] * self.A[k * r + j];
                }
                intermediate[j] = sum;
            }
            // output[b] = intermediate @ B
            for (0..h) |j| {
                var sum: f32 = 0;
                for (0..r) |k| {
                    sum += intermediate[k] * self.B[k * h + j];
                }
                output[b * h + j] += sum; // ADD to base output (not replace)
            }
        }
    }

    /// Backward + SGD update from KL divergence loss.
    /// target_logits, draft_logits: [batch_seq, vocab]
    /// x: [batch_seq, hidden] (input to LoRA layer)
    ///
    /// Simplified: we compute d_output = softmax(draft) - softmax(target)
    /// then backprop through B and A.
    pub fn backward_and_update(
        self: *LoraAdapter,
        x: []const f32,
        d_output: []const f32, // [batch_seq, hidden] — gradient of loss w.r.t. LoRA output
        batch_seq: u32,
    ) void {
        const h = self.hidden;
        const r = self.rank;

        // Zero gradients
        @memset(self.dA, 0.0);
        @memset(self.dB, 0.0);

        for (0..batch_seq) |b| {
            // intermediate = x[b] @ A  (recompute, or cache from forward)
            var intermediate: [256]f32 = undefined;
            for (0..r) |j| {
                var sum: f32 = 0;
                for (0..h) |k| {
                    sum += x[b * h + k] * self.A[k * r + j];
                }
                intermediate[j] = sum;
            }

            // dB += intermediate^T @ d_output[b]
            // dB[k, j] += intermediate[k] * d_output[b, j]
            for (0..r) |k| {
                for (0..h) |j| {
                    self.dB[k * h + j] += intermediate[k] * d_output[b * h + j];
                }
            }

            // d_intermediate = d_output[b] @ B^T
            var d_inter: [256]f32 = undefined;
            for (0..r) |k| {
                var sum: f32 = 0;
                for (0..h) |j| {
                    sum += d_output[b * h + j] * self.B[k * h + j];
                }
                d_inter[k] = sum;
            }

            // dA += x[b]^T @ d_intermediate
            // dA[k, j] += x[b, k] * d_inter[j]
            for (0..h) |k| {
                for (0..r) |j| {
                    self.dA[k * r + j] += x[b * h + k] * d_inter[j];
                }
            }
        }

        // SGD update
        const inv_bs: f32 = 1.0 / @as(f32, @floatFromInt(batch_seq));
        for (self.A, self.dA) |*a, da| {
            a.* -= self.lr * da * inv_bs;
        }
        for (self.B, self.dB) |*bb, db| {
            bb.* -= self.lr * db * inv_bs;
        }

        self.step_count += 1;
    }

    /// Save LoRA weights to file (for FL upload or checkpoint)
    pub fn save(self: *LoraAdapter, path: []const u8) !void {
        const file = try std.fs.cwd().createFile(path, .{});
        defer file.close();

        // Simple format: [rank, hidden, A_data, B_data]
        const writer = file.writer();
        try writer.writeInt(u32, self.rank, .little);
        try writer.writeInt(u32, self.hidden, .little);
        try writer.writeAll(std.mem.sliceAsBytes(self.A));
        try writer.writeAll(std.mem.sliceAsBytes(self.B));
    }

    /// Load LoRA weights (from FL server or checkpoint)
    pub fn load(self: *LoraAdapter, path: []const u8) !void {
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();

        const reader = file.reader();
        const rank = try reader.readInt(u32, .little);
        const hidden = try reader.readInt(u32, .little);
        std.debug.assert(rank == self.rank and hidden == self.hidden);

        _ = try reader.readAll(std.mem.sliceAsBytes(self.A));
        _ = try reader.readAll(std.mem.sliceAsBytes(self.B));
    }

    pub fn deinit(self: *LoraAdapter) void {
        self.allocator.free(self.A);
        self.allocator.free(self.B);
        self.allocator.free(self.dA);
        self.allocator.free(self.dB);
    }
};

test "lora forward" {
    const allocator = std.testing.allocator;
    var lora = try LoraAdapter.init(allocator, 4, 2);
    defer lora.deinit();

    // x = [1, 4], output = [1, 4]
    const x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var output = [_]f32{ 0.0, 0.0, 0.0, 0.0 };

    lora.forward(&x, 1, &output);

    // Output should be non-zero (A is initialized, B is zero → output is zero initially)
    // Actually B starts at 0, so forward adds 0. After one backward step, B will be non-zero.
    for (output) |v| {
        try std.testing.expectEqual(@as(f32, 0.0), v); // B=0 → output=0
    }
}
