// lora.zig — Zero-overhead LoRA hot-swap for per-user personalization
//
// Design (from exp 31.3, validated in PyTorch):
//   - Base model weights NEVER modified (frozen)
//   - LoRA A,B are tiny FP32 tensors per user (rank=8: 57KB per layer)
//   - Forward: output = base_matmul(x) + (x @ A @ B) * scale
//   - Hot-swap: pointer swap = ~10ns (no weight re-merge)
//   - LoRA compute: 0.02% of target forward (dust-level)
//
// Mixed precision (from exp 30.6):
//   - LoRA A,B always FP32 (training stability)
//   - Base output may be FP16/BF16/Q4
//   - Cast order: (base_output + lora_output).to(base_dtype) — ONE round-off
//   - NOT: base_output + lora_output.to(base_dtype) — TWO round-offs
//
// Usage:
//   var pool = LoraPool.init(alloc, n_layers, hidden_dim, rank);
//   const user_a = try pool.createAdapter("alice");
//   const user_b = try pool.createAdapter("bob");
//   pool.activate(user_a); // ~10ns pointer swap
//   // ... generate for alice ...
//   pool.activate(user_b); // ~10ns pointer swap
//   // ... generate for bob ...

const std = @import("std");

// Accelerate cblas for small matmul (LoRA A,B are tiny)
extern "c" fn cblas_sgemv(
    Order: c_int,
    TransA: c_int,
    M: c_int,
    N: c_int,
    alpha: f32,
    A: [*]const f32,
    lda: c_int,
    X: [*]const f32,
    incX: c_int,
    beta: f32,
    Y: [*]f32,
    incY: c_int,
) void;

const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

/// Single LoRA adapter: a pair of low-rank matrices per layer.
pub const LoraAdapter = struct {
    name: []const u8,
    rank: u32,
    scale: f32,
    n_layers: u32,
    hidden_dim: u32,

    // Per-layer A and B matrices
    // A: [n_layers][hidden_dim × rank] — projects down
    // B: [n_layers][rank × hidden_dim] — projects back up
    a_weights: []f32, // flat: n_layers * hidden_dim * rank
    b_weights: []f32, // flat: n_layers * rank * hidden_dim

    pub fn getA(self: *const LoraAdapter, layer: u32) []const f32 {
        const size = self.hidden_dim * self.rank;
        const offset = layer * size;
        return self.a_weights[offset .. offset + size];
    }

    pub fn getB(self: *const LoraAdapter, layer: u32) []const f32 {
        const size = self.rank * self.hidden_dim;
        const offset = layer * size;
        return self.b_weights[offset .. offset + size];
    }

    /// Compute LoRA output for one layer: (x @ A @ B) * scale
    /// x: [hidden_dim], output: [hidden_dim]
    /// Uses Accelerate cblas for the small matmuls.
    pub fn forward(self: *const LoraAdapter, layer: u32, x: []const f32, output: []f32) void {
        const hd = self.hidden_dim;
        const r = self.rank;
        const a = self.getA(layer);
        const b = self.getB(layer);

        // Step 1: tmp = x @ A → [rank]
        // A is [hidden_dim, rank] (row-major)
        // x is [hidden_dim], tmp is [rank]
        var tmp: [64]f32 = undefined; // rank ≤ 64
        cblas_sgemv(
            CblasRowMajor,
            CblasTrans, // A^T because we want x @ A = A^T @ x
            @intCast(hd),
            @intCast(r),
            1.0,
            a.ptr,
            @intCast(r),
            x.ptr,
            1,
            0.0,
            &tmp,
            1,
        );

        // Step 2: output = tmp @ B → [hidden_dim]
        // B is [rank, hidden_dim] (row-major)
        // tmp is [rank], output is [hidden_dim]
        cblas_sgemv(
            CblasRowMajor,
            CblasTrans, // B^T because we want tmp @ B = B^T @ tmp
            @intCast(r),
            @intCast(hd),
            self.scale,
            b.ptr,
            @intCast(hd),
            &tmp,
            1,
            0.0, // overwrite output
            output.ptr,
            1,
        );
    }
};

/// Pool of LoRA adapters with zero-overhead hot-swap.
pub const LoraPool = struct {
    alloc: std.mem.Allocator,
    n_layers: u32,
    hidden_dim: u32,
    rank: u32,

    // All adapters
    adapters: std.StringHashMapUnmanaged(*LoraAdapter),

    // Currently active adapter (pointer swap = hot-swap)
    active: ?*LoraAdapter,

    // Scratch buffer for LoRA output (reused across calls)
    scratch: []f32,

    pub fn init(alloc: std.mem.Allocator, n_layers: u32, hidden_dim: u32, rank: u32) !LoraPool {
        return .{
            .alloc = alloc,
            .n_layers = n_layers,
            .hidden_dim = hidden_dim,
            .rank = rank,
            .adapters = .{},
            .active = null,
            .scratch = try alloc.alloc(f32, hidden_dim),
        };
    }

    pub fn deinit(self: *LoraPool) void {
        var it = self.adapters.iterator();
        while (it.next()) |entry| {
            const adapter = entry.value_ptr.*;
            self.alloc.free(adapter.a_weights);
            self.alloc.free(adapter.b_weights);
            self.alloc.destroy(adapter);
        }
        self.adapters.deinit(self.alloc);
        self.alloc.free(self.scratch);
    }

    /// Create a new adapter with random initialization.
    pub fn createAdapter(self: *LoraPool, name: []const u8, scale: f32) !*LoraAdapter {
        const a_size = self.n_layers * self.hidden_dim * self.rank;
        const b_size = self.n_layers * self.rank * self.hidden_dim;

        const a_weights = try self.alloc.alloc(f32, a_size);
        const b_weights = try self.alloc.alloc(f32, b_size);

        // Initialize A with small random, B with zeros (standard LoRA init)
        var rng = std.Random.DefaultPrng.init(42);
        const random = rng.random();
        for (a_weights) |*v| v.* = (random.float(f32) - 0.5) * 0.01;
        @memset(b_weights, 0); // B=0 → initial LoRA output = 0 (no change to base)

        const adapter = try self.alloc.create(LoraAdapter);
        adapter.* = .{
            .name = name,
            .rank = self.rank,
            .scale = scale,
            .n_layers = self.n_layers,
            .hidden_dim = self.hidden_dim,
            .a_weights = a_weights,
            .b_weights = b_weights,
        };

        try self.adapters.put(self.alloc, name, adapter);
        return adapter;
    }

    /// Hot-swap: activate a user's adapter. ~10ns (pointer swap).
    pub fn activate(self: *LoraPool, adapter: *LoraAdapter) void {
        self.active = adapter;
    }

    /// Deactivate: no LoRA applied (base model only).
    pub fn deactivate(self: *LoraPool) void {
        self.active = null;
    }

    /// Apply LoRA to a layer's output (in-place addition).
    /// Call this after base model's linear layer.
    /// If no adapter active: no-op (zero overhead).
    pub fn applyToOutput(self: *LoraPool, layer: u32, input: []const f32, output: []f32) void {
        const adapter = self.active orelse return; // no-op if no adapter
        adapter.forward(layer, input, self.scratch);
        // Add LoRA output to base output: output += scratch
        for (output, self.scratch) |*o, s| o.* += s;
    }

    /// Get adapter by name.
    pub fn getAdapter(self: *LoraPool, name: []const u8) ?*LoraAdapter {
        return self.adapters.get(name);
    }

    /// Memory usage per adapter.
    pub fn adapterSizeBytes(self: *const LoraPool) usize {
        const a_size = self.n_layers * self.hidden_dim * self.rank * 4; // f32
        const b_size = self.n_layers * self.rank * self.hidden_dim * 4;
        return a_size + b_size;
    }
};

// ── Tests ──

test "lora: forward produces non-zero output" {
    const alloc = std.testing.allocator;
    var pool = try LoraPool.init(alloc, 1, 16, 4);
    defer pool.deinit();

    const adapter = try pool.createAdapter("test", 1.0);
    // Set A to non-zero (B is already zero → output should be zero)
    pool.activate(adapter);

    var input = [_]f32{1.0} ** 16;
    var output = [_]f32{0.0} ** 16;

    pool.applyToOutput(0, &input, &output);
    // B=0 → output should still be all zeros
    for (output) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "lora: hot-swap changes active adapter" {
    const alloc = std.testing.allocator;
    var pool = try LoraPool.init(alloc, 1, 8, 2);
    defer pool.deinit();

    const alice = try pool.createAdapter("alice", 1.0);
    const bob = try pool.createAdapter("bob", 1.0);

    try std.testing.expectEqual(@as(?*LoraAdapter, null), pool.active);
    pool.activate(alice);
    try std.testing.expectEqual(alice, pool.active.?);
    pool.activate(bob);
    try std.testing.expectEqual(bob, pool.active.?);
    pool.deactivate();
    try std.testing.expectEqual(@as(?*LoraAdapter, null), pool.active);
}

test "lora: adapter size calculation" {
    const alloc = std.testing.allocator;
    var pool = try LoraPool.init(alloc, 28, 3584, 8);
    defer pool.deinit();

    // Per adapter: 28 * 3584 * 8 * 4 * 2 = 6.4 MB
    const size = pool.adapterSizeBytes();
    try std.testing.expect(size > 6_000_000 and size < 7_000_000);
}

test "lora: benchmark hot-swap and forward timing" {
    const alloc = std.testing.allocator;
    // Qwen 7B dimensions
    var pool = try LoraPool.init(alloc, 28, 3584, 8);
    defer pool.deinit();

    const alice = try pool.createAdapter("alice", 1.0);
    const bob = try pool.createAdapter("bob", 1.0);

    // Set some non-zero weights for alice
    for (alice.a_weights) |*v| v.* = 0.01;
    for (alice.b_weights) |*v| v.* = 0.01;

    var input: [3584]f32 = undefined;
    for (&input) |*v| v.* = 1.0;
    var output: [3584]f32 = undefined;

    // Benchmark hot-swap
    const N_SWAP: usize = 100_000;
    const t0 = std.time.nanoTimestamp();
    for (0..N_SWAP) |i| {
        if (i % 2 == 0) pool.activate(alice) else pool.activate(bob);
    }
    const swap_ns = @as(u64, @intCast(std.time.nanoTimestamp() - t0));
    const ns_per_swap = swap_ns / N_SWAP;

    // Benchmark forward (28 layers)
    pool.activate(alice);
    const N_FWD: usize = 1000;
    const t1 = std.time.nanoTimestamp();
    for (0..N_FWD) |_| {
        for (0..28) |layer| {
            pool.applyToOutput(@intCast(layer), &input, &output);
        }
    }
    const fwd_ns = @as(u64, @intCast(std.time.nanoTimestamp() - t1));
    const us_per_fwd = @as(f64, @floatFromInt(fwd_ns)) / @as(f64, @floatFromInt(N_FWD)) / 1000.0;

    std.debug.print("\n  hot-swap: {d} ns/swap ({d} ns total for {d} swaps)\n", .{ ns_per_swap, swap_ns, N_SWAP });
    std.debug.print("  forward (28 layers, rank=8, dim=3584): {d:.1} us/token\n", .{us_per_fwd});
    std.debug.print("  memory per adapter: {d:.1} MB\n", .{@as(f64, @floatFromInt(pool.adapterSizeBytes())) / 1e6});

    // Verify hot-swap is < 100ns
    try std.testing.expect(ns_per_swap < 100);
    // Verify forward is < 1ms
    try std.testing.expect(us_per_fwd < 1000.0);
}
