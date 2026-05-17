// collective.zig — Communication primitives for distributed inference
//
// Wraps NCCL/gloo C API for AllReduce, P2P, AllGather, etc.
// Used by TP (AllReduce after row-parallel) and PP (P2P between stages).
//
// Design:
//   Approach A (current): host calls collective between vmfb invocations
//   Approach B (future): collective baked into vmfb via flow.collective
//
// For Approach A, this module provides the Zig-side collective calls.
// For Approach B, this module is unused (IREE handles it internally).

const std = @import("std");

pub const CommBackend = enum {
    none,  // Single device, no communication
    gloo,  // CPU (Mac, Linux)
    nccl,  // NVIDIA GPU
};

pub const Collective = struct {
    backend: CommBackend,
    rank: u32,
    world_size: u32,

    // When linked to NCCL/gloo:
    // comm: *nccl_comm_t or *gloo_context_t

    pub fn init(backend: CommBackend, rank: u32, world_size: u32) Collective {
        std.debug.print("[comm] Init: backend={s}, rank={d}/{d}\n", .{
            @tagName(backend), rank, world_size,
        });
        return Collective{ .backend = backend, .rank = rank, .world_size = world_size };
    }

    /// AllReduce SUM: every rank gets the sum of all ranks' data.
    /// Used after row-parallel linear (o_proj, down_proj).
    pub fn allReduce(self: *Collective, data: []f32) void {
        if (self.backend == .none or self.world_size <= 1) return;
        _ = data;
        // TODO: @cImport("nccl.h") → ncclAllReduce(data, data, n, ncclFloat, ncclSum, comm, stream)
        // TODO: @cImport("gloo/allreduce.h") → gloo::allreduce(ctx, data, n)
        std.debug.print("[comm] AllReduce: {d} floats\n", .{data.len});
    }

    /// P2P Send: send data to another rank.
    /// Used for PP activation transfer.
    pub fn send(self: *Collective, data: []const f32, dst_rank: u32) void {
        if (self.backend == .none) return;
        _ = data; _ = dst_rank;
        std.debug.print("[comm] Send: {d} floats → rank {d}\n", .{ data.len, dst_rank });
    }

    /// P2P Recv: receive data from another rank.
    pub fn recv(self: *Collective, data: []f32, src_rank: u32) void {
        if (self.backend == .none) return;
        _ = data; _ = src_rank;
        std.debug.print("[comm] Recv: {d} floats ← rank {d}\n", .{ data.len, src_rank });
    }

    /// AllGather: every rank gets full data from all ranks.
    /// Used for Whisper conv1d column-parallel + AllGather.
    pub fn allGather(self: *Collective, local: []const f32, gathered: []f32) void {
        if (self.backend == .none) {
            @memcpy(gathered[0..local.len], local);
            return;
        }
        _ = gathered;
        std.debug.print("[comm] AllGather: {d} local → {d} gathered\n", .{
            local.len, local.len * self.world_size,
        });
    }

    /// Broadcast: rank src sends data to all other ranks.
    /// Used for draft token broadcast in spec decode.
    pub fn broadcast(self: *Collective, data: []f32, src_rank: u32) void {
        if (self.backend == .none) return;
        _ = data; _ = src_rank;
        std.debug.print("[comm] Broadcast: {d} floats from rank {d}\n", .{ data.len, src_rank });
    }

    pub fn deinit(self: *Collective) void {
        _ = self;
    }
};

test "collective none backend" {
    var comm = Collective.init(.none, 0, 1);
    defer comm.deinit();
    var data = [_]f32{ 1.0, 2.0, 3.0 };
    comm.allReduce(&data); // Should be no-op
}
