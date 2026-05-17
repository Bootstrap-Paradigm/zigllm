// llama_paged_backend.zig — BackendOps implementation backed by llama.cpp's
// per-sequence KV API.
//
// This file imports "c" (llama headers). It's therefore only compiled when
// the ggml backend is selected. paged_kv_adapter.zig is llama-free by design,
// so tests run without linking libllama.a.
//
// Seq-id allocation strategy
//   llama.cpp uses integer seq_ids (0..n_seq_max-1). We own a pool of seq_ids
//   and hand them out. When release() is called, we seq_rm(seq_id, -1, -1) to
//   drop its KV and return the id to the pool.
//
// Shared-prefix copy
//   `llama_kv_cache_seq_cp(ctx, src, dst, start, end)` duplicates KV bytes
//   from src to dst over [start, end). The PageTable tracks logical sharing
//   (refcounts on PageIds); llama.cpp has no page concept, so we pay O(prefix)
//   memcpy cost inside llama when cloning. This is fine as long as the prefix
//   is reused many times — the point of CascadeAttention is amortized savings
//   on recomputation, not on KV storage bytes when the backend is llama-based.
//
// Usage:
//   var state = try llama_paged_backend.init(alloc, llama_ctx, max_seq_ids);
//   const ops = state.ops();   // -> BackendOps
//   var adapter = try PagedKvAdapter.init(..., ops, ...);

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const paged_kv_adapter = @import("paged_kv_adapter.zig");

pub const State = struct {
    alloc: std.mem.Allocator,
    llama_ctx: *c.llama_context,
    max_seq_ids: i32,
    /// Free-list of seq_ids (stack).
    free_seq: []i32,
    free_top: i32,

    pub fn init(alloc: std.mem.Allocator, llama_ctx: *c.llama_context, max_seq_ids: i32) !State {
        std.debug.assert(max_seq_ids > 0);
        const free_seq = try alloc.alloc(i32, @intCast(max_seq_ids));
        errdefer alloc.free(free_seq);
        // Push in reverse so id 0 pops first.
        for (free_seq, 0..) |*s, i| s.* = max_seq_ids - 1 - @as(i32, @intCast(i));
        return .{
            .alloc = alloc,
            .llama_ctx = llama_ctx,
            .max_seq_ids = max_seq_ids,
            .free_seq = free_seq,
            .free_top = max_seq_ids - 1,
        };
    }

    pub fn deinit(self: *State) void {
        self.alloc.free(self.free_seq);
    }

    pub fn ops(self: *State) paged_kv_adapter.BackendOps {
        return .{
            .ctx = self,
            .reserveSeq = reserveSeq,
            .releaseSeq = releaseSeq,
            .copySeqRange = copySeqRange,
        };
    }
};

fn reserveSeq(ctx: *anyopaque) paged_kv_adapter.AdapterError!i32 {
    const self: *State = @alignCast(@ptrCast(ctx));
    if (self.free_top < 0) return error.NoFreeSeqId;
    const id = self.free_seq[@intCast(self.free_top)];
    self.free_top -= 1;
    return id;
}

fn releaseSeq(ctx: *anyopaque, seq_id: i32) void {
    const self: *State = @alignCast(@ptrCast(ctx));
    // Drop llama's KV bytes for this seq.
    // llama.cpp (current API): llama_memory_seq_rm(mem, seq_id, p0, p1)
    // with p0=-1, p1=-1 removes all positions. Returns bool success.
    const mem = c.llama_get_memory(self.llama_ctx);
    _ = c.llama_memory_seq_rm(mem, seq_id, -1, -1);
    // Return seq_id to free list.
    if (self.free_top + 1 < self.max_seq_ids) {
        self.free_top += 1;
        self.free_seq[@intCast(self.free_top)] = seq_id;
    }
}

fn copySeqRange(ctx: *anyopaque, src_seq: i32, dst_seq: i32, start: i32, end: i32) void {
    const self: *State = @alignCast(@ptrCast(ctx));
    // llama_memory_seq_cp(mem, src, dst, p0, p1): copy KV positions [p0,p1)
    // from src to dst. No-op if src has nothing in that range.
    const mem = c.llama_get_memory(self.llama_ctx);
    c.llama_memory_seq_cp(mem, src_seq, dst_seq, start, end);
}
