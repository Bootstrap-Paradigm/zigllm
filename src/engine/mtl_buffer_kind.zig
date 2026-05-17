// mtl_buffer_kind.zig — Typed union distinguishing MFA's shared scratch
// buffer from per-call MTLBuffers and externally-owned pool views.
//
// BACKGROUND (2026-04-18 trace):
//   `ccv_nnc_mfa_request_scratch(ctx, size)` returns the SAME `MTLBuffer*`
//   every call — it's the context's single resizable scratch. Treating it
//   like an allocator caused aliasing + corruption (two tensors silently
//   sharing bytes because both call sites called request_scratch and kept
//   the handle across an encode boundary).
//
//   See:
//   ~/.claude/projects/-Users-wangtz-projects-claude-research-iree/memory/reference_mfa_scratch_vs_buffer.md
//
// PURPOSE:
//   Make the aliasing hazard statically visible in the type system.
//   Callers that need a "per-tensor" MTLBuffer must construct a `.fresh` or
//   `.borrowed_pool` variant, never `.singleton`. The compiler and code
//   review can now tell the three cases apart at a glance.
//
// SCOPE:
//   Pure Zig data type + three constructors + safe release(). No C calls at
//   construction time — we only invoke `metal_release` inside `release()`
//   for `.fresh`, which is the only variant that owns its buffer.

const std = @import("std");
const builtin = @import("builtin");

// Only variant that owns: `.fresh`. Release routes to the Objective-C
// shim used by engine/mfa_helpers.zig. Declared locally to avoid pulling
// in mfa_helpers' full dependency graph.
//
// Under `zig test` we are not linked against the Metal shim, so the
// extern would be unresolved. We provide a test-only stub that counts
// invocations; release() for `.fresh` routes through `releaseMtlBuffer`,
// which dispatches to the real symbol in non-test builds.
extern "c" fn metal_release(o: *anyopaque) void;

/// Test-only counter so an integration test can assert that `metal_release`
/// would have been called without actually linking Metal. Unused outside
/// tests.
pub var test_release_count: if (builtin.is_test) usize else void =
    if (builtin.is_test) 0 else {};

inline fn releaseMtlBuffer(p: *anyopaque) void {
    if (builtin.is_test) {
        // Avoid referencing the unresolved extern under `zig test`.
        test_release_count += 1;
        std.mem.doNotOptimizeAway(p);
    } else {
        metal_release(p);
    }
}

/// Three-way classification of an `MTLBuffer*` handle in the zigllm engine.
///
/// The discriminant encodes *ownership and aliasing semantics* — not the
/// Metal-level buffer type. Every MFA/Metal call site should express which
/// of the three roles its handle plays.
pub const MtlBufferKind = union(enum) {
    /// Shared singleton — the pointer returned by
    /// `ccv_nnc_mfa_request_scratch(ctx, size)`.
    ///
    /// INVARIANT: The same `ctx` returns the SAME `MTLBuffer*` across calls
    /// (resizing in place when `size` grows). The handle aliases every
    /// other `.singleton` view derived from the same `ctx`.
    ///
    /// USE ONLY WHEN:
    ///   1. Your function is the sole caller between two `request_scratch`
    ///      calls on this `ctx`, AND
    ///   2. You never hold the returned handle past a single encode+commit
    ///      boundary (no stashing into long-lived structs).
    ///
    /// DO NOT use as a per-tensor allocator. Two concurrent tensors claiming
    /// a `.singleton` each will silently alias — this is the exact bug class
    /// this union exists to prevent.
    ///
    /// `size_hint` records the caller's requested byte count — documentation
    /// only; the actual underlying MTLBuffer length may be larger due to
    /// the context's high-water-mark resize policy.
    singleton: struct { ctx: *anyopaque, size_hint: u64 },

    /// Fresh per-call MTLBuffer from `metal_new_buffer_shared` (or an
    /// equivalent one-shot allocator).
    ///
    /// INVARIANT: Exclusively owned by this variant. The pointer does NOT
    /// alias any other live `MtlBufferKind`. Caller is responsible for
    /// releasing via `release()`, which routes to `metal_release`.
    ///
    /// USE WHEN you need a buffer whose lifetime is decoupled from the MFA
    /// context — e.g. an input tensor that outlives a single encode.
    fresh: *anyopaque,

    /// Borrowed view into an externally-owned pool — e.g. a slice of
    /// `ggml_backend_buffer_get_base` or an IREE HAL allocator block.
    ///
    /// INVARIANT: Non-owning. The backing pool outlives the borrow by
    /// contract (caller must prove this; typically via a scope-bounded
    /// handle from the pool's API).
    ///
    /// `release()` is a no-op; releasing the pool is the pool's concern.
    ///
    /// USE WHEN integrating with an external runtime (ggml, IREE, MPS) that
    /// manages its own MTLBuffer lifetime.
    borrowed_pool: struct {
        mtl_buffer: *anyopaque,
        offset: usize,
        size: usize,
    },

    /// Return the underlying `MTLBuffer*` pointer, regardless of variant.
    ///
    /// Note: for `.borrowed_pool` this is the base MTLBuffer; use `offset()`
    /// for the byte offset into it. Treating `ptr()` alone as the tensor's
    /// address for that variant is a bug.
    pub fn ptr(self: MtlBufferKind) *anyopaque {
        return switch (self) {
            .singleton => |s| s.ctx, // see note below; ctx is a stand-in
            // NOTE: For `.singleton` we return `ctx` rather than the
            // underlying MTLBuffer* because the caller never receives the
            // MTLBuffer directly from this union — they must call
            // `ccv_nnc_mfa_request_scratch(ctx, size)` themselves at the
            // exact encode moment, to get an up-to-date (possibly resized)
            // handle. Returning a stale MTLBuffer* from here would defeat
            // the safety goal.
            .fresh => |p| p,
            .borrowed_pool => |b| b.mtl_buffer,
        };
    }

    /// Byte offset into the underlying MTLBuffer. Non-zero only for
    /// `.borrowed_pool` sub-allocations.
    pub fn offset(self: MtlBufferKind) usize {
        return switch (self) {
            .singleton => 0,
            .fresh => 0,
            .borrowed_pool => |b| b.offset,
        };
    }

    /// Release owned resources. No-op for `.singleton` (context owns it)
    /// and `.borrowed_pool` (external pool owns it). Only `.fresh` calls
    /// `metal_release`.
    ///
    /// Idempotency: not guaranteed. Call exactly once per `.fresh` value.
    pub fn release(self: MtlBufferKind) void {
        switch (self) {
            .singleton => {}, // context-owned
            .fresh => |p| releaseMtlBuffer(p),
            .borrowed_pool => {}, // pool-owned
        }
    }
};

/// Construct a `.singleton` variant. `ctx` is the MFA context pointer
/// (`ccv_nnc_mfa_context_t *`); `size_hint` is the byte count the caller
/// intends to request from `ccv_nnc_mfa_request_scratch`. See variant
/// docs for the aliasing hazard this constructor preserves.
pub fn fromRequestScratch(ctx: *anyopaque, size_hint: u64) MtlBufferKind {
    return .{ .singleton = .{ .ctx = ctx, .size_hint = size_hint } };
}

/// Construct a `.fresh` variant from a `metal_new_buffer_shared` result.
/// The returned value OWNS `buf`; call `release()` exactly once.
pub fn fromFresh(buf: *anyopaque) MtlBufferKind {
    return .{ .fresh = buf };
}

/// Construct a `.borrowed_pool` variant. Non-owning; the backing MTLBuffer
/// must outlive every use of the returned value.
pub fn fromBorrowedPool(buf: *anyopaque, off: usize, size: usize) MtlBufferKind {
    return .{ .borrowed_pool = .{ .mtl_buffer = buf, .offset = off, .size = size } };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "singleton variant: ptr returns ctx, offset = 0, release is no-op" {
    // Use fake non-null pointers. release() must not touch them for
    // .singleton, so this is safe without a real Metal device.
    var fake_ctx_storage: u64 = 0xDEADBEEF;
    const fake_ctx: *anyopaque = @ptrCast(&fake_ctx_storage);

    const kind = fromRequestScratch(fake_ctx, 4096);
    try std.testing.expectEqual(fake_ctx, kind.ptr());
    try std.testing.expectEqual(@as(usize, 0), kind.offset());

    // size_hint reflects caller intent (documentation-only)
    switch (kind) {
        .singleton => |s| {
            try std.testing.expectEqual(@as(u64, 4096), s.size_hint);
            try std.testing.expectEqual(fake_ctx, s.ctx);
        },
        else => try std.testing.expect(false),
    }

    // Must not crash and must not call metal_release.
    kind.release();
}

test "borrowed_pool variant: ptr returns base buffer, offset preserved, release no-op" {
    var fake_buf_storage: u64 = 0xCAFEBABE;
    const fake_buf: *anyopaque = @ptrCast(&fake_buf_storage);

    const kind = fromBorrowedPool(fake_buf, 2048, 1024);
    try std.testing.expectEqual(fake_buf, kind.ptr());
    try std.testing.expectEqual(@as(usize, 2048), kind.offset());

    switch (kind) {
        .borrowed_pool => |b| {
            try std.testing.expectEqual(@as(usize, 1024), b.size);
            try std.testing.expectEqual(@as(usize, 2048), b.offset);
            try std.testing.expectEqual(fake_buf, b.mtl_buffer);
        },
        else => try std.testing.expect(false),
    }

    // Must not invoke metal_release on pool-owned buffer.
    kind.release();
}

test "fresh variant: constructor, accessors, release increments counter" {
    // Under `zig test`, releaseMtlBuffer() routes to a counter stub
    // instead of the real `metal_release` C symbol. This lets us verify
    // that release() actually reaches the owned-buffer path for .fresh
    // (and NOT for .singleton or .borrowed_pool) without linking Metal.
    var fake_buf_storage: u64 = 0xFEEDFACE;
    const fake_buf: *anyopaque = @ptrCast(&fake_buf_storage);

    const before = test_release_count;

    const kind = fromFresh(fake_buf);
    try std.testing.expectEqual(fake_buf, kind.ptr());
    try std.testing.expectEqual(@as(usize, 0), kind.offset());

    switch (kind) {
        .fresh => |p| try std.testing.expectEqual(fake_buf, p),
        else => try std.testing.expect(false),
    }

    // .singleton and .borrowed_pool must NOT touch the counter.
    const ctx_kind = fromRequestScratch(fake_buf, 64);
    ctx_kind.release();
    const pool_kind = fromBorrowedPool(fake_buf, 0, 64);
    pool_kind.release();
    try std.testing.expectEqual(before, test_release_count);

    // .fresh MUST touch the counter exactly once.
    kind.release();
    try std.testing.expectEqual(before + 1, test_release_count);
}

test "tagged union size is a sensible bound" {
    // Rationale: the largest variant is `.borrowed_pool` = *anyopaque +
    // usize + usize = 3 pointers on 64-bit. Plus a discriminant and some
    // alignment padding. 64 bytes is a comfortable upper bound that still
    // catches accidental bloat (e.g. someone embedding a large struct).
    const size = @sizeOf(MtlBufferKind);
    try std.testing.expect(size > 0);
    try std.testing.expect(size <= 64);
}
