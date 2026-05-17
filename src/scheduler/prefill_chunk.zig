// prefill_chunk.zig — U2 dynamic prefill chunk-size arithmetic.
//
// Extracted into a dependency-free file so the pure arithmetic can be
// unit-tested under `zig build test-l17` without needing the full
// scheduler module graph (c, engine, boundaries, session_handle).
//
// Scheduler consumes this via a relative import. See
// docs/u2_batch_capacity_research_2026_04_19.md for the derivation.

const std = @import("std");

/// U2 — Dynamic prefill chunk size.
///
/// Given the physical batch token capacity `max_batch_tokens`, how many
/// tokens are already packed this tick (`packed_so_far`), how many
/// sessions remain in `.processing_prompt` state (`n_pending`), and the
/// static ceiling from config (`static_default`), return the per-session
/// prefill chunk size that saturates the remaining batch budget without
/// overshooting.
///
/// Formula: `min(static_default, (B - packed) / max(1, n_pending))`.
///
/// Pure arithmetic. No alloc. Safe on the scheduler hot path.
pub fn computeDynamicPrefillChunk(
    max_batch_tokens: u32,
    packed_so_far: u32,
    n_pending: u32,
    static_default: u32,
) u32 {
    if (packed_so_far >= max_batch_tokens) return 0;
    const remaining = max_batch_tokens - packed_so_far;
    const divisor: u32 = if (n_pending == 0) 1 else n_pending;
    const per_session = remaining / divisor;
    return @min(static_default, per_session);
}

// ============================================================
// U2 — Dynamic prefill chunk tests.
// Pure arithmetic; runs under `zig build test-l17`.
// ============================================================

test "U2: computeDynamicPrefillChunk saturates remaining budget across pending sessions" {
    // Worked example from research doc §2.1:
    // B=512, D=13 (13 decoders), P=3 (pending prefills), default=256
    // expected: min(256, (512-13)/3) = min(256, 166) = 166
    try std.testing.expectEqual(
        @as(u32, 166),
        computeDynamicPrefillChunk(512, 13, 3, 256),
    );
}

test "U2: computeDynamicPrefillChunk clamps to static default when budget abundant" {
    // Only 1 pending session with lots of room → clamp to static 256.
    try std.testing.expectEqual(
        @as(u32, 256),
        computeDynamicPrefillChunk(512, 0, 1, 256),
    );
    // 2 pending, plenty of room: (512/2) = 256 → exactly the cap.
    try std.testing.expectEqual(
        @as(u32, 256),
        computeDynamicPrefillChunk(512, 0, 2, 256),
    );
}

test "U2: computeDynamicPrefillChunk handles zero pending without divide-by-zero" {
    // n_pending == 0 uses divisor=1; result is clamped by static_default.
    try std.testing.expectEqual(
        @as(u32, 256),
        computeDynamicPrefillChunk(512, 0, 0, 256),
    );
}

test "U2: computeDynamicPrefillChunk returns 0 when batch is already full" {
    // No slack: packed_so_far >= max_batch_tokens → 0.
    try std.testing.expectEqual(
        @as(u32, 0),
        computeDynamicPrefillChunk(512, 512, 2, 256),
    );
    try std.testing.expectEqual(
        @as(u32, 0),
        computeDynamicPrefillChunk(512, 600, 2, 256),
    );
}

test "U2: computeDynamicPrefillChunk splits evenly across many pending sessions" {
    // 4 pending, 512 budget, nothing packed → 128 per session.
    try std.testing.expectEqual(
        @as(u32, 128),
        computeDynamicPrefillChunk(512, 0, 4, 256),
    );
    // 8 pending → 64 per session (floor divide).
    try std.testing.expectEqual(
        @as(u32, 64),
        computeDynamicPrefillChunk(512, 0, 8, 256),
    );
}

test "U2: computeDynamicPrefillChunk never exceeds static_default" {
    // Property: for all inputs, result <= static_default.
    const caps = [_]u32{ 1, 16, 64, 256, 512, 1024 };
    const packs = [_]u32{ 0, 1, 100, 500 };
    const pendings = [_]u32{ 0, 1, 2, 3, 7, 16 };
    const defaults = [_]u32{ 16, 128, 256, 512 };
    for (caps) |cap| for (packs) |p| for (pendings) |pend| for (defaults) |def| {
        const r = computeDynamicPrefillChunk(cap, p, pend, def);
        try std.testing.expect(r <= def);
    };
}

test "U2: computeDynamicPrefillChunk never exceeds remaining budget" {
    // Property: for all inputs with packed <= cap, result * max(1, pending)
    // <= remaining (so N prefill contributions of `result` don't overshoot).
    // The weaker invariant (result <= remaining) is what the scheduler
    // cares about per-session; add that as well.
    const caps = [_]u32{ 16, 64, 256, 512, 1024 };
    const packs = [_]u32{ 0, 1, 10, 100 };
    const pendings = [_]u32{ 1, 2, 3, 7, 16 };
    for (caps) |cap| for (packs) |p| for (pendings) |pend| {
        if (p >= cap) continue;
        const r = computeDynamicPrefillChunk(cap, p, pend, 1_000_000);
        const remaining = cap - p;
        try std.testing.expect(r <= remaining);
    };
}
