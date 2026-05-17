// selector.zig — Phase 2c: Adaptive speculative strategy selector
//
// Automatically picks the best strategy per-token based on recent performance.
// No user intervention needed — the system learns which strategy works
// for the current generation context.
//
// Strategies:
//   .plain   — no speculation, just decode
//   .pld     — prompt lookup (n-gram), best for repetitive code/JSON
//   .draft   — external draft model, best for high-agreement code
//
// Selection logic:
//   1. Always try PLD first (zero cost if no match)
//   2. If PLD hit rate > threshold in recent window → keep using PLD
//   3. If PLD miss → fall back to draft model (if available) or plain
//   4. Track per-strategy throughput in sliding window → pick best

const std = @import("std");

pub const Strategy = enum {
    /// Tier 0: Grammar jump-forward — 0ms, 100% accept (52-59% of JSON tokens!)
    grammar_jump,
    /// Tier 1: PLD n-gram — 0ms draft cost, 43% match on structured content
    pld,
    /// Tier 2: EAGLE GPU — ~5ms draft cost, uses target hidden states
    eagle,
    /// Tier 3: Draft model — ~6ms cost, 85% match (zigllm: 1.39x on 7B)
    draft,
    /// Tier 4: Plain decode — baseline, 1 token per step
    plain,
};

pub const StepStats = struct {
    strategy: Strategy,
    n_tokens: u32, // tokens generated this step
    elapsed_ms: f64, // wall time this step
    n_drafted: u32, // tokens proposed (0 for plain)
    n_matched: u32, // tokens accepted
};

const WINDOW: usize = 32; // sliding window of recent steps

pub const Selector = struct {
    // Per-strategy sliding windows (5 strategies: grammar_jump, pld, eagle, draft, plain)
    tps_history: [5][WINDOW]f64, // [strategy][step] = tokens/sec
    hit_history: [5][WINDOW]f64, // [strategy][step] = match rate (0-1)
    counts: [5]usize, // total steps per strategy
    idx: [5]usize, // circular buffer index

    // Thresholds
    pld_min_hit_rate: f64, // below this → PLD not worth it
    draft_min_speedup: f64, // below this → draft not worth it vs plain
    eagle_min_accept: f64, // below this → EAGLE not worth it

    pub fn init() Selector {
        return .{
            .tps_history = [_][WINDOW]f64{[_]f64{0} ** WINDOW} ** 5,
            .hit_history = [_][WINDOW]f64{[_]f64{0} ** WINDOW} ** 5,
            .counts = [_]usize{0} ** 5,
            .idx = [_]usize{0} ** 5,
            .pld_min_hit_rate = 0.20, // PLD needs ≥20% of cycles to find n-gram
            .draft_min_speedup = 1.05, // draft needs ≥5% speedup over plain
            .eagle_min_accept = 0.40, // EAGLE needs ≥40% accept rate
        };
    }

    /// Record a step's result.
    pub fn record(self: *Selector, stats: StepStats) void {
        const si = @intFromEnum(stats.strategy);
        const tps = if (stats.elapsed_ms > 0)
            @as(f64, @floatFromInt(stats.n_tokens)) / stats.elapsed_ms * 1000.0
        else
            0;
        const hit = if (stats.n_drafted > 0)
            @as(f64, @floatFromInt(stats.n_matched)) / @as(f64, @floatFromInt(stats.n_drafted))
        else
            0;

        self.tps_history[si][self.idx[si]] = tps;
        self.hit_history[si][self.idx[si]] = hit;
        self.idx[si] = (self.idx[si] + 1) % WINDOW;
        self.counts[si] += 1;
    }

    /// Pick the best strategy for the next step.
    /// Priority: grammar_jump > pld > eagle > draft > plain
    pub fn pick(self: *const Selector, grammar_available: bool, pld_available: bool, draft_available: bool) Strategy {
        return self.pickFull(grammar_available, pld_available, false, draft_available);
    }

    /// Full pick with EAGLE tier included.
    /// Priority: grammar_jump > pld > eagle > draft > plain
    pub fn pickFull(self: *const Selector, grammar_available: bool, pld_available: bool, eagle_available: bool, draft_available: bool) Strategy {
        // Tier 0: Grammar jump-forward — always try first if available (zero cost)
        if (grammar_available) {
            if (self.counts[@intFromEnum(Strategy.grammar_jump)] >= 4) {
                const gj_hit = self.avgHit(.grammar_jump);
                if (gj_hit >= 0.10) return .grammar_jump; // even 10% hit rate is worth it (free tokens)
            } else {
                return .grammar_jump; // exploration
            }
        }

        // Tier 1: PLD — try if available, hit rate decent, AND accept rate > 20%
        // Key insight: PLD hit (found n-gram) is not enough. If accept rate is low
        // (e.g., 6% in api_server), the batch prefill verification WASTES time.
        // Only use PLD when it actually produces accepted tokens.
        if (pld_available and self.counts[@intFromEnum(Strategy.pld)] >= 4) {
            const pld_hit = self.avgHit(.pld);
            const pld_tps = self.avgTps(.pld);
            const plain_tps = self.avgTps(.plain);
            // PLD must beat plain in THROUGHPUT, not just hit rate
            if (pld_hit >= self.pld_min_hit_rate and (plain_tps == 0 or pld_tps >= plain_tps * 0.95)) return .pld;
        }
        if (pld_available and self.counts[@intFromEnum(Strategy.pld)] < 4) return .pld;

        // Tier 2: EAGLE GPU — cheaper than draft model (~5ms vs ~90ms)
        if (eagle_available and self.counts[@intFromEnum(Strategy.eagle)] >= 4) {
            const eagle_hit = self.avgHit(.eagle);
            const eagle_tps = self.avgTps(.eagle);
            const plain_tps = self.avgTps(.plain);
            // EAGLE needs decent accept rate AND must beat plain
            if (eagle_hit >= self.eagle_min_accept and (plain_tps == 0 or eagle_tps >= plain_tps * 1.0)) return .eagle;
        }
        if (eagle_available and self.counts[@intFromEnum(Strategy.eagle)] < 4) return .eagle;

        // Tier 3: Draft model — use if faster than plain
        if (draft_available and self.counts[@intFromEnum(Strategy.draft)] >= 4) {
            const draft_tps = self.avgTps(.draft);
            const plain_tps = self.avgTps(.plain);
            if (plain_tps > 0 and draft_tps / plain_tps >= self.draft_min_speedup) return .draft;
        }
        if (draft_available and self.counts[@intFromEnum(Strategy.draft)] < 4) return .draft;

        // Tier 4: Plain
        return .plain;
    }

    fn avgTps(self: *const Selector, strategy: Strategy) f64 {
        const si = @intFromEnum(strategy);
        const n = @min(self.counts[si], WINDOW);
        if (n == 0) return 0;
        var sum: f64 = 0;
        for (self.tps_history[si][0..n]) |v| sum += v;
        return sum / @as(f64, @floatFromInt(n));
    }

    fn avgHit(self: *const Selector, strategy: Strategy) f64 {
        const si = @intFromEnum(strategy);
        const n = @min(self.counts[si], WINDOW);
        if (n == 0) return 0;
        var sum: f64 = 0;
        for (self.hit_history[si][0..n]) |v| sum += v;
        return sum / @as(f64, @floatFromInt(n));
    }

    /// Get a summary string for logging.
    pub fn summary(self: *const Selector) struct { gj_tps: f64, pld_tps: f64, eagle_tps: f64, draft_tps: f64, plain_tps: f64, gj_hit: f64, pld_hit: f64, eagle_hit: f64, best: Strategy } {
        return .{
            .gj_tps = self.avgTps(.grammar_jump),
            .pld_tps = self.avgTps(.pld),
            .eagle_tps = self.avgTps(.eagle),
            .draft_tps = self.avgTps(.draft),
            .plain_tps = self.avgTps(.plain),
            .gj_hit = self.avgHit(.grammar_jump),
            .pld_hit = self.avgHit(.pld),
            .eagle_hit = self.avgHit(.eagle),
            .best = self.pickFull(self.avgTps(.grammar_jump) > 0, true, self.avgTps(.eagle) > 0, self.avgTps(.draft) > 0),
        };
    }
};

// ── Tests ──

test "selector: prefers PLD when hit rate high" {
    var sel = Selector.init();

    // Record some PLD steps with good hit rate
    for (0..8) |_| {
        sel.record(.{ .strategy = .pld, .n_tokens = 5, .elapsed_ms = 50, .n_drafted = 4, .n_matched = 3 });
    }
    // Record some plain steps
    for (0..8) |_| {
        sel.record(.{ .strategy = .plain, .n_tokens = 1, .elapsed_ms = 20, .n_drafted = 0, .n_matched = 0 });
    }

    try std.testing.expectEqual(Strategy.pld, sel.pick(false, true, false));
}

test "selector: falls back to plain when PLD hit rate low" {
    var sel = Selector.init();

    for (0..8) |_| {
        sel.record(.{ .strategy = .pld, .n_tokens = 1, .elapsed_ms = 25, .n_drafted = 3, .n_matched = 0 });
    }
    for (0..8) |_| {
        sel.record(.{ .strategy = .plain, .n_tokens = 1, .elapsed_ms = 20, .n_drafted = 0, .n_matched = 0 });
    }

    try std.testing.expectEqual(Strategy.plain, sel.pick(false, true, false));
}

test "selector: explores PLD first when no data" {
    var sel = Selector.init();
    try std.testing.expectEqual(Strategy.pld, sel.pick(false, true, true));
}
