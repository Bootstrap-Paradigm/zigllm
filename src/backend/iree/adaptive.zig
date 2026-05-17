// adaptive.zig — Adaptive scheduling layer for IREE backend
//
// Three adaptive behaviors driven by runtime measurements:
//
//   1. Backend selection: CPU vs Metal vmfb based on past_seq length.
//      Crossover at ~105 tokens (exp 61 measurement): CPU wins for short
//      contexts (Metal dispatch overhead dominates), Metal wins for long.
//
//   2. Adaptive speculative decoding: per-content-region draft strategy.
//      Detects content type from recent tokens (code/prose/json/math),
//      tracks accept rate with sliding window, adjusts K or disables
//      spec decode when accept rate drops (exp 51).
//
//   3. Health monitoring: sliding window of per-request latencies,
//      compared against CostStore baseline. Alerts when degradation
//      exceeds 30% (exp 65).
//
// All thresholds are derived from manifest CostEntry measurements,
// not hardcoded magic numbers — except the defaults which match
// experimental measurements and serve as fallbacks.

const std = @import("std");
const manifest_mod = @import("manifest.zig");
const Manifest = manifest_mod.Manifest;
const CostEntry = Manifest.CostEntry;

// ── Content type detection ──

pub const ContentType = enum {
    prose,
    code,
    json,
    math,
    unknown,
};

/// Heuristic content-type detection from recent token IDs.
///
/// Uses simple byte-range proxies. Real deployments would map token IDs
/// through the tokenizer vocabulary, but for adaptive scheduling we only
/// need a rough signal — false positives are harmless since the accept-rate
/// feedback loop corrects strategy within a few steps.
///
/// Heuristics (applied to raw token IDs as rough byte proxies):
///   code:  high density of {, }, (, ), ;, =  (ASCII 59, 61, 40, 41, 123, 125)
///   json:  high density of {, }, [, ], :, "  (ASCII 34, 58, 91, 93, 123, 125)
///   math:  high density of +, -, *, /, ^, =  (ASCII 42, 43, 45, 47, 61, 94)
///   prose: none of the above
pub fn detectContentType(recent_tokens: []const i32) ContentType {
    if (recent_tokens.len == 0) return .unknown;

    var code_hits: u32 = 0;
    var json_hits: u32 = 0;
    var math_hits: u32 = 0;

    for (recent_tokens) |tok| {
        // Only look at small token IDs that correspond roughly to ASCII bytes.
        // Large token IDs are multi-byte subwords; skip them.
        if (tok < 0 or tok > 127) continue;
        const b: u8 = @intCast(@as(u32, @bitCast(tok)));
        switch (b) {
            '{', '}' => {
                code_hits += 1;
                json_hits += 1;
            },
            '(', ')', ';' => code_hits += 1,
            '[', ']' => json_hits += 1,
            '"' => json_hits += 1,
            ':' => {
                json_hits += 1;
                // colon is also common in code (Python, Zig) but less diagnostic
            },
            '=' => {
                code_hits += 1;
                math_hits += 1;
            },
            '+', '-' => math_hits += 1,
            '*', '/' => math_hits += 1,
            '^' => math_hits += 1,
            else => {},
        }
    }

    const len: u32 = @intCast(recent_tokens.len);
    const threshold = len / 5; // 20% of tokens must be "hits"

    // Priority: json > code > math > prose
    // JSON is checked first because JSON tokens are a superset of some code tokens.
    if (json_hits >= threshold and json_hits >= code_hits) return .json;
    if (code_hits >= threshold) return .code;
    if (math_hits >= threshold) return .math;
    return .prose;
}

// ── Speculative decode config ──

pub const SpecDecodeConfig = struct {
    /// Whether spec decode is enabled at all
    enabled: bool = true,
    /// Number of draft tokens to propose (K)
    k: u32 = 5,
    /// Which draft vmfb to use (null = use default)
    draft_vmfb: ?[]const u8 = null,
    /// Detected content type that triggered this config
    content_type: ContentType = .unknown,
};

// ── Adaptive Scheduler ──

const LATENCY_WINDOW: usize = 64;
const ACCEPT_WINDOW: usize = 32;

pub const AdaptiveScheduler = struct {
    // -- Backend selection --
    cost_entries: []const CostEntry,
    /// Crossover point: below this past_seq, CPU wins; above, Metal wins.
    /// Default 105 from exp 61 measurement. Overridden if CostEntry data
    /// contains both "local-task" and "metal" entries.
    crossover_seq: u32,

    // -- Adaptive spec decode --
    accept_history: [ACCEPT_WINDOW]f32,
    accept_idx: usize,
    accept_count: usize,
    current_k: u32,
    spec_enabled: bool,
    last_content_type: ContentType,

    // -- Health monitoring --
    latency_history: [LATENCY_WINDOW]f32,
    latency_idx: usize,
    latency_count: usize,
    baseline_latency_ms: f32,
    degradation_threshold: f32,

    /// Create scheduler from manifest cost data.
    ///
    /// If manifest contains CostEntry rows for both "local-task" and "metal",
    /// the crossover point is computed as the past_seq where Metal first beats
    /// CPU. Otherwise falls back to the exp-61 default of 105.
    pub fn init(m: Manifest) AdaptiveScheduler {
        var sched = AdaptiveScheduler{
            .cost_entries = m.cost_measurements,
            .crossover_seq = 105, // exp 61 default
            .accept_history = [_]f32{0} ** ACCEPT_WINDOW,
            .accept_idx = 0,
            .accept_count = 0,
            .current_k = 5,
            .spec_enabled = true,
            .last_content_type = .unknown,
            .latency_history = [_]f32{0} ** LATENCY_WINDOW,
            .latency_idx = 0,
            .latency_count = 0,
            .baseline_latency_ms = 0,
            .degradation_threshold = 0.30,
        };

        // Derive crossover from CostEntry data if both backends present.
        sched.crossover_seq = deriveCrossover(m.cost_measurements);

        // Derive baseline latency from CostEntry data (average across entries).
        sched.baseline_latency_ms = deriveBaseline(m.cost_measurements);

        return sched;
    }

    // ── Behavior 1: Backend selection ──

    /// Select the best backend ("local-task" or "metal") for the given past_seq.
    ///
    /// If CostEntry data contains an exact match for past_seq, returns the
    /// backend with lowest measured latency. Otherwise uses the crossover
    /// heuristic: CPU for short contexts, Metal for long.
    pub fn selectBackend(self: *AdaptiveScheduler, past_seq: u32) []const u8 {
        // First: try exact match from CostEntry data
        var best_backend: ?[]const u8 = null;
        var best_latency: f32 = std.math.inf(f32);

        for (self.cost_entries) |entry| {
            if (entry.past_seq == past_seq and entry.latency_ms < best_latency) {
                best_latency = entry.latency_ms;
                best_backend = entry.backend;
            }
        }
        if (best_backend) |b| return b;

        // Fallback: crossover heuristic
        if (past_seq < self.crossover_seq) {
            return "local-task";
        } else {
            return "metal";
        }
    }

    // ── Behavior 2: Adaptive speculative decoding ──

    /// Record an accept rate observation (0.0 to 1.0).
    pub fn recordAcceptRate(self: *AdaptiveScheduler, rate: f32) void {
        self.accept_history[self.accept_idx] = rate;
        self.accept_idx = (self.accept_idx + 1) % ACCEPT_WINDOW;
        if (self.accept_count < ACCEPT_WINDOW) self.accept_count += 1;
    }

    /// Average accept rate over the sliding window.
    fn avgAcceptRate(self: *const AdaptiveScheduler) f32 {
        if (self.accept_count == 0) return 0;
        var sum: f32 = 0;
        const n = self.accept_count;
        for (self.accept_history[0..n]) |v| sum += v;
        return sum / @as(f32, @floatFromInt(n));
    }

    /// Select speculative decode configuration based on recent tokens and
    /// accept rate history.
    ///
    /// Strategy (from exp 51):
    ///   - Detect content type from recent tokens
    ///   - If content type changed, reset accept window (new region)
    ///   - If accept rate > 0.7: aggressive K=7
    ///   - If accept rate 0.4-0.7: normal K=5
    ///   - If accept rate 0.2-0.4: conservative K=3
    ///   - If accept rate < 0.2: disable spec decode (overhead > benefit)
    pub fn selectSpecDecode(self: *AdaptiveScheduler, recent_tokens: []const i32) SpecDecodeConfig {
        const content_type = detectContentType(recent_tokens);

        // Content-type transition: reset accept window.
        // On first call (last_content_type == .unknown), just record the type
        // without resetting — the accept history predates content detection.
        if (content_type != .unknown) {
            if (self.last_content_type == .unknown) {
                // First detection: set type, keep existing accept history
                self.last_content_type = content_type;
            } else if (content_type != self.last_content_type) {
                // Actual content-type change: reset window
                self.accept_count = 0;
                self.accept_idx = 0;
                self.last_content_type = content_type;
            }
        }

        const avg = self.avgAcceptRate();

        // Not enough data yet: use defaults
        if (self.accept_count < 4) {
            return .{
                .enabled = true,
                .k = 5,
                .draft_vmfb = null,
                .content_type = content_type,
            };
        }

        // Adjust K based on accept rate
        if (avg >= 0.7) {
            self.current_k = 7;
            self.spec_enabled = true;
        } else if (avg >= 0.4) {
            self.current_k = 5;
            self.spec_enabled = true;
        } else if (avg >= 0.2) {
            self.current_k = 3;
            self.spec_enabled = true;
        } else {
            self.current_k = 0;
            self.spec_enabled = false;
        }

        return .{
            .enabled = self.spec_enabled,
            .k = self.current_k,
            .draft_vmfb = null,
            .content_type = content_type,
        };
    }

    // ── Behavior 3: Health monitoring ──

    /// Record a per-request latency measurement.
    pub fn recordLatency(self: *AdaptiveScheduler, latency_ms: f32) void {
        self.latency_history[self.latency_idx] = latency_ms;
        self.latency_idx = (self.latency_idx + 1) % LATENCY_WINDOW;
        if (self.latency_count < LATENCY_WINDOW) self.latency_count += 1;
    }

    /// Average latency over the sliding window.
    fn avgLatency(self: *const AdaptiveScheduler) f32 {
        if (self.latency_count == 0) return 0;
        var sum: f32 = 0;
        const n = self.latency_count;
        for (self.latency_history[0..n]) |v| sum += v;
        return sum / @as(f32, @floatFromInt(n));
    }

    /// Returns true if the system is healthy (latency within acceptable range).
    ///
    /// Healthy means: recent average latency is within (1 + degradation_threshold)
    /// of the baseline from CostStore. Default threshold is 30% (exp 65).
    ///
    /// If no baseline is available (no CostEntry data), always returns true.
    pub fn isHealthy(self: *AdaptiveScheduler) bool {
        if (self.baseline_latency_ms <= 0) return true;
        if (self.latency_count < 4) return true; // not enough data

        const avg = self.avgLatency();
        const limit = self.baseline_latency_ms * (1.0 + self.degradation_threshold);
        return avg <= limit;
    }

    /// Returns the degradation ratio: current_avg / baseline.
    /// 1.0 = on target, 1.3 = 30% degraded, etc.
    /// Returns 0 if baseline or data is unavailable.
    pub fn degradationRatio(self: *AdaptiveScheduler) f32 {
        if (self.baseline_latency_ms <= 0 or self.latency_count == 0) return 0;
        return self.avgLatency() / self.baseline_latency_ms;
    }
};

// ── Internal helpers ──

/// Derive CPU/Metal crossover point from CostEntry data.
/// Returns the smallest past_seq where metal latency < cpu latency.
/// Falls back to 105 (exp 61 default) if data is insufficient.
fn deriveCrossover(entries: []const CostEntry) u32 {
    // Collect all past_seq values that have both backends measured
    var crossover: u32 = 105;
    var found = false;

    // Simple O(n^2) scan — cost_measurements is small (typically <100 entries)
    for (entries) |cpu_entry| {
        if (!std.mem.eql(u8, cpu_entry.backend, "local-task")) continue;

        for (entries) |metal_entry| {
            if (!std.mem.eql(u8, metal_entry.backend, "metal")) continue;
            if (metal_entry.past_seq != cpu_entry.past_seq) continue;

            // Found a matching pair
            if (metal_entry.latency_ms < cpu_entry.latency_ms) {
                // Metal is faster at this past_seq
                if (!found or metal_entry.past_seq < crossover) {
                    crossover = metal_entry.past_seq;
                    found = true;
                }
            }
        }
    }

    return crossover;
}

/// Derive baseline latency from CostEntry data.
/// Returns the average latency across all entries, or 0 if none.
fn deriveBaseline(entries: []const CostEntry) f32 {
    if (entries.len == 0) return 0;
    var sum: f32 = 0;
    for (entries) |e| sum += e.latency_ms;
    return sum / @as(f32, @floatFromInt(entries.len));
}

// ============================================================
// Tests
// ============================================================

test "backend selection: crossover heuristic" {
    // No CostEntry data — should use default crossover at 105
    const empty_manifest = Manifest{};
    var sched = AdaptiveScheduler.init(empty_manifest);

    // Below crossover: CPU
    try std.testing.expectEqualStrings("local-task", sched.selectBackend(50));
    try std.testing.expectEqualStrings("local-task", sched.selectBackend(100));
    try std.testing.expectEqualStrings("local-task", sched.selectBackend(104));

    // At/above crossover: Metal
    try std.testing.expectEqualStrings("metal", sched.selectBackend(105));
    try std.testing.expectEqualStrings("metal", sched.selectBackend(200));
    try std.testing.expectEqualStrings("metal", sched.selectBackend(1024));
}

test "backend selection: CostEntry exact match" {
    // CostEntry data says metal is faster at past_seq=64
    const entries = [_]CostEntry{
        .{ .backend = "local-task", .past_seq = 64, .latency_ms = 12.0, .vmfb_path = "cpu_64.vmfb" },
        .{ .backend = "metal", .past_seq = 64, .latency_ms = 8.0, .vmfb_path = "metal_64.vmfb" },
        .{ .backend = "local-task", .past_seq = 128, .latency_ms = 20.0, .vmfb_path = "cpu_128.vmfb" },
        .{ .backend = "metal", .past_seq = 128, .latency_ms = 10.0, .vmfb_path = "metal_128.vmfb" },
    };
    const m = Manifest{ .cost_measurements = &entries };
    var sched = AdaptiveScheduler.init(m);

    // Exact match: metal wins at 64 and 128
    try std.testing.expectEqualStrings("metal", sched.selectBackend(64));
    try std.testing.expectEqualStrings("metal", sched.selectBackend(128));

    // No exact match at 96: falls back to crossover heuristic.
    // Crossover derived from data = 64 (first past_seq where metal < cpu).
    try std.testing.expectEqualStrings("metal", sched.selectBackend(96));
}

test "backend selection: crossover derived from CostEntry" {
    // CPU is faster below 128, Metal is faster at 128+
    const entries = [_]CostEntry{
        .{ .backend = "local-task", .past_seq = 64, .latency_ms = 5.0 },
        .{ .backend = "metal", .past_seq = 64, .latency_ms = 10.0 },
        .{ .backend = "local-task", .past_seq = 128, .latency_ms = 15.0 },
        .{ .backend = "metal", .past_seq = 128, .latency_ms = 12.0 },
        .{ .backend = "local-task", .past_seq = 256, .latency_ms = 30.0 },
        .{ .backend = "metal", .past_seq = 256, .latency_ms = 18.0 },
    };
    const m = Manifest{ .cost_measurements = &entries };
    var sched = AdaptiveScheduler.init(m);

    // Crossover should be 128 (first point where metal < cpu)
    try std.testing.expectEqual(@as(u32, 128), sched.crossover_seq);

    // Below crossover: CPU (no exact match at 100)
    try std.testing.expectEqualStrings("local-task", sched.selectBackend(100));

    // Above crossover: Metal (no exact match at 200)
    try std.testing.expectEqualStrings("metal", sched.selectBackend(200));
}

test "content type detection" {
    // Prose: plain text tokens (lowercase ASCII letters)
    {
        const tokens = [_]i32{ 'h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l' };
        try std.testing.expectEqual(ContentType.prose, detectContentType(&tokens));
    }

    // Code: lots of braces, semicolons, equals
    {
        const tokens = [_]i32{ '{', '=', ';', '(', ')', '{', '}', ';', '=', '}' };
        try std.testing.expectEqual(ContentType.code, detectContentType(&tokens));
    }

    // JSON: braces, brackets, colons, quotes
    {
        const tokens = [_]i32{ '{', '"', ':', '[', ']', '"', ':', '{', '}', '}' };
        try std.testing.expectEqual(ContentType.json, detectContentType(&tokens));
    }

    // Math: operators
    {
        const tokens = [_]i32{ '+', '-', '*', '/', '=', '^', '+', '-', '*', '/' };
        try std.testing.expectEqual(ContentType.math, detectContentType(&tokens));
    }

    // Empty
    {
        const tokens = [_]i32{};
        try std.testing.expectEqual(ContentType.unknown, detectContentType(&tokens));
    }

    // Large token IDs (subwords) — should be ignored, fall through to prose
    {
        const tokens = [_]i32{ 5000, 12000, 30000, 5000, 12000, 30000, 5000, 12000, 30000, 5000 };
        try std.testing.expectEqual(ContentType.prose, detectContentType(&tokens));
    }
}

test "spec decode: default config with no history" {
    const m = Manifest{};
    var sched = AdaptiveScheduler.init(m);

    const tokens = [_]i32{ 'h', 'e', 'l', 'l', 'o' };
    const cfg = sched.selectSpecDecode(&tokens);

    try std.testing.expect(cfg.enabled);
    try std.testing.expectEqual(@as(u32, 5), cfg.k);
    try std.testing.expectEqual(ContentType.prose, cfg.content_type);
}

test "spec decode: high accept rate -> aggressive K" {
    const m = Manifest{};
    var sched = AdaptiveScheduler.init(m);

    // Feed high accept rates
    for (0..8) |_| sched.recordAcceptRate(0.85);

    const tokens = [_]i32{ 'a', 'b', 'c', 'd', 'e' };
    const cfg = sched.selectSpecDecode(&tokens);

    try std.testing.expect(cfg.enabled);
    try std.testing.expectEqual(@as(u32, 7), cfg.k);
}

test "spec decode: low accept rate -> conservative K" {
    const m = Manifest{};
    var sched = AdaptiveScheduler.init(m);

    // Feed moderate-low accept rates
    for (0..8) |_| sched.recordAcceptRate(0.30);

    const tokens = [_]i32{ 'a', 'b', 'c', 'd', 'e' };
    const cfg = sched.selectSpecDecode(&tokens);

    try std.testing.expect(cfg.enabled);
    try std.testing.expectEqual(@as(u32, 3), cfg.k);
}

test "spec decode: very low accept rate -> disabled" {
    const m = Manifest{};
    var sched = AdaptiveScheduler.init(m);

    // Feed very low accept rates
    for (0..8) |_| sched.recordAcceptRate(0.10);

    const tokens = [_]i32{ 'a', 'b', 'c', 'd', 'e' };
    const cfg = sched.selectSpecDecode(&tokens);

    try std.testing.expect(!cfg.enabled);
    try std.testing.expectEqual(@as(u32, 0), cfg.k);
}

test "spec decode: content type change resets window" {
    const m = Manifest{};
    var sched = AdaptiveScheduler.init(m);

    // Build up low accept rate in prose region
    for (0..8) |_| sched.recordAcceptRate(0.10);

    const prose_tokens = [_]i32{ 'a', 'b', 'c', 'd', 'e' };
    const cfg1 = sched.selectSpecDecode(&prose_tokens);
    try std.testing.expect(!cfg1.enabled); // disabled due to low accept

    // Switch to code region — window should reset
    const code_tokens = [_]i32{ '{', '=', ';', '(', ')', '{', '}', ';', '=', '}' };
    const cfg2 = sched.selectSpecDecode(&code_tokens);

    // After reset, not enough data yet → defaults (enabled, K=5)
    try std.testing.expect(cfg2.enabled);
    try std.testing.expectEqual(@as(u32, 5), cfg2.k);
    try std.testing.expectEqual(ContentType.code, cfg2.content_type);
}

test "health monitoring: healthy when no baseline" {
    const m = Manifest{};
    var sched = AdaptiveScheduler.init(m);

    // No CostEntry data → baseline_latency_ms = 0 → always healthy
    sched.recordLatency(100.0);
    sched.recordLatency(200.0);
    sched.recordLatency(300.0);
    sched.recordLatency(400.0);

    try std.testing.expect(sched.isHealthy());
}

test "health monitoring: healthy when latency within threshold" {
    const entries = [_]CostEntry{
        .{ .backend = "local-task", .past_seq = 128, .latency_ms = 10.0 },
        .{ .backend = "local-task", .past_seq = 256, .latency_ms = 20.0 },
    };
    const m = Manifest{ .cost_measurements = &entries };
    var sched = AdaptiveScheduler.init(m);

    // Baseline = avg(10, 20) = 15.0
    // Threshold = 15.0 * 1.3 = 19.5

    // Record latencies around baseline
    for (0..8) |_| sched.recordLatency(16.0);

    try std.testing.expect(sched.isHealthy());
}

test "health monitoring: degraded when latency exceeds threshold" {
    const entries = [_]CostEntry{
        .{ .backend = "local-task", .past_seq = 128, .latency_ms = 10.0 },
        .{ .backend = "local-task", .past_seq = 256, .latency_ms = 20.0 },
    };
    const m = Manifest{ .cost_measurements = &entries };
    var sched = AdaptiveScheduler.init(m);

    // Baseline = 15.0, threshold = 19.5

    // Record high latencies (30ms = 2x baseline)
    for (0..8) |_| sched.recordLatency(30.0);

    try std.testing.expect(!sched.isHealthy());
    // Degradation ratio should be ~2.0
    const ratio = sched.degradationRatio();
    try std.testing.expect(ratio > 1.9 and ratio < 2.1);
}

test "health monitoring: not enough data -> healthy" {
    const entries = [_]CostEntry{
        .{ .backend = "local-task", .past_seq = 128, .latency_ms = 10.0 },
    };
    const m = Manifest{ .cost_measurements = &entries };
    var sched = AdaptiveScheduler.init(m);

    // Only 2 samples (need >= 4)
    sched.recordLatency(100.0);
    sched.recordLatency(100.0);

    try std.testing.expect(sched.isHealthy());
}

test "deriveCrossover: no data -> default 105" {
    const entries = [_]CostEntry{};
    try std.testing.expectEqual(@as(u32, 105), deriveCrossover(&entries));
}

test "deriveCrossover: single backend -> default 105" {
    const entries = [_]CostEntry{
        .{ .backend = "local-task", .past_seq = 64, .latency_ms = 5.0 },
        .{ .backend = "local-task", .past_seq = 128, .latency_ms = 10.0 },
    };
    try std.testing.expectEqual(@as(u32, 105), deriveCrossover(&entries));
}

test "deriveBaseline" {
    const entries = [_]CostEntry{
        .{ .backend = "local-task", .past_seq = 64, .latency_ms = 10.0 },
        .{ .backend = "metal", .past_seq = 128, .latency_ms = 20.0 },
    };
    const baseline = deriveBaseline(&entries);
    try std.testing.expectApproxEqAbs(@as(f32, 15.0), baseline, 0.01);
}
