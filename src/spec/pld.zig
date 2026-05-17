// pld.zig — Prompt Lookup Decoding (Phase 2b) — HashMap edition
//
// N-gram based speculative drafting: find the last N tokens in the
// already-generated context and propose the tokens that followed.
// No draft model needed — zero extra memory, zero extra compute.
//
// v2: HashMap lookup (O(1)) instead of O(N) scan.
//     - Maps each n-gram key to its observed continuations (up to 4).
//     - On lookup, picks the most frequent continuation.
//     - Builds multi-token drafts by chaining lookups (shift + append).
//     - Default ngram_max raised to 12 (matching llama.cpp).
//
// References:
//   - Prompt Lookup Decoding: https://github.com/apoorvumang/prompt-lookup-decoding
//   - SuffixDecoding (NeurIPS'25 Spotlight): suffix tree O(1) lookup
//   - llama.cpp common/speculative.cpp ngram-map-k4v pattern
//   - exp 35_zig_impl_plan Phase 2b spec

const std = @import("std");

// Token type matches llama.cpp's llama_token (i32).
// Defined locally so PLD core logic can be tested without engine dependency.
pub const Token = i32;

/// Maximum n-gram length supported at compile time.
/// Keys are fixed-size arrays of this length (padded with 0 for shorter n-grams).
pub const MAX_NGRAM: u32 = 12;

/// Maximum number of distinct continuations stored per n-gram key.
pub const MAX_CONTINUATIONS: u32 = 4;

pub const PldConfig = struct {
    ngram_min: u32 = 2, // minimum n-gram match length
    ngram_max: u32 = 12, // maximum n-gram match length (search longest first)
    max_draft: u32 = 10, // max tokens to propose
};

pub const DraftResult = struct {
    tokens: []const Token,
    ngram_len: u32, // which n-gram length matched (0 if no match)
};

/// A single (token, frequency) pair for continuation tracking.
const ContEntry = struct {
    token: Token,
    count: u32,
};

/// Up to MAX_CONTINUATIONS distinct continuations for one n-gram.
/// When full and a new token arrives, it replaces the least frequent entry.
const Continuations = struct {
    entries: [MAX_CONTINUATIONS]ContEntry = undefined,
    len: u32 = 0,

    /// Record a continuation token.
    fn record(self: *Continuations, token: Token) void {
        // Check if already present
        for (self.entries[0..self.len]) |*e| {
            if (e.token == token) {
                e.count += 1;
                return;
            }
        }
        // Not present -- add if space
        if (self.len < MAX_CONTINUATIONS) {
            self.entries[self.len] = .{ .token = token, .count = 1 };
            self.len += 1;
            return;
        }
        // Full -- replace the least frequent (only if tied at count=1)
        var min_idx: u32 = 0;
        var min_count: u32 = self.entries[0].count;
        for (1..self.len) |i| {
            if (self.entries[i].count < min_count) {
                min_count = self.entries[i].count;
                min_idx = @intCast(i);
            }
        }
        if (min_count <= 1) {
            self.entries[min_idx] = .{ .token = token, .count = 1 };
        }
    }

    /// Record a continuation token with a given count (for boosted/recycled entries).
    fn recordBoosted(self: *Continuations, token: Token, boost: u32) void {
        // Check if already present
        for (self.entries[0..self.len]) |*e| {
            if (e.token == token) {
                e.count += boost;
                return;
            }
        }
        // Not present -- add if space
        if (self.len < MAX_CONTINUATIONS) {
            self.entries[self.len] = .{ .token = token, .count = boost };
            self.len += 1;
            return;
        }
        // Full -- replace the least frequent if new entry would be dominant
        var min_idx: u32 = 0;
        var min_count: u32 = self.entries[0].count;
        for (1..self.len) |i| {
            if (self.entries[i].count < min_count) {
                min_count = self.entries[i].count;
                min_idx = @intCast(i);
            }
        }
        if (boost > min_count) {
            self.entries[min_idx] = .{ .token = token, .count = boost };
        }
    }

    /// Return the most frequent continuation token, or null if empty.
    fn best(self: *const Continuations) ?Token {
        if (self.len == 0) return null;
        var best_idx: u32 = 0;
        var best_count: u32 = self.entries[0].count;
        for (1..self.len) |i| {
            if (self.entries[i].count > best_count) {
                best_count = self.entries[i].count;
                best_idx = @intCast(i);
            }
        }
        return self.entries[best_idx].token;
    }
};

/// Fixed-size n-gram key: tokens[0..len], rest is 0-padded.
/// Two keys are equal iff they have the same len and same tokens[0..len].
const NgramKey = struct {
    tokens: [MAX_NGRAM]Token,
    len: u32,

    fn fromSlice(slice: []const Token) NgramKey {
        std.debug.assert(slice.len <= MAX_NGRAM);
        var key: NgramKey = .{ .tokens = [_]Token{0} ** MAX_NGRAM, .len = @intCast(slice.len) };
        @memcpy(key.tokens[0..slice.len], slice);
        return key;
    }
};

/// HashMap context for NgramKey: custom hash and equality.
const NgramKeyContext = struct {
    pub fn hash(_: NgramKeyContext, key: NgramKey) u64 {
        const active_bytes = std.mem.sliceAsBytes(key.tokens[0..key.len]);
        var h = std.hash.Fnv1a_64.init();
        h.update(active_bytes);
        h.update(std.mem.asBytes(&key.len));
        return h.final();
    }

    pub fn eql(_: NgramKeyContext, a: NgramKey, b: NgramKey) bool {
        if (a.len != b.len) return false;
        return std.mem.eql(Token, a.tokens[0..a.len], b.tokens[0..b.len]);
    }
};

const NgramMap = std.HashMapUnmanaged(NgramKey, Continuations, NgramKeyContext, 80);

pub const Pld = struct {
    config: PldConfig,
    // Rolling context of all tokens generated so far (prompt + generated).
    // The caller appends tokens as they're accepted.
    context: std.ArrayListUnmanaged(Token),
    alloc: std.mem.Allocator,

    // HashMap: n-gram key -> continuations
    ngram_map: NgramMap,

    // Draft buffer: findDraft writes proposed tokens here.
    // Valid until the next findDraft or mutation call.
    draft_buf: [64]Token = undefined,

    pub fn init(alloc: std.mem.Allocator, config: PldConfig) Pld {
        std.debug.assert(config.ngram_max <= MAX_NGRAM);
        std.debug.assert(config.ngram_min >= 1);
        std.debug.assert(config.ngram_min <= config.ngram_max);
        return .{
            .config = config,
            .context = .{},
            .alloc = alloc,
            .ngram_map = .{},
        };
    }

    pub fn deinit(self: *Pld) void {
        self.context.deinit(self.alloc);
        self.ngram_map.deinit(self.alloc);
    }

    /// Append tokens to the context (call after prefill and after each accepted token).
    /// Also updates the n-gram index for all new tokens.
    pub fn appendTokens(self: *Pld, tokens: []const Token) !void {
        try self.context.appendSlice(self.alloc, tokens);
        // Update index for each newly added token.
        // The new tokens are at positions [ctx_len - tokens.len .. ctx_len).
        const ctx = self.context.items;
        const start = ctx.len - tokens.len;
        for (start..ctx.len) |pos| {
            try self.updateIndex(ctx, pos);
        }
    }

    pub fn appendOne(self: *Pld, token: Token) !void {
        try self.context.append(self.alloc, token);
        const ctx = self.context.items;
        try self.updateIndex(ctx, ctx.len - 1);
    }

    // ---- CopySpec: session-persistent context ----
    //
    // Binary format (little-endian):
    //   [0..4]  magic 'PLD1'
    //   [4..8]  version u32 = 1
    //   [8..12] token_count u32
    //   [12..]  tokens i32 × token_count
    //
    // Load reads the file, truncates to max_persist_tokens if set, then
    // calls appendTokens so the n-gram index is rebuilt. Save writes the
    // current context verbatim. Cross-session (multi-turn) PLD state just
    // works by pointing two runs at the same file.
    //
    // See exp 34 Tier 1 (CopySpec) — expected: multi-turn PLD hit-rate
    // jumps because each turn inherits the full conversation history,
    // which is where the longest matching n-grams live.

    const PERSIST_MAGIC: [4]u8 = .{ 'P', 'L', 'D', '1' };
    const PERSIST_VERSION: u32 = 1;

    /// Load a saved context from `path`. Missing file is NOT an error —
    /// caller gets an empty PLD and proceeds. Any other I/O or format
    /// issue returns an error so the problem is visible, not silent.
    pub fn loadContext(self: *Pld, path: []const u8, max_persist_tokens: u32) !void {
        const file = std.fs.cwd().openFile(path, .{}) catch |err| {
            if (err == error.FileNotFound) return;
            return err;
        };
        defer file.close();

        var header: [12]u8 = undefined;
        const n = try file.read(&header);
        if (n < 12) return error.PldPersistTruncated;
        if (!std.mem.eql(u8, header[0..4], &PERSIST_MAGIC)) return error.PldPersistBadMagic;
        const version = std.mem.readInt(u32, header[4..8], .little);
        if (version != PERSIST_VERSION) return error.PldPersistBadVersion;
        const token_count = std.mem.readInt(u32, header[8..12], .little);

        if (token_count == 0) return;

        var remaining: u32 = token_count;
        var skip: u32 = 0;
        if (max_persist_tokens > 0 and token_count > max_persist_tokens) {
            skip = token_count - max_persist_tokens;
            remaining = max_persist_tokens;
            try file.seekBy(@as(i64, @intCast(skip)) * 4);
        }

        const buf = try self.alloc.alloc(Token, remaining);
        defer self.alloc.free(buf);
        const bytes = std.mem.sliceAsBytes(buf);
        const read = try file.readAll(bytes);
        if (read < bytes.len) return error.PldPersistTruncated;

        try self.appendTokens(buf);
    }

    /// Write the current context to `path`. Best-effort: creates parent
    /// dirs if missing.
    pub fn saveContext(self: *const Pld, path: []const u8) !void {
        if (std.fs.path.dirname(path)) |dir| {
            std.fs.cwd().makePath(dir) catch {};
        }
        const file = try std.fs.cwd().createFile(path, .{ .truncate = true });
        defer file.close();

        var header: [12]u8 = undefined;
        @memcpy(header[0..4], &PERSIST_MAGIC);
        std.mem.writeInt(u32, header[4..8], PERSIST_VERSION, .little);
        const token_count: u32 = @intCast(self.context.items.len);
        std.mem.writeInt(u32, header[8..12], token_count, .little);
        try file.writeAll(&header);
        if (token_count == 0) return;
        try file.writeAll(std.mem.sliceAsBytes(self.context.items));
    }

    /// Context length (tokens seen so far).
    pub fn contextLen(self: *const Pld) usize {
        return self.context.items.len;
    }

    /// Number of distinct n-gram keys in the index (diagnostics).
    pub fn ngramCount(self: *const Pld) usize {
        return self.ngram_map.count();
    }

    /// Update the n-gram index for a token at position `pos` in `ctx`.
    /// Inserts all n-gram keys of lengths ngram_min..ngram_max that END at pos-1
    /// with continuation = ctx[pos].
    ///
    /// Example: ctx = [A, B, C, D], pos = 3 (token D), ngram_min=2, ngram_max=3
    ///   key [B, C] -> continuation D
    ///   key [A, B, C] -> continuation D
    fn updateIndex(self: *Pld, ctx: []const Token, pos: usize) !void {
        if (pos == 0) return; // no preceding n-gram possible
        const continuation = ctx[pos];

        var ng: u32 = self.config.ngram_min;
        while (ng <= self.config.ngram_max) : (ng += 1) {
            if (pos < ng) break;
            const key = NgramKey.fromSlice(ctx[pos - ng .. pos]);
            const gop = try self.ngram_map.getOrPut(self.alloc, key);
            if (!gop.found_existing) {
                gop.value_ptr.* = .{};
            }
            gop.value_ptr.record(continuation);
        }
    }

    /// Find a draft: O(1) HashMap lookup for each n-gram length.
    /// Tries longest n-gram first, falls back to shorter.
    ///
    /// Builds a multi-token draft by chaining lookups:
    ///   1. Look up tail n-gram -> get best continuation T1
    ///   2. Shift n-gram by 1 (drop first, append T1), look up -> T2
    ///   3. Repeat until max_draft tokens or no match.
    ///
    /// Returns the draft tokens in self.draft_buf (valid until next call).
    pub fn findDraft(self: *Pld) DraftResult {
        const ctx = self.context.items;
        if (ctx.len < self.config.ngram_min + 1) return .{ .tokens = &.{}, .ngram_len = 0 };

        // Try longest n-gram first
        var initial_ngram_len: u32 = @min(self.config.ngram_max, @as(u32, @intCast(ctx.len)));
        while (initial_ngram_len >= self.config.ngram_min) : (initial_ngram_len -= 1) {
            // Build key from the last initial_ngram_len tokens of context
            const tail_start = ctx.len - initial_ngram_len;
            const key = NgramKey.fromSlice(ctx[tail_start..ctx.len]);

            if (self.ngram_map.get(key)) |conts| {
                if (conts.best()) |first_token| {
                    // Found a continuation. Chain lookups to build the full draft.
                    self.draft_buf[0] = first_token;
                    var draft_len: u32 = 1;

                    while (draft_len < self.config.max_draft) {
                        const found = self.chainLookup(ctx, draft_len, initial_ngram_len);
                        if (found) |next_token| {
                            self.draft_buf[draft_len] = next_token;
                            draft_len += 1;
                        } else {
                            break;
                        }
                    }

                    return .{
                        .tokens = self.draft_buf[0..draft_len],
                        .ngram_len = initial_ngram_len,
                    };
                }
            }

            if (initial_ngram_len == self.config.ngram_min) break;
        }

        return .{ .tokens = &.{}, .ngram_len = 0 };
    }

    /// Chain lookup: given that draft_buf[0..draft_len] has been filled,
    /// try to find the next continuation by looking up an n-gram ending
    /// at the current draft position.
    ///
    /// The n-gram is the last `ng_len` tokens from the virtual sequence
    /// (context ++ draft_buf[0..draft_len]).
    fn chainLookup(self: *Pld, ctx: []const Token, draft_len: u32, ng_len: u32) ?Token {
        const total_len = @as(u32, @intCast(ctx.len)) + draft_len;
        if (total_len < ng_len) return null;

        var key: NgramKey = .{ .tokens = [_]Token{0} ** MAX_NGRAM, .len = ng_len };
        const start = total_len - ng_len;
        const ctx_len: u32 = @intCast(ctx.len);

        for (0..ng_len) |i| {
            const pos = start + @as(u32, @intCast(i));
            if (pos < ctx_len) {
                key.tokens[i] = ctx[pos];
            } else {
                key.tokens[i] = self.draft_buf[pos - ctx_len];
            }
        }

        if (self.ngram_map.get(key)) |conts| {
            return conts.best();
        }
        return null;
    }

    /// Record a target-verified continuation into the n-gram table.
    ///
    /// Token Recycling (ACL 2025): after PLD verify, the target model produces
    /// a prediction at every drafted position. Recording the target's actual
    /// prediction enriches the table with ground-truth continuations.
    ///
    /// `ngram_context` is the sequence of tokens preceding the target prediction
    /// (the n-gram key source). `target_token` is what the target actually predicted.
    pub fn recordVerification(self: *Pld, ngram_context: []const Token, target_token: Token) !void {
        return self.recordVerificationBoosted(ngram_context, target_token, 1);
    }

    /// Record a target-verified continuation with a boosted count.
    ///
    /// Use boost > 1 at rejection points: the target model definitively chose
    /// this token over what PLD drafted, so we want it to dominate the
    /// continuation table quickly (overriding the wrong draft pattern).
    pub fn recordVerificationBoosted(self: *Pld, ngram_context: []const Token, target_token: Token, boost: u32) !void {
        const ctx_len = ngram_context.len;
        if (ctx_len == 0) return;

        var ng: u32 = self.config.ngram_min;
        while (ng <= self.config.ngram_max) : (ng += 1) {
            if (ctx_len < ng) break;
            const key = NgramKey.fromSlice(ngram_context[ctx_len - ng .. ctx_len]);
            const gop = try self.ngram_map.getOrPut(self.alloc, key);
            if (!gop.found_existing) {
                gop.value_ptr.* = .{};
            }
            if (boost <= 1) {
                gop.value_ptr.record(target_token);
            } else {
                gop.value_ptr.recordBoosted(target_token, boost);
            }
        }
    }

    /// Batch record target verifications for an entire draft sequence.
    ///
    /// After PLD verification produces `n_draft` target predictions, call this
    /// with the original context tail and all target tokens to enrich the table.
    ///
    /// `context_before_draft` — the Pld context at the time findDraft was called.
    /// `draft_tokens` — the tokens that were drafted (may differ from target).
    /// `target_tokens` — what the target model actually predicted at each position.
    /// `n_verified` — how many positions have valid target predictions.
    ///
    /// For each position i in 0..n_verified, the n-gram context is:
    ///   context_before_draft ++ target_tokens[0..i]
    /// and the continuation is target_tokens[i].
    ///
    /// We use target_tokens (not draft_tokens) to build the virtual context
    /// because Token Recycling records the TARGET's greedy path, which is the
    /// ground truth sequence that should be cached for future lookups.
    pub fn recordVerifications(
        self: *Pld,
        context_before_draft: []const Token,
        target_tokens: []const Token,
        n_verified: u32,
    ) !void {
        // Temp buffer: context_tail + target_tokens prefix.
        // We only need the last ngram_max tokens at each position.
        var buf: [MAX_NGRAM + 64]Token = undefined;
        const max_ng = self.config.ngram_max;

        var i: u32 = 0;
        while (i < n_verified) : (i += 1) {
            // Build the n-gram context for position i:
            //   The virtual sequence is: context_before_draft ++ target_tokens[0..i]
            //   We need the last up to max_ng tokens of that virtual sequence.
            const virtual_len = context_before_draft.len + i;
            const take = @min(max_ng, @as(u32, @intCast(virtual_len)));
            if (take == 0) continue;

            // Fill buf with the last `take` tokens of the virtual sequence
            const ctx_len: u32 = @intCast(context_before_draft.len);
            const start = @as(u32, @intCast(virtual_len)) - take;
            for (0..take) |j| {
                const pos = start + @as(u32, @intCast(j));
                if (pos < ctx_len) {
                    buf[j] = context_before_draft[pos];
                } else {
                    buf[j] = target_tokens[pos - ctx_len];
                }
            }

            try self.recordVerification(buf[0..take], target_tokens[i]);
        }
    }

    // speculativeStep (engine integration) is in spec_integration.zig
    // This module is pure n-gram logic -- no engine dependency.
};

// ── Token Recycling tests ──

test "pld: recordVerification enriches table with target predictions" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 });
    defer pld.deinit();

    // Context: [1, 2, 3] — PLD table has [1,2] -> 3 only.
    try pld.appendTokens(&[_]Token{ 1, 2, 3 });

    // Simulate: draft proposed token 99 after [1,2,3], but target said 42.
    // Record the target's verified prediction.
    try pld.recordVerification(&[_]Token{ 1, 2, 3 }, 42);

    // Now [2, 3] should have continuation 42, and [1, 2, 3] should also have 42.
    // Build context ending with [1, 2, 3] and check draft.
    // First clear and rebuild to end with that n-gram.
    var pld2 = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 1 });
    defer pld2.deinit();
    // Copy the ngram_map state by recording the same data
    try pld2.appendTokens(&[_]Token{ 1, 2, 3 });
    try pld2.recordVerification(&[_]Token{ 1, 2, 3 }, 42);

    const draft = pld2.findDraft();
    // [1, 2, 3] has two continuations: original (none beyond 3) — actually
    // the context ends at [1, 2, 3], and [2, 3] maps to... let's check.
    // Context is [1, 2, 3]. Tail is [2, 3] (ng=2) or [1, 2, 3] (ng=3).
    // From appendTokens: [1, 2] -> 3 (ng=2). [2, 3] has no continuation from context.
    // From recordVerification: [2, 3] -> 42 (ng=2), [1, 2, 3] -> 42 (ng=3).
    // findDraft tries longest first (ng=3): key=[1,2,3] -> 42. Match!
    try std.testing.expectEqual(@as(u32, 3), draft.ngram_len);
    try std.testing.expectEqual(@as(Token, 42), draft.tokens[0]);
}

test "pld: recordVerifications enriches table for all verify positions" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 2, .max_draft = 5 });
    defer pld.deinit();

    // Build initial context: [10, 20, 30]
    try pld.appendTokens(&[_]Token{ 10, 20, 30 });

    // Simulate: we drafted [99, 88, 77] but target said [40, 50, 60].
    // Record all 3 target predictions.
    // Position 0: context [10, 20, 30], target=40 → [20, 30] -> 40
    // Position 1: context [10, 20, 30, 40], target=50 → [30, 40] -> 50
    // Position 2: context [10, 20, 30, 40, 50], target=60 → [40, 50] -> 60
    const context = &[_]Token{ 10, 20, 30 };
    const targets = &[_]Token{ 40, 50, 60 };
    try pld.recordVerifications(context, targets, 3);

    // Verify: [20, 30] should now map to 40
    {
        const key = NgramKey.fromSlice(&[_]Token{ 20, 30 });
        const conts = pld.ngram_map.get(key);
        try std.testing.expect(conts != null);
        try std.testing.expectEqual(@as(Token, 40), conts.?.best().?);
    }

    // Verify: [30, 40] should map to 50
    {
        const key = NgramKey.fromSlice(&[_]Token{ 30, 40 });
        const conts = pld.ngram_map.get(key);
        try std.testing.expect(conts != null);
        try std.testing.expectEqual(@as(Token, 50), conts.?.best().?);
    }

    // Verify: [40, 50] should map to 60
    {
        const key = NgramKey.fromSlice(&[_]Token{ 40, 50 });
        const conts = pld.ngram_map.get(key);
        try std.testing.expect(conts != null);
        try std.testing.expectEqual(@as(Token, 60), conts.?.best().?);
    }
}

test "pld: token recycling improves draft on second encounter" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 });
    defer pld.deinit();

    // Context: a sequence with [A, B, C, D, E]
    try pld.appendTokens(&[_]Token{ 100, 200, 300, 400, 500 });

    // Simulate: at the end of context [300, 400, 500], draft proposed wrong tokens
    // but target said [600, 700].
    try pld.recordVerifications(
        &[_]Token{ 100, 200, 300, 400, 500 },
        &[_]Token{ 600, 700 },
        2,
    );

    // Now append more context that ends with the same n-gram [400, 500]
    try pld.appendTokens(&[_]Token{ 999, 400, 500 });

    // Draft should find [400, 500] -> 600 from the recycled verification
    const draft = pld.findDraft();
    try std.testing.expect(draft.tokens.len >= 1);
    try std.testing.expectEqual(@as(Token, 600), draft.tokens[0]);
    // Chain: [500, 600] -> 700 was also recorded
    if (draft.tokens.len >= 2) {
        try std.testing.expectEqual(@as(Token, 700), draft.tokens[1]);
    }
}

// ── SessionContext: cross-turn n-gram pool (CopySpec pattern, EMNLP'25) ──
//
// In multi-turn chat, later turns often repeat patterns from earlier turns
// (function signatures, JSON schemas, variable names). A per-turn PLD resets
// context each turn and loses this history. SessionContext persists all tokens
// across turns in a fixed-capacity ring buffer, so findDraft searches the
// FULL session history.
//
// Usage:
//   var session = SessionContext.init(alloc, .{}, 4096);
//   // turn 1
//   session.appendTokens(turn1_prompt);
//   session.appendTokens(turn1_generation);
//   // turn 2 — searches across turn 1 + turn 2 context
//   session.appendTokens(turn2_prompt);
//   const draft = session.findDraft();

pub const SessionContext = struct {
    config: PldConfig,
    /// Ring buffer of tokens across all turns. Fixed capacity = max_context_size.
    /// When full, oldest tokens are overwritten (FIFO eviction).
    ring: []Token,
    /// Number of tokens written so far (may exceed ring.len; use % for index).
    total_written: usize,
    /// Effective length = min(total_written, ring.len).
    alloc: std.mem.Allocator,
    max_context_size: u32,

    pub fn init(alloc: std.mem.Allocator, config: PldConfig, max_context_size: u32) !SessionContext {
        const ring = try alloc.alloc(Token, max_context_size);
        return .{
            .config = config,
            .ring = ring,
            .total_written = 0,
            .alloc = alloc,
            .max_context_size = max_context_size,
        };
    }

    pub fn deinit(self: *SessionContext) void {
        self.alloc.free(self.ring);
    }

    /// Logical length of valid tokens in the ring.
    pub fn len(self: *const SessionContext) usize {
        return @min(self.total_written, self.ring.len);
    }

    /// Get the linearized view of the ring buffer (oldest to newest).
    /// Returns two slices: [tail..end] and [0..head], which together
    /// form the logical sequence. For simplicity in n-gram search,
    /// we copy into a contiguous scratch buffer.
    pub fn linearize(self: *const SessionContext, scratch: []Token) []const Token {
        const n = self.len();
        if (n == 0) return scratch[0..0];
        if (self.total_written <= self.ring.len) {
            // Ring hasn't wrapped yet — data is contiguous at [0..n]
            @memcpy(scratch[0..n], self.ring[0..n]);
        } else {
            // Ring has wrapped. Write position = total_written % ring.len.
            // Oldest data starts at write_pos, wraps around.
            const write_pos = self.total_written % self.ring.len;
            const tail_len = self.ring.len - write_pos;
            @memcpy(scratch[0..tail_len], self.ring[write_pos..self.ring.len]);
            @memcpy(scratch[tail_len .. tail_len + write_pos], self.ring[0..write_pos]);
        }
        return scratch[0..n];
    }

    /// Append tokens to the session ring buffer. Never resets — accumulates across turns.
    pub fn appendTokens(self: *SessionContext, tokens: []const Token) void {
        for (tokens) |tok| {
            self.ring[self.total_written % self.ring.len] = tok;
            self.total_written += 1;
        }
    }

    pub fn appendOne(self: *SessionContext, token: Token) void {
        self.ring[self.total_written % self.ring.len] = token;
        self.total_written += 1;
    }

    /// Find draft tokens by searching the FULL session history (cross-turn).
    /// Caller provides scratch buffer (must be >= self.len() tokens).
    /// The returned DraftResult.tokens points into the scratch buffer —
    /// valid until the scratch is freed or overwritten.
    pub fn findDraft(self: *const SessionContext, scratch: []Token) DraftResult {
        const n = self.len();
        if (n < self.config.ngram_min + 1) return .{ .tokens = &.{}, .ngram_len = 0 };
        return self.findDraftInBuffer(self.linearize(scratch[0..n]));
    }

    /// Core n-gram search on a linear buffer. Same algorithm as original Pld.findDraft (O(N) scan).
    /// SessionContext still uses O(N) scan; HashMap upgrade is for Pld only.
    fn findDraftInBuffer(self: *const SessionContext, ctx: []const Token) DraftResult {
        if (ctx.len < self.config.ngram_min + 1) return .{ .tokens = &.{}, .ngram_len = 0 };

        var ngram_len: u32 = @min(self.config.ngram_max, @as(u32, @intCast(ctx.len)) - 1);
        while (ngram_len >= self.config.ngram_min) : (ngram_len -= 1) {
            const needle = ctx[ctx.len - ngram_len ..];
            const search_end = ctx.len - ngram_len;
            if (search_end < ngram_len) {
                if (ngram_len == self.config.ngram_min) break;
                continue;
            }

            var i: usize = 0;
            while (i + ngram_len <= search_end) : (i += 1) {
                if (std.mem.eql(Token, ctx[i .. i + ngram_len], needle)) {
                    const draft_start = i + ngram_len;
                    const draft_end = @min(draft_start + self.config.max_draft, ctx.len - ngram_len);
                    if (draft_end <= draft_start) {
                        if (ngram_len == self.config.ngram_min) break;
                        continue;
                    }
                    return .{
                        .tokens = ctx[draft_start..draft_end],
                        .ngram_len = ngram_len,
                    };
                }
            }

            if (ngram_len == self.config.ngram_min) break;
        }

        return .{ .tokens = &.{}, .ngram_len = 0 };
    }
};

// ── Tests ──

test "pld: find n-gram in context" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 });
    defer pld.deinit();

    // context: [1, 2, 3, 4, 5, 1, 2, 3]
    // HashMap has [1,2,3] -> continuation 4 (from pos 0-2 -> 3)
    // Chain: [2,3,4] -> 5, so draft = [4, 5, ...]
    try pld.appendTokens(&[_]Token{ 1, 2, 3, 4, 5, 1, 2, 3 });

    const result = pld.findDraft();
    try std.testing.expectEqual(@as(u32, 3), result.ngram_len);
    try std.testing.expect(result.tokens.len >= 2);
    try std.testing.expectEqual(@as(Token, 4), result.tokens[0]);
    try std.testing.expectEqual(@as(Token, 5), result.tokens[1]);
}

test "pld: no match returns empty" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 });
    defer pld.deinit();

    try pld.appendTokens(&[_]Token{ 1, 2, 3, 4, 5 });
    const result = pld.findDraft();
    try std.testing.expectEqual(@as(usize, 0), result.tokens.len);
}

test "pld: short context returns empty" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 });
    defer pld.deinit();

    try pld.appendTokens(&[_]Token{1});
    const result = pld.findDraft();
    try std.testing.expectEqual(@as(usize, 0), result.tokens.len);
}

test "pld: prefers longest ngram" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 4, .max_draft = 5 });
    defer pld.deinit();

    // context: [10, 20, 30, 40, 50, 60, 10, 20, 30, 40]
    // needle (last 4): [10, 20, 30, 40]
    // match at pos 0: continuation = 50
    try pld.appendTokens(&[_]Token{ 10, 20, 30, 40, 50, 60, 10, 20, 30, 40 });

    const result = pld.findDraft();
    try std.testing.expectEqual(@as(u32, 4), result.ngram_len); // longest match
    try std.testing.expectEqual(@as(Token, 50), result.tokens[0]);
}

// ── New HashMap-specific tests ──

test "pld: hashmap continuation frequency -- picks most frequent" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 2, .max_draft = 1 });
    defer pld.deinit();

    // Build context where [1, 2] -> 3 appears 3 times, [1, 2] -> 99 appears 1 time.
    // The HashMap should pick 3 as the most frequent continuation.
    try pld.appendTokens(&[_]Token{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 99, 1, 2 });

    const result = pld.findDraft();
    try std.testing.expectEqual(@as(u32, 2), result.ngram_len);
    try std.testing.expectEqual(@as(Token, 3), result.tokens[0]); // most frequent
}

test "pld: chain lookup extends draft beyond single match" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 2, .max_draft = 5 });
    defer pld.deinit();

    // context: [10, 20, 30, 40, 50, 10, 20]
    // [10, 20] -> 30
    // [20, 30] -> 40
    // [30, 40] -> 50
    // Tail is [10, 20]. Draft should chain: 30, 40, 50 (3 tokens).
    try pld.appendTokens(&[_]Token{ 10, 20, 30, 40, 50, 10, 20 });

    const result = pld.findDraft();
    try std.testing.expectEqual(@as(u32, 2), result.ngram_len);
    try std.testing.expect(result.tokens.len >= 3);
    try std.testing.expectEqual(@as(Token, 30), result.tokens[0]);
    try std.testing.expectEqual(@as(Token, 40), result.tokens[1]);
    try std.testing.expectEqual(@as(Token, 50), result.tokens[2]);
}

test "pld: max continuations eviction" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 2, .max_draft = 1 });
    defer pld.deinit();

    // Fill 4 distinct continuations for [1, 2], then add a 5th.
    try pld.appendTokens(&[_]Token{ 1, 2, 10 });
    try pld.appendTokens(&[_]Token{ 1, 2, 20 });
    try pld.appendTokens(&[_]Token{ 1, 2, 30 });
    try pld.appendTokens(&[_]Token{ 1, 2, 40 });
    try pld.appendTokens(&[_]Token{ 1, 2, 50 });

    // Bump 50 twice more so it's clearly the most frequent (count=3).
    try pld.appendTokens(&[_]Token{ 1, 2, 50 });
    try pld.appendTokens(&[_]Token{ 1, 2, 50 });

    // Tail is [1, 2]. Best continuation should be 50.
    try pld.appendTokens(&[_]Token{ 1, 2 });
    const result = pld.findDraft();
    try std.testing.expectEqual(@as(u32, 2), result.ngram_len);
    try std.testing.expectEqual(@as(Token, 50), result.tokens[0]);
}

test "pld: ngram_max 12 works with long repeating pattern" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 12, .max_draft = 3 });
    defer pld.deinit();

    // Create a repeating pattern of period 15 with 30 tokens total.
    // Tokens at positions 15..29 repeat positions 0..14,
    // so there are 12-gram matches.
    var ctx: [30]Token = undefined;
    for (0..30) |i| {
        ctx[i] = @intCast(@as(i32, @intCast(i % 15)) + 100);
    }
    try pld.appendTokens(&ctx);

    // Verify it doesn't crash and returns a valid result
    const result = pld.findDraft();
    _ = result;
}

test "pld: incremental appendOne updates index same as bulk appendTokens" {
    const alloc = std.testing.allocator;
    var pld = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 });
    defer pld.deinit();

    // Build the same context as the first test, but incrementally
    try pld.appendOne(1);
    try pld.appendOne(2);
    try pld.appendOne(3);
    try pld.appendOne(4);
    try pld.appendOne(5);
    try pld.appendOne(1);
    try pld.appendOne(2);
    try pld.appendOne(3);

    const result = pld.findDraft();
    try std.testing.expectEqual(@as(u32, 3), result.ngram_len);
    try std.testing.expect(result.tokens.len >= 2);
    try std.testing.expectEqual(@as(Token, 4), result.tokens[0]);
    try std.testing.expectEqual(@as(Token, 5), result.tokens[1]);
}

// ── SessionContext tests ──

test "session: cross-turn n-gram match" {
    const alloc = std.testing.allocator;
    var session = try SessionContext.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 }, 256);
    defer session.deinit();

    // Turn 1: [1, 2, 3, 4, 5]
    session.appendTokens(&[_]Token{ 1, 2, 3, 4, 5 });
    // Turn 2: [10, 11, 1, 2, 3] — the last 3 tokens match turn 1's [1,2,3]
    session.appendTokens(&[_]Token{ 10, 11, 1, 2, 3 });

    var scratch: [256]Token = undefined;
    const result = session.findDraft(&scratch);
    try std.testing.expectEqual(@as(u32, 3), result.ngram_len);
    // Draft should be [4, 5] (tokens after [1,2,3] in turn 1)
    try std.testing.expect(result.tokens.len >= 2);
    try std.testing.expectEqual(@as(Token, 4), result.tokens[0]);
    try std.testing.expectEqual(@as(Token, 5), result.tokens[1]);
}

test "session: ring buffer wraps correctly" {
    const alloc = std.testing.allocator;
    // Tiny ring: 8 tokens max
    var session = try SessionContext.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 3 }, 8);
    defer session.deinit();

    // Write 6 tokens: [1, 2, 3, 4, 5, 6]
    session.appendTokens(&[_]Token{ 1, 2, 3, 4, 5, 6 });
    try std.testing.expectEqual(@as(usize, 6), session.len());

    // Write 4 more → total 10, ring wraps → oldest 2 evicted
    // Ring should logically contain [3, 4, 5, 6, 7, 8, 9, 10]
    session.appendTokens(&[_]Token{ 7, 8, 9, 10 });
    try std.testing.expectEqual(@as(usize, 8), session.len());

    // Verify via linearize
    var scratch: [8]Token = undefined;
    const linear = session.linearize(&scratch);
    try std.testing.expectEqual(@as(usize, 8), linear.len);
    try std.testing.expectEqual(@as(Token, 3), linear[0]); // oldest surviving
    try std.testing.expectEqual(@as(Token, 10), linear[7]); // newest
}

test "session: no match returns empty" {
    const alloc = std.testing.allocator;
    var session = try SessionContext.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 }, 256);
    defer session.deinit();

    session.appendTokens(&[_]Token{ 1, 2, 3, 4, 5 });
    var scratch: [256]Token = undefined;
    const result = session.findDraft(&scratch);
    try std.testing.expectEqual(@as(usize, 0), result.tokens.len);
}

test "session: empty returns empty" {
    const alloc = std.testing.allocator;
    var session = try SessionContext.init(alloc, .{ .ngram_min = 2, .ngram_max = 3, .max_draft = 5 }, 256);
    defer session.deinit();

    var scratch: [256]Token = undefined;
    const result = session.findDraft(&scratch);
    try std.testing.expectEqual(@as(usize, 0), result.tokens.len);
}
