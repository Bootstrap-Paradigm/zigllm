// template_cache.zig — Persistent prefix cache for system prompts.
//
// Saves prefilled system prompt KV to disk (once), loads on restart via
// llama_state_seq_load_file. New sessions with matching prefix skip
// prefill by using seq_cp from the template seq currently owned by the cache.
//
// Lifecycle:
//   1. register(system_prompt_text) → hash → check disk → load or prefill+save
//   2. match(tokens) → find longest matching template → return (seq_id, matched_len)
//   3. Scheduler uses seq_cp from template seq, only prefills the suffix
//
// Template seqs occupy reserved seq_ids (0..MAX_TEMPLATES-1) while
// active. The cache still uses LRU on runtime-registered entries, but
// it consults the retention ledger before evicting anything that has
// an in-flight consumer.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const prefix_retention_mod = @import("prefix_retention.zig");

// 8 slots × 2048 tokens = 16k KV tokens worst case. Needs n_ctx >= 16k
// for realistic RAG workloads. Historical value was 4 — bumping to 8
// trades KV memory for prefix-cache hit rate on multi-doc deployments.
pub const MAX_TEMPLATES = 8;

pub const TemplateEntry = struct {
    active: bool,
    hash: u64,
    seq_id: c.llama_seq_id, // reserved slot owned by the cache while active
    tokens: []c.llama_token, // slice into token_arena
    n_tokens: u32,
    cache_path: [256]u8,
    cache_path_len: u32,
    // LRU bookkeeping: last_used_tick is bumped on match() hit and on
    // registerFromSeq(). Eviction picks the slot with the smallest tick.
    last_used_tick: u64,
};

pub const MatchResult = struct {
    template_seq: c.llama_seq_id,
    matched_tokens: u32,
};

pub const Stats = struct {
    active_templates: u32,
    max_templates: u32,
    tokens_per_template: u32,
    match_hits: u64,
    match_misses: u64,
    load_hits: u64,
    load_misses: u64,
    saves: u64,
    evictions: u64,
    stale_deletes: u64,
};

pub const TemplateCache = struct {
    allocator: std.mem.Allocator,
    engine: *engine_mod.Engine,
    entries: [MAX_TEMPLATES]TemplateEntry,
    n_active: u32,
    cache_dir: []const u8,
    // Pre-allocated token arena for template tokens
    token_arena: []c.llama_token,
    // Pre-allocated scratch buffer used when loading seq state from disk.
    // Sized to the configured template token budget so we do not bake in
    // any hard-coded token count assumption.
    load_tokens_buf: []c.llama_token,
    tokens_per_template: u32,
    // Monotonic tick for LRU ordering. Bumped on each register / match.
    lru_tick: u64,
    // Optional real refcount ledger. When present, LRU eviction must skip
    // template seqs currently retained by in-flight requests.
    retention: ?*prefix_retention_mod.RetainLedger = null,
    match_hits: u64 = 0,
    match_misses: u64 = 0,
    load_hits: u64 = 0,
    load_misses: u64 = 0,
    saves: u64 = 0,
    evictions: u64 = 0,
    stale_deletes: u64 = 0,

    pub fn init(
        alloc: std.mem.Allocator,
        engine: *engine_mod.Engine,
        cache_dir: []const u8,
        tokens_per_template: u32,
    ) !TemplateCache {
        const arena = try alloc.alloc(c.llama_token, MAX_TEMPLATES * tokens_per_template);
        errdefer alloc.free(arena);
        const load_tokens_buf = try alloc.alloc(c.llama_token, tokens_per_template);
        errdefer alloc.free(load_tokens_buf);

        // Create cache dir eagerly. If prefix cache is explicitly enabled,
        // directory creation failures should fail startup instead of silently
        // degrading into "requested but not actually active".
        try std.fs.cwd().makePath(cache_dir);

        var entries: [MAX_TEMPLATES]TemplateEntry = undefined;
        for (&entries) |*e| e.active = false;

        return .{
            .allocator = alloc,
            .engine = engine,
            .entries = entries,
            .n_active = 0,
            .cache_dir = cache_dir,
            .token_arena = arena,
            .load_tokens_buf = load_tokens_buf,
            .tokens_per_template = tokens_per_template,
            .lru_tick = 0,
            .retention = null,
            .match_hits = 0,
            .match_misses = 0,
            .load_hits = 0,
            .load_misses = 0,
            .saves = 0,
            .evictions = 0,
            .stale_deletes = 0,
        };
    }

    pub fn deinit(self: *TemplateCache, alloc: std.mem.Allocator) void {
        _ = alloc;
        self.allocator.free(self.load_tokens_buf);
        self.allocator.free(self.token_arena);
    }

    /// Register a system prompt as a template. If already cached on disk,
    /// loads it. Otherwise, prefills and saves.
    ///
    /// `prompt_text` is the raw system prompt string (before chat template).
    /// `prompt_tokens` is the tokenized version (after chat template).
    ///
    /// The template gets a reserved seq_id (0..MAX_TEMPLATES-1) while
    /// active. Runtime-registered entries still participate in LRU
    /// eviction, but only after consulting the retention ledger.
    pub fn register(
        self: *TemplateCache,
        prompt_tokens: []const c.llama_token,
    ) !u32 {
        if (self.n_active >= MAX_TEMPLATES) return error.TooManyTemplates;
        if (prompt_tokens.len > self.tokens_per_template) return error.TemplateTooLong;

        const idx = findFirstInactiveSlot(self.entries[0..MAX_TEMPLATES]) orelse
            return error.TooManyTemplates;
        const entry = &self.entries[idx];

        // Hash the tokens for cache key
        const hash = hashTokens(prompt_tokens);

        // Build cache file path
        var path_buf: [256]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "{s}/tmpl_{x}.bin", .{
            self.cache_dir, hash,
        }) catch return error.PathTooLong;

        // Copy tokens into arena
        const arena_start = idx * self.tokens_per_template;
        const arena_slice = self.token_arena[arena_start .. arena_start + prompt_tokens.len];
        @memcpy(arena_slice, prompt_tokens);

        // Reserved seq_id for this template
        const seq_id: c.llama_seq_id = @intCast(idx);

        // Try to load from disk first
        const loaded = self.tryLoadFromDisk(seq_id, path, prompt_tokens);

        if (!loaded) {
            // Cold path: prefill from scratch, then save to disk
            try self.engine.prefill(seq_id, prompt_tokens, 0);

            // Save to disk for next startup
            self.saveToDisk(seq_id, path, prompt_tokens);
        }

        self.lru_tick += 1;
        entry.* = .{
            .active = true,
            .hash = hash,
            .seq_id = seq_id,
            .tokens = arena_slice,
            .n_tokens = @intCast(prompt_tokens.len),
            .cache_path = undefined,
            .cache_path_len = @intCast(path.len),
            .last_used_tick = self.lru_tick,
        };
        @memcpy(entry.cache_path[0..path.len], path);

        self.n_active += 1;
        return idx;
    }

    /// Register a prompt whose KV is ALREADY prefilled on `src_seq` (a
    /// request's working seq). We don't re-prefill — just seq_cp the KV
    /// into a pinned template slot. Much cheaper than `register()` which
    /// does a full forward from scratch.
    ///
    /// When no slot is free, evict the LRU template (cheapest option
    /// besides doing nothing — picks the slot that hasn't been matched in
    /// the longest time).
    ///
    /// Caller must hold the request's src_seq KV through this call. The
    /// copy happens immediately via `llama_memory_seq_cp`.
    pub fn registerFromSeq(
        self: *TemplateCache,
        src_seq: c.llama_seq_id,
        prompt_tokens: []const c.llama_token,
    ) !u32 {
        if (prompt_tokens.len > self.tokens_per_template) return error.TemplateTooLong;

        const hash = hashTokens(prompt_tokens);
        // Dedup: if a template with this hash is already registered, touch its
        // LRU and return. Otherwise the server registers the same system
        // prompt on every request.
        for (self.entries[0..MAX_TEMPLATES], 0..) |*e, i| {
            if (e.active and e.hash == hash and e.n_tokens == prompt_tokens.len) {
                self.lru_tick += 1;
                e.last_used_tick = self.lru_tick;
                return @intCast(i);
            }
        }

        // Prefer any genuinely free slot first. Only evict when the cache
        // is actually full, and then only among unretained active entries.
        var target_idx = findFirstInactiveSlot(self.entries[0..MAX_TEMPLATES]);
        if (target_idx == null) {
            target_idx = pickEvictionCandidate(self.entries[0..MAX_TEMPLATES], self.retention) orelse
                return error.NoSlot;
            const old_seq = self.entries[target_idx.?].seq_id;
            _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), old_seq, 0, -1);
            self.n_active -= 1;
            self.evictions += 1;
        }

        const idx = target_idx.?;
        const entry = &self.entries[idx];
        const seq_id: c.llama_seq_id = @intCast(idx);

        // Copy tokens into arena slot
        const arena_start = idx * self.tokens_per_template;
        const arena_slice = self.token_arena[arena_start .. arena_start + prompt_tokens.len];
        @memcpy(arena_slice, prompt_tokens);

        // seq_cp KV from src_seq to the template's reserved seq.
        // p1 = -1 means "all positions" per engine.zig:587 convention.
        _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), seq_id, 0, -1);
        c.llama_memory_seq_cp(c.llama_get_memory(self.engine.ctx), src_seq, seq_id, 0, -1);

        self.lru_tick += 1;
        entry.* = .{
            .active = true,
            .hash = hash,
            .seq_id = seq_id,
            .tokens = arena_slice,
            .n_tokens = @intCast(prompt_tokens.len),
            .cache_path = undefined,
            .cache_path_len = 0, // no disk persistence for runtime-registered templates
            .last_used_tick = self.lru_tick,
        };

        self.n_active += 1;
        return idx;
    }

    /// Find the longest matching template for a token sequence.
    /// Returns null if no template matches >= 16 tokens.
    /// On hit, bumps the matched entry's LRU tick so it survives eviction.
    pub fn match(self: *TemplateCache, tokens: []const c.llama_token) ?MatchResult {
        var best: ?MatchResult = null;
        var best_len: u32 = 0;
        var best_idx: u32 = MAX_TEMPLATES;

        // Scan ALL slots, not just [0..n_active]: with LRU eviction,
        // active slots are not contiguous.
        for (self.entries[0..MAX_TEMPLATES], 0..) |*entry, i| {
            if (!entry.active) continue;
            const n = @min(entry.n_tokens, @as(u32, @intCast(tokens.len)));
            var matched: u32 = 0;
            while (matched < n and entry.tokens[matched] == tokens[matched]) : (matched += 1) {}

            if (matched >= 16 and matched > best_len) { // min 16 tokens to be worth it
                best_len = matched;
                best_idx = @intCast(i);
                best = .{
                    .template_seq = entry.seq_id,
                    .matched_tokens = matched,
                };
            }
        }
        if (best_idx < MAX_TEMPLATES) {
            self.lru_tick += 1;
            self.entries[best_idx].last_used_tick = self.lru_tick;
            self.match_hits += 1;
        } else {
            self.match_misses += 1;
        }
        return best;
    }

    /// Check if a seq_id is currently owned by the template cache.
    pub fn isPinned(self: *const TemplateCache, seq_id: c.llama_seq_id) bool {
        return self.ownsSeqId(seq_id);
    }

    /// True when the cache currently owns this reserved template seq slot.
    /// This is stricter than "seq_id is in range": it checks the active
    /// entry record, so holes created by LRU eviction do not count as owned.
    pub fn ownsSeqId(self: *const TemplateCache, seq_id: c.llama_seq_id) bool {
        return findEntryIndexBySeqId(self.entries[0..MAX_TEMPLATES], seq_id) != null;
    }

    pub fn stats(self: *const TemplateCache) Stats {
        return .{
            .active_templates = self.n_active,
            .max_templates = MAX_TEMPLATES,
            .tokens_per_template = self.tokens_per_template,
            .match_hits = self.match_hits,
            .match_misses = self.match_misses,
            .load_hits = self.load_hits,
            .load_misses = self.load_misses,
            .saves = self.saves,
            .evictions = self.evictions,
            .stale_deletes = self.stale_deletes,
        };
    }

    // ---- Internal ----

    fn pickRegistrationSlot(self: *const TemplateCache) ?u32 {
        for (self.entries[0..MAX_TEMPLATES], 0..) |entry, i| {
            if (!entry.active) return @intCast(i);
        }
        return self.pickEvictionSlot();
    }

    fn pickEvictionSlot(self: *const TemplateCache) ?u32 {
        var min_tick: u64 = std.math.maxInt(u64);
        var target_idx: ?u32 = null;
        for (self.entries[0..MAX_TEMPLATES], 0..) |entry, i| {
            if (!entry.active) continue;
            if (self.retention) |ledger| {
                if (ledger.isRetained(entry.seq_id)) continue;
            }
            if (entry.last_used_tick < min_tick) {
                min_tick = entry.last_used_tick;
                target_idx = @intCast(i);
            }
        }
        return target_idx;
    }

    fn tryLoadFromDisk(
        self: *TemplateCache,
        seq_id: c.llama_seq_id,
        path: []const u8,
        expected_tokens: []const c.llama_token,
    ) bool {
        // Need null-terminated path for C API
        var path_z: [256]u8 = undefined;
        @memcpy(path_z[0..path.len], path);
        path_z[path.len] = 0;

        var tokens_out = self.load_tokens_buf;
        var n_out: usize = 0;

        const n = c.llama_state_seq_load_file(
            self.engine.ctx,
            @ptrCast(&path_z),
            seq_id,
            tokens_out.ptr,
            tokens_out.len,
            &n_out,
        );

        if (n == 0) {
            self.load_misses += 1;
            return false; // file doesn't exist or load failed
        }

        // Verify loaded tokens match expected (cache invalidation)
        if (n_out != expected_tokens.len) {
            // Mismatch — stale cache. Delete and re-prefill.
            std.fs.cwd().deleteFile(path) catch {};
            _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), seq_id, -1, -1);
            self.load_misses += 1;
            self.stale_deletes += 1;
            return false;
        }

        for (tokens_out[0..n_out], expected_tokens) |got, expected| {
            if (got != expected) {
                std.fs.cwd().deleteFile(path) catch {};
                _ = c.llama_memory_seq_rm(c.llama_get_memory(self.engine.ctx), seq_id, -1, -1);
                self.load_misses += 1;
                self.stale_deletes += 1;
                return false;
            }
        }

        self.load_hits += 1;
        return true; // loaded successfully, KV is in llama ctx for seq_id
    }

    fn saveToDisk(
        self: *TemplateCache,
        seq_id: c.llama_seq_id,
        path: []const u8,
        tokens: []const c.llama_token,
    ) void {
        var path_z: [256]u8 = undefined;
        @memcpy(path_z[0..path.len], path);
        path_z[path.len] = 0;

        const n = c.llama_state_seq_save_file(
            self.engine.ctx,
            @ptrCast(&path_z),
            seq_id,
            tokens.ptr,
            tokens.len,
        );
        if (n != 0) self.saves += 1;
    }

    fn hashTokens(tokens: []const c.llama_token) u64 {
        var h: u64 = 14695981039346656037; // FNV-1a offset basis
        for (tokens) |tok| {
            const bytes = std.mem.asBytes(&tok);
            for (bytes) |b| {
                h ^= b;
                h *%= 1099511628211; // FNV prime
            }
        }
        return h;
    }

    fn findFirstInactiveSlot(entries: []const TemplateEntry) ?u32 {
        for (entries, 0..) |entry, i| {
            if (!entry.active) return @intCast(i);
        }
        return null;
    }

    fn pickEvictionCandidate(
        entries: []const TemplateEntry,
        retention: ?*prefix_retention_mod.RetainLedger,
    ) ?u32 {
        var min_tick: u64 = std.math.maxInt(u64);
        var best_idx: ?u32 = null;
        for (entries, 0..) |entry, i| {
            if (!entry.active) continue;
            if (retention) |ledger| {
                if (ledger.isRetained(entry.seq_id)) continue;
            }
            if (entry.last_used_tick < min_tick) {
                min_tick = entry.last_used_tick;
                best_idx = @intCast(i);
            }
        }
        return best_idx;
    }

    fn findEntryIndexBySeqId(entries: []const TemplateEntry, seq_id: c.llama_seq_id) ?u32 {
        if (seq_id < 0) return null;
        for (entries, 0..) |entry, i| {
            if (entry.active and entry.seq_id == seq_id) return @intCast(i);
        }
        return null;
    }
};

fn activeEntry(seq_id: c.llama_seq_id, tick: u64) TemplateEntry {
    const empty_tokens = &[_]c.llama_token{};
    return .{
        .active = true,
        .hash = 0,
        .seq_id = seq_id,
        .tokens = empty_tokens[0..],
        .n_tokens = 0,
        .cache_path = undefined,
        .cache_path_len = 0,
        .last_used_tick = tick,
    };
}

test "template cache helper: first inactive slot is found by holes, not count" {
    var entries: [MAX_TEMPLATES]TemplateEntry = undefined;
    for (&entries) |*e| e.active = false;
    entries[0] = activeEntry(0, 10);
    entries[2] = activeEntry(2, 20);

    try std.testing.expectEqual(@as(?u32, 1), TemplateCache.findFirstInactiveSlot(entries[0..]));
}

test "template cache helper: eviction skips retained entries and picks oldest unretained" {
    const allocator = std.testing.allocator;
    var ledger = prefix_retention_mod.RetainLedger.init(allocator);
    defer ledger.deinit();

    var retained_guard = try ledger.acquire(1);
    defer retained_guard.release();

    var entries: [MAX_TEMPLATES]TemplateEntry = undefined;
    for (&entries) |*e| e.active = false;
    entries[0] = activeEntry(1, 5);
    entries[1] = activeEntry(2, 3);
    entries[2] = activeEntry(3, 7);

    try std.testing.expectEqual(
        @as(?u32, 1),
        TemplateCache.pickEvictionCandidate(entries[0..3], &ledger),
    );
}

test "template cache helper: eviction returns null when all active entries are retained" {
    const allocator = std.testing.allocator;
    var ledger = prefix_retention_mod.RetainLedger.init(allocator);
    defer ledger.deinit();

    var guards: [3]prefix_retention_mod.RetainGuard = undefined;
    guards[0] = try ledger.acquire(10);
    guards[1] = try ledger.acquire(11);
    guards[2] = try ledger.acquire(12);
    defer {
        for (&guards) |*g| g.release();
    }

    var entries: [MAX_TEMPLATES]TemplateEntry = undefined;
    for (&entries) |*e| e.active = false;
    entries[0] = activeEntry(10, 1);
    entries[1] = activeEntry(11, 2);
    entries[2] = activeEntry(12, 3);

    try std.testing.expectEqual(
        @as(?u32, null),
        TemplateCache.pickEvictionCandidate(entries[0..3], &ledger),
    );
}
