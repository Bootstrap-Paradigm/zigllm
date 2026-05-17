// prefix.zig — Prefix sharing strategy interface
//
// We keep this as a vtable-style interface so we can swap implementations
// without touching engine code. Future radix tree / block hash strategies
// implement the same interface.
//
// Exp 28 catalogued 6 structures (A.1 - A.6). This file starts with:
//   - NoSharing     — no auto-detection, bare seq_cp available
//   - SimpleTemplate — O(N) linear scan over pre-registered templates
//   - RadixTree     — stub. Phase 5+. Interface-compatible.
//
// The engine always calls via this interface, so adding new strategies
// is a new file + a constructor, no engine changes.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

pub const LlamaToken = c.llama_token;
pub const BackendResidencyId = c.llama_seq_id;
pub const LlamaSeqId = BackendResidencyId;

/// Match result: how many tokens of the request can be reused from the
/// source backend residency. If matched == 0, no sharing possible.
pub const PrefixMatch = struct {
    source_residency_id: BackendResidencyId, // -1 if no match
    matched_tokens: u32,
};

/// VTable for prefix sharing strategies.
///
/// Lifecycle:
///   1. `register` — called after prefilling a session, to make its KV
///      available for future lookups.
///   2. `match`    — called before prefilling a new session, to find reuse.
///   3. `release`  — called when a session is destroyed / evicted.
///
/// Strategies are free to do nothing (NoSharing) or build arbitrary
/// indices (RadixTree).
pub const PrefixSharing = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        match: *const fn (ptr: *anyopaque, tokens: []const LlamaToken) PrefixMatch,
        register: *const fn (ptr: *anyopaque, residency_id: BackendResidencyId, tokens: []const LlamaToken) anyerror!void,
        release: *const fn (ptr: *anyopaque, residency_id: BackendResidencyId) void,
        deinit: *const fn (ptr: *anyopaque) void,
    };

    pub fn match(self: PrefixSharing, tokens: []const LlamaToken) PrefixMatch {
        return self.vtable.match(self.ptr, tokens);
    }
    pub fn register(self: PrefixSharing, residency_id: BackendResidencyId, tokens: []const LlamaToken) !void {
        return self.vtable.register(self.ptr, residency_id, tokens);
    }
    pub fn release(self: PrefixSharing, residency_id: BackendResidencyId) void {
        self.vtable.release(self.ptr, residency_id);
    }
    pub fn deinit(self: PrefixSharing) void {
        self.vtable.deinit(self.ptr);
    }
};

// ============================================================
// Strategy 1: NoSharing — baseline, always reports no match.
// ============================================================
pub const NoSharing = struct {
    pub fn init(alloc: std.mem.Allocator) !*NoSharing {
        const self = try alloc.create(NoSharing);
        self.* = .{};
        return self;
    }

    pub fn sharing(self: *NoSharing) PrefixSharing {
        return .{ .ptr = self, .vtable = &.{
            .match = matchImpl,
            .register = registerImpl,
            .release = releaseImpl,
            .deinit = deinitImpl,
        } };
    }

    fn matchImpl(ptr: *anyopaque, tokens: []const LlamaToken) PrefixMatch {
        _ = ptr;
        _ = tokens;
        return .{ .source_residency_id = -1, .matched_tokens = 0 };
    }

    fn registerImpl(ptr: *anyopaque, residency_id: BackendResidencyId, tokens: []const LlamaToken) !void {
        _ = ptr;
        _ = residency_id;
        _ = tokens;
    }

    fn releaseImpl(ptr: *anyopaque, residency_id: BackendResidencyId) void {
        _ = ptr;
        _ = residency_id;
    }

    fn deinitImpl(ptr: *anyopaque) void {
        _ = ptr;
    }
};

// ============================================================
// Strategy 2: SimpleTemplate — linear scan over registered residencies.
// ============================================================
//
// This is the vLLM-style "find longest common prefix" approach but without
// block alignment — we work at token granularity because llama.cpp's KV
// cache is already cell-based.
//
// Cost: O(N_registered * L) per match. N=100 templates × 2K tokens = 200K
// token comparisons per request. Fine for dozens of templates, too slow
// for thousands.
//
// For >1000 templates, swap this out for Radix below.
pub const SimpleTemplate = struct {
    alloc: std.mem.Allocator,
    entries: std.ArrayListUnmanaged(Entry),

    const Entry = struct {
        residency_id: BackendResidencyId,
        tokens: []LlamaToken, // owned
    };

    pub fn init(alloc: std.mem.Allocator) !*SimpleTemplate {
        const self = try alloc.create(SimpleTemplate);
        self.* = .{ .alloc = alloc, .entries = .empty };
        return self;
    }

    pub fn sharing(self: *SimpleTemplate) PrefixSharing {
        return .{ .ptr = self, .vtable = &.{
            .match = matchImpl,
            .register = registerImpl,
            .release = releaseImpl,
            .deinit = deinitImpl,
        } };
    }

    fn matchImpl(ptr: *anyopaque, tokens: []const LlamaToken) PrefixMatch {
        const self: *SimpleTemplate = @ptrCast(@alignCast(ptr));
        var best = PrefixMatch{ .source_residency_id = -1, .matched_tokens = 0 };
        for (self.entries.items) |entry| {
            const n = @min(entry.tokens.len, tokens.len);
            var i: u32 = 0;
            while (i < n and entry.tokens[i] == tokens[i]) : (i += 1) {}
            if (i > best.matched_tokens and i >= 16) { // ignore tiny matches
                best = .{ .source_residency_id = entry.residency_id, .matched_tokens = i };
            }
        }
        return best;
    }

    fn registerImpl(ptr: *anyopaque, residency_id: BackendResidencyId, tokens: []const LlamaToken) !void {
        const self: *SimpleTemplate = @ptrCast(@alignCast(ptr));
        const owned = try self.alloc.dupe(LlamaToken, tokens);
        try self.entries.append(self.alloc, .{ .residency_id = residency_id, .tokens = owned });
    }

    fn releaseImpl(ptr: *anyopaque, residency_id: BackendResidencyId) void {
        const self: *SimpleTemplate = @ptrCast(@alignCast(ptr));
        var i: usize = 0;
        while (i < self.entries.items.len) : (i += 1) {
            if (self.entries.items[i].residency_id == residency_id) {
                self.alloc.free(self.entries.items[i].tokens);
                _ = self.entries.swapRemove(i);
                return;
            }
        }
    }

    fn deinitImpl(ptr: *anyopaque) void {
        const self: *SimpleTemplate = @ptrCast(@alignCast(ptr));
        for (self.entries.items) |entry| self.alloc.free(entry.tokens);
        self.entries.deinit(self.alloc);
        self.alloc.destroy(self);
    }
};

// ============================================================
// Strategy 3: RadixTree — STUB, interface-compatible. Phase 5+.
// ============================================================
//
// Radix tree of token sequences, SGLang-style.
// Not implemented in this POC but the interface is here so we can
// drop in a real implementation without touching engine code.
//
// When we do build this: exp 28 appendix A.3 has the design.
// Estimated ~1200 lines Zig including lifecycle / spill integration.
pub const RadixTree = struct {
    alloc: std.mem.Allocator,
    // TODO: root node, hash -> node lookup, LRU list, ...

    pub fn init(alloc: std.mem.Allocator) !*RadixTree {
        const self = try alloc.create(RadixTree);
        self.* = .{ .alloc = alloc };
        return self;
    }

    pub fn sharing(self: *RadixTree) PrefixSharing {
        return .{ .ptr = self, .vtable = &.{
            .match = matchImpl,
            .register = registerImpl,
            .release = releaseImpl,
            .deinit = deinitImpl,
        } };
    }

    fn matchImpl(ptr: *anyopaque, tokens: []const LlamaToken) PrefixMatch {
        _ = ptr;
        _ = tokens;
        // TODO: walk tree, return longest match
        return .{ .source_residency_id = -1, .matched_tokens = 0 };
    }

    fn registerImpl(ptr: *anyopaque, residency_id: BackendResidencyId, tokens: []const LlamaToken) !void {
        _ = ptr;
        _ = residency_id;
        _ = tokens;
        // TODO: insert tokens into tree, possibly splitting a node
    }

    fn releaseImpl(ptr: *anyopaque, residency_id: BackendResidencyId) void {
        _ = ptr;
        _ = residency_id;
        // TODO: walk tree, decrement refcounts, LRU-evict empty nodes
    }

    fn deinitImpl(ptr: *anyopaque) void {
        const self: *RadixTree = @ptrCast(@alignCast(ptr));
        self.alloc.destroy(self);
    }
};

// ============================================================
// Tests
// ============================================================
test "NoSharing always returns no match" {
    const alloc = std.testing.allocator;
    const no = try NoSharing.init(alloc);
    defer no.sharing().deinit();

    const sharing_api = no.sharing();
    const toks = [_]LlamaToken{ 1, 2, 3 };
    const m = sharing_api.match(&toks);
    try std.testing.expectEqual(@as(i32, -1), m.source_residency_id);
    try std.testing.expectEqual(@as(u32, 0), m.matched_tokens);
}

test "SimpleTemplate finds longest common prefix >= 16 tokens" {
    const alloc = std.testing.allocator;
    const st = try SimpleTemplate.init(alloc);
    defer st.sharing().deinit();

    // Register a 20-token sequence
    const template = [_]LlamaToken{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200 };
    try st.sharing().register(0, &template);

    // Request that shares first 18 tokens
    const request = [_]LlamaToken{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 999, 999 };
    const m = st.sharing().match(&request);
    try std.testing.expectEqual(@as(i32, 0), m.source_residency_id);
    try std.testing.expectEqual(@as(u32, 18), m.matched_tokens);

    // Too-short match (< 16) should be ignored
    const short = [_]LlamaToken{ 10, 20, 30, 40, 999 };
    const m2 = st.sharing().match(&short);
    try std.testing.expectEqual(@as(i32, -1), m2.source_residency_id);
}
