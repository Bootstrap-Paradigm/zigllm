const std = @import("std");

pub const MAX_SUPPORTED_TOP_K: usize = 16;

pub const Config = struct {
    lane: []const u8,
    top_k: u32,
    sorted: bool,
    uses_gather: bool,
    uses_scatter: bool,
    ordinary_import_ok: bool,
    historical_workaround_exists: bool,

    pub fn validate(self: Config) !void {
        if (self.top_k == 0) return error.InvalidTopK;
        if (self.top_k > MAX_SUPPORTED_TOP_K) return error.TopKTooLargeForBoundedShim;
        if (!self.historical_workaround_exists) return error.RouteHasNoBoundedWorkaround;
    }

    pub fn validateForExperts(self: Config, num_experts: usize) !void {
        try self.validate();
        if (num_experts == 0) return error.InvalidExpertCount;
        if (self.top_k > num_experts) return error.InvalidTopK;
    }
};

pub const RouteEntry = struct {
    token_index: u32,
    expert_id: u32,
    rank: u32,
    logit: f32,
    weight: f32,
};

pub const PermutationPlan = struct {
    entries: []RouteEntry,
    expert_offsets: []u32,
    token_count: u32,
    expert_count: u32,
    top_k: u32,

    pub fn deinit(self: *PermutationPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.entries);
        allocator.free(self.expert_offsets);
        self.* = undefined;
    }

    pub fn entriesForExpert(self: PermutationPlan, expert_id: u32) []const RouteEntry {
        std.debug.assert(expert_id < self.expert_count);
        const start = self.expert_offsets[expert_id];
        const end = self.expert_offsets[expert_id + 1];
        return self.entries[start..end];
    }

    pub fn maxEntriesPerExpert(self: PermutationPlan) u32 {
        var max_count: u32 = 0;
        for (0..self.expert_count) |expert_idx| {
            const start = self.expert_offsets[expert_idx];
            const end = self.expert_offsets[expert_idx + 1];
            const count = end - start;
            if (count > max_count) max_count = count;
        }
        return max_count;
    }

    pub fn totalEntries(self: PermutationPlan) usize {
        return self.entries.len;
    }

    pub fn toDispatchArrays(self: PermutationPlan, allocator: std.mem.Allocator) !DispatchArrays {
        var token_indices = try allocator.alloc(u32, self.entries.len);
        errdefer allocator.free(token_indices);
        var expert_ids = try allocator.alloc(u32, self.entries.len);
        errdefer allocator.free(expert_ids);
        var ranks = try allocator.alloc(u32, self.entries.len);
        errdefer allocator.free(ranks);
        var weights = try allocator.alloc(f32, self.entries.len);
        errdefer allocator.free(weights);
        var logits = try allocator.alloc(f32, self.entries.len);
        errdefer allocator.free(logits);
        const expert_offsets = try allocator.alloc(u32, self.expert_offsets.len);
        errdefer allocator.free(expert_offsets);

        @memcpy(expert_offsets, self.expert_offsets);
        for (self.entries, 0..) |entry, i| {
            token_indices[i] = entry.token_index;
            expert_ids[i] = entry.expert_id;
            ranks[i] = entry.rank;
            weights[i] = entry.weight;
            logits[i] = entry.logit;
        }

        return .{
            .token_indices = token_indices,
            .expert_ids = expert_ids,
            .ranks = ranks,
            .weights = weights,
            .logits = logits,
            .expert_offsets = expert_offsets,
        };
    }
};

pub const DispatchArrays = struct {
    token_indices: []u32,
    expert_ids: []u32,
    ranks: []u32,
    weights: []f32,
    logits: []f32,
    expert_offsets: []u32,

    pub fn deinit(self: *DispatchArrays, allocator: std.mem.Allocator) void {
        allocator.free(self.token_indices);
        allocator.free(self.expert_ids);
        allocator.free(self.ranks);
        allocator.free(self.weights);
        allocator.free(self.logits);
        allocator.free(self.expert_offsets);
        self.* = undefined;
    }
};

pub const BorrowedDispatchArrays = struct {
    token_indices: []u32,
    expert_ids: []u32,
    ranks: []u32,
    weights: []f32,
    logits: []f32,
    expert_offsets: []u32,
};

pub const DispatchBuild = struct {
    plan: BorrowedPermutationPlan,
    arrays: BorrowedDispatchArrays,
};

pub const BorrowedPermutationPlan = struct {
    entries: []RouteEntry,
    expert_offsets: []u32,
    token_count: u32,
    expert_count: u32,
    top_k: u32,

    pub fn entriesForExpert(self: BorrowedPermutationPlan, expert_id: u32) []const RouteEntry {
        std.debug.assert(expert_id < self.expert_count);
        const start = self.expert_offsets[expert_id];
        const end = self.expert_offsets[expert_id + 1];
        return self.entries[start..end];
    }

    pub fn maxEntriesPerExpert(self: BorrowedPermutationPlan) u32 {
        var max_count: u32 = 0;
        for (0..self.expert_count) |expert_idx| {
            const start = self.expert_offsets[expert_idx];
            const end = self.expert_offsets[expert_idx + 1];
            const count = end - start;
            if (count > max_count) max_count = count;
        }
        return max_count;
    }

    pub fn totalEntries(self: BorrowedPermutationPlan) usize {
        return self.entries.len;
    }

    pub fn toBorrowedDispatchArrays(self: BorrowedPermutationPlan, workspace: *Workspace) !BorrowedDispatchArrays {
        if (self.entries.len > workspace.max_entries) return error.WorkspaceTooSmall;
        if (self.expert_offsets.len > workspace.expert_offsets.len) return error.WorkspaceTooSmall;

        const token_indices = workspace.token_indices[0..self.entries.len];
        const expert_ids = workspace.expert_ids[0..self.entries.len];
        const ranks = workspace.ranks[0..self.entries.len];
        const weights = workspace.weights[0..self.entries.len];
        const logits = workspace.logits[0..self.entries.len];
        const expert_offsets = workspace.expert_offsets[0..self.expert_offsets.len];

        if (expert_offsets.ptr != self.expert_offsets.ptr) {
            @memcpy(expert_offsets, self.expert_offsets);
        }
        for (self.entries, 0..) |entry, i| {
            token_indices[i] = entry.token_index;
            expert_ids[i] = entry.expert_id;
            ranks[i] = entry.rank;
            weights[i] = entry.weight;
            logits[i] = entry.logit;
        }

        return .{
            .token_indices = token_indices,
            .expert_ids = expert_ids,
            .ranks = ranks,
            .weights = weights,
            .logits = logits,
            .expert_offsets = expert_offsets,
        };
    }
};

pub const Workspace = struct {
    allocator: std.mem.Allocator,
    max_tokens: usize,
    max_experts: usize,
    max_top_k: usize,
    max_entries: usize,

    raw_entries: []RouteEntry,
    grouped_entries: []RouteEntry,
    expert_counts: []u32,
    expert_offsets: []u32,
    cursor: []u32,

    token_indices: []u32,
    expert_ids: []u32,
    ranks: []u32,
    weights: []f32,
    logits: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        max_tokens: usize,
        max_experts: usize,
        max_top_k: usize,
    ) !Workspace {
        if (max_top_k == 0 or max_top_k > MAX_SUPPORTED_TOP_K) return error.TopKTooLargeForBoundedShim;
        if (max_tokens == 0) return error.InvalidTokenCount;
        if (max_experts == 0) return error.InvalidExpertCount;

        const max_entries = max_tokens * max_top_k;

        const raw_entries = try allocator.alloc(RouteEntry, max_entries);
        errdefer allocator.free(raw_entries);
        const grouped_entries = try allocator.alloc(RouteEntry, max_entries);
        errdefer allocator.free(grouped_entries);
        const expert_counts = try allocator.alloc(u32, max_experts);
        errdefer allocator.free(expert_counts);
        const expert_offsets = try allocator.alloc(u32, max_experts + 1);
        errdefer allocator.free(expert_offsets);
        const cursor = try allocator.alloc(u32, max_experts);
        errdefer allocator.free(cursor);

        const token_indices = try allocator.alloc(u32, max_entries);
        errdefer allocator.free(token_indices);
        const expert_ids = try allocator.alloc(u32, max_entries);
        errdefer allocator.free(expert_ids);
        const ranks = try allocator.alloc(u32, max_entries);
        errdefer allocator.free(ranks);
        const weights = try allocator.alloc(f32, max_entries);
        errdefer allocator.free(weights);
        const logits = try allocator.alloc(f32, max_entries);
        errdefer allocator.free(logits);

        return .{
            .allocator = allocator,
            .max_tokens = max_tokens,
            .max_experts = max_experts,
            .max_top_k = max_top_k,
            .max_entries = max_entries,
            .raw_entries = raw_entries,
            .grouped_entries = grouped_entries,
            .expert_counts = expert_counts,
            .expert_offsets = expert_offsets,
            .cursor = cursor,
            .token_indices = token_indices,
            .expert_ids = expert_ids,
            .ranks = ranks,
            .weights = weights,
            .logits = logits,
        };
    }

    pub fn deinit(self: *Workspace) void {
        self.allocator.free(self.raw_entries);
        self.allocator.free(self.grouped_entries);
        self.allocator.free(self.expert_counts);
        self.allocator.free(self.expert_offsets);
        self.allocator.free(self.cursor);
        self.allocator.free(self.token_indices);
        self.allocator.free(self.expert_ids);
        self.allocator.free(self.ranks);
        self.allocator.free(self.weights);
        self.allocator.free(self.logits);
        self.* = undefined;
    }

    pub fn ensureCapacity(self: Workspace, token_count: usize, num_experts: usize, top_k: usize) !void {
        if (token_count > self.max_tokens) return error.WorkspaceTooSmall;
        if (num_experts > self.max_experts) return error.WorkspaceTooSmall;
        if (top_k > self.max_top_k) return error.WorkspaceTooSmall;
        if (token_count * top_k > self.max_entries) return error.WorkspaceTooSmall;
    }
};

pub const BoundedRuntime = struct {
    shim: HostShim,
    workspace: Workspace,

    pub fn init(
        allocator: std.mem.Allocator,
        config: Config,
        max_tokens: usize,
        max_experts: usize,
    ) !BoundedRuntime {
        return .{
            .shim = try HostShim.init(allocator, config),
            .workspace = try Workspace.init(allocator, max_tokens, max_experts, config.top_k),
        };
    }

    pub fn deinit(self: *BoundedRuntime) void {
        self.workspace.deinit();
        self.* = undefined;
    }

    pub fn buildPermutationPlan(
        self: *BoundedRuntime,
        token_count: usize,
        num_experts: usize,
        logits: []const f32,
    ) !BorrowedPermutationPlan {
        return try self.shim.buildPermutationPlanInto(&self.workspace, token_count, num_experts, logits);
    }

    pub fn buildDispatchArrays(
        self: *BoundedRuntime,
        plan: BorrowedPermutationPlan,
    ) !BorrowedDispatchArrays {
        return try plan.toBorrowedDispatchArrays(&self.workspace);
    }

    pub fn buildDispatch(
        self: *BoundedRuntime,
        token_count: usize,
        num_experts: usize,
        logits: []const f32,
    ) !DispatchBuild {
        const plan = try self.buildPermutationPlan(token_count, num_experts, logits);
        const arrays = try self.buildDispatchArrays(plan);
        return .{
            .plan = plan,
            .arrays = arrays,
        };
    }
};

pub const HostShim = struct {
    allocator: std.mem.Allocator,
    config: Config,

    pub fn init(allocator: std.mem.Allocator, config: Config) !HostShim {
        try config.validate();
        return .{
            .allocator = allocator,
            .config = config,
        };
    }

    /// Build the bounded router object that the current named frontier lane still needs:
    /// token x expert logits -> topk -> normalized weights -> grouped-by-expert plan.
    ///
    /// logits must be row-major [token][expert].
    pub fn buildPermutationPlan(
        self: HostShim,
        token_count: usize,
        num_experts: usize,
        logits: []const f32,
    ) !PermutationPlan {
        try self.config.validateForExperts(num_experts);
        if (logits.len != token_count * num_experts) return error.InvalidLogitsLength;

        const k: usize = self.config.top_k;
        const raw_len = token_count * k;
        const raw_entries = try self.allocator.alloc(RouteEntry, raw_len);
        defer self.allocator.free(raw_entries);

        try selectAndNormalizeEntries(self.config, token_count, num_experts, logits, raw_entries);

        const expert_counts = try self.allocator.alloc(u32, num_experts);
        defer self.allocator.free(expert_counts);

        const expert_offsets = try self.allocator.alloc(u32, num_experts + 1);
        errdefer self.allocator.free(expert_offsets);
        try countAndPrefixExpertEntries(raw_entries, expert_counts, expert_offsets);

        const grouped_entries = try self.allocator.alloc(RouteEntry, raw_len);
        errdefer self.allocator.free(grouped_entries);

        const cursor = try self.allocator.alloc(u32, num_experts);
        defer self.allocator.free(cursor);
        try groupEntriesByExpert(raw_entries, expert_offsets, cursor, grouped_entries);

        return .{
            .entries = grouped_entries,
            .expert_offsets = expert_offsets,
            .token_count = @intCast(token_count),
            .expert_count = @intCast(num_experts),
            .top_k = self.config.top_k,
        };
    }

    pub fn buildPermutationPlanInto(
        self: HostShim,
        workspace: *Workspace,
        token_count: usize,
        num_experts: usize,
        logits: []const f32,
    ) !BorrowedPermutationPlan {
        try self.config.validateForExperts(num_experts);
        try workspace.ensureCapacity(token_count, num_experts, self.config.top_k);
        if (logits.len != token_count * num_experts) return error.InvalidLogitsLength;

        const k: usize = self.config.top_k;
        const raw_len = token_count * k;
        const raw_entries = workspace.raw_entries[0..raw_len];
        const grouped_entries = workspace.grouped_entries[0..raw_len];
        const expert_counts = workspace.expert_counts[0..num_experts];
        const expert_offsets = workspace.expert_offsets[0 .. num_experts + 1];
        const cursor = workspace.cursor[0..num_experts];

        try selectAndNormalizeEntries(self.config, token_count, num_experts, logits, raw_entries);
        try countAndPrefixExpertEntries(raw_entries, expert_counts, expert_offsets);
        try groupEntriesByExpert(raw_entries, expert_offsets, cursor, grouped_entries);

        return .{
            .entries = grouped_entries,
            .expert_offsets = expert_offsets,
            .token_count = @intCast(token_count),
            .expert_count = @intCast(num_experts),
            .top_k = self.config.top_k,
        };
    }
};

pub fn selectAndNormalizeEntries(
    config: Config,
    token_count: usize,
    num_experts: usize,
    logits: []const f32,
    raw_entries: []RouteEntry,
) !void {
    try config.validateForExperts(num_experts);
    if (logits.len != token_count * num_experts) return error.InvalidLogitsLength;

    const k: usize = config.top_k;
    const raw_len = token_count * k;
    if (raw_entries.len < raw_len) return error.RawEntriesTooSmall;

    for (0..token_count) |token_idx| {
        const row = logits[token_idx * num_experts .. (token_idx + 1) * num_experts];

        var selected_experts: [MAX_SUPPORTED_TOP_K]u32 = undefined;
        var selected_logits: [MAX_SUPPORTED_TOP_K]f32 = undefined;
        selectTopK(config, row, &selected_experts, &selected_logits);
        writeNormalizedEntriesForToken(token_idx, selected_experts[0..k], selected_logits[0..k], raw_entries[token_idx * k .. token_idx * k + k]);
    }
}

pub fn selectCandidateRows(
    config: Config,
    token_count: usize,
    num_experts: usize,
    logits: []const f32,
    selected_experts_flat: []u32,
    selected_logits_flat: []f32,
) !void {
    try config.validateForExperts(num_experts);
    if (logits.len != token_count * num_experts) return error.InvalidLogitsLength;

    const k: usize = config.top_k;
    const selected_len = token_count * k;
    if (selected_experts_flat.len < selected_len) return error.SelectedScratchTooSmall;
    if (selected_logits_flat.len < selected_len) return error.SelectedScratchTooSmall;

    for (0..token_count) |token_idx| {
        const row = logits[token_idx * num_experts .. (token_idx + 1) * num_experts];

        var selected_experts: [MAX_SUPPORTED_TOP_K]u32 = undefined;
        var selected_logits: [MAX_SUPPORTED_TOP_K]f32 = undefined;
        selectTopK(config, row, &selected_experts, &selected_logits);
        const dst_experts = selected_experts_flat[token_idx * k .. token_idx * k + k];
        const dst_logits = selected_logits_flat[token_idx * k .. token_idx * k + k];
        @memcpy(dst_experts, selected_experts[0..k]);
        @memcpy(dst_logits, selected_logits[0..k]);
    }
}

pub fn normalizeAndWriteSelectedRows(
    token_count: usize,
    top_k: u32,
    selected_experts_flat: []const u32,
    selected_logits_flat: []const f32,
    raw_entries: []RouteEntry,
) !void {
    const k: usize = top_k;
    const selected_len = token_count * k;
    if (selected_experts_flat.len < selected_len) return error.SelectedScratchTooSmall;
    if (selected_logits_flat.len < selected_len) return error.SelectedScratchTooSmall;
    if (raw_entries.len < selected_len) return error.RawEntriesTooSmall;

    for (0..token_count) |token_idx| {
        const experts = selected_experts_flat[token_idx * k .. token_idx * k + k];
        const logits = selected_logits_flat[token_idx * k .. token_idx * k + k];
        const dst = raw_entries[token_idx * k .. token_idx * k + k];
        writeNormalizedEntriesForToken(token_idx, experts, logits, dst);
    }
}

fn writeNormalizedEntriesForToken(
    token_idx: usize,
    selected_experts: []const u32,
    selected_logits: []const f32,
    dst_entries: []RouteEntry,
) void {
    std.debug.assert(selected_experts.len == selected_logits.len);
    std.debug.assert(dst_entries.len == selected_logits.len);

    var selected_weights: [MAX_SUPPORTED_TOP_K]f32 = undefined;
    normalizeSelected(selected_logits, selected_weights[0..selected_logits.len]);

    for (selected_logits, 0..) |logit, rank| {
        dst_entries[rank] = .{
            .token_index = @intCast(token_idx),
            .expert_id = selected_experts[rank],
            .rank = @intCast(rank),
            .logit = logit,
            .weight = selected_weights[rank],
        };
    }
}

pub fn countAndPrefixExpertEntries(
    raw_entries: []const RouteEntry,
    expert_counts: []u32,
    expert_offsets: []u32,
) !void {
    if (expert_offsets.len != expert_counts.len + 1) return error.InvalidExpertOffsetsLength;

    @memset(expert_counts, 0);
    for (raw_entries) |entry| {
        if (entry.expert_id >= expert_counts.len) return error.InvalidExpertId;
        expert_counts[entry.expert_id] += 1;
    }

    expert_offsets[0] = 0;
    for (0..expert_counts.len) |expert_idx| {
        expert_offsets[expert_idx + 1] = expert_offsets[expert_idx] + expert_counts[expert_idx];
    }
}

pub fn groupEntriesByExpert(
    raw_entries: []const RouteEntry,
    expert_offsets: []const u32,
    cursor: []u32,
    grouped_entries: []RouteEntry,
) !void {
    if (grouped_entries.len < raw_entries.len) return error.GroupedEntriesTooSmall;
    if (cursor.len + 1 != expert_offsets.len) return error.InvalidCursorLength;

    @memcpy(cursor, expert_offsets[0..cursor.len]);
    for (raw_entries) |entry| {
        if (entry.expert_id >= cursor.len) return error.InvalidExpertId;
        const dst = cursor[entry.expert_id];
        grouped_entries[dst] = entry;
        cursor[entry.expert_id] += 1;
    }
}

fn selectTopK(
    config: Config,
    row: []const f32,
    experts_out: *[MAX_SUPPORTED_TOP_K]u32,
    logits_out: *[MAX_SUPPORTED_TOP_K]f32,
) void {
    if (config.sorted) {
        selectTopKSorted(row, config.top_k, experts_out, logits_out);
        return;
    }

    const k: usize = config.top_k;
    var selected_count: usize = 0;

    for (row, 0..) |logit, expert_idx| {
        if (selected_count < k) {
            experts_out[selected_count] = @intCast(expert_idx);
            logits_out[selected_count] = logit;
            selected_count += 1;
            continue;
        }

        var min_idx: usize = 0;
        for (1..k) |i| {
            if (logits_out[i] < logits_out[min_idx] or
                (logits_out[i] == logits_out[min_idx] and experts_out[i] > experts_out[min_idx]))
            {
                min_idx = i;
            }
        }

        if (logit > logits_out[min_idx] or
            (logit == logits_out[min_idx] and expert_idx < experts_out[min_idx]))
        {
            experts_out[min_idx] = @intCast(expert_idx);
            logits_out[min_idx] = logit;
        }
    }

}

fn sortSelectedDescending(
    experts: *[MAX_SUPPORTED_TOP_K]u32,
    logits: *[MAX_SUPPORTED_TOP_K]f32,
    count: usize,
) void {
    for (1..count) |i| {
        var j = i;
        while (j > 0) : (j -= 1) {
            const left = j - 1;
            const should_swap =
                logits[left] < logits[j] or
                (logits[left] == logits[j] and experts[left] > experts[j]);
            if (!should_swap) break;

            std.mem.swap(u32, &experts[left], &experts[j]);
            std.mem.swap(f32, &logits[left], &logits[j]);
        }
    }
}

fn selectTopKSorted(
    row: []const f32,
    top_k: u32,
    experts_out: *[MAX_SUPPORTED_TOP_K]u32,
    logits_out: *[MAX_SUPPORTED_TOP_K]f32,
) void {
    switch (top_k) {
        1 => return selectTopKSortedFixed(1, row, experts_out, logits_out),
        2 => return selectTopKSortedFixed(2, row, experts_out, logits_out),
        4 => return selectTopKSortedFixed(4, row, experts_out, logits_out),
        8 => return selectTopKSortedFixed(8, row, experts_out, logits_out),
        16 => return selectTopKSortedFixed(16, row, experts_out, logits_out),
        else => return selectTopKSortedDynamic(row, top_k, experts_out, logits_out),
    }
}

fn selectTopKSortedDynamic(
    row: []const f32,
    top_k: u32,
    experts_out: *[MAX_SUPPORTED_TOP_K]u32,
    logits_out: *[MAX_SUPPORTED_TOP_K]f32,
) void {
    const k: usize = top_k;
    var selected_count: usize = 0;

    for (row, 0..) |logit, expert_idx| {
        if (selected_count < k) {
            var pos = selected_count;
            while (pos > 0 and isBetterCandidate(logit, @intCast(expert_idx), logits_out[pos - 1], experts_out[pos - 1])) : (pos -= 1) {
                experts_out[pos] = experts_out[pos - 1];
                logits_out[pos] = logits_out[pos - 1];
            }
            experts_out[pos] = @intCast(expert_idx);
            logits_out[pos] = logit;
            selected_count += 1;
            continue;
        }

        const worst = k - 1;
        if (!isBetterCandidate(logit, @intCast(expert_idx), logits_out[worst], experts_out[worst])) {
            continue;
        }

        var pos = worst;
        while (pos > 0 and isBetterCandidate(logit, @intCast(expert_idx), logits_out[pos - 1], experts_out[pos - 1])) : (pos -= 1) {
            experts_out[pos] = experts_out[pos - 1];
            logits_out[pos] = logits_out[pos - 1];
        }
        experts_out[pos] = @intCast(expert_idx);
        logits_out[pos] = logit;
    }
}

fn selectTopKSortedFixed(
    comptime K: usize,
    row: []const f32,
    experts_out: *[MAX_SUPPORTED_TOP_K]u32,
    logits_out: *[MAX_SUPPORTED_TOP_K]f32,
) void {
    var selected_count: usize = 0;

    for (row, 0..) |logit, expert_idx| {
        if (selected_count < K) {
            var pos = selected_count;
            while (pos > 0 and isBetterCandidate(logit, @intCast(expert_idx), logits_out[pos - 1], experts_out[pos - 1])) : (pos -= 1) {
                experts_out[pos] = experts_out[pos - 1];
                logits_out[pos] = logits_out[pos - 1];
            }
            experts_out[pos] = @intCast(expert_idx);
            logits_out[pos] = logit;
            selected_count += 1;
            continue;
        }

        const worst = K - 1;
        if (!isBetterCandidate(logit, @intCast(expert_idx), logits_out[worst], experts_out[worst])) {
            continue;
        }

        var pos = worst;
        while (pos > 0 and isBetterCandidate(logit, @intCast(expert_idx), logits_out[pos - 1], experts_out[pos - 1])) : (pos -= 1) {
            experts_out[pos] = experts_out[pos - 1];
            logits_out[pos] = logits_out[pos - 1];
        }
        experts_out[pos] = @intCast(expert_idx);
        logits_out[pos] = logit;
    }
}

inline fn isBetterCandidate(new_logit: f32, new_expert: u32, old_logit: f32, old_expert: u32) bool {
    return new_logit > old_logit or
        (new_logit == old_logit and new_expert < old_expert);
}

fn normalizeSelected(logits: []const f32, weights_out: []f32) void {
    std.debug.assert(logits.len == weights_out.len);
    var max_logit = logits[0];
    for (logits[1..]) |logit| {
        if (logit > max_logit) max_logit = logit;
    }

    var sum: f32 = 0.0;
    for (logits, 0..) |logit, i| {
        const shifted = logit - max_logit;
        const weight = @exp(shifted);
        weights_out[i] = weight;
        sum += weight;
    }

    for (weights_out) |*weight| {
        weight.* /= sum;
    }
}

test "bounded host shim builds sorted normalized permutation plan" {
    const allocator = std.testing.allocator;
    const shim = try HostShim.init(allocator, .{
        .lane = "deepseek_noaux_sorted_true",
        .top_k = 2,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = true,
    });

    var plan = try shim.buildPermutationPlan(2, 4, &.{
        1.0, 3.0, 2.0, 0.0,
        4.0, 1.0, 5.0, 0.0,
    });
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 2), plan.token_count);
    try std.testing.expectEqual(@as(u32, 4), plan.expert_count);
    try std.testing.expectEqual(@as(u32, 2), plan.top_k);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4, 4 }, plan.expert_offsets);

    const expert0 = plan.entriesForExpert(0);
    try std.testing.expectEqual(@as(usize, 1), expert0.len);
    try std.testing.expectEqual(@as(u32, 1), expert0[0].token_index);
    try std.testing.expectEqual(@as(u32, 0), expert0[0].expert_id);
    try std.testing.expectEqual(@as(u32, 1), expert0[0].rank);
    try std.testing.expectApproxEqAbs(@as(f32, 0.26894143), expert0[0].weight, 1e-5);

    const expert1 = plan.entriesForExpert(1);
    try std.testing.expectEqual(@as(usize, 1), expert1.len);
    try std.testing.expectEqual(@as(u32, 0), expert1[0].token_index);
    try std.testing.expectEqual(@as(u32, 0), expert1[0].rank);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7310586), expert1[0].weight, 1e-5);

    const expert2 = plan.entriesForExpert(2);
    try std.testing.expectEqual(@as(usize, 2), expert2.len);
    try std.testing.expectEqual(@as(u32, 0), expert2[0].token_index);
    try std.testing.expectEqual(@as(u32, 1), expert2[0].rank);
    try std.testing.expectApproxEqAbs(@as(f32, 0.26894143), expert2[0].weight, 1e-5);
    try std.testing.expectEqual(@as(u32, 1), expert2[1].token_index);
    try std.testing.expectEqual(@as(u32, 0), expert2[1].rank);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7310586), expert2[1].weight, 1e-5);
}

test "bounded host shim accepts unsorted topk but still normalizes" {
    const allocator = std.testing.allocator;
    const shim = try HostShim.init(allocator, .{
        .lane = "frontier_unsorted",
        .top_k = 2,
        .sorted = false,
        .uses_gather = true,
        .uses_scatter = false,
        .ordinary_import_ok = true,
        .historical_workaround_exists = true,
    });

    var plan = try shim.buildPermutationPlan(1, 4, &.{ 1.0, 3.0, 2.0, 0.0 });
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 2), plan.entries.len);
    var total_weight: f32 = 0.0;
    var saw_expert1 = false;
    var saw_expert2 = false;
    for (plan.entries) |entry| {
        total_weight += entry.weight;
        if (entry.expert_id == 1) saw_expert1 = true;
        if (entry.expert_id == 2) saw_expert2 = true;
    }
    try std.testing.expect(saw_expert1);
    try std.testing.expect(saw_expert2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), total_weight, 1e-5);
}

test "bounded host shim rejects impossible frontier config" {
    const allocator = std.testing.allocator;

    try std.testing.expectError(error.RouteHasNoBoundedWorkaround, HostShim.init(allocator, .{
        .lane = "frontier_missing_workaround",
        .top_k = 2,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = false,
    }));

    const shim = try HostShim.init(allocator, .{
        .lane = "frontier_topk_too_large",
        .top_k = 8,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = true,
    });
    try std.testing.expectError(error.InvalidTopK, shim.buildPermutationPlan(1, 4, &.{ 1.0, 2.0, 3.0, 4.0 }));
}

test "permutation plan materializes gather-ready dispatch arrays" {
    const allocator = std.testing.allocator;
    const shim = try HostShim.init(allocator, .{
        .lane = "deepseek_noaux_sorted_true",
        .top_k = 2,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = true,
    });

    var plan = try shim.buildPermutationPlan(2, 4, &.{
        1.0, 3.0, 2.0, 0.0,
        4.0, 1.0, 5.0, 0.0,
    });
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(u32, 2), plan.maxEntriesPerExpert());

    var arrays = try plan.toDispatchArrays(allocator);
    defer arrays.deinit(allocator);

    try std.testing.expectEqualSlices(u32, &.{ 1, 0, 0, 1 }, arrays.token_indices);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 2 }, arrays.expert_ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0, 1, 0 }, arrays.ranks);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4, 4 }, arrays.expert_offsets);
    try std.testing.expectApproxEqAbs(@as(f32, 0.26894143), arrays.weights[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7310586), arrays.weights[1], 1e-5);
}

test "workspace-backed permutation plan matches owned path" {
    const allocator = std.testing.allocator;
    const shim = try HostShim.init(allocator, .{
        .lane = "deepseek_noaux_sorted_true",
        .top_k = 2,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = true,
    });

    var owned = try shim.buildPermutationPlan(2, 4, &.{
        1.0, 3.0, 2.0, 0.0,
        4.0, 1.0, 5.0, 0.0,
    });
    defer owned.deinit(allocator);

    var workspace = try Workspace.init(allocator, 2, 4, 2);
    defer workspace.deinit();

    const borrowed = try shim.buildPermutationPlanInto(&workspace, 2, 4, &.{
        1.0, 3.0, 2.0, 0.0,
        4.0, 1.0, 5.0, 0.0,
    });

    try std.testing.expectEqualSlices(RouteEntry, owned.entries, borrowed.entries);
    try std.testing.expectEqualSlices(u32, owned.expert_offsets, borrowed.expert_offsets);

    const arrays = try borrowed.toBorrowedDispatchArrays(&workspace);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0, 0, 1 }, arrays.token_indices);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 2 }, arrays.expert_ids);
}

test "workspace enforces bounded capacity" {
    const allocator = std.testing.allocator;
    const shim = try HostShim.init(allocator, .{
        .lane = "deepseek_noaux_sorted_true",
        .top_k = 2,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = true,
    });

    var workspace = try Workspace.init(allocator, 2, 4, 2);
    defer workspace.deinit();

    try std.testing.expectError(
        error.WorkspaceTooSmall,
        shim.buildPermutationPlanInto(&workspace, 3, 4, &.{
            1.0, 3.0, 2.0, 0.0,
            4.0, 1.0, 5.0, 0.0,
            0.5, 0.6, 0.7, 0.8,
        }),
    );
}

test "bounded runtime owns shim plus workspace and builds borrowed dispatch" {
    const allocator = std.testing.allocator;
    var runtime = try BoundedRuntime.init(allocator, .{
        .lane = "deepseek_noaux_sorted_true",
        .top_k = 2,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = true,
    }, 2, 4);
    defer runtime.deinit();

    const built = try runtime.buildDispatch(2, 4, &.{
        1.0, 3.0, 2.0, 0.0,
        4.0, 1.0, 5.0, 0.0,
    });

    try std.testing.expectEqual(@as(usize, 4), built.plan.totalEntries());
    try std.testing.expectEqualSlices(u32, &.{ 1, 0, 0, 1 }, built.arrays.token_indices);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 2 }, built.arrays.expert_ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4, 4 }, built.arrays.expert_offsets);
}

test "sorted topk fixed-width path preserves descending order and tie break for topk8" {
    const allocator = std.testing.allocator;
    const shim = try HostShim.init(allocator, .{
        .lane = "deepseek_noaux_sorted_true",
        .top_k = 8,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = true,
    });

    var plan = try shim.buildPermutationPlan(1, 10, &.{
        5.0, 2.0, 9.0, 9.0, 1.0,
        8.0, 3.0, 7.0, 6.0, 4.0,
    });
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 8), plan.entries.len);

    var seen = [_]bool{false} ** 10;
    for (plan.entries) |entry| {
        seen[entry.expert_id] = true;
    }
    try std.testing.expect(!seen[4]);
    try std.testing.expect(!seen[1]);

    var selected: [8]RouteEntry = undefined;
    for (0..8) |rank| {
        const target_rank: u32 = @intCast(rank);
        var found = false;
        for (plan.entries) |entry| {
            if (entry.rank == target_rank) {
                selected[rank] = entry;
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }

    try std.testing.expectEqual(@as(u32, 2), selected[0].expert_id);
    try std.testing.expectEqual(@as(u32, 3), selected[1].expert_id);
    try std.testing.expectEqual(@as(u32, 5), selected[2].expert_id);
    try std.testing.expectEqual(@as(u32, 7), selected[3].expert_id);
    try std.testing.expectEqual(@as(u32, 8), selected[4].expert_id);
    try std.testing.expectEqual(@as(u32, 0), selected[5].expert_id);
    try std.testing.expectEqual(@as(u32, 9), selected[6].expert_id);
    try std.testing.expectEqual(@as(u32, 6), selected[7].expert_id);
}
