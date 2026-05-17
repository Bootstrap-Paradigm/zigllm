const std = @import("std");

/// Current serve-mode page-budget geometry. This is a contract for the
/// admission layer, not the llama.cpp KV layout itself.
pub const page_budget_page_size_tokens: u16 = 16;
/// Extra request slots/pages reserved beyond `max_concurrent` so a few
/// long prompts do not immediately starve the admission pool.
pub const page_budget_headroom_default_requests: u32 = 2;

pub const ServePageBudgetCapacity = struct {
    page_size_tokens: u16,
    headroom_requests: u32,
    max_inflight_requests: u32,
    max_requests: u32,
    max_pages_per_request: u32,
    pool_pages: u32,

    pub fn resolve(
        engine_context_tokens: u32,
        max_inflight_requests: u32,
        headroom_requests_override: ?u32,
    ) ServePageBudgetCapacity {
        const headroom_requests = headroom_requests_override orelse page_budget_headroom_default_requests;
        const max_requests = max_inflight_requests + headroom_requests;
        const max_pages_per_request = (engine_context_tokens + page_budget_page_size_tokens - 1) / page_budget_page_size_tokens;

        return .{
            .page_size_tokens = page_budget_page_size_tokens,
            .headroom_requests = headroom_requests,
            .max_inflight_requests = max_inflight_requests,
            .max_requests = max_requests,
            .max_pages_per_request = max_pages_per_request,
            .pool_pages = max_pages_per_request * max_requests,
        };
    }

    pub fn poolTokens(self: ServePageBudgetCapacity) u64 {
        return @as(u64, self.pool_pages) * self.page_size_tokens;
    }
};

test "page budget contract defaults to 16-token pages with 2-request headroom" {
    const capacity = ServePageBudgetCapacity.resolve(4096, 4, null);

    try std.testing.expectEqual(page_budget_page_size_tokens, capacity.page_size_tokens);
    try std.testing.expectEqual(page_budget_headroom_default_requests, capacity.headroom_requests);
    try std.testing.expectEqual(@as(u32, 4), capacity.max_inflight_requests);
    try std.testing.expectEqual(@as(u32, 6), capacity.max_requests);
    try std.testing.expectEqual(@as(u32, 256), capacity.max_pages_per_request);
    try std.testing.expectEqual(@as(u32, 1536), capacity.pool_pages);
    try std.testing.expectEqual(@as(u64, 24_576), capacity.poolTokens());
}

test "page budget contract rounds context up to a whole page and allows zero headroom" {
    const capacity = ServePageBudgetCapacity.resolve(4097, 4, 0);

    try std.testing.expectEqual(@as(u32, 0), capacity.headroom_requests);
    try std.testing.expectEqual(@as(u32, 4), capacity.max_requests);
    try std.testing.expectEqual(@as(u32, 257), capacity.max_pages_per_request);
    try std.testing.expectEqual(@as(u32, 1028), capacity.pool_pages);
}
