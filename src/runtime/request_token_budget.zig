const std = @import("std");

/// Serve-time token capacity contract.
///
/// Three different physical quantities are kept explicit:
///   - engine_context_tokens: runtime context capacity configured into the
///     backend
///   - session_capacity_tokens: how many history tokens one session is allowed
///     to retain inside the service
///   - request_total_limit_tokens: policy ceiling for prompt + generated tokens
///     on one request
pub const ServeTokenCapacity = struct {
    engine_context_tokens: u32,
    session_capacity_tokens: u32,
    request_total_limit_tokens: u32,

    pub const ValidationError = error{
        SessionCapacityExceedsEngineContext,
        RequestTotalLimitExceedsSessionCapacity,
    };

    pub fn resolve(
        engine_context_tokens: u32,
        session_capacity_override: ?u32,
        request_total_limit_override: ?u32,
    ) ValidationError!ServeTokenCapacity {
        const session_capacity_tokens = session_capacity_override orelse engine_context_tokens;
        const request_total_limit_tokens = request_total_limit_override orelse session_capacity_tokens;

        if (session_capacity_tokens > engine_context_tokens) {
            return error.SessionCapacityExceedsEngineContext;
        }
        if (request_total_limit_tokens > session_capacity_tokens) {
            return error.RequestTotalLimitExceedsSessionCapacity;
        }

        return .{
            .engine_context_tokens = engine_context_tokens,
            .session_capacity_tokens = session_capacity_tokens,
            .request_total_limit_tokens = request_total_limit_tokens,
        };
    }
};

/// Request-scoped token budget contract for an autoregressive session.
///
/// This intentionally separates three physical quantities:
///   - prompt_tokens: tokens already present before generation begins
///   - requested_completion_tokens: how many new tokens the caller asks for
///   - session_capacity_tokens / request_total_limit_tokens: service-time
///     history and policy ceilings
///
/// The service can then answer one precise question early:
/// "Does this request fit in one session's token history budget?"
pub const RequestTokenBudget = struct {
    prompt_tokens: u32,
    requested_completion_tokens: u32,
    requested_total_tokens: u32,
    engine_context_tokens: u32,
    session_capacity_tokens: u32,
    request_total_limit_tokens: u32,

    pub const Fit = enum {
        ok,
        prompt_exceeds_session_capacity,
        prompt_exceeds_request_total_limit,
        requested_total_exceeds_session_capacity,
        requested_total_exceeds_request_total_limit,
    };

    pub fn init(
        prompt_tokens: u32,
        requested_completion_tokens: u32,
        capacity: ServeTokenCapacity,
    ) RequestTokenBudget {
        return .{
            .prompt_tokens = prompt_tokens,
            .requested_completion_tokens = requested_completion_tokens,
            .requested_total_tokens = prompt_tokens +| requested_completion_tokens,
            .engine_context_tokens = capacity.engine_context_tokens,
            .session_capacity_tokens = capacity.session_capacity_tokens,
            .request_total_limit_tokens = capacity.request_total_limit_tokens,
        };
    }

    pub fn fit(self: RequestTokenBudget) Fit {
        if (self.prompt_tokens > self.session_capacity_tokens) {
            return .prompt_exceeds_session_capacity;
        }
        if (self.prompt_tokens > self.request_total_limit_tokens) {
            return .prompt_exceeds_request_total_limit;
        }
        if (self.requested_total_tokens > self.session_capacity_tokens) {
            return .requested_total_exceeds_session_capacity;
        }
        if (self.requested_total_tokens > self.request_total_limit_tokens) {
            return .requested_total_exceeds_request_total_limit;
        }
        return .ok;
    }

    pub fn fits(self: RequestTokenBudget) bool {
        return self.fit() == .ok;
    }

    /// Upper bound on how many completion tokens can still fit after the
    /// prompt has already occupied part of the stricter of the service
    /// ceilings.
    pub fn completionCapacityLeft(self: RequestTokenBudget) u32 {
        return self.effectiveTotalLimitTokens() -| self.prompt_tokens;
    }

    pub fn effectiveTotalLimitTokens(self: RequestTokenBudget) u32 {
        return @min(self.session_capacity_tokens, self.request_total_limit_tokens);
    }
};

test "request token budget accepts prompt + completion within session capacity" {
    const capacity = try ServeTokenCapacity.resolve(4096, null, null);
    const budget = RequestTokenBudget.init(1536, 512, capacity);

    try std.testing.expectEqual(RequestTokenBudget.Fit.ok, budget.fit());
    try std.testing.expect(budget.fits());
    try std.testing.expectEqual(@as(u32, 2560), budget.completionCapacityLeft());
    try std.testing.expectEqual(@as(u32, 2048), budget.requested_total_tokens);
}

test "request token budget rejects prompt that already exceeds session capacity" {
    const capacity = try ServeTokenCapacity.resolve(4096, null, null);
    const budget = RequestTokenBudget.init(4097, 1, capacity);

    try std.testing.expectEqual(
        RequestTokenBudget.Fit.prompt_exceeds_session_capacity,
        budget.fit(),
    );
    try std.testing.expect(!budget.fits());
    try std.testing.expectEqual(@as(u32, 0), budget.completionCapacityLeft());
}

test "request token budget rejects requested total that exceeds session capacity" {
    const capacity = try ServeTokenCapacity.resolve(4096, null, null);
    const budget = RequestTokenBudget.init(3072, 2048, capacity);

    try std.testing.expectEqual(
        RequestTokenBudget.Fit.requested_total_exceeds_session_capacity,
        budget.fit(),
    );
    try std.testing.expect(!budget.fits());
    try std.testing.expectEqual(@as(u32, 1024), budget.completionCapacityLeft());
    try std.testing.expectEqual(@as(u32, 5120), budget.requested_total_tokens);
}

test "request token budget uses saturating arithmetic on requested total" {
    const capacity = try ServeTokenCapacity.resolve(std.math.maxInt(u32) - 8, null, null);
    const budget = RequestTokenBudget.init(std.math.maxInt(u32) - 4, 32, capacity);

    try std.testing.expectEqual(
        RequestTokenBudget.Fit.prompt_exceeds_session_capacity,
        budget.fit(),
    );
    try std.testing.expectEqual(std.math.maxInt(u32), budget.requested_total_tokens);
}

test "serve token capacity separates engine, session, and request ceilings" {
    const capacity = try ServeTokenCapacity.resolve(16384, 8192, 6144);

    try std.testing.expectEqual(@as(u32, 16384), capacity.engine_context_tokens);
    try std.testing.expectEqual(@as(u32, 8192), capacity.session_capacity_tokens);
    try std.testing.expectEqual(@as(u32, 6144), capacity.request_total_limit_tokens);
}

test "serve token capacity rejects session capacity above engine context" {
    try std.testing.expectError(
        error.SessionCapacityExceedsEngineContext,
        ServeTokenCapacity.resolve(4096, 8192, null),
    );
}

test "serve token capacity rejects request limit above session capacity" {
    try std.testing.expectError(
        error.RequestTotalLimitExceedsSessionCapacity,
        ServeTokenCapacity.resolve(4096, 3072, 4096),
    );
}

test "request token budget rejects prompt above request total limit" {
    const capacity = try ServeTokenCapacity.resolve(8192, 6144, 2048);
    const budget = RequestTokenBudget.init(3072, 1, capacity);

    try std.testing.expectEqual(
        RequestTokenBudget.Fit.prompt_exceeds_request_total_limit,
        budget.fit(),
    );
    try std.testing.expectEqual(@as(u32, 0), budget.completionCapacityLeft());
}

test "request token budget rejects total above request total limit" {
    const capacity = try ServeTokenCapacity.resolve(8192, 6144, 4096);
    const budget = RequestTokenBudget.init(3072, 1536, capacity);

    try std.testing.expectEqual(
        RequestTokenBudget.Fit.requested_total_exceeds_request_total_limit,
        budget.fit(),
    );
    try std.testing.expectEqual(@as(u32, 1024), budget.completionCapacityLeft());
}
