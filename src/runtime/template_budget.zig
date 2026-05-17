const std = @import("std");

// Current template-render budget policy.
//
// These constants make today's byte/token ceilings explicit without claiming
// that zigllm already has a full request-scoped auto-sizing design.

/// Common chat-template scratch for serve / generate / speculative / eagle.
pub const chat_template_scratch_standard_bytes: usize = 32 * 1024;
/// Larger chat-template scratch for multi-turn chat and in-process agent mode.
pub const chat_template_scratch_interactive_bytes: usize = 64 * 1024;
/// Smallest prompt length worth auto-registering into the runtime prefix cache.
pub const prefix_cache_runtime_register_default_tokens: u32 = 64;

pub const ServeTemplateCapacity = struct {
    chat_template_scratch_bytes: usize,
    prefix_cache_tokens_per_template: u32,
    min_prefix_register_tokens: u32,

    pub const ValidationError = error{
        TemplateScratchBytesMustBePositive,
        PrefixCacheTokensPerTemplateMustBePositive,
        PrefixRegisterThresholdMustBePositive,
    };

    pub fn resolve(
        chat_template_scratch_bytes_override: ?usize,
        prefix_cache_tokens_per_template: u32,
        min_prefix_register_tokens_override: ?u32,
    ) ValidationError!ServeTemplateCapacity {
        const chat_template_scratch_bytes = chat_template_scratch_bytes_override orelse chat_template_scratch_standard_bytes;
        const min_prefix_register_tokens = min_prefix_register_tokens_override orelse prefix_cache_runtime_register_default_tokens;

        if (chat_template_scratch_bytes == 0) return error.TemplateScratchBytesMustBePositive;
        if (prefix_cache_tokens_per_template == 0) return error.PrefixCacheTokensPerTemplateMustBePositive;
        if (min_prefix_register_tokens == 0) return error.PrefixRegisterThresholdMustBePositive;

        return .{
            .chat_template_scratch_bytes = chat_template_scratch_bytes,
            .prefix_cache_tokens_per_template = prefix_cache_tokens_per_template,
            .min_prefix_register_tokens = min_prefix_register_tokens,
        };
    }
};

/// Agent-mode formatted tool description text budget.
pub const agent_tool_description_bytes: usize = 4 * 1024;
/// Agent-mode system prompt assembly budget before template application.
pub const agent_system_prompt_bytes: usize = 8 * 1024;
/// Agent-mode prompt token scratch after chat-template rendering.
pub const agent_prompt_token_scratch_tokens: usize = 16 * 1024;
/// Agent-mode tool-result injection text budget.
pub const agent_tool_injection_bytes: usize = 8 * 1024;
/// Agent-mode tool-result injection token scratch.
pub const agent_tool_injection_token_scratch_tokens: usize = 2 * 1024;

test "template budgets keep standard and interactive lanes distinct" {
    try std.testing.expect(chat_template_scratch_standard_bytes < chat_template_scratch_interactive_bytes);
    try std.testing.expect(agent_tool_description_bytes < agent_system_prompt_bytes);
}

test "serve template capacity defaults to standard scratch and runtime register threshold" {
    const capacity = try ServeTemplateCapacity.resolve(null, 2048, null);

    try std.testing.expectEqual(chat_template_scratch_standard_bytes, capacity.chat_template_scratch_bytes);
    try std.testing.expectEqual(@as(u32, 2048), capacity.prefix_cache_tokens_per_template);
    try std.testing.expectEqual(prefix_cache_runtime_register_default_tokens, capacity.min_prefix_register_tokens);
}

test "serve template capacity rejects zero-valued budgets" {
    try std.testing.expectError(
        error.TemplateScratchBytesMustBePositive,
        ServeTemplateCapacity.resolve(0, 2048, null),
    );
    try std.testing.expectError(
        error.PrefixCacheTokensPerTemplateMustBePositive,
        ServeTemplateCapacity.resolve(null, 0, null),
    );
    try std.testing.expectError(
        error.PrefixRegisterThresholdMustBePositive,
        ServeTemplateCapacity.resolve(null, 2048, 0),
    );
}
