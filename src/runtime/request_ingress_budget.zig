const std = @import("std");

/// Chat HTTP worker hard ceilings. Runtime config may choose lower values,
/// but not higher, so the hot path can stay stack-backed and alloc-free.
pub const chat_http_body_hard_cap_bytes: usize = 64 * 1024;
pub const chat_http_body_default_bytes: usize = chat_http_body_hard_cap_bytes;
pub const chat_request_message_hard_cap: usize = 64;
pub const chat_request_message_default: usize = chat_request_message_hard_cap;

/// Embedding/RAG HTTP worker body ceiling. This path already allocates the
/// request buffer dynamically, so the hard cap is a safety rail rather than a
/// stack-shaping invariant.
pub const embed_http_body_hard_cap_bytes: usize = 4 * 1024 * 1024;
pub const embed_http_body_default_bytes: usize = embed_http_body_hard_cap_bytes;

pub const ChatIngressCapacity = struct {
    max_http_body_bytes: usize,
    max_request_messages: usize,

    pub const ValidationError = error{
        ChatHttpBodyLimitMustBePositive,
        ChatHttpBodyLimitExceedsHardCap,
        ChatMessageLimitMustBePositive,
        ChatMessageLimitExceedsHardCap,
    };

    pub fn resolve(
        max_http_body_bytes_override: ?usize,
        max_request_messages_override: ?usize,
    ) ValidationError!ChatIngressCapacity {
        const max_http_body_bytes = max_http_body_bytes_override orelse chat_http_body_default_bytes;
        const max_request_messages = max_request_messages_override orelse chat_request_message_default;

        if (max_http_body_bytes == 0) return error.ChatHttpBodyLimitMustBePositive;
        if (max_http_body_bytes > chat_http_body_hard_cap_bytes) return error.ChatHttpBodyLimitExceedsHardCap;
        if (max_request_messages == 0) return error.ChatMessageLimitMustBePositive;
        if (max_request_messages > chat_request_message_hard_cap) return error.ChatMessageLimitExceedsHardCap;

        return .{
            .max_http_body_bytes = max_http_body_bytes,
            .max_request_messages = max_request_messages,
        };
    }
};

pub const EmbedIngressCapacity = struct {
    max_http_body_bytes: usize,

    pub const ValidationError = error{
        EmbedHttpBodyLimitMustBePositive,
        EmbedHttpBodyLimitExceedsHardCap,
    };

    pub fn resolve(max_http_body_bytes_override: ?usize) ValidationError!EmbedIngressCapacity {
        const max_http_body_bytes = max_http_body_bytes_override orelse embed_http_body_default_bytes;

        if (max_http_body_bytes == 0) return error.EmbedHttpBodyLimitMustBePositive;
        if (max_http_body_bytes > embed_http_body_hard_cap_bytes) return error.EmbedHttpBodyLimitExceedsHardCap;

        return .{
            .max_http_body_bytes = max_http_body_bytes,
        };
    }
};

test "chat ingress capacity defaults to the stack-backed hard caps" {
    const capacity = try ChatIngressCapacity.resolve(null, null);

    try std.testing.expectEqual(chat_http_body_default_bytes, capacity.max_http_body_bytes);
    try std.testing.expectEqual(chat_request_message_default, capacity.max_request_messages);
}

test "chat ingress capacity rejects limits above hard caps" {
    try std.testing.expectError(
        error.ChatHttpBodyLimitExceedsHardCap,
        ChatIngressCapacity.resolve(chat_http_body_hard_cap_bytes + 1, null),
    );
    try std.testing.expectError(
        error.ChatMessageLimitExceedsHardCap,
        ChatIngressCapacity.resolve(null, chat_request_message_hard_cap + 1),
    );
}

test "chat ingress capacity rejects zero limits" {
    try std.testing.expectError(
        error.ChatHttpBodyLimitMustBePositive,
        ChatIngressCapacity.resolve(0, null),
    );
    try std.testing.expectError(
        error.ChatMessageLimitMustBePositive,
        ChatIngressCapacity.resolve(null, 0),
    );
}

test "embed ingress capacity defaults to the request ceiling" {
    const capacity = try EmbedIngressCapacity.resolve(null);

    try std.testing.expectEqual(embed_http_body_default_bytes, capacity.max_http_body_bytes);
}

test "embed ingress capacity rejects limits above hard cap and zero" {
    try std.testing.expectError(
        error.EmbedHttpBodyLimitMustBePositive,
        EmbedIngressCapacity.resolve(0),
    );
    try std.testing.expectError(
        error.EmbedHttpBodyLimitExceedsHardCap,
        EmbedIngressCapacity.resolve(embed_http_body_hard_cap_bytes + 1),
    );
}
