const std = @import("std");

/// Serve-mode prompt-residency slice size. One scheduler step may still pack
/// fewer tokens when the current prompt tail or the batch slot budget is
/// smaller; this constant names the steady-state target, not a hard guarantee.
pub const serve_prefill_chunk_default_tokens: u32 = 256;

/// Interactive chat / agent sessions are long-lived and single-resident, so a
/// light background compaction trigger is a reasonable default.
pub const interactive_kv_defrag_trigger_ratio_default: f32 = 0.1;

/// Serve mode multiplexes multiple resident sessions through one KV arena, so
/// it uses the same default trigger ratio unless the operator overrides it.
pub const serve_kv_defrag_trigger_ratio_default: f32 = 0.1;

pub const KvDefragValidationError = error{
    KvDefragTriggerRatioMustBeFinite,
    KvDefragTriggerRatioMustBePositive,
    KvDefragTriggerRatioExceedsOne,
};

pub fn resolveKvDefragTriggerRatio(
    kv_defrag_trigger_ratio_override: ?f32,
    default_ratio: f32,
) KvDefragValidationError!f32 {
    const ratio = kv_defrag_trigger_ratio_override orelse default_ratio;

    if (!std.math.isFinite(ratio)) return error.KvDefragTriggerRatioMustBeFinite;
    if (ratio <= 0) return error.KvDefragTriggerRatioMustBePositive;
    if (ratio > 1) return error.KvDefragTriggerRatioExceedsOne;

    return ratio;
}

pub const ServeSchedulerBudget = struct {
    prefill_chunk_tokens: u32,
    kv_defrag_trigger_ratio: f32,

    pub const ValidationError = KvDefragValidationError || error{
        PrefillChunkTokensMustBePositive,
        PrefillChunkTokensExceedsSessionCapacity,
    };

    pub fn resolve(
        session_capacity_tokens: u32,
        prefill_chunk_tokens_override: ?u32,
        kv_defrag_trigger_ratio_override: ?f32,
    ) ValidationError!ServeSchedulerBudget {
        const prefill_chunk_tokens = prefill_chunk_tokens_override orelse serve_prefill_chunk_default_tokens;
        if (prefill_chunk_tokens == 0) return error.PrefillChunkTokensMustBePositive;
        if (prefill_chunk_tokens > session_capacity_tokens) {
            return error.PrefillChunkTokensExceedsSessionCapacity;
        }

        return .{
            .prefill_chunk_tokens = prefill_chunk_tokens,
            .kv_defrag_trigger_ratio = try resolveKvDefragTriggerRatio(
                kv_defrag_trigger_ratio_override,
                serve_kv_defrag_trigger_ratio_default,
            ),
        };
    }
};

test "serve scheduler budget defaults remain explicit" {
    const budget = try ServeSchedulerBudget.resolve(4096, null, null);

    try std.testing.expectEqual(serve_prefill_chunk_default_tokens, budget.prefill_chunk_tokens);
    try std.testing.expectEqual(serve_kv_defrag_trigger_ratio_default, budget.kv_defrag_trigger_ratio);
}

test "serve scheduler budget rejects impossible prompt slices" {
    try std.testing.expectError(
        error.PrefillChunkTokensMustBePositive,
        ServeSchedulerBudget.resolve(4096, 0, null),
    );
    try std.testing.expectError(
        error.PrefillChunkTokensExceedsSessionCapacity,
        ServeSchedulerBudget.resolve(512, 1024, null),
    );
}

test "kv defrag trigger ratio must be finite and within (0, 1]" {
    try std.testing.expectError(
        error.KvDefragTriggerRatioMustBePositive,
        resolveKvDefragTriggerRatio(0, serve_kv_defrag_trigger_ratio_default),
    );
    try std.testing.expectError(
        error.KvDefragTriggerRatioExceedsOne,
        resolveKvDefragTriggerRatio(1.5, serve_kv_defrag_trigger_ratio_default),
    );
    try std.testing.expectError(
        error.KvDefragTriggerRatioMustBeFinite,
        resolveKvDefragTriggerRatio(std.math.inf(f32), serve_kv_defrag_trigger_ratio_default),
    );
}

test "interactive kv defrag trigger ratio can reuse the shared validator" {
    const ratio = try resolveKvDefragTriggerRatio(null, interactive_kv_defrag_trigger_ratio_default);

    try std.testing.expectEqual(interactive_kv_defrag_trigger_ratio_default, ratio);
}
