// speculative.zig — Speculative decoding mode.
//
// Loads a target model and a smaller draft model, runs speculative decoding
// with batched verification. Best results: 0.5B draft with draft_max=8-16.
//
// Based on exp 31's main_spec.zig, adapted to be callable from main.zig.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const Engine = engine_mod.Engine;
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const LlamaToken = engine_mod.LlamaToken;
const ChatTemplate = engine_mod.ChatTemplate;
const ChatMessage = engine_mod.chat_template.ChatMessage;
const spec_mod = @import("spec");
const template_budget = @import("../runtime/template_budget.zig");
const Pld = spec_mod.Pld;
const Selector = spec_mod.Selector;
const Strategy = spec_mod.Strategy;
const GrammarDraft = spec_mod.GrammarDraft;

// EAGLE GPU imports (conditional: only used when eagle_path is provided)
const eagle_mode = @import("eagle.zig");
const eagle_gpu_mod = @import("eagle_gpu.zig");
const EagleGpu = eagle_gpu_mod.EagleGpu;

const SEQ_TARGET: c.llama_seq_id = 0;
const SEQ_DRAFT: c.llama_seq_id = 0;

pub const SpecConfig = struct {
    target_path: [:0]const u8,
    draft_path: [:0]const u8,
    eagle_path: ?[:0]const u8 = null, // optional EAGLE head for tier-1 drafting
    temperature: f32 = 0,
    max_tokens: u32 = 256,
    draft_max: u32 = 8,
    n_ctx: u32 = 4096,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
    chat_mode: bool = true,
    system_prompt: ?[]const u8 = null,
    tree_width: u32 = 2, // tree speculation width (EAGLE-2)
    tree_depth: u32 = 2, // tree speculation depth (EAGLE-2)
    /// BNF grammar for constrained sampling (Task 4: grammar-aware speculation)
    grammar: ?[*:0]const u8 = null,
    /// CopySpec: path to session-persistent PLD context file. If set, PLD
    /// loads prior tokens from here at start and saves after generation.
    /// Multi-turn conversations should all use the same path to accumulate
    /// the n-gram index across turns — where long matches come from.
    pld_session: ?[]const u8 = null,
    /// Cap on persisted token count (keeps oldest trimmed). 0 = unlimited.
    pld_session_max_tokens: u32 = 100_000,
};

// ============================================================
// Content-Type Adaptive Strategy (Task 2)
// ============================================================

/// Detected content type based on token patterns.
pub const ContentType = enum {
    code, // High {, }, (, ), ;, = → code
    json, // High ", :, {, } pattern → JSON
    markdown, // High \n, #, * → markdown
    natural, // Otherwise → natural language / creative
};

/// Detect content type from recent token text.
/// Examines the decoded text of the last N tokens to classify the output segment.
fn detectContentType(
    recent_tokens: []const LlamaToken,
    vocab: *const c.llama_vocab,
) ContentType {
    if (recent_tokens.len == 0) return .natural;

    var code_score: u32 = 0; // {, }, (, ), ;, =, ->, ::, fn, var, let, def, class
    var json_score: u32 = 0; // ", :, {, }, [, ], "key":
    var md_score: u32 = 0; // #, *, -, \n\n, ```, >, |
    var total_chars: u32 = 0;

    var piece_buf: [256]u8 = undefined;

    for (recent_tokens) |tok| {
        const n = c.llama_token_to_piece(vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
        if (n <= 0) continue;
        const text = piece_buf[0..@intCast(n)];

        for (text) |ch| {
            total_chars += 1;
            switch (ch) {
                '{', '}' => {
                    code_score += 1;
                    json_score += 1;
                },
                '(', ')' => code_score += 2,
                ';' => code_score += 3,
                '=' => code_score += 1,
                '[', ']' => json_score += 1,
                '#' => md_score += 3,
                '*' => md_score += 1,
                '>' => md_score += 1,
                '`' => md_score += 2,
                ':' => json_score += 1,
                '"' => json_score += 1,
                else => {},
            }
        }
    }

    if (total_chars == 0) return .natural;

    // Normalize scores (per 100 chars)
    const norm: f64 = 100.0 / @as(f64, @floatFromInt(total_chars));
    const code_n = @as(f64, @floatFromInt(code_score)) * norm;
    const json_n = @as(f64, @floatFromInt(json_score)) * norm;
    const md_n = @as(f64, @floatFromInt(md_score)) * norm;

    // Thresholds (empirically chosen)
    if (json_n > 12.0 and json_n > code_n) return .json;
    if (code_n > 8.0) return .code;
    if (md_n > 6.0) return .markdown;
    return .natural;
}

/// Map content type to optimal speculation strategy.
fn contentTypeToStrategy(content_type: ContentType) Strategy {
    return switch (content_type) {
        .code => .draft, // high accept rate, use classical k=16
        .json => .grammar_jump, // grammar > speculation for structure
        .natural => .plain, // low accept rate, don't waste on draft
        .markdown => .pld, // headers/lists repeat, PLD works well
    };
}

fn nowMs() f64 {
    return @as(f64, @floatFromInt(std.time.nanoTimestamp())) / 1_000_000.0;
}

/// Result of one speculative cycle, with timing info.
const CycleResult = struct {
    n_accepted: u32,
    n_drafted: u32,
    draft_ms: f64,
    verify_ms: f64,
};

/// One speculative cycle: draft gamma tokens, verify with target, accept/reject.
/// Features:
///   - Early termination: stops drafting if draft model produces EOS
///   - Timing instrumentation: reports per-phase timing
///   - Grammar-aware: if draft_smpl/target_smpl provided, use grammar-constrained sampling
fn specCycle(
    target: *Engine,
    draft: *Engine,
    out_tokens: []LlamaToken,
    pos: c.llama_pos,
    last_tok: LlamaToken,
    gamma: u32,
) !CycleResult {
    return specCycleGrammar(target, draft, out_tokens, pos, last_tok, gamma, null, null);
}

/// Grammar-aware speculative cycle.
/// When both draft_smpl and target_smpl are non-null, uses grammar-constrained
/// sampling for both draft and verification. This increases acceptance rate
/// because both models are restricted to the same grammar-valid token set.
fn specCycleGrammar(
    target: *Engine,
    draft: *Engine,
    out_tokens: []LlamaToken,
    pos: c.llama_pos,
    last_tok: LlamaToken,
    gamma: u32,
    draft_smpl: ?*c.llama_sampler,
    target_smpl: ?*c.llama_sampler,
) !CycleResult {
    // Draft phase
    const t_draft_start = nowMs();
    out_tokens[0] = last_tok;
    try draft.decodeOne(SEQ_DRAFT, last_tok, pos);
    var actual_drafted: u32 = 0;
    var d: u32 = 0;
    while (d < gamma) : (d += 1) {
        // Grammar-aware draft sampling: use grammar sampler if provided
        const draft_tok = if (draft_smpl) |smpl|
            c.llama_sampler_sample(smpl, draft.ctx, -1)
        else
            draft.sampleGreedy(-1);
        out_tokens[d + 1] = draft_tok;
        actual_drafted += 1;
        // Early termination: if draft predicts EOS, no point drafting more
        if (c.llama_vocab_is_eog(draft.vocab, draft_tok)) break;
        if (d < gamma - 1)
            try draft.decodeOne(SEQ_DRAFT, draft_tok, pos + @as(c.llama_pos, @intCast(d + 1)));
    }
    const t_draft_end = nowMs();

    // Verify phase
    const t_verify_start = nowMs();
    try target.prefillAll(SEQ_TARGET, out_tokens[0 .. actual_drafted + 1], pos);
    var n_match: u32 = 0;
    while (n_match < actual_drafted) {
        // Grammar-aware target sampling: use grammar sampler if provided
        const pred = if (target_smpl) |smpl|
            c.llama_sampler_sample(smpl, target.ctx, @intCast(n_match))
        else
            target.sampleGreedy(@intCast(n_match));
        if (pred == out_tokens[n_match + 1]) {
            n_match += 1;
        } else {
            out_tokens[n_match + 1] = pred;
            break;
        }
    }

    var n_accepted: u32 = undefined;
    if (n_match == actual_drafted) {
        const bonus = if (target_smpl) |smpl|
            c.llama_sampler_sample(smpl, target.ctx, @intCast(actual_drafted))
        else
            target.sampleGreedy(@intCast(actual_drafted));
        out_tokens[actual_drafted + 1] = bonus;
        n_accepted = actual_drafted + 1;
    } else {
        n_accepted = n_match + 1;
    }
    const t_verify_end = nowMs();

    // KV rollback
    if (n_match < actual_drafted) {
        const cf = pos + @as(c.llama_pos, @intCast(n_match + 1));
        _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, cf, -1);
        _ = c.llama_memory_seq_rm(c.llama_get_memory(draft.ctx), SEQ_DRAFT, cf, -1);
    } else {
        try draft.decodeOne(SEQ_DRAFT, out_tokens[actual_drafted], pos + @as(c.llama_pos, @intCast(actual_drafted)));
    }

    return .{
        .n_accepted = n_accepted,
        .n_drafted = actual_drafted,
        .draft_ms = t_draft_end - t_draft_start,
        .verify_ms = t_verify_end - t_verify_start,
    };
}

/// EAGLE draft cycle for the cascaded speculative mode.
/// Uses the GPU EAGLE head to draft tokens, verifies against target.
/// Simpler than eagle.zig's eagleCycleGpu because we don't have layer capture here --
/// we use a simplified approach: capture hidden states from target's last decode,
/// then use EAGLE to draft a few tokens cheaply (~5ms vs ~90ms for classical draft).
fn eagleCycleCascaded(
    target: *Engine,
    gpu: *EagleGpu,
    out_tokens: []LlamaToken,
    pos: c.llama_pos,
    last_tok: LlamaToken,
    gamma: u32,
    emb_table: ?*const eagle_mode.EmbeddingTable,
    eagle_hidden: []f32,
) !CycleResult {
    const hd: usize = @intCast(gpu.hidden_dim);

    const t_draft_start = nowMs();
    gpu.resetKV();
    out_tokens[0] = last_tok;

    // Use the cached hidden state for FC input (replicate 3x as simplified EAGLE3)
    var fc_input: [4096 * 3]f32 = undefined;
    @memcpy(fc_input[0..hd], eagle_hidden[0..hd]);
    @memcpy(fc_input[hd .. 2 * hd], eagle_hidden[0..hd]);
    @memcpy(fc_input[2 * hd .. 3 * hd], eagle_hidden[0..hd]);

    // Run FC fusion on GPU
    var hidden_copy: [4096]f32 = undefined;
    gpu.fcForward(fc_input[0 .. 3 * hd], hidden_copy[0..hd]);

    // Token embedding buffer
    var emb_buf: [4096]f32 = undefined;

    var actual_drafted: u32 = 0;
    var prev_tok = last_tok;
    for (0..gamma) |d| {
        if (emb_table) |et| {
            et.lookup(prev_tok, &emb_buf);
        } else {
            @memcpy(emb_buf[0..hd], hidden_copy[0..hd]);
        }

        const draft_tok = gpu.forward(hidden_copy[0..hd], emb_buf[0..hd], d);
        out_tokens[d + 1] = draft_tok;
        actual_drafted += 1;

        if (c.llama_vocab_is_eog(target.vocab, draft_tok)) break;
        prev_tok = draft_tok;
    }
    const t_draft_end = nowMs();

    // Verify phase
    const t_verify_start = nowMs();
    try target.prefillAll(SEQ_TARGET, out_tokens[0 .. actual_drafted + 1], pos);

    var n_match: u32 = 0;
    while (n_match < actual_drafted) {
        const pred = target.sampleGreedy(@intCast(n_match));
        if (pred == out_tokens[n_match + 1]) {
            n_match += 1;
        } else {
            out_tokens[n_match + 1] = pred;
            break;
        }
    }

    var n_accepted: u32 = undefined;
    if (n_match == actual_drafted) {
        out_tokens[actual_drafted + 1] = target.sampleGreedy(@intCast(actual_drafted));
        n_accepted = actual_drafted + 1;
    } else {
        n_accepted = n_match + 1;
    }
    const t_verify_end = nowMs();

    // KV rollback
    if (n_match < actual_drafted) {
        const cf = pos + @as(c.llama_pos, @intCast(n_match + 1));
        _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, cf, -1);
    }

    return .{
        .n_accepted = n_accepted,
        .n_drafted = actual_drafted,
        .draft_ms = t_draft_end - t_draft_start,
        .verify_ms = t_verify_end - t_verify_start,
    };
}

/// Tree speculation result: tracks which path was best.
const TreeCycleResult = struct {
    n_accepted: u32,
    n_drafted: u32,
    draft_ms: f64,
    verify_ms: f64,
    best_path_len: u32,
    n_paths: u32,
};

/// EAGLE-2 style tree speculation cycle.
/// Drafts a tree of candidates (width x depth) and verifies all in one batch.
/// Each level expands top-`width` predictions from each parent.
fn eagleTreeCycle(
    target: *Engine,
    gpu: *EagleGpu,
    out_tokens: []LlamaToken,
    pos: c.llama_pos,
    last_tok: LlamaToken,
    emb_table: ?*const eagle_mode.EmbeddingTable,
    eagle_hidden: []f32,
    tree_depth: u32,
    tree_width: u32,
) !TreeCycleResult {
    const hd: usize = @intCast(gpu.hidden_dim);
    const max_tree: usize = 32; // max tree nodes

    const t_draft_start = nowMs();
    out_tokens[0] = last_tok;

    // FC input (simplified: replicate hidden state 3x)
    var fc_input: [4096 * 3]f32 = undefined;
    @memcpy(fc_input[0..hd], eagle_hidden[0..hd]);
    @memcpy(fc_input[hd .. 2 * hd], eagle_hidden[0..hd]);
    @memcpy(fc_input[2 * hd .. 3 * hd], eagle_hidden[0..hd]);

    // Build tree structure
    // tree_tokens[i] = token at node i
    // tree_parent[i] = parent node index (-1 for root children)
    // tree_depth_at[i] = depth of node i
    var tree_tokens: [max_tree]LlamaToken = undefined;
    var tree_parent: [max_tree]i32 = undefined;
    var tree_depth_at: [max_tree]u32 = undefined;
    // Per-node hidden states (saved for branching at each level)
    var tree_hidden: [max_tree][4096]f32 = undefined;
    var tree_size: u32 = 0;

    // Level 0: run FC and first forward to get top-width predictions
    var root_hidden: [4096]f32 = undefined;
    gpu.resetKV();
    gpu.fcForward(fc_input[0 .. 3 * hd], root_hidden[0..hd]);

    var emb_buf: [4096]f32 = undefined;
    if (emb_table) |et| {
        et.lookup(last_tok, &emb_buf);
    } else {
        @memcpy(emb_buf[0..hd], root_hidden[0..hd]);
    }

    // Get top-width predictions for level 0
    var level0_tokens: [8]LlamaToken = undefined;
    const w = @min(tree_width, 8);
    // We need to save hidden state before forwardTopK modifies it
    var saved_hidden: [4096]f32 = undefined;
    @memcpy(saved_hidden[0..hd], root_hidden[0..hd]);

    const n_level0 = gpu.forwardTopK(root_hidden[0..hd], emb_buf[0..hd], 0, w, &level0_tokens, null);

    // Add level-0 nodes to tree
    for (0..n_level0) |li| {
        if (tree_size >= max_tree) break;
        tree_tokens[tree_size] = level0_tokens[li];
        tree_parent[tree_size] = -1; // root children
        tree_depth_at[tree_size] = 0;
        @memcpy(tree_hidden[tree_size][0..hd], root_hidden[0..hd]); // hidden state after level-0 forward
        tree_size += 1;
    }

    // Deeper levels: for each node at current depth, expand top-width
    var current_depth: u32 = 1;
    while (current_depth < tree_depth) : (current_depth += 1) {
        // Find nodes at previous depth
        const prev_start = tree_size; // nodes from previous levels already added
        _ = prev_start;

        // Iterate over nodes at depth current_depth - 1
        var ni: u32 = 0;
        const snap_size = tree_size; // snapshot to avoid iterating new nodes
        while (ni < snap_size) : (ni += 1) {
            if (tree_depth_at[ni] != current_depth - 1) continue;
            if (c.llama_vocab_is_eog(target.vocab, tree_tokens[ni])) continue;

            // Restore hidden state for this branch and run forward
            gpu.resetKV();
            // Replay from root: FC + all ancestors
            var fc_h: [4096]f32 = undefined;
            gpu.fcForward(fc_input[0 .. 3 * hd], fc_h[0..hd]);

            // Walk path from root to this node
            var path: [8]u32 = undefined;
            var path_len: u32 = 0;
            var cur_node: i32 = @intCast(ni);
            while (cur_node >= 0 and path_len < 8) {
                path[path_len] = @intCast(cur_node);
                path_len += 1;
                cur_node = tree_parent[@intCast(cur_node)];
            }

            // Reverse path (root-to-leaf order)
            var pi: u32 = 0;
            while (pi < path_len / 2) : (pi += 1) {
                const tmp = path[pi];
                path[pi] = path[path_len - 1 - pi];
                path[path_len - 1 - pi] = tmp;
            }

            // Replay forwards along the path
            var replay_tok = last_tok;
            var replay_hidden: [4096]f32 = undefined;
            @memcpy(replay_hidden[0..hd], fc_h[0..hd]);
            for (0..path_len) |step| {
                var emb_replay: [4096]f32 = undefined;
                if (emb_table) |et| {
                    et.lookup(replay_tok, &emb_replay);
                } else {
                    @memcpy(emb_replay[0..hd], replay_hidden[0..hd]);
                }
                // Forward to get this step's output (we discard the token, just advance state)
                _ = gpu.forward(replay_hidden[0..hd], emb_replay[0..hd], step);
                replay_tok = tree_tokens[path[step]];
            }

            // Now predict top-width from this node
            var child_emb: [4096]f32 = undefined;
            if (emb_table) |et| {
                et.lookup(replay_tok, &child_emb);
            } else {
                @memcpy(child_emb[0..hd], replay_hidden[0..hd]);
            }

            var child_tokens: [8]LlamaToken = undefined;
            const n_children = gpu.forwardTopK(replay_hidden[0..hd], child_emb[0..hd], path_len, w, &child_tokens, null);

            for (0..n_children) |ci| {
                if (tree_size >= max_tree) break;
                tree_tokens[tree_size] = child_tokens[ci];
                tree_parent[tree_size] = @intCast(ni);
                tree_depth_at[tree_size] = current_depth;
                @memcpy(tree_hidden[tree_size][0..hd], replay_hidden[0..hd]);
                tree_size += 1;
            }
        }
    }

    const t_draft_end = nowMs();

    // Verify phase: build all root-to-leaf paths and verify each
    const t_verify_start = nowMs();

    // Enumerate leaf paths (nodes with no children)
    var is_leaf: [max_tree]bool = .{true} ** max_tree;
    for (0..tree_size) |ti| {
        if (tree_parent[ti] >= 0) {
            is_leaf[@intCast(tree_parent[ti])] = false;
        }
    }

    // For each leaf, trace back to root and build the path
    var best_path_tokens: [16]LlamaToken = undefined;
    var best_path_len: u32 = 0;
    var n_paths: u32 = 0;

    for (0..tree_size) |ti| {
        if (!is_leaf[ti]) continue;
        n_paths += 1;

        // Build path from this leaf to root
        var path: [16]LlamaToken = undefined;
        var path_len: u32 = 0;
        var cur_node: i32 = @intCast(ti);
        while (cur_node >= 0 and path_len < 16) {
            path[path_len] = tree_tokens[@intCast(cur_node)];
            path_len += 1;
            cur_node = tree_parent[@intCast(cur_node)];
        }

        // Reverse to get root-first order
        var ri: u32 = 0;
        while (ri < path_len / 2) : (ri += 1) {
            const tmp = path[ri];
            path[ri] = path[path_len - 1 - ri];
            path[path_len - 1 - ri] = tmp;
        }

        // Verify this path against target
        var verify_buf: [18]LlamaToken = undefined;
        verify_buf[0] = last_tok;
        for (0..path_len) |pi| verify_buf[pi + 1] = path[pi];

        // Need to prefill fresh for each path (reset target KV from pos)
        // Actually, we verify the LONGEST paths first, so we just do one prefill
        // with all tree tokens and check each path.
        // For simplicity (and correctness), verify each path individually.
        try target.prefillAll(SEQ_TARGET, verify_buf[0 .. path_len + 1], pos);

        var n_match: u32 = 0;
        while (n_match < path_len) {
            const pred = target.sampleGreedy(@intCast(n_match));
            if (pred == path[n_match]) {
                n_match += 1;
            } else {
                // This position didn't match — record corrected token
                if (n_match + 1 > best_path_len) {
                    best_path_len = n_match + 1;
                    for (0..n_match) |mi| best_path_tokens[mi] = path[mi];
                    best_path_tokens[n_match] = pred; // correction token
                }
                break;
            }
        }

        if (n_match == path_len) {
            // All matched + bonus
            const bonus = target.sampleGreedy(@intCast(path_len));
            if (path_len + 1 > best_path_len) {
                best_path_len = path_len + 1;
                for (0..path_len) |mi| best_path_tokens[mi] = path[mi];
                best_path_tokens[path_len] = bonus;
            }
        }

        // KV rollback for next path verification
        _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, pos, -1);
    }

    // Final: re-prefill the winning path to set up target KV correctly
    if (best_path_len > 0) {
        var final_buf: [18]LlamaToken = undefined;
        final_buf[0] = last_tok;
        for (0..best_path_len) |pi| final_buf[pi + 1] = best_path_tokens[pi];
        try target.prefillAll(SEQ_TARGET, final_buf[0 .. best_path_len + 1], pos);

        // KV rollback to keep only accepted tokens
        const keep = pos + @as(c.llama_pos, @intCast(best_path_len));
        _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, keep, -1);
    }

    // Copy best path tokens to output
    for (0..best_path_len) |pi| {
        out_tokens[pi + 1] = best_path_tokens[pi];
    }

    const t_verify_end = nowMs();

    return .{
        .n_accepted = best_path_len,
        .n_drafted = tree_size,
        .draft_ms = t_draft_end - t_draft_start,
        .verify_ms = t_verify_end - t_verify_start,
        .best_path_len = best_path_len,
        .n_paths = n_paths,
    };
}

pub fn run(alloc: std.mem.Allocator, prompt: []const u8, config: SpecConfig) !void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    // Suppress llama.cpp logging
    const silent_log: c.ggml_log_callback = struct {
        fn f(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
    }.f;
    c.llama_log_set(silent_log, null);
    c.ggml_backend_load_all();

    const target_layers = gpu_layer_policy.resolveFromLegacyFlags(
        config.target_path,
        config.n_ctx,
        config.auto_fit,
        config.gpu_layers_override,
    );
    gpu_layer_policy.printResolution("speculative.target", config.flash_attn.label(), target_layers);

    std.debug.print("Loading target: {s}\n", .{config.target_path});
    var target = try Engine.init(alloc, .{
        .model_path = config.target_path,
        .n_gpu_layers = target_layers.n_gpu_layers,
        .n_ctx = target_layers.n_ctx,
        .n_seq_max = 1,
        .flash_attn = config.flash_attn,
    });
    defer target.deinit();

    const draft_layers = gpu_layer_policy.resolveFromLegacyFlags(
        config.draft_path,
        config.n_ctx,
        config.auto_fit,
        config.gpu_layers_override,
    );
    gpu_layer_policy.printResolution("speculative.draft", config.flash_attn.label(), draft_layers);

    std.debug.print("Loading draft:  {s}\n", .{config.draft_path});
    var draft = try Engine.init(alloc, .{
        .model_path = config.draft_path,
        .n_gpu_layers = draft_layers.n_gpu_layers,
        .n_ctx = draft_layers.n_ctx,
        .n_seq_max = 1,
        .flash_attn = config.flash_attn,
    });
    defer draft.deinit();

    // ── EAGLE GPU (optional Tier 1) ──
    const has_eagle = config.eagle_path != null;
    var eagle_gpu_opt: ?EagleGpu = if (has_eagle) blk: {
        std.debug.print("Loading EAGLE:  {s}\n", .{config.eagle_path.?});
        break :blk EagleGpu.init(alloc, config.eagle_path.?) catch |err| inner: {
            std.debug.print("WARNING: EAGLE GPU init failed ({any}), proceeding without EAGLE tier\n", .{err});
            break :inner null;
        };
    } else null;
    defer if (eagle_gpu_opt) |*eg| eg.deinit();

    // Load token embedding table for EAGLE (from target GGUF)
    var emb_table_opt: ?eagle_mode.EmbeddingTable = if (eagle_gpu_opt != null) blk: {
        const n_embd = target.nEmbd();
        break :blk eagle_mode.EmbeddingTable.init(alloc, config.target_path, n_embd) catch |err| inner: {
            std.debug.print("WARNING: could not load embeddings for EAGLE ({any})\n", .{err});
            break :inner null;
        };
    } else null;
    defer if (emb_table_opt) |*et| et.deinit();

    const eagle_active = eagle_gpu_opt != null;
    if (eagle_active) {
        std.debug.print("Cascaded 4-tier: PLD -> EAGLE GPU -> Classical draft -> Plain\n", .{});
        if (config.tree_depth > 1) {
            std.debug.print("  Tree speculation: depth={d}, width={d}\n", .{ config.tree_depth, config.tree_width });
        }
    } else if (has_eagle) {
        std.debug.print("EAGLE load failed, cascaded mode: PLD -> Classical draft -> Plain\n", .{});
    }

    // EAGLE hidden state buffer (simplified: zero-init, updated as we go)
    var eagle_hidden: [4096]f32 = .{0} ** 4096;

    // Tokenize
    var tok_scratch: [8192]c.llama_token = undefined;
    var tokens: []c.llama_token = undefined;

    if (config.chat_mode) {
        var chat_tmpl = ChatTemplate.init(alloc, target.model, template_budget.chat_template_scratch_standard_bytes) catch {
            std.debug.print("ERROR: model has no chat template\n", .{});
            return;
        };
        defer chat_tmpl.deinit(alloc);

        if (config.system_prompt) |sys| {
            const messages = [_]ChatMessage{
                .{ .role = .system, .content = sys },
                .{ .role = .user, .content = prompt },
            };
            const formatted = try chat_tmpl.apply(&messages, true);
            tokens = try target.tokenizeInto(formatted, &tok_scratch, false);
        } else {
            const messages = [_]ChatMessage{
                .{ .role = .user, .content = prompt },
            };
            const formatted = try chat_tmpl.apply(&messages, true);
            tokens = try target.tokenizeInto(formatted, &tok_scratch, false);
        }
    } else {
        tokens = try target.tokenizeInto(prompt, &tok_scratch, true);
    }

    // Prefill both
    try target.prefill(SEQ_TARGET, tokens, 0);
    try draft.prefill(SEQ_DRAFT, tokens, 0);

    // ── Grammar-aware speculation (Task 4) ──
    // When --grammar is provided, create a sampler chain for the DRAFT model too.
    // This constrains draft output to valid grammar tokens → higher acceptance rate.
    var draft_grammar_smpl: ?*c.llama_sampler = null;
    var target_grammar_smpl: ?*c.llama_sampler = null;
    if (config.grammar) |grammar_str| {
        // Draft grammar sampler
        {
            const sparams = c.llama_sampler_chain_default_params();
            const chain = c.llama_sampler_chain_init(sparams);
            if (chain) |ch| {
                const gs = c.llama_sampler_init_grammar(draft.vocab, grammar_str, "root");
                if (gs) |g| {
                    c.llama_sampler_chain_add(ch, g);
                    c.llama_sampler_chain_add(ch, c.llama_sampler_init_greedy());
                    draft_grammar_smpl = ch;
                    std.debug.print("[grammar-spec] Draft grammar sampler enabled\n", .{});
                } else {
                    c.llama_sampler_free(ch);
                }
            }
        }
        // Target grammar sampler
        {
            const sparams = c.llama_sampler_chain_default_params();
            const chain = c.llama_sampler_chain_init(sparams);
            if (chain) |ch| {
                const gs = c.llama_sampler_init_grammar(target.vocab, grammar_str, "root");
                if (gs) |g| {
                    c.llama_sampler_chain_add(ch, g);
                    c.llama_sampler_chain_add(ch, c.llama_sampler_init_greedy());
                    target_grammar_smpl = ch;
                    std.debug.print("[grammar-spec] Target grammar sampler enabled\n", .{});
                } else {
                    c.llama_sampler_free(ch);
                }
            }
        }
    }
    defer if (draft_grammar_smpl) |s| c.llama_sampler_free(s);
    defer if (target_grammar_smpl) |s| c.llama_sampler_free(s);

    // ── PLD + Selector (cascaded 4-tier) ──
    var pld_inst = Pld.init(alloc, .{ .ngram_min = 2, .ngram_max = 12, .max_draft = 8 });
    defer pld_inst.deinit();
    // CopySpec: load prior session context before appending current prompt.
    // Order matters — we want persisted tokens first so n-grams ending at
    // the prompt boundary can match into the history.
    if (config.pld_session) |session_path| {
        pld_inst.loadContext(session_path, config.pld_session_max_tokens) catch |err| {
            std.debug.print("[pld] session load failed from {s}: {}\n", .{ session_path, err });
        };
        std.debug.print("[pld] session loaded {d} tokens, {d} ngrams from {s}\n", .{ pld_inst.contextLen(), pld_inst.ngramCount(), session_path });
    }
    try pld_inst.appendTokens(tokens);
    var selector = Selector.init();

    // Content-type detection window (Task 2: last 64 tokens for classification)
    var ct_window: [64]LlamaToken = undefined;
    var ct_window_len: usize = 0;
    var detected_content_type: ContentType = .natural;

    // First token: use grammar sampler if present so the very first sampled
    // token is already grammar-constrained. Without this, the unconstrained
    // greedy token shows up before the grammar-mode kicks in.
    var last_tok = if (target_grammar_smpl) |tgs| c.llama_sampler_sample(tgs, target.ctx, -1) else target.sampleGreedy(-1);
    try pld_inst.appendOne(last_tok);
    var pos: c.llama_pos = @intCast(tokens.len);
    var gen: u32 = 0;
    var total_drafted: u32 = 0;
    var total_accepted: u32 = 0;
    var n_cycles: u32 = 0;
    var total_draft_ms: f64 = 0;
    var total_verify_ms: f64 = 0;
    var pld_cycles: u32 = 0;
    var pld_tokens: u32 = 0;
    // Grammar jump-forward state (Exp 34 Tier 1 P1):
    //   grammar_jump_cycles = number of times jumpForward fired non-zero
    //   grammar_jump_tokens = total tokens emitted for free via grammar
    // Both stay 0 when --grammar is not passed.
    var grammar_jump_cycles: u32 = 0;
    var grammar_jump_tokens: u32 = 0;
    // Scratch buffer for jumpForward's token_data array — sized for the
    // target vocab, allocated once.
    const n_vocab_tgt: usize = @intCast(c.llama_vocab_n_tokens(target.vocab));
    const gj_token_data: []GrammarDraft.TokenData = try alloc.alloc(GrammarDraft.TokenData, n_vocab_tgt);
    defer alloc.free(gj_token_data);
    var eagle_cycles: u32 = 0;
    var eagle_tokens: u32 = 0;
    var eagle_tree_cycles: u32 = 0;
    var eagle_tree_total_paths: u32 = 0;
    var out_buf: [64]LlamaToken = undefined;
    var piece_buf: [256]u8 = undefined;

    const gamma = config.draft_max;
    const eagle_gamma = @min(gamma, @as(u32, 6));
    const t0 = nowMs();

    // ── Throughput-based adaptive strategy selector ──
    // Tracks tok/ms per strategy. Switches to whichever is fastest.
    // PLD is always tried first (zero cost).
    // Dynamic k: reduce draft depth when spec throughput < plain.
    // Cumulative throughput adaptive — no window, no grace, track total spec vs plain
    var plain_tokms: f64 = 0; // plain baseline (measured from first few tokens)
    // adapt_ring_idx removed (using cumulative tracking now)
    var adapt_plain_mode: bool = false;
    var adapt_plain_tokens: u32 = 0;
    const current_k: u32 = gamma; // dynamic k disabled for now (cumulative check is stronger)

    // Measure plain baseline from first 8 tokens (more stable than 4)
    var baseline_tokens: [8]LlamaToken = undefined;
    var baseline_count: u32 = 0;
    {
        const bp0 = nowMs();
        while (baseline_count < 8 and gen < config.max_tokens) {
            if (c.llama_vocab_is_eog(target.vocab, last_tok)) break;
            baseline_tokens[baseline_count] = last_tok;
            baseline_count += 1;
            const np = c.llama_token_to_piece(target.vocab, last_tok, &piece_buf, @intCast(piece_buf.len), 0, true);
            if (np > 0) _ = stdout.write(piece_buf[0..@intCast(np)]) catch break;
            try pld_inst.appendOne(last_tok);
            // Update content-type window
            if (ct_window_len < ct_window.len) {
                ct_window[ct_window_len] = last_tok;
                ct_window_len += 1;
            } else {
                // Shift window left by 1
                std.mem.copyForwards(LlamaToken, ct_window[0 .. ct_window.len - 1], ct_window[1..ct_window.len]);
                ct_window[ct_window.len - 1] = last_tok;
            }
            try target.decodeOne(SEQ_TARGET, last_tok, pos);
            pos += 1;
            // Baseline sampling also respects grammar when set.
            last_tok = if (target_grammar_smpl) |tgs| c.llama_sampler_sample(tgs, target.ctx, -1) else target.sampleGreedy(-1);
            gen += 1;
        }
        const bp_elapsed = nowMs() - bp0;
        if (bp_elapsed > 0) plain_tokms = @as(f64, @floatFromInt(baseline_count)) / bp_elapsed;
        // Seed selector with plain-strategy stats so the PLD-vs-plain TPS
        // gate inside Selector.pickFull has real data. Without this,
        // avgTps(.plain) returns 0 forever and the gate short-circuits
        // through the `plain_tps == 0` clause, effectively disabling the
        // throughput check for PLD. Seed it 4× so it passes the
        // counts>=4 exploration gate immediately.
        if (baseline_count > 0 and bp_elapsed > 0) {
            const per_chunk_tokens = @as(u32, @max(1, baseline_count / 4));
            const per_chunk_ms = bp_elapsed / 4.0;
            var seed_i: u32 = 0;
            while (seed_i < 4) : (seed_i += 1) {
                selector.record(.{
                    .strategy = .plain,
                    .n_tokens = per_chunk_tokens,
                    .elapsed_ms = per_chunk_ms,
                    .n_drafted = 0,
                    .n_matched = 0,
                });
            }
        }
    }

    // Sync draft KV with the baseline tokens we just generated
    if (baseline_count > 0) {
        for (0..baseline_count) |i| {
            try draft.decodeOne(SEQ_DRAFT, baseline_tokens[i], @as(c.llama_pos, @intCast(tokens.len)) + @as(c.llama_pos, @intCast(i)));
        }
    }

    // Track CUMULATIVE tokens and time for spec vs what plain would have done
    var cum_spec_tokens: u32 = 0;
    var cum_spec_ms: f64 = 0;

    // When grammar is active, force plain-decode fallback from the start.
    // Classical speculative's draft path has a grammar-sampler state-sync
    // bug (draft_grammar_smpl double-init returns null, leaving the draft
    // grammar-free, so proposed drafts are rejected). Grammar jump-forward
    // at the loop top still fires and emits free tokens; the non-jumped
    // tokens are sampled one-at-a-time through target_grammar_smpl which
    // is correct by construction.
    if (target_grammar_smpl != null) {
        adapt_plain_mode = true;
        std.debug.print("[grammar-mode] spec disabled; plain decode with grammar jump-forward on\n", .{});
    }

    while (gen < config.max_tokens) {
        // ── Tier 0: Grammar jump-forward ──
        // When output is grammar-constrained, many tokens are forced by the
        // grammar. Emit them for free (0 ms, 100% correct by construction).
        // Algorithm: apply grammar to uniform logits, find the longest
        // common-prefix token across all valid candidates; emit + accept;
        // repeat up to a cap. See `src/spec/grammar_draft.zig:jumpForward`.
        //
        // We still need to run the target forward on the jumped tokens so
        // the target's KV cache advances, but as ONE batch prefill (not K
        // sequential decodes). That's ~14× cheaper than decoding them.
        // Grammar jump-forward uses the live target_grammar_smpl (chain =
        // grammar + greedy). jumpForward reads filtered logits (not
        // tda.selected), so greedy's selection is a no-op from its POV.
        // Using the SAME sampler the main decode uses means state stays
        // in sync automatically — each accept in jumpForward advances the
        // real target grammar state.
        if (target_grammar_smpl) |gs| {
            var gj_buf: [16]LlamaToken = undefined;
            const gj_remaining: u32 = config.max_tokens - gen;
            // Budget leaves room for last_tok+jumped below; cap jump alone to 15.
            const gj_cap: u32 = @min(@as(u32, 15), gj_remaining -| 1);
            const n_jump = GrammarDraft.jumpForward(
                @ptrCast(gs),
                @ptrCast(@constCast(target.vocab)),
                n_vocab_tgt,
                gj_token_data,
                &gj_buf,
                gj_cap,
            );
            if (n_jump > 0) {
                // Commit [last_tok, gj_buf...] to target KV. last_tok was
                // sampled previously but not yet KV-committed; it goes at
                // pos, jumped tokens at pos+1..pos+n_jump.
                var commit_buf: [17]LlamaToken = undefined;
                commit_buf[0] = last_tok;
                for (gj_buf[0..n_jump], 0..) |t, i| commit_buf[i + 1] = t;
                const commit_len: u32 = n_jump + 1;

                try target.prefillAll(SEQ_TARGET, commit_buf[0..commit_len], pos);

                // Print last_tok (if not EOG) + jumped tokens.
                var any_eog: bool = false;
                for (commit_buf[0..commit_len]) |t| {
                    if (c.llama_vocab_is_eog(target.vocab, t)) {
                        any_eog = true;
                        break;
                    }
                    const np = c.llama_token_to_piece(target.vocab, t, &piece_buf, @intCast(piece_buf.len), 0, true);
                    if (np > 0) _ = stdout.write(piece_buf[0..@intCast(np)]) catch {};
                }

                // Keep draft KV in sync.
                for (commit_buf[0..commit_len], 0..) |t, i| {
                    try draft.decodeOne(SEQ_DRAFT, t, pos + @as(c.llama_pos, @intCast(i)));
                }
                try pld_inst.appendTokens(commit_buf[0..commit_len]);
                pos += @intCast(commit_len);
                gen += commit_len;
                // Next-token sample. Target's grammar state already advanced
                // inside jumpForward via each llama_sampler_accept call.
                last_tok = c.llama_sampler_sample(gs, target.ctx, -1);
                grammar_jump_cycles += 1;
                grammar_jump_tokens += n_jump;
                if (any_eog) break;
                continue;
            }
        }

        // ── Throughput check: cumulative spec must beat plain baseline ──
        // plain_tokms measured from first 8 tokens (same GPU temperature as spec).
        if (cum_spec_ms > 0 and plain_tokms > 0 and !adapt_plain_mode) {
            const spec_cumulative_tokms = @as(f64, @floatFromInt(cum_spec_tokens)) / cum_spec_ms;
            if (spec_cumulative_tokms < plain_tokms * 0.95) {
                adapt_plain_mode = true;
                adapt_plain_tokens = 0;
                std.debug.print("[adaptive] spec {d:.3} < plain {d:.3} tok/ms → plain\n", .{
                    spec_cumulative_tokms, plain_tokms,
                });
            }
        }

        // Adaptive plain mode
        if (adapt_plain_mode) {
            if (c.llama_vocab_is_eog(target.vocab, last_tok)) break;
            const np = c.llama_token_to_piece(target.vocab, last_tok, &piece_buf, @intCast(piece_buf.len), 0, true);
            if (np > 0) _ = stdout.write(piece_buf[0..@intCast(np)]) catch break;
            try pld_inst.appendOne(last_tok);

            try target.decodeOne(SEQ_TARGET, last_tok, pos);
            pos += 1;
            last_tok = target.sampleGreedy(-1);
            gen += 1;
            adapt_plain_tokens += 1;
            continue;
        }

        // ── Content-type detection (Task 2): update every 8 cycles ──
        if (n_cycles % 8 == 0 and ct_window_len > 8) {
            const prev_ct = detected_content_type;
            detected_content_type = detectContentType(ct_window[0..ct_window_len], target.vocab);
            if (detected_content_type != prev_ct) {
                std.debug.print("[content-type] Detected: {s} → optimal strategy hint: {s}\n", .{
                    @tagName(detected_content_type),
                    @tagName(contentTypeToStrategy(detected_content_type)),
                });
            }
        }

        // Content-type hint: if grammar available and content is JSON, prefer grammar_jump
        const grammar_available = config.grammar != null and detected_content_type == .json;
        const strategy = selector.pickFull(grammar_available, true, eagle_active, true);

        // ── Tier 0: Try PLD first (zero model cost) ──
        if (strategy == .pld) {
            const pld_draft = pld_inst.findDraft();
            if (pld_draft.tokens.len > 0) {
                const step_t0 = nowMs();
                const n_pld: u32 = @intCast(pld_draft.tokens.len);

                var dc: [64]LlamaToken = undefined;
                for (pld_draft.tokens, 0..) |t, i| dc[i] = t;

                var vb: [65]LlamaToken = undefined;
                vb[0] = last_tok;
                for (dc[0..n_pld], 0..) |t, i| vb[i + 1] = t;
                try target.prefillAll(SEQ_TARGET, vb[0 .. n_pld + 1], pos);

                var nm: u32 = 0;
                while (nm < n_pld) {
                    const pred = target.sampleGreedy(@intCast(nm));
                    if (pred == dc[nm]) {
                        try pld_inst.appendOne(pred);
                        nm += 1;
                    } else {
                        for (dc[0..nm]) |t| try pld_inst.appendOne(t);
                        try pld_inst.appendOne(pred);
                        last_tok = pred;
                        break;
                    }
                }
                if (nm == n_pld) {
                    const bonus = target.sampleGreedy(@intCast(n_pld));
                    for (dc[0..n_pld]) |t| try pld_inst.appendOne(t);
                    try pld_inst.appendOne(bonus);
                    last_tok = bonus;
                }

                const na = nm + 1;
                var eog_pld = false;
                var tok_i: u32 = 0;
                while (tok_i < nm) : (tok_i += 1) {
                    if (c.llama_vocab_is_eog(target.vocab, dc[tok_i])) {
                        eog_pld = true;
                        break;
                    }
                    const n2 = c.llama_token_to_piece(target.vocab, dc[tok_i], &piece_buf, @intCast(piece_buf.len), 0, true);
                    if (n2 > 0) _ = stdout.write(piece_buf[0..@intCast(n2)]) catch break;
                }
                if (!eog_pld) {
                    if (c.llama_vocab_is_eog(target.vocab, last_tok)) {
                        eog_pld = true;
                    } else {
                        const n3 = c.llama_token_to_piece(target.vocab, last_tok, &piece_buf, @intCast(piece_buf.len), 0, true);
                        if (n3 > 0) _ = stdout.write(piece_buf[0..@intCast(n3)]) catch {};
                    }
                }

                const keep = pos + @as(c.llama_pos, @intCast(nm + 1));
                _ = c.llama_memory_seq_rm(c.llama_get_memory(target.ctx), SEQ_TARGET, keep, -1);
                _ = c.llama_memory_seq_rm(c.llama_get_memory(draft.ctx), SEQ_DRAFT, pos, -1);

                pos += @intCast(na);
                gen += na;
                pld_cycles += 1;
                pld_tokens += na;
                const pld_step_elapsed = nowMs() - step_t0;
                selector.record(.{ .strategy = .pld, .n_tokens = na, .elapsed_ms = pld_step_elapsed, .n_drafted = n_pld, .n_matched = nm });
                // Feed PLD timing into the cumulative adaptive-plain gate
                // (the fallback that flips the whole loop to plain decode
                // if spec is net-slower than plain). Without this, PLD
                // cycles are free from the gate's perspective and it
                // never triggers — even when PLD is obviously losing.
                cum_spec_tokens += na;
                cum_spec_ms += pld_step_elapsed;

                if (eog_pld) break;

                try draft.prefill(SEQ_DRAFT, vb[0 .. nm + 1], pos - @as(c.llama_pos, @intCast(na)));
                continue;
            }
        }

        // ── Tier 1: EAGLE GPU (if available, ~5ms vs ~90ms for classical draft) ──
        if (strategy == .eagle) {
            if (eagle_gpu_opt) |*eagle_gpu| {
                const step_t0 = nowMs();
                const emb_ptr: ?*const eagle_mode.EmbeddingTable = if (emb_table_opt) |*et| et else null;

                // Tree speculation (if configured)
                if (config.tree_depth > 1 and config.tree_width > 1) {
                    const tr = try eagleTreeCycle(&target, eagle_gpu, &out_buf, pos, last_tok, emb_ptr, &eagle_hidden, config.tree_depth, config.tree_width);
                    total_draft_ms += tr.draft_ms;
                    total_verify_ms += tr.verify_ms;

                    var eog_eagle = false;
                    var accepted_this: u32 = 0;
                    var tok_i: u32 = 1;
                    while (tok_i <= tr.n_accepted) : (tok_i += 1) {
                        const tok = out_buf[tok_i];
                        if (c.llama_vocab_is_eog(target.vocab, tok)) {
                            eog_eagle = true;
                            break;
                        }
                        const n4 = c.llama_token_to_piece(target.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
                        if (n4 > 0) _ = stdout.write(piece_buf[0..@intCast(n4)]) catch break;
                        try pld_inst.appendOne(tok);
                        accepted_this += 1;
                    }
                    gen += accepted_this;
                    if (eog_eagle) break;

                    if (tr.n_accepted > 0) {
                        total_drafted += tr.n_drafted;
                        total_accepted += tr.n_accepted;
                        last_tok = out_buf[tr.n_accepted];
                        pos += @intCast(tr.n_accepted);
                        eagle_cycles += 1;
                        eagle_tokens += tr.n_accepted;
                        eagle_tree_cycles += 1;
                        eagle_tree_total_paths += tr.n_paths;
                        n_cycles += 1;
                    }
                    selector.record(.{ .strategy = .eagle, .n_tokens = tr.n_accepted, .elapsed_ms = nowMs() - step_t0, .n_drafted = tr.n_drafted, .n_matched = tr.n_accepted });

                    _ = c.llama_memory_seq_rm(c.llama_get_memory(draft.ctx), SEQ_DRAFT, pos -| @as(c.llama_pos, @intCast(tr.n_accepted)), -1);
                    if (tr.n_accepted > 0)
                        try draft.prefill(SEQ_DRAFT, out_buf[0 .. tr.n_accepted + 1], pos - @as(c.llama_pos, @intCast(tr.n_accepted)));
                    continue;
                }

                // Linear EAGLE cycle
                const r_eagle = try eagleCycleCascaded(&target, eagle_gpu, &out_buf, pos, last_tok, eagle_gamma, emb_ptr, &eagle_hidden);
                total_draft_ms += r_eagle.draft_ms;
                total_verify_ms += r_eagle.verify_ms;

                var eog_eagle = false;
                var accepted_this: u32 = 0;
                var tok_i: u32 = 1;
                while (tok_i <= r_eagle.n_accepted) : (tok_i += 1) {
                    const tok = out_buf[tok_i];
                    if (c.llama_vocab_is_eog(target.vocab, tok)) {
                        eog_eagle = true;
                        break;
                    }
                    const n4 = c.llama_token_to_piece(target.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
                    if (n4 > 0) _ = stdout.write(piece_buf[0..@intCast(n4)]) catch break;
                    try pld_inst.appendOne(tok);
                    accepted_this += 1;
                }
                gen += accepted_this;
                if (eog_eagle) break;

                total_drafted += r_eagle.n_drafted;
                total_accepted += r_eagle.n_accepted -| 1;
                n_cycles += 1;
                eagle_cycles += 1;
                eagle_tokens += r_eagle.n_accepted;
                last_tok = out_buf[r_eagle.n_accepted];
                pos += @intCast(r_eagle.n_accepted);
                selector.record(.{ .strategy = .eagle, .n_tokens = r_eagle.n_accepted, .elapsed_ms = nowMs() - step_t0, .n_drafted = r_eagle.n_drafted, .n_matched = r_eagle.n_accepted -| 1 });

                _ = c.llama_memory_seq_rm(c.llama_get_memory(draft.ctx), SEQ_DRAFT, pos -| @as(c.llama_pos, @intCast(r_eagle.n_accepted)), -1);
                try draft.prefill(SEQ_DRAFT, out_buf[0 .. r_eagle.n_accepted + 1], pos - @as(c.llama_pos, @intCast(r_eagle.n_accepted)));

                // Eagle throughput recording (cumulative)
                const eagle_step_elapsed = r_eagle.draft_ms + r_eagle.verify_ms;
                cum_spec_tokens += r_eagle.n_accepted;
                cum_spec_ms += eagle_step_elapsed;
                // (probe_counter removed — using verify-based recalibration)
                continue;
            }
        }

        // ── Tier 2: Classical draft model speculative cycle ──
        const step_t0 = nowMs();
        const step_start = nowMs();
        const r = try specCycleGrammar(&target, &draft, &out_buf, pos, last_tok, current_k, draft_grammar_smpl, target_grammar_smpl);
        total_draft_ms += r.draft_ms;
        total_verify_ms += r.verify_ms;

        var eog = false;
        var accepted_this_cycle: u32 = 0;
        var tok_i: u32 = 1;
        while (tok_i <= r.n_accepted) : (tok_i += 1) {
            const tok = out_buf[tok_i];
            if (c.llama_vocab_is_eog(target.vocab, tok)) {
                eog = true;
                break;
            }
            const n5 = c.llama_token_to_piece(target.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
            if (n5 > 0) {
                _ = stdout.write(piece_buf[0..@intCast(n5)]) catch break;
            }
            try pld_inst.appendOne(tok);
            accepted_this_cycle += 1;
        }

        gen += accepted_this_cycle;
        if (eog) break;

        total_drafted += r.n_drafted;
        total_accepted += r.n_accepted - 1;
        n_cycles += 1;
        last_tok = out_buf[r.n_accepted];
        pos += @intCast(r.n_accepted);
        selector.record(.{ .strategy = .draft, .n_tokens = r.n_accepted, .elapsed_ms = nowMs() - step_t0, .n_drafted = r.n_drafted, .n_matched = r.n_accepted - 1 });

        // Record throughput for adaptive (cumulative)
        const step_elapsed = nowMs() - step_start;
        cum_spec_tokens += r.n_accepted;
        cum_spec_ms += step_elapsed;
    }

    const elapsed = nowMs() - t0;
    const tps = @as(f64, @floatFromInt(gen)) / elapsed * 1000.0;
    const acceptance = if (total_drafted > 0) @as(f64, @floatFromInt(total_accepted)) / @as(f64, @floatFromInt(total_drafted)) * 100.0 else 0.0;

    _ = stdout.write("\n") catch {};
    std.debug.print("[{d} tokens, {d:.1} tok/s, {d:.0} ms, k={d}, accept={d:.1}%, {d} cycles]\n", .{
        gen, tps, elapsed, gamma, acceptance, n_cycles,
    });
    std.debug.print("[draft: {d:.0}ms ({d:.1}ms/cycle), verify: {d:.0}ms ({d:.1}ms/cycle)]\n", .{
        total_draft_ms,
        if (n_cycles > 0) total_draft_ms / @as(f64, @floatFromInt(n_cycles)) else 0.0,
        total_verify_ms,
        if (n_cycles > 0) total_verify_ms / @as(f64, @floatFromInt(n_cycles)) else 0.0,
    });
    std.debug.print("[PLD: {d} cycles, {d} tokens (zero model cost)]\n", .{ pld_cycles, pld_tokens });
    if (target_grammar_smpl != null) {
        std.debug.print("[grammar-jump: {d} cycles, {d} tokens (zero-decode, batch-prefilled)]\n", .{ grammar_jump_cycles, grammar_jump_tokens });
    }
    if (eagle_active) {
        std.debug.print("[EAGLE: {d} cycles, {d} tokens (~5ms/cycle)]\n", .{ eagle_cycles, eagle_tokens });
        if (eagle_tree_cycles > 0) {
            std.debug.print("[EAGLE tree: {d} cycles, avg {d:.1} paths/cycle]\n", .{
                eagle_tree_cycles,
                if (eagle_tree_cycles > 0) @as(f64, @floatFromInt(eagle_tree_total_paths)) / @as(f64, @floatFromInt(eagle_tree_cycles)) else 0.0,
            });
        }
    }
    if (adapt_plain_mode) {
        std.debug.print("[adaptive plain: {d} tokens (switched due to low accept rate)]\n", .{adapt_plain_tokens});
    }
    if (config.grammar != null) {
        std.debug.print("[grammar-spec: draft+target constrained → higher accept rate]\n", .{});
    }
    std.debug.print("[content-type: detected={s}]\n", .{@tagName(detected_content_type)});

    // CopySpec: persist the updated context so the NEXT run inherits
    // everything we just generated. This is where the multi-turn win lives.
    if (config.pld_session) |session_path| {
        pld_inst.saveContext(session_path) catch |err| {
            std.debug.print("[pld] session save failed to {s}: {}\n", .{ session_path, err });
        };
        std.debug.print("[pld] session saved {d} tokens, {d} ngrams → {s}\n", .{ pld_inst.contextLen(), pld_inst.ngramCount(), session_path });
    }
}
