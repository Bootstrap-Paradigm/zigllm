// infill.zig — Fill-in-the-middle (FIM) mode.
//
// Given prefix and suffix text, generates the middle portion.
// Uses the model's FIM special tokens (FIM_PRE, FIM_SUF, FIM_MID)
// and the llama_sampler_init_infill sampler for proper EOG handling.
//
// Token layout: [FIM_PRE] prefix_tokens [FIM_SUF] suffix_tokens [FIM_MID]
// The model then generates the infill between prefix and suffix.
//
// Requires a model trained with FIM support (e.g. CodeLlama, DeepSeek-Coder,
// Qwen2.5-Coder, StarCoder).

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const Engine = engine_mod.Engine;

pub const InfillConfig = struct {
    model_path: [:0]const u8,
    temperature: f32 = 0,
    max_tokens: u32 = 256,
    seed: u32 = 42,
    n_ctx: u32 = 4096,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
};

pub fn run(alloc: std.mem.Allocator, prefix_text: []const u8, suffix_text: []const u8, config: InfillConfig) !void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    // Suppress llama.cpp logging
    const silent_log: c.ggml_log_callback = struct {
        fn f(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
    }.f;
    c.llama_log_set(silent_log, null);
    c.ggml_backend_load_all();

    const gpu_layers = gpu_layer_policy.resolveFromLegacyFlags(
        config.model_path,
        config.n_ctx,
        config.auto_fit,
        config.gpu_layers_override,
    );
    gpu_layer_policy.printResolution("infill", config.flash_attn.label(), gpu_layers);

    var eng = Engine.init(alloc, .{
        .model_path = config.model_path,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = 1,
        .flash_attn = config.flash_attn,
    }) catch {
        std.debug.print("ERROR: failed to load model: {s}\n", .{config.model_path});
        return;
    };
    defer eng.deinit();

    // Get FIM special tokens
    const fim_pre = c.llama_vocab_fim_pre(eng.vocab);
    const fim_suf = c.llama_vocab_fim_suf(eng.vocab);
    const fim_mid = c.llama_vocab_fim_mid(eng.vocab);

    if (fim_pre < 0 or fim_suf < 0 or fim_mid < 0) {
        std.debug.print("ERROR: model does not support fill-in-middle (no FIM tokens in vocab)\n", .{});
        std.debug.print("  FIM_PRE={d}, FIM_SUF={d}, FIM_MID={d}\n", .{ fim_pre, fim_suf, fim_mid });
        return;
    }

    // Tokenize prefix and suffix (no BOS — we prepend FIM_PRE manually)
    var prefix_scratch: [4096]c.llama_token = undefined;
    const prefix_tokens = eng.tokenizeInto(prefix_text, &prefix_scratch, false) catch {
        std.debug.print("ERROR: failed to tokenize prefix\n", .{});
        return;
    };

    var suffix_scratch: [4096]c.llama_token = undefined;
    const suffix_tokens = eng.tokenizeInto(suffix_text, &suffix_scratch, false) catch {
        std.debug.print("ERROR: failed to tokenize suffix\n", .{});
        return;
    };

    // Build FIM token sequence: [FIM_PRE] prefix [FIM_SUF] suffix [FIM_MID]
    var tok_buf: [8192]c.llama_token = undefined;
    var n: usize = 0;

    tok_buf[n] = fim_pre;
    n += 1;
    @memcpy(tok_buf[n .. n + prefix_tokens.len], prefix_tokens);
    n += prefix_tokens.len;
    tok_buf[n] = fim_suf;
    n += 1;
    @memcpy(tok_buf[n .. n + suffix_tokens.len], suffix_tokens);
    n += suffix_tokens.len;
    tok_buf[n] = fim_mid;
    n += 1;

    const tokens = tok_buf[0..n];

    std.debug.print("[infill] prefix: {d} tokens, suffix: {d} tokens, total prompt: {d} tokens\n", .{
        prefix_tokens.len, suffix_tokens.len, tokens.len,
    });

    // Prefill
    eng.prefill(0, tokens, 0) catch {
        std.debug.print("ERROR: prefill failed\n", .{});
        return;
    };

    // Create sampler chain with infill sampler
    const sparams = c.llama_sampler_chain_default_params();
    const smpl = c.llama_sampler_chain_init(sparams) orelse return;
    defer c.llama_sampler_free(smpl);

    if (config.temperature == 0) {
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_greedy());
    } else {
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_top_k(40));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_top_p(0.9, 1));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_temp(config.temperature));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_dist(config.seed));
    }

    // Add infill sampler (handles EOG detection for FIM)
    c.llama_sampler_chain_add(smpl, c.llama_sampler_init_infill(eng.vocab));

    // Generate
    var tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
    var pos: c.llama_pos = @intCast(tokens.len);
    var piece_buf: [256]u8 = undefined;
    const t0 = std.time.nanoTimestamp();
    var gen_count: u32 = 0;

    while (gen_count < config.max_tokens) : (gen_count += 1) {
        if (c.llama_vocab_is_eog(eng.vocab, tok)) break;

        const pn = c.llama_token_to_piece(eng.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
        if (pn > 0) {
            _ = stdout.write(piece_buf[0..@intCast(pn)]) catch break;
        }

        eng.decodeOne(0, tok, pos) catch break;
        pos += 1;
        tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
    }

    const elapsed_ns = std.time.nanoTimestamp() - t0;
    const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
    const tps = if (elapsed_ms > 0) @as(f64, @floatFromInt(gen_count)) / elapsed_ms * 1000.0 else 0;

    _ = stdout.write("\n") catch {};
    std.debug.print("[infill: {d} tokens, {d:.1} tok/s, {d:.0} ms]\n", .{ gen_count, tps, elapsed_ms });
}
