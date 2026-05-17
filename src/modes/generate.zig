// generate.zig — Single prompt generation mode.
//
// Uses exp 31 Engine for proper model/context/batch management with flash_attn.
// Applies the model's built-in chat template (from GGUF metadata).
// Streams tokens to stdout as they are decoded.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const Engine = engine_mod.Engine;
const ChatTemplate = engine_mod.ChatTemplate;
const ChatMessage = engine_mod.chat_template.ChatMessage;
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const template_budget = @import("../runtime/template_budget.zig");

pub const GenerateConfig = struct {
    model_path: [:0]const u8,
    temperature: f32 = 0,
    top_k: i32 = 40,
    top_p: f32 = 0.9,
    max_tokens: u32 = 256,
    seed: u32 = 42,
    n_ctx: u32 = 4096,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
    chat_mode: bool = true,
    // LoRA adapter (optional)
    lora_path: ?[*:0]const u8 = null,
    lora_scale: f32 = 1.0,
    // Grammar constrained sampling (optional, BNF string)
    grammar: ?[*:0]const u8 = null,
    // System prompt (prepended as system message)
    system_prompt: ?[]const u8 = null,
    // Warmup: pre-load all weights to GPU before first decode
    warmup: bool = false,
    // State save/load for session persistence
    save_state: ?[*:0]const u8 = null,
    load_state: ?[*:0]const u8 = null,
    // Auto GPU fit: auto-configure n_ctx and n_gpu_layers
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
};

pub fn run(alloc: std.mem.Allocator, prompt: []const u8, config: GenerateConfig) !void {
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
    gpu_layer_policy.printResolution("generate", config.flash_attn.label(), gpu_layers);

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

    // Warmup: pre-load all model weights to GPU
    if (config.warmup) {
        std.debug.print("[warmup] Pre-loading weights to GPU...\n", .{});
        c.llama_set_warmup(eng.ctx, true);
        // Do a dummy decode to trigger weight loading
        var warmup_batch = c.llama_batch_init(1, 0, 1);
        defer c.llama_batch_free(warmup_batch);
        warmup_batch.n_tokens = 1;
        warmup_batch.token[0] = 0; // BOS or any token
        warmup_batch.pos[0] = 0;
        warmup_batch.n_seq_id[0] = 1;
        warmup_batch.seq_id[0][0] = 0;
        warmup_batch.logits[0] = 0;
        _ = c.llama_decode(eng.ctx, warmup_batch);
        c.llama_set_warmup(eng.ctx, false);
        // Clear the KV cache from the warmup decode
        _ = c.llama_memory_seq_rm(c.llama_get_memory(eng.ctx), 0, -1, -1);
        std.debug.print("[warmup] Done\n", .{});
    }

    // State load: restore session from a previous save
    if (config.load_state) |state_path| {
        const path_z: [:0]const u8 = std.mem.sliceTo(state_path, 0);
        var load_tokens: [8192]c.llama_token = undefined;
        var n_loaded: usize = 0;
        const ok = c.llama_state_load_file(
            eng.ctx,
            path_z.ptr,
            &load_tokens,
            load_tokens.len,
            &n_loaded,
        );
        if (ok) {
            std.debug.print("[load-state] Restored {d} tokens from {s}\n", .{ n_loaded, path_z });
        } else {
            std.debug.print("[load-state] WARNING: failed to load state from {s}\n", .{path_z});
        }
    }

    // LoRA adapter (if specified)
    var lora_adapter: ?*c.llama_adapter_lora = null;
    if (config.lora_path) |lp| {
        lora_adapter = c.llama_adapter_lora_init(eng.model, lp);
        if (lora_adapter) |adapter| {
            var adapters_arr = [_]*c.llama_adapter_lora{adapter};
            var scales = [_]f32{config.lora_scale};
            _ = c.llama_set_adapters_lora(eng.ctx, @ptrCast(&adapters_arr), 1, &scales);
            std.debug.print("LoRA adapter loaded: scale={d:.2}\n", .{config.lora_scale});
        } else {
            std.debug.print("WARNING: failed to load LoRA adapter\n", .{});
        }
    }
    defer if (lora_adapter) |adapter| c.llama_adapter_lora_free(adapter);

    // Tokenize
    var tok_scratch: [8192]c.llama_token = undefined;
    var tokens: []c.llama_token = undefined;

    if (config.chat_mode) {
        var chat_tmpl = ChatTemplate.init(alloc, eng.model, template_budget.chat_template_scratch_standard_bytes) catch {
            std.debug.print("ERROR: model has no chat template in GGUF metadata\n", .{});
            return;
        };
        defer chat_tmpl.deinit(alloc);

        if (config.system_prompt) |sys| {
            const messages = [_]ChatMessage{
                .{ .role = .system, .content = sys },
                .{ .role = .user, .content = prompt },
            };
            const formatted = try chat_tmpl.apply(&messages, true);
            tokens = try eng.tokenizeInto(formatted, &tok_scratch, false);
        } else {
            const messages = [_]ChatMessage{
                .{ .role = .user, .content = prompt },
            };
            const formatted = try chat_tmpl.apply(&messages, true);
            tokens = try eng.tokenizeInto(formatted, &tok_scratch, false);
        }
    } else {
        tokens = try eng.tokenizeInto(prompt, &tok_scratch, true);
    }

    // Prefill
    try eng.prefill(0, tokens, 0);

    // Create sampler
    const sparams = c.llama_sampler_chain_default_params();
    const smpl = c.llama_sampler_chain_init(sparams) orelse return error.SamplerFailed;
    defer c.llama_sampler_free(smpl);

    // Grammar constrained sampling (if specified, add BEFORE other samplers)
    if (config.grammar) |grammar_str| {
        const grammar_sampler = c.llama_sampler_init_grammar(eng.vocab, grammar_str, "root");
        if (grammar_sampler) |gs| {
            c.llama_sampler_chain_add(smpl, gs);
            std.debug.print("Grammar constrained sampling enabled\n", .{});
        }
    }

    if (config.temperature == 0) {
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_greedy());
    } else {
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_top_k(@intCast(config.top_k)));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_top_p(config.top_p, 1));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_temp(config.temperature));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_dist(config.seed));
    }

    // Sample first token from prefill logits
    var tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
    var pos: c.llama_pos = @intCast(tokens.len);
    var piece_buf: [256]u8 = undefined;

    // Timing
    const t0 = std.time.nanoTimestamp();
    var gen_count: u32 = 0;

    // Async pipeline: llama_decode is async on Metal (exp 31 finding).
    // We overlap CPU work (detokenize + write + sample) with GPU decode.
    //
    // Flow: decode(tok_n) [async GPU] → detokenize(tok_n-1) [CPU] → write [CPU]
    //       → get_logits(tok_n) [auto-sync] → sample → repeat
    //
    // First iteration has no "previous token" to output, so we decode first.
    try eng.decodeOne(0, tok, pos);
    pos += 1;

    while (gen_count < config.max_tokens) : (gen_count += 1) {
        if (c.llama_vocab_is_eog(eng.vocab, tok)) break;

        // CPU work while GPU is computing next decode:
        // Detokenize and stream the CURRENT token (GPU is busy with next)
        const n = c.llama_token_to_piece(eng.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
        if (n > 0) {
            _ = stdout.write(piece_buf[0..@intCast(n)]) catch break;
        }

        // Sample from the decode we submitted (this calls llama_get_logits internally → auto-sync GPU)
        tok = c.llama_sampler_sample(smpl, eng.ctx, -1);

        // Immediately submit next decode (async, GPU starts while we loop back to CPU work)
        if (gen_count + 1 < config.max_tokens and !c.llama_vocab_is_eog(eng.vocab, tok)) {
            try eng.decodeOne(0, tok, pos);
            pos += 1;
        }
    }

    const elapsed_ns = std.time.nanoTimestamp() - t0;
    const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
    const tps = if (elapsed_ms > 0) @as(f64, @floatFromInt(gen_count)) / elapsed_ms * 1000.0 else 0;

    _ = stdout.write("\n") catch {};
    std.debug.print("[{d} tokens, {d:.1} tok/s, {d:.0} ms]\n", .{ gen_count, tps, elapsed_ms });

    // State save: persist full session state to disk
    if (config.save_state) |state_path| {
        const path_z: [:0]const u8 = std.mem.sliceTo(state_path, 0);
        const ok = c.llama_state_save_file(
            eng.ctx,
            path_z.ptr,
            tokens.ptr,
            tokens.len,
        );
        if (ok) {
            std.debug.print("[save-state] Session saved to {s}\n", .{path_z});
        } else {
            std.debug.print("[save-state] WARNING: failed to save state to {s}\n", .{path_z});
        }
    }
}
