// chat.zig — Interactive multi-turn chat mode.
//
// Reads user input from stdin, applies the model's chat template,
// generates a response, and loops. Maintains conversation history
// via KV cache (no re-prefill of past turns).

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const engine_mod = @import("engine");
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const scheduler_budget = @import("../runtime/scheduler_budget.zig");
const template_budget = @import("../runtime/template_budget.zig");
const Engine = engine_mod.Engine;
const ChatTemplate = engine_mod.ChatTemplate;
const ChatMessage = engine_mod.chat_template.ChatMessage;

pub const ChatConfig = struct {
    model_path: [:0]const u8,
    temperature: f32 = 0,
    top_k: i32 = 40,
    top_p: f32 = 0.9,
    max_tokens: u32 = 512,
    seed: u32 = 42,
    n_ctx: u32 = 4096,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
    system_prompt: ?[]const u8 = null,
    kv_defrag_trigger_ratio: ?f32 = null,
};

pub fn run(alloc: std.mem.Allocator, config: ChatConfig) !void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    const stdin = std.fs.File{ .handle = std.posix.STDIN_FILENO };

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
    gpu_layer_policy.printResolution("chat", config.flash_attn.label(), gpu_layers);
    const kv_defrag_trigger_ratio = try scheduler_budget.resolveKvDefragTriggerRatio(
        config.kv_defrag_trigger_ratio,
        scheduler_budget.interactive_kv_defrag_trigger_ratio_default,
    );
    std.debug.print(
        "[chat][scheduler-budget] kv_defrag_trigger_ratio={d:.3}\n",
        .{kv_defrag_trigger_ratio},
    );

    var eng = Engine.init(alloc, .{
        .model_path = config.model_path,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = 1,
        .flash_attn = config.flash_attn,
        .defrag_thold = kv_defrag_trigger_ratio,
    }) catch {
        std.debug.print("ERROR: failed to load model: {s}\n", .{config.model_path});
        return;
    };
    defer eng.deinit();

    var chat = ChatTemplate.init(alloc, eng.model, template_budget.chat_template_scratch_interactive_bytes) catch {
        std.debug.print("ERROR: model has no chat template\n", .{});
        return;
    };
    defer chat.deinit(alloc);

    // Create sampler
    const sparams = c.llama_sampler_chain_default_params();
    const smpl = c.llama_sampler_chain_init(sparams) orelse return error.SamplerFailed;
    defer c.llama_sampler_free(smpl);

    if (config.temperature == 0) {
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_greedy());
    } else {
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_top_k(@intCast(config.top_k)));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_top_p(config.top_p, 1));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_temp(config.temperature));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_dist(config.seed));
    }

    std.debug.print("zigllm interactive chat (model: {s})\n", .{config.model_path});
    if (config.system_prompt) |sys| {
        std.debug.print("System: {s}\n", .{sys});
    }
    std.debug.print("Type your message, press Enter. Ctrl-D to quit.\n\n", .{});

    // Conversation history (Zig 0.15 ArrayList: no init, pass alloc to methods)
    var history: std.ArrayList(ChatMessage) = .empty;
    defer history.deinit(alloc);

    // Prepend system prompt if provided
    if (config.system_prompt) |sys| {
        const sys_owned = try alloc.dupe(u8, sys);
        try history.append(alloc, .{ .role = .system, .content = sys_owned });
    }

    // Running KV cache position
    var kv_pos: c.llama_pos = 0;

    var input_buf: [4096]u8 = undefined;

    while (true) {
        _ = stdout.write("> ") catch break;

        const line = readLine(&stdin, &input_buf) orelse break;
        if (line.len == 0) continue;

        // Add user message to history
        const user_content = try alloc.dupe(u8, line);
        try history.append(alloc, .{ .role = .user, .content = user_content });

        // Format full conversation
        const formatted = chat.apply(history.items, true) catch {
            std.debug.print("ERROR: template apply failed\n", .{});
            continue;
        };

        // Tokenize full conversation
        var tok_scratch: [16384]c.llama_token = undefined;
        const all_tokens = eng.tokenizeInto(formatted, &tok_scratch, false) catch {
            std.debug.print("ERROR: tokenization failed\n", .{});
            continue;
        };

        // Only prefill new tokens
        const new_start: usize = @intCast(kv_pos);
        if (new_start < all_tokens.len) {
            const new_tokens = all_tokens[new_start..];
            eng.prefill(0, new_tokens, kv_pos) catch {
                std.debug.print("ERROR: prefill failed\n", .{});
                continue;
            };
        }

        // Decode
        var piece_buf: [256]u8 = undefined;
        var tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
        var pos: c.llama_pos = @intCast(all_tokens.len);
        var gen_count: u32 = 0;

        // Collect response
        var response: std.ArrayList(u8) = .empty;
        defer response.deinit(alloc);

        while (gen_count < config.max_tokens) : (gen_count += 1) {
            if (c.llama_vocab_is_eog(eng.vocab, tok)) break;

            const n = c.llama_token_to_piece(eng.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
            if (n > 0) {
                const piece = piece_buf[0..@intCast(n)];
                _ = stdout.write(piece) catch break;
                try response.appendSlice(alloc, piece);
            }

            eng.decodeOne(0, tok, pos) catch break;
            pos += 1;
            tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
        }

        _ = stdout.write("\n") catch {};

        // Add assistant response to history
        const resp_owned = try response.toOwnedSlice(alloc);
        try history.append(alloc, .{ .role = .assistant, .content = resp_owned });

        kv_pos = pos;
    }

    // Free history content
    for (history.items) |msg| {
        alloc.free(@constCast(msg.content));
    }
}

/// Read a line from stdin into buf, returns slice up to newline, or null on EOF.
fn readLine(file: *const std.fs.File, buf: []u8) ?[]const u8 {
    var len: usize = 0;
    while (len < buf.len) {
        const n = file.read(buf[len .. len + 1]) catch return null;
        if (n == 0) {
            if (len == 0) return null; // EOF with no data
            return buf[0..len];
        }
        if (buf[len] == '\n') return buf[0..len];
        len += 1;
    }
    return buf[0..len];
}
