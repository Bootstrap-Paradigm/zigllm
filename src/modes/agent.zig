// agent.zig — In-process agent runtime with tool calling.
//
// Key insight from doc 115: KV cache stays warm across tool calls.
// No HTTP roundtrip. This is the "agent framework fusion" that SGLang
// was built for, but running entirely in-process.
//
// Agent loop:
//   1. prefill(system + user prompt + tool descriptions)
//   2. decode tokens, streaming to stdout
//   3. if tool_detect finds "<tool_call>" pattern:
//      a. extract tool name + args (JSON)
//      b. execute tool via std.process.Child
//      c. capture stdout as tool_result
//      d. inject "<tool_result>{result}</tool_result>" into context
//      e. continue decoding (KV cache preserved!)
//   4. if EOS: break
//
// CLI: zigllm agent --model 7B.gguf --tools tools.json "prompt"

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
const scheduler_mod = @import("scheduler");
const tool_detect = scheduler_mod.tool_detect;
const ToolCallBuffer = tool_detect.ToolCallBuffer;
const executor = @import("executor");

pub const AgentConfig = struct {
    model_path: [:0]const u8,
    tools_path: []const u8,
    temperature: f32 = 0,
    top_k: i32 = 40,
    top_p: f32 = 0.9,
    max_tokens: u32 = 2048,
    max_tool_rounds: u32 = 10,
    seed: u32 = 42,
    n_ctx: u32 = 8192,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
    system_prompt: ?[]const u8 = null,
    tool_timeout_ms: u32 = 30000,
    kv_defrag_trigger_ratio: ?f32 = null,
};

pub fn run(alloc: std.mem.Allocator, prompt: []const u8, config: AgentConfig) !void {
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
    gpu_layer_policy.printResolution("agent", config.flash_attn.label(), gpu_layers);
    const kv_defrag_trigger_ratio = try scheduler_budget.resolveKvDefragTriggerRatio(
        config.kv_defrag_trigger_ratio,
        scheduler_budget.interactive_kv_defrag_trigger_ratio_default,
    );
    std.debug.print(
        "[agent][scheduler-budget] kv_defrag_trigger_ratio={d:.3}\n",
        .{kv_defrag_trigger_ratio},
    );

    // Load tool definitions
    var tools = executor.loadToolsFile(alloc, config.tools_path) catch {
        std.debug.print("ERROR: failed to load tools from {s}\n", .{config.tools_path});
        return;
    };
    defer tools.deinit();

    std.debug.print("[agent] Loaded {d} tools:\n", .{tools.tools.len});
    for (tools.tools) |tool| {
        std.debug.print("  - {s}: {s}\n", .{ tool.name, tool.description });
    }

    // Initialize engine with generous context for multi-turn tool calls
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

    // Build system prompt with tool descriptions
    var tool_desc_buf: [template_budget.agent_tool_description_bytes]u8 = undefined;
    const tool_desc = tools.formatDescriptions(&tool_desc_buf);

    var system_buf: [template_budget.agent_system_prompt_bytes]u8 = undefined;
    var system_len: usize = 0;
    if (config.system_prompt) |sys| {
        @memcpy(system_buf[0..sys.len], sys);
        system_len = sys.len;
        system_buf[system_len] = '\n';
        system_len += 1;
    } else {
        const default_sys = "You are a helpful assistant with access to tools. ";
        @memcpy(system_buf[0..default_sys.len], default_sys);
        system_len = default_sys.len;
    }
    @memcpy(system_buf[system_len .. system_len + tool_desc.len], tool_desc);
    system_len += tool_desc.len;
    const system_prompt = system_buf[0..system_len];

    // Build initial messages
    const messages = [_]ChatMessage{
        .{ .role = .system, .content = system_prompt },
        .{ .role = .user, .content = prompt },
    };

    const formatted = chat.apply(&messages, true) catch {
        std.debug.print("ERROR: template apply failed\n", .{});
        return;
    };

    // Tokenize
    var tok_scratch: [template_budget.agent_prompt_token_scratch_tokens]c.llama_token = undefined;
    const tokens = eng.tokenizeInto(formatted, &tok_scratch, false) catch {
        std.debug.print("ERROR: tokenization failed\n", .{});
        return;
    };

    std.debug.print("[agent] Prompt: {d} tokens, starting generation...\n", .{tokens.len});

    // Prefill
    eng.prefill(0, tokens, 0) catch {
        std.debug.print("ERROR: prefill failed\n", .{});
        return;
    };

    // Create sampler
    const sparams = c.llama_sampler_chain_default_params();
    const smpl = c.llama_sampler_chain_init(sparams) orelse {
        std.debug.print("ERROR: sampler init failed\n", .{});
        return;
    };
    defer c.llama_sampler_free(smpl);

    if (config.temperature == 0) {
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_greedy());
    } else {
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_top_k(@intCast(config.top_k)));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_top_p(config.top_p, 1));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_temp(config.temperature));
        c.llama_sampler_chain_add(smpl, c.llama_sampler_init_dist(config.seed));
    }

    // Agent loop: decode → detect tool calls → execute → inject result → continue
    var pos: c.llama_pos = @intCast(tokens.len);
    var gen_count: u32 = 0;
    var tool_rounds: u32 = 0;
    var tool_buf = ToolCallBuffer.init();
    var piece_buf: [256]u8 = undefined;

    const t0 = std.time.nanoTimestamp();

    // Sample first token
    var tok = c.llama_sampler_sample(smpl, eng.ctx, -1);

    while (gen_count < config.max_tokens) {
        if (c.llama_vocab_is_eog(eng.vocab, tok)) {
            // Check if we were inside a tool call when EOS hit.
            // Qwen models emit <tool_call>{...} then EOS without </tool_call>.
            // Treat any buffered tool call content as complete.
            if (tool_buf.isInToolCall() and tool_buf.len > 0) {
                const raw_json = tool_buf.buf[0..tool_buf.len];
                // Parse name and arguments from the buffered JSON
                const name = extractToolField(raw_json, "\"name\"") orelse "";
                const args = extractToolArgs(raw_json, "\"arguments\"") orelse "{}";
                if (name.len > 0) {
                    tool_rounds += 1;
                    std.debug.print("\n[agent] Tool call #{d} (EOS-terminated): {s}({s})\n", .{ tool_rounds, name, args });

                    if (tool_rounds <= config.max_tool_rounds) {
                        if (tools.find(name)) |tool_def| {
                            var result = executor.executeTool(alloc, tool_def, args, config.tool_timeout_ms) catch {
                                std.debug.print("[agent] Tool execution failed\n", .{});
                                break;
                            };
                            defer executor.freeResult(alloc, &result);

                            var result_text = result.stdout;
                            while (result_text.len > 0 and (result_text[result_text.len - 1] == '\n' or result_text[result_text.len - 1] == '\r')) {
                                result_text = result_text[0 .. result_text.len - 1];
                            }
                            std.debug.print("[agent] Tool result: {s}\n", .{result_text});

                            // Inject tool result and continue
                            var inject_buf2: [template_budget.agent_tool_injection_bytes]u8 = undefined;
                            const inject2 = std.fmt.bufPrint(&inject_buf2, "</tool_call>\n<tool_response>\n{s}\n</tool_response>\n", .{result_text}) catch break;
                            var inject_tok_buf2: [template_budget.agent_tool_injection_token_scratch_tokens]c.llama_token = undefined;
                            const inject_tokens2 = eng.tokenizeInto(inject2, &inject_tok_buf2, false) catch break;
                            eng.prefill(0, inject_tokens2, pos) catch break;
                            pos += @intCast(inject_tokens2.len);
                            tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
                            tool_buf.reset();
                            continue;
                        }
                    }
                }
            }
            break;
        }

        // Detokenize
        const n = c.llama_token_to_piece(eng.vocab, tok, &piece_buf, @intCast(piece_buf.len), 0, true);
        if (n > 0) {
            const text = piece_buf[0..@intCast(n)];

            // Feed to tool detector
            if (tool_buf.feed(text)) |tc| {
                // Tool call detected!
                tool_rounds += 1;
                std.debug.print("\n[agent] Tool call #{d}: {s}({s})\n", .{ tool_rounds, tc.name, tc.arguments });

                if (tool_rounds > config.max_tool_rounds) {
                    std.debug.print("[agent] Max tool rounds ({d}) reached, stopping.\n", .{config.max_tool_rounds});
                    break;
                }

                // Find the tool
                if (tools.find(tc.name)) |tool_def| {
                    // Execute the tool
                    var result = executor.executeTool(
                        alloc,
                        tool_def,
                        tc.arguments,
                        config.tool_timeout_ms,
                    ) catch {
                        std.debug.print("[agent] Tool execution failed\n", .{});
                        continue;
                    };
                    defer executor.freeResult(alloc, &result);

                    // Trim trailing whitespace from result
                    var result_text = result.stdout;
                    while (result_text.len > 0 and (result_text[result_text.len - 1] == '\n' or result_text[result_text.len - 1] == '\r')) {
                        result_text = result_text[0 .. result_text.len - 1];
                    }

                    std.debug.print("[agent] Tool result: {s}\n", .{result_text});

                    // Inject tool result into context
                    // Format: <tool_result>RESULT</tool_result>
                    // Then add assistant continuation marker
                    var inject_buf: [template_budget.agent_tool_injection_bytes]u8 = undefined;
                    const inject = std.fmt.bufPrint(&inject_buf, "\n<tool_result>{s}</tool_result>\n", .{result_text}) catch {
                        std.debug.print("[agent] Inject buffer overflow\n", .{});
                        break;
                    };

                    // Tokenize the injection
                    var inject_tok_buf: [template_budget.agent_tool_injection_token_scratch_tokens]c.llama_token = undefined;
                    const inject_tokens = eng.tokenizeInto(inject, &inject_tok_buf, false) catch {
                        std.debug.print("[agent] Failed to tokenize tool result\n", .{});
                        break;
                    };

                    // Prefill the injection into the SAME sequence
                    // KV cache is preserved! This is the key insight.
                    eng.prefill(0, inject_tokens, pos) catch {
                        std.debug.print("[agent] Failed to prefill tool result\n", .{});
                        break;
                    };
                    pos += @intCast(inject_tokens.len);

                    // Sample next token after injection
                    tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
                    tool_buf.reset();
                    continue;
                } else {
                    std.debug.print("[agent] Unknown tool: {s}\n", .{tc.name});
                    // Inject error as tool result
                    var err_buf: [512]u8 = undefined;
                    const err_msg = std.fmt.bufPrint(&err_buf, "\n<tool_result>ERROR: unknown tool '{s}'</tool_result>\n", .{tc.name}) catch break;
                    var err_tok_buf: [256]c.llama_token = undefined;
                    const err_tokens = eng.tokenizeInto(err_msg, &err_tok_buf, false) catch break;
                    eng.prefill(0, err_tokens, pos) catch break;
                    pos += @intCast(err_tokens.len);
                    tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
                    tool_buf.reset();
                    continue;
                }
            }

            // Stream text to stdout (unless we're inside a tool call marker)
            if (!tool_buf.isInToolCall() and !tool_buf.isPartialMarker()) {
                _ = stdout.write(text) catch break;
            }
        }

        // Decode next token
        eng.decodeOne(0, tok, pos) catch break;
        pos += 1;
        gen_count += 1;
        tok = c.llama_sampler_sample(smpl, eng.ctx, -1);
    }

    const elapsed_ns = std.time.nanoTimestamp() - t0;
    const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000.0;
    const tps = if (elapsed_ms > 0) @as(f64, @floatFromInt(gen_count)) / elapsed_ms * 1000.0 else 0;

    _ = stdout.write("\n") catch {};
    std.debug.print("[agent] {d} tokens, {d:.1} tok/s, {d:.0} ms, {d} tool calls\n", .{ gen_count, tps, elapsed_ms, tool_rounds });
}

/// Extract a JSON string value after a key (e.g., "name" from {"name":"date"}).
fn extractToolField(json: []const u8, key: []const u8) ?[]const u8 {
    const key_pos = std.mem.indexOf(u8, json, key) orelse return null;
    const after_key = key_pos + key.len;
    var p = after_key;
    while (p < json.len and (json[p] == ':' or json[p] == ' ' or json[p] == '"')) : (p += 1) {}
    if (p > 0 and json[p - 1] == '"') {
        const start = p;
        const end = std.mem.indexOfPos(u8, json, start, "\"") orelse return null;
        return json[start..end];
    }
    return null;
}

/// Extract a JSON value (object or string) after a key.
fn extractToolArgs(json: []const u8, key: []const u8) ?[]const u8 {
    const key_pos = std.mem.indexOf(u8, json, key) orelse return null;
    var p = key_pos + key.len;
    while (p < json.len and (json[p] == ':' or json[p] == ' ')) : (p += 1) {}
    if (p >= json.len) return null;

    const start = p;
    if (json[start] == '{') {
        var depth: u32 = 0;
        var i = start;
        while (i < json.len) : (i += 1) {
            if (json[i] == '{') depth += 1;
            if (json[i] == '}') {
                depth -= 1;
                if (depth == 0) return json[start .. i + 1];
            }
        }
        // Unclosed brace — return what we have
        return json[start..json.len];
    } else if (json[start] == '"') {
        const end = std.mem.indexOfPos(u8, json, start + 1, "\"") orelse return null;
        return json[start .. end + 1];
    }
    return null;
}
