// backend_ggml.zig — llama.cpp forward pass backend
//
// Uses llama.h C API for tokenization, forward pass (KV cache + Metal offload),
// sampling, and detokenization. Uses minja for chat template rendering.

const std = @import("std");

/// Sampling / generation config (standalone, not imported from main).
pub const Config = struct {
    model_path: ?[*:0]const u8 = null,
    temperature: f32 = 0,
    top_k: i32 = 40,
    top_p: f32 = 0.9,
    max_tokens: u32 = 256,
    seed: u32 = 42,
};

const c = @cImport({
    @cInclude("llama.h");
});

// Minja (chat template)
extern "c" fn minja_render(template_src: [*:0]const u8, context_json: [*:0]const u8) ?[*:0]u8;
extern "c" fn minja_free(s: [*:0]u8) void;

// ============================================================================
// Defaults
// ============================================================================

const DEFAULT_GGUF_PATH: [*:0]const u8 = "/tmp/gguf/SmolLM-135M-Instruct.Q4_K_M.gguf";
const CHAT_TEMPLATE = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

// ============================================================================
// Public interface
// ============================================================================

const Self = @This();

model: *c.llama_model,
ctx: *c.llama_context,
vocab: *const c.llama_vocab,

pub fn init(config: Config) !Self {
    // Suppress llama.cpp verbose logging to stderr
    const silent_log: c.ggml_log_callback = struct {
        fn f(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
    }.f;
    c.llama_log_set(silent_log, null);

    c.ggml_backend_load_all();
    c.llama_backend_init();

    const model_path = config.model_path orelse DEFAULT_GGUF_PATH;

    var mparams = c.llama_model_default_params();
    mparams.n_gpu_layers = -1; // offload all layers to GPU

    const model = c.llama_model_load_from_file(model_path, mparams) orelse return error.ModelLoadFailed;

    const vocab = c.llama_model_get_vocab(model) orelse return error.VocabFailed;

    var cparams = c.llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;

    const ctx = c.llama_init_from_model(model, cparams) orelse {
        c.llama_model_free(model);
        return error.ContextFailed;
    };

    return .{ .model = model, .ctx = ctx, .vocab = vocab };
}

pub fn deinit(self: *Self) void {
    c.llama_free(self.ctx);
    c.llama_model_free(self.model);
    c.llama_backend_free();
}

pub fn chat(self: *Self, user_message: []const u8, config: Config) !void {
    const stdout_file = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    // ---- Step 1: Render chat template via minja ----
    var json_buf: [4096]u8 = undefined;
    var json_stream = std.io.fixedBufferStream(&json_buf);
    const json_writer = json_stream.writer();
    try json_writer.writeAll("{\"messages\":[{\"role\":\"user\",\"content\":\"");
    for (user_message) |ch_byte| {
        switch (ch_byte) {
            '"' => try json_writer.writeAll("\\\""),
            '\\' => try json_writer.writeAll("\\\\"),
            '\n' => try json_writer.writeAll("\\n"),
            '\t' => try json_writer.writeAll("\\t"),
            else => try json_writer.writeByte(ch_byte),
        }
    }
    try json_writer.writeAll("\"}],\"add_generation_prompt\":true}");
    const json_len = json_stream.pos;
    json_buf[json_len] = 0;
    const json_z: [*:0]const u8 = @ptrCast(&json_buf);

    const rendered_ptr = minja_render(CHAT_TEMPLATE, json_z) orelse return error.TemplateRenderFailed;
    defer minja_free(rendered_ptr);

    const rendered_len = std.mem.len(rendered_ptr);
    const rendered_slice = rendered_ptr[0..rendered_len];

    if (rendered_len >= 6 and std.mem.eql(u8, rendered_slice[0..6], "ERROR:")) {
        _ = stdout_file.write(rendered_slice) catch 0;
        _ = stdout_file.write("\n") catch 0;
        return error.TemplateRenderFailed;
    }

    // ---- Step 2: Tokenize using llama.h ----
    var ids_buf: [1024]c.llama_token = undefined;
    const n_tokens = c.llama_tokenize(
        self.vocab,
        rendered_ptr, // already null-terminated C string
        @intCast(rendered_len),
        &ids_buf,
        @intCast(ids_buf.len),
        false, // add_special = false (template already has special tokens)
        true, // parse_special = true (recognize <|im_start|> etc)
    );
    if (n_tokens <= 0) return error.TokenizationFailed;

    // ---- Step 3: Create sampler (greedy or temperature-based) ----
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

    // ---- Step 4: Prefill ----
    var batch = c.llama_batch_get_one(&ids_buf, n_tokens);
    const decode_ret = c.llama_decode(self.ctx, batch);
    if (decode_ret != 0) return error.DecodeFailed;

    // ---- Step 5: Decode loop ----
    var gen_count: u32 = 0;
    while (gen_count < config.max_tokens) : (gen_count += 1) {
        const id = c.llama_sampler_sample(smpl, self.ctx, -1);

        // Check end of generation
        if (c.llama_vocab_is_eog(self.vocab, id)) break;

        // Detokenize and stream
        var buf: [256]u8 = undefined;
        const n = c.llama_token_to_piece(self.vocab, id, &buf, @intCast(buf.len), 0, true);
        if (n > 0) {
            _ = stdout_file.write(buf[0..@intCast(n)]) catch 0;
        }

        // Prepare next token for decode
        var next_token = [_]c.llama_token{id};
        batch = c.llama_batch_get_one(&next_token, 1);
        const ret = c.llama_decode(self.ctx, batch);
        if (ret != 0) return error.DecodeFailed;
    }

    _ = stdout_file.write("\n") catch 0;
}
