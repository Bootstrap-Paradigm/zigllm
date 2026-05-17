// chat_template.zig — Apply the model's chat template to format messages.
//
// Zero heap allocation. Uses a pre-allocated scratch buffer.
//
// Flow:
//   1. Read model's template from GGUF via llama_model_chat_template(model, NULL)
//   2. Build array of llama_chat_message { role, content }
//   3. Call llama_chat_apply_template(tmpl, messages, n, add_ass, buf, len)
//   4. Returns slice into buf with the formatted prompt string
//
// Research notes (exp 31 Phase 3 chat_template PLAN.md):
//   - tmpl=NULL defaults to "chatml", NOT the model's template. Must pass explicitly.
//   - Pass buf=NULL, length=0 first to probe needed size (if scratch too small).
//   - llama_chat_message is { const char* role, const char* content } — C strings.
//   - add_ass=true appends "<|im_start|>assistant\n" (or equivalent).

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

pub const ChatRole = enum {
    system,
    user,
    assistant,
    tool,

    pub fn toCStr(self: ChatRole) [*:0]const u8 {
        return switch (self) {
            .system => "system",
            .user => "user",
            .assistant => "assistant",
            .tool => "tool",
        };
    }
};

pub const ChatMessage = struct {
    role: ChatRole,
    content: []const u8, // caller-owned, UTF-8
};

pub const ChatTemplate = struct {
    model: *c.llama_model,
    /// Template string from GGUF. Owned by llama_model, don't free.
    tmpl: [*:0]const u8,
    /// Pre-allocated buffer for formatted output.
    scratch: []u8,

    /// Init from a loaded model. Reads the template from GGUF metadata.
    /// `chat_template_scratch_bytes` is the byte budget for one combined
    /// scratch region that holds both NUL-terminated message copies and the
    /// rendered template output.
    pub fn init(alloc: std.mem.Allocator, model: *c.llama_model, chat_template_scratch_bytes: usize) !ChatTemplate {
        const tmpl_ptr = c.llama_model_chat_template(model, null);
        const tmpl: [*:0]const u8 = tmpl_ptr orelse return error.NoTemplate;

        const scratch = try alloc.alloc(u8, chat_template_scratch_bytes);
        return .{ .model = model, .tmpl = tmpl, .scratch = scratch };
    }

    pub fn deinit(self: *ChatTemplate, alloc: std.mem.Allocator) void {
        alloc.free(self.scratch);
    }

    /// Apply the chat template to a message array. Returns the formatted
    /// string as a slice of the scratch buffer. Zero heap allocation.
    ///
    /// add_generation_prompt: if true, appends the assistant turn marker
    /// so the model knows to start generating.
    pub fn apply(
        self: *ChatTemplate,
        messages: []const ChatMessage,
        add_generation_prompt: bool,
    ) ![]const u8 {
        var c_messages: [64]c.llama_chat_message = undefined;
        const output_capacity = try packMessages(self.scratch, messages, &c_messages);
        const buf_len: i32 = @intCast(output_capacity);

        const n = c.llama_chat_apply_template(
            self.tmpl,
            &c_messages,
            messages.len,
            add_generation_prompt,
            self.scratch.ptr,
            buf_len,
        );

        if (n < 0) return error.TemplateApplyFailed;
        if (n > buf_len) return error.ScratchTooSmall;

        return self.scratch[0..@intCast(n)];
    }

    /// Exact scratch bytes required for this message set on the current model
    /// template. This uses temporary heap storage only for diagnostics/probing.
    pub fn probeRequiredScratchBytes(
        self: *const ChatTemplate,
        alloc: std.mem.Allocator,
        messages: []const ChatMessage,
        add_generation_prompt: bool,
    ) !usize {
        const content_bytes = try messageContentBytes(messages);
        const content_buf = try alloc.alloc(u8, content_bytes);
        defer alloc.free(content_buf);

        var c_messages: [64]c.llama_chat_message = undefined;
        const output_capacity = try packMessages(content_buf, messages, &c_messages);
        std.debug.assert(output_capacity == 0);

        const n = c.llama_chat_apply_template(
            self.tmpl,
            &c_messages,
            messages.len,
            add_generation_prompt,
            null,
            0,
        );

        if (n < 0) return error.TemplateApplyFailed;
        return content_bytes + @as(usize, @intCast(n));
    }
};

fn packMessages(
    scratch: []u8,
    messages: []const ChatMessage,
    c_messages: *[64]c.llama_chat_message,
) !usize {
    if (messages.len > 64) return error.TooManyMessages;

    var content_end: usize = scratch.len;
    var i: usize = 0;
    while (i < messages.len) : (i += 1) {
        const content = messages[i].content;
        if (content_end < content.len + 1) return error.ScratchTooSmall;
        content_end -= content.len + 1;
        @memcpy(scratch[content_end .. content_end + content.len], content);
        scratch[content_end + content.len] = 0;

        c_messages[i] = .{
            .role = messages[i].role.toCStr(),
            .content = @ptrCast(&scratch[content_end]),
        };
    }

    return content_end;
}

fn messageContentBytes(messages: []const ChatMessage) !usize {
    if (messages.len > 64) return error.TooManyMessages;

    var total: usize = 0;
    for (messages) |message| {
        total = std.math.add(usize, total, message.content.len + 1) catch return error.ScratchTooSmall;
    }
    return total;
}
