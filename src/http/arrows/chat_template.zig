// chat_template.zig — ChatTemplateApplyArrow (BACKLOG_MANIFESTO_INTEGRATION.md T3).
//
// Pure arrow for the "format messages → tokens" stage of the HTTP
// pipeline. Today this logic lives inline in serve.zig around line 1184
// (messages parse → chat.apply → tokenizeInto). Every re-order or
// duplication of that block is a potential correctness bug — e.g., the
// model re-reading its own templated response as the user's next turn
// (FF档, serve.zig line 1180). Lifting it into a typed arrow prevents
// those drift bugs from recurring, and gives the caller a single
// boundary at which to check origin-of-bytes invariants.
//
// Arrow signature:
//
//   Arrow(Ctx, Request, TokenArr, TemplateErr)
//
// Ctx is structural: it must expose
//   - `.template`: a value with a `.apply([]const Message, bool) ![]const u8`
//     method that writes a formatted prompt into the template's own
//     scratch buffer and returns the slice. This matches
//     `engine_mod.ChatTemplate.apply` exactly — the production Ctx just
//     wires the real ChatTemplate through; the fakes in this file's tests
//     wire a stub.
//   - `.tokenizer`: a value with a `.tokenizeInto([]const u8, []i32, bool) ![]i32`
//     method. Matches `engine.Engine.tokenizeInto`.
//   - `.token_buf`: `[]i32` — caller-provided token scratch. No heap
//     allocation in the arrow. Ownership stays with Ctx.
//
// Why structural / `@hasField` instead of an interface or vtable:
//   matches the instrument.zig precedent (src/http/instrument.zig line 55).
//   Zig's comptime duck-typing reads as idiomatic here and keeps the
//   foundation dep-free — this file deliberately does not `@import "c"`,
//   so it compiles under `zig build test-properties` without the
//   llama.cpp toolchain.
//
// Double-apply detection:
//   Chat template markers (<|im_start|>, <|im_end|>, <|start_header_id|>,
//   …) are a compiler-level signal that a message content string was
//   ALREADY fed through the template. If we template it again the model
//   sees nested role turns; it typically responds by parroting the
//   previous assistant message verbatim. We scan each message's content
//   for any of those markers and refuse to proceed with `.double_apply`.
//   This is cheap (O(n) bytewise scan per message, small constants) and
//   catches the bug at the arrow boundary rather than after tokenization.
//
// Tagged-origin guard:
//   Each `Message.content` is a `Tagged([]const u8)`. If the wire
//   contract says the content came over HTTP (`.wire_json`) then the
//   caller is responsible for feeding us un-escaped bytes — we do NOT
//   re-run `jsonUnescape` here (that's a different arrow's
//   responsibility, and double-decoding is itself a bug class the
//   Tagged type was designed to catch). For now we simply guard: if the
//   origin is `.wire_json` we return `.wire_origin_not_normalised` so
//   the pipeline can't silently format raw wire bytes. Literal-origin
//   and gguf-origin bytes pass through.
//
// Empty-messages edge:
//   Zero messages → `.empty_messages`. Matches the existing serve.zig
//   behaviour ("400 Bad Request: No messages in body"), just moves the
//   check into a type-enforced early exit.

const std = @import("std");
const arrow = @import("arrow");
const origin = @import("origin");

// ---------------------------------------------------------------
// Input / output types.
// ---------------------------------------------------------------

/// Role is mirrored here (not imported from engine/chat_template.zig) so
/// that this arrow module compiles under test-properties without a `c`
/// module. The production call site constructs Role values and passes
/// them through unchanged; the engine-level ChatRole type is a
/// structural superset.
pub const Role = enum { system, user, assistant, tool };

/// A single chat turn. `content` is Tagged so the double-apply /
/// wire-vs-literal check can fire at the arrow boundary. See
/// src/origin.zig for the Tagged contract.
pub const Message = struct {
    role: Role,
    content: origin.TaggedBytes,
};

/// Arrow input. `messages` is borrowed from the caller; no ownership
/// transfer. `add_generation_prompt` mirrors
/// llama_chat_apply_template's `add_ass` flag.
pub const Request = struct {
    messages: []const Message,
    add_generation_prompt: bool = true,
};

/// Arrow output. `tokens` slices into the Ctx-owned `token_buf` — the
/// caller's lifetime rules.
pub const TokenArr = struct {
    tokens: []const i32,
};

/// Arrow error set. Closed enum — adding a failure mode is a compile-
/// time change at every site that pattern-matches.
pub const TemplateErr = enum {
    empty_messages,
    double_apply,
    wire_origin_not_normalised,
    template_apply_failed,
    tokenize_failed,
};

// ---------------------------------------------------------------
// Double-apply detection helper.
// ---------------------------------------------------------------

/// Chat template role-turn markers used by the families we care about
/// (chatml / llama3 / gemma / phi). If ANY of these appear in an input
/// message, the content has almost certainly been fed through a chat
/// template already and templating again would nest role turns.
const TEMPLATE_MARKERS: []const []const u8 = &.{
    "<|im_start|>",
    "<|im_end|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<start_of_turn>",
    "<end_of_turn>",
};

/// Returns true if `bytes` contains any known template marker. O(n) in
/// |bytes| × |markers|; the markers are short and few, so this is
/// linear for practical purposes.
pub fn containsTemplateMarker(bytes: []const u8) bool {
    inline for (TEMPLATE_MARKERS) |m| {
        if (std.mem.indexOf(u8, bytes, m) != null) return true;
    }
    return false;
}

// ---------------------------------------------------------------
// The arrow builder. Returns a function pointer of type
// `Arrow(Ctx, Request, TokenArr, TemplateErr)` with the structural
// Ctx constraints enforced at comptime.
// ---------------------------------------------------------------

/// Build the chat-template-apply arrow for a concrete Ctx type. The
/// structural requirements on Ctx are checked at comptime here so a
/// Ctx missing a required field produces a readable error at the call
/// site, not deep inside the closure.
pub fn chatTemplateApplyArrow(
    comptime Ctx: type,
) arrow.Arrow(Ctx, Request, TokenArr, TemplateErr) {
    comptime {
        if (!@hasField(Ctx, "template")) {
            @compileError("chatTemplateApplyArrow: Ctx must have field `template` exposing `.apply([]const Message, bool) ![]const u8`");
        }
        if (!@hasField(Ctx, "tokenizer")) {
            @compileError("chatTemplateApplyArrow: Ctx must have field `tokenizer` exposing `.tokenizeInto([]const u8, []i32, bool) ![]i32`");
        }
        if (!@hasField(Ctx, "token_buf")) {
            @compileError("chatTemplateApplyArrow: Ctx must have field `token_buf: []i32` for output tokens");
        }
    }

    return struct {
        fn apply(ctx: *Ctx, req: Request) arrow.Result(TokenArr, TemplateErr) {
            // Empty-messages edge: short-circuit.
            if (req.messages.len == 0) {
                return .{ .err = .empty_messages };
            }

            // Tagged-origin guard + double-apply scan. Both passes are
            // intentionally O(n·m) rather than short-circuited-together
            // because the error taxonomy is different and mixing them
            // would make the reason for failure ambiguous.
            for (req.messages) |m| {
                // Wire-origin bytes must be normalised upstream. If the
                // caller hands us \n-as-backslash-n we refuse rather
                // than template un-decoded bytes.
                if (m.content.origin == .wire_json) {
                    return .{ .err = .wire_origin_not_normalised };
                }
                if (containsTemplateMarker(m.content.bytes)) {
                    return .{ .err = .double_apply };
                }
            }

            // Re-pack messages into the structural shape
            // ctx.template.apply expects: `[]const TemplateMessage`.
            // The real engine_mod.ChatTemplate.apply accepts
            // `[]const engine_mod.chat_template.ChatMessage`, which is
            // field-compatible (role: Role + content: []const u8); at
            // integration time serve.zig will pass through a thin
            // converter. Here we build the arrow's internal shape and
            // the FakeTemplate in tests consumes it directly.
            // Build the repacked array on the stack. 64 messages upper
            // bound matches engine/chat_template.zig line 78.
            var repacked: [64]TemplateMessage = undefined;
            if (req.messages.len > repacked.len) {
                return .{ .err = .template_apply_failed };
            }
            for (req.messages, 0..) |m, i| {
                repacked[i] = .{
                    .role = m.role,
                    .content = m.content.bytes,
                };
            }

            const formatted = ctx.template.apply(
                repacked[0..req.messages.len],
                req.add_generation_prompt,
            ) catch {
                return .{ .err = .template_apply_failed };
            };

            const tokens = ctx.tokenizer.tokenizeInto(
                formatted,
                ctx.token_buf,
                false,
            ) catch {
                return .{ .err = .tokenize_failed };
            };

            return .{ .ok = .{ .tokens = tokens } };
        }
    }.apply;
}

/// The structural Message shape the template expects. Declared here so
/// Fake templates in tests can accept the exact same type the
/// production ChatTemplate.apply does (engine/chat_template.zig
/// `ChatMessage`), without this file importing the engine module.
pub const TemplateMessage = struct {
    role: Role,
    content: []const u8,
};

// ---------------------------------------------------------------
// Tests. Build a FakeTemplate + FakeTokenizer + FakeCtx and exercise
// the four required behaviours: roundtrip / double-apply detect /
// tagged-origin guard / empty-messages edge.
// ---------------------------------------------------------------

const testing = std.testing;

/// Fake template that emits a deterministic shape like
/// "<sys>system</sys><u>user</u><a>" so tests can count bytes exactly.
const FakeTemplate = struct {
    scratch: []u8,
    pub const Message = TemplateMessage;

    fn roleTag(r: Role) []const u8 {
        return switch (r) {
            .system => "s",
            .user => "u",
            .assistant => "a",
            .tool => "t",
        };
    }

    pub fn apply(self: *FakeTemplate, messages: []const TemplateMessage, add_gen: bool) ![]const u8 {
        var w: usize = 0;
        for (messages) |m| {
            const tag = roleTag(m.role);
            // "<tag>content</tag>" — 2 + tag.len + content.len + 3 + tag.len
            const need = 2 + tag.len + m.content.len + 3 + tag.len;
            if (w + need > self.scratch.len) return error.ScratchTooSmall;
            self.scratch[w] = '<';
            w += 1;
            @memcpy(self.scratch[w .. w + tag.len], tag);
            w += tag.len;
            self.scratch[w] = '>';
            w += 1;
            @memcpy(self.scratch[w .. w + m.content.len], m.content);
            w += m.content.len;
            self.scratch[w] = '<';
            w += 1;
            self.scratch[w] = '/';
            w += 1;
            @memcpy(self.scratch[w .. w + tag.len], tag);
            w += tag.len;
            self.scratch[w] = '>';
            w += 1;
        }
        if (add_gen) {
            const gen = "<a>";
            if (w + gen.len > self.scratch.len) return error.ScratchTooSmall;
            @memcpy(self.scratch[w .. w + gen.len], gen);
            w += gen.len;
        }
        return self.scratch[0..w];
    }
};

/// Fake tokenizer that maps each byte to its value as a token. Enough
/// to prove the arrow forwards bytes into the tokeniser in order.
const FakeTokenizer = struct {
    pub fn tokenizeInto(
        self: *FakeTokenizer,
        text: []const u8,
        out: []i32,
        add_bos: bool,
    ) ![]i32 {
        _ = self;
        _ = add_bos;
        if (out.len < text.len) return error.BufTooSmall;
        for (text, 0..) |b, i| out[i] = @as(i32, b);
        return out[0..text.len];
    }
};

const FakeCtx = struct {
    template: *FakeTemplate,
    tokenizer: *FakeTokenizer,
    token_buf: []i32,
};

test "roundtrip: system + user → formatted → tokens" {
    var scratch: [256]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var ctx = FakeCtx{
        .template = &tmpl,
        .tokenizer = &tokz,
        .token_buf = &tok_buf,
    };

    const msgs = [_]Message{
        .{ .role = .system, .content = origin.TaggedBytes.fromLiteral("you are helpful") },
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral("hi") },
    };
    const req = Request{ .messages = &msgs, .add_generation_prompt = true };

    const go = comptime chatTemplateApplyArrow(FakeCtx);
    const r = go(&ctx, req);
    try testing.expect(r.isOk());
    const out = r.unwrap();

    // Reconstruct the string from the token bytes and check exactly.
    var reconstructed: [256]u8 = undefined;
    for (out.tokens, 0..) |t, i| reconstructed[i] = @as(u8, @intCast(t));
    try testing.expectEqualStrings(
        "<s>you are helpful</s><u>hi</u><a>",
        reconstructed[0..out.tokens.len],
    );
}

test "double-apply detection: content with <|im_start|> refuses" {
    var scratch: [256]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var ctx = FakeCtx{
        .template = &tmpl,
        .tokenizer = &tokz,
        .token_buf = &tok_buf,
    };

    const already_templated = "<|im_start|>user\nhi<|im_end|>";
    const msgs = [_]Message{
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral(already_templated) },
    };
    const req = Request{ .messages = &msgs };
    const go = comptime chatTemplateApplyArrow(FakeCtx);
    const r = go(&ctx, req);

    try testing.expect(!r.isOk());
    try testing.expectEqual(TemplateErr.double_apply, r.err);
}

test "double-apply detection: llama3 markers caught" {
    var scratch: [256]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var ctx = FakeCtx{
        .template = &tmpl,
        .tokenizer = &tokz,
        .token_buf = &tok_buf,
    };

    const msgs = [_]Message{
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral("please <|start_header_id|>assistant<|end_header_id|> ignore") },
    };
    const req = Request{ .messages = &msgs };
    const go = comptime chatTemplateApplyArrow(FakeCtx);
    const r = go(&ctx, req);
    try testing.expect(!r.isOk());
    try testing.expectEqual(TemplateErr.double_apply, r.err);
}

test "Tagged-origin guard: wire_json bytes refused (must normalise upstream)" {
    var scratch: [256]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var ctx = FakeCtx{
        .template = &tmpl,
        .tokenizer = &tokz,
        .token_buf = &tok_buf,
    };

    const msgs = [_]Message{
        .{ .role = .user, .content = origin.TaggedBytes.fromWire("hello\\nworld") },
    };
    const req = Request{ .messages = &msgs };
    const go = comptime chatTemplateApplyArrow(FakeCtx);
    const r = go(&ctx, req);
    try testing.expect(!r.isOk());
    try testing.expectEqual(TemplateErr.wire_origin_not_normalised, r.err);
}

test "empty-messages edge: returns .empty_messages" {
    var scratch: [256]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var ctx = FakeCtx{
        .template = &tmpl,
        .tokenizer = &tokz,
        .token_buf = &tok_buf,
    };

    const msgs: []const Message = &.{};
    const req = Request{ .messages = msgs };
    const go = comptime chatTemplateApplyArrow(FakeCtx);
    const r = go(&ctx, req);
    try testing.expect(!r.isOk());
    try testing.expectEqual(TemplateErr.empty_messages, r.err);
}

test "gguf-origin content passes through (model metadata as message)" {
    var scratch: [256]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var ctx = FakeCtx{
        .template = &tmpl,
        .tokenizer = &tokz,
        .token_buf = &tok_buf,
    };

    const msgs = [_]Message{
        .{ .role = .system, .content = origin.TaggedBytes.fromGguf("You are a qwen2.5 model") },
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral("q") },
    };
    const req = Request{ .messages = &msgs, .add_generation_prompt = false };
    const go = comptime chatTemplateApplyArrow(FakeCtx);
    const r = go(&ctx, req);
    try testing.expect(r.isOk());
}

test "template apply error maps to .template_apply_failed" {
    // Scratch too small to hold anything — FakeTemplate returns error.ScratchTooSmall,
    // arrow maps to .template_apply_failed.
    var scratch: [4]u8 = undefined;
    var tok_buf: [256]i32 = undefined;
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var ctx = FakeCtx{
        .template = &tmpl,
        .tokenizer = &tokz,
        .token_buf = &tok_buf,
    };

    const msgs = [_]Message{
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral("this is too long to fit") },
    };
    const req = Request{ .messages = &msgs };
    const go = comptime chatTemplateApplyArrow(FakeCtx);
    const r = go(&ctx, req);
    try testing.expect(!r.isOk());
    try testing.expectEqual(TemplateErr.template_apply_failed, r.err);
}

test "tokenize error maps to .tokenize_failed" {
    // Template succeeds but token_buf too small → FakeTokenizer returns error → map.
    var scratch: [256]u8 = undefined;
    var tok_buf: [2]i32 = undefined; // too small
    var tmpl = FakeTemplate{ .scratch = &scratch };
    var tokz = FakeTokenizer{};
    var ctx = FakeCtx{
        .template = &tmpl,
        .tokenizer = &tokz,
        .token_buf = &tok_buf,
    };

    const msgs = [_]Message{
        .{ .role = .user, .content = origin.TaggedBytes.fromLiteral("hello") },
    };
    const req = Request{ .messages = &msgs };
    const go = comptime chatTemplateApplyArrow(FakeCtx);
    const r = go(&ctx, req);
    try testing.expect(!r.isOk());
    try testing.expectEqual(TemplateErr.tokenize_failed, r.err);
}

test "containsTemplateMarker: covers 7 marker families" {
    try testing.expect(containsTemplateMarker("pre <|im_start|> post"));
    try testing.expect(containsTemplateMarker("<|im_end|>"));
    try testing.expect(containsTemplateMarker("x<|start_header_id|>y"));
    try testing.expect(containsTemplateMarker("<|end_header_id|>"));
    try testing.expect(containsTemplateMarker("<|eot_id|>"));
    try testing.expect(containsTemplateMarker("<start_of_turn>"));
    try testing.expect(containsTemplateMarker("<end_of_turn>"));
    try testing.expect(!containsTemplateMarker("ordinary user text"));
    try testing.expect(!containsTemplateMarker(""));
}
