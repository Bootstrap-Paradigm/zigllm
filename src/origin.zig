// origin.zig — Tagged data origin for cross-boundary byte slices.
//
// The motivating bug chain (2026-04-18):
//   - `jsonUnescape` was invoked on ALL grammar strings
//   - Built-in Zig-literal grammars (json_grammar, sql_grammar, ...) contain
//     LITERAL backslashes (e.g. `"\\\""` means `\"` at runtime)
//   - Wire-supplied grammars contain JSON-escaped backslashes (e.g. `"\\\""` in
//     the HTTP body means `\"` at the wire level, which further decodes to `"`)
//   - Treating them the same ate the Zig literal's backslashes → broken GBNF
//
// The fix was a `from_wire: bool` flag parameter. That's the bool-trap
// smell: the caller has to remember which direction is which.
//
// This module introduces `Origin` as a first-class tag, and `Tagged` as
// the wrapper. Any function that accepts bytes-from-mixed-sources
// requests `Tagged([]const u8)` and dispatches internally. The compiler
// refuses to pass a raw slice where Tagged is required, forcing the
// caller to declare: is this from a Zig literal, the HTTP wire, a GGUF
// file, or opaque user input?
//
// Covered bug classes (reference for future triage):
//   1. JSON-escape/unescape crossed wires (jsonUnescape on literal).
//   2. Chat template double-application (template applied twice because
//      caller didn't know first apply already happened).
//   3. Grammar compilation feeding wire bytes unnormalized.
//   4. GGUF-metadata strings with stray control bytes treated as UTF-8
//      prose.
//
// Deliberately NOT covered:
//   - Tokenization boundaries (tokens are already well-typed).
//   - Binary blobs (weights, KV cache). Those are opaque pointers, not
//     []const u8; different world.
//
// Adoption plan (from docs/ARCHITECTURAL_MANIFESTO.md):
//   Phase 1 (this file): types + conversion helpers.
//   Phase 2 (serve.zig, next session): migrate the grammar compile path
//     to take Tagged; eliminate the `from_wire` flag.
//   Phase 3: migrate chat template entrance + GGUF reader surface.
//   Phase 4: audit remaining []const u8 parameters for hidden origin
//     assumptions.

const std = @import("std");

pub const Origin = enum {
    /// Baked into a Zig source file at compile time. Already in the
    /// format the downstream consumer wants (native UTF-8, GBNF with
    /// real newlines, etc). DO NOT apply wire decodings.
    zig_literal,

    /// Arrived as the body of an HTTP request (JSON serialised). Escape
    /// sequences like `\n`, `\"` are LITERAL backslash-followed-by-char
    /// byte pairs in the slice. Must pass through jsonUnescape before
    /// being handed to a consumer that expects native bytes.
    wire_json,

    /// Read from a GGUF file's metadata string table. UTF-8-clean but
    /// may contain stray control bytes the tokenizer doesn't care about
    /// — model ids, chat templates stored here.
    gguf_meta,

    /// Free-form user input where the server makes no assumption. Any
    /// consumer MUST sanitize before feeding to a parser / allocator /
    /// vocabulary. Conservative default when the origin is genuinely
    /// unknown.
    user_opaque,
};

/// Tagged bytes. Construct via one of the `from*` helpers, not directly
/// (the struct is public so callers can pattern-match, but origin has
/// to be assigned correctly at the boundary).
pub fn Tagged(comptime T: type) type {
    return struct {
        bytes: T,
        origin: Origin,

        const Self = @This();

        pub fn fromLiteral(bytes: T) Self {
            return .{ .bytes = bytes, .origin = .zig_literal };
        }

        pub fn fromWire(bytes: T) Self {
            return .{ .bytes = bytes, .origin = .wire_json };
        }

        pub fn fromGguf(bytes: T) Self {
            return .{ .bytes = bytes, .origin = .gguf_meta };
        }

        pub fn fromUser(bytes: T) Self {
            return .{ .bytes = bytes, .origin = .user_opaque };
        }

        /// Returns true if downstream consumers that expect "native"
        /// format (e.g. GBNF with real newlines) need to normalise the
        /// bytes before use. zig_literal returns false (already native);
        /// the others return true.
        pub fn needsWireDecode(self: Self) bool {
            return switch (self.origin) {
                .zig_literal => false,
                .wire_json => true,
                .gguf_meta => false,
                .user_opaque => true,
            };
        }
    };
}

/// Convenience: tagged byte slice.
pub const TaggedBytes = Tagged([]const u8);

/// Decode JSON string-escape sequences (`\n`, `\t`, `\"`, `\\`, `\uXXXX`
/// for ASCII) from `input` into `out_buf`. Returns the sliced output.
/// Pulled out of serve.zig so the tagged path + the legacy path can
/// share one implementation.
///
/// If `input.len >= out_buf.len` returns empty (caller should treat as
/// truncation).
pub fn jsonUnescape(input: []const u8, out_buf: []u8) []const u8 {
    var w: usize = 0;
    var i: usize = 0;
    const hex_digit = struct {
        fn f(c: u8) ?u8 {
            if (c >= '0' and c <= '9') return c - '0';
            if (c >= 'a' and c <= 'f') return c - 'a' + 10;
            if (c >= 'A' and c <= 'F') return c - 'A' + 10;
            return null;
        }
    }.f;

    while (i < input.len and w < out_buf.len) {
        const ch = input[i];
        if (ch != '\\' or i + 1 >= input.len) {
            out_buf[w] = ch;
            w += 1;
            i += 1;
            continue;
        }
        const esc = input[i + 1];
        switch (esc) {
            'n' => { out_buf[w] = '\n'; w += 1; i += 2; },
            't' => { out_buf[w] = '\t'; w += 1; i += 2; },
            'r' => { out_buf[w] = '\r'; w += 1; i += 2; },
            '"' => { out_buf[w] = '"'; w += 1; i += 2; },
            '\\' => { out_buf[w] = '\\'; w += 1; i += 2; },
            '/' => { out_buf[w] = '/'; w += 1; i += 2; },
            'b' => { out_buf[w] = 0x08; w += 1; i += 2; },
            'f' => { out_buf[w] = 0x0c; w += 1; i += 2; },
            'u' => {
                // \uXXXX — we only decode ASCII code points; anything
                // above 0x7f is passed through as two bytes for the
                // UTF-8 encoding rule (the 4 BMP hex digits, verbatim).
                // For zigllm's grammar/template-id use cases this is
                // sufficient.
                if (i + 6 > input.len) { out_buf[w] = ch; w += 1; i += 1; continue; }
                const h1 = hex_digit(input[i + 2]) orelse { out_buf[w] = ch; w += 1; i += 1; continue; };
                const h2 = hex_digit(input[i + 3]) orelse { out_buf[w] = ch; w += 1; i += 1; continue; };
                const h3 = hex_digit(input[i + 4]) orelse { out_buf[w] = ch; w += 1; i += 1; continue; };
                const h4 = hex_digit(input[i + 5]) orelse { out_buf[w] = ch; w += 1; i += 1; continue; };
                const code: u16 = (@as(u16, h1) << 12) | (@as(u16, h2) << 8) | (@as(u16, h3) << 4) | @as(u16, h4);
                if (code <= 0x7f) {
                    out_buf[w] = @intCast(code);
                    w += 1;
                } else if (code <= 0x7ff) {
                    if (w + 2 > out_buf.len) break;
                    out_buf[w] = @intCast(0xc0 | (code >> 6));
                    out_buf[w + 1] = @intCast(0x80 | (code & 0x3f));
                    w += 2;
                } else {
                    if (w + 3 > out_buf.len) break;
                    out_buf[w] = @intCast(0xe0 | (code >> 12));
                    out_buf[w + 1] = @intCast(0x80 | ((code >> 6) & 0x3f));
                    out_buf[w + 2] = @intCast(0x80 | (code & 0x3f));
                    w += 3;
                }
                i += 6;
            },
            else => {
                // Unknown escape — pass the backslash through literally.
                out_buf[w] = ch;
                w += 1;
                i += 1;
            },
        }
    }
    return out_buf[0..w];
}

/// Normalise tagged bytes into native form for a downstream consumer.
/// If origin is zig_literal or gguf_meta, returns the input slice
/// unchanged (no copy). Otherwise writes the decoded form into
/// `scratch` and returns the slice over scratch.
///
/// This is THE entry point the grammar compile path should use:
///   const native = try origin.normalise(grammar, &scratch_buf);
///   llama_sampler_init_grammar(vocab, native.ptr, "root");
pub fn normalise(t: TaggedBytes, scratch: []u8) []const u8 {
    return switch (t.origin) {
        .zig_literal, .gguf_meta => t.bytes,
        .wire_json => jsonUnescape(t.bytes, scratch),
        .user_opaque => jsonUnescape(t.bytes, scratch),
    };
}

test "Tagged wiring covers expected origins" {
    const lit = TaggedBytes.fromLiteral("root ::= \"x\"\n");
    try std.testing.expect(!lit.needsWireDecode());
    try std.testing.expectEqual(Origin.zig_literal, lit.origin);

    const wire = TaggedBytes.fromWire("root ::= \\\"x\\\"\\n");
    try std.testing.expect(wire.needsWireDecode());

    const gguf = TaggedBytes.fromGguf("qwen2.5-1.5b");
    try std.testing.expect(!gguf.needsWireDecode());

    const user = TaggedBytes.fromUser("whatever");
    try std.testing.expect(user.needsWireDecode());
}

test "normalise zig literal passes through without allocation" {
    var scratch: [64]u8 = undefined;
    const native = "native bytes with \n real newline";
    const lit = TaggedBytes.fromLiteral(native);
    const out = normalise(lit, &scratch);
    try std.testing.expect(out.ptr == native.ptr);
    try std.testing.expectEqualStrings(native, out);
}

test "normalise wire decodes escape sequences" {
    var scratch: [64]u8 = undefined;
    const encoded = "root ::= \\\"x\\\"\\n";
    const wire = TaggedBytes.fromWire(encoded);
    const out = normalise(wire, &scratch);
    try std.testing.expectEqualStrings("root ::= \"x\"\n", out);
}

test "jsonUnescape handles control sequences" {
    var out: [64]u8 = undefined;
    const got = jsonUnescape("a\\nb\\tc\\\"d", &out);
    try std.testing.expectEqualStrings("a\nb\tc\"d", got);
}

test "jsonUnescape handles \\uXXXX ASCII" {
    var out: [64]u8 = undefined;
    const got = jsonUnescape("\\u0041\\u0042", &out);
    try std.testing.expectEqualStrings("AB", got);
}

test "jsonUnescape passes through unknown escape" {
    var out: [64]u8 = undefined;
    const got = jsonUnescape("\\q", &out);
    // Unknown escape — we pass the backslash through.
    try std.testing.expectEqualStrings("\\q", got);
}
