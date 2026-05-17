// tool_detect.zig — Detect <tool_call>{...}</tool_call> markers in streaming text.
//
// Design: a per-session state machine that accumulates decoded text tokens and
// detects when a complete tool call has been emitted. The buffer is fixed-size
// (pre-allocated in Session), zero alloc.
//
// State machine:
//   SCANNING → saw '<' → check for "tool_call>" → IN_TOOL_CALL → accumulate
//   → saw "</tool_call>" → COMPLETE → return ToolCall struct
//
// Qwen 2.5 format:   <tool_call>{"name":"...","arguments":{...}}</tool_call>
// Llama 3.1 format:  <|python_tag|>{...}<|eom_id|>  (future, not in this version)
//
// The detector is model-agnostic: it looks for <tool_call> and </tool_call>
// markers in the text stream, regardless of who emits them.

const std = @import("std");

pub const ToolCall = struct {
    /// Slice into the detector's buffer containing the JSON between the markers.
    raw_json: []const u8,
    // Parsed fields (populated by parse())
    name: []const u8,
    arguments: []const u8,
};

pub const DetectState = enum {
    scanning, // normal text, looking for <tool_call>
    in_tool_call, // inside <tool_call>...</tool_call>, accumulating JSON
};

const OPEN_MARKER = "<tool_call>";
const CLOSE_MARKER = "</tool_call>";

pub const ToolCallBuffer = struct {
    buf: [4096]u8,
    len: u32,
    state: DetectState,
    /// Byte offset where the <tool_call> marker started (for rollback if partial)
    marker_start: u32,
    /// How many chars of OPEN_MARKER we've matched so far (for streaming detection)
    open_match: u32,

    pub fn init() ToolCallBuffer {
        return .{
            .buf = undefined,
            .len = 0,
            .state = .scanning,
            .marker_start = 0,
            .open_match = 0,
        };
    }

    pub fn reset(self: *ToolCallBuffer) void {
        self.len = 0;
        self.state = .scanning;
        self.marker_start = 0;
        self.open_match = 0;
    }

    /// Feed a chunk of decoded text. Returns a ToolCall if a complete
    /// <tool_call>...</tool_call> was detected, null otherwise.
    ///
    /// Can be called with single characters or multi-character chunks.
    /// Handles markers split across multiple calls.
    pub fn feed(self: *ToolCallBuffer, text: []const u8) ?ToolCall {
        for (text) |ch| {
            switch (self.state) {
                .scanning => {
                    // Try to match OPEN_MARKER character by character
                    if (ch == OPEN_MARKER[self.open_match]) {
                        if (self.open_match == 0) self.marker_start = self.len;
                        self.open_match += 1;
                        self.appendChar(ch);
                        if (self.open_match == OPEN_MARKER.len) {
                            // Full marker matched! Transition to in_tool_call.
                            self.state = .in_tool_call;
                            self.open_match = 0;
                            // Reset buffer to start accumulating JSON only
                            self.len = 0;
                        }
                    } else {
                        // Mismatch — reset open_match
                        self.open_match = 0;
                        self.appendChar(ch);
                    }
                },
                .in_tool_call => {
                    self.appendChar(ch);
                    // Check if buffer ends with CLOSE_MARKER
                    if (self.len >= CLOSE_MARKER.len) {
                        const tail = self.buf[self.len - CLOSE_MARKER.len .. self.len];
                        if (std.mem.eql(u8, tail, CLOSE_MARKER)) {
                            // Complete tool call detected!
                            const json_end = self.len - CLOSE_MARKER.len;
                            const raw_json = self.buf[0..json_end];

                            // Simple parse: find "name" and "arguments"
                            const name = extractJsonString(raw_json, "\"name\"") orelse "";
                            const args = extractJsonValue(raw_json, "\"arguments\"") orelse "{}";

                            const result = ToolCall{
                                .raw_json = raw_json,
                                .name = name,
                                .arguments = args,
                            };

                            // Reset for next tool call
                            self.state = .scanning;
                            self.len = 0;
                            self.open_match = 0;
                            return result;
                        }
                    }
                },
            }
        }
        return null;
    }

    /// Returns true if we're currently inside a <tool_call> block.
    /// HTTP handler can use this to buffer output instead of streaming it.
    pub fn isInToolCall(self: *const ToolCallBuffer) bool {
        return self.state == .in_tool_call;
    }

    /// Extract a partial tool call at EOS time. Qwen 2.5 frequently emits
    /// `<tool_call>{...}` then EOS without the closing `</tool_call>` tag.
    /// cleanup() calls this as a fallback: if the buffer contains a
    /// balanced JSON object, treat it as the tool call. Returns null if
    /// we weren't in a tool call or the JSON isn't balanced.
    pub fn finalizePartialCall(self: *ToolCallBuffer) ?ToolCall {
        if (self.state != .in_tool_call or self.len == 0) return null;
        // Pure brace balance scan. Qwen 2.5 emits tool_call JSON with
        // literal `\"` escape sequences in the text stream (not actual
        // quote chars), so tracking string state is both unnecessary and
        // error-prone. Real tool_call JSON never has unquoted `{` or `}`
        // inside string values, so a naive brace counter is correct.
        var depth: i32 = 0;
        var end: usize = 0;
        var i: usize = 0;
        while (i < self.len) : (i += 1) {
            const ch = self.buf[i];
            if (ch == '{') depth += 1
            else if (ch == '}') {
                depth -= 1;
                if (depth == 0) { end = i + 1; break; }
            }
        }
        if (end == 0) return null;

        // Qwen 2.5 outputs tool_call JSON with literal `\"` backslash-
        // quote escapes in the text stream (and `\\` for backslash).
        // Unescape in-place into the tail of the buffer, then extract
        // name + arguments from the unescaped form.
        var w: usize = end;
        var r: usize = 0;
        const start_write = w;
        while (r < end) : (r += 1) {
            if (r + 1 < end and self.buf[r] == '\\') {
                const esc = self.buf[r + 1];
                const mapped: u8 = switch (esc) {
                    '"' => '"',
                    '\\' => '\\',
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    '/' => '/',
                    else => esc,
                };
                if (w < self.buf.len) { self.buf[w] = mapped; w += 1; }
                r += 1;
                continue;
            }
            if (w < self.buf.len) { self.buf[w] = self.buf[r]; w += 1; }
        }
        const unescaped = self.buf[start_write..w];
        const name = extractJsonString(unescaped, "\"name\"") orelse "";
        const args = extractJsonValue(unescaped, "\"arguments\"") orelse "{}";
        return ToolCall{ .raw_json = unescaped, .name = name, .arguments = args };
    }

    /// Returns true if we've started matching the open marker but haven't
    /// finished yet. HTTP handler should buffer this text.
    pub fn isPartialMarker(self: *const ToolCallBuffer) bool {
        return self.open_match > 0;
    }

    fn appendChar(self: *ToolCallBuffer, ch: u8) void {
        if (self.len < self.buf.len) {
            self.buf[self.len] = ch;
            self.len += 1;
        }
    }
};

/// Simple JSON string extraction: find `"key":"value"` and return value.
fn extractJsonString(json: []const u8, key: []const u8) ?[]const u8 {
    const key_pos = std.mem.indexOf(u8, json, key) orelse return null;
    const after_key = key_pos + key.len;
    // Skip colon and whitespace
    var pos = after_key;
    while (pos < json.len and (json[pos] == ':' or json[pos] == ' ' or json[pos] == '"')) : (pos += 1) {}
    if (pos > 0 and json[pos - 1] == '"') {
        // We're past the opening quote, find closing
        const start = pos;
        const end = std.mem.indexOfPos(u8, json, start, "\"") orelse return null;
        return json[start..end];
    }
    return null;
}

/// Extract a JSON value (string, object, or primitive) after a key.
fn extractJsonValue(json: []const u8, key: []const u8) ?[]const u8 {
    const key_pos = std.mem.indexOf(u8, json, key) orelse return null;
    var pos = key_pos + key.len;
    // Skip : and whitespace
    while (pos < json.len and (json[pos] == ':' or json[pos] == ' ')) : (pos += 1) {}
    if (pos >= json.len) return null;

    const start = pos;
    if (json[start] == '{') {
        // Find matching }
        var depth: u32 = 0;
        var i = start;
        while (i < json.len) : (i += 1) {
            if (json[i] == '{') depth += 1;
            if (json[i] == '}') {
                depth -= 1;
                if (depth == 0) return json[start .. i + 1];
            }
        }
    } else if (json[start] == '"') {
        // String value
        const end = std.mem.indexOfPos(u8, json, start + 1, "\"") orelse return null;
        return json[start .. end + 1];
    }
    return null;
}

// ============================================================
// Tests
// ============================================================

test "ToolCallBuffer detects a complete tool call" {
    var buf = ToolCallBuffer.init();
    // Feed the entire thing at once
    const result = buf.feed("<tool_call>{\"name\":\"calc\",\"arguments\":{\"x\":1}}</tool_call>");
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("calc", result.?.name);
}

test "ToolCallBuffer handles split across multiple feeds" {
    var buf = ToolCallBuffer.init();
    try std.testing.expect(buf.feed("<tool") == null);
    try std.testing.expect(buf.feed("_call>") == null);
    try std.testing.expect(buf.feed("{\"name\":\"") == null);
    try std.testing.expect(buf.feed("get_weather\",\"arguments\":{}") == null);
    const result = buf.feed("</tool_call>");
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("get_weather", result.?.name);
}

test "ToolCallBuffer ignores text without markers" {
    var buf = ToolCallBuffer.init();
    try std.testing.expect(buf.feed("Hello world, no tool call here.") == null);
    try std.testing.expect(buf.feed("Even mentioning tool_call without markers.") == null);
    try std.testing.expectEqual(DetectState.scanning, buf.state);
}

test "ToolCallBuffer detects tool call after normal text" {
    var buf = ToolCallBuffer.init();
    try std.testing.expect(buf.feed("Let me help. ") == null);
    try std.testing.expect(buf.feed("<tool_call>{\"name\":\"search\"") == null);
    try std.testing.expect(buf.isInToolCall());
    const result = buf.feed(",\"arguments\":{\"q\":\"test\"}}</tool_call> done");
    try std.testing.expect(result != null);
    try std.testing.expectEqualStrings("search", result.?.name);
}

test "ToolCallBuffer handles two consecutive tool calls" {
    var buf = ToolCallBuffer.init();
    const r1 = buf.feed("<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>");
    try std.testing.expect(r1 != null);
    try std.testing.expectEqualStrings("a", r1.?.name);

    // After first detection, state resets. Feed second.
    const r2 = buf.feed("<tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call>");
    try std.testing.expect(r2 != null);
    try std.testing.expectEqualStrings("b", r2.?.name);
}

test "isPartialMarker is true during open marker matching" {
    var buf = ToolCallBuffer.init();
    _ = buf.feed("<tool");
    try std.testing.expect(buf.isPartialMarker());
    _ = buf.feed("_call>");
    try std.testing.expect(!buf.isPartialMarker()); // now in_tool_call, not partial
    try std.testing.expect(buf.isInToolCall());
}
