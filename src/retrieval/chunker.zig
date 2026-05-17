// chunker.zig — deterministic text chunker for RAG ingest.
//
// Pure function: input text + options → list of chunks with byte offsets.
// No tokenizer dependency (tokenization happens downstream in embed service).
//
// Strategy: byte-budget sliding window with paragraph-aware boundaries.
// Paragraph boundaries ("\n\n") are preferred cut points; we fall back to
// sentence boundaries (". ", "。", "\n"), then to whitespace, then to raw
// byte count. Grapheme clusters are never split for ASCII/UTF-8 continuation.
//
// Why byte-budget and not token-budget: the embedder tokenizer is unknown at
// chunk time (may be SentencePiece, BPE, WordPiece). A byte budget that
// approximates "~4 bytes/token" for English and "~2 bytes/token" for CJK
// gets within 20% of the model's context budget without needing the
// tokenizer online. Downstream embed service clamps to n_ctx anyway.

const std = @import("std");

pub const Chunk = struct {
    /// Byte offset into the original text where this chunk starts.
    start: usize,
    /// Exclusive end offset.
    end: usize,
    /// Sequential index within the document (0, 1, 2, ...).
    index: u32,

    pub fn slice(self: Chunk, text: []const u8) []const u8 {
        return text[self.start..self.end];
    }
    pub fn byteLen(self: Chunk) usize {
        return self.end - self.start;
    }
};

pub const Options = struct {
    /// Target chunk size in bytes. Default picks ~512 tokens worth for
    /// English text.
    target_bytes: usize = 2048,
    /// Overlap between consecutive chunks, in bytes. Supports semantic
    /// continuity across chunk boundaries.
    overlap_bytes: usize = 256,
    /// Minimum chunk size. Chunks smaller than this (typically the tail)
    /// are merged with the previous chunk unless the document is shorter
    /// than this.
    min_bytes: usize = 128,

    pub fn validate(self: Options) !void {
        if (self.target_bytes == 0) return error.TargetBytesZero;
        if (self.overlap_bytes >= self.target_bytes) return error.OverlapTooLarge;
        if (self.min_bytes > self.target_bytes) return error.MinTooLarge;
    }
};

pub const default_options = Options{};

/// Split `text` into a slice of chunks owned by `allocator`. Caller frees
/// the returned slice.
pub fn chunk(
    allocator: std.mem.Allocator,
    text: []const u8,
    opts: Options,
) ![]Chunk {
    try opts.validate();

    var out = std.ArrayList(Chunk){};
    defer out.deinit(allocator);

    if (text.len == 0) return out.toOwnedSlice(allocator);

    // Short doc fast path: one chunk, no splitting.
    if (text.len <= opts.target_bytes) {
        try out.append(allocator, .{ .start = 0, .end = text.len, .index = 0 });
        return out.toOwnedSlice(allocator);
    }

    var pos: usize = 0;
    var idx: u32 = 0;
    while (pos < text.len) {
        // Provisional end = pos + target_bytes, clamped to text.
        const provisional_end = @min(pos + opts.target_bytes, text.len);

        // If we're at the tail, take whatever remains.
        if (provisional_end == text.len) {
            // Tail-merge: if the remaining fragment is tiny AND we already
            // emitted chunks, extend the last chunk to cover it.
            if (out.items.len > 0 and (text.len - pos) < opts.min_bytes) {
                out.items[out.items.len - 1].end = text.len;
                break;
            }
            try out.append(allocator, .{ .start = pos, .end = text.len, .index = idx });
            break;
        }

        // Prefer a semantic boundary within the last ~20% of the window.
        const soft_start = pos + (opts.target_bytes * 4) / 5;
        const cut = findCutPoint(text, soft_start, provisional_end);

        try out.append(allocator, .{ .start = pos, .end = cut, .index = idx });
        idx += 1;

        // Advance: step forward by (cut - overlap), but never less than 1.
        const step = if (cut > pos + opts.overlap_bytes)
            cut - opts.overlap_bytes
        else
            cut;
        pos = @max(step, pos + 1);
    }

    return out.toOwnedSlice(allocator);
}

/// Find the best cut point in `text[soft_start..hard_end]` — prefer
/// paragraph > sentence > whitespace > hard_end. Always returns a byte
/// position that is on a UTF-8 boundary.
fn findCutPoint(text: []const u8, soft_start: usize, hard_end: usize) usize {
    // Scan backwards from hard_end-1 looking for increasingly specific
    // boundaries. Caller guaranteed hard_end > soft_start > 0 for realistic
    // inputs, but defensively clamp.
    const lo = @min(soft_start, hard_end);
    // 1. Paragraph break "\n\n"
    if (findLastPair(text, lo, hard_end, '\n', '\n')) |p| return p + 2;
    // 2. Sentence enders followed by space/newline
    if (findLastSentenceEnd(text, lo, hard_end)) |p| return p;
    // 3. CJK period "。"
    if (findLastCjkPeriod(text, lo, hard_end)) |p| return p;
    // 4. Any whitespace
    if (findLastWhitespace(text, lo, hard_end)) |p| return p;
    // 5. Give up, cut at hard_end but back off to UTF-8 boundary.
    return backOffUtf8(text, hard_end);
}

fn findLastPair(text: []const u8, lo: usize, hi: usize, a: u8, b: u8) ?usize {
    if (hi < 2) return null;
    var i: usize = hi - 1;
    while (i > lo) : (i -= 1) {
        if (text[i] == b and i > 0 and text[i - 1] == a) return i - 1;
    }
    return null;
}

fn findLastSentenceEnd(text: []const u8, lo: usize, hi: usize) ?usize {
    var i: usize = hi;
    while (i > lo) {
        i -= 1;
        const c = text[i];
        if ((c == '.' or c == '!' or c == '?') and i + 1 < text.len) {
            const next = text[i + 1];
            if (next == ' ' or next == '\n' or next == '\t') return i + 2;
        }
    }
    return null;
}

fn findLastCjkPeriod(text: []const u8, lo: usize, hi: usize) ?usize {
    // U+3002 (。) encodes as 0xE3 0x80 0x82 in UTF-8.
    if (hi < 3) return null;
    var i: usize = hi;
    while (i > lo + 2) {
        i -= 1;
        if (text[i] == 0x82 and text[i - 1] == 0x80 and text[i - 2] == 0xE3) {
            return i + 1;
        }
    }
    return null;
}

fn findLastWhitespace(text: []const u8, lo: usize, hi: usize) ?usize {
    var i: usize = hi;
    while (i > lo) {
        i -= 1;
        const c = text[i];
        if (c == ' ' or c == '\n' or c == '\t' or c == '\r') return i + 1;
    }
    return null;
}

/// Back off `pos` until it lands on a UTF-8 start byte (not a continuation).
fn backOffUtf8(text: []const u8, pos: usize) usize {
    if (pos == 0 or pos >= text.len) return pos;
    var i = pos;
    while (i > 0 and (text[i] & 0xC0) == 0x80) : (i -= 1) {}
    return i;
}

// ============================================================================
// Tests
// ============================================================================

test "empty text → zero chunks" {
    const chunks = try chunk(std.testing.allocator, "", default_options);
    defer std.testing.allocator.free(chunks);
    try std.testing.expectEqual(@as(usize, 0), chunks.len);
}

test "short text → one chunk covering the whole thing" {
    const chunks = try chunk(std.testing.allocator, "Hello, world.", default_options);
    defer std.testing.allocator.free(chunks);
    try std.testing.expectEqual(@as(usize, 1), chunks.len);
    try std.testing.expectEqual(@as(usize, 0), chunks[0].start);
    try std.testing.expectEqual(@as(usize, 13), chunks[0].end);
}

test "long text splits with overlap" {
    const a = std.testing.allocator;
    // 10 paragraphs, each ~300 bytes
    var buf = std.ArrayList(u8){};
    defer buf.deinit(a);
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        try buf.appendSlice(a, "Paragraph text ");
        var j: usize = 0;
        while (j < 20) : (j += 1) try buf.appendSlice(a, "lorem ipsum dolor ");
        try buf.appendSlice(a, ".\n\n");
    }
    const chunks = try chunk(a, buf.items, .{ .target_bytes = 800, .overlap_bytes = 100, .min_bytes = 100 });
    defer a.free(chunks);
    try std.testing.expect(chunks.len >= 3);
    // Consecutive chunks should overlap unless we gave up on the cut.
    var k: usize = 1;
    while (k < chunks.len) : (k += 1) {
        try std.testing.expect(chunks[k].start <= chunks[k - 1].end);
        try std.testing.expect(chunks[k].start > chunks[k - 1].start);
    }
    // Last chunk reaches end.
    try std.testing.expectEqual(buf.items.len, chunks[chunks.len - 1].end);
}

test "paragraph boundary preferred as cut point" {
    const a = std.testing.allocator;
    var buf = std.ArrayList(u8){};
    defer buf.deinit(a);
    // First ~700 bytes of content + "\n\n" + more content
    var i: usize = 0;
    while (i < 50) : (i += 1) try buf.appendSlice(a, "word word ");
    try buf.appendSlice(a, "\n\n");
    i = 0;
    while (i < 50) : (i += 1) try buf.appendSlice(a, "word word ");

    const opts = Options{ .target_bytes = 600, .overlap_bytes = 50, .min_bytes = 50 };
    const chunks = try chunk(a, buf.items, opts);
    defer a.free(chunks);
    try std.testing.expect(chunks.len >= 2);
    // First chunk should end right after the paragraph break.
    const first_end = chunks[0].end;
    try std.testing.expect(first_end >= 500 and first_end <= 700);
    try std.testing.expectEqual(@as(u8, '\n'), buf.items[first_end - 1]);
}

test "UTF-8 boundary respected on raw cut" {
    const a = std.testing.allocator;
    // Build text with multibyte chars right around the target boundary.
    var buf = std.ArrayList(u8){};
    defer buf.deinit(a);
    var i: usize = 0;
    // Produces "你好" (6 bytes) + filler. Enough repetitions to cross target_bytes.
    while (i < 200) : (i += 1) try buf.appendSlice(a, "你好");

    const opts = Options{ .target_bytes = 100, .overlap_bytes = 10, .min_bytes = 20 };
    const chunks = try chunk(a, buf.items, opts);
    defer a.free(chunks);

    // Every chunk boundary must be on a UTF-8 start byte.
    for (chunks) |ch| {
        if (ch.end < buf.items.len) {
            const b = buf.items[ch.end];
            // must not be a continuation byte
            try std.testing.expect((b & 0xC0) != 0x80);
        }
    }
}

test "invalid options rejected" {
    try std.testing.expectError(error.TargetBytesZero, (Options{ .target_bytes = 0 }).validate());
    try std.testing.expectError(error.OverlapTooLarge, (Options{ .target_bytes = 100, .overlap_bytes = 100 }).validate());
    try std.testing.expectError(
        error.MinTooLarge,
        (Options{ .target_bytes = 100, .overlap_bytes = 10, .min_bytes = 200 }).validate(),
    );
}

test "tail merge: tiny trailing fragment merges into previous chunk" {
    const a = std.testing.allocator;
    // target=100, overlap=10, min=30. Text length chosen so final fragment is tiny.
    var buf = std.ArrayList(u8){};
    defer buf.deinit(a);
    var i: usize = 0;
    while (i < 105) : (i += 1) try buf.append(a, 'a'); // 105 bytes of 'a'
    const chunks = try chunk(a, buf.items, .{ .target_bytes = 100, .overlap_bytes = 10, .min_bytes = 30 });
    defer a.free(chunks);
    // With tail-merge, we should have 1 chunk, not 2 (the 5-byte tail merged).
    try std.testing.expectEqual(@as(usize, 1), chunks.len);
    try std.testing.expectEqual(@as(usize, 105), chunks[0].end);
}
