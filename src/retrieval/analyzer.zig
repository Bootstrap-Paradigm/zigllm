// analyzer.zig — sparse lexical tokenization contracts.
//
// This module is intentionally scoped to lexical / sparse retrieval. Its
// normalization can be stronger than the dense embedding input surface
// because BM25-style matching benefits from width folding, punctuation
// boundary handling, and script-specific fallback segmentation.
//
// Dense embedding input hygiene stays a separate contract. Do not route
// BM25 analyzer normalization into the dense path by default.

const std = @import("std");

pub const AnalyzerKind = enum {
    unicode_standard,
    jieba_zh,
    icu,
    mecab,
};

pub const AnalyzerSpec = struct {
    kind: AnalyzerKind = .unicode_standard,

    pub fn unicodeStandard() AnalyzerSpec {
        return .{ .kind = .unicode_standard };
    }
};

pub const TokenCallback = *const fn (ctx: *anyopaque, token: []const u8) std.mem.Allocator.Error!void;

pub const Error = error{UnsupportedAnalyzer} || std.mem.Allocator.Error;

const TokenCollector = struct {
    alloc: std.mem.Allocator,
    out: *std.ArrayList([]const u8),
};

const FoldedCodepoint = struct {
    cp: u21,
    extra_bytes: usize = 0,
};

pub fn forEachToken(
    allocator: std.mem.Allocator,
    spec: AnalyzerSpec,
    text: []const u8,
    ctx: *anyopaque,
    cb: TokenCallback,
) Error!void {
    switch (spec.kind) {
        .unicode_standard => return unicodeStandard(allocator, text, ctx, cb),
        .jieba_zh, .icu, .mecab => return error.UnsupportedAnalyzer,
    }
}

pub fn collectTokens(
    allocator: std.mem.Allocator,
    spec: AnalyzerSpec,
    text: []const u8,
) Error![]const []const u8 {
    var out = std.ArrayList([]const u8){};
    errdefer {
        for (out.items) |tok| allocator.free(tok);
        out.deinit(allocator);
    }

    var ctx = TokenCollector{ .alloc = allocator, .out = &out };
    try forEachToken(allocator, spec, text, &ctx, collectToken);
    return try out.toOwnedSlice(allocator);
}

fn collectToken(ctx: *anyopaque, token: []const u8) std.mem.Allocator.Error!void {
    const self: *TokenCollector = @ptrCast(@alignCast(ctx));
    const copy = try self.alloc.dupe(u8, token);
    errdefer self.alloc.free(copy);
    try self.out.append(self.alloc, copy);
}

fn unicodeStandard(
    allocator: std.mem.Allocator,
    text: []const u8,
    ctx: *anyopaque,
    cb: TokenCallback,
) Error!void {
    var token = std.ArrayList(u8){};
    defer token.deinit(allocator);

    var drop_if_single_ascii = false;
    var pos: usize = 0;
    while (pos < text.len) {
        const first = text[pos];
        if (first < 0x80) {
            if (!isAsciiWordByte(first)) {
                try flushToken(&token, drop_if_single_ascii, ctx, cb);
                drop_if_single_ascii = false;
                pos += 1;
                continue;
            }

            const start = pos;
            pos += 1;
            while (pos < text.len and text[pos] < 0x80 and isAsciiWordByte(text[pos])) : (pos += 1) {}

            if (token.items.len == 0) {
                drop_if_single_ascii = true;
            }
            try appendAsciiRunLowercase(allocator, &token, text[start..pos]);
            continue;
        }

        const seq_len = utf8SequenceLength(first) orelse {
            try flushToken(&token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            pos += 1;
            continue;
        };
        if (pos + seq_len > text.len) {
            try flushToken(&token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            pos += 1;
            continue;
        }

        const raw = text[pos .. pos + seq_len];
        const cp = std.unicode.utf8Decode(raw) catch {
            try flushToken(&token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            pos += 1;
            continue;
        };
        pos += seq_len;

        const folded = foldCompatibilityCodepoint(text, pos, cp);
        pos += folded.extra_bytes;
        const norm = normalizeCodepoint(folded.cp);
        if (isBoundaryCodepoint(norm)) {
            try flushToken(&token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            continue;
        }

        if (isSingleCodepointFallback(norm)) {
            try flushToken(&token, drop_if_single_ascii, ctx, cb);
            drop_if_single_ascii = false;
            try emitCodepoint(ctx, cb, norm);
            continue;
        }

        const normalized_is_ascii_word = norm <= 0x7F and isAsciiWordByte(@intCast(norm));
        if (token.items.len == 0) {
            drop_if_single_ascii = normalized_is_ascii_word;
        } else if (!normalized_is_ascii_word) {
            drop_if_single_ascii = false;
        }
        try appendCodepoint(allocator, &token, norm);
    }

    try flushToken(&token, drop_if_single_ascii, ctx, cb);
}

fn utf8SequenceLength(first: u8) ?usize {
    if (first < 0x80) return 1;
    if (first < 0xC2) return null;
    if (first < 0xE0) return 2;
    if (first < 0xF0) return 3;
    if (first < 0xF5) return 4;
    return null;
}

fn flushToken(
    token: *std.ArrayList(u8),
    drop_if_single_ascii: bool,
    ctx: *anyopaque,
    cb: TokenCallback,
) Error!void {
    if (token.items.len == 0) return;
    if (drop_if_single_ascii and token.items.len == 1) {
        token.clearRetainingCapacity();
        return;
    }
    try cb(ctx, token.items);
    token.clearRetainingCapacity();
}

fn emitCodepoint(ctx: *anyopaque, cb: TokenCallback, cp: u21) Error!void {
    var tmp: [4]u8 = undefined;
    const n_raw = std.unicode.utf8Encode(cp, &tmp) catch unreachable;
    const n: usize = @intCast(n_raw);
    try cb(ctx, tmp[0..n]);
}

fn appendAsciiRunLowercase(
    allocator: std.mem.Allocator,
    token: *std.ArrayList(u8),
    run: []const u8,
) Error!void {
    try token.ensureUnusedCapacity(allocator, run.len);
    const base = token.items.len;
    token.items.len += run.len;
    for (run, 0..) |c, i| {
        token.items[base + i] = lowerAsciiByte(c);
    }
}

fn appendCodepoint(
    allocator: std.mem.Allocator,
    token: *std.ArrayList(u8),
    cp: u21,
) Error!void {
    var tmp: [4]u8 = undefined;
    const n_raw = std.unicode.utf8Encode(cp, &tmp) catch unreachable;
    const n: usize = @intCast(n_raw);
    try token.appendSlice(allocator, tmp[0..n]);
}

fn normalizeCodepoint(cp: u21) u21 {
    if (cp == 0x3000) return ' ';

    if (cp >= 0xFF01 and cp <= 0xFF5E) {
        return lowerAscii(@intCast(cp - 0xFEE0));
    }

    if (cp >= 'A' and cp <= 'Z') return cp + 32;
    if (cp >= 0xC0 and cp <= 0xD6) return cp + 32;
    if (cp >= 0xD8 and cp <= 0xDE) return cp + 32;

    // A few high-value Unicode case folds that are cheap and predictable.
    if (cp >= 0x391 and cp <= 0x3A1) return cp + 32;
    if (cp >= 0x3A3 and cp <= 0x3AB) return cp + 32;
    if (cp >= 0x410 and cp <= 0x42F) return cp + 32;

    return cp;
}

fn isBoundaryCodepoint(cp: u21) bool {
    if (cp <= 0x7F) {
        return std.ascii.isWhitespace(@intCast(cp)) or std.ascii.isControl(@intCast(cp)) or !isAsciiWordByte(@intCast(cp));
    }

    return switch (cp) {
        0x00A0,
        0x1680,
        0x180E,
        0x2000...0x200A,
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
        0x30FB,
        0xFF9E,
        0xFF9F,
        0x2010...0x2027,
        0x2030...0x205E,
        0x2E00...0x2E7F,
        0x3001...0x303F,
        0xFE10...0xFE1F,
        0xFE30...0xFE4F,
        0xFF01...0xFF0F,
        0xFF1A...0xFF20,
        0xFF3B...0xFF40,
        0xFF5B...0xFF65,
        => true,
        else => false,
    };
}

fn isSingleCodepointFallback(cp: u21) bool {
    return isHanCodepoint(cp) or isKanaCodepoint(cp) or isHangulCodepoint(cp);
}

fn foldCompatibilityCodepoint(text: []const u8, pos: usize, cp: u21) FoldedCodepoint {
    if (foldHalfwidthKanaBase(cp)) |base| {
        if (pos < text.len) {
            const next_len = utf8SequenceLength(text[pos]) orelse return .{ .cp = base };
            if (pos + next_len <= text.len) {
                const next_slice = text[pos .. pos + next_len];
                const next_cp = std.unicode.utf8Decode(next_slice) catch return .{ .cp = base };
                if (applyHalfwidthKanaMark(base, next_cp)) |combined| {
                    return .{ .cp = combined, .extra_bytes = next_len };
                }
            }
        }
        return .{ .cp = base };
    }

    return switch (cp) {
        0xFF61 => .{ .cp = 0x3002 },
        0xFF62 => .{ .cp = 0x300C },
        0xFF63 => .{ .cp = 0x300D },
        0xFF64 => .{ .cp = 0x3001 },
        0xFF65 => .{ .cp = 0x30FB },
        else => .{ .cp = cp },
    };
}

fn foldHalfwidthKanaBase(cp: u21) ?u21 {
    return switch (cp) {
        0xFF66 => 0x30F2,
        0xFF67 => 0x30A1,
        0xFF68 => 0x30A3,
        0xFF69 => 0x30A5,
        0xFF6A => 0x30A7,
        0xFF6B => 0x30A9,
        0xFF6C => 0x30E3,
        0xFF6D => 0x30E5,
        0xFF6E => 0x30E7,
        0xFF6F => 0x30C3,
        0xFF70 => 0x30FC,
        0xFF71 => 0x30A2,
        0xFF72 => 0x30A4,
        0xFF73 => 0x30A6,
        0xFF74 => 0x30A8,
        0xFF75 => 0x30AA,
        0xFF76 => 0x30AB,
        0xFF77 => 0x30AD,
        0xFF78 => 0x30AF,
        0xFF79 => 0x30B1,
        0xFF7A => 0x30B3,
        0xFF7B => 0x30B5,
        0xFF7C => 0x30B7,
        0xFF7D => 0x30B9,
        0xFF7E => 0x30BB,
        0xFF7F => 0x30BD,
        0xFF80 => 0x30BF,
        0xFF81 => 0x30C1,
        0xFF82 => 0x30C4,
        0xFF83 => 0x30C6,
        0xFF84 => 0x30C8,
        0xFF85 => 0x30CA,
        0xFF86 => 0x30CB,
        0xFF87 => 0x30CC,
        0xFF88 => 0x30CD,
        0xFF89 => 0x30CE,
        0xFF8A => 0x30CF,
        0xFF8B => 0x30D2,
        0xFF8C => 0x30D5,
        0xFF8D => 0x30D8,
        0xFF8E => 0x30DB,
        0xFF8F => 0x30DE,
        0xFF90 => 0x30DF,
        0xFF91 => 0x30E0,
        0xFF92 => 0x30E1,
        0xFF93 => 0x30E2,
        0xFF94 => 0x30E4,
        0xFF95 => 0x30E6,
        0xFF96 => 0x30E8,
        0xFF97 => 0x30E9,
        0xFF98 => 0x30EA,
        0xFF99 => 0x30EB,
        0xFF9A => 0x30EC,
        0xFF9B => 0x30ED,
        0xFF9C => 0x30EF,
        0xFF9D => 0x30F3,
        else => null,
    };
}

fn applyHalfwidthKanaMark(base: u21, mark: u21) ?u21 {
    return switch (mark) {
        0xFF9E => switch (base) {
            0x30A6 => 0x30F4,
            0x30AB => 0x30AC,
            0x30AD => 0x30AE,
            0x30AF => 0x30B0,
            0x30B1 => 0x30B2,
            0x30B3 => 0x30B4,
            0x30B5 => 0x30B6,
            0x30B7 => 0x30B8,
            0x30B9 => 0x30BA,
            0x30BB => 0x30BC,
            0x30BD => 0x30BE,
            0x30BF => 0x30C0,
            0x30C1 => 0x30C2,
            0x30C4 => 0x30C5,
            0x30C6 => 0x30C7,
            0x30C8 => 0x30C9,
            0x30CF => 0x30D0,
            0x30D2 => 0x30D3,
            0x30D5 => 0x30D6,
            0x30D8 => 0x30D9,
            0x30DB => 0x30DC,
            else => null,
        },
        0xFF9F => switch (base) {
            0x30CF => 0x30D1,
            0x30D2 => 0x30D4,
            0x30D5 => 0x30D7,
            0x30D8 => 0x30DA,
            0x30DB => 0x30DD,
            else => null,
        },
        else => null,
    };
}

fn isAsciiWordByte(c: u8) bool {
    return (c >= 'a' and c <= 'z') or
        (c >= 'A' and c <= 'Z') or
        (c >= '0' and c <= '9') or
        c == '_';
}

fn lowerAsciiByte(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c | 0x20 else c;
}

fn lowerAscii(c: u8) u21 {
    return lowerAsciiByte(c);
}

fn isHanCodepoint(cp: u21) bool {
    return switch (cp) {
        0x3400...0x4DBF,
        0x4E00...0x9FFF,
        0xF900...0xFAFF,
        0x20000...0x2A6DF,
        0x2A700...0x2B73F,
        0x2B740...0x2B81F,
        0x2B820...0x2CEAF,
        0x2CEB0...0x2EBEF,
        0x30000...0x3134F,
        => true,
        else => false,
    };
}

fn isKanaCodepoint(cp: u21) bool {
    return switch (cp) {
        0x3040...0x309F, // Hiragana
        0x30A0...0x30FF, // Katakana
        0x31F0...0x31FF, // Katakana phonetic extensions
        0xFF61...0xFF9F, // Halfwidth katakana / punctuation
        => true,
        else => false,
    };
}

fn isHangulCodepoint(cp: u21) bool {
    return switch (cp) {
        0x1100...0x11FF, // Jamo
        0x3130...0x318F, // Compatibility jamo
        0xA960...0xA97F, // Jamo extended-A
        0xAC00...0xD7AF, // Hangul syllables
        0xD7B0...0xD7FF, // Jamo extended-B
        => true,
        else => false,
    };
}

test "collectTokens: ASCII lowercase + punctuation split" {
    const a = std.testing.allocator;
    const toks = try collectTokens(a, AnalyzerSpec.unicodeStandard(), "Hello, World! The-quick_brown FOX.");
    defer {
        for (toks) |t| a.free(t);
        a.free(toks);
    }
    const expected = [_][]const u8{ "hello", "world", "the", "quick_brown", "fox" };
    try std.testing.expectEqual(expected.len, toks.len);
    for (expected, toks) |want, got| try std.testing.expectEqualStrings(want, got);
}

test "collectTokens: full-width punctuation and width folding" {
    const a = std.testing.allocator;
    const toks = try collectTokens(a, AnalyzerSpec.unicodeStandard(), "ＡＢＣ，Hello！１２3");
    defer {
        for (toks) |t| a.free(t);
        a.free(toks);
    }
    const expected = [_][]const u8{ "abc", "hello", "123" };
    try std.testing.expectEqual(expected.len, toks.len);
    for (expected, toks) |want, got| try std.testing.expectEqualStrings(want, got);
}

test "collectTokens: full-width single ASCII tokens still obey sparse drop rule" {
    const a = std.testing.allocator;
    const toks = try collectTokens(a, AnalyzerSpec.unicodeStandard(), "Ａ ＢＣ １ １２");
    defer {
        for (toks) |t| a.free(t);
        a.free(toks);
    }
    const expected = [_][]const u8{ "bc", "12" };
    try std.testing.expectEqual(expected.len, toks.len);
    for (expected, toks) |want, got| try std.testing.expectEqualStrings(want, got);
}

test "collectTokens: CJK fallback is per-codepoint and kana/hangul split" {
    const a = std.testing.allocator;
    const toks = try collectTokens(a, AnalyzerSpec.unicodeStandard(), "机器学习 カタカナ 한글");
    defer {
        for (toks) |t| a.free(t);
        a.free(toks);
    }
    const expected = [_][]const u8{
        "机", "器", "学", "习",
        "カ", "タ", "カ", "ナ",
        "한", "글",
    };
    try std.testing.expectEqual(expected.len, toks.len);
    for (expected, toks) |want, got| try std.testing.expectEqualStrings(want, got);
}

test "collectTokens: halfwidth katakana folds before sparse fallback segmentation" {
    const a = std.testing.allocator;
    const toks = try collectTokens(a, AnalyzerSpec.unicodeStandard(), "ｶﾀｶﾅ ｶﾞｯﾂﾎﾟｰｽﾞ");
    defer {
        for (toks) |t| a.free(t);
        a.free(toks);
    }
    const expected = [_][]const u8{
        "カ", "タ", "カ", "ナ",
        "ガ", "ッ", "ツ", "ポ",
        "ー", "ズ",
    };
    try std.testing.expectEqual(expected.len, toks.len);
    for (expected, toks) |want, got| try std.testing.expectEqualStrings(want, got);
}

test "collectTokens: mixed latin tokens keep non-ascii letters in the same token" {
    const a = std.testing.allocator;
    const toks = try collectTokens(a, AnalyzerSpec.unicodeStandard(), "naïve Straße");
    defer {
        for (toks) |t| a.free(t);
        a.free(toks);
    }
    const expected = [_][]const u8{ "naïve", "straße" };
    try std.testing.expectEqual(expected.len, toks.len);
    for (expected, toks) |want, got| try std.testing.expectEqualStrings(want, got);
}
