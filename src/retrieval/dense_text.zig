// dense_text.zig — light input hygiene for dense embedding requests.
//
// Dense embedding should stay close to the source text. This module does
// NOT do BM25-style tokenization, lowercasing, script fallback
// segmentation, or aggressive whitespace cleanup. It only removes obvious
// transport/typographic noise:
//   - width folding for fullwidth ASCII forms
//   - width folding for halfwidth kana / punctuation
//   - CRLF/CR normalization to '\n'
//   - a small set of smart quote / dash folds
//   - whitespace form folding (NBSP/U+3000 -> ASCII space)
//   - dropping BOM / zero-width transport junk
//
// The result is the dense "embed surface": close to the raw text, but
// cleaner than blindly hashing and embedding raw bytes.

const std = @import("std");

const sparse_analyzer = @import("analyzer.zig");

pub const Prepared = struct {
    text: []const u8,
    owned: ?[]u8 = null,

    pub fn deinit(self: Prepared, allocator: std.mem.Allocator) void {
        if (self.owned) |buf| allocator.free(buf);
    }
};

const CodepointMap = union(enum) {
    same,
    drop,
    scalar: u21,
};

const FoldedCodepoint = struct {
    cp: u21,
    extra_bytes: usize = 0,
};

pub fn prepare(allocator: std.mem.Allocator, raw: []const u8) !Prepared {
    var out: ?std.ArrayList(u8) = null;
    errdefer if (out) |*buf| buf.deinit(allocator);

    var pos: usize = 0;
    while (pos < raw.len) {
        const start = pos;
        const first = raw[pos];

        if (first < 0x80) {
            switch (first) {
                '\r' => {
                    pos += 1;
                    if (pos < raw.len and raw[pos] == '\n') pos += 1;
                    try ensureOwnedBuffer(allocator, &out, raw[0..start]);
                    try out.?.append(allocator, '\n');
                },
                '\t', '\x0b', '\x0c' => {
                    pos += 1;
                    try ensureOwnedBuffer(allocator, &out, raw[0..start]);
                    try out.?.append(allocator, ' ');
                },
                '\n' => {
                    pos += 1;
                    if (out) |*buf| try buf.append(allocator, '\n');
                },
                else => {
                    if (std.ascii.isControl(first) or first == 0x7F) {
                        pos += 1;
                        try ensureOwnedBuffer(allocator, &out, raw[0..start]);
                    } else {
                        pos += 1;
                        if (out) |*buf| try buf.append(allocator, first);
                    }
                },
            }
            continue;
        }

        const seq_len = utf8SequenceLength(first) orelse {
            pos += 1;
            if (out) |*buf| try buf.append(allocator, first);
            continue;
        };
        if (pos + seq_len > raw.len) {
            pos += 1;
            if (out) |*buf| try buf.append(allocator, first);
            continue;
        }

        const slice = raw[pos .. pos + seq_len];
        const cp = std.unicode.utf8Decode(slice) catch {
            pos += seq_len;
            if (out) |*buf| try buf.appendSlice(allocator, slice);
            continue;
        };
        pos += seq_len;

        const folded = foldCompatibilityCodepoint(raw, pos, cp);
        pos += folded.extra_bytes;
        const unchanged = folded.extra_bytes == 0 and folded.cp == cp;
        switch (mapCodepoint(folded.cp)) {
            .same => {
                if (!unchanged) {
                    try ensureOwnedBuffer(allocator, &out, raw[0..start]);
                    try appendCodepoint(allocator, &out.?, folded.cp);
                } else if (out) |*buf| {
                    try buf.appendSlice(allocator, slice);
                }
            },
            .drop => try ensureOwnedBuffer(allocator, &out, raw[0..start]),
            .scalar => |mapped| {
                try ensureOwnedBuffer(allocator, &out, raw[0..start]);
                try appendCodepoint(allocator, &out.?, mapped);
            },
        }
    }

    if (out) |*buf| {
        const owned = try buf.toOwnedSlice(allocator);
        return .{
            .text = owned,
            .owned = owned,
        };
    }
    return .{ .text = raw };
}

pub fn prepareBatch(
    allocator: std.mem.Allocator,
    raws: []const []const u8,
    out: []Prepared,
) !void {
    if (raws.len != out.len) return error.LengthMismatch;

    for (raws, 0..) |raw, i| {
        out[i] = try prepare(allocator, raw);
    }
}

pub fn deinitBatch(allocator: std.mem.Allocator, prepared: []const Prepared) void {
    for (prepared) |item| item.deinit(allocator);
}

fn ensureOwnedBuffer(
    allocator: std.mem.Allocator,
    out: *?std.ArrayList(u8),
    prefix: []const u8,
) std.mem.Allocator.Error!void {
    if (out.* != null) return;

    var buf = std.ArrayList(u8){};
    errdefer buf.deinit(allocator);
    try buf.appendSlice(allocator, prefix);
    out.* = buf;
}

fn utf8SequenceLength(first: u8) ?usize {
    if (first < 0x80) return 1;
    if (first < 0xC2) return null;
    if (first < 0xE0) return 2;
    if (first < 0xF0) return 3;
    if (first < 0xF5) return 4;
    return null;
}

fn mapCodepoint(cp: u21) CodepointMap {
    if (cp >= 0xFF01 and cp <= 0xFF5E) {
        return .{ .scalar = cp - 0xFEE0 };
    }

    return switch (cp) {
        0x00A0,
        0x1680,
        0x180E,
        0x2000...0x200A,
        0x202F,
        0x205F,
        0x3000,
        => .{ .scalar = ' ' },

        0x2028,
        0x2029,
        => .{ .scalar = '\n' },

        0x200B,
        0x2060,
        0xFEFF,
        => .drop,

        0x2018,
        0x2019,
        0x201A,
        0x201B,
        0x2032,
        => .{ .scalar = '\'' },

        0x201C,
        0x201D,
        0x201E,
        0x201F,
        0x2033,
        => .{ .scalar = '"' },

        0x2010,
        0x2011,
        0x2012,
        0x2013,
        0x2014,
        0x2015,
        0x2212,
        => .{ .scalar = '-' },

        else => .same,
    };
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
        0xFF9E => .{ .cp = 0x309B },
        0xFF9F => .{ .cp = 0x309C },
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

fn appendCodepoint(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    cp: u21,
) std.mem.Allocator.Error!void {
    var buf: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &buf) catch unreachable;
    try out.appendSlice(allocator, buf[0..@intCast(n)]);
}

const testing = std.testing;

test "prepare borrows already-clean ASCII text" {
    const prepared = try prepare(testing.allocator, "alpha beta");
    defer prepared.deinit(testing.allocator);

    try testing.expect(prepared.owned == null);
    try testing.expectEqualStrings("alpha beta", prepared.text);
}

test "prepare folds width and preserves paragraph breaks" {
    const prepared = try prepare(testing.allocator, "Ｈｅｌｌｏ，\u{3000}世界！\r\n\r\n");
    defer prepared.deinit(testing.allocator);

    try testing.expectEqualStrings("Hello, 世界!\n\n", prepared.text);
}

test "prepare folds halfwidth kana and punctuation without sparse segmentation" {
    const prepared = try prepare(testing.allocator, "ＡＢＣ ｢ｶﾞｯﾂﾎﾟｰｽﾞ｣ 机器学习");
    defer prepared.deinit(testing.allocator);

    try testing.expectEqualStrings("ABC 「ガッツポーズ」 机器学习", prepared.text);
}

test "prepare drops transport noise and folds smart punctuation" {
    const prepared = try prepare(testing.allocator, "\u{FEFF}“foo” — bar");
    defer prepared.deinit(testing.allocator);

    try testing.expectEqualStrings("\"foo\" - bar", prepared.text);
}

test "prepare preserves stable CJK text without allocation" {
    const prepared = try prepare(testing.allocator, "机器学习");
    defer prepared.deinit(testing.allocator);

    try testing.expect(prepared.owned == null);
    try testing.expectEqualStrings("机器学习", prepared.text);
}

test "prepare preserves zero-width joiners by default" {
    const prepared = try prepare(testing.allocator, "a\u{200D}b");
    defer prepared.deinit(testing.allocator);

    try testing.expect(prepared.owned == null);
    try testing.expectEqualStrings("a\u{200D}b", prepared.text);
}

test "prepare does not leak sparse analyzer normalization into dense text" {
    const raw = "ＡＢＣ ｶﾀｶﾅ 机器学习";
    const prepared = try prepare(testing.allocator, raw);
    defer prepared.deinit(testing.allocator);

    try testing.expectEqualStrings("ABC カタカナ 机器学习", prepared.text);

    const toks = try sparse_analyzer.collectTokens(testing.allocator, sparse_analyzer.AnalyzerSpec.unicodeStandard(), raw);
    defer {
        for (toks) |tok| testing.allocator.free(tok);
        testing.allocator.free(toks);
    }

    const expected_sparse = [_][]const u8{ "abc", "カ", "タ", "カ", "ナ", "机", "器", "学", "习" };
    try testing.expectEqual(expected_sparse.len, toks.len);
    for (expected_sparse, toks) |want, got| try testing.expectEqualStrings(want, got);
    try testing.expect(!std.mem.eql(u8, prepared.text, "abc カ タ カ ナ 机 器 学 习"));
}

test "prepare is idempotent" {
    const first = try prepare(testing.allocator, "Ｈｅｌｌｏ\r\n“世界” ｶﾀｶﾅ");
    defer first.deinit(testing.allocator);
    const second = try prepare(testing.allocator, first.text);
    defer second.deinit(testing.allocator);

    try testing.expect(second.owned == null);
    try testing.expectEqualStrings(first.text, second.text);
}
