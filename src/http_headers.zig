const std = @import("std");

pub fn findContentLength(headers: []const u8) ?usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = line[0..colon];
        if (asciiEqIgnoreCase(name, "Content-Length")) {
            var v = line[colon + 1 ..];
            while (v.len > 0 and (v[0] == ' ' or v[0] == '\t')) : (v = v[1..]) {}
            return std.fmt.parseInt(usize, v, 10) catch null;
        }
    }
    return null;
}

pub fn asciiEqIgnoreCase(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        const xl = if (x >= 'A' and x <= 'Z') x | 0x20 else x;
        const yl = if (y >= 'A' and y <= 'Z') y | 0x20 else y;
        if (xl != yl) return false;
    }
    return true;
}

const testing = std.testing;

test "findContentLength finds CL header case-insensitively" {
    const h1 = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 42\r\nx: y";
    try testing.expectEqual(@as(?usize, 42), findContentLength(h1));

    const h2 = "POST / HTTP/1.1\r\ncontent-length:   19\r\n";
    try testing.expectEqual(@as(?usize, 19), findContentLength(h2));

    const h3 = "POST / HTTP/1.1\r\nContent-Type: application/json\r\n";
    try testing.expectEqual(@as(?usize, null), findContentLength(h3));
}

test "findContentLength returns null on malformed numeric value" {
    const h = "POST / HTTP/1.1\r\nContent-Length: not-a-number\r\n";
    try testing.expectEqual(@as(?usize, null), findContentLength(h));
}
