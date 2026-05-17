// mlir_parse.zig — Minimal linalg MLIR subset parser.
//
// Pragmatic scope:
//   - Lexer for standard MLIR tokens.
//   - Parser recognizes `module { ... }`, `func.func @name(%arg0: tensor<...>) -> tensor<...>`
//   - Ops recognized: linalg.matmul, linalg.generic (opaque), arith.constant,
//     tensor.empty, iree_input.global, func.return.
//   - Produces our ir.Graph with best-effort shape recovery.
//
// NOT a full MLIR parser. Use iree-opt as a preprocessor to normalize
// upstream torch/stablehlo MLIR down to the linalg subset before parsing.

const std = @import("std");
const tensor = @import("../ir/tensor.zig");
const ops = @import("../ir/ops.zig");
const graph_mod = @import("../ir/graph.zig");

pub const ParseError = error{
    UnexpectedToken,
    ExpectedIdentifier,
    ExpectedInteger,
    ExpectedOpenBrace,
    ExpectedCloseBrace,
    InvalidTypeSyntax,
    UnknownOp,
    UnsupportedDtype,
    ValueNotFound,
};

pub const TokenKind = enum {
    identifier, // foo, func, tensor, linalg.matmul
    percent_name, // %arg0
    at_name, // @weight
    integer,
    float_lit,
    string_lit,
    colon,
    comma,
    semicolon,
    l_paren,
    r_paren,
    l_bracket,
    r_bracket,
    l_brace,
    r_brace,
    l_angle,
    r_angle,
    equal,
    arrow, // ->
    star, // * for tensor<NxMx...>
    question, // ? for dynamic dim
    eof,
};

pub const Token = struct {
    kind: TokenKind,
    text: []const u8,
    line: u32,
};

pub const Lexer = struct {
    src: []const u8,
    pos: usize = 0,
    line: u32 = 1,

    pub fn init(src: []const u8) Lexer {
        return .{ .src = src };
    }

    pub fn next(self: *Lexer) Token {
        self.skipWhitespaceAndComments();
        if (self.pos >= self.src.len) return .{ .kind = .eof, .text = "", .line = self.line };
        const c = self.src[self.pos];
        const start = self.pos;

        // Single-char punctuation
        switch (c) {
            ',' => { self.pos += 1; return .{ .kind = .comma, .text = self.src[start..self.pos], .line = self.line }; },
            ';' => { self.pos += 1; return .{ .kind = .semicolon, .text = self.src[start..self.pos], .line = self.line }; },
            '(' => { self.pos += 1; return .{ .kind = .l_paren, .text = self.src[start..self.pos], .line = self.line }; },
            ')' => { self.pos += 1; return .{ .kind = .r_paren, .text = self.src[start..self.pos], .line = self.line }; },
            '[' => { self.pos += 1; return .{ .kind = .l_bracket, .text = self.src[start..self.pos], .line = self.line }; },
            ']' => { self.pos += 1; return .{ .kind = .r_bracket, .text = self.src[start..self.pos], .line = self.line }; },
            '{' => { self.pos += 1; return .{ .kind = .l_brace, .text = self.src[start..self.pos], .line = self.line }; },
            '}' => { self.pos += 1; return .{ .kind = .r_brace, .text = self.src[start..self.pos], .line = self.line }; },
            '<' => { self.pos += 1; return .{ .kind = .l_angle, .text = self.src[start..self.pos], .line = self.line }; },
            '>' => { self.pos += 1; return .{ .kind = .r_angle, .text = self.src[start..self.pos], .line = self.line }; },
            ':' => { self.pos += 1; return .{ .kind = .colon, .text = self.src[start..self.pos], .line = self.line }; },
            '=' => { self.pos += 1; return .{ .kind = .equal, .text = self.src[start..self.pos], .line = self.line }; },
            '*' => { self.pos += 1; return .{ .kind = .star, .text = self.src[start..self.pos], .line = self.line }; },
            '?' => { self.pos += 1; return .{ .kind = .question, .text = self.src[start..self.pos], .line = self.line }; },
            '%' => {
                self.pos += 1;
                while (self.pos < self.src.len and isIdentChar(self.src[self.pos])) self.pos += 1;
                return .{ .kind = .percent_name, .text = self.src[start..self.pos], .line = self.line };
            },
            '@' => {
                self.pos += 1;
                while (self.pos < self.src.len and isIdentChar(self.src[self.pos])) self.pos += 1;
                return .{ .kind = .at_name, .text = self.src[start..self.pos], .line = self.line };
            },
            '-' => {
                if (self.pos + 1 < self.src.len and self.src[self.pos + 1] == '>') {
                    self.pos += 2;
                    return .{ .kind = .arrow, .text = self.src[start..self.pos], .line = self.line };
                }
                // else integer (negative)
                self.pos += 1;
                while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) self.pos += 1;
                return .{ .kind = .integer, .text = self.src[start..self.pos], .line = self.line };
            },
            '"' => {
                self.pos += 1;
                while (self.pos < self.src.len and self.src[self.pos] != '"') self.pos += 1;
                if (self.pos < self.src.len) self.pos += 1; // closing quote
                return .{ .kind = .string_lit, .text = self.src[start..self.pos], .line = self.line };
            },
            else => {},
        }
        if (std.ascii.isDigit(c)) {
            var saw_dot = false;
            while (self.pos < self.src.len) {
                const ch = self.src[self.pos];
                if (std.ascii.isDigit(ch)) {
                    self.pos += 1;
                } else if (ch == '.' and !saw_dot) {
                    saw_dot = true;
                    self.pos += 1;
                } else break;
            }
            return .{
                .kind = if (saw_dot) .float_lit else .integer,
                .text = self.src[start..self.pos],
                .line = self.line,
            };
        }
        if (std.ascii.isAlphabetic(c) or c == '_') {
            while (self.pos < self.src.len and isIdentChar(self.src[self.pos])) self.pos += 1;
            // Also consume dotted ops like `linalg.matmul`
            while (self.pos + 1 < self.src.len and self.src[self.pos] == '.' and isIdentChar(self.src[self.pos + 1])) {
                self.pos += 1; // dot
                while (self.pos < self.src.len and isIdentChar(self.src[self.pos])) self.pos += 1;
            }
            return .{ .kind = .identifier, .text = self.src[start..self.pos], .line = self.line };
        }
        // Unknown — advance one byte
        self.pos += 1;
        return .{ .kind = .identifier, .text = self.src[start..self.pos], .line = self.line };
    }

    fn skipWhitespaceAndComments(self: *Lexer) void {
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r') {
                self.pos += 1;
            } else if (c == '\n') {
                self.pos += 1;
                self.line += 1;
            } else if (c == '/' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '/') {
                // // line comment
                while (self.pos < self.src.len and self.src[self.pos] != '\n') self.pos += 1;
            } else break;
        }
    }

    fn isIdentChar(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_';
    }
};

pub const ParsedType = struct {
    dtype: tensor.DType,
    shape: tensor.Shape,
};

/// Parse "tensor<16x128xf16>" / "tensor<?x?xf32>" etc starting from just after 'tensor'.
/// Lexer is positioned after the `tensor` keyword.
pub fn parseTensorType(lex: *Lexer) !ParsedType {
    const open = lex.next();
    if (open.kind != .l_angle) return ParseError.InvalidTypeSyntax;

    var dims: [6]i64 = .{ 0, 0, 0, 0, 0, 0 };
    var rank: u8 = 0;
    // Parse `N`(x|?`x`)+ type
    // The dim run ends when we see an identifier (the dtype).
    while (true) {
        const t = lex.next();
        switch (t.kind) {
            .integer => {
                if (rank >= dims.len) return ParseError.InvalidTypeSyntax;
                dims[rank] = std.fmt.parseInt(i64, t.text, 10) catch return ParseError.InvalidTypeSyntax;
                rank += 1;
            },
            .question => {
                if (rank >= dims.len) return ParseError.InvalidTypeSyntax;
                dims[rank] = tensor.DYNAMIC;
                rank += 1;
            },
            .identifier => {
                // This is the dtype — like "f16x128" may tokenize as ident "f16x128".
                // We treat the whole identifier: leading dims in it are legal.
                const dtype = parseDtypeName(t.text) orelse {
                    // Maybe the identifier starts with digits-x-digits-x-dtype (e.g. "128xf16")
                    // because our lexer doesn't split on 'x'. Fall back to manual split.
                    const parsed = try parseMixedDimDtype(t.text, &dims, rank);
                    rank = parsed.rank;
                    const end_angle = lex.next();
                    if (end_angle.kind != .r_angle) return ParseError.InvalidTypeSyntax;
                    return ParsedType{
                        .dtype = parsed.dtype,
                        .shape = .{ .dims = dims, .rank = rank },
                    };
                };
                const end_angle = lex.next();
                if (end_angle.kind != .r_angle) return ParseError.InvalidTypeSyntax;
                return ParsedType{ .dtype = dtype, .shape = .{ .dims = dims, .rank = rank } };
            },
            else => return ParseError.InvalidTypeSyntax,
        }
    }
}

/// Fallback: lexer gave us "128xf16" as one identifier because 'x' is ident-char.
/// Split it into dim-run + dtype suffix.
const MixedParse = struct { dtype: tensor.DType, rank: u8 };
fn parseMixedDimDtype(text: []const u8, dims_out: *[6]i64, rank_in: u8) !MixedParse {
    var rank = rank_in;
    var i: usize = 0;
    // Skip a leading 'x' (token-boundary artifact when the dim run came from
    // a separate integer token preceding this identifier).
    if (i < text.len and text[i] == 'x') i += 1;
    while (i < text.len) {
        if (std.ascii.isDigit(text[i])) {
            const start = i;
            while (i < text.len and std.ascii.isDigit(text[i])) i += 1;
            if (rank >= dims_out.len) return ParseError.InvalidTypeSyntax;
            dims_out[rank] = std.fmt.parseInt(i64, text[start..i], 10) catch return ParseError.InvalidTypeSyntax;
            rank += 1;
            if (i < text.len and text[i] == 'x') i += 1;
        } else {
            // Remaining = dtype name
            const dtype = parseDtypeName(text[i..]) orelse return ParseError.UnsupportedDtype;
            return .{ .dtype = dtype, .rank = rank };
        }
    }
    return ParseError.UnsupportedDtype;
}

pub fn parseDtypeName(name: []const u8) ?tensor.DType {
    const map = .{
        .{ "f16", tensor.DType.f16 },    .{ "bf16", tensor.DType.bf16 },
        .{ "f32", tensor.DType.f32 },    .{ "f64", tensor.DType.f64 },
        .{ "i8", tensor.DType.i8 },      .{ "i16", tensor.DType.i16 },
        .{ "i32", tensor.DType.i32 },    .{ "i64", tensor.DType.i64 },
        .{ "u8", tensor.DType.u8 },      .{ "u16", tensor.DType.u16 },
        .{ "u32", tensor.DType.u32 },    .{ "u64", tensor.DType.u64 },
        .{ "i1", tensor.DType.bool_ },
    };
    inline for (map) |m| if (std.mem.eql(u8, name, m[0])) return m[1];
    return null;
}

/// Parse a TINY MLIR source and produce a Graph.
/// Supported structure:
///   module { func.func @foo(%a: tensor<...>, %b: tensor<...>) -> tensor<...> {
///     %0 = linalg.matmul ins(%a, %b : ...) outs(%init : ...) -> tensor<...>
///     return %0 : tensor<...>
///   } }
/// More complex ops produce `.custom_opaque` nodes (lowered later via the
/// admission lane or an explicit rewrite pass).
pub fn parseProgram(src: []const u8, allocator: std.mem.Allocator) !graph_mod.Graph {
    var g = graph_mod.Graph.init(allocator);
    errdefer g.deinit();

    var lex = Lexer.init(src);
    var value_map = std.StringHashMap(graph_mod.ValueId).init(g.allocator());
    // (Arena handles all cleanup.)

    while (true) {
        const t = lex.next();
        if (t.kind == .eof) break;
        if (t.kind == .identifier and std.mem.eql(u8, t.text, "func")) {
            _ = lex.next(); // '.' or 'func'-name continuation handled in lexer
            // We don't know if lexer combined "func.func" into one ident; handle both.
        }
        if (t.kind == .identifier and (std.mem.eql(u8, t.text, "func.func") or std.mem.eql(u8, t.text, "func"))) {
            try parseFunc(&lex, &g, &value_map);
        }
    }

    return g;
}

fn parseFunc(
    lex: *Lexer,
    g: *graph_mod.Graph,
    value_map: *std.StringHashMap(graph_mod.ValueId),
) !void {
    // Expect: @name ( %arg0: tensor<...> [, %argN: tensor<...>]* ) -> tensor<...> { body } }
    const name = lex.next();
    if (name.kind != .at_name) return ParseError.ExpectedIdentifier;
    const lp = lex.next();
    if (lp.kind != .l_paren) return ParseError.UnexpectedToken;

    // Parse args
    while (true) {
        var t = lex.next();
        if (t.kind == .r_paren) break;
        if (t.kind == .comma) t = lex.next();
        if (t.kind != .percent_name) continue;
        const arg_name = t.text;
        const colon = lex.next();
        if (colon.kind != .colon) return ParseError.UnexpectedToken;
        const tensor_kw = lex.next();
        if (tensor_kw.kind != .identifier or !std.mem.eql(u8, tensor_kw.text, "tensor")) return ParseError.InvalidTypeSyntax;
        const parsed = try parseTensorType(lex);
        const ty = tensor.TensorType.init(parsed.shape, parsed.dtype, .activation);
        const vid = try g.addValue(ty, graph_mod.NONE, arg_name);
        try value_map.put(try g.allocator().dupe(u8, arg_name), vid);
    }
    // Expect -> tensor<...>
    const arrow = lex.next();
    if (arrow.kind != .arrow) return ParseError.UnexpectedToken;
    _ = lex.next(); // tensor
    _ = try parseTensorType(lex);
    // body
    const lb = lex.next();
    if (lb.kind != .l_brace) return ParseError.ExpectedOpenBrace;
    // Parse statements until '}'
    try parseBody(lex, g, value_map);
}

fn parseBody(
    lex: *Lexer,
    g: *graph_mod.Graph,
    value_map: *std.StringHashMap(graph_mod.ValueId),
) !void {
    while (true) {
        const t = lex.next();
        switch (t.kind) {
            .r_brace, .eof => return,
            .percent_name => {
                // %N = <op> ...
                const eq = lex.next();
                if (eq.kind != .equal) continue;
                const op_tok = lex.next();
                if (op_tok.kind != .identifier) continue;
                try parseStatement(lex, g, value_map, t.text, op_tok.text);
            },
            .identifier => {
                if (std.mem.eql(u8, t.text, "return") or std.mem.eql(u8, t.text, "func.return")) {
                    // Consume up to the next newline / type annotation.
                    var inner = lex.next();
                    while (inner.kind != .r_brace and inner.kind != .eof) {
                        if (inner.kind == .percent_name) {
                            if (value_map.get(inner.text)) |vid| try g.markOutput(vid);
                        }
                        inner = lex.next();
                    }
                    return;
                }
            },
            else => {},
        }
    }
}

fn parseStatement(
    lex: *Lexer,
    g: *graph_mod.Graph,
    value_map: *std.StringHashMap(graph_mod.ValueId),
    result_name: []const u8,
    op_name: []const u8,
) !void {
    // Recognize a tiny set of ops; else produce a custom_opaque placeholder.
    var ir_op: ops.Op = .custom_opaque;
    if (std.mem.eql(u8, op_name, "linalg.matmul") or std.mem.eql(u8, op_name, "linalg.batch_matmul"))
        ir_op = if (std.mem.eql(u8, op_name, "linalg.batch_matmul")) .batch_matmul else .matmul
    else if (std.mem.eql(u8, op_name, "linalg.generic"))
        ir_op = .custom_opaque // caller lifts via pattern match
    else if (std.mem.eql(u8, op_name, "tensor.empty"))
        ir_op = .reshape // placeholder; tensor.empty has no math
    else if (std.mem.eql(u8, op_name, "arith.constant"))
        ir_op = .reshape;

    // Collect %-named operands encountered before the output type annotation.
    var inputs: std.ArrayList(graph_mod.ValueId) = .{};
    defer inputs.deinit(g.allocator());

    // Scan tokens until we find `-> tensor<...>` (the return-type sentinel).
    var saw_arrow = false;
    while (!saw_arrow) {
        const t = lex.next();
        switch (t.kind) {
            .percent_name => {
                if (value_map.get(t.text)) |vid| {
                    try inputs.append(g.allocator(), vid);
                }
            },
            .arrow => saw_arrow = true,
            .eof, .r_brace => return ParseError.UnexpectedToken,
            else => {},
        }
    }
    _ = lex.next(); // "tensor"
    const out_parsed = try parseTensorType(lex);
    const out_ty = tensor.TensorType.init(out_parsed.shape, out_parsed.dtype, .activation);

    const nid = try g.addNode(ir_op, .{}, inputs.items, &[_]tensor.TensorType{out_ty});
    // Map result name to the output value id.
    const out_vid = g.getNode(nid).outputs[0];
    try value_map.put(try g.allocator().dupe(u8, result_name), out_vid);
}

// ============================================================
// Tests
// ============================================================

test "mlir_parse: lexer tokens basic" {
    var lex = Lexer.init("func.func @foo(%x: tensor<4xf16>) -> tensor<4xf16>");
    const a = lex.next();
    try std.testing.expectEqual(TokenKind.identifier, a.kind);
    try std.testing.expectEqualStrings("func.func", a.text);

    const b = lex.next();
    try std.testing.expectEqual(TokenKind.at_name, b.kind);
    try std.testing.expectEqualStrings("@foo", b.text);

    const c = lex.next();
    try std.testing.expectEqual(TokenKind.l_paren, c.kind);

    const d = lex.next();
    try std.testing.expectEqual(TokenKind.percent_name, d.kind);
    try std.testing.expectEqualStrings("%x", d.text);
}

test "mlir_parse: parseTensorType handles static + dynamic dims" {
    var lex = Lexer.init("<4x128xf16>");
    const t = try parseTensorType(&lex);
    try std.testing.expectEqual(@as(u8, 2), t.shape.rank);
    try std.testing.expectEqual(@as(i64, 4), t.shape.dims[0]);
    try std.testing.expectEqual(@as(i64, 128), t.shape.dims[1]);
    try std.testing.expectEqual(tensor.DType.f16, t.dtype);
}

test "mlir_parse: parseTensorType scalar f32" {
    var lex = Lexer.init("<f32>");
    const t = try parseTensorType(&lex);
    try std.testing.expectEqual(@as(u8, 0), t.shape.rank);
    try std.testing.expectEqual(tensor.DType.f32, t.dtype);
}

test "mlir_parse: parseProgram matmul function produces a Graph" {
    const a = std.testing.allocator;
    const src =
        \\module {
        \\  func.func @simple_mm(%a: tensor<4x512xf16>, %b: tensor<512x2048xf16>) -> tensor<4x2048xf16> {
        \\    %0 = linalg.matmul ins(%a, %b : tensor<4x512xf16>, tensor<512x2048xf16>) outs(%empty : tensor<4x2048xf16>) -> tensor<4x2048xf16>
        \\    return %0 : tensor<4x2048xf16>
        \\  }
        \\}
    ;
    var g = try parseProgram(src, a);
    defer g.deinit();

    // 2 args + 1 matmul output = 3 values; 1 matmul node.
    try std.testing.expect(g.valueCount() >= 2);
    try std.testing.expect(g.nodeCount() >= 1);

    // The recognized matmul node should be in the graph.
    var found_matmul = false;
    for (g.nodes.items) |n| if (n.op == .matmul) {
        found_matmul = true;
    };
    try std.testing.expect(found_matmul);
    // return was parsed — one output marked
    try std.testing.expect(g.outputs.items.len >= 1);
}

test "mlir_parse: unknown op falls back to custom_opaque" {
    const a = std.testing.allocator;
    const src =
        \\module {
        \\  func.func @unknown(%a: tensor<4xf32>) -> tensor<4xf32> {
        \\    %0 = never_seen_op.experimental %a : tensor<4xf32> -> tensor<4xf32>
        \\    return %0 : tensor<4xf32>
        \\  }
        \\}
    ;
    var g = try parseProgram(src, a);
    defer g.deinit();

    var found_opaque = false;
    for (g.nodes.items) |n| if (n.op == .custom_opaque) {
        found_opaque = true;
    };
    try std.testing.expect(found_opaque);
}

test "mlir_parse: parseDtypeName covers standard MLIR types" {
    try std.testing.expectEqual(tensor.DType.f16, parseDtypeName("f16").?);
    try std.testing.expectEqual(tensor.DType.f32, parseDtypeName("f32").?);
    try std.testing.expectEqual(tensor.DType.bf16, parseDtypeName("bf16").?);
    try std.testing.expectEqual(tensor.DType.i32, parseDtypeName("i32").?);
    try std.testing.expectEqual(@as(?tensor.DType, null), parseDtypeName("quantum"));
}

test "mlir_parse: dynamic dim support" {
    var lex = Lexer.init("<?x512xf16>");
    const t = try parseTensorType(&lex);
    try std.testing.expectEqual(@as(u8, 2), t.shape.rank);
    try std.testing.expectEqual(tensor.DYNAMIC, t.shape.dims[0]);
    try std.testing.expectEqual(@as(i64, 512), t.shape.dims[1]);
}
