// formula_expr.zig — FormulaExpr DSL: lexer, parser, type checker, evaluator.
//
// Contract (plan v4.2 Part II.4):
//   Replaces `[]const u8` string fields in ExecutionContract with a
//   parseable AST. Discharges `string_formula_unparseable`,
//   `missing_cost_formula`, `approx_memory_pollutes_proof` (partial).
//
// Grammar (M1 Phase 1-a minimal):
//   expr        := cmp
//   cmp         := addsub ( ('==' | '!=' | '<=' | '>=' | '<' | '>') addsub )?
//   addsub      := mul ( ('+' | '-') mul )*
//   mul         := unary ( ('*' | '/' | '%') unary )*
//   unary       := '-' unary | primary
//   primary     := integer | identifier | '(' expr ')' | funcall
//   funcall     := identifier '(' arglist? ')'
//   arglist     := expr (',' expr)*
//   identifier  := [a-zA-Z_][a-zA-Z0-9_']*  (allow trailing quote like s')
//   integer     := [0-9]+
//
// Built-in refs:
//   - bare identifier → axis ref (EvalCtx.axis_values[name])
//   - axis(name)      → explicit axis ref (same as bare, but clearer in corpus)
//   - dsize(dtype)    → byte size of *named* dtype (f16=2, bf16=2, f32=4, i8=1)
//   - dtype_bytes     → byte size of EvalCtx.default_dtype; errors if unset.
//                       NOT a synonym for dsize(): it's a context-dependent
//                       reference used when a kernel's formula abstracts
//                       over the dtype (e.g. fused-attention "(3*b*h*s*d +
//                       b*h*s) * dtype_bytes" works for any fp16/bf16 cast).
//   - mesh(name)      → mesh dim value (EvalCtx.mesh_values[name])
//   - max(a, b)       → max of two ints
//   - min(a, b)       → min of two ints
//   - if(cond, t, f)  → ternary: evaluates t if cond bool is true, else f
//   - collective(k)   → true iff collective `k` is scheduled in EvalCtx
//
// Types: Int (i64) / Bool / Tag (non-arith string like "optional")
//
// Plane: Semantic (law, narrow waist dependency). Pure — no side effects.

const std = @import("std");

// ===========================================================================
// Tokens
// ===========================================================================

pub const TokenKind = enum {
    // Literals
    integer,
    identifier,
    // Operators
    plus, // +
    minus, // -
    star, // *
    slash, // /
    percent, // %
    eq, // ==
    ne, // !=
    le, // <=
    ge, // >=
    lt, // <
    gt, // >
    lparen, // (
    rparen, // )
    comma, // ,
    // Sentinels
    eof,
};

pub const Token = struct {
    kind: TokenKind,
    start: usize, // byte offset into source
    len: usize,
    int_value: i64 = 0, // only for .integer
};

pub const LexError = error{
    UnexpectedCharacter,
    IntegerOverflow,
};

pub const Lexer = struct {
    source: []const u8,
    pos: usize,

    pub fn init(source: []const u8) Lexer {
        return .{ .source = source, .pos = 0 };
    }

    fn peek(self: *const Lexer) ?u8 {
        return if (self.pos < self.source.len) self.source[self.pos] else null;
    }
    fn peekAt(self: *const Lexer, offset: usize) ?u8 {
        const p = self.pos + offset;
        return if (p < self.source.len) self.source[p] else null;
    }
    fn advance(self: *Lexer) void {
        self.pos += 1;
    }

    fn skipWhitespace(self: *Lexer) void {
        while (self.peek()) |c| {
            if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
                self.advance();
            } else break;
        }
    }

    pub fn next(self: *Lexer) LexError!Token {
        self.skipWhitespace();
        if (self.pos >= self.source.len) {
            return Token{ .kind = .eof, .start = self.pos, .len = 0 };
        }
        const start = self.pos;
        const c = self.source[self.pos];

        // Integer
        if (c >= '0' and c <= '9') {
            var value: i64 = 0;
            while (self.peek()) |ch| : (self.advance()) {
                if (ch < '0' or ch > '9') break;
                const d: i64 = @intCast(ch - '0');
                value = std.math.mul(i64, value, 10) catch return error.IntegerOverflow;
                value = std.math.add(i64, value, d) catch return error.IntegerOverflow;
            }
            return Token{ .kind = .integer, .start = start, .len = self.pos - start, .int_value = value };
        }

        // Identifier (allow trailing apostrophe: s', k')
        if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_') {
            self.advance();
            while (self.peek()) |ch| : (self.advance()) {
                if (!((ch >= 'a' and ch <= 'z') or
                    (ch >= 'A' and ch <= 'Z') or
                    (ch >= '0' and ch <= '9') or
                    ch == '_' or ch == '\''))
                {
                    break;
                }
            }
            return Token{ .kind = .identifier, .start = start, .len = self.pos - start };
        }

        // Operators
        const two: ?TokenKind = blk: {
            if (self.pos + 1 >= self.source.len) break :blk null;
            const t2 = self.source[self.pos .. self.pos + 2];
            if (std.mem.eql(u8, t2, "==")) break :blk .eq;
            if (std.mem.eql(u8, t2, "!=")) break :blk .ne;
            if (std.mem.eql(u8, t2, "<=")) break :blk .le;
            if (std.mem.eql(u8, t2, ">=")) break :blk .ge;
            break :blk null;
        };
        if (two) |k| {
            self.advance();
            self.advance();
            return Token{ .kind = k, .start = start, .len = 2 };
        }

        const one: TokenKind = switch (c) {
            '+' => .plus,
            '-' => .minus,
            '*' => .star,
            '/' => .slash,
            '%' => .percent,
            '<' => .lt,
            '>' => .gt,
            '(' => .lparen,
            ')' => .rparen,
            ',' => .comma,
            else => return error.UnexpectedCharacter,
        };
        self.advance();
        return Token{ .kind = one, .start = start, .len = 1 };
    }
};

// ===========================================================================
// AST
// ===========================================================================

pub const BinOp = enum {
    add,
    sub,
    mul,
    div,
    mod,
    eq,
    ne,
    le,
    ge,
    lt,
    gt,

    pub fn isComparison(self: BinOp) bool {
        return switch (self) {
            .eq, .ne, .le, .ge, .lt, .gt => true,
            else => false,
        };
    }
};

pub const NodeKind = enum {
    integer,
    axis_ref, // bare identifier resolving to axis
    funcall, // identifier '(' args ')'
    unary_neg,
    binop,
};

pub const Node = struct {
    kind: NodeKind,
    // Discriminated union fields (only the one for `kind` is meaningful).
    int_value: i64 = 0,
    // For axis_ref, funcall: identifier name slice (points into source).
    name: []const u8 = &.{},
    // For funcall: argument indices into Formula.nodes.
    args: []u32 = &.{},
    // For unary / binop: operand indices.
    lhs: u32 = 0,
    rhs: u32 = 0, // unused for unary
    // For binop: operator.
    op: BinOp = .add,
};

pub const Formula = struct {
    /// Owned copy of the original source. Every `Node.name` is a slice
    /// into this buffer, so Formula is self-contained — caller may free
    /// the original source immediately after parse() returns. (See
    /// ownership test below.)
    owned_source: []u8,
    /// Owned by Formula; freed by deinit().
    nodes: []Node,
    /// Index of the root node into `nodes`.
    root: u32,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Formula) void {
        for (self.nodes) |n| {
            if (n.args.len > 0) self.allocator.free(n.args);
        }
        self.allocator.free(self.nodes);
        self.allocator.free(self.owned_source);
    }
};

// ===========================================================================
// Parser
// ===========================================================================

pub const ParseError = error{
    UnexpectedToken,
    UnexpectedEof,
    IntegerOverflow,
    UnexpectedCharacter,
    ExpectedRParen,
    OutOfMemory,
};

pub const Parser = struct {
    allocator: std.mem.Allocator,
    lexer: Lexer,
    cur: Token,
    nodes: std.ArrayList(Node),
    /// Owned copy of the source; lexer points into this. Transferred to
    /// Formula.owned_source on successful parse; freed on error.
    owned_source: []u8,

    pub fn init(allocator: std.mem.Allocator, source: []const u8) ParseError!Parser {
        const owned = try allocator.dupe(u8, source);
        errdefer allocator.free(owned);
        var lex = Lexer.init(owned);
        const first = try lex.next();
        return .{
            .allocator = allocator,
            .lexer = lex,
            .cur = first,
            .nodes = std.ArrayList(Node){},
            .owned_source = owned,
        };
    }

    fn bump(self: *Parser) ParseError!Token {
        const prev = self.cur;
        self.cur = try self.lexer.next();
        return prev;
    }

    fn expect(self: *Parser, kind: TokenKind) ParseError!Token {
        if (self.cur.kind != kind) return error.UnexpectedToken;
        return try self.bump();
    }

    fn addNode(self: *Parser, n: Node) ParseError!u32 {
        try self.nodes.append(self.allocator, n);
        return @intCast(self.nodes.items.len - 1);
    }

    pub fn parse(self: *Parser) ParseError!Formula {
        const root = try self.parseExpr();
        if (self.cur.kind != .eof) return error.UnexpectedToken;
        const owned_nodes = try self.nodes.toOwnedSlice(self.allocator);
        return Formula{
            .owned_source = self.owned_source,
            .nodes = owned_nodes,
            .root = root,
            .allocator = self.allocator,
        };
    }

    fn parseExpr(self: *Parser) ParseError!u32 {
        return try self.parseCmp();
    }

    fn parseCmp(self: *Parser) ParseError!u32 {
        const lhs = try self.parseAddSub();
        const op: ?BinOp = switch (self.cur.kind) {
            .eq => .eq,
            .ne => .ne,
            .le => .le,
            .ge => .ge,
            .lt => .lt,
            .gt => .gt,
            else => null,
        };
        if (op) |o| {
            _ = try self.bump();
            const rhs = try self.parseAddSub();
            return try self.addNode(.{ .kind = .binop, .op = o, .lhs = lhs, .rhs = rhs });
        }
        return lhs;
    }

    fn parseAddSub(self: *Parser) ParseError!u32 {
        var lhs = try self.parseMul();
        while (true) {
            const op: BinOp = switch (self.cur.kind) {
                .plus => .add,
                .minus => .sub,
                else => break,
            };
            _ = try self.bump();
            const rhs = try self.parseMul();
            lhs = try self.addNode(.{ .kind = .binop, .op = op, .lhs = lhs, .rhs = rhs });
        }
        return lhs;
    }

    fn parseMul(self: *Parser) ParseError!u32 {
        var lhs = try self.parseUnary();
        while (true) {
            const op: BinOp = switch (self.cur.kind) {
                .star => .mul,
                .slash => .div,
                .percent => .mod,
                else => break,
            };
            _ = try self.bump();
            const rhs = try self.parseUnary();
            lhs = try self.addNode(.{ .kind = .binop, .op = op, .lhs = lhs, .rhs = rhs });
        }
        return lhs;
    }

    fn parseUnary(self: *Parser) ParseError!u32 {
        if (self.cur.kind == .minus) {
            _ = try self.bump();
            const operand = try self.parseUnary();
            return try self.addNode(.{ .kind = .unary_neg, .lhs = operand });
        }
        return try self.parsePrimary();
    }

    fn parsePrimary(self: *Parser) ParseError!u32 {
        switch (self.cur.kind) {
            .integer => {
                const tok = try self.bump();
                return try self.addNode(.{ .kind = .integer, .int_value = tok.int_value });
            },
            .lparen => {
                _ = try self.bump();
                const inner = try self.parseExpr();
                if (self.cur.kind != .rparen) return error.ExpectedRParen;
                _ = try self.bump();
                return inner;
            },
            .identifier => {
                const tok = try self.bump();
                // Slice into owned_source: these pointers survive because
                // we own the buffer and release it only in Formula.deinit.
                const name = self.owned_source[tok.start .. tok.start + tok.len];
                // funcall?
                if (self.cur.kind == .lparen) {
                    _ = try self.bump();
                    var args = std.ArrayList(u32){};
                    defer args.deinit(self.allocator);
                    if (self.cur.kind != .rparen) {
                        const first = try self.parseExpr();
                        try args.append(self.allocator, first);
                        while (self.cur.kind == .comma) {
                            _ = try self.bump();
                            const more = try self.parseExpr();
                            try args.append(self.allocator, more);
                        }
                    }
                    if (self.cur.kind != .rparen) return error.ExpectedRParen;
                    _ = try self.bump();
                    const owned = try args.toOwnedSlice(self.allocator);
                    return try self.addNode(.{ .kind = .funcall, .name = name, .args = owned });
                }
                return try self.addNode(.{ .kind = .axis_ref, .name = name });
            },
            .eof => return error.UnexpectedEof,
            else => return error.UnexpectedToken,
        }
    }
};

pub fn parse(allocator: std.mem.Allocator, source: []const u8) ParseError!Formula {
    var parser = try Parser.init(allocator, source);
    errdefer {
        for (parser.nodes.items) |n| {
            if (n.args.len > 0) allocator.free(n.args);
        }
        parser.nodes.deinit(allocator);
        allocator.free(parser.owned_source);
    }
    return try parser.parse();
}

// ===========================================================================
// Type Check
// ===========================================================================

pub const Schema = struct {
    /// Known axis names.
    axes: []const []const u8 = &.{},
    /// Known dtype names.
    dtypes: []const []const u8 = &.{},
    /// Known mesh axis names.
    mesh_axes: []const []const u8 = &.{},
};

pub const TypeError = error{
    UnknownAxis,
    UnknownDtype,
    UnknownMeshAxis,
    UnknownFunction,
    FunctionArity,
    UnsupportedCompareInArith,
};

/// Built-in function arities. Unknown name → null → type error.
fn funcArity(name: []const u8) ?usize {
    if (std.mem.eql(u8, name, "axis")) return 1;
    if (std.mem.eql(u8, name, "dsize")) return 1;
    if (std.mem.eql(u8, name, "mesh")) return 1;
    if (std.mem.eql(u8, name, "dtype_bytes")) return 0;
    if (std.mem.eql(u8, name, "max")) return 2;
    if (std.mem.eql(u8, name, "min")) return 2;
    if (std.mem.eql(u8, name, "if")) return 3; // if(cond, t, f)
    if (std.mem.eql(u8, name, "collective")) return 1;
    return null;
}

/// Walk the AST and verify every axis_ref / funcall references a known name.
pub fn typeCheck(f: *const Formula, schema: Schema) TypeError!void {
    return typeCheckNode(f, schema, f.root);
}

fn contains(haystack: []const []const u8, needle: []const u8) bool {
    for (haystack) |s| {
        if (std.mem.eql(u8, s, needle)) return true;
    }
    return false;
}

fn typeCheckNode(f: *const Formula, schema: Schema, idx: u32) TypeError!void {
    const n = f.nodes[idx];
    switch (n.kind) {
        .integer => {},
        .axis_ref => {
            // bare identifier = axis OR known sentinel like dtype_bytes (0-arg fn).
            if (funcArity(n.name)) |arity| {
                if (arity != 0) return error.FunctionArity;
                return;
            }
            if (!contains(schema.axes, n.name)) return error.UnknownAxis;
        },
        .funcall => {
            const arity = funcArity(n.name) orelse return error.UnknownFunction;
            if (n.args.len != arity) return error.FunctionArity;
            if (std.mem.eql(u8, n.name, "axis")) {
                const arg = f.nodes[n.args[0]];
                if (arg.kind != .axis_ref) return error.UnknownAxis;
                if (!contains(schema.axes, arg.name)) return error.UnknownAxis;
            } else if (std.mem.eql(u8, n.name, "dsize")) {
                const arg = f.nodes[n.args[0]];
                if (arg.kind != .axis_ref) return error.UnknownDtype;
                if (!contains(schema.dtypes, arg.name)) return error.UnknownDtype;
            } else if (std.mem.eql(u8, n.name, "mesh")) {
                const arg = f.nodes[n.args[0]];
                if (arg.kind != .axis_ref) return error.UnknownMeshAxis;
                if (!contains(schema.mesh_axes, arg.name)) return error.UnknownMeshAxis;
            } else if (std.mem.eql(u8, n.name, "max") or
                std.mem.eql(u8, n.name, "min"))
            {
                // Both args must type-check as arithmetic (recursive).
                try typeCheckNode(f, schema, n.args[0]);
                try typeCheckNode(f, schema, n.args[1]);
            } else if (std.mem.eql(u8, n.name, "if")) {
                // if(cond, then, else); all 3 args recurse.
                try typeCheckNode(f, schema, n.args[0]);
                try typeCheckNode(f, schema, n.args[1]);
                try typeCheckNode(f, schema, n.args[2]);
            } else if (std.mem.eql(u8, n.name, "collective")) {
                // Arg is a bare identifier naming the collective kind.
                const arg = f.nodes[n.args[0]];
                if (arg.kind != .axis_ref) return error.UnknownFunction;
                // We don't currently validate collective names against
                // a registry; any identifier is accepted and eval
                // compares against EvalCtx.active_collectives.
            } else {
                // dtype_bytes() 0-arity already checked.
            }
        },
        .unary_neg => try typeCheckNode(f, schema, n.lhs),
        .binop => {
            try typeCheckNode(f, schema, n.lhs);
            try typeCheckNode(f, schema, n.rhs);
        },
    }
}

// ===========================================================================
// Evaluator
// ===========================================================================

pub const AxisBinding = struct { name: []const u8, value: i64 };
pub const DtypeBinding = struct { name: []const u8, bytes: u8 };
pub const MeshBinding = struct { name: []const u8, value: i64 };

pub const EvalCtx = struct {
    axes: []const AxisBinding = &.{},
    dtypes: []const DtypeBinding = &.{},
    mesh: []const MeshBinding = &.{},
    /// Default dtype for `dtype_bytes` sentinel (when no dsize() arg given).
    /// If null and `dtype_bytes` is encountered, returns error.
    default_dtype: ?[]const u8 = null,
    /// Currently active collectives at this eval point (e.g. ["all_reduce",
    /// "all_gather"]). `collective(name)` returns true iff name is in this
    /// set. Used by partition law / rewrite legality checks.
    active_collectives: []const []const u8 = &.{},
};

pub const EvalError = error{
    UnknownAxis,
    UnknownDtype,
    UnknownMeshAxis,
    UnknownFunction,
    FunctionArity,
    NoDefaultDtype,
    DivByZero,
    IntegerOverflow,
    ComparisonInArithContext,
};

pub const EvalResult = union(enum) {
    int: i64,
    boolean: bool,
};

fn axisValue(ctx: EvalCtx, name: []const u8) EvalError!i64 {
    for (ctx.axes) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.value;
    }
    return error.UnknownAxis;
}
fn dtypeBytes(ctx: EvalCtx, name: []const u8) EvalError!i64 {
    for (ctx.dtypes) |b| {
        if (std.mem.eql(u8, b.name, name)) return @intCast(b.bytes);
    }
    return error.UnknownDtype;
}
fn meshValue(ctx: EvalCtx, name: []const u8) EvalError!i64 {
    for (ctx.mesh) |b| {
        if (std.mem.eql(u8, b.name, name)) return b.value;
    }
    return error.UnknownMeshAxis;
}

pub fn eval(f: *const Formula, ctx: EvalCtx) EvalError!EvalResult {
    return try evalNode(f, ctx, f.root);
}

fn evalInt(f: *const Formula, ctx: EvalCtx, idx: u32) EvalError!i64 {
    const r = try evalNode(f, ctx, idx);
    return switch (r) {
        .int => |v| v,
        .boolean => return error.ComparisonInArithContext,
    };
}

fn evalNode(f: *const Formula, ctx: EvalCtx, idx: u32) EvalError!EvalResult {
    const n = f.nodes[idx];
    switch (n.kind) {
        .integer => return .{ .int = n.int_value },
        .axis_ref => {
            // Could be dtype_bytes 0-arg sentinel.
            if (std.mem.eql(u8, n.name, "dtype_bytes")) {
                const dt = ctx.default_dtype orelse return error.NoDefaultDtype;
                return .{ .int = try dtypeBytes(ctx, dt) };
            }
            return .{ .int = try axisValue(ctx, n.name) };
        },
        .funcall => {
            if (std.mem.eql(u8, n.name, "axis")) {
                const arg = f.nodes[n.args[0]];
                return .{ .int = try axisValue(ctx, arg.name) };
            }
            if (std.mem.eql(u8, n.name, "dsize")) {
                const arg = f.nodes[n.args[0]];
                return .{ .int = try dtypeBytes(ctx, arg.name) };
            }
            if (std.mem.eql(u8, n.name, "mesh")) {
                const arg = f.nodes[n.args[0]];
                return .{ .int = try meshValue(ctx, arg.name) };
            }
            if (std.mem.eql(u8, n.name, "dtype_bytes")) {
                const dt = ctx.default_dtype orelse return error.NoDefaultDtype;
                return .{ .int = try dtypeBytes(ctx, dt) };
            }
            if (std.mem.eql(u8, n.name, "max")) {
                const a = try evalInt(f, ctx, n.args[0]);
                const b = try evalInt(f, ctx, n.args[1]);
                return .{ .int = if (a > b) a else b };
            }
            if (std.mem.eql(u8, n.name, "min")) {
                const a = try evalInt(f, ctx, n.args[0]);
                const b = try evalInt(f, ctx, n.args[1]);
                return .{ .int = if (a < b) a else b };
            }
            if (std.mem.eql(u8, n.name, "if")) {
                // if(cond, then, else); cond must eval to bool.
                const cond_res = try evalNode(f, ctx, n.args[0]);
                const cond_bool = switch (cond_res) {
                    .boolean => |v| v,
                    .int => return error.ComparisonInArithContext,
                };
                return try evalNode(f, ctx, if (cond_bool) n.args[1] else n.args[2]);
            }
            if (std.mem.eql(u8, n.name, "collective")) {
                const arg = f.nodes[n.args[0]];
                for (ctx.active_collectives) |c| {
                    if (std.mem.eql(u8, c, arg.name)) return .{ .boolean = true };
                }
                return .{ .boolean = false };
            }
            return error.UnknownFunction;
        },
        .unary_neg => {
            const v = try evalInt(f, ctx, n.lhs);
            return .{ .int = std.math.negate(v) catch return error.IntegerOverflow };
        },
        .binop => {
            const lv = try evalInt(f, ctx, n.lhs);
            const rv = try evalInt(f, ctx, n.rhs);
            return switch (n.op) {
                .add => .{ .int = std.math.add(i64, lv, rv) catch return error.IntegerOverflow },
                .sub => .{ .int = std.math.sub(i64, lv, rv) catch return error.IntegerOverflow },
                .mul => .{ .int = std.math.mul(i64, lv, rv) catch return error.IntegerOverflow },
                .div => blk: {
                    if (rv == 0) return error.DivByZero;
                    break :blk .{ .int = @divTrunc(lv, rv) };
                },
                .mod => blk: {
                    if (rv == 0) return error.DivByZero;
                    break :blk .{ .int = @rem(lv, rv) };
                },
                .eq => .{ .boolean = lv == rv },
                .ne => .{ .boolean = lv != rv },
                .le => .{ .boolean = lv <= rv },
                .ge => .{ .boolean = lv >= rv },
                .lt => .{ .boolean = lv < rv },
                .gt => .{ .boolean = lv > rv },
            };
        },
    }
}

// ===========================================================================
// Tests — 20 cases covering lexer / parser / type checker / evaluator.
// ===========================================================================

test "lex: integer + plus + integer" {
    var lex = Lexer.init("12+34");
    const t1 = try lex.next();
    try std.testing.expectEqual(TokenKind.integer, t1.kind);
    try std.testing.expectEqual(@as(i64, 12), t1.int_value);
    const t2 = try lex.next();
    try std.testing.expectEqual(TokenKind.plus, t2.kind);
    const t3 = try lex.next();
    try std.testing.expectEqual(TokenKind.integer, t3.kind);
    try std.testing.expectEqual(@as(i64, 34), t3.int_value);
    const t4 = try lex.next();
    try std.testing.expectEqual(TokenKind.eof, t4.kind);
}

test "lex: identifier with quote and underscore" {
    var lex = Lexer.init("  d_head s' x12  ");
    const t1 = try lex.next();
    try std.testing.expectEqual(TokenKind.identifier, t1.kind);
    try std.testing.expectEqual(@as(usize, 6), t1.len); // "d_head"
    const t2 = try lex.next();
    try std.testing.expectEqual(TokenKind.identifier, t2.kind);
    try std.testing.expectEqual(@as(usize, 2), t2.len); // "s'"
    const t3 = try lex.next();
    try std.testing.expectEqual(TokenKind.identifier, t3.kind);
    try std.testing.expectEqual(@as(usize, 3), t3.len); // "x12"
}

test "lex: two-char operators" {
    var lex = Lexer.init("a >= 8");
    _ = try lex.next(); // a
    const op = try lex.next();
    try std.testing.expectEqual(TokenKind.ge, op.kind);
    try std.testing.expectEqual(@as(usize, 2), op.len);
}

test "parse: 2*m*n*k" {
    var f = try parse(std.testing.allocator, "2*m*n*k");
    defer f.deinit();
    try std.testing.expect(f.nodes.len >= 4);
}

test "parse: (m*k + k*n + m*n) * dtype_bytes" {
    var f = try parse(std.testing.allocator, "(m*k + k*n + m*n) * dtype_bytes");
    defer f.deinit();
    // Root should be a binop(mul).
    const root = f.nodes[f.root];
    try std.testing.expectEqual(NodeKind.binop, root.kind);
    try std.testing.expectEqual(BinOp.mul, root.op);
}

test "parse: comparison j % 16 == 0" {
    var f = try parse(std.testing.allocator, "j % 16 == 0");
    defer f.deinit();
    const root = f.nodes[f.root];
    try std.testing.expectEqual(NodeKind.binop, root.kind);
    try std.testing.expectEqual(BinOp.eq, root.op);
}

test "parse: rejects trailing junk" {
    const result = parse(std.testing.allocator, "2+3 xyz");
    try std.testing.expectError(error.UnexpectedToken, result);
}

test "parse: rejects unbalanced paren" {
    const result = parse(std.testing.allocator, "(2+3");
    try std.testing.expectError(error.ExpectedRParen, result);
}

test "parse: unary minus" {
    var f = try parse(std.testing.allocator, "-m");
    defer f.deinit();
    try std.testing.expectEqual(NodeKind.unary_neg, f.nodes[f.root].kind);
}

test "typeCheck: axis names validated" {
    var f = try parse(std.testing.allocator, "2 * m * n * k");
    defer f.deinit();
    try typeCheck(&f, .{ .axes = &.{ "m", "n", "k" } });
    try std.testing.expectError(
        error.UnknownAxis,
        typeCheck(&f, .{ .axes = &.{ "m", "n" } }),
    );
}

test "typeCheck: dsize(f16) requires known dtype" {
    var f = try parse(std.testing.allocator, "m * dsize(f16)");
    defer f.deinit();
    try typeCheck(&f, .{
        .axes = &.{"m"},
        .dtypes = &.{ "f16", "f32" },
    });
    try std.testing.expectError(error.UnknownDtype, typeCheck(&f, .{
        .axes = &.{"m"},
        .dtypes = &.{"f32"},
    }));
}

test "typeCheck: mesh(tp) requires known mesh axis" {
    var f = try parse(std.testing.allocator, "mesh(tp) * m");
    defer f.deinit();
    try typeCheck(&f, .{ .axes = &.{"m"}, .mesh_axes = &.{ "tp", "dp" } });
    try std.testing.expectError(error.UnknownMeshAxis, typeCheck(&f, .{
        .axes = &.{"m"},
        .mesh_axes = &.{"dp"},
    }));
}

test "typeCheck: unknown function rejected" {
    var f = try parse(std.testing.allocator, "frobnicate(m)");
    defer f.deinit();
    try std.testing.expectError(error.UnknownFunction, typeCheck(&f, .{ .axes = &.{"m"} }));
}

test "typeCheck: dtype_bytes() 0-arity accepted" {
    var f = try parse(std.testing.allocator, "m * dtype_bytes");
    defer f.deinit();
    try typeCheck(&f, .{ .axes = &.{"m"}, .dtypes = &.{"f16"} });
}

test "eval: GEMM 2*m*n*k flops" {
    var f = try parse(std.testing.allocator, "2 * m * n * k");
    defer f.deinit();
    const r = try eval(&f, .{
        .axes = &.{
            .{ .name = "m", .value = 128 },
            .{ .name = "n", .value = 256 },
            .{ .name = "k", .value = 64 },
        },
    });
    try std.testing.expectEqual(@as(i64, 2 * 128 * 256 * 64), r.int);
}

test "eval: SDPA 4*b*h*s*s'*d with quoted axis" {
    var f = try parse(std.testing.allocator, "4*b*h*s*s'*d");
    defer f.deinit();
    const r = try eval(&f, .{
        .axes = &.{
            .{ .name = "b", .value = 2 },
            .{ .name = "h", .value = 16 },
            .{ .name = "s", .value = 512 },
            .{ .name = "s'", .value = 512 },
            .{ .name = "d", .value = 64 },
        },
    });
    try std.testing.expectEqual(@as(i64, 4 * 2 * 16 * 512 * 512 * 64), r.int);
}

test "eval: memory formula with dsize" {
    var f = try parse(std.testing.allocator, "(m*k + k*n + m*n) * dsize(f16)");
    defer f.deinit();
    const r = try eval(&f, .{
        .axes = &.{
            .{ .name = "m", .value = 100 },
            .{ .name = "k", .value = 200 },
            .{ .name = "n", .value = 300 },
        },
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
    });
    try std.testing.expectEqual(@as(i64, (100 * 200 + 200 * 300 + 100 * 300) * 2), r.int);
}

test "eval: dtype_bytes without default dtype errors" {
    var f = try parse(std.testing.allocator, "m * dtype_bytes");
    defer f.deinit();
    try std.testing.expectError(error.NoDefaultDtype, eval(&f, .{
        .axes = &.{.{ .name = "m", .value = 10 }},
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
    }));
}

test "eval: dtype_bytes with default dtype ok" {
    var f = try parse(std.testing.allocator, "m * dtype_bytes");
    defer f.deinit();
    const r = try eval(&f, .{
        .axes = &.{.{ .name = "m", .value = 10 }},
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
        .default_dtype = "f16",
    });
    try std.testing.expectEqual(@as(i64, 20), r.int);
}

test "eval: shape constraint j % 16 == 0 true case" {
    var f = try parse(std.testing.allocator, "j % 16 == 0");
    defer f.deinit();
    const r = try eval(&f, .{
        .axes = &.{.{ .name = "j", .value = 64 }},
    });
    try std.testing.expect(r.boolean);
}

test "eval: shape constraint j % 16 == 0 false case" {
    var f = try parse(std.testing.allocator, "j % 16 == 0");
    defer f.deinit();
    const r = try eval(&f, .{
        .axes = &.{.{ .name = "j", .value = 17 }},
    });
    try std.testing.expect(!r.boolean);
}

test "eval: collective barrier gate via mesh(cp) > 1" {
    var f = try parse(std.testing.allocator, "mesh(cp) > 1");
    defer f.deinit();
    const r = try eval(&f, .{
        .mesh = &.{ .{ .name = "cp", .value = 4 }, .{ .name = "tp", .value = 1 } },
    });
    try std.testing.expect(r.boolean);
}

test "eval: determinism — parse then eval twice = same int" {
    var f = try parse(std.testing.allocator, "2 * m * n * k + m");
    defer f.deinit();
    const ctx: EvalCtx = .{
        .axes = &.{
            .{ .name = "m", .value = 3 },
            .{ .name = "n", .value = 5 },
            .{ .name = "k", .value = 7 },
        },
    };
    const r1 = try eval(&f, ctx);
    const r2 = try eval(&f, ctx);
    try std.testing.expectEqual(r1.int, r2.int);
}

test "eval: div by zero rejected" {
    var f = try parse(std.testing.allocator, "m / 0");
    defer f.deinit();
    try std.testing.expectError(error.DivByZero, eval(&f, .{
        .axes = &.{.{ .name = "m", .value = 10 }},
    }));
}

test "builtin: max / min" {
    const allocator = std.testing.allocator;
    {
        var f = try parse(allocator, "max(m, n)");
        defer f.deinit();
        try typeCheck(&f, .{ .axes = &.{ "m", "n" } });
        const r = try eval(&f, .{
            .axes = &.{ .{ .name = "m", .value = 100 }, .{ .name = "n", .value = 200 } },
        });
        try std.testing.expectEqual(@as(i64, 200), r.int);
    }
    {
        var f = try parse(allocator, "min(m, n) * 2");
        defer f.deinit();
        try typeCheck(&f, .{ .axes = &.{ "m", "n" } });
        const r = try eval(&f, .{
            .axes = &.{ .{ .name = "m", .value = 50 }, .{ .name = "n", .value = 300 } },
        });
        try std.testing.expectEqual(@as(i64, 100), r.int);
    }
    // Covers cast.memory: i * max(src_bytes, dst_bytes).
    {
        var f = try parse(allocator, "i * max(src_bytes, dst_bytes)");
        defer f.deinit();
        try typeCheck(&f, .{ .axes = &.{ "i", "src_bytes", "dst_bytes" } });
        const r = try eval(&f, .{
            .axes = &.{
                .{ .name = "i", .value = 10 },
                .{ .name = "src_bytes", .value = 4 },
                .{ .name = "dst_bytes", .value = 2 },
            },
        });
        try std.testing.expectEqual(@as(i64, 40), r.int);
    }
}

test "builtin: if(cond, then, else)" {
    const allocator = std.testing.allocator;
    // Mimics the partition-law use: "if(mesh(cp) > 1, all_reduce_flops, 0)"
    var f = try parse(allocator, "if(mesh(cp) > 1, 2*m, 0)");
    defer f.deinit();
    try typeCheck(&f, .{ .axes = &.{"m"}, .mesh_axes = &.{"cp"} });

    {
        const r = try eval(&f, .{
            .axes = &.{.{ .name = "m", .value = 100 }},
            .mesh = &.{.{ .name = "cp", .value = 4 }},
        });
        try std.testing.expectEqual(@as(i64, 200), r.int);
    }
    {
        const r = try eval(&f, .{
            .axes = &.{.{ .name = "m", .value = 100 }},
            .mesh = &.{.{ .name = "cp", .value = 1 }},
        });
        try std.testing.expectEqual(@as(i64, 0), r.int);
    }
}

test "builtin: collective(name) returns bool" {
    const allocator = std.testing.allocator;
    var f = try parse(allocator, "collective(all_reduce)");
    defer f.deinit();
    try typeCheck(&f, .{});

    {
        const r = try eval(&f, .{
            .active_collectives = &.{ "all_reduce", "all_gather" },
        });
        try std.testing.expect(r.boolean);
    }
    {
        const r = try eval(&f, .{
            .active_collectives = &.{"reduce_scatter"},
        });
        try std.testing.expect(!r.boolean);
    }
}

test "builtin: if + collective — partition-law pattern" {
    const allocator = std.testing.allocator;
    // "If all_reduce is scheduled, cost is 2n(tp-1)/tp bytes; else 0."
    var f = try parse(allocator, "if(collective(all_reduce), 2*n*(tp-1)/tp, 0)");
    defer f.deinit();
    try typeCheck(&f, .{ .axes = &.{ "n", "tp" } });

    const r_active = try eval(&f, .{
        .axes = &.{ .{ .name = "n", .value = 1000 }, .{ .name = "tp", .value = 4 } },
        .active_collectives = &.{"all_reduce"},
    });
    try std.testing.expectEqual(@as(i64, 2 * 1000 * 3 / 4), r_active.int);

    const r_inactive = try eval(&f, .{
        .axes = &.{ .{ .name = "n", .value = 1000 }, .{ .name = "tp", .value = 4 } },
        .active_collectives = &.{},
    });
    try std.testing.expectEqual(@as(i64, 0), r_inactive.int);
}

test "ownership: name survives when source is freed" {
    const allocator = std.testing.allocator;
    // Allocate source on heap so we can free it before eval.
    const src_raw = "2 * m * n * dsize(f16)";
    const src = try allocator.alloc(u8, src_raw.len);
    @memcpy(src, src_raw);

    var f = try parse(allocator, src);
    defer f.deinit();

    // Free the source buffer NOW. Formula must remain usable.
    allocator.free(src);

    // Type-check and eval must still succeed — proving name is owned.
    try typeCheck(&f, .{
        .axes = &.{ "m", "n" },
        .dtypes = &.{"f16"},
    });
    const r = try eval(&f, .{
        .axes = &.{
            .{ .name = "m", .value = 10 },
            .{ .name = "n", .value = 20 },
        },
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
    });
    try std.testing.expectEqual(@as(i64, 2 * 10 * 20 * 2), r.int);
}

test "eval: comparison in arithmetic context rejected" {
    var f = try parse(std.testing.allocator, "(m == 0) * 3");
    defer f.deinit();
    try std.testing.expectError(error.ComparisonInArithContext, eval(&f, .{
        .axes = &.{.{ .name = "m", .value = 0 }},
    }));
}
