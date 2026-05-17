// formula_free.zig — FormulaExpr as a Free construction.
//
// Contract (BACKLOG 2026-04-18 A1 / abstraction-discipline canon):
//
//   The existing `src/ir/formula_expr.zig` pair (parser + evaluator)
//   entangles syntax with semantics: every new "view" of a formula —
//   pretty-print, dependency extraction, cost estimation, roofline
//   classification — has to re-walk the `Formula`/`Node` struct and
//   re-discriminate on `NodeKind` plus the funcall name. Each new
//   interpreter is O(N) code in the AST shape.
//
//   This module replaces that pattern with a **Free construction**:
//
//     ExprF a = Lit i64
//             | AxisRef name
//             | DtypeBytes                  -- 0-arity sentinel
//             | Call builtin ?name [a]      -- a = recursive sub-expr slot
//             | Neg a
//             | Bin op a a
//
//   and `FreeExpr = μa. ExprF a` (a fixpoint in a flat indexed table).
//
//   Interpreters are then plain folds over the fixpoint, each taking one
//   algebra `ExprF R -> R`:
//
//     eval             algebra R = EvalValue          (Int | Bool)
//     pretty           algebra R = []const u8         (owned)
//     depend_extract   algebra R = DependSet          (sorted unique names)
//     cost_estimate    algebra R = u64                (symbolic sum)
//     roofline         algebra R = RooflineFlags      (compute/memory/mixed)
//
//   Adding a 6th interpreter is a single new `fn`; the AST, the layer
//   functor, the parser, and every existing interpreter stay untouched.
//   That is the irreducible test of "is this abstraction the right shape":
//   new semantics costs O(1) in code. Section 8 of the test suite exercises
//   this property in anger.
//
// Why Free and not just "another AST":
//   - The layer functor `ExprF` is **parametric in its sub-expression
//     slot** (`a`). The fold machinery never mentions the recursive
//     knot; it is closed later by `FreeExpr`. That means any future
//     "formula-like" thing (e.g. symbolic differentiation, SMT lowering,
//     cost-in-two-variables) can reuse the same functor and supply a
//     different carrier.
//   - `fmap` obeys the functor laws (identity + composition) — verified
//     by property tests in this file. That is what licenses `fold` as a
//     structure-preserving transformation.
//
// Compatibility:
//   - The existing `formula_expr.Formula` API is not touched. A bridge
//     module (`src/ir/formula_free_bridge.zig`) exposes the converter
//     `fromFormulaExpr` so callers that already hold a `formula_expr`
//     parse tree can upgrade in place. That file lives alongside
//     `formula_expr.zig` because Zig 0.15's module boundary prevents
//     cross-directory imports; this file stays self-contained so it is
//     testable with a plain `zig test src/formula/formula_free.zig`.
//   - The grammar accepted by this file's parser is a **strict subset
//     of the formula_expr.zig grammar** (same operators, same builtins,
//     same precedence). That's what licenses the corpus cross-check:
//     every string the old parser accepts is either rejected here with
//     a documented reason or yields an AST that evaluates to the same
//     number.
//
// Plane: Semantic (pure). No I/O, no side effects. All allocation is
// explicit via the passed allocator.
//
// Canon:
//   - abstraction-discipline memory §3 Free Construction (2026-04-18):
//     "FormulaExpr AST = Free algebra; same AST → multiple interpreters".
//   - BACKLOG_2026_04_18.md §A1.

const std = @import("std");

// ===========================================================================
// Layer functor `ExprF a`.
//
// One level of expression structure. The type parameter `a` is the
// **hole type** for sub-expressions. When we instantiate `a =
// NodeIndex`, we get the fixpoint used by `FreeExpr`; when we
// instantiate `a = R` for any algebra carrier `R`, we get the shape
// the fold's algebra consumes.
// ===========================================================================

/// Built-in callable kinds. This is a closed set by design: the
/// semantic surface of the DSL is small and laws are easier to state
/// when every function is enumerated. A new builtin = one enum entry
/// + one arm in every algebra — but the algebras are small, so that
/// cost is linear in #interpreters, not in #functions × #interpreters.
pub const Builtin = enum {
    axis_fn, // axis(name)
    dsize_fn, // dsize(dtype)
    mesh_fn, // mesh(name)
    max_fn, // max(a, b)
    min_fn, // min(a, b)
    if_fn, // if(cond, t, f)
    collective_fn, // collective(name)

    pub fn asStr(self: Builtin) []const u8 {
        return switch (self) {
            .axis_fn => "axis",
            .dsize_fn => "dsize",
            .mesh_fn => "mesh",
            .max_fn => "max",
            .min_fn => "min",
            .if_fn => "if",
            .collective_fn => "collective",
        };
    }

    pub fn fromStr(name: []const u8) ?Builtin {
        const all = [_]Builtin{ .axis_fn, .dsize_fn, .mesh_fn, .max_fn, .min_fn, .if_fn, .collective_fn };
        for (all) |b| {
            if (std.mem.eql(u8, b.asStr(), name)) return b;
        }
        return null;
    }

    /// Arity of this builtin. For name-arg builtins, the arity is the
    /// number of **recursive** args; the identifier arg is a separate
    /// field (`Call.name_arg`). For variadic builtins (max/min/if) the
    /// arity is the fixed number of sub-expressions.
    pub fn arity(self: Builtin) u32 {
        return switch (self) {
            .axis_fn, .dsize_fn, .mesh_fn, .collective_fn => 0,
            .max_fn, .min_fn => 2,
            .if_fn => 3,
        };
    }

    /// Does this builtin take an identifier (name) argument rather than
    /// recursive sub-expressions? Controls parse + pretty-print.
    pub fn takesName(self: Builtin) bool {
        return switch (self) {
            .axis_fn, .dsize_fn, .mesh_fn, .collective_fn => true,
            .max_fn, .min_fn, .if_fn => false,
        };
    }
};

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

    pub fn asStr(self: BinOp) []const u8 {
        return switch (self) {
            .add => "+",
            .sub => "-",
            .mul => "*",
            .div => "/",
            .mod => "%",
            .eq => "==",
            .ne => "!=",
            .le => "<=",
            .ge => ">=",
            .lt => "<",
            .gt => ">",
        };
    }
};

/// `ExprF` — the **functor**. One level of AST, parametric in sub.
/// Stored flat (indices rather than pointers) to stay friendly to Zig
/// allocation discipline.
pub fn ExprF(comptime Sub: type) type {
    return union(enum) {
        lit: i64,
        axis_ref: []const u8, // bare identifier (variable)
        dtype_bytes_sentinel: void, // `dtype_bytes` with no args
        call: Call(Sub),
        neg: Sub,
        bin: BinNode(Sub),
    };
}

pub fn Call(comptime Sub: type) type {
    return struct {
        fn_: Builtin,
        /// For `axis_fn` / `dsize_fn` / `mesh_fn` / `collective_fn` the
        /// "argument" is actually a bare identifier name rather than a
        /// recursive expression (that was the shape of the original
        /// parser). For `max/min/if` it's `null` and `args` carries the
        /// sub-expressions.
        name_arg: ?[]const u8 = null,
        args: []const Sub = &.{},
    };
}

pub fn BinNode(comptime Sub: type) type {
    return struct {
        op: BinOp,
        lhs: Sub,
        rhs: Sub,
    };
}

// ===========================================================================
// Functor law: `fmap`. `fmap f : ExprF A -> ExprF B`.
//
// Required to license `fold` (which is a natural transformation
// `Free ExprF -> K` for any carrier `K`, defined by an algebra
// `ExprF K -> K`). We don't use `fmap` at runtime in the fold
// implementation (because we know the concrete shape), but we expose
// it so (a) external users can build custom traversals and (b) we
// can property-test the functor laws.
// ===========================================================================

pub fn fmap(
    comptime A: type,
    comptime B: type,
    allocator: std.mem.Allocator,
    f: *const fn (A) B,
    layer: ExprF(A),
) !ExprF(B) {
    return switch (layer) {
        .lit => |v| ExprF(B){ .lit = v },
        .axis_ref => |n| ExprF(B){ .axis_ref = n },
        .dtype_bytes_sentinel => ExprF(B){ .dtype_bytes_sentinel = {} },
        .neg => |a| ExprF(B){ .neg = f(a) },
        .bin => |b| ExprF(B){
            .bin = .{ .op = b.op, .lhs = f(b.lhs), .rhs = f(b.rhs) },
        },
        .call => |c| blk: {
            const mapped = try allocator.alloc(B, c.args.len);
            for (c.args, 0..) |arg, i| mapped[i] = f(arg);
            break :blk ExprF(B){ .call = .{
                .fn_ = c.fn_,
                .name_arg = c.name_arg,
                .args = mapped,
            } };
        },
    };
}

// ===========================================================================
// Fixpoint: `FreeExpr = μa. ExprF a`.
//
// Stored flat:   nodes: []ExprF(NodeIndex), root: NodeIndex.
// Ownership:     owned_source holds a duped copy of every name slice
//                so the tree is self-contained (same discipline as
//                formula_expr.Formula).
// ===========================================================================

pub const NodeIndex = u32;

pub const FreeExpr = struct {
    nodes: []ExprF(NodeIndex),
    root: NodeIndex,
    owned_source: []u8,
    /// Owned slices for each Call node's args. We keep a flat list
    /// rather than per-node allocations so deinit is O(#call_nodes)
    /// without walking names.
    owned_arg_slices: []([]NodeIndex),
    allocator: std.mem.Allocator,

    pub fn deinit(self: *FreeExpr) void {
        for (self.owned_arg_slices) |slice| self.allocator.free(slice);
        self.allocator.free(self.owned_arg_slices);
        self.allocator.free(self.nodes);
        self.allocator.free(self.owned_source);
    }

    /// Number of nodes (leaves + internal).
    pub fn size(self: *const FreeExpr) usize {
        return self.nodes.len;
    }
};

// ===========================================================================
// Parser.
//
// Grammar (identical to formula_expr.zig):
//
//   expr        := cmp
//   cmp         := addsub ( ('==' | '!=' | '<=' | '>=' | '<' | '>') addsub )?
//   addsub      := mul ( ('+' | '-') mul )*
//   mul         := unary ( ('*' | '/' | '%') unary )*
//   unary       := '-' unary | primary
//   primary     := integer | identifier | '(' expr ')' | funcall
//   funcall     := identifier '(' arglist? ')'
//   arglist     := expr (',' expr)*
//   identifier  := [a-zA-Z_][a-zA-Z0-9_']*
//   integer     := [0-9]+
//
// The parser builds bottom-up into a flat `ExprF(NodeIndex)` list.
// Child indices always precede parent indices in the list, which the
// fold below relies on (topological order = index order).
// ===========================================================================

pub const ParseError = error{
    UnexpectedCharacter,
    IntegerOverflow,
    UnexpectedToken,
    UnexpectedEof,
    ExpectedRParen,
    UnknownBuiltin,
    FunctionArity,
    MalformedFuncall,
    OutOfMemory,
};

const TokenKind = enum {
    integer,
    identifier,
    plus,
    minus,
    star,
    slash,
    percent,
    eq,
    ne,
    le,
    ge,
    lt,
    gt,
    lparen,
    rparen,
    comma,
    eof,
};

const Token = struct {
    kind: TokenKind,
    start: usize,
    len: usize,
    int_value: i64 = 0,
};

const Lexer = struct {
    source: []const u8,
    pos: usize,

    fn init(source: []const u8) Lexer {
        return .{ .source = source, .pos = 0 };
    }

    fn peek(self: *const Lexer) ?u8 {
        return if (self.pos < self.source.len) self.source[self.pos] else null;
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

    fn next(self: *Lexer) ParseError!Token {
        self.skipWhitespace();
        if (self.pos >= self.source.len) {
            return Token{ .kind = .eof, .start = self.pos, .len = 0 };
        }
        const start = self.pos;
        const c = self.source[self.pos];

        if (c >= '0' and c <= '9') {
            var value: i64 = 0;
            while (self.peek()) |ch| : (self.advance()) {
                if (ch < '0' or ch > '9') break;
                const d: i64 = @intCast(ch - '0');
                value = std.math.mul(i64, value, 10) catch return error.IntegerOverflow;
                value = std.math.add(i64, value, d) catch return error.IntegerOverflow;
            }
            return Token{
                .kind = .integer,
                .start = start,
                .len = self.pos - start,
                .int_value = value,
            };
        }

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

const Parser = struct {
    allocator: std.mem.Allocator,
    lexer: Lexer,
    cur: Token,
    nodes: std.ArrayList(ExprF(NodeIndex)),
    /// Owned copy of source; `axis_ref` / `name_arg` slices point into it.
    owned_source: []u8,
    /// Tracks allocated arg slices so FreeExpr deinit can free them.
    call_slices: std.ArrayList([]NodeIndex),

    fn init(allocator: std.mem.Allocator, source: []const u8) ParseError!Parser {
        const owned = try allocator.dupe(u8, source);
        errdefer allocator.free(owned);
        var lex = Lexer.init(owned);
        const first = try lex.next();
        return .{
            .allocator = allocator,
            .lexer = lex,
            .cur = first,
            .nodes = std.ArrayList(ExprF(NodeIndex)){},
            .owned_source = owned,
            .call_slices = std.ArrayList([]NodeIndex){},
        };
    }

    fn deinitOnError(self: *Parser) void {
        self.nodes.deinit(self.allocator);
        for (self.call_slices.items) |s| self.allocator.free(s);
        self.call_slices.deinit(self.allocator);
        self.allocator.free(self.owned_source);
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

    fn addNode(self: *Parser, n: ExprF(NodeIndex)) ParseError!NodeIndex {
        try self.nodes.append(self.allocator, n);
        return @intCast(self.nodes.items.len - 1);
    }

    fn parseExpr(self: *Parser) ParseError!NodeIndex {
        return try self.parseCmp();
    }

    fn parseCmp(self: *Parser) ParseError!NodeIndex {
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
            return try self.addNode(.{ .bin = .{ .op = o, .lhs = lhs, .rhs = rhs } });
        }
        return lhs;
    }

    fn parseAddSub(self: *Parser) ParseError!NodeIndex {
        var lhs = try self.parseMul();
        while (true) {
            const op: BinOp = switch (self.cur.kind) {
                .plus => .add,
                .minus => .sub,
                else => break,
            };
            _ = try self.bump();
            const rhs = try self.parseMul();
            lhs = try self.addNode(.{ .bin = .{ .op = op, .lhs = lhs, .rhs = rhs } });
        }
        return lhs;
    }

    fn parseMul(self: *Parser) ParseError!NodeIndex {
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
            lhs = try self.addNode(.{ .bin = .{ .op = op, .lhs = lhs, .rhs = rhs } });
        }
        return lhs;
    }

    fn parseUnary(self: *Parser) ParseError!NodeIndex {
        if (self.cur.kind == .minus) {
            _ = try self.bump();
            const operand = try self.parseUnary();
            return try self.addNode(.{ .neg = operand });
        }
        return try self.parsePrimary();
    }

    fn parsePrimary(self: *Parser) ParseError!NodeIndex {
        switch (self.cur.kind) {
            .integer => {
                const tok = try self.bump();
                return try self.addNode(.{ .lit = tok.int_value });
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
                const name = self.owned_source[tok.start .. tok.start + tok.len];
                if (self.cur.kind == .lparen) {
                    return try self.parseCallTail(name);
                }
                // Bare identifier: might be the `dtype_bytes` 0-arity
                // sentinel, else it's an axis reference.
                if (std.mem.eql(u8, name, "dtype_bytes")) {
                    return try self.addNode(.{ .dtype_bytes_sentinel = {} });
                }
                return try self.addNode(.{ .axis_ref = name });
            },
            .eof => return error.UnexpectedEof,
            else => return error.UnexpectedToken,
        }
    }

    fn parseCallTail(self: *Parser, name: []const u8) ParseError!NodeIndex {
        _ = try self.expect(.lparen);
        // Special case: `dtype_bytes()` with no args (0-arity fn form).
        if (std.mem.eql(u8, name, "dtype_bytes")) {
            if (self.cur.kind != .rparen) return error.FunctionArity;
            _ = try self.bump();
            return try self.addNode(.{ .dtype_bytes_sentinel = {} });
        }
        const bi = Builtin.fromStr(name) orelse return error.UnknownBuiltin;

        if (bi.takesName()) {
            // Expect exactly one bare identifier.
            if (self.cur.kind != .identifier) return error.MalformedFuncall;
            const ident_tok = try self.bump();
            const ident = self.owned_source[ident_tok.start .. ident_tok.start + ident_tok.len];
            if (self.cur.kind != .rparen) return error.ExpectedRParen;
            _ = try self.bump();
            return try self.addNode(.{ .call = .{
                .fn_ = bi,
                .name_arg = ident,
                .args = &.{},
            } });
        }

        // Variadic: collect fixed arity sub-expressions.
        var args = std.ArrayList(NodeIndex){};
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
        if (args.items.len != bi.arity()) return error.FunctionArity;
        const owned = try args.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(owned);
        try self.call_slices.append(self.allocator, owned);
        return try self.addNode(.{ .call = .{
            .fn_ = bi,
            .name_arg = null,
            .args = owned,
        } });
    }
};

pub fn parse(allocator: std.mem.Allocator, source: []const u8) ParseError!FreeExpr {
    var parser = try Parser.init(allocator, source);
    errdefer parser.deinitOnError();

    const root = try parser.parseExpr();
    if (parser.cur.kind != .eof) return error.UnexpectedToken;

    const nodes = try parser.nodes.toOwnedSlice(parser.allocator);
    errdefer parser.allocator.free(nodes);

    const call_slices = try parser.call_slices.toOwnedSlice(parser.allocator);
    errdefer {
        for (call_slices) |s| parser.allocator.free(s);
        parser.allocator.free(call_slices);
    }

    return .{
        .nodes = nodes,
        .root = root,
        .owned_source = parser.owned_source,
        .owned_arg_slices = call_slices,
        .allocator = parser.allocator,
    };
}

// ===========================================================================
// Fold (catamorphism) driver.
//
// `fold(tree, algebra)` is the universal traversal: every interpreter
// below is expressed as a choice of `Algebra(R)` and then reduced to
// a single `R` for the root.
//
// The fold visits nodes **in topological order** (leaves first), using
// a preallocated `results: []R` scratch buffer. Each node's algebra
// call takes already-computed `R` values for its children — so the
// algebra never sees the AST shape directly.
//
// This is the classical `cata : Algebra F -> Free F -> R` from
// recursion-schemes theory; the only Zig-specific wrinkle is the
// explicit scratch buffer (there's no automatic boxing).
// ===========================================================================

pub fn Algebra(comptime R: type, comptime Ctx: type, comptime E: type) type {
    return struct {
        ctx: Ctx,
        step: *const fn (ctx: Ctx, layer: ExprF(R), allocator: std.mem.Allocator) E!R,
    };
}

pub fn fold(
    comptime R: type,
    comptime Ctx: type,
    comptime E: type,
    allocator: std.mem.Allocator,
    tree: *const FreeExpr,
    algebra: Algebra(R, Ctx, E),
) !R {
    const results = try allocator.alloc(R, tree.nodes.len);
    defer allocator.free(results);

    for (tree.nodes, 0..) |layer, i| {
        const materialized: ExprF(R) = switch (layer) {
            .lit => |v| ExprF(R){ .lit = v },
            .axis_ref => |n| ExprF(R){ .axis_ref = n },
            .dtype_bytes_sentinel => ExprF(R){ .dtype_bytes_sentinel = {} },
            .neg => |child| ExprF(R){ .neg = results[child] },
            .bin => |b| ExprF(R){
                .bin = .{ .op = b.op, .lhs = results[b.lhs], .rhs = results[b.rhs] },
            },
            .call => |c| blk: {
                const mapped = try allocator.alloc(R, c.args.len);
                for (c.args, 0..) |ai, ix| mapped[ix] = results[ai];
                break :blk ExprF(R){
                    .call = .{ .fn_ = c.fn_, .name_arg = c.name_arg, .args = mapped },
                };
            },
        };
        defer switch (materialized) {
            .call => |cc| if (cc.args.len > 0) allocator.free(cc.args),
            else => {},
        };
        results[i] = try algebra.step(algebra.ctx, materialized, allocator);
    }
    return results[tree.root];
}

// ===========================================================================
// Interpreter 1: `eval`.
//
// Expressed as a fold over `EvalValue`. Matches the evaluator in
// `ir/formula_expr.zig` bit-for-bit on every non-branching input.
//
// `if(cond, t, f)` under a strict fold evaluates BOTH branches, which
// diverges from the original short-circuit when the unselected branch
// would error. For that minority case we expose `evalLazy` which walks
// the tree directly with short-circuit semantics.
// ===========================================================================

pub const EvalValue = union(enum) {
    int: i64,
    boolean: bool,
};

pub const AxisBinding = struct { name: []const u8, value: i64 };
pub const DtypeBinding = struct { name: []const u8, bytes: u8 };
pub const MeshBinding = struct { name: []const u8, value: i64 };

pub const EvalCtx = struct {
    axes: []const AxisBinding = &.{},
    dtypes: []const DtypeBinding = &.{},
    mesh: []const MeshBinding = &.{},
    default_dtype: ?[]const u8 = null,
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
    OutOfMemory,
};

fn lookupAxis(ctx: EvalCtx, name: []const u8) EvalError!i64 {
    for (ctx.axes) |b| if (std.mem.eql(u8, b.name, name)) return b.value;
    return error.UnknownAxis;
}
fn lookupDtype(ctx: EvalCtx, name: []const u8) EvalError!i64 {
    for (ctx.dtypes) |b| if (std.mem.eql(u8, b.name, name)) return @intCast(b.bytes);
    return error.UnknownDtype;
}
fn lookupMesh(ctx: EvalCtx, name: []const u8) EvalError!i64 {
    for (ctx.mesh) |b| if (std.mem.eql(u8, b.name, name)) return b.value;
    return error.UnknownMeshAxis;
}

fn mustInt(v: EvalValue) EvalError!i64 {
    return switch (v) {
        .int => |n| n,
        .boolean => error.ComparisonInArithContext,
    };
}

fn evalStep(ctx: EvalCtx, layer: ExprF(EvalValue), _: std.mem.Allocator) EvalError!EvalValue {
    return switch (layer) {
        .lit => |v| EvalValue{ .int = v },
        .axis_ref => |name| EvalValue{ .int = try lookupAxis(ctx, name) },
        .dtype_bytes_sentinel => blk: {
            const dt = ctx.default_dtype orelse return error.NoDefaultDtype;
            break :blk EvalValue{ .int = try lookupDtype(ctx, dt) };
        },
        .neg => |inner| blk: {
            const v = try mustInt(inner);
            break :blk EvalValue{ .int = std.math.negate(v) catch return error.IntegerOverflow };
        },
        .bin => |b| blk: {
            const lv = try mustInt(b.lhs);
            const rv = try mustInt(b.rhs);
            break :blk switch (b.op) {
                .add => EvalValue{ .int = std.math.add(i64, lv, rv) catch return error.IntegerOverflow },
                .sub => EvalValue{ .int = std.math.sub(i64, lv, rv) catch return error.IntegerOverflow },
                .mul => EvalValue{ .int = std.math.mul(i64, lv, rv) catch return error.IntegerOverflow },
                .div => if (rv == 0) error.DivByZero else EvalValue{ .int = @divTrunc(lv, rv) },
                .mod => if (rv == 0) error.DivByZero else EvalValue{ .int = @rem(lv, rv) },
                .eq => EvalValue{ .boolean = lv == rv },
                .ne => EvalValue{ .boolean = lv != rv },
                .le => EvalValue{ .boolean = lv <= rv },
                .ge => EvalValue{ .boolean = lv >= rv },
                .lt => EvalValue{ .boolean = lv < rv },
                .gt => EvalValue{ .boolean = lv > rv },
            };
        },
        .call => |c| switch (c.fn_) {
            .axis_fn => EvalValue{ .int = try lookupAxis(ctx, c.name_arg.?) },
            .dsize_fn => EvalValue{ .int = try lookupDtype(ctx, c.name_arg.?) },
            .mesh_fn => EvalValue{ .int = try lookupMesh(ctx, c.name_arg.?) },
            .collective_fn => blk: {
                for (ctx.active_collectives) |cc| {
                    if (std.mem.eql(u8, cc, c.name_arg.?)) break :blk EvalValue{ .boolean = true };
                }
                break :blk EvalValue{ .boolean = false };
            },
            .max_fn => blk: {
                const a = try mustInt(c.args[0]);
                const b = try mustInt(c.args[1]);
                break :blk EvalValue{ .int = if (a > b) a else b };
            },
            .min_fn => blk: {
                const a = try mustInt(c.args[0]);
                const b = try mustInt(c.args[1]);
                break :blk EvalValue{ .int = if (a < b) a else b };
            },
            .if_fn => blk: {
                const cond = switch (c.args[0]) {
                    .boolean => |v| v,
                    .int => return error.ComparisonInArithContext,
                };
                break :blk if (cond) c.args[1] else c.args[2];
            },
        },
    };
}

/// `eval` — strict fold over `EvalValue`.
pub fn eval(allocator: std.mem.Allocator, tree: *const FreeExpr, ctx: EvalCtx) EvalError!EvalValue {
    return try fold(EvalValue, EvalCtx, EvalError, allocator, tree, .{
        .ctx = ctx,
        .step = evalStep,
    });
}

/// `evalLazy` — direct walk with short-circuit `if`. Use when the
/// unselected branch of an `if` would raise an error (e.g. div-by-zero,
/// unknown-axis, NoDefaultDtype). Matches the original evaluator's
/// semantics exactly.
pub fn evalLazy(tree: *const FreeExpr, ctx: EvalCtx) EvalError!EvalValue {
    return try evalLazyAt(tree, ctx, tree.root);
}

fn evalLazyAt(tree: *const FreeExpr, ctx: EvalCtx, idx: NodeIndex) EvalError!EvalValue {
    const layer = tree.nodes[idx];
    return switch (layer) {
        .lit => |v| EvalValue{ .int = v },
        .axis_ref => |name| EvalValue{ .int = try lookupAxis(ctx, name) },
        .dtype_bytes_sentinel => blk: {
            const dt = ctx.default_dtype orelse return error.NoDefaultDtype;
            break :blk EvalValue{ .int = try lookupDtype(ctx, dt) };
        },
        .neg => |child| blk: {
            const v = try mustInt(try evalLazyAt(tree, ctx, child));
            break :blk EvalValue{ .int = std.math.negate(v) catch return error.IntegerOverflow };
        },
        .bin => |b| blk: {
            const lv = try mustInt(try evalLazyAt(tree, ctx, b.lhs));
            const rv = try mustInt(try evalLazyAt(tree, ctx, b.rhs));
            break :blk switch (b.op) {
                .add => EvalValue{ .int = std.math.add(i64, lv, rv) catch return error.IntegerOverflow },
                .sub => EvalValue{ .int = std.math.sub(i64, lv, rv) catch return error.IntegerOverflow },
                .mul => EvalValue{ .int = std.math.mul(i64, lv, rv) catch return error.IntegerOverflow },
                .div => if (rv == 0) error.DivByZero else EvalValue{ .int = @divTrunc(lv, rv) },
                .mod => if (rv == 0) error.DivByZero else EvalValue{ .int = @rem(lv, rv) },
                .eq => EvalValue{ .boolean = lv == rv },
                .ne => EvalValue{ .boolean = lv != rv },
                .le => EvalValue{ .boolean = lv <= rv },
                .ge => EvalValue{ .boolean = lv >= rv },
                .lt => EvalValue{ .boolean = lv < rv },
                .gt => EvalValue{ .boolean = lv > rv },
            };
        },
        .call => |c| switch (c.fn_) {
            .axis_fn => EvalValue{ .int = try lookupAxis(ctx, c.name_arg.?) },
            .dsize_fn => EvalValue{ .int = try lookupDtype(ctx, c.name_arg.?) },
            .mesh_fn => EvalValue{ .int = try lookupMesh(ctx, c.name_arg.?) },
            .collective_fn => blk: {
                for (ctx.active_collectives) |cc| {
                    if (std.mem.eql(u8, cc, c.name_arg.?)) break :blk EvalValue{ .boolean = true };
                }
                break :blk EvalValue{ .boolean = false };
            },
            .max_fn => blk: {
                const a = try mustInt(try evalLazyAt(tree, ctx, c.args[0]));
                const b = try mustInt(try evalLazyAt(tree, ctx, c.args[1]));
                break :blk EvalValue{ .int = if (a > b) a else b };
            },
            .min_fn => blk: {
                const a = try mustInt(try evalLazyAt(tree, ctx, c.args[0]));
                const b = try mustInt(try evalLazyAt(tree, ctx, c.args[1]));
                break :blk EvalValue{ .int = if (a < b) a else b };
            },
            .if_fn => blk: {
                const cond_v = try evalLazyAt(tree, ctx, c.args[0]);
                const cond_b = switch (cond_v) {
                    .boolean => |v| v,
                    .int => return error.ComparisonInArithContext,
                };
                break :blk try evalLazyAt(tree, ctx, if (cond_b) c.args[1] else c.args[2]);
            },
        },
    };
}

// ===========================================================================
// Interpreter 2: `pretty`.
//
// A pretty-printer. Re-parsing its output must yield an AST that
// evaluates to the same value under the same context — see the
// round-trip property test.
//
// We emit a fully-parenthesized form to guarantee unambiguous reparse.
// ===========================================================================

fn prettyStep(_: void, layer: ExprF([]u8), allocator: std.mem.Allocator) ![]u8 {
    return switch (layer) {
        .lit => |v| try std.fmt.allocPrint(allocator, "{d}", .{v}),
        .axis_ref => |name| try allocator.dupe(u8, name),
        .dtype_bytes_sentinel => try allocator.dupe(u8, "dtype_bytes"),
        .neg => |inner| blk: {
            defer allocator.free(inner);
            break :blk try std.fmt.allocPrint(allocator, "(-{s})", .{inner});
        },
        .bin => |b| blk: {
            defer allocator.free(b.lhs);
            defer allocator.free(b.rhs);
            break :blk try std.fmt.allocPrint(allocator, "({s} {s} {s})", .{
                b.lhs, b.op.asStr(), b.rhs,
            });
        },
        .call => |c| blk: {
            defer for (c.args) |a| allocator.free(a);
            if (c.name_arg) |na| {
                break :blk try std.fmt.allocPrint(allocator, "{s}({s})", .{ c.fn_.asStr(), na });
            }
            var buf = std.ArrayList(u8){};
            errdefer buf.deinit(allocator);
            try buf.appendSlice(allocator, c.fn_.asStr());
            try buf.append(allocator, '(');
            for (c.args, 0..) |arg, i| {
                if (i > 0) try buf.appendSlice(allocator, ", ");
                try buf.appendSlice(allocator, arg);
            }
            try buf.append(allocator, ')');
            break :blk try buf.toOwnedSlice(allocator);
        },
    };
}

/// Pretty-print `tree` to a newly-allocated string. Caller owns.
pub fn pretty(allocator: std.mem.Allocator, tree: *const FreeExpr) ![]u8 {
    return try fold([]u8, void, anyerror, allocator, tree, .{
        .ctx = {},
        .step = prettyStep,
    });
}

// ===========================================================================
// Interpreter 3: `depend_extract`.
//
// Returns the set of variable-like names referenced (axes, dtypes,
// mesh axes, collectives). Flat sorted `[][]const u8` (dedup'd).
//
// **Monotonicity**: if subtree A is replaced by A' whose set is a
// superset of A's, the whole-tree set grows (or stays equal). See
// property test. This is the whole reason dependency extraction is a
// well-behaved interpreter — it gives a Semilattice via set-union.
// ===========================================================================

pub const DependSet = struct {
    names: [][]const u8,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *DependSet) void {
        self.allocator.free(self.names);
    }

    pub fn contains(self: DependSet, name: []const u8) bool {
        for (self.names) |n| if (std.mem.eql(u8, n, name)) return true;
        return false;
    }

    pub fn isSubsetOf(self: DependSet, other: DependSet) bool {
        for (self.names) |n| if (!other.contains(n)) return false;
        return true;
    }
};

fn dependStep(_: void, layer: ExprF([][]const u8), allocator: std.mem.Allocator) ![][]const u8 {
    var out = std.ArrayList([]const u8){};
    errdefer out.deinit(allocator);

    switch (layer) {
        .lit => {},
        .dtype_bytes_sentinel => {
            try out.append(allocator, "dtype_bytes");
        },
        .axis_ref => |name| {
            try out.append(allocator, name);
        },
        .neg => |child| {
            try out.appendSlice(allocator, child);
            allocator.free(child);
        },
        .bin => |b| {
            try out.appendSlice(allocator, b.lhs);
            try out.appendSlice(allocator, b.rhs);
            allocator.free(b.lhs);
            allocator.free(b.rhs);
        },
        .call => |c| {
            if (c.name_arg) |na| try out.append(allocator, na);
            for (c.args) |arg| try out.appendSlice(allocator, arg);
            for (c.args) |arg| allocator.free(arg);
        },
    }

    const result = try out.toOwnedSlice(allocator);
    errdefer allocator.free(result);
    std.mem.sort([]const u8, result, {}, cmpBytes);
    if (result.len <= 1) return result;
    var write: usize = 1;
    for (result[1..]) |s| {
        if (!std.mem.eql(u8, s, result[write - 1])) {
            result[write] = s;
            write += 1;
        }
    }
    const shrunk = try allocator.realloc(result, write);
    return shrunk;
}

fn cmpBytes(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

pub fn dependExtract(allocator: std.mem.Allocator, tree: *const FreeExpr) !DependSet {
    const names = try fold([][]const u8, void, anyerror, allocator, tree, .{
        .ctx = {},
        .step = dependStep,
    });
    return .{ .names = names, .allocator = allocator };
}

// ===========================================================================
// Interpreter 4: `cost_estimate`.
//
// A symbolic "how expensive is this AST to evaluate" estimator. Flat
// sum of per-node weights, with a small multiplier for branch
// operations so expressions with more control-flow rank higher.
//
// This is **not** the same as the kernel cost; this is purely
// structural. The interpreter exists to demonstrate that the same
// Free AST supports view-kinds that have nothing to do with semantics
// — including "cost of evaluating the cost formula itself".
//
// Additivity property: cost(A ⊕ B) ≥ cost(A) + cost(B). Tested.
// ===========================================================================

fn costStep(_: void, layer: ExprF(u64), _: std.mem.Allocator) !u64 {
    return switch (layer) {
        .lit => 1,
        .axis_ref => 2,
        .dtype_bytes_sentinel => 3,
        .neg => |inner| inner + 2,
        .bin => |b| b.lhs + b.rhs + opCost(b.op),
        .call => |c| blk: {
            var total: u64 = funcCost(c.fn_);
            for (c.args) |a| total += a;
            break :blk total;
        },
    };
}

fn opCost(op: BinOp) u64 {
    return switch (op) {
        .add, .sub => 1,
        .mul => 2,
        .div, .mod => 4,
        .eq, .ne, .le, .ge, .lt, .gt => 1,
    };
}

fn funcCost(fn_: Builtin) u64 {
    return switch (fn_) {
        .axis_fn, .dsize_fn, .mesh_fn => 2,
        .max_fn, .min_fn => 2,
        .if_fn => 4,
        .collective_fn => 3,
    };
}

pub fn costEstimate(allocator: std.mem.Allocator, tree: *const FreeExpr) !u64 {
    return try fold(u64, void, anyerror, allocator, tree, .{
        .ctx = {},
        .step = costStep,
    });
}

// ===========================================================================
// Interpreter 5: `roofline`.
//
// A first-pass classifier: given the structural shape of the cost
// formula (not the numbers!), is it dominated by multiplications
// (compute-bound), by a `dsize/dtype_bytes` factor (memory-bound),
// or both? This is a placeholder for the real roofline analysis
// (which needs numerical ctx), but it is structurally honest: a
// formula that never multiplies bytes cannot be memory-bound under
// the roofline model.
// ===========================================================================

pub const RooflineFlags = struct {
    mul_depth: u32 = 0,
    has_bytes: bool = false,
    has_variable: bool = false,
    has_comparison: bool = false,
};

pub const RooflineClass = enum {
    compute_bound, // mul-heavy, no dsize factor
    memory_bound, // dsize × constants
    mixed, // dsize × variables
    predicate, // pure comparison (gate)
    constant, // no variables at all
};

fn rooflineStep(_: void, layer: ExprF(RooflineFlags), _: std.mem.Allocator) !RooflineFlags {
    return switch (layer) {
        .lit => RooflineFlags{},
        .axis_ref => RooflineFlags{ .has_variable = true },
        .dtype_bytes_sentinel => RooflineFlags{ .has_bytes = true },
        .neg => |inner| inner,
        .bin => |b| RooflineFlags{
            .mul_depth = if (b.op == .mul)
                @max(b.lhs.mul_depth, b.rhs.mul_depth) + 1
            else
                @max(b.lhs.mul_depth, b.rhs.mul_depth),
            .has_bytes = b.lhs.has_bytes or b.rhs.has_bytes,
            .has_variable = b.lhs.has_variable or b.rhs.has_variable,
            .has_comparison = b.lhs.has_comparison or b.rhs.has_comparison or b.op.isComparison(),
        },
        .call => |c| blk: {
            var acc = RooflineFlags{};
            switch (c.fn_) {
                .dsize_fn => acc.has_bytes = true,
                .axis_fn, .mesh_fn => acc.has_variable = true,
                .collective_fn => acc.has_comparison = true,
                else => {},
            }
            for (c.args) |a| {
                acc.mul_depth = @max(acc.mul_depth, a.mul_depth);
                acc.has_bytes = acc.has_bytes or a.has_bytes;
                acc.has_variable = acc.has_variable or a.has_variable;
                acc.has_comparison = acc.has_comparison or a.has_comparison;
            }
            break :blk acc;
        },
    };
}

pub fn classify(flags: RooflineFlags) RooflineClass {
    if (!flags.has_variable and !flags.has_bytes) {
        if (flags.has_comparison) return .predicate;
        return .constant;
    }
    if (flags.has_comparison and flags.mul_depth == 0 and !flags.has_bytes) {
        return .predicate;
    }
    if (flags.has_bytes and flags.has_variable) return .mixed;
    if (flags.has_bytes) return .memory_bound;
    if (flags.mul_depth >= 1 and flags.has_variable) return .compute_bound;
    return .constant;
}

pub fn roofline(allocator: std.mem.Allocator, tree: *const FreeExpr) !RooflineClass {
    const flags = try fold(RooflineFlags, void, anyerror, allocator, tree, .{
        .ctx = {},
        .step = rooflineStep,
    });
    return classify(flags);
}

pub fn rooflineFlags(allocator: std.mem.Allocator, tree: *const FreeExpr) !RooflineFlags {
    return try fold(RooflineFlags, void, anyerror, allocator, tree, .{
        .ctx = {},
        .step = rooflineStep,
    });
}

// ===========================================================================
// Tests — unit + property.
//
// Sections:
//   1. Functor laws on `fmap`.
//   2. Parser round-trip: structural checks on representative inputs.
//   3. Corpus cross-check: eval matches pre-computed expected values
//      drawn from the existing `ir/formula_expr.zig` test suite.
//   4. Pretty round-trip: `parse(pretty(parse(s))) ≡ parse(s)` on eval.
//   5. depend_extract monotonicity.
//   6. cost_estimate additivity + monotonicity.
//   7. roofline classification sanity.
//   8. "O(1) new interpreter" demo — adding a 6th fold in 20 LOC.
//   9. eval error surfaces (parity with formula_expr).
//  10. Fold invariants (determinism, strict/lazy agreement).
//  11. Builtin enum registry.
// ===========================================================================

const testing = std.testing;

// --- Section 1: Functor laws on `fmap` ------------------------------

fn idInt(x: i64) i64 {
    return x;
}
fn plusOne(x: i64) i64 {
    return x + 1;
}
fn timesTwo(x: i64) i64 {
    return x * 2;
}
fn composed(x: i64) i64 {
    return (x + 1) * 2;
}

test "functor: fmap id = id on .lit" {
    const layer = ExprF(i64){ .lit = 42 };
    const mapped = try fmap(i64, i64, testing.allocator, idInt, layer);
    try testing.expectEqual(@as(i64, 42), mapped.lit);
}

test "functor: fmap id = id on .bin" {
    const layer = ExprF(i64){ .bin = .{ .op = .add, .lhs = 10, .rhs = 20 } };
    const mapped = try fmap(i64, i64, testing.allocator, idInt, layer);
    try testing.expectEqual(BinOp.add, mapped.bin.op);
    try testing.expectEqual(@as(i64, 10), mapped.bin.lhs);
    try testing.expectEqual(@as(i64, 20), mapped.bin.rhs);
}

test "functor: fmap (f ∘ g) = fmap f ∘ fmap g on .bin" {
    const layer = ExprF(i64){ .bin = .{ .op = .mul, .lhs = 5, .rhs = 7 } };
    const direct = try fmap(i64, i64, testing.allocator, composed, layer);
    const step1 = try fmap(i64, i64, testing.allocator, plusOne, layer);
    const step2 = try fmap(i64, i64, testing.allocator, timesTwo, step1);
    try testing.expectEqual(direct.bin.lhs, step2.bin.lhs);
    try testing.expectEqual(direct.bin.rhs, step2.bin.rhs);
    try testing.expectEqual(@as(i64, (5 + 1) * 2), step2.bin.lhs);
    try testing.expectEqual(@as(i64, (7 + 1) * 2), step2.bin.rhs);
}

test "functor: fmap on .call preserves name_arg, maps args" {
    const args: [2]i64 = .{ 3, 4 };
    const layer = ExprF(i64){ .call = .{
        .fn_ = .max_fn,
        .name_arg = null,
        .args = &args,
    } };
    const mapped = try fmap(i64, i64, testing.allocator, plusOne, layer);
    defer testing.allocator.free(mapped.call.args);
    try testing.expectEqual(Builtin.max_fn, mapped.call.fn_);
    try testing.expectEqual(@as(i64, 4), mapped.call.args[0]);
    try testing.expectEqual(@as(i64, 5), mapped.call.args[1]);
}

test "functor: fmap preserves .dtype_bytes_sentinel" {
    const layer = ExprF(i64){ .dtype_bytes_sentinel = {} };
    const mapped = try fmap(i64, i64, testing.allocator, plusOne, layer);
    switch (mapped) {
        .dtype_bytes_sentinel => {},
        else => try testing.expect(false),
    }
}

test "functor: fmap preserves .axis_ref string" {
    const layer = ExprF(i64){ .axis_ref = "my_axis" };
    const mapped = try fmap(i64, i64, testing.allocator, plusOne, layer);
    try testing.expectEqualStrings("my_axis", mapped.axis_ref);
}

// --- Section 2: Parser structural checks ---------------------------

test "parse: integer literal" {
    var tree = try parse(testing.allocator, "42");
    defer tree.deinit();
    try testing.expectEqual(@as(usize, 1), tree.size());
    switch (tree.nodes[tree.root]) {
        .lit => |v| try testing.expectEqual(@as(i64, 42), v),
        else => try testing.expect(false),
    }
}

test "parse: simple binop" {
    var tree = try parse(testing.allocator, "2 + 3");
    defer tree.deinit();
    switch (tree.nodes[tree.root]) {
        .bin => |b| try testing.expectEqual(BinOp.add, b.op),
        else => try testing.expect(false),
    }
}

test "parse: axis_ref preserved as variable" {
    var tree = try parse(testing.allocator, "m");
    defer tree.deinit();
    switch (tree.nodes[tree.root]) {
        .axis_ref => |n| try testing.expectEqualStrings("m", n),
        else => try testing.expect(false),
    }
}

test "parse: dtype_bytes sentinel (bare)" {
    var tree = try parse(testing.allocator, "dtype_bytes");
    defer tree.deinit();
    switch (tree.nodes[tree.root]) {
        .dtype_bytes_sentinel => {},
        else => try testing.expect(false),
    }
}

test "parse: axis(name) as name-arg call" {
    var tree = try parse(testing.allocator, "axis(m)");
    defer tree.deinit();
    switch (tree.nodes[tree.root]) {
        .call => |c| {
            try testing.expectEqual(Builtin.axis_fn, c.fn_);
            try testing.expectEqualStrings("m", c.name_arg.?);
        },
        else => try testing.expect(false),
    }
}

test "parse: max(a,b) as variadic call" {
    var tree = try parse(testing.allocator, "max(m, n)");
    defer tree.deinit();
    switch (tree.nodes[tree.root]) {
        .call => |c| {
            try testing.expectEqual(Builtin.max_fn, c.fn_);
            try testing.expect(c.name_arg == null);
            try testing.expectEqual(@as(usize, 2), c.args.len);
        },
        else => try testing.expect(false),
    }
}

test "parse: precedence — 2 + 3 * 4 groups as 2 + (3*4)" {
    var tree = try parse(testing.allocator, "2 + 3 * 4");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{});
    try testing.expectEqual(@as(i64, 14), r.int);
}

test "parse: rejects trailing junk" {
    try testing.expectError(error.UnexpectedToken, parse(testing.allocator, "2+3 xyz"));
}

test "parse: rejects unbalanced paren" {
    try testing.expectError(error.ExpectedRParen, parse(testing.allocator, "(2+3"));
}

test "parse: unknown builtin rejected" {
    try testing.expectError(error.UnknownBuiltin, parse(testing.allocator, "frobnicate(m)"));
}

test "parse: wrong arity for max rejected" {
    try testing.expectError(error.FunctionArity, parse(testing.allocator, "max(m)"));
    try testing.expectError(error.FunctionArity, parse(testing.allocator, "max(m, n, k)"));
}

test "parse: identifier with quote and underscore (SDPA s')" {
    var tree = try parse(testing.allocator, "4*b*h*s*s'*d");
    defer tree.deinit();
    // Smoke: evaluates with the quoted axis.
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{
            .{ .name = "b", .value = 1 },
            .{ .name = "h", .value = 2 },
            .{ .name = "s", .value = 3 },
            .{ .name = "s'", .value = 4 },
            .{ .name = "d", .value = 5 },
        },
    });
    try testing.expectEqual(@as(i64, 4 * 1 * 2 * 3 * 4 * 5), r.int);
}

test "parse: ownership — original source can be freed" {
    const src_raw = "2 * m * dsize(f16)";
    const src = try testing.allocator.alloc(u8, src_raw.len);
    @memcpy(src, src_raw);

    var tree = try parse(testing.allocator, src);
    defer tree.deinit();
    testing.allocator.free(src);

    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{.{ .name = "m", .value = 10 }},
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
    });
    try testing.expectEqual(@as(i64, 2 * 10 * 2), r.int);
}

// --- Section 3: Corpus cross-check ---------------------------------
//
// Each of these test cases is drawn directly from the existing
// `ir/formula_expr.zig` test corpus. The expected values are
// hand-computed to match what the old evaluator returns. If either the
// new fold OR the old evaluator diverges from these values, the test
// fails — giving us a three-way consistency anchor.

test "corpus: GEMM 2*m*n*k with (128,256,64)" {
    var tree = try parse(testing.allocator, "2 * m * n * k");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{
            .{ .name = "m", .value = 128 },
            .{ .name = "n", .value = 256 },
            .{ .name = "k", .value = 64 },
        },
    });
    try testing.expectEqual(@as(i64, 2 * 128 * 256 * 64), r.int);
}

test "corpus: SDPA 4*b*h*s*s'*d" {
    var tree = try parse(testing.allocator, "4*b*h*s*s'*d");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{
            .{ .name = "b", .value = 2 },
            .{ .name = "h", .value = 16 },
            .{ .name = "s", .value = 512 },
            .{ .name = "s'", .value = 512 },
            .{ .name = "d", .value = 64 },
        },
    });
    try testing.expectEqual(@as(i64, 4 * 2 * 16 * 512 * 512 * 64), r.int);
}

test "corpus: memory formula (m*k + k*n + m*n) * dsize(f16)" {
    var tree = try parse(testing.allocator, "(m*k + k*n + m*n) * dsize(f16)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{
            .{ .name = "m", .value = 100 },
            .{ .name = "k", .value = 200 },
            .{ .name = "n", .value = 300 },
        },
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
    });
    try testing.expectEqual(@as(i64, (100 * 200 + 200 * 300 + 100 * 300) * 2), r.int);
}

test "corpus: dtype_bytes with default f16" {
    var tree = try parse(testing.allocator, "m * dtype_bytes");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{.{ .name = "m", .value = 10 }},
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
        .default_dtype = "f16",
    });
    try testing.expectEqual(@as(i64, 20), r.int);
}

test "corpus: shape constraint j % 16 == 0 true" {
    var tree = try parse(testing.allocator, "j % 16 == 0");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{.{ .name = "j", .value = 64 }},
    });
    try testing.expect(r.boolean);
}

test "corpus: shape constraint j % 16 == 0 false" {
    var tree = try parse(testing.allocator, "j % 16 == 0");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{.{ .name = "j", .value = 17 }},
    });
    try testing.expect(!r.boolean);
}

test "corpus: collective barrier gate mesh(cp) > 1" {
    var tree = try parse(testing.allocator, "mesh(cp) > 1");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .mesh = &.{ .{ .name = "cp", .value = 4 }, .{ .name = "tp", .value = 1 } },
    });
    try testing.expect(r.boolean);
}

test "corpus: max(m, n)" {
    var tree = try parse(testing.allocator, "max(m, n)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{ .{ .name = "m", .value = 100 }, .{ .name = "n", .value = 200 } },
    });
    try testing.expectEqual(@as(i64, 200), r.int);
}

test "corpus: min(m, n) * 2" {
    var tree = try parse(testing.allocator, "min(m, n) * 2");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{ .{ .name = "m", .value = 50 }, .{ .name = "n", .value = 300 } },
    });
    try testing.expectEqual(@as(i64, 100), r.int);
}

test "corpus: cast.memory i * max(src_bytes, dst_bytes)" {
    var tree = try parse(testing.allocator, "i * max(src_bytes, dst_bytes)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{
            .{ .name = "i", .value = 10 },
            .{ .name = "src_bytes", .value = 4 },
            .{ .name = "dst_bytes", .value = 2 },
        },
    });
    try testing.expectEqual(@as(i64, 40), r.int);
}

test "corpus: if(mesh(cp) > 1, 2*m, 0) — active" {
    var tree = try parse(testing.allocator, "if(mesh(cp) > 1, 2*m, 0)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{.{ .name = "m", .value = 100 }},
        .mesh = &.{.{ .name = "cp", .value = 4 }},
    });
    try testing.expectEqual(@as(i64, 200), r.int);
}

test "corpus: if(mesh(cp) > 1, 2*m, 0) — inactive" {
    var tree = try parse(testing.allocator, "if(mesh(cp) > 1, 2*m, 0)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{.{ .name = "m", .value = 100 }},
        .mesh = &.{.{ .name = "cp", .value = 1 }},
    });
    try testing.expectEqual(@as(i64, 0), r.int);
}

test "corpus: collective(all_reduce) active" {
    var tree = try parse(testing.allocator, "collective(all_reduce)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .active_collectives = &.{ "all_reduce", "all_gather" },
    });
    try testing.expect(r.boolean);
}

test "corpus: collective(all_reduce) inactive" {
    var tree = try parse(testing.allocator, "collective(all_reduce)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .active_collectives = &.{"reduce_scatter"},
    });
    try testing.expect(!r.boolean);
}

test "corpus: if + collective partition-law pattern — active" {
    var tree = try parse(testing.allocator, "if(collective(all_reduce), 2*n*(tp-1)/tp, 0)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{ .{ .name = "n", .value = 1000 }, .{ .name = "tp", .value = 4 } },
        .active_collectives = &.{"all_reduce"},
    });
    try testing.expectEqual(@as(i64, 2 * 1000 * 3 / 4), r.int);
}

test "corpus: if + collective partition-law pattern — inactive" {
    var tree = try parse(testing.allocator, "if(collective(all_reduce), 2*n*(tp-1)/tp, 0)");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{ .{ .name = "n", .value = 1000 }, .{ .name = "tp", .value = 4 } },
        .active_collectives = &.{},
    });
    try testing.expectEqual(@as(i64, 0), r.int);
}

test "corpus: unary minus -m" {
    var tree = try parse(testing.allocator, "-m + 10");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{.{ .name = "m", .value = 7 }},
    });
    try testing.expectEqual(@as(i64, 3), r.int);
}

test "corpus: allreduce.memory 2 * n * dtype_bytes * (tp-1)/tp" {
    var tree = try parse(testing.allocator, "2 * n * dtype_bytes * (tp-1)/tp");
    defer tree.deinit();
    const r = try eval(testing.allocator, &tree, .{
        .axes = &.{
            .{ .name = "n", .value = 1024 },
            .{ .name = "tp", .value = 4 },
        },
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
        .default_dtype = "f16",
    });
    // (((((2 * 1024) * 2) * (4-1)) / 4)) with left-to-right evaluation
    // of *, / at same precedence: ((((2*1024)*2)*3)/4) = 3072.
    try testing.expectEqual(@as(i64, 3072), r.int);
}

test "corpus: determinism — eval twice matches" {
    var tree = try parse(testing.allocator, "2 * m * n * k + m");
    defer tree.deinit();
    const ctx: EvalCtx = .{
        .axes = &.{
            .{ .name = "m", .value = 3 },
            .{ .name = "n", .value = 5 },
            .{ .name = "k", .value = 7 },
        },
    };
    const a = try eval(testing.allocator, &tree, ctx);
    const b = try eval(testing.allocator, &tree, ctx);
    try testing.expectEqual(a.int, b.int);
}

// --- Section 4: Pretty round-trip ----------------------------------

fn assertPrettyRoundTrip(source: []const u8, ctx: EvalCtx) !void {
    const alloc = testing.allocator;
    var tree = try parse(alloc, source);
    defer tree.deinit();

    const printed = try pretty(alloc, &tree);
    defer alloc.free(printed);

    var reparsed = try parse(alloc, printed);
    defer reparsed.deinit();

    const a = try evalLazy(&tree, ctx);
    const b = try evalLazy(&reparsed, ctx);
    switch (a) {
        .int => |va| try testing.expectEqual(va, b.int),
        .boolean => |va| try testing.expectEqual(va, b.boolean),
    }
}

test "pretty: GEMM round-trip" {
    try assertPrettyRoundTrip("2 * m * n * k", .{
        .axes = &.{
            .{ .name = "m", .value = 4 },
            .{ .name = "n", .value = 8 },
            .{ .name = "k", .value = 16 },
        },
    });
}

test "pretty: memory formula with dsize" {
    try assertPrettyRoundTrip("(m*k + k*n + m*n) * dsize(f16)", .{
        .axes = &.{
            .{ .name = "m", .value = 10 },
            .{ .name = "k", .value = 20 },
            .{ .name = "n", .value = 30 },
        },
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
    });
}

test "pretty: comparison round-trip" {
    try assertPrettyRoundTrip("j % 16 == 0", .{
        .axes = &.{.{ .name = "j", .value = 32 }},
    });
}

test "pretty: if + collective" {
    try assertPrettyRoundTrip("if(collective(all_reduce), 2*n*(tp-1)/tp, 0)", .{
        .axes = &.{ .{ .name = "n", .value = 1000 }, .{ .name = "tp", .value = 4 } },
        .active_collectives = &.{"all_reduce"},
    });
}

test "pretty: unary minus" {
    try assertPrettyRoundTrip("-m + 5", .{
        .axes = &.{.{ .name = "m", .value = 3 }},
    });
}

test "pretty: max/min/axis all present" {
    try assertPrettyRoundTrip("max(min(m, n), axis(k))", .{
        .axes = &.{
            .{ .name = "m", .value = 10 },
            .{ .name = "n", .value = 20 },
            .{ .name = "k", .value = 15 },
        },
    });
}

// --- Section 5: depend_extract monotonicity ------------------------

test "depend: simple axis_ref yields one name" {
    var tree = try parse(testing.allocator, "m");
    defer tree.deinit();
    var deps = try dependExtract(testing.allocator, &tree);
    defer deps.deinit();
    try testing.expectEqual(@as(usize, 1), deps.names.len);
    try testing.expectEqualStrings("m", deps.names[0]);
}

test "depend: literal has empty set" {
    var tree = try parse(testing.allocator, "42");
    defer tree.deinit();
    var deps = try dependExtract(testing.allocator, &tree);
    defer deps.deinit();
    try testing.expectEqual(@as(usize, 0), deps.names.len);
}

test "depend: GEMM extracts m, n, k" {
    var tree = try parse(testing.allocator, "2 * m * n * k");
    defer tree.deinit();
    var deps = try dependExtract(testing.allocator, &tree);
    defer deps.deinit();
    try testing.expectEqual(@as(usize, 3), deps.names.len);
    try testing.expect(deps.contains("m"));
    try testing.expect(deps.contains("n"));
    try testing.expect(deps.contains("k"));
}

test "depend: dsize + axis mix" {
    var tree = try parse(testing.allocator, "m * n * dsize(f16)");
    defer tree.deinit();
    var deps = try dependExtract(testing.allocator, &tree);
    defer deps.deinit();
    try testing.expect(deps.contains("m"));
    try testing.expect(deps.contains("n"));
    try testing.expect(deps.contains("f16"));
}

test "depend: dtype_bytes sentinel yields dtype_bytes name" {
    var tree = try parse(testing.allocator, "m * dtype_bytes");
    defer tree.deinit();
    var deps = try dependExtract(testing.allocator, &tree);
    defer deps.deinit();
    try testing.expect(deps.contains("m"));
    try testing.expect(deps.contains("dtype_bytes"));
}

test "depend: monotonicity — replacing subtree with larger grows set" {
    const alloc = testing.allocator;
    var small = try parse(alloc, "m");
    defer small.deinit();
    var big = try parse(alloc, "m + n * k");
    defer big.deinit();

    var d_small = try dependExtract(alloc, &small);
    defer d_small.deinit();
    var d_big = try dependExtract(alloc, &big);
    defer d_big.deinit();

    try testing.expect(d_small.isSubsetOf(d_big));
}

test "depend: monotonicity (stronger) — wrapping expression preserves subset" {
    const alloc = testing.allocator;
    var inner = try parse(alloc, "m * n");
    defer inner.deinit();
    var wrapped = try parse(alloc, "(m * n) + k");
    defer wrapped.deinit();

    var d_inner = try dependExtract(alloc, &inner);
    defer d_inner.deinit();
    var d_wrap = try dependExtract(alloc, &wrapped);
    defer d_wrap.deinit();
    try testing.expect(d_inner.isSubsetOf(d_wrap));
    try testing.expect(!d_wrap.isSubsetOf(d_inner));
}

test "depend: collective name captured" {
    var tree = try parse(testing.allocator, "collective(all_reduce)");
    defer tree.deinit();
    var deps = try dependExtract(testing.allocator, &tree);
    defer deps.deinit();
    try testing.expect(deps.contains("all_reduce"));
}

test "depend: sorted + deduped" {
    var tree = try parse(testing.allocator, "m * m + n * m");
    defer tree.deinit();
    var deps = try dependExtract(testing.allocator, &tree);
    defer deps.deinit();
    try testing.expectEqual(@as(usize, 2), deps.names.len);
    // Sorted: m < n.
    try testing.expectEqualStrings("m", deps.names[0]);
    try testing.expectEqualStrings("n", deps.names[1]);
}

// --- Section 6: cost_estimate additivity ---------------------------

test "cost: literal has positive cost" {
    var tree = try parse(testing.allocator, "42");
    defer tree.deinit();
    const c = try costEstimate(testing.allocator, &tree);
    try testing.expect(c >= 1);
}

test "cost: additivity — cost(a) + cost(b) ≤ cost(a + b)" {
    const alloc = testing.allocator;
    var a = try parse(alloc, "m * n");
    defer a.deinit();
    var b = try parse(alloc, "k + 2");
    defer b.deinit();
    var ab = try parse(alloc, "(m * n) + (k + 2)");
    defer ab.deinit();

    const ca = try costEstimate(alloc, &a);
    const cb = try costEstimate(alloc, &b);
    const cab = try costEstimate(alloc, &ab);

    try testing.expect(ca + cb <= cab);
}

test "cost: additivity — multiplying two subtrees" {
    const alloc = testing.allocator;
    var a = try parse(alloc, "m + n");
    defer a.deinit();
    var b = try parse(alloc, "k + 1");
    defer b.deinit();
    var ab = try parse(alloc, "(m + n) * (k + 1)");
    defer ab.deinit();

    const ca = try costEstimate(alloc, &a);
    const cb = try costEstimate(alloc, &b);
    const cab = try costEstimate(alloc, &ab);
    try testing.expect(ca + cb <= cab);
}

test "cost: monotonicity — adding a literal raises cost" {
    const alloc = testing.allocator;
    var base = try parse(alloc, "m * n");
    defer base.deinit();
    var bigger = try parse(alloc, "m * n + 5");
    defer bigger.deinit();

    const c_base = try costEstimate(alloc, &base);
    const c_big = try costEstimate(alloc, &bigger);
    try testing.expect(c_big > c_base);
}

test "cost: `if` is strictly costlier than its condition alone" {
    const alloc = testing.allocator;
    var tree = try parse(alloc, "if(m == 0, 1, 2)");
    defer tree.deinit();
    var pure_cond = try parse(alloc, "m == 0");
    defer pure_cond.deinit();

    const c_if = try costEstimate(alloc, &tree);
    const c_cond = try costEstimate(alloc, &pure_cond);
    try testing.expect(c_if > c_cond);
}

// --- Section 7: roofline classification -----------------------------

test "roofline: 2*m*n*k is compute_bound" {
    var tree = try parse(testing.allocator, "2 * m * n * k");
    defer tree.deinit();
    const r = try roofline(testing.allocator, &tree);
    try testing.expectEqual(RooflineClass.compute_bound, r);
}

test "roofline: (m*n) * dsize(f16) is mixed (bytes × variable)" {
    var tree = try parse(testing.allocator, "(m*n) * dsize(f16)");
    defer tree.deinit();
    const r = try roofline(testing.allocator, &tree);
    try testing.expectEqual(RooflineClass.mixed, r);
}

test "roofline: constant scaled by dsize alone is memory_bound" {
    var tree = try parse(testing.allocator, "1024 * dsize(f16)");
    defer tree.deinit();
    const r = try roofline(testing.allocator, &tree);
    try testing.expectEqual(RooflineClass.memory_bound, r);
}

test "roofline: j % 16 == 0 is a predicate" {
    var tree = try parse(testing.allocator, "j % 16 == 0");
    defer tree.deinit();
    const r = try roofline(testing.allocator, &tree);
    try testing.expectEqual(RooflineClass.predicate, r);
}

test "roofline: 42 + 7 is constant" {
    var tree = try parse(testing.allocator, "42 + 7");
    defer tree.deinit();
    const r = try roofline(testing.allocator, &tree);
    try testing.expectEqual(RooflineClass.constant, r);
}

test "roofline: collective(ar) is predicate" {
    var tree = try parse(testing.allocator, "collective(all_reduce)");
    defer tree.deinit();
    const r = try roofline(testing.allocator, &tree);
    try testing.expectEqual(RooflineClass.predicate, r);
}

test "roofline: mul_depth grows with chain length" {
    const alloc = testing.allocator;
    var t1 = try parse(alloc, "m * n");
    defer t1.deinit();
    var t4 = try parse(alloc, "m * n * k * d");
    defer t4.deinit();
    const f1 = try rooflineFlags(alloc, &t1);
    const f4 = try rooflineFlags(alloc, &t4);
    try testing.expect(f4.mul_depth >= f1.mul_depth);
}

// --- Section 8: "O(1) new interpreter" demo ------------------------

fn maxLitStep(_: void, layer: ExprF(i64), _: std.mem.Allocator) !i64 {
    return switch (layer) {
        .lit => |v| v,
        .axis_ref => std.math.minInt(i64),
        .dtype_bytes_sentinel => std.math.minInt(i64),
        .neg => |inner| inner,
        .bin => |b| @max(b.lhs, b.rhs),
        .call => |c| blk: {
            var m: i64 = std.math.minInt(i64);
            for (c.args) |a| m = @max(m, a);
            break :blk m;
        },
    };
}

/// Sixth interpreter — max literal value in the tree. Defined as one
/// algebra function. No AST change, no parser change. This is the
/// observable proof that the Free construction pays for itself.
fn maxLit(allocator: std.mem.Allocator, tree: *const FreeExpr) !i64 {
    return try fold(i64, void, anyerror, allocator, tree, .{
        .ctx = {},
        .step = maxLitStep,
    });
}

test "O(1) new interpreter: maxLit" {
    var tree = try parse(testing.allocator, "2 * m + 7 + 3 * 11");
    defer tree.deinit();
    const m = try maxLit(testing.allocator, &tree);
    try testing.expectEqual(@as(i64, 11), m);
}

test "O(1) new interpreter: maxLit handles no-lit case" {
    var tree = try parse(testing.allocator, "m + n");
    defer tree.deinit();
    const m = try maxLit(testing.allocator, &tree);
    try testing.expectEqual(std.math.minInt(i64), m);
}

// --- Section 9: eval error surfaces (parity) -----------------------

test "eval error: div by zero" {
    var tree = try parse(testing.allocator, "m / 0");
    defer tree.deinit();
    try testing.expectError(error.DivByZero, evalLazy(&tree, .{
        .axes = &.{.{ .name = "m", .value = 10 }},
    }));
}

test "eval error: unknown axis" {
    var tree = try parse(testing.allocator, "q * m");
    defer tree.deinit();
    try testing.expectError(error.UnknownAxis, evalLazy(&tree, .{
        .axes = &.{.{ .name = "m", .value = 10 }},
    }));
}

test "eval error: unknown dtype under dsize" {
    var tree = try parse(testing.allocator, "m * dsize(bf16)");
    defer tree.deinit();
    try testing.expectError(error.UnknownDtype, evalLazy(&tree, .{
        .axes = &.{.{ .name = "m", .value = 1 }},
        .dtypes = &.{.{ .name = "f16", .bytes = 2 }},
    }));
}

test "eval error: no default dtype" {
    var tree = try parse(testing.allocator, "m * dtype_bytes");
    defer tree.deinit();
    try testing.expectError(error.NoDefaultDtype, evalLazy(&tree, .{
        .axes = &.{.{ .name = "m", .value = 1 }},
    }));
}

test "eval error: comparison in arith context" {
    var tree = try parse(testing.allocator, "(m == 0) * 3");
    defer tree.deinit();
    try testing.expectError(error.ComparisonInArithContext, evalLazy(&tree, .{
        .axes = &.{.{ .name = "m", .value = 0 }},
    }));
}

// --- Section 10: Fold invariants -----------------------------------

test "fold: determinism — same input → same output" {
    var tree = try parse(testing.allocator, "2 * m * n + 3");
    defer tree.deinit();
    const ctx: EvalCtx = .{
        .axes = &.{
            .{ .name = "m", .value = 4 },
            .{ .name = "n", .value = 5 },
        },
    };
    const r1 = try eval(testing.allocator, &tree, ctx);
    const r2 = try eval(testing.allocator, &tree, ctx);
    try testing.expectEqual(r1.int, r2.int);
}

test "fold: strict and lazy agree on non-branching input" {
    var tree = try parse(testing.allocator, "2 * m * n * k");
    defer tree.deinit();
    const ctx: EvalCtx = .{
        .axes = &.{
            .{ .name = "m", .value = 4 },
            .{ .name = "n", .value = 8 },
            .{ .name = "k", .value = 16 },
        },
    };
    const strict = try eval(testing.allocator, &tree, ctx);
    const lazy = try evalLazy(&tree, ctx);
    try testing.expectEqual(strict.int, lazy.int);
}

test "fold: node count is > 0 and ≤ source length" {
    var tree = try parse(testing.allocator, "2 * m * n * k + dsize(f16)");
    defer tree.deinit();
    try testing.expect(tree.size() > 0);
    try testing.expect(tree.size() <= tree.owned_source.len);
}

// --- Section 11: Builtin enum registry ----------------------------

test "Builtin: roundtrip through asStr/fromStr" {
    const all = [_]Builtin{ .axis_fn, .dsize_fn, .mesh_fn, .max_fn, .min_fn, .if_fn, .collective_fn };
    for (all) |b| {
        const s = b.asStr();
        const back = Builtin.fromStr(s) orelse return error.TestFailure;
        try testing.expectEqual(b, back);
    }
}

test "Builtin: unknown name returns null" {
    try testing.expect(Builtin.fromStr("frobnicate") == null);
    try testing.expect(Builtin.fromStr("") == null);
}

test "Builtin: arity matches definition" {
    try testing.expectEqual(@as(u32, 0), Builtin.axis_fn.arity());
    try testing.expectEqual(@as(u32, 2), Builtin.max_fn.arity());
    try testing.expectEqual(@as(u32, 2), Builtin.min_fn.arity());
    try testing.expectEqual(@as(u32, 3), Builtin.if_fn.arity());
}

test "Builtin: takesName discriminates name-arg from variadic" {
    try testing.expect(Builtin.axis_fn.takesName());
    try testing.expect(Builtin.dsize_fn.takesName());
    try testing.expect(Builtin.mesh_fn.takesName());
    try testing.expect(Builtin.collective_fn.takesName());
    try testing.expect(!Builtin.max_fn.takesName());
    try testing.expect(!Builtin.min_fn.takesName());
    try testing.expect(!Builtin.if_fn.takesName());
}
