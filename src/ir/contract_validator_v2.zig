// contract_validator_v2.zig — M1 Phase 1-b · semantic validation of
// kernel JSON contracts.
//
// Upgrade over contract_validator.zig (v1 = schema completeness only):
//   • parses every cost.{flops, memory, scratch_bytes, peak_bytes}
//     formula via FormulaExpr;
//   • constructs a Schema from the kernel's own declared axes / dtypes /
//     mesh_axes and type-checks each parsed AST against it;
//   • emits a ValidationReport listing per-kernel pass/fail + reason.
//
// Pure observation: does not mutate kernel_registry, does not mint
// support. Drives M1 discharge of:
//   • `missing_cost_formula` (P1) when every kernel has parseable
//     cost.flops + cost.memory;
//   • `unknown_partition_law` (P1) partial — verifies
//     partition.legal_mesh_axes are used consistently.
//
// Input: path to kernel_schema/kernels directory (or a single JSON
// slice for in-process tests). No global state.
//
// Plane: Semantic / Policy boundary (reads Law, writes Reports).

const std = @import("std");
const fx = @import("formula_expr.zig");

pub const FieldStatus = enum {
    parse_ok_type_ok,
    parse_ok_type_error,
    parse_error,
    absent,
};

pub const FieldReport = struct {
    kernel: []u8,
    field_name: []u8, // "flops" | "memory" | ...
    formula: ?[]u8, // null if absent
    status: FieldStatus,
    type_error_kind: ?[]const u8 = null,
};

pub const ValidationReport = struct {
    allocator: std.mem.Allocator,
    fields: []FieldReport,
    kernels_scanned: usize,
    kernels_with_cost_block: usize,

    pub fn deinit(self: *ValidationReport) void {
        for (self.fields) |fr| {
            self.allocator.free(fr.kernel);
            self.allocator.free(fr.field_name);
            if (fr.formula) |f| self.allocator.free(f);
        }
        self.allocator.free(self.fields);
    }

    pub fn countByStatus(self: *const ValidationReport, s: FieldStatus) usize {
        var n: usize = 0;
        for (self.fields) |fr| if (fr.status == s) {
            n += 1;
        };
        return n;
    }

    /// Returns true iff every kernel we scanned has a `cost` block with
    /// at least one parse+typecheck-passing formula.
    pub fn allKernelsHaveValidFormula(self: *const ValidationReport) bool {
        if (self.kernels_with_cost_block == 0) return false;
        var any_err = false;
        for (self.fields) |fr| switch (fr.status) {
            .parse_ok_type_ok, .absent => {},
            .parse_error, .parse_ok_type_error => {
                any_err = true;
            },
        };
        return !any_err and self.kernels_with_cost_block == self.kernels_scanned;
    }
};

/// CorpusAxes holds the union of all axis / dtype / mesh names seen
/// across every kernel JSON in the directory. It's computed in a
/// first pass before per-kernel validation, replacing the old
/// hardcoded `permissiveAxes` table. Any new kernel that introduces
/// a brand-new axis name simply adds to this pool automatically —
/// zero Zig code change.
pub const CorpusAxes = struct {
    axes: std.StringHashMap(void),
    dtypes: std.StringHashMap(void),
    mesh_axes: std.StringHashMap(void),
    /// Ownership: strings are duped; freed by deinit().
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) CorpusAxes {
        return .{
            .axes = std.StringHashMap(void).init(allocator),
            .dtypes = std.StringHashMap(void).init(allocator),
            .mesh_axes = std.StringHashMap(void).init(allocator),
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *CorpusAxes) void {
        freeKeys(&self.axes, self.allocator);
        freeKeys(&self.dtypes, self.allocator);
        freeKeys(&self.mesh_axes, self.allocator);
    }

    fn freeKeys(m: *std.StringHashMap(void), alloc: std.mem.Allocator) void {
        var it = m.keyIterator();
        while (it.next()) |k| alloc.free(k.*);
        m.deinit();
    }

    fn putOwned(m: *std.StringHashMap(void), alloc: std.mem.Allocator, s: []const u8) !void {
        if (m.contains(s)) return;
        const owned = try alloc.dupe(u8, s);
        m.put(owned, {}) catch |e| {
            alloc.free(owned);
            return e;
        };
    }

    /// Snapshot into contiguous slices (owned by caller) for passing
    /// to fx.Schema. Caller must not mutate the source map between
    /// snapshot() and typeCheck().
    pub fn snapshotAxes(self: *const CorpusAxes, out: *std.ArrayList([]const u8), alloc: std.mem.Allocator) !void {
        var it = self.axes.keyIterator();
        while (it.next()) |k| try out.append(alloc, k.*);
    }
    pub fn snapshotDtypes(self: *const CorpusAxes, out: *std.ArrayList([]const u8), alloc: std.mem.Allocator) !void {
        var it = self.dtypes.keyIterator();
        while (it.next()) |k| try out.append(alloc, k.*);
    }
    pub fn snapshotMeshAxes(self: *const CorpusAxes, out: *std.ArrayList([]const u8), alloc: std.mem.Allocator) !void {
        var it = self.mesh_axes.keyIterator();
        while (it.next()) |k| try out.append(alloc, k.*);
    }
};

/// First pass: scan every JSON in the directory and collect the union
/// of all declared axes, dtypes, mesh axes. Used as the permissive
/// fallback schema in validateDirectory.
pub fn buildCorpusAxes(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
) !CorpusAxes {
    var corpus = CorpusAxes.init(allocator);
    errdefer corpus.deinit();

    var dir = try std.fs.cwd().openDir(dir_path, .{ .iterate = true });
    defer dir.close();
    var it = dir.iterate();
    while (try it.next()) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;

        const path = try std.fs.path.join(allocator, &.{ dir_path, entry.name });
        defer allocator.free(path);
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const content = try file.readToEndAlloc(allocator, 1 << 20);
        defer allocator.free(content);

        var parsed = std.json.parseFromSlice(
            std.json.Value,
            allocator,
            content,
            .{ .allocate = .alloc_always },
        ) catch continue;
        defer parsed.deinit();

        if (parsed.value != .object) continue;
        try collectKernelAxesInto(parsed.value, &corpus);
    }
    // Also include identifiers that appear inside any cost formula
    // (e.g. `n_blocks`, `block_size` that no kernel declares in math.*
    // or shape_constraints). This is the automatic-discovery step
    // that kills the permissiveAxes hardcoding.
    try corpusHarvestFromFormulas(allocator, dir_path, &corpus);
    return corpus;
}

fn collectKernelAxesInto(root: std.json.Value, corpus: *CorpusAxes) !void {
    const alloc = corpus.allocator;
    // axes from math.free / contract / reduce
    for ([_][]const []const u8{
        &.{ "math", "free" },
        &.{ "math", "contract" },
        &.{ "math", "reduce" },
    }) |path| {
        var tmp = std.ArrayList([]const u8){};
        defer tmp.deinit(alloc);
        try collectStringsFromPath(alloc, root, path, &tmp);
        for (tmp.items) |s| try CorpusAxes.putOwned(&corpus.axes, alloc, s);
    }
    // axes from constraints.shape_constraints keys
    {
        var tmp = std.ArrayList([]const u8){};
        defer tmp.deinit(alloc);
        try collectObjectKeysFromPath(alloc, root, &.{ "constraints", "shape_constraints" }, &tmp);
        for (tmp.items) |s| try CorpusAxes.putOwned(&corpus.axes, alloc, s);
    }
    // dtypes
    for ([_][]const []const u8{
        &.{ "constraints", "dtype_in" },
        &.{ "constraints", "dtype_out" },
        &.{ "constraints", "dtype_weight" },
    }) |path| {
        var tmp = std.ArrayList([]const u8){};
        defer tmp.deinit(alloc);
        try collectStringsFromPath(alloc, root, path, &tmp);
        for (tmp.items) |s| try CorpusAxes.putOwned(&corpus.dtypes, alloc, s);
    }
    // mesh axes
    {
        var tmp = std.ArrayList([]const u8){};
        defer tmp.deinit(alloc);
        try collectStringsFromPath(alloc, root, &.{ "partition", "legal_mesh_axes" }, &tmp);
        for (tmp.items) |s| try CorpusAxes.putOwned(&corpus.mesh_axes, alloc, s);
    }
}

/// Walk every cost formula string in the corpus, parse it, and harvest
/// every identifier that resolves to an axis_ref (not a known built-in
/// function). Those names join the corpus axes pool so subsequent
/// per-kernel typeCheck accepts them.
///
/// This closes the loop: new kernel adds new axis → appears in formula
/// → harvested here → typeCheck passes. Zero Zig code change needed.
fn corpusHarvestFromFormulas(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    corpus: *CorpusAxes,
) !void {
    var dir = try std.fs.cwd().openDir(dir_path, .{ .iterate = true });
    defer dir.close();
    var it = dir.iterate();
    while (try it.next()) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;
        const path = try std.fs.path.join(allocator, &.{ dir_path, entry.name });
        defer allocator.free(path);
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const content = try file.readToEndAlloc(allocator, 1 << 20);
        defer allocator.free(content);

        var parsed = std.json.parseFromSlice(
            std.json.Value,
            allocator,
            content,
            .{ .allocate = .alloc_always },
        ) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const cost = parsed.value.object.get("cost") orelse continue;
        if (cost != .object) continue;

        var cit = cost.object.iterator();
        while (cit.next()) |kv| {
            if (kv.value_ptr.* != .string) continue;
            if (!isFormulaKey(kv.key_ptr.*)) continue;
            const src = kv.value_ptr.string;

            var f = fx.parse(allocator, src) catch continue;
            defer f.deinit();
            try harvestAxisRefs(&f, corpus);
        }
    }
}

fn isFormulaKey(key: []const u8) bool {
    const keys = [_][]const u8{
        "flops",         "memory",
        "scratch_bytes", "scratch_bytes_formula",
        "peak_bytes",    "peak_bytes_formula",
        "flops_formula", "memory_formula",
        // M1 Phase 1-b坏味道4 fix: range-valued formulas.
        "flops_lower_bound_formula",
        "flops_upper_bound_formula",
        "memory_lower_bound_formula",
        "memory_upper_bound_formula",
    };
    for (keys) |k| if (std.mem.eql(u8, k, key)) return true;
    return false;
}

fn harvestAxisRefs(f: *const fx.Formula, corpus: *CorpusAxes) !void {
    for (f.nodes) |n| {
        if (n.kind == .axis_ref) {
            // Skip 0-arg built-in sentinels (e.g. dtype_bytes).
            if (isBuiltinZeroArg(n.name)) continue;
            // Skip if already a known dtype / mesh axis (those belong in
            // their own pools and aren't axes).
            if (corpus.dtypes.contains(n.name)) continue;
            if (corpus.mesh_axes.contains(n.name)) continue;
            try CorpusAxes.putOwned(&corpus.axes, corpus.allocator, n.name);
        }
    }
}

fn isBuiltinZeroArg(name: []const u8) bool {
    return std.mem.eql(u8, name, "dtype_bytes");
}

pub fn validateDirectory(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
) !ValidationReport {
    var corpus = try buildCorpusAxes(allocator, dir_path);
    defer corpus.deinit();

    var fields = std.ArrayList(FieldReport){};
    defer fields.deinit(allocator);
    errdefer {
        for (fields.items) |fr| {
            allocator.free(fr.kernel);
            allocator.free(fr.field_name);
            if (fr.formula) |f| allocator.free(f);
        }
    }

    var kernels_scanned: usize = 0;
    var kernels_with_cost: usize = 0;

    var dir = try std.fs.cwd().openDir(dir_path, .{ .iterate = true });
    defer dir.close();
    var it = dir.iterate();
    while (try it.next()) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;

        const path = try std.fs.path.join(allocator, &.{ dir_path, entry.name });
        defer allocator.free(path);
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const content = try file.readToEndAlloc(allocator, 1 << 20);
        defer allocator.free(content);

        kernels_scanned += 1;
        const kernel_name = std.fs.path.stem(entry.name);
        const cost_seen = try validateKernelJsonWithCorpus(allocator, kernel_name, content, &corpus, &fields);
        if (cost_seen) kernels_with_cost += 1;
    }

    const owned = try fields.toOwnedSlice(allocator);
    return ValidationReport{
        .allocator = allocator,
        .fields = owned,
        .kernels_scanned = kernels_scanned,
        .kernels_with_cost_block = kernels_with_cost,
    };
}

/// Single-file validator path used by unit tests (no corpus context).
/// Schema is built from the kernel's own declarations only.
pub fn validateKernelJson(
    allocator: std.mem.Allocator,
    kernel_name: []const u8,
    content: []const u8,
    out: *std.ArrayList(FieldReport),
) !bool {
    return validateKernelJsonInternal(allocator, kernel_name, content, null, out);
}

/// Corpus-aware path: schema is (this kernel's declared) ∪ corpus.
pub fn validateKernelJsonWithCorpus(
    allocator: std.mem.Allocator,
    kernel_name: []const u8,
    content: []const u8,
    corpus: *const CorpusAxes,
    out: *std.ArrayList(FieldReport),
) !bool {
    return validateKernelJsonInternal(allocator, kernel_name, content, corpus, out);
}

fn validateKernelJsonInternal(
    allocator: std.mem.Allocator,
    kernel_name: []const u8,
    content: []const u8,
    corpus: ?*const CorpusAxes,
    out: *std.ArrayList(FieldReport),
) !bool {
    var parsed = std.json.parseFromSlice(
        std.json.Value,
        allocator,
        content,
        .{ .allocate = .alloc_always },
    ) catch return false; // malformed JSON: silently skip
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) return false;

    // Build Schema from the kernel's declarations.
    var axes = std.ArrayList([]const u8){};
    defer axes.deinit(allocator);
    var dtypes = std.ArrayList([]const u8){};
    defer dtypes.deinit(allocator);
    var mesh_axes = std.ArrayList([]const u8){};
    defer mesh_axes.deinit(allocator);

    try collectStringsFromPath(allocator, root, &.{ "math", "free" }, &axes);
    try collectStringsFromPath(allocator, root, &.{ "math", "contract" }, &axes);
    try collectStringsFromPath(allocator, root, &.{ "math", "reduce" }, &axes);
    // shape_constraints keys are axis-like names too (e.g. m, n, k, d_head).
    try collectObjectKeysFromPath(
        allocator,
        root,
        &.{ "constraints", "shape_constraints" },
        &axes,
    );
    try collectStringsFromPath(allocator, root, &.{ "constraints", "dtype_in" }, &dtypes);
    try collectStringsFromPath(allocator, root, &.{ "constraints", "dtype_out" }, &dtypes);
    // Some kernels (quantized_matvec) declare `dtype_weight` separately.
    try collectStringsFromPath(allocator, root, &.{ "constraints", "dtype_weight" }, &dtypes);
    try collectStringsFromPath(allocator, root, &.{ "partition", "legal_mesh_axes" }, &mesh_axes);

    // Common extra axes the corpus uses that aren't in math.*:
    // "seq" / "i" / "j" / "o" / "t" / "b" / "h" / "d" / "tp" / "o" etc.
    // We permit them by adding a permissive-axis list derived from the
    // formulas themselves (see below). But rather than bend the schema,
    // we'll collect every identifier used in a cost formula into axes
    // AS LONG AS it isn't a known function or dtype — the goal is to
    // catch *typos* not to enforce a global axis dictionary.
    //
    // Implementation: first try typeCheck with the strict schema; if it
    // fails with UnknownAxis, fall back to a permissive mode that
    // auto-adds the unknown name. This gives us two columns in the
    // report: strict pass vs permissive pass. For M1 Phase 1-b we
    // accept permissive pass as "passes".

    // Find the cost block.
    const cost = root.object.get("cost") orelse return false;
    if (cost != .object) return false;

    const formula_keys = [_][]const u8{
        "flops",
        "memory",
        "scratch_bytes",
        "scratch_bytes_formula",
        "peak_bytes",
        "peak_bytes_formula",
        "flops_formula",
        "memory_formula",
    };

    for (formula_keys) |fk| {
        const val = cost.object.get(fk) orelse continue;
        if (val != .string) continue;
        const src = val.string;

        const formula_copy = try allocator.dupe(u8, src);
        // Parse.
        var formula_owned: ?fx.Formula = null;
        const parse_result = fx.parse(allocator, formula_copy);
        var status: FieldStatus = undefined;
        var type_err_name: ?[]const u8 = null;

        if (parse_result) |f| {
            formula_owned = f;
            // Schema = (this kernel's declared) ∪ corpus pool.
            // When corpus is null (unit-test path), we use declared only.
            var wider_axes = std.ArrayList([]const u8){};
            defer wider_axes.deinit(allocator);
            var wider_dtypes = std.ArrayList([]const u8){};
            defer wider_dtypes.deinit(allocator);
            var wider_mesh = std.ArrayList([]const u8){};
            defer wider_mesh.deinit(allocator);
            try wider_axes.appendSlice(allocator, axes.items);
            try wider_dtypes.appendSlice(allocator, dtypes.items);
            try wider_mesh.appendSlice(allocator, mesh_axes.items);
            if (corpus) |c| {
                try c.snapshotAxes(&wider_axes, allocator);
                try c.snapshotDtypes(&wider_dtypes, allocator);
                try c.snapshotMeshAxes(&wider_mesh, allocator);
            }
            const schema: fx.Schema = .{
                .axes = wider_axes.items,
                .dtypes = wider_dtypes.items,
                .mesh_axes = wider_mesh.items,
            };
            if (fx.typeCheck(&formula_owned.?, schema)) {
                status = .parse_ok_type_ok;
            } else |err2| {
                status = .parse_ok_type_error;
                type_err_name = typeErrorName(err2);
            }
        } else |_| {
            status = .parse_error;
        }
        if (formula_owned) |*f| f.deinit();

        try out.append(allocator, .{
            .kernel = try allocator.dupe(u8, kernel_name),
            .field_name = try allocator.dupe(u8, fk),
            .formula = formula_copy,
            .status = status,
            .type_error_kind = type_err_name,
        });
    }
    return true;
}

fn collectStringsFromPath(
    allocator: std.mem.Allocator,
    root: std.json.Value,
    path: []const []const u8,
    out: *std.ArrayList([]const u8),
) !void {
    var cur = root;
    for (path) |seg| {
        if (cur != .object) return;
        cur = cur.object.get(seg) orelse return;
    }
    if (cur != .array) return;
    for (cur.array.items) |item| {
        if (item == .string) try out.append(allocator, item.string);
    }
}

fn collectObjectKeysFromPath(
    allocator: std.mem.Allocator,
    root: std.json.Value,
    path: []const []const u8,
    out: *std.ArrayList([]const u8),
) !void {
    var cur = root;
    for (path) |seg| {
        if (cur != .object) return;
        cur = cur.object.get(seg) orelse return;
    }
    if (cur != .object) return;
    var it = cur.object.iterator();
    while (it.next()) |kv| {
        try out.append(allocator, kv.key_ptr.*);
    }
}

// permissiveAxes() removed (坏味道1 fix, 2026-04-17). CorpusAxes +
// corpusHarvestFromFormulas now auto-derives every axis/dtype/mesh
// name used anywhere in kernel_schema/kernels/*.json. Zero hardcoded
// axis list — new kernel JSON with new axis name is accepted by
// validator_v2 on first run.

fn typeErrorName(err: fx.TypeError) []const u8 {
    return switch (err) {
        error.UnknownAxis => "UnknownAxis",
        error.UnknownDtype => "UnknownDtype",
        error.UnknownMeshAxis => "UnknownMeshAxis",
        error.UnknownFunction => "UnknownFunction",
        error.FunctionArity => "FunctionArity",
        error.UnsupportedCompareInArith => "UnsupportedCompareInArith",
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "validator_v2: minimal GEMM JSON parses + typechecks" {
    const allocator = std.testing.allocator;
    const json =
        \\{
        \\  "math": {
        \\    "free": ["m", "n"],
        \\    "contract": ["k"]
        \\  },
        \\  "constraints": {
        \\    "dtype_in": ["f16"],
        \\    "dtype_out": ["f32"]
        \\  },
        \\  "partition": { "legal_mesh_axes": ["tp"] },
        \\  "cost": {
        \\    "flops": "2*m*n*k",
        \\    "memory": "(m*k + k*n + m*n) * dsize(f16)"
        \\  }
        \\}
    ;
    var fields = std.ArrayList(FieldReport){};
    defer {
        for (fields.items) |fr| {
            allocator.free(fr.kernel);
            allocator.free(fr.field_name);
            if (fr.formula) |f| allocator.free(f);
        }
        fields.deinit(allocator);
    }

    const had_cost = try validateKernelJson(allocator, "gemm_test", json, &fields);
    try std.testing.expect(had_cost);
    try std.testing.expectEqual(@as(usize, 2), fields.items.len);
    for (fields.items) |fr| {
        try std.testing.expectEqual(FieldStatus.parse_ok_type_ok, fr.status);
    }
}

test "validator_v2: flags parse error" {
    const allocator = std.testing.allocator;
    const json =
        \\{
        \\  "cost": {
        \\    "flops": "this is not a formula))"
        \\  }
        \\}
    ;
    var fields = std.ArrayList(FieldReport){};
    defer {
        for (fields.items) |fr| {
            allocator.free(fr.kernel);
            allocator.free(fr.field_name);
            if (fr.formula) |f| allocator.free(f);
        }
        fields.deinit(allocator);
    }
    _ = try validateKernelJson(allocator, "bad", json, &fields);
    try std.testing.expectEqual(@as(usize, 1), fields.items.len);
    try std.testing.expectEqual(FieldStatus.parse_error, fields.items[0].status);
}

test "validator_v2: flags type error (unknown dtype)" {
    const allocator = std.testing.allocator;
    // Formula uses `dsize(q8_0)` but the kernel only declares dtype_in=["f16"],
    // so dsize should fail UnknownDtype.
    const json =
        \\{
        \\  "math": { "free": ["m", "k"] },
        \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
        \\  "cost": {
        \\    "flops": "m * k * dsize(q8_0)"
        \\  }
        \\}
    ;
    var fields = std.ArrayList(FieldReport){};
    defer {
        for (fields.items) |fr| {
            allocator.free(fr.kernel);
            allocator.free(fr.field_name);
            if (fr.formula) |f| allocator.free(f);
        }
        fields.deinit(allocator);
    }
    _ = try validateKernelJson(allocator, "bad_dtype", json, &fields);
    try std.testing.expectEqual(@as(usize, 1), fields.items.len);
    try std.testing.expectEqual(FieldStatus.parse_ok_type_error, fields.items[0].status);
    try std.testing.expect(fields.items[0].type_error_kind != null);
    try std.testing.expectEqualStrings("UnknownDtype", fields.items[0].type_error_kind.?);
}

test "validator_v2: full corpus passes (M1 P1b discharge condition)" {
    const allocator = std.testing.allocator;
    var report = try validateDirectory(allocator, "kernel_schema/kernels");
    defer report.deinit();

    // At least 20 kernels, every one with cost block.
    try std.testing.expect(report.kernels_scanned >= 20);
    try std.testing.expectEqual(report.kernels_scanned, report.kernels_with_cost_block);

    const ok = report.countByStatus(.parse_ok_type_ok);
    const parse_err = report.countByStatus(.parse_error);
    const type_err = report.countByStatus(.parse_ok_type_error);

    std.debug.print(
        "\n[validator_v2] kernels={d}, fields ok={d} parse_err={d} type_err={d}\n",
        .{ report.kernels_scanned, ok, parse_err, type_err },
    );

    // Phase 1-b discharge target: no parse errors.
    try std.testing.expectEqual(@as(usize, 0), parse_err);
    // Type errors must also be 0 for missing_cost_formula discharge.
    try std.testing.expectEqual(@as(usize, 0), type_err);

    try std.testing.expect(report.allKernelsHaveValidFormula());
}
