// formula_preflight.zig — M1 Phase 1-a observation tool.
//
// Walks `kernel_schema/kernels/*.json`, extracts every `"flops"` and
// `"memory"` field under `"cost": { ... }`, tries `FormulaExpr.parse()`
// on each, and reports coverage. Observation plane only — does not
// mint support or influence control flow.
//
// Usage:
//   zig build formula-preflight           # summary
//   zig build formula-preflight -- --verbose  # per-formula status
//   zig build formula-preflight -- --fail-on-drop  # exit 2 if any formula unparseable
//
// Retires when `contract_validator_v2` (M1 Phase 1-b) absorbs this as
// part of obligation-emitting validation.

const std = @import("std");
const bundle = @import("formula_bundle");
const fx = bundle.formula_expr;

const Status = enum { ok, parse_error };

const FormulaHit = struct {
    kernel: []u8,
    field: []u8, // "flops" | "memory" | ... (duped from JSON)
    formula: []u8,
    status: Status,
};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    var verbose = false;
    var fail_on_drop = false;
    var directory: []const u8 = "kernel_schema/kernels";
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--verbose") or std.mem.eql(u8, a, "-v")) {
            verbose = true;
        } else if (std.mem.eql(u8, a, "--fail-on-drop")) {
            fail_on_drop = true;
        } else if (std.mem.eql(u8, a, "--dir") and i + 1 < args.len) {
            i += 1;
            directory = args[i];
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try printHelp();
            return;
        }
    }

    var hits = std.ArrayList(FormulaHit){};
    defer {
        for (hits.items) |h| {
            allocator.free(h.kernel);
            allocator.free(h.field);
            allocator.free(h.formula);
        }
        hits.deinit(allocator);
    }

    try scanDirectory(allocator, directory, &hits);

    var parses: usize = 0;
    var errors: usize = 0;
    for (hits.items) |h| switch (h.status) {
        .ok => parses += 1,
        .parse_error => errors += 1,
    };

    const stdout = std.fs.File.stdout();
    const w = stdout.deprecatedWriter();
    try w.print("\n== formula-preflight (M1 Phase 1-a) ==\n", .{});
    try w.print("scanned dir: {s}\n", .{directory});
    try w.print("formulas total:    {d}\n", .{hits.items.len});
    try w.print("  parses:          {d}\n", .{parses});
    try w.print("  parse_error:     {d}\n", .{errors});
    if (hits.items.len > 0) {
        const pct = (parses * 100) / hits.items.len;
        try w.print("  coverage:        {d}%\n\n", .{pct});
    } else {
        try w.print("  coverage:        (no formulas found)\n\n", .{});
    }

    if (verbose or errors > 0) {
        try w.print("-- per-formula status --\n", .{});
        for (hits.items) |h| {
            const tag = switch (h.status) {
                .ok => "OK  ",
                .parse_error => "FAIL",
            };
            try w.print(
                "  [{s}] {s}.{s}: {s}\n",
                .{ tag, h.kernel, h.field, h.formula },
            );
        }
        try w.print("\n", .{});
    }

    if (fail_on_drop and errors > 0) {
        try w.print("fail-on-drop: {d} formula(s) did not parse\n", .{errors});
        std.process.exit(2);
    }
}

fn printHelp() !void {
    const stdout = std.fs.File.stdout();
    const w = stdout.deprecatedWriter();
    try w.print(
        \\formula-preflight — scan kernel JSONs and parse every formula.
        \\
        \\Usage:
        \\  formula-preflight [--dir <path>] [--verbose] [--fail-on-drop]
        \\
        \\Options:
        \\  --dir <path>       Directory of kernel JSONs (default kernel_schema/kernels)
        \\  --verbose, -v      Print per-formula pass/fail rows
        \\  --fail-on-drop     Exit 2 if any formula fails to parse
        \\  -h, --help         Show this message
        \\
        \\Observation plane only. See plan v4.2 Part I Plane 4.
        \\
    , .{});
}

fn scanDirectory(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    hits: *std.ArrayList(FormulaHit),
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

        const kernel_name = std.fs.path.stem(entry.name);
        try extractFormulas(allocator, kernel_name, content, hits);
    }
}

/// Walk `content` as JSON; find the top-level `cost` object; emit a
/// FormulaHit for every scalar string value in it (flops / memory /
/// scratch_bytes_formula / peak_bytes_formula / etc.). This handles
/// nested objects (e.g. `metal_notes.flops`) correctly because it
/// ONLY descends into the `cost` block.
fn extractFormulas(
    allocator: std.mem.Allocator,
    kernel_name: []const u8,
    content: []const u8,
    hits: *std.ArrayList(FormulaHit),
) !void {
    var parsed = std.json.parseFromSlice(
        std.json.Value,
        allocator,
        content,
        .{ .allocate = .alloc_always },
    ) catch return; // malformed JSON: skip file silently
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) return;
    const cost = root.object.get("cost") orelse return;
    if (cost != .object) return;

    // Only treat whitelisted keys as formulas. `note`, `backward_flops`
    // (free-form prose like "~8-12x forward"), `vs_gemm_json` etc.
    // are descriptive and not formulas.
    const formula_keys = [_][]const u8{
        "flops",
        "memory",
        "scratch_bytes",
        "scratch_bytes_formula",
        "peak_bytes",
        "peak_bytes_formula",
        "flops_formula",
        "memory_formula",
        // Range-valued formulas (坏味道 4 fix, 2026-04-17).
        "flops_lower_bound_formula",
        "flops_upper_bound_formula",
        "memory_lower_bound_formula",
        "memory_upper_bound_formula",
    };

    var it = cost.object.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .string) continue;
        const label = kv.key_ptr.*;
        var whitelisted = false;
        for (formula_keys) |fk| {
            if (std.mem.eql(u8, label, fk)) {
                whitelisted = true;
                break;
            }
        }
        if (!whitelisted) continue;
        const value = kv.value_ptr.string;

        const formula_copy = try allocator.dupe(u8, value);
        const status: Status = blk: {
            var f = fx.parse(allocator, formula_copy) catch {
                break :blk .parse_error;
            };
            f.deinit();
            break :blk .ok;
        };
        try hits.append(allocator, .{
            .kernel = try allocator.dupe(u8, kernel_name),
            .field = try allocator.dupe(u8, label),
            .formula = formula_copy,
            .status = status,
        });
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "extractFormulas: pulls flops + memory out of a minimal JSON" {
    const allocator = std.testing.allocator;
    const json =
        \\{
        \\  "name": "foo",
        \\  "cost": {
        \\    "flops": "2*m*n*k",
        \\    "memory": "(m*k + k*n + m*n) * dtype_bytes"
        \\  },
        \\  "metal_notes": {
        \\    "flops": "not a real formula, should be skipped"
        \\  }
        \\}
    ;
    var hits = std.ArrayList(FormulaHit){};
    defer {
        for (hits.items) |h| {
            allocator.free(h.kernel);
            allocator.free(h.field);
            allocator.free(h.formula);
        }
        hits.deinit(allocator);
    }
    try extractFormulas(allocator, "foo", json, &hits);
    // Expect exactly the 2 cost.* fields; metal_notes.flops skipped.
    try std.testing.expectEqual(@as(usize, 2), hits.items.len);
    for (hits.items) |h| {
        try std.testing.expectEqual(Status.ok, h.status);
    }
}

test "extractFormulas: records parse_error for broken formula" {
    const allocator = std.testing.allocator;
    const json =
        \\{
        \\  "cost": {
        \\    "flops": "this is not a formula)"
        \\  }
        \\}
    ;
    var hits = std.ArrayList(FormulaHit){};
    defer {
        for (hits.items) |h| {
            allocator.free(h.kernel);
            allocator.free(h.field);
            allocator.free(h.formula);
        }
        hits.deinit(allocator);
    }
    try extractFormulas(allocator, "bad", json, &hits);
    try std.testing.expectEqual(@as(usize, 1), hits.items.len);
    try std.testing.expectEqual(Status.parse_error, hits.items[0].status);
}
