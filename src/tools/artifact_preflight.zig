const std = @import("std");

const MAX_PATTERNS = 8;
const MAX_NOTES = 8;
const MAX_FILE_BYTES = 16 * 1024 * 1024;

pub const ArtifactFormat = enum {
    mlir_text,
    onnx_binary,
    unknown,
};

pub const Finding = enum {
    none,
    topk_sorted_false,
    topk_sorted_false_then_gather,
};

pub const Level = enum {
    green,
    amber,
    red,
};

const OpCounts = struct {
    onnx_topk: usize,
    onnx_gather_elements: usize,
    onnx_scatter_elements: usize,
};

pub const ArtifactInventory = struct {
    path: []const u8,
    format: ArtifactFormat,
    level: Level,
    finding: Finding,
    op_counts: OpCounts,
    detected_patterns: []const []const u8,
    topk_nodes: usize,
    topk_sorted_false_nodes: usize,
    gather_elements_nodes: usize,
    scatter_elements_nodes: usize,
    topk_sorted_false_then_gather: bool,
    summary: []const u8,
    notes: []const []const u8,
    pub fn deinit(self: ArtifactInventory, alloc: std.mem.Allocator) void {
        alloc.free(self.detected_patterns);
        for (self.notes) |note| alloc.free(note);
        alloc.free(self.notes);
        alloc.free(self.summary);
    }
};

const InventoryScratch = struct {
    patterns: [MAX_PATTERNS][]const u8 = undefined,
    patterns_len: usize = 0,
    notes: [MAX_NOTES][]const u8 = undefined,
    notes_len: usize = 0,

    fn addPattern(self: *InventoryScratch, value: []const u8) void {
        for (self.patterns[0..self.patterns_len]) |existing| {
            if (std.mem.eql(u8, existing, value)) return;
        }
        if (self.patterns_len < self.patterns.len) {
            self.patterns[self.patterns_len] = value;
            self.patterns_len += 1;
        }
    }

    fn addNote(self: *InventoryScratch, alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
        if (self.notes_len >= self.notes.len) return;
        self.notes[self.notes_len] = try std.fmt.allocPrint(alloc, fmt, args);
        self.notes_len += 1;
    }
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\artifact-preflight - bounded Zig-owned artifact inventory for importer/front-door triage
        \\
        \\Usage:
        \\  artifact-preflight [--json] <artifact.mlir>
        \\
        \\Examples:
        \\  zig build artifact-preflight -- experiments/11_torch_export_verify/topk_variants/topk_k8_sorted_false.mlir
        \\  zig build artifact-preflight -- --json experiments/11_torch_export_verify/topk_variants/topk_k8_then_gather.mlir
        \\
    , .{}) catch {};
}

fn artifactFormat(path: []const u8) ArtifactFormat {
    if (std.mem.endsWith(u8, path, ".mlir")) return .mlir_text;
    if (std.mem.endsWith(u8, path, ".onnx")) return .onnx_binary;
    return .unknown;
}

fn countOccurrences(haystack: []const u8, needle: []const u8) usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |found| {
        count += 1;
        pos = found + needle.len;
    }
    return count;
}

fn countTopkSortedFalse(text: []const u8) struct { topk: usize, sorted_false: usize } {
    var topk: usize = 0;
    var sorted_false: usize = 0;

    var iter = std.mem.splitScalar(u8, text, '\n');
    while (iter.next()) |line| {
        if (std.mem.indexOf(u8, line, "torch.operator \"onnx.TopK\"") != null) {
            topk += 1;
            if (std.mem.indexOf(u8, line, "torch.onnx.sorted = 0") != null) {
                sorted_false += 1;
            }
        }
    }

    return .{ .topk = topk, .sorted_false = sorted_false };
}

fn levelForFinding(finding: Finding) Level {
    return switch (finding) {
        .none => .green,
        .topk_sorted_false => .amber,
        .topk_sorted_false_then_gather => .red,
    };
}

fn inventoryMlirText(alloc: std.mem.Allocator, path: []const u8) !ArtifactInventory {
    const text = try std.fs.cwd().readFileAlloc(alloc, path, MAX_FILE_BYTES);
    defer alloc.free(text);

    var scratch = InventoryScratch{};

    const topk_info = countTopkSortedFalse(text);
    const gather_nodes = countOccurrences(text, "torch.operator \"onnx.GatherElements\"");
    const scatter_nodes = countOccurrences(text, "torch.operator \"onnx.ScatterElements\"");

    if (topk_info.topk > 0) scratch.addPattern("topk");
    if (topk_info.sorted_false > 0) scratch.addPattern("sorted_false");
    if (gather_nodes > 0) scratch.addPattern("gather");
    if (scatter_nodes > 0) scratch.addPattern("scatter");

    if (topk_info.sorted_false > 0) {
        try scratch.addNote(alloc, "found {d} TopK node(s) with sorted=0", .{topk_info.sorted_false});
    }
    if (gather_nodes > 0) {
        try scratch.addNote(alloc, "found {d} GatherElements node(s)", .{gather_nodes});
    }
    if (scatter_nodes > 0) {
        try scratch.addNote(alloc, "found {d} ScatterElements node(s)", .{scatter_nodes});
    }

    const topk_sorted_false_then_gather = topk_info.sorted_false > 0 and gather_nodes > 0;
    if (topk_sorted_false_then_gather) {
        try scratch.addNote(alloc, "artifact contains TopK(sorted=0) together with GatherElements", .{});
    }

    const finding: Finding = if (topk_sorted_false_then_gather)
        .topk_sorted_false_then_gather
    else if (topk_info.sorted_false > 0)
        .topk_sorted_false
    else
        .none;

    const summary = try std.fmt.allocPrint(
        alloc,
        "MLIR inventory: TopK={d}, TopK(sorted=0)={d}, GatherElements={d}, ScatterElements={d}.",
        .{ topk_info.topk, topk_info.sorted_false, gather_nodes, scatter_nodes },
    );

    const detected_patterns = try alloc.alloc([]const u8, scratch.patterns_len);
    for (scratch.patterns[0..scratch.patterns_len], 0..) |pattern, idx| {
        detected_patterns[idx] = pattern;
    }

    const notes = try alloc.alloc([]const u8, scratch.notes_len);
    for (scratch.notes[0..scratch.notes_len], 0..) |note, idx| {
        notes[idx] = note;
    }

    return .{
        .path = path,
        .format = .mlir_text,
        .level = levelForFinding(finding),
        .finding = finding,
        .op_counts = .{
            .onnx_topk = topk_info.topk,
            .onnx_gather_elements = gather_nodes,
            .onnx_scatter_elements = scatter_nodes,
        },
        .detected_patterns = detected_patterns,
        .topk_nodes = topk_info.topk,
        .topk_sorted_false_nodes = topk_info.sorted_false,
        .gather_elements_nodes = gather_nodes,
        .scatter_elements_nodes = scatter_nodes,
        .topk_sorted_false_then_gather = topk_sorted_false_then_gather,
        .summary = summary,
        .notes = notes,
    };
}

pub fn inventoryArtifact(alloc: std.mem.Allocator, path: []const u8) !ArtifactInventory {
    return switch (artifactFormat(path)) {
        .mlir_text => inventoryMlirText(alloc, path),
        .onnx_binary => error.UnsupportedArtifactFormat,
        .unknown => error.UnsupportedArtifactFormat,
    };
}

fn printHuman(inv: ArtifactInventory) !void {
    const stdout = std.fs.File.stdout().deprecatedWriter();

    try stdout.print("{s}\n", .{inv.summary});
    try stdout.print("level: {s}\n", .{@tagName(inv.level)});
    try stdout.print("finding: {s}\n", .{@tagName(inv.finding)});

    if (inv.detected_patterns.len > 0) {
        try stdout.writeAll("patterns:");
        for (inv.detected_patterns, 0..) |pattern, idx| {
            if (idx == 0) {
                try stdout.print(" {s}", .{pattern});
            } else {
                try stdout.print(", {s}", .{pattern});
            }
        }
        try stdout.writeAll("\n");
    }

    for (inv.notes) |note| {
        try stdout.print("note: {s}\n", .{note});
    }
}

fn printJson(inv: ArtifactInventory) !void {
    const stdout = std.fs.File.stdout().deprecatedWriter();

    try stdout.writeAll("{\n");
    try stdout.print("  \"path\": \"{s}\",\n", .{inv.path});
    try stdout.print("  \"format\": \"{s}\",\n", .{@tagName(inv.format)});
    try stdout.print("  \"level\": \"{s}\",\n", .{@tagName(inv.level)});
    try stdout.print("  \"finding\": \"{s}\",\n", .{@tagName(inv.finding)});
    try stdout.print(
        "  \"op_counts\": {{\"onnx_topk\": {d}, \"onnx_gather_elements\": {d}, \"onnx_scatter_elements\": {d}}},\n",
        .{ inv.op_counts.onnx_topk, inv.op_counts.onnx_gather_elements, inv.op_counts.onnx_scatter_elements },
    );
    try stdout.writeAll("  \"detected_patterns\": [");
    for (inv.detected_patterns, 0..) |pattern, idx| {
        if (idx != 0) try stdout.writeAll(", ");
        try stdout.print("\"{s}\"", .{pattern});
    }
    try stdout.writeAll("],\n");
    try stdout.print("  \"topk_nodes\": {d},\n", .{inv.topk_nodes});
    try stdout.print("  \"topk_sorted_false_nodes\": {d},\n", .{inv.topk_sorted_false_nodes});
    try stdout.print("  \"gather_elements_nodes\": {d},\n", .{inv.gather_elements_nodes});
    try stdout.print("  \"scatter_elements_nodes\": {d},\n", .{inv.scatter_elements_nodes});
    try stdout.print(
        "  \"topk_sorted_false_then_gather\": {s},\n",
        .{if (inv.topk_sorted_false_then_gather) "true" else "false"},
    );
    try stdout.print("  \"summary\": \"{s}\",\n", .{inv.summary});
    try stdout.writeAll("  \"notes\": [");
    for (inv.notes, 0..) |note, idx| {
        if (idx != 0) try stdout.writeAll(", ");
        try stdout.print("\"{s}\"", .{note});
    }
    try stdout.writeAll("]\n}\n");
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var args = try std.process.argsWithAllocator(alloc);
    defer args.deinit();
    _ = args.next();

    var emit_json = false;
    var artifact_path: ?[]const u8 = null;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            printHelp();
            return;
        }
        if (std.mem.eql(u8, arg, "--json")) {
            emit_json = true;
            continue;
        }
        if (std.mem.startsWith(u8, arg, "-")) {
            std.debug.print("artifact-preflight: unknown flag: {s}\n", .{arg});
            return error.InvalidArguments;
        }
        artifact_path = arg;
    }

    if (artifact_path == null) {
        printHelp();
        return error.InvalidArguments;
    }

    const inv = try inventoryArtifact(alloc, artifact_path.?);
    if (emit_json) {
        try printJson(inv);
        return;
    }

    try printHuman(inv);
}

test "artifact preflight sees topk sorted false as amber" {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();

    const inv = try inventoryArtifact(
        arena.allocator(),
        "../11_torch_export_verify/topk_variants/topk_k8_sorted_false.mlir",
    );

    try std.testing.expectEqual(Level.amber, inv.level);
    try std.testing.expectEqual(Finding.topk_sorted_false, inv.finding);
    try std.testing.expectEqual(@as(usize, 1), inv.topk_nodes);
    try std.testing.expectEqual(@as(usize, 1), inv.topk_sorted_false_nodes);
    try std.testing.expectEqual(@as(usize, 0), inv.gather_elements_nodes);
    try std.testing.expectEqual(@as(usize, 0), inv.scatter_elements_nodes);
    try std.testing.expect(!inv.topk_sorted_false_then_gather);
}

test "artifact preflight sees topk sorted false plus gather as red" {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();

    const inv = try inventoryArtifact(
        arena.allocator(),
        "../11_torch_export_verify/topk_variants/topk_k8_then_gather.mlir",
    );

    try std.testing.expectEqual(Level.red, inv.level);
    try std.testing.expectEqual(Finding.topk_sorted_false_then_gather, inv.finding);
    try std.testing.expectEqual(@as(usize, 1), inv.topk_nodes);
    try std.testing.expectEqual(@as(usize, 1), inv.topk_sorted_false_nodes);
    try std.testing.expectEqual(@as(usize, 1), inv.gather_elements_nodes);
    try std.testing.expectEqual(@as(usize, 0), inv.scatter_elements_nodes);
    try std.testing.expect(inv.topk_sorted_false_then_gather);
}

test "artifact preflight sees router frontier composition" {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();

    const inv = try inventoryArtifact(
        arena.allocator(),
        "../11_torch_export_verify/noaux_tc_minimal/router.mlir",
    );

    try std.testing.expectEqual(Level.red, inv.level);
    try std.testing.expectEqual(Finding.topk_sorted_false_then_gather, inv.finding);
    try std.testing.expectEqual(@as(usize, 3), inv.topk_nodes);
    try std.testing.expectEqual(@as(usize, 2), inv.topk_sorted_false_nodes);
    try std.testing.expectEqual(@as(usize, 1), inv.gather_elements_nodes);
    try std.testing.expectEqual(@as(usize, 1), inv.scatter_elements_nodes);
    try std.testing.expect(inv.topk_sorted_false_then_gather);
}
