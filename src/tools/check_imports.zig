// check_imports.zig — architectural discipline guard.
//
// Fails with a non-zero exit code if:
//   - any .zig file under src/retrieval/ contains @import("..engine..")
//   - any .zig file under src/engine/   contains @import("..retrieval..")
//
// Why: retrieval is pure data structures (chunker, bm25, vector_store).
// Engine is llama.cpp wrapping. The two MUST remain independent so we can
// optimize batching and kernels without disturbing retrieval, and extract
// retrieval as a standalone package later without digging through leaking
// headers. Composition happens in modes/rag.zig and only there.
//
// Implementation: single-pass scan of files ending in .zig, line-by-line
// grep for forbidden import substrings. Prints each violation with
// file:line so editors can jump to them.

const std = @import("std");

const Rule = struct {
    dir: []const u8,
    forbidden_substr: []const u8,
    /// Imports that look like they violate the rule but don't — e.g. a file
    /// in engine/ allowed to reference `retrieval_evidence.zig` in
    /// scheduler/. None at present, kept for future flex.
    exceptions: []const []const u8,
};

const rules = [_]Rule{
    .{
        .dir = "src/retrieval",
        .forbidden_substr = "engine",
        .exceptions = &.{},
    },
    .{
        .dir = "src/engine",
        .forbidden_substr = "retrieval",
        .exceptions = &.{},
    },
};

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var violations: usize = 0;

    for (rules) |rule| {
        var dir = std.fs.cwd().openDir(rule.dir, .{ .iterate = true }) catch |e| switch (e) {
            error.FileNotFound => {
                std.debug.print("[check-imports] WARN: {s} does not exist; skipping\n", .{rule.dir});
                continue;
            },
            else => return e,
        };
        defer dir.close();

        var walker = try dir.walk(alloc);
        defer walker.deinit();

        while (try walker.next()) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.path, ".zig")) continue;

            const file = dir.openFile(entry.path, .{}) catch continue;
            defer file.close();
            const content = try file.readToEndAlloc(alloc, 1 << 24);
            defer alloc.free(content);

            var line_it = std.mem.splitScalar(u8, content, '\n');
            var line_no: usize = 0;
            while (line_it.next()) |line| {
                line_no += 1;
                // Only inspect lines that actually call @import.
                if (std.mem.indexOf(u8, line, "@import") == null) continue;
                if (std.mem.indexOf(u8, line, rule.forbidden_substr) == null) continue;
                // Skip comments (very cheap check — any // before @import).
                const ipos = std.mem.indexOf(u8, line, "@import").?;
                if (std.mem.indexOf(u8, line[0..ipos], "//")) |_| continue;

                var excused = false;
                for (rule.exceptions) |ex| {
                    if (std.mem.indexOf(u8, line, ex) != null) {
                        excused = true;
                        break;
                    }
                }
                if (excused) continue;

                violations += 1;
                std.debug.print(
                    "{s}/{s}:{d}: VIOLATION — {s}/* forbids @import(\"...{s}...\"): {s}\n",
                    .{ rule.dir, entry.path, line_no, rule.dir, rule.forbidden_substr, std.mem.trim(u8, line, " \t") },
                );
            }
        }
    }

    if (violations > 0) {
        std.debug.print("[check-imports] {d} violation(s). Layering rule broken.\n", .{violations});
        std.process.exit(1);
    }
    std.debug.print("[check-imports] OK — retrieval/ and engine/ remain independent.\n", .{});
}
