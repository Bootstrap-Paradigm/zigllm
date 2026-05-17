// spm_smoke.zig — Live SPM binding test.
//
// Runs `Processor.open` on an SPM .model file (e.g. BGE-M3's
// sentencepiece.bpe.model) and exercises encode/decode. This is the
// "it actually runs on a real model" smoke test for the F2 foundation.
//
// Usage:
//   zig build spm-smoke --   [path-to-spm.model]  "text to encode"
// Defaults to models/spm/sentencepiece.bpe.model + "Hello world".

const std = @import("std");
const sp = @import("sentencepiece");

pub fn main() !void {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const a = gpa.allocator();

    const argv = try std.process.argsAlloc(a);
    defer std.process.argsFree(a, argv);

    const model_path: [:0]const u8 = if (argv.len >= 2)
        try a.dupeZ(u8, argv[1])
    else
        try a.dupeZ(u8, "models/spm/sentencepiece.bpe.model");
    defer a.free(@constCast(model_path[0..model_path.len :0]));

    const text: []const u8 = if (argv.len >= 3) argv[2] else "Hello world, this is a SentencePiece F2 smoke test.";

    std.debug.print("[spm-smoke] model: {s}\n[spm-smoke] text:  {s}\n", .{ model_path, text });

    // Probe file existence first — SPM's error.LoadFailed is opaque about cause.
    std.fs.cwd().access(model_path, .{}) catch |probe_err| {
        std.debug.print("[spm-smoke] ❌ file not accessible: {s} ({})\n", .{ model_path, probe_err });
        std.debug.print("[spm-smoke]    Tip: pass an ABSOLUTE path. Relative paths are resolved from cwd.\n", .{});
        return probe_err;
    };

    var processor = sp.Processor.open(model_path) catch |err| {
        std.debug.print("[spm-smoke] ❌ SPM load failed: {}\n", .{err});
        return err;
    };
    defer processor.close();

    const vocab = processor.vocabSize();
    std.debug.print("[spm-smoke] vocab_size: {d}\n", .{vocab});

    const ids = try processor.encode(text, a);
    defer a.free(ids);
    std.debug.print("[spm-smoke] tokens ({d}):", .{ids.len});
    for (ids[0..@min(ids.len, 20)]) |id| std.debug.print(" {d}", .{id});
    if (ids.len > 20) std.debug.print(" ...", .{});
    std.debug.print("\n", .{});

    const decoded = try processor.decode(ids, a);
    defer a.free(decoded);
    std.debug.print("[spm-smoke] decoded: {s}\n", .{decoded});

    std.debug.print("[spm-smoke] OK\n", .{});
}
