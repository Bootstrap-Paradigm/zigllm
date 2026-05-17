// bench_main.zig — unified zigllm-bench dispatcher (API_DESIGN.md Stage 2).
//
// Presents a single CLI surface for the seven kernel/serving micro-benches:
//
//   concurrent     — two-queue overlap physics (native, in-process)
//   kernel         — algebra-selftest (MFA GEMM + attn + rms_norm)
//   prefix-cache   — seq_cp reuse win on RAG-style doc reuse
//   rag            — full RAG stage breakdown
//   cascade        — small-draft + big-verify cascade
//   dit            — DiT transformer block compose
//   http-cache     — curl-driven HTTP prefix cache e2e
//   http-grammar   — curl-driven auto-grammar JSON detection e2e
//   http-formal    — 5 formal output modes (yaml/regex/markdown/python/bash) e2e
//   http-formal-ext — 4 additional formal modes (html/toml/ini/csv) e2e
//   http-grammar-cache — grammar compile cache (cold vs warm)
//   http-edges     — stream=false edge cases
//   http-stress    — concurrent mixed-workload stress test
//   http-sustained — sustained-load endurance (500 sequential requests)
//   http-leak      — memory-leak detector (1000 requests, RSS slope check)
//   continuous-batching — prove in-flight batching scales throughput with N
//   signature-dispatch — Wave 8.3: shape vs signature hash dispatch latency (JSON recommendation)
//   http-metrics   — /metrics/grammar_cache + /metrics/serve_summary smoke
//   http-prom      — /metrics/prom Prometheus text exposition smoke
//   http-model-compat  — smoke each supported .gguf model through serve
//   http-chat-template — verify per-model chat template is applied correctly
//   http-prompt-edges  — n_ctx boundary + malformed-request edge cases
//   regression     — run every HTTP regression test, report pass/fail
//
// Design note: `concurrent` is a native subcommand (in-process, shares the
// bench_common scaffold). The remaining subcommands shell out to the existing
// standalone binaries or scripts — preserving their setup code and letting
// this file act as the single CLI entry point users remember. This follows
// the "boring unification" principle: one API surface, zero risk.
//
// The user never needs to remember six binaries — `zigllm-bench <sub>` works.

const std = @import("std");
const common = @import("bench_common");
const bench_concurrent = @import("bench_concurrent");

fn printHelp() void {
    common.writeFmt(
        \\usage: zigllm-bench <subcommand> [args]
        \\
        \\subcommands:
        \\  concurrent     two-queue overlap (native; Phase 3 physics ceiling)
        \\  kernel         algebra-selftest (MFA GEMM + attn + rms_norm)
        \\  prefix-cache   seq_cp reuse win (Phase 5 RAG)
        \\  rag            end-to-end RAG stage breakdown (Phase 6)
        \\  cascade        small-draft + big-verify cascade (Phase 6 P0)
        \\  dit            DiT transformer block compose (Phase 6 P3)
        \\  http-cache         HTTP prefix cache curl bench (auto-register path)
        \\  http-grammar       HTTP auto-grammar JSON-intent detection curl bench
        \\  http-formal        5 formal output modes (yaml/regex/markdown/python/bash)
        \\  http-formal-ext    4 additional formal modes (html/toml/ini/csv)
        \\  http-grammar-cache grammar compile cache (cold vs warm)
        \\  http-edges         stream=false edge cases (short, maxtok, escapes, ...)
        \\  http-stress        concurrent mixed-workload stress test
        \\  http-sustained     sustained-load endurance (500 sequential requests, RSS+latency)
        \\  http-leak          memory-leak detector (1000 requests, RSS slope check)
        \\  continuous-batching prove in-flight batching scales throughput with N (1/2/4/8)
        \\  algebra-kernels    sweep all vtable-registered kernels (gemm/attention/rms_norm + model plan)
        \\  algebra-phase2     Phase 2 probe: MFA RMSNorm fires per token, reports L2 delta
        \\  signature-dispatch Wave 8.3: shape (StringHashMap) vs signature (u64 hash + SoA walk) dispatch latency
        \\  signature-dispatch-v2 Wave 8.3-v2: multi-dim sweep (N × pattern × cache × variant), V2a/V2b variants
        \\  http-metrics       /metrics/grammar_cache + /metrics/serve_summary smoke
        \\  http-prom          /metrics/prom Prometheus text exposition smoke
        \\  http-model-compat  smoke each supported .gguf model through serve
        \\  http-chat-template verify per-model chat template applies correctly
        \\                     (cross-model leak check across Qwen + SmolLM)
        \\  http-prompt-edges  n_ctx boundary + malformed-request edge cases
        \\  regression         run every HTTP regression test, report pass/fail
        \\
        \\examples:
        \\  zigllm-bench concurrent --m 2048 --iters 80
        \\  zigllm-bench kernel --plan
        \\  zigllm-bench prefix-cache --doc-tokens 400 --query-tokens 40
        \\  zigllm-bench http-cache
        \\  zigllm-bench http-grammar
        \\
        \\pass --help to any subcommand for its flags.
        \\
    , .{});
}

/// Exec a child binary (path is looked up relative to zig-out/bin/) and
/// forward this process's stdout/stderr. Replaces the current process.
fn execBench(
    alloc: std.mem.Allocator,
    bin_name: []const u8,
    forwarded: []const []const u8,
) !noreturn {
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(alloc);

    // Build the path: ./zig-out/bin/<bin>. If we're invoked via PATH, this
    // resolves relative to cwd which is the repo root for our scripts.
    const exe_path = try std.fmt.allocPrint(alloc, "./zig-out/bin/{s}", .{bin_name});
    defer alloc.free(exe_path);

    try argv.append(alloc, exe_path);
    for (forwarded) |a| try argv.append(alloc, a);

    var child = std.process.Child.init(argv.items, alloc);
    child.stdin_behavior = .Inherit;
    child.stdout_behavior = .Inherit;
    child.stderr_behavior = .Inherit;
    const term = try child.spawnAndWait();
    switch (term) {
        .Exited => |code| std.process.exit(code),
        else => std.process.exit(1),
    }
}

/// Exec a bash script under scripts/.
fn execScript(
    alloc: std.mem.Allocator,
    script_name: []const u8,
    forwarded: []const []const u8,
) !noreturn {
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(alloc);

    const path = try std.fmt.allocPrint(alloc, "scripts/{s}", .{script_name});
    defer alloc.free(path);

    try argv.append(alloc, "bash");
    try argv.append(alloc, path);
    for (forwarded) |a| try argv.append(alloc, a);

    var child = std.process.Child.init(argv.items, alloc);
    child.stdin_behavior = .Inherit;
    child.stdout_behavior = .Inherit;
    child.stderr_behavior = .Inherit;
    const term = try child.spawnAndWait();
    switch (term) {
        .Exited => |code| std.process.exit(code),
        else => std.process.exit(1),
    }
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var arg_list: std.ArrayList([]const u8) = .empty;
    defer {
        for (arg_list.items) |a| alloc.free(a);
        arg_list.deinit(alloc);
    }
    var args_iter = std.process.args();
    while (args_iter.next()) |a| {
        const copy = try alloc.dupe(u8, a);
        try arg_list.append(alloc, copy);
    }

    if (arg_list.items.len < 2 or
        std.mem.eql(u8, arg_list.items[1], "-h") or
        std.mem.eql(u8, arg_list.items[1], "--help"))
    {
        printHelp();
        return;
    }

    const sub = arg_list.items[1];
    const rest = arg_list.items[2..];

    if (std.mem.eql(u8, sub, "concurrent")) {
        try bench_concurrent.run(rest);
    } else if (std.mem.eql(u8, sub, "kernel")) {
        try execBench(alloc, "algebra-selftest", rest);
    } else if (std.mem.eql(u8, sub, "prefix-cache")) {
        try execBench(alloc, "prefix-cache-bench", rest);
    } else if (std.mem.eql(u8, sub, "rag")) {
        try execBench(alloc, "rag-pipeline-bench", rest);
    } else if (std.mem.eql(u8, sub, "cascade")) {
        try execBench(alloc, "cascade-rag-bench", rest);
    } else if (std.mem.eql(u8, sub, "dit")) {
        try execBench(alloc, "dit-block-bench", rest);
    } else if (std.mem.eql(u8, sub, "http-cache")) {
        try execScript(alloc, "bench_http_prefix_cache.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-grammar")) {
        try execScript(alloc, "bench_http_auto_grammar.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-formal")) {
        try execScript(alloc, "bench_formal_modes.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-formal-ext")) {
        try execScript(alloc, "bench_formal_modes_ext.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-grammar-cache")) {
        try execScript(alloc, "bench_http_grammar_cache.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-edges")) {
        try execScript(alloc, "bench_stream_false_edges.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-stress")) {
        try execScript(alloc, "stress_http_concurrent.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-sustained")) {
        try execScript(alloc, "stress_sustained_load.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-leak")) {
        try execScript(alloc, "stress_leak_detect.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-metrics")) {
        try execScript(alloc, "bench_metrics_endpoints.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-prom")) {
        try execScript(alloc, "bench_prom_endpoint.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-model-compat")) {
        try execScript(alloc, "bench_model_compat.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-chat-template")) {
        try execScript(alloc, "bench_chat_template_cross_model.sh", rest);
    } else if (std.mem.eql(u8, sub, "http-prompt-edges")) {
        try execScript(alloc, "bench_prompt_length_edges.sh", rest);
    } else if (std.mem.eql(u8, sub, "algebra-kernels")) {
        try execScript(alloc, "bench_algebra_kernels.sh", rest);
    } else if (std.mem.eql(u8, sub, "algebra-phase2")) {
        try execScript(alloc, "bench_algebra_phase2.sh", rest);
    } else if (std.mem.eql(u8, sub, "signature-dispatch")) {
        // Wave 8.3: forward to the standalone signature-dispatch-bench binary.
        try execBench(alloc, "signature-dispatch-bench", rest);
    } else if (std.mem.eql(u8, sub, "signature-dispatch-v2")) {
        // Wave 8.3-v2: multi-dimensional sweep (N / pattern / cache / variant).
        try execBench(alloc, "signature-dispatch-v2-bench", rest);
    } else if (std.mem.eql(u8, sub, "http-tool-calls")) {
        try execScript(alloc, "bench_tool_calling.sh", rest);
    } else if (std.mem.eql(u8, sub, "continuous-batching")) {
        try execScript(alloc, "bench_continuous_batching.sh", rest);
    } else if (std.mem.eql(u8, sub, "examples")) {
        try execScript(alloc, "run_examples.sh", rest);
    } else if (std.mem.eql(u8, sub, "regression")) {
        try execScript(alloc, "regression_all.sh", rest);
    } else {
        common.writeFmt("unknown subcommand: '{s}'\n\n", .{sub});
        printHelp();
        std.process.exit(1);
    }
}
