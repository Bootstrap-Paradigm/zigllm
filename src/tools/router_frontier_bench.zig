const std = @import("std");
const router = @import("router_frontier");

const Args = struct {
    tokens: usize = 4096,
    experts: usize = 256,
    top_k: u32 = 8,
    iters: usize = 20,
    json: bool = false,
};

fn parseArgs() !Args {
    var args = Args{};
    var it = try std.process.argsWithAllocator(std.heap.page_allocator);
    defer it.deinit();

    _ = it.next(); // exe
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--json")) {
            args.json = true;
        } else if (std.mem.eql(u8, arg, "--tokens")) {
            args.tokens = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--experts")) {
            args.experts = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--topk")) {
            args.top_k = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--iters")) {
            args.iters = try std.fmt.parseInt(usize, it.next() orelse return error.MissingArgValue, 10);
        } else if (std.mem.eql(u8, arg, "--help")) {
            printHelp();
            std.process.exit(0);
        } else {
            return error.UnknownArgument;
        }
    }
    return args;
}

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\router-frontier-bench - bounded MoE router/topk/permute host seam benchmark
        \\
        \\Usage:
        \\  zig build router-frontier-bench -- [--tokens N] [--experts N] [--topk K] [--iters N] [--json]
        \\
        \\Defaults:
        \\  --tokens 4096 --experts 256 --topk 8 --iters 20
        \\
    , .{}) catch {};
}

fn fillDeterministicLogits(logits: []f32, tokens: usize, experts: usize) void {
    var prng = std.Random.DefaultPrng.init(0xdecafbad12345678);
    const random = prng.random();
    for (0..tokens) |token_idx| {
        for (0..experts) |expert_idx| {
            const base = random.float(f32) * 6.0 - 3.0;
            const token_bias = @as(f32, @floatFromInt((token_idx % 17))) * 0.01;
            const expert_bias = @as(f32, @floatFromInt((expert_idx % 13))) * 0.005;
            logits[token_idx * experts + expert_idx] = base + token_bias + expert_bias;
        }
    }
}

fn nowNs() i128 {
    return std.time.nanoTimestamp();
}

pub fn main() !void {
    const args = try parseArgs();
    var gpa_state = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa_state.deinit();
    const allocator = gpa_state.allocator();

    const config = router.Config{
        .lane = "deepseek_noaux_sorted_true",
        .top_k = args.top_k,
        .sorted = true,
        .uses_gather = true,
        .uses_scatter = true,
        .ordinary_import_ok = false,
        .historical_workaround_exists = true,
    };
    const shim = try router.HostShim.init(allocator, config);

    const total_logits = args.tokens * args.experts;
    const logits = try allocator.alloc(f32, total_logits);
    defer allocator.free(logits);
    fillDeterministicLogits(logits, args.tokens, args.experts);

    var runtime = try router.BoundedRuntime.init(allocator, config, args.tokens, args.experts);
    defer runtime.deinit();

    var build_ns_total_owned: i128 = 0;
    var dispatch_ns_total_owned: i128 = 0;
    var build_ns_total_reuse: i128 = 0;
    var dispatch_ns_total_reuse: i128 = 0;
    var select_only_ns_total_reuse: i128 = 0;
    var normalize_emit_ns_total_reuse: i128 = 0;
    var count_offset_ns_total_reuse: i128 = 0;
    var group_ns_total_reuse: i128 = 0;
    var max_entries_per_expert_peak: u32 = 0;
    var total_entries: usize = 0;
    const raw_len = args.tokens * args.top_k;
    const selected_experts_flat = try allocator.alloc(u32, raw_len);
    defer allocator.free(selected_experts_flat);
    const selected_logits_flat = try allocator.alloc(f32, raw_len);
    defer allocator.free(selected_logits_flat);

    for (0..args.iters) |_| {
        const t0_owned = nowNs();
        var plan = try shim.buildPermutationPlan(args.tokens, args.experts, logits);
        const t1_owned = nowNs();
        var arrays = try plan.toDispatchArrays(allocator);
        const t2_owned = nowNs();

        build_ns_total_owned += (t1_owned - t0_owned);
        dispatch_ns_total_owned += (t2_owned - t1_owned);
        total_entries = plan.totalEntries();
        const max_span = plan.maxEntriesPerExpert();
        if (max_span > max_entries_per_expert_peak) max_entries_per_expert_peak = max_span;

        arrays.deinit(allocator);
        plan.deinit(allocator);

        const t0_reuse = nowNs();
        const borrowed_plan = try runtime.buildPermutationPlan(args.tokens, args.experts, logits);
        const t1_reuse = nowNs();
        const borrowed_arrays = try runtime.buildDispatchArrays(borrowed_plan);
        const t2_reuse = nowNs();

        build_ns_total_reuse += (t1_reuse - t0_reuse);
        dispatch_ns_total_reuse += (t2_reuse - t1_reuse);
        _ = borrowed_arrays;
    }

    for (0..args.iters) |_| {
        const raw_entries = runtime.workspace.raw_entries[0..raw_len];
        const expert_counts = runtime.workspace.expert_counts[0..args.experts];
        const expert_offsets = runtime.workspace.expert_offsets[0 .. args.experts + 1];
        const cursor = runtime.workspace.cursor[0..args.experts];
        const grouped_entries = runtime.workspace.grouped_entries[0..raw_len];

        const t0_phase = nowNs();
        try router.selectCandidateRows(config, args.tokens, args.experts, logits, selected_experts_flat, selected_logits_flat);
        const t1_phase = nowNs();
        try router.normalizeAndWriteSelectedRows(args.tokens, args.top_k, selected_experts_flat, selected_logits_flat, raw_entries);
        const t2_phase = nowNs();
        try router.countAndPrefixExpertEntries(raw_entries, expert_counts, expert_offsets);
        const t3_phase = nowNs();
        try router.groupEntriesByExpert(raw_entries, expert_offsets, cursor, grouped_entries);
        const t4_phase = nowNs();

        select_only_ns_total_reuse += (t1_phase - t0_phase);
        normalize_emit_ns_total_reuse += (t2_phase - t1_phase);
        count_offset_ns_total_reuse += (t3_phase - t2_phase);
        group_ns_total_reuse += (t4_phase - t3_phase);
    }

    const build_avg_ms_owned = @as(f64, @floatFromInt(build_ns_total_owned)) / @as(f64, @floatFromInt(args.iters)) / 1_000_000.0;
    const dispatch_avg_ms_owned = @as(f64, @floatFromInt(dispatch_ns_total_owned)) / @as(f64, @floatFromInt(args.iters)) / 1_000_000.0;
    const build_avg_ms_reuse = @as(f64, @floatFromInt(build_ns_total_reuse)) / @as(f64, @floatFromInt(args.iters)) / 1_000_000.0;
    const dispatch_avg_ms_reuse = @as(f64, @floatFromInt(dispatch_ns_total_reuse)) / @as(f64, @floatFromInt(args.iters)) / 1_000_000.0;
    const select_only_avg_ms_reuse = @as(f64, @floatFromInt(select_only_ns_total_reuse)) / @as(f64, @floatFromInt(args.iters)) / 1_000_000.0;
    const normalize_emit_avg_ms_reuse = @as(f64, @floatFromInt(normalize_emit_ns_total_reuse)) / @as(f64, @floatFromInt(args.iters)) / 1_000_000.0;
    const count_offset_avg_ms_reuse = @as(f64, @floatFromInt(count_offset_ns_total_reuse)) / @as(f64, @floatFromInt(args.iters)) / 1_000_000.0;
    const group_avg_ms_reuse = @as(f64, @floatFromInt(group_ns_total_reuse)) / @as(f64, @floatFromInt(args.iters)) / 1_000_000.0;
    const routed_entries_per_iter = @as(f64, @floatFromInt(total_entries));
    const ns_per_entry_owned = @as(f64, @floatFromInt(build_ns_total_owned + dispatch_ns_total_owned)) /
        @as(f64, @floatFromInt(args.iters)) / routed_entries_per_iter;
    const ns_per_entry_reuse = @as(f64, @floatFromInt(build_ns_total_reuse + dispatch_ns_total_reuse)) /
        @as(f64, @floatFromInt(args.iters)) / routed_entries_per_iter;

    const stdout = std.fs.File.stdout().deprecatedWriter();
    if (args.json) {
        try stdout.writeAll("{\n");
        try stdout.print("  \"tokens\": {d},\n", .{args.tokens});
        try stdout.print("  \"experts\": {d},\n", .{args.experts});
        try stdout.print("  \"top_k\": {d},\n", .{args.top_k});
        try stdout.print("  \"iters\": {d},\n", .{args.iters});
        try stdout.print("  \"routed_entries_per_iter\": {d},\n", .{total_entries});
        try stdout.print("  \"build_avg_ms_owned\": {d:.6},\n", .{build_avg_ms_owned});
        try stdout.print("  \"dispatch_arrays_avg_ms_owned\": {d:.6},\n", .{dispatch_avg_ms_owned});
        try stdout.print("  \"end_to_end_ns_per_entry_owned\": {d:.3},\n", .{ns_per_entry_owned});
        try stdout.print("  \"build_avg_ms_reuse\": {d:.6},\n", .{build_avg_ms_reuse});
        try stdout.print("  \"dispatch_arrays_avg_ms_reuse\": {d:.6},\n", .{dispatch_avg_ms_reuse});
        try stdout.print("  \"select_only_avg_ms_reuse\": {d:.6},\n", .{select_only_avg_ms_reuse});
        try stdout.print("  \"normalize_emit_avg_ms_reuse\": {d:.6},\n", .{normalize_emit_avg_ms_reuse});
        try stdout.print("  \"count_offset_avg_ms_reuse\": {d:.6},\n", .{count_offset_avg_ms_reuse});
        try stdout.print("  \"group_by_expert_avg_ms_reuse\": {d:.6},\n", .{group_avg_ms_reuse});
        try stdout.print("  \"end_to_end_ns_per_entry_reuse\": {d:.3},\n", .{ns_per_entry_reuse});
        try stdout.print("  \"max_entries_per_expert_peak\": {d}\n", .{max_entries_per_expert_peak});
        try stdout.writeAll("}\n");
    } else {
        try stdout.print("router frontier bench\n", .{});
        try stdout.print("  shape: tokens={d} experts={d} topk={d} iters={d}\n", .{
            args.tokens, args.experts, args.top_k, args.iters,
        });
        try stdout.print("  routed entries / iter: {d}\n", .{total_entries});
        try stdout.print("  owned build avg:        {d:.3} ms\n", .{build_avg_ms_owned});
        try stdout.print("  owned dispatch avg:     {d:.3} ms\n", .{dispatch_avg_ms_owned});
        try stdout.print("  owned end-to-end:       {d:.2} ns / routed entry\n", .{ns_per_entry_owned});
        try stdout.print("  reuse build avg:        {d:.3} ms\n", .{build_avg_ms_reuse});
        try stdout.print("  reuse dispatch avg:     {d:.3} ms\n", .{dispatch_avg_ms_reuse});
        try stdout.print("  reuse select-only avg:  {d:.3} ms\n", .{select_only_avg_ms_reuse});
        try stdout.print("  reuse norm+emit avg:    {d:.3} ms\n", .{normalize_emit_avg_ms_reuse});
        try stdout.print("  reuse count+offset avg: {d:.3} ms\n", .{count_offset_avg_ms_reuse});
        try stdout.print("  reuse group avg:        {d:.3} ms\n", .{group_avg_ms_reuse});
        try stdout.print("  reuse end-to-end:       {d:.2} ns / routed entry\n", .{ns_per_entry_reuse});
        try stdout.print("  max expert load peak:   {d}\n", .{max_entries_per_expert_peak});
    }
}
