const std = @import("std");
const registry_mod = @import("kernel_registry");

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\kernel-registry-summary - bounded Zig-owned kernel registry digest
        \\
        \\Usage:
        \\  kernel-registry-summary
        \\
        \\Purpose:
        \\  Load the embedded kernel JSON family, classify each descriptor into
        \\  a typed entry, and print a deterministic digest over:
        \\    - math types
        \\    - platform support
        \\    - dense backbone / MoE bridge / platform accelerant coverage
        \\
    , .{}) catch {};
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const args = try std.process.argsAlloc(allocator);
    if (args.len > 1) {
        if (std.mem.eql(u8, args[1], "--help")) {
            printHelp();
            return;
        }
        return error.UnexpectedArgument;
    }

    var registry = try registry_mod.loadBundled(allocator);
    defer registry.deinit();

    const digest = registry.digest();
    const stdout = std.fs.File.stdout().deprecatedWriter();

    try stdout.print("Kernel registry digest\n", .{});
    try stdout.print("  total kernels: {d}\n", .{digest.total_kernels});
    try stdout.print(
        "  math types: contraction={d}, reduction={d}, pointwise={d}, permutation={d}, datadep={d}, fused={d}, unknown={d}\n",
        .{
            digest.contraction,
            digest.reduction,
            digest.pointwise,
            digest.permutation,
            digest.datadep,
            digest.fused,
            digest.unknown,
        },
    );
    try stdout.print(
        "  platforms: metal={d}, cuda={d}, cpu={d}, ane={d}, vulkan={d}\n",
        .{
            digest.metal_support,
            digest.cuda_support,
            digest.cpu_support,
            digest.ane_support,
            digest.vulkan_support,
        },
    );
    try stdout.print(
        "  roles: dense_backbone={d}, moe_bridge={d}, platform_accelerant={d}, frontier_architecture={d}, distributed_primitive={d}\n",
        .{
            digest.dense_backbone,
            digest.moe_bridge,
            digest.platform_accelerant,
            digest.frontier_architecture,
            digest.distributed_primitive,
        },
    );

    try stdout.writeAll("\nSelected entries:\n");
    for ([_][]const u8{ "gemm", "flash_attention", "topk", "scatter_gather", "simdgroup_gemm_async", "ane_gemm" }) |name| {
        const entry = registry.findByName(name) orelse continue;
        try stdout.print(
            "  {s:22} type={s:11} metal={any} cuda={any} cpu={any} dense={any} moe={any} accel={any} frontier={any} source={s}\n",
            .{
                entry.name,
                @tagName(entry.math_type),
                entry.platforms.metal,
                entry.platforms.cuda,
                entry.platforms.cpu,
                entry.roles.dense_backbone,
                entry.roles.moe_bridge,
                entry.roles.platform_accelerant,
                entry.roles.frontier_architecture,
                entry.source_path,
            },
        );
    }
}
