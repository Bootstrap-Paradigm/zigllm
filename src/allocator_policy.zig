const std = @import("std");
const builtin = @import("builtin");
const backend_routes = @import("backend_routes.zig");

pub const RootAllocatorTier = enum {
    debug_diagnostic,
    service_root,
};

pub fn rootAllocatorTierForMode(mode: backend_routes.RequestMode) RootAllocatorTier {
    return switch (mode) {
        .serve, .serve_embed => .service_root,
        else => .debug_diagnostic,
    };
}

pub fn serviceRootAllocator() std.mem.Allocator {
    return if (builtin.single_threaded)
        std.heap.c_allocator
    else
        std.heap.smp_allocator;
}

pub fn serviceRootAllocatorName() []const u8 {
    return if (builtin.single_threaded)
        "c_allocator"
    else
        "smp_allocator";
}

pub fn tierName(tier: RootAllocatorTier) []const u8 {
    return switch (tier) {
        .debug_diagnostic => "DebugAllocator",
        .service_root => serviceRootAllocatorName(),
    };
}

test "server modes use service root tier" {
    try std.testing.expectEqual(.service_root, rootAllocatorTierForMode(.serve));
    try std.testing.expectEqual(.service_root, rootAllocatorTierForMode(.serve_embed));
}

test "short-lived ggml modes stay on debug tier for now" {
    try std.testing.expectEqual(.debug_diagnostic, rootAllocatorTierForMode(.generate));
    try std.testing.expectEqual(.debug_diagnostic, rootAllocatorTierForMode(.interactive));
    try std.testing.expectEqual(.debug_diagnostic, rootAllocatorTierForMode(.agent));
    try std.testing.expectEqual(.debug_diagnostic, rootAllocatorTierForMode(.embed));
    try std.testing.expectEqual(.debug_diagnostic, rootAllocatorTierForMode(.infill));
    try std.testing.expectEqual(.debug_diagnostic, rootAllocatorTierForMode(.speculative));
}
