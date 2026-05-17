const std = @import("std");
const root = @import("root");
const dc = @import("runtime/dispatch_consumer.zig");

const FallbackBackend = enum { ggml, mlx, algebra, iree };
const fallback_build_config = struct {
    pub const backend: FallbackBackend = .ggml;
};
const build_config = if (@hasDecl(root, "build_config")) root.build_config else fallback_build_config;

pub const BackendRoute = enum {
    ggml,
    mlx,
    algebra,
    iree,
};

pub const RequestMode = enum {
    generate,
    interactive,
    serve,
    serve_embed,
    agent,
    embed,
    infill,
    speculative,
    self_test,
};

pub const RouteInfo = struct {
    truth_class: dc.TruthClass,
    surface: []const u8,
    note: []const u8,
};

pub fn compiledBackend() BackendRoute {
    return switch (build_config.backend) {
        .ggml => .ggml,
        .mlx => .mlx,
        .algebra => .algebra,
        .iree => .iree,
    };
}

pub fn routeName(route: BackendRoute) []const u8 {
    return @tagName(route);
}

pub fn modeName(mode: RequestMode) []const u8 {
    return switch (mode) {
        .generate => "generate",
        .interactive => "interactive",
        .serve => "serve",
        .serve_embed => "serve-embed",
        .agent => "agent",
        .embed => "embed",
        .infill => "infill",
        .speculative => "speculative",
        .self_test => "self-test",
    };
}

pub fn routeInfo(route: BackendRoute) RouteInfo {
    return switch (route) {
        .ggml => .{
            .truth_class = .ordinary_live,
            .surface = "full mainline: generate, interactive, serve, serve-embed, rag, agent, speculative, embed, infill",
            .note = "Primary production lane today; complete mode surface lives here.",
        },
        .mlx => .{
            .truth_class = .ordinary_live,
            .surface = "live one-shot prompt/generate lane",
            .note = "Real MLX-C execution exists, but serve/agent/spec parity is not exposed and some config is still hardcoded.",
        },
        .algebra => .{
            .truth_class = .ordinary_live,
            .surface = "full mainline: generate, interactive, serve, serve-embed, rag, agent, embed, infill; plus --trace kernel-vtable lane + --self-test mfa_gemm",
            .note = "Ships the same runtime module graph as ggml — modes delegate to llama.cpp via engine_mod. MFA kernel-vtable + per-token RMSNorm probe active on --trace; --self-test drives a standalone MFA GEMM microbench. Per-op MFA substitute in the forward pass remains future work (Tier-1).",
        },
        .iree => .{
            .truth_class = .metadata_only,
            .surface = "metadata-only / offline scaffold",
            .note = "Manifest/runtime shells exist, but runtime execution is not linked and forward still returns empty logits.",
        },
    };
}

pub fn supportsMode(route: BackendRoute, mode: RequestMode) bool {
    return switch (route) {
        .ggml => mode != .self_test,
        .mlx => mode == .generate,
        .algebra => switch (mode) {
            // Algebra backend reaches full parity with ggml for the core
            // serve/chat/agent/embed lanes via shared engine_mod + scheduler_mod.
            // Speculative still routes through ggml-only because spec.zig wraps
            // llama_batch APIs not surfaced through engine_mod yet.
            .self_test, .generate, .interactive, .serve, .serve_embed, .agent, .embed, .infill => true,
            .speculative => false,
        },
        .iree => mode == .generate,
    };
}

pub fn writeOverview(writer: anytype) !void {
    const current = compiledBackend();
    try writer.print("zigllm backends -- build-route status\n\n", .{});
    try writer.print("compiled backend: {s}\n\n", .{routeName(current)});

    inline for ([_]BackendRoute{ .ggml, .mlx, .algebra, .iree }) |route| {
        const info = routeInfo(route);
        try writer.print("{s}{s:8} [{s}]\n", .{
            if (route == current) "* " else "  ",
            routeName(route),
            info.truth_class.asString(),
        });
        try writer.print("  surface: {s}\n", .{info.surface});
        try writer.print("  note: {s}\n", .{info.note});
        try writer.print("  build: zig build -Dbackend={s}\n\n", .{routeName(route)});
    }
}

pub fn writeUnsupportedMode(writer: anytype, route: BackendRoute, mode: RequestMode) !void {
    const info = routeInfo(route);
    try writer.print("ERROR: backend '{s}' does not expose mode '{s}'.\n", .{
        routeName(route),
        modeName(mode),
    });
    try writer.print("This route currently exposes: {s}\n", .{info.surface});
    try writer.print("Route status: {s}\n", .{info.note});
    try writer.print("Run `zigllm backends` for the full backend matrix.\n", .{});
}

test "route support matrix stays honest" {
    try std.testing.expect(supportsMode(.ggml, .serve));
    try std.testing.expect(!supportsMode(.ggml, .self_test));
    try std.testing.expect(supportsMode(.mlx, .generate));
    try std.testing.expect(!supportsMode(.mlx, .serve));
    try std.testing.expect(supportsMode(.algebra, .self_test));
    // Algebra endgame 2026-04-19: serve/chat/agent/embed now ship.
    try std.testing.expect(supportsMode(.algebra, .serve));
    try std.testing.expect(supportsMode(.algebra, .agent));
    try std.testing.expect(supportsMode(.algebra, .interactive));
    try std.testing.expect(supportsMode(.algebra, .embed));
    try std.testing.expect(supportsMode(.algebra, .infill));
    // Speculative intentionally stays ggml-only for now.
    try std.testing.expect(!supportsMode(.algebra, .speculative));
    try std.testing.expect(supportsMode(.iree, .generate));
    try std.testing.expect(!supportsMode(.iree, .serve));
}

test "overview prints compiled backend and all lanes" {
    const allocator = std.testing.allocator;
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    defer buf.deinit(allocator);
    try writeOverview(buf.writer(allocator));

    try std.testing.expect(std.mem.indexOf(u8, buf.items, "compiled backend:") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, routeName(compiledBackend())) != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "ggml") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "mlx") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "algebra") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "iree") != null);
}
