// artifact_locator.zig — stable import-side path resolver for model artifacts.
//
// This is intentionally small: it tells tooling which artifact path we are
// actually pointing at, without mixing path resolution with planner logic.
//
// Supported inputs:
//   - `*.safetensors`
//   - `*.gguf`
//   - `*.json`
//   - directories containing `config.json` and/or `*.safetensors`
//
// Important truth contract:
//   - directory scans must accept symlinked weight files, because HuggingFace
//     snapshot directories commonly expose blobs through symlinks.

const std = @import("std");

pub const ResolvedArtifactInput = struct {
    kind: Kind,
    path: []const u8,
    sibling_config_path: ?[]const u8 = null,

    pub const Kind = enum {
        safetensors,
        gguf,
        json,
    };

    pub fn deinit(self: *ResolvedArtifactInput, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        if (self.sibling_config_path) |cfg_path| allocator.free(cfg_path);
    }
};

pub fn resolve(path: []const u8, allocator: std.mem.Allocator) !ResolvedArtifactInput {
    if (std.mem.endsWith(u8, path, ".safetensors")) {
        const resolved_path = try allocator.dupe(u8, path);
        errdefer allocator.free(resolved_path);
        const parent = std.fs.path.dirname(path) orelse ".";
        const sibling = try std.fs.path.join(allocator, &.{ parent, "config.json" });
        return .{
            .kind = .safetensors,
            .path = resolved_path,
            .sibling_config_path = sibling,
        };
    }
    if (std.mem.endsWith(u8, path, ".gguf")) {
        return .{
            .kind = .gguf,
            .path = try allocator.dupe(u8, path),
        };
    }
    if (std.mem.endsWith(u8, path, ".json")) {
        return .{
            .kind = .json,
            .path = try allocator.dupe(u8, path),
        };
    }
    return resolveDirectory(path, allocator);
}

fn resolveDirectory(path: []const u8, allocator: std.mem.Allocator) !ResolvedArtifactInput {
    var dir = std.fs.cwd().openDir(path, .{ .iterate = true }) catch return error.UnsupportedPath;
    defer dir.close();

    var config_path: ?[]const u8 = null;
    errdefer if (config_path) |p| allocator.free(p);
    var first_safetensors: ?[]const u8 = null;
    errdefer if (first_safetensors) |p| allocator.free(p);

    var it = dir.iterate();
    while (try it.next()) |entry| {
        if (entry.kind == .directory) continue;
        if (std.mem.eql(u8, entry.name, "config.json")) {
            if (config_path == null) {
                config_path = try std.fs.path.join(allocator, &.{ path, entry.name });
            }
            continue;
        }
        if (first_safetensors == null and std.mem.endsWith(u8, entry.name, ".safetensors")) {
            first_safetensors = try std.fs.path.join(allocator, &.{ path, entry.name });
        }
    }

    if (first_safetensors) |weights| {
        return .{
            .kind = .safetensors,
            .path = weights,
            .sibling_config_path = config_path,
        };
    }
    if (config_path) |cfg_path| {
        return .{
            .kind = .json,
            .path = cfg_path,
        };
    }
    return error.UnsupportedPath;
}

test "artifact locator: direct safetensors path attaches sibling config hint" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(.{ .sub_path = "model.safetensors", .data = "stub" });
    const model_path = try tmp.dir.realpathAlloc(std.testing.allocator, "model.safetensors");
    defer std.testing.allocator.free(model_path);

    var resolved = try resolve(model_path, std.testing.allocator);
    defer resolved.deinit(std.testing.allocator);

    try std.testing.expectEqual(ResolvedArtifactInput.Kind.safetensors, resolved.kind);
    try std.testing.expectEqualStrings(model_path, resolved.path);
    try std.testing.expect(resolved.sibling_config_path != null);
    try std.testing.expectEqualStrings("config.json", std.fs.path.basename(resolved.sibling_config_path.?));
}

test "artifact locator: directory resolves config plus safetensors" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(.{ .sub_path = "model.safetensors", .data = "stub" });
    const root = try tmp.dir.realpathAlloc(std.testing.allocator, ".");
    defer std.testing.allocator.free(root);

    var resolved = try resolve(root, std.testing.allocator);
    defer resolved.deinit(std.testing.allocator);

    try std.testing.expectEqual(ResolvedArtifactInput.Kind.safetensors, resolved.kind);
    try std.testing.expectEqualStrings("model.safetensors", std.fs.path.basename(resolved.path));
    try std.testing.expect(resolved.sibling_config_path != null);
    try std.testing.expectEqualStrings("config.json", std.fs.path.basename(resolved.sibling_config_path.?));
}

test "artifact locator: directory accepts symlinked safetensors" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(.{ .sub_path = "blob.weights", .data = "stub" });
    try tmp.dir.symLink("blob.weights", "model.safetensors", .{});
    const root = try tmp.dir.realpathAlloc(std.testing.allocator, ".");
    defer std.testing.allocator.free(root);

    var resolved = try resolve(root, std.testing.allocator);
    defer resolved.deinit(std.testing.allocator);

    try std.testing.expectEqual(ResolvedArtifactInput.Kind.safetensors, resolved.kind);
    try std.testing.expectEqualStrings("model.safetensors", std.fs.path.basename(resolved.path));
}

test "artifact locator: directory falls back to config-only scaffold" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(.{ .sub_path = "config.json", .data = "{}" });
    const root = try tmp.dir.realpathAlloc(std.testing.allocator, ".");
    defer std.testing.allocator.free(root);

    var resolved = try resolve(root, std.testing.allocator);
    defer resolved.deinit(std.testing.allocator);

    try std.testing.expectEqual(ResolvedArtifactInput.Kind.json, resolved.kind);
    try std.testing.expectEqualStrings("config.json", std.fs.path.basename(resolved.path));
    try std.testing.expectEqual(@as(?[]const u8, null), resolved.sibling_config_path);
}
