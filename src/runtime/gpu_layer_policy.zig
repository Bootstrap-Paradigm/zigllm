const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;

/// llama.cpp semantic for "place all layers on GPU".
pub const all_gpu_layers: i32 = -1;

pub const GpuPlacementPolicy = union(enum) {
    all_layers,
    auto_fit,
    explicit_layers: i32,

    pub fn label(self: GpuPlacementPolicy) []const u8 {
        return switch (self) {
            .all_layers => "all-layers",
            .auto_fit => "auto-fit",
            .explicit_layers => "explicit-layers",
        };
    }
};

pub const GpuPlacementRequest = struct {
    requested_n_ctx: u32,
    policy: GpuPlacementPolicy = .all_layers,

    pub fn fromLegacyFlags(
        requested_n_ctx: u32,
        auto_fit: bool,
        explicit_n_gpu_layers: ?i32,
    ) GpuPlacementRequest {
        if (explicit_n_gpu_layers) |n_gpu_layers| {
            if (n_gpu_layers < 0) {
                return .{
                    .requested_n_ctx = requested_n_ctx,
                    .policy = .all_layers,
                };
            }
            return .{
                .requested_n_ctx = requested_n_ctx,
                .policy = .{ .explicit_layers = n_gpu_layers },
            };
        }
        return .{
            .requested_n_ctx = requested_n_ctx,
            .policy = if (auto_fit) .auto_fit else .all_layers,
        };
    }

    pub fn policyLabel(self: GpuPlacementRequest) []const u8 {
        return self.policy.label();
    }

    pub fn usesAutoFit(self: GpuPlacementRequest) bool {
        return switch (self.policy) {
            .auto_fit => true,
            else => false,
        };
    }
};

pub const GpuPlacementReason = enum {
    requested_all_layers,
    requested_explicit_layers,
    auto_fit_succeeded,
    auto_fit_failed_fallback_all_layers,

    pub fn label(self: GpuPlacementReason) []const u8 {
        return switch (self) {
            .requested_all_layers => "requested-all-layers",
            .requested_explicit_layers => "requested-explicit-layers",
            .auto_fit_succeeded => "auto-fit-succeeded",
            .auto_fit_failed_fallback_all_layers => "auto-fit-failed-fallback-all-layers",
        };
    }
};

pub const GpuLayerSelection = struct {
    request: GpuPlacementRequest,
    n_gpu_layers: i32 = all_gpu_layers,
    n_ctx: u32,
    auto_fit_attempted: bool = false,
    auto_fit_succeeded: bool = false,
    fit_status_code: ?u32 = null,
    resolution_reason: GpuPlacementReason,

    pub fn requestedPolicyLabel(self: GpuLayerSelection) []const u8 {
        return self.request.policyLabel();
    }

    pub fn resolutionReasonLabel(self: GpuLayerSelection) []const u8 {
        return self.resolution_reason.label();
    }
};

pub fn defaultSelection(n_ctx: u32) GpuLayerSelection {
    return .{
        .request = .{
            .requested_n_ctx = n_ctx,
            .policy = .all_layers,
        },
        .n_gpu_layers = all_gpu_layers,
        .n_ctx = n_ctx,
        .resolution_reason = .requested_all_layers,
    };
}

/// Ask llama.cpp to fit the model/context pair to available memory.
///
/// On failure, the caller gets a bounded fallback: all layers on GPU with the
/// requested context size preserved.
pub fn autoFit(model_path: [:0]const u8, n_ctx: u32) GpuLayerSelection {
    const request = GpuPlacementRequest{
        .requested_n_ctx = n_ctx,
        .policy = .auto_fit,
    };
    var mparams = c.llama_model_default_params();
    var cparams = c.llama_context_default_params();
    cparams.n_ctx = 0; // 0 = let llama_params_fit decide

    var tensor_split: [16]f32 = .{0} ** 16;
    var margins: [16]usize = .{0} ** 16;
    var overrides: [128]c.llama_model_tensor_buft_override = undefined;
    @memset(std.mem.asBytes(&overrides), 0);

    const status = c.llama_params_fit(
        model_path.ptr,
        &mparams,
        &cparams,
        &tensor_split,
        &overrides,
        &margins,
        256, // n_ctx_min
        c.GGML_LOG_LEVEL_WARN,
    );

    const status_code: u32 = @intCast(status);
    if (status == c.LLAMA_PARAMS_FIT_STATUS_SUCCESS) {
        return .{
            .request = request,
            .n_gpu_layers = mparams.n_gpu_layers,
            .n_ctx = if (cparams.n_ctx > 0) @intCast(cparams.n_ctx) else n_ctx,
            .auto_fit_attempted = true,
            .auto_fit_succeeded = true,
            .fit_status_code = status_code,
            .resolution_reason = .auto_fit_succeeded,
        };
    }

    return .{
        .request = request,
        .n_gpu_layers = all_gpu_layers,
        .n_ctx = n_ctx,
        .auto_fit_attempted = true,
        .auto_fit_succeeded = false,
        .fit_status_code = status_code,
        .resolution_reason = .auto_fit_failed_fallback_all_layers,
    };
}

pub fn explicitSelection(n_ctx: u32, n_gpu_layers: i32) GpuLayerSelection {
    return .{
        .request = .{
            .requested_n_ctx = n_ctx,
            .policy = .{ .explicit_layers = n_gpu_layers },
        },
        .n_gpu_layers = n_gpu_layers,
        .n_ctx = n_ctx,
        .resolution_reason = .requested_explicit_layers,
    };
}

pub fn resolve(model_path: [:0]const u8, request: GpuPlacementRequest) GpuLayerSelection {
    return switch (request.policy) {
        .all_layers => defaultSelection(request.requested_n_ctx),
        .auto_fit => autoFit(model_path, request.requested_n_ctx),
        .explicit_layers => |n_gpu_layers| explicitSelection(request.requested_n_ctx, n_gpu_layers),
    };
}

pub fn resolveFromLegacyFlags(
    model_path: [:0]const u8,
    requested_n_ctx: u32,
    auto_fit: bool,
    explicit_n_gpu_layers: ?i32,
) GpuLayerSelection {
    return resolve(
        model_path,
        GpuPlacementRequest.fromLegacyFlags(requested_n_ctx, auto_fit, explicit_n_gpu_layers),
    );
}

pub fn printResolution(
    scope: []const u8,
    flash_attn_label: []const u8,
    selection: GpuLayerSelection,
) void {
    std.debug.print(
        "[{s}][gpu-placement] requested={s}, resolved_n_gpu_layers={d}, resolved_n_ctx={d}, reason={s}, fit_status={?d}, flash_attn={s}\n",
        .{
            scope,
            selection.requestedPolicyLabel(),
            selection.n_gpu_layers,
            selection.n_ctx,
            selection.resolutionReasonLabel(),
            selection.fit_status_code,
            flash_attn_label,
        },
    );
}

test "default selection uses all layers on GPU" {
    const selection = defaultSelection(4096);

    try std.testing.expectEqual(all_gpu_layers, selection.n_gpu_layers);
    try std.testing.expectEqual(@as(u32, 4096), selection.n_ctx);
    try std.testing.expect(!selection.auto_fit_attempted);
    try std.testing.expect(!selection.auto_fit_succeeded);
    try std.testing.expectEqualStrings("all-layers", selection.requestedPolicyLabel());
    try std.testing.expectEqualStrings("requested-all-layers", selection.resolutionReasonLabel());
}

test "legacy flags resolve explicit layers ahead of auto fit" {
    const request = GpuPlacementRequest.fromLegacyFlags(8192, true, 24);
    const selection = resolve("unused", request);

    try std.testing.expectEqual(@as(u32, 8192), request.requested_n_ctx);
    try std.testing.expect(!request.usesAutoFit());
    try std.testing.expectEqual(@as(i32, 24), selection.n_gpu_layers);
    try std.testing.expectEqual(@as(u32, 8192), selection.n_ctx);
    try std.testing.expectEqualStrings("explicit-layers", selection.requestedPolicyLabel());
    try std.testing.expectEqualStrings("requested-explicit-layers", selection.resolutionReasonLabel());
}

test "legacy flags keep all-layers default and canonicalize negative explicit" {
    const default_request = GpuPlacementRequest.fromLegacyFlags(4096, false, null);
    const canonical_request = GpuPlacementRequest.fromLegacyFlags(4096, false, -1);

    try std.testing.expectEqualStrings("all-layers", default_request.policyLabel());
    try std.testing.expectEqualStrings("all-layers", canonical_request.policyLabel());
    try std.testing.expect(!default_request.usesAutoFit());
    try std.testing.expect(!canonical_request.usesAutoFit());
}
