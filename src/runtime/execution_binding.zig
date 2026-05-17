const std = @import("std");
const ops = @import("../ir/ops.zig");
const truth = @import("execution_truth.zig");

pub const BindingMode = enum {
    live,
    simulated,
    fallback,
};

pub const TruthOrigin = enum {
    compiler_selected,
    debug_baseline,
    explicit_fallback,
};

pub const Capabilities = struct {
    external_state: bool = false,
    collectives: bool = false,
    host_callback: bool = false,
    rollback: bool = false,
    nondeterministic: bool = false,
    isolated: bool = false,
};

pub const ExecutionBinding = struct {
    kernel_name: []const u8,
    backend: []const u8,
    consumer: []const u8,
    mode: BindingMode = .live,
    truth_origin: TruthOrigin = .compiler_selected,
    path_class: truth.ExecutionPathClass = .unknown,
    effect: ops.EffectKind = .pure,
    capabilities: Capabilities = .{},

    pub fn supportsEffect(self: ExecutionBinding, effect: ops.EffectKind) bool {
        return switch (effect) {
            .pure, .async_launch => true,
            .reads_external_state, .writes_external_state => self.capabilities.external_state,
            .host_callback => self.capabilities.host_callback,
            .collective_barrier => self.capabilities.collectives,
            .may_rollback => self.capabilities.rollback,
            .nondeterministic => self.capabilities.nondeterministic or self.capabilities.isolated,
        };
    }

    pub fn isFallbackOnly(self: ExecutionBinding) bool {
        return self.mode == .fallback or
            self.truth_origin != .compiler_selected or
            self.path_class.isFallbackOnly();
    }

    pub fn usesNativeLeaf(self: ExecutionBinding) bool {
        return self.path_class.usesNativeLeaf();
    }

    pub fn declaresNativeExecutionPath(self: ExecutionBinding) bool {
        return self.mode == .live and
            self.truth_origin == .compiler_selected and
            self.path_class.usesNativeLeaf();
    }

    pub fn declaresBorrowedExecutionPath(self: ExecutionBinding) bool {
        return self.mode == .live and
            self.truth_origin == .compiler_selected and
            self.path_class.isBorrowed();
    }

    pub fn declaresDequantThenDensePath(self: ExecutionBinding) bool {
        return self.mode == .live and
            self.truth_origin == .compiler_selected and
            self.path_class.requiresDequantization();
    }

    pub fn requiresRuntimeExecutionWitness(self: ExecutionBinding) bool {
        return self.mode == .live and
            self.truth_origin == .compiler_selected and
            self.path_class.hasConcreteExecutionPath();
    }
};

test "execution_binding supports effect classes only when capabilities say so" {
    const pure = ExecutionBinding{
        .kernel_name = "gemm",
        .backend = "m1",
        .consumer = "llamacpp",
    };
    const stateful = ExecutionBinding{
        .kernel_name = "paged_attention",
        .backend = "m1",
        .consumer = "llamacpp",
        .capabilities = .{ .external_state = true, .rollback = true },
    };

    try std.testing.expect(pure.supportsEffect(.pure));
    try std.testing.expect(!pure.supportsEffect(.reads_external_state));
    try std.testing.expect(stateful.supportsEffect(.reads_external_state));
    try std.testing.expect(stateful.supportsEffect(.may_rollback));
}

test "execution_binding isolated bindings can lawfully host nondeterministic work" {
    const isolated = ExecutionBinding{
        .kernel_name = "custom_opaque",
        .backend = "subprocess",
        .consumer = "isolated-runner",
        .capabilities = .{ .isolated = true },
    };
    try std.testing.expect(isolated.supportsEffect(.nondeterministic));
}

test "execution_binding marks debug and fallback lanes as non-default truth" {
    const debug = ExecutionBinding{
        .kernel_name = "llama_decode",
        .backend = "llamacpp",
        .consumer = "llamacpp",
        .mode = .simulated,
        .truth_origin = .debug_baseline,
    };
    const fallback = ExecutionBinding{
        .kernel_name = "llama_decode",
        .backend = "llamacpp",
        .consumer = "llamacpp",
        .mode = .fallback,
        .truth_origin = .explicit_fallback,
    };

    try std.testing.expect(debug.isFallbackOnly());
    try std.testing.expect(fallback.isFallbackOnly());
}

test "execution_binding separates native, borrowed, dequantized, and scaffold path truth" {
    const native_quantized = ExecutionBinding{
        .kernel_name = "embed_q4",
        .backend = "mlx",
        .consumer = "algebra",
        .path_class = .native_quantized,
    };
    const borrowed = ExecutionBinding{
        .kernel_name = "embed_borrowed",
        .backend = "llamacpp",
        .consumer = "algebra",
        .path_class = .borrowed_engine,
    };
    const dequantized = ExecutionBinding{
        .kernel_name = "embed_dq",
        .backend = "mlx",
        .consumer = "algebra",
        .path_class = .dequant_then_dense,
    };
    const scaffold = ExecutionBinding{
        .kernel_name = "embed_scaffold",
        .backend = "algebra",
        .consumer = "algebra",
        .path_class = .scaffold,
    };
    const simulated_quantized = ExecutionBinding{
        .kernel_name = "embed_q4_plan_only",
        .backend = "mlx",
        .consumer = "algebra",
        .mode = .simulated,
        .path_class = .native_quantized,
    };

    try std.testing.expect(native_quantized.usesNativeLeaf());
    try std.testing.expect(native_quantized.declaresNativeExecutionPath());
    try std.testing.expect(native_quantized.requiresRuntimeExecutionWitness());
    try std.testing.expect(!native_quantized.isFallbackOnly());

    try std.testing.expect(!borrowed.usesNativeLeaf());
    try std.testing.expect(borrowed.declaresBorrowedExecutionPath());
    try std.testing.expect(borrowed.requiresRuntimeExecutionWitness());
    try std.testing.expect(!borrowed.declaresNativeExecutionPath());

    try std.testing.expect(dequantized.declaresDequantThenDensePath());
    try std.testing.expect(dequantized.requiresRuntimeExecutionWitness());
    try std.testing.expect(!dequantized.declaresNativeExecutionPath());

    try std.testing.expect(scaffold.isFallbackOnly());
    try std.testing.expect(scaffold.path_class.isScaffoldOnly());
    try std.testing.expect(!scaffold.requiresRuntimeExecutionWitness());

    try std.testing.expect(!simulated_quantized.declaresNativeExecutionPath());
    try std.testing.expect(!simulated_quantized.requiresRuntimeExecutionWitness());
}
