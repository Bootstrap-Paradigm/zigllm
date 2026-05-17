const std = @import("std");

/// Execution-path truth says what kind of runtime path a binding or cost
/// witness is talking about. It does not, by itself, prove live closure.
pub const ExecutionPathClass = enum(u8) {
    unknown,
    native_dense_fp,
    native_quantized,
    borrowed_engine,
    dequant_then_dense,
    scaffold,
    explicit_fallback,

    pub fn usesNativeLeaf(self: ExecutionPathClass) bool {
        return switch (self) {
            .native_dense_fp, .native_quantized => true,
            else => false,
        };
    }

    pub fn isQuantized(self: ExecutionPathClass) bool {
        return self == .native_quantized;
    }

    pub fn isBorrowed(self: ExecutionPathClass) bool {
        return self == .borrowed_engine;
    }

    pub fn requiresDequantization(self: ExecutionPathClass) bool {
        return self == .dequant_then_dense;
    }

    pub fn hasConcreteExecutionPath(self: ExecutionPathClass) bool {
        return switch (self) {
            .native_dense_fp, .native_quantized, .borrowed_engine, .dequant_then_dense => true,
            else => false,
        };
    }

    pub fn isFallbackOnly(self: ExecutionPathClass) bool {
        return switch (self) {
            .scaffold, .explicit_fallback => true,
            else => false,
        };
    }

    pub fn isScaffoldOnly(self: ExecutionPathClass) bool {
        return self == .scaffold;
    }
};

test "execution_truth path classes separate native, borrowed, and scaffold lanes" {
    try std.testing.expect(ExecutionPathClass.native_dense_fp.usesNativeLeaf());
    try std.testing.expect(ExecutionPathClass.native_quantized.isQuantized());
    try std.testing.expect(ExecutionPathClass.borrowed_engine.isBorrowed());
    try std.testing.expect(ExecutionPathClass.dequant_then_dense.requiresDequantization());
    try std.testing.expect(ExecutionPathClass.scaffold.isScaffoldOnly());
    try std.testing.expect(ExecutionPathClass.explicit_fallback.isFallbackOnly());
    try std.testing.expect(!ExecutionPathClass.unknown.hasConcreteExecutionPath());
}
