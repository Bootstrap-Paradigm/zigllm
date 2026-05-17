// formula_bundle.zig — Single-module barrel for the formula-preflight CLI
// (and any other tool that needs ir/formula_expr.zig siblings).
// Mirrors the calibrate_bundle.zig / obligation_bundle.zig pattern.

pub const formula_expr = @import("ir/formula_expr.zig");
