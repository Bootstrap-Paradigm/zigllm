// signature_dispatch_bundle.zig — Wave 8.3 bench barrel.
//
// Per memory `reference_zig_0_15_module_patterns` (2026-04-18): a barrel file
// at src/ root lets a tool module (src/tools/bench_signature_dispatch.zig)
// reach cross-directory siblings (kernel_registry.zig,
// ir/pass/algebra_match.zig) without "import outside module path" errors.
//
// This file deliberately re-exports the two modules the bench needs. It has
// no logic of its own.

pub const kernel_registry = @import("kernel_registry.zig");
pub const algebra_match = @import("ir/pass/algebra_match.zig");
