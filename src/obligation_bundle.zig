// obligation_bundle.zig — Single-module barrel file for the obligation CLI
// and any other tool that needs runtime/obligation.zig siblings.
//
// Placed at src/ root so relative imports of runtime/* resolve inside one
// Zig module. Mirrors the calibrate_bundle.zig pattern (see
// `reference_zig_0_15_module_patterns.md`).

pub const obligation = @import("runtime/obligation.zig");
pub const obligation_seeder = @import("runtime/obligation_seeder.zig");
pub const closure_ladder = @import("runtime/closure_ladder.zig");
