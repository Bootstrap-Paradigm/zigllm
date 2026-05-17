// test_mfa_dispatcher.zig — barrel test aggregator for the F8 auto-dispatch
// work (B2 from BACKLOG_2026_04_18.md).
//
// Why a separate barrel: `zig test src/ir/dispatch/mfa_dispatcher.zig`
// standalone fails under Zig 0.15 with "import of file outside module path"
// because the file's relative imports (../ops.zig, ../tensor.zig) reach
// outside the module whose root is the file itself. Same reason every other
// src/ir/pass/*.zig file fails standalone. Convention in this tree is to
// aggregate tests under a src-root barrel (see `calibrate_bundle.zig`,
// `runtime_bundle.zig`, `formula_bundle.zig`, etc.).
//
// Per task constraint we cannot touch `src/test_ir_all.zig`. This barrel is
// additive — it lets `zig test src/test_mfa_dispatcher.zig` run the new
// suite without modifying the shared aggregator.
//
// Run:
//   zig test src/test_mfa_dispatcher.zig

const std = @import("std");

test {
    _ = @import("ir/dispatch/dispatch_decision.zig");
    _ = @import("ir/dispatch/mfa_dispatcher.zig");
}
