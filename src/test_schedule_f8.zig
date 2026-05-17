// test_schedule_f8.zig — barrel to validate schedule.zig's new MFA
// auto-dispatch opt-in path compiles + all tests pass.
// See `test_mfa_dispatcher.zig` for the dispatcher-level coverage.
//
// Run:  zig test src/test_schedule_f8.zig

const std = @import("std");

test {
    _ = @import("ir/ops.zig");
    _ = @import("ir/tensor.zig");
    _ = @import("ir/graph.zig");
    _ = @import("ir/pass/classify.zig");
    _ = @import("ir/pass/schedule.zig");
    _ = @import("ir/dispatch/dispatch_decision.zig");
    _ = @import("ir/dispatch/mfa_dispatcher.zig");
}
