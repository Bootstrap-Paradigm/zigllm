// test_l0_obligation.zig — M0 aggregator test for ObligationSet only.
//
// Imports obligation.zig + obligation_seeder.zig BUT does NOT re-export
// transitive evidence_archive tests (those already run under other
// existing test suites; double-running them would leave the
// test_evidence_tmp3 directory in an inconsistent state when test-l17
// runs the entire L1-L7 set).
//
// NOTE: `comptime _ = @import(x)` pulls in tests. We instead do a
// reference-only import (`const _ = ... .Foo`) so symbols link but
// tests don't duplicate.

const obligation = @import("runtime/obligation.zig");
const seeder = @import("runtime/obligation_seeder.zig");

// Explicit single test that exercises the integration (without
// duplicating already-covered evidence_archive tests).
test "L₀ integration: seedAll populates 60 obligations, outstanding" {
    const std = @import("std");
    var set = obligation.ObligationSet.init(std.testing.allocator);
    defer set.deinit();
    try seeder.seedAll(&set);
    try std.testing.expectEqual(@as(usize, 60), set.obligations.count());
    try std.testing.expectEqual(@as(usize, 60), set.outstandingCount());
}
