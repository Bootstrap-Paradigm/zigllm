// paged_kv_invariant_diagnostic - bounded Zig-owned Resource Algebra witness
//
// Purpose:
//   Re-check the BlockPool invariant the user formalized in
//   `reference_zigllm_formal_vocabulary.md`:
//
//       ∀id: id ∈ free_set ⟺ ref_count[id] = 0
//
//   Given a snapshot of a PagePool + PageTable (see paged_kv_snapshot.zig),
//   this tool proves the invariant holds, or returns a typed list of page
//   IDs that violate it. Also reports derived metrics.
//
// Why a standalone binary (and NOT a closure-ladder witness):
//   The closure ladder promotes computational closure per request
//   (callsite_artifact → runner_ticket → runtime → performance → ...).
//   Paging is a *resource boundary* (per `reference_zigllm_formal_vocabulary`
//   line 86: "不确定性（资源、路由、fallback）显式推到边界").
//   This tool is therefore a diagnostic — bounded, deterministic, file-
//   composable — that can be run post-hoc on any dumped snapshot.
//
// Input schema:  see src/tools/paged_kv_snapshot.zig  (kind = "paged_kv_snapshot")
// Output schema: this file  (kind = "paged_kv_invariant_diagnostic")

const std = @import("std");
const snap = @import("paged_kv_snapshot.zig");

const VIOLATION_CAP: usize = 64; // bounded output — tool stays "bounded" per design norm

pub const Violation = struct {
    page_id: u32,
    kind: []const u8, // "free_but_refcounted" | "refcounted_but_in_free_stack" |
    // "duplicate_in_free_stack" | "page_id_out_of_range" |
    // "header_page_id_mismatch" | "request_page_ref_count_zero" |
    // "in_use_without_request" | "request_without_in_use"
    detail: []const u8,
};

pub const Metrics = struct {
    total_pages: u32,
    free_pages: u32,
    used_pages: u32,
    utilization_pct: f32,
    active_request_count: u32,
    shared_prefix_pages: u32,
    max_refcount: u32,
    per_request_page_count_min: u32,
    per_request_page_count_max: u32,
    per_request_page_count_mean: f32,
};

pub const Diagnostic = struct {
    version: []const u8 = "1.0",
    kind: []const u8 = "paged_kv_invariant_diagnostic",
    model_name: []const u8 = "n/a",
    invariant_holds: bool,
    violation_count: usize,
    violations: []Violation,
    metrics: Metrics,
    deterministic_truth_complete: bool,
    next_action: []const u8,
    summary: []const u8,
};

/// Build a diagnostic from a parsed snapshot. Does NOT allocate the Snapshot;
/// the caller owns it. Violations slice is heap-allocated from `alloc`.
pub fn analyze(alloc: std.mem.Allocator, s: *const snap.Snapshot) !Diagnostic {
    var vbuf = std.ArrayList(Violation){};
    errdefer vbuf.deinit(alloc);

    // 1. page_id coherence: headers[i].page_id should equal i.
    for (s.pool.headers, 0..) |h, i| {
        if (h.page_id != @as(u32, @intCast(i))) {
            try appendViolation(alloc, &vbuf, .{
                .page_id = h.page_id,
                .kind = "header_page_id_mismatch",
                .detail = try std.fmt.allocPrint(alloc, "headers[{d}].page_id = {d}", .{ i, h.page_id }),
            });
        }
    }

    // 2. free_stack bounds + duplicate check.
    const free_len: usize = if (s.pool.free_top < 0) 0 else @intCast(s.pool.free_top + 1);
    if (free_len > s.pool.free_stack.len) {
        try appendViolation(alloc, &vbuf, .{
            .page_id = 0,
            .kind = "free_top_out_of_bounds",
            .detail = try std.fmt.allocPrint(
                alloc,
                "free_top+1={d} > free_stack.len={d}",
                .{ free_len, s.pool.free_stack.len },
            ),
        });
    }

    // Track membership: seen_in_free[pid] = true if pid appears in free_stack[0..free_len].
    const total = s.pool.num_pages;
    var seen_in_free = try alloc.alloc(bool, total);
    defer alloc.free(seen_in_free);
    @memset(seen_in_free, false);

    var i: usize = 0;
    while (i < free_len) : (i += 1) {
        const pid = s.pool.free_stack[i];
        if (pid >= total) {
            try appendViolation(alloc, &vbuf, .{
                .page_id = pid,
                .kind = "page_id_out_of_range",
                .detail = try std.fmt.allocPrint(alloc, "free_stack[{d}] = {d} >= num_pages={d}", .{ i, pid, total }),
            });
            continue;
        }
        if (seen_in_free[pid]) {
            try appendViolation(alloc, &vbuf, .{
                .page_id = pid,
                .kind = "duplicate_in_free_stack",
                .detail = try std.fmt.allocPrint(alloc, "page {d} appears twice in free_stack", .{pid}),
            });
        } else {
            seen_in_free[pid] = true;
        }
    }

    // 3. CORE INVARIANT: id ∈ free_set ⟺ ref_count[id] = 0.
    //    Two directions:
    //      (a) pid in free_stack ⇒ ref_count = 0
    //      (b) ref_count = 0      ⇒ pid in free_stack
    for (s.pool.headers, 0..) |h, idx| {
        const pid: u32 = @intCast(idx);
        const free = seen_in_free[pid];
        if (free and h.ref_count != 0) {
            try appendViolation(alloc, &vbuf, .{
                .page_id = pid,
                .kind = "free_but_refcounted",
                .detail = try std.fmt.allocPrint(
                    alloc,
                    "page {d} is in free_stack but ref_count = {d}",
                    .{ pid, h.ref_count },
                ),
            });
        } else if (!free and h.ref_count == 0) {
            try appendViolation(alloc, &vbuf, .{
                .page_id = pid,
                .kind = "refcounted_but_not_in_free_stack",
                .detail = try std.fmt.allocPrint(
                    alloc,
                    "page {d} has ref_count = 0 but is not in free_stack",
                    .{pid},
                ),
            });
        }
    }

    // 4. Per-request checks: every referenced page must have ref_count >= 1.
    //    Count implied refcount from table to compare against header ref_count sum.
    var implied_ref = try alloc.alloc(u32, total);
    defer alloc.free(implied_ref);
    @memset(implied_ref, 0);

    var active_requests: u32 = 0;
    var sum_n_pages: u64 = 0;
    var min_pages: u32 = std.math.maxInt(u32);
    var max_pages: u32 = 0;

    if (s.table.in_use.len > 0 and s.table.requests.len > 0) {
        // Build quick slot->request map: we need to check in_use[slot]==true where
        // a request's slot is used, and vice versa.
        var slot_seen = try alloc.alloc(bool, s.table.in_use.len);
        defer alloc.free(slot_seen);
        @memset(slot_seen, false);

        for (s.table.requests) |r| {
            if (r.slot >= s.table.in_use.len) {
                try appendViolation(alloc, &vbuf, .{
                    .page_id = 0,
                    .kind = "request_slot_out_of_range",
                    .detail = try std.fmt.allocPrint(
                        alloc,
                        "request.slot = {d} >= in_use.len = {d}",
                        .{ r.slot, s.table.in_use.len },
                    ),
                });
                continue;
            }
            slot_seen[r.slot] = true;
            if (!s.table.in_use[r.slot]) {
                try appendViolation(alloc, &vbuf, .{
                    .page_id = 0,
                    .kind = "request_without_in_use",
                    .detail = try std.fmt.allocPrint(
                        alloc,
                        "request at slot {d} exists but in_use[{d}] = false",
                        .{ r.slot, r.slot },
                    ),
                });
            }
            active_requests += 1;
            sum_n_pages += r.n_pages;
            if (r.n_pages < min_pages) min_pages = r.n_pages;
            if (r.n_pages > max_pages) max_pages = r.n_pages;

            var j: u32 = 0;
            while (j < r.n_pages) : (j += 1) {
                const pid = r.pages[j];
                if (pid >= total) {
                    try appendViolation(alloc, &vbuf, .{
                        .page_id = pid,
                        .kind = "page_id_out_of_range",
                        .detail = try std.fmt.allocPrint(
                            alloc,
                            "request slot {d} references page {d} >= num_pages={d}",
                            .{ r.slot, pid, total },
                        ),
                    });
                    continue;
                }
                if (s.pool.headers[pid].ref_count == 0) {
                    try appendViolation(alloc, &vbuf, .{
                        .page_id = pid,
                        .kind = "request_page_ref_count_zero",
                        .detail = try std.fmt.allocPrint(
                            alloc,
                            "request slot {d} references page {d} whose ref_count is 0",
                            .{ r.slot, pid },
                        ),
                    });
                }
                implied_ref[pid] += 1;
            }
        }

        var s_idx: usize = 0;
        while (s_idx < s.table.in_use.len) : (s_idx += 1) {
            if (s.table.in_use[s_idx] and !slot_seen[s_idx]) {
                try appendViolation(alloc, &vbuf, .{
                    .page_id = 0,
                    .kind = "in_use_without_request",
                    .detail = try std.fmt.allocPrint(
                        alloc,
                        "in_use[{d}] = true but no request has slot = {d}",
                        .{ s_idx, s_idx },
                    ),
                });
            }
        }
    }
    if (min_pages == std.math.maxInt(u32)) min_pages = 0;

    // 5. Aggregate metrics.
    var shared: u32 = 0;
    var max_rc: u32 = 0;
    for (s.pool.headers) |h| {
        if (h.ref_count > 1) shared += 1;
        if (h.ref_count > max_rc) max_rc = h.ref_count;
    }
    const free_pages: u32 = @intCast(free_len);
    const used_pages: u32 = total - free_pages;
    const util_pct: f32 = if (total == 0) 0.0 else 100.0 * @as(f32, @floatFromInt(used_pages)) / @as(f32, @floatFromInt(total));
    const mean_pages: f32 = if (active_requests == 0) 0.0 else @as(f32, @floatFromInt(sum_n_pages)) / @as(f32, @floatFromInt(active_requests));

    const invariant_holds = vbuf.items.len == 0;
    const violations = try vbuf.toOwnedSlice(alloc);

    return .{
        .model_name = "n/a",
        .invariant_holds = invariant_holds,
        .violation_count = violations.len,
        .violations = violations,
        .metrics = .{
            .total_pages = total,
            .free_pages = free_pages,
            .used_pages = used_pages,
            .utilization_pct = util_pct,
            .active_request_count = active_requests,
            .shared_prefix_pages = shared,
            .max_refcount = max_rc,
            .per_request_page_count_min = min_pages,
            .per_request_page_count_max = max_pages,
            .per_request_page_count_mean = mean_pages,
        },
        .deterministic_truth_complete = invariant_holds,
        .next_action = if (invariant_holds)
            "nothing; pool is lawful"
        else
            "repair pool bookkeeping before admitting further requests",
        .summary = if (invariant_holds)
            "BlockPool invariant holds; pool is lawful for admission."
        else
            "BlockPool invariant broken; see violations.",
    };
}

fn appendViolation(alloc: std.mem.Allocator, buf: *std.ArrayList(Violation), v: Violation) !void {
    if (buf.items.len >= VIOLATION_CAP) return; // bounded
    try buf.append(alloc, v);
}

pub fn freeDiagnostic(alloc: std.mem.Allocator, d: *Diagnostic) void {
    for (d.violations) |v| alloc.free(v.detail);
    alloc.free(d.violations);
}

pub fn writeHuman(writer: anytype, d: *const Diagnostic) !void {
    try writer.print("paged_kv_invariant_diagnostic v{s}\n", .{d.version});
    try writer.print("  invariant_holds: {any}\n", .{d.invariant_holds});
    try writer.print("  violations: {d}\n", .{d.violation_count});
    for (d.violations) |v| {
        try writer.print("    - page {d} [{s}]: {s}\n", .{ v.page_id, v.kind, v.detail });
    }
    try writer.print("  metrics:\n", .{});
    try writer.print("    total_pages: {d}\n", .{d.metrics.total_pages});
    try writer.print("    free_pages:  {d}\n", .{d.metrics.free_pages});
    try writer.print("    used_pages:  {d}\n", .{d.metrics.used_pages});
    try writer.print("    utilization_pct: {d:.2}\n", .{d.metrics.utilization_pct});
    try writer.print("    active_requests: {d}\n", .{d.metrics.active_request_count});
    try writer.print("    shared_prefix_pages: {d}\n", .{d.metrics.shared_prefix_pages});
    try writer.print("    max_refcount: {d}\n", .{d.metrics.max_refcount});
    try writer.print("    per_request_pages (min/max/mean): {d}/{d}/{d:.2}\n", .{
        d.metrics.per_request_page_count_min,
        d.metrics.per_request_page_count_max,
        d.metrics.per_request_page_count_mean,
    });
    try writer.print("  deterministic_truth_complete: {any}\n", .{d.deterministic_truth_complete});
    try writer.print("  next_action: {s}\n", .{d.next_action});
    try writer.print("  summary: {s}\n", .{d.summary});
}

pub fn writeJson(writer: anytype, d: *const Diagnostic) !void {
    try writer.writeAll("{\n");
    try writer.print("  \"version\": \"{s}\",\n", .{d.version});
    try writer.print("  \"kind\": \"{s}\",\n", .{d.kind});
    try writer.print("  \"model_name\": \"{s}\",\n", .{d.model_name});
    try writer.print("  \"invariant_holds\": {s},\n", .{if (d.invariant_holds) "true" else "false"});
    try writer.print("  \"violation_count\": {d},\n", .{d.violation_count});
    try writer.writeAll("  \"violations\": [");
    for (d.violations, 0..) |v, i| {
        try writer.print(
            "\n    {{\"page_id\": {d}, \"kind\": \"{s}\", \"detail\": \"{s}\"}}{s}",
            .{ v.page_id, v.kind, v.detail, if (i + 1 < d.violations.len) "," else "" },
        );
    }
    if (d.violations.len > 0) try writer.writeAll("\n  ");
    try writer.writeAll("],\n");
    try writer.writeAll("  \"metrics\": {\n");
    try writer.print("    \"total_pages\": {d},\n", .{d.metrics.total_pages});
    try writer.print("    \"free_pages\": {d},\n", .{d.metrics.free_pages});
    try writer.print("    \"used_pages\": {d},\n", .{d.metrics.used_pages});
    try writer.print("    \"utilization_pct\": {d:.2},\n", .{d.metrics.utilization_pct});
    try writer.print("    \"active_request_count\": {d},\n", .{d.metrics.active_request_count});
    try writer.print("    \"shared_prefix_pages\": {d},\n", .{d.metrics.shared_prefix_pages});
    try writer.print("    \"max_refcount\": {d},\n", .{d.metrics.max_refcount});
    try writer.print("    \"per_request_page_count_min\": {d},\n", .{d.metrics.per_request_page_count_min});
    try writer.print("    \"per_request_page_count_max\": {d},\n", .{d.metrics.per_request_page_count_max});
    try writer.print("    \"per_request_page_count_mean\": {d:.2}\n", .{d.metrics.per_request_page_count_mean});
    try writer.writeAll("  },\n");
    try writer.print("  \"deterministic_truth_complete\": {s},\n", .{if (d.deterministic_truth_complete) "true" else "false"});
    try writer.print("  \"next_action\": \"{s}\",\n", .{d.next_action});
    try writer.print("  \"summary\": \"{s}\"\n", .{d.summary});
    try writer.writeAll("}\n");
}

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\paged-kv-invariant-diagnostic - bounded Zig-owned Resource Algebra witness
        \\
        \\Usage:
        \\  paged-kv-invariant-diagnostic --input <paged_kv_snapshot.json> [--json]
        \\
        \\Purpose:
        \\  Check the BlockPool invariant (Resource Algebra):
        \\      id in free_set  iff  ref_count[id] = 0
        \\  against a dumped PagePool + PageTable snapshot, and report any
        \\  violating page IDs plus derived metrics (utilization, shared
        \\  prefix count, per-request page histogram).
        \\
        \\  This tool is NOT on the closure ladder. Paging is a resource
        \\  boundary, not a computational closure, so this is a standalone
        \\  diagnostic: one JSON in, one JSON out, exits.
        \\
    , .{}) catch {};
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const args = try std.process.argsAlloc(alloc);
    var input_path: ?[]const u8 = null;
    var emit_json = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printHelp();
            return;
        }
        if (std.mem.eql(u8, arg, "--json")) {
            emit_json = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--input")) {
            i += 1;
            if (i >= args.len) return error.MissingInputPath;
            input_path = args[i];
            continue;
        }
        return error.UnexpectedArgument;
    }

    const path = input_path orelse {
        printHelp();
        return error.MissingInputPath;
    };

    const text = try std.fs.cwd().readFileAlloc(alloc, path, 16 * 1024 * 1024);
    var parsed = try snap.parse(alloc, text);
    defer snap.freeSnapshot(alloc, &parsed);

    var diag = try analyze(alloc, &parsed);
    defer freeDiagnostic(alloc, &diag);

    const stdout = std.fs.File.stdout().deprecatedWriter();
    if (emit_json) {
        try writeJson(stdout, &diag);
    } else {
        try writeHuman(stdout, &diag);
    }
    if (!diag.invariant_holds) std.process.exit(1);
}

// ================== tests ==================

const testing = std.testing;

fn makeValid(alloc: std.mem.Allocator) !snap.Snapshot {
    // 4 pages, 2 requests: req0 owns [0,1], req1 owns [2]. page 3 is free.
    // refcounts: 0→1, 1→1, 2→1, 3→0. free_stack = [3], free_top = 0.
    var headers = try alloc.alloc(snap.PageHeader, 4);
    headers[0] = .{ .page_id = 0, .ref_count = 1, .backend_offset = 0 };
    headers[1] = .{ .page_id = 1, .ref_count = 1, .backend_offset = 16 };
    headers[2] = .{ .page_id = 2, .ref_count = 1, .backend_offset = 32 };
    headers[3] = .{ .page_id = 3, .ref_count = 0, .backend_offset = 48 };
    var free_stack = try alloc.alloc(u32, 1);
    free_stack[0] = 3;

    var r0p = try alloc.alloc(u32, 2);
    r0p[0] = 0;
    r0p[1] = 1;
    var r1p = try alloc.alloc(u32, 1);
    r1p[0] = 2;

    var requests = try alloc.alloc(snap.Request, 2);
    requests[0] = .{ .slot = 0, .pages = r0p, .n_pages = 2, .last_page_len = 16 };
    requests[1] = .{ .slot = 1, .pages = r1p, .n_pages = 1, .last_page_len = 8 };

    var in_use = try alloc.alloc(bool, 4);
    in_use[0] = true;
    in_use[1] = true;
    in_use[2] = false;
    in_use[3] = false;

    return .{
        .version = try alloc.dupe(u8, "1.0"),
        .kind = try alloc.dupe(u8, "paged_kv_snapshot"),
        .pool = .{
            .num_pages = 4,
            .page_size = 16,
            .max_requests = 4,
            .max_pages_per_request = 2,
            .headers = headers,
            .free_stack = free_stack,
            .free_top = 0,
        },
        .table = .{ .in_use = in_use, .requests = requests },
    };
}

test "valid snapshot: invariant holds, metrics right" {
    var s = try makeValid(testing.allocator);
    defer snap.freeSnapshot(testing.allocator, &s);

    var d = try analyze(testing.allocator, &s);
    defer freeDiagnostic(testing.allocator, &d);

    try testing.expect(d.invariant_holds);
    try testing.expectEqual(@as(usize, 0), d.violation_count);
    try testing.expectEqual(@as(u32, 4), d.metrics.total_pages);
    try testing.expectEqual(@as(u32, 1), d.metrics.free_pages);
    try testing.expectEqual(@as(u32, 3), d.metrics.used_pages);
    try testing.expectEqual(@as(u32, 2), d.metrics.active_request_count);
    try testing.expectEqual(@as(u32, 0), d.metrics.shared_prefix_pages); // none shared in this snap
    try testing.expectEqual(@as(u32, 1), d.metrics.max_refcount);
}

test "dangling refcount: page is free but ref_count != 0" {
    var s = try makeValid(testing.allocator);
    defer snap.freeSnapshot(testing.allocator, &s);
    // corrupt: pretend page 3 has ref_count 1 while still in free_stack
    s.pool.headers[3].ref_count = 1;

    var d = try analyze(testing.allocator, &s);
    defer freeDiagnostic(testing.allocator, &d);

    try testing.expect(!d.invariant_holds);
    try testing.expect(d.violation_count >= 1);
    var seen = false;
    for (d.violations) |v| {
        if (std.mem.eql(u8, v.kind, "free_but_refcounted") and v.page_id == 3) seen = true;
    }
    try testing.expect(seen);
}

test "orphan: ref_count 0 but not in free_stack" {
    var s = try makeValid(testing.allocator);
    defer snap.freeSnapshot(testing.allocator, &s);
    // corrupt: pretend page 2 has ref_count 0 while not in free_stack
    s.pool.headers[2].ref_count = 0;

    var d = try analyze(testing.allocator, &s);
    defer freeDiagnostic(testing.allocator, &d);

    try testing.expect(!d.invariant_holds);
    var seen = false;
    for (d.violations) |v| {
        if (std.mem.eql(u8, v.kind, "refcounted_but_not_in_free_stack") and v.page_id == 2) seen = true;
    }
    try testing.expect(seen);
}

test "duplicate in free_stack" {
    var s = try makeValid(testing.allocator);
    defer snap.freeSnapshot(testing.allocator, &s);
    // corrupt: put page 3 in free_stack twice
    testing.allocator.free(s.pool.free_stack);
    var dup = try testing.allocator.alloc(u32, 2);
    dup[0] = 3;
    dup[1] = 3;
    s.pool.free_stack = dup;
    s.pool.free_top = 1;

    var d = try analyze(testing.allocator, &s);
    defer freeDiagnostic(testing.allocator, &d);

    try testing.expect(!d.invariant_holds);
    var seen = false;
    for (d.violations) |v| {
        if (std.mem.eql(u8, v.kind, "duplicate_in_free_stack")) seen = true;
    }
    try testing.expect(seen);
}

test "shared prefix counted correctly" {
    // 4 pages, 2 requests share page 0. refcount[0]=2, refcount[1]=1, refcount[2]=1, 3=0.
    var headers = try testing.allocator.alloc(snap.PageHeader, 4);
    headers[0] = .{ .page_id = 0, .ref_count = 2, .backend_offset = 0 };
    headers[1] = .{ .page_id = 1, .ref_count = 1, .backend_offset = 16 };
    headers[2] = .{ .page_id = 2, .ref_count = 1, .backend_offset = 32 };
    headers[3] = .{ .page_id = 3, .ref_count = 0, .backend_offset = 48 };
    var free_stack = try testing.allocator.alloc(u32, 1);
    free_stack[0] = 3;

    var r0p = try testing.allocator.alloc(u32, 2);
    r0p[0] = 0;
    r0p[1] = 1;
    var r1p = try testing.allocator.alloc(u32, 2);
    r1p[0] = 0;
    r1p[1] = 2;

    var requests = try testing.allocator.alloc(snap.Request, 2);
    requests[0] = .{ .slot = 0, .pages = r0p, .n_pages = 2, .last_page_len = 16 };
    requests[1] = .{ .slot = 1, .pages = r1p, .n_pages = 2, .last_page_len = 8 };

    var in_use = try testing.allocator.alloc(bool, 4);
    in_use[0] = true;
    in_use[1] = true;
    in_use[2] = false;
    in_use[3] = false;

    var s: snap.Snapshot = .{
        .version = try testing.allocator.dupe(u8, "1.0"),
        .kind = try testing.allocator.dupe(u8, "paged_kv_snapshot"),
        .pool = .{
            .num_pages = 4,
            .page_size = 16,
            .max_requests = 4,
            .max_pages_per_request = 2,
            .headers = headers,
            .free_stack = free_stack,
            .free_top = 0,
        },
        .table = .{ .in_use = in_use, .requests = requests },
    };
    defer snap.freeSnapshot(testing.allocator, &s);

    var d = try analyze(testing.allocator, &s);
    defer freeDiagnostic(testing.allocator, &d);

    try testing.expect(d.invariant_holds);
    try testing.expectEqual(@as(u32, 1), d.metrics.shared_prefix_pages);
    try testing.expectEqual(@as(u32, 2), d.metrics.max_refcount);
}
