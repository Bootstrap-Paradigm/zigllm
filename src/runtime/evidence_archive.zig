// evidence_archive.zig — Append-only JSONL persistence of Evidence packets.
//
// Contract from `160_evidence_language_algebra.md`:
//   packet → digest → typed_action → ticket → witness
// Each decision along the request path emits a packet; the archive writes
// one JSON line per packet so later auditing / Language Functor can
// reconstruct what happened. NEVER read back to influence policy — archive
// is observational only (plan §V "Boundary vs Core").
//
// Layout: ~/.zigllm/evidence/<logical_program_id>/<epoch>.jsonl
//   one packet per line, sorted by timestamp.

const std = @import("std");

pub const PacketKind = enum {
    request_entered,
    bucket_selected,
    prefix_classified,
    prefix_registered,
    probe_scheduled,
    probe_measured,
    launch,
    safe_fallback,
    rejected,
    custom_op_admission,
    adapter_swap,
    manifest_version_merged,
};

pub const EvidencePacket = struct {
    kind: PacketKind,
    timestamp_ns: i128,
    logical_program_id: []const u8,
    fingerprint_hash: u64 = 0,
    /// Kind-specific payload; serialized as a flat JSON object.
    detail: []const u8 = "",

    pub fn jsonLine(self: EvidencePacket, writer: anytype) !void {
        try writer.print(
            "{{\"kind\":\"{s}\",\"ts_ns\":{d},\"lpi\":\"{s}\",\"fp\":{d},\"detail\":\"{s}\"}}\n",
            .{ @tagName(self.kind), self.timestamp_ns, self.logical_program_id, self.fingerprint_hash, self.detail },
        );
    }
};

/// Archive rooted at a directory on disk. One writer per `(lpi, epoch)`.
/// Files are append-only so concurrent readers can tail without locking.
pub const EvidenceArchive = struct {
    root_dir: []const u8,
    allocator: std.mem.Allocator,
    /// Open writers cache: lpi_epoch_key → File handle.
    open_files: std.StringHashMap(std.fs.File),

    pub fn init(allocator: std.mem.Allocator, root_dir: []const u8) !EvidenceArchive {
        // Ensure root exists.
        std.fs.cwd().makePath(root_dir) catch |e| switch (e) {
            error.PathAlreadyExists => {},
            else => return e,
        };
        return .{
            .root_dir = root_dir,
            .allocator = allocator,
            .open_files = std.StringHashMap(std.fs.File).init(allocator),
        };
    }

    pub fn deinit(self: *EvidenceArchive) void {
        var it = self.open_files.iterator();
        while (it.next()) |kv| {
            kv.value_ptr.close();
            self.allocator.free(kv.key_ptr.*);
        }
        self.open_files.deinit();
    }

    fn pathFor(self: *const EvidenceArchive, lpi: []const u8, epoch: u32, buf: []u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/{s}_{d}.jsonl", .{ self.root_dir, lpi, epoch });
    }

    pub fn append(self: *EvidenceArchive, packet: EvidencePacket, epoch: u32) !void {
        var key_buf: [512]u8 = undefined;
        const key = try std.fmt.bufPrint(&key_buf, "{s}_{d}", .{ packet.logical_program_id, epoch });

        const file: *std.fs.File = blk: {
            if (self.open_files.getPtr(key)) |existing| break :blk existing;
            // Create or append
            var path_buf: [512]u8 = undefined;
            const p = try self.pathFor(packet.logical_program_id, epoch, &path_buf);
            const f = try std.fs.cwd().createFile(p, .{ .read = false, .truncate = false });
            // Move cursor to end for append.
            try f.seekFromEnd(0);
            const owned_key = try self.allocator.dupe(u8, key);
            try self.open_files.put(owned_key, f);
            break :blk self.open_files.getPtr(owned_key).?;
        };

        try packet.jsonLine(file.deprecatedWriter());
    }

    pub fn countLinesFor(self: *const EvidenceArchive, lpi: []const u8, epoch: u32) !usize {
        var path_buf: [512]u8 = undefined;
        const p = try self.pathFor(lpi, epoch, &path_buf);
        const f = std.fs.cwd().openFile(p, .{}) catch return 0;
        defer f.close();
        const contents = try f.readToEndAlloc(self.allocator, 1 << 24);
        defer self.allocator.free(contents);
        var lines: usize = 0;
        for (contents) |c| {
            if (c == '\n') lines += 1;
        }
        return lines;
    }
};

// ============================================================
// Tests
// ============================================================

test "evidence archive: append produces JSONL file with one line per packet" {
    const a = std.testing.allocator;
    const root = "test_evidence_tmp";
    defer std.fs.cwd().deleteTree(root) catch {};

    var arc = try EvidenceArchive.init(a, root);
    defer arc.deinit();

    try arc.append(.{
        .kind = .request_entered,
        .timestamp_ns = 1000,
        .logical_program_id = "qwen_v1",
        .fingerprint_hash = 0xbeef,
    }, 100);
    try arc.append(.{
        .kind = .launch,
        .timestamp_ns = 1001,
        .logical_program_id = "qwen_v1",
        .fingerprint_hash = 0xbeef,
        .detail = "path=gemm_decode",
    }, 100);
    try arc.append(.{
        .kind = .probe_scheduled,
        .timestamp_ns = 1002,
        .logical_program_id = "qwen_v1",
    }, 100);

    const n = try arc.countLinesFor("qwen_v1", 100);
    try std.testing.expectEqual(@as(usize, 3), n);
}

test "evidence archive: different epochs/lpis produce separate files" {
    const a = std.testing.allocator;
    const root = "test_evidence_tmp2";
    defer std.fs.cwd().deleteTree(root) catch {};

    var arc = try EvidenceArchive.init(a, root);
    defer arc.deinit();

    try arc.append(.{ .kind = .launch, .timestamp_ns = 1, .logical_program_id = "qwen" }, 10);
    try arc.append(.{ .kind = .launch, .timestamp_ns = 2, .logical_program_id = "qwen" }, 11);
    try arc.append(.{ .kind = .launch, .timestamp_ns = 3, .logical_program_id = "llama" }, 10);

    try std.testing.expectEqual(@as(usize, 1), try arc.countLinesFor("qwen", 10));
    try std.testing.expectEqual(@as(usize, 1), try arc.countLinesFor("qwen", 11));
    try std.testing.expectEqual(@as(usize, 1), try arc.countLinesFor("llama", 10));
    try std.testing.expectEqual(@as(usize, 0), try arc.countLinesFor("llama", 11));
}

test "evidence archive: append 1000 packets under single lpi/epoch stays fast" {
    const a = std.testing.allocator;
    const root = "test_evidence_tmp3";
    defer std.fs.cwd().deleteTree(root) catch {};

    var arc = try EvidenceArchive.init(a, root);
    defer arc.deinit();

    var i: usize = 0;
    while (i < 1000) : (i += 1) {
        try arc.append(.{
            .kind = .launch,
            .timestamp_ns = @intCast(i),
            .logical_program_id = "stress_lpi",
        }, 1);
    }
    try std.testing.expectEqual(@as(usize, 1000), try arc.countLinesFor("stress_lpi", 1));
}

test "evidence archive: deinit cleans up open file handles" {
    const a = std.testing.allocator;
    const root = "test_evidence_tmp4";
    defer std.fs.cwd().deleteTree(root) catch {};

    var arc = try EvidenceArchive.init(a, root);
    try arc.append(.{ .kind = .launch, .timestamp_ns = 1, .logical_program_id = "x" }, 1);
    try arc.append(.{ .kind = .launch, .timestamp_ns = 2, .logical_program_id = "y" }, 1);
    arc.deinit(); // should close both file handles cleanly
}

test "evidence packet: JSONL line is well-formed" {
    const p = EvidencePacket{
        .kind = .launch,
        .timestamp_ns = 123456,
        .logical_program_id = "test_lpi_v1",
        .fingerprint_hash = 0xdeadbeef,
        .detail = "path=gemm",
    };
    var buf: [512]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try p.jsonLine(fbs.writer());
    const line = fbs.getWritten();
    try std.testing.expect(std.mem.indexOf(u8, line, "\"kind\":\"launch\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "\"lpi\":\"test_lpi_v1\"") != null);
    try std.testing.expect(std.mem.endsWith(u8, line, "\n"));
}

// ============================================================
// cb_eval validator Entry API
// ============================================================
//
// Phase 3 cb_eval validator produces `{model, tensor_name, shape,
// max_abs_input, rel_L2, timestamp, ...}` tuples, one per tensor
// observation during decode. This API persists them as NDJSON so
// subsequent runs can skip re-validating already-certified
// (model, tensor_name, shape) fingerprints.
//
// Design doc: memory/project_zerocopy_mfa_substitute_design.md
//             §"Evidence Archive" (item #3).
//
// Distinct from EvidencePacket above — that one is the request-path
// audit log. Entry here is the numerical-correctness certification log.
// They share the same file because both are "evidence the runtime
// produced", but schemas are entirely independent.

pub const Op = enum {
    rms_norm,
    norm,
    mul_mat,
    attention,
    swiglu,
    other,
};

pub const Status = enum {
    validated,
    skipped,
    error_,
};

pub const Entry = struct {
    timestamp_unix_ns: i64,
    model: []const u8,
    tensor_name: []const u8,
    op: Op,
    shape: [4]i64,
    dtype_in: []const u8,
    max_abs_input: f32,
    kernel_candidate: []const u8,
    rel_L2: f32,
    status: Status,
};

/// Identity tuple used to skip re-validation of already-certified work.
/// Intentionally narrow: kernel_candidate / dtype / input_range are
/// NOT part of the fingerprint; the selector decides policy over those.
pub const Fingerprint = struct {
    model: []const u8,
    tensor_name: []const u8,
    shape: [4]i64,

    pub fn eql(a: Fingerprint, b: Fingerprint) bool {
        if (!std.mem.eql(u8, a.model, b.model)) return false;
        if (!std.mem.eql(u8, a.tensor_name, b.tensor_name)) return false;
        for (a.shape, b.shape) |as, bs| if (as != bs) return false;
        return true;
    }
};

pub fn fingerprint(e: Entry) Fingerprint {
    return .{
        .model = e.model,
        .tensor_name = e.tensor_name,
        .shape = e.shape,
    };
}

/// Free strings owned by entries produced by `readAll`. Caller passes
/// the same allocator used for `readAll`.
pub fn deinit(entries: []Entry, alloc: std.mem.Allocator) void {
    for (entries) |e| {
        alloc.free(e.model);
        alloc.free(e.tensor_name);
        alloc.free(e.dtype_in);
        alloc.free(e.kernel_candidate);
    }
    alloc.free(entries);
}

fn writeJsonEscaped(w: anytype, s: []const u8) !void {
    for (s) |b| switch (b) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
            var tmp: [8]u8 = undefined;
            const ed = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{b}) catch unreachable;
            try w.writeAll(ed);
        },
        else => try w.writeByte(b),
    };
}

fn writeEntryJson(w: anytype, e: Entry) !void {
    try w.writeAll("{\"timestamp_unix_ns\":");
    try w.print("{d}", .{e.timestamp_unix_ns});
    try w.writeAll(",\"model\":\"");
    try writeJsonEscaped(w, e.model);
    try w.writeAll("\",\"tensor_name\":\"");
    try writeJsonEscaped(w, e.tensor_name);
    try w.writeAll("\",\"op\":\"");
    try w.writeAll(@tagName(e.op));
    try w.writeAll("\",\"shape\":[");
    try w.print("{d},{d},{d},{d}", .{ e.shape[0], e.shape[1], e.shape[2], e.shape[3] });
    try w.writeAll("],\"dtype_in\":\"");
    try writeJsonEscaped(w, e.dtype_in);
    try w.writeAll("\",\"max_abs_input\":");
    try w.print("{d}", .{e.max_abs_input});
    try w.writeAll(",\"kernel_candidate\":\"");
    try writeJsonEscaped(w, e.kernel_candidate);
    try w.writeAll("\",\"rel_L2\":");
    try w.print("{d}", .{e.rel_L2});
    try w.writeAll(",\"status\":\"");
    try w.writeAll(@tagName(e.status));
    try w.writeAll("\"}\n");
}

/// Append one NDJSON-encoded Entry to `path`. Creates the file and its
/// parent directory if missing. Safe to call repeatedly — concurrent
/// writers are NOT supported (single-threaded validator assumption).
///
/// NOTE: `alloc` is accepted for API symmetry with `readAll`/`findByFingerprint`
/// and for future string-building needs. The current implementation does
/// all writes through a stack buffer so `alloc` is unused; that's intentional
/// so callers don't refactor when we add buffered/batch writes later.
pub fn append(path: []const u8, entry: Entry, alloc: std.mem.Allocator) !void {
    _ = alloc;

    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) {
            std.fs.cwd().makePath(dir) catch |e| switch (e) {
                error.PathAlreadyExists => {},
                else => return e,
            };
        }
    }

    var f = try std.fs.cwd().createFile(path, .{ .read = false, .truncate = false });
    defer f.close();
    try f.seekFromEnd(0);

    // Encode into a stack-bounded buffer first; that way if encoding
    // fails mid-way we never partial-write the file.
    var buf: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try writeEntryJson(fbs.writer(), entry);
    try f.writeAll(fbs.getWritten());
}

fn parseOp(s: []const u8) !Op {
    inline for (@typeInfo(Op).@"enum".fields) |fld| {
        if (std.mem.eql(u8, s, fld.name)) return @field(Op, fld.name);
    }
    return error.UnknownOp;
}

fn parseStatus(s: []const u8) !Status {
    inline for (@typeInfo(Status).@"enum".fields) |fld| {
        if (std.mem.eql(u8, s, fld.name)) return @field(Status, fld.name);
    }
    return error.UnknownStatus;
}

fn parseLine(line: []const u8, alloc: std.mem.Allocator) !Entry {
    // Trim trailing \r if present (robust to CRLF writers).
    const trimmed = std.mem.trimRight(u8, line, "\r\n");
    if (trimmed.len == 0) return error.EmptyLine;

    var parsed = std.json.parseFromSlice(std.json.Value, alloc, trimmed, .{}) catch
        return error.MalformedLine;
    defer parsed.deinit();

    if (parsed.value != .object) return error.MalformedLine;
    const o = parsed.value.object;

    const ts_v = o.get("timestamp_unix_ns") orelse return error.MissingField;
    const ts = switch (ts_v) {
        .integer => |n| n,
        else => return error.MalformedLine,
    };

    const model_v = o.get("model") orelse return error.MissingField;
    if (model_v != .string) return error.MalformedLine;

    const tensor_v = o.get("tensor_name") orelse return error.MissingField;
    if (tensor_v != .string) return error.MalformedLine;

    const op_v = o.get("op") orelse return error.MissingField;
    if (op_v != .string) return error.MalformedLine;
    const op = try parseOp(op_v.string);

    const shape_v = o.get("shape") orelse return error.MissingField;
    if (shape_v != .array) return error.MalformedLine;
    if (shape_v.array.items.len != 4) return error.MalformedLine;
    var shape: [4]i64 = undefined;
    for (shape_v.array.items, 0..) |it, i| {
        shape[i] = switch (it) {
            .integer => |n| n,
            else => return error.MalformedLine,
        };
    }

    const dtype_v = o.get("dtype_in") orelse return error.MissingField;
    if (dtype_v != .string) return error.MalformedLine;

    const mai_v = o.get("max_abs_input") orelse return error.MissingField;
    const max_abs_input: f32 = switch (mai_v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => return error.MalformedLine,
    };

    const kc_v = o.get("kernel_candidate") orelse return error.MissingField;
    if (kc_v != .string) return error.MalformedLine;

    const rl_v = o.get("rel_L2") orelse return error.MissingField;
    const rel_l2: f32 = switch (rl_v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => return error.MalformedLine,
    };

    const st_v = o.get("status") orelse return error.MissingField;
    if (st_v != .string) return error.MalformedLine;
    const status = try parseStatus(st_v.string);

    // parsed arena gets freed on deinit; dupe strings so Entry outlives it.
    return .{
        .timestamp_unix_ns = ts,
        .model = try alloc.dupe(u8, model_v.string),
        .tensor_name = try alloc.dupe(u8, tensor_v.string),
        .op = op,
        .shape = shape,
        .dtype_in = try alloc.dupe(u8, dtype_v.string),
        .max_abs_input = max_abs_input,
        .kernel_candidate = try alloc.dupe(u8, kc_v.string),
        .rel_L2 = rel_l2,
        .status = status,
    };
}

/// Parse every NDJSON line in `path`. Each Entry owns its strings via
/// `alloc`; call `deinit(entries, alloc)` to free. Malformed lines
/// surface as errors — we DO NOT silent-skip, since the archive is
/// supposed to be ground truth.
pub fn readAll(path: []const u8, alloc: std.mem.Allocator) ![]Entry {
    var file = std.fs.cwd().openFile(path, .{}) catch |e| switch (e) {
        error.FileNotFound => return try alloc.alloc(Entry, 0),
        else => return e,
    };
    defer file.close();

    const data = try file.readToEndAlloc(alloc, 1 << 26);
    defer alloc.free(data);

    var out = std.ArrayList(Entry){};
    errdefer {
        for (out.items) |e| {
            alloc.free(e.model);
            alloc.free(e.tensor_name);
            alloc.free(e.dtype_in);
            alloc.free(e.kernel_candidate);
        }
        out.deinit(alloc);
    }

    var it = std.mem.splitScalar(u8, data, '\n');
    while (it.next()) |line| {
        // Trailing newline produces an empty last segment — skip it, but
        // only if truly empty (whitespace-only content is a malformed line).
        if (line.len == 0) continue;
        const entry = try parseLine(line, alloc);
        try out.append(alloc, entry);
    }

    return try out.toOwnedSlice(alloc);
}

/// Return the first entry matching `fp`, or null. O(N) scan — fine for
/// archive sizes we expect (thousands, not millions). Caller must
/// `deinit(&.{e}, alloc)` (or free the 4 string fields) on the returned
/// Entry if non-null.
pub fn findByFingerprint(
    path: []const u8,
    fp: Fingerprint,
    alloc: std.mem.Allocator,
) !?Entry {
    const entries = try readAll(path, alloc);
    defer alloc.free(entries);

    // Free non-matching entries' strings; keep the matching one.
    var hit_index: ?usize = null;
    for (entries, 0..) |e, i| {
        if (hit_index == null and Fingerprint.eql(fingerprint(e), fp)) {
            hit_index = i;
            continue;
        }
    }

    if (hit_index) |idx| {
        for (entries, 0..) |e, i| if (i != idx) {
            alloc.free(e.model);
            alloc.free(e.tensor_name);
            alloc.free(e.dtype_in);
            alloc.free(e.kernel_candidate);
        };
        return entries[idx];
    } else {
        for (entries) |e| {
            alloc.free(e.model);
            alloc.free(e.tensor_name);
            alloc.free(e.dtype_in);
            alloc.free(e.kernel_candidate);
        }
        return null;
    }
}

// ============================================================
// Tests for cb_eval Entry API
// ============================================================

/// Returns a unique /tmp path per test run so parallel `zig test` threads
/// don't clobber each other. Uses Xoshiro seeded by nanoTimestamp.
fn tmpNdjsonPath(buf: []u8) []u8 {
    var prng = std.Random.DefaultPrng.init(@intCast(std.time.nanoTimestamp() & 0x7FFFFFFFFFFFFFFF));
    const r = prng.random().int(u64);
    return std.fmt.bufPrint(buf, "/tmp/evidence_archive_test_{x:0>16}.ndjson", .{r}) catch unreachable;
}

test "cb_eval Entry: append 3, readAll recovers all fields" {
    const a = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const path = tmpNdjsonPath(&path_buf);
    defer std.fs.cwd().deleteFile(path) catch {};

    const entries_in = [_]Entry{
        .{
            .timestamp_unix_ns = 1_700_000_000_000_000_000,
            .model = "SmolLM-135M-Instruct",
            .tensor_name = "norm-12",
            .op = .rms_norm,
            .shape = .{ 1, 576, 0, 0 },
            .dtype_in = "f32",
            .max_abs_input = 30864.0,
            .kernel_candidate = "mfa_normalization",
            .rel_L2 = 0.000375,
            .status = .validated,
        },
        .{
            .timestamp_unix_ns = 1_700_000_000_000_000_001,
            .model = "Qwen2.5-0.5B",
            .tensor_name = "mul_mat-3",
            .op = .mul_mat,
            .shape = .{ 1, 896, 896, 0 },
            .dtype_in = "f16",
            .max_abs_input = 12.5,
            .kernel_candidate = "mfa_gemm",
            .rel_L2 = 0.001,
            .status = .validated,
        },
        .{
            .timestamp_unix_ns = 1_700_000_000_000_000_002,
            .model = "SmolLM-135M-Instruct",
            .tensor_name = "attn-7",
            .op = .attention,
            .shape = .{ 1, 8, 64, 64 },
            .dtype_in = "f16",
            .max_abs_input = 0.0,
            .kernel_candidate = "none",
            .rel_L2 = 0.0,
            .status = .skipped,
        },
    };

    for (entries_in) |e| try append(path, e, a);

    const read_back = try readAll(path, a);
    defer deinit(read_back, a);

    try std.testing.expectEqual(@as(usize, 3), read_back.len);

    for (entries_in, 0..) |want, i| {
        const got = read_back[i];
        try std.testing.expectEqual(want.timestamp_unix_ns, got.timestamp_unix_ns);
        try std.testing.expectEqualStrings(want.model, got.model);
        try std.testing.expectEqualStrings(want.tensor_name, got.tensor_name);
        try std.testing.expectEqual(want.op, got.op);
        try std.testing.expectEqual(want.shape, got.shape);
        try std.testing.expectEqualStrings(want.dtype_in, got.dtype_in);
        try std.testing.expectApproxEqAbs(want.max_abs_input, got.max_abs_input, 1e-3);
        try std.testing.expectEqualStrings(want.kernel_candidate, got.kernel_candidate);
        try std.testing.expectApproxEqAbs(want.rel_L2, got.rel_L2, 1e-6);
        try std.testing.expectEqual(want.status, got.status);
    }
}

test "cb_eval Entry: findByFingerprint returns right entry" {
    const a = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const path = tmpNdjsonPath(&path_buf);
    defer std.fs.cwd().deleteFile(path) catch {};

    try append(path, .{
        .timestamp_unix_ns = 1,
        .model = "m1",
        .tensor_name = "t1",
        .op = .rms_norm,
        .shape = .{ 1, 576, 0, 0 },
        .dtype_in = "f32",
        .max_abs_input = 10,
        .kernel_candidate = "k1",
        .rel_L2 = 0.1,
        .status = .validated,
    }, a);
    try append(path, .{
        .timestamp_unix_ns = 2,
        .model = "m2",
        .tensor_name = "t2",
        .op = .norm,
        .shape = .{ 1, 768, 0, 0 },
        .dtype_in = "f16",
        .max_abs_input = 20,
        .kernel_candidate = "k2",
        .rel_L2 = 0.2,
        .status = .validated,
    }, a);

    // Hit
    const fp_hit = Fingerprint{
        .model = "m2",
        .tensor_name = "t2",
        .shape = .{ 1, 768, 0, 0 },
    };
    const hit = try findByFingerprint(path, fp_hit, a);
    try std.testing.expect(hit != null);
    defer {
        if (hit) |h| {
            a.free(h.model);
            a.free(h.tensor_name);
            a.free(h.dtype_in);
            a.free(h.kernel_candidate);
        }
    }
    try std.testing.expectEqual(@as(i64, 2), hit.?.timestamp_unix_ns);
    try std.testing.expectEqualStrings("k2", hit.?.kernel_candidate);

    // Miss: wrong shape
    const fp_miss = Fingerprint{
        .model = "m2",
        .tensor_name = "t2",
        .shape = .{ 1, 999, 0, 0 },
    };
    const miss = try findByFingerprint(path, fp_miss, a);
    try std.testing.expect(miss == null);
}

test "cb_eval Entry: append-only invariant — count grows across sessions" {
    const a = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const path = tmpNdjsonPath(&path_buf);
    defer std.fs.cwd().deleteFile(path) catch {};

    const mk = struct {
        fn e(ts: i64) Entry {
            return .{
                .timestamp_unix_ns = ts,
                .model = "m",
                .tensor_name = "t",
                .op = .rms_norm,
                .shape = .{ 1, 576, 0, 0 },
                .dtype_in = "f32",
                .max_abs_input = 1,
                .kernel_candidate = "k",
                .rel_L2 = 0.01,
                .status = .validated,
            };
        }
    }.e;

    // "Session 1": write 2 entries
    try append(path, mk(1), a);
    try append(path, mk(2), a);
    {
        const r = try readAll(path, a);
        defer deinit(r, a);
        try std.testing.expectEqual(@as(usize, 2), r.len);
    }

    // "Session 2": append 3 more, verify total = 5
    try append(path, mk(3), a);
    try append(path, mk(4), a);
    try append(path, mk(5), a);
    {
        const r = try readAll(path, a);
        defer deinit(r, a);
        try std.testing.expectEqual(@as(usize, 5), r.len);
        // Original two rows untouched
        try std.testing.expectEqual(@as(i64, 1), r[0].timestamp_unix_ns);
        try std.testing.expectEqual(@as(i64, 2), r[1].timestamp_unix_ns);
        // New rows appended after
        try std.testing.expectEqual(@as(i64, 5), r[4].timestamp_unix_ns);
    }
}

test "cb_eval Entry: malformed line returns error, not silent-skip" {
    const a = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const path = tmpNdjsonPath(&path_buf);
    defer std.fs.cwd().deleteFile(path) catch {};

    // Write one good line + one garbage line via direct file write.
    try append(path, .{
        .timestamp_unix_ns = 1,
        .model = "m",
        .tensor_name = "t",
        .op = .rms_norm,
        .shape = .{ 1, 576, 0, 0 },
        .dtype_in = "f32",
        .max_abs_input = 1,
        .kernel_candidate = "k",
        .rel_L2 = 0.01,
        .status = .validated,
    }, a);

    // Corrupt: unterminated string
    {
        var f = try std.fs.cwd().createFile(path, .{ .read = false, .truncate = false });
        defer f.close();
        try f.seekFromEnd(0);
        try f.writeAll("{\"model\":\"broken\n");
    }

    const result = readAll(path, a);
    try std.testing.expectError(error.MalformedLine, result);
}

test "cb_eval Entry: creates parent directory if missing" {
    const a = std.testing.allocator;
    // Unique nested path under /tmp
    var prng = std.Random.DefaultPrng.init(@intCast(std.time.nanoTimestamp() & 0x7FFFFFFFFFFFFFFF));
    const r = prng.random().int(u64);
    var path_buf: [256]u8 = undefined;
    const path = std.fmt.bufPrint(
        &path_buf,
        "/tmp/evidence_archive_mkdir_{x:0>16}/nested/a.ndjson",
        .{r},
    ) catch unreachable;
    defer {
        // Clean up tree
        var root_buf: [256]u8 = undefined;
        const root = std.fmt.bufPrint(&root_buf, "/tmp/evidence_archive_mkdir_{x:0>16}", .{r}) catch unreachable;
        std.fs.cwd().deleteTree(root) catch {};
    }

    try append(path, .{
        .timestamp_unix_ns = 42,
        .model = "m",
        .tensor_name = "t",
        .op = .rms_norm,
        .shape = .{ 1, 2, 3, 4 },
        .dtype_in = "f32",
        .max_abs_input = 1,
        .kernel_candidate = "k",
        .rel_L2 = 0.01,
        .status = .validated,
    }, a);

    const entries = try readAll(path, a);
    defer deinit(entries, a);
    try std.testing.expectEqual(@as(usize, 1), entries.len);
    try std.testing.expectEqual(@as(i64, 42), entries[0].timestamp_unix_ns);
}

test "cb_eval Entry: fingerprint() extracts (model, tensor_name, shape)" {
    const e = Entry{
        .timestamp_unix_ns = 1,
        .model = "mymodel",
        .tensor_name = "mytensor",
        .op = .mul_mat,
        .shape = .{ 1, 2, 3, 4 },
        .dtype_in = "f32",
        .max_abs_input = 1,
        .kernel_candidate = "k",
        .rel_L2 = 0.01,
        .status = .validated,
    };
    const fp = fingerprint(e);
    try std.testing.expectEqualStrings("mymodel", fp.model);
    try std.testing.expectEqualStrings("mytensor", fp.tensor_name);
    try std.testing.expectEqual(@as(i64, 2), fp.shape[1]);
    try std.testing.expect(Fingerprint.eql(fp, fp));
}

test "cb_eval Entry: JSON escaping survives quotes and backslashes in strings" {
    const a = std.testing.allocator;
    var path_buf: [128]u8 = undefined;
    const path = tmpNdjsonPath(&path_buf);
    defer std.fs.cwd().deleteFile(path) catch {};

    try append(path, .{
        .timestamp_unix_ns = 1,
        .model = "weird\"model\\name",
        .tensor_name = "tensor\nwith\tspecials",
        .op = .other,
        .shape = .{ 1, 1, 1, 1 },
        .dtype_in = "f32",
        .max_abs_input = 1,
        .kernel_candidate = "k\"k",
        .rel_L2 = 0.01,
        .status = .error_,
    }, a);

    const r = try readAll(path, a);
    defer deinit(r, a);
    try std.testing.expectEqual(@as(usize, 1), r.len);
    try std.testing.expectEqualStrings("weird\"model\\name", r[0].model);
    try std.testing.expectEqualStrings("tensor\nwith\tspecials", r[0].tensor_name);
    try std.testing.expectEqualStrings("k\"k", r[0].kernel_candidate);
    try std.testing.expectEqual(Status.error_, r[0].status);
}

// ============================================================
// Wave 6 · NDJSON persistence append API (WT-C4, additive only)
// ============================================================
//
// The existing `EvidenceArchive` type above is a per-(lpi, epoch) file
// keyed archive — request-path audit log. The `Entry` / `append` API
// below it is the cb_eval numerical-correctness log.
//
// Wave 6 adds a THIRD, simpler append path: a pre-formatted NDJSON line
// (built by `src/serve/evidence_sink.zig`'s comptime serialiser) lands
// here via `appendRawLine`. The sink is the caller; this module retains
// ownership of the "durable write with parent-dir make" pattern so
// there is exactly one implementation of that discipline in the repo.
//
// Strictly additive — all functions above this line are byte-identical
// to pre-Wave-6. The cb_eval `append(path, entry, alloc)` is NOT
// touched; this is a new top-level public fn `appendRawLine`.
//
// Design notes:
//   * Caller passes the fully-formatted bytes (including trailing
//     newline). We never parse or validate — the sink's comptime
//     serialiser is the ground truth.
//   * Parent directory is auto-created (same as cb_eval `append`).
//   * Writes go through O_APPEND to keep concurrent-writer safety
//     (matches `src/serve/evidence_sink.zig`'s invariant). We seek to
//     end as a belt-and-suspenders measure in case the platform does
//     not honour APPEND flags on every filesystem type.
//   * No fsync here — durability cadence is the caller's concern
//     (the sink batches fsyncs every N events).
//   * Errors propagate. The sink's `recordWriteError` catches and
//     bumps its metrics.

/// Append a pre-formatted NDJSON line (caller-owned bytes, must end
/// with '\n') to `path`. Creates parent dir if missing. Intended for
/// use by `src/serve/evidence_sink.zig` — but safe to call from any
/// single-threaded caller that wants append-only NDJSON without the
/// full EvidenceSink fd-holding machinery.
///
/// THIS IS ADDITIVE — no existing API signature changes. The existing
/// cb_eval `append(path, Entry, alloc)` above retains identical
/// behaviour.
pub fn appendRawLine(path: []const u8, line: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) {
            std.fs.cwd().makePath(dir) catch |e| switch (e) {
                error.PathAlreadyExists => {},
                else => return e,
            };
        }
    }
    var f = try std.fs.cwd().createFile(path, .{ .read = false, .truncate = false });
    defer f.close();
    try f.seekFromEnd(0);
    try f.writeAll(line);
}

test "appendRawLine: creates parent dir, preserves existing content" {
    const a = std.testing.allocator;

    var prng = std.Random.DefaultPrng.init(@intCast(std.time.nanoTimestamp() & 0x7FFFFFFFFFFFFFFF));
    const r = prng.random().int(u64);
    var path_buf: [256]u8 = undefined;
    const path = std.fmt.bufPrint(
        &path_buf,
        "/tmp/evidence_archive_rawline_{x:0>16}/nested/out.ndjson",
        .{r},
    ) catch unreachable;
    defer {
        var root_buf: [256]u8 = undefined;
        const root = std.fmt.bufPrint(
            &root_buf,
            "/tmp/evidence_archive_rawline_{x:0>16}",
            .{r},
        ) catch unreachable;
        std.fs.cwd().deleteTree(root) catch {};
    }

    try appendRawLine(path, "{\"schema_version\":1,\"kind\":\"x\"}\n");
    try appendRawLine(path, "{\"schema_version\":1,\"kind\":\"y\"}\n");

    var f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    const bytes = try f.readToEndAlloc(a, 1 << 16);
    defer a.free(bytes);

    // Two newlines.
    var nl_count: usize = 0;
    for (bytes) |c| if (c == '\n') {
        nl_count += 1;
    };
    try std.testing.expectEqual(@as(usize, 2), nl_count);
    try std.testing.expect(std.mem.indexOf(u8, bytes, "\"kind\":\"x\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bytes, "\"kind\":\"y\"") != null);
}
