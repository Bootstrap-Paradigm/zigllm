// dispatch_plan.zig — Our own native DispatchPlan artifact format.
//
// NOT forced to IREE vmfb. Manifest.Artifacts references either:
//   - our .plan (this format): PCKC id sequence + buffer table + event deps
//   - IREE .vmfb: via --engine=iree path
// Both are legal DispatchPlan artifacts. Loader inspects magic bytes.
//
// Binary format v1 (little-endian):
//   magic: "ZLPL" (4 bytes)
//   version: u16
//   logical_program_id_len: u16
//   logical_program_id: [len]
//   entry_count: u32
//   entries: [entry_count] DispatchEntry:
//     signature_char: u8
//     effect: u8
//     kernel_id_len: u16; kernel_id: [len]
//     input_count: u16; inputs: [count]u32
//     output_count: u16; outputs: [count]u32
// Aggressive simplicity; no weight embedding (weights live in separate
// safetensors/gguf file), no buffer layout (Phase L₃ memory_plan extends).

const std = @import("std");
const schedule_mod = @import("../ir/pass/schedule.zig");

pub const MAGIC: []const u8 = "ZLPL";
pub const VERSION: u16 = 1;

pub fn writeToFile(plan: schedule_mod.DispatchPlan, path: []const u8) !void {
    var file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    try writeTo(plan, file.writer());
}

pub fn writeTo(plan: schedule_mod.DispatchPlan, writer: anytype) !void {
    try writer.writeAll(MAGIC);
    try writer.writeInt(u16, VERSION, .little);
    try writer.writeInt(u16, @intCast(plan.logical_program_id.len), .little);
    try writer.writeAll(plan.logical_program_id);
    try writer.writeInt(u32, @intCast(plan.entries.len), .little);
    for (plan.entries) |e| {
        try writer.writeByte(e.signature_char);
        try writer.writeByte(@intFromEnum(e.effect));
        try writer.writeInt(u16, @intCast(e.kernel_id.len), .little);
        try writer.writeAll(e.kernel_id);
        try writer.writeInt(u16, @intCast(e.input_values.len), .little);
        for (e.input_values) |vid| try writer.writeInt(u32, vid, .little);
        try writer.writeInt(u16, @intCast(e.output_values.len), .little);
        for (e.output_values) |vid| try writer.writeInt(u32, vid, .little);
    }
}

pub const Header = struct {
    version: u16,
    logical_program_id: []const u8,
    entry_count: u32,
};

/// Read just the header + counts; full entry loading done on demand.
pub fn readHeader(reader: anytype, allocator: std.mem.Allocator) !Header {
    var magic: [4]u8 = undefined;
    _ = try reader.readAll(&magic);
    if (!std.mem.eql(u8, &magic, MAGIC)) return error.InvalidMagic;
    const version = try reader.readInt(u16, .little);
    const lpi_len = try reader.readInt(u16, .little);
    const lpi = try allocator.alloc(u8, lpi_len);
    _ = try reader.readAll(lpi);
    const entry_count = try reader.readInt(u32, .little);
    return .{ .version = version, .logical_program_id = lpi, .entry_count = entry_count };
}

test "round-trip write → read header" {
    const tensor = @import("../ir/tensor.zig");
    const graph_mod = @import("../ir/graph.zig");
    const classify_mod = @import("../ir/pass/classify.zig");
    const a = std.testing.allocator;

    var g = graph_mod.Graph.init(a);
    defer g.deinit();
    const t = tensor.TensorType.init(tensor.Shape.init(&[_]i64{ 4, 512 }), .f16, .activation);
    const x = try g.addValue(t, graph_mod.NONE, "%in");
    _ = try g.addNode(.rms_norm, .{}, &[_]graph_mod.ValueId{x}, &[_]tensor.TensorType{t});
    _ = try g.addNode(.matmul, .{}, &[_]graph_mod.ValueId{ x, x }, &[_]tensor.TensorType{t});
    try g.setLogicalProgramId("rtrip_test_v1");

    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    var plan = try schedule_mod.run(&g, cls, a);
    defer plan.deinit();

    var buf: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try writeTo(plan, fbs.writer());

    var read_fbs = std.io.fixedBufferStream(fbs.getWritten());
    const header = try readHeader(read_fbs.reader(), a);
    defer a.free(header.logical_program_id);
    try std.testing.expectEqual(VERSION, header.version);
    try std.testing.expectEqualStrings("rtrip_test_v1", header.logical_program_id);
    try std.testing.expectEqual(@as(u32, 2), header.entry_count);
}
