// lora_loader.zig — Load LoRA adapter weights from a safetensors file into
// AdapterSlot pointers consumable by the runtime hot-swap path.
//
// Expected safetensors layout (HuggingFace PEFT convention):
//   <base_weight_name>.lora_A.weight  → [in_features, rank]
//   <base_weight_name>.lora_B.weight  → [rank, out_features]
// Both tensors per adapted weight. For each pair, we produce one
// LoraWeightBinding record that the AdapterSwap registry consumes.

const std = @import("std");
const st = @import("safetensors_reader.zig");
const tensor = @import("../ir/tensor.zig");

pub const LoraWeightBinding = struct {
    base_weight_symbol: []const u8, // e.g., "blk.0.attn_output.weight"
    lora_a_offset: u64, // byte offset in safetensors file
    lora_b_offset: u64,
    lora_a_bytes: u64,
    lora_b_bytes: u64,
    in_features: u32,
    out_features: u32,
    rank: u32,
    dtype: tensor.DType,
};

pub const LoraAdapterSet = struct {
    arena: *std.heap.ArenaAllocator,
    parent: std.mem.Allocator,
    adapter_id: []const u8,
    bindings: []LoraWeightBinding,
    source_path: []const u8,

    pub fn deinit(self: *LoraAdapterSet) void {
        self.arena.deinit();
        self.parent.destroy(self.arena);
    }

    /// Find binding for a given base weight symbol, if any.
    pub fn find(self: *const LoraAdapterSet, base_symbol: []const u8) ?LoraWeightBinding {
        for (self.bindings) |b| {
            if (std.mem.eql(u8, b.base_weight_symbol, base_symbol)) return b;
        }
        return null;
    }
};

/// Parse a safetensors file and group its tensors into LoRA A/B pairs.
/// Returns the pairs keyed by the base weight name they adapt.
pub fn loadAdapter(
    path: []const u8,
    adapter_id: []const u8,
    allocator: std.mem.Allocator,
) !LoraAdapterSet {
    var safetensors = try st.readFile(path, allocator);
    errdefer safetensors.deinit();

    const arena_ptr = try allocator.create(std.heap.ArenaAllocator);
    arena_ptr.* = std.heap.ArenaAllocator.init(allocator);
    errdefer {
        arena_ptr.deinit();
        allocator.destroy(arena_ptr);
    }
    const a = arena_ptr.allocator();

    // Pass 1: collect candidate lora_A / lora_B tensors.
    const AB = struct {
        a_entry: ?st.TensorEntry = null,
        b_entry: ?st.TensorEntry = null,
    };
    var by_base = std.StringHashMap(AB).init(a);

    for (safetensors.entries) |e| {
        const parsed = splitLoraName(e.name) orelse continue;
        const base = try a.dupe(u8, parsed.base);
        var existing = by_base.get(base) orelse AB{};
        switch (parsed.kind) {
            .a => existing.a_entry = e,
            .b => existing.b_entry = e,
        }
        try by_base.put(base, existing);
    }

    var bindings: std.ArrayList(LoraWeightBinding) = .{};
    var it = by_base.iterator();
    while (it.next()) |kv| {
        const pair = kv.value_ptr.*;
        const a_e = pair.a_entry orelse continue;
        const b_e = pair.b_entry orelse continue;

        // Shape consistency: A [in, rank], B [rank, out].
        if (a_e.shape.rank < 2 or b_e.shape.rank < 2) continue;
        const in_features: u32 = @intCast(a_e.shape.dims[0]);
        const a_rank_dim: u32 = @intCast(a_e.shape.dims[1]);
        const b_rank_dim: u32 = @intCast(b_e.shape.dims[0]);
        const out_features: u32 = @intCast(b_e.shape.dims[1]);
        if (a_rank_dim != b_rank_dim) continue; // bad pair

        try bindings.append(a, .{
            .base_weight_symbol = try a.dupe(u8, kv.key_ptr.*),
            .lora_a_offset = a_e.data_offset_abs,
            .lora_b_offset = b_e.data_offset_abs,
            .lora_a_bytes = a_e.data_size,
            .lora_b_bytes = b_e.data_size,
            .in_features = in_features,
            .out_features = out_features,
            .rank = a_rank_dim,
            .dtype = a_e.dtype,
        });
    }

    // safetensors itself is now redundant (we've copied what we need).
    safetensors.deinit();

    return .{
        .arena = arena_ptr,
        .parent = allocator,
        .adapter_id = try a.dupe(u8, adapter_id),
        .bindings = try bindings.toOwnedSlice(a),
        .source_path = try a.dupe(u8, path),
    };
}

const LoraKind = enum { a, b };
const SplitName = struct { base: []const u8, kind: LoraKind };

/// Parse "<base>.lora_A.weight" or "<base>.lora_B.weight". Returns null if
/// the name doesn't match the PEFT convention.
fn splitLoraName(name: []const u8) ?SplitName {
    const a_suffix = ".lora_A.weight";
    const b_suffix = ".lora_B.weight";
    if (std.mem.endsWith(u8, name, a_suffix)) {
        return .{ .base = name[0 .. name.len - a_suffix.len], .kind = .a };
    }
    if (std.mem.endsWith(u8, name, b_suffix)) {
        return .{ .base = name[0 .. name.len - b_suffix.len], .kind = .b };
    }
    return null;
}

// ============================================================
// Tests
// ============================================================

test "lora loader: splitLoraName parses PEFT convention" {
    const a = splitLoraName("model.layers.0.self_attn.q_proj.lora_A.weight") orelse return error.NotLora;
    try std.testing.expectEqualStrings("model.layers.0.self_attn.q_proj", a.base);
    try std.testing.expectEqual(LoraKind.a, a.kind);

    const b = splitLoraName("blk.0.ffn_down.lora_B.weight") orelse return error.NotLora;
    try std.testing.expectEqualStrings("blk.0.ffn_down", b.base);
    try std.testing.expectEqual(LoraKind.b, b.kind);

    try std.testing.expectEqual(@as(?SplitName, null), splitLoraName("model.weight"));
    try std.testing.expectEqual(@as(?SplitName, null), splitLoraName("model.layers.0.lora_C.weight"));
}

test "lora loader: synthetic safetensors round-trip" {
    // We build a synthetic safetensors file in memory and parse it. This
    // exercises the pair-matching logic without needing a real PEFT file.
    const a = std.testing.allocator;
    const tmp_path = "test_lora_tmp.safetensors";
    defer std.fs.cwd().deleteFile(tmp_path) catch {};

    // Minimal header: two tensors (A and B) for one base weight.
    //   "blk.0.attn_output.lora_A.weight": dtype F16, shape [512, 8], offsets [0, 8192]
    //   "blk.0.attn_output.lora_B.weight": dtype F16, shape [8, 2048], offsets [8192, 40960]
    const header_json =
        \\{
        \\  "blk.0.attn_output.lora_A.weight": {"dtype":"F16","shape":[512,8],"data_offsets":[0,8192]},
        \\  "blk.0.attn_output.lora_B.weight": {"dtype":"F16","shape":[8,2048],"data_offsets":[8192,40960]}
        \\}
    ;

    // Write header_length + header + 40960 zero bytes of "data"
    const file = try std.fs.cwd().createFile(tmp_path, .{});
    defer file.close();
    var writer = file.deprecatedWriter();
    try writer.writeInt(u64, header_json.len, .little);
    try writer.writeAll(header_json);
    try writer.writeByteNTimes(0, 40960);

    var adapter = try loadAdapter(tmp_path, "test_adapter_v1", a);
    defer adapter.deinit();

    try std.testing.expectEqualStrings("test_adapter_v1", adapter.adapter_id);
    try std.testing.expectEqual(@as(usize, 1), adapter.bindings.len);

    const b = adapter.bindings[0];
    try std.testing.expectEqualStrings("blk.0.attn_output", b.base_weight_symbol);
    try std.testing.expectEqual(@as(u32, 512), b.in_features);
    try std.testing.expectEqual(@as(u32, 8), b.rank);
    try std.testing.expectEqual(@as(u32, 2048), b.out_features);
    try std.testing.expectEqual(tensor.DType.f16, b.dtype);
    try std.testing.expectEqual(@as(u64, 8192), b.lora_a_bytes);
    try std.testing.expectEqual(@as(u64, 32768), b.lora_b_bytes);
}

test "lora loader: orphan A or B is ignored (not a valid pair)" {
    const a = std.testing.allocator;
    const tmp = "test_lora_orphan.safetensors";
    defer std.fs.cwd().deleteFile(tmp) catch {};

    const header_json =
        \\{"blk.0.attn_output.lora_A.weight":{"dtype":"F16","shape":[512,8],"data_offsets":[0,8192]}}
    ;
    const file = try std.fs.cwd().createFile(tmp, .{});
    defer file.close();
    var writer = file.deprecatedWriter();
    try writer.writeInt(u64, header_json.len, .little);
    try writer.writeAll(header_json);
    try writer.writeByteNTimes(0, 8192);

    var adapter = try loadAdapter(tmp, "orphan_adapter", a);
    defer adapter.deinit();
    // No valid (A,B) pair → zero bindings.
    try std.testing.expectEqual(@as(usize, 0), adapter.bindings.len);
}

test "lora loader: mismatched ranks cause pair to be rejected" {
    const a = std.testing.allocator;
    const tmp = "test_lora_mismatch.safetensors";
    defer std.fs.cwd().deleteFile(tmp) catch {};

    // A's rank_dim=8, B's rank_dim=16 — inconsistent
    const header_json =
        \\{
        \\  "blk.0.ffn_down.lora_A.weight":{"dtype":"F16","shape":[512,8],"data_offsets":[0,8192]},
        \\  "blk.0.ffn_down.lora_B.weight":{"dtype":"F16","shape":[16,2048],"data_offsets":[8192,73728]}
        \\}
    ;
    const file = try std.fs.cwd().createFile(tmp, .{});
    defer file.close();
    var writer = file.deprecatedWriter();
    try writer.writeInt(u64, header_json.len, .little);
    try writer.writeAll(header_json);
    try writer.writeByteNTimes(0, 73728);

    var adapter = try loadAdapter(tmp, "mismatch_adapter", a);
    defer adapter.deinit();
    try std.testing.expectEqual(@as(usize, 0), adapter.bindings.len);
}

test "lora loader: multiple base-weight pairs all enumerated" {
    const a = std.testing.allocator;
    const tmp = "test_lora_multi.safetensors";
    defer std.fs.cwd().deleteFile(tmp) catch {};

    const header_json =
        \\{
        \\  "blk.0.attn_output.lora_A.weight":{"dtype":"F16","shape":[512,8],"data_offsets":[0,8192]},
        \\  "blk.0.attn_output.lora_B.weight":{"dtype":"F16","shape":[8,2048],"data_offsets":[8192,40960]},
        \\  "blk.1.attn_output.lora_A.weight":{"dtype":"F16","shape":[512,8],"data_offsets":[40960,49152]},
        \\  "blk.1.attn_output.lora_B.weight":{"dtype":"F16","shape":[8,2048],"data_offsets":[49152,81920]}
        \\}
    ;
    const file = try std.fs.cwd().createFile(tmp, .{});
    defer file.close();
    var writer = file.deprecatedWriter();
    try writer.writeInt(u64, header_json.len, .little);
    try writer.writeAll(header_json);
    try writer.writeByteNTimes(0, 81920);

    var adapter = try loadAdapter(tmp, "multi_layer_adapter", a);
    defer adapter.deinit();
    try std.testing.expectEqual(@as(usize, 2), adapter.bindings.len);
    try std.testing.expect(adapter.find("blk.0.attn_output") != null);
    try std.testing.expect(adapter.find("blk.1.attn_output") != null);
}
