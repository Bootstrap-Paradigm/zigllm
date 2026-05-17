// tensor_ipc.zig — Tensor serialization framing for custom-op subprocess IPC.
//
// Contract: input/output tensors crossing the admission lane boundary get
// serialized into a compact binary framing that the subprocess can parse
// without depending on our full Zig codebase. This is the IPC equivalent
// of `safetensors` for a single tensor, sized for quick pipe transfer.
//
// Frame layout (little-endian):
//   magic     [4] = "ZLTI"
//   version   u16 = 1
//   dtype     u8  = {0=f16, 1=bf16, 2=f32, 3=i32, 4=i64, 5=u8}
//   rank      u8  (≤6)
//   dims      [rank] i64
//   data      bytes (rank=0 means scalar; size = prod(dims) × dtype_bytes)
//
// Framing is 8-byte aligned after header; caller is responsible for supplying
// the data buffer. A stream carries >=1 frame; multi-tensor is just concat.

const std = @import("std");

pub const FrameError = error{
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedDtype,
    UnsupportedRank,
    Truncated,
    BufferTooSmall,
};

/// Full dtype taxonomy — covers what LLM systems actually ship in 2025+:
///   full-precision: f16, bf16, f32, f64
///   packed integer: i1, i2, i3, i4 (sub-byte signed, bit-packed)
///                   u1, u2, u3, u4 (unsigned equivalents)
///                   i8, u8, i16, u16, i32, i64
///   low-precision float: fp8_e4m3 (exponent 4 mantissa 3, TRT/H100 style)
///                        fp8_e5m2 (exponent 5 mantissa 2, wider range)
///                        fp4_e2m1 (Blackwell 4-bit float)
///                        nf4      (normalized float 4, QLoRA)
///   ggml blocked:   q4_0 (32 vals / 18 bytes)
///                   q4_1 (32 vals / 20 bytes; adds min)
///                   q4_k (256 vals / 144 bytes; super-block K-quants)
///                   q5_0, q5_1, q5_k
///                   q6_k, q8_0, q8_1, q8_k
///   ggml i-quants:  iq1_s, iq1_m (1.5-1.75 bpw)
///                   iq2_xxs, iq2_xs, iq2_s (~2 bpw)
///                   iq3_xxs, iq3_s (~3 bpw)
///                   iq4_nl, iq4_xs
///   microscaling:   mxfp4 (OCP MX, 4-bit float + shared exponent)
///                   mxfp8
///   bool:           1-bit packed boolean
///
/// bitWidth() returns the *payload* bit width (ignoring block metadata overhead).
/// For exact storage, use `data_bytes` field in the frame — the ONLY reliable
/// way to know a blocked encoding's true size.
pub const IpcDtype = enum(u8) {
    // Canonical high-precision
    f16 = 0,
    bf16 = 1,
    f32 = 2,
    f64 = 3,

    // Integer
    i8 = 10,
    u8 = 11,
    i16 = 12,
    u16 = 13,
    i32 = 14,
    u32 = 15,
    i64 = 16,
    u64 = 17,

    // Sub-byte signed integer (packed)
    i1 = 20,
    i2 = 21,
    i3 = 22,
    i4 = 23,

    // Sub-byte unsigned integer (packed)
    u1 = 30,
    u2 = 31,
    u3 = 32,
    u4 = 33,

    // Low-precision floats
    fp8_e4m3 = 40,
    fp8_e5m2 = 41,
    fp4_e2m1 = 42,
    nf4 = 43,

    // ggml blocked quants
    q4_0 = 50,
    q4_1 = 51,
    q4_k = 52,
    q5_0 = 53,
    q5_1 = 54,
    q5_k = 55,
    q6_k = 56,
    q8_0 = 57,
    q8_1 = 58,
    q8_k = 59,

    // ggml i-quants
    iq1_s = 60,
    iq1_m = 61,
    iq2_xxs = 62,
    iq2_xs = 63,
    iq2_s = 64,
    iq3_xxs = 65,
    iq3_s = 66,
    iq4_nl = 67,
    iq4_xs = 68,

    // Microscaling (OCP MX)
    mxfp4 = 70,
    mxfp8 = 71,

    // Misc
    bool_ = 80,

    /// Payload bit width per element (NOT including block metadata).
    /// Use for roofline/bandwidth math and sanity checks. For exact byte
    /// count, read `data_bytes` in the frame header.
    pub fn bitWidth(self: IpcDtype) f32 {
        return switch (self) {
            .f64, .i64, .u64 => 64.0,
            .f32, .i32, .u32 => 32.0,
            .f16, .bf16, .i16, .u16 => 16.0,
            .i8, .u8 => 8.0,
            .fp8_e4m3, .fp8_e5m2 => 8.0,
            .q8_0, .q8_1, .q8_k => 8.5, // 8 bits + small block overhead
            .q6_k => 6.5625,
            .q5_0, .q5_1, .q5_k => 5.5,
            .iq4_nl, .iq4_xs => 4.5,
            .q4_0, .q4_1, .q4_k, .mxfp4 => 4.5, // 4-bit + ~0.5 bit/val block overhead
            .fp4_e2m1, .nf4, .i4, .u4 => 4.0,
            .iq3_xxs, .iq3_s => 3.25,
            .i3, .u3 => 3.0,
            .iq2_xxs, .iq2_xs, .iq2_s => 2.3125,
            .i2, .u2 => 2.0,
            .iq1_m => 1.75,
            .iq1_s => 1.5,
            .i1, .u1, .bool_ => 1.0,
            .mxfp8 => 8.5,
        };
    }

    /// Legacy helper (integer byte size; rounds UP for sub-byte).
    /// Prefer `bitWidth()` + explicit `data_bytes` for accuracy.
    pub fn byteSize(self: IpcDtype) u8 {
        const bits = self.bitWidth();
        return @intFromFloat(@ceil(bits / 8.0));
    }

    /// Is this a block-quantized format whose byte layout requires explicit
    /// `data_bytes` (i.e., numel × bitWidth won't give you the answer)?
    pub fn isBlocked(self: IpcDtype) bool {
        return switch (self) {
            .q4_0, .q4_1, .q4_k, .q5_0, .q5_1, .q5_k, .q6_k,
            .q8_0, .q8_1, .q8_k,
            .iq1_s, .iq1_m, .iq2_xxs, .iq2_xs, .iq2_s,
            .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs,
            .mxfp4, .mxfp8,
            => true,
            else => false,
        };
    }
};

pub const TensorFrame = struct {
    dtype: IpcDtype,
    rank: u8,
    dims: [6]i64,
    data: []const u8,

    pub fn numel(self: TensorFrame) u64 {
        var n: u64 = 1;
        var i: u8 = 0;
        while (i < self.rank) : (i += 1) {
            n *= @intCast(self.dims[i]);
        }
        return n;
    }

    /// For non-blocked formats: numel × ceil(bitWidth / 8). For blocked
    /// formats (q4_k, iq2_xs, etc.), callers MUST populate `data` with the
    /// authoritative byte length — bitWidth is only a roofline estimate.
    pub fn expectedDataBytes(self: TensorFrame) u64 {
        if (self.dtype.isBlocked()) return self.data.len;
        const bits: f64 = @floatCast(self.dtype.bitWidth());
        const n: f64 = @floatFromInt(self.numel());
        return @intFromFloat(@ceil(n * bits / 8.0));
    }
};

/// v2 layout (explicit data_bytes so blocked formats parse correctly):
///   magic      "ZLTI"   [4]
///   version    u16 = 2
///   dtype      u8
///   rank       u8       (≤6)
///   dims       [rank] i64
///   data_bytes u64
///   data       [data_bytes]
pub const FRAME_VERSION: u16 = 2;

pub fn writeFrame(frame: TensorFrame, writer: anytype) !usize {
    if (frame.rank > 6) return FrameError.UnsupportedRank;
    var written: usize = 0;
    try writer.writeAll("ZLTI");
    written += 4;
    try writer.writeInt(u16, FRAME_VERSION, .little);
    written += 2;
    try writer.writeByte(@intFromEnum(frame.dtype));
    try writer.writeByte(frame.rank);
    written += 2;
    var i: u8 = 0;
    while (i < frame.rank) : (i += 1) {
        try writer.writeInt(i64, frame.dims[i], .little);
        written += 8;
    }
    try writer.writeInt(u64, frame.data.len, .little);
    written += 8;
    // For non-blocked formats sanity-check len matches expected.
    if (!frame.dtype.isBlocked()) {
        const expected = frame.expectedDataBytes();
        if (frame.data.len != expected) return FrameError.Truncated;
    }
    try writer.writeAll(frame.data);
    written += frame.data.len;
    return written;
}

pub fn readFrame(buf: []const u8) !struct { frame: TensorFrame, consumed: usize } {
    if (buf.len < 8) return FrameError.Truncated;
    if (!std.mem.eql(u8, buf[0..4], "ZLTI")) return FrameError.InvalidMagic;
    const version = std.mem.readInt(u16, buf[4..6], .little);
    if (version != FRAME_VERSION) return FrameError.UnsupportedVersion;
    const dtype_raw = buf[6];
    const rank = buf[7];
    if (rank > 6) return FrameError.UnsupportedRank;
    const dtype = std.meta.intToEnum(IpcDtype, dtype_raw) catch return FrameError.UnsupportedDtype;

    const header_size = 8 + @as(usize, rank) * 8 + 8; // +8 for data_bytes u64
    if (buf.len < header_size) return FrameError.Truncated;

    var frame = TensorFrame{
        .dtype = dtype,
        .rank = rank,
        .dims = .{ 0, 0, 0, 0, 0, 0 },
        .data = &.{},
    };
    var i: u8 = 0;
    while (i < rank) : (i += 1) {
        const off = 8 + @as(usize, i) * 8;
        frame.dims[i] = std.mem.readInt(i64, buf[off..][0..8], .little);
    }
    const dbytes_off = 8 + @as(usize, rank) * 8;
    const data_len = std.mem.readInt(u64, buf[dbytes_off..][0..8], .little);
    if (buf.len < header_size + data_len) return FrameError.Truncated;
    frame.data = buf[header_size .. header_size + @as(usize, @intCast(data_len))];

    return .{ .frame = frame, .consumed = header_size + @as(usize, @intCast(data_len)) };
}

/// Serialize multiple frames back-to-back (common for ops with multiple outputs).
pub fn writeFrames(frames: []const TensorFrame, writer: anytype) !usize {
    var total: usize = 0;
    for (frames) |f| total += try writeFrame(f, writer);
    return total;
}

// ============================================================
// Tests
// ============================================================

test "tensor_ipc: round-trip f32 [2,3] tensor" {
    const dims = [_]i64{ 2, 3, 0, 0, 0, 0 };
    const payload = [_]u8{ 0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40, 0, 0, 0x80, 0x40, 0, 0, 0xa0, 0x40, 0, 0, 0xc0, 0x40 };
    const frame = TensorFrame{
        .dtype = .f32,
        .rank = 2,
        .dims = dims,
        .data = &payload,
    };
    try std.testing.expectEqual(@as(u64, 6), frame.numel());
    try std.testing.expectEqual(@as(u64, 24), frame.expectedDataBytes());

    var buf: [512]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    const written = try writeFrame(frame, fbs.writer());

    const r = try readFrame(fbs.getWritten());
    try std.testing.expectEqual(written, r.consumed);
    try std.testing.expectEqual(IpcDtype.f32, r.frame.dtype);
    try std.testing.expectEqual(@as(u8, 2), r.frame.rank);
    try std.testing.expectEqual(@as(i64, 2), r.frame.dims[0]);
    try std.testing.expectEqual(@as(i64, 3), r.frame.dims[1]);
    try std.testing.expectEqualSlices(u8, &payload, r.frame.data);
}

test "tensor_ipc: round-trip f16 [1024] vector" {
    const payload = [_]u8{0} ** 2048; // 1024 × 2 bytes
    const frame = TensorFrame{
        .dtype = .f16,
        .rank = 1,
        .dims = .{ 1024, 0, 0, 0, 0, 0 },
        .data = &payload,
    };
    var buf: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    _ = try writeFrame(frame, fbs.writer());
    const r = try readFrame(fbs.getWritten());
    try std.testing.expectEqual(@as(u8, 1), r.frame.rank);
    try std.testing.expectEqual(@as(u64, 1024), r.frame.numel());
}

test "tensor_ipc: invalid magic is rejected" {
    const bad = "XXXX" ++ &[_]u8{ 1, 0, 2, 1, 5, 0, 0, 0, 0, 0, 0, 0 };
    try std.testing.expectError(FrameError.InvalidMagic, readFrame(bad));
}

test "tensor_ipc: unsupported rank rejected" {
    const frame = TensorFrame{
        .dtype = .f32,
        .rank = 7, // >6
        .dims = .{ 1, 1, 1, 1, 1, 1 },
        .data = &.{},
    };
    var buf: [64]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    try std.testing.expectError(FrameError.UnsupportedRank, writeFrame(frame, fbs.writer()));
}

test "tensor_ipc: multi-frame stream" {
    const f1 = TensorFrame{
        .dtype = .f32,
        .rank = 1,
        .dims = .{ 4, 0, 0, 0, 0, 0 },
        .data = &[_]u8{0} ** 16,
    };
    const f2 = TensorFrame{
        .dtype = .i32,
        .rank = 2,
        .dims = .{ 2, 3, 0, 0, 0, 0 },
        .data = &[_]u8{0} ** 24,
    };
    var buf: [512]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    _ = try writeFrames(&[_]TensorFrame{ f1, f2 }, fbs.writer());

    const whole = fbs.getWritten();
    const r1 = try readFrame(whole);
    try std.testing.expectEqual(IpcDtype.f32, r1.frame.dtype);

    const r2 = try readFrame(whole[r1.consumed..]);
    try std.testing.expectEqual(IpcDtype.i32, r2.frame.dtype);
    try std.testing.expectEqual(@as(u8, 2), r2.frame.rank);
}

test "tensor_ipc: rank 0 scalar frame" {
    const frame = TensorFrame{
        .dtype = .f32,
        .rank = 0,
        .dims = .{ 0, 0, 0, 0, 0, 0 },
        .data = &[_]u8{ 0, 0, 0x80, 0x3f }, // 1.0f32
    };
    try std.testing.expectEqual(@as(u64, 1), frame.numel());
    try std.testing.expectEqual(@as(u64, 4), frame.expectedDataBytes());
    var buf: [64]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    _ = try writeFrame(frame, fbs.writer());
    const r = try readFrame(fbs.getWritten());
    try std.testing.expectEqual(@as(u8, 0), r.frame.rank);
}

test "tensor_ipc: truncated buffer rejected" {
    const frame = TensorFrame{
        .dtype = .f32,
        .rank = 2,
        .dims = .{ 100, 100, 0, 0, 0, 0 },
        .data = &[_]u8{0} ** 40000,
    };
    var buf: [100]u8 = undefined; // way too small
    var fbs = std.io.fixedBufferStream(&buf);
    try std.testing.expectError(error.NoSpaceLeft, writeFrame(frame, fbs.writer()));
}

// ============================================================
// Quantized dtype tests — real production formats
// ============================================================

test "tensor_ipc: bitWidth table spans full taxonomy" {
    // High-precision
    try std.testing.expectApproxEqAbs(@as(f32, 32.0), IpcDtype.f32.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), IpcDtype.f16.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), IpcDtype.bf16.bitWidth(), 0.001);

    // Sub-byte integers
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), IpcDtype.i4.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), IpcDtype.i2.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), IpcDtype.i1.bitWidth(), 0.001);

    // FP8 / NF4
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), IpcDtype.fp8_e4m3.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), IpcDtype.fp8_e5m2.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), IpcDtype.nf4.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), IpcDtype.fp4_e2m1.bitWidth(), 0.001);

    // ggml blocked: ~4.5 bpw for q4_k; ~8.5 for q8_k
    try std.testing.expectApproxEqAbs(@as(f32, 4.5), IpcDtype.q4_k.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 8.5), IpcDtype.q8_k.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 6.5625), IpcDtype.q6_k.bitWidth(), 0.001);

    // i-quants
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), IpcDtype.iq1_s.bitWidth(), 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 2.3125), IpcDtype.iq2_xs.bitWidth(), 0.001);

    // bool = 1 bit
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), IpcDtype.bool_.bitWidth(), 0.001);
}

test "tensor_ipc: blocked dtype identifies correctly" {
    try std.testing.expect(IpcDtype.q4_k.isBlocked());
    try std.testing.expect(IpcDtype.iq2_xs.isBlocked());
    try std.testing.expect(IpcDtype.mxfp4.isBlocked());
    try std.testing.expect(!IpcDtype.f32.isBlocked());
    try std.testing.expect(!IpcDtype.i4.isBlocked()); // plain packed, not blocked
    try std.testing.expect(!IpcDtype.fp8_e4m3.isBlocked());
}

test "tensor_ipc: 4-bit packed integer round-trip" {
    // 8 elements × 4 bits = 32 bits = 4 bytes
    const data = [_]u8{ 0x10, 0x32, 0x54, 0x76 };
    const frame = TensorFrame{
        .dtype = .i4,
        .rank = 1,
        .dims = .{ 8, 0, 0, 0, 0, 0 },
        .data = &data,
    };
    try std.testing.expectEqual(@as(u64, 4), frame.expectedDataBytes());

    var buf: [64]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    _ = try writeFrame(frame, fbs.writer());
    const r = try readFrame(fbs.getWritten());
    try std.testing.expectEqual(IpcDtype.i4, r.frame.dtype);
    try std.testing.expectEqualSlices(u8, &data, r.frame.data);
}

test "tensor_ipc: 1-bit (bool) packed round-trip" {
    // 16 elements × 1 bit = 16 bits = 2 bytes
    const data = [_]u8{ 0xA5, 0x5A }; // arbitrary bit pattern
    const frame = TensorFrame{
        .dtype = .bool_,
        .rank = 1,
        .dims = .{ 16, 0, 0, 0, 0, 0 },
        .data = &data,
    };
    try std.testing.expectEqual(@as(u64, 2), frame.expectedDataBytes());
    var buf: [64]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    _ = try writeFrame(frame, fbs.writer());
    const r = try readFrame(fbs.getWritten());
    try std.testing.expectEqual(IpcDtype.bool_, r.frame.dtype);
    try std.testing.expectEqualSlices(u8, &data, r.frame.data);
}

test "tensor_ipc: q4_k blocked format uses explicit data_bytes" {
    // q4_k: 256 elements per super-block, 144 bytes per super-block.
    // Simulate 2 super-blocks = 512 elements, 288 bytes.
    var data: [288]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i);
    const frame = TensorFrame{
        .dtype = .q4_k,
        .rank = 2,
        .dims = .{ 8, 64, 0, 0, 0, 0 }, // 512 elements; layout is implementation-specific
        .data = &data,
    };
    // For blocked formats, expectedDataBytes returns data.len directly (not numel*bits/8).
    try std.testing.expectEqual(@as(u64, 288), frame.expectedDataBytes());

    var buf: [1024]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    _ = try writeFrame(frame, fbs.writer());
    const r = try readFrame(fbs.getWritten());
    try std.testing.expectEqual(IpcDtype.q4_k, r.frame.dtype);
    try std.testing.expectEqual(@as(usize, 288), r.frame.data.len);
    try std.testing.expectEqualSlices(u8, &data, r.frame.data);
}

test "tensor_ipc: fp8_e4m3 (H100/Blackwell) round-trip" {
    const payload = [_]u8{ 0x3c, 0x38, 0x40, 0x44 }; // arbitrary
    const frame = TensorFrame{
        .dtype = .fp8_e4m3,
        .rank = 1,
        .dims = .{ 4, 0, 0, 0, 0, 0 },
        .data = &payload,
    };
    try std.testing.expectEqual(@as(u64, 4), frame.expectedDataBytes());
    var buf: [64]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    _ = try writeFrame(frame, fbs.writer());
    const r = try readFrame(fbs.getWritten());
    try std.testing.expectEqual(IpcDtype.fp8_e4m3, r.frame.dtype);
}

test "tensor_ipc: NF4 (QLoRA) and MXFP4 both supported" {
    const data = [_]u8{0} ** 16;
    const nf4_frame = TensorFrame{
        .dtype = .nf4,
        .rank = 1,
        .dims = .{ 32, 0, 0, 0, 0, 0 },
        .data = &data,
    };
    try std.testing.expectEqual(@as(u64, 16), nf4_frame.expectedDataBytes()); // 32 × 4 / 8 = 16
    try std.testing.expect(!nf4_frame.dtype.isBlocked()); // nf4 is 4-bit plain, not blocked

    const mxfp4_frame = TensorFrame{
        .dtype = .mxfp4,
        .rank = 1,
        .dims = .{ 32, 0, 0, 0, 0, 0 },
        .data = &[_]u8{0} ** 17, // mxfp4 adds shared exponent per block → >16
    };
    try std.testing.expect(mxfp4_frame.dtype.isBlocked());
    try std.testing.expectEqual(@as(u64, 17), mxfp4_frame.expectedDataBytes()); // respects data.len
}

test "tensor_ipc: iq-quants (1-4 bpw effective) round-trip" {
    const for_iq = [_]IpcDtype{ .iq1_s, .iq1_m, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq4_nl, .iq4_xs };
    for (for_iq) |d| {
        const data = [_]u8{0} ** 32;
        const frame = TensorFrame{
            .dtype = d,
            .rank = 1,
            .dims = .{ 256, 0, 0, 0, 0, 0 },
            .data = &data,
        };
        try std.testing.expect(frame.dtype.isBlocked());
        try std.testing.expectEqual(@as(u64, 32), frame.expectedDataBytes());

        var buf: [256]u8 = undefined;
        var fbs = std.io.fixedBufferStream(&buf);
        _ = try writeFrame(frame, fbs.writer());
        const r = try readFrame(fbs.getWritten());
        try std.testing.expectEqual(d, r.frame.dtype);
    }
}

test "tensor_ipc: mixed bitwidths summary" {
    // Two common cases: i8 (8 bit) vs q4_k (4.5 bpw effective).
    // A 256-element tensor:
    //   i8:    256 bytes
    //   q4_k:  144 bytes (56% smaller)
    const i8_frame = TensorFrame{
        .dtype = .i8,
        .rank = 1,
        .dims = .{ 256, 0, 0, 0, 0, 0 },
        .data = &[_]u8{0} ** 256,
    };
    const q4_k_frame = TensorFrame{
        .dtype = .q4_k,
        .rank = 1,
        .dims = .{ 256, 0, 0, 0, 0, 0 },
        .data = &[_]u8{0} ** 144,
    };
    try std.testing.expectEqual(@as(u64, 256), i8_frame.expectedDataBytes());
    try std.testing.expectEqual(@as(u64, 144), q4_k_frame.expectedDataBytes());
    try std.testing.expect(q4_k_frame.expectedDataBytes() < i8_frame.expectedDataBytes());
}
