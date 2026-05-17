// bench_common.zig — shared scaffolding for zigllm-bench subcommands.
//
// Every bench needs some subset of: Metal device/queue, MFA context,
// nanosecond timer, formatted write-to-stdout, u32 arg parsing. This
// module owns all of them so each subcommand is 100-150 LOC of its
// own workload instead of 300-400 with boilerplate.

const std = @import("std");
const objc = @cImport({ @cInclude("objc/runtime.h"); });

pub extern fn MTLCopyAllDevices() ?*anyopaque;
pub extern fn objc_msgSend(obj: *anyopaque, sel: ?*anyopaque, ...) callconv(.c) *anyopaque;
pub extern fn metal_sync_gpu(queue_ptr: *anyopaque) void;

const MsgSendIdx = *const fn (obj: *anyopaque, sel: ?*anyopaque, idx: c_ulong) callconv(.c) *anyopaque;
const MsgSendBuf = *const fn (obj: *anyopaque, sel: ?*anyopaque, length: c_ulong, options: c_ulong) callconv(.c) *anyopaque;

fn msgSendIdx(obj: *anyopaque, sel: ?*anyopaque, idx: c_ulong) *anyopaque {
    const f: MsgSendIdx = @ptrCast(&objc_msgSend);
    return f(obj, sel, idx);
}
fn msgSendBuf(obj: *anyopaque, sel: ?*anyopaque, length: c_ulong, options: c_ulong) *anyopaque {
    const f: MsgSendBuf = @ptrCast(&objc_msgSend);
    return f(obj, sel, length, options);
}

// ---- Metal device helpers ----
pub fn getMetalDevice() ?*anyopaque {
    const devices = MTLCopyAllDevices() orelse return null;
    const sel_count = objc.sel_registerName("count");
    const sel_obj = objc.sel_registerName("objectAtIndex:");
    const count: usize = @intFromPtr(objc_msgSend(devices, sel_count));
    if (count == 0) return null;
    return msgSendIdx(devices, sel_obj, 0);
}

pub fn makeQueue(device: *anyopaque) ?*anyopaque {
    return objc_msgSend(device, objc.sel_registerName("newCommandQueue"));
}

/// Allocate an MTLBuffer with MTLResourceStorageModeShared (=0) on Apple Silicon.
pub fn makeSharedBuffer(device: *anyopaque, bytes: usize) ?*anyopaque {
    const sel = objc.sel_registerName("newBufferWithLength:options:");
    return msgSendBuf(device, sel, @intCast(bytes), 0);
}

pub fn bufferContents(buf: *anyopaque) [*]u8 {
    const sel = objc.sel_registerName("contents");
    return @ptrCast(objc_msgSend(buf, sel));
}

// ---- Timing ----
pub fn nowNs() i128 {
    return std.time.nanoTimestamp();
}

pub fn msElapsed(t0: i128) f64 {
    const dt: i64 = @intCast(nowNs() - t0);
    return @as(f64, @floatFromInt(dt)) / 1_000_000.0;
}

// ---- Output ----
pub fn writeFmt(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [2048]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch "<overflow>\n";
    _ = stdout.write(s) catch {};
}

// ---- Arg parsing ----
pub fn parseU32(arg: []const u8) ?u32 {
    return std.fmt.parseInt(u32, arg, 10) catch null;
}

/// Simple flag lookup: finds `--name VAL` in args and returns VAL.
/// Returns `default_val` if flag not found.
pub fn flagU32(args: []const []const u8, name: []const u8, default_val: u32) u32 {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], name) and i + 1 < args.len) {
            return parseU32(args[i + 1]) orelse default_val;
        }
    }
    return default_val;
}

/// String-valued flag.
pub fn flagStr(args: []const []const u8, name: []const u8, default_val: []const u8) []const u8 {
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], name) and i + 1 < args.len) {
            return args[i + 1];
        }
    }
    return default_val;
}

/// Bool flag (`--name` presence means true).
pub fn flagBool(args: []const []const u8, name: []const u8) bool {
    for (args) |a| {
        if (std.mem.eql(u8, a, name)) return true;
    }
    return false;
}
