// mfa_repeat_stress.zig — Stress MFA LayerNorm with N repeated calls
// on identical shape to diagnose the "after ~11 calls, output goes to zero"
// anomaly seen in Phase 3 validator on real SmolLM decode.
//
// Repro plan:
//   - Create one MetalMfaSession
//   - Run layerNormSlice(kind=rms_norm) 30 times on same input+shape
//   - Check output max_abs after each call
//   - If output drops to near-zero after some N, we've isolated the bug

const std = @import("std");
const mfa_helpers = @import("mfa_helpers");

fn f16FromF32(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}
fn f32FromF16(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

const Out = struct {
    fn print(comptime fmt: []const u8, args: anytype) void {
        var buf: [512]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
        _ = std.fs.File.stdout().write(s) catch {};
    }
};

pub fn main() !void {
    Out.print("=== MFA LayerNorm repeat-stress ===\n\n", .{});

    var session = mfa_helpers.MetalMfaSession.init() catch |err| {
        Out.print("❌ session init: {s}\n", .{@errorName(err)});
        return;
    };
    defer session.deinit();

    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const H: u32 = 576; // same shape as SmolLM-135M hidden
    const N: u32 = 1; // n_tokens
    const total = @as(usize, H) * N;

    const input = try a.alloc(u16, total);
    const out = try a.alloc(u16, total);

    // Mixed-magnitude repro: most elements ~5, a few outliers at ~188.
    // Mirrors what SmolLM layer-12 hidden state looks like (in0=-5, in100=188).
    for (0..total) |i| {
        const v: f32 = if (i % 10 == 0) 188.0 else 5.0;
        input[i] = f16FromF32(v);
    }

    Out.print("iter  max_out_abs  out[0]     out[100]   out[500]\n", .{});
    Out.print("----  -----------  ---------  ---------  ---------\n", .{});

    var iter: u32 = 0;
    var first_bad: ?u32 = null;
    while (iter < 30) : (iter += 1) {
        // Sweep magnitude 50, 100, 150, 200, 250, 300, 350...
        const magnitude: f32 = 50.0 + @as(f32, @floatFromInt(iter)) * 10.0;
        for (0..total) |i| {
            const v: f32 = if (i % 10 == 0) magnitude else (magnitude * 0.03);
            input[i] = f16FromF32(v);
        }
        // Zero output each iter so we know if MFA wrote zeros or nothing.
        for (out) |*v| v.* = 0xFFFF; // start non-zero sentinel
        try mfa_helpers.layerNormSlice(.{
            .session = &session,
            .input = input,
            .output = out,
            .scale = null,
            .bias = null,
            .hidden_dim = H,
            .n_tokens = N,
            .epsilon = 1e-5,
            .kind = .rms_norm,
        });
        // Measure output
        var max_abs: f32 = 0;
        for (out) |v| {
            const f = @abs(f32FromF16(v));
            if (f > max_abs) max_abs = f;
        }
        Out.print("{d: >4}  {d: >11.6}  {d: >9.6}  {d: >9.6}  {d: >9.6}\n", .{
            iter, max_abs, f32FromF16(out[0]), f32FromF16(out[100]), f32FromF16(out[500]),
        });
        if (max_abs < 0.01 and first_bad == null) first_bad = iter;
    }

    if (first_bad) |n| {
        Out.print("\n⚠️  MFA output collapsed to ~0 at iter={d}\n", .{n});
    } else {
        Out.print("\n✅ 30 iterations, output stayed non-zero — anomaly is NOT MFA session exhaustion\n", .{});
    }
}
