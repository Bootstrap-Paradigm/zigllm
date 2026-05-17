// mfa_layernorm_zc_smoke.zig — Tool-level smoke for validator_layernorm_zc.
//
// Purpose: exercise the LayerNorm zero-copy substitute WITHOUT a full
// llama.cpp model load. We construct a synthetic `ggml_tensor` on the stack
// with op=GGML_OP_NORM, fill in shape/type/op_params/data sensibly, and call
// `tryLayerNormSubstitute` directly.
//
// Expected outcome:
//   - Either "substituted" (if somehow the synthetic tensor's null buffer
//     path gets past the guards — it won't, since we set buffer=null)
//   - Or "skipped (reason)" — we print why the substitute declined. This is
//     the interesting signal: it confirms the guard chain works.
//
// This is a binding / integration smoke, NOT a numerical parity test.
// Numerical parity is mfa-norm-parity's job.

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const ln_zc = @import("validator_layernorm_zc");

extern "c" fn metal_zc_new_buffer(device: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_zc_fill_u16(buf: *anyopaque, offset: u64, n: u32, value: u16) c_int;
extern "c" fn metal_zc_release(buf: *anyopaque) void;

const Out = struct {
    fn print(comptime fmt: []const u8, args: anytype) void {
        var buf: [1024]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
        _ = std.fs.File.stdout().write(s) catch {};
    }
};

fn f32Bits(x: f32) i32 {
    return @bitCast(x);
}

pub fn main() !void {
    Out.print("=== MFA LayerNorm zero-copy smoke ===\n\n", .{});

    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const a = gpa.allocator();

    // Step 1: bring up validator (creates MTLDevice, MTLCommandQueue, MFA ctx,
    // and two f32 scratch buffers).
    const max_tokens: u64 = 1024;
    const max_scratch_bytes: u64 = max_tokens * 4;
    var validator = ln_zc.ValidatorLayerNormZC.init(a, max_scratch_bytes) catch |err| {
        Out.print("skipped (reason=validator-init-failed: {s})\n", .{@errorName(err)});
        return;
    };
    defer validator.deinit();
    Out.print("validator ready: device ok, mfa ok, two f32 scratches ({d} B each)\n", .{max_scratch_bytes});

    // Step 2: allocate a synthetic input pool via metal_zc_new_buffer and
    // fill it with deterministic f16-like data. (This pool is an MTLBuffer
    // but it's NOT a ggml_backend_buffer_t, so the synthetic tensor below
    // points to it only in spirit — tensor.buffer stays null, which is the
    // precondition-failure path this smoke exercises.)
    const hidden_dim: u32 = 128;
    const n_tokens: u32 = 4;
    const total_u16: u32 = hidden_dim * n_tokens;
    const pool_bytes: u64 = @as(u64, total_u16) * 2;

    const pool = metal_zc_new_buffer(validator.device, pool_bytes) orelse {
        Out.print("skipped (reason=pool-alloc-failed)\n", .{});
        return;
    };
    defer metal_zc_release(pool);
    _ = metal_zc_fill_u16(pool, 0, total_u16, 0x3c00); // f16 = 1.0
    Out.print("pool ready: {d} bytes synthetic f16-fill\n", .{pool_bytes});

    // Step 3: synthesize a ggml_tensor on the stack. Op = GGML_OP_NORM,
    // type = F32 (ggml does NORM math in f32 even when inputs/outputs are
    // f16 tensors — we mirror that), proper ne/nb for a [hidden, n_tokens]
    // row-major layout. buffer=null → tryLayerNormSubstitute should
    // short-circuit at getPoolWrap and return false with fallbacks += 1.
    var input_tensor = std.mem.zeroes(c.ggml_tensor);
    input_tensor.type = c.GGML_TYPE_F32;
    input_tensor.ne[0] = hidden_dim;
    input_tensor.ne[1] = n_tokens;
    input_tensor.ne[2] = 1;
    input_tensor.ne[3] = 1;
    input_tensor.nb[0] = 4; // f32 = 4B
    input_tensor.nb[1] = @as(usize, hidden_dim) * 4;
    input_tensor.nb[2] = input_tensor.nb[1] * @as(usize, @intCast(input_tensor.ne[1]));
    input_tensor.nb[3] = input_tensor.nb[2];
    // input_tensor.buffer intentionally null (synthetic).

    var out_tensor = std.mem.zeroes(c.ggml_tensor);
    out_tensor.type = c.GGML_TYPE_F32;
    out_tensor.op = c.GGML_OP_NORM;
    out_tensor.ne[0] = hidden_dim;
    out_tensor.ne[1] = n_tokens;
    out_tensor.ne[2] = 1;
    out_tensor.ne[3] = 1;
    out_tensor.nb[0] = 4;
    out_tensor.nb[1] = @as(usize, hidden_dim) * 4;
    out_tensor.nb[2] = out_tensor.nb[1] * @as(usize, @intCast(out_tensor.ne[1]));
    out_tensor.nb[3] = out_tensor.nb[2];
    out_tensor.src[0] = &input_tensor;
    // eps stored as i32 bits at op_params[0].
    out_tensor.op_params[0] = f32Bits(1e-5);
    // out_tensor.buffer intentionally null.

    Out.print("synthetic tensor: op=GGML_OP_NORM type=F32 ne=[{d},{d},1,1]\n", .{ hidden_dim, n_tokens });
    Out.print("  tensor.buffer=null → expecting substitute to skip cleanly\n\n", .{});

    // Step 4: attempt substitute.
    const did = validator.tryLayerNormSubstitute(&out_tensor);

    if (did) {
        Out.print("substituted (unexpected — synthetic buffer null should have been rejected)\n", .{});
    } else {
        // Report why: we can see it via counters.
        if (validator.fallbacks > 0) {
            Out.print("skipped (reason=fallback: buffer null / pool not mappable)\n", .{});
        } else if (validator.wraps_failed_alignment > 0) {
            Out.print("skipped (reason=pool-not-page-aligned)\n", .{});
        } else {
            Out.print("skipped (reason=precondition-failed-before-pool)\n", .{});
        }
    }

    // Step 5: print counters inline (avoids writer-API dance for this smoke).
    Out.print("\n=== ValidatorLayerNormZC Report ===\n", .{});
    Out.print("substitutions={d}  wraps_attempted={d}  wraps_failed_alignment={d}  fallbacks={d}\n", .{
        validator.substitutions,
        validator.wraps_attempted,
        validator.wraps_failed_alignment,
        validator.fallbacks,
    });
    Out.print("pool_cache_size={d}  scratch_bytes_each={d}\n", .{
        validator.pool_wrap.count(),
        validator.scratch_bytes,
    });
}
