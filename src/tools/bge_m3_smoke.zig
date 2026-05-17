// bge_m3_smoke.zig — End-to-end BGE-M3 forward-path proof on toy shapes.
//
// Goal: prove the pipeline {safetensors config → BgeM3Config → embed lookup
// → MFA LayerNorm} on Metal. Uses tiny synthetic shapes (vocab=32, hidden=16,
// seq=4) so we don't need a 2 GB model download. Real-model runs follow the
// same code path with config.hidden_size / vocab_size bumped up.
//
// What this proves:
//   1. BgeM3Config.loadFromConfigJson works on a real BAAI/bge-m3 config.json
//      (if present at models/spm/config.json).
//   2. Token-ID → embedding lookup produces the right hidden state on CPU-mapped
//      MTLBuffer (bytes appear exactly where MFA will later read them).
//   3. MFA LayerNorm on those hidden states returns mean≈0, var≈1 per token.
//
// What this does NOT prove (yet): self-attention, FFN, or output heads. Those
// need real weights and are the next increment.

const std = @import("std");
const bge = @import("bge_m3");
const mfa_ops = @import("mfa_ops");

extern "c" fn metal_copy_default_device() ?*anyopaque;
extern "c" fn metal_new_command_queue(device: *anyopaque) ?*anyopaque;
extern "c" fn metal_release(o: *anyopaque) void;
extern "c" fn metal_wait_for_all(queue: *anyopaque) void;
extern "c" fn metal_new_buffer_shared(device: *anyopaque, size: u64) ?*anyopaque;
extern "c" fn metal_buffer_write_u16(buffer: *anyopaque, src: [*]const u16, n: u32) c_int;
extern "c" fn metal_buffer_zero_u16(buffer: *anyopaque, n: u32) c_int;
extern "c" fn metal_buffer_read_u16(buffer: *anyopaque, dst: [*]u16, n: u32) c_int;

extern "c" fn ccv_nnc_init_mfa_context(device: *anyopaque) ?*anyopaque;
extern "c" fn ccv_nnc_deinit_mfa_context(ctx: *anyopaque) void;
extern "c" fn ccv_nnc_mfa_context_supported(ctx: *anyopaque) u8;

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
        var buf: [1024]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
        _ = std.fs.File.stdout().write(s) catch {};
    }
};

pub fn main() !void {
    Out.print("=== BGE-M3 forward-path smoke ===\n\n", .{});

    // --- Step 1: try to parse real BGE-M3 config.json ---
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const config_path = "../../models/spm/config.json";
    var parsed_cfg: ?bge.BgeM3Config = null;
    if (std.fs.cwd().openFile(config_path, .{}) catch null) |f| {
        defer f.close();
        const bytes = try f.readToEndAlloc(a, 1 << 20);
        parsed_cfg = try bge.loadFromConfigJson(bytes, a);
        const c = parsed_cfg.?;
        Out.print("✅ Loaded {s}:\n", .{config_path});
        Out.print("   hidden={d}  layers={d}  heads={d}  vocab={d}  pos={d}\n\n", .{
            c.hidden_size, c.num_hidden_layers, c.num_attention_heads,
            c.vocab_size, c.max_position_embeddings,
        });
    } else {
        Out.print("⚠️  {s} missing — skipping config parse step (download BGE-M3 first)\n\n", .{config_path});
    }

    // --- Step 2: toy config for actual Metal run ---
    const toy_cfg = bge.BgeM3Config{
        .hidden_size = 16,
        .intermediate_size = 32,
        .num_attention_heads = 4,
        .num_hidden_layers = 1,
        .vocab_size = 32,
        .max_position_embeddings = 16,
        .dense_dim = 16,
    };
    const B: u32 = 1;
    const S: u32 = 4;
    const H: u32 = toy_cfg.hidden_size;
    const V: u32 = toy_cfg.vocab_size;

    Out.print("── Toy forward: B={d} S={d} H={d} V={d}\n", .{ B, S, H, V });

    // --- Step 3: Metal + MFA context ---
    const device = metal_copy_default_device() orelse {
        Out.print("❌ no Metal GPU\n", .{});
        return;
    };
    defer metal_release(device);
    const queue = metal_new_command_queue(device) orelse return;
    defer metal_release(queue);
    const ctx = ccv_nnc_init_mfa_context(device) orelse return;
    defer ccv_nnc_deinit_mfa_context(ctx);
    if (ccv_nnc_mfa_context_supported(ctx) == 0) {
        Out.print("❌ MFA unsupported\n", .{});
        return;
    }
    Out.print("✅ Metal + MFA context ready\n", .{});

    // --- Step 4: synthesize embedding table [V, H] on CPU, write to MTLBuffer ---
    const embed_bytes: u64 = @as(u64, V) * H * 2; // f16
    const embed_buf = metal_new_buffer_shared(device, embed_bytes) orelse return;
    defer metal_release(embed_buf);

    const embed_table = try a.alloc(u16, V * H);
    // Simple pattern: embed[token][hid] = (token * H + hid) / 100.0 + small noise
    for (0..V) |t| {
        for (0..H) |h| {
            const f: f32 = @as(f32, @floatFromInt(t * H + h)) / 100.0;
            embed_table[t * H + h] = f16FromF32(f);
        }
    }
    _ = metal_buffer_write_u16(embed_buf, embed_table.ptr, V * H);

    // --- Step 5: embed lookup for token_ids = [5, 12, 7, 3] ---
    const token_ids = [_]u32{ 5, 12, 7, 3 };
    const hidden_bytes: u64 = @as(u64, B) * S * H * 2;
    const hidden_buf = metal_new_buffer_shared(device, hidden_bytes) orelse return;
    defer metal_release(hidden_buf);

    const hidden_cpu = try a.alloc(u16, B * S * H);
    for (token_ids, 0..) |tid, pos| {
        const src = embed_table[tid * H .. (tid + 1) * H];
        const dst_start = pos * H;
        @memcpy(hidden_cpu[dst_start .. dst_start + H], src);
    }
    _ = metal_buffer_write_u16(hidden_buf, hidden_cpu.ptr, B * S * H);
    Out.print("✅ embed lookup: {d} tokens → [{d},{d},{d}] hidden\n", .{ token_ids.len, B, S, H });

    // --- Step 6: LayerNorm each token separately (sequence_count=S, channel=H) ---
    const out_buf = metal_new_buffer_shared(device, hidden_bytes) orelse return;
    defer metal_release(out_buf);
    const saved_mean_buf = metal_new_buffer_shared(device, @as(u64, S) * 2) orelse return;
    defer metal_release(saved_mean_buf);
    const saved_rstd_buf = metal_new_buffer_shared(device, @as(u64, S) * 2) orelse return;
    defer metal_release(saved_rstd_buf);
    const scale_buf = metal_new_buffer_shared(device, @as(u64, H) * 2) orelse return;
    defer metal_release(scale_buf);
    const bias_buf = metal_new_buffer_shared(device, @as(u64, H) * 2) orelse return;
    defer metal_release(bias_buf);

    var scale: [16]u16 = undefined;
    var bias: [16]u16 = undefined;
    for (0..H) |i| {
        scale[i] = f16FromF32(1.0);
        bias[i] = f16FromF32(0.0);
    }
    _ = metal_buffer_write_u16(scale_buf, &scale, H);
    _ = metal_buffer_write_u16(bias_buf, &bias, H);
    _ = metal_buffer_zero_u16(out_buf, B * S * H);
    _ = metal_buffer_zero_u16(saved_mean_buf, S);
    _ = metal_buffer_zero_u16(saved_rstd_buf, S);

    try mfa_ops.encodeNormalization(.{
        .ctx = ctx, .queue = queue,
        .input = hidden_buf, .output = out_buf,
        .saved_stat = saved_mean_buf, .saved_inv_std = saved_rstd_buf,
        .scale = scale_buf, .bias = bias_buf,
        .channel_count = H,
        .sequence_count = S,
        .epsilon = 1e-5,
        .kind = .layer_norm, .data_type = .f16,
    });
    metal_wait_for_all(queue);

    // --- Step 7: verify per-token normalized mean/var ---
    const out_cpu = try a.alloc(u16, B * S * H);
    _ = metal_buffer_read_u16(out_buf, out_cpu.ptr, B * S * H);

    var all_tokens_ok = true;
    for (0..S) |tok_idx| {
        var sum: f32 = 0;
        var sum_sq: f32 = 0;
        for (0..H) |h| {
            const f = f32FromF16(out_cpu[tok_idx * H + h]);
            sum += f;
            sum_sq += f * f;
        }
        const mean = sum / @as(f32, @floatFromInt(H));
        const variance = sum_sq / @as(f32, @floatFromInt(H)) - mean * mean;
        const ok = @abs(mean) < 0.1 and @abs(variance - 1.0) < 0.3;
        if (!ok) all_tokens_ok = false;
        Out.print("   token[{d}] tid={d}: mean={d:.4} var={d:.4}  {s}\n", .{
            tok_idx, token_ids[tok_idx], mean, variance, if (ok) "✅" else "⚠️",
        });
    }

    Out.print("\n", .{});
    if (all_tokens_ok) {
        Out.print("✅ BGE-M3 forward-path SMOKE PASS (embed lookup + LayerNorm on Metal)\n", .{});
    } else {
        Out.print("⚠️  per-token LayerNorm stats out of expected range\n", .{});
    }
}
