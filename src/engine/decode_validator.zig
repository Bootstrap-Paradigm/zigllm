// decode_validator.zig — Phase 3 cb_eval real-hidden-state validator.
//
// Attaches to llama_context.cb_eval. Every time ggml's sched finishes
// computing a RMS_NORM or NORM tensor during llama_decode(), we:
//   1. Read the output data back to CPU via ggml_backend_tensor_get.
//   2. Read the input (tensor.src[0]) data the same way.
//   3. Run MFA's GPU LayerNorm on the same input with the same scale.
//   4. Compare MFA's output vs ggml's output, accumulate per-tensor L2 stats.
//
// This is the honest answer to the HONEST DEGRADATION NOTICE in
// algebra_rms_norm_probe.zig: the probe there ran on synthetic shapes
// because llama.cpp's hidden state wasn't accessible mid-decode. That
// claim was only half-true — cb_eval HAS been in upstream ggml the
// whole time. This validator uses it.
//
// Compiler integration: the per-kernel decision to intercept (vs skip)
// is driven by the algebra selector. Ops whose signature char is 'R'
// (reduction — where our MFA Normalization kernels live) get intercepted.
// Everything else passes through untouched. In a full substitute mode
// (future), the selector would also mark whether a given span should be
// REPLACED (not just observed) — the plumbing here is already split so
// upgrading from observe → substitute is a one-line change in the
// callback.

const std = @import("std");
const mfa_helpers = @import("mfa_helpers.zig");
const mfa_ops = @import("mfa_ops.zig");
// Share the same @cImport instance as backend_algebra so struct_ggml_tensor
// has the same nominal identity at the cb_eval callback boundary.
const c_mod = @import("c");
const c = c_mod.c;

/// One observation record per validated tensor (one layer of the model).
pub const LayerStat = struct {
    name: [64]u8, // copy of tensor.name
    name_len: u8,
    op: c.enum_ggml_op,
    n_tokens: u32,
    hidden_dim: u32,
    /// Accumulated stats over all calls on this tensor (same name, repeated
    /// across tokens during autoregressive decode).
    total_samples: u64,
    total_elements: u64,
    max_abs_diff: f32,
    sum_l2_sq: f64,
    sum_cpu_l2_sq: f64,
    /// Kinds of failures we've counted (unsupported dtype, shape mismatch, etc.).
    skip_count: u32,

    pub fn nameSlice(self: *const LayerStat) []const u8 {
        return self.name[0..self.name_len];
    }

    pub fn relL2(self: LayerStat) f64 {
        if (self.sum_cpu_l2_sq <= 0) return 0;
        return @sqrt(self.sum_l2_sq / self.sum_cpu_l2_sq);
    }
};

pub const DecodeValidator = struct {
    allocator: std.mem.Allocator,
    session: mfa_helpers.MetalMfaSession,
    stats: std.ArrayList(LayerStat),
    /// Total tensors offered to us (ask=true) and accepted.
    offers_accepted: u64 = 0,
    /// Total observation calls (ask=false) processed.
    observations: u64 = 0,
    /// Scratch buffers reused across calls.
    input_buf: std.ArrayList(u16),
    output_ggml_buf: std.ArrayList(u16),
    output_mfa_buf: std.ArrayList(u16),
    scale_buf: std.ArrayList(u16),
    bias_buf: std.ArrayList(u16),
    /// F32 staging for tensors that ggml keeps in f32 (RMS_NORM typically
    /// stays f32 even when kv-cache is f16). Down-converted to f16 before
    /// feeding into MFA.
    f32_in_scratch: std.ArrayList(f32),
    f32_out_scratch: std.ArrayList(f32),
    /// If true, print a one-liner per ask=false call (verbose).
    verbose: bool = false,
    /// Max |input| we trust MFA to normalize correctly. Default 255 is the
    /// f16 padding-square overflow boundary in UNPATCHED MFA. After the
    /// zigllm patch (NormalizationKernel.cpp float-promote) the MFA kernel
    /// is safe to ~√(f32_max) ≈ 1.8e19, so callers of patched MFA should
    /// raise this (env ZIGLLM_VALIDATE_MAX_ABS overrides at wire-up).
    max_abs_input: f32 = 255.0,
    /// Substitute mode: when true, the callback writes MFA's output back
    /// over ggml's tensor (live hijack). Off by default — validate first,
    /// substitute only after you trust the envelope is safe for the model.
    substitute: bool = false,
    /// Count of tensors we actually substituted for.
    substitutions: u64 = 0,

    pub fn init(a: std.mem.Allocator) !DecodeValidator {
        return .{
            .allocator = a,
            .session = try mfa_helpers.MetalMfaSession.init(),
            .stats = .{},
            .input_buf = .{},
            .output_ggml_buf = .{},
            .output_mfa_buf = .{},
            .scale_buf = .{},
            .bias_buf = .{},
            .f32_in_scratch = .{},
            .f32_out_scratch = .{},
        };
    }

    pub fn deinit(self: *DecodeValidator) void {
        self.session.deinit();
        self.stats.deinit(self.allocator);
        self.input_buf.deinit(self.allocator);
        self.output_ggml_buf.deinit(self.allocator);
        self.output_mfa_buf.deinit(self.allocator);
        self.scale_buf.deinit(self.allocator);
        self.bias_buf.deinit(self.allocator);
        self.f32_in_scratch.deinit(self.allocator);
        self.f32_out_scratch.deinit(self.allocator);
    }

    /// Find-or-create stat entry for tensor name+op.
    fn findOrAddStat(self: *DecodeValidator, tensor: *c.ggml_tensor, n_tokens: u32, hidden_dim: u32) !*LayerStat {
        const name_slice = std.mem.sliceTo(&tensor.name, 0);
        for (self.stats.items) |*s| {
            if (s.op == tensor.op and std.mem.eql(u8, s.nameSlice(), name_slice)) return s;
        }
        var stat = LayerStat{
            .name = std.mem.zeroes([64]u8),
            .name_len = 0,
            .op = tensor.op,
            .n_tokens = n_tokens,
            .hidden_dim = hidden_dim,
            .total_samples = 0,
            .total_elements = 0,
            .max_abs_diff = 0,
            .sum_l2_sq = 0,
            .sum_cpu_l2_sq = 0,
            .skip_count = 0,
        };
        const n = @min(name_slice.len, stat.name.len);
        @memcpy(stat.name[0..n], name_slice[0..n]);
        stat.name_len = @intCast(n);
        try self.stats.append(self.allocator, stat);
        return &self.stats.items[self.stats.items.len - 1];
    }

    pub fn printReport(self: *DecodeValidator, writer: anytype) !void {
        try writer.print("\n=== DecodeValidator Report ===\n", .{});
        try writer.print("offers_accepted={d}  observations={d}  layers={d}  substitutions={d}{s}\n\n", .{
            self.offers_accepted, self.observations, self.stats.items.len, self.substitutions,
            if (self.substitute) " [SUBSTITUTE MODE]" else "",
        });
        if (self.stats.items.len == 0) {
            try writer.print("(no norm tensors observed — model may use unsupported dtype or shape)\n", .{});
            return;
        }
        try writer.print("{s: <28} {s: <12} {s: >6} {s: >6} {s: >12} {s: >12} {s: >7} {s: >6}\n", .{
            "name", "op", "toks", "dim", "max_abs", "rel_L2", "calls", "skips",
        });
        try writer.print("{s:-<100}\n", .{""});
        var worst_rel: f64 = 0;
        var valid_count: usize = 0;
        var skipped_count: usize = 0;
        for (self.stats.items) |s| {
            const op_name: []const u8 = switch (s.op) {
                c.GGML_OP_RMS_NORM => "RMS_NORM",
                c.GGML_OP_NORM => "NORM",
                else => "OTHER",
            };
            const rel = s.relL2();
            if (s.total_samples > 0) {
                if (rel > worst_rel) worst_rel = rel;
                valid_count += 1;
            }
            if (s.skip_count > 0) skipped_count += 1;
            try writer.print("{s: <28} {s: <12} {d: >6} {d: >6} {d: >12.6} {d: >12.6} {d: >7} {d: >6}\n", .{
                s.nameSlice(), op_name, s.n_tokens, s.hidden_dim,
                s.max_abs_diff, rel, s.total_samples, s.skip_count,
            });
        }
        try writer.print("\nworst_rel_L2 (validated layers only): {d:.6}  validated={d}  skipped(MFA-overflow)={d}\n", .{ worst_rel, valid_count, skipped_count });
        if (valid_count > 0 and worst_rel < 0.05) {
            try writer.print("✅ MFA tracks ggml within 5% relative L2 on {d} validated layers\n", .{valid_count});
        } else if (valid_count == 0) {
            try writer.print("⚠️  no layers validated (all skipped by MFA safety envelope)\n", .{});
        } else {
            try writer.print("⚠️  some validated layer exceeds 5% relative L2 — investigate\n", .{});
        }
        if (skipped_count > 0) {
            try writer.print("Note: {d} layers skipped due to MFA f16 padding-square overflow\n", .{skipped_count});
            try writer.print("      (ccv/lib/nnc/mfa/kernels/NormalizationKernel.cpp line ~114 bug).\n", .{});
        }
    }
};

// ============================================================================
// ggml_backend_sched_eval_callback
// Signature: bool (*)(struct ggml_tensor *t, bool ask, void *user_data)
// ============================================================================

/// Returns true on ask=true if we want to observe the tensor. On ask=false,
/// returns true (observation "succeeded" — ggml will continue its scheduling).
///
/// Signature matches ggml_backend_sched_eval_callback exactly — C translate
/// uses [*c]struct_ggml_tensor for the tensor pointer (null-checked below).
pub fn cbEval(t: [*c]c.ggml_tensor, ask: bool, user_data: ?*anyopaque) callconv(.c) bool {
    const self = @as(*DecodeValidator, @ptrCast(@alignCast(user_data orelse return false)));
    if (t == null) return false;
    const tensor: *c.ggml_tensor = t; // [*c] → *T via implicit coerce on deref context

    // Selector: 'R' signature ops — RMS_NORM + NORM.
    const is_norm = tensor.op == c.GGML_OP_RMS_NORM or tensor.op == c.GGML_OP_NORM;
    if (!is_norm) return false;

    if (ask) {
        self.offers_accepted += 1;
        return true;
    }

    // Observation phase.
    processObservation(self, tensor) catch |err| {
        if (self.verbose) {
            std.log.warn("validator: skip tensor {s}: {s}", .{
                std.mem.sliceTo(&tensor.name, 0), @errorName(err),
            });
        }
        return true; // non-fatal; let ggml continue
    };
    self.observations += 1;
    return true;
}

fn processObservation(self: *DecodeValidator, tensor: *c.ggml_tensor) !void {
    // Only f16 and f32 supported for now.
    if (tensor.type != c.GGML_TYPE_F16 and tensor.type != c.GGML_TYPE_F32) {
        return error.UnsupportedDtype;
    }
    // Shape: ne[0] = hidden_dim, ne[1] = n_tokens (for LLM decode).
    const hidden_dim: u32 = @intCast(tensor.ne[0]);
    const n_tokens: u32 = @intCast(tensor.ne[1]);
    if (hidden_dim == 0 or n_tokens == 0) return error.ZeroShape;
    if (tensor.ne[2] != 1 or tensor.ne[3] != 1) return error.UnsupportedRank;

    // Input is src[0]; scale is src[1] if present (RMS_NORM_MUL fused, etc.).
    const input_ptr = tensor.src[0];
    if (input_ptr == null) return error.NoInputSrc;
    const input_tensor: *c.ggml_tensor = input_ptr;

    // Type must match between input and output.
    if (input_tensor.type != tensor.type) return error.TypeMismatch;

    const total_elem: usize = @as(usize, hidden_dim) * n_tokens;

    // Ensure scratch capacity — f16 bit storage.
    try self.input_buf.resize(self.allocator, total_elem);
    try self.output_ggml_buf.resize(self.allocator, total_elem);
    try self.output_mfa_buf.resize(self.allocator, total_elem);
    try self.scale_buf.resize(self.allocator, hidden_dim);
    try self.bias_buf.resize(self.allocator, hidden_dim);

    // Extract epsilon — stored as f32 at op_params[0].
    const eps_bits: u32 = @bitCast(tensor.op_params[0]);
    const eps: f32 = @bitCast(eps_bits);
    const eps_use: f32 = if (eps > 0) eps else 1e-5;

    // Read input + ggml's output data. For f16 tensors the bytes map
    // directly; for f32 we read into a temp buffer and down-convert.
    if (tensor.type == c.GGML_TYPE_F16) {
        c.ggml_backend_tensor_get(input_tensor, self.input_buf.items.ptr, 0, total_elem * 2);
        c.ggml_backend_tensor_get(tensor, self.output_ggml_buf.items.ptr, 0, total_elem * 2);
    } else {
        // f32 path: llama.cpp's RMS_NORM stays in f32 internally even when
        // kv-cache is f16. Read into a growable f32 scratch, then cast to f16
        // for apples-to-apples compare with MFA's f16 pipeline. The f16
        // rounding is part of what the MFA substitution does in practice.
        try self.f32_in_scratch.resize(self.allocator, total_elem);
        try self.f32_out_scratch.resize(self.allocator, total_elem);
        c.ggml_backend_tensor_get(input_tensor, self.f32_in_scratch.items.ptr, 0, total_elem * 4);
        c.ggml_backend_tensor_get(tensor, self.f32_out_scratch.items.ptr, 0, total_elem * 4);
        for (self.f32_in_scratch.items, 0..) |v, i| self.input_buf.items[i] = f16FromF32(v);
        for (self.f32_out_scratch.items, 0..) |v, i| self.output_ggml_buf.items[i] = f16FromF32(v);
    }

    // Dispatch MFA norm kind per ggml op — RMS_NORM and LAYER_NORM have
    // different output distributions (RMS keeps mean, LayerNorm centers it).
    const kind: mfa_ops.NormKind = switch (tensor.op) {
        c.GGML_OP_RMS_NORM => .rms_norm,
        c.GGML_OP_NORM => .layer_norm,
        else => return error.UnsupportedOp,
    };

    // Pre-flight check: MFA's Normalization kernel has an f16 overflow bug
    // in its padding path (ccv/lib/nnc/mfa/kernels/NormalizationKernel.cpp
    // line ~114: `variance += cache_padding * cache_padding` multiplies
    // two f16 values BEFORE promoting to f32; overflows to inf when
    // |x| > √65504 ≈ 255). Detected via this validator — when input max
    // magnitude exceeds the safe envelope, skip with a clear diagnostic
    // rather than silently reporting rel_L2=1.0.
    {
        var max_abs_in: f32 = 0;
        for (self.input_buf.items[0..@min(total_elem, self.input_buf.items.len)]) |v| {
            const av = @abs(f32FromF16(v));
            if (av > max_abs_in) max_abs_in = av;
        }
        if (max_abs_in > self.max_abs_input) {
            var stat_skip = try self.findOrAddStat(tensor, n_tokens, hidden_dim);
            stat_skip.skip_count += 1;
            if (self.verbose) {
                std.log.warn(
                    "v[{d}] {s}: SKIPPED (max|input|={d:.1} > 255 → MFA f16-square overflow)",
                    .{ self.observations, std.mem.sliceTo(&tensor.name, 0), max_abs_in },
                );
            }
            return error.InputExceedsMfaF16SafeEnvelope;
        }
    }

    // Diagnostic: dump name + i/o values + tensor strides.
    if (self.verbose) {
        const in0 = f32FromF16(self.input_buf.items[0]);
        const in100 = f32FromF16(self.input_buf.items[@min(100, self.input_buf.items.len - 1)]);
        const out0 = f32FromF16(self.output_ggml_buf.items[0]);
        const name_slice = std.mem.sliceTo(&tensor.name, 0);
        std.log.warn(
            "v[{d}] {s}: ne={d}x{d}x{d}x{d} nb={d},{d},{d},{d} src0.ne={d}x{d}x{d}x{d}  in0={d:.4} in100={d:.4} ggml0={d:.4}",
            .{
                self.observations, name_slice,
                tensor.ne[0], tensor.ne[1], tensor.ne[2], tensor.ne[3],
                tensor.nb[0], tensor.nb[1], tensor.nb[2], tensor.nb[3],
                input_tensor.ne[0], input_tensor.ne[1], input_tensor.ne[2], input_tensor.ne[3],
                in0, in100, out0,
            },
        );
    }

    // MFA path — no affine (ggml's RMS_NORM / NORM don't apply learned
    // scale in the op itself; scale is a separate mul_mat after).
    try mfa_helpers.layerNormSlice(.{
        .session = &self.session,
        .input = self.input_buf.items,
        .output = self.output_mfa_buf.items,
        .scale = null,
        .bias = null,
        .hidden_dim = hidden_dim,
        .n_tokens = n_tokens,
        .epsilon = eps_use,
        .kind = kind,
    });

    // Diagnostic: also log MFA output for first failing layer.
    if (self.verbose and self.observations >= 20 and self.observations < 30) {
        const mfa0 = f32FromF16(self.output_mfa_buf.items[0]);
        const mfa100 = f32FromF16(self.output_mfa_buf.items[@min(100, self.output_mfa_buf.items.len - 1)]);
        std.log.warn("v[{d}] MFA OUT: mfa0={d:.4} mfa100={d:.4}", .{ self.observations, mfa0, mfa100 });
    }

    // Substitute mode: write MFA's output back over ggml's tensor data.
    // Live hijack — downstream ops see MFA's result as if ggml had produced
    // it. Only turn this on AFTER validate-mode has confirmed envelope
    // safety for the model family you're running.
    if (self.substitute) {
        if (tensor.type == c.GGML_TYPE_F16) {
            c.ggml_backend_tensor_set(tensor, self.output_mfa_buf.items.ptr, 0, total_elem * 2);
        } else {
            // f32 tensor: up-convert MFA's f16 output back to f32 before write.
            try self.f32_out_scratch.resize(self.allocator, total_elem);
            for (self.output_mfa_buf.items, 0..) |v, i| self.f32_out_scratch.items[i] = f32FromF16(v);
            c.ggml_backend_tensor_set(tensor, self.f32_out_scratch.items.ptr, 0, total_elem * 4);
        }
        self.substitutions += 1;
    }

    // Accumulate per-tensor stats.
    var stat = try self.findOrAddStat(tensor, n_tokens, hidden_dim);
    var max_abs: f32 = stat.max_abs_diff;
    var l2_sq: f64 = 0;
    var cpu_l2_sq: f64 = 0;
    for (self.output_ggml_buf.items, self.output_mfa_buf.items) |gv, mv| {
        const gf = f32FromF16(gv);
        const mf = f32FromF16(mv);
        const d = @abs(gf - mf);
        if (d > max_abs) max_abs = d;
        l2_sq += @as(f64, d) * d;
        cpu_l2_sq += @as(f64, gf) * gf;
    }
    stat.max_abs_diff = max_abs;
    stat.sum_l2_sq += l2_sq;
    stat.sum_cpu_l2_sq += cpu_l2_sq;
    stat.total_samples += 1;
    stat.total_elements += total_elem;
}

fn f16FromF32(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}
fn f32FromF16(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

// ============================================================================
// Tests — compile-only (needs running llama_decode to exercise fully).
// ============================================================================

test "DecodeValidator LayerStat shape + relL2 math" {
    var s = LayerStat{
        .name = std.mem.zeroes([64]u8),
        .name_len = 0,
        .op = c.GGML_OP_RMS_NORM,
        .n_tokens = 16,
        .hidden_dim = 1152,
        .total_samples = 4,
        .total_elements = 4 * 16 * 1152,
        .max_abs_diff = 0.001,
        .sum_l2_sq = 0.01,
        .sum_cpu_l2_sq = 100.0,
        .skip_count = 0,
    };
    // Fill name: "attn_norm-0"
    const nm = "attn_norm-0";
    @memcpy(s.name[0..nm.len], nm);
    s.name_len = nm.len;

    try std.testing.expectEqualStrings("attn_norm-0", s.nameSlice());
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), s.relL2(), 1e-6);
}
