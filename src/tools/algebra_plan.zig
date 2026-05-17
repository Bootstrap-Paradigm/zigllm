// algebra_plan.zig — Format-agnostic algebra planner.
//
// Proves the Kernel-Algebra compiler does not hard-depend on one artifact
// format: given safetensors / GGUF / config inputs, we read import metadata,
// emit an artifact witness, and only then print a truthful planner scaffold.
//
// This is the "然后自己转化，然后去跑" (self-convert then run) path the user
// asked for. What "run" means here = run the COMPILER, not the model. Full
// inference on safetensors requires a weight→kernel binding pass (bge_m3_smoke
// is the proof-of-life for the Metal-dispatch half).
//
// Usage:
//   zig build algebra-plan -- <path>
//   where <path> is:
//     foo.safetensors     → read header, classify import artifact, plan if cfg admits it
//     foo.gguf            → read metadata, classify borrowed/runtime truth, plan if arch admits it
//     <dir>/config.json   → parse HF arch config and emit config-only scaffold truth
//     <dir>/              → scan for config.json + *.safetensors (including symlinked weights)

const std = @import("std");
const bundle = @import("algebra_plan_bundle");
const artifact_locator = bundle.artifact_locator;
const dense_detect = bundle.dense_detect;
const dense_gqa = bundle.dense_gqa;
const gguf = bundle.gguf;
const hf_config = bundle.hf_config;
const import_artifact = bundle.import_artifact;
const safetensors = bundle.safetensors;
const classify_mod = bundle.classify;
const bge = bundle.bge;
const schedule_mod = bundle.schedule;

const Out = struct {
    fn print(comptime fmt: []const u8, args: anytype) void {
        var buf: [1024]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
        _ = std.fs.File.stdout().write(s) catch {};
    }
};

const PlannedOp = struct {
    name: []const u8,
    kind: []const u8, // C R P T D F
    m: u32,
    flops: f64,
    est_us: f32,
};

/// M1 Max roofline snapshot (fp16 GEMM, stays consistent with backend_algebra).
const PEAK_TFLOPS: f64 = 10.6;
const BW_GBPS: f64 = 400.0;

fn rooflineUs(flops: f64, bytes: f64, util: f32) f32 {
    const compute_us = flops / (PEAK_TFLOPS * @as(f64, util) * 1e6);
    const bw_us = bytes / (BW_GBPS * 1e3);
    const op_us = @max(compute_us, bw_us);
    return @floatCast(op_us + 5.0); // +5 μs dispatch
}

fn planEncoderLayer(cfg: bge.BgeM3Config, M: u32, out_list: *std.ArrayList(PlannedOp), a: std.mem.Allocator) !void {
    const H: f64 = @floatFromInt(cfg.hidden_size);
    const I: f64 = @floatFromInt(cfg.intermediate_size);
    const Mf: f64 = @floatFromInt(M);

    try out_list.append(a, .{ .name = "ln_1", .kind = "R", .m = M, .flops = Mf * H * 5, .est_us = rooflineUs(Mf * H * 5, Mf * H * 4, 0.7) });
    try out_list.append(a, .{ .name = "qkv_proj", .kind = "C", .m = M, .flops = 2 * Mf * H * H * 3, .est_us = rooflineUs(2 * Mf * H * H * 3, H * H * 3 * 2 + Mf * H * 2, 0.87) });
    try out_list.append(a, .{ .name = "bidir_attn", .kind = "F", .m = M, .flops = 2 * Mf * Mf * H, .est_us = rooflineUs(2 * Mf * Mf * H, 4 * Mf * H * 2, 0.83) });
    try out_list.append(a, .{ .name = "o_proj", .kind = "C", .m = M, .flops = 2 * Mf * H * H, .est_us = rooflineUs(2 * Mf * H * H, H * H * 2 + Mf * H * 2, 0.87) });
    try out_list.append(a, .{ .name = "residual_1", .kind = "P", .m = M, .flops = Mf * H, .est_us = rooflineUs(Mf * H, Mf * H * 4, 0.9) });
    try out_list.append(a, .{ .name = "ln_2", .kind = "R", .m = M, .flops = Mf * H * 5, .est_us = rooflineUs(Mf * H * 5, Mf * H * 4, 0.7) });
    try out_list.append(a, .{ .name = "ffn_up", .kind = "C", .m = M, .flops = 2 * Mf * H * I, .est_us = rooflineUs(2 * Mf * H * I, H * I * 2 + Mf * I * 2, 0.87) });
    try out_list.append(a, .{ .name = "gelu", .kind = "P", .m = M, .flops = Mf * I * 4, .est_us = rooflineUs(Mf * I * 4, Mf * I * 2, 0.9) });
    try out_list.append(a, .{ .name = "ffn_down", .kind = "C", .m = M, .flops = 2 * Mf * I * H, .est_us = rooflineUs(2 * Mf * I * H, I * H * 2 + Mf * H * 2, 0.87) });
    try out_list.append(a, .{ .name = "residual_2", .kind = "P", .m = M, .flops = Mf * H, .est_us = rooflineUs(Mf * H, Mf * H * 4, 0.9) });
}

fn printPlan(cfg: bge.BgeM3Config, M: u32, a: std.mem.Allocator) !void {
    Out.print("── Plan for one encoder layer (M={d} tokens, H={d}, I={d})\n", .{ M, cfg.hidden_size, cfg.intermediate_size });
    var ops_list = std.ArrayList(PlannedOp){};
    defer ops_list.deinit(a);
    try planEncoderLayer(cfg, M, &ops_list, a);
    var total_us: f32 = 0;
    for (ops_list.items) |op| {
        Out.print("  [{s}] {s:<12}  flops={e:.1}  est={d:.1} μs\n", .{ op.kind, op.name, op.flops, op.est_us });
        total_us += op.est_us;
    }
    const total_ms_all_layers = total_us * @as(f32, @floatFromInt(cfg.num_hidden_layers)) / 1000.0;
    Out.print("\n  per-layer est: {d:.1} μs  ×  {d} layers  →  {d:.2} ms/token-batch forward\n\n", .{
        total_us, cfg.num_hidden_layers, total_ms_all_layers,
    });
}

fn printImportWitness(w: import_artifact.ImportArtifactWitness) void {
    Out.print("── Import artifact witness\n", .{});
    Out.print("  kind={s}  origin={s}\n", .{ @tagName(w.artifact_kind), @tagName(w.origin) });
    if (w.architecture.len > 0) Out.print("  architecture={s}\n", .{w.architecture});
    if (w.model_type.len > 0) Out.print("  model_type={s}\n", .{w.model_type});
    Out.print(
        "  tensors={d}  float={d}  integer={d}  direct_quantized={d}  mlx_triplets={d}\n",
        .{
            w.tensor_count,
            w.dense_float_tensor_count,
            w.integer_tensor_count,
            w.direct_quantized_tensor_count,
            w.mlx_affine_triplet_count,
        },
    );
    Out.print(
        "  family={s}  scheme={s}  layout={s}  homogeneous={}\n",
        .{
            @tagName(w.family),
            w.scheme.name(),
            w.layout.name(),
            w.homogeneous,
        },
    );
    Out.print("  runtime={s}\n", .{@tagName(w.runtime.class)});
    Out.print("    reason: {s}\n\n", .{w.runtime.reason});
}

fn maybeApplyWeightDtypeHint(cfg: *dense_gqa.DenseGqaConfig, w: import_artifact.ImportArtifactWitness) void {
    switch (w.scheme) {
        .dense_fp => |dt| cfg.weight_dtype = dt,
        .ggml_block => |dt| cfg.weight_dtype = dt,
        .integer_dense => |dt| cfg.weight_dtype = dt,
        .mlx_affine_triplet => |triplet| cfg.weight_dtype = triplet.packed_dtype,
        else => {},
    }
}

fn printDenseGqaDispatchPlan(
    cfg_in: dense_gqa.DenseGqaConfig,
    witness: import_artifact.ImportArtifactWitness,
    batch: i64,
    seq: i64,
    a: std.mem.Allocator,
) !void {
    var cfg = cfg_in;
    maybeApplyWeightDtypeHint(&cfg, witness);

    var g = try dense_gqa.build(a, cfg, batch, seq);
    defer g.deinit();
    var cls = try classify_mod.run(&g, a);
    defer cls.deinit();
    var plan = try schedule_mod.run(&g, cls, a);
    defer plan.deinit();

    Out.print("── Dense-GQA graph/dispatch scaffold (config truth, not execute closure)\n", .{});
    Out.print(
        "  logical_program_id={s}\n  nodes={d}  global_signature_len={d}  dispatch_entries={d}  weight_dtype={s}\n",
        .{ g.logical_program_id, g.nodes.items.len, cls.global_signature.len, plan.entries.len, @tagName(cfg.weight_dtype) },
    );
    for (plan.entries[0..@min(plan.entries.len, 12)], 0..) |e, i| {
        Out.print("  [{d}] {c} kernel={s} effect={s}\n", .{ i, e.signature_char, e.kernel_id, @tagName(e.effect) });
    }
    if (plan.entries.len > 12) {
        Out.print("  … {d} more entries omitted\n", .{plan.entries.len - 12});
    }
    Out.print("\n", .{});
}

fn isBgeLike(cfg: *const hf_config.HfConfig) bool {
    if (cfg.architectures.len > 0 and std.mem.eql(u8, cfg.architectures[0], "XLMRobertaModel")) return true;
    return std.mem.eql(u8, cfg.model_type, "xlm-roberta");
}

fn loadHfConfigFromPath(path: []const u8, a: std.mem.Allocator) !hf_config.HfConfig {
    return hf_config.readFile(path, a);
}

fn printPlanFromHfConfig(
    cfg: *const hf_config.HfConfig,
    cfg_bytes: []const u8,
    witness: import_artifact.ImportArtifactWitness,
    a: std.mem.Allocator,
) !void {
    if (dense_detect.fromHfConfig(cfg)) |dense_cfg| {
        try printDenseGqaDispatchPlan(dense_cfg, witness, 1, 128, a);
        return;
    } else |_| {}

    if (isBgeLike(cfg)) {
        const bge_cfg = try bge.loadFromConfigJson(cfg_bytes, a);
        Out.print(
            "✅ BGE/XLM-R config parsed: hidden={d} intermediate={d} layers={d} heads={d} vocab={d}\n\n",
            .{
                bge_cfg.hidden_size,
                bge_cfg.intermediate_size,
                bge_cfg.num_hidden_layers,
                bge_cfg.num_attention_heads,
                bge_cfg.vocab_size,
            },
        );
        try printPlan(bge_cfg, 128, a);
        return;
    }

    const arch = if (cfg.architectures.len > 0) cfg.architectures[0] else "<none>";
    Out.print("⚠️  config imported, but no truthful planner lane is wired for architecture={s} model_type={s}\n\n", .{
        arch,
        cfg.model_type,
    });
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const args = try std.process.argsAlloc(a);
    if (args.len < 2) {
        Out.print("usage: algebra-plan <path-to-config-or-safetensors>\n", .{});
        Out.print("example: algebra-plan ../../models/spm/config.json\n", .{});
        return;
    }
    const path = args[1];

    Out.print("=== Algebra Plan (format-agnostic) ===\n\n", .{});
    Out.print("Input: {s}\n", .{path});
    var resolved = artifact_locator.resolve(path, a) catch {
        Out.print("❌ unsupported path. Expected .safetensors, .gguf, .json, or a directory containing config.json / *.safetensors\n", .{});
        return;
    };
    defer resolved.deinit(a);

    switch (resolved.kind) {
        .safetensors => {
            var st = safetensors.readFile(resolved.path, a) catch |err| {
                Out.print("❌ failed to read safetensors: {s}\n", .{@errorName(err)});
                return;
            };
            defer st.deinit();
            Out.print("✅ safetensors: {d} tensors, data_base={d} bytes\n", .{ st.entries.len, st.data_base });
            for (st.entries[0..@min(5, st.entries.len)]) |e| {
                Out.print("   {s}  dtype={s}  shape[", .{ e.name, @tagName(e.dtype) });
                for (0..e.shape.rank) |i| Out.print("{d}{s}", .{ e.shape.dims[i], if (i + 1 < e.shape.rank) "," else "" });
                Out.print("]  {d} bytes\n", .{e.data_size});
            }
            Out.print("\n", .{});

            var cfg_storage: ?hf_config.HfConfig = null;
            if (resolved.sibling_config_path) |cfg_path| {
                cfg_storage = loadHfConfigFromPath(cfg_path, a) catch null;
            }
            defer if (cfg_storage) |*cfg| cfg.deinit();

            const witness = import_artifact.fromSafetensorsHeader(&st, if (cfg_storage) |*cfg| cfg else null);
            printImportWitness(witness);

            if (cfg_storage) |*cfg| {
                const cfg_file = try std.fs.cwd().openFile(resolved.sibling_config_path.?, .{});
                defer cfg_file.close();
                const cfg_bytes = try cfg_file.readToEndAlloc(a, 1 << 20);
                try printPlanFromHfConfig(cfg, cfg_bytes, witness, a);
            }
            return;
        },
        .gguf => {
            var meta = gguf.readFile(resolved.path, a) catch |err| {
                Out.print("❌ failed to read gguf metadata: {s}\n", .{@errorName(err)});
                return;
            };
            defer meta.deinit();
            const witness = import_artifact.fromGgufMetadata(&meta);
            printImportWitness(witness);

            if (dense_detect.fromGguf(&meta)) |dense_cfg| {
                try printDenseGqaDispatchPlan(dense_cfg, witness, 1, 128, a);
            } else |_| {
                Out.print("⚠️  GGUF metadata parsed, but no truthful graph/planner lane is wired for this architecture yet\n\n", .{});
            }
            return;
        },
        .json => {
            var cfg = hf_config.readFile(resolved.path, a) catch |err| {
                Out.print("❌ failed to read config.json: {s}\n", .{@errorName(err)});
                return;
            };
            defer cfg.deinit();
            const witness = import_artifact.fromHfConfig(&cfg);
            printImportWitness(witness);

            const f = try std.fs.cwd().openFile(resolved.path, .{});
            defer f.close();
            const bytes = try f.readToEndAlloc(a, 1 << 20);
            try printPlanFromHfConfig(&cfg, bytes, witness, a);
            return;
        },
    }
}
