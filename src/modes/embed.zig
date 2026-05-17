// embed.zig — Embedding extraction mode.
//
// Tokenizes input text, runs llama_encode to fill KV, then extracts the
// embedding vector via llama_get_embeddings_ith. Outputs a JSON array
// of floats to stdout.
//
// Requires a model that supports embeddings (e.g. nomic-embed, bge, etc.)
// or any decoder model with embeddings=true (uses last-token hidden state).

const std = @import("std");
const c_mod = @import("c");
const c = c_mod.c;
const build_config = @import("config");
const engine_mod = @import("engine");
const gpu_layer_policy = @import("../runtime/gpu_layer_policy.zig");
const Engine = engine_mod.Engine;
const retrieval = @import("retrieval");
const embed_provider_factory = @import("embed_provider_factory.zig");
const decode_validator_mod = if (build_config.use_mfa)
    @import("../engine/decode_validator.zig")
else
    @import("../engine/decode_validator_stub.zig");
// validator_zc.zig has extern "c" refs to libmfa's ccv_nnc_* symbols that
// are only linked when -Dmfa=true. Under -Dmfa=false, swap in a stub that
// preserves the API shape but does nothing. Pattern mirrors
// decode_validator_mod above.
const validator_zc_mod = if (build_config.use_mfa)
    @import("../engine/validator_zc.zig")
else
    @import("../engine/validator_zc_stub.zig");

pub const EmbedConfig = struct {
    model_path: [:0]const u8,
    n_ctx: u32 = 4096,
    auto_fit: bool = false,
    gpu_layers_override: ?i32 = null,
    flash_attn: engine_mod.FlashAttentionMode = .auto,
};

pub fn run(alloc: std.mem.Allocator, text: []const u8, config: EmbedConfig) !void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };

    // Suppress llama.cpp logging
    const silent_log: c.ggml_log_callback = struct {
        fn f(_: c.enum_ggml_log_level, _: [*c]const u8, _: ?*anyopaque) callconv(std.builtin.CallingConvention.c) void {}
    }.f;
    c.llama_log_set(silent_log, null);
    c.ggml_backend_load_all();

    const gpu_layers = gpu_layer_policy.resolveFromLegacyFlags(
        config.model_path,
        config.n_ctx,
        config.auto_fit,
        config.gpu_layers_override,
    );
    gpu_layer_policy.printResolution("embed", config.flash_attn.label(), gpu_layers);

    // Phase 3 (T75): set ZIGLLM_VALIDATE_NORMS=1 to intercept every
    // RMS_NORM/NORM tensor during decode and compare MFA's own output
    // against ggml's on REAL hidden state. Report printed at deinit.
    var validator_opt: ?*decode_validator_mod.DecodeValidator = null;
    var cb_eval: c.ggml_backend_sched_eval_callback = null;
    var cb_eval_user_data: ?*anyopaque = null;
    if (std.process.getEnvVarOwned(alloc, "ZIGLLM_VALIDATE_NORMS") catch null) |ev| {
        defer alloc.free(ev);
        if (ev.len > 0 and !std.mem.eql(u8, ev, "0")) {
            if (decode_validator_mod.DecodeValidator.init(alloc)) |v| {
                const hp = alloc.create(decode_validator_mod.DecodeValidator) catch null;
                if (hp) |h| {
                    h.* = v;
                    // ZIGLLM_VALIDATE_VERBOSE=1 enables per-tensor log lines.
                    const vv = std.process.getEnvVarOwned(alloc, "ZIGLLM_VALIDATE_VERBOSE") catch null;
                    if (vv) |vs| {
                        defer alloc.free(vs);
                        h.verbose = vs.len > 0 and !std.mem.eql(u8, vs, "0");
                    }
                    // ZIGLLM_VALIDATE_MAX_ABS — override the safety envelope.
                    // Default 255 (unpatched MFA f16 overflow boundary). With
                    // the local zigllm patch to NormalizationKernel.cpp the
                    // envelope expands; set e.g. "1e9" to effectively disable
                    // the skip.
                    const mv = std.process.getEnvVarOwned(alloc, "ZIGLLM_VALIDATE_MAX_ABS") catch null;
                    if (mv) |ms| {
                        defer alloc.free(ms);
                        h.max_abs_input = std.fmt.parseFloat(f32, ms) catch h.max_abs_input;
                    }
                    // ZIGLLM_SUBSTITUTE_NORMS=1 turns on live hijack: MFA's
                    // output replaces ggml's in-flight. Use with care — set
                    // ZIGLLM_VALIDATE_MAX_ABS appropriately for your MFA build.
                    const sv = std.process.getEnvVarOwned(alloc, "ZIGLLM_SUBSTITUTE_NORMS") catch null;
                    if (sv) |ss| {
                        defer alloc.free(ss);
                        h.substitute = ss.len > 0 and !std.mem.eql(u8, ss, "0");
                        if (h.substitute) {
                            std.debug.print("[embed] ZIGLLM_SUBSTITUTE_NORMS=on → MFA hijacks ggml norm output\n", .{});
                        }
                    }
                    validator_opt = h;
                    cb_eval = decode_validator_mod.cbEval;
                    cb_eval_user_data = @ptrCast(h);
                    std.debug.print("[embed] ZIGLLM_VALIDATE_NORMS=on → cb_eval wired\n", .{});
                } else {
                    var drop = v;
                    drop.deinit();
                }
            } else |err| {
                std.debug.print("[embed] validator init failed ({s})\n", .{@errorName(err)});
            }
        }
    }
    defer if (validator_opt) |v| {
        const FLW = struct {
            file: std.fs.File,
            pub fn print(w: @This(), comptime fmt: []const u8, args: anytype) !void {
                var buf: [512]u8 = undefined;
                const s = try std.fmt.bufPrint(&buf, fmt, args);
                _ = try w.file.write(s);
            }
        };
        v.printReport(FLW{ .file = stdout }) catch {};
        v.deinit();
        alloc.destroy(v);
    };

    // ZIGLLM_SUBSTITUTE_ZEROCOPY=1 — zero-copy MFA substitute via
    // ggml_backend_buffer_get_base + newBufferWithBytesNoCopy. Mutually
    // exclusive with the regular validator (if VALIDATE_NORMS wired cb_eval
    // above, skip zerocopy).
    var zc_opt: ?*validator_zc_mod.ValidatorZC = null;
    if (cb_eval == null) {
        const zv = std.process.getEnvVarOwned(alloc, "ZIGLLM_SUBSTITUTE_ZEROCOPY") catch null;
        if (zv) |zs| {
            defer alloc.free(zs);
            if (zs.len > 0 and !std.mem.eql(u8, zs, "0")) {
                if (validator_zc_mod.ValidatorZC.init(alloc, 128 * 1024)) |zv_inst| {
                    const hp = alloc.create(validator_zc_mod.ValidatorZC) catch null;
                    if (hp) |h| {
                        h.* = zv_inst;
                        zc_opt = h;
                        cb_eval = validator_zc_mod.cbEvalZC;
                        cb_eval_user_data = @ptrCast(h);
                        std.debug.print("[embed] ZIGLLM_SUBSTITUTE_ZEROCOPY=on → MFA zero-copy hijack\n", .{});
                    } else {
                        var drop = zv_inst;
                        drop.deinit();
                    }
                } else |err| {
                    std.debug.print("[embed] zero-copy validator init failed ({s})\n", .{@errorName(err)});
                }
            }
        }
    }
    defer if (zc_opt) |z| {
        const FLW2 = struct {
            file: std.fs.File,
            pub fn print(w: @This(), comptime fmt: []const u8, args: anytype) !void {
                var buf: [512]u8 = undefined;
                const s = try std.fmt.bufPrint(&buf, fmt, args);
                _ = try w.file.write(s);
            }
        };
        validator_zc_mod.printReport(z, FLW2{ .file = stdout }) catch {};
        z.deinit();
        alloc.destroy(z);
    };

    var eng = Engine.init(alloc, .{
        .model_path = config.model_path,
        .n_gpu_layers = gpu_layers.n_gpu_layers,
        .n_ctx = gpu_layers.n_ctx,
        .n_seq_max = 1,
        .flash_attn = config.flash_attn,
        .embeddings = true, // Enable embedding extraction
        .cb_eval = cb_eval,
        .cb_eval_user_data = cb_eval_user_data,
    }) catch {
        std.debug.print("ERROR: failed to load model: {s}\n", .{config.model_path});
        return;
    };
    defer eng.deinit();

    const n_embd = eng.nEmbd();
    const model_id = std.fs.path.basename(std.mem.sliceTo(config.model_path, 0));
    var provider_impl = try embed_provider_factory.init(alloc, model_id, &eng, 1);
    defer provider_impl.deinit();
    var scheduler = retrieval.Scheduler.init(.{
        .provider = provider_impl.provider(),
    });

    const emb = try alloc.alloc(f32, n_embd);
    defer alloc.free(emb);
    const prepared = try retrieval.dense_text.prepare(alloc, text);
    defer prepared.deinit(alloc);

    const requests = [_]retrieval.EmbedRequest{retrieval.EmbedRequest.of(prepared.text)};
    var results = [_]retrieval.EmbedResult{.{ .vec = emb }};

    scheduler.embed(alloc, &requests, &results) catch |err| {
        const detail = results[0].err orelse err;
        std.debug.print("ERROR: embedding failed: {s}\n", .{@errorName(detail)});
        return;
    };
    if (results[0].err) |err| {
        std.debug.print("ERROR: embedding failed: {s}\n", .{@errorName(err)});
        return;
    }

    std.debug.print("[embed] {d} tokens -> {d}-dim vector via {s}\n", .{
        results[0].tokens,
        n_embd,
        provider_impl.name(),
    });

    // Output as JSON array
    _ = stdout.write("[") catch return;
    for (emb, 0..) |val, i| {
        var buf: [32]u8 = undefined;
        const s = std.fmt.bufPrint(&buf, "{d:.6}", .{val}) catch continue;
        _ = stdout.write(s) catch return;
        if (i + 1 < emb.len) {
            _ = stdout.write(",") catch return;
        }
    }
    _ = stdout.write("]\n") catch return;
}
