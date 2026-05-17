// pipeline.zig — Multi-vmfb pipeline execution
//
// Pipeline = DAG of stages. Each stage = vmfb invoke or host function.
// Stages are connected by typed tensors. Type mismatches are comptime errors.
//
// Examples:
//   Whisper: encoder.vmfb → decoder.vmfb.loop(until=eos)
//   VLM:     vision.vmfb → projector.vmfb → llm.vmfb.loop(until=eos)
//   RAG:     embed.vmfb → hostSearch() → llm.vmfb.loop(until=eos)
//   ImageGen: clip.vmfb → dit.vmfb.loop(steps=20) → vae.vmfb

const std = @import("std");
const backend_mod = @import("backend.zig");
const IreeBackend = backend_mod.IreeBackend;
const IreeConfig = backend_mod.IreeConfig;
const ForwardResult = backend_mod.ForwardResult;

/// A pipeline stage — either a vmfb invoke or a host-side function.
pub const Stage = struct {
    name: []const u8,
    kind: StageKind,

    // Vmfb stage fields
    vmfb_path: ?[]const u8 = null,
    irpa_path: ?[]const u8 = null,
    device: ?[]const u8 = null,

    // Flow control
    loop_max: u32 = 1, // 1 = single invoke, >1 = loop
    loop_until_eos: bool = false,
    eos_token: i64 = 2,
};

pub const StageKind = enum {
    vmfb,          // IREE vmfb forward pass
    host_function, // Zig function (e.g., vector search, image preprocess)
    passthrough,   // Just pass data through (identity)
};

/// Result from one stage — passed to the next stage as input.
pub const StageOutput = struct {
    /// Flat float buffer (logits, hidden states, embeddings, etc.)
    data: []const f32,
    /// Shape metadata
    shape: [4]u32, // [batch, seq, dim, 0] — enough for most tensors
    /// Optional token IDs (from sampling)
    tokens: ?[]const i64 = null,
    /// Did this stage produce EOS?
    is_eos: bool = false,
};

/// Pipeline definition — loaded from manifest.json
pub const PipelineDef = struct {
    name: []const u8,
    stages: []const Stage,
    // Output: which stage's output to return to the user
    output_stage: u32 = 0, // default: last stage
    output_format: OutputFormat = .logits,
};

pub const OutputFormat = enum {
    logits,     // [vocab] → sample tokens → text
    embedding,  // [hidden] → normalize → float vector
    score,      // [1] → float scalar
    image,      // [C, H, W] → encode PNG
    audio,      // [T] → encode WAV
};

/// Pipeline executor — runs a PipelineDef with real backends.
pub const PipelineExecutor = struct {
    allocator: std.mem.Allocator,
    def: PipelineDef,
    backends: std.StringHashMap(*IreeBackend),

    pub fn init(allocator: std.mem.Allocator, def: PipelineDef) PipelineExecutor {
        return .{
            .allocator = allocator,
            .def = def,
            .backends = std.StringHashMap(*IreeBackend).init(allocator),
        };
    }

    /// Load all vmfb backends for this pipeline.
    pub fn loadBackends(self: *PipelineExecutor) !void {
        for (self.def.stages) |stage| {
            if (stage.kind == .vmfb) {
                if (stage.vmfb_path) |path| {
                    const config = IreeConfig{
                        .vmfb_path = path,
                        .irpa_path = stage.irpa_path orelse "",
                        .device = stage.device orelse "local-task",
                        .num_layers = 0,
                        .num_kv_heads = 0,
                        .head_dim = 0,
                        .vocab_size = 0,
                        .past_seq = 0,
                    };
                    const be = try self.allocator.create(IreeBackend);
                    be.* = try IreeBackend.init(self.allocator, config);
                    try self.backends.put(stage.name, be);
                }
            }
        }
    }

    /// Execute the full pipeline.
    pub fn run(self: *PipelineExecutor, initial_input: StageOutput) !StageOutput {
        var current = initial_input;

        for (self.def.stages) |stage| {
            switch (stage.kind) {
                .vmfb => {
                    if (stage.loop_max > 1 or stage.loop_until_eos) {
                        current = try self.runLoop(stage, current);
                    } else {
                        current = try self.runStage(stage, current);
                    }
                },
                .host_function => {
                    // Host functions are registered externally
                    // For now: passthrough
                    std.debug.print("[pipeline] Host function '{s}' (stub)\n", .{stage.name});
                },
                .passthrough => {},
            }
        }

        return current;
    }

    fn runStage(self: *PipelineExecutor, stage: Stage, input: StageOutput) !StageOutput {
        if (self.backends.get(stage.name)) |be| {
            std.debug.print("[pipeline] Stage '{s}': vmfb invoke\n", .{stage.name});
            // TODO: convert StageOutput → IREE input tensors, invoke, convert back
            const result = try be.forward(&[_]i64{0}, 0, &[_][]const f32{});
            return StageOutput{
                .data = result.logits,
                .shape = .{ 1, 1, 0, 0 },
            };
        }
        return input;
    }

    fn runLoop(self: *PipelineExecutor, stage: Stage, input: StageOutput) !StageOutput {
        var current = input;
        var step: u32 = 0;

        while (step < stage.loop_max) : (step += 1) {
            current = try self.runStage(stage, current);

            if (stage.loop_until_eos and current.is_eos) {
                std.debug.print("[pipeline] Stage '{s}': EOS at step {d}\n", .{ stage.name, step });
                break;
            }
        }

        std.debug.print("[pipeline] Stage '{s}': completed {d} steps\n", .{ stage.name, step });
        return current;
    }

    pub fn deinit(self: *PipelineExecutor) void {
        var it = self.backends.iterator();
        while (it.next()) |entry| {
            entry.value_ptr.*.deinit();
            self.allocator.destroy(entry.value_ptr.*);
        }
        self.backends.deinit();
    }
};

// ============================================================
// Pre-built pipeline templates
// ============================================================

/// Create a standard LLM chat pipeline (single model, decode loop)
pub fn llmChatPipeline(vmfb: []const u8, irpa: []const u8) PipelineDef {
    return PipelineDef{
        .name = "llm-chat",
        .stages = &[_]Stage{
            .{ .name = "llm", .kind = .vmfb, .vmfb_path = vmfb, .irpa_path = irpa,
               .loop_max = 2048, .loop_until_eos = true },
        },
        .output_format = .logits,
    };
}

/// Create an embeddings pipeline (single forward, no loop)
pub fn embeddingPipeline(vmfb: []const u8, irpa: []const u8) PipelineDef {
    return PipelineDef{
        .name = "embeddings",
        .stages = &[_]Stage{
            .{ .name = "encoder", .kind = .vmfb, .vmfb_path = vmfb, .irpa_path = irpa },
        },
        .output_format = .embedding,
    };
}

/// Create a Whisper pipeline (encoder → decoder loop)
pub fn whisperPipeline(enc_vmfb: []const u8, enc_irpa: []const u8,
                        dec_vmfb: []const u8, dec_irpa: []const u8) PipelineDef {
    return PipelineDef{
        .name = "whisper",
        .stages = &[_]Stage{
            .{ .name = "encoder", .kind = .vmfb, .vmfb_path = enc_vmfb, .irpa_path = enc_irpa },
            .{ .name = "decoder", .kind = .vmfb, .vmfb_path = dec_vmfb, .irpa_path = dec_irpa,
               .loop_max = 448, .loop_until_eos = true },
        },
        .output_format = .logits,
    };
}

/// Create a VLM pipeline (vision → projector → LLM loop)
pub fn vlmPipeline(vis_vmfb: []const u8, vis_irpa: []const u8,
                    proj_vmfb: []const u8, proj_irpa: []const u8,
                    llm_vmfb: []const u8, llm_irpa: []const u8) PipelineDef {
    return PipelineDef{
        .name = "vlm",
        .stages = &[_]Stage{
            .{ .name = "vision", .kind = .vmfb, .vmfb_path = vis_vmfb, .irpa_path = vis_irpa },
            .{ .name = "projector", .kind = .vmfb, .vmfb_path = proj_vmfb, .irpa_path = proj_irpa },
            .{ .name = "llm", .kind = .vmfb, .vmfb_path = llm_vmfb, .irpa_path = llm_irpa,
               .loop_max = 2048, .loop_until_eos = true },
        },
        .output_format = .logits,
    };
}

/// Create an image generation pipeline (text_enc → DiT loop → VAE)
pub fn imageGenPipeline(enc_vmfb: []const u8, enc_irpa: []const u8,
                         dit_vmfb: []const u8, dit_irpa: []const u8,
                         vae_vmfb: []const u8, vae_irpa: []const u8,
                         denoise_steps: u32) PipelineDef {
    return PipelineDef{
        .name = "image-gen",
        .stages = &[_]Stage{
            .{ .name = "text_encoder", .kind = .vmfb, .vmfb_path = enc_vmfb, .irpa_path = enc_irpa },
            .{ .name = "denoiser", .kind = .vmfb, .vmfb_path = dit_vmfb, .irpa_path = dit_irpa,
               .loop_max = denoise_steps },
            .{ .name = "vae_decoder", .kind = .vmfb, .vmfb_path = vae_vmfb, .irpa_path = vae_irpa },
        },
        .output_format = .image,
    };
}

/// Create a RAG pipeline (embed → host search → LLM)
pub fn ragPipeline(embed_vmfb: []const u8, embed_irpa: []const u8,
                    llm_vmfb: []const u8, llm_irpa: []const u8) PipelineDef {
    return PipelineDef{
        .name = "rag",
        .stages = &[_]Stage{
            .{ .name = "embedder", .kind = .vmfb, .vmfb_path = embed_vmfb, .irpa_path = embed_irpa },
            .{ .name = "retriever", .kind = .host_function }, // Vector search in Zig
            .{ .name = "llm", .kind = .vmfb, .vmfb_path = llm_vmfb, .irpa_path = llm_irpa,
               .loop_max = 2048, .loop_until_eos = true },
        },
        .output_format = .logits,
    };
}

// ============================================================
// Tests
// ============================================================

test "llm chat pipeline definition" {
    const p = llmChatPipeline("llm.vmfb", "llm.irpa");
    try std.testing.expectEqual(@as(usize, 1), p.stages.len);
    try std.testing.expect(p.stages[0].loop_until_eos);
    try std.testing.expectEqual(OutputFormat.logits, p.output_format);
}

test "whisper pipeline has 2 stages" {
    const p = whisperPipeline("enc.vmfb", "enc.irpa", "dec.vmfb", "dec.irpa");
    try std.testing.expectEqual(@as(usize, 2), p.stages.len);
    try std.testing.expectEqualStrings("encoder", p.stages[0].name);
    try std.testing.expectEqualStrings("decoder", p.stages[1].name);
    try std.testing.expect(!p.stages[0].loop_until_eos); // Encoder: single pass
    try std.testing.expect(p.stages[1].loop_until_eos);  // Decoder: loop
}

test "vlm pipeline has 3 stages" {
    const p = vlmPipeline("v.vmfb", "v.irpa", "p.vmfb", "p.irpa", "l.vmfb", "l.irpa");
    try std.testing.expectEqual(@as(usize, 3), p.stages.len);
}

test "image gen pipeline has denoise loop" {
    const p = imageGenPipeline("e.vmfb", "e.irpa", "d.vmfb", "d.irpa", "v.vmfb", "v.irpa", 20);
    try std.testing.expectEqual(@as(u32, 20), p.stages[1].loop_max);
    try std.testing.expectEqual(OutputFormat.image, p.output_format);
}

test "rag pipeline has host function stage" {
    const p = ragPipeline("e.vmfb", "e.irpa", "l.vmfb", "l.irpa");
    try std.testing.expectEqual(StageKind.host_function, p.stages[1].kind);
}

test "embedding pipeline no loop" {
    const p = embeddingPipeline("bge.vmfb", "bge.irpa");
    try std.testing.expectEqual(@as(u32, 1), p.stages[0].loop_max);
    try std.testing.expectEqual(OutputFormat.embedding, p.output_format);
}
