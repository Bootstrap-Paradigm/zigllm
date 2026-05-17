// endpoint.zig — Output format routing for different AI tasks
//
// Same vmfb pipeline, different output formats:
//   /v1/chat/completions  → logits → sample → text (streaming SSE)
//   /v1/embeddings        → hidden states → normalize → float vector
//   /v1/rerank            → CLS hidden → score → float scalar
//   /v1/images            → pixel tensor → encode PNG → bytes
//   /v1/audio             → waveform → encode WAV → bytes
//
// Endpoint is a thin wrapper: Pipeline.run() → format(output)

const std = @import("std");
const pipeline_mod = @import("pipeline.zig");
const PipelineDef = pipeline_mod.PipelineDef;
const StageOutput = pipeline_mod.StageOutput;
const OutputFormat = pipeline_mod.OutputFormat;

/// Endpoint definition — maps HTTP route to pipeline + output format.
pub const EndpointDef = struct {
    route: []const u8,         // "/v1/chat/completions"
    pipeline_name: []const u8, // "llm-chat"
    output_format: OutputFormat,
    streaming: bool = false,
    max_tokens: u32 = 2048,
};

/// Format pipeline output for the client.
pub fn formatOutput(output: StageOutput, format: OutputFormat, allocator: std.mem.Allocator) !FormattedOutput {
    switch (format) {
        .logits => {
            // Argmax → token ID
            const token = argmax(output.data);
            return FormattedOutput{ .token = token };
        },
        .embedding => {
            // Mean pool + L2 normalize
            const dim = output.shape[2];
            if (dim == 0) return FormattedOutput{ .embedding = &[_]f32{} };

            const seq_len = output.shape[1];
            const embedding = try allocator.alloc(f32, dim);

            // Mean pooling over seq dim
            for (0..dim) |d| {
                var sum: f32 = 0;
                for (0..seq_len) |s| {
                    sum += output.data[s * dim + d];
                }
                embedding[d] = sum / @as(f32, @floatFromInt(seq_len));
            }

            // L2 normalize
            var norm: f32 = 0;
            for (embedding) |v| norm += v * v;
            norm = @sqrt(norm);
            if (norm > 1e-12) {
                for (embedding) |*v| v.* /= norm;
            }

            return FormattedOutput{ .embedding = embedding };
        },
        .score => {
            // CLS token (first position) → scalar score
            const score = if (output.data.len > 0) output.data[0] else 0;
            return FormattedOutput{ .score = score };
        },
        .image => {
            // Raw pixel data (caller encodes to PNG)
            return FormattedOutput{ .image_data = output.data };
        },
        .audio => {
            // Raw waveform (caller encodes to WAV)
            return FormattedOutput{ .audio_data = output.data };
        },
    }
}

pub const FormattedOutput = union(enum) {
    token: i64,
    embedding: []const f32,
    score: f32,
    image_data: []const f32,
    audio_data: []const f32,
};

fn argmax(data: []const f32) i64 {
    if (data.len == 0) return 0;
    var best: usize = 0;
    var best_val: f32 = data[0];
    for (data[1..], 1..) |v, i| {
        if (v > best_val) { best_val = v; best = i; }
    }
    return @intCast(best);
}

/// Cosine similarity between two normalized embeddings.
pub fn cosineSimilarity(a: []const f32, b: []const f32) f32 {
    if (a.len != b.len or a.len == 0) return 0;
    var dot: f32 = 0;
    for (a, b) |va, vb| dot += va * vb;
    return dot; // Already normalized → dot = cosine
}

// ============================================================
// Pre-built endpoint configs
// ============================================================

pub const CHAT_ENDPOINT = EndpointDef{
    .route = "/v1/chat/completions",
    .pipeline_name = "llm-chat",
    .output_format = .logits,
    .streaming = true,
};

pub const EMBEDDING_ENDPOINT = EndpointDef{
    .route = "/v1/embeddings",
    .pipeline_name = "embeddings",
    .output_format = .embedding,
    .streaming = false,
};

pub const RERANK_ENDPOINT = EndpointDef{
    .route = "/v1/rerank",
    .pipeline_name = "cross-encoder",
    .output_format = .score,
    .streaming = false,
};

pub const IMAGE_ENDPOINT = EndpointDef{
    .route = "/v1/images/generations",
    .pipeline_name = "image-gen",
    .output_format = .image,
    .streaming = false,
};

pub const TRANSCRIBE_ENDPOINT = EndpointDef{
    .route = "/v1/audio/transcriptions",
    .pipeline_name = "whisper",
    .output_format = .logits, // Decode logits → text
    .streaming = true,
};

// ============================================================
// Tests
// ============================================================

test "argmax" {
    const data = [_]f32{ 0.1, 0.5, 0.3, 0.9, 0.2 };
    try std.testing.expectEqual(@as(i64, 3), argmax(&data));
}

test "format embedding with normalize" {
    const allocator = std.testing.allocator;
    const output = StageOutput{
        .data = &[_]f32{ 3.0, 4.0, 0.0, 0.0 }, // seq=2, dim=2
        .shape = .{ 1, 2, 2, 0 },
    };
    const result = try formatOutput(output, .embedding, allocator);
    const emb = result.embedding;
    defer allocator.free(emb);
    // Mean pool: [(3+0)/2, (4+0)/2] = [1.5, 2.0]
    // Norm: sqrt(1.5² + 2²) = 2.5
    // Normalized: [0.6, 0.8]
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), emb[0], 0.01);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), emb[1], 0.01);
}

test "format score" {
    const output = StageOutput{
        .data = &[_]f32{ 0.95, 0.1, 0.2 },
        .shape = .{ 1, 1, 3, 0 },
    };
    const result = try formatOutput(output, .score, std.testing.allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), result.score, 0.001);
}

test "cosine similarity" {
    // Same direction
    try std.testing.expectApproxEqAbs(@as(f32, 1.0),
        cosineSimilarity(&[_]f32{ 0.6, 0.8 }, &[_]f32{ 0.6, 0.8 }), 0.001);
    // Orthogonal
    try std.testing.expectApproxEqAbs(@as(f32, 0.0),
        cosineSimilarity(&[_]f32{ 1.0, 0.0 }, &[_]f32{ 0.0, 1.0 }), 0.001);
}

test "endpoint definitions" {
    try std.testing.expect(CHAT_ENDPOINT.streaming);
    try std.testing.expect(!EMBEDDING_ENDPOINT.streaming);
    try std.testing.expectEqual(OutputFormat.score, RERANK_ENDPOINT.output_format);
}
