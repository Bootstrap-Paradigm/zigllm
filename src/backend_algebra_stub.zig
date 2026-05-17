// backend_algebra_stub.zig — void placeholder for non-algebra builds.
//
// The real `backend_algebra.zig` has transitive relative imports
// (e.g. `c/llama.zig`) that currently confuse the module graph when
// compiled under the default ggml backend. main.zig's `@import` for
// the algebra backend is gated behind a comptime `if`, but Zig 0.15.2
// still type-checks both branches. Routing the un-taken branch
// through this stub keeps the graph clean.
//
// When building with `-Dbackend=algebra`, build.zig wires the import
// name `backend_algebra_runtime` to the real backend_algebra.zig
// instead. This stub mirrors just enough API shape for non-algebra
// builds to type-check cleanly. AA档, 2026-04-18.

pub const Config = struct {
    model_path: ?[*:0]const u8 = null,
    temperature: f32 = 0,
    top_k: i32 = 40,
    top_p: f32 = 0.9,
    max_tokens: u32 = 256,
    seed: u32 = 42,
    trace: bool = false,
};

pub const Backend = struct {
    pub fn deinit(self: *Backend) void {
        _ = self;
    }

    pub fn chat(self: *Backend, prompt: []const u8, config: Config) !void {
        _ = self;
        _ = prompt;
        _ = config;
        return error.AlgebraBackendUnavailable;
    }
};

pub fn init(config: Config) !Backend {
    _ = config;
    return error.AlgebraBackendUnavailable;
}

pub fn runSelfTestMfaGemm(M: u32, N: u32, K: u32, iters: u32) !void {
    _ = M;
    _ = N;
    _ = K;
    _ = iters;
    return error.AlgebraBackendUnavailable;
}
