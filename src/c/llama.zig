// llama.zig — @cImport of llama.h and thin Zig-ergonomic wrappers
//
// 策略: 把 C API 原样 re-export 为 `c.xxx`, Zig 代码通过 `c.llama_decode` 调.
// 真正的 "Zig 化" (error unions, slices, RAII) 在 engine.zig 里做.

const std = @import("std");

pub const c = @cImport({
    @cInclude("llama.h");
    @cInclude("ggml.h");
    @cInclude("ggml-backend.h");
});

/// Thin error enum for llama.cpp API failures.
/// engine.zig converts these into Zig error unions at the boundary.
pub const Error = error{
    LoadModel,
    CreateContext,
    Tokenize,
    Decode,
    StateSave,
    StateLoad,
    BatchFull,
    NoFreeSeq,
    InvalidSeqId,
    SessionNotFound,
};

/// Check that a pointer returned by a llama.cpp API is not null.
pub inline fn checkPtr(ptr: anytype, err: Error) !@TypeOf(ptr.?) {
    return ptr orelse return err;
}
