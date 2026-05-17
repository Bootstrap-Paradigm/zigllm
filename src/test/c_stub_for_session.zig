// c_stub_for_session.zig — minimal stub for the `c` module that
// session.zig imports.
//
// session.zig only touches `c.llama_token` and `c.llama_seq_id` as
// typedefs. The real module does `@cImport` of llama.h + ggml.h, which
// drags in the whole llama.cpp build. For property tests we don't need
// any of that — we just need the two integer typedefs to exist with
// compatible sizes so the SessionPool buffer math works.
//
// Type widths mirror llama.h (2026-04-17): llama_token and llama_seq_id
// are both i32.

pub const c = struct {
    pub const llama_token = i32;
    pub const llama_seq_id = i32;
};
