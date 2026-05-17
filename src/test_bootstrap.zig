// test_bootstrap.zig — standalone root for src/serve/bootstrap.zig tests.
//
// Mirrors src/test_lease_wrap.zig's pattern (Zig 0.15 module-boundary
// workaround): the root module must live at src/ so serve/bootstrap.zig's
// `../runtime/request_lease.zig` import resolves cleanly.
//
//     zig test experiments/zigllm/src/test_bootstrap.zig

const _bootstrap = @import("serve/bootstrap.zig");

test {
    _ = _bootstrap;
}
