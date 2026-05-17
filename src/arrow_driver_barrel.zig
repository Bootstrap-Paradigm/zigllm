// arrow_driver_barrel.zig — module-root barrel for `src/serve/arrow_driver.zig`.
//
// See the Wave 6.C5 split in build.zig: `test-arrow-driver` points its
// module root at this barrel so the adapter's relative `..` imports
// (`../http/pipeline.zig`, `../http/arrows/*.zig`) resolve against
// `src/`. Same pattern as `serve_bootstrap_barrel.zig`.
//
// NOTE: this file DELIBERATELY does not force-reference the adapter
// bodies (`_ = arrow_driver`). Forcing reference would pull the real
// engine / scheduler method bodies into the link graph, which then
// requires llama.cpp symbols at link time. The adapters are exercised
// by `zig build` on the real `zigllm` binary; this barrel only
// type-checks the public surface so drift surfaces early.

pub const arrow_driver = @import("serve/arrow_driver.zig");

pub const RealTemplateAdapter = arrow_driver.RealTemplateAdapter;
pub const RealTokenizerAdapter = arrow_driver.RealTokenizerAdapter;
pub const RealSchedulerAdapter = arrow_driver.RealSchedulerAdapter;
pub const RealTemplateCacheAdapter = arrow_driver.RealTemplateCacheAdapter;
pub const RealAdmissionAdapter = arrow_driver.RealAdmissionAdapter;
pub const RealStreamWriter = arrow_driver.RealStreamWriter;
pub const SchedulerDecodeDriver = arrow_driver.SchedulerDecodeDriver;
pub const Bindings = arrow_driver.Bindings;

const std = @import("std");

test "arrow_driver types exported" {
    try std.testing.expect(@typeInfo(RealTemplateAdapter) == .@"struct");
    try std.testing.expect(@typeInfo(RealTokenizerAdapter) == .@"struct");
    try std.testing.expect(@typeInfo(RealSchedulerAdapter) == .@"struct");
    try std.testing.expect(@typeInfo(Bindings) == .@"struct");
}
