// algebra_plan_bundle.zig — Barrel for `zig build algebra-plan` tool.
//
// Placed at src/ root so the tool's module tree contains both
// intake/safetensors_reader.zig and engine/bge_m3.zig (and transitively
// ir/tensor.zig). tools/algebra_plan.zig imports this bundle instead of
// cross-module paths that would fail "import outside module path".

pub const safetensors = @import("intake/safetensors_reader.zig");
pub const hf_config = @import("intake/hf_config.zig");
pub const gguf = @import("intake/gguf_reader.zig");
pub const artifact_locator = @import("intake/artifact_locator.zig");
pub const dense_detect = @import("intake/arch/detect.zig");
pub const dense_gqa = @import("intake/arch/dense_gqa.zig");
pub const bge = @import("engine/bge_m3.zig");
pub const classify = @import("ir/pass/classify.zig");
pub const schedule = @import("ir/pass/schedule.zig");
pub const import_artifact = @import("artifact/import_artifact_witness.zig");
