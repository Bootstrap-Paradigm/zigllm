// test_ir_all.zig — Top-level aggregator so `zig test src/test_ir_all.zig`
// runs all ir/ + artifact/ module tests without editing build.zig.

const std = @import("std");

test {
    _ = @import("ir/tensor.zig");
    _ = @import("ir/ops.zig");
    _ = @import("ir/graph.zig");
    _ = @import("ir/permutation.zig");
    _ = @import("ir/shape_infer.zig");
    _ = @import("ir/printer.zig");
    _ = @import("ir/pass/classify.zig");
    _ = @import("ir/pass/signature.zig");
    _ = @import("ir/pass/algebra_match.zig");
    // Wave 8.3: signature-dispatch parity integration tests (S1..S10 + bonus).
    _ = @import("test_signature_integration.zig");
    _ = @import("ir/pass/layer2_driver.zig");
    _ = @import("ir/pass/schedule.zig");
    _ = @import("artifact/dispatch_plan.zig");
    _ = @import("artifact/import_artifact_witness.zig");
    _ = @import("intake/arch/dense_gqa.zig");
    _ = @import("intake/artifact_locator.zig");
    _ = @import("intake/gguf_reader.zig");
    _ = @import("intake/hf_config.zig");
    _ = @import("intake/arch/detect.zig");
    _ = @import("ir/pass/verify.zig");
    _ = @import("intake/arch/moe.zig");
    _ = @import("ir/pass/place.zig");
    _ = @import("ir/pass/memory_plan.zig");
    _ = @import("ir/pass/backward_pass.zig");
    _ = @import("intake/safetensors_reader.zig");
    _ = @import("intake/arch/moe_detect.zig");
    // pckc_registry.zig DELETED in M1 Phase 1-b (double_registry discharge).
    // Canonical: kernel_registry.zig (already imported transitively).
    _ = @import("kernel_registry.zig");
    _ = @import("ir/mesh.zig");
    _ = @import("ir/pass/place_full.zig");
    _ = @import("intake/arch/mla.zig");
    _ = @import("ir/pass/speculate.zig");
    _ = @import("ir/pass/adapter.zig");
    _ = @import("intake/lora_loader.zig");
    _ = @import("admission/custom_op_lane.zig");
    _ = @import("admission/tensor_ipc.zig");
    _ = @import("runtime/evidence_archive.zig");
    _ = @import("runtime/manifest_evolution.zig");
    _ = @import("runtime/native_backend_stub.zig");
    _ = @import("host_shell_evidence.zig");
    _ = @import("ir/pass/auto_lower.zig");
    _ = @import("ir/pass/pure_region_normalize.zig");
    _ = @import("ir/cascade_placement.zig");
    _ = @import("runtime/executor.zig");
    _ = @import("intake/mlir_parse.zig");
    // T_A-T_F foundations (2026-04-17 FINAL + rollback-survived)
    _ = @import("ir/kernel_contract.zig");
    _ = @import("ir/contract_validator.zig");
    _ = @import("ir/dispatch.zig");
    _ = @import("ir/dispatch_result.zig");
    _ = @import("ir/cost/cost_registry.zig");
    _ = @import("ir/cost/coststore_fn.zig");
    _ = @import("engine/mfa_ops.zig");
    _ = @import("engine/mfa_helpers.zig");
    _ = @import("engine/mtl_buffer_kind.zig");
    _ = @import("engine/validator_gemm_zc_test.zig");
    // NOTE: engine/validator_layernorm_zc.zig + engine/validator_zc.zig are
    // NOT imported here — they `@import("c")` which is a build-graph module
    // (ggml.h + llama.h), and the test-runner context has no such module.
    // These files' inline tests run under `zig build` driven tests, not the
    // bare `zig test src/test_ir_all.zig` invocation.
    _ = @import("engine/bge_m3.zig");
    _ = @import("tokenizer/sentencepiece.zig");
    // Category-theoretic integrations (2026-04-18)
    _ = @import("ir/pass_category.zig");
    _ = @import("ir/pipeline.zig");
    _ = @import("ir/formula_free_bridge.zig");
    // echo_custom_op.zig is an exe — built via `zig build echo-custom-op` —
    // not imported here. Its tests live inline in the file and run when the
    // build target includes it.
}
