//! Build-steps registry: single source of truth for top-level `zig build <id>` targets.
//!
//! Purpose (industrial-grade, Wave 4.4 of ~/.claude/plans/generic-churning-aho.md):
//!   1. Stop parallel-agent collisions on build.zig when each adds a new tool
//!      (memory `reference_build_zig_multi_agent_merge_pattern`). Agents append
//!      to the END of their category array only; they never edit existing rows.
//!   2. Provide a machine-readable inventory for `scripts/ci_full_check.sh`
//!      drift check (Wave 4.5): #rows here should track #top-level steps in
//!      build.zig. Drift = CI fail.
//!   3. Be consumable by future `build.zig` iteration (Wave 8+ migration) so
//!      new tools register here once, not in 4 places.
//!
//! Zero-cost discipline: this file is compile-time-only. `tools` is a comptime
//! slice; `assertIdsUnique()` runs at comptime; runtime cost is zero.
//!
//! Multi-agent discipline:
//!   - Add new tool = append to appropriate category array (smokes / benches /
//!     witnesses / ci_gates / runtime / inspection). Do NOT reorder existing
//!     rows. Do NOT edit another agent's row.
//!   - Schema change = bump `schema_version`, add field with default, document
//!     in `docs/deprecated_2026_07.md` if removing a field.

const std = @import("std");

pub const schema_version: u8 = 1;

pub const Category = enum {
    /// One-button regression / aggregate targets.
    aggregate,
    /// Numerical correctness / substitution / parity smoke tests.
    smoke,
    /// Throughput / latency / phase benchmarks.
    bench,
    /// Separate-binary witnesses (per admission-lane contract, memory
    /// `feedback_separate_binaries_as_contract`). Do NOT merge these into a
    /// meta-dispatcher.
    witness,
    /// CI gates that emit artifacts consumed by scripts.
    ci_gate,
    /// User-facing runtime binaries (zigllm / zigllm-bench / zigllm-calibrate).
    runtime,
    /// Operational inspection / reporting (non-gate).
    inspection,
    /// Test-only steps (unit / property / integration).
    test_only,
    /// Lifecycle (build / link) targets for libraries, not tools.
    library,
};

/// Canonical metadata for one `zig build <id>` step.
pub const ToolEntry = struct {
    id: []const u8,
    source: []const u8,
    description: []const u8,
    category: Category,
    links_mfa: bool = false,
    links_llama: bool = false,
    links_metal: bool = false,
    /// If true, this step requires a model file at runtime (not CI-safe
    /// without `models/` populated).
    needs_model: bool = false,
    /// Corresponds to the first commit / Wave that shipped this step. New
    /// entries set to 'live-2026-04-19' or later.
    added_wave: []const u8 = "pre-wave-4",
};

// -----------------------------------------------------------------------------
// Category arrays (disjoint — agents pick one and append to END).
// Ordering within each array is by introduction date (oldest first).
// -----------------------------------------------------------------------------

/// Aggregate / regression targets.
pub const aggregate_tools = [_]ToolEntry{
    .{
        .id = "smoke",
        .source = "build.zig",
        .description = "One-button regression: unit tests + SPM + MFA-ops + BGE-M3 + algebra-plan + Octen embed",
        .category = .aggregate,
    },
};

/// Numerical / substitution smoke tests.
pub const smoke_tools = [_]ToolEntry{
    .{
        .id = "spm-smoke",
        .source = "src/tools/spm_smoke.zig",
        .description = "Live SentencePiece F2 smoke test (loads SPM .model, encodes + decodes)",
        .category = .smoke,
    },
    .{
        .id = "bge-m3-smoke",
        .source = "src/tools/bge_m3_smoke.zig",
        .description = "BGE-M3 forward-path smoke (embed lookup + MFA LayerNorm)",
        .category = .smoke,
        .links_mfa = true,
        .links_llama = true,
        .links_metal = true,
        .needs_model = true,
    },
    .{
        .id = "mfa-gemm-zc-smoke",
        .source = "src/tools/mfa_gemm_zc_smoke.zig",
        .description = "MFA GEMM zero-copy substitute smoke (device + MFA ctx + tiny GEMM encode)",
        .category = .smoke,
        .links_mfa = true,
        .links_llama = true,
        .links_metal = true,
    },
    .{
        .id = "mfa-layernorm-zc-smoke",
        .source = "src/tools/mfa_layernorm_zc_smoke.zig",
        .description = "LayerNorm zero-copy MFA substitute smoke (synthetic tensor, no llama.cpp model)",
        .category = .smoke,
        .links_mfa = true,
        .links_llama = true,
        .links_metal = true,
    },
    .{
        .id = "mfa-norm-parity",
        .source = "src/tools/mfa_norm_parity.zig",
        .description = "CPU vs MFA GPU LayerNorm numerical parity (T2 substitution proof)",
        .category = .smoke,
        .links_mfa = true,
        .links_metal = true,
    },
    .{
        .id = "mfa-ops-bench",
        .source = "src/tools/mfa_ops_bench.zig",
        .description = "Live verify 6 MFA op bindings link to libmfa_zig.a (T_K)",
        .category = .smoke,
        .links_mfa = true,
        .links_metal = true,
    },
    .{
        .id = "mfa-repeat-stress",
        .source = "src/tools/mfa_repeat_stress.zig",
        .description = "Repeat MFA LayerNorm N times (stress)",
        .category = .smoke,
        .links_mfa = true,
        .links_metal = true,
    },
    .{
        .id = "octen-smoke",
        .source = "src/tools/octen_smoke.zig",
        .description = "Concise live Octen embedding smoke (token/dim/norm/head witness)",
        .category = .smoke,
        .links_llama = true,
        .links_metal = true,
        .needs_model = true,
        .added_wave = "live-2026-04-20",
    },
    // <APPEND NEW SMOKES HERE> — do not edit rows above.
};

/// Bench targets (phase / throughput / latency).
pub const bench_tools = [_]ToolEntry{
    .{
        .id = "algebra-selftest",
        .source = "src/tools/mfa_selftest.zig",
        .description = "Phase 1 algebra vtable + MFA GEMM smoke test (no llama.cpp)",
        .category = .bench,
        .links_mfa = true,
        .links_metal = true,
    },
    .{
        .id = "concurrent-bench",
        .source = "src/tools/concurrent_bench.zig",
        .description = "Phase 3 two-queue overlap measurement (MFA GEMM parallel MFA attention)",
        .category = .bench,
        .links_mfa = true,
        .links_metal = true,
    },
    .{
        .id = "prefix-cache-bench",
        .source = "src/tools/prefix_cache_bench.zig",
        .description = "Phase 5 RAG prefix-cache win measurement (standalone)",
        .category = .bench,
        .links_llama = true,
    },
    .{
        .id = "rag-pipeline-bench",
        .source = "src/tools/rag_pipeline_bench.zig",
        .description = "Phase 6 RAG end-to-end pipeline stage measurement",
        .category = .bench,
        .links_llama = true,
    },
    .{
        .id = "cascade-rag-bench",
        .source = "src/tools/cascade_rag_bench.zig",
        .description = "Phase 6 cascaded RAG (small draft + big verify)",
        .category = .bench,
        .links_llama = true,
    },
    .{
        .id = "dit-block-bench",
        .source = "src/tools/dit_block_bench.zig",
        .description = "Phase 6 DiT transformer block compose bench",
        .category = .bench,
        .links_mfa = true,
        .links_metal = true,
    },
    .{
        .id = "zigllm-bench",
        .source = "src/tools/bench_main.zig",
        .description = "Unified bench dispatcher (21+ subcommand; concurrent / kernel / prefix-cache / rag / cascade / dit / http-*)",
        .category = .bench,
        .links_mfa = true,
        .links_llama = true,
        .links_metal = true,
    },
    .{
        .id = "embed-batch-equiv",
        .source = "src/tools/embed_batch_equiv.zig",
        .description = "Verify + benchmark Engine.embedBatch against embedInto",
        .category = .bench,
        .links_llama = true,
    },
    .{
        .id = "embed-throughput-bench",
        .source = "src/tools/embed_throughput_bench.zig",
        .description = "Sweep batch sizes and print throughput curve",
        .category = .bench,
        .links_llama = true,
    },
    .{
        .id = "embed-async-bench",
        .source = "src/tools/embed_async_bench.zig",
        .description = "Concurrent continuous-batching benchmark",
        .category = .bench,
        .links_llama = true,
    },
    // <APPEND NEW BENCHES HERE>
};

/// Separate-binary witnesses (admission-lane contract; memory
/// `feedback_separate_binaries_as_contract`).
pub const witness_tools = [_]ToolEntry{
    .{ .id = "stub-binding-witness", .source = "src/tools/stub_binding_witness.zig", .description = "Witness: C binding stubs are present", .category = .witness },
    .{ .id = "runtime-witness", .source = "src/tools/runtime_witness.zig", .description = "Witness: core runtime features", .category = .witness },
    .{ .id = "performance-witness", .source = "src/tools/performance_witness.zig", .description = "Witness: performance-critical paths", .category = .witness },
    .{ .id = "backend-performance-witness", .source = "src/tools/backend_performance_witness.zig", .description = "Witness: backend-specific perf (GGML/MLX/Algebra)", .category = .witness },
    .{ .id = "live-backend-execution-witness", .source = "src/tools/live_backend_execution_witness.zig", .description = "Witness: live backend dispatch (not simulation)", .category = .witness },
    .{ .id = "live-request-shell-witness", .source = "src/tools/live_request_shell_witness.zig", .description = "Witness: HTTP request routing decisions", .category = .witness },
    .{ .id = "truth-transport-check", .source = "src/tools/truth_transport_check.zig", .description = "Verify observable state transport", .category = .witness },
    .{ .id = "isolated-route-execution-witness", .source = "src/tools/isolated_route_execution_witness.zig", .description = "Witness: route execution in isolation", .category = .witness },
    .{ .id = "obligation-ownership-check", .source = "src/tools/obligation_ownership_check.zig", .description = "Verify obligation lifecycle ownership", .category = .witness },
    .{ .id = "route-tensor-admission-witness", .source = "src/tools/route_tensor_admission_witness.zig", .description = "Witness: tensor admission to routes", .category = .witness },
    .{ .id = "router-topk-permute-runtime-object-witness", .source = "src/tools/router_topk_permute_runtime_object_witness.zig", .description = "Witness: router top-K permutation", .category = .witness },
    .{ .id = "router-runtime-live-shell-witness", .source = "src/tools/router_runtime_live_shell_witness.zig", .description = "Witness: live router shell dispatch", .category = .witness },
    .{ .id = "route-tensor-ingress-witness", .source = "src/tools/route_tensor_ingress_witness.zig", .description = "Witness: tensor ingress routing", .category = .witness },
    .{ .id = "paged-kv-invariant-diagnostic", .source = "src/tools/paged_kv_invariant_diagnostic.zig", .description = "Check paged KV cache invariants", .category = .witness },
    .{ .id = "isolated-runner", .source = "src/tools/isolated_runner.zig", .description = "Run isolated test harness", .category = .witness },
    // <APPEND NEW WITNESSES HERE>
};

/// CI gates (regression detection, emit artifacts).
pub const ci_gate_tools = [_]ToolEntry{
    .{
        .id = "ladder-gate",
        .source = "src/tools/ladder_gate_main.zig",
        .description = "A4 Closure Ladder gate: obligation meet_value poset monotonicity",
        .category = .ci_gate,
        .added_wave = "A4",
    },
    .{
        .id = "boot-diag-diff",
        .source = "src/tools/boot_diag_diff_main.zig",
        .description = "A5 boot-diagnostic packet diff + regression detection",
        .category = .ci_gate,
        .added_wave = "A5",
    },
    .{
        .id = "check-imports",
        .source = "src/tools/check_imports.zig",
        .description = "Enforce retrieval/ <-> engine/ layering rule",
        .category = .ci_gate,
    },
    // <APPEND NEW CI GATES HERE>
};

/// User-facing runtime binaries.
pub const runtime_tools = [_]ToolEntry{
    .{
        .id = "run-zigllm",
        .source = "src/main.zig",
        .description = "zigllm main CLI (serve / serve-embed / rag / agent / chat / infill / draft)",
        .category = .runtime,
        .links_mfa = true,
        .links_llama = true,
        .links_metal = true,
        .needs_model = true,
    },
    .{
        .id = "run-lora-e2e",
        .source = "src/modes/lora.zig",
        .description = "LoRA personalization E2E demo",
        .category = .runtime,
        .links_llama = true,
        .needs_model = true,
    },
    .{
        .id = "run-grpo",
        .source = "src/modes/grpo.zig",
        .description = "GRPO training with logit bias adapter",
        .category = .runtime,
        .links_llama = true,
        .needs_model = true,
    },
    .{
        .id = "calibrate",
        .source = "src/tools/calibrate_main.zig",
        .description = "zigllm-calibrate CLI: roofline-seeded CostStore harness",
        .category = .runtime,
    },
    // <APPEND NEW RUNTIME BINARIES HERE>
};

/// Inspection / reporting / doctor tools.
pub const inspection_tools = [_]ToolEntry{
    .{ .id = "doctor", .source = "src/tools/doctor.zig", .description = "Diagnostic CLI: runs boot_diagnostics, outputs human-readable report", .category = .inspection },
    .{ .id = "support", .source = "src/tools/support.zig", .description = "Support diagnostic CLI", .category = .inspection },
    .{ .id = "algebra-plan", .source = "src/tools/algebra_plan.zig", .description = "Emit dispatch plan + cost estimate from safetensors / config.json", .category = .inspection },
    .{ .id = "artifact-preflight", .source = "src/tools/artifact_preflight.zig", .description = "Preflight validation of artifact registry", .category = .inspection },
    .{ .id = "kernel-registry-summary", .source = "src/tools/kernel_registry_summary.zig", .description = "Print kernel registry contents", .category = .inspection },
    .{ .id = "intake-substrate-summary", .source = "src/tools/intake_substrate_summary.zig", .description = "Print custom op intake summary", .category = .inspection },
    .{ .id = "onboarding-shell", .source = "src/tools/onboarding_shell.zig", .description = "First-run onboarding REPL", .category = .inspection },
    .{ .id = "formula-preflight", .source = "src/tools/formula_preflight.zig", .description = "Validate algebra formulas", .category = .inspection },
    .{ .id = "obligation-board", .source = "src/tools/obligation_board.zig", .description = "Interactive obligation poset viewer", .category = .inspection },
    .{ .id = "evidence-digest", .source = "src/tools/evidence_digest.zig", .description = "Digest evidence archive to human-readable summary", .category = .inspection },
    .{ .id = "evidence-explainer", .source = "src/tools/evidence_explainer.zig", .description = "Explain evidence findings", .category = .inspection },
    .{ .id = "evidence-board", .source = "src/tools/evidence_board.zig", .description = "Interactive evidence board viewer", .category = .inspection },
    .{ .id = "router-frontier-bench", .source = "src/tools/router_frontier_bench.zig", .description = "Measure router capacity frontier", .category = .inspection },
    .{ .id = "echo-custom-op", .source = "src/tools/echo_custom_op.zig", .description = "Reference subprocess for admission lane e2e", .category = .inspection },
    // <APPEND NEW INSPECTION TOOLS HERE>
};

/// Library / build-only targets.
pub const library_tools = [_]ToolEntry{
    .{
        .id = "rebuild-mfa",
        .source = "vendor/ccv (external)",
        .description = "Rebuild libmfa.a + libmfa_zig.a from <repo>/vendor/ccv source",
        .category = .library,
        .links_mfa = true,
    },
    // <APPEND NEW LIBRARY TARGETS HERE>
};

// -----------------------------------------------------------------------------
// Unified view + queries (zero-cost: comptime-folded).
// -----------------------------------------------------------------------------

/// All top-level build steps, concatenated. Do NOT use this for iteration in
/// hot paths; use a category-specific array directly.
pub const all: []const ToolEntry = &(aggregate_tools ++ smoke_tools ++ bench_tools ++
    witness_tools ++ ci_gate_tools ++ runtime_tools ++ inspection_tools ++ library_tools);

pub fn count() comptime_int {
    return all.len;
}

pub fn countByCategory(comptime cat: Category) comptime_int {
    return switch (cat) {
        .aggregate => aggregate_tools.len,
        .smoke => smoke_tools.len,
        .bench => bench_tools.len,
        .witness => witness_tools.len,
        .ci_gate => ci_gate_tools.len,
        .runtime => runtime_tools.len,
        .inspection => inspection_tools.len,
        .library => library_tools.len,
        .test_only => 0,
    };
}

/// Comptime lookup by id. Returns null if not present.
pub fn findById(comptime id: []const u8) ?ToolEntry {
    inline for (all) |entry| {
        if (std.mem.eql(u8, entry.id, id)) return entry;
    }
    return null;
}

/// Asserts all ids are unique (called at comptime from tests and from the
/// build.zig drift check).
pub fn assertIdsUnique() void {
    @setEvalBranchQuota(100_000);
    comptime {
        var i: usize = 0;
        while (i < all.len) : (i += 1) {
            var j: usize = i + 1;
            while (j < all.len) : (j += 1) {
                if (std.mem.eql(u8, all[i].id, all[j].id)) {
                    @compileError("build_steps_registry: duplicate id '" ++ all[i].id ++ "' — agents must never share ids");
                }
            }
        }
    }
}

comptime {
    assertIdsUnique();
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

test "all ids are unique" {
    assertIdsUnique();
}

test "aggregate contains 'smoke' step" {
    try std.testing.expect(findById("smoke") != null);
}

test "runtime contains 'run-zigllm'" {
    try std.testing.expect(findById("run-zigllm") != null);
}

test "ci_gate contains both A4 and A5 gates" {
    try std.testing.expect(findById("ladder-gate") != null);
    try std.testing.expect(findById("boot-diag-diff") != null);
}

test "count > 40 (sanity lower bound)" {
    try std.testing.expect(count() >= 40);
}

test "MFA-linked tools declare links_mfa = true" {
    const mfa_gemm = findById("mfa-gemm-zc-smoke").?;
    try std.testing.expect(mfa_gemm.links_mfa);
    try std.testing.expect(mfa_gemm.links_metal);
}

test "schema_version is 1" {
    try std.testing.expectEqual(@as(u8, 1), schema_version);
}
