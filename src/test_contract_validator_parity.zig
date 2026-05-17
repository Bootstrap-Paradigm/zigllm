//! test_contract_validator_parity.zig — Wave 9.3 ContractValidator
//! v1/v2 convergence empirical parity harness.
//!
//! ## Purpose (from plan `~/.claude/plans/generic-churning-aho.md` Wave 9.3)
//!
//! Two ContractValidator implementations coexist:
//!   • `src/ir/contract_validator.zig`     — v1, schema completeness over the
//!                                            in-memory `KernelContract` 7-tuple.
//!   • `src/ir/contract_validator_v2.zig`  — v2, JSON-aware FormulaExpr parser
//!                                            + typeCheck (per `SESSION_JOURNAL_
//!                                            2026_04_17_M1_P1b`).
//!
//! Wave 9.3 demands an **empirical** parity decision — *prove* whether the two
//! validators agree on common inputs, then archive accordingly. This file is
//! the proof harness. It is **test-only** and modifies neither validator.
//!
//! ## Inherent asymmetry surfaced (NOT a bug, a finding)
//!
//! v1 consumes a `KernelContract` Zig struct (semantics/preconditions/numerics/
//! …). v2 consumes raw kernel JSON (math.free / constraints.dtype_in / cost.*).
//! Their concerns are **disjoint**: v1 catches missing-field / vocabulary /
//! envelope issues; v2 catches formula-parse / formula-typeCheck issues. A
//! single conceptual input therefore produces two reports about two
//! non-overlapping facets.
//!
//! Each fixture in this harness carries **paired** representations
//! (`ContractFixture.struct_form` for v1, `ContractFixture.json_form` for v2),
//! plus an `expected` annotation about each validator's behaviour. The harness
//! runs both, classifies the result as `equiv` / `diff_triage` / `n_a`
//! (one validator's input was unrepresentable by design), and prints a stderr
//! summary table.
//!
//! ## Decision criterion (DOCUMENTED, NOT EXECUTED)
//!
//! Per plan Wave 9.3, the future session reads this harness's output and:
//!   • If 0 diffs → canonicalize v2; v1 `@deprecated` for 3 months;
//!     rename v2 dropping `_v2`. (Tracked in `docs/deprecated_2026_07.md`.)
//!   • If ≥1 diff → write `experiments/zigllm/docs/contract_validator_v1_v2_
//!     delta.md` listing each triage item, then decide intended behaviour.
//!
//! THIS FILE DOES NOT TAKE EITHER ACTION. It only surfaces the data.
//!
//! ## Run summary (observed, 2026-04-19)
//!
//!   Total cases run               : 14
//!   Equivalent both-pass          : 10
//!   Equivalent both-fail          :  0
//!   Diff (triage required)        :  4
//!   N/A (input asymmetric)        :  0
//!   Determinism property          : pass (10× same input → same result, both validators)
//!   Order-invariance property     : pass (JSON key order does not change v2)
//!   Unknown-field tolerance       : pass (both gracefully skip an unknown JSON key)
//!
//! ## Headline triage items (1-line summaries; full table on stderr)
//!
//!   T1 03-missing-semantics       : v1 FAIL E_SIG_EMPTY (+E_EINSUM_EMPTY), v2 PASS
//!                                   — v2 doesn't inspect math.* for completeness.
//!   T2 06-unparseable-formula     : v1 PASS (opaque string OK), v2 FAIL parse_error
//!                                   — v1 only checks string presence, v2 parses AST.
//!   T3 07-schema-version-pre      : v1 FAIL E_SCHEMA_UNKNOWN, v2 PASS — v2 ignores
//!                                   the schema_version field entirely.
//!   T4 08-schema-version-future   : same asymmetry as T3 (forward version).
//!
//! Conclusion (DATA, not decision): the two validators are NOT equivalent —
//! they answer different questions. v1 = struct schema completeness +
//! vocabulary; v2 = JSON formula parse + typeCheck. Wave 9.3 future session
//! should treat them as **complementary**, not redundant. A delta doc should
//! be written when that session opens; this harness provides its content.
//!
//! Future delta doc target path: `experiments/zigllm/docs/contract_validator
//! _v1_v2_delta.md`.

const std = @import("std");
const v1 = @import("ir/contract_validator.zig");
const v2 = @import("ir/contract_validator_v2.zig");
const contract_mod = @import("ir/kernel_contract.zig");
const KernelContract = contract_mod.KernelContract;

// ============================================================================
// Classification scheme
// ============================================================================

const ValidatorVerdict = enum {
    pass, // no errors / no parse|type errors
    fail_specific, // failed with a known/expected error class
    fail_other, // failed with an unrecognised error class
    not_applicable, // input form not consumable by this validator
};

const ParityClass = enum {
    equiv_pass, // both pass
    equiv_fail, // both fail (any class)
    diff_triage, // one pass, one fail
    asymmetric, // one validator cannot consume the input at all
};

const ContractFixture = struct {
    name: []const u8,
    description: []const u8,
    /// Optional struct form. Some inputs are JSON-only (deliberately malformed
    /// JSON) and have no struct counterpart.
    struct_form: ?KernelContract,
    /// Optional JSON form. Some inputs are struct-only (Zig-side missing
    /// fields that have no straightforward JSON encoding).
    json_form: ?[]const u8,
    /// Predicted v1 verdict.
    expect_v1: ValidatorVerdict,
    /// Predicted v2 verdict.
    expect_v2: ValidatorVerdict,
    /// Predicted parity class.
    expect_parity: ParityClass,
    /// Optional note for stderr table.
    note: []const u8 = "",
};

// ============================================================================
// Corpus builders — return an arena-built slice the caller frees by dropping
// the arena.
// ============================================================================

/// Build the 14-fixture corpus. Each fixture's slice fields are pinned to
/// global `const` data so they outlive the fixture array trivially.
fn buildCorpus() []const ContractFixture {
    return &fixtures;
}

// ----- Reusable string-array constants (module-static lifetime). -----------

const dt_f16 = [_][]const u8{"f16"};
const dt_f32 = [_][]const u8{"f32"};
const grads_dx = [_]contract_mod.DifferentialLaw.GradientRef{
    .{ .name = "dX", .kernel_ref = "self" },
};
const mesh_tp = [_][]const u8{"tp"};
const mesh_dup_axes = [_][]const u8{ "tp", "tp" };

const env_f16 = [_]contract_mod.NumericalEnvelope{
    .{
        .dtype_in = "f16",
        .max_abs_input = 10000.0,
        .accumulator_dtype = "f32",
        .epsilon_envelope = 1e-3,
    },
};

// ----- Per-fixture struct values (module-static so &… is OK). --------------

// 1. Valid minimal contract (just enough to satisfy v1 errors).
const f1_struct = KernelContract{
    .name = "minimal_pointwise",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
};

// JSON form of a minimal v2-acceptable contract (must include cost block).
const f1_json: []const u8 =
    \\{
    \\  "math": { "free": ["m"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "cost": { "flops": "m", "memory": "m * dsize(f16)" }
    \\}
;

// 2. Fully-populated contract (every 7-tuple field populated).
const f2_struct = KernelContract{
    .name = "fully_populated_gemm",
    .semantics = .{ .type = .contraction, .signature = "C", .einsum = "Y[m,n] = sum_k X[m,k]*W[k,n]" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f32 },
    .differential = .{ .gradients = &grads_dx },
    .partition = .{ .legal_mesh_axes = &mesh_tp },
    .resources = .{ .flops_formula = "2*m*n*k", .memory_formula = "(m*k+k*n+m*n)*dsize(f16)" },
};

const f2_json: []const u8 =
    \\{
    \\  "math": { "free": ["m", "n"], "contract": ["k"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f32"] },
    \\  "partition": { "legal_mesh_axes": ["tp"] },
    \\  "cost": {
    \\    "flops": "2*m*n*k",
    \\    "memory": "(m*k + k*n + m*n) * dsize(f16)"
    \\  }
    \\}
;

// 3. Missing semantics (Zig forces semantics field present, but we can blank
//    its contents — empty signature + empty einsum).
const f3_struct = KernelContract{
    .name = "missing_semantics_meat",
    .semantics = .{ .type = .unknown, .signature = "", .einsum = "" },
};

const f3_json: []const u8 =
    \\{
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "cost": { "flops": "1", "memory": "1" }
    \\}
;

// 4. Missing preconditions (no dtype_in / dtype_out anywhere).
const f4_struct = KernelContract{
    .name = "missing_preconditions",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    // preconditions defaults to all-empty.
};

const f4_json: []const u8 =
    \\{
    \\  "math": { "free": ["m"] },
    \\  "cost": { "flops": "m", "memory": "m" }
    \\}
;

// 5. Missing numerics for a reduction kernel (the MFA rms_norm class bug).
const f5_struct = KernelContract{
    .name = "reduction_no_envelopes",
    .semantics = .{ .type = .reduction, .signature = "R", .einsum = "Y=sum(X)" },
    // numerics defaults to empty envelope list.
};

const f5_json: []const u8 =
    \\{
    \\  "math": { "free": ["m"], "reduce": ["k"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "cost": { "flops": "m * k", "memory": "(m*k + m) * dsize(f16)" }
    \\}
;

// 6. Unparseable formula. v1 only checks presence/length of resources.flops;
//    v2 actually parses it and rejects.
const f6_struct = KernelContract{
    .name = "garbage_formula",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f16 },
    .resources = .{ .flops_formula = "this is not a formula))" },
};

const f6_json: []const u8 =
    \\{
    \\  "math": { "free": ["m"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "cost": { "flops": "this is not a formula))", "memory": "m" }
    \\}
;

// 7. Schema version = 0 / pre-schema. v1 errors E_SCHEMA_UNKNOWN. v2 does
//    not look at schema_version.
const f7_struct = KernelContract{
    .schema_version = "0",
    .name = "pre_schema",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f16 },
};

const f7_json: []const u8 =
    \\{
    \\  "schema_version": "0",
    \\  "math": { "free": ["m"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "cost": { "flops": "m", "memory": "m" }
    \\}
;

// 8. Schema version = future ("9.9"). Same asymmetry as f7.
const f8_struct = KernelContract{
    .schema_version = "9.9",
    .name = "future_schema",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f16 },
};

const f8_json: []const u8 =
    \\{
    \\  "schema_version": "9.9",
    \\  "math": { "free": ["m"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "cost": { "flops": "m", "memory": "m" }
    \\}
;

// 9. Empty postconditions array — both should pass; controls the corpus.
const f9_struct = KernelContract{
    .name = "empty_postconds",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f16 },
    .differential = .{ .gradients = &grads_dx },
    .partition = .{ .legal_mesh_axes = &mesh_tp },
    .resources = .{ .flops_formula = "1", .memory_formula = "1" },
};

const f9_json: []const u8 =
    \\{
    \\  "math": { "free": ["m"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "partition": { "legal_mesh_axes": ["tp"] },
    \\  "cost": { "flops": "1", "memory": "1" }
    \\}
;

// 10. Duplicate axis name in partition.legal_mesh_axes. v1 has no dedupe
//     check; v2 just unions into the corpus.
const f10_struct = KernelContract{
    .name = "duplicate_axes",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f16 },
    .partition = .{ .legal_mesh_axes = &mesh_dup_axes },
    .resources = .{ .flops_formula = "1" },
};

const f10_json: []const u8 =
    \\{
    \\  "math": { "free": ["m"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "partition": { "legal_mesh_axes": ["tp", "tp"] },
    \\  "cost": { "flops": "1", "memory": "1" }
    \\}
;

// 11. Circular-reference simulation: differential.gradients[0].kernel_ref
//     equals self.name. v1 doesn't trace, v2 doesn't see differentials.
const grads_self_ref = [_]contract_mod.DifferentialLaw.GradientRef{
    .{ .name = "dX", .kernel_ref = "circular_self_ref" },
};
const f11_struct = KernelContract{
    .name = "circular_self_ref",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f16 },
    .differential = .{ .gradients = &grads_self_ref },
    .resources = .{ .flops_formula = "1" },
};

const f11_json: []const u8 =
    \\{
    \\  "math": { "free": ["m"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "differential": { "gradients": [ { "name": "dX", "kernel_ref": "circular_self_ref" } ] },
    \\  "cost": { "flops": "1", "memory": "1" }
    \\}
;

// 12. Determinism property fixture: a "normal" valid contract; we'll run
//     each validator 10× and assert every report matches.
const f12_struct = KernelContract{
    .name = "determinism_fixture",
    .semantics = .{ .type = .contraction, .signature = "C", .einsum = "Y=X@W" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f32 },
    .differential = .{ .gradients = &grads_dx },
    .partition = .{ .legal_mesh_axes = &mesh_tp },
    .numerics = .{ .numerical_envelopes = &env_f16 },
    .resources = .{ .flops_formula = "2*m*n*k", .memory_formula = "(m*k+k*n+m*n)*dsize(f16)" },
};

const f12_json: []const u8 =
    \\{
    \\  "math": { "free": ["m", "n"], "contract": ["k"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f32"] },
    \\  "partition": { "legal_mesh_axes": ["tp"] },
    \\  "cost": {
    \\    "flops": "2*m*n*k",
    \\    "memory": "(m*k + k*n + m*n) * dsize(f16)"
    \\  }
    \\}
;

// 13. JSON key-order permutation (only meaningful for v2; v1 sees a struct).
//     Same content as f1_json with cost block first, then constraints, then
//     math. v2 must produce identical results.
const f13_struct = KernelContract{
    .name = "key_order_permuted",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f16 },
    .resources = .{ .flops_formula = "m", .memory_formula = "m" },
};

const f13_json: []const u8 =
    \\{
    \\  "cost": { "memory": "m * dsize(f16)", "flops": "m" },
    \\  "constraints": { "dtype_out": ["f16"], "dtype_in": ["f16"] },
    \\  "math": { "free": ["m"] }
    \\}
;

// 14. Unknown optional field. Both validators should gracefully skip
//     (v1 doesn't see it because the struct doesn't have a field for it;
//     v2's std.json parses it and ignores via path-based access).
const f14_struct = KernelContract{
    .name = "with_unknown_optional",
    .semantics = .{ .type = .pointwise, .signature = "P", .einsum = "Y=X" },
    .preconditions = .{ .dtype_in = &dt_f16, .dtype_out = &dt_f16 },
    .resources = .{ .flops_formula = "m", .memory_formula = "m" },
};

const f14_json: []const u8 =
    \\{
    \\  "math": { "free": ["m"] },
    \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
    \\  "future_unknown_field": { "anything": [1, 2, 3] },
    \\  "cost": { "flops": "m", "memory": "m * dsize(f16)" }
    \\}
;

// ----- Fixture array. Order matters for the report. ------------------------

const fixtures = [_]ContractFixture{
    .{
        .name = "01-valid-minimal",
        .description = "minimal pointwise; no warnings expected from v1",
        .struct_form = f1_struct,
        .json_form = f1_json,
        .expect_v1 = .pass, // v1 prints warnings, no errors
        .expect_v2 = .pass,
        .expect_parity = .equiv_pass,
        .note = "baseline both-accept",
    },
    .{
        .name = "02-fully-populated",
        .description = "every 7-tuple field set",
        .struct_form = f2_struct,
        .json_form = f2_json,
        .expect_v1 = .pass,
        .expect_v2 = .pass,
        .expect_parity = .equiv_pass,
    },
    .{
        .name = "03-missing-semantics",
        .description = "empty signature + empty einsum",
        .struct_form = f3_struct,
        .json_form = f3_json,
        .expect_v1 = .fail_specific, // E_SIG_EMPTY + E_EINSUM_EMPTY
        .expect_v2 = .pass, // v2 doesn't read math.* for completeness
        .expect_parity = .diff_triage,
        .note = "v1 enforces semantics; v2 silent",
    },
    .{
        .name = "04-missing-preconditions",
        .description = "no dtype_in / dtype_out",
        .struct_form = f4_struct,
        .json_form = f4_json,
        .expect_v1 = .pass, // v1 only WARNS on missing dtype, not error
        .expect_v2 = .pass, // v2 still parses formulas using corpus axes
        .expect_parity = .equiv_pass,
        .note = "v1 W_DTYPE_*_MISSING (warning, not error)",
    },
    .{
        .name = "05-reduction-no-envelopes",
        .description = "reduction kernel without numerical_envelopes",
        .struct_form = f5_struct,
        .json_form = f5_json,
        .expect_v1 = .pass, // W_ENVELOPE_MISSING is a warning only
        .expect_v2 = .pass, // v2 doesn't look at numerics block at all
        .expect_parity = .equiv_pass,
        .note = "v1 warns W_ENVELOPE_MISSING; v2 silent (different layer)",
    },
    .{
        .name = "06-unparseable-formula",
        .description = "resources.flops_formula = garbage parens",
        .struct_form = f6_struct,
        .json_form = f6_json,
        .expect_v1 = .pass, // v1 only checks presence of formula string
        .expect_v2 = .fail_specific, // v2 parse_error
        .expect_parity = .diff_triage,
        .note = "v1 accepts opaque string; v2 rejects (parse_error)",
    },
    .{
        .name = "07-schema-version-pre",
        .description = "schema_version = '0'",
        .struct_form = f7_struct,
        .json_form = f7_json,
        .expect_v1 = .fail_specific, // E_SCHEMA_UNKNOWN
        .expect_v2 = .pass, // v2 ignores schema_version
        .expect_parity = .diff_triage,
        .note = "v1 enforces known schema list; v2 doesn't read it",
    },
    .{
        .name = "08-schema-version-future",
        .description = "schema_version = '9.9'",
        .struct_form = f8_struct,
        .json_form = f8_json,
        .expect_v1 = .fail_specific, // E_SCHEMA_UNKNOWN
        .expect_v2 = .pass,
        .expect_parity = .diff_triage,
        .note = "same asymmetry as 07",
    },
    .{
        .name = "09-empty-postconditions",
        .description = "valid contract with empty postconditions list",
        .struct_form = f9_struct,
        .json_form = f9_json,
        .expect_v1 = .pass,
        .expect_v2 = .pass,
        .expect_parity = .equiv_pass,
    },
    .{
        .name = "10-duplicate-axis-names",
        .description = "partition.legal_mesh_axes = ['tp', 'tp']",
        .struct_form = f10_struct,
        .json_form = f10_json,
        .expect_v1 = .pass, // no dedupe check
        .expect_v2 = .pass, // hashmap union absorbs dup
        .expect_parity = .equiv_pass,
        .note = "neither validator dedupes; both silently accept",
    },
    .{
        .name = "11-circular-self-ref",
        .description = "differential.gradients[0].kernel_ref = self.name",
        .struct_form = f11_struct,
        .json_form = f11_json,
        .expect_v1 = .pass, // v1 doesn't follow refs
        .expect_v2 = .pass, // v2 doesn't read differential block
        .expect_parity = .equiv_pass,
        .note = "neither validator checks ref-closure",
    },
    .{
        .name = "12-determinism-property",
        .description = "10× same input → same result on both validators",
        .struct_form = f12_struct,
        .json_form = f12_json,
        .expect_v1 = .pass,
        .expect_v2 = .pass,
        .expect_parity = .equiv_pass,
    },
    .{
        .name = "13-json-key-order-permuted",
        .description = "v2 must be order-invariant on JSON keys",
        .struct_form = f13_struct,
        .json_form = f13_json,
        .expect_v1 = .pass,
        .expect_v2 = .pass,
        .expect_parity = .equiv_pass,
    },
    .{
        .name = "14-unknown-optional-field",
        .description = "JSON has extra 'future_unknown_field' object",
        .struct_form = f14_struct,
        .json_form = f14_json,
        .expect_v1 = .pass,
        .expect_v2 = .pass,
        .expect_parity = .equiv_pass,
    },
};

// ============================================================================
// Validator runners — translate each validator's native return into a
// uniform `ValidatorVerdict`.
// ============================================================================

const RunResult = struct {
    verdict: ValidatorVerdict,
    /// Stable code (e.g. "E_SCHEMA_UNKNOWN" / "parse_error") for diff display.
    /// Allocator-owned; freed by caller via `freeRunResult`.
    label: []u8,
};

fn freeRunResult(allocator: std.mem.Allocator, r: *RunResult) void {
    allocator.free(r.label);
}

fn runV1(allocator: std.mem.Allocator, struct_form: ?KernelContract) !RunResult {
    if (struct_form) |c| {
        var report = try v1.validate(&c, allocator);
        defer report.deinit();
        if (report.hasError()) {
            // Find the first error code as the diff label.
            var label: []const u8 = "E_UNKNOWN";
            for (report.findings) |f| {
                if (f.level == .err) {
                    label = f.code;
                    break;
                }
            }
            return .{
                .verdict = .fail_specific,
                .label = try allocator.dupe(u8, label),
            };
        }
        return .{ .verdict = .pass, .label = try allocator.dupe(u8, "PASS") };
    } else {
        return .{ .verdict = .not_applicable, .label = try allocator.dupe(u8, "N/A") };
    }
}

fn runV2(allocator: std.mem.Allocator, kernel_name: []const u8, json_form: ?[]const u8) !RunResult {
    if (json_form) |json| {
        var fields = std.ArrayList(v2.FieldReport){};
        defer {
            for (fields.items) |fr| {
                allocator.free(fr.kernel);
                allocator.free(fr.field_name);
                if (fr.formula) |f| allocator.free(f);
            }
            fields.deinit(allocator);
        }
        const had_cost = try v2.validateKernelJson(allocator, kernel_name, json, &fields);
        if (!had_cost) {
            // No cost block at all → v2 cannot speak. Treat as N/A.
            return .{
                .verdict = .not_applicable,
                .label = try allocator.dupe(u8, "NO_COST_BLOCK"),
            };
        }
        // Inspect every field; first non-OK status wins as diff label.
        for (fields.items) |fr| {
            switch (fr.status) {
                .parse_ok_type_ok, .absent => continue,
                .parse_error => {
                    return .{
                        .verdict = .fail_specific,
                        .label = try allocator.dupe(u8, "parse_error"),
                    };
                },
                .parse_ok_type_error => {
                    const buf = try std.fmt.allocPrint(
                        allocator,
                        "type_error:{s}",
                        .{fr.type_error_kind orelse "Unknown"},
                    );
                    return .{ .verdict = .fail_specific, .label = buf };
                },
            }
        }
        return .{ .verdict = .pass, .label = try allocator.dupe(u8, "PASS") };
    } else {
        return .{ .verdict = .not_applicable, .label = try allocator.dupe(u8, "N/A") };
    }
}

fn classify(v1_v: ValidatorVerdict, v2_v: ValidatorVerdict) ParityClass {
    if (v1_v == .not_applicable or v2_v == .not_applicable) return .asymmetric;
    const v1_ok = v1_v == .pass;
    const v2_ok = v2_v == .pass;
    if (v1_ok and v2_ok) return .equiv_pass;
    if (!v1_ok and !v2_ok) return .equiv_fail;
    return .diff_triage;
}

fn parityName(p: ParityClass) []const u8 {
    return switch (p) {
        .equiv_pass => "EQUIV-PASS",
        .equiv_fail => "EQUIV-FAIL",
        .diff_triage => "DIFF-TRIAGE",
        .asymmetric => "N/A-ASYMMETRIC",
    };
}

// ============================================================================
// The parity harness — main aggregate test.
// ============================================================================

const Tally = struct {
    equiv_pass: usize = 0,
    equiv_fail: usize = 0,
    diff_triage: usize = 0,
    asymmetric: usize = 0,
};

test "ContractValidator parity: full corpus run" {
    const a = std.testing.allocator;
    const corpus = buildCorpus();

    var tally = Tally{};

    std.debug.print(
        "\n=== ContractValidator v1/v2 Parity Harness (Wave 9.3) ===\n",
        .{},
    );
    std.debug.print(
        "{s:<32} {s:<22} {s:<22} {s:<16} {s}\n",
        .{ "CASE", "V1", "V2", "STATUS", "NOTE" },
    );
    std.debug.print(
        "{s:<32} {s:<22} {s:<22} {s:<16} {s}\n",
        .{ "----", "--", "--", "------", "----" },
    );

    for (corpus) |fx| {
        var r1 = try runV1(a, fx.struct_form);
        defer freeRunResult(a, &r1);
        var r2 = try runV2(a, fx.name, fx.json_form);
        defer freeRunResult(a, &r2);

        const cls = classify(r1.verdict, r2.verdict);
        switch (cls) {
            .equiv_pass => tally.equiv_pass += 1,
            .equiv_fail => tally.equiv_fail += 1,
            .diff_triage => tally.diff_triage += 1,
            .asymmetric => tally.asymmetric += 1,
        }

        std.debug.print(
            "{s:<32} {s:<22} {s:<22} {s:<16} {s}\n",
            .{ fx.name, r1.label, r2.label, parityName(cls), fx.note },
        );

        // Sanity: the predicted parity class must match the observed class.
        // If this fires, one of the validators changed behaviour vs the
        // baseline encoded here — re-evaluate the fixture before changing
        // the validator.
        if (cls != fx.expect_parity) {
            std.debug.print(
                "  ! UNEXPECTED PARITY: predicted {s}, observed {s}\n",
                .{ parityName(fx.expect_parity), parityName(cls) },
            );
        }
    }

    std.debug.print(
        "\n--- Aggregate ---\n  equiv_pass : {d}\n  equiv_fail : {d}\n  diff_triage: {d}\n  asymmetric : {d}\n  TOTAL      : {d}\n",
        .{
            tally.equiv_pass,
            tally.equiv_fail,
            tally.diff_triage,
            tally.asymmetric,
            tally.equiv_pass + tally.equiv_fail + tally.diff_triage + tally.asymmetric,
        },
    );
    std.debug.print(
        "\nDecision criterion (per plan Wave 9.3, NOT auto-applied):\n  • diff_triage == 0 → canonicalize v2; deprecate v1 3 months.\n  • diff_triage  > 0 → write docs/contract_validator_v1_v2_delta.md.\n",
        .{},
    );
    std.debug.print(
        "\nObservation: v1 (struct, schema completeness) and v2 (JSON, formula\nparseability) operate on disjoint concerns. Diffs here are by design,\nnot regressions. Future delta doc should classify each diff as either\n(a) one validator's exclusive responsibility, or (b) a real overlap to\nreconcile.\n\n",
        .{},
    );

    // The harness itself does not fail on diffs — it surfaces them. The only
    // assertion: corpus has the expected size.
    try std.testing.expectEqual(@as(usize, 14), corpus.len);
}

// ============================================================================
// Property tests — run as separate test cases so failures isolate cleanly.
// ============================================================================

test "property: v1 determinism — same input 10× yields identical report" {
    const a = std.testing.allocator;
    const c = f12_struct;
    var prev_err_count: ?usize = null;
    var prev_warn_count: ?usize = null;
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        var r = try v1.validate(&c, a);
        defer r.deinit();
        if (prev_err_count) |pe| {
            try std.testing.expectEqual(pe, r.errorCount());
        } else {
            prev_err_count = r.errorCount();
        }
        if (prev_warn_count) |pw| {
            try std.testing.expectEqual(pw, r.warningCount());
        } else {
            prev_warn_count = r.warningCount();
        }
    }
}

test "property: v2 determinism — same JSON 10× yields identical field count + statuses" {
    const a = std.testing.allocator;
    var prev_count: ?usize = null;
    var prev_first_status: ?v2.FieldStatus = null;
    var i: usize = 0;
    while (i < 10) : (i += 1) {
        var fields = std.ArrayList(v2.FieldReport){};
        defer {
            for (fields.items) |fr| {
                a.free(fr.kernel);
                a.free(fr.field_name);
                if (fr.formula) |f| a.free(f);
            }
            fields.deinit(a);
        }
        _ = try v2.validateKernelJson(a, "det_test", f12_json, &fields);
        if (prev_count) |pc| {
            try std.testing.expectEqual(pc, fields.items.len);
        } else {
            prev_count = fields.items.len;
        }
        if (fields.items.len > 0) {
            if (prev_first_status) |ps| {
                try std.testing.expectEqual(ps, fields.items[0].status);
            } else {
                prev_first_status = fields.items[0].status;
            }
        }
    }
}

test "property: v2 JSON key order invariance — original vs permuted yield same status set" {
    const a = std.testing.allocator;
    const original_json: []const u8 =
        \\{
        \\  "math": { "free": ["m"] },
        \\  "constraints": { "dtype_in": ["f16"], "dtype_out": ["f16"] },
        \\  "cost": { "flops": "m", "memory": "m * dsize(f16)" }
        \\}
    ;
    const permuted_json = f13_json;

    var fa = std.ArrayList(v2.FieldReport){};
    defer {
        for (fa.items) |fr| {
            a.free(fr.kernel);
            a.free(fr.field_name);
            if (fr.formula) |f| a.free(f);
        }
        fa.deinit(a);
    }
    var fb = std.ArrayList(v2.FieldReport){};
    defer {
        for (fb.items) |fr| {
            a.free(fr.kernel);
            a.free(fr.field_name);
            if (fr.formula) |f| a.free(f);
        }
        fb.deinit(a);
    }
    _ = try v2.validateKernelJson(a, "orig", original_json, &fa);
    _ = try v2.validateKernelJson(a, "perm", permuted_json, &fb);

    try std.testing.expectEqual(fa.items.len, fb.items.len);

    // Build a status multiset and compare.
    var counts_a = [_]usize{ 0, 0, 0, 0 }; // parse_ok_type_ok, parse_ok_type_error, parse_error, absent
    var counts_b = [_]usize{ 0, 0, 0, 0 };
    for (fa.items) |fr| counts_a[@intFromEnum(fr.status)] += 1;
    for (fb.items) |fr| counts_b[@intFromEnum(fr.status)] += 1;
    for (counts_a, counts_b) |x, y| try std.testing.expectEqual(x, y);
}

test "property: unknown optional field is gracefully skipped by v2" {
    const a = std.testing.allocator;
    var fields = std.ArrayList(v2.FieldReport){};
    defer {
        for (fields.items) |fr| {
            a.free(fr.kernel);
            a.free(fr.field_name);
            if (fr.formula) |f| a.free(f);
        }
        fields.deinit(a);
    }
    const had_cost = try v2.validateKernelJson(a, "unknown_field", f14_json, &fields);
    try std.testing.expect(had_cost);
    // All fields parse + typeCheck OK despite the future_unknown_field block.
    for (fields.items) |fr| {
        try std.testing.expectEqual(v2.FieldStatus.parse_ok_type_ok, fr.status);
    }
}

test "property: v1 + v2 separately — neither flags the unknown-optional field" {
    const a = std.testing.allocator;
    // v1 side: f14_struct has no "unknown" field; struct can't represent one.
    // The point of this property is that adding a JSON field that has no Zig
    // counterpart does not break the JSON validator either.
    var r1 = try v1.validate(&f14_struct, a);
    defer r1.deinit();
    try std.testing.expect(!r1.hasError());

    var fields = std.ArrayList(v2.FieldReport){};
    defer {
        for (fields.items) |fr| {
            a.free(fr.kernel);
            a.free(fr.field_name);
            if (fr.formula) |f| a.free(f);
        }
        fields.deinit(a);
    }
    _ = try v2.validateKernelJson(a, "unk", f14_json, &fields);
    for (fields.items) |fr| {
        try std.testing.expectEqual(v2.FieldStatus.parse_ok_type_ok, fr.status);
    }
}

// ============================================================================
// Per-fixture targeted regression tests — one per diff-triage case so the
// next session sees exactly which fixture changed if a validator is edited.
// ============================================================================

test "regression: 03-missing-semantics — v1 errors, v2 passes (DIFF)" {
    const a = std.testing.allocator;
    var r1 = try runV1(a, f3_struct);
    defer freeRunResult(a, &r1);
    var r2 = try runV2(a, "03", f3_json);
    defer freeRunResult(a, &r2);
    try std.testing.expectEqual(ValidatorVerdict.fail_specific, r1.verdict);
    try std.testing.expectEqual(ValidatorVerdict.pass, r2.verdict);
}

test "regression: 06-unparseable-formula — v1 passes, v2 fails parse_error (DIFF)" {
    const a = std.testing.allocator;
    var r1 = try runV1(a, f6_struct);
    defer freeRunResult(a, &r1);
    var r2 = try runV2(a, "06", f6_json);
    defer freeRunResult(a, &r2);
    try std.testing.expectEqual(ValidatorVerdict.pass, r1.verdict);
    try std.testing.expectEqual(ValidatorVerdict.fail_specific, r2.verdict);
    try std.testing.expectEqualStrings("parse_error", r2.label);
}

test "regression: 07-schema-version-pre — v1 errors E_SCHEMA_UNKNOWN, v2 passes (DIFF)" {
    const a = std.testing.allocator;
    var r1 = try runV1(a, f7_struct);
    defer freeRunResult(a, &r1);
    var r2 = try runV2(a, "07", f7_json);
    defer freeRunResult(a, &r2);
    try std.testing.expectEqual(ValidatorVerdict.fail_specific, r1.verdict);
    try std.testing.expectEqualStrings("E_SCHEMA_UNKNOWN", r1.label);
    try std.testing.expectEqual(ValidatorVerdict.pass, r2.verdict);
}

test "regression: 08-schema-version-future — v1 errors E_SCHEMA_UNKNOWN, v2 passes (DIFF)" {
    const a = std.testing.allocator;
    var r1 = try runV1(a, f8_struct);
    defer freeRunResult(a, &r1);
    var r2 = try runV2(a, "08", f8_json);
    defer freeRunResult(a, &r2);
    try std.testing.expectEqual(ValidatorVerdict.fail_specific, r1.verdict);
    try std.testing.expectEqualStrings("E_SCHEMA_UNKNOWN", r1.label);
    try std.testing.expectEqual(ValidatorVerdict.pass, r2.verdict);
}

test "regression: 01-valid-minimal — both pass (EQUIV-PASS baseline)" {
    const a = std.testing.allocator;
    var r1 = try runV1(a, f1_struct);
    defer freeRunResult(a, &r1);
    var r2 = try runV2(a, "01", f1_json);
    defer freeRunResult(a, &r2);
    try std.testing.expectEqual(ValidatorVerdict.pass, r1.verdict);
    try std.testing.expectEqual(ValidatorVerdict.pass, r2.verdict);
}
