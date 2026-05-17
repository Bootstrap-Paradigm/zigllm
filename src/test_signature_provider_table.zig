// test_signature_provider_table.zig — U5 FOUNDATION property tests.
//
// Module under test: `src/kernels/signature_provider_table.zig`.
// Design doc:        `docs/u5_signature_table_research_2026_04_19.md`.
//
// Barrel-file convention: separate test file (not in `test_ir_all.zig`) so
// it can be wired through the dedicated `zig build test-signature-provider-table`
// step. Same pattern as `test_capability.zig` / `test_mfa_dispatcher.zig`.
//
// Coverage map (all P0 named tests from the research doc §5):
//   T1  — every SigClass tag has a non-empty provider chain
//   T2  — CPU is always the last handle in every chain (true-bottom invariant)
//   T3  — `lookup(.CRP)` is pure (byte-for-byte identical across calls)
//   T4  — queryFirst(.C, .gemm, .f16) == MFA  (canonical GEMM path)
//   T5  — queryFirst(.R, .rmsnorm, .f16) == llama_cpp (RMSNorm reorder)
//   T6  — queryFirst respects numeric gates: q4 GEMM skips MFA, hits llama_cpp
//   T7  — queryFirst(_, cascade_attention_merge_states, f16) == null on every
//         named SigClass (the canonical Wave 7.3 gap)
//   T8  — lookup callable in a `comptime` block (exercised at declaration)
//   T9  — @sizeOf of "runtime state" is zero (module has no stateful fields)
//   T10 — determinism: 1024 iterations of queryFirst yield identical choices
//
//   T11 — classFromString / stringFromClass round-trip for every named tag
//   T12 — lookupRuntime with an open-enum tag returns the universal chain
//   T13 — RPCPCP chain exists (proof the 6-op FFN class is live)
//   T14 — Provider ordering on CP differs from RP (sanity: table isn't constant)

const std = @import("std");
const spt = @import("kernels/signature_provider_table.zig");
const cap = @import("kernels/capability.zig");

// ============================================================================
// T1 — every named SigClass tag has a non-empty provider chain.
// ============================================================================
test "T1: every named SigClass has a non-empty provider chain" {
    inline for (@typeInfo(spt.SigClass).@"enum".fields) |f| {
        const tag: spt.SigClass = @enumFromInt(f.value);
        const chain = spt.lookup(tag);
        // An empty chain means "this class cannot be dispatched", which is
        // the one situation the table must never produce. Fallback lives
        // on `universal_chain`, not here.
        try std.testing.expect(chain.len >= 1);
    }
}

// ============================================================================
// T2 — CPU is always the last handle in every chain. This is the "true bottom"
// invariant: no matter which provider chain we walk, the final fallback is
// always deterministic f32 CPU. Violating it means a query could fall off the
// end and return null for an op CPU covers — unacceptable.
// ============================================================================
test "T2: CPU is always the last handle in every named chain" {
    inline for (@typeInfo(spt.SigClass).@"enum".fields) |f| {
        const tag: spt.SigClass = @enumFromInt(f.value);
        const chain = spt.lookup(tag);
        const last = chain[chain.len - 1];
        try std.testing.expectEqual(spt.ProviderId.cpu_fallback, last.id);
    }
}

// ============================================================================
// T3 — lookup is pure (referentially transparent). Same call, same result.
// ============================================================================
test "T3: lookup is pure across calls" {
    const a = spt.lookup(.CRP);
    const b = spt.lookup(.CRP);
    try std.testing.expectEqual(a.len, b.len);
    // `a` and `b` are both views of the same comptime global; the pointers
    // must be identical.
    try std.testing.expect(a.ptr == b.ptr);
}

// ============================================================================
// T4 — the canonical GEMM path: C-class + gemm + f16 → MFA.
// ============================================================================
test "T4: queryFirst(.C, .gemm, .f16) returns MFA" {
    const choice = spt.queryFirst(.C, .gemm, .f16) orelse
        return error.NoProviderCovers;
    try std.testing.expectEqual(spt.ProviderId.mfa, choice.provider_id);
    try std.testing.expectEqualStrings("mfa", choice.provider_name);
}

// ============================================================================
// T5 — the RMSNorm reorder (research doc §2): R-class + rmsnorm + f16 →
// llama_cpp (MFA f16 RMSNorm has the cache_padding overflow bug).
// ============================================================================
test "T5: queryFirst(.R, .rmsnorm, .f16) returns llama_cpp" {
    const choice = spt.queryFirst(.R, .rmsnorm, .f16) orelse
        return error.NoProviderCovers;
    try std.testing.expectEqual(spt.ProviderId.llama_cpp, choice.provider_id);
}

// ============================================================================
// T6 — numeric gates actually filter. q4 GEMM: MFA has no q4 surface, so the
// chain must fall through to llama_cpp. Proves the table isn't doing a blind
// "take the first provider" walk — it respects capability rows.
// ============================================================================
test "T6: queryFirst(.C, .gemm, .q4) skips MFA and returns llama_cpp" {
    // Sanity: capability matrix must actually reject MFA here, otherwise
    // the test is vacuous.
    try std.testing.expect(!cap.MfaProvider.supportsOp(.gemm, .q4));
    try std.testing.expect(cap.LlamaCppProvider.supportsOp(.gemm, .q4));

    const choice = spt.queryFirst(.C, .gemm, .q4) orelse
        return error.NoProviderCovers;
    try std.testing.expectEqual(spt.ProviderId.llama_cpp, choice.provider_id);
}

// ============================================================================
// T7 — cascade_attention_merge_states is the canonical Wave 7.3 gap. No
// provider covers it for f16; queryFirst must return null for every named
// SigClass because no chain can deliver it.
// ============================================================================
test "T7: cascade_attention_merge_states f16 is null on every chain" {
    inline for (@typeInfo(spt.SigClass).@"enum".fields) |f| {
        const tag: spt.SigClass = @enumFromInt(f.value);
        const choice = spt.queryFirstRuntime(tag, .cascade_attention_merge_states, .f16);
        try std.testing.expect(choice == null);
    }
}

// ============================================================================
// T8 — lookup callable in a comptime context. This proves the table is
// genuinely baked; calling it at comptime requires every argument to be
// resolvable at comptime, which in turn requires `sig_provider_table` to be
// a comptime constant.
// ============================================================================
test "T8: lookup is usable at comptime" {
    const chain = comptime spt.lookup(.CRP);
    // Comptime evaluation of `chain.len` forces the slice to exist at
    // comptime; if the table were runtime-only, this would fail to compile.
    const ct_len: usize = comptime chain.len;
    try std.testing.expect(ct_len >= 1);
}

// ============================================================================
// T9 — the module has zero runtime state. All data is either `const` globals
// or `pub const` comptime values; no mutable statics, no allocator-backed
// fields, no atomics. The "size of this module's state" is effectively zero.
// This test codifies the invariant by asserting each handle fits in rodata.
// ============================================================================
test "T9: ProviderHandle is rodata-sized (no runtime state)" {
    // `ProviderHandle` contains two slices + an enum + a pointer + a pointer.
    // That's fixed-size comptime-known data. Key property: no allocator,
    // no hashmap, no atomic counters.
    const handle_size = @sizeOf(spt.ProviderHandle);
    // Sanity: the handle struct must not have ballooned to something wild
    // (e.g. if someone accidentally embeds a HashMap). On a 64-bit target
    // it's ~5 machine words; 128 bytes is a comfortable upper bound.
    try std.testing.expect(handle_size <= 128);

    // And the table itself is 14 slice headers, each 16 bytes on 64-bit.
    const table_size = @sizeOf(@TypeOf(spt.sig_provider_table));
    try std.testing.expect(table_size <= 14 * 32); // generous upper bound
}

// ============================================================================
// T10 — determinism. 1024 iterations of queryFirst on the same (sig, op,
// numeric) triple must return the same choice. (Tests that no hidden state
// is sneaking in via the function-pointer bridges.)
// ============================================================================
test "T10: queryFirst is deterministic across 1024 iterations" {
    const first = spt.queryFirst(.CRP, .gemm, .f16) orelse
        return error.NoProviderCovers;
    var i: usize = 0;
    while (i < 1024) : (i += 1) {
        const again = spt.queryFirst(.CRP, .gemm, .f16) orelse
            return error.NoProviderCovers;
        try std.testing.expectEqual(first.provider_id, again.provider_id);
        try std.testing.expectEqualStrings(first.provider_name, again.provider_name);
    }
}

// ============================================================================
// T11 — classFromString / stringFromClass round-trip for every named tag.
// Guards against the two string tables drifting out of sync.
// ============================================================================
test "T11: classFromString / stringFromClass round-trip for every named tag" {
    inline for (@typeInfo(spt.SigClass).@"enum".fields) |f| {
        const tag: spt.SigClass = @enumFromInt(f.value);
        const s = spt.stringFromClass(tag);
        const back = spt.classFromString(s) orelse
            return error.ClassFromStringFailed;
        try std.testing.expectEqual(tag, back);
    }
}

// ============================================================================
// T12 — lookupOrFallback with an open-enum tag returns the universal chain.
// Exercises the "extended tag falls back safely" path.
// ============================================================================
test "T12: lookupOrFallback on an out-of-range tag returns universal chain" {
    // Construct a tag past the named set. SigClass is `enum(u8) { ..., _ }`
    // so @enumFromInt on a byte outside the named fields yields an
    // "open-enum" instance.
    const extended: spt.SigClass = @enumFromInt(250);
    const chain = spt.lookupOrFallback(extended);
    try std.testing.expectEqual(spt.universal_chain.len, chain.len);
    // And the first provider in the universal chain must be MFA by spec.
    try std.testing.expectEqual(spt.ProviderId.mfa, chain[0].id);
}

// ============================================================================
// T13 — RPCPCP chain is live. The 6-op FFN-after-norm block is what the plan
// calls out by name ("...RPCPCP..."), so the test exists to prove the table
// actually honors it and doesn't silently drop it.
// ============================================================================
test "T13: RPCPCP chain is live and starts with MFA" {
    const chain = spt.lookup(.RPCPCP);
    try std.testing.expect(chain.len >= 1);
    try std.testing.expectEqual(spt.ProviderId.mfa, chain[0].id);
    // And the matmul-in-chain queries must resolve.
    const gemm = spt.queryFirst(.RPCPCP, .gemm, .f16) orelse
        return error.NoProviderCovers;
    try std.testing.expectEqual(spt.ProviderId.mfa, gemm.provider_id);
}

// ============================================================================
// T14 — the table is not constant: CP's chain starts differently from RP's.
// Guards against "someone copy-pasted the same slice into every row".
// ============================================================================
test "T14: CP and RP chains differ at position 0" {
    const cp = spt.lookup(.CP);
    const rp = spt.lookup(.RP);
    try std.testing.expect(cp[0].id != rp[0].id);
    // Specifically: CP leads with MFA (matmul dominates), RP leads with
    // llama_cpp (reduction dominates).
    try std.testing.expectEqual(spt.ProviderId.mfa, cp[0].id);
    try std.testing.expectEqual(spt.ProviderId.llama_cpp, rp[0].id);
}

// ============================================================================
// Extra smoke: the T (permutation) and D (datadep) chains skip MFA because
// MFA has no wired kernel for those ops. This is the research-doc §2
// claim in executable form.
// ============================================================================
test "T15: T and D chains omit MFA (no wired kernel)" {
    const t_chain = spt.lookup(.T);
    const d_chain = spt.lookup(.D);
    for (t_chain) |h| try std.testing.expect(h.id != spt.ProviderId.mfa);
    for (d_chain) |h| try std.testing.expect(h.id != spt.ProviderId.mfa);
}

// ============================================================================
// Extra: universal_chain invariant — MFA first, CPU last.
// ============================================================================
test "T16: universal_chain has MFA first and CPU last" {
    const uc = spt.universal_chain;
    try std.testing.expect(uc.len >= 2);
    try std.testing.expectEqual(spt.ProviderId.mfa, uc[0].id);
    try std.testing.expectEqual(spt.ProviderId.cpu_fallback, uc[uc.len - 1].id);
}
