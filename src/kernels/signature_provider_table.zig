// signature_provider_table.zig — U5 FOUNDATION (plan: generic-churning-aho §U5).
//
// Purpose
// =======
// Bake an `AlgebraicSignature-class → preferred-provider-list` map at
// **comptime**, so the hot-path lookup is one enum-index load, no allocator,
// no hashmap, no pointer chase. This file consumes Wave 7.3's capability
// matrix (`src/kernels/capability.zig`) and the AlgebraicSignature char
// alphabet from `src/ir/pass/signature.zig`, and composes them into a
// per-SigClass provider chain.
//
// Design trace: `docs/u5_signature_table_research_2026_04_19.md`.
//
// Why not a HashMap
// =================
// The key space is 14 named enum tags (plus an open-enum tail). A flat
// `[N][]const ProviderHandle` with `@intFromEnum` indexing beats any
// hashmap on cache, code size, and lifetime; no allocator touches this
// module. Ties straight back to Plan Part I.5 ("zero-cost discipline")
// and canon 127_kernel_algebra_compiler §4 ("array for provider, HashMap
// for kernel lookup").
//
// What this does NOT do
// =====================
// 1. Infer a SigClass from an arbitrary signature string — that's a Layer-2
//    pass (`src/ir/pass/algebra_match.zig::cover`).
// 2. Wire into a live dispatcher — U5 is a FOUNDATION brick; the first
//    consumer will be U4 (`unified_dispatcher.zig`) when it ships.
// 3. Consult CostStore or any runtime state — preferences are baked.

const std = @import("std");
const capability = @import("capability.zig");

pub const OpKind = capability.OpKind;
pub const NumericClass = capability.NumericClass;

// ============================================================================
// Provider identity + handle
//
// `ProviderHandle` is a comptime descriptor the table elements point at. It
// carries a stable ProviderId + a function-pointer pair that delegates to the
// monomorphized `Provider(Spec).supportsOp / supportNote` namespaces. The
// handle is small (2 tags + 2 fn pointers) and lives in rodata — there are
// exactly three of them for the whole binary.
// ============================================================================

pub const ProviderId = enum(u8) {
    mfa,
    llama_cpp,
    cpu_fallback,
};

pub const ProviderHandle = struct {
    id: ProviderId,
    name: []const u8,
    supportsOpFn: *const fn (OpKind, NumericClass) bool,
    supportNoteFn: *const fn (OpKind, NumericClass) ?[]const u8,
};

// Factory: build a `ProviderHandle` from a comptime Provider namespace. The
// nested thunks are required because Zig rejects `inline` fn values taken by
// pointer; the factory produces two minimal non-inline wrappers per Provider
// that delegate to `Provider.supportsOp / supportNote`. With the handle held
// as a `pub const`, the fn-pointers are link-time constants, so at
// `-O ReleaseFast` the call site through the pointer folds into the
// Provider's body.
fn makeHandle(
    comptime id: ProviderId,
    comptime Spec: capability.ProviderSpec,
    comptime P: type,
) ProviderHandle {
    const Bridge = struct {
        fn supports(op: OpKind, n: NumericClass) bool {
            return P.supportsOp(op, n);
        }
        fn note(op: OpKind, n: NumericClass) ?[]const u8 {
            return P.supportNote(op, n);
        }
    };
    return .{
        .id = id,
        .name = Spec.name,
        .supportsOpFn = Bridge.supports,
        .supportNoteFn = Bridge.note,
    };
}

// The three live handles. Anything added to zigllm's provider surface
// (e.g. `.ane` when Wave 7.4 lands) earns one line here, then appears in
// any `sig_provider_table` entry that wants it.
pub const mfa_handle: ProviderHandle = makeHandle(.mfa, capability.MfaSpec, capability.MfaProvider);
pub const llama_handle: ProviderHandle = makeHandle(.llama_cpp, capability.LlamaCppSpec, capability.LlamaCppProvider);
pub const cpu_handle: ProviderHandle = makeHandle(.cpu_fallback, capability.CpuSpec, capability.CpuProvider);

// ============================================================================
// SigClass — named AlgebraicSignature classes the table covers.
//
// Alphabet reference (from `src/ir/pass/signature.zig`):
//     'C' contraction | 'R' reduction | 'P' pointwise
//     'T' permutation | 'D' datadep    | 'F' fused
//
// The 14 named tags capture the classes that show up in
// `test_ir_all.zig` / `test_m1_formula_coverage.zig` + the FFN / attention
// shapes discussed in the plan. The open-enum tail `_` is intentional:
// downstream code can extend SigClass without forking this file; any tag
// whose enum value is >= sig_class_named_count simply falls through to the
// universal chain via `lookupOrFallback`.
// ============================================================================

pub const SigClass = enum(u8) {
    // Single-op classes (the 6-char alphabet in 1:1 mapping).
    C,
    R,
    P,
    T,
    D,
    F,
    // 2-op classes.
    CP,
    RP,
    CR,
    PP,
    // 3-op classes.
    CRC,
    CRP,
    RPC,
    // 6-op class — the canonical transformer FFN-after-norm block
    // (reduction, pointwise, contraction, pointwise, contraction, pointwise).
    RPCPCP,
    // Open tail — downstream modules may add variants. Any tag beyond the
    // named set will return the universal fallback chain.
    _,
};

/// Count of named SigClass tags (enum fields excluding the open tail).
pub const sig_class_named_count: usize = @typeInfo(SigClass).@"enum".fields.len;

// ============================================================================
// The comptime table
//
// `sig_provider_table[i]` is the preference chain for `SigClass(i)`. Entries
// are `[]const ProviderHandle` (comptime-known). Callers read them via
// `lookup(comptime SigClass)` — an inline fn that reduces to a single
// `@intFromEnum` + array index.
//
// Preference rationale → `docs/u5_signature_table_research_2026_04_19.md §2`.
// ============================================================================

// Shorthand aliases so the table below reads at a glance. These are
// comptime-equivalent to inline `&.{ ... }` forms; the alias approach avoids
// accidental per-entry copies and keeps the table diff-friendly.
const mfa_first: []const ProviderHandle = &.{ mfa_handle, llama_handle, cpu_handle };
const llama_first: []const ProviderHandle = &.{ llama_handle, mfa_handle, cpu_handle };
const llama_cpu: []const ProviderHandle = &.{ llama_handle, cpu_handle };

/// Universal fallback chain (MFA → llama.cpp → CPU): the honest "try
/// everything" order handed out by `lookupOrFallback` for tags past the
/// named set. Semantically identical to `mfa_first` today; kept as a public
/// alias so downstream code can spell its intent ("I want the fallback
/// chain") without depending on that coincidence.
pub const universal_chain: []const ProviderHandle = mfa_first;

pub const sig_provider_table: [sig_class_named_count][]const ProviderHandle = blk: {
    var t: [sig_class_named_count][]const ProviderHandle = undefined;

    // Single-op classes.
    t[@intFromEnum(SigClass.C)] = mfa_first; // matmul — MFA 9.18 TFLOPS win
    t[@intFromEnum(SigClass.R)] = llama_first; // rmsnorm/softmax — llama.cpp solid, MFA f16 overflow bug
    t[@intFromEnum(SigClass.P)] = llama_first; // pointwise — llama.cpp wider numeric surface
    t[@intFromEnum(SigClass.T)] = llama_cpu; // permutation — no MFA kernel
    t[@intFromEnum(SigClass.D)] = llama_cpu; // datadep/embedding — no MFA kernel
    t[@intFromEnum(SigClass.F)] = mfa_first; // fused attention — MFA flash_attention

    // 2-op classes.
    t[@intFromEnum(SigClass.CP)] = mfa_first; // matmul→silu — matmul dominates
    t[@intFromEnum(SigClass.RP)] = llama_first; // softmax→silu — reduction dominates
    t[@intFromEnum(SigClass.CR)] = mfa_first; // matmul→norm — matmul dominates
    t[@intFromEnum(SigClass.PP)] = llama_first; // silu→add — pointwise chain

    // 3-op classes.
    t[@intFromEnum(SigClass.CRC)] = mfa_first; // triple contraction ladder
    t[@intFromEnum(SigClass.CRP)] = mfa_first; // canonical FFN-entry block
    t[@intFromEnum(SigClass.RPC)] = mfa_first; // norm→silu→matmul — matmul tail dominates

    // 6-op class: two matmuls bracket the chain.
    t[@intFromEnum(SigClass.RPCPCP)] = mfa_first;

    break :blk t;
};

// ============================================================================
// Lookup API
// ============================================================================

/// `lookup(.CRP)` returns the pre-baked provider chain for `SigClass.CRP`.
/// `sig` must be a comptime value — callers that only have a runtime SigClass
/// should use `lookupRuntime`.
pub inline fn lookup(comptime sig: SigClass) []const ProviderHandle {
    const idx = @as(usize, @intFromEnum(sig));
    // Compile-time bounds check against the named set.
    if (idx >= sig_class_named_count) {
        @compileError("lookup called with SigClass tag outside the named set; use lookupOrFallback");
    }
    return sig_provider_table[idx];
}

/// Runtime variant: returns the chain for `sig`, or the `universal_chain`
/// when `sig` is outside the named set (e.g. a caller-minted open-enum tag).
/// Not marked `inline` because the branch on an open enum defeats the
/// collapse; callers should prefer `lookup` when possible.
pub fn lookupOrFallback(sig: SigClass) []const ProviderHandle {
    const idx = @as(usize, @intFromEnum(sig));
    if (idx >= sig_class_named_count) return universal_chain;
    return sig_provider_table[idx];
}

/// Structured answer from `queryFirst` — intentionally same shape as
/// `capability.Choice` so downstream consumers can interchange them.
pub const Choice = struct {
    provider_id: ProviderId,
    provider_name: []const u8,
    op: OpKind,
    numeric: NumericClass,
    note: ?[]const u8,
};

/// First provider in the `sig`-chain that supports `(op, numeric)`. Null when
/// none in the chain covers it — callers should then consult
/// `capability.firstReason` or bubble a NotSupported. Mirrors
/// `capability.queryFirst` but against a pre-baked chain instead of a
/// caller-assembled tuple.
///
/// `sig` is comptime so the chain walk is straight-line code; the `op` and
/// `numeric` parameters are runtime (that's the zero-cost contract).
pub inline fn queryFirst(
    comptime sig: SigClass,
    op: OpKind,
    numeric: NumericClass,
) ?Choice {
    const chain = comptime lookup(sig);
    inline for (chain) |h| {
        if (h.supportsOpFn(op, numeric)) {
            return .{
                .provider_id = h.id,
                .provider_name = h.name,
                .op = op,
                .numeric = numeric,
                .note = h.supportNoteFn(op, numeric),
            };
        }
    }
    return null;
}

/// Runtime variant of `queryFirst` — walks `lookupOrFallback(sig)`. Use when
/// `sig` is not comptime-known (e.g. derived from parsed IR).
pub fn queryFirstRuntime(
    sig: SigClass,
    op: OpKind,
    numeric: NumericClass,
) ?Choice {
    const chain = lookupOrFallback(sig);
    for (chain) |h| {
        if (h.supportsOpFn(op, numeric)) {
            return .{
                .provider_id = h.id,
                .provider_name = h.name,
                .op = op,
                .numeric = numeric,
                .note = h.supportNoteFn(op, numeric),
            };
        }
    }
    return null;
}

// ============================================================================
// SigClass <-> string parsing helpers (small and optional; used by tests and
// by future callers that have a raw signature string from Layer-2 cover).
// ============================================================================

/// Try to map a raw AlgebraicSignature string (e.g. `"CRP"`) to a named
/// SigClass. Returns null for any string not in the named set. This is a
/// tiny, allocator-free matcher; 14 comparisons max.
pub fn classFromString(s: []const u8) ?SigClass {
    // Ordered by expected frequency (FFN patterns first).
    if (std.mem.eql(u8, s, "CRP")) return .CRP;
    if (std.mem.eql(u8, s, "RPCPCP")) return .RPCPCP;
    if (std.mem.eql(u8, s, "C")) return .C;
    if (std.mem.eql(u8, s, "R")) return .R;
    if (std.mem.eql(u8, s, "P")) return .P;
    if (std.mem.eql(u8, s, "T")) return .T;
    if (std.mem.eql(u8, s, "D")) return .D;
    if (std.mem.eql(u8, s, "F")) return .F;
    if (std.mem.eql(u8, s, "CP")) return .CP;
    if (std.mem.eql(u8, s, "RP")) return .RP;
    if (std.mem.eql(u8, s, "CR")) return .CR;
    if (std.mem.eql(u8, s, "PP")) return .PP;
    if (std.mem.eql(u8, s, "CRC")) return .CRC;
    if (std.mem.eql(u8, s, "RPC")) return .RPC;
    return null;
}

/// Reverse mapping — for diagnostics.
pub fn stringFromClass(sig: SigClass) []const u8 {
    return switch (sig) {
        .C => "C",
        .R => "R",
        .P => "P",
        .T => "T",
        .D => "D",
        .F => "F",
        .CP => "CP",
        .RP => "RP",
        .CR => "CR",
        .PP => "PP",
        .CRC => "CRC",
        .CRP => "CRP",
        .RPC => "RPC",
        .RPCPCP => "RPCPCP",
        _ => "<extended>",
    };
}

// Comptime drift guard: any newly added named SigClass tag MUST be handled
// by both `stringFromClass` (not fall through to "<extended>") and by
// `classFromString` (round-trip successfully). If someone adds a tag and
// forgets one of the two tables, this fails at compile time with the tag
// name in the error message.
comptime {
    for (@typeInfo(SigClass).@"enum".fields) |f| {
        const tag: SigClass = @enumFromInt(f.value);
        const s = stringFromClass(tag);
        if (std.mem.eql(u8, s, "<extended>")) {
            @compileError("SigClass tag '" ++ f.name ++ "' missing from stringFromClass");
        }
        const back = classFromString(s) orelse
            @compileError("SigClass tag '" ++ f.name ++ "' missing from classFromString");
        if (back != tag) {
            @compileError("classFromString/stringFromClass disagree for tag '" ++ f.name ++ "'");
        }
    }
}

// ============================================================================
// In-file smoke tests (module-standalone). Full property suite lives in
// `src/test_signature_provider_table.zig` so the barrel file pattern matches
// test_capability.zig / test_mfa_dispatcher.zig.
// ============================================================================

test "smoke: every named tag has a non-empty chain" {
    inline for (@typeInfo(SigClass).@"enum".fields) |f| {
        const tag: SigClass = @enumFromInt(f.value);
        const chain = lookup(tag);
        try std.testing.expect(chain.len >= 1);
    }
}

test "smoke: queryFirst(.C, .gemm, .f16) returns mfa" {
    const choice = queryFirst(.C, .gemm, .f16) orelse return error.Unexpected;
    try std.testing.expectEqual(ProviderId.mfa, choice.provider_id);
}

test "smoke: queryFirst(.R, .rmsnorm, .f16) returns llama_cpp" {
    const choice = queryFirst(.R, .rmsnorm, .f16) orelse return error.Unexpected;
    try std.testing.expectEqual(ProviderId.llama_cpp, choice.provider_id);
}
