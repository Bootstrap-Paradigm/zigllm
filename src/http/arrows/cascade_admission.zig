// cascade_admission.zig — Wave 7.3 cascade-capability admission arrow.
//
// See docs/cascade_attention_wiring_research_2026_04_19.md (Design C).
//
// What this module is:
//   A single `arrow.Arrow(Ctx, Request, Request, CascadeErr)` that,
//   for requests opting into FlashInfer-style cascade attention (via
//   the header `X-Zigllm-Cascade-Attention: 1`), consults
//   `kernel_capability.queryFirst(.cascade_attention_merge_states,
//   numeric, Providers)`. If no provider covers the op, the arrow
//   short-circuits with `.capability_not_available`. Otherwise it is
//   an identity arrow on the Request.
//
//   This is the FIRST live caller of the `queryFirst` API that landed
//   in Wave 7.3 as foundation-only. Nothing else queries it today.
//
// What this module is NOT:
//   - Not a kernel. The math lives in
//     `src/scheduler/cascade_attention.zig:42-77` (pure Zig, untouched).
//   - Not a resource algebra gate. Page-budget / rate / concurrency
//     admission is T2 (`src/http/arrows/admission.zig`), runs BEFORE
//     this arrow.
//   - Not a silent fallback. If cascade is requested and no provider
//     covers the op, we refuse the request with a structured 400;
//     the caller retries without the header if they want plain
//     attention.
//
// Why an arrow (not a method on PagedAdmission / T2):
//   - Single-concern discipline: T2 is resource algebra, this is
//     kernel algebra. Kept separate so one can be re-ordered or swapped
//     without touching the other.
//   - The cascade decision is comptime-parameterized on the provider
//     tuple; folding it into T2 would force T2 to be generic over a
//     provider tuple too, widening an already broad compile surface.
//   - Extension-without-modification: capability.zig T6 asserts that
//     adding a provider doesn't change existing queries; adding this
//     arrow doesn't change any existing arrow either.
//
// Wave cross-references:
//   - Wave 7.3 (capability.zig) : the query source. Read-only.
//   - Wave 6.C5 (arrow pipeline): the compositional substrate.
//   - docs/capability_gaps.md#cascade-attention-merge-states : where the 400 body points.
//
// Error body schema (HTTP 400):
//   {"error":"capability_not_available",
//    "capability":"cascade_attention_merge_states",
//    "gaps_doc":"docs/capability_gaps.md#cascade-attention-merge-states"}
// The schema is fixed; `renderErrorBody` writes exactly those bytes
// into a caller-owned buffer.

const std = @import("std");
const arrow = @import("arrow");
const cap = @import("kernel_capability");

// =====================================================================
// Request — re-export T2's Request shape. We consume what admission
// produced. Unchanged on the identity/ok path; carried forward.
// =====================================================================
//
// The arrow is generic over Request: it only reads one field via
// `@hasField` duck-typing to decide whether the caller opted in.
// Anything Request-shaped works; the admission-arrow's Request is the
// canonical choice in the pipeline wiring.

// =====================================================================
// Header name + opt-in scanning.
// =====================================================================

/// Canonical header signalling "I want cascade attention semantics".
/// Case-insensitive match on the name; value any of
/// `1`, `true`, `yes`, `on` (ASCII, trimmed). Anything else = opt-out.
///
/// Keep this private: the test module exercises it via
/// `isCascadeRequested` below.
const HEADER_NAME: []const u8 = "X-Zigllm-Cascade-Attention";

/// Read-only check: given a slice of (name, value) pairs, is cascade
/// requested? Structural duck-typing — any type whose elements carry
/// `name: []const u8` and `value: []const u8` works. Matches the
/// shape of `src/http/arrows/request_parse.zig::Header`.
pub fn isCascadeRequested(headers: anytype) bool {
    for (headers) |h| {
        if (asciiEqlIgnoreCase(h.name, HEADER_NAME)) {
            const v = trimAscii(h.value);
            if (valueIsTruthy(v)) return true;
            // If the header is present but set to a falsy value, treat
            // that as explicit opt-out. Either way, subsequent headers
            // cannot re-enable cascade; early-return with false.
            return false;
        }
    }
    return false;
}

fn valueIsTruthy(v: []const u8) bool {
    return asciiEqlIgnoreCase(v, "1") or
        asciiEqlIgnoreCase(v, "true") or
        asciiEqlIgnoreCase(v, "yes") or
        asciiEqlIgnoreCase(v, "on");
}

fn asciiEqlIgnoreCase(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ac, bc| {
        if (toLower(ac) != toLower(bc)) return false;
    }
    return true;
}

fn toLower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + 32 else c;
}

fn trimAscii(s: []const u8) []const u8 {
    var lo: usize = 0;
    var hi: usize = s.len;
    while (lo < hi and isAsciiWs(s[lo])) lo += 1;
    while (hi > lo and isAsciiWs(s[hi - 1])) hi -= 1;
    return s[lo..hi];
}

fn isAsciiWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

// =====================================================================
// CascadeErr — closed error enum.
// =====================================================================

/// Closed enum: one rejection reason, one HTTP status (400), one doc
/// pointer. Adding a new variant is a compile-time change at every
/// match site, not a silent string. Matches the same closed-coproduct
/// discipline as `AdmissionErr`.
pub const CascadeErr = enum {
    /// The request opted into cascade attention but no provider in the
    /// configured tuple supports `cascade_attention_merge_states` for
    /// the requested numeric class. Caller receives HTTP 400 + the
    /// structured body returned by `renderErrorBody`.
    capability_not_available,

    /// Stable HTTP status code. 400 because the client asked for a
    /// capability the server does not expose — that is a request-shape
    /// concern, not a server load concern (503) or a bug (500).
    pub fn httpStatus(self: CascadeErr) u16 {
        _ = self;
        return 400;
    }

    /// Short human-readable rationale. Used in Evidence NDJSON lines
    /// and `/metrics/cascade_admission_rejections` labels (future).
    pub fn text(self: CascadeErr) []const u8 {
        return switch (self) {
            .capability_not_available => "cascade_attention_merge_states is not supported by any configured provider",
        };
    }

    /// Stable URL+anchor pointing at `docs/capability_gaps.md`. Matches
    /// the entry #1 heading in that file.
    pub fn gapsDocUrl(self: CascadeErr) []const u8 {
        _ = self;
        return "docs/capability_gaps.md#cascade-attention-merge-states";
    }

    /// Stable capability identifier. Matches the
    /// `OpKind.cascade_attention_merge_states` tag name in
    /// `src/kernels/capability.zig`. Kept as a string here so body
    /// renderers don't depend on the capability module's enum.
    pub fn capabilityTag(self: CascadeErr) []const u8 {
        _ = self;
        return "cascade_attention_merge_states";
    }
};

/// Render a JSON body following the documented schema into
/// `scratch`. Returns the slice of `scratch` written to.
///
/// Schema:
///     {"error":"capability_not_available",
///      "capability":"cascade_attention_merge_states",
///      "gaps_doc":"docs/capability_gaps.md#cascade-attention-merge-states"}
///
/// The bytes written are fixed (no allocator, no formatting), so the
/// body round-trips byte-exact across runs. Tests pin the exact
/// bytes.
pub fn renderErrorBody(err: CascadeErr, scratch: []u8) ![]const u8 {
    const body =
        "{\"error\":\"capability_not_available\"," ++
        "\"capability\":\"cascade_attention_merge_states\"," ++
        "\"gaps_doc\":\"docs/capability_gaps.md#cascade-attention-merge-states\"}";
    _ = err; // reserved for future variants
    if (scratch.len < body.len) return error.BufferTooSmall;
    @memcpy(scratch[0..body.len], body);
    return scratch[0..body.len];
}

// =====================================================================
// Arrow factory.
// =====================================================================

/// Structural-field requirements on Ctx:
///   - `cascade_requested: bool` (single truth of whether this request
///     opted in).
///   - `cascade_numeric: cap.NumericClass` (which dtype the caller
///     would run the merge on; default `.f16` when absent is not
///     allowed — caller must set it).
///
/// Ctx may carry anything else (admission ptr, scheduler handles, ...)
/// without affecting this arrow.
///
/// The arrow is generic over a comptime tuple of provider types
/// (`Providers`). Cascade availability is checked via
/// `cap.queryFirst(.cascade_attention_merge_states, ctx.cascade_numeric,
/// Providers)`. When the tuple is empty, the arrow still compiles; the
/// query returns null for any op, so every cascade-opt-in request
/// short-circuits.
///
/// Return type: `arrow.Arrow(Ctx, Req, Req, CascadeErr)`. On success
/// the input Request flows unchanged.
pub fn cascadeAdmissionArrow(
    comptime Ctx: type,
    comptime Req: type,
    comptime Providers: anytype,
) arrow.Arrow(Ctx, Req, Req, CascadeErr) {
    comptime {
        if (!@hasField(Ctx, "cascade_requested")) {
            @compileError(
                "cascadeAdmissionArrow: Ctx must have field `cascade_requested: bool`." ++
                    " Derive this from headers (via isCascadeRequested) before calling the arrow.",
            );
        }
        if (!@hasField(Ctx, "cascade_numeric")) {
            @compileError(
                "cascadeAdmissionArrow: Ctx must have field `cascade_numeric: kernel_capability.NumericClass`." ++
                    " This is the dtype the cascade merge would run on.",
            );
        }
    }

    return struct {
        fn gate(ctx: *Ctx, req: Req) arrow.Result(Req, CascadeErr) {
            // Fast path: request did not opt in. Identity arrow.
            if (!ctx.cascade_requested) {
                return .{ .ok = req };
            }

            // Opt-in path: consult capability.
            const choice = cap.queryFirst(
                .cascade_attention_merge_states,
                ctx.cascade_numeric,
                Providers,
            );
            if (choice == null) {
                return .{ .err = .capability_not_available };
            }

            // A provider exists. Pass through; downstream pipeline runs
            // as usual. Today no downstream arrow actually consumes the
            // cascade opt-in (mergeStates has zero kernel-side callers);
            // when MFA upstream closes the gap, wiring the merge into
            // an attention pass is a separate commit.
            return .{ .ok = req };
        }
    }.gate;
}

// =====================================================================
// In-file smoke tests — the heavy corpus lives in
// `src/test_cascade_capability.zig`.
// =====================================================================

const testing = std.testing;

test "smoke: CascadeErr always returns 400" {
    try testing.expectEqual(@as(u16, 400), CascadeErr.capability_not_available.httpStatus());
}

test "smoke: CascadeErr exposes stable doc URL and capability tag" {
    try testing.expectEqualStrings(
        "docs/capability_gaps.md#cascade-attention-merge-states",
        CascadeErr.capability_not_available.gapsDocUrl(),
    );
    try testing.expectEqualStrings(
        "cascade_attention_merge_states",
        CascadeErr.capability_not_available.capabilityTag(),
    );
}

test "smoke: renderErrorBody matches the documented schema byte-for-byte" {
    var buf: [256]u8 = undefined;
    const body = try renderErrorBody(.capability_not_available, &buf);
    try testing.expectEqualStrings(
        "{\"error\":\"capability_not_available\"," ++
            "\"capability\":\"cascade_attention_merge_states\"," ++
            "\"gaps_doc\":\"docs/capability_gaps.md#cascade-attention-merge-states\"}",
        body,
    );
}

test "smoke: renderErrorBody surfaces BufferTooSmall on tiny scratch" {
    var tiny: [8]u8 = undefined;
    try testing.expectError(error.BufferTooSmall, renderErrorBody(.capability_not_available, &tiny));
}

test "smoke: isCascadeRequested detects header with truthy values" {
    const Hdr = struct { name: []const u8, value: []const u8 };
    const on = [_]Hdr{.{ .name = "X-Zigllm-Cascade-Attention", .value = "1" }};
    try testing.expect(isCascadeRequested(&on));
    const true_v = [_]Hdr{.{ .name = "x-zigllm-cascade-attention", .value = "TRUE" }};
    try testing.expect(isCascadeRequested(&true_v));
    const yes_v = [_]Hdr{.{ .name = "X-ZIGLLM-CASCADE-ATTENTION", .value = " yes " }};
    try testing.expect(isCascadeRequested(&yes_v));
    const on_v = [_]Hdr{.{ .name = "X-Zigllm-Cascade-Attention", .value = "on" }};
    try testing.expect(isCascadeRequested(&on_v));
}

test "smoke: isCascadeRequested is false on explicit falsy value" {
    const Hdr = struct { name: []const u8, value: []const u8 };
    const off = [_]Hdr{.{ .name = "X-Zigllm-Cascade-Attention", .value = "0" }};
    try testing.expect(!isCascadeRequested(&off));
    const false_v = [_]Hdr{.{ .name = "X-Zigllm-Cascade-Attention", .value = "false" }};
    try testing.expect(!isCascadeRequested(&false_v));
}

test "smoke: isCascadeRequested is false when header absent" {
    const Hdr = struct { name: []const u8, value: []const u8 };
    const other = [_]Hdr{
        .{ .name = "Host", .value = "localhost" },
        .{ .name = "Content-Type", .value = "application/json" },
    };
    try testing.expect(!isCascadeRequested(&other));
}
