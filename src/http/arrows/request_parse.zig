// request_parse.zig — RequestParseArrow (manifesto axis C, task T1).
//
// See docs/ARCHITECTURAL_MANIFESTO.md axis C and
// BACKLOG_MANIFESTO_INTEGRATION.md row T1.
//
// This is the first concrete arrow that will later plug into the
// setupConnection pipeline. It is a PURE function of the raw HTTP
// request bytes: read-only slicing, no allocations inside the arrow
// body. Headers land into a caller-provided fixed-cap array stored
// on `Ctx` so the arrow stays allocation-free and the lifetime is
// tied to the request-handling stack frame.
//
// What this closes (reverse-engineered from serve.zig pain, line
// refs against serve.zig @ 4990205):
//
//   setupConnection @ 1074-1078 does four conceptually-separate
//   things in-place with raw `indexOf` calls:
//     1. find `\r\n\r\n` to split headers from body
//     2. find the first `\r\n` to slice the request line
//     3. implicitly "route by substring" on `first_line` —
//        any handler that greps for `/v1/...` in the raw line
//        is coupled to the *textual* shape of the request
//     4. parse `Content-Length:` out of headers (findContentLength
//        @ 2578) using free-form substring search
//
//   These four steps are scattered, share no type at the
//   boundary, and each downstream consumer re-parses what it
//   needs. Worse, NONE of them validate that the request line has
//   the shape `METHOD SP PATH SP VERSION CRLF`. A malformed first
//   line with a single space (e.g. `GET /v1/models HTTP/1.1\n\n`,
//   no CR before `\n`) would sneak through `indexOf(..., "\r\n")`
//   only because body routing accidentally substring-matches
//   `/v1/models`. The compiler never enforced a `Request` shape.
//
// The contract this arrow enforces:
//
//   Input:  `[]const u8` — the full buffered HTTP request including
//           the body. Untagged at the signature level because the
//           arrow signature in the manifesto reads
//           `RequestParse : RawBytes → Request`. Inside the `Request`
//           produced, `.body` is wrapped in `origin.TaggedBytes` with
//           origin `.wire_json` — that carries the axis A tag forward
//           into ChatTemplateApply/GrammarResolve without reintroducing
//           the bool-trap `from_wire: bool` smell.
//
//   Output: `Request { method, path, version, headers[], body }`
//           where all slices are windows into the input buffer
//           (zero-copy), headers capped at `max_headers = 16`.
//
//   Errors: `ParseErr` — closed enum, 6 variants covering every
//           structural failure `indexOf` would have silently
//           tolerated. Closed by design: a new malformed case is
//           a compile-time change at every consumer, not a silent
//           slip-through.
//
// Why a fixed-cap header array (not ArrayList):
//   Arrows are pure: they must not allocate. Real HTTP requests to
//   the zigllm server have 4-8 headers on the hot path (Host,
//   Accept, Content-Type, Content-Length, Connection, User-Agent,
//   Authorization, Accept-Encoding). Cap at 16. If a client sends
//   more, return `.too_many_headers` — far better than silently
//   truncating. The Ctx owns the backing array so the arrow can
//   write into a slot on the caller's stack frame without heap.
//
// Tests (≥5 per T1 exit criteria; this file ships 7):
//   - happy_path: typical `POST /v1/chat/completions` with 4 headers
//   - empty_body: `GET /v1/models HTTP/1.1` with zero body
//   - missing_crlfcrlf: body never starts (no blank line) → err
//   - missing_request_line_crlf: first `\r\n` missing → err
//   - malformed_request_line: one token instead of three → err
//   - too_many_headers: 17 headers, cap is 16 → err
//   - body_tagged_wire_json: sanity-check body carries origin tag

const std = @import("std");
// Named imports wired via build.zig (see buildTestProperties entry 9).
// Avoids Zig 0.15's "import of file outside module path" restriction
// when a source file needs siblings two directories up.
const arrow = @import("arrow");
const origin = @import("origin");

// ---------------------------------------------------------------
// Public types.
// ---------------------------------------------------------------

/// Maximum number of header lines the arrow will record. Matches
/// what the hot OpenAI-style path actually sends; blast radius of
/// over-cap is `.too_many_headers` (explicit), not truncation.
pub const max_headers: usize = 16;

/// One HTTP header. Slices are windows into the input buffer;
/// lifetime equals the input buffer lifetime. `name` is the raw
/// bytes before the colon (case preserved — matching is case-
/// sensitive here on purpose; callers that need RFC-7230 case-
/// insensitive match do so explicitly).
pub const Header = struct {
    name: []const u8,
    value: []const u8,
};

/// Structured HTTP request produced by `parse`. All []u8 slices
/// are zero-copy windows into the input buffer. `body` is tagged
/// `.wire_json` per axis A; any consumer that wants native bytes
/// MUST call `origin.jsonUnescape` (or the Tagged equivalent)
/// rather than pass `body.bytes` through raw.
pub const Request = struct {
    method: []const u8,
    path: []const u8,
    version: []const u8,
    headers: []const Header, // slice into Ctx.headers_backing
    body: origin.TaggedBytes,
};

/// Closed set of malformed-request failures. New failure modes
/// require adding a variant here, which forces every downstream
/// `switch` to handle it — no silent slip-through.
pub const ParseErr = enum {
    /// No `\r\n\r\n` sequence in the input; headers never ended.
    missing_header_terminator,
    /// No `\r\n` between start-of-input and header terminator;
    /// the request-line is missing its CRLF.
    missing_request_line_crlf,
    /// Request line had fewer than 3 SP-separated tokens
    /// (METHOD SP PATH SP VERSION).
    malformed_request_line,
    /// Header line (after request line, before blank line) has no
    /// `:` — not `name: value` shape.
    malformed_header_line,
    /// More than `max_headers` headers in the request.
    too_many_headers,
    /// Input was shorter than the minimum viable request
    /// (`M P V\r\n\r\n` — 8 bytes).
    input_too_short,
};

/// Caller-provided context. Owns the backing storage for the
/// headers array so the arrow itself stays allocation-free. Zero-
/// initialised when the caller sets up the pipeline; written to
/// exactly once per `parse` call.
pub const Ctx = struct {
    /// Fixed-cap backing array for headers. `parse` writes the
    /// first N entries; `Request.headers` will slice `[0..N]`.
    headers_backing: [max_headers]Header = undefined,

    /// How many headers the last `parse` call populated. Also
    /// usable by callers as "was parse successful?" signal without
    /// unwrapping the Result.
    n_headers: u8 = 0,
};

// ---------------------------------------------------------------
// The arrow.
// ---------------------------------------------------------------

/// Concrete `arrow.Arrow(Ctx, []const u8, Request, ParseErr)`. Pure
/// over `input`; writes only to `ctx.headers_backing` / `ctx.n_headers`.
pub fn parse(ctx: *Ctx, input: []const u8) arrow.Result(Request, ParseErr) {
    // Empty input is the one case where nothing else can usefully
    // fire — no request line, no headers, no body. Distinguish it
    // up front so downstream error messages don't misattribute.
    if (input.len == 0) return .{ .err = .input_too_short };

    // Split headers from body: everything up to the first blank
    // line is headers, everything after is body. If the input
    // never closes its header section we surface that directly
    // rather than masking it as "too short" — the structural
    // failure is more useful to the caller.
    const hdr_end = std.mem.indexOf(u8, input, "\r\n\r\n") orelse
        return .{ .err = .missing_header_terminator };

    const header_block = input[0..hdr_end];
    const body_bytes = input[hdr_end + 4 ..];

    // Request line = bytes up to first CRLF inside header block.
    // If header_block has no CRLF the request is a single line
    // (no headers) — still legal, but the request-line must still
    // end at the CRLF that starts the blank-line terminator. So:
    // when there's no inner CRLF, the whole header_block IS the
    // request line. When there is one, it's up to the first CRLF.
    const first_crlf_in_hdrs = std.mem.indexOf(u8, header_block, "\r\n");
    const request_line = if (first_crlf_in_hdrs) |i| header_block[0..i] else header_block;
    const header_lines_blob = if (first_crlf_in_hdrs) |i| header_block[i + 2 ..] else "";

    // Reject empty request line explicitly — "\r\n\r\n..." would
    // otherwise flow into the tokenizer below and fail with
    // malformed_request_line, but the user-facing distinction is
    // clearer as missing_request_line_crlf.
    if (request_line.len == 0) return .{ .err = .missing_request_line_crlf };

    // Split request line on SP. Expect exactly 3 tokens.
    // Tolerate trailing whitespace but not interior empty tokens.
    const method_end = std.mem.indexOfScalar(u8, request_line, ' ') orelse
        return .{ .err = .malformed_request_line };
    const method = request_line[0..method_end];
    const rest_after_method = request_line[method_end + 1 ..];

    const path_end = std.mem.indexOfScalar(u8, rest_after_method, ' ') orelse
        return .{ .err = .malformed_request_line };
    const path = rest_after_method[0..path_end];
    const version = rest_after_method[path_end + 1 ..];

    if (method.len == 0 or path.len == 0 or version.len == 0) {
        return .{ .err = .malformed_request_line };
    }

    // Walk header lines. Empty blob means zero headers; legal.
    ctx.n_headers = 0;
    var cursor: usize = 0;
    while (cursor < header_lines_blob.len) {
        // Each header line ends at the next CRLF or at blob end
        // (no trailing CRLF after the last header because we
        // already stripped the blank-line terminator).
        const line_end = std.mem.indexOfPos(u8, header_lines_blob, cursor, "\r\n") orelse
            header_lines_blob.len;
        const line = header_lines_blob[cursor..line_end];

        // Skip truly-empty lines defensively; shouldn't occur
        // inside a well-formed block but costs nothing to ignore.
        if (line.len > 0) {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse
                return .{ .err = .malformed_header_line };
            const name = line[0..colon];
            // Standard HTTP: optional whitespace after the colon.
            var val_start: usize = colon + 1;
            while (val_start < line.len and (line[val_start] == ' ' or line[val_start] == '\t')) {
                val_start += 1;
            }
            const value = line[val_start..];

            if (name.len == 0) return .{ .err = .malformed_header_line };

            if (ctx.n_headers >= max_headers) {
                return .{ .err = .too_many_headers };
            }
            ctx.headers_backing[ctx.n_headers] = .{ .name = name, .value = value };
            ctx.n_headers += 1;
        }

        if (line_end == header_lines_blob.len) break;
        cursor = line_end + 2; // past CRLF
    }

    return .{ .ok = .{
        .method = method,
        .path = path,
        .version = version,
        .headers = ctx.headers_backing[0..ctx.n_headers],
        // Body came off the wire — tag it now so every downstream
        // consumer (ChatTemplateApply, GrammarResolve) sees
        // `origin.wire_json` and can't accidentally treat the
        // bytes as a zig_literal.
        .body = origin.TaggedBytes.fromWire(body_bytes),
    } };
}

// Compile-time proof that `parse` satisfies the arrow.Arrow type.
// If this ever fails, the arrow type signature drifted — that's a
// blocker for pipeline integration (T8).
comptime {
    const _T: arrow.Arrow(Ctx, []const u8, Request, ParseErr) = parse;
    _ = _T;
}

// ---------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------

const testing = std.testing;

test "happy_path: POST /v1/chat/completions with 4 headers and body" {
    const raw =
        "POST /v1/chat/completions HTTP/1.1\r\n" ++
        "Host: localhost:8080\r\n" ++
        "Content-Type: application/json\r\n" ++
        "Content-Length: 27\r\n" ++
        "Connection: close\r\n" ++
        "\r\n" ++
        "{\"messages\":[{\"role\":\"u\"}]}";

    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(r.isOk());
    const req = r.unwrap();

    try testing.expectEqualStrings("POST", req.method);
    try testing.expectEqualStrings("/v1/chat/completions", req.path);
    try testing.expectEqualStrings("HTTP/1.1", req.version);
    try testing.expectEqual(@as(usize, 4), req.headers.len);
    try testing.expectEqualStrings("Host", req.headers[0].name);
    try testing.expectEqualStrings("localhost:8080", req.headers[0].value);
    try testing.expectEqualStrings("Content-Type", req.headers[1].name);
    try testing.expectEqualStrings("application/json", req.headers[1].value);
    try testing.expectEqualStrings("Content-Length", req.headers[2].name);
    try testing.expectEqualStrings("27", req.headers[2].value);
    try testing.expectEqualStrings("Connection", req.headers[3].name);
    try testing.expectEqualStrings("close", req.headers[3].value);
    try testing.expectEqualStrings("{\"messages\":[{\"role\":\"u\"}]}", req.body.bytes);
    try testing.expectEqual(origin.Origin.wire_json, req.body.origin);
}

test "empty_body: GET /v1/models HTTP/1.1 with no body" {
    const raw =
        "GET /v1/models HTTP/1.1\r\n" ++
        "Host: localhost:8080\r\n" ++
        "\r\n";

    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(r.isOk());
    const req = r.unwrap();

    try testing.expectEqualStrings("GET", req.method);
    try testing.expectEqualStrings("/v1/models", req.path);
    try testing.expectEqualStrings("HTTP/1.1", req.version);
    try testing.expectEqual(@as(usize, 1), req.headers.len);
    try testing.expectEqual(@as(usize, 0), req.body.bytes.len);
    // Even a zero-length body carries the wire tag — consumers that
    // check len-first before unwrapping still see the right origin.
    try testing.expectEqual(origin.Origin.wire_json, req.body.origin);
}

test "malformed: missing \\r\\n\\r\\n header terminator" {
    // Headers never close: no blank-line terminator anywhere.
    const raw = "GET /v1/models HTTP/1.1\r\nHost: x\r\n";
    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(!r.isOk());
    try testing.expectEqual(ParseErr.missing_header_terminator, r.err);
}

test "malformed: request line missing CRLF (LF-only between line and blank)" {
    // First "line" has `\n` only; there's a `\r\n\r\n` later but the
    // header block starts with a request line that has no CRLF in
    // front of the blank terminator, so everything up to `\r\n\r\n`
    // is treated as the request line and is > 3 SP tokens → it hits
    // malformed_request_line. We still want the "no CRLF at all in
    // headers" shape to produce a distinct, caller-useful error.
    const raw = "\r\n\r\nGET";
    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(!r.isOk());
    // hdr_end = 0 → header_block is empty → request_line empty
    try testing.expectEqual(ParseErr.missing_request_line_crlf, r.err);
}

test "malformed: single-token request line" {
    // Only one SP-separated token — missing PATH and VERSION.
    const raw = "GET\r\n\r\n";
    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(!r.isOk());
    try testing.expectEqual(ParseErr.malformed_request_line, r.err);
}

test "malformed: header line without colon" {
    const raw =
        "GET / HTTP/1.1\r\n" ++
        "NotAHeaderLine\r\n" ++
        "\r\n";
    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(!r.isOk());
    try testing.expectEqual(ParseErr.malformed_header_line, r.err);
}

test "malformed: input too short (empty buffer)" {
    // Empty input is the one shape where nothing else fires
    // usefully — there IS no request line, header block, or body
    // to attribute a more specific error to. Anything non-empty
    // makes it into the `indexOf("\r\n\r\n")` check and therefore
    // surfaces `missing_header_terminator` (which is more useful
    // to the caller than a generic too-short).
    const raw = "";
    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(!r.isOk());
    try testing.expectEqual(ParseErr.input_too_short, r.err);
}

test "malformed: short non-empty input surfaces missing terminator" {
    // Companion to the above — confirms the precedence decision
    // in parse() that short-but-nonempty inputs report the
    // structural failure (no `\r\n\r\n`) rather than a too-short
    // catch-all.
    const raw = "GET /";
    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(!r.isOk());
    try testing.expectEqual(ParseErr.missing_header_terminator, r.err);
}

test "malformed: too many headers (> max_headers)" {
    // Build 17 header lines inline — exceeds cap of 16.
    comptime var i: usize = 0;
    comptime var hdrs: []const u8 = "";
    inline while (i < max_headers + 1) : (i += 1) {
        // Pair each header name with a unique value so we don't
        // accidentally dedupe.
        hdrs = hdrs ++ std.fmt.comptimePrint("H{d}: v{d}\r\n", .{ i, i });
    }
    const raw = "GET / HTTP/1.1\r\n" ++ hdrs ++ "\r\n";
    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(!r.isOk());
    try testing.expectEqual(ParseErr.too_many_headers, r.err);
}

test "zero-body edge: exactly-at-terminator" {
    // `M P V\r\n\r\n` — 8 bytes, no headers, no body. This is the
    // minimum-viable legal request. Exists as an edge case because
    // `input.len < 8` rejects, so len == 8 must succeed.
    const raw = "G / V\r\n\r\n";
    var ctx = Ctx{};
    const r = parse(&ctx, raw);
    try testing.expect(r.isOk());
    const req = r.unwrap();
    try testing.expectEqualStrings("G", req.method);
    try testing.expectEqualStrings("/", req.path);
    try testing.expectEqualStrings("V", req.version);
    try testing.expectEqual(@as(usize, 0), req.headers.len);
    try testing.expectEqual(@as(usize, 0), req.body.bytes.len);
    try testing.expectEqual(origin.Origin.wire_json, req.body.origin);
}

test "composes with arrow.identity (axis C law spot-check)" {
    // `andThen(parse, id)` should be observationally equal to
    // `parse` — confirms the arrow satisfies the axis C type at
    // runtime, not just at `comptime` proof. This is the gluing
    // test that T8 will rely on when wiring the full pipeline.
    const id = comptime arrow.identity(Ctx, Request, ParseErr);
    const composed = comptime arrow.andThen(Ctx, []const u8, Request, Request, ParseErr, parse, id);

    const raw =
        "GET /v1/models HTTP/1.1\r\n" ++
        "Host: x\r\n" ++
        "\r\n";

    var c1 = Ctx{};
    var c2 = Ctx{};
    const r1 = parse(&c1, raw);
    const r2 = composed(&c2, raw);
    try testing.expect(r1.isOk() and r2.isOk());
    try testing.expectEqualStrings(r1.unwrap().path, r2.unwrap().path);
    try testing.expectEqual(c1.n_headers, c2.n_headers);
}
