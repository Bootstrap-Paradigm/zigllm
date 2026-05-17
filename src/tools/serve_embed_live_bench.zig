const std = @import("std");

const BenchError = error{
    BadHttpResponse,
    HttpStatusUnexpected,
    ModelPathRequired,
    ZigllmBinaryRequired,
    ServerNotReady,
};

const SearchMode = enum {
    dense,
    hybrid,
};

const Opts = struct {
    zigllm_bin: []const u8,
    model_path: []const u8,
    host: []const u8,
    port: u16 = 18091,
    n_ctx: u32 = 4096,
    docs: u32 = 12,
    iters: u32 = 8,
    k: u32 = 3,
    startup_timeout_ms: u32 = 30_000,
    poll_interval_ms: u32 = 50,
    bench_root: []const u8,
    rag_root: []const u8,
    collection: []const u8,
    search_mode: SearchMode = .hybrid,
    embed_batch_inputs: u32 = 16,
    disk_thrash_mb: u32 = 256,
};

const HttpResponse = struct {
    status: u16,
    body: []u8,
    body_checksum: u64,
    alloc_bytes: u64 = 0,
    alloc_count: u64 = 0,
    resize_count: u64 = 0,
    free_count: u64 = 0,
};

const TimedResponse = struct {
    us: f64,
    response: HttpResponse,
};

const LatencyStats = struct {
    count: u32,
    avg_us: f64,
    min_us: f64,
    max_us: f64,
    body_checksum_xor: u64,
    body_bytes_total: usize,
    alloc_bytes_total: u64,
    alloc_bytes_max: u64,
    alloc_count_total: u64,
    resize_count_total: u64,
    free_count_total: u64,

    fn avgAllocBytes(self: LatencyStats) f64 {
        if (self.count == 0) return 0.0;
        return @as(f64, @floatFromInt(self.alloc_bytes_total)) / @as(f64, @floatFromInt(self.count));
    }
};

const ServerHandle = struct {
    child: std.process.Child,

    fn stop(self: *ServerHandle, alloc: std.mem.Allocator) void {
        _ = self.child.kill() catch {};
        _ = self.child.wait() catch {};
        if (self.child.stdout) |pipe| {
            const bytes = pipe.readToEndAlloc(alloc, 64 * 1024) catch null;
            if (bytes) |buf| alloc.free(buf);
        }
        if (self.child.stderr) |pipe| {
            const bytes = pipe.readToEndAlloc(alloc, 64 * 1024) catch null;
            if (bytes) |buf| alloc.free(buf);
        }
    }
};

fn stdoutWrite(comptime fmt: []const u8, args: anytype) void {
    const stdout = std.fs.File{ .handle = std.posix.STDOUT_FILENO };
    var buf: [4096]u8 = undefined;
    const line = std.fmt.bufPrint(&buf, fmt, args) catch "<overflow>\n";
    _ = stdout.write(line) catch {};
}

fn nowNs() i128 {
    return std.time.nanoTimestamp();
}

fn usSince(t0: i128) f64 {
    const dt = nowNs() - t0;
    return @as(f64, @floatFromInt(dt)) / 1_000.0;
}

fn parseU16Or(default_value: u16, text: []const u8) u16 {
    return std.fmt.parseInt(u16, text, 10) catch default_value;
}

fn parseU32Or(default_value: u32, text: []const u8) u32 {
    return std.fmt.parseInt(u32, text, 10) catch default_value;
}

fn searchModeLabel(mode: SearchMode) []const u8 {
    return switch (mode) {
        .dense => "dense",
        .hybrid => "hybrid",
    };
}

fn checksum64(bytes: []const u8) u64 {
    var hash: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        hash ^= b;
        hash *%= 0x100000001b3;
    }
    return hash;
}

fn fileExists(path: []const u8) bool {
    std.fs.cwd().access(path, .{}) catch return false;
    return true;
}

fn resolveDefaultZigllmBin(alloc: std.mem.Allocator) ![]u8 {
    const candidates = [_][]const u8{
        "./zig-out/bin/zigllm",
        "zig-out/bin/zigllm",
        "/Users/wangtz/projects/claude/research/iree/experiments/zigllm/zig-out/bin/zigllm",
    };
    for (candidates) |candidate| {
        if (fileExists(candidate)) return try alloc.dupe(u8, candidate);
    }
    return error.ZigllmBinaryRequired;
}

fn resolveDefaultModelPath(alloc: std.mem.Allocator) ![]u8 {
    const candidates = [_][]const u8{
        "/Users/wangtz/projects/claude/research/iree/models/gguf/bge-small-en-v1.5-f16.gguf",
        "/Users/wangtz/projects/claude/research/iree/models/gguf/bge-base-en-v1.5-f16.gguf",
        "/Users/wangtz/projects/claude/research/iree/models/gguf/nomic-embed-text-v1.5-f16.gguf",
        "../../models/gguf/bge-small-en-v1.5-f16.gguf",
        "../../models/gguf/bge-base-en-v1.5-f16.gguf",
        "../../models/gguf/nomic-embed-text-v1.5-f16.gguf",
        "models/gguf/bge-small-en-v1.5-f16.gguf",
    };
    for (candidates) |candidate| {
        if (fileExists(candidate)) return try alloc.dupe(u8, candidate);
    }
    return error.ModelPathRequired;
}

fn resolveDefaultBenchRoot(alloc: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(
        alloc,
        ".zig-cache/bench/serve-embed-live-bench-{d}",
        .{std.time.timestamp()},
    );
}

fn printHelp() void {
    stdoutWrite(
        \\serve-embed-live-bench - truthful live HTTP bench for serve-embed
        \\
        \\Measures today:
        \\  - /v1/embeddings live miss vs hit latency
        \\  - /v1/embeddings single-input vs batched-input latency on the real HTTP path
        \\  - /v1/rag/search warm-process nonresident open vs resident reuse
        \\  - fresh-process nonresident open and approximate disk-thrash residue
        \\
        \\What remains scaffolded:
        \\  - true OS-cold file-cache isolation for collection open
        \\  - exact countTokens-vs-forward split inside the live child process
        \\
        \\Usage:
        \\  zig build serve-embed-live-bench -- [options]
        \\  zig build serve-embed-live-bench-help
        \\
        \\Options:
        \\  --zigllm-bin PATH         Defaults to ./zig-out/bin/zigllm if present
        \\  --model PATH              Defaults to a discovered local embedding GGUF
        \\  --host HOST               Default: 127.0.0.1
        \\  --port PORT               Default: 18091
        \\  --n-ctx N                 Default: 4096
        \\  --docs N                  Default: 12
        \\  --iters N                 Default: 8
        \\  --k N                     Default: 3
        \\  --search-mode dense|hybrid  Default: hybrid
        \\  --startup-timeout-ms N    Default: 30000
        \\  --poll-interval-ms N      Default: 50
        \\  --bench-root DIR          Defaults to .zig-cache/bench/serve-embed-live-bench-<ts>
        \\  --rag-root DIR            Defaults to <bench-root>/rag
        \\  --collection NAME         Default: live-bench
        \\  --embed-batch-inputs N    Default: 16
        \\  --disk-thrash-mb N        Default: 256 (0 disables approximate disk-thrash reopen pass)
        \\
    , .{});
}

fn parseArgs(alloc: std.mem.Allocator) !Opts {
    var args = std.process.args();
    _ = args.next();

    var zigllm_bin_opt: ?[]u8 = null;
    var model_path_opt: ?[]u8 = null;
    var bench_root_opt: ?[]u8 = null;
    var rag_root_opt: ?[]u8 = null;
    var opts = Opts{
        .zigllm_bin = "",
        .model_path = "",
        .host = "",
        .bench_root = "",
        .rag_root = "",
        .collection = "",
    };

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printHelp();
            std.process.exit(0);
        } else if (std.mem.eql(u8, arg, "--zigllm-bin")) {
            const value = args.next() orelse return error.InvalidArgument;
            zigllm_bin_opt = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, arg, "--model")) {
            const value = args.next() orelse return error.InvalidArgument;
            model_path_opt = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, arg, "--host")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.host = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, arg, "--port")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.port = parseU16Or(opts.port, value);
        } else if (std.mem.eql(u8, arg, "--n-ctx")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.n_ctx = parseU32Or(opts.n_ctx, value);
        } else if (std.mem.eql(u8, arg, "--docs")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.docs = parseU32Or(opts.docs, value);
        } else if (std.mem.eql(u8, arg, "--iters")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.iters = parseU32Or(opts.iters, value);
        } else if (std.mem.eql(u8, arg, "--k")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.k = parseU32Or(opts.k, value);
        } else if (std.mem.eql(u8, arg, "--startup-timeout-ms")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.startup_timeout_ms = parseU32Or(opts.startup_timeout_ms, value);
        } else if (std.mem.eql(u8, arg, "--poll-interval-ms")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.poll_interval_ms = parseU32Or(opts.poll_interval_ms, value);
        } else if (std.mem.eql(u8, arg, "--bench-root")) {
            const value = args.next() orelse return error.InvalidArgument;
            bench_root_opt = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, arg, "--rag-root")) {
            const value = args.next() orelse return error.InvalidArgument;
            rag_root_opt = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, arg, "--collection")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.collection = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, arg, "--embed-batch-inputs")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.embed_batch_inputs = parseU32Or(opts.embed_batch_inputs, value);
        } else if (std.mem.eql(u8, arg, "--disk-thrash-mb")) {
            const value = args.next() orelse return error.InvalidArgument;
            opts.disk_thrash_mb = parseU32Or(opts.disk_thrash_mb, value);
        } else if (std.mem.eql(u8, arg, "--search-mode")) {
            const value = args.next() orelse return error.InvalidArgument;
            if (std.mem.eql(u8, value, "dense")) {
                opts.search_mode = .dense;
            } else if (std.mem.eql(u8, value, "hybrid")) {
                opts.search_mode = .hybrid;
            } else {
                return error.InvalidArgument;
            }
        } else {
            return error.InvalidArgument;
        }
    }

    opts.zigllm_bin = if (zigllm_bin_opt) |value| value else try resolveDefaultZigllmBin(alloc);
    opts.model_path = if (model_path_opt) |value| value else try resolveDefaultModelPath(alloc);
    opts.host = if (opts.host.len != 0) opts.host else try alloc.dupe(u8, "127.0.0.1");
    opts.bench_root = if (bench_root_opt) |value| value else try resolveDefaultBenchRoot(alloc);
    opts.rag_root = if (rag_root_opt) |value| value else try std.fs.path.join(alloc, &.{ opts.bench_root, "rag" });
    opts.collection = if (opts.collection.len != 0) opts.collection else try alloc.dupe(u8, "live-bench");
    return opts;
}

fn deinitOpts(alloc: std.mem.Allocator, opts: *const Opts) void {
    alloc.free(opts.zigllm_bin);
    alloc.free(opts.model_path);
    alloc.free(opts.host);
    alloc.free(opts.bench_root);
    alloc.free(opts.rag_root);
    alloc.free(opts.collection);
}

fn buildEmbeddingsBody(alloc: std.mem.Allocator, text: []const u8) ![]u8 {
    return std.fmt.allocPrint(
        alloc,
        "{{\"model\":\"serve-embed-live-bench\",\"input\":\"{s}\"}}",
        .{text},
    );
}

fn buildEmbeddingsBatchBody(
    alloc: std.mem.Allocator,
    texts: []const []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(alloc);
    var w = out.writer(alloc);
    try w.writeAll("{\"model\":\"serve-embed-live-bench\",\"input\":[");
    for (texts, 0..) |text, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("\"{s}\"", .{text});
    }
    try w.writeAll("]}");
    return out.toOwnedSlice(alloc);
}

fn buildSearchBody(
    alloc: std.mem.Allocator,
    collection: []const u8,
    query: []const u8,
    k: u32,
    mode: SearchMode,
) ![]u8 {
    return std.fmt.allocPrint(
        alloc,
        "{{\"collection\":\"{s}\",\"query\":\"{s}\",\"k\":{d},\"mode\":\"{s}\"}}",
        .{ collection, query, k, searchModeLabel(mode) },
    );
}

fn allocDerivedCollectionName(
    alloc: std.mem.Allocator,
    base: []const u8,
    suffix: []const u8,
) ![]u8 {
    return std.fmt.allocPrint(alloc, "{s}-{s}", .{ base, suffix });
}

fn syntheticDocText(
    alloc: std.mem.Allocator,
    idx: u32,
) ![]u8 {
    const topic = switch (idx % 4) {
        0 => "vector retrieval uses cache aware batches and compact embeddings",
        1 => "resident collection registry should keep hot search state inside the live embed worker",
        2 => "serve embed hot path should keep request overhead honest and visible",
        else => "hybrid search combines dense semantics with sparse lexical anchors",
    };
    return std.fmt.allocPrint(
        alloc,
        "doc {d} {s} token group {d} lane {d}",
        .{ idx, topic, idx % 7, idx % 3 },
    );
}

fn buildIngestBody(
    alloc: std.mem.Allocator,
    collection: []const u8,
    docs: u32,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(alloc);
    var w = out.writer(alloc);
    try w.print("{{\"collection\":\"{s}\",\"docs\":[", .{collection});
    var i: u32 = 0;
    while (i < docs) : (i += 1) {
        if (i > 0) try w.writeAll(",");
        const text = try syntheticDocText(alloc, i);
        defer alloc.free(text);
        try w.print("{{\"id\":\"doc-{d}\",\"text\":\"{s}\"}}", .{ i, text });
    }
    try w.writeAll("],\"chunk\":{\"bytes\":4096,\"overlap\":0}}");
    return out.toOwnedSlice(alloc);
}

fn startServer(alloc: std.mem.Allocator, opts: Opts) !ServerHandle {
    try std.fs.cwd().makePath(opts.rag_root);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(alloc);
    var port_buf: [16]u8 = undefined;
    var n_ctx_buf: [32]u8 = undefined;
    const port_text = try std.fmt.bufPrint(&port_buf, "{d}", .{opts.port});
    const n_ctx_text = try std.fmt.bufPrint(&n_ctx_buf, "{d}", .{opts.n_ctx});
    try argv.append(alloc, opts.zigllm_bin);
    try argv.append(alloc, "serve-embed");
    try argv.append(alloc, "--model");
    try argv.append(alloc, opts.model_path);
    try argv.append(alloc, "--port");
    try argv.append(alloc, port_text);
    try argv.append(alloc, "--n-ctx");
    try argv.append(alloc, n_ctx_text);
    try argv.append(alloc, "--rag-root");
    try argv.append(alloc, opts.rag_root);

    var child = std.process.Child.init(argv.items, alloc);
    child.cwd = ".";
    child.stdin_behavior = .Ignore;
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Pipe;
    try child.spawn();
    try child.waitForSpawn();
    return .{ .child = child };
}

fn waitUntilReady(alloc: std.mem.Allocator, opts: Opts) !f64 {
    const t0 = nowNs();
    while (usSince(t0) < @as(f64, @floatFromInt(opts.startup_timeout_ms)) * 1000.0) {
        const ready_resp = httpRequest(
            alloc,
            opts.host,
            opts.port,
            "GET",
            "/v1/rag/stats?collection=__bench_boot__",
            null,
            null,
        ) catch {
            std.Thread.sleep(@as(u64, opts.poll_interval_ms) * std.time.ns_per_ms);
            continue;
        };
        defer alloc.free(ready_resp.body);
        return usSince(t0) / 1000.0;
    }
    return error.ServerNotReady;
}

fn parseStatusCode(raw: []const u8) !u16 {
    const line_end = std.mem.indexOf(u8, raw, "\r\n") orelse return error.BadHttpResponse;
    const status_line = raw[0..line_end];
    const sp1 = std.mem.indexOfScalar(u8, status_line, ' ') orelse return error.BadHttpResponse;
    const sp2 = std.mem.indexOfScalarPos(u8, status_line, sp1 + 1, ' ') orelse status_line.len;
    return std.fmt.parseInt(u16, status_line[sp1 + 1 .. sp2], 10) catch error.BadHttpResponse;
}

fn parseHeaderU64(headers: []const u8, name: []const u8) ?u64 {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, name)) continue;
        const value = std.mem.trim(u8, line[name.len..], " ");
        return std.fmt.parseInt(u64, value, 10) catch null;
    }
    return null;
}

fn httpRequest(
    alloc: std.mem.Allocator,
    host: []const u8,
    port: u16,
    method: []const u8,
    path: []const u8,
    content_type: ?[]const u8,
    body_opt: ?[]const u8,
) !HttpResponse {
    var stream = try std.net.tcpConnectToHost(alloc, host, port);
    defer stream.close();

    var request_buf: std.ArrayList(u8) = .empty;
    defer request_buf.deinit(alloc);
    var w = request_buf.writer(alloc);

    const body = body_opt orelse "";
    try w.print("{s} {s} HTTP/1.1\r\nHost: {s}:{d}\r\nConnection: close\r\n", .{ method, path, host, port });
    if (body.len > 0) {
        try w.print("Content-Type: {s}\r\nContent-Length: {d}\r\n", .{ content_type orelse "application/json", body.len });
    }
    try w.writeAll("\r\n");
    if (body.len > 0) try w.writeAll(body);

    try stream.writeAll(request_buf.items);

    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(alloc);
    var read_buf: [8192]u8 = undefined;
    while (true) {
        const n = stream.read(&read_buf) catch |err| switch (err) {
            error.ConnectionResetByPeer => break,
            else => return err,
        };
        if (n == 0) break;
        try raw.appendSlice(alloc, read_buf[0..n]);
    }

    const body_sep = std.mem.indexOf(u8, raw.items, "\r\n\r\n") orelse return error.BadHttpResponse;
    const header_bytes = raw.items[0..body_sep];
    const body_bytes = try alloc.dupe(u8, raw.items[body_sep + 4 ..]);
    return .{
        .status = try parseStatusCode(header_bytes),
        .body = body_bytes,
        .body_checksum = checksum64(body_bytes),
        .alloc_bytes = parseHeaderU64(header_bytes, "X-ZigLLM-Alloc-Bytes:") orelse 0,
        .alloc_count = parseHeaderU64(header_bytes, "X-ZigLLM-Alloc-Count:") orelse 0,
        .resize_count = parseHeaderU64(header_bytes, "X-ZigLLM-Resize-Count:") orelse 0,
        .free_count = parseHeaderU64(header_bytes, "X-ZigLLM-Free-Count:") orelse 0,
    };
}

fn timedHttpRequest(
    alloc: std.mem.Allocator,
    host: []const u8,
    port: u16,
    method: []const u8,
    path: []const u8,
    content_type: ?[]const u8,
    body_opt: ?[]const u8,
) !TimedResponse {
    const t0 = nowNs();
    const response = try httpRequest(alloc, host, port, method, path, content_type, body_opt);
    return .{
        .us = usSince(t0),
        .response = response,
    };
}

fn ensureStatus(status: u16, expected: u16) !void {
    if (status != expected) return error.HttpStatusUnexpected;
}

fn summarizeLatencies(
    alloc: std.mem.Allocator,
    samples: []const TimedResponse,
) !LatencyStats {
    _ = alloc;
    if (samples.len == 0) {
        return .{
            .count = 0,
            .avg_us = 0,
            .min_us = 0,
            .max_us = 0,
            .body_checksum_xor = 0,
            .body_bytes_total = 0,
            .alloc_bytes_total = 0,
            .alloc_bytes_max = 0,
            .alloc_count_total = 0,
            .resize_count_total = 0,
            .free_count_total = 0,
        };
    }

    var total: f64 = 0;
    var min_us = samples[0].us;
    var max_us = samples[0].us;
    var checksum_xor: u64 = 0;
    var body_bytes_total: usize = 0;
    var alloc_bytes_total: u64 = 0;
    var alloc_bytes_max: u64 = 0;
    var alloc_count_total: u64 = 0;
    var resize_count_total: u64 = 0;
    var free_count_total: u64 = 0;
    for (samples) |sample| {
        total += sample.us;
        min_us = @min(min_us, sample.us);
        max_us = @max(max_us, sample.us);
        checksum_xor ^= sample.response.body_checksum;
        body_bytes_total += sample.response.body.len;
        alloc_bytes_total += sample.response.alloc_bytes;
        alloc_bytes_max = @max(alloc_bytes_max, sample.response.alloc_bytes);
        alloc_count_total += sample.response.alloc_count;
        resize_count_total += sample.response.resize_count;
        free_count_total += sample.response.free_count;
    }
    return .{
        .count = @intCast(samples.len),
        .avg_us = total / @as(f64, @floatFromInt(samples.len)),
        .min_us = min_us,
        .max_us = max_us,
        .body_checksum_xor = checksum_xor,
        .body_bytes_total = body_bytes_total,
        .alloc_bytes_total = alloc_bytes_total,
        .alloc_bytes_max = alloc_bytes_max,
        .alloc_count_total = alloc_count_total,
        .resize_count_total = resize_count_total,
        .free_count_total = free_count_total,
    };
}

fn runEmbeddingsSeries(
    alloc: std.mem.Allocator,
    opts: Opts,
    repeated_text: ?[]const u8,
) !LatencyStats {
    const count: usize = @intCast(opts.iters);
    const samples = try alloc.alloc(TimedResponse, count);
    defer {
        for (samples[0..count]) |sample| alloc.free(sample.response.body);
        alloc.free(samples);
    }

    var i: usize = 0;
    while (i < count) : (i += 1) {
        const text = if (repeated_text) |fixed|
            try alloc.dupe(u8, fixed)
        else
            try std.fmt.allocPrint(
                alloc,
                "live miss query {d} registry probe cache breaker {d}",
                .{ i, i * 17 + 3 },
            );
        defer alloc.free(text);

        const body = try buildEmbeddingsBody(alloc, text);
        defer alloc.free(body);

        samples[i] = try timedHttpRequest(
            alloc,
            opts.host,
            opts.port,
            "POST",
            "/v1/embeddings",
            "application/json",
            body,
        );
        try ensureStatus(samples[i].response.status, 200);
    }

    return summarizeLatencies(alloc, samples);
}

const EmbeddingRequestStats = struct {
    request: LatencyStats,
    inputs_per_request: u32,

    fn avgUsPerInput(self: EmbeddingRequestStats) f64 {
        return self.request.avg_us / @as(f64, @floatFromInt(self.inputs_per_request));
    }
};

fn runEmbeddingsBatchSeries(
    alloc: std.mem.Allocator,
    opts: Opts,
    inputs_per_request: u32,
    repeated_prefix: ?[]const u8,
) !EmbeddingRequestStats {
    const count: usize = @intCast(opts.iters);
    const samples = try alloc.alloc(TimedResponse, count);
    defer {
        for (samples[0..count]) |sample| alloc.free(sample.response.body);
        alloc.free(samples);
    }

    const text_count: usize = @intCast(inputs_per_request);
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const texts = try alloc.alloc([]const u8, text_count);
        defer {
            for (texts) |text| alloc.free(text);
            alloc.free(texts);
        }

        for (0..text_count) |j| {
            texts[j] = if (repeated_prefix) |prefix|
                try std.fmt.allocPrint(
                    alloc,
                    "{s} batch slot {d}",
                    .{ prefix, j },
                )
            else
                try std.fmt.allocPrint(
                    alloc,
                    "live miss batch request {d} slot {d} cache breaker {d}",
                    .{ i, j, i * 31 + j * 7 + 5 },
                );
        }

        const body = try buildEmbeddingsBatchBody(alloc, texts);
        defer alloc.free(body);
        samples[i] = try timedHttpRequest(
            alloc,
            opts.host,
            opts.port,
            "POST",
            "/v1/embeddings",
            "application/json",
            body,
        );
        try ensureStatus(samples[i].response.status, 200);
    }

    return .{
        .request = try summarizeLatencies(alloc, samples),
        .inputs_per_request = inputs_per_request,
    };
}

fn prewarmEmbeddingQuery(
    alloc: std.mem.Allocator,
    opts: Opts,
    query: []const u8,
) !void {
    const body = try buildEmbeddingsBody(alloc, query);
    defer alloc.free(body);
    const response = try httpRequest(
        alloc,
        opts.host,
        opts.port,
        "POST",
        "/v1/embeddings",
        "application/json",
        body,
    );
    defer alloc.free(response.body);
    try ensureStatus(response.status, 200);
}

fn prewarmEmbeddingBatch(
    alloc: std.mem.Allocator,
    opts: Opts,
    prefix: []const u8,
    inputs_per_request: u32,
) !void {
    const text_count: usize = @intCast(inputs_per_request);
    const texts = try alloc.alloc([]const u8, text_count);
    defer {
        for (texts) |text| alloc.free(text);
        alloc.free(texts);
    }

    for (0..text_count) |i| {
        texts[i] = try std.fmt.allocPrint(
            alloc,
            "{s} batch slot {d}",
            .{ prefix, i },
        );
    }

    const body = try buildEmbeddingsBatchBody(alloc, texts);
    defer alloc.free(body);
    const response = try httpRequest(
        alloc,
        opts.host,
        opts.port,
        "POST",
        "/v1/embeddings",
        "application/json",
        body,
    );
    defer alloc.free(response.body);
    try ensureStatus(response.status, 200);
}

fn runWarmProcessReopenSeries(
    alloc: std.mem.Allocator,
    opts: Opts,
    collection: []const u8,
    query: []const u8,
) !struct {
    first_us: f64,
    first_checksum: u64,
    warm_reopen: LatencyStats,
} {
    try prewarmEmbeddingQuery(alloc, opts, query);

    const body = try buildSearchBody(alloc, collection, query, opts.k, opts.search_mode);
    defer alloc.free(body);

    const first = try timedHttpRequest(
        alloc,
        opts.host,
        opts.port,
        "POST",
        "/v1/rag/search",
        "application/json",
        body,
    );
    defer alloc.free(first.response.body);
    try ensureStatus(first.response.status, 200);

    const count: usize = @intCast(opts.iters);
    const warm_samples = try alloc.alloc(TimedResponse, count);
    defer {
        for (warm_samples[0..count]) |sample| alloc.free(sample.response.body);
        alloc.free(warm_samples);
    }

    var i: usize = 0;
    while (i < count) : (i += 1) {
        warm_samples[i] = try timedHttpRequest(
            alloc,
            opts.host,
            opts.port,
            "POST",
            "/v1/rag/search",
            "application/json",
            body,
        );
        try ensureStatus(warm_samples[i].response.status, 200);
    }

    return .{
        .first_us = first.us,
        .first_checksum = first.response.body_checksum,
        .warm_reopen = try summarizeLatencies(alloc, warm_samples),
    };
}

fn ensureDiskThrashFile(
    alloc: std.mem.Allocator,
    opts: Opts,
) ![]u8 {
    const path = try std.fs.path.join(alloc, &.{ opts.bench_root, "disk-thrash.bin" });
    errdefer alloc.free(path);

    try std.fs.cwd().makePath(opts.bench_root);
    const target_bytes: usize = @as(usize, opts.disk_thrash_mb) * 1024 * 1024;
    const existed = if (std.fs.cwd().statFile(path)) |stat|
        stat.size == target_bytes
    else |_|
        false;
    if (existed) return path;

    var file = try std.fs.cwd().createFile(path, .{ .read = true, .truncate = true });
    defer file.close();
    var block = try alloc.alloc(u8, 1024 * 1024);
    defer alloc.free(block);
    for (block, 0..) |*byte, idx| byte.* = @intCast(idx % 251);

    var remaining = target_bytes;
    while (remaining > 0) {
        const take = @min(remaining, block.len);
        try file.writeAll(block[0..take]);
        remaining -= take;
    }
    return path;
}

fn thrashDiskWorkingSet(
    alloc: std.mem.Allocator,
    path: []const u8,
) !u64 {
    var file = try std.fs.cwd().openFile(path, .{});
    defer file.close();
    var buf = try alloc.alloc(u8, 1024 * 1024);
    defer alloc.free(buf);
    var checksum: u64 = 0;
    while (true) {
        const n = try file.read(buf);
        if (n == 0) break;
        checksum ^= checksum64(buf[0..n]);
    }
    return checksum;
}

fn runDiskThrashReopenSeries(
    alloc: std.mem.Allocator,
    opts: Opts,
    collection: []const u8,
    query: []const u8,
) !?TimedResponse {
    if (opts.disk_thrash_mb == 0) return null;
    const thrash_path = try ensureDiskThrashFile(alloc, opts);
    defer alloc.free(thrash_path);

    try prewarmEmbeddingQuery(alloc, opts, query);
    const body = try buildSearchBody(alloc, collection, query, opts.k, opts.search_mode);
    defer alloc.free(body);

    _ = try thrashDiskWorkingSet(alloc, thrash_path);
    const sample = try timedHttpRequest(
        alloc,
        opts.host,
        opts.port,
        "POST",
        "/v1/rag/search",
        "application/json",
        body,
    );
    try ensureStatus(sample.response.status, 200);
    return sample;
}

fn runFreshProcessReopenSearch(
    alloc: std.mem.Allocator,
    opts: Opts,
    collection: []const u8,
    query: []const u8,
) !TimedResponse {
    try prewarmEmbeddingQuery(alloc, opts, query);
    const body = try buildSearchBody(alloc, collection, query, opts.k, opts.search_mode);
    defer alloc.free(body);
    return timedHttpRequest(
        alloc,
        opts.host,
        opts.port,
        "POST",
        "/v1/rag/search",
        "application/json",
        body,
    );
}

fn ingestNamedCollection(
    alloc: std.mem.Allocator,
    opts: Opts,
    collection: []const u8,
) !TimedResponse {
    const body = try buildIngestBody(alloc, collection, opts.docs);
    defer alloc.free(body);
    return timedHttpRequest(
        alloc,
        opts.host,
        opts.port,
        "POST",
        "/v1/rag/ingest",
        "application/json",
        body,
    );
}

fn ingestCollection(alloc: std.mem.Allocator, opts: Opts) !TimedResponse {
    return ingestNamedCollection(alloc, opts, opts.collection);
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const opts = parseArgs(alloc) catch |err| switch (err) {
        error.InvalidArgument => {
            printHelp();
            return err;
        },
        else => return err,
    };
    defer deinitOpts(alloc, &opts);
    const secondary_collection = try allocDerivedCollectionName(alloc, opts.collection, "secondary");
    defer alloc.free(secondary_collection);

    stdoutWrite(
        "[serve-embed-live-bench.truth] measured=http live path only: request parse + dense hygiene + scheduler/cache + provider shell + resident collection registry + response alloc witness\n",
        .{},
    );
    stdoutWrite(
        "[serve-embed-live-bench.truth] X-ZigLLM-Alloc-* measures request-shell residue only; zero on this witness does not yet prove store-owned VectorStore/BM25 scratch closure\n",
        .{},
    );
    stdoutWrite(
        "[serve-embed-live-bench.truth] current serve_embed keeps collections resident after first open; same-process repeated search should hit resident VectorStore state instead of reopening\n",
        .{},
    );
    stdoutWrite(
        "[serve-embed-live-bench.truth] scaffolded=true privileged OS-cold file-cache isolation and exact live countTokens-vs-forward split inside the child process\n",
        .{},
    );
    stdoutWrite(
        "[serve-embed-live-bench.config] zigllm_bin={s} model={s} bench_root={s} rag_root={s} collection={s} docs={d} iters={d} search_mode={s} embed_batch_inputs={d} disk_thrash_mb={d}\n",
        .{ opts.zigllm_bin, opts.model_path, opts.bench_root, opts.rag_root, opts.collection, opts.docs, opts.iters, searchModeLabel(opts.search_mode), opts.embed_batch_inputs, opts.disk_thrash_mb },
    );

    {
        var bootstrap = try startServer(alloc, opts);
        defer bootstrap.stop(alloc);

        const ready_ms = try waitUntilReady(alloc, opts);
        stdoutWrite(
            "[serve-embed-live-bench.startup] ready_ms={d:.2}\n",
            .{ready_ms},
        );

        const ingest = try ingestCollection(alloc, opts);
        defer alloc.free(ingest.response.body);
        try ensureStatus(ingest.response.status, 200);
        stdoutWrite(
            "[serve-embed-live-bench.ingest] us={d:.2} status={d} checksum={x} body_bytes={d}\n",
            .{ ingest.us, ingest.response.status, ingest.response.body_checksum, ingest.response.body.len },
        );
        const secondary_ingest = try ingestNamedCollection(alloc, opts, secondary_collection);
        defer alloc.free(secondary_ingest.response.body);
        try ensureStatus(secondary_ingest.response.status, 200);
        stdoutWrite(
            "[serve-embed-live-bench.ingest.secondary] collection={s} us={d:.2} status={d} checksum={x} body_bytes={d}\n",
            .{ secondary_collection, secondary_ingest.us, secondary_ingest.response.status, secondary_ingest.response.body_checksum, secondary_ingest.response.body.len },
        );

        const miss_stats = try runEmbeddingsSeries(alloc, opts, null);
        const hit_query = "serve embed query cache warm";
        try prewarmEmbeddingQuery(alloc, opts, hit_query);
        const hit_stats = try runEmbeddingsSeries(alloc, opts, hit_query);
        const batch_hit_prefix = "serve embed batch cache warm";
        try prewarmEmbeddingBatch(alloc, opts, batch_hit_prefix, opts.embed_batch_inputs);
        const batch_miss_stats = try runEmbeddingsBatchSeries(alloc, opts, opts.embed_batch_inputs, null);
        const batch_hit_stats = try runEmbeddingsBatchSeries(alloc, opts, opts.embed_batch_inputs, batch_hit_prefix);
        stdoutWrite(
            "[serve-embed-live-bench.embed.single.miss] count={d} avg_us={d:.2} min_us={d:.2} max_us={d:.2} checksum={x} body_bytes_total={d} alloc_avg_bytes={d:.1} alloc_max_bytes={d} alloc_calls_total={d}\n",
            .{ miss_stats.count, miss_stats.avg_us, miss_stats.min_us, miss_stats.max_us, miss_stats.body_checksum_xor, miss_stats.body_bytes_total, miss_stats.avgAllocBytes(), miss_stats.alloc_bytes_max, miss_stats.alloc_count_total },
        );
        stdoutWrite(
            "[serve-embed-live-bench.embed.single.hit] count={d} avg_us={d:.2} min_us={d:.2} max_us={d:.2} checksum={x} body_bytes_total={d} alloc_avg_bytes={d:.1} alloc_max_bytes={d} alloc_calls_total={d}\n",
            .{ hit_stats.count, hit_stats.avg_us, hit_stats.min_us, hit_stats.max_us, hit_stats.body_checksum_xor, hit_stats.body_bytes_total, hit_stats.avgAllocBytes(), hit_stats.alloc_bytes_max, hit_stats.alloc_count_total },
        );
        stdoutWrite(
            "[serve-embed-live-bench.embed.single.delta] miss_minus_hit_us={d:.2} miss_over_hit_x={d:.2} miss_minus_hit_alloc_avg_bytes={d:.1}\n",
            .{
                miss_stats.avg_us - hit_stats.avg_us,
                if (hit_stats.avg_us > 0) miss_stats.avg_us / hit_stats.avg_us else 0.0,
                miss_stats.avgAllocBytes() - hit_stats.avgAllocBytes(),
            },
        );
        stdoutWrite(
            "[serve-embed-live-bench.embed.batch.miss] requests={d} inputs_per_request={d} avg_request_us={d:.2} avg_input_us={d:.2} min_request_us={d:.2} max_request_us={d:.2} checksum={x} body_bytes_total={d} alloc_avg_bytes={d:.1} alloc_max_bytes={d} alloc_calls_total={d}\n",
            .{
                batch_miss_stats.request.count,
                batch_miss_stats.inputs_per_request,
                batch_miss_stats.request.avg_us,
                batch_miss_stats.avgUsPerInput(),
                batch_miss_stats.request.min_us,
                batch_miss_stats.request.max_us,
                batch_miss_stats.request.body_checksum_xor,
                batch_miss_stats.request.body_bytes_total,
                batch_miss_stats.request.avgAllocBytes(),
                batch_miss_stats.request.alloc_bytes_max,
                batch_miss_stats.request.alloc_count_total,
            },
        );
        stdoutWrite(
            "[serve-embed-live-bench.embed.batch.hit] requests={d} inputs_per_request={d} avg_request_us={d:.2} avg_input_us={d:.2} min_request_us={d:.2} max_request_us={d:.2} checksum={x} body_bytes_total={d} alloc_avg_bytes={d:.1} alloc_max_bytes={d} alloc_calls_total={d}\n",
            .{
                batch_hit_stats.request.count,
                batch_hit_stats.inputs_per_request,
                batch_hit_stats.request.avg_us,
                batch_hit_stats.avgUsPerInput(),
                batch_hit_stats.request.min_us,
                batch_hit_stats.request.max_us,
                batch_hit_stats.request.body_checksum_xor,
                batch_hit_stats.request.body_bytes_total,
                batch_hit_stats.request.avgAllocBytes(),
                batch_hit_stats.request.alloc_bytes_max,
                batch_hit_stats.request.alloc_count_total,
            },
        );
        stdoutWrite(
            "[serve-embed-live-bench.embed.batch.delta] miss_minus_hit_request_us={d:.2} miss_over_hit_request_x={d:.2} per_input_speedup_vs_single_miss={d:.2}x per_input_speedup_vs_single_hit={d:.2}x miss_minus_hit_alloc_avg_bytes={d:.1}\n",
            .{
                batch_miss_stats.request.avg_us - batch_hit_stats.request.avg_us,
                if (batch_hit_stats.request.avg_us > 0) batch_miss_stats.request.avg_us / batch_hit_stats.request.avg_us else 0.0,
                if (batch_miss_stats.avgUsPerInput() > 0) miss_stats.avg_us / batch_miss_stats.avgUsPerInput() else 0.0,
                if (batch_hit_stats.avgUsPerInput() > 0) hit_stats.avg_us / batch_hit_stats.avgUsPerInput() else 0.0,
                batch_miss_stats.request.avgAllocBytes() - batch_hit_stats.request.avgAllocBytes(),
            },
        );
    }

    {
        var reopen_server = try startServer(alloc, opts);
        defer reopen_server.stop(alloc);
        _ = try waitUntilReady(alloc, opts);

        const registry_query = "serve embed resident registry warm";
        const reopen = try runWarmProcessReopenSeries(alloc, opts, opts.collection, registry_query);
        stdoutWrite(
            "[serve-embed-live-bench.registry.{s}] warm_process_nonresident_us={d:.2} resident_avg_us={d:.2} resident_min_us={d:.2} resident_max_us={d:.2} delta_us={d:.2} nonresident_over_resident_x={d:.2} first_checksum={x} resident_checksum={x} resident_alloc_avg_bytes={d:.1}\n",
            .{
                searchModeLabel(opts.search_mode),
                reopen.first_us,
                reopen.warm_reopen.avg_us,
                reopen.warm_reopen.min_us,
                reopen.warm_reopen.max_us,
                reopen.first_us - reopen.warm_reopen.avg_us,
                if (reopen.warm_reopen.avg_us > 0) reopen.first_us / reopen.warm_reopen.avg_us else 0.0,
                reopen.first_checksum,
                reopen.warm_reopen.body_checksum_xor,
                reopen.warm_reopen.avgAllocBytes(),
            },
        );

        if (try runDiskThrashReopenSeries(alloc, opts, secondary_collection, registry_query)) |thrash| {
            defer alloc.free(thrash.response.body);
            stdoutWrite(
                "[serve-embed-live-bench.registry-disk-thrash.{s}] collection={s} warm_process_nonresident_us={d:.2} checksum={x} nonresident_over_resident_x={d:.2} alloc_bytes={d} alloc_count={d}\n",
                .{
                    searchModeLabel(opts.search_mode),
                    secondary_collection,
                    thrash.us,
                    thrash.response.body_checksum,
                    if (reopen.warm_reopen.avg_us > 0) thrash.us / reopen.warm_reopen.avg_us else 0.0,
                    thrash.response.alloc_bytes,
                    thrash.response.alloc_count,
                },
            );
        }
    }

    {
        var fresh_server = try startServer(alloc, opts);
        defer fresh_server.stop(alloc);
        _ = try waitUntilReady(alloc, opts);

        const registry_query = "serve embed resident registry warm";
        const fresh = try runFreshProcessReopenSearch(
            alloc,
            opts,
            opts.collection,
            registry_query,
        );
        defer alloc.free(fresh.response.body);
        try ensureStatus(fresh.response.status, 200);
        stdoutWrite(
            "[serve-embed-live-bench.registry-process-fresh.{s}] nonresident_us={d:.2} checksum={x} alloc_bytes={d} alloc_count={d}\n",
            .{
                searchModeLabel(opts.search_mode),
                fresh.us,
                fresh.response.body_checksum,
                fresh.response.alloc_bytes,
                fresh.response.alloc_count,
            },
        );
    }
}
