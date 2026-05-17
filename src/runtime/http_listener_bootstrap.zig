const std = @import("std");
const builtin = @import("builtin");

const posix = std.posix;

var shutdown_requested = std.atomic.Value(bool).init(false);
var handlers_installed = std.atomic.Value(bool).init(false);

pub const ListenerSource = enum {
    bound,
    inherited_fd,
};

pub const DrainController = struct {
    timeout_ms: u32,
    started_ms: ?i64 = null,

    pub fn observe(self: *DrainController) bool {
        if (!shutdownRequested()) return false;
        if (self.started_ms == null) self.started_ms = std.time.milliTimestamp();
        return true;
    }

    pub fn active(self: *const DrainController) bool {
        return self.started_ms != null;
    }

    pub fn expired(self: *const DrainController) bool {
        const started_ms = self.started_ms orelse return false;
        return std.time.milliTimestamp() - started_ms >= @as(i64, self.timeout_ms);
    }
};

pub const ListenerBootstrapConfig = struct {
    label: []const u8,
    bind_host: []const u8,
    port: u16,
    kernel_backlog: u31 = 128,
    listen_fd: ?posix.fd_t = null,
    /// Only applied when this process owns bind/listen directly.
    reuse_address: bool = true,
    /// Only applied when this process owns bind/listen directly.
    reuse_port: bool = false,
};

pub const BootstrappedListener = struct {
    server: std.net.Server,
    source: ListenerSource,
    kernel_backlog: u31,
    inherited_fd: ?posix.fd_t,
    reuse_address: bool,
    reuse_port: bool,
    display_addr: [128]u8,
    display_addr_len: usize,
    listening_open: bool = true,

    pub fn displayAddress(self: *const BootstrappedListener) []const u8 {
        return self.display_addr[0..self.display_addr_len];
    }

    pub fn publicFacing(self: *const BootstrappedListener) bool {
        return !isLoopbackAddress(self.server.listen_address);
    }

    pub fn close(self: *BootstrappedListener) void {
        if (!self.listening_open) return;
        self.server.stream.close();
        self.listening_open = false;
    }

    pub fn deinit(self: *BootstrappedListener) void {
        self.close();
        self.* = undefined;
    }
};

pub fn prepareForServe() void {
    shutdown_requested.store(false, .seq_cst);
    installGracefulShutdownHandlers();
}

fn handleShutdownSignal(_: c_int) callconv(.c) void {
    shutdown_requested.store(true, .seq_cst);
}

pub fn installGracefulShutdownHandlers() void {
    if (builtin.os.tag == .windows) return;
    if (handlers_installed.swap(true, .seq_cst)) return;

    const act = posix.Sigaction{
        .handler = .{ .handler = handleShutdownSignal },
        .mask = posix.sigemptyset(),
        .flags = 0,
    };
    posix.sigaction(posix.SIG.INT, &act, null);
    posix.sigaction(posix.SIG.TERM, &act, null);
}

pub fn shutdownRequested() bool {
    return shutdown_requested.load(.seq_cst);
}

pub fn defaultBindHost(bind_host: ?[]const u8, bind_all: bool) []const u8 {
    return bind_host orelse if (bind_all) "0.0.0.0" else "127.0.0.1";
}

pub fn chooseBindTarget(bind_host: ?[]const u8, bind_all: bool) []const u8 {
    return defaultBindHost(bind_host, bind_all);
}

pub fn bootstrap(config: ListenerBootstrapConfig) !BootstrappedListener {
    if (config.listen_fd) |fd| return bootstrapInherited(config, fd);
    return bootstrapBound(config);
}

pub fn openListener(
    log_prefix: []const u8,
    bind_host: ?[]const u8,
    bind_all: bool,
    port: u16,
) !BootstrappedListener {
    return bootstrap(.{
        .label = std.mem.trim(u8, log_prefix, "[]"),
        .bind_host = defaultBindHost(bind_host, bind_all),
        .port = port,
    });
}

pub fn acceptConnection(server: *std.net.Server) posix.AcceptError!std.net.Server.Connection {
    return server.accept();
}

pub fn parseBindAddress(label: []const u8, bind: []const u8, port: u16) !std.net.Address {
    return std.net.Address.parseIp(bind, port) catch |err| {
        std.debug.print(
            "[{s}] invalid --bind address '{s}' (expected IPv4/IPv6 literal)\n",
            .{ label, bind },
        );
        return err;
    };
}

fn bootstrapBound(config: ListenerBootstrapConfig) !BootstrappedListener {
    const address = try parseBindAddress(config.label, config.bind_host, config.port);
    const sock_flags = posix.SOCK.STREAM | posix.SOCK.CLOEXEC | posix.SOCK.NONBLOCK;
    const proto: u32 = if (address.any.family == posix.AF.UNIX) 0 else posix.IPPROTO.TCP;
    const fd = try posix.socket(address.any.family, sock_flags, proto);

    var server = std.net.Server{
        .listen_address = undefined,
        .stream = .{ .handle = fd },
    };
    errdefer server.stream.close();

    if (config.reuse_address) {
        try posix.setsockopt(
            fd,
            posix.SOL.SOCKET,
            posix.SO.REUSEADDR,
            &std.mem.toBytes(@as(c_int, 1)),
        );
    }
    if (config.reuse_port and @hasDecl(posix.SO, "REUSEPORT") and address.any.family != posix.AF.UNIX) {
        try posix.setsockopt(
            fd,
            posix.SOL.SOCKET,
            posix.SO.REUSEPORT,
            &std.mem.toBytes(@as(c_int, 1)),
        );
    }

    var socklen = address.getOsSockLen();
    try posix.bind(fd, &address.any, socklen);
    try posix.listen(fd, config.kernel_backlog);
    try posix.getsockname(fd, &server.listen_address.any, &socklen);

    return makeBootstrappedListener(server, .bound, config.kernel_backlog, null, config.reuse_address, config.reuse_port);
}

fn bootstrapInherited(config: ListenerBootstrapConfig, fd: posix.fd_t) !BootstrappedListener {
    try setCloseOnExec(fd);
    try setNonBlocking(fd);

    var server = std.net.Server{
        .listen_address = undefined,
        .stream = .{ .handle = fd },
    };
    var socklen: posix.socklen_t = @sizeOf(std.net.Address);
    try posix.getsockname(fd, &server.listen_address.any, &socklen);

    return makeBootstrappedListener(server, .inherited_fd, config.kernel_backlog, fd, config.reuse_address, config.reuse_port);
}

fn makeBootstrappedListener(
    server: std.net.Server,
    source: ListenerSource,
    kernel_backlog: u31,
    inherited_fd: ?posix.fd_t,
    reuse_address: bool,
    reuse_port: bool,
) BootstrappedListener {
    var out = BootstrappedListener{
        .server = server,
        .source = source,
        .kernel_backlog = kernel_backlog,
        .inherited_fd = inherited_fd,
        .reuse_address = reuse_address,
        .reuse_port = reuse_port,
        .display_addr = undefined,
        .display_addr_len = 0,
    };
    const rendered = std.fmt.bufPrint(&out.display_addr, "{f}", .{server.listen_address}) catch "unknown-listener";
    out.display_addr_len = rendered.len;
    return out;
}

fn setCloseOnExec(fd: posix.fd_t) !void {
    var fd_flags = try posix.fcntl(fd, posix.F.GETFD, 0);
    fd_flags |= posix.FD_CLOEXEC;
    _ = try posix.fcntl(fd, posix.F.SETFD, fd_flags);
}

fn setNonBlocking(fd: posix.fd_t) !void {
    var fl_flags = try posix.fcntl(fd, posix.F.GETFL, 0);
    fl_flags |= 1 << @bitOffsetOf(posix.O, "NONBLOCK");
    _ = try posix.fcntl(fd, posix.F.SETFL, fl_flags);
}

fn isLoopbackAddress(address: std.net.Address) bool {
    return switch (address.any.family) {
        posix.AF.INET => blk: {
            const bytes: *const [4]u8 = @ptrCast(&address.in.sa.addr);
            break :blk bytes[0] == 127;
        },
        posix.AF.INET6 => std.mem.eql(u8, address.in6.sa.addr[0..], &[_]u8{
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        }),
        else => false,
    };
}

test "chooseBindTarget prefers bind_host over bind_all" {
    try std.testing.expectEqualStrings("127.0.0.1", chooseBindTarget(null, false));
    try std.testing.expectEqualStrings("0.0.0.0", chooseBindTarget(null, true));
    try std.testing.expectEqualStrings("::1", chooseBindTarget("::1", true));
}

test "makeBootstrappedListener preserves declared socket policy" {
    const address = try std.net.Address.parseIp("127.0.0.1", 8080);
    const server = std.net.Server{
        .listen_address = address,
        .stream = .{ .handle = -1 },
    };

    const listener = makeBootstrappedListener(server, .bound, 256, null, false, true);
    try std.testing.expectEqual(ListenerSource.bound, listener.source);
    try std.testing.expectEqual(@as(u31, 256), listener.kernel_backlog);
    try std.testing.expect(!listener.reuse_address);
    try std.testing.expect(listener.reuse_port);
    try std.testing.expect(listener.listening_open);
}

test "loopback classification distinguishes public listeners" {
    const loopback4 = try std.net.Address.parseIp("127.0.0.1", 8080);
    const wildcard4 = try std.net.Address.parseIp("0.0.0.0", 8080);
    const loopback6 = try std.net.Address.parseIp("::1", 8080);
    const public6 = try std.net.Address.parseIp("::", 8080);

    try std.testing.expect(isLoopbackAddress(loopback4));
    try std.testing.expect(!isLoopbackAddress(wildcard4));
    try std.testing.expect(isLoopbackAddress(loopback6));
    try std.testing.expect(!isLoopbackAddress(public6));
}
