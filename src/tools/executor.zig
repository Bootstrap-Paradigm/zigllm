// executor.zig — In-process tool execution utility.
//
// Parses tool definitions from JSON, executes commands with argument
// substitution, captures stdout/stderr, supports timeout.
//
// Used by both agent mode (direct tool calls) and serve mode (when
// tool_calls are detected in model output).
//
// Tool definition format:
//   {"name": "calc", "description": "...", "exec": "python3 -c 'print({expression})'"}
//
// Argument substitution: {argname} in exec string is replaced with
// the value from the tool call's arguments JSON.

const std = @import("std");

pub const ToolDef = struct {
    name: []const u8,
    description: []const u8,
    exec_template: []const u8,
};

pub const ToolResult = struct {
    stdout: []const u8, // owned by caller (from alloc)
    stderr: []const u8, // owned by caller (from alloc)
    exit_code: u8,
    timed_out: bool,
};

pub const ToolSet = struct {
    tools: []ToolDef,
    alloc: std.mem.Allocator,
    // Backing buffer for all parsed strings
    backing: []u8,

    pub fn deinit(self: *ToolSet) void {
        self.alloc.free(self.tools);
        self.alloc.free(self.backing);
    }

    /// Find a tool by name.
    pub fn find(self: *const ToolSet, name: []const u8) ?*const ToolDef {
        for (self.tools) |*tool| {
            if (std.mem.eql(u8, tool.name, name)) return tool;
        }
        return null;
    }

    /// Format tool descriptions for inclusion in system prompt.
    /// Returns a string like:
    ///   Available tools:
    ///   - calculator: Evaluate math
    ///   - date: Get current date
    pub fn formatDescriptions(self: *const ToolSet, buf: []u8) []const u8 {
        var pos: usize = 0;
        const header = "Available tools:\n";
        if (pos + header.len <= buf.len) {
            @memcpy(buf[pos .. pos + header.len], header);
            pos += header.len;
        }
        for (self.tools) |tool| {
            // "- name: description\n"
            const dash = "- ";
            if (pos + dash.len <= buf.len) {
                @memcpy(buf[pos .. pos + dash.len], dash);
                pos += dash.len;
            }
            if (pos + tool.name.len <= buf.len) {
                @memcpy(buf[pos .. pos + tool.name.len], tool.name);
                pos += tool.name.len;
            }
            const colon = ": ";
            if (pos + colon.len <= buf.len) {
                @memcpy(buf[pos .. pos + colon.len], colon);
                pos += colon.len;
            }
            if (pos + tool.description.len <= buf.len) {
                @memcpy(buf[pos .. pos + tool.description.len], tool.description);
                pos += tool.description.len;
            }
            if (pos + 1 <= buf.len) {
                buf[pos] = '\n';
                pos += 1;
            }
        }
        const footer = "\nTo call a tool, use: <tool_call>{\"name\":\"tool_name\",\"arguments\":{...}}</tool_call>\n";
        if (pos + footer.len <= buf.len) {
            @memcpy(buf[pos .. pos + footer.len], footer);
            pos += footer.len;
        }
        return buf[0..pos];
    }
};

/// Parse tools.json content into a ToolSet.
///
/// Expected format:
/// {"tools":[{"name":"X","description":"Y","exec":"Z"}, ...]}
///
/// Uses simple hand-rolled parsing (no std.json dependency) to match
/// the project's existing style.
pub fn parseToolsJson(alloc: std.mem.Allocator, json: []const u8) !ToolSet {
    // Make a mutable copy for backing storage
    const backing = try alloc.dupe(u8, json);
    errdefer alloc.free(backing);

    // Count tools (count occurrences of "exec")
    var tool_count: usize = 0;
    {
        var pos: usize = 0;
        while (pos < json.len) {
            if (std.mem.indexOfPos(u8, json, pos, "\"exec\"")) |found| {
                tool_count += 1;
                pos = found + 6;
            } else break;
        }
    }

    if (tool_count == 0) return error.NoToolsFound;

    const tools = try alloc.alloc(ToolDef, tool_count);
    errdefer alloc.free(tools);

    // Parse each tool
    var idx: usize = 0;
    var scan_pos: usize = 0;
    while (idx < tool_count) : (idx += 1) {
        tools[idx] = .{
            .name = extractJsonStr(json, "\"name\"", &scan_pos) orelse "",
            .description = extractJsonStr(json, "\"description\"", &scan_pos) orelse "",
            .exec_template = extractJsonStr(json, "\"exec\"", &scan_pos) orelse "",
        };
    }

    return .{
        .tools = tools,
        .alloc = alloc,
        .backing = backing,
    };
}

/// Load and parse a tools.json file.
pub fn loadToolsFile(alloc: std.mem.Allocator, path: []const u8) !ToolSet {
    const file = std.fs.cwd().openFile(path, .{}) catch |err| {
        std.debug.print("[tools] Failed to open {s}: {}\n", .{ path, err });
        return error.ToolsFileNotFound;
    };
    defer file.close();

    const content = file.readToEndAlloc(alloc, 64 * 1024) catch return error.ToolsFileTooLarge;
    defer alloc.free(content);

    return parseToolsJson(alloc, content);
}

/// Execute a tool with the given arguments JSON.
///
/// Substitutes {argname} placeholders in the exec template with values
/// from the arguments JSON object.
///
/// Returns owned ToolResult (caller must free stdout/stderr).
pub fn executeTool(
    alloc: std.mem.Allocator,
    tool: *const ToolDef,
    args_json: []const u8,
    timeout_ms: u32,
) !ToolResult {
    // Build the command by substituting {key} placeholders
    var cmd_buf: [4096]u8 = undefined;
    const cmd = substituteArgs(tool.exec_template, args_json, &cmd_buf) catch {
        return .{
            .stdout = try alloc.dupe(u8, "ERROR: argument substitution failed"),
            .stderr = try alloc.dupe(u8, ""),
            .exit_code = 1,
            .timed_out = false,
        };
    };

    // Execute via /bin/sh -c "cmd"
    return executeCommand(alloc, cmd, timeout_ms);
}

/// Execute a shell command, capture stdout/stderr.
pub fn executeCommand(alloc: std.mem.Allocator, cmd: []const u8, timeout_ms: u32) !ToolResult {
    _ = timeout_ms; // TODO: implement timeout via timer thread

    const argv = [_][]const u8{ "/bin/sh", "-c", cmd };

    var child = std.process.Child.init(&argv, alloc);
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Pipe;

    child.spawn() catch {
        return .{
            .stdout = try alloc.dupe(u8, "ERROR: failed to spawn process"),
            .stderr = try alloc.dupe(u8, ""),
            .exit_code = 127,
            .timed_out = false,
        };
    };

    // Read stdout
    var stdout_buf: [8192]u8 = undefined;
    var stdout_len: usize = 0;
    if (child.stdout) |pipe| {
        while (stdout_len < stdout_buf.len) {
            const n = pipe.read(stdout_buf[stdout_len..]) catch break;
            if (n == 0) break;
            stdout_len += n;
        }
    }

    // Read stderr
    var stderr_buf: [4096]u8 = undefined;
    var stderr_len: usize = 0;
    if (child.stderr) |pipe| {
        while (stderr_len < stderr_buf.len) {
            const n = pipe.read(stderr_buf[stderr_len..]) catch break;
            if (n == 0) break;
            stderr_len += n;
        }
    }

    const term = child.wait() catch {
        return .{
            .stdout = try alloc.dupe(u8, stdout_buf[0..stdout_len]),
            .stderr = try alloc.dupe(u8, "ERROR: wait failed"),
            .exit_code = 1,
            .timed_out = false,
        };
    };

    const exit_code: u8 = switch (term) {
        .Exited => |code| code,
        else => 1,
    };

    return .{
        .stdout = try alloc.dupe(u8, stdout_buf[0..stdout_len]),
        .stderr = try alloc.dupe(u8, stderr_buf[0..stderr_len]),
        .exit_code = exit_code,
        .timed_out = false,
    };
}

/// Substitute {key} placeholders in template with values from args JSON.
fn substituteArgs(template: []const u8, args_json: []const u8, out: []u8) ![]const u8 {
    var pos: usize = 0;
    var out_pos: usize = 0;

    while (pos < template.len) {
        if (template[pos] == '{' and pos + 1 < template.len and template[pos + 1] != '{') {
            // Find closing brace
            const end = std.mem.indexOfPos(u8, template, pos + 1, "}") orelse {
                if (out_pos >= out.len) return error.BufferFull;
                out[out_pos] = template[pos];
                out_pos += 1;
                pos += 1;
                continue;
            };
            const key = template[pos + 1 .. end];

            // Look up key in args_json
            if (findArgValue(args_json, key)) |value| {
                if (out_pos + value.len > out.len) return error.BufferFull;
                @memcpy(out[out_pos .. out_pos + value.len], value);
                out_pos += value.len;
            } else {
                // No match, keep placeholder as-is
                const placeholder = template[pos .. end + 1];
                if (out_pos + placeholder.len > out.len) return error.BufferFull;
                @memcpy(out[out_pos .. out_pos + placeholder.len], placeholder);
                out_pos += placeholder.len;
            }
            pos = end + 1;
        } else {
            if (out_pos >= out.len) return error.BufferFull;
            out[out_pos] = template[pos];
            out_pos += 1;
            pos += 1;
        }
    }

    return out[0..out_pos];
}

/// Find the value for a key in a JSON object string.
/// Handles string values (unquoted) and number/bool values.
fn findArgValue(json: []const u8, key: []const u8) ?[]const u8 {
    // Build the search pattern: "key":
    var pattern: [256]u8 = undefined;
    if (key.len + 4 > pattern.len) return null;
    pattern[0] = '"';
    @memcpy(pattern[1 .. 1 + key.len], key);
    pattern[1 + key.len] = '"';
    const pat_len = key.len + 2;

    const key_pos = std.mem.indexOf(u8, json, pattern[0..pat_len]) orelse return null;
    var p = key_pos + pat_len;

    // Skip : and whitespace
    while (p < json.len and (json[p] == ':' or json[p] == ' ' or json[p] == '\t')) : (p += 1) {}
    if (p >= json.len) return null;

    if (json[p] == '"') {
        // String value — return unquoted
        p += 1;
        const start = p;
        while (p < json.len and json[p] != '"') : (p += 1) {}
        return json[start..p];
    } else {
        // Number or bool — read until , or } or whitespace
        const start = p;
        while (p < json.len and json[p] != ',' and json[p] != '}' and json[p] != ' ' and json[p] != '\n') : (p += 1) {}
        return json[start..p];
    }
}

/// Extract a JSON string value after a key, advancing scan_pos past it.
fn extractJsonStr(json: []const u8, key: []const u8, scan_pos: *usize) ?[]const u8 {
    const key_pos = std.mem.indexOfPos(u8, json, scan_pos.*, key) orelse return null;
    var p = key_pos + key.len;
    // Skip : and whitespace
    while (p < json.len and (json[p] == ':' or json[p] == ' ' or json[p] == '\t')) : (p += 1) {}
    if (p >= json.len or json[p] != '"') return null;
    p += 1;
    const start = p;
    while (p < json.len and json[p] != '"') : (p += 1) {}
    scan_pos.* = p + 1;
    return json[start..p];
}

/// Free a ToolResult's owned memory.
pub fn freeResult(alloc: std.mem.Allocator, result: *ToolResult) void {
    alloc.free(result.stdout);
    alloc.free(result.stderr);
}
