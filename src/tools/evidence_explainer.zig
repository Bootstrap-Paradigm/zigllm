const std = @import("std");
const json = std.json;

const Explanation = struct {
    kind: []const u8,
    closure_level: []const u8,
    summary: []const u8,
    next_action: []const u8,
    guidance: []const []const u8,

    fn deinit(self: Explanation, alloc: std.mem.Allocator) void {
        alloc.free(self.summary);
        for (self.guidance) |item| alloc.free(item);
        alloc.free(self.guidance);
    }
};

fn printHelp() void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    stdout.print(
        \\evidence-explainer - deterministic explanation renderer for evidence objects
        \\
        \\Usage:
        \\  evidence-explainer --input <frontier_packet.json|runner_ticket.json> [--json]
        \\
        \\Purpose:
        \\  Render one grounded explanation from typed evidence before any embedded
        \\  LLM or sidecar wording layer is introduced.
        \\
    , .{}) catch {};
}

fn getField(obj: json.ObjectMap, key: []const u8) !json.Value {
    return obj.get(key) orelse error.MissingField;
}

fn getString(obj: json.ObjectMap, key: []const u8) ![]const u8 {
    const value = try getField(obj, key);
    return switch (value) {
        .string => |s| s,
        else => error.ExpectedString,
    };
}

fn getBool(obj: json.ObjectMap, key: []const u8) !bool {
    const value = try getField(obj, key);
    return switch (value) {
        .bool => |b| b,
        else => error.ExpectedBool,
    };
}

fn getObject(obj: json.ObjectMap, key: []const u8) !json.ObjectMap {
    const value = try getField(obj, key);
    return switch (value) {
        .object => |o| o,
        else => error.ExpectedObject,
    };
}

fn buildPacketExplanation(
    alloc: std.mem.Allocator,
    root: json.ObjectMap,
) !Explanation {
    const route = try getObject(root, "route");
    const lane = try getString(route, "lane");
    const kind = try getString(route, "kind");
    const route_next = try getString(route, "next_action");

    const gate = try getObject(root, "gate");
    const gate_level = try getString(gate, "level");
    const gate_reason = try getString(gate, "reason");

    const contract = try getObject(root, "execution_contract");
    const admitted = try getBool(contract, "admitted");
    const admitted_mode = try getString(contract, "admitted_mode");
    const recommended_runner = try getString(contract, "recommended_runner");

    const custom_report = try getObject(root, "custom_op_report");
    const decision = try getObject(custom_report, "decision");
    const decision_reason = try getString(decision, "reason");

    const summary = try std.fmt.allocPrint(
        alloc,
        "Compile front door correctly blocked ordinary compile and relocated this request into lane '{s}'. The packet now carries a lawful bounded route '{s}' with gate={s}, admitted={any}, and recommended runner '{s}'.",
        .{ lane, kind, gate_level, admitted, recommended_runner },
    );

    var guidance = std.ArrayList([]const u8){};
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "Blocked compile reason: {s}",
        .{gate_reason},
    ));
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "Admission downgrade reason: {s}",
        .{decision_reason},
    ));
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "Bounded mode is '{s}', so the next honest move is not generic compile retry but '{s}'.",
        .{ admitted_mode, route_next },
    ));

    return .{
        .kind = "frontier_packet_explanation",
        .closure_level = "callsite artifact closure",
        .summary = summary,
        .next_action = route_next,
        .guidance = try guidance.toOwnedSlice(alloc),
    };
}

fn buildTicketExplanation(
    alloc: std.mem.Allocator,
    root: json.ObjectMap,
) !Explanation {
    const model_name = try getString(root, "model_name");
    const route_kind = try getString(root, "route_kind");
    const chosen_runner = try getString(root, "chosen_runner");
    const admitted_mode = try getString(root, "admitted_mode");
    const next_action = try getString(root, "next_action");
    const custom_op_name = try getString(root, "custom_op_name");
    const numerics_known = try getBool(root, "numerics_known");
    const effects_known = try getBool(root, "effects_known");

    const summary = try std.fmt.allocPrint(
        alloc,
        "The isolated runner acknowledged the bounded custom-op route for model '{s}' and fixed one execution stub choice: runner='{s}', mode='{s}', route_kind='{s}'.",
        .{ model_name, chosen_runner, admitted_mode, route_kind },
    );

    var guidance = std.ArrayList([]const u8){};
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "This is ticket closure, not runtime/performance closure. The next seam must bind '{s}' to a real stub.",
        .{chosen_runner},
    ));
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "Custom op '{s}' still carries numerics_known={any}, effects_known={any}. Those contracts should remain explicit.",
        .{ custom_op_name, numerics_known, effects_known },
    ));
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "Next honest move: {s}",
        .{next_action},
    ));

    return .{
        .kind = "runner_ticket_explanation",
        .closure_level = "isolated-runner ticket closure",
        .summary = summary,
        .next_action = next_action,
        .guidance = try guidance.toOwnedSlice(alloc),
    };
}

fn buildDigestExplanation(
    alloc: std.mem.Allocator,
    root: json.ObjectMap,
) !Explanation {
    const model_name = try getString(root, "model_name");
    const lane = try getString(root, "lane");
    const highest_stage = try getString(root, "highest_stage");
    const owner_object_family = try getString(root, "owner_object_family");
    const summary = try getString(root, "summary");
    const risk_summary = try getString(root, "risk_summary");
    const next_action = try getString(root, "next_action");
    const sidecar_safe = try getBool(root, "sidecar_safe");

    var guidance = std.ArrayList([]const u8){};
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "This digest is already deterministic truth for model '{s}' on lane '{s}'.",
        .{ model_name, lane },
    ));
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "Highest closure stage: {s}. Owned object family: {s}.",
        .{ highest_stage, owner_object_family },
    ));
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "Risk summary: {s}",
        .{risk_summary},
    ));
    try guidance.append(alloc, try std.fmt.allocPrint(
        alloc,
        "Embedded sidecar may rewrite presentation={any}, but the next action remains '{s}'.",
        .{ sidecar_safe, next_action },
    ));

    return .{
        .kind = "evidence_digest_explanation",
        .closure_level = highest_stage,
        .summary = try alloc.dupe(u8, summary),
        .next_action = next_action,
        .guidance = try guidance.toOwnedSlice(alloc),
    };
}

fn explainValue(alloc: std.mem.Allocator, value: json.Value) !Explanation {
    const root = switch (value) {
        .object => |o| o,
        else => return error.ExpectedObject,
    };

    if (root.get("ticket_kind")) |kind_value| {
        switch (kind_value) {
            .string => |s| {
                if (std.mem.eql(u8, s, "isolated_runner_ticket")) {
                    return buildTicketExplanation(alloc, root);
                }
            },
            else => {},
        }
    }

    if (root.get("kind")) |kind_value| {
        switch (kind_value) {
            .string => |s| {
                if (std.mem.eql(u8, s, "evidence_digest")) {
                    return buildDigestExplanation(alloc, root);
                }
            },
            else => {},
        }
    }

    if (root.get("route") != null and root.get("execution_contract") != null) {
        return buildPacketExplanation(alloc, root);
    }

    return error.UnsupportedEvidenceShape;
}

fn printHuman(explanation: Explanation) !void {
    const stdout = std.fs.File.stdout().deprecatedWriter();
    try stdout.print("kind: {s}\n", .{explanation.kind});
    try stdout.print("closure: {s}\n", .{explanation.closure_level});
    try stdout.print("summary: {s}\n", .{explanation.summary});
    try stdout.print("next: {s}\n", .{explanation.next_action});
    try stdout.writeAll("guidance:\n");
    for (explanation.guidance) |item| {
        try stdout.print("  - {s}\n", .{item});
    }
}

pub fn main() !void {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const args = try std.process.argsAlloc(alloc);
    var input_path: ?[]const u8 = null;
    var emit_json = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help")) {
            printHelp();
            return;
        }
        if (std.mem.eql(u8, arg, "--json")) {
            emit_json = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--input")) {
            i += 1;
            if (i >= args.len) return error.MissingInputPath;
            input_path = args[i];
            continue;
        }
        return error.UnexpectedArgument;
    }

    const path = input_path orelse return error.MissingInputPath;
    const text = try std.fs.cwd().readFileAlloc(alloc, path, 1024 * 1024);
    var parsed = try json.parseFromSlice(json.Value, alloc, text, .{});
    defer parsed.deinit();

    const explanation = try explainValue(alloc, parsed.value);
    if (emit_json) {
        const stdout = std.fs.File.stdout().deprecatedWriter();
        try stdout.print("{f}\n", .{json.fmt(explanation, .{ .whitespace = .indent_2 })});
        return;
    }

    try printHuman(explanation);
}

test "explains frontier packet deterministically" {
    const alloc = std.testing.allocator;
    const text =
        \\{
        \\  "model_name": "Qwen/Qwen2.5-0.5B",
        \\  "packet_family": "custom_op_admission_lane",
        \\  "gate": {"level":"amber","reason":"compile stays bounded"},
        \\  "route": {
        \\    "lane":"custom_op_admission_lane",
        \\    "kind":"custom_op_bounded_lane",
        \\    "next_action":"route_to_isolated_stream"
        \\  },
        \\  "custom_op_report": {
        \\    "decision": {"reason":"unknown numerics forbid inline admission"}
        \\  },
        \\  "execution_contract": {
        \\    "admitted": true,
        \\    "admitted_mode":"isolated_stream",
        \\    "recommended_runner":"route_to_isolated_stream"
        \\  }
        \\}
    ;
    var parsed = try json.parseFromSlice(json.Value, alloc, text, .{});
    defer parsed.deinit();
    const explanation = try explainValue(alloc, parsed.value);
    defer explanation.deinit(alloc);
    try std.testing.expectEqualStrings("frontier_packet_explanation", explanation.kind);
    try std.testing.expectEqualStrings("callsite artifact closure", explanation.closure_level);
    try std.testing.expectEqualStrings("route_to_isolated_stream", explanation.next_action);
}

test "explains runner ticket deterministically" {
    const alloc = std.testing.allocator;
    const text =
        \\{
        \\  "ticket_kind":"isolated_runner_ticket",
        \\  "model_name":"Qwen/Qwen2.5-0.5B",
        \\  "route_kind":"custom_op_bounded_lane",
        \\  "chosen_runner":"route_to_isolated_stream",
        \\  "admitted_mode":"isolated_stream",
        \\  "custom_op_name":"paged_attention_custom",
        \\  "numerics_known":false,
        \\  "effects_known":true,
        \\  "next_action":"bind_isolated_runner_stub"
        \\}
    ;
    var parsed = try json.parseFromSlice(json.Value, alloc, text, .{});
    defer parsed.deinit();
    const explanation = try explainValue(alloc, parsed.value);
    defer explanation.deinit(alloc);
    try std.testing.expectEqualStrings("runner_ticket_explanation", explanation.kind);
    try std.testing.expectEqualStrings("isolated-runner ticket closure", explanation.closure_level);
    try std.testing.expectEqualStrings("bind_isolated_runner_stub", explanation.next_action);
}

test "explains evidence digest deterministically" {
    const alloc = std.testing.allocator;
    const text =
        \\{
        \\  "kind":"evidence_digest",
        \\  "model_name":"deepseek-ai/DeepSeek-V3",
        \\  "lane":"deepseek_noaux_sorted_true",
        \\  "highest_stage":"route_tensor_ingress_closure",
        \\  "owner_object_family":"AdmissionPlan",
        \\  "summary":"Deterministic evidence converged on route tensor ingress.",
        \\  "risk_summary":"Closure pressure=96. Compress shared admission before widening language.",
        \\  "sidecar_safe":true,
        \\  "next_action":"materialize_shared_admission_plan"
        \\}
    ;
    var parsed = try json.parseFromSlice(json.Value, alloc, text, .{});
    defer parsed.deinit();
    const explanation = try explainValue(alloc, parsed.value);
    defer explanation.deinit(alloc);
    try std.testing.expectEqualStrings("evidence_digest_explanation", explanation.kind);
    try std.testing.expectEqualStrings("route_tensor_ingress_closure", explanation.closure_level);
    try std.testing.expect(std.mem.indexOf(u8, explanation.summary, "route tensor ingress") != null);
    try std.testing.expect(std.mem.indexOf(u8, explanation.guidance[1], "AdmissionPlan") != null);
}
