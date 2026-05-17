test {
    _ = @import("admission_spine.zig");
    _ = @import("ir/pass/classify.zig");
    _ = @import("ir/family_witness.zig");
    _ = @import("host_shell_spine.zig");
    _ = @import("runtime/execution_binding_bridge.zig");
    _ = @import("runtime/numerics_witness.zig");
    _ = @import("runtime/cost_witness.zig");
    _ = @import("runtime/execution_binding.zig");
    _ = @import("request_witness.zig");
    _ = @import("kernel_decision_plan.zig");
    _ = @import("serve_request_spine.zig");
    _ = @import("modes/serve.zig");
}
