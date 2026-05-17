// serve_bootstrap_barrel.zig — Zig 0.15 module-root barrel for
// `src/serve/bootstrap.zig`.
//
// The bootstrap source file uses relative imports
// (`../runtime/request_lease.zig`, `lease_wrap.zig`, `evidence_sink.zig`).
// Those only resolve when the module root sits at `src/`. When external
// consumers (e.g. the parity-gate test module) want a `"bootstrap"`
// import, build.zig points the module's `root_source_file` at THIS
// barrel — keeping `src/` as the module root — and the barrel forwards
// every public symbol.
//
// Pattern mirrors `src/calibrate_bundle.zig` (per memory
// `reference_zig_0_15_module_patterns`).

pub const bootstrap = @import("serve/bootstrap.zig");

// Forward the public surface used by the parity test body.
pub const PipelineState = bootstrap.PipelineState;
pub const PipelineConfig = bootstrap.PipelineConfig;
pub const OutcomeClass = bootstrap.OutcomeClass;
pub const LeaseAccounting = bootstrap.LeaseAccounting;
pub const InitError = bootstrap.InitError;
pub const runViaLease = bootstrap.runViaLease;
