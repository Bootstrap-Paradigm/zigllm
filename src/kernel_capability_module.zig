// Wrapper module rooted at `src/` so `kernels/capability.zig` can import
// sibling runtime/ir files even when build.zig exposes it as a named module.
const capability = @import("kernels/capability.zig");

pub const OpKind = capability.OpKind;
pub const NumericClass = capability.NumericClass;
pub const QuantFamily = capability.QuantFamily;
pub const QuantSource = capability.QuantSource;
pub const QuantLayout = capability.QuantLayout;
pub const QuantScheme = capability.QuantScheme;
pub const QuantWitness = capability.QuantWitness;
pub const QuantSupport = capability.QuantSupport;
pub const ShapeConstraint = capability.ShapeConstraint;
pub const CapabilityRow = capability.CapabilityRow;
pub const ProviderSpec = capability.ProviderSpec;
pub const NotSupported = capability.NotSupported;
pub const Provider = capability.Provider;
pub const MfaSpec = capability.MfaSpec;
pub const MfaProvider = capability.MfaProvider;
pub const LlamaCppSpec = capability.LlamaCppSpec;
pub const LlamaCppProvider = capability.LlamaCppProvider;
pub const CpuSpec = capability.CpuSpec;
pub const CpuProvider = capability.CpuProvider;
pub const Choice = capability.Choice;
pub const QuantChoice = capability.QuantChoice;
pub const queryFirst = capability.queryFirst;
pub const queryFirstWithWitness = capability.queryFirstWithWitness;
pub const firstReason = capability.firstReason;
pub const firstReasonWithWitness = capability.firstReasonWithWitness;
