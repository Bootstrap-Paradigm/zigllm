// Compatibility wrapper: the canonical implementation now lives in
// pure_region_eqsat.zig, but existing imports keep using this path.

const impl = @import("pure_region_eqsat.zig");

pub const NormalizeReport = impl.NormalizeReport;
pub const RunOptions = impl.RunOptions;
pub const BoundaryReason = impl.BoundaryReason;
pub const Boundary = impl.Boundary;
pub const BoundarySummary = impl.BoundarySummary;
pub const PlanStatus = impl.PlanStatus;
pub const RegionPlan = impl.RegionPlan;
pub const AuditIssue = impl.AuditIssue;
pub const PlanValidation = impl.PlanValidation;
pub const PlanAudit = impl.PlanAudit;
pub const GraphNormalizePlan = impl.GraphNormalizePlan;
pub const GraphNormalizeEvidence = impl.GraphNormalizeEvidence;
pub const run = impl.run;
pub const runWithOptions = impl.runWithOptions;
pub const planGraph = impl.planGraph;
pub const planGraphWithOptions = impl.planGraphWithOptions;
pub const runWithEvidence = impl.runWithEvidence;
pub const runWithEvidenceWithOptions = impl.runWithEvidenceWithOptions;
pub const planValue = impl.planValue;
pub const planValueWithOptions = impl.planValueWithOptions;
pub const validatePlan = impl.validatePlan;
pub const validatePlanWithOptions = impl.validatePlanWithOptions;
pub const auditValue = impl.auditValue;
pub const auditValueWithOptions = impl.auditValueWithOptions;

test {
    _ = impl;
}
