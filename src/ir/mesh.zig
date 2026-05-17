// mesh.zig — 5-axis Mesh for distributed placement.
//
// Based on `110_placement_distribution_complete.md` + `145_evolving_knowledge_ledger.md`:
//   DP (data parallel):     each DP rank holds full model; batch is split.
//   TP (tensor parallel):   weights sharded along feature dim inside a TP group.
//   PP (pipeline parallel): model split into stages by layer; send/recv at boundary.
//   CP (context/sequence parallel): activations sharded along seq dim; attention
//                                   needs ring/flash; normalization shard-safe.
//   EP (expert parallel):   experts sharded across EP ranks; All-to-All at FFN.
//   draft_tp (spec decode): draft-model TP degree may differ from target; draft
//                           runs on first `draft_tp` ranks, broadcast after draft.
//
// World size = dp × tp × pp × cp × ep. Mesh + policy drive per-value Placement
// derivation in `place.zig`.

const std = @import("std");

pub const Mesh = struct {
    dp: u8 = 1,
    tp: u8 = 1,
    pp: u8 = 1,
    cp: u8 = 1,
    ep: u8 = 1,
    /// Draft model TP when spec decode is active. 0 = no draft (plain decode).
    draft_tp: u8 = 0,

    pub fn worldSize(self: Mesh) u32 {
        const w: u32 = @as(u32, self.dp) * self.tp * self.pp * self.cp * self.ep;
        return @max(w, 1);
    }

    /// Legal check: can this mesh run a model with `num_heads` attention heads
    /// and `num_layers` layers? Fails for non-divisible TP/PP.
    pub fn checkLegal(self: Mesh, num_heads: u32, num_kv_heads: u32, num_layers: u32, num_experts: u32) !void {
        if (self.tp > 1 and num_heads % self.tp != 0) return error.HeadsNotDivisibleByTP;
        if (self.tp > 1 and num_kv_heads > 0 and num_kv_heads < self.tp and self.tp % num_kv_heads != 0)
            return error.KVHeadsIncompatibleWithTP;
        if (self.pp > 1 and num_layers % self.pp != 0) return error.LayersNotDivisibleByPP;
        if (self.ep > 1 and num_experts % self.ep != 0) return error.ExpertsNotDivisibleByEP;
        if (self.draft_tp > self.tp) return error.DraftTPExceedsTargetTP;
    }

    pub fn format(self: Mesh, writer: *std.io.Writer) !void {
        try writer.print("Mesh(dp={d} tp={d} pp={d} cp={d} ep={d} draft_tp={d} world={d})", .{
            self.dp, self.tp, self.pp, self.cp, self.ep, self.draft_tp, self.worldSize(),
        });
    }
};

test "Mesh world size multiplies" {
    const m = Mesh{ .dp = 2, .tp = 4, .pp = 2, .cp = 1, .ep = 1 };
    try std.testing.expectEqual(@as(u32, 16), m.worldSize());
}

test "Mesh legal check: TP must divide heads" {
    const qwen_heads = 14;
    const m_ok = Mesh{ .tp = 2 };
    const m_bad = Mesh{ .tp = 3 };
    try m_ok.checkLegal(qwen_heads, 2, 24, 0);
    try std.testing.expectError(error.HeadsNotDivisibleByTP, m_bad.checkLegal(qwen_heads, 2, 24, 0));
}

test "Mesh legal check: PP must divide layers" {
    const m_ok = Mesh{ .pp = 4 };
    const m_bad = Mesh{ .pp = 5 };
    try m_ok.checkLegal(14, 2, 24, 0); // 24 / 4 = 6 ok
    try std.testing.expectError(error.LayersNotDivisibleByPP, m_bad.checkLegal(14, 2, 24, 0));
}

test "Mesh legal check: EP must divide experts" {
    const m_ok = Mesh{ .ep = 8 };
    const m_bad = Mesh{ .ep = 7 };
    try m_ok.checkLegal(32, 8, 32, 8); // Mixtral-like 8 experts
    try std.testing.expectError(error.ExpertsNotDivisibleByEP, m_bad.checkLegal(32, 8, 32, 8));
}

test "Mesh legal check: draft_tp ≤ tp" {
    const m_ok = Mesh{ .tp = 4, .draft_tp = 2 };
    const m_bad = Mesh{ .tp = 4, .draft_tp = 8 };
    try m_ok.checkLegal(16, 4, 24, 0);
    try std.testing.expectError(error.DraftTPExceedsTargetTP, m_bad.checkLegal(16, 4, 24, 0));
}

test "Mesh 3D TP × DP × PP full world" {
    // 2 TP × 2 DP × 2 PP = 8 ranks; Qwen2.5-0.5B with 24 layers, 14 heads.
    // TP=2 requires 14 % 2 = 0 ✓
    // PP=2 requires 24 % 2 = 0 ✓
    const m = Mesh{ .tp = 2, .dp = 2, .pp = 2 };
    try std.testing.expectEqual(@as(u32, 8), m.worldSize());
    try m.checkLegal(14, 2, 24, 0);
}
