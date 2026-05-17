const std = @import("std");
const tensor = @import("tensor.zig");

pub const PermutationError = error{
    RankMismatch,
    InvalidAxis,
    DuplicateAxis,
};

/// Permutation maps output axis -> input axis, matching linalg.transpose.
pub const Permutation = struct {
    rank: u8,
    axes: [6]u8 = .{ 0, 0, 0, 0, 0, 0 },

    pub fn init(axes: []const u8) PermutationError!Permutation {
        if (axes.len > 6) return error.RankMismatch;
        var seen: [6]bool = .{false} ** 6;
        var p = Permutation{ .rank = @intCast(axes.len) };
        for (axes, 0..) |axis, i| {
            if (axis >= axes.len) return error.InvalidAxis;
            if (seen[axis]) return error.DuplicateAxis;
            seen[axis] = true;
            p.axes[i] = axis;
        }
        return p;
    }

    pub fn identity(rank: u8) Permutation {
        std.debug.assert(rank <= 6);
        var p = Permutation{ .rank = rank };
        var i: u8 = 0;
        while (i < rank) : (i += 1) p.axes[i] = i;
        return p;
    }

    pub fn defaultTranspose(rank: u8) PermutationError!Permutation {
        if (rank < 2 or rank > 6) return error.RankMismatch;
        var p = Permutation.identity(rank);
        const last = rank - 1;
        const prev = rank - 2;
        p.axes[prev] = last;
        p.axes[last] = prev;
        return p;
    }

    pub fn isIdentity(self: Permutation) bool {
        var i: u8 = 0;
        while (i < self.rank) : (i += 1) {
            if (self.axes[i] != i) return false;
        }
        return true;
    }

    /// Compose `inner` then `outer`: outer(inner(x)).
    pub fn compose(inner: Permutation, outer: Permutation) PermutationError!Permutation {
        if (inner.rank != outer.rank) return error.RankMismatch;
        var out = Permutation{ .rank = inner.rank };
        var i: u8 = 0;
        while (i < inner.rank) : (i += 1) {
            out.axes[i] = inner.axes[outer.axes[i]];
        }
        return out;
    }

    pub fn inverse(self: Permutation) Permutation {
        var inv = Permutation{ .rank = self.rank };
        var i: u8 = 0;
        while (i < self.rank) : (i += 1) {
            inv.axes[self.axes[i]] = i;
        }
        return inv;
    }

    pub fn applyShape(self: Permutation, shape: tensor.Shape) PermutationError!tensor.Shape {
        if (shape.rank != self.rank) return error.RankMismatch;
        var out = shape.dims;
        var i: u8 = 0;
        while (i < self.rank) : (i += 1) {
            out[i] = shape.dims[self.axes[i]];
        }
        return tensor.Shape{ .dims = out, .rank = shape.rank };
    }

    pub fn outputAxisForInputAxis(self: Permutation, input_axis: u8) PermutationError!u8 {
        if (input_axis >= self.rank) return error.InvalidAxis;
        const inv = self.inverse();
        return inv.axes[input_axis];
    }

    pub fn slice(self: *const Permutation) []const u8 {
        return self.axes[0..self.rank];
    }
};

test "permutation: compose removes inverse pair" {
    const p = try Permutation.init(&.{ 2, 0, 1 });
    const q = try Permutation.init(&.{ 1, 2, 0 });
    const composed = try Permutation.compose(p, q);
    try std.testing.expect(composed.isIdentity());
}

test "permutation: inverse round-trips" {
    const p = try Permutation.init(&.{ 1, 0, 2, 3 });
    const inv = p.inverse();
    const round = try Permutation.compose(p, inv);
    try std.testing.expect(round.isIdentity());
}

test "permutation: applyShape follows linalg output->input convention" {
    const p = try Permutation.init(&.{ 1, 0, 2 });
    const out = try p.applyShape(tensor.Shape.init(&[_]i64{ 2, 3, 4 }));
    try std.testing.expectEqual(@as(i64, 3), out.dims[0]);
    try std.testing.expectEqual(@as(i64, 2), out.dims[1]);
    try std.testing.expectEqual(@as(i64, 4), out.dims[2]);
}
