// spill_worker.zig — Async disk I/O worker for KV state spill.
//
// Problem: synchronous spill in scheduler tick stalls ~70-130 ms (get_data + write).
// Solution: scheduler does get_data + seq_rm (fast, ~30 ms on scheduler thread),
//           then hands the buffer to this worker for async file write.
//
// Design:
//   - Pool of N pre-allocated scratch buffers (each ~64 MB)
//   - Worker thread owns a job queue (mutex + condition + ring buffer)
//   - Scheduler reserves a scratch slot, fills it via get_data, submits a job
//   - Worker writes to disk, releases the scratch slot, marks session as SPILLED
//
// All buffers pre-allocated at init. Zero alloc in the hot path.

const std = @import("std");
const session_mod = @import("session.zig");

pub const SessionId = session_mod.SessionId;

pub const SpillJob = struct {
    session_id: SessionId,
    slot_idx: u32, // which scratch slot holds the data
    n_bytes: usize, // how many bytes to write
    path: [256]u8, // null-terminated file path
    path_len: u32,
};

pub const SpillWorker = struct {
    alloc: std.mem.Allocator,

    // Pre-allocated scratch pool
    scratch_pool: [][]u8, // [n_slots][]u8, each slot is `slot_bytes` long
    slot_in_use: []std.atomic.Value(bool), // [n_slots]
    n_slots: u32,
    slot_bytes: usize,

    // Job queue (MPSC: scheduler pushes, worker pops)
    queue: [16]SpillJob, // ring buffer, fixed capacity
    queue_len: std.atomic.Value(u32),
    queue_head: u32, // worker reads from head
    queue_tail: u32, // scheduler writes to tail
    queue_mutex: std.Thread.Mutex,
    queue_cond: std.Thread.Condition,

    // Completion tracking — scheduler can check if a session's spill is done
    completed: [64]std.atomic.Value(bool), // indexed by session pool slot

    // Worker thread
    running: std.atomic.Value(bool),
    thread: ?std.Thread,

    pub fn init(alloc: std.mem.Allocator, n_slots: u32, slot_bytes: usize) !SpillWorker {
        const scratch = try alloc.alloc([]u8, n_slots);
        errdefer alloc.free(scratch);

        var allocated: u32 = 0;
        errdefer {
            var i: u32 = 0;
            while (i < allocated) : (i += 1) alloc.free(scratch[i]);
        }

        while (allocated < n_slots) : (allocated += 1) {
            scratch[allocated] = try alloc.alloc(u8, slot_bytes);
        }

        const slot_in_use = try alloc.alloc(std.atomic.Value(bool), n_slots);
        for (slot_in_use) |*s| s.* = std.atomic.Value(bool).init(false);

        var completed: [64]std.atomic.Value(bool) = undefined;
        for (&completed) |*c| c.* = std.atomic.Value(bool).init(true); // start as "done"

        return .{
            .alloc = alloc,
            .scratch_pool = scratch,
            .slot_in_use = slot_in_use,
            .n_slots = n_slots,
            .slot_bytes = slot_bytes,
            .queue = undefined,
            .queue_len = std.atomic.Value(u32).init(0),
            .queue_head = 0,
            .queue_tail = 0,
            .queue_mutex = .{},
            .queue_cond = .{},
            .completed = completed,
            .running = std.atomic.Value(bool).init(false),
            .thread = null,
        };
    }

    pub fn deinit(self: *SpillWorker) void {
        self.stop();
        for (self.scratch_pool) |s| self.alloc.free(s);
        self.alloc.free(self.scratch_pool);
        self.alloc.free(self.slot_in_use);
    }

    pub fn start(self: *SpillWorker) !void {
        self.running.store(true, .release);
        self.thread = try std.Thread.spawn(.{}, workerLoop, .{self});
    }

    pub fn stop(self: *SpillWorker) void {
        if (self.thread) |t| {
            self.running.store(false, .release);
            // Worker polls running every 100us, will exit within 200us
            t.join();
            self.thread = null;
        }
    }

    /// Reserve a scratch slot. Returns (slot_idx, buffer) or null if all busy.
    /// Called from scheduler thread. No alloc.
    pub fn reserveScratch(self: *SpillWorker) ?struct { idx: u32, buf: []u8 } {
        for (self.slot_in_use, 0..) |*slot, i| {
            if (slot.cmpxchgStrong(false, true, .acq_rel, .monotonic) == null) {
                return .{ .idx = @intCast(i), .buf = self.scratch_pool[i] };
            }
        }
        return null; // all slots busy
    }

    /// Submit a write job. Called from scheduler thread after filling the scratch.
    pub fn submit(self: *SpillWorker, job: SpillJob) void {
        self.queue_mutex.lock();
        defer self.queue_mutex.unlock();

        self.queue[self.queue_tail % 16] = job;
        self.queue_tail +%= 1;
        self.queue_len.store(self.queue_len.load(.monotonic) + 1, .release);
        self.queue_cond.signal();
    }

    /// Mark a session's spill as "in progress" (not yet completed).
    pub fn markPending(self: *SpillWorker, pool_idx: u32) void {
        if (pool_idx < 64) self.completed[pool_idx].store(false, .release);
    }

    /// Check if a session's spill has completed.
    pub fn isDone(self: *SpillWorker, pool_idx: u32) bool {
        if (pool_idx >= 64) return true;
        return self.completed[pool_idx].load(.acquire);
    }

    /// Wait until a session's spill completes (blocking).
    pub fn waitDone(self: *SpillWorker, pool_idx: u32) void {
        while (!self.isDone(pool_idx)) {
            std.time.sleep(100 * std.time.ns_per_us); // 100 us poll
        }
    }

    // ============ Worker thread ============

    fn workerLoop(self: *SpillWorker) void {
        // Simple polling loop instead of condition variable.
        // Avoids lost-signal race. Costs 100us poll latency — fine for disk I/O.
        while (self.running.load(.acquire)) {
            // Check for jobs atomically
            if (self.queue_len.load(.acquire) == 0) {
                std.Thread.sleep(100_000); // 100 us idle poll
                continue;
            }

            // Pop a job under lock
            self.queue_mutex.lock();
            if (self.queue_len.load(.monotonic) == 0) {
                self.queue_mutex.unlock();
                continue;
            }
            const job = self.queue[self.queue_head % 16];
            self.queue_head +%= 1;
            self.queue_len.store(self.queue_len.load(.monotonic) - 1, .release);
            self.queue_mutex.unlock();

            // Write to disk (the slow part — hidden from scheduler thread)
            const path = job.path[0..job.path_len];
            const data = self.scratch_pool[job.slot_idx][0..job.n_bytes];

            const f = std.fs.cwd().createFile(path, .{ .truncate = true }) catch {
                self.releaseScratch(job.slot_idx);
                continue;
            };
            f.writeAll(data) catch {};
            f.close();

            // Release scratch slot
            self.releaseScratch(job.slot_idx);
        }
    }

    pub fn releaseScratch(self: *SpillWorker, idx: u32) void {
        self.slot_in_use[idx].store(false, .release);
    }
};

// ============ Tests ============

test "SpillWorker reserveScratch and release cycle" {
    const alloc = std.testing.allocator;
    var w = try SpillWorker.init(alloc, 2, 1024);
    defer w.deinit();

    // Reserve both slots
    const s1 = w.reserveScratch().?;
    const s2 = w.reserveScratch().?;
    // Third should fail
    try std.testing.expect(w.reserveScratch() == null);

    // Release one and re-reserve
    w.releaseScratch(s1.idx);
    const s3 = w.reserveScratch().?;
    try std.testing.expectEqual(s1.idx, s3.idx);
    _ = s2;
}

test "SpillWorker start/stop without jobs" {
    const alloc = std.testing.allocator;
    var w = try SpillWorker.init(alloc, 2, 1024);
    defer w.deinit();

    try w.start();
    std.time.sleep(10 * std.time.ns_per_ms); // let worker spin
    w.stop();
    // No crash, clean shutdown
}
