// vector_store.zig — directory-backed flat fp16 vector store with cosine search.
//
// Layout on disk:
//   {dir}/config.json   { schema_version, n_dim, model_id, normalized,
//                         created_at, n_rows, n_active }
//   {dir}/meta.jsonl    one record per row, in insertion order. Records
//                         never move; a delete flips a `deleted` bit.
//   {dir}/vectors.bin   packed fp16, row-major. Byte offset of row i =
//                         i * n_dim * 2.
//
// Invariants:
//   - Rows append only. Row index = byte offset / (n_dim*2) in vectors.bin.
//   - `deleted` is the only mutable field in meta.jsonl. Rewrite-on-delete
//     would force text rewrites; instead we append a tombstone line of form
//     {"op":"delete","id":"..."} that we replay on open.
//   - If vectors.bin is longer than meta implies (crash mid-append), we
//     truncate it to `n_rows * n_dim * 2` on open.
//   - If config.normalized = true, stored vectors are L2-normalized and
//     query score is a plain dot product.
//
// Non-goals (see DESIGN_RAG_2026_04_17.md):
//   - No ANN. Flat scan, fp16 SIMD-friendly.
//   - No concurrent writer. Single-writer per process; readers fine via
//     reopen.
//   - No metadata filter DSL. `query()` accepts an optional predicate
//     callback, so any filter is expressible from Zig; the HTTP layer
//     exposes exact-match key=value for now.

const std = @import("std");
const bm25_mod = @import("bm25.zig");

pub const SCHEMA_VERSION: u32 = 1;

pub const Config = struct {
    schema_version: u32 = SCHEMA_VERSION,
    n_dim: u32,
    model_id: []const u8,
    normalized: bool = true,
    created_at: i64 = 0,
    n_rows: u64 = 0,
    n_active: u64 = 0,
};

pub const Record = struct {
    id: []const u8, // owned
    doc_id: []const u8, // owned (may be "")
    chunk_idx: u32,
    text: []const u8, // owned
    metadata_json: []const u8, // owned, may be "{}"
    hash_hex: [64]u8, // sha256 hex of text
    offset: u64, // row index in vectors.bin
    deleted: bool,
    ts: i64,
};

pub const Hit = struct {
    record_index: usize, // index into store's in-memory records
    score: f32,
    id: []const u8, // borrows from record
    doc_id: []const u8,
    chunk_idx: u32,
    text: []const u8,
};

pub const AddInput = struct {
    id: ?[]const u8 = null, // if null, derived from hash_hex[0..16]
    doc_id: []const u8 = "",
    chunk_idx: u32 = 0,
    text: []const u8,
    metadata_json: []const u8 = "{}",
};

pub const AddResult = struct {
    added: u32,
    skipped_existing: u32,
    ids: [][]const u8, // owned by allocator passed into add()
};

pub const OpenError = error{
    SchemaMismatch,
    NDimMismatch,
    ModelMismatch,
    CorruptConfig,
    CorruptMeta,
} || std.mem.Allocator.Error || std.fs.File.OpenError || std.fs.File.WriteError ||
    std.fs.File.ReadError || std.posix.MMapError || error{
    OutOfMemory, EndOfStream, StreamTooLong, FileTooBig,
    DirIterError, InvalidUtf8,
};

const DenseHeapEntry = struct {
    score: f32,
    idx: usize,
};

const DenseQueryScratch = struct {
    allocator: std.mem.Allocator,
    q: []f32 = &.{},
    row_fp16: []u16 = &.{},
    row_fp32: []f32 = &.{},
    heap_entries: []DenseHeapEntry = &.{},

    fn init(allocator: std.mem.Allocator) DenseQueryScratch {
        return .{ .allocator = allocator };
    }

    fn deinit(self: *DenseQueryScratch) void {
        if (self.q.len != 0) self.allocator.free(self.q);
        if (self.row_fp16.len != 0) self.allocator.free(self.row_fp16);
        if (self.row_fp32.len != 0) self.allocator.free(self.row_fp32);
        if (self.heap_entries.len != 0) self.allocator.free(self.heap_entries);
        self.* = undefined;
    }

    fn ensure(self: *DenseQueryScratch, n_dim: usize, k: usize) !void {
        if (self.q.len < n_dim) {
            if (self.q.len != 0) self.allocator.free(self.q);
            self.q = try self.allocator.alloc(f32, n_dim);
        }
        if (self.row_fp16.len < n_dim) {
            if (self.row_fp16.len != 0) self.allocator.free(self.row_fp16);
            self.row_fp16 = try self.allocator.alloc(u16, n_dim);
        }
        if (self.row_fp32.len < n_dim) {
            if (self.row_fp32.len != 0) self.allocator.free(self.row_fp32);
            self.row_fp32 = try self.allocator.alloc(f32, n_dim);
        }
        if (self.heap_entries.len < k) {
            if (self.heap_entries.len != 0) self.allocator.free(self.heap_entries);
            self.heap_entries = try self.allocator.alloc(DenseHeapEntry, k);
        }
    }
};

const LookupScratchEntry = struct {
    stamp: u32 = 0,
    rank: u32 = 0,
    score: f32 = 0.0,
};

const HybridQueryScratch = struct {
    allocator: std.mem.Allocator,
    active: []bool = &.{},
    dense_ranked: []bm25_mod.Ranked = &.{},
    sparse_ranked: []bm25_mod.Ranked = &.{},
    fused_ranked: []bm25_mod.Ranked = &.{},
    seen_docs: []u32 = &.{},
    fuse_scores: []f32 = &.{},
    fuse_stamps: []u32 = &.{},
    dense_lookup: []LookupScratchEntry = &.{},
    sparse_lookup: []LookupScratchEntry = &.{},
    next_stamp: u32 = 1,

    fn init(allocator: std.mem.Allocator) HybridQueryScratch {
        return .{ .allocator = allocator };
    }

    fn deinit(self: *HybridQueryScratch) void {
        if (self.active.len != 0) self.allocator.free(self.active);
        if (self.dense_ranked.len != 0) self.allocator.free(self.dense_ranked);
        if (self.sparse_ranked.len != 0) self.allocator.free(self.sparse_ranked);
        if (self.fused_ranked.len != 0) self.allocator.free(self.fused_ranked);
        if (self.seen_docs.len != 0) self.allocator.free(self.seen_docs);
        if (self.fuse_scores.len != 0) self.allocator.free(self.fuse_scores);
        if (self.fuse_stamps.len != 0) self.allocator.free(self.fuse_stamps);
        if (self.dense_lookup.len != 0) self.allocator.free(self.dense_lookup);
        if (self.sparse_lookup.len != 0) self.allocator.free(self.sparse_lookup);
        self.* = undefined;
    }

    fn ensure(self: *HybridQueryScratch, n_records: usize, recall_k: usize) !void {
        const fused_cap = recall_k * 2;
        try self.ensureBuf(bool, &self.active, n_records);
        try self.ensureBuf(bm25_mod.Ranked, &self.dense_ranked, recall_k);
        try self.ensureBuf(bm25_mod.Ranked, &self.sparse_ranked, recall_k);
        try self.ensureBuf(bm25_mod.Ranked, &self.fused_ranked, fused_cap);
        try self.ensureBuf(u32, &self.seen_docs, fused_cap);

        const old_fuse_score_len = self.fuse_scores.len;
        try self.ensureBuf(f32, &self.fuse_scores, n_records);
        if (self.fuse_scores.len > old_fuse_score_len) {
            @memset(self.fuse_scores[old_fuse_score_len..], 0.0);
        }

        const old_fuse_stamp_len = self.fuse_stamps.len;
        try self.ensureBuf(u32, &self.fuse_stamps, n_records);
        if (self.fuse_stamps.len > old_fuse_stamp_len) {
            @memset(self.fuse_stamps[old_fuse_stamp_len..], 0);
        }

        const old_dense_lookup_len = self.dense_lookup.len;
        try self.ensureBuf(LookupScratchEntry, &self.dense_lookup, n_records);
        if (self.dense_lookup.len > old_dense_lookup_len) {
            @memset(self.dense_lookup[old_dense_lookup_len..], .{});
        }

        const old_sparse_lookup_len = self.sparse_lookup.len;
        try self.ensureBuf(LookupScratchEntry, &self.sparse_lookup, n_records);
        if (self.sparse_lookup.len > old_sparse_lookup_len) {
            @memset(self.sparse_lookup[old_sparse_lookup_len..], .{});
        }
    }

    fn acquireStamp(self: *HybridQueryScratch) void {
        if (self.next_stamp == std.math.maxInt(u32)) {
            @memset(self.fuse_stamps, 0);
            @memset(self.dense_lookup, .{});
            @memset(self.sparse_lookup, .{});
            self.next_stamp = 1;
        }
    }

    fn currentStamp(self: *const HybridQueryScratch) u32 {
        return self.next_stamp;
    }

    fn advanceStamp(self: *HybridQueryScratch) void {
        self.next_stamp += 1;
    }

    fn ensureBuf(self: *HybridQueryScratch, comptime T: type, buf: *[]T, needed: usize) !void {
        if (buf.*.len >= needed) return;
        if (buf.*.len != 0) self.allocator.free(buf.*);
        buf.* = try self.allocator.alloc(T, needed);
    }
};

pub const VectorStore = struct {
    allocator: std.mem.Allocator,
    dir_path: []const u8, // owned
    cfg: Config,
    model_id_buf: []u8, // owns cfg.model_id
    records: std.ArrayList(Record),
    /// id -> index into records. Keys are borrowed from `Record.id` which
    /// is a heap slice; pointer stays stable across ArrayList reallocations.
    id_to_index: std.StringHashMap(usize),
    /// hash_hex -> index. Value-typed key (fixed [64]u8) avoids the
    /// "ArrayList reallocation invalidates hash key" footgun that would
    /// occur if we keyed by a slice into Record.hash_hex.
    hash_to_index: std.AutoHashMap([64]u8, usize),
    /// Lazily-built BM25 sparse index. Built/rebuilt on demand by
    /// `ensureBm25()`. Kept alongside dense for hybrid retrieval via RRF.
    bm25: bm25_mod.BM25Index,
    /// Tracks whether the current BM25 index matches the live records.
    /// Flipped to `true` after any mutation; `ensureBm25()` rebuilds on
    /// next use.
    bm25_dirty: bool,
    dense_query_scratch: DenseQueryScratch,
    hybrid_query_scratch: HybridQueryScratch,
    meta_file: std.fs.File,
    vectors_file: std.fs.File,

    pub fn open(
        allocator: std.mem.Allocator,
        dir_path: []const u8,
        want: struct { n_dim: u32, model_id: []const u8, create: bool = true },
    ) !*VectorStore {
        const self = try allocator.create(VectorStore);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .dir_path = try allocator.dupe(u8, dir_path),
            .cfg = undefined,
            .model_id_buf = &.{},
            .records = .{},
            .id_to_index = std.StringHashMap(usize).init(allocator),
            .hash_to_index = std.AutoHashMap([64]u8, usize).init(allocator),
            .bm25 = bm25_mod.BM25Index.init(allocator),
            .bm25_dirty = true,
            .dense_query_scratch = DenseQueryScratch.init(allocator),
            .hybrid_query_scratch = HybridQueryScratch.init(allocator),
            .meta_file = undefined,
            .vectors_file = undefined,
        };
        errdefer allocator.free(self.dir_path);

        // Create dir if asked; error if missing and not creating.
        if (want.create) {
            std.fs.cwd().makePath(dir_path) catch |e| switch (e) {
                error.PathAlreadyExists => {},
                else => return e,
            };
        }
        var dir = try std.fs.cwd().openDir(dir_path, .{});
        defer dir.close();

        const existing = try loadOrInitConfig(allocator, dir, want.n_dim, want.model_id);
        self.cfg = existing.cfg;
        self.model_id_buf = existing.model_id_buf;

        // Open or create meta.jsonl (append mode). We also need to read it.
        self.meta_file = dir.createFile("meta.jsonl", .{ .truncate = false, .read = true }) catch |e| switch (e) {
            error.PathAlreadyExists => try dir.openFile("meta.jsonl", .{ .mode = .read_write }),
            else => return e,
        };
        errdefer self.meta_file.close();

        self.vectors_file = dir.createFile("vectors.bin", .{ .truncate = false, .read = true }) catch |e| switch (e) {
            error.PathAlreadyExists => try dir.openFile("vectors.bin", .{ .mode = .read_write }),
            else => return e,
        };
        errdefer self.vectors_file.close();

        try self.replayMeta();
        try self.truncateDanglingVectors();
        try self.writeConfig();

        return self;
    }

    pub fn close(self: *VectorStore) void {
        // Flush config one more time so n_active is current on disk.
        self.writeConfig() catch {};

        self.meta_file.close();
        self.vectors_file.close();

        // Free per-record owned strings.
        for (self.records.items) |rec| {
            self.allocator.free(rec.id);
            self.allocator.free(rec.doc_id);
            self.allocator.free(rec.text);
            self.allocator.free(rec.metadata_json);
        }
        self.records.deinit(self.allocator);

        // HashMap keys borrow from records; items have no owned memory of
        // their own. Deinit the maps themselves.
        self.id_to_index.deinit();
        self.hash_to_index.deinit();
        self.bm25.deinit();
        self.dense_query_scratch.deinit();
        self.hybrid_query_scratch.deinit();

        self.allocator.free(self.model_id_buf);
        self.allocator.free(self.dir_path);

        const a = self.allocator;
        a.destroy(self);
    }

    pub fn nDim(self: *const VectorStore) u32 {
        return self.cfg.n_dim;
    }
    pub fn countTotal(self: *const VectorStore) usize {
        return self.records.items.len;
    }
    pub fn countActive(self: *const VectorStore) usize {
        var n: usize = 0;
        for (self.records.items) |r| if (!r.deleted) {
            n += 1;
        };
        return n;
    }

    /// Add chunks. `vectors[i]` is the raw fp32 embedding for `inputs[i]`;
    /// we L2-normalize and narrow to fp16 before persisting. If a chunk's
    /// content hash matches an existing record, we skip (idempotent ingest).
    pub fn add(
        self: *VectorStore,
        inputs: []const AddInput,
        vectors: []const []const f32,
        out_allocator: std.mem.Allocator,
    ) !AddResult {
        if (inputs.len != vectors.len) return error.LengthMismatch;

        var ids_out = std.ArrayList([]const u8){};
        errdefer ids_out.deinit(out_allocator);

        var added: u32 = 0;
        var skipped: u32 = 0;

        const fp16_scratch = try self.allocator.alloc(u16, self.cfg.n_dim);
        defer self.allocator.free(fp16_scratch);

        for (inputs, vectors) |in, vec| {
            if (vec.len != self.cfg.n_dim) return error.NDimMismatch;

            var hash_hex: [64]u8 = undefined;
            sha256Hex(in.text, &hash_hex);

            if (self.hash_to_index.get(hash_hex)) |idx| {
                // Skip if the same hash already indexed and not deleted.
                if (!self.records.items[idx].deleted) {
                    try ids_out.append(out_allocator, try out_allocator.dupe(u8, self.records.items[idx].id));
                    skipped += 1;
                    continue;
                }
            }

            // Normalize into fp32, then narrow to fp16.
            const norm_vec_buf = try self.allocator.alloc(f32, self.cfg.n_dim);
            defer self.allocator.free(norm_vec_buf);
            @memcpy(norm_vec_buf, vec);
            if (self.cfg.normalized) l2Normalize(norm_vec_buf);
            narrowFp32Fp16(norm_vec_buf, fp16_scratch);

            // Append to vectors.bin.
            const row: u64 = self.cfg.n_rows;
            try self.vectors_file.seekTo(row * self.cfg.n_dim * 2);
            try self.vectors_file.writeAll(std.mem.sliceAsBytes(fp16_scratch));

            // Build record with owned strings.
            const id_owned = blk: {
                if (in.id) |prov| break :blk try self.allocator.dupe(u8, prov);
                var tmp: [32]u8 = undefined;
                @memcpy(tmp[0..16], hash_hex[0..16]);
                if (in.doc_id.len > 0) {
                    // Suffix with doc_id hash fragment to reduce cross-doc id collisions.
                    var dh: [64]u8 = undefined;
                    sha256Hex(in.doc_id, &dh);
                    @memcpy(tmp[16..32], dh[0..16]);
                }
                break :blk try self.allocator.dupe(u8, &tmp);
            };
            const rec: Record = .{
                .id = id_owned,
                .doc_id = try self.allocator.dupe(u8, in.doc_id),
                .chunk_idx = in.chunk_idx,
                .text = try self.allocator.dupe(u8, in.text),
                .metadata_json = try self.allocator.dupe(u8, in.metadata_json),
                .hash_hex = hash_hex,
                .offset = row,
                .deleted = false,
                .ts = std.time.timestamp(),
            };

            // Append meta.jsonl line.
            try self.appendMetaLine(rec);

            const idx = self.records.items.len;
            try self.records.append(self.allocator, rec);
            // The in-memory record owns the canonical hash bytes (hash_hex
            // is an inline [64]u8 value). Index keys MUST point into the
            // ArrayList's copy, not the local `rec` which dies with the
            // stack frame.
            const stored = &self.records.items[idx];
            try self.id_to_index.put(stored.id, idx);
            try self.hash_to_index.put(stored.hash_hex, idx);

            self.cfg.n_rows = row + 1;
            self.cfg.n_active += 1;

            try ids_out.append(out_allocator, try out_allocator.dupe(u8, stored.id));
            added += 1;
            self.bm25_dirty = true;
        }

        try self.writeConfig();

        return .{
            .added = added,
            .skipped_existing = skipped,
            .ids = try ids_out.toOwnedSlice(out_allocator),
        };
    }

    /// Delete by id. Appends a tombstone to meta.jsonl and flips the
    /// in-memory bit. Returns number of deletions applied.
    pub fn deleteIds(self: *VectorStore, ids: []const []const u8) !u32 {
        var n: u32 = 0;
        for (ids) |id| {
            const idx = self.id_to_index.get(id) orelse continue;
            if (self.records.items[idx].deleted) continue;
            self.records.items[idx].deleted = true;
            self.cfg.n_active -= 1;

            // Append tombstone. Build the JSON in an ArrayList so writers
            // can't alias the output buffer (an earlier jsonQuote-into-same-
            // buffer bug produced garbled "{\"op\":\"delete\",\"id\":e\",\"id\":..."
            // lines that then poisoned replayMeta on next open).
            var buf = std.ArrayList(u8){};
            defer buf.deinit(self.allocator);
            try buf.appendSlice(self.allocator, "{\"op\":\"delete\",\"id\":\"");
            try writeJsonEscapedSlice(self.allocator, &buf, id);
            try buf.appendSlice(self.allocator, "\"}\n");
            try self.meta_file.seekFromEnd(0);
            try self.meta_file.writeAll(buf.items);
            n += 1;
        }
        if (n > 0) {
            self.bm25_dirty = true;
            try self.writeConfig();
        }
        return n;
    }

    /// Build or rebuild the BM25 index. Idempotent if the index is already
    /// fresh. Call before any `queryHybrid` or `querySparse` that needs it.
    /// O(total tokens) — ~100 ms per 50k records × 200 tokens on M1 Max.
    pub fn ensureBm25(self: *VectorStore) !void {
        if (!self.bm25_dirty) return;
        // Feed texts in record order. Deleted records pass "" so the
        // doc-length array stays one-to-one with records.items.
        const texts = try self.allocator.alloc([]const u8, self.records.items.len);
        defer self.allocator.free(texts);
        for (self.records.items, 0..) |rec, i| {
            texts[i] = if (rec.deleted) "" else rec.text;
        }
        try self.bm25.build(texts);
        self.bm25_dirty = false;
    }

    /// Hybrid (dense + sparse) retrieval via Reciprocal Rank Fusion.
    ///
    /// Embeds both rankings independently, takes top (k * candidate_mult)
    /// from each, fuses with RRF (k=60), returns top-k by fused score.
    /// Dense and sparse scores are kept in the returned Hit as
    /// `score = rrf_score` to keep the shape stable. Callers that need the
    /// per-ranker scores should use `queryExplain` instead.
    pub fn queryHybrid(
        self: *VectorStore,
        query_vec: []const f32,
        query_text: []const u8,
        k: u32,
        out_allocator: std.mem.Allocator,
    ) ![]Hit {
        if (query_vec.len != self.cfg.n_dim) return error.NDimMismatch;
        if (k == 0) return &[_]Hit{};

        try self.ensureBm25();
        const recall_k: usize = @as(usize, k) * 4;
        try self.hybrid_query_scratch.ensure(self.records.items.len, recall_k);
        self.hybrid_query_scratch.acquireStamp();

        // Build an active bitmap once for both rankers.
        const active = self.hybrid_query_scratch.active[0..self.records.items.len];
        for (self.records.items, 0..) |*r, i| active[i] = !r.deleted;

        // Overrecall each side by 4× so RRF sees enough candidates to fuse.
        const recall_k_u32: u32 = k * 4;

        const dense_ranked = try self.queryDenseRankedIntoScratch(
            query_vec,
            recall_k_u32,
            self.hybrid_query_scratch.dense_ranked[0..recall_k],
        );

        const sparse_hits = try self.bm25.search(query_text, recall_k_u32, active, self.allocator);
        defer self.allocator.free(sparse_hits);

        const sparse_ranked = self.hybrid_query_scratch.sparse_ranked[0..sparse_hits.len];
        for (sparse_hits, 0..) |s, i| sparse_ranked[i] = .{ .doc_idx = s.doc_idx, .score = s.score };

        const fused = self.fuseRankedIntoScratch(dense_ranked, sparse_ranked, k);

        const hits = try out_allocator.alloc(Hit, fused.len);
        for (fused, 0..) |r, i| {
            const rec = &self.records.items[r.doc_idx];
            hits[i] = .{
                .record_index = r.doc_idx,
                .score = r.score,
                .id = rec.id,
                .doc_id = rec.doc_id,
                .chunk_idx = rec.chunk_idx,
                .text = rec.text,
            };
        }
        return hits;
    }

    /// Explain-shaped hit: the per-ranker raw scores alongside the fused
    /// score. Intended for `/v1/rag/explain` and TUI status lines.
    pub const ExplainHit = struct {
        record_index: usize,
        id: []const u8,
        doc_id: []const u8,
        chunk_idx: u32,
        text: []const u8,
        dense_rank: ?u32,
        dense_score: ?f32,
        sparse_rank: ?u32,
        sparse_score: ?f32,
        fused_score: f32,
    };

    /// Same retrieval as queryHybrid but returns per-ranker breakdown.
    pub fn queryExplain(
        self: *VectorStore,
        query_vec: []const f32,
        query_text: []const u8,
        k: u32,
        out_allocator: std.mem.Allocator,
    ) ![]ExplainHit {
        if (query_vec.len != self.cfg.n_dim) return error.NDimMismatch;
        if (k == 0) return &[_]ExplainHit{};

        try self.ensureBm25();
        const recall_k: usize = @as(usize, k) * 4;
        try self.hybrid_query_scratch.ensure(self.records.items.len, recall_k);
        self.hybrid_query_scratch.acquireStamp();

        const active = self.hybrid_query_scratch.active[0..self.records.items.len];
        for (self.records.items, 0..) |*r, i| active[i] = !r.deleted;

        const recall_k_u32: u32 = k * 4;

        const dense_ranked = try self.queryDenseRankedIntoScratch(
            query_vec,
            recall_k_u32,
            self.hybrid_query_scratch.dense_ranked[0..recall_k],
        );
        const sparse_hits = try self.bm25.search(query_text, recall_k_u32, active, self.allocator);
        defer self.allocator.free(sparse_hits);

        const sparse_ranked = self.hybrid_query_scratch.sparse_ranked[0..sparse_hits.len];
        for (sparse_hits, 0..) |s, i| sparse_ranked[i] = .{ .doc_idx = s.doc_idx, .score = s.score };

        const fused = self.fuseRankedIntoScratch(dense_ranked, sparse_ranked, k);

        const dense_stamp = self.hybrid_query_scratch.currentStamp();
        self.hybrid_query_scratch.advanceStamp();
        const sparse_stamp = self.hybrid_query_scratch.currentStamp();
        self.hybrid_query_scratch.advanceStamp();
        self.populateLookupScratch(self.hybrid_query_scratch.dense_lookup[0..self.records.items.len], dense_ranked, dense_stamp);
        self.populateLookupScratch(self.hybrid_query_scratch.sparse_lookup[0..self.records.items.len], sparse_ranked, sparse_stamp);

        const out = try out_allocator.alloc(ExplainHit, fused.len);
        for (fused, 0..) |r, i| {
            const rec = &self.records.items[r.doc_idx];
            const d = self.lookupScratchHit(self.hybrid_query_scratch.dense_lookup[0..self.records.items.len], r.doc_idx, dense_stamp);
            const s = self.lookupScratchHit(self.hybrid_query_scratch.sparse_lookup[0..self.records.items.len], r.doc_idx, sparse_stamp);
            out[i] = .{
                .record_index = r.doc_idx,
                .id = rec.id,
                .doc_id = rec.doc_id,
                .chunk_idx = rec.chunk_idx,
                .text = rec.text,
                .dense_rank = if (d) |x| x.rank else null,
                .dense_score = if (d) |x| x.score else null,
                .sparse_rank = if (s) |x| x.rank else null,
                .sparse_score = if (s) |x| x.score else null,
                .fused_score = r.score,
            };
        }
        return out;
    }

    fn queryDenseRankedIntoScratch(
        self: *VectorStore,
        query_vec: []const f32,
        k: u32,
        out_ranked: []bm25_mod.Ranked,
    ) ![]const bm25_mod.Ranked {
        const n = try self.buildDenseHeap(query_vec, k, null);
        std.debug.assert(out_ranked.len >= n);

        const heap = self.dense_query_scratch.heap_entries[0..@as(usize, k)];
        var heap_len = n;
        var j: usize = n;
        while (j > 0) {
            j -= 1;
            const e = denseHeapPopMin(heap, &heap_len);
            out_ranked[j] = .{
                .doc_idx = @intCast(e.idx),
                .score = e.score,
            };
        }
        return out_ranked[0..n];
    }

    /// Query: cosine top-k. `query_vec` may be unnormalized; we normalize
    /// internally. Filter callback receives each candidate record and
    /// returns true to keep. Pass `null` to accept all active records.
    pub fn query(
        self: *VectorStore,
        query_vec: []const f32,
        k: u32,
        filter: ?*const fn (*const Record) bool,
        out_allocator: std.mem.Allocator,
    ) ![]Hit {
        if (query_vec.len != self.cfg.n_dim) return error.NDimMismatch;
        if (k == 0) return &[_]Hit{};

        const n = try self.buildDenseHeap(query_vec, k, filter);
        const heap = self.dense_query_scratch.heap_entries[0..@as(usize, k)];
        var heap_len = n;
        var hits = try out_allocator.alloc(Hit, n);
        var j: usize = n;
        while (j > 0) {
            j -= 1;
            const e = denseHeapPopMin(heap, &heap_len);
            const rec = &self.records.items[e.idx];
            hits[j] = .{
                .record_index = e.idx,
                .score = e.score,
                .id = rec.id,
                .doc_id = rec.doc_id,
                .chunk_idx = rec.chunk_idx,
                .text = rec.text,
            };
        }
        return hits;
    }

    fn buildDenseHeap(
        self: *VectorStore,
        query_vec: []const f32,
        k: u32,
        filter: ?*const fn (*const Record) bool,
    ) !usize {
        if (query_vec.len != self.cfg.n_dim) return error.NDimMismatch;
        if (k == 0) return 0;

        try self.dense_query_scratch.ensure(self.cfg.n_dim, k);
        const q = self.dense_query_scratch.q[0..self.cfg.n_dim];
        @memcpy(q, query_vec);
        l2Normalize(q);

        const row_fp16 = self.dense_query_scratch.row_fp16[0..self.cfg.n_dim];
        const row_fp32 = self.dense_query_scratch.row_fp32[0..self.cfg.n_dim];
        const heap = self.dense_query_scratch.heap_entries[0..@as(usize, k)];
        var heap_len: usize = 0;

        for (self.records.items, 0..) |*rec, i| {
            if (rec.deleted) continue;
            if (filter) |f| if (!f(rec)) continue;

            try self.vectors_file.seekTo(rec.offset * self.cfg.n_dim * 2);
            _ = try self.vectors_file.readAll(std.mem.sliceAsBytes(row_fp16));
            widenFp16Fp32(row_fp16, row_fp32);

            const score = dotFp32(q, row_fp32);
            if (heap_len < k) {
                denseHeapPush(heap, &heap_len, .{ .score = score, .idx = i });
            } else if (heap[0].score < score) {
                denseHeapReplaceMin(heap, heap_len, .{ .score = score, .idx = i });
            }
        }
        return heap_len;
    }

    fn fuseRankedIntoScratch(
        self: *VectorStore,
        dense_ranked: []const bm25_mod.Ranked,
        sparse_ranked: []const bm25_mod.Ranked,
        k: u32,
    ) []const bm25_mod.Ranked {
        const scratch = &self.hybrid_query_scratch;
        const stamp = scratch.currentStamp();
        scratch.advanceStamp();
        var seen_len: usize = 0;

        const lists = [_][]const bm25_mod.Ranked{ dense_ranked, sparse_ranked };
        for (lists) |lst| {
            for (lst, 0..) |entry, i| {
                const doc_idx: usize = entry.doc_idx;
                if (scratch.fuse_stamps[doc_idx] != stamp) {
                    scratch.fuse_stamps[doc_idx] = stamp;
                    scratch.fuse_scores[doc_idx] = 0.0;
                    scratch.seen_docs[seen_len] = entry.doc_idx;
                    seen_len += 1;
                }
                const rank: f32 = @floatFromInt(i + 1);
                scratch.fuse_scores[doc_idx] += 1.0 / (bm25_mod.RRF_K + rank);
            }
        }

        for (scratch.seen_docs[0..seen_len], 0..) |doc_idx, i| {
            scratch.fused_ranked[i] = .{
                .doc_idx = doc_idx,
                .score = scratch.fuse_scores[doc_idx],
            };
        }
        std.mem.sort(bm25_mod.Ranked, scratch.fused_ranked[0..seen_len], {}, struct {
            fn lt(_: void, a: bm25_mod.Ranked, b: bm25_mod.Ranked) bool {
                return a.score > b.score;
            }
        }.lt);

        return scratch.fused_ranked[0..@min(seen_len, @as(usize, k))];
    }

    fn populateLookupScratch(
        self: *VectorStore,
        scratch: []LookupScratchEntry,
        ranked: []const bm25_mod.Ranked,
        stamp: u32,
    ) void {
        _ = self;
        for (ranked, 0..) |r, i| {
            scratch[r.doc_idx] = .{
                .stamp = stamp,
                .rank = @intCast(i + 1),
                .score = r.score,
            };
        }
    }

    fn lookupScratchHit(
        self: *VectorStore,
        scratch: []const LookupScratchEntry,
        doc_idx: u32,
        stamp: u32,
    ) ?LookupScratchEntry {
        _ = self;
        const entry = scratch[doc_idx];
        if (entry.stamp != stamp) return null;
        return entry;
    }

    fn denseHeapPush(heap: []DenseHeapEntry, len: *usize, entry: DenseHeapEntry) void {
        std.debug.assert(len.* < heap.len);
        heap[len.*] = entry;
        denseHeapSiftUp(heap, len.*);
        len.* += 1;
    }

    fn denseHeapReplaceMin(heap: []DenseHeapEntry, len: usize, entry: DenseHeapEntry) void {
        std.debug.assert(len > 0);
        heap[0] = entry;
        denseHeapSiftDown(heap, len, 0);
    }

    fn denseHeapPopMin(heap: []DenseHeapEntry, len: *usize) DenseHeapEntry {
        std.debug.assert(len.* > 0);
        const out = heap[0];
        len.* -= 1;
        if (len.* > 0) {
            heap[0] = heap[len.*];
            denseHeapSiftDown(heap, len.*, 0);
        }
        return out;
    }

    fn denseHeapSiftUp(heap: []DenseHeapEntry, idx_init: usize) void {
        var idx = idx_init;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (heap[parent].score <= heap[idx].score) break;
            std.mem.swap(DenseHeapEntry, &heap[parent], &heap[idx]);
            idx = parent;
        }
    }

    fn denseHeapSiftDown(heap: []DenseHeapEntry, len: usize, idx_init: usize) void {
        var idx = idx_init;
        while (true) {
            const left = idx * 2 + 1;
            if (left >= len) break;
            const right = left + 1;
            var smallest = left;
            if (right < len and heap[right].score < heap[left].score) {
                smallest = right;
            }
            if (heap[idx].score <= heap[smallest].score) break;
            std.mem.swap(DenseHeapEntry, &heap[idx], &heap[smallest]);
            idx = smallest;
        }
    }

    // ========================================================================
    // Internal: config, meta replay, persistence
    // ========================================================================

    const LoadedCfg = struct { cfg: Config, model_id_buf: []u8 };

    fn loadOrInitConfig(
        allocator: std.mem.Allocator,
        dir: std.fs.Dir,
        want_n_dim: u32,
        want_model_id: []const u8,
    ) !LoadedCfg {
        if (dir.openFile("config.json", .{})) |f| {
            defer f.close();
            var buf: [4096]u8 = undefined;
            const n = try f.readAll(&buf);
            const parsed = try parseConfig(allocator, buf[0..n]);
            if (parsed.cfg.schema_version != SCHEMA_VERSION) {
                allocator.free(parsed.model_id_buf);
                return error.SchemaMismatch;
            }
            if (parsed.cfg.n_dim != want_n_dim) {
                allocator.free(parsed.model_id_buf);
                return error.NDimMismatch;
            }
            if (!std.mem.eql(u8, parsed.cfg.model_id, want_model_id)) {
                allocator.free(parsed.model_id_buf);
                return error.ModelMismatch;
            }
            return parsed;
        } else |e| switch (e) {
            error.FileNotFound => {},
            else => return e,
        }
        // New collection.
        const mid = try allocator.dupe(u8, want_model_id);
        return .{
            .cfg = .{
                .n_dim = want_n_dim,
                .model_id = mid,
                .created_at = std.time.timestamp(),
            },
            .model_id_buf = mid,
        };
    }

    fn parseConfig(allocator: std.mem.Allocator, json: []const u8) !LoadedCfg {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;

        const sv = obj.get("schema_version") orelse return error.CorruptConfig;
        const nd = obj.get("n_dim") orelse return error.CorruptConfig;
        const mid = obj.get("model_id") orelse return error.CorruptConfig;
        const norm = obj.get("normalized") orelse return error.CorruptConfig;
        const ca = obj.get("created_at") orelse return error.CorruptConfig;
        const nr = obj.get("n_rows") orelse return error.CorruptConfig;
        const na = obj.get("n_active") orelse return error.CorruptConfig;

        const mid_owned = try allocator.dupe(u8, mid.string);

        return .{
            .cfg = .{
                .schema_version = @intCast(sv.integer),
                .n_dim = @intCast(nd.integer),
                .model_id = mid_owned,
                .normalized = norm.bool,
                .created_at = ca.integer,
                .n_rows = @intCast(nr.integer),
                .n_active = @intCast(na.integer),
            },
            .model_id_buf = mid_owned,
        };
    }

    fn writeConfig(self: *VectorStore) !void {
        var dir = try std.fs.cwd().openDir(self.dir_path, .{});
        defer dir.close();
        var f = try dir.createFile("config.json", .{ .truncate = true });
        defer f.close();
        var buf: [4096]u8 = undefined;
        var fbs = std.io.fixedBufferStream(&buf);
        var w = fbs.writer();
        try w.print(
            "{{\"schema_version\":{d},\"n_dim\":{d},\"model_id\":\"{s}\",\"normalized\":{any},\"created_at\":{d},\"n_rows\":{d},\"n_active\":{d}}}\n",
            .{ self.cfg.schema_version, self.cfg.n_dim, self.cfg.model_id, self.cfg.normalized, self.cfg.created_at, self.cfg.n_rows, self.cfg.n_active },
        );
        try f.writeAll(fbs.getWritten());
    }

    fn replayMeta(self: *VectorStore) !void {
        // Read meta.jsonl in full, split on newlines. Files that stay under
        // a few hundred MB (our v1 target) load in tens of ms; bigger scale
        // triggers a streaming path we haven't needed yet.
        try self.meta_file.seekTo(0);
        const contents = try self.meta_file.readToEndAlloc(self.allocator, 1 << 30);
        defer self.allocator.free(contents);
        if (contents.len == 0) return;

        var it = std.mem.splitScalar(u8, contents, '\n');
        while (it.next()) |line| {
            if (line.len == 0) continue;
            try self.applyMetaLine(line);
        }
    }

    fn applyMetaLine(self: *VectorStore, line: []const u8) !void {
        // Very small JSON subset — we control the writer.
        // Parse via std.json since we're not in a hot path.
        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;

        if (obj.get("op")) |op| {
            if (std.mem.eql(u8, op.string, "delete")) {
                const id = obj.get("id") orelse return error.CorruptMeta;
                if (self.id_to_index.get(id.string)) |idx| {
                    if (!self.records.items[idx].deleted) {
                        self.records.items[idx].deleted = true;
                        if (self.cfg.n_active > 0) self.cfg.n_active -= 1;
                    }
                }
                return;
            }
        }

        // Full record. Metadata is stored as a JSON-escaped STRING (not a
        // nested object) to avoid re-serializing std.json.Value on reload.
        const id = obj.get("id") orelse return error.CorruptMeta;
        const doc_id = obj.get("doc_id") orelse return error.CorruptMeta;
        const chunk_idx = obj.get("chunk_idx") orelse return error.CorruptMeta;
        const text = obj.get("text") orelse return error.CorruptMeta;
        const metadata = obj.get("metadata") orelse return error.CorruptMeta;
        const hash = obj.get("hash") orelse return error.CorruptMeta;
        const offset = obj.get("offset") orelse return error.CorruptMeta;
        const deleted_v = obj.get("deleted") orelse return error.CorruptMeta;
        const ts = obj.get("ts") orelse return error.CorruptMeta;

        const metadata_str: []const u8 = switch (metadata) {
            .string => |s| s,
            else => "{}",
        };

        var hash_hex: [64]u8 = undefined;
        if (hash.string.len != 64) return error.CorruptMeta;
        @memcpy(&hash_hex, hash.string);

        const rec: Record = .{
            .id = try self.allocator.dupe(u8, id.string),
            .doc_id = try self.allocator.dupe(u8, doc_id.string),
            .chunk_idx = @intCast(chunk_idx.integer),
            .text = try self.allocator.dupe(u8, text.string),
            .metadata_json = try self.allocator.dupe(u8, metadata_str),
            .hash_hex = hash_hex,
            .offset = @intCast(offset.integer),
            .deleted = deleted_v.bool,
            .ts = ts.integer,
        };

        const idx = self.records.items.len;
        try self.records.append(self.allocator, rec);
        const stored = &self.records.items[idx];
        try self.id_to_index.put(stored.id, idx);
        try self.hash_to_index.put(stored.hash_hex, idx);
        if (stored.offset + 1 > self.cfg.n_rows) self.cfg.n_rows = stored.offset + 1;
    }

    fn appendMetaLine(self: *VectorStore, rec: Record) !void {
        var buf = std.ArrayList(u8){};
        defer buf.deinit(self.allocator);
        const w = buf.writer(self.allocator);
        try w.writeByte('{');
        try writeJsonField(w, "id", rec.id, true);
        try writeJsonField(w, "doc_id", rec.doc_id, true);
        try w.print("\"chunk_idx\":{d},", .{rec.chunk_idx});
        try writeJsonField(w, "text", rec.text, true);
        // Metadata stored as JSON-escaped string; round-trip is trivial.
        try writeJsonField(w, "metadata", rec.metadata_json, true);
        try writeJsonField(w, "hash", rec.hash_hex[0..], true);
        try w.print("\"offset\":{d},", .{rec.offset});
        try w.print("\"deleted\":{any},", .{rec.deleted});
        try w.print("\"ts\":{d}}}\n", .{rec.ts});

        try self.meta_file.seekFromEnd(0);
        try self.meta_file.writeAll(buf.items);
    }

    fn truncateDanglingVectors(self: *VectorStore) !void {
        const expected_bytes: u64 = self.cfg.n_rows * self.cfg.n_dim * 2;
        const actual_bytes = try self.vectors_file.getEndPos();
        if (actual_bytes > expected_bytes) {
            try self.vectors_file.setEndPos(expected_bytes);
        }
    }
};

// ============================================================================
// Math helpers — scalar. Can be SIMD-ized later without API change.
// ============================================================================

fn l2Normalize(v: []f32) void {
    var sq: f32 = 0.0;
    for (v) |x| sq += x * x;
    if (sq <= 0) return;
    const inv = 1.0 / @sqrt(sq);
    for (v) |*x| x.* *= inv;
}

fn dotFp32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var s: f32 = 0.0;
    for (a, b) |x, y| s += x * y;
    return s;
}

fn narrowFp32Fp16(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |x, *y| {
        const h: f16 = @floatCast(x);
        y.* = @bitCast(h);
    }
}

fn widenFp16Fp32(src: []const u16, dst: []f32) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |x, *y| {
        const h: f16 = @bitCast(x);
        y.* = @floatCast(h);
    }
}

// ============================================================================
// JSON helpers — small, controlled.
// ============================================================================

fn writeJsonField(w: anytype, key: []const u8, value: []const u8, comma: bool) !void {
    try w.writeByte('"');
    try w.writeAll(key);
    try w.writeAll("\":");
    try w.writeByte('"');
    try writeJsonEscaped(w, value);
    try w.writeByte('"');
    if (comma) try w.writeByte(',');
}

/// Append JSON-escaped `s` to `buf`. Sibling of writeJsonEscaped but for
/// ArrayList-backed writes so we don't conflate stream writers with owned
/// buffers.
fn writeJsonEscapedSlice(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    s: []const u8,
) !void {
    for (s) |c| {
        switch (c) {
            '"' => try buf.appendSlice(allocator, "\\\""),
            '\\' => try buf.appendSlice(allocator, "\\\\"),
            '\n' => try buf.appendSlice(allocator, "\\n"),
            '\r' => try buf.appendSlice(allocator, "\\r"),
            '\t' => try buf.appendSlice(allocator, "\\t"),
            0...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                var tmp: [8]u8 = undefined;
                const ed = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{c}) catch unreachable;
                try buf.appendSlice(allocator, ed);
            },
            else => try buf.append(allocator, c),
        }
    }
}

fn writeJsonEscaped(w: anytype, s: []const u8) !void {
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                var tmp: [6]u8 = undefined;
                _ = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{c}) catch unreachable;
                try w.writeAll(&tmp);
            },
            else => try w.writeByte(c),
        }
    }
}

fn sha256Hex(text: []const u8, out: *[64]u8) void {
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &h, .{});
    const hex = "0123456789abcdef";
    for (h, 0..) |b, i| {
        out[i * 2] = hex[b >> 4];
        out[i * 2 + 1] = hex[b & 0xF];
    }
}

// ============================================================================
// Tests
// ============================================================================

const testing = std.testing;

const CountingAllocator = struct {
    backing: std.mem.Allocator,
    alloc_count: u64 = 0,
    total_bytes_alloc: u64 = 0,

    fn init(backing: std.mem.Allocator) CountingAllocator {
        return .{ .backing = backing };
    }

    fn allocator(self: *CountingAllocator) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn reset(self: *CountingAllocator) void {
        self.alloc_count = 0;
        self.total_bytes_alloc = 0;
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.alloc_count += 1;
        self.total_bytes_alloc += len;
        return self.backing.rawAlloc(len, alignment, ret_addr);
    }

    fn resize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        return self.backing.rawResize(buf, alignment, new_len, ret_addr);
    }

    fn remap(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        return self.backing.rawRemap(buf, alignment, new_len, ret_addr);
    }

    fn free(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *CountingAllocator = @ptrCast(@alignCast(ctx));
        self.backing.rawFree(buf, alignment, ret_addr);
    }
};

fn makeTmpDir(allocator: std.mem.Allocator) ![]u8 {
    const ts = std.time.nanoTimestamp();
    const path = try std.fmt.allocPrint(allocator, "/tmp/zigllm_vstest_{d}", .{ts});
    std.fs.cwd().deleteTree(path) catch {};
    try std.fs.cwd().makePath(path);
    return path;
}

test "open + add + query round-trip" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }

    var store = try VectorStore.open(a, dir, .{ .n_dim = 4, .model_id = "test-model" });
    defer store.close();

    // Add three orthogonal-ish vectors.
    const inputs = [_]AddInput{
        .{ .text = "cat", .doc_id = "d1", .chunk_idx = 0 },
        .{ .text = "dog", .doc_id = "d1", .chunk_idx = 1 },
        .{ .text = "fish", .doc_id = "d2", .chunk_idx = 0 },
    };
    const v1 = [_]f32{ 1, 0, 0, 0 };
    const v2 = [_]f32{ 0, 1, 0, 0 };
    const v3 = [_]f32{ 0, 0, 1, 0 };
    const vecs = [_][]const f32{ &v1, &v2, &v3 };

    const res = try store.add(&inputs, &vecs, a);
    defer {
        for (res.ids) |id| a.free(id);
        a.free(res.ids);
    }
    try testing.expectEqual(@as(u32, 3), res.added);
    try testing.expectEqual(@as(u32, 0), res.skipped_existing);

    // Query with vector close to v2 → should return "dog" first.
    const q = [_]f32{ 0.1, 1.0, 0.05, 0.0 };
    const hits = try store.query(&q, 2, null, a);
    defer a.free(hits);

    try testing.expectEqual(@as(usize, 2), hits.len);
    try testing.expectEqualStrings("dog", hits[0].text);
    try testing.expect(hits[0].score > hits[1].score);
}

test "idempotent: same text twice is skipped" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }
    var store = try VectorStore.open(a, dir, .{ .n_dim = 4, .model_id = "test-model" });
    defer store.close();

    const inputs = [_]AddInput{ .{ .text = "hello" }, .{ .text = "hello" } };
    const v = [_]f32{ 1, 0, 0, 0 };
    const vecs = [_][]const f32{ &v, &v };
    const res = try store.add(&inputs, &vecs, a);
    defer {
        for (res.ids) |id| a.free(id);
        a.free(res.ids);
    }
    try testing.expectEqual(@as(u32, 1), res.added);
    try testing.expectEqual(@as(u32, 1), res.skipped_existing);
    try testing.expectEqualStrings(res.ids[0], res.ids[1]);
    try testing.expectEqual(@as(usize, 1), store.countActive());
}

test "delete by id → query skips it" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }
    var store = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
    defer store.close();

    const inputs = [_]AddInput{
        .{ .text = "a", .id = "id-a" },
        .{ .text = "b", .id = "id-b" },
    };
    const va = [_]f32{ 1, 0, 0 };
    const vb = [_]f32{ 0, 1, 0 };
    const vecs = [_][]const f32{ &va, &vb };
    const res = try store.add(&inputs, &vecs, a);
    defer {
        for (res.ids) |id| a.free(id);
        a.free(res.ids);
    }

    const to_del = [_][]const u8{"id-a"};
    const n = try store.deleteIds(&to_del);
    try testing.expectEqual(@as(u32, 1), n);
    try testing.expectEqual(@as(usize, 1), store.countActive());

    const q = [_]f32{ 1, 0, 0 };
    const hits = try store.query(&q, 2, null, a);
    defer a.free(hits);
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expectEqualStrings("b", hits[0].text);
}

test "persistence: reopen sees prior records" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }
    {
        var store = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
        defer store.close();
        const inputs = [_]AddInput{.{ .text = "persist-me", .id = "p1" }};
        const v = [_]f32{ 1, 2, 3 };
        const vecs = [_][]const f32{&v};
        const res = try store.add(&inputs, &vecs, a);
        for (res.ids) |id| a.free(id);
        a.free(res.ids);
    }
    // Reopen and verify.
    {
        var store = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
        defer store.close();
        try testing.expectEqual(@as(usize, 1), store.countActive());
        const q = [_]f32{ 1, 2, 3 };
        const hits = try store.query(&q, 1, null, a);
        defer a.free(hits);
        try testing.expectEqual(@as(usize, 1), hits.len);
        try testing.expectEqualStrings("persist-me", hits[0].text);
        try testing.expect(hits[0].score > 0.99); // normalized → dot = 1.0 modulo fp16
    }
}

test "model mismatch on reopen rejects" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }
    {
        var store = try VectorStore.open(a, dir, .{ .n_dim = 4, .model_id = "bge" });
        store.close();
    }
    // Wrong model should fail.
    const r = VectorStore.open(a, dir, .{ .n_dim = 4, .model_id = "other" });
    try testing.expectError(error.ModelMismatch, r);
    // Wrong dim should fail.
    const r2 = VectorStore.open(a, dir, .{ .n_dim = 8, .model_id = "bge" });
    try testing.expectError(error.NDimMismatch, r2);
}

test "k > count returns everything" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }
    var store = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
    defer store.close();
    const inputs = [_]AddInput{.{ .text = "one" }};
    const v = [_]f32{ 1, 0, 0 };
    const vecs = [_][]const f32{&v};
    const res = try store.add(&inputs, &vecs, a);
    for (res.ids) |id| a.free(id);
    a.free(res.ids);

    const q = [_]f32{ 1, 0, 0 };
    const hits = try store.query(&q, 10, null, a);
    defer a.free(hits);
    try testing.expectEqual(@as(usize, 1), hits.len);
}

test "delete + reopen: tombstone survives restart and meta.jsonl is valid" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }

    // Session 1: add, delete.
    {
        var store = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
        defer store.close();
        const inputs = [_]AddInput{
            .{ .text = "one", .id = "id-1" },
            .{ .text = "two", .id = "id-2" },
        };
        const va = [_]f32{ 1, 0, 0 };
        const vb = [_]f32{ 0, 1, 0 };
        const vecs = [_][]const f32{ &va, &vb };
        const res = try store.add(&inputs, &vecs, a);
        for (res.ids) |id| a.free(id);
        a.free(res.ids);

        const to_del = [_][]const u8{"id-1"};
        _ = try store.deleteIds(&to_del);
    }

    // Session 2: reopen, verify only id-2 is active AND an unrelated
    // query still succeeds (exercising the meta.jsonl replay path).
    {
        var store = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
        defer store.close();
        try testing.expectEqual(@as(usize, 1), store.countActive());

        const q = [_]f32{ 0, 1, 0 };
        const hits = try store.query(&q, 5, null, a);
        defer a.free(hits);
        try testing.expectEqual(@as(usize, 1), hits.len);
        try testing.expectEqualStrings("id-2", hits[0].id);
    }
}

test "delete by id with special characters (quotes, newline, backslash)" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }

    const weird_id = "id\"with\\quotes\nand-newline";
    var store = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
    {
        const inputs = [_]AddInput{.{ .text = "hi", .id = weird_id }};
        const v = [_]f32{ 1, 0, 0 };
        const vecs = [_][]const f32{&v};
        const res = try store.add(&inputs, &vecs, a);
        for (res.ids) |id| a.free(id);
        a.free(res.ids);

        const to_del = [_][]const u8{weird_id};
        const n = try store.deleteIds(&to_del);
        try testing.expectEqual(@as(u32, 1), n);
    }
    store.close();

    // Reopen must still parse the (now-tombstoned) meta.jsonl successfully.
    var store2 = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
    defer store2.close();
    try testing.expectEqual(@as(usize, 0), store2.countActive());
}

test "zero vector → score 0 (not NaN)" {
    const a = testing.allocator;
    const dir = try makeTmpDir(a);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        a.free(dir);
    }
    var store = try VectorStore.open(a, dir, .{ .n_dim = 3, .model_id = "m" });
    defer store.close();
    const inputs = [_]AddInput{.{ .text = "z" }};
    const zero = [_]f32{ 0, 0, 0 };
    const vecs = [_][]const f32{&zero};
    const res = try store.add(&inputs, &vecs, a);
    for (res.ids) |id| a.free(id);
    a.free(res.ids);

    const q = [_]f32{ 1, 2, 3 };
    const hits = try store.query(&q, 1, null, a);
    defer a.free(hits);
    try testing.expectEqual(@as(usize, 1), hits.len);
    try testing.expect(!std.math.isNan(hits[0].score));
    try testing.expectApproxEqAbs(@as(f32, 0.0), hits[0].score, 1e-6);
}

test "dense query steady-state reuses retained scratch without store allocator churn" {
    var guard = CountingAllocator.init(testing.allocator);
    const guarded = guard.allocator();
    const dir = try makeTmpDir(testing.allocator);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        testing.allocator.free(dir);
    }

    var store = try VectorStore.open(guarded, dir, .{ .n_dim = 4, .model_id = "test-model" });
    defer store.close();

    const inputs = [_]AddInput{
        .{ .text = "cat", .doc_id = "d1", .chunk_idx = 0 },
        .{ .text = "dog", .doc_id = "d1", .chunk_idx = 1 },
        .{ .text = "fish", .doc_id = "d2", .chunk_idx = 0 },
    };
    const v1 = [_]f32{ 1, 0, 0, 0 };
    const v2 = [_]f32{ 0, 1, 0, 0 };
    const v3 = [_]f32{ 0, 0, 1, 0 };
    const vecs = [_][]const f32{ &v1, &v2, &v3 };

    const res = try store.add(&inputs, &vecs, testing.allocator);
    defer {
        for (res.ids) |id| testing.allocator.free(id);
        testing.allocator.free(res.ids);
    }

    const q = [_]f32{ 0.1, 1.0, 0.05, 0.0 };
    const warm_hits = try store.query(&q, 2, null, testing.allocator);
    testing.allocator.free(warm_hits);

    guard.reset();
    const hits = try store.query(&q, 2, null, testing.allocator);
    defer testing.allocator.free(hits);
    try testing.expectEqual(@as(u64, 0), guard.alloc_count);
    try testing.expectEqual(@as(u64, 0), guard.total_bytes_alloc);
}

test "hybrid query steady-state reduces store allocator churn to sparse residue" {
    var guard = CountingAllocator.init(testing.allocator);
    const guarded = guard.allocator();
    const dir = try makeTmpDir(testing.allocator);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        testing.allocator.free(dir);
    }

    var store = try VectorStore.open(guarded, dir, .{ .n_dim = 4, .model_id = "test-model" });
    defer store.close();

    const inputs = [_]AddInput{
        .{ .text = "cat", .doc_id = "d1", .chunk_idx = 0 },
        .{ .text = "dog", .doc_id = "d1", .chunk_idx = 1 },
        .{ .text = "fish", .doc_id = "d2", .chunk_idx = 0 },
    };
    const v1 = [_]f32{ 1, 0, 0, 0 };
    const v2 = [_]f32{ 0, 1, 0, 0 };
    const v3 = [_]f32{ 0, 0, 1, 0 };
    const vecs = [_][]const f32{ &v1, &v2, &v3 };

    const res = try store.add(&inputs, &vecs, testing.allocator);
    defer {
        for (res.ids) |id| testing.allocator.free(id);
        testing.allocator.free(res.ids);
    }

    const q = [_]f32{ 0.1, 1.0, 0.05, 0.0 };
    const warm_hits = try store.queryHybrid(&q, "dog", 1, testing.allocator);
    testing.allocator.free(warm_hits);

    guard.reset();
    const hits = try store.queryHybrid(&q, "dog", 1, testing.allocator);
    defer testing.allocator.free(hits);
    try testing.expectEqualStrings("dog", hits[0].text);
    try testing.expect(guard.alloc_count > 0);
    try testing.expect(guard.alloc_count <= 3);
    try testing.expect(guard.total_bytes_alloc <= 256);
}

test "explain query steady-state reduces store allocator churn to sparse residue" {
    var guard = CountingAllocator.init(testing.allocator);
    const guarded = guard.allocator();
    const dir = try makeTmpDir(testing.allocator);
    defer {
        std.fs.cwd().deleteTree(dir) catch {};
        testing.allocator.free(dir);
    }

    var store = try VectorStore.open(guarded, dir, .{ .n_dim = 4, .model_id = "test-model" });
    defer store.close();

    const inputs = [_]AddInput{
        .{ .text = "cat", .doc_id = "d1", .chunk_idx = 0 },
        .{ .text = "dog", .doc_id = "d1", .chunk_idx = 1 },
        .{ .text = "fish", .doc_id = "d2", .chunk_idx = 0 },
    };
    const v1 = [_]f32{ 1, 0, 0, 0 };
    const v2 = [_]f32{ 0, 1, 0, 0 };
    const v3 = [_]f32{ 0, 0, 1, 0 };
    const vecs = [_][]const f32{ &v1, &v2, &v3 };

    const res = try store.add(&inputs, &vecs, testing.allocator);
    defer {
        for (res.ids) |id| testing.allocator.free(id);
        testing.allocator.free(res.ids);
    }

    const q = [_]f32{ 0.1, 1.0, 0.05, 0.0 };
    const warm_hits = try store.queryExplain(&q, "dog", 1, testing.allocator);
    testing.allocator.free(warm_hits);

    guard.reset();
    const hits = try store.queryExplain(&q, "dog", 1, testing.allocator);
    defer testing.allocator.free(hits);
    try testing.expectEqualStrings("dog", hits[0].text);
    try testing.expect(hits[0].dense_rank != null);
    try testing.expect(hits[0].sparse_rank != null);
    try testing.expect(guard.alloc_count > 0);
    try testing.expect(guard.alloc_count <= 3);
    try testing.expect(guard.total_bytes_alloc <= 256);
}
