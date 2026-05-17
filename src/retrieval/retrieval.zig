// retrieval.zig — barrel for the retrieval layer.
//
// Consumers should:
//   const retrieval = @import("retrieval");
//   const chunks = try retrieval.chunker.chunk(a, text, .{});
//   var store = try retrieval.vector_store.VectorStore.open(a, dir, .{...});

pub const chunker = @import("chunker.zig");
pub const vector_store = @import("vector_store.zig");
pub const analyzer = @import("analyzer.zig");
pub const dense_text = @import("dense_text.zig");
pub const bm25 = @import("bm25.zig");
pub const embed_cache = @import("embed_cache.zig");
pub const embedders = @import("embedders.zig");
pub const embed_provider = @import("embed_provider.zig");
pub const embed_scheduler = @import("embed_scheduler.zig");
pub const embed_async_scheduler = @import("embed_async_scheduler.zig");
pub const embed_router = @import("embed_router.zig");
// WT-C3 rerank — dense re-ranker over BM25 first-stage candidates.
pub const rerank = @import("rerank.zig");

pub const Chunk = chunker.Chunk;
pub const ChunkOptions = chunker.Options;
pub const VectorStore = vector_store.VectorStore;
pub const Record = vector_store.Record;
pub const Hit = vector_store.Hit;
pub const AddInput = vector_store.AddInput;
pub const AddResult = vector_store.AddResult;
pub const AnalyzerKind = analyzer.AnalyzerKind;
pub const AnalyzerSpec = analyzer.AnalyzerSpec;
pub const DenseTextPrepared = dense_text.Prepared;
pub const BM25Index = bm25.BM25Index;
pub const EmbedCache = embed_cache.EmbedCache;
pub const Profile = embedders.Profile;
pub const Spec = embedders.Spec;
pub const Provider = embed_provider.Provider;
pub const EmbedRequest = embed_provider.Request;
pub const EmbedResult = embed_provider.Result;
pub const EmbedJob = embed_provider.Job;
pub const Scheduler = embed_scheduler.Scheduler;
pub const AsyncScheduler = embed_async_scheduler.AsyncScheduler;
pub const Router = embed_router.Router;

test {
    _ = chunker;
    _ = vector_store;
    _ = analyzer;
    _ = dense_text;
    _ = bm25;
    _ = embed_cache;
    _ = embedders;
    _ = embed_provider;
    _ = embed_scheduler;
    _ = embed_async_scheduler;
    _ = embed_router;
    _ = rerank; // WT-C3 rerank
}
