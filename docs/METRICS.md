# zigllm observability endpoints

All `/metrics/*` endpoints return JSON. No auth, no rate limit —
intended for scrape by Prometheus/Vector/Grafana Agent via a thin
adapter or direct curl.

## `GET /metrics/grammar_cache`

Grammar compile cache state. Tracks whether the LRU is effective:
high hit rate = grammars being reused, high eviction count = churn.

### Schema v1 (current, foundation; serve.zig wire-up pending)

The `schema_version` field is the source of truth for which shape
clients should expect. Adding a field bumps the version; old clients
continue to read the fields they know.

```json
{
  "schema_version": 1,
  "bucket_count": 64,
  "max_entries": 32,
  "memory_budget_bytes": 268435456,
  "active_entries": 2,
  "hits": 47,
  "misses": 12,
  "inserts": 2,
  "evictions": 4,
  "invalidations": 0,
  "memory_bytes_current": 65536,
  "memory_bytes_peak": 262144
}
```

Emitted by `GrammarCache.writeMetricsJson` from
`src/spec/grammar_cache.zig`. Every field maps 1-to-1 to the
`CacheMetrics` struct; clients may parse lazily.

### Legacy schema (pre-Wave 7.1 v1 cache inside serve.zig)

For the existing `serve.zig` 8-slot inline cache the JSON used
field names `max_slots / active_slots / total_hits / total_misses /
total_evictions / entries[]`. That shape remains alive until the T5
arrow cut-over swaps serve.zig onto `grammar_cache.zig` v2.

```json
{
  "max_slots": 8,
  "active_slots": 2,
  "total_hits": 47,
  "total_misses": 12,
  "total_evictions": 4,
  "entries": [
    {"slot": 0, "hash": "0x0d610dc4c3b0f048", "last_used_ms_ago": 1238},
    {"slot": 1, "hash": "0xfd6a9240e147b3d5", "last_used_ms_ago": 100}
  ]
}
```

Counters are server-lifetime (reset on restart). Atomic under
concurrent access.

**Interpretation:**
- `active_slots == max_slots` + rising `evictions` → too few
  cache slots for the workload; consider recompile with larger
  `MAX_GRAMMAR_CACHE`.
- `active_slots < max_slots` + high hit rate → cache is healthy.
- Many slots with `last_used_ms_ago` > some-large-value → stale
  entries; LRU eviction is working.

## `GET /metrics/serve_summary`

Aggregate view. Cheap to poll.

```json
{
  "max_concurrent": 4,
  "grammar_cache": {
    "hits": 47, "misses": 12, "evictions": 4, "active": 2
  },
  "prefix_cache_enabled": true,
  "admission_policy": "none"
}
```

- `max_concurrent` — effective concurrency cap from
  `--max-concurrent` (default 4, max comptime ceiling 16).
- `grammar_cache` — mirror of `/metrics/grammar_cache` aggregates.
- `prefix_cache_enabled` — `true` when serve was started with
  `--prefix-cache`.
- `admission_policy` — "none" or "page-budget".

## `GET /metrics/paged_kv_state`

Snapshot of the Resource Algebra page pool. Only meaningful when
`--admission-policy page-budget` is enabled; otherwise returns an
empty diagnostic snapshot.

Fields (subject to change across releases — inspect live output):
```
total_pages, pages_used, pages_free, max_requests, active_requests,
per_request_pages, last_invariant_check
```

## `GET /metrics/batch_state`

Snapshot of the decode batch builder. Useful for profiling
throughput vs batching efficiency.

Fields:
```
n_entries, n_tokens, max_batch_tokens, sessions_resident,
last_decode_ns
```

## Recommended alerting

- `grammar_cache.total_evictions` increasing at >10/min in
  steady state → cache too small for workload.
- `prefix_cache_enabled=true` but client sees `cached_tokens=0`
  across many identical-prefix requests → template cache
  auto-register gated off or KV budget too tight.
- `serve_summary.max_concurrent` drift from expected value
  → startup flag wiring bug.

## Scrape example (curl)

```bash
watch -n 5 'curl -s http://127.0.0.1:8080/metrics/serve_summary | python3 -m json.tool'
```

## Python client access

```python
from zigllm_client import ZigllmClient
c = ZigllmClient("127.0.0.1", 8080)
print(c.metrics("grammar_cache"))
```

## Grafana / Prometheus integration

A drop-in scrape config, Grafana dashboard, and Prometheus alerting rules
ship under [`deploy/grafana/`](../deploy/grafana/):

- `dashboard.json` — import into Grafana 10+ (Dashboards -> Import). Panels
  cover grammar-cache hit ratio, event rates, occupancy vs capacity, server
  config gauges, and firing alerts.
- `alert_rules.yml` — four rules:
  `ZigllmGrammarCacheThrash`, `ZigllmGrammarCacheStarved`,
  `ZigllmGrammarColdRate` (all `severity: warn`) and `ZigllmServerDown`
  (`severity: critical`). Reference from `rule_files:` in `prometheus.yml`.
- `README.md` — import + load instructions and the Prometheus metric table.

The scrape target itself is `GET /metrics/prom` (Prometheus text exposition
format); the scrape stanza lives at
[`deploy/prometheus-scrape-config.yaml`](../deploy/prometheus-scrape-config.yaml).
