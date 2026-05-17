# zigllm deployment guide

Runtime recipes for Docker, Linux systemd, and macOS launchd. All referenced
files live in `experiments/zigllm/deploy/`.

## Prerequisites

Zig 0.15.2 (ziglang.org), a llama.cpp-compatible GGUF model, and optionally
Docker 24+ / `docker compose` v2 / Prometheus. Binary output: single
ELF/Mach-O (~15 MB) at `zig-out/bin/zigllm`.

## Local dev run

```sh
cd experiments/zigllm
zig build -Doptimize=ReleaseFast
./zig-out/bin/zigllm serve --model /path/to/model.gguf --port 8080
```

The server binds `127.0.0.1:8080`. Put a reverse proxy in front for external
traffic.

## Listener contract

zigllm is the model process, not the edge gateway. Treat the HTTP listener as
an internal service endpoint unless you have explicitly placed a trusted proxy
or firewall in front of it.

| Mode | Flags | Who owns bind/backlog | When to use |
| --- | --- | --- | --- |
| Safe default | none | zigllm binds `127.0.0.1:$PORT` | local dev, reverse proxy on same host |
| Explicit direct bind | `--bind ADDR` | zigllm binds exactly `ADDR:$PORT` | controlled private networks or explicit operator-owned address |
| Wildcard direct bind | `--bind-all` | zigllm binds `0.0.0.0:$PORT` | only behind a trusted perimeter; `--bind` still wins if both are set |
| Socket activation | `--listen-fd 3` | supervisor owns bind, backlog, socket options, and listener lifecycle | systemd-style deployments where the service should inherit a prepared listener |

- `127.0.0.1` remains the safe default. Use `--bind 0.0.0.0` only behind a
  reverse proxy or other controlled perimeter.
- TLS termination, API key / JWT auth, IP allowlisting, WAF, and rate limiting
  belong in nginx, Envoy, Caddy, Traefik, or a platform ingress layer rather
  than the zigllm worker itself.
- If zigllm owns the socket directly, tune backlog with `--listen-backlog N`.
  If systemd owns the socket, tune `Backlog=` in the `.socket` unit instead.
- Direct-bind mode keeps `SO_REUSEADDR` enabled by default for restart-friendly
  behaviour; disable it only deliberately with `--no-reuse-address`.
- Graceful shutdown means: stop accepting new sockets, let in-flight SSE or
  non-streaming requests drain, then exit before the supervisor timeout.
- Socket activation is live for systemd-style inherited fd `3` via
  `zigllm serve --listen-fd 3`.
- `SO_REUSEPORT` remains explicit via `--reuse-port` so port-sharing is never
  an accidental stdlib side effect.

## Docker

```sh
# from repo root
docker build -f experiments/zigllm/deploy/Dockerfile -t zigllm:latest .
docker run --rm -p 8080:8080 -v $(pwd)/models:/models:ro zigllm:latest

# or via compose
docker compose -f experiments/zigllm/deploy/docker-compose.yml up -d
```

Expected image: ~40–60 MB runtime (bookworm-slim + ~15 MB zigllm, statically
linked against llama.cpp/ggml). Resource footprint for 7B Q4 GGUF: ~4.5 GB
RAM, CPU-saturated during decode. CPU-only on Linux — no Metal/MFA/MLX. See
the Dockerfile header for the current build.zig Linux caveat.

## Linux systemd

```sh
sudo useradd --system --no-create-home --shell /usr/sbin/nologin zigllm
sudo install -m 0755 ./zig-out/bin/zigllm /usr/local/bin/zigllm
sudo mkdir -p /var/lib/zigllm /var/log/zigllm
sudo chown zigllm:zigllm /var/lib/zigllm /var/log/zigllm
sudo cp /path/to/model.gguf /var/lib/zigllm/model.gguf
sudo cp deploy/zigllm.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now zigllm
```

Logs: `journalctl -u zigllm -f`. Hardening flags (`NoNewPrivileges`,
`ProtectSystem=strict`, `ProtectHome`, `PrivateTmp`, etc.) are set in the unit.
This particular unit is the direct-bind template. If you want supervisor-owned
bind/backlog, use `deploy/zigllm.socket` +
`deploy/zigllm-socket-activated.service` instead.

### Linux systemd socket activation

```sh
sudo cp deploy/zigllm.socket /etc/systemd/system/
sudo cp deploy/zigllm-socket-activated.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now zigllm.socket
```

In this mode the `.socket` unit owns bind address, backlog, and `ReusePort=`.
The service inherits fd `3` and starts with `--listen-fd 3`.

## macOS launchd

```sh
sudo install -m 0755 ./zig-out/bin/zigllm /usr/local/bin/zigllm
sudo mkdir -p /usr/local/var/zigllm
sudo cp /path/to/model.gguf /usr/local/var/zigllm/model.gguf
mkdir -p ~/Library/LaunchAgents
cp deploy/launchd/com.zigllm.server.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.zigllm.server.plist
launchctl kickstart -k gui/$(id -u)/com.zigllm.server
```

Logs: `/var/log/zigllm.{out,err}.log`. macOS defaults to ggml here;
Metal/MFA needs extra env vars not covered in this guide.
This template still launches directly. launchd socket activation is not wired
yet because its socket handoff model is not the same as the simple systemd
`fd 3` contract that zigllm currently supports.

## Reverse proxy (nginx)

Terminate TLS, proxy to zigllm's loopback listener. SSE streaming requires
`proxy_buffering off`.

```nginx
server {
    listen 443 ssl http2;
    server_name llm.example.com;
    ssl_certificate     /etc/ssl/certs/llm.pem;
    ssl_certificate_key /etc/ssl/private/llm.key;
    proxy_read_timeout  600s;
    proxy_send_timeout  600s;
    location / {
        proxy_pass         http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header   Host $host;
        proxy_set_header   X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_buffering    off;
        proxy_cache        off;
    }
}
```

## Monitoring

See [`docs/METRICS.md`](METRICS.md) for full endpoint semantics. Prometheus
scrape target lives at `GET /metrics/prom`; a drop-in config is at
`deploy/prometheus-scrape-config.yaml`:

```yaml
scrape_configs:
  - job_name: 'zigllm'
    scrape_interval: 15s
    metrics_path: /metrics/prom
    static_configs:
      - targets: ['zigllm:8080']
```

JSON diagnostics: `/metrics/{paged_kv_state,batch_state,grammar_cache,serve_summary}`. `serve_summary` now also surfaces the resolved template contract and page-budget contract, including `max_template_render_bytes`, `prefix_cache_tokens_per_template`, `min_prefix_register_tokens`, `headroom_requests`, `max_requests`, `pool_pages`, and live `free_pages` / `utilization_pct`. `paged_kv_state` now carries the same page-budget contract truth needed to interpret the live page/table dump, including `max_inflight_requests` and `headroom_requests`.

Prometheus now also exposes the same page-budget geometry and live counters:

- `zigllm_page_budget_headroom_requests`
- `zigllm_page_budget_max_requests`
- `zigllm_page_budget_pool_pages`
- `zigllm_page_budget_free_pages`
- `zigllm_page_budget_utilization_pct`
- `zigllm_page_budget_{admitted,rejected,released}_total`
- `zigllm_page_budget_reject_reason_total{reason=...}`

For ready-made dashboard + alerts, see `deploy/grafana/`.

## Health check

Liveness + readiness: `curl -fsS http://localhost:8080/v1/models`. Weights
load at startup, so a 200 means the model is resident.

## Backups

- **Model files** — read-only at runtime; back up once at provisioning.
- **Response log** — `/tmp/zigllm_responses.jsonl` default (override with
  `--log-path`). `/tmp` is `PrivateTmp` under systemd, so redirect to
  `/var/log/zigllm/responses.jsonl` and rotate via logrotate (50 MB, 7 keep).
- No database, no persistent cache; state is the model file plus request scope.

## Upgrades

Zero-migration; no on-disk state beyond the model file. Stop, swap binary,
start:

```sh
sudo systemctl stop zigllm
sudo install -m 0755 ./zig-out/bin/zigllm /usr/local/bin/zigllm
sudo systemctl start zigllm
```

On macOS: `launchctl bootout` + reinstall binary + `launchctl bootstrap`.

## Troubleshooting

1. **`model file not found`** — `--model` must be an absolute path readable
   by the service user (`zigllm` for systemd). Inside Docker mount `/models`,
   not `/model`.
2. **HTTP 503 on `/v1/chat/completions`** — backpressure. All
   `--max-concurrent` slots busy or `--admission-policy page-budget` pool
   exhausted. Raise `--max-concurrent`, increase
   `--page-budget-headroom-requests`, or add replicas. Check
   `/metrics/serve_summary` and `/metrics/prom` before guessing which one is
   actually saturated.
3. **OOM with a 7B model** — Q4_K_M ~4.5 GB, Q8 ~7.5 GB. Check `MemoryMax=`
   or container memory limit and keep `n_ctx` sane (default 4096).
4. **`framework not found: Metal` on Linux build** — current `build.zig`
   assumes macOS; gate Metal/MFA/MLX on `target.result.os.tag == .macos`.
5. **`Address already in use` on :8080** — `lsof -i :8080` to find the owner
   or pass `--port 9090`.
6. **HTTP `413` or `message_count_exceeded`** — the request died in the
   ingress contract before tokenization. For `serve`, tune
   `--max-http-body-bytes` and `--max-request-messages` deliberately; for
   `serve-embed`, only `--max-http-body-bytes` applies. Defaults remain
   conservative (64 KiB chat body, 64 chat messages, 4 MiB embed body).
7. **Template render overflow or weak prefix reuse** — the request hit the
   template contract, not the KV layer. Check the startup banner for the
   resolved `ServeTemplateCapacity`, then tune `--max-template-render-bytes`,
   `--max-template-tokens`, or `--min-prefix-register-tokens` as needed.
   `--min-prefix-register-tokens` is the prefix auto-register gate; it is no
   longer hard-coded to `64`.
