# zigllm HTTP API

The zigllm serve binary exposes an OpenAI-compatible Chat Completions
API plus a small set of observability endpoints. This doc is the
single reference for production clients.

## Base URL

`http://<host>:<port>` — default `127.0.0.1:8080`. Set via
`--port N` at serve start.

## Endpoints

### POST `/v1/chat/completions`

OpenAI-compatible chat completions. Accepts JSON body, returns
either a single JSON object (`stream: false`) or an SSE event stream
(`stream: true`).

**Request body:**

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Say hi."}
  ],
  "max_tokens": 256,
  "temperature": 0,
  "stream": false,
  "grammar": "optional BNF grammar text",
  "user_id": "optional client identifier",
  "cache_control": false,
  "ttl": 300
}
```

Fields:
- `messages` — required. Array of role+content pairs. `role` ∈
  {system, user, assistant, tool}.
- `max_tokens` — max completion tokens. Default 2048. Clamped to
  [1, 8192].
- `temperature` — default 0 (greedy). >0 enables top-k (40) + top-p
  (0.9) + dist sampling.
- `stream` — default **true** (preserves legacy behaviour). Set
  `false` for a single JSON response.
- `grammar` — GBNF text. Takes precedence over auto-grammar
  detection. JSON-wire escapes (`\n`, `\"`) are unescaped
  server-side before GBNF compile.
- `user_id` — optional. Used for per-user LoRA routing and
  response logging.
- `cache_control` — legacy context-caching flag. Separate from the
  prefix cache (which is automatic when server started with
  `--prefix-cache`).
- `ttl` — cache entry TTL in seconds (1-3600). Default 300.

**Non-streaming response (`stream: false`):**

```json
{
  "id": "chatcmpl-zigllm",
  "object": "chat.completion",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Hello! How can I help?"},
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 14,
    "completion_tokens": 8,
    "total_tokens": 22,
    "cached_tokens": 0
  }
}
```

`usage.cached_tokens` surfaces prefix-cache hits. 0 on cold requests,
>0 when the request's prompt prefix matched a cached template.

**Streaming response (`stream: true`):**

SSE event-stream. Each data event is a JSON chunk:

```
data: {"choices":[{"delta":{"content":"Hello"}}]}

data: {"choices":[{"delta":{"content":"! How"}}]}

data: {"choices":[{"delta":{"content":" can I help?"}}]}

data: {"usage":{"prompt_tokens":14,"completion_tokens":8,"total_tokens":22,"cached_tokens":0}}

data: [DONE]
```

The final `usage` event arrives just before `[DONE]`.

**Error responses:**

- `503 Service Unavailable` + body `Server busy` — concurrency cap
  reached. Retry with backoff.
- `500 Internal Server Error` — prompt tokenization or chat
  template failure. Usually means malformed input.
- `400 Bad Request` — `No messages in body`.

### GET `/v1/models`

```json
{"data":[{"id":"default","object":"model","owned_by":"local"}]}
```

The server always serves one model. `id` is literally `"default"`
(not the GGUF filename).

### GET `/metrics/paged_kv_state`

Snapshot of the paged KV cache pool state (admission + scheduler
internal counters). Requires `--admission-policy page-budget`.

### GET `/metrics/batch_state`

Snapshot of the decode batch builder state (number of sessions
resident, token occupancy).

### GET `/metrics/grammar_cache`

Grammar compile cache statistics. See `docs/METRICS.md` for schema.

### GET `/metrics/serve_summary`

Aggregate serve-time view: max concurrency, feature flags, grammar
cache counters. See `docs/METRICS.md` for schema.

## Auto-detected formal output modes

When the client does NOT provide an explicit `grammar` field, the
server scans the user message for phrases that clearly ask for a
structured output and auto-enables a default grammar. See
`docs/GRAMMAR_GUIDE.md` for the full list and trigger phrases.

## Concurrency

Stream connections are capped at `--max-concurrent N` (default 4,
max 16). Additional requests get `503 Server busy`. Real clients
should retry with exponential backoff.

## Server startup flags summary

```
--model PATH         required — GGUF file
--port N             default 8080
--n-ctx N            context size (default 4096)
--system "..."       system prompt
--prefix-cache       enable template cache + auto-register
--max-concurrent N   effective concurrency cap (default 4, max 16)
--admission-policy   none|page-budget (default none)
--flash-attn MODE    auto|on|off (default auto; legacy true|false still accepted)
--warmup             pre-load weights to GPU
--lora-path PATH     LoRA adapter
```
