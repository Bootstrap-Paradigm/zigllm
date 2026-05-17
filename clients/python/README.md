# zigllm Python client

Tiny stdlib-only client for the zigllm HTTP server. OpenAI-compatible
`POST /v1/chat/completions` plus a few zigllm-specific metrics endpoints.

## Install

None. Python 3.8+, standard library only. Copy `zigllm_client.py` wherever
you like and import it.

## Quickstart

```python
from zigllm_client import ZigllmClient

client = ZigllmClient(port=8140)

# blocking
reply = client.chat([{"role": "user", "content": "hello"}])
print(reply)

# streaming
for piece in client.chat_stream([{"role": "user", "content": "count to 5"}]):
    print(piece, end="", flush=True)

# usage block (prompt_tokens, completion_tokens, cached_tokens, ...)
content, usage = client.chat_with_usage([{"role": "user", "content": "hi"}])

# server introspection
print(client.models())
print(client.metrics("paged_kv_state"))
```

## API

| method | description |
|---|---|
| `chat(messages, stream=False, max_tokens=256, temperature=0, grammar=None)` | returns full text (joined chunks if stream=True) |
| `chat_stream(messages, ...)` | yields each content delta |
| `chat_with_usage(messages, ...)` | non-streaming; returns `(text, usage)` |
| `stream_with_usage(messages, ...)` | streaming; returns `(text, usage)` after `[DONE]` |
| `models()` | list of model ids from `/v1/models` |
| `metrics(name)` | `name` in `{paged_kv_state, batch_state}` |

Auto-grammar (JSON, SQL, YAML, regex, markdown, python, bash) is server-side:
just phrase the request clearly ("respond in JSON", "write a SQL query ..."),
no client flag required. If you want a custom GBNF grammar, pass `grammar=...`.

## Examples

`examples/` has five end-to-end scripts:

- `01_basic.py` — non-streaming hello world + usage assertion
- `02_streaming.py` — prints each SSE delta as it arrives
- `03_json_mode.py` — triggers JSON auto-grammar, `json.loads` the reply
- `04_sql_mode.py` — triggers SQL auto-grammar, asserts `SELECT ...`
- `05_cached_prompt.py` — sends a 400-char shared system prompt twice,
  asserts `usage.cached_tokens > 0` on the second call (needs
  `--prefix-cache` on the server)

## End-to-end test

```
bash clients/python/tests/run_all.sh
```

Starts `zigllm serve` on port 8140 against
`models/gguf/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`, waits for `/v1/models` to
respond, runs all five examples, and prints per-example PASS/FAIL.

Override with `ZIGLLM_PORT=xxxx` if 8140 is busy.
