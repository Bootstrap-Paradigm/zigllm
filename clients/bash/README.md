# zigllm bash client

Pure `bash` + `curl` + `jq` CLI for the zigllm HTTP server. If `jq` is
missing, falls back to `python3 -c json.tool`. No other deps.

## Usage

```
zigllm chat "hello world"
zigllm chat --stream "tell me a joke"
zigllm chat --max-tokens 50 --temperature 0.7 "write a haiku"
zigllm chat --system "You are terse." "explain TCP"
zigllm chat --grammar 'root ::= "yes" | "no"' "is the sky blue?"
zigllm chat --model-endpoint http://host:port "..."
zigllm models
zigllm metrics paged_kv_state          # or batch_state | grammar_cache | serve_summary
```

Default endpoint: `http://127.0.0.1:8123` (override via `ZIGLLM_ENDPOINT` env
var or `--model-endpoint` flag).

The server auto-enables JSON / SQL / YAML / etc. grammar when the prompt
contains trigger phrases ("respond in JSON", "write a SQL query"). Pass an
explicit `--grammar '...'` to override with a custom GBNF.

## End-to-end test

```
bash clients/bash/tests/run_all.sh
```

Starts `zigllm serve` on port 8171 (override with `ZIGLLM_PORT`) against
`Qwen2.5-1.5B-Instruct-Q4_K_M.gguf`, waits for `/v1/models` to respond,
runs the 5-scenario demo and prints PASS/FAIL per scenario.

The demo covers: (1) non-streaming, (2) streaming, (3) JSON auto-grammar,
(4) SQL auto-grammar, (5) prefix-cache hit on the second call.
