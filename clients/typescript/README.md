# zigllm TypeScript client

Tiny zero-dependency TS client for the zigllm HTTP server. Uses built-in
`fetch` (Node 18+ or modern browsers). OpenAI-compatible chat completions
plus the zigllm metrics endpoints.

## Install

No runtime deps. Copy `zigllm_client.ts` wherever you like and import it.
`tsx` is only needed for running the examples directly; a bundler or plain
`tsc` output also works.

## Quickstart

```ts
import { ZigllmClient } from "./zigllm_client.ts";

const client = new ZigllmClient({ port: 8170 });

// blocking
const reply = await client.chat([{ role: "user", content: "hello" }]);
console.log(reply);

// streaming
for await (const piece of client.chatStream([{ role: "user", content: "count to 5" }])) {
  process.stdout.write(piece);
}

// usage block
const { content, usage } = await client.chatWithUsage([{ role: "user", content: "hi" }]);

// server introspection
console.log(await client.models());
console.log(await client.metrics("paged_kv_state"));
```

## API

| method | description |
|---|---|
| `chat(messages, opts?)` | returns full text (`opts.stream=true` joins chunks) |
| `chatStream(messages, opts?)` | async generator of content deltas |
| `chatWithUsage(messages, opts?)` | non-streaming; `{content, usage}` |
| `streamWithUsage(messages, opts?)` | streaming; returns aggregated text + final usage |
| `models()` | list of model ids from `/v1/models` |
| `metrics(name)` | `name` in `{paged_kv_state, batch_state, grammar_cache, serve_summary}` |

`ChatOpts`: `{ maxTokens?, temperature?, grammar?, stream?, signal? }`. Server
auto-grammar (JSON/SQL/YAML/...) is triggered by prompt phrasing; no client
flag required.

## Examples

Five end-to-end scripts in `examples/` mirror the Python client:
`01_basic`, `02_streaming`, `03_json_mode`, `04_sql_mode`, `05_cached_prompt`.

## End-to-end test

```
bash clients/typescript/tests/run_all.sh
```

Starts `zigllm serve` on port 8170 (override via `ZIGLLM_PORT`), waits for
`/v1/models`, runs all five examples. Uses `tsx` as the TS runner; looks in
`node_modules/.bin/tsx`, then `$PATH`, then `npx --yes tsx`. If none are
available, install once via `npm install` in this directory or `npm i -g tsx`.
