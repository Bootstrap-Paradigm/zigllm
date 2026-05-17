# Grammar-constrained output in zigllm

zigllm serve supports two mechanisms for constraining model output to
a formal grammar:

1. **Explicit grammar** — client sends GBNF text in the `grammar`
   field of the request body. Takes precedence over auto-detection.
2. **Auto-detection** — server scans the user prompt for phrases
   that unambiguously ask for a structured output and selects a
   built-in grammar.

Both paths route through the same grammar compile cache (8-slot LRU)
so repeated requests with the same grammar pay the ~200 ms compile
cost only once.

## Auto-detected formal modes

When no explicit `grammar` is sent and the prompt contains an
unambiguous phrase, the server auto-enables one of these grammars:

| mode | trigger phrases (examples) | output shape |
|---|---|---|
| `json` | "respond in JSON", "as a JSON object", "valid JSON" | `{...}` |
| `sql` | "write a SQL query", "SQL statement", "output SQL" | `SELECT ... ;` |
| `yaml` | "output YAML", "YAML format" | `key: value` lines |
| `regex` | "provide a regex", "regular expression" | regex literal |
| `markdown_table` | "return as a markdown table" | pipe-delimited rows |
| `python` | "write a Python function" | `def ...:` |
| `bash` | "bash script", "shell script" | `#!/bin/bash\n...` |
| `html` | "respond in HTML", "HTML snippet" | `<...>` |
| `toml` | "write TOML config", "TOML format" | `[section]\nkey=value` |
| `ini` | "write INI", "INI file" | `[section]\nkey=value` |
| `csv` | "as CSV", "CSV output" | `field,field,...` |

The needle lists are hand-curated for precision over recall — we'd
rather miss a borderline phrasing than over-fire on a prompt that
merely mentions JSON. Priority ordering: more specific modes checked
first (SQL > most > JSON), because JSON's phrasings have the most
collisions with general text.

To force auto-detection OFF, send `grammar: ""` or provide your own
explicit grammar.

## Explicit grammar (GBNF)

Send `grammar` as a string in the request body. GBNF docs:
<https://github.com/ggerganov/llama.cpp/tree/master/grammars>.

Known gotchas (learned the hard way):

1. **Trailing newline required.** A rule without a final `\n` emits
   `parse: error parsing grammar: expecting newline or end`. Always
   end the grammar with `\n`.

2. **JSON-escaped content is automatically decoded.** `\n`, `\"`,
   `\\` etc. in the wire JSON body are converted to real newlines,
   quotes, and backslashes before GBNF compile.

3. **Char class gotchas:** unescaped `]` inside `[...]` crashes the
   parser. Use explicit alternation: `"[" | "]"` rather than
   `[\[\]]`. Same for `\\` inside char classes.

4. **Trailing backslash in alternation** fails: `body ::= x | "\\"`
   immediately before `\n`. Drop the literal-backslash alternative
   if you don't need it; most formal modes don't.

## Grammar compile cache

Server caches up to 8 compiled grammar prototypes keyed by FNV-1a
hash of the (unescaped) BNF text. LRU eviction.

- First request with a new grammar: ~200 ms compile overhead.
- Subsequent requests with the same grammar: <1 ms clone overhead.
- After 8+ distinct grammars: oldest is evicted + freed cleanly.

Observe via `GET /metrics/grammar_cache` (see `docs/METRICS.md`).

## JSON mode (OpenAI-compat)

Clients can also set `response_format: {"type": "json_object"}` in
the request body. This is equivalent to auto-detected `json` mode —
the same default JSON grammar is applied.

## Custom grammar example

```json
{
  "messages": [{"role": "user", "content": "pick a color"}],
  "max_tokens": 5,
  "grammar": "root ::= (\"red\" | \"blue\" | \"green\") \"\\n\"\n"
}
```

Response will be exactly one of `red`, `blue`, `green` followed by a
newline.

## Adding a new formal mode

The pattern (2026-04-17 convention):

1. Extend `FormalIntent` enum in `src/modes/serve.zig`.
2. Add a 10-15 phrase needle list to `detectFormalIntent`.
3. Add a grammar constant (keep permissive — admit any valid
   output the model might emit in extensions like CTEs for SQL).
4. Add a switch arm mapping the new intent to the grammar.
5. Verify server log does NOT emit `parse: error parsing grammar`
   on an intent-prompted request.
6. Add an A/B test to `scripts/bench_formal_modes_ext.sh`.

Each new mode is ~50-80 LOC total.
