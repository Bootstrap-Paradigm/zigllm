// Minimal TypeScript client for the zigllm HTTP server.
// Zero npm runtime dependencies. Uses built-in fetch (Node 18+ or browsers).
//
// The zigllm server speaks an OpenAI-compatible Chat Completions API:
//   POST /v1/chat/completions   (stream=false -> JSON; stream=true -> SSE)
//   GET  /v1/models
//   GET  /metrics/<name>         name in {paged_kv_state, batch_state,
//                                         grammar_cache, serve_summary}

export type Role = "system" | "user" | "assistant";
export interface Message {
  role: Role;
  content: string;
}

export interface ChatOpts {
  maxTokens?: number;
  temperature?: number;
  grammar?: string;
  stream?: boolean;
  signal?: AbortSignal;
}

export interface Usage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  cached_tokens?: number;
  [k: string]: number | undefined;
}

export class ZigllmError extends Error {
  constructor(message: string, public status?: number) {
    super(message);
    this.name = "ZigllmError";
  }
}

const METRICS_NAMES = new Set([
  "paged_kv_state",
  "batch_state",
  "grammar_cache",
  "serve_summary",
]);

export class ZigllmClient {
  readonly baseUrl: string;
  readonly timeoutMs: number;

  constructor(opts: { host?: string; port?: number; baseUrl?: string; timeoutMs?: number } = {}) {
    if (opts.baseUrl) {
      this.baseUrl = opts.baseUrl.replace(/\/+$/, "");
    } else {
      const host = opts.host ?? "127.0.0.1";
      const port = opts.port ?? 8123;
      this.baseUrl = `http://${host}:${port}`;
    }
    this.timeoutMs = opts.timeoutMs ?? 120_000;
  }

  // ---------- internal ----------

  private buildPayload(messages: Message[], opts: ChatOpts, stream: boolean): Record<string, unknown> {
    const payload: Record<string, unknown> = {
      messages,
      max_tokens: opts.maxTokens ?? 256,
      temperature: opts.temperature ?? 0.0,
      stream,
    };
    if (opts.grammar !== undefined) payload.grammar = opts.grammar;
    return payload;
  }

  private async post(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), this.timeoutMs);
    if (signal) signal.addEventListener("abort", () => ctrl.abort(), { once: true });
    let resp: Response;
    try {
      resp = await fetch(this.baseUrl + path, {
        method: "POST",
        headers: { "Content-Type": "application/json", "Connection": "close" },
        body: JSON.stringify(body),
        signal: ctrl.signal,
        // Disable undici keep-alive; the zigllm server is a simple non-keepalive HTTP/1.1
        // server and connection reuse causes "Server busy" false positives.
        keepalive: false,
      });
    } catch (e) {
      clearTimeout(timer);
      throw new ZigllmError(`connection error to ${this.baseUrl}${path}: ${(e as Error).message}`);
    }
    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      clearTimeout(timer);
      throw new ZigllmError(`HTTP ${resp.status} on ${path}: ${txt}`, resp.status);
    }
    // NOTE: timer stays live until body is read; caller drains resp then timer gets GC'd.
    // For streaming we clear on generator close via the finally block below.
    (resp as Response & { __timer?: ReturnType<typeof setTimeout> }).__timer = timer;
    return resp;
  }

  private clearTimer(resp: Response): void {
    const t = (resp as Response & { __timer?: ReturnType<typeof setTimeout> }).__timer;
    if (t) clearTimeout(t);
  }

  private async *iterSSE(resp: Response): AsyncGenerator<Record<string, unknown>> {
    if (!resp.body) throw new ZigllmError("response has no body");
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let idx: number;
        while ((idx = buf.indexOf("\n\n")) !== -1) {
          const event = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          for (const raw of event.split("\n")) {
            const line = raw.trim();
            if (!line.startsWith("data:")) continue;
            const data = line.slice(5).trim();
            if (data === "[DONE]") return;
            if (!data) continue;
            try {
              yield JSON.parse(data) as Record<string, unknown>;
            } catch {
              // skip malformed chunk
            }
          }
        }
      }
    } finally {
      this.clearTimer(resp);
      reader.releaseLock();
    }
  }

  // ---------- public ----------

  async chat(messages: Message[], opts: ChatOpts = {}): Promise<string> {
    if (opts.stream) {
      let out = "";
      for await (const piece of this.chatStream(messages, opts)) out += piece;
      return out;
    }
    const r = await this.chatWithUsage(messages, opts);
    return r.content;
  }

  async chatWithUsage(messages: Message[], opts: ChatOpts = {}): Promise<{ content: string; usage: Usage }> {
    const payload = this.buildPayload(messages, opts, false);
    const resp = await this.post("/v1/chat/completions", payload, opts.signal);
    try {
      const body = (await resp.json()) as {
        choices?: Array<{ message?: { content?: string } }>;
        usage?: Usage;
      };
      const content = body.choices?.[0]?.message?.content;
      if (typeof content !== "string") {
        throw new ZigllmError(`unexpected response shape: ${JSON.stringify(body)}`);
      }
      return { content, usage: body.usage ?? {} };
    } finally {
      this.clearTimer(resp);
    }
  }

  async *chatStream(messages: Message[], opts: ChatOpts = {}): AsyncGenerator<string> {
    const payload = this.buildPayload(messages, opts, true);
    const resp = await this.post("/v1/chat/completions", payload, opts.signal);
    for await (const event of this.iterSSE(resp)) {
      const choices = event.choices as Array<{ delta?: { content?: string } }> | undefined;
      if (!choices || choices.length === 0) continue;
      const piece = choices[0]?.delta?.content;
      if (typeof piece === "string" && piece.length > 0) yield piece;
    }
  }

  async streamWithUsage(messages: Message[], opts: ChatOpts = {}): Promise<{ content: string; usage: Usage }> {
    const payload = this.buildPayload(messages, opts, true);
    const resp = await this.post("/v1/chat/completions", payload, opts.signal);
    const pieces: string[] = [];
    let usage: Usage = {};
    for await (const event of this.iterSSE(resp)) {
      if (event.usage && !event.choices) {
        usage = (event.usage as Usage) ?? {};
        continue;
      }
      const choices = event.choices as Array<{ delta?: { content?: string } }> | undefined;
      if (!choices || choices.length === 0) continue;
      const piece = choices[0]?.delta?.content;
      if (typeof piece === "string" && piece.length > 0) pieces.push(piece);
    }
    return { content: pieces.join(""), usage };
  }

  async models(): Promise<string[]> {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), this.timeoutMs);
    try {
      const resp = await fetch(this.baseUrl + "/v1/models", { signal: ctrl.signal });
      if (!resp.ok) {
        const txt = await resp.text().catch(() => "");
        throw new ZigllmError(`HTTP ${resp.status} on /v1/models: ${txt}`, resp.status);
      }
      const body = (await resp.json()) as { data?: Array<{ id?: string }> };
      return (body.data ?? []).map((m) => m.id ?? "");
    } finally {
      clearTimeout(timer);
    }
  }

  async metrics(name: string): Promise<Record<string, unknown>> {
    if (!METRICS_NAMES.has(name)) {
      throw new Error(`unknown metrics endpoint: ${name}`);
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), this.timeoutMs);
    try {
      const resp = await fetch(`${this.baseUrl}/metrics/${name}`, { signal: ctrl.signal });
      if (!resp.ok) {
        const txt = await resp.text().catch(() => "");
        throw new ZigllmError(`HTTP ${resp.status} on /metrics/${name}: ${txt}`, resp.status);
      }
      return (await resp.json()) as Record<string, unknown>;
    } finally {
      clearTimeout(timer);
    }
  }
}
