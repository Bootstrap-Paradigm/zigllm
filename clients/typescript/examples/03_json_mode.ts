// 03: JSON auto-grammar. "respond in JSON" triggers server-side grammar.
import { ZigllmClient, ZigllmError } from "../zigllm_client.ts";

async function withRetry<T>(fn: () => Promise<T>, tries = 6): Promise<T> {
  let last: unknown;
  for (let i = 0; i < tries; i += 1) {
    try { return await fn(); }
    catch (e) {
      last = e;
      if (!(e instanceof ZigllmError) || e.status !== 503) throw e;
      await new Promise((r) => setTimeout(r, 250 * (i + 1)));
    }
  }
  throw last;
}

async function main(): Promise<number> {
  const port = Number(process.env.ZIGLLM_PORT ?? "8170");
  const client = new ZigllmClient({ port });

  const prompt =
    "Give me a single JSON object describing a fruit with fields " +
    "name (string), color (string), and weight_g (integer). " +
    "Respond in JSON only, no prose.";

  const content = await withRetry(() => client.chat(
    [{ role: "user", content: prompt }],
    { maxTokens: 96, temperature: 0.0 },
  ));
  console.log("raw reply:", content);

  let text = content.trim();
  const fence = text.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/);
  if (fence) text = fence[1].trim();

  const first = text.indexOf("{");
  const last = text.lastIndexOf("}");
  if (first < 0 || last <= first) {
    console.log("FAIL: no JSON object in reply");
    return 1;
  }
  const snippet = text.slice(first, last + 1);

  let obj: unknown;
  try {
    obj = JSON.parse(snippet);
  } catch (e) {
    console.log(`FAIL: reply is not valid JSON: ${(e as Error).message}`);
    return 1;
  }
  if (typeof obj !== "object" || obj === null || Array.isArray(obj)) {
    console.log("FAIL: top-level value is not an object");
    return 1;
  }
  console.log("parsed:", obj);
  console.log("PASS");
  return 0;
}

main().then((rc) => process.exit(rc)).catch((e) => {
  console.error("ERROR:", e);
  process.exit(1);
});
