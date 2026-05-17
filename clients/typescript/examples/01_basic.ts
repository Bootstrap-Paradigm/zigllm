// 01: non-streaming hello world against zigllm.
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

  const { content, usage } = await withRetry(() => client.chatWithUsage(
    [{ role: "user", content: "Say hello in exactly three words." }],
    { maxTokens: 32, temperature: 0.0 },
  ));
  console.log("reply:", content.trim());
  console.log("usage:", usage);

  if (!content.trim()) {
    console.log("FAIL: empty reply");
    return 1;
  }
  if ((usage.completion_tokens ?? 0) <= 0) {
    console.log("FAIL: zero completion_tokens");
    return 1;
  }
  console.log("PASS");
  return 0;
}

main().then((rc) => process.exit(rc)).catch((e) => {
  console.error("ERROR:", e);
  process.exit(1);
});
