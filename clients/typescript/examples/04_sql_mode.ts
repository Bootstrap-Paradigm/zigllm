// 04: SQL auto-grammar. "write a SQL query" triggers server-side grammar.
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
    "Write a SQL query that selects the name and age columns " +
    "from a table called users where age is greater than 18. " +
    "Return only the SQL query, no explanation.";

  const content = await withRetry(() => client.chat(
    [{ role: "user", content: prompt }],
    { maxTokens: 96, temperature: 0.0 },
  ));
  console.log("raw reply:", content);

  let text = content.trim();
  const fence = text.match(/^```(?:sql)?\s*([\s\S]*?)\s*```$/);
  if (fence) text = fence[1].trim();

  const m = text.match(/\bSELECT\b/i);
  if (!m || m.index === undefined) {
    console.log("FAIL: reply does not contain a SELECT statement");
    return 1;
  }
  const sql = text.slice(m.index).trim();
  if (!/^SELECT/i.test(sql)) {
    console.log("FAIL: extracted text does not start with SELECT");
    return 1;
  }
  console.log("sql:", sql);
  console.log("PASS");
  return 0;
}

main().then((rc) => process.exit(rc)).catch((e) => {
  console.error("ERROR:", e);
  process.exit(1);
});
