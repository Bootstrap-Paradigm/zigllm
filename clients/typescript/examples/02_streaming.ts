// 02: streaming. Print each SSE delta as it arrives.
import { ZigllmClient, ZigllmError } from "../zigllm_client.ts";

async function openStream(client: ZigllmClient) {
  // Retry opening the stream on transient 503. The server releases slots
  // asynchronously so a cold back-to-back POST can be denied.
  let last: unknown;
  for (let i = 0; i < 6; i += 1) {
    try {
      const gen = client.chatStream(
        [{ role: "user", content: "Count from one to five." }],
        { maxTokens: 48, temperature: 0.0 },
      );
      const first = await gen.next();
      return { gen, first };
    } catch (e) {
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

  const pieces: string[] = [];
  let chunkCount = 0;
  const t0 = Date.now();
  const { gen, first } = await openStream(client);
  const emit = (piece: string) => {
    process.stdout.write(piece);
    pieces.push(piece);
    chunkCount += 1;
  };
  if (!first.done && first.value) emit(first.value);
  for await (const piece of gen) {
    emit(piece);
  }
  process.stdout.write("\n");
  const elapsed = (Date.now() - t0) / 1000;

  const text = pieces.join("");
  console.log(`chunks: ${chunkCount}  total_chars: ${text.length}  elapsed: ${elapsed.toFixed(2)}s`);
  if (!text.trim()) {
    console.log("FAIL: empty streamed reply");
    return 1;
  }
  if (chunkCount < 2) {
    console.log("FAIL: streaming produced fewer than 2 chunks (looks buffered)");
    return 1;
  }
  console.log("PASS");
  return 0;
}

main().then((rc) => process.exit(rc)).catch((e) => {
  console.error("ERROR:", e);
  process.exit(1);
});
