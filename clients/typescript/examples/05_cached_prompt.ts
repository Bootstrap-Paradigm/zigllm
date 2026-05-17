// 05: prefix cache hit. Same >=400-char system prefix -> cached_tokens>0 on 2nd call.
import { ZigllmClient, ZigllmError, type Message, type ChatOpts, type Usage } from "../zigllm_client.ts";

async function chatWithRetry(
  client: ZigllmClient,
  messages: Message[],
  opts: ChatOpts,
): Promise<{ content: string; usage: Usage }> {
  let last: unknown;
  for (let attempt = 0; attempt < 6; attempt += 1) {
    try {
      return await client.chatWithUsage(messages, opts);
    } catch (e) {
      last = e;
      if (!(e instanceof ZigllmError) || e.status !== 503) throw e;
      await new Promise((r) => setTimeout(r, 250 * (attempt + 1)));
    }
  }
  throw last;
}

async function main(): Promise<number> {
  const port = Number(process.env.ZIGLLM_PORT ?? "8170");
  const client = new ZigllmClient({ port });

  const longSystem =
    "You are a precise assistant. Follow every instruction exactly. " +
    "When responding, be brief and direct. If the user asks a math " +
    "question, answer with a single number. If the user asks for a " +
    "fact, answer with one short sentence. Never apologize, never " +
    "add disclaimers, never add chit-chat. You speak only English. " +
    "You are deterministic under temperature zero. Your outputs are " +
    "consumed by automated tests, so consistency matters more than " +
    "creativity. Do not invent context that was not provided.";

  if (longSystem.length < 400) {
    console.log(`FAIL: prefix only ${longSystem.length} chars, need >=400`);
    return 1;
  }
  console.log(`shared prefix length: ${longSystem.length} chars`);

  const messagesA: Message[] = [
    { role: "system", content: longSystem },
    { role: "user", content: "What is 7 plus 8?" },
  ];
  const messagesB: Message[] = [
    { role: "system", content: longSystem },
    { role: "user", content: "What is the capital of France?" },
  ];

  const r1 = await chatWithRetry(client, messagesA, { maxTokens: 16, temperature: 0.0 });
  console.log("call 1 reply:", r1.content.trim());
  console.log("call 1 usage:", r1.usage);

  await new Promise((r) => setTimeout(r, 300));

  const r2 = await chatWithRetry(client, messagesB, { maxTokens: 16, temperature: 0.0 });
  console.log("call 2 reply:", r2.content.trim());
  console.log("call 2 usage:", r2.usage);

  const cached2 = Number(r2.usage.cached_tokens ?? 0);
  const prompt2 = Number(r2.usage.prompt_tokens ?? 0);
  if (cached2 <= 0) {
    console.log(`FAIL: cached_tokens on second call is ${cached2}, expected >0`);
    console.log("(hint: server must be started with --prefix-cache)");
    return 1;
  }
  if (cached2 > prompt2) {
    console.log(`FAIL: cached_tokens ${cached2} > prompt_tokens ${prompt2}`);
    return 1;
  }
  console.log(`PASS: second call reused ${cached2}/${prompt2} prompt tokens from cache`);
  return 0;
}

main().then((rc) => process.exit(rc)).catch((e) => {
  console.error("ERROR:", e);
  process.exit(1);
});
