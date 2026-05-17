"""05: prefix cache hit. Same 400-char prefix → cached_tokens>0 on 2nd call."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from zigllm_client import ZigllmClient, ZigllmError  # noqa: E402


def chat_with_retry(client, messages, **kw):
    """Retry on transient 503 'Server busy' (slot still releasing from prior request)."""
    last = None
    for attempt in range(6):
        try:
            return client.chat_with_usage(messages, **kw)
        except ZigllmError as e:
            last = e
            if "503" not in str(e):
                raise
            time.sleep(0.25 * (attempt + 1))
    raise last  # type: ignore[misc]


def main() -> int:
    port = int(os.environ.get("ZIGLLM_PORT", "8123"))
    client = ZigllmClient(port=port)

    # Shared 400+ character system prompt. Identical bytes on both calls so
    # the server's prefix cache can hit on the second request.
    long_system = (
        "You are a precise assistant. Follow every instruction exactly. "
        "When responding, be brief and direct. If the user asks a math "
        "question, answer with a single number. If the user asks for a "
        "fact, answer with one short sentence. Never apologize, never "
        "add disclaimers, never add chit-chat. You speak only English. "
        "You are deterministic under temperature zero. Your outputs are "
        "consumed by automated tests, so consistency matters more than "
        "creativity. Do not invent context that was not provided."
    )
    assert len(long_system) >= 400, f"prefix only {len(long_system)} chars, need >=400"
    print(f"shared prefix length: {len(long_system)} chars")

    messages_a = [
        {"role": "system", "content": long_system},
        {"role": "user", "content": "What is 7 plus 8?"},
    ]
    messages_b = [
        {"role": "system", "content": long_system},
        {"role": "user", "content": "What is the capital of France?"},
    ]

    content1, usage1 = chat_with_retry(client, messages_a, max_tokens=16, temperature=0.0)
    print("call 1 reply:", content1.strip())
    print("call 1 usage:", usage1)

    # Give server a moment to release the slot + finalize prefix cache entry.
    time.sleep(0.3)

    content2, usage2 = chat_with_retry(client, messages_b, max_tokens=16, temperature=0.0)
    print("call 2 reply:", content2.strip())
    print("call 2 usage:", usage2)

    cached2 = int(usage2.get("cached_tokens", 0))
    prompt2 = int(usage2.get("prompt_tokens", 0))
    if cached2 <= 0:
        print(f"FAIL: cached_tokens on second call is {cached2}, expected >0")
        print("(hint: server must be started with --prefix-cache)")
        return 1
    if cached2 > prompt2:
        print(f"FAIL: cached_tokens {cached2} > prompt_tokens {prompt2}")
        return 1
    print(f"PASS: second call reused {cached2}/{prompt2} prompt tokens from cache")
    return 0


if __name__ == "__main__":
    sys.exit(main())
