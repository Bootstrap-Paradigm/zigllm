"""01: non-streaming hello world against zigllm."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from zigllm_client import ZigllmClient  # noqa: E402


def main() -> int:
    port = int(os.environ.get("ZIGLLM_PORT", "8123"))
    client = ZigllmClient(port=port)
    content, usage = client.chat_with_usage(
        [{"role": "user", "content": "Say hello in exactly three words."}],
        max_tokens=32,
        temperature=0.0,
    )
    print("reply:", content.strip())
    print("usage:", usage)
    if not content.strip():
        print("FAIL: empty reply")
        return 1
    if int(usage.get("completion_tokens", 0)) <= 0:
        print("FAIL: zero completion_tokens")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
