"""02: streaming example. Prints each delta as it arrives."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from zigllm_client import ZigllmClient  # noqa: E402


def main() -> int:
    port = int(os.environ.get("ZIGLLM_PORT", "8123"))
    client = ZigllmClient(port=port)

    chunks = []
    chunk_count = 0
    t0 = time.time()
    for piece in client.chat_stream(
        [{"role": "user", "content": "Count from one to five."}],
        max_tokens=48,
        temperature=0.0,
    ):
        sys.stdout.write(piece)
        sys.stdout.flush()
        chunks.append(piece)
        chunk_count += 1
    sys.stdout.write("\n")
    elapsed = time.time() - t0

    text = "".join(chunks)
    print(f"chunks: {chunk_count}  total_chars: {len(text)}  elapsed: {elapsed:.2f}s")
    if not text.strip():
        print("FAIL: empty streamed reply")
        return 1
    if chunk_count < 2:
        print("FAIL: streaming produced fewer than 2 chunks (looks buffered)")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
