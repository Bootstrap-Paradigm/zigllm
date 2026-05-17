"""03: JSON auto-grammar. 'respond in JSON' triggers server-side grammar."""
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from zigllm_client import ZigllmClient  # noqa: E402


def main() -> int:
    port = int(os.environ.get("ZIGLLM_PORT", "8123"))
    client = ZigllmClient(port=port)

    prompt = (
        "Give me a single JSON object describing a fruit with fields "
        "name (string), color (string), and weight_g (integer). "
        "Respond in JSON only, no prose."
    )
    content = client.chat(
        [{"role": "user", "content": prompt}],
        max_tokens=96,
        temperature=0.0,
    )
    print("raw reply:", content)

    # Strip optional ```json fences if the model emits them.
    text = content.strip()
    fence = re.match(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    # Take first {...} block if the server appended trailing whitespace etc.
    first = text.find("{")
    last = text.rfind("}")
    if first < 0 or last <= first:
        print("FAIL: no JSON object in reply")
        return 1
    snippet = text[first : last + 1]

    try:
        obj = json.loads(snippet)
    except json.JSONDecodeError as e:
        print(f"FAIL: reply is not valid JSON: {e}")
        return 1

    if not isinstance(obj, dict):
        print("FAIL: top-level value is not an object")
        return 1
    print("parsed:", obj)
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
