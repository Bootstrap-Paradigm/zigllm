"""04: SQL auto-grammar. 'write a SQL query' triggers server-side grammar."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from zigllm_client import ZigllmClient  # noqa: E402


def main() -> int:
    port = int(os.environ.get("ZIGLLM_PORT", "8123"))
    client = ZigllmClient(port=port)

    prompt = (
        "Write a SQL query that selects the name and age columns "
        "from a table called users where age is greater than 18. "
        "Return only the SQL query, no explanation."
    )
    content = client.chat(
        [{"role": "user", "content": prompt}],
        max_tokens=96,
        temperature=0.0,
    )
    print("raw reply:", content)

    text = content.strip()
    fence = re.match(r"```(?:sql)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()

    # Find the first SELECT keyword (case-insensitive) in the reply.
    m = re.search(r"\bSELECT\b", text, flags=re.IGNORECASE)
    if not m:
        print("FAIL: reply does not contain a SELECT statement")
        return 1

    sql = text[m.start() :].strip()
    if not sql.upper().startswith("SELECT"):
        print("FAIL: extracted text does not start with SELECT")
        return 1

    print("sql:", sql)
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
