"""Minimal Python client for the zigllm HTTP server.

Pure stdlib (urllib + json). Python 3.8+. No third-party dependencies.

The zigllm server speaks an OpenAI-compatible Chat Completions API:
  POST /v1/chat/completions  (stream=false -> JSON; stream=true -> SSE)
  GET  /v1/models
  GET  /metrics/paged_kv_state
  GET  /metrics/batch_state
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Tuple


class ZigllmError(RuntimeError):
    """Raised on HTTP or protocol errors from the zigllm server."""


class ZigllmClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 8123, timeout: float = 120.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.base_url = f"http://{host}:{port}"

    # ---------- internal helpers ----------

    def _post_json(self, path: str, payload: Dict[str, Any]) -> urllib.request.addinfourl:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raise ZigllmError(f"HTTP {e.code} on {path}: {e.read().decode('utf-8', 'replace')}") from e
        except urllib.error.URLError as e:
            raise ZigllmError(f"connection error to {self.base_url}{path}: {e}") from e

    def _get_json(self, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(self.base_url + path, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise ZigllmError(f"HTTP {e.code} on {path}: {e.read().decode('utf-8', 'replace')}") from e
        except urllib.error.URLError as e:
            raise ZigllmError(f"connection error to {self.base_url}{path}: {e}") from e

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        stream: bool,
        max_tokens: int,
        temperature: float,
        grammar: Optional[str],
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": bool(stream),
        }
        if grammar is not None:
            payload["grammar"] = grammar
        return payload

    def _iter_sse_events(self, resp) -> Iterator[Dict[str, Any]]:
        """Yield parsed JSON objects from an SSE stream. Stops on `[DONE]`."""
        buf = b""
        while True:
            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n\n" in buf:
                event, buf = buf.split(b"\n\n", 1)
                for raw_line in event.split(b"\n"):
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    if not data:
                        continue
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        # Malformed chunk — skip rather than crash the caller.
                        continue

    # ---------- public API ----------

    def chat(
        self,
        messages: List[Dict[str, str]],
        stream: bool = False,
        max_tokens: int = 256,
        temperature: float = 0.0,
        grammar: Optional[str] = None,
    ) -> str:
        """Send a chat completion request. Returns the full text."""
        if stream:
            return "".join(
                self.chat_stream(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    grammar=grammar,
                )
            )
        content, _ = self.chat_with_usage(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            grammar=grammar,
        )
        return content

    def chat_with_usage(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        grammar: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Non-streaming chat. Returns (content, usage)."""
        payload = self._build_payload(messages, False, max_tokens, temperature, grammar)
        resp = self._post_json("/v1/chat/completions", payload)
        with resp:
            body = json.loads(resp.read().decode("utf-8"))
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ZigllmError(f"unexpected response shape: {body!r}") from e
        usage = body.get("usage", {}) or {}
        return content, usage

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        grammar: Optional[str] = None,
    ) -> Iterator[str]:
        """Streaming chat. Yields each content delta as it arrives."""
        payload = self._build_payload(messages, True, max_tokens, temperature, grammar)
        resp = self._post_json("/v1/chat/completions", payload)
        with resp:
            for event in self._iter_sse_events(resp):
                # Server emits two event flavours:
                #   {"choices":[{"delta":{"content":"..."}}]}
                #   {"usage":{...}}                          (final metadata)
                choices = event.get("choices")
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    yield piece

    def stream_with_usage(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        grammar: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Streaming chat that also returns the final usage block."""
        payload = self._build_payload(messages, True, max_tokens, temperature, grammar)
        resp = self._post_json("/v1/chat/completions", payload)
        pieces: List[str] = []
        usage: Dict[str, Any] = {}
        with resp:
            for event in self._iter_sse_events(resp):
                if "usage" in event and "choices" not in event:
                    usage = event["usage"] or {}
                    continue
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    pieces.append(piece)
        return "".join(pieces), usage

    def models(self) -> List[str]:
        """Return the list of model ids advertised by /v1/models."""
        body = self._get_json("/v1/models")
        return [m.get("id", "") for m in body.get("data", [])]

    def metrics(self, name: str) -> Dict[str, Any]:
        """Fetch a /metrics/<name> snapshot. name in {paged_kv_state, batch_state}."""
        if name not in ("paged_kv_state", "batch_state"):
            raise ValueError(f"unknown metrics endpoint: {name!r}")
        return self._get_json(f"/metrics/{name}")
