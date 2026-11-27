"""Concrete LLM providers.

- OllamaClient: the default; local open models via Ollama's /api/chat.
- OpenAICompatClient: any OpenAI-compatible server (vLLM, LM Studio, llama.cpp server,
  or a hosted API). Lets the reviewer plug in a different judge model with no code change.

Both use plain httpx-free `urllib` so we don't add an HTTP dependency just for two POSTs.
"""
from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional

from .base import LLMClient, LLMError, UsageMeter

log = logging.getLogger(__name__)


def _opener(url: str) -> urllib.request.OpenerDirector:
    """Never route a local model server through a corporate HTTP(S) proxy."""
    host = urllib.parse.urlparse(url).hostname or ""
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _post_json(url: str, payload: dict[str, Any], timeout: float, headers: Optional[dict[str, str]] = None) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with _opener(url).open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "ignore")[:500]
        raise LLMError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Cannot reach LLM server at {url}: {exc.reason}") from exc


class OllamaClient(LLMClient):
    provider = "ollama"

    def __init__(self, model: str, base_url: str, temperature: float = 0.1, timeout: float = 180,
                 num_ctx: int = 8192, meter: Optional[UsageMeter] = None):
        super().__init__(model, temperature, meter)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.num_ctx = num_ctx

    def _chat(self, messages, json_mode, temperature):
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": self.num_ctx, "seed": 7},
        }
        if json_mode:
            payload["format"] = "json"
        data = _post_json(f"{self.base_url}/api/chat", payload, self.timeout)
        text = data.get("message", {}).get("content", "")
        return text, int(data.get("prompt_eval_count", 0)), int(data.get("eval_count", 0))

    def health(self) -> tuple[bool, str]:
        try:
            with _opener(self.base_url).open(f"{self.base_url}/api/tags", timeout=5) as resp:
                tags = json.loads(resp.read())
            names = [m.get("name", "") for m in tags.get("models", [])]
            if not any(n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in names):
                return False, f"Ollama is up but model '{self.model}' is not pulled. Run: ollama pull {self.model}"
            return True, "ok"
        except Exception as exc:  # noqa: BLE001 - health check reports any failure
            return False, f"Ollama not reachable at {self.base_url}: {exc}"


class OpenAICompatClient(LLMClient):
    provider = "openai"

    def __init__(self, model: str, base_url: str, api_key: str = "", temperature: float = 0.1,
                 timeout: float = 180, meter: Optional[UsageMeter] = None):
        super().__init__(model, temperature, meter)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _chat(self, messages, json_mode, temperature):
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = _post_json(f"{self.base_url}/chat/completions", payload, self.timeout, headers)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Unexpected response shape: {str(data)[:300]}") from exc
        usage = data.get("usage", {})
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    def health(self) -> tuple[bool, str]:
        return True, "not checked"
