"""Provider-agnostic LLM interface.

Every factory stage talks to an `LLMClient`, never to Ollama directly, so swapping the model
(or provider) is a config change. The one piece of real logic here is `complete_json`:
small open models frequently wrap JSON in prose or emit trailing commas, so we extract,
validate against a pydantic model, and on failure send the validation error back once
as a repair turn. If the repair also fails we raise - we never invent a fallback value.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from abc import ABC, abstractmethod
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class BudgetExceeded(LLMError):
    pass


class UsageMeter:
    """Thread-safe token/call counter shared by all clients of one factory run."""

    def __init__(self, budget: Optional[int] = None):
        self.budget = budget
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0
        self.seconds = 0.0
        self._lock = threading.Lock()

    def add(self, prompt: int, completion: int, seconds: float) -> None:
        with self._lock:
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.calls += 1
            self.seconds += seconds

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def check(self) -> None:
        if self.budget and self.total > self.budget:
            raise BudgetExceeded(f"Token budget {self.budget} exceeded ({self.total} used)")

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total,
            "llm_seconds": round(self.seconds, 1),
            "budget": self.budget,
        }


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model response."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Find the outermost {...} or [...] span.
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON object found in model output")
    start = min(starts)
    closer = "}" if text[start] == "{" else "]"
    end = text.rfind(closer)
    if end <= start:
        raise ValueError("unterminated JSON in model output")
    candidate = text[start : end + 1]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)  # trailing commas
    return json.loads(candidate)


class LLMClient(ABC):
    provider: str = "abstract"

    def __init__(self, model: str, temperature: float = 0.1, meter: Optional[UsageMeter] = None):
        self.model = model
        self.temperature = temperature
        self.meter = meter or UsageMeter()

    @abstractmethod
    def _chat(self, messages: list[dict[str, str]], json_mode: bool, temperature: float) -> tuple[str, int, int]:
        """Return (text, prompt_tokens, completion_tokens)."""

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False, temperature: Optional[float] = None) -> str:
        import time

        self.meter.check()
        t0 = time.time()
        text, p, c = self._chat(messages, json_mode, self.temperature if temperature is None else temperature)
        self.meter.add(p, c, time.time() - t0)
        return text

    def complete(self, prompt: str, system: str = "", **kw: Any) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.chat(msgs, **kw)

    def complete_json(self, prompt: str, model: Type[T], system: str = "", temperature: Optional[float] = None) -> T:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        last_err = ""
        for attempt in range(2):
            raw = self.chat(msgs, json_mode=True, temperature=temperature)
            try:
                data = extract_json(raw)
                if isinstance(data, list) and "items" in model.model_fields:
                    data = {"items": data}
                return model.model_validate(data)
            except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                last_err = str(exc)[:800]
                log.warning("JSON parse/validation failed (attempt %d): %s", attempt + 1, last_err[:200])
                msgs = msgs + [
                    {"role": "assistant", "content": raw[:4000]},
                    {
                        "role": "user",
                        "content": "Your previous reply was not valid for the required JSON schema. "
                        f"Error: {last_err}\nReturn ONLY the corrected JSON object, nothing else.",
                    },
                ]
        raise LLMError(f"Model did not return valid JSON for {model.__name__}: {last_err}")

    def describe(self) -> dict[str, str]:
        return {"provider": self.provider, "model": self.model}
