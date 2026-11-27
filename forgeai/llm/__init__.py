"""Model abstraction layer. Use `make_llm()` / `make_judge_llm()`; never import a provider directly."""
from __future__ import annotations

from typing import Optional

from ..config import Settings, settings as default_settings
from .base import BudgetExceeded, LLMClient, LLMError, UsageMeter, extract_json
from .providers import OllamaClient, OpenAICompatClient

__all__ = ["LLMClient", "LLMError", "BudgetExceeded", "UsageMeter", "extract_json", "make_llm", "make_judge_llm"]


def _build(provider: str, model: str, s: Settings, meter: Optional[UsageMeter], temperature: float) -> LLMClient:
    provider = provider.lower()
    if provider == "ollama":
        return OllamaClient(model, s.ollama_base_url, temperature, s.llm_timeout_s, s.llm_num_ctx, meter)
    if provider in {"openai", "openai_compat", "vllm", "lmstudio"}:
        return OpenAICompatClient(model, s.openai_base_url, s.openai_api_key, temperature, s.llm_timeout_s, meter)
    raise ValueError(f"Unknown LLM provider '{provider}'. Use 'ollama' or 'openai'.")


def make_llm(s: Optional[Settings] = None, meter: Optional[UsageMeter] = None) -> LLMClient:
    s = s or default_settings
    return _build(s.llm_provider, s.llm_model, s, meter, s.llm_temperature)


def make_judge_llm(s: Optional[Settings] = None, meter: Optional[UsageMeter] = None) -> LLMClient:
    s = s or default_settings
    provider, model = s.judge_settings()
    return _build(provider, model, s, meter, 0.0)  # judge is always greedy for reproducibility
