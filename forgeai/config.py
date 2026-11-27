"""Central configuration, read once from environment variables (optionally a .env file).

Why env vars: the review runs ForgeAI on an unseen machine/brief. Every knob that might
need changing there (model name, Ollama URL, budgets) must be changeable without editing code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader (avoids a python-dotenv dependency). Existing env vars win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.split(" #", 1)[0]  # allow inline comments
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(Path.cwd() / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # --- LLM ---------------------------------------------------------------
    llm_provider: str = field(default_factory=lambda: _env("FORGE_LLM_PROVIDER", "ollama"))
    llm_model: str = field(default_factory=lambda: _env("FORGE_LLM_MODEL", "qwen2.5:7b-instruct"))
    # A *different* judge model is the strongest defence against self-preference bias.
    # If unset we fall back to the generator model and the report says so explicitly.
    judge_provider: str = field(default_factory=lambda: _env("FORGE_JUDGE_PROVIDER", ""))
    judge_model: str = field(default_factory=lambda: _env("FORGE_JUDGE_MODEL", ""))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", "http://localhost:8000/v1"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    llm_temperature: float = field(default_factory=lambda: float(_env("FORGE_LLM_TEMPERATURE", "0.1")))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("FORGE_LLM_TIMEOUT", "180")))
    llm_num_ctx: int = field(default_factory=lambda: int(_env("FORGE_LLM_NUM_CTX", "8192")))

    # --- Embeddings ----------------------------------------------------------
    embedding_model: str = field(default_factory=lambda: _env("FORGE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    # "auto" = try sentence-transformers, fall back to the offline hashing embedder.
    embedding_backend: str = field(default_factory=lambda: _env("FORGE_EMBEDDING_BACKEND", "auto"))

    # --- Factory budgets -----------------------------------------------------
    max_clarifying_questions: int = 5          # hard cap from the assignment
    max_iterations: int = 3                    # hard cap from the assignment
    min_eval_cases: int = field(default_factory=lambda: int(_env("FORGE_MIN_EVAL_CASES", "20")))
    # Stop optimizing early if an iteration improves the score by less than this.
    min_improvement: float = field(default_factory=lambda: float(_env("FORGE_MIN_IMPROVEMENT", "0.01")))
    token_budget: int = field(default_factory=lambda: int(_env("FORGE_TOKEN_BUDGET", "2000000")))

    # --- Paths ---------------------------------------------------------------
    runs_dir: Path = field(default_factory=lambda: Path(_env("FORGE_RUNS_DIR", "runs")))

    def judge_settings(self) -> tuple[str, str]:
        return (self.judge_provider or self.llm_provider, self.judge_model or self.llm_model)


settings = Settings()

MAX_CLARIFYING_QUESTIONS = 5
MAX_ITERATIONS = 3
