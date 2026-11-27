"""Prompt templates live as .md files next to this module so they are committed, reviewable
and diffable (the assignment requires the eval-generation prompts to be committed).

Placeholders use {{name}} so literal JSON braces in the templates need no escaping.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent


@lru_cache(maxsize=64)
def _load(name: str) -> str:
    path = PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def render(name: str, **values: object) -> str:
    text = _load(name)
    missing = set(re.findall(r"{{(\w+)}}", text)) - set(values)
    if missing:
        raise KeyError(f"Prompt '{name}' missing values: {sorted(missing)}")
    return re.sub(r"{{(\w+)}}", lambda m: str(values[m.group(1)]), text)


def list_prompts() -> list[str]:
    return sorted(p.stem for p in PROMPT_DIR.glob("*.md"))
