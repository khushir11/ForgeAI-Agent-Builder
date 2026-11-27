"""Deterministic text checks shared by the eval generator (to validate generated cases) and
the judge (to score answers without trusting an LLM).

They are deliberately simple and explainable: numbers must match exactly, and most content
words of a fact must appear. That's crude for paraphrase, which is why the judge combines
them with an LLM - but crude-and-honest is the right failure mode for a guardrail.
"""
from __future__ import annotations

import re

from ..retrieval.embeddings import STOPWORDS

_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[a-z][a-z0-9\-]+|\d[\w.\-/]*")
_NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
              "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
              "twenty": "20", "thirty": "30", "half": "0.5"}


def numbers(text: str) -> set[str]:
    out = set()
    for m in _NUM.findall(text or ""):
        n = m.replace(",", "").lstrip("+")
        try:
            f = float(n)
            out.add(str(int(f)) if f == int(f) else str(round(f, 4)))
        except ValueError:
            continue
    for w, n in _NUM_WORDS.items():
        if re.search(rf"\b{w}\b", (text or "").lower()):
            out.add(n)
    return out


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall((text or "").lower()) if w not in STOPWORDS and len(w) > 1}


def fact_in_text(fact: str, text: str, word_ratio: float = 0.6) -> bool:
    """True if `text` plausibly states `fact`."""
    f_nums = numbers(fact)
    t_nums = numbers(text)
    if f_nums and not f_nums <= t_nums:
        return False
    fw = content_words(fact) - set(f_nums)
    if not fw:
        return bool(f_nums)
    tw = content_words(text)
    hit = len(fw & tw) / len(fw)
    return hit >= (word_ratio * 0.75 if f_nums else word_ratio)


def fact_recall(facts: list[str], text: str) -> tuple[float, list[bool]]:
    if not facts:
        return 1.0, []
    flags = [fact_in_text(f, text) for f in facts]
    return sum(flags) / len(flags), flags


def grounding_ratio(answer: str, evidence: str) -> float:
    """Share of the answer's content words / numbers that also appear in the evidence.
    Numbers count double: an invented number is the most damaging hallucination."""
    aw = content_words(answer)
    an = numbers(answer)
    if not aw and not an:
        return 1.0
    ew = content_words(evidence)
    en = numbers(evidence)
    hits = len(aw & ew) + 2 * len(an & en)
    total = len(aw) + 2 * len(an)
    return hits / total if total else 1.0


def unsupported_numbers(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer that appear nowhere in the evidence (excluding tiny list indices)."""
    ev = numbers(evidence)
    return sorted(n for n in numbers(answer) - ev if not (n.isdigit() and int(n) <= 3))


def jaccard(a: str, b: str) -> float:
    x, y = content_words(a), content_words(b)
    return len(x & y) / len(x | y) if x | y else 0.0
