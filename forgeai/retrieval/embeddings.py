"""Embedding backends.

Primary: Sentence Transformers (all-MiniLM-L6-v2 by default).
Fallback: a deterministic hashing embedder (word uni+bi-gram feature hashing, sublinear tf).

Why a fallback: the review machine may be offline or unable to download from Hugging Face.
An agent factory that dies because a 90 MB model can't download is worse than one that
degrades to lexical-semantic vectors. The backend actually used is written into the agent
definition and the report, so the degradation is never hidden.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from functools import lru_cache
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been by with as at from that this it its "
    "what which who whom how when where why do does did can could should would will shall may might "
    "i you we they he she me my our your their there here not no any all if then than so such into "
    "about over under per via".split()
)


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    return toks if keep_stop else [t for t in toks if t not in STOPWORDS]


class Embedder(Protocol):
    name: str
    backend: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    backend = "hashing"

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        counts: dict[str, int] = {}
        for f in feats:
            counts[f] = counts.get(f, 0) + 1
        for f, c in counts.items():
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:8], "little")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            v[h % self.dim] += sign * (1.0 + math.log(c))
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)


class SentenceTransformerEmbedder:
    backend = "sentence-transformers"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


@lru_cache(maxsize=4)
def get_embedder(model_name: str, backend: str = "auto") -> Embedder:
    if backend in {"auto", "sentence-transformers"}:
        try:
            return SentenceTransformerEmbedder(model_name)
        except Exception as exc:  # noqa: BLE001
            if backend == "sentence-transformers":
                raise
            log.warning("Sentence-Transformers unavailable (%s); using offline hashing embedder.", exc)
    return HashingEmbedder()
