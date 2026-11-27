"""Minimal Okapi BM25 (no extra dependency).

Dense embeddings from small models are weak at exact identifiers ("part no. MP-4410",
"Section 7.2"), which are exactly what HR and procurement users ask about. BM25 catches
those, so the retriever fuses both.
"""
from __future__ import annotations

import math
from collections import Counter

from .embeddings import tokenize


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in docs]
        self.n = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / self.n if self.n else 0.0
        self.tf = [Counter(d) for d in self.docs]
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            dl = len(d)
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out.append(s)
        return out

    def max_possible(self, query: str) -> float:
        """Rough upper bound used to put BM25 on an absolute 0..1 scale (for the refusal gate)."""
        return sum(self.idf.get(t, 0.0) * (self.k1 + 1) for t in tokenize(query)) or 1.0
