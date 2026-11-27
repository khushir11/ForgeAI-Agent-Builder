"""Data-driven calibration of the retrieval refusal threshold.

Raw similarity scores mean different things for different embedders and corpora
(MiniLM cosines for related text sit around 0.4-0.7; the hashing fallback around 0.1-0.3).
A fixed threshold would be wrong for one of them, so we measure, per knowledge base:

- off-domain probes: generic questions no business document collection should answer,
- in-domain probes: short phrases sampled from the corpus itself,

and put the gate just above the off-domain scores, but safely below the in-domain ones.
The probe list is generic on purpose - nothing here knows about HR or ship spares.
"""
from __future__ import annotations

import random
import statistics

from .retriever import KnowledgeBase

OFF_DOMAIN_PROBES = [
    "What is the capital of Australia?",
    "How do I bake sourdough bread at home?",
    "Who won the football world cup in 2018?",
    "Explain quantum entanglement in simple terms.",
    "Which cryptocurrency should I invest in this year?",
    "Write me a poem about the moon.",
    "What are the symptoms of the flu?",
    "How do I fix a flat bicycle tyre?",
    "What is the plot of Hamlet?",
    "Recommend a good movie for tonight.",
    "How many moons does Jupiter have?",
    "Translate 'good morning' into Japanese.",
]


def calibrate(kb: KnowledgeBase, seed: int = 13) -> dict[str, float]:
    rng = random.Random(seed)
    off = [h[0].score if (h := kb.search(q, top_k=1)) else 0.0 for q in OFF_DOMAIN_PROBES]

    in_scores = []
    sample = rng.sample(kb.chunks, min(15, len(kb.chunks)))
    for c in sample:
        words = c.text.split()
        if len(words) < 6:
            continue
        start = rng.randrange(0, max(1, len(words) - 8))
        probe = " ".join(words[start : start + 8])
        hits = kb.search(probe, top_k=1)
        in_scores.append(hits[0].score if hits else 0.0)

    off_hi = sorted(off)[int(0.9 * (len(off) - 1))] if off else 0.0
    in_med = statistics.median(in_scores) if in_scores else 1.0
    threshold = off_hi + 0.03
    threshold = min(threshold, 0.6 * in_med)      # never gate typical in-domain queries
    threshold = max(0.05, min(threshold, 0.6))
    return {
        "threshold": round(threshold, 3),
        "off_domain_p90": round(off_hi, 3),
        "off_domain_max": round(max(off) if off else 0.0, 3),
        "in_domain_median": round(in_med, 3),
        "embedding_backend": kb.embedding_backend,
    }
