"""Hybrid retriever over one agent's knowledge base.

score = alpha * cosine(dense) + (1 - alpha) * lexical
where lexical is BM25 divided by a per-query upper bound, giving an *absolute* 0..1 score.
An absolute score (not min-max normalised per query) is what makes the runner's refusal
gate meaningful: an off-topic question genuinely scores low instead of always having a
"best" chunk at 1.0.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from ..models import Chunk, ChunkingConfig, RetrievalConfig
from ..ingestion import LoadedDocument, chunk_documents
from .bm25 import BM25
from .embeddings import Embedder, get_embedder
from .store import VectorStore

log = logging.getLogger(__name__)


@dataclass
class Hit:
    chunk: Chunk
    dense: float
    lexical: float
    score: float

    def as_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "source": self.chunk.source,
            "score": round(self.score, 4),
            "dense": round(self.dense, 4),
            "lexical": round(self.lexical, 4),
            "text": self.chunk.text,
        }


class KnowledgeBase:
    def __init__(self, index_dir: Path, collection: str, retrieval: RetrievalConfig):
        self.index_dir = Path(index_dir)
        self.retrieval = retrieval
        self.store = VectorStore(self.index_dir, collection)
        self.embedder: Embedder = get_embedder(retrieval.embedding_model, retrieval.embedding_backend)
        self.chunks: list[Chunk] = []
        self._by_id: dict[str, Chunk] = {}
        self._bm25: BM25 | None = None

    @property
    def embedding_backend(self) -> str:
        return self.embedder.backend

    # -- build / load --------------------------------------------------------
    def build(self, docs: list[LoadedDocument], chunking: ChunkingConfig) -> "KnowledgeBase":
        chunks = chunk_documents(docs, chunking)
        if not chunks:
            raise ValueError("No usable text found in the documents - cannot build a knowledge base.")
        vecs = self.embedder.embed([c.text for c in chunks])
        self.store.build(chunks, vecs)
        self._set_chunks(chunks)
        log.info("Indexed %d chunks (%s embeddings, %s store)", len(chunks), self.embedder.backend, self.store.backend)
        return self

    def load(self) -> "KnowledgeBase":
        self._set_chunks(self.store.load_chunks())
        return self

    def _set_chunks(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._by_id = {c.chunk_id: c for c in chunks}
        self._bm25 = BM25([c.text for c in chunks])

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    # -- search ---------------------------------------------------------------
    def search(self, query: str | list[str], top_k: int | None = None, alpha: float | None = None) -> list[Hit]:
        queries = [query] if isinstance(query, str) else [q for q in query if q.strip()]
        top_k = top_k or self.retrieval.top_k
        alpha = self.retrieval.hybrid_alpha if alpha is None else alpha
        best: dict[str, Hit] = {}
        for q in queries:
            for hit in self._search_one(q, top_k, alpha):
                cur = best.get(hit.chunk.chunk_id)
                if cur is None or hit.score > cur.score:
                    best[hit.chunk.chunk_id] = hit
        return sorted(best.values(), key=lambda h: -h.score)[:top_k]

    def _search_one(self, query: str, top_k: int, alpha: float) -> list[Hit]:
        if not self.chunks or self._bm25 is None:
            return []
        pool = max(top_k * 4, 20)
        qvec = self.embedder.embed([query])[0]
        dense = self.store.query(qvec, self.chunks, pool)
        bm = self._bm25.scores(query)
        bound = self._bm25.max_possible(query)
        lex_all = {c.chunk_id: min(1.0, s / (0.5 * bound)) for c, s in zip(self.chunks, bm)}
        lex_top = sorted(lex_all.items(), key=lambda kv: -kv[1])[:pool]
        candidates = set(dense) | {cid for cid, s in lex_top if s > 0}
        hits = []
        for cid in candidates:
            d = max(0.0, dense.get(cid, 0.0))
            if cid not in dense:  # lexical-only candidate: compute its dense score exactly
                d = max(0.0, float(self.embedder.embed([self._by_id[cid].text])[0] @ qvec))
            lx = lex_all.get(cid, 0.0)
            hits.append(Hit(self._by_id[cid], d, lx, alpha * d + (1 - alpha) * lx))
        hits.sort(key=lambda h: -h.score)
        return hits[:top_k]
