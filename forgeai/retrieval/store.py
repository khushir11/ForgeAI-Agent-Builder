"""Vector store: ChromaDB (persistent) with an in-process numpy fallback.

We pass our own embeddings to Chroma instead of letting it embed, so the same
embedder is used at index and query time no matter which backend was available.
Chunks are also written to chunks.json - BM25 and the critic both need the raw text.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np

from ..models import Chunk

log = logging.getLogger(__name__)


def safe_collection_name(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]", "_", name).strip("_-")[:60]
    return (s if len(s) >= 3 else f"kb_{s}").lower()


class VectorStore:
    def __init__(self, index_dir: Path, collection: str):
        self.index_dir = Path(index_dir)
        self.collection_name = safe_collection_name(collection)
        self.backend = "chromadb"
        self._col = None
        self._np_ids: list[str] = []
        self._np_vecs: np.ndarray | None = None
        try:
            import chromadb

            self.index_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.index_dir / "chroma"))
        except Exception as exc:  # noqa: BLE001
            log.warning("ChromaDB unavailable (%s); using numpy store.", exc)
            self.backend = "numpy"
            self._client = None

    # -- build --------------------------------------------------------------
    def build(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        (self.index_dir / "chunks.json").write_text(
            json.dumps([c.model_dump() for c in chunks], indent=1), encoding="utf-8"
        )
        np.save(self.index_dir / "vectors.npy", vectors)
        if self._client is not None:
            try:
                self._client.delete_collection(self.collection_name)
            except Exception:  # noqa: BLE001 - collection may not exist yet
                pass
            col = self._client.create_collection(self.collection_name, metadata={"hnsw:space": "cosine"})
            batch = 2000
            for i in range(0, len(chunks), batch):
                part = chunks[i : i + batch]
                col.add(
                    ids=[c.chunk_id for c in part],
                    embeddings=vectors[i : i + batch].tolist(),
                    documents=[c.text for c in part],
                    metadatas=[{"source": c.source, "position": c.position} for c in part],
                )
            self._col = col

    # -- load ---------------------------------------------------------------
    def load_chunks(self) -> list[Chunk]:
        path = self.index_dir / "chunks.json"
        if not path.is_file():
            raise FileNotFoundError(f"No knowledge base index at {self.index_dir}")
        return [Chunk(**c) for c in json.loads(path.read_text(encoding="utf-8"))]

    def _ensure_loaded(self, chunks: list[Chunk]) -> None:
        if self._client is not None and self._col is None:
            try:
                self._col = self._client.get_collection(self.collection_name)
                if self._col.count() != len(chunks):
                    raise ValueError("collection out of sync with chunks.json")
                return
            except Exception as exc:  # noqa: BLE001
                log.warning("Chroma collection unusable (%s); falling back to numpy search.", exc)
                self._client, self.backend = None, "numpy"
        if self._client is None and self._np_vecs is None:
            self._np_vecs = np.load(self.index_dir / "vectors.npy")
            self._np_ids = [c.chunk_id for c in chunks]

    # -- query --------------------------------------------------------------
    def query(self, qvec: np.ndarray, chunks: list[Chunk], k: int) -> dict[str, float]:
        """Return {chunk_id: cosine_similarity} for the top-k chunks."""
        self._ensure_loaded(chunks)
        k = min(k, len(chunks))
        if k == 0:
            return {}
        if self._col is not None:
            res = self._col.query(query_embeddings=[qvec.tolist()], n_results=k)
            return {cid: 1.0 - float(d) for cid, d in zip(res["ids"][0], res["distances"][0])}
        sims = self._np_vecs @ qvec
        idx = np.argsort(-sims)[:k]
        return {self._np_ids[i]: float(sims[i]) for i in idx}
