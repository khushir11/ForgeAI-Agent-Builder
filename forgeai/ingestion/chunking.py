"""Chunking.

Prose documents use a recursive splitter (section headings -> paragraphs -> sentences ->
hard cut) so that a policy clause usually stays in one chunk. CSV rows are kept as
row "cards" (N rows per chunk) because splitting a catalogue row across chunks would make
part numbers and prices un-retrievable together.

Chunk ids are deterministic (`<file>::<n>`), which matters: eval cases record which chunk
they were generated from, and the critic checks whether that chunk was retrieved.
"""
from __future__ import annotations

import re

from ..models import Chunk, ChunkingConfig
from .loaders import LoadedDocument, csv_row_to_text

_SEPARATORS = ["\n## ", "\n# ", "\n\n", "\n", ". ", " "]


def _split_recursive(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, size, rest)
    out: list[str] = []
    buf = ""
    for i, part in enumerate(parts):
        piece = (sep if i > 0 and sep.strip() in {"##", "#"} else "") + part
        candidate = (buf + (sep if buf and not sep.strip().startswith("#") else "") + piece) if buf else piece
        if len(candidate) <= size:
            buf = candidate
        else:
            if buf:
                out.append(buf)
            if len(piece) > size:
                out.extend(_split_recursive(piece, size, rest))
                buf = ""
            else:
                buf = piece
    if buf:
        out.append(buf)
    return out


def _apply_overlap(pieces: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(pieces) < 2:
        return pieces
    out = [pieces[0]]
    for prev, cur in zip(pieces, pieces[1:]):
        tail = prev[-overlap:]
        # start the overlap at a word boundary
        cut = tail.find(" ")
        tail = tail[cut + 1 :] if cut != -1 else tail
        out.append(tail + " " + cur)
    return out


def _clean(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_document(doc: LoadedDocument, cfg: ChunkingConfig) -> list[Chunk]:
    name = doc.info.filename
    chunks: list[Chunk] = []
    if doc.rows is not None:
        n = max(1, cfg.csv_rows_per_chunk)
        for i in range(0, len(doc.rows), n):
            group = doc.rows[i : i + n]
            text = "\n".join(csv_row_to_text(r, name) for r in group)
            chunks.append(Chunk(chunk_id=f"{name}::{i // n}", source=name, text=text, position=i // n,
                                metadata={"kind": "csv_rows", "row_start": i}))
        return chunks

    text = _clean(doc.text)
    pieces = [p.strip() for p in _split_recursive(text, cfg.chunk_size, _SEPARATORS) if p.strip()]
    pieces = _apply_overlap(pieces, cfg.chunk_overlap)
    for i, piece in enumerate(pieces):
        if len(piece) < 20:  # drop page-number fragments etc.
            continue
        chunks.append(Chunk(chunk_id=f"{name}::{i}", source=name, text=piece, position=i, metadata={"kind": "text"}))
    return chunks


def chunk_documents(docs: list[LoadedDocument], cfg: ChunkingConfig) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        if d.ok:
            out.extend(chunk_document(d, cfg))
    return out
