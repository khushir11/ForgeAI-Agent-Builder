"""Text extraction for PDF, DOCX, TXT/MD and CSV.

Design notes:
- Every loader returns a `LoadedDocument` and never raises for a bad file: unreadable,
  empty or unsupported files are reported with a status so the intake stage can tell the
  requester ("supplier.pdf is a scanned image with no text") instead of silently dropping it.
- CSV files keep their structured form (a DataFrame) because the CSV-lookup tool needs
  exact rows, while the retriever gets one text "card" per row.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..models import DocumentInfo

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".csv"}
MAX_FILE_BYTES = 50 * 1024 * 1024


@dataclass
class LoadedDocument:
    info: DocumentInfo
    text: str = ""
    pages: list[str] = field(default_factory=list)  # PDF page texts (for page metadata)
    rows: Optional[list[dict]] = None               # CSV rows

    @property
    def ok(self) -> bool:
        return self.info.status == "ok"


_HEADING_LINE = re.compile(r"^(\d+(\.\d+)*\.?\s+[A-Z]|[A-Z][A-Za-z0-9 ,&()/-]{2,60}$|#)")


def reflow_pdf_text(text: str) -> str:
    """PDF text comes back hard-wrapped at the page width. Re-join wrapped lines so the chunker
    splits at sentences/sections instead of mid-sentence ("10 days of" | "paid sick leave")."""
    out: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            out.append("")
            continue
        prev = out[-1] if out else ""
        prev_is_heading = bool(prev) and len(prev) < 70 and bool(_HEADING_LINE.match(prev)) and not prev.endswith(".")
        if prev and not prev.endswith((".", ":", ";", "!", "?")) and not prev_is_heading and not _HEADING_LINE.match(line):
            out[-1] = prev + " " + line
        elif prev and not prev.endswith((".", ":", ";", "!", "?")) and not prev_is_heading and line[:1].islower():
            out[-1] = prev + " " + line
        else:
            if len(line) < 70 and _HEADING_LINE.match(line) and not line.endswith(".") and out and out[-1]:
                out.append("")  # blank line before a heading -> chunker keeps heading with its body
            out.append(line)
    return "\n".join(out)


def _load_pdf(path: Path) -> tuple[str, list[str]]:
    import pymupdf as fitz  # PyMuPDF

    pages = []
    with fitz.open(path) as doc:
        for page in doc:
            pages.append(reflow_pdf_text(page.get_text("text")))
    return "\n\n".join(pages), pages


def _load_docx(path: Path) -> str:
    import docx

    d = docx.Document(str(path))
    parts: list[str] = []
    for p in d.paragraphs:
        if p.text.strip():
            # Keep heading markers so the chunker can split on sections.
            style = (p.style.name or "").lower() if p.style is not None else ""
            parts.append(("## " if style.startswith("heading") else "") + p.text.strip())
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _load_txt(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return ""


def _load_csv(path: Path):
    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="replace")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def csv_row_to_text(row: dict, filename: str) -> str:
    return f"[{filename}] " + "; ".join(f"{k}: {v}" for k, v in row.items() if str(v).strip())


def load_document(path: Path) -> LoadedDocument:
    path = Path(path)
    ext = path.suffix.lower()
    info = DocumentInfo(filename=path.name, file_type=ext.lstrip("."), chars=0)
    if ext not in SUPPORTED:
        info.status, info.error = "unsupported", f"Unsupported file type '{ext}'"
        return LoadedDocument(info)
    try:
        size = path.stat().st_size
        if size == 0:
            info.status, info.error = "empty", "File is empty"
            return LoadedDocument(info)
        if size > MAX_FILE_BYTES:
            info.status, info.error = "error", f"File too large ({size} bytes)"
            return LoadedDocument(info)

        doc = LoadedDocument(info)
        if ext == ".pdf":
            doc.text, doc.pages = _load_pdf(path)
            info.pages = len(doc.pages)
        elif ext == ".docx":
            doc.text = _load_docx(path)
        elif ext in {".txt", ".md"}:
            doc.text = _load_txt(path)
        elif ext == ".csv":
            df = _load_csv(path)
            doc.rows = df.to_dict(orient="records")
            info.rows, info.columns = len(df), list(df.columns)
            doc.text = "\n".join(csv_row_to_text(r, path.name) for r in doc.rows)
        info.chars = len(doc.text)
        info.preview = doc.text[:400]
        if not doc.text.strip():
            info.status = "empty"
            info.error = "No extractable text (scanned PDF or blank document?)"
        return doc
    except Exception as exc:  # noqa: BLE001 - any parser failure becomes a reported error
        log.exception("Failed to load %s", path)
        info.status, info.error = "error", f"{type(exc).__name__}: {exc}"
        return LoadedDocument(info)


def load_folder(folder: Path) -> list[LoadedDocument]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith("."))
    docs = [load_document(p) for p in files]
    ok = [d for d in docs if d.ok]
    log.info("Loaded %d/%d documents from %s", len(ok), len(docs), folder)
    return docs
