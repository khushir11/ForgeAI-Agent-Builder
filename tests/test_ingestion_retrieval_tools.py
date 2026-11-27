"""Unit tests: ingestion (all 4 formats + bad files), chunking, retrieval, calibration, tools."""
from pathlib import Path

import pytest

from forgeai.ingestion import chunk_document, load_document, load_folder
from forgeai.models import ChunkingConfig
from forgeai.retrieval import BM25, HashingEmbedder
from forgeai.retrieval.calibration import calibrate
from forgeai.tools import REGISTRY, ToolContext, safe_eval


# ------------------------------------------------------------------ ingestion
@pytest.mark.parametrize("rel,ftype,needle", [
    ("hr_policy/docs/leave_policy.pdf", "pdf", "18 days of earned leave"),
    ("hr_policy/docs/employee_handbook.docx", "docx", "notice period"),
    ("unseen_port_ops/docs/crane_operations_sop.txt", "txt", "20 m/s"),
    ("ship_spares/docs/spare_parts_catalogue.csv", "csv", "NMP-1104"),
])
def test_each_format_extracts_text(demo_inputs, rel, ftype, needle):
    d = load_document(demo_inputs / rel)
    assert d.ok and d.info.file_type == ftype
    assert needle.lower() in d.text.lower()


def test_csv_keeps_rows_and_columns(demo_inputs):
    d = load_document(demo_inputs / "ship_spares/docs/spare_parts_catalogue.csv")
    assert d.info.rows == 24 and "unit_price_usd" in d.info.columns
    assert d.rows[0]["part_number"] == "NMP-1104"


def test_bad_files_are_reported_not_raised(tmp_path):
    (tmp_path / "empty.txt").write_text("")
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 this is not a real pdf")
    (tmp_path / "image.png").write_bytes(b"\x89PNG....")
    (tmp_path / "notes.md").write_text("# Title\nSome markdown content here.")
    docs = {d.info.filename: d.info for d in load_folder(tmp_path)}
    assert docs["empty.txt"].status == "empty"
    assert docs["broken.pdf"].status == "error"
    assert docs["image.png"].status == "unsupported"
    assert docs["notes.md"].status == "ok"


def test_missing_folder_raises():
    with pytest.raises(FileNotFoundError):
        load_folder(Path("/no/such/folder"))


def test_chunking_ids_deterministic_and_csv_row_cards(demo_inputs):
    d = load_document(demo_inputs / "hr_policy/docs/leave_policy.pdf")
    cfg = ChunkingConfig(chunk_size=500, chunk_overlap=60)
    a, b = chunk_document(d, cfg), chunk_document(d, cfg)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert all(len(c.text) <= 500 + 60 + 5 for c in a)
    csv = load_document(demo_inputs / "ship_spares/docs/spare_parts_catalogue.csv")
    rows = chunk_document(csv, cfg)
    assert len(rows) == 24 and "NMP-1104" in rows[0].text and rows[0].metadata["kind"] == "csv_rows"


# ------------------------------------------------------------------ retrieval
def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    v1, v2 = e.embed(["annual leave policy"]), e.embed(["annual leave policy"])
    assert (v1 == v2).all() and abs(float((v1 ** 2).sum()) - 1.0) < 1e-5


def test_bm25_prefers_exact_identifier():
    bm = BM25(["part NMP-1104 fuel valve", "part GSS-3050 pump seal", "general text"])
    s = bm.scores("NMP-1104")
    assert s.index(max(s)) == 0


def test_kb_retrieves_right_document_and_rejects_off_domain(hr_kb):
    kb, _ = hr_kb
    hit = kb.search("How many days of sick leave per year?", top_k=3)[0]
    assert hit.chunk.source == "leave_policy.pdf" and "10 days" in hit.chunk.text
    cal = calibrate(kb)
    assert kb.search("How do I bake sourdough bread?", top_k=1)[0].score < cal["threshold"] < cal["in_domain_median"]


def test_kb_persists_and_reloads(hr_kb, tmp_path):
    from forgeai.retrieval import KnowledgeBase

    kb, _ = hr_kb
    kb2 = KnowledgeBase(kb.index_dir, "hr_test", kb.retrieval).load()
    assert len(kb2.chunks) == len(kb.chunks)
    assert kb2.search("notice period", 1)[0].chunk.chunk_id == kb.search("notice period", 1)[0].chunk.chunk_id


# ------------------------------------------------------------------ tools
def test_calculator_is_safe_and_correct():
    assert safe_eval("12 * 450.5 * 0.95") == pytest.approx(5135.7)
    assert safe_eval("1,250 + 750") == 2000
    for bad in ["__import__('os').system('ls')", "open('x')", "2**1000", "a+1"]:
        with pytest.raises(Exception):
            safe_eval(bad)


def test_csv_lookup_finds_row(demo_inputs):
    ctx = ToolContext(demo_inputs / "ship_spares/docs", {"files": ["spare_parts_catalogue.csv"]})
    out = REGISTRY["csv_lookup"].run({"query": "NMP-1104"}, ctx)
    assert out["ok"] and out["result"]["rows"][0]["unit_price_usd"] == "1850.00"


def test_tool_errors_are_returned_not_raised(tmp_path):
    out = REGISTRY["calculator"].run({"expression": "1/0"}, ToolContext(tmp_path))
    assert out["ok"] is False and "ZeroDivision" in out["error"]


def test_current_date_tool(tmp_path):
    out = REGISTRY["current_date"].run({}, ToolContext(tmp_path))
    assert out["ok"] and len(out["result"]["date"]) == 10
