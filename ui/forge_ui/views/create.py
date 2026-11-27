"""Create Agent: brief, documents, and starting a run (step by step or unattended)."""
from __future__ import annotations

import tempfile
import threading
from pathlib import Path

import streamlit as st

from forgeai.ingestion import SUPPORTED, load_document
from forgeai.pipeline import FactoryRun
from forgeai.storage import new_run_id

from .. import state
from ..components import badge, esc, file_row, guarded, human_size, md, page_header, section, steps
from ._common import live_progress, note

ss = st.session_state
FLOW = ["Brief", "Documents", "Intake", "Requirements", "Agent", "Evaluate"]
TYPE_NAMES = {".pdf": "PDF", ".docx": "DOCX", ".txt": "TXT", ".md": "Markdown", ".csv": "CSV"}


@st.cache_data(show_spinner=False, max_entries=512)
def _doc_info(path: str, mtime: float) -> dict:
    return load_document(Path(path)).info.model_dump(include={"filename", "file_type", "status", "chars", "pages", "rows", "error"})


def staged_docs(folder: str | None) -> list[dict]:
    if not folder or not Path(folder).is_dir():
        return []
    return [_doc_info(str(p), p.stat().st_mtime) | {"size": p.stat().st_size}
            for p in sorted(Path(folder).iterdir()) if p.is_file() and not p.name.startswith(".")]


def _examples() -> dict[str, Path]:
    ex = state.ROOT / "examples"
    return {p.name: p for p in sorted(ex.iterdir()) if (p / "brief.txt").is_file()} if ex.is_dir() else {}


def render() -> None:
    page_header("Create your AI agent", "Describe what the agent should do and give it the documents it must answer from. "
                "ForgeAI interviews the brief, checks the documents can support it, then builds and tests the agent.")
    steps_slot = st.empty()  # filled at the end so it reflects this rerun's brief/doc state

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        section("Brief", "message")
        with st.container(border=True):
            examples = _examples()
            e1, e2 = st.columns([3, 1], vertical_alignment="bottom")
            ex = e1.selectbox("Start from an example", ["(none)"] + list(examples),
                              format_func=lambda k: "Choose an example brief…" if k == "(none)" else k.replace("_", " ").capitalize())
            if e2.button("Load example", disabled=ex == "(none)", width="stretch"):
                ss.brief = (examples[ex] / "brief.txt").read_text(encoding="utf-8")
                ss.docs_dir = str(examples[ex] / "docs")
                ss.uploaded = []
                st.toast(f"Loaded the {ex.replace('_', ' ')} brief and its documents", icon=":material/check_circle:")
            ss.brief = st.text_area("Brief", ss.brief, height=230,
                                    placeholder="I need an assistant that answers HR policy questions for shore staff. It should "
                                                "cite the policy it used and refuse anything about payroll or legal advice…")
            words = len(ss.brief.split())
            note(f"{words} word{'s' if words != 1 else ''}. One paragraph is enough: who uses the agent, what it must answer, "
                 "and what it must refuse.")

    with right:
        section("Documents", "file")
        with st.container(border=True):
            files = st.file_uploader("Drag and drop files here", type=[e.lstrip(".") for e in sorted(SUPPORTED)],
                                     accept_multiple_files=True, label_visibility="collapsed")
            md('<div class="f-chips" style="margin:.1rem 0 .6rem">' + "".join(
                f'<span class="f-chip" style="font-size:.74rem;padding:.12rem .5rem">{TYPE_NAMES.get(e, e)}</span>'
                for e in sorted(SUPPORTED)) + '<span class="sub" style="margin-left:.2rem;align-self:center">supported</span></div>')
            if files and st.button(f"Validate & stage {len(files)} file{'s' if len(files) != 1 else ''}", icon=":material/upload:",
                                   width="stretch"):
                _stage(files)
            docs = staged_docs(ss.docs_dir)
            if docs:
                ok = sum(d["status"] == "ok" for d in docs)
                md(f'<div style="display:flex;justify-content:space-between;align-items:center;margin:.6rem 0 .45rem">'
                   f'<span style="font-weight:600;font-size:.88rem">Staged documents</span>'
                   f'{badge(f"{ok}/{len(docs)} readable", "ok" if ok == len(docs) else "warn")}</div>')
                for d in docs:
                    meta = (f"{d['pages']} page{'s' if d['pages'] != 1 else ''}" if d.get("pages") else
                            f"{d['rows']} rows" if d.get("rows") else f"{d['chars']:,} chars")
                    stat_html = badge("Ready", "ok", "check") if d["status"] == "ok" else badge(d["status"].capitalize(), "bad", "x")
                    md(file_row(d["filename"], f"{meta}, {human_size(d['size'])}", stat_html))
                    if d.get("error"):
                        note(f"{esc(d['filename'])}: {esc(d['error'])}")
                note(f"Folder: <code>{esc(ss.docs_dir)}</code>")
            elif not files:
                note("No documents yet. Upload files above or load an example.")

    st.write("")
    section("Start the factory", "sparkle")
    ready = bool(ss.brief.strip() and ss.docs_dir)
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.2, 2], vertical_alignment="center")
        if c1.button("Continue step by step", type="primary", icon=":material/arrow_forward:", disabled=not ready,
                     width="stretch", help="Runs ingestion now, then you answer the intake questions and approve the "
                                           "requirements (human checkpoint) before the agent is generated."):
            f = FactoryRun(ss.brief, Path(ss.docs_dir), run_id=new_run_id("ui"))
            if guarded(f.ingest, "Reading documents…") is not None:
                ss.factory, ss.run_dir, ss.chat = f, str(f.dir), []
                ss._started_here = True
                st.success("Documents ingested. Continue with the intake interview.")
        if c2.button("Run everything unattended", icon=":material/bolt:", disabled=not ready, width="stretch",
                     help="Runs every stage in the background with conservative, recorded assumptions."):
            f = FactoryRun(ss.brief, Path(ss.docs_dir), run_id=new_run_id("ui"))
            threading.Thread(target=lambda: _safe_run_all(f), daemon=True).start()
            ss.factory, ss.run_dir, ss.chat = None, str(f.dir), []
            ss._started_here = True
            st.success("Started in the background. Progress is shown below and in the sidebar.")
        with c3:
            if not ready:
                note("Add a brief and at least one document to continue.")
            elif state.factory() is not None:
                st.button("Go to intake interview", icon=":material/forum:", on_click=state.go, args=("Intake Interview",))
            else:
                note("Step by step lets you answer the clarifying questions and edit requirements before generation.")
    with steps_slot.container():
        steps(FLOW, 0 if not ss.brief.strip() else 1 if not ss.docs_dir else 2)
    if ss.get("_started_here"):
        live_progress()


def _stage(files) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="forge_ui_"))
    bar = st.progress(0.0, "Uploading…")
    for i, f in enumerate(files):
        (tmp / Path(f.name).name).write_bytes(f.getbuffer())
        bar.progress((i + 1) / len(files), f"Checked {f.name}")
    bar.empty()
    ss.docs_dir = str(tmp)
    ss.uploaded = [Path(f.name).name for f in files]
    bad = [d["filename"] for d in staged_docs(str(tmp)) if d["status"] != "ok"]
    if bad:
        st.warning(f"These files will be skipped: {', '.join(bad)}")


def _safe_run_all(f: FactoryRun) -> None:
    try:
        f.run_all()
    except Exception:  # noqa: BLE001 - status.json records the error
        pass
