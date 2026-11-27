"""Document Library: what the selected run ingested, how it was chunked, and what's staged next."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from .. import state
from ..components import badge, card, esc, md, section, stat, stat_row
from ._common import header, need_run, note
from .create import staged_docs

ss = st.session_state


def render() -> None:
    header("Document library", "The documents the selected agent answers from, how they were read, and how they were split "
           "into retrievable chunks.")
    if not need_run():
        _staged_only()
        return
    docs = state.art("00_documents.json") or []
    chunks = state.art("kb/chunks.json") or []
    defn = state.art("agent_definition.json") or {}
    per_src = Counter(c["source"] for c in chunks)

    ok = [d for d in docs if d["status"] == "ok"]
    stat_row([
        stat("Documents", str(len(docs)), "file", f"{len(ok)} readable" + (f", {len(docs) - len(ok)} skipped" if len(docs) > len(ok) else "")),
        stat("Characters indexed", f"{sum(d['chars'] for d in ok):,}", "database", "across readable documents"),
        stat("Chunks", f"{len(chunks):,}" if chunks else "—", "layers",
             "in the knowledge base" if chunks else "index not built yet"),
        stat("Chunking", (f"{defn['chunking']['chunk_size']} / {defn['chunking']['chunk_overlap']}" if defn else "—"), "code",
             "chars per chunk / overlap" if defn else "set when the agent is generated"),
    ])

    if not docs:
        st.write("")
        st.info("This run has not ingested documents yet.")
        _staged_only()
        return

    section("Documents in this run", "file", f"{len(docs)} file{'s' if len(docs) != 1 else ''}")
    for d in docs:
        with st.container(border=True):
            a, b = st.columns([3, 1.3], vertical_alignment="center")
            ext = Path(d["filename"]).suffix.lstrip(".").upper()
            size = (f"{d['pages']} page{'s' if d['pages'] != 1 else ''}" if d.get("pages") else
                    f"{d['rows']} rows, {len(d.get('columns') or [])} columns" if d.get("rows") else "")
            a.markdown(f'<div style="display:flex;align-items:center;gap:.7rem"><span class="f-file" style="margin:0;padding:0;border:none;background:none">'
                       f'<span class="ext">{esc(ext)}</span></span><div><div style="font-weight:600">{esc(d["filename"])}</div>'
                       f'<div style="color:var(--faint);font-size:.8rem">{esc(size)}{", " if size else ""}{d["chars"]:,} characters'
                       f'{", " + str(per_src[d["filename"]]) + " chunks" if per_src.get(d["filename"]) else ""}</div></div></div>',
                       unsafe_allow_html=True)
            b.markdown('<div style="text-align:right">' + (badge("Indexed", "ok", "check") if d["status"] == "ok" else
                       badge(d["status"].capitalize(), "bad", "x")) + "</div>", unsafe_allow_html=True)
            if d.get("error"):
                st.caption(d["error"])
            if d.get("columns"):
                md('<div class="sub" style="margin:.3rem 0 .2rem">Columns</div>' +
                   '<div class="f-chips">' + "".join(f'<span class="f-chip">{esc(c)}</span>' for c in d["columns"]) + "</div>")
            if d.get("preview"):
                with st.expander("Preview extracted text"):
                    st.text(d["preview"])

    if chunks:
        section("Chunks per document", "layers")
        with st.container(border=True):
            df = pd.DataFrame([{"Document": k, "Chunks": v, "Avg. length": int(sum(len(c["text"]) for c in chunks if c["source"] == k) / v)}
                               for k, v in per_src.most_common()])
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"Chunks": st.column_config.ProgressColumn("Chunks", format="%d", min_value=0,
                                                                                   max_value=int(df["Chunks"].max()))})
            pick = st.selectbox("Inspect chunks of", list(per_src))
            for c in [c for c in chunks if c["source"] == pick][:30]:
                md(card("", f'<div class="sub" style="margin-bottom:.3rem">{esc(c["chunk_id"])}</div><p style="font-size:.86rem">{esc(c["text"])}</p>'))
                st.write("")

    if ss.docs_dir:
        _staged_only(compact=True)


def _staged_only(compact: bool = False) -> None:
    docs = staged_docs(ss.docs_dir)
    if not docs:
        return
    section("Staged for the next run", "upload")
    with st.container(border=True):
        rows = [(d["filename"], d["file_type"], d["status"], d["chars"]) for d in docs]
        st.dataframe(pd.DataFrame(rows, columns=["File", "Type", "Status", "Characters"]), hide_index=True, width="stretch")
        note(f"Folder: <code>{esc(ss.docs_dir)}</code>. Start a run from Create Agent.")
        if not compact:
            st.button("Go to Create Agent", on_click=state.go, args=("Create Agent",))
