"""Agent configuration viewer: the generated, declarative agent definition."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .. import state
from ..components import badge, card, download, esc, guarded, kv, md, section, stat, stat_row
from ._common import header, need_run, note

SECTION_TITLES = {"role": "Role", "scope": "Scope", "style": "Style", "grounding_rules": "Grounding rules",
                  "refusal_rules": "Refusal rules", "tool_rules": "Tool rules", "output_format": "Output format"}


def render() -> None:
    header("Agent configuration", "The generated agent is a single JSON definition: prompt, retrieval, chunking, tools and "
           "output contract. The chat runner executes exactly this file.")
    if not need_run():
        return
    f = state.factory()
    if f is not None and f.definition is None and f.groundability is not None:
        with st.container(border=True):
            md(card("", "<p>Requirements are ready. Generate the agent: ForgeAI selects tools, writes the system prompt in named "
                        "sections and sets retrieval from the calibration.</p>"))
            if st.button("Generate agent definition", type="primary", icon=":material/auto_awesome:"):
                guarded(f.generate_agent, "Selecting tools and writing the agent…")
    d = state.art("agent_definition.json")
    if not d:
        st.info("No agent definition yet.")
        return

    r, ch, oc = d["retrieval"], d["chunking"], d["output_contract"]
    stat_row([
        stat("Version", f"v{d['version']}", "git", "after optimization" if d["version"] > 1 else "initial generation"),
        stat("Tools", str(len(d["tools"])), "wrench", ", ".join(t["name"] for t in d["tools"]) or "documents only"),
        stat("Top-k", str(r["top_k"]), "search", f"hybrid alpha {r['hybrid_alpha']}"),
        stat("Refusal gate", str(r["refusal_threshold"]), "shield", "minimum retrieval score"),
    ])
    st.write("")
    md(f'<div style="font-weight:600;font-size:1.05rem">{esc(d["name"])}</div>'
       f'<div style="color:var(--muted);font-size:.9rem;margin:.15rem 0 .8rem">{esc(d.get("description", ""))}</div>')

    t1, t2, t3, t4, t5, t6 = st.tabs([":material/article: System prompt", ":material/search: Retrieval", ":material/view_agenda: Chunking",
                                      ":material/build: Tools", ":material/data_object: Output contract", ":material/code: Full definition"])
    with t1:
        secs = d.get("prompt_sections") or {}
        if secs:
            note(f"{len(secs)} named sections. Role and style are LLM-written; grounding, refusal and output rules are written by code.")
            for k, v in secs.items():
                if v.strip():
                    with st.expander(SECTION_TITLES.get(k, k.replace("_", " ").capitalize()), expanded=k in {"role", "grounding_rules"}):
                        st.code(v, language="markdown", wrap_lines=True)
        section("Assembled system prompt", "code")
        st.code(d["system_prompt"], language="markdown", wrap_lines=True)
    with t2:
        c1, c2 = st.columns([1, 1.2], gap="medium")
        c1.markdown(card("Retrieval settings", kv([
            ("Embedding model", esc(r["embedding_model"])), ("Backend", esc(r["embedding_backend"])),
            ("Top-k", str(r["top_k"])), ("Hybrid alpha", f"{r['hybrid_alpha']} dense / {round(1 - r['hybrid_alpha'], 2)} BM25"),
            ("Refusal threshold", str(r["refusal_threshold"])),
            ("Query expansion", badge("On", "ok") if r["query_expansion"] else badge("Off", "neutral")),
        ]), "search"), unsafe_allow_html=True)
        with c2:
            st.json(r)
        kb = d.get("knowledge_base") or {}
        if kb:
            md(card("Knowledge base", kv([("Collection", f"<code>{esc(kb.get('collection', ''))}</code>"),
                                          ("Index", f"<code>{esc(kb.get('index_dir', ''))}</code>"),
                                          ("Documents", esc(", ".join(kb.get("documents", []))))]), "database"))
    with t3:
        c1, c2 = st.columns([1, 1.2], gap="medium")
        c1.markdown(card("Chunking configuration", kv([
            ("Strategy", esc(ch["strategy"])), ("Chunk size", f"{ch['chunk_size']} characters"),
            ("Overlap", f"{ch['chunk_overlap']} characters"), ("CSV rows per chunk", str(ch["csv_rows_per_chunk"])),
        ]), "layers"), unsafe_allow_html=True)
        with c2:
            st.json(ch)
    with t4:
        audit = state.art("03_tool_selection.json") or []
        attached = {t["name"]: t for t in d["tools"]}
        if not audit and not attached:
            st.info("No tool selection audit recorded.")
        for a in audit:
            on = a.get("attached") or a["tool"] in attached
            with st.container(border=True):
                x, y = st.columns([3, 1], vertical_alignment="center")
                x.markdown(f'<div style="font-weight:600"><code>{esc(a["tool"])}</code></div>'
                           f'<div style="color:var(--muted);font-size:.85rem;margin-top:.2rem">'
                           f'{esc(attached[a["tool"]]["reason"] if a["tool"] in attached else a["reason"])}</div>', unsafe_allow_html=True)
                y.markdown('<div style="text-align:right">' + (badge("Attached", "ok", "check") if on else badge("Not attached", "neutral"))
                           + "</div>", unsafe_allow_html=True)
                sig = a.get("signals") or []
                note(f"Signals: {esc(', '.join(sig)) if sig else 'none'}. LLM vote: {'yes' if a.get('llm_vote') else 'no'}. "
                     f"Hard requirements met: {'yes' if a.get('requirements_met') else 'no'}.")
        note("A tool is attached only when its hard requirements are met and the requirements contain its signals; an LLM vote alone cannot attach one.")
    with t5:
        c1, c2 = st.columns([1, 1.2], gap="medium")
        c1.markdown(card("Output contract", kv([
            ("Format", esc(oc["format"].upper())),
            ("Citations", badge("Required", "info") if oc["citation_required"] else badge("Optional", "neutral")),
            ("Max answer length", f"{oc['max_answer_words']} words"),
        ]) + f'<div class="sub" style="margin:.8rem 0 .3rem">Refusal message</div><p style="font-style:italic">“{esc(oc["refusal_message"])}”</p>',
            "code"), unsafe_allow_html=True)
        with c2:
            st.caption("Response schema")
            st.json(oc.get("schema") or oc.get("schema_") or {})
    with t6:
        st.code(json.dumps(d, indent=2, ensure_ascii=False), language="json")

    st.write("")
    a, b, _ = st.columns([1.3, 1.3, 2])
    with a:
        download(state.ss.run_dir, "Download agent definition", "agent_definition.json")
    with b:
        download(state.ss.run_dir, "Download tool audit", "03_tool_selection.json", key="dl_tools")
    _versions()


def _versions() -> None:
    vdir = Path(state.ss.run_dir) / "agent_versions"
    files = sorted(vdir.glob("agent_definition.v*.json"), key=lambda p: int(p.stem.rsplit("v", 1)[-1])) if vdir.is_dir() else []
    if len(files) < 2:
        return
    section("Version history", "git", "every candidate the optimizer evaluated")
    rows = []
    for p in files:
        dd = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"Version": f"v{dd['version']}", "Top-k": dd["retrieval"]["top_k"], "Alpha": dd["retrieval"]["hybrid_alpha"],
                     "Gate": dd["retrieval"]["refusal_threshold"], "Chunk size": dd["chunking"]["chunk_size"],
                     "Query expansion": dd["retrieval"]["query_expansion"], "Prompt chars": len(dd["system_prompt"]), "File": p.name})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
