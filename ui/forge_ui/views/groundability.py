"""Groundability: which requested topics the documents can actually support."""
from __future__ import annotations

from collections import Counter

import streamlit as st

from .. import state, theme
from ..components import VERDICT, badge, card, chips, esc, item_list, kv, md, section
from ..icons import icon
from ._common import header, need_run


def render() -> None:
    header("Groundability", "Before an agent is generated, every requested topic is tested against the documents: retrieval "
           "strength against a calibrated threshold first, then an LLM audit of the evidence.")
    if not need_run():
        return
    g = state.art("02_groundability.json")
    if not g:
        st.info("Groundability has not been checked yet. It runs after the intake interview.")
        return
    topics = g["topics"]
    n = Counter(t["verdict"] for t in topics)
    total = max(1, len(topics))
    cal = state.art("kb/calibration.json") or {}
    docs = [d["filename"] for d in (state.art("00_documents.json") or []) if d.get("status") == "ok"]

    left, right = st.columns([1.6, 1], gap="medium")
    with left:
        meter = "".join(f'<i style="width:{n[v] / total * 100:.1f}%;background:{c}"></i>'
                        for v, c in (("supported", theme.GOOD), ("partial", theme.WARN), ("unsupported", theme.BAD)) if n[v])
        legend = "".join(f'<span><i style="background:{c}"></i>{lbl} {n[v]}</span>'
                         for v, lbl, c in (("supported", "Supported", theme.GOOD), ("partial", "Partial", theme.WARN),
                                           ("unsupported", "Unsupported", theme.BAD)))
        md(card("Topic coverage", f'<div style="font-size:1.6rem;font-weight:650;letter-spacing:-.02em">'
                f'{n["supported"]}<span style="color:var(--faint);font-size:1rem;font-weight:500"> of {len(topics)} topics supported</span></div>'
                f'<div class="f-meter">{meter}</div><div class="f-legend">{legend}</div>'
                f'<p style="margin-top:.8rem;color:var(--muted);font-size:.88rem">{esc(g["summary"])}</p>', "shield"))
    with right:
        if cal:
            md(card("Refusal threshold", kv([
                ("Calibrated threshold", f"<b>{cal.get('threshold')}</b>"),
                ("Off-domain p90", str(cal.get("off_domain_p90"))),
                ("In-domain median", str(cal.get("in_domain_median"))),
                ("Embeddings", esc(str(cal.get("embedding_backend")))),
            ]) + '<div class="sub" style="margin-top:.6rem">Questions scoring below the threshold are refused before the LLM is called.</div>',
                "gauge"))

    c1, c2, c3 = st.columns(3, gap="medium")
    sup = [t for t in topics if t["verdict"] == "supported"]
    uns = [t for t in topics if t["verdict"] != "supported"]
    c1.markdown(card("Supported topics", item_list([(icon("check", 15, "c-ok"), esc(t["topic"]), "", f"{t['best_score']:.2f}") for t in sup],
                                                   "No topic is fully supported."), "check"), unsafe_allow_html=True)
    c2.markdown(card("Unsupported or partial", item_list([(icon("x" if t["verdict"] == "unsupported" else "minus", 15,
                                                                 "c-bad" if t["verdict"] == "unsupported" else "c-warn"),
                                                            esc(t["topic"]), esc(VERDICT[t["verdict"]][0]), f"{t['best_score']:.2f}") for t in uns],
                                                          "Every topic is supported."), "alert"), unsafe_allow_html=True)
    c3.markdown(card("Knowledge gaps", chips(g.get("knowledge_gaps") or [], "No gaps found.") +
                     ('<div class="sub" style="margin-top:.55rem">Added to the must-refuse list.</div>' if g.get("knowledge_gaps") else ""),
                     "ban"), unsafe_allow_html=True)

    section("Document coverage", "file", "how many requested topics each document or tool provides evidence for")
    used = Counter(s for t in topics for s in t.get("evidence_sources", []))
    rows = []
    for d in sorted(set(docs) | set(used), key=lambda x: -used.get(x, 0)):
        k = used.get(d, 0)
        is_tool = d.startswith("tool:")
        rows.append((icon("wrench" if is_tool else "file", 15, "c-v" if k else "c-m"),
                     esc(d[5:] + " (tool)" if is_tool else d), "", badge(f"{k} topic{'s' if k != 1 else ''}", "info" if k else "neutral")))
    md(card("", item_list(rows, "No documents recorded.")))

    section("Topic evidence", "search")
    for t in topics:
        label, kind, ic = VERDICT[t["verdict"]]
        thr = cal.get("threshold")
        with st.container(border=True):
            a, b = st.columns([3, 1], vertical_alignment="center")
            a.markdown(f'<div style="font-weight:600">{esc(t["topic"])}</div>'
                       f'<div style="color:var(--faint);font-size:.8rem">best retrieval score {t["best_score"]:.3f}'
                       f'{f" (threshold {thr})" if thr is not None else ""}'
                       f'{", sources: " + esc(", ".join(t["evidence_sources"])) if t.get("evidence_sources") else ""}</div>',
                       unsafe_allow_html=True)
            b.markdown(f'<div style="text-align:right">{badge(label, kind, ic)}</div>', unsafe_allow_html=True)
            if t.get("evidence_snippet") or t.get("reasoning"):
                with st.expander("Evidence and reasoning"):
                    if t.get("evidence_snippet"):
                        st.markdown(f"> {t['evidence_snippet']}")
                    if t.get("reasoning"):
                        st.caption(f"Reasoning: {t['reasoning']}")
