"""Requirements review (human checkpoint) rendered as structured cards."""
from __future__ import annotations

import streamlit as st

from forgeai.models import Requirements

from .. import state
from ..components import badge, card, chips, download, esc, file_row, md, section
from ._common import header, need_run


def _lines(xs: list[str]) -> str:
    return "\n".join(xs)


def render() -> None:
    header("Requirements", "What the agent is for, who it serves and where its boundaries are. Written from the brief and "
           "the intake answers, then pruned by the groundability guard.")
    if not need_run():
        return
    req = state.art("01_requirements.json")
    if not req:
        st.info("No requirements yet. Complete the intake interview first.")
        return
    f = state.factory()
    editable = f is not None and f.definition is None

    status = badge("Approved by a reviewer", "ok", "check") if req.get("approved_by_human") else (
        badge("Awaiting your approval", "warn", "clock") if editable else badge("Generated unattended", "neutral"))
    md(f'<div style="display:flex;gap:.5rem;align-items:center;margin:-.6rem 0 1rem">{status}'
       f'{badge(str(len(req["must_answer_topics"])) + " must-answer", "info")}'
       f'{badge(str(len(req["must_refuse_topics"])) + " must-refuse", "neutral")}</div>')

    c1, c2 = st.columns([2, 1], gap="medium")
    c1.markdown(card("Agent purpose", f'<p style="font-size:1.02rem;font-weight:600;margin-bottom:.35rem">{esc(req["agent_name"])}</p>'
                     f'<p>{esc(req["scope"])}</p>', "target"), unsafe_allow_html=True)
    with c2:
        md(card("Target audience", f"<p>{esc(req['audience'])}</p>", "users"))
        st.write("")
        md(card("Tone", f"<p>{esc(req['tone'])}</p>", "message"))

    c3, c4 = st.columns(2, gap="medium")
    c3.markdown(card("Must-answer topics", chips(req["must_answer_topics"]), "check"), unsafe_allow_html=True)
    c4.markdown(card("Must-refuse topics", chips(req["must_refuse_topics"]), "ban"), unsafe_allow_html=True)

    c5, c6 = st.columns(2, gap="medium")
    gaps = req.get("knowledge_gaps") or []
    c5.markdown(card("Knowledge gaps", (chips(gaps) + '<div class="sub" style="margin-top:.5rem">Requested but not supported by the '
                                        'documents, so the agent refuses them by design.</div>') if gaps else
                     '<span class="sub">None: every requested topic is supported by the documents.</span>', "alert"),
                unsafe_allow_html=True)
    assumptions = req.get("assumptions") or []
    c6.markdown(card("Assumptions", "<ul style='margin:0;padding-left:1.1rem;font-size:.9rem'>" +
                     "".join(f"<li style='margin:.15rem 0'>{esc(a)}</li>" for a in assumptions) + "</ul>" if assumptions else
                     '<span class="sub">None recorded.</span>', "info"), unsafe_allow_html=True)

    docs = req.get("documents") or []
    if docs:
        section("Source documents", "file")
        cols = st.columns(min(3, len(docs)))
        for i, d in enumerate(docs):
            cols[i % len(cols)].markdown(file_row(d["filename"], f"{d['chars']:,} chars"), unsafe_allow_html=True)

    if editable:
        section("Review and approve", "checklist", "edits here change what the agent is generated from")
        with st.form("req"):
            c1, c2 = st.columns(2)
            name = c1.text_input("Agent name", req["agent_name"])
            tone = c2.text_input("Tone", req["tone"])
            scope = st.text_area("Scope", req["scope"])
            audience = st.text_input("Audience", req["audience"])
            c3, c4 = st.columns(2)
            must = c3.text_area("Must-answer topics (one per line)", _lines(req["must_answer_topics"]), height=200)
            refuse = c4.text_area("Must-refuse topics (one per line)", _lines(req["must_refuse_topics"]), height=200)
            ok = st.form_submit_button("Approve requirements", type="primary", icon=":material/check:")
        if ok:
            edited = Requirements(**{**req, "agent_name": name, "tone": tone, "scope": scope, "audience": audience,
                                     "must_answer_topics": [x.strip() for x in must.splitlines() if x.strip()],
                                     "must_refuse_topics": [x.strip() for x in refuse.splitlines() if x.strip()]})
            f.approve_requirements(edited)
            st.success("Approved. Generate the agent next.")
            st.button("Go to Agent Configuration", icon=":material/tune:", on_click=state.go, args=("Agent Configuration",))

    st.write("")
    download(state.ss.run_dir, "Download requirements.json", "01_requirements.json")
