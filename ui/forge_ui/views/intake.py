"""Intake interview: up to five clarifying questions, answered by the user or recorded as assumptions."""
from __future__ import annotations

import streamlit as st

from .. import state
from ..components import badge, card, esc, guarded, md, section
from ._common import header, need_run, note


def render() -> None:
    header("Intake interview", "ForgeAI reads the brief and the documents and asks at most five clarifying questions. "
           "Unanswered questions become conservative, labelled assumptions.")
    if not need_run():
        return
    f = state.factory()
    if f is None:
        _readonly()
        return

    if not f.questions:
        with st.container(border=True):
            md(card("", "<p>Draft questions from the brief and the ingested documents. You'll be able to answer them, "
                        "or leave any blank to let the factory decide and record its assumption.</p>"))
            if st.button("Draft clarifying questions (max 5)", type="primary", icon=":material/forum:"):
                guarded(f.draft_questions, "Reading the brief and documents…")
                st.rerun()
    if f.questions:
        section("Clarifying questions", "message", f"{len(f.questions)} of max 5")
        with st.container(border=True):
            note("Leave an answer empty to let the factory make (and record) a conservative assumption.")
            answers = [st.text_input(f"{i + 1}. {q}", key=f"ans_{i}") for i, q in enumerate(f.questions)]
            st.write("")
            if st.button("Write requirements document", type="primary", icon=":material/edit_document:"):
                if guarded(lambda: f.build_requirements(answers=answers), "Writing requirements…"):
                    guarded(f.check_groundability, "Checking which topics the documents can support…")
                    st.success("Requirements drafted and groundability checked. Review them next.")
        if f.requirements is not None:
            st.button("Review requirements", icon=":material/checklist:", on_click=state.go, args=("Requirements",))


def _readonly() -> None:
    req = state.art("01_requirements.json") or state.art("01_requirements_draft.json")
    if not req:
        st.info("This run is not interactive. Start a step-by-step run on Create Agent to answer questions.")
        return
    qa = req.get("clarifications", [])
    user = sum(c["answered_by"] == "user" for c in qa)
    section("Questions asked in this run", "message", f"{len(qa)} asked, {user} answered by a person, {len(qa) - user} assumed")
    if not qa:
        st.info("No clarifying questions were needed for this brief.")
    for i, c in enumerate(qa, 1):
        who = badge("Answered by you", "info", "users") if c["answered_by"] == "user" else badge("Assumption", "warn", "alert")
        md(f'<div class="f-card" style="margin-bottom:.6rem"><div style="display:flex;justify-content:space-between;gap:1rem;align-items:flex-start">'
           f'<div style="font-weight:600;font-size:.94rem">{i}. {esc(c["question"])}</div>{who}</div>'
           f'<p style="color:var(--muted);margin-top:.45rem">{esc(c["answer"])}</p></div>')
    if req.get("assumptions"):
        section("Recorded assumptions", "info")
        md(card("", "<ul style='margin:0;padding-left:1.1rem'>" + "".join(f"<li style='margin:.2rem 0'>{esc(a)}</li>" for a in req["assumptions"]) + "</ul>"))
