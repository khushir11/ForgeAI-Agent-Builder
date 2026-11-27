"""Helpers shared by several views."""
from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from .. import state
from ..components import empty_state, md, page_header
from ..data import STAGE_LABELS


def header(title: str, desc: str = "") -> None:
    """Page header with the active run as breadcrumb."""
    crumb = None
    if state.ss.run_dir:
        s = state.summary(state.ss.run_dir) if Path(state.ss.run_dir).is_dir() else None
        if s:
            crumb = f"<b>{s['agent_name']}</b>&nbsp;&nbsp;/&nbsp;&nbsp;{Path(s['run_dir']).name}"
    page_header(title, desc, crumb)


def need_run() -> bool:
    if state.ss.run_dir:
        return True
    empty_state("No run selected",
                "Start a new agent on Create Agent, or choose an existing run from the selector at the top of the sidebar.",
                "layers")
    st.write("")
    c1, c2, _ = st.columns([1, 1, 3])
    c1.button("Create agent", type="primary", icon=":material/add:", on_click=state.go, args=("Create Agent",), key="nr_create")
    c2.button("Go to dashboard", on_click=state.go, args=("Dashboard",), key="nr_dash")
    return False


def live_progress(poll: bool = True) -> None:
    """Progress of the selected run; re-polls while a background (unattended) run is working."""
    stt = state.art("status.json")
    if not stt:
        return
    label = STAGE_LABELS.get(stt["stage"], stt["stage"])
    st.progress(min(1.0, stt["progress"]), f"{label}: {stt['message'][:120]}")
    if stt.get("error"):
        st.error(stt["error"])
    elif poll and stt["stage"] not in {"done", "failed"} and state.factory() is None:
        time.sleep(2)
        st.rerun()


def note(text: str) -> None:
    md(f'<div class="sub" style="color:var(--muted);font-size:.84rem;margin:.2rem 0 .6rem">{text}</div>')


def trajectory_steps(cards: list[dict], log: list[dict], report: dict | None) -> list[dict]:
    """Baseline -> each evaluated iteration -> final kept agent, straight from scorecards/log/report."""
    kept = {c["iteration"]: c.get("kept") for c in log}
    out = []
    for c in cards:
        it = c["iteration"]
        if it == 0:
            meta = f"{c['passed']}/{c['total']} passed"
        else:
            meta = f"{c['passed']}/{c['total']} passed, " + ("kept" if kept.get(it) else "reverted")
        out.append({"label": "Baseline" if it == 0 else f"Iteration {it}", "score": c["overall_score"], "meta": meta,
                    "reverted": it > 0 and not kept.get(it)})
    if report:
        fs = report["final_score"]
        src = "baseline agent" if fs.get("from_iteration", 0) == 0 else f"from iteration {fs['from_iteration']}"
        out.append({"label": f"Final, agent v{report.get('final_agent_version', '?')}", "score": fs["overall"],
                    "meta": f"{fs['passed']}/{fs['total']} passed, {src}"})
    return out
