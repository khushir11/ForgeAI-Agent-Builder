"""ForgeAI dashboard (Streamlit).

    streamlit run ui/app.py

Design: every page renders from the artifacts on disk for the *selected run*
(st.session_state.run_dir). Action buttons call the same FactoryRun stage methods as the
CLI, which write those artifacts. So the dashboard can (a) drive a new run step by step with
a human checkpoint, (b) launch an unattended run in the background, and (c) inspect any
past or committed demo run - all with one rendering path.

Layout of the UI package (ui/forge_ui/):
    theme.py       design tokens + stylesheet + chart style
    components.py  reusable HTML/Streamlit building blocks
    data.py        read-only artifact access and derived metrics (no LLM calls)
    state.py       session state, navigation, run selection
    views/         one module per page, each exposing render()
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

UI = Path(__file__).resolve().parent
ROOT = UI.parent
for p in (str(ROOT), str(UI)):
    if p not in sys.path:
        sys.path.insert(0, p)

from forgeai import __version__  # noqa: E402
from forgeai.config import settings  # noqa: E402
from forge_ui import state, theme  # noqa: E402
from forge_ui.components import esc, md  # noqa: E402
from forge_ui.data import STAGE_LABELS  # noqa: E402
from forge_ui.icons import icon  # noqa: E402
from forge_ui.views import ROUTES  # noqa: E402

st.set_page_config(page_title="ForgeAI", page_icon="⚒️", layout="wide", initial_sidebar_state="auto")
theme.apply()
state.init()
ss = st.session_state


def sidebar() -> None:
    with st.sidebar:
        md(f'<div class="f-brand"><div class="mark">{icon("logo", 18)}</div>'
           f'<div><div class="name">ForgeAI</div><div class="tag">Agent engineering platform</div></div></div>')

        runs = state.all_summaries()
        if runs:
            paths = [r["run_dir"] for r in runs]
            labels = {r["run_dir"]: state.run_label(r) for r in runs}
            cur = str(Path(ss.run_dir)) if ss.run_dir else None
            options = ([None] if cur is None else []) + paths
            pick = st.selectbox("Active run", options, index=options.index(cur) if cur in options else 0,
                                format_func=lambda p: "Select a run…" if p is None else labels[p], label_visibility="collapsed")
            if pick and pick != cur:
                state.open_run(pick)
                st.rerun()

        st.radio("Navigate", state.PAGE_KEYS, key="nav", label_visibility="collapsed",
                 format_func=lambda k: f":material/{state.PAGE_ICONS[k]}: {k}")

        if ss.run_dir:
            stt = state.art("status.json") or {}
            stage = stt.get("stage", "")
            if stage and stage not in {"done", "failed"}:
                st.progress(min(1.0, float(stt.get("progress", 0))), STAGE_LABELS.get(stage, stage))

        ok, msg = state.connection_status()
        jp, jm = settings.judge_settings()
        dot = theme.GOOD if ok else theme.BAD
        md(f"""<div class="f-sbfoot">
          <div class="row"><span class="k">Model</span><span class="v" title="{esc(settings.llm_provider)}/{esc(settings.llm_model)}">{esc(settings.llm_model)}</span></div>
          <div class="row"><span class="k">Judge</span><span class="v" title="{esc(jp)}/{esc(jm)}">{esc(jm)}</span></div>
          <div class="row"><span class="k">Connection</span><span class="v" title="{esc(msg)}"><i class="f-dot" style="background:{dot}"></i>{"Connected" if ok else "Offline"}</span></div>
          <div class="row"><span class="k">Version</span><span class="v">v{esc(__version__)}</span></div>
        </div>""")


sidebar()
ROUTES[ss.nav]()
