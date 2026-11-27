"""Home dashboard: workspace statistics, recent runs and evaluations - all from stored runs."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from forgeai.config import settings

from .. import state, theme
from ..components import (badge, card, esc, item_list, md, section, stage_badge, stat, stat_row)
from ..data import STAGE_LABELS, activity_by_day, pct, relative_time, workspace_stats
from ..icons import icon


def render() -> None:
    runs = state.all_summaries()
    stats = workspace_stats(runs)

    top_l, top_r = st.columns([3, 2], gap="large")
    with top_l:
        md('<div class="f-ph" style="margin-bottom:1rem"><h1>Welcome to ForgeAI</h1>'
           '<p>Turn a one-paragraph brief and a folder of documents into a grounded agent, then measure it: '
           'an auto-generated eval set, an independent judge, up to three optimization passes and a report built '
           'only from the run\'s artifacts.</p></div>')
        b1, b2, _ = st.columns([1.1, 1, 1.2])
        b1.button("Create new agent", type="primary", icon=":material/add:", on_click=state.go, args=("Create Agent",),
                  width="stretch")
        b2.button("Open playground", icon=":material/chat:", on_click=state.go, args=("Agent Playground",),
                  disabled=not any(r["has_agent"] for r in runs), width="stretch")
    with top_r:
        rows = []
        for r in runs[:5]:
            kind = {"done": ("check", "c-ok"), "failed": ("x", "c-bad")}.get(r["stage"], ("clock", "c-v"))
            rows.append((icon(kind[0], 15, kind[1]), f"<b>{esc(r['agent_name'])}</b>",
                         esc(STAGE_LABELS.get(r["stage"], r["stage"])) + (f": {esc(r['message'][:80])}" if r["message"] else ""),
                         relative_time(r["updated_at"])))
        md(card("Recent activity", item_list(rows, "No runs yet. Create an agent to see activity here."), "clock"))

    st.write("")
    stat_row([
        stat("Agents created", str(stats["agents"]), "bot", f"{stats['runs']} run{'s' if stats['runs'] != 1 else ''} on disk"),
        stat("Evaluations", str(stats["evaluations"]), "flask", f"{stats['cases_judged']} test cases judged"),
        stat("Average evaluation score", pct(stats["avg_score"]), "gauge",
             f"final score across {stats['scored_runs']} run{'s' if stats['scored_runs'] != 1 else ''}" if stats["scored_runs"] else "no scored runs yet"),
        stat("Optimization runs", str(stats["iterations"]), "refresh",
             f"{stats['iterations_kept']} kept, {stats['iterations'] - stats['iterations_kept']} reverted" if stats["iterations"] else "no iterations yet"),
    ])

    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        section("Recent agent runs", "layers")
        _recent_runs(runs)
    with c2:
        section("Recent evaluation results", "flask")
        rows = []
        for r in [r for r in runs if r["final_card"]][:6]:
            c = r["final_card"]
            ok = c["pass_rate"] >= 0.8
            what = ("Final" if r["has_report"] else c["label"].capitalize())
            rows.append((icon("check" if ok else "alert", 15, "c-ok" if ok else "c-warn"), f"<b>{esc(r['agent_name'])}</b>",
                         f"{esc(what)}: {c['passed']}/{c['total']} passed ({pct(c['pass_rate'])}), agent v{c['agent_version']}",
                         f"<span style='color:var(--text);font-weight:600'>{pct(c['overall_score'])}</span>"))
        md(card("", item_list(rows, "No evaluations have been run yet.")))

    c3, c4 = st.columns([3, 2], gap="medium")
    with c3:
        section("Agent generation activity", "trend", "agents generated per day")
        act = activity_by_day(runs)
        if act:
            df = pd.DataFrame(act)
            ch = (alt.Chart(df).mark_bar(color=theme.VIOLET, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=26)
                  .encode(x=alt.X("day:O", title=None, axis=alt.Axis(labelAngle=0)),
                          y=alt.Y("agents:Q", title="Agents", axis=alt.Axis(tickMinStep=1, format="d")),
                          tooltip=[alt.Tooltip("day:O", title="Day"), alt.Tooltip("agents:Q", title="Agents generated")])
                  .properties(height=210))
            with st.container(border=True):
                st.altair_chart(theme.chart(ch), width="stretch", theme=None)
        else:
            md(card("", '<span class="sub">Activity appears after the first agent is generated.</span>'))
    with c4:
        section("Quick actions", "sparkle")
        with st.container(border=True):
            has = bool(state.ss.run_dir)
            q1, q2 = st.columns(2)
            q1.button("Upload documents", icon=":material/upload_file:", on_click=state.go, args=("Create Agent",),
                      width="stretch")
            q2.button("Document library", icon=":material/folder_open:", on_click=state.go, args=("Document Library",),
                      width="stretch", disabled=not has)
            q3, q4 = st.columns(2)
            q3.button("Evaluations", icon=":material/science:", on_click=state.go, args=("Evaluations",),
                      width="stretch", disabled=not has)
            q4.button("Quality report", icon=":material/description:", on_click=state.go, args=("Reports",),
                      width="stretch", disabled=not has)
            if st.button("Check LLM & embeddings", icon=":material/monitor_heart:", width="stretch"):
                _system_check()


def _recent_runs(runs: list[dict]) -> None:
    if not runs:
        md(card("", '<span class="sub">No runs found in '
                f'<code>{esc(str(settings.runs_dir))}</code> or <code>demos/</code>.</span>'))
        return
    with st.container(border=True):
        for i, r in enumerate(runs[:6]):
            if i:
                md('<div style="border-top:1px solid #1F2638;margin:.1rem 0 .5rem"></div>')
            a, b, c, d = st.columns([3.2, 1.4, 1.1, 0.9], vertical_alignment="center")
            active = state.ss.run_dir and str(state.ss.run_dir) == r["run_dir"]
            a.markdown(f"<div style='font-weight:600;font-size:.92rem'>{esc(r['agent_name'])}"
                       f"{' ' + badge('Active', 'info') if active else ''}</div>"
                       f"<div style='color:var(--faint);font-size:.78rem'>{esc(r['run_id'])}</div>", unsafe_allow_html=True)
            b.markdown(stage_badge(r["stage"], STAGE_LABELS.get(r["stage"], r["stage"])), unsafe_allow_html=True)
            score = (f"<div style='font-weight:600;font-variant-numeric:tabular-nums'>{pct(r['final'])}</div>"
                     f"<div style='color:var(--faint);font-size:.75rem'>final score</div>") if r["final"] is not None else \
                "<div style='color:var(--faint);font-size:.8rem'>not scored</div>"
            c.markdown(score, unsafe_allow_html=True)
            d.button("Open", key=f"open_{r['run_dir']}", on_click=state.open_run, args=(r["run_dir"],),
                     disabled=bool(active), width="stretch")


def _system_check() -> None:
    from forgeai.llm import make_judge_llm, make_llm
    from forgeai.retrieval import get_embedder

    for label, cl in (("Agent LLM", make_llm()), ("Judge LLM", make_judge_llm())):
        ok, msg = cl.health()
        (st.success if ok else st.error)(f"{label} {cl.model}: {msg}")
    emb = get_embedder(settings.embedding_model, settings.embedding_backend)
    (st.success if emb.backend == "sentence-transformers" else st.warning)(f"Embeddings: {emb.backend}")
    state.connection_status.clear()
