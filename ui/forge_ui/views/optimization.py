"""Optimization history: the critic-optimizer iterations that actually ran."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from .. import state, theme
from ..components import badge, delta, download, esc, guarded, md, section, trajectory
from ..data import FAILURE_LABELS, pct, scorecards
from ..icons import icon
from ._common import header, need_run, note, trajectory_steps


def render() -> None:
    header("Optimization", "The critic classifies failures, picks the largest group and applies one targeted fix per iteration "
           "(at most three). A change is kept only if the score improves.")
    if not need_run():
        return
    f = state.factory()
    if f is not None and f.baseline is not None and not f.changes and not f.stop_reason:
        with st.container(border=True):
            c1, c2 = st.columns([1.4, 2], vertical_alignment="center")
            if c1.button("Run critic-optimizer loop (max 3 iterations)", type="primary", icon=":material/autorenew:"):
                prog = st.progress(0.0)
                f.on_status = lambda s: prog.progress(min(1.0, s.progress), s.message[:100])
                if guarded(f.optimize, "Diagnosing failures and applying targeted fixes…") is not None:
                    guarded(f.write_report, "Writing report…")
            with c2:
                note("Writes the iteration log and the final quality report when it finishes.")

    cards = scorecards(state.ss.run_dir)
    log = state.art("05_iteration_log.json") or []
    report = state.art("report.json")
    if not cards:
        st.info("No baseline evaluation yet. Optimization starts from the baseline scorecard.")
        return
    trajectory(trajectory_steps(cards, log, report))

    if len(cards) > 1:
        section("Score across iterations", "trend")
        rows = []
        for c in cards:
            lbl = "Baseline" if c["iteration"] == 0 else f"Iteration {c['iteration']}"
            rows += [{"stage": lbl, "metric": "Score", "value": c["overall_score"]},
                     {"stage": lbl, "metric": "Pass rate", "value": c["pass_rate"]}]
        df = pd.DataFrame(rows)
        order = list(dict.fromkeys(df["stage"]))
        lo = max(0.0, df["value"].min() - 0.1)
        enc = dict(x=alt.X("stage:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
                   y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[lo, 1]), axis=alt.Axis(format="%", tickCount=5)),
                   color=alt.Color("metric:N", scale=alt.Scale(domain=["Score", "Pass rate"], range=[theme.VIOLET, theme.SERIES_2])))
        tip = [alt.Tooltip("stage:N", title="Stage"), alt.Tooltip("metric:N", title="Metric"), alt.Tooltip("value:Q", title="Value", format=".1%")]
        line = alt.Chart(df).mark_line(strokeWidth=2).encode(**enc)
        pts = alt.Chart(df).mark_point(filled=True, size=70, stroke=theme.SURFACE, strokeWidth=2, opacity=1).encode(**enc, tooltip=tip)
        with st.container(border=True):
            st.altair_chart(theme.chart((line + pts).properties(height=230)), width="stretch", theme=None)

    section("Iteration timeline", "git", f"{len(log)} iteration{'s' if len(log) != 1 else ''} ran")
    base = cards[0]
    fb = base["failures_by_category"]
    md(f'<div class="f-tl"><div class="item"><span class="node base">{icon("flask", 12)}</span><div class="f-card">'
       f'<div style="display:flex;justify-content:space-between;align-items:center;gap:1rem"><h4 style="margin:0">Baseline evaluation</h4>'
       f'{badge("agent v" + str(base["agent_version"]), "neutral")}</div>'
       f'<div class="f-kv" style="margin-top:.7rem"><div class="k">Score</div><div class="v"><b>{pct(base["overall_score"])}</b>, '
       f'pass rate {pct(base["pass_rate"])} ({base["passed"]}/{base["total"]})</div>'
       f'<div class="k">Failures</div><div class="v">{esc(", ".join(f"{v} {FAILURE_LABELS.get(k, k).lower()}" for k, v in fb.items())) or "none"}</div>'
       f'</div></div></div></div>')

    if not log:
        st.info("No optimization iterations ran for this agent." if report else "No optimization iterations yet.")
    for ch in log:
        kept = ch.get("kept")
        node = "ok" if kept else "rev"
        status = badge("Kept", "ok", "check") if kept else badge("Reverted", "neutral", "refresh")
        now = ch.get("diff", {}).get("targeted_cases_now_passing", [])
        what = ch["what_changed"].split(" [REVERTED")[0]
        md(f'<div class="f-tl"><div class="item"><span class="node {node}">{icon("check" if kept else "refresh", 12)}</span><div class="f-card">'
           f'<div style="display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap">'
           f'<h4 style="margin:0">Iteration {ch["iteration"]}</h4><div style="display:flex;gap:.4rem">'
           f'{badge("Target: " + FAILURE_LABELS.get(ch["target_category"], ch["target_category"]), "warn")}{status}</div></div>'
           f'<div class="f-kv" style="margin-top:.75rem">'
           f'<div class="k">Score</div><div class="v">{pct(ch["score_before"])} to {pct(ch.get("score_after"))}&nbsp;&nbsp;'
           f'{delta(ch["score_before"], ch.get("score_after"))}</div>'
           f'<div class="k">Identified failures</div><div class="v">{len(ch["addressed_cases"])} case{"s" if len(ch["addressed_cases"]) != 1 else ""}: '
           f'{esc(", ".join(ch["addressed_cases"]))}</div>'
           f'<div class="k">Diagnosis</div><div class="v">{esc(ch["why"])}</div>'
           f'<div class="k">Change applied</div><div class="v">{esc(what)}</div>'
           f'<div class="k">Improvement</div><div class="v">{esc(", ".join(now)) + " now passing" if now else "no targeted case flipped to passing"}'
           f'{"" if kept else "; change reverted"}</div>'
           f'</div></div></div></div>')
        with st.expander(f"Iteration {ch['iteration']} diff"):
            dif = ch.get("diff", {})
            if "before" in dif and "after" in dif:
                a, b = st.columns(2)
                a.caption(f"Before ({dif.get('section', '')})")
                a.code(dif["before"], language="markdown", wrap_lines=True)
                b.caption("After")
                b.code(dif["after"], language="markdown", wrap_lines=True)
            elif "added" in dif:
                st.caption(f"Added to {dif.get('section', 'prompt')}")
                st.code(dif["added"], language="markdown", wrap_lines=True)
            st.json(dif, expanded=False)

    stop = (report or {}).get("stop_reason") or (f.stop_reason if f else "")
    if stop:
        md(f'<div class="f-card" style="margin-top:.4rem"><h4>{icon("info", 15)}Stop reason</h4><p>{esc(stop)}</p></div>')
    if log:
        st.write("")
        download(state.ss.run_dir, "Download iteration log", "05_iteration_log.json")
