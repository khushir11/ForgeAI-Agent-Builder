"""Final quality report, built only from the run's artifacts (report.json / report.md)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from .. import state
from ..components import badge, card, download, esc, item_list, kv, md, section, trajectory
from ..data import FAILURE_LABELS, TYPE_LABELS, pct, scorecards
from ..icons import icon
from ._common import header, need_run, trajectory_steps


def render() -> None:
    header("Quality report", "An engineering evaluation of the generated agent. Every number below is read from the run's "
           "scorecards and logs; caveats are detected automatically, not written by an LLM.")
    if not need_run():
        return
    p = Path(state.ss.run_dir) / "report.md"
    rep = state.art("report.json")
    if not p.is_file() or not rep:
        st.info("Report not generated yet. It is written when the optimization loop finishes.")
        return

    fs, ini = rep["final_score"], rep["initial_score"]
    top_l, top_r = st.columns([3, 1.4], vertical_alignment="bottom")
    with top_l:
        md(f'<div style="font-size:1.15rem;font-weight:650">{esc(rep["agent_name"])}</div>'
           f'<div style="color:var(--muted);font-size:.85rem;margin-top:.15rem">Run <code>{esc(rep["run_id"])}</code>, '
           f'agent v{rep.get("initial_agent_version", 1)} to v{rep.get("final_agent_version", "?")}</div>')
    with top_r:
        a, b = st.columns(2)
        with a:
            download(state.ss.run_dir, "Markdown", "report.md", key="dl_rep_md")
        with b:
            download(state.ss.run_dir, "JSON", "report.json", key="dl_rep_json")
    st.write("")

    tab1, tab2 = st.tabs([":material/insights: Summary", ":material/article: Full report"])
    with tab1:
        md(f'<div class="f-card" style="margin-bottom:1rem"><h4>{icon("info", 15)}Overall evaluation summary</h4>'
           f'<p style="font-size:.98rem">{esc(rep["headline"])}</p>'
           f'<p class="sub" style="margin-top:.4rem;color:var(--muted)">Stop reason: {esc(rep.get("stop_reason") or "n/a")}</p></div>')
        trajectory(trajectory_steps(scorecards(state.ss.run_dir), rep.get("optimization_history", []), rep))
        st.write("")

        c1, c2, c3 = st.columns(3, gap="medium")
        es = rep["eval_set"]
        c1.markdown(card("Final score", kv([
            ("Score", f"<b>{pct(fs['overall'])}</b>"), ("Pass rate", pct(fs["pass_rate"])),
            ("Cases passed", f"{fs['passed']} of {fs['total']}"), ("Baseline", pct(ini["overall"])),
            ("Change", f"{(fs['overall'] - ini['overall']) * 100:+.1f} pts"),
        ]), "gauge"), unsafe_allow_html=True)
        c2.markdown(card("Evaluation set", kv([("Cases", str(es["total"]))] +
                                              [(TYPE_LABELS.get(k, k), str(v)) for k, v in es["by_type"].items()] +
                                              [("Rejected in validation", str(es["rejected_during_generation"]))]), "flask"),
                    unsafe_allow_html=True)
        u, mdl = rep.get("usage", {}), rep.get("models", {})
        c3.markdown(card("Models and cost", kv([
            ("Agent model", esc(f"{mdl.get('agent_and_factory', {}).get('provider', '?')}/{mdl.get('agent_and_factory', {}).get('model', '?')}")),
            ("Judge model", esc(f"{mdl.get('judge', {}).get('provider', '?')}/{mdl.get('judge', {}).get('model', '?')}")),
            ("LLM calls", f"{u.get('calls', '?'):,}" if isinstance(u.get("calls"), int) else str(u.get("calls", "?"))),
            ("Tokens", f"{u.get('total_tokens', 0):,}"), ("Wall time", f"{u.get('wall_seconds', '?')} s"),
        ]), "database"), unsafe_allow_html=True)

        section("Score by case type", "layers", "final scorecard")
        bt = pd.DataFrame([{"Case type": TYPE_LABELS.get(t, t), "Passed": int(v["passed"]), "Total": int(v["total"]),
                            "Score": v["score"], "Pass rate": v["pass_rate"]} for t, v in fs["by_type"].items()])
        st.dataframe(bt, hide_index=True, width="stretch", column_config={
            "Score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
            "Pass rate": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent")})

        section("Remaining failures", "alert", f"{len(rep['remaining_failures'])} case(s)")
        if not rep["remaining_failures"]:
            md(card("", '<span class="sub">No remaining failures on this eval set. See the limitations below before reading too much into that.</span>'))
        for fl in rep["remaining_failures"]:
            cat = FAILURE_LABELS.get(fl.get("category") or "", "Uncategorised")
            with st.container(border=True):
                a, b = st.columns([4, 1.2])
                a.markdown(f'<div style="font-weight:600">{esc(fl["case_id"])}&nbsp;&nbsp;<span style="font-weight:400;color:var(--text)">'
                           f'{esc(fl["question"])}</span></div><div style="color:var(--muted);font-size:.86rem;margin-top:.3rem">'
                           f'{esc(fl["why"])}</div>' + (f'<div style="color:var(--faint);font-size:.8rem;margin-top:.25rem">'
                                                       f'{esc(fl["category_meaning"]).capitalize()}.</div>' if fl.get("category_meaning") else ""),
                           unsafe_allow_html=True)
                b.markdown(f'<div style="text-align:right;display:flex;flex-direction:column;gap:.3rem;align-items:flex-end">'
                           f'{badge(cat, "bad")}{badge(TYPE_LABELS.get(fl["type"], fl["type"]), "neutral")}</div>', unsafe_allow_html=True)
                if fl.get("agent_answer"):
                    with st.expander("Agent answer"):
                        st.write(fl["agent_answer"])

        section("Known limitations", "shield", "auto-detected caveats")
        md(card("", item_list([(icon("alert", 15, "c-warn"), esc(c), "", "") for c in rep.get("caveats", [])], "No caveats detected.")))

        section("Optimization history", "git")
        hist = rep.get("optimization_history", [])
        if hist:
            st.dataframe(pd.DataFrame([{
                "Iteration": h["iteration"], "Target": FAILURE_LABELS.get(h["target_category"], h["target_category"]),
                "Change": h["what_changed"].split(" [REVERTED")[0], "Score before": h["score_before"], "Score after": h.get("score_after"),
                "Outcome": "Kept" if h.get("kept") else "Reverted"} for h in hist]), hide_index=True, width="stretch",
                column_config={"Score before": st.column_config.NumberColumn(format="percent"),
                               "Score after": st.column_config.NumberColumn(format="percent"),
                               "Change": st.column_config.TextColumn(width="large")})
        else:
            md(card("", '<span class="sub">No optimization iterations were run.</span>'))
    with tab2:
        with st.container(border=True):
            st.markdown(p.read_text(encoding="utf-8"), unsafe_allow_html=True)
