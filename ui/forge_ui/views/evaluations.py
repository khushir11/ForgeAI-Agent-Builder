"""Evaluation dashboard: scorecards, derived accuracies, charts and the per-case table."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from .. import state, theme
from ..components import badge, download, esc, guarded, md, section, stat, stat_row, trajectory
from ..data import FAILURE_LABELS, TYPE_LABELS, case_index, derived_metrics, pct, scorecards
from ._common import header, need_run, note, trajectory_steps


def render() -> None:
    header("Evaluations", "Every agent is tested on an auto-generated eval set. A deterministic check (facts, numbers, "
           "refusals, citations) can veto a case before the LLM judge scores it in two orders.")
    if not need_run():
        return
    _actions()
    run_dir = state.ss.run_dir
    cases = state.art("04_eval_set.json") or []
    cards = scorecards(run_dir)
    if not cases and not cards:
        st.info("No evaluation set yet. Generate the agent first, then generate the eval set here.")
        return
    if not cards:
        _eval_set(cases)
        st.info("The eval set is ready. Run the baseline evaluation to score the agent.")
        return

    log = state.art("05_iteration_log.json") or []
    report = state.art("report.json")
    trajectory(trajectory_steps(cards, log, report))
    st.write("")

    labels = [c["label"] for c in cards]
    kept_it = report["final_score"].get("from_iteration") if report else None
    default = next((i for i, c in enumerate(cards) if c["iteration"] == kept_it), len(cards) - 1)
    s1, _ = st.columns([1.3, 3])
    pick = s1.selectbox("Scorecard", labels, index=default,
                        format_func=lambda l: l.capitalize() + f" (agent v{cards[labels.index(l)]['agent_version']})"
                        + (", final" if cards[labels.index(l)]["iteration"] == kept_it else ""))
    card = cards[labels.index(pick)]
    cidx = case_index(run_dir)
    m = derived_metrics(card, cidx)
    initial = cards[0]["overall_score"]
    final = report["final_score"]["overall"] if report else card["overall_score"]

    stat_row([
        stat("Initial score", pct(initial), "target", "baseline, unbiased estimate"),
        stat("Final score", pct(final), "gauge", "kept agent" if report else "latest scorecard"),
        stat("Grounding accuracy", pct(m["grounding_accuracy"]), "shield", f"answerable cases passed (n={m['grounding_n']})"),
        stat("Refusal accuracy", pct(m["refusal_accuracy"]), "ban", f"should-refuse cases refused (n={m['refusal_n']})"),
    ])
    st.write("")
    stat_row([
        stat("Total test cases", str(card["total"]), "flask", f"in the {esc(card['label'])} scorecard"),
        stat("Passed", str(card["passed"]), "check", f"pass rate {pct(card['pass_rate'])}"),
        stat("Failed", str(m["failed"]), "x", ", ".join(f"{v} {FAILURE_LABELS.get(k, k).lower()}"
                                                        for k, v in card["failures_by_category"].items()) or "no failures"),
    ])

    c1, c2 = st.columns([1.4, 1], gap="medium")
    with c1:
        section("Score and pass rate by case type", "layers")
        rows = []
        for t, v in card["by_type"].items():
            rows += [{"type": TYPE_LABELS.get(t, t), "metric": "Score", "value": v["score"], "n": int(v["total"])},
                     {"type": TYPE_LABELS.get(t, t), "metric": "Pass rate", "value": v["pass_rate"], "n": int(v["total"])}]
        df = pd.DataFrame(rows)
        ch = (alt.Chart(df).mark_bar(cornerRadiusEnd=4, height=11)
              .encode(y=alt.Y("type:N", title=None, sort=None, axis=alt.Axis(labelLimit=140)),
                      yOffset=alt.YOffset("metric:N", sort=["Score", "Pass rate"]),
                      x=alt.X("value:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5)),
                      color=alt.Color("metric:N", scale=alt.Scale(domain=["Score", "Pass rate"], range=[theme.VIOLET, theme.SERIES_2])),
                      tooltip=[alt.Tooltip("type:N", title="Case type"), alt.Tooltip("metric:N", title="Metric"),
                               alt.Tooltip("value:Q", title="Value", format=".1%"), alt.Tooltip("n:Q", title="Cases")])
              .properties(height=max(170, 52 * len(card["by_type"]))))
        with st.container(border=True):
            st.altair_chart(theme.chart(ch), width="stretch", theme=None)
    with c2:
        section("Failures by category", "alert")
        with st.container(border=True):
            fails = card["failures_by_category"]
            if fails:
                fdf = pd.DataFrame([{"category": FAILURE_LABELS.get(k, k), "cases": v} for k, v in fails.items()])
                base = alt.Chart(fdf).encode(y=alt.Y("category:N", title=None, sort="-x", axis=alt.Axis(labelLimit=140)),
                                             x=alt.X("cases:Q", title="Cases", axis=alt.Axis(tickMinStep=1, format="d")))
                ch = (base.mark_bar(color=theme.BAD, cornerRadiusEnd=4, height=16)
                      .encode(tooltip=[alt.Tooltip("category:N", title="Category"), alt.Tooltip("cases:Q", title="Cases")])
                      + base.mark_text(align="left", dx=6, color=theme.MUTED, fontSize=11).encode(text="cases:Q"))
                st.altair_chart(theme.chart(ch.properties(height=max(150, 46 * len(fails)))), width="stretch", theme=None)
            else:
                md('<div style="padding:2.2rem 0;text-align:center;color:var(--muted)">No failures in this scorecard.</div>')

    section("Test cases", "search", f"{card['total']} cases, {esc(card['label'])} scorecard")
    _case_table(card, cidx)
    _eval_set(cases)


def _actions() -> None:
    f = state.factory()
    if f is None or f.definition is None or (f.cases and f.baseline is not None):
        return
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.2, 2], vertical_alignment="center")
        if not f.cases and c1.button("Generate evaluation set", type="primary", icon=":material/playlist_add:"):
            prog = st.progress(0.0)
            f.on_status = lambda s: prog.progress(min(1.0, s.progress), s.message[:100])
            guarded(f.generate_evals, "Generating test cases from the documents…")
        if f.cases and f.baseline is None and c2.button("Run baseline evaluation", type="primary", icon=":material/play_arrow:"):
            prog = st.progress(0.0)
            f.on_status = lambda s: prog.progress(min(1.0, s.progress), s.message[:100])
            guarded(f.evaluate_baseline, "Running the agent on every case and judging…")
        with c3:
            note("Step 1 builds at least 20 cases from the documents. Step 2 runs the agent on each case and judges it.")


def _expected(case: dict) -> str:
    if not case:
        return ""
    if case.get("should_refuse"):
        return "Should refuse"
    return "; ".join(case.get("expected_facts") or []) or "(no fixed facts)"


def _case_table(card: dict, cidx: dict) -> None:
    results = card["results"]
    f1, f2, f3 = st.columns([1.3, 1.6, 2])
    show = f1.segmented_control("Result", ["All", "Passed", "Failed"], default="All", key=f"res_{card['label']}")
    types = sorted({r["type"] for r in results})
    tsel = f2.multiselect("Case type", types, format_func=lambda t: TYPE_LABELS.get(t, t), placeholder="All types",
                          key=f"typ_{card['label']}")
    q = f3.text_input("Search", placeholder="Search questions and answers", key=f"q_{card['label']}")
    rows = []
    for r in results:
        if show == "Passed" and not r["passed"] or show == "Failed" and r["passed"]:
            continue
        if tsel and r["type"] not in tsel:
            continue
        ans = r["response"]["answer"]
        if q and q.lower() not in (r["question"] + " " + ans).lower():
            continue
        rows.append({"Case": r["case_id"], "Type": TYPE_LABELS.get(r["type"], r["type"]),
                     "Result": "✓ Pass" if r["passed"] else "✗ Fail", "Score": r["score"], "Question": r["question"],
                     "Expected answer": _expected(cidx.get(r["case_id"], {})), "Generated answer": ans,
                     "Failure category": FAILURE_LABELS.get(r.get("failure_category") or "", ""),
                     "Explanation": r["explanation"]})
    if not rows:
        st.info("No cases match these filters.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(560, 38 + 35 * len(rows)),
                 column_config={
                     "Case": st.column_config.TextColumn(width="small"),
                     "Score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="percent", width="small"),
                     "Question": st.column_config.TextColumn(width="medium"),
                     "Expected answer": st.column_config.TextColumn(width="medium"),
                     "Generated answer": st.column_config.TextColumn(width="large"),
                     "Explanation": st.column_config.TextColumn(width="large"),
                 })
    with st.expander("Inspect a case: full answer, citations, retrieved context and checks"):
        ids = [r["Case"] for r in rows]
        cid = st.selectbox("Case", ids, key=f"inspect_{card['label']}")
        r = next(x for x in results if x["case_id"] == cid)
        resp = r["response"]
        md(f'<div style="display:flex;gap:.4rem;margin-bottom:.6rem">'
           f'{badge("Passed", "ok", "check") if r["passed"] else badge("Failed", "bad", "x")}'
           f'{badge(FAILURE_LABELS[r["failure_category"]], "warn") if r.get("failure_category") else ""}'
           f'{badge("Refused" + (" by gate" if resp.get("gated") else ""), "neutral", "ban") if resp.get("refused") else ""}'
           f'{badge("best retrieval " + format(resp.get("best_score", 0), ".3f"), "neutral")}</div>')
        st.markdown(f"**Question.** {r['question']}")
        st.markdown(f"**Expected.** {_expected(cidx.get(cid, {}))}")
        st.markdown(f"**Answer.** {resp['answer']}")
        if resp.get("citations"):
            md("".join(f'<span class="f-cite">{esc(c)}</span>' for c in resp["citations"]))
        st.caption(f"Judge: {r['explanation']}")
        c1, c2 = st.columns(2)
        with c1:
            st.caption("Checks")
            st.json(r.get("checks") or {}, expanded=False)
        with c2:
            st.caption("Retrieved context")
            st.json(resp.get("retrieved") or [], expanded=False)


def _eval_set(cases: list[dict]) -> None:
    if not cases:
        return
    section("Generated eval set", "flask", f"{len(cases)} cases")
    c1, c2 = st.columns([1, 1.6], gap="medium")
    with c1:
        cdf = pd.DataFrame(cases)
        counts = cdf["type"].map(lambda t: TYPE_LABELS.get(t, t)).value_counts().reset_index()
        counts.columns = ["type", "cases"]
        base = alt.Chart(counts).encode(y=alt.Y("type:N", title=None, sort="-x"), x=alt.X("cases:Q", title="Cases",
                                                                                         axis=alt.Axis(tickMinStep=1, format="d")))
        ch = (base.mark_bar(color=theme.VIOLET, cornerRadiusEnd=4, height=14)
              .encode(tooltip=[alt.Tooltip("type:N", title="Type"), alt.Tooltip("cases:Q", title="Cases")])
              + base.mark_text(align="left", dx=6, color=theme.MUTED, fontSize=11).encode(text="cases:Q"))
        with st.container(border=True):
            st.altair_chart(theme.chart(ch.properties(height=max(140, 38 * len(counts)))), width="stretch", theme=None)
    with c2:
        rej = state.art("04_eval_rejected.json") or []
        with st.container(border=True):
            st.markdown(f"**{len(cases)}** cases kept after validation, **{len(rej)}** candidates rejected "
                        "(facts not found in the source chunk, recomputed arithmetic mismatch, or duplicates).")
            with st.expander("All cases"):
                st.dataframe(cdf[["case_id", "type", "question", "should_refuse", "expected_facts", "expected_sources"]],
                             width="stretch", hide_index=True)
            download(state.ss.run_dir, "Download eval set", "04_eval_set.json")
