"""Module 7 - Honest reporting.

The report is assembled ONLY from artifacts produced in the run (scorecards, change log,
groundability report). There is no free-text LLM summary of results: an LLM summarising its
own scores is exactly where a factory starts lying. Caveats (same-model judge, fallback
embeddings, eval set optimised on, too few cases) are detected and stated automatically.
"""
from __future__ import annotations

import json
from typing import Any

from ..models import AgentDefinition, ChangeLogEntry, EvalCase, GroundabilityReport, Requirements, Scorecard

CATEGORY_EXPLANATION = {
    "retrieval_miss": "the passage containing the answer was not retrieved, so the agent could not see it",
    "prompt_defect": "the right passage was retrieved but the answer omitted facts, mis-stated them, or skipped citations",
    "hallucination": "the agent asserted something not supported by its documents (or answered a question it should refuse)",
    "wrong_refusal": "the agent refused a question its documents can answer",
}


def build_report(*, run_id: str, requirements: Requirements, groundability: GroundabilityReport, tool_audit: list[dict],
                 initial_def: AgentDefinition, final_def: AgentDefinition, cases: list[EvalCase], rejected_cases: list[dict],
                 baseline: Scorecard, iterations: list[Scorecard], final: Scorecard, changes: list[ChangeLogEntry],
                 stop_reason: str, calibration: dict, usage: dict, judge_info: dict, generator_info: dict,
                 min_cases: int) -> dict[str, Any]:
    remaining = [r for r in final.results if not r.passed]

    caveats = []
    if judge_info == generator_info:
        caveats.append(f"The judge used the same model as the agent ({judge_info['model']}). Self-preference is mitigated by "
                       "deterministic veto checks, blind prompting and two-order consensus, but a different judge model "
                       "(FORGE_JUDGE_MODEL) would be stronger.")
    if calibration.get("embedding_backend") != "sentence-transformers":
        caveats.append("Sentence-Transformers was unavailable; the offline hashing embedder was used. Retrieval quality is lower than intended.")
    if len(cases) < min_cases:
        caveats.append(f"Only {len(cases)} valid evaluation cases survived validation (target {min_cases}).")
    if iterations:
        caveats.append("Fixes were selected using the same evaluation set they are measured on, so the final score is "
                       "optimistic; the baseline score is the unbiased estimate of the factory's first draft.")
    if groundability.knowledge_gaps:
        caveats.append(f"{len(groundability.knowledge_gaps)} requested topic(s) were not (fully) supported by the documents "
                       "and are refused by design: " + "; ".join(groundability.knowledge_gaps))
    if final.pass_rate == 1.0:
        caveats.append("All cases passed. Treat this with suspicion: the eval set is model-generated and may be too easy.")

    by_type_counts: dict[str, int] = {}
    for c in cases:
        by_type_counts[c.type.value] = by_type_counts.get(c.type.value, 0) + 1

    return {
        "run_id": run_id,
        "agent_name": final_def.name,
        "headline": (f"Final score {final.overall_score:.1%} (pass rate {final.pass_rate:.1%}, {final.passed}/{final.total} cases); "
                     f"baseline {baseline.overall_score:.1%} (pass rate {baseline.pass_rate:.1%})."),
        "requirements": requirements.model_dump(),
        "groundability": groundability.model_dump(),
        "tool_selection_audit": tool_audit,
        "calibration": calibration,
        "eval_set": {"total": len(cases), "by_type": by_type_counts, "rejected_during_generation": len(rejected_cases)},
        "initial_score": {"overall": baseline.overall_score, "pass_rate": baseline.pass_rate, "by_type": baseline.by_type,
                          "failures_by_category": baseline.failures_by_category},
        "iterations": [{"iteration": c.iteration, "overall": c.overall_score, "pass_rate": c.pass_rate, "by_type": c.by_type,
                        "failures_by_category": c.failures_by_category} for c in iterations],
        "optimization_history": [ch.model_dump() for ch in changes],
        "stop_reason": stop_reason,
        "final_score": {"overall": final.overall_score, "pass_rate": final.pass_rate, "passed": final.passed, "total": final.total,
                        "from_iteration": final.iteration, "by_type": final.by_type, "failures_by_category": final.failures_by_category},
        "remaining_failures": [{"case_id": r.case_id, "type": r.type.value, "question": r.question,
                                "category": r.failure_category.value if r.failure_category else None,
                                "why": r.explanation,
                                "category_meaning": CATEGORY_EXPLANATION.get(r.failure_category.value, "") if r.failure_category else "",
                                "agent_answer": r.response.answer[:400]} for r in remaining],
        "caveats": caveats,
        "usage": usage,
        "models": {"agent_and_factory": generator_info, "judge": judge_info},
        "initial_agent_version": initial_def.version,
        "final_agent_version": final_def.version,
    }


def _pct(x: float) -> str:
    return f"{x:.1%}"


def render_markdown(report: dict[str, Any], final_def: AgentDefinition) -> str:
    r = report
    req = r["requirements"]
    L: list[str] = [f"# ForgeAI quality report - `{r['agent_name']}`", "", f"**{r['headline']}**", "",
                    f"Run id: `{r['run_id']}` | stop reason: {r['stop_reason']}", ""]
    L += ["## 1. Requirements", f"- **Scope:** {req['scope']}", f"- **Audience:** {req['audience']}", f"- **Tone:** {req['tone']}",
          "- **Must answer:** " + "; ".join(req["must_answer_topics"]),
          "- **Must refuse:** " + "; ".join(req["must_refuse_topics"])]
    if req["clarifications"]:
        L += ["", "Clarifying questions:"] + [f"  - Q: {c['question']}  \n    A ({c['answered_by']}): {c['answer']}" for c in req["clarifications"]]
    L += ["", "## 2. Groundability", r["groundability"]["summary"], "", "| Topic | Verdict | Best score | Evidence |", "|---|---|---|---|"]
    for t in r["groundability"]["topics"]:
        L.append(f"| {t['topic']} | {t['verdict']} | {t['best_score']} | {', '.join(t['evidence_sources']) or '-'} |")
    L += ["", "## 3. Generated agent", f"- Version {final_def.version}; tools: " + (", ".join(t.name for t in final_def.tools) or "none"),
          f"- Chunking: {final_def.chunking.chunk_size} chars / overlap {final_def.chunking.chunk_overlap}",
          f"- Retrieval: top_k={final_def.retrieval.top_k}, alpha={final_def.retrieval.hybrid_alpha}, "
          f"refusal gate={final_def.retrieval.refusal_threshold}, query expansion={final_def.retrieval.query_expansion}, "
          f"embeddings={r['calibration'].get('embedding_backend')}", "", "Tool selection audit:"]
    L += [f"- `{a['tool']}`: {'ATTACHED' if a['attached'] else 'not attached'} - {a['reason']}" for a in r["tool_selection_audit"]]
    L += ["", "<details><summary>System prompt</summary>", "", "```", final_def.system_prompt, "```", "</details>", ""]
    es = r["eval_set"]
    L += ["## 4. Evaluation set", f"{es['total']} generated cases: " + ", ".join(f"{k}={v}" for k, v in es["by_type"].items())
          + f". {es['rejected_during_generation']} candidate cases were rejected by validation.", ""]
    L += ["## 5. Scorecards", "| Stage | Score | Pass rate | " + " | ".join(["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]) + " |",
          "|---|---|---|---|---|---|---|"]
    rows = [("baseline", r["initial_score"])] + [(f"iteration {i['iteration']}", i) for i in r["iterations"]]
    for name, s in rows:
        f = s["failures_by_category"]
        L.append(f"| {name} | {_pct(s.get('overall', 0))} | {_pct(s['pass_rate'])} | "
                 + " | ".join(str(f.get(k, 0)) for k in ["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]) + " |")
    L += ["", "By case type (final):", "", "| Type | Passed | Total | Score |", "|---|---|---|---|"]
    for t, v in r["final_score"]["by_type"].items():
        L.append(f"| {t} | {int(v['passed'])} | {int(v['total'])} | {_pct(v['score'])} |")
    L += ["", "## 6. Optimization history"]
    if not r["optimization_history"]:
        L.append("No optimization iterations were run.")
    for ch in r["optimization_history"]:
        after = ch["score_after"] if ch["score_after"] is not None else float("nan")
        L += [f"### Iteration {ch['iteration']} - {ch['target_category']} ({'kept' if ch['kept'] else 'reverted'})",
              f"- **What changed:** {ch['what_changed']}", f"- **Why:** {ch['why']}",
              f"- **Targeted cases:** {', '.join(ch['addressed_cases'])}",
              f"- **Now passing:** {', '.join(ch['diff'].get('targeted_cases_now_passing', [])) or 'none'}",
              f"- **Score:** {_pct(ch['score_before'])} -> {_pct(after)}", ""]
    L += ["## 7. What still fails and why"]
    if not r["remaining_failures"]:
        L.append("No remaining failures on this eval set (see caveats).")
    for f in r["remaining_failures"]:
        L += [f"- **{f['case_id']}** ({f['type']}, {f['category']}): {f['question']}  \n  Why: {f['why']}  \n  _Category meaning: {f['category_meaning']}_"]
    L += ["", "## 8. Caveats (auto-detected)"] + ([f"- {c}" for c in r["caveats"]] or ["- none"])
    u = r["usage"]
    L += ["", "## 9. Cost", f"{u.get('calls')} LLM calls, {u.get('total_tokens')} tokens, {u.get('llm_seconds')} s of LLM time; "
          f"wall time {u.get('wall_seconds', '?')} s.", f"Models: agent/factory `{r['models']['agent_and_factory']}`, judge `{r['models']['judge']}`."]
    return "\n".join(L) + "\n"


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str, ensure_ascii=False)
