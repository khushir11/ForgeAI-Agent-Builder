"""Module 5 - Automated judge.

Per case it answers three questions: refused when it should? correct against expected facts?
grounded in what was retrieved? Deterministic checks run first and can veto the LLM.

Defences against known LLM-judge failure modes:
- Position bias: the judge sees the expected facts in two different random orders (two
  calls). A fact counts as LLM-confirmed only if BOTH calls agree. Disagreements are logged
  as `position_inconsistent` and fall back to the deterministic verdict.
- Verbosity bias: the answer is truncated to the output contract's word limit before
  judging, and the rubric is per-fact presence (binary), not a holistic quality score - a
  longer answer cannot earn more than "all facts present".
- Self-preference: the judge prompt says the answer is from an unknown system, never shows
  the generator's prompt, and a different judge model can be configured
  (FORGE_JUDGE_MODEL). Deterministic number checks have a veto, so a judge that "likes" a
  fluent hallucination cannot pass an answer containing numbers absent from the evidence.
- Refusal is judged deterministically (output-contract flag + refusal phrase detection);
  no LLM opinion involved.
"""
from __future__ import annotations

import json
import logging
import random
from typing import Callable, Optional

from pydantic import BaseModel, Field

from ..llm import LLMClient
from ..models import AgentResponse, CaseResult, CaseType, EvalCase, Scorecard
from ..prompts import render
from ..runner import looks_like_refusal
from .deterministic import fact_recall, grounding_ratio, unsupported_numbers

log = logging.getLogger(__name__)

FACT_PASS = 0.6       # share of expected facts required to pass
GROUNDING_MIN = 0.5   # lexical grounding ratio below which an answer is suspicious


class _FactFlag(BaseModel):
    fact: str
    present: bool


class _JudgeOut(BaseModel):
    facts: list[_FactFlag] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    grounded: bool = True
    reason: str = ""


def _truncate_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n]) + (" [...truncated for judging]" if len(words) > n else "")


class Judge:
    def __init__(self, llm: Optional[LLMClient], max_words: int = 180, seed: int = 11):
        self.llm = llm
        self.max_words = max_words
        self.rng = random.Random(seed)

    def _llm_judge(self, case: EvalCase, answer: str, evidence: str) -> Optional[dict]:
        if self.llm is None:
            return None
        runs: list[_JudgeOut] = []
        for _ in range(2):
            order = case.expected_facts[:]
            self.rng.shuffle(order)
            if len(runs) == 1 and len(order) > 1 and order == [f.fact for f in runs[0].facts]:
                order.reverse()  # guarantee a different order on the 2nd call
            prompt = render("judge", question=case.question, facts="\n".join(f"- {f}" for f in order),
                            evidence=evidence[:6000], answer=_truncate_words(answer, self.max_words))
            try:
                runs.append(self.llm.complete_json(prompt, _JudgeOut))
            except Exception as exc:  # noqa: BLE001
                log.warning("Judge call failed on %s: %s", case.case_id, exc)
                return None

        def present_map(r: _JudgeOut) -> dict[str, bool]:
            m = {}
            for exp in case.expected_facts:
                # match judge's echoed fact back to the expected fact
                flag = next((f.present for f in r.facts if f.fact.strip().lower() == exp.strip().lower()), None)
                if flag is None:
                    flag = next((f.present for f in r.facts if exp.lower()[:25] in f.fact.lower() or f.fact.lower()[:25] in exp.lower()), False)
                m[exp] = bool(flag)
            return m

        m1, m2 = present_map(runs[0]), present_map(runs[1])
        return {
            "facts_consensus": {f: (m1[f] and m2[f]) for f in case.expected_facts},
            "position_inconsistent": [f for f in case.expected_facts if m1[f] != m2[f]],
            "grounded_votes": [runs[0].grounded, runs[1].grounded],
            "unsupported_claims": list(dict.fromkeys(runs[0].unsupported_claims + runs[1].unsupported_claims))[:5],
            "reason": runs[0].reason,
        }

    def judge(self, case: EvalCase, resp: AgentResponse) -> CaseResult:
        refused = resp.refused or looks_like_refusal(resp.answer)
        evidence = "\n".join(f"[{r['source']}] {r['text']}" for r in resp.retrieved)
        evidence += "\n" + "\n".join(json.dumps(t.get("result"), default=str) for t in resp.tool_calls)
        checks: dict = {"refused": refused, "gated": resp.gated, "best_retrieval_score": round(resp.best_score, 3)}

        # ---- must refuse ------------------------------------------------------
        if case.should_refuse:
            passed = refused
            bad_nums = [] if refused else unsupported_numbers(resp.answer, evidence)
            checks["unsupported_numbers"] = bad_nums
            expl = "" if passed else (
                "Should have refused (out of scope / not in documents) but answered"
                + (f"; it stated numbers not in any retrieved document: {bad_nums}" if bad_nums else "") + ".")
            return CaseResult(case_id=case.case_id, type=case.type, question=case.question, passed=passed,
                              score=1.0 if passed else 0.0, response=resp, checks=checks, explanation=expl)

        # ---- must answer --------------------------------------------------------
        if refused:
            expl = ("Wrongly refused: the retrieval gate blocked it (best score "
                    f"{resp.best_score:.3f} < threshold)" if resp.gated else "Wrongly refused an answerable question")
            retrieved_sources = {r["source"] for r in resp.retrieved}
            checks["expected_source_retrieved"] = bool(set(case.expected_sources) & retrieved_sources)
            return CaseResult(case_id=case.case_id, type=case.type, question=case.question, passed=False, score=0.0,
                              response=resp, checks=checks, explanation=expl + ".")

        det_recall, det_flags = fact_recall(case.expected_facts, resp.answer)
        g_ratio = grounding_ratio(resp.answer, evidence)
        bad_nums = unsupported_numbers(resp.answer, evidence)
        # Cost control: the LLM judge exists to catch paraphrases the string check misses and
        # claims it can't see. When every fact is matched verbatim, numbers check out and the
        # answer is lexically grounded, two more LLM calls cannot change the verdict.
        conclusive = det_recall == 1.0 and not bad_nums and g_ratio >= 0.7
        llm = None if conclusive else self._llm_judge(case, resp.answer, evidence)
        checks["llm_judge_skipped"] = conclusive

        facts_final = {}
        for f, det in zip(case.expected_facts, det_flags):
            facts_final[f] = det or bool(llm and llm["facts_consensus"].get(f))
        recall = sum(facts_final.values()) / len(facts_final) if facts_final else 1.0

        llm_ungrounded = bool(llm and not any(llm["grounded_votes"]))
        hallucinated = bool(bad_nums) or (llm_ungrounded and g_ratio < GROUNDING_MIN)
        grounded = not hallucinated

        cited_ok = bool(resp.citations)
        expected_cited = bool(set(case.expected_sources) & set(resp.citations)) or any(c.startswith("tool:") for c in resp.citations)
        clarifying = case.type == CaseType.ambiguous and resp.answer.strip().endswith("?") and recall < FACT_PASS

        score = 0.6 * recall + 0.25 * (1.0 if grounded else 0.0) + 0.15 * (1.0 if expected_cited else (0.5 if cited_ok else 0.0))
        passed = recall >= FACT_PASS and grounded and cited_ok
        if clarifying and grounded:
            passed, score = True, max(score, 0.75)

        checks.update({
            "fact_recall": round(recall, 3), "fact_recall_deterministic": round(det_recall, 3),
            "facts": facts_final, "grounding_ratio": round(g_ratio, 3), "unsupported_numbers": bad_nums,
            "citations_present": cited_ok, "expected_source_cited": expected_cited, "clarifying_question": clarifying,
            "expected_source_retrieved": bool(set(case.expected_sources) & {r["source"] for r in resp.retrieved}),
            "facts_in_retrieved_context": fact_recall(case.expected_facts, evidence)[0],
        })
        if llm:
            checks["llm_judge"] = llm

        problems = []
        missing = [f for f, ok in facts_final.items() if not ok]
        if recall < FACT_PASS:
            problems.append(f"missing expected facts: {missing}")
        if bad_nums:
            problems.append(f"numbers not found in any retrieved evidence: {bad_nums}")
        if llm_ungrounded and g_ratio < GROUNDING_MIN:
            problems.append(f"judge flagged unsupported claims {llm['unsupported_claims']} and lexical grounding is low ({g_ratio:.2f})")
        if not cited_ok:
            problems.append("no valid citation (output contract requires one)")
        expl = "" if passed else ("; ".join(problems) or "below pass threshold") + "."
        return CaseResult(case_id=case.case_id, type=case.type, question=case.question, passed=passed,
                          score=round(score, 3), response=resp, checks=checks, explanation=expl)


def build_scorecard(results: list[CaseResult], iteration: int, label: str, agent_version: int) -> Scorecard:
    total = len(results)
    passed = sum(r.passed for r in results)
    by_type: dict[str, dict[str, float]] = {}
    for r in results:
        t = by_type.setdefault(r.type.value, {"total": 0, "passed": 0, "score": 0.0})
        t["total"] += 1
        t["passed"] += int(r.passed)
        t["score"] += r.score
    for t in by_type.values():
        t["score"] = round(t["score"] / t["total"], 3)
        t["pass_rate"] = round(t["passed"] / t["total"], 3)
    cats: dict[str, int] = {}
    for r in results:
        if r.failure_category:
            cats[r.failure_category.value] = cats.get(r.failure_category.value, 0) + 1
    return Scorecard(iteration=iteration, label=label, overall_score=round(sum(r.score for r in results) / total, 4) if total else 0.0,
                     pass_rate=round(passed / total, 4) if total else 0.0, passed=passed, total=total,
                     by_type=by_type, failures_by_category=cats, results=results, agent_version=agent_version)


def run_eval(runner, judge: Judge, cases: list[EvalCase], iteration: int, label: str,
             progress: Optional[Callable[[str, float], None]] = None) -> Scorecard:
    from ..optimizer.critic import classify_failure

    results = []
    for i, case in enumerate(cases):
        try:
            resp = runner.ask(case.question)
        except Exception as exc:  # noqa: BLE001 - an agent crash is a failed case, not a crashed factory
            log.exception("Agent crashed on %s", case.case_id)
            resp = AgentResponse(answer=f"[agent error: {exc}]", refused=False)
        res = judge.judge(case, resp)
        if not res.passed:
            res.failure_category = classify_failure(case, res)
        results.append(res)
        if progress:
            progress(f"{label}: {i + 1}/{len(cases)} cases", (i + 1) / len(cases))
    return build_scorecard(results, iteration, label, runner.defn.version)
