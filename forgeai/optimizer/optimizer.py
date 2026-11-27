"""Module 6 - Critic-optimizer loop.

Each iteration:
  1. take the latest scorecard's failures (already classified by the critic),
  2. pick the dominant failure category,
  3. apply the next untried fix on that category's *escalation ladder* - one targeted change
     to one part of the definition (a retrieval knob, the gate threshold, or ONE prompt
     section) - never a regeneration of the agent,
  4. re-run the SAME eval set, compare,
  5. keep the change only if the score improved, otherwise revert it and log that.

Every change is a ChangeLogEntry: what changed, why, which case ids it targeted, the diff,
score before and after, and whether it was kept.

Hard stop after 3 iterations. Early stop when there are no failures, when two iterations in
a row fail to improve (budget enforcement: an iteration that doesn't pay for itself), or
when the token budget is exhausted.
"""
from __future__ import annotations

import logging
import statistics
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel

from ..config import MAX_ITERATIONS
from ..generator import assemble_prompt
from ..llm import BudgetExceeded, LLMClient
from ..models import AgentDefinition, CaseResult, ChangeLogEntry, EvalCase, FailureCategory, Scorecard
from ..prompts import render

log = logging.getLogger(__name__)

LADDERS: dict[str, list[str]] = {
    FailureCategory.retrieval_miss.value: ["raise_top_k", "query_expansion", "favor_lexical", "smaller_chunks"],
    FailureCategory.wrong_refusal.value: ["lower_gate", "patch_refusal_rules", "lower_gate"],
    FailureCategory.hallucination.value: ["raise_gate", "patch_grounding_rules", "patch_refusal_rules"],
    FailureCategory.prompt_defect.value: ["patch_grounding_rules", "strengthen_output_format", "patch_style"],
}


class _Patch(BaseModel):
    new_text: str
    rationale: str = ""


class Optimizer:
    def __init__(self, llm: LLMClient, calibration: dict, rebuild_kb: Callable[[AgentDefinition], None],
                 min_improvement: float = 0.01):
        self.llm = llm
        self.calibration = calibration
        self.rebuild_kb = rebuild_kb   # called when a fix changes chunking
        self.min_improvement = min_improvement
        self.tried: Counter = Counter()

    # -- fix selection ------------------------------------------------------------
    def choose_fix(self, failures: list[CaseResult]) -> tuple[str, str, list[CaseResult]] | None:
        by_cat: dict[str, list[CaseResult]] = {}
        for f in failures:
            if f.failure_category:
                by_cat.setdefault(f.failure_category.value, []).append(f)
        for cat, items in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
            ladder = LADDERS[cat]
            step = self.tried[cat]
            if step < len(ladder):
                return cat, ladder[step], items
        return None

    # -- fixes ------------------------------------------------------------------
    def _patch_section(self, defn: AgentDefinition, section: str, failures: list[CaseResult]) -> tuple[str, dict]:
        examples = "\n".join(
            f"- Q: {f.question}\n  Assistant: {'[refused] ' if f.checks.get('refused') else ''}{f.response.answer[:250]}\n  Why failed: {f.explanation}"
            for f in failures[:6])
        current = defn.prompt_sections.get(section, "")
        patch = self.llm.complete_json(render("critic_prompt_patch", section=section, current=current, failures=examples), _Patch)
        new = patch.new_text.strip()
        if section in {"refusal_rules", "grounding_rules"}:
            # Keep the factory's original guardrails; the critic may only ADD rules to them.
            new = current.rstrip() + "\n" + "\n".join(
                line if line.lstrip().startswith("-") else f"- {line}" for line in new.splitlines() if line.strip())
        defn.prompt_sections[section] = new
        return f"Patched prompt section '{section}': {patch.rationale}", {"section": section, "before": current, "after": new}

    def apply(self, defn: AgentDefinition, fix: str, failures: list[CaseResult], last: Scorecard) -> tuple[str, dict]:
        r = defn.retrieval
        if fix == "raise_top_k":
            old = r.top_k
            r.top_k = min(12, r.top_k + 3)
            return f"Increased retrieval top_k {old} -> {r.top_k}", {"retrieval.top_k": [old, r.top_k]}
        if fix == "query_expansion":
            r.query_expansion = True
            return "Enabled LLM query expansion (2 reformulated queries per question)", {"retrieval.query_expansion": [False, True]}
        if fix == "favor_lexical":
            old = r.hybrid_alpha
            r.hybrid_alpha = round(max(0.2, r.hybrid_alpha - 0.2), 2)
            return f"Shifted hybrid weight toward BM25: alpha {old} -> {r.hybrid_alpha}", {"retrieval.hybrid_alpha": [old, r.hybrid_alpha]}
        if fix == "smaller_chunks":
            old = defn.chunking.chunk_size
            defn.chunking.chunk_size = max(300, int(old * 0.65))
            defn.chunking.chunk_overlap = int(defn.chunking.chunk_size * 0.15)
            self.rebuild_kb(defn)
            return f"Re-chunked knowledge base: chunk_size {old} -> {defn.chunking.chunk_size}", {"chunking.chunk_size": [old, defn.chunking.chunk_size]}
        if fix == "lower_gate":
            gated = [f.response.best_score for f in failures if f.response.gated]
            old = r.refusal_threshold
            floor = self.calibration.get("off_domain_p90", 0.0) * 0.85
            target = (min(gated) * 0.95) if gated else old * 0.8
            r.refusal_threshold = round(max(floor, min(old * 0.9, target), 0.02), 3)
            return (f"Lowered retrieval refusal gate {old} -> {r.refusal_threshold} "
                    f"({len(gated)} answerable questions were blocked by the gate)"), {"retrieval.refusal_threshold": [old, r.refusal_threshold]}
        if fix == "raise_gate":
            leaked = [f.response.best_score for f in failures if f.checks.get("refused") is False and f.type.value == "out_of_scope"]
            answered_ok = [x.response.best_score for x in last.results if x.passed and x.type.value != "out_of_scope"]
            old = r.refusal_threshold
            if not leaked:
                return self._patch_section(defn, "grounding_rules", failures)
            ceiling = (sorted(answered_ok)[max(0, int(0.1 * len(answered_ok)) - 1)] * 0.98) if answered_ok else old * 1.5
            target = statistics.median(leaked) + 0.01
            new = round(min(max(old, target), ceiling), 3)
            if new <= old:
                return self._patch_section(defn, "refusal_rules", failures)
            r.refusal_threshold = new
            return (f"Raised retrieval refusal gate {old} -> {new} (capped below 90% of passing in-scope questions' scores)",
                    {"retrieval.refusal_threshold": [old, new]})
        if fix == "patch_grounding_rules":
            return self._patch_section(defn, "grounding_rules", failures)
        if fix == "patch_refusal_rules":
            return self._patch_section(defn, "refusal_rules", failures)
        if fix == "patch_style":
            return self._patch_section(defn, "style", failures)
        if fix == "strengthen_output_format":
            before = defn.prompt_sections.get("output_format", "")
            extra = ("\n- ALWAYS include the exact figures, durations and conditions from the context in the answer.\n"
                     "- ALWAYS fill \"citations\" with at least one source file name when you answer. Example:\n"
                     '  {"action": "answer", "answer": "Employees get 18 days of annual leave.", "citations": ["leave_policy.pdf"], "refused": false}')
            defn.prompt_sections["output_format"] = before + extra
            return "Strengthened output-format rules (explicit facts + mandatory citations + worked example)", {"section": "output_format", "added": extra}
        raise ValueError(f"unknown fix {fix}")

    # -- loop -----------------------------------------------------------------------
    def run(self, defn: AgentDefinition, cases: list[EvalCase], baseline: Scorecard,
            evaluate: Callable[[AgentDefinition, int, str], Scorecard],
            progress: Optional[Callable[[str, float], None]] = None) -> tuple[AgentDefinition, Scorecard, list[Scorecard], list[ChangeLogEntry], str]:
        best_defn, best_card = defn.model_copy(deep=True), baseline
        cards: list[Scorecard] = []
        changes: list[ChangeLogEntry] = []
        no_gain_streak = 0
        stop_reason = f"reached the maximum of {MAX_ITERATIONS} iterations"

        for it in range(1, MAX_ITERATIONS + 1):
            failures = [r for r in best_card.results if not r.passed]
            if not failures:
                stop_reason = "no failing cases left"
                break
            choice = self.choose_fix(failures)
            if choice is None:
                stop_reason = "all fixes for the remaining failure categories have been tried"
                break
            cat, fix, targeted = choice
            self.tried[cat] += 1
            candidate = best_defn.model_copy(deep=True)
            candidate.version = best_defn.version + 1
            try:
                what, diff = self.apply(candidate, fix, targeted, best_card)
            except BudgetExceeded:
                stop_reason = "token budget exhausted"
                break
            except Exception as exc:  # noqa: BLE001 - a failed fix is logged, loop continues
                log.warning("Fix %s failed: %s", fix, exc)
                changes.append(ChangeLogEntry(iteration=it, target_category=cat, what_changed=f"(fix '{fix}' failed: {exc})",
                                              why="", addressed_cases=[f.case_id for f in targeted], diff={},
                                              score_before=best_card.overall_score, score_after=best_card.overall_score, kept=False))
                continue
            candidate.system_prompt = assemble_prompt(candidate.prompt_sections)
            why = (f"{len(targeted)} of {len(failures)} failures were classified '{cat}' (largest group); "
                   f"ladder step {self.tried[cat]}/{len(LADDERS[cat])}: {fix}.")
            entry = ChangeLogEntry(iteration=it, target_category=cat, what_changed=what, why=why,
                                   addressed_cases=[f.case_id for f in targeted], diff=diff, score_before=best_card.overall_score)
            if progress:
                progress(f"Iteration {it}: {what}", it / (MAX_ITERATIONS + 1))
            try:
                card = evaluate(candidate, it, f"iteration {it}")
            except BudgetExceeded:
                stop_reason = "token budget exhausted during re-evaluation"
                break
            entry.score_after = card.overall_score
            delta = card.overall_score - best_card.overall_score
            fixed = [c for c in entry.addressed_cases if any(r.case_id == c and r.passed for r in card.results)]
            entry.diff["targeted_cases_now_passing"] = fixed
            if delta > 0:
                entry.kept = True
                best_defn, best_card = candidate, card
            else:
                # Occam: a change that does not measurably help is not worth the added prompt/config complexity.
                entry.kept = False
                entry.what_changed += (f" [REVERTED: score fell by {abs(delta):.3f}]" if delta < 0
                                       else " [REVERTED: no measurable gain]")
                if fix == "smaller_chunks":
                    self.rebuild_kb(best_defn)
            changes.append(entry)
            cards.append(card)
            no_gain_streak = no_gain_streak + 1 if delta < self.min_improvement else 0
            if no_gain_streak >= 2:
                stop_reason = f"early stop: two consecutive iterations improved the score by < {self.min_improvement}"
                break
        return best_defn, best_card, cards, changes, stop_reason
