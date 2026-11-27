"""Module 2 - Groundability guard.

For every must-answer topic we ask: can the documents actually support it?

Two-stage decision, deterministic first:
1. Retrieve evidence for the topic. If the best hybrid score is below the KB's calibrated
   off-domain threshold, the topic is UNSUPPORTED without asking the LLM at all
   (a small model shown irrelevant text will often say "supported" anyway).
2. Otherwise an LLM auditor reads the top excerpts and returns supported/partial/unsupported.

Unsupported topics are moved out of must-answer into knowledge_gaps AND must-refuse, so the
generated agent is explicitly told to refuse them - the gap is never "hallucinated away".
"""
from __future__ import annotations

import logging

from pydantic import BaseModel

from ..llm import LLMClient
from ..models import GroundabilityReport, Requirements, TopicSupport
from ..prompts import render
from ..retrieval import KnowledgeBase

log = logging.getLogger(__name__)


class _Verdict(BaseModel):
    verdict: str
    reasoning: str = ""


class GroundabilityGuard:
    def __init__(self, llm: LLMClient, kb: KnowledgeBase, threshold: float, top_k: int = 4,
                 tool_signals: dict[str, list[str]] | None = None):
        self.llm, self.kb, self.threshold, self.top_k = llm, kb, threshold, top_k
        # Tools already selected for this agent (name -> signal phrases). A topic such as
        # "weather before crane operations" is served by a tool, not by the documents.
        self.tool_signals = tool_signals or {}

    def _tool_for(self, topic: str) -> str | None:
        t = topic.lower()
        for name, signals in self.tool_signals.items():
            if name in {"weather", "calculator", "current_date"} and any(s in t for s in signals):
                return name
        return None

    def _check_docs(self, topic: str) -> TopicSupport:
        hits = self.kb.search(topic, top_k=self.top_k)
        best = hits[0].score if hits else 0.0
        sources = list(dict.fromkeys(h.chunk.source for h in hits))
        snippet = hits[0].chunk.text[:300] if hits else ""
        if best < self.threshold:
            return TopicSupport(topic=topic, verdict="unsupported", best_score=round(best, 3), evidence_sources=[],
                                evidence_snippet=snippet,
                                reasoning=f"Best retrieval score {best:.3f} is below the off-domain threshold {self.threshold:.3f}.")
        evidence = "\n---\n".join(f"[{h.chunk.source}] {h.chunk.text[:700]}" for h in hits)
        try:
            v = self.llm.complete_json(render("groundability_verify", topic=topic, evidence=evidence), _Verdict)
            verdict = v.verdict.strip().lower()
            if verdict not in {"supported", "partial", "unsupported"}:
                verdict = "partial"
            reasoning = v.reasoning
        except Exception as exc:  # noqa: BLE001 - be conservative if the auditor fails
            log.warning("Groundability LLM check failed for %r: %s", topic, exc)
            verdict, reasoning = "partial", f"LLM audit failed ({exc}); marked partial conservatively."
        return TopicSupport(topic=topic, verdict=verdict, best_score=round(best, 3),
                            evidence_sources=sources if verdict != "unsupported" else [],
                            evidence_snippet=snippet, reasoning=reasoning)

    def check_topic(self, topic: str) -> TopicSupport:
        res = self._check_docs(topic)
        tool = self._tool_for(topic)
        if res.verdict != "supported" and tool:
            # Documents don't cover it, but an attached live tool does (e.g. today's weather).
            res.verdict = "supported"
            res.evidence_sources = res.evidence_sources + [f"tool:{tool}"]
            res.reasoning = f"Not covered by documents ({res.reasoning}); served by the attached '{tool}' tool."
        return res

    def run(self, req: Requirements) -> tuple[Requirements, GroundabilityReport]:
        results = [self.check_topic(t) for t in req.must_answer_topics]
        gaps = [r.topic for r in results if r.verdict == "unsupported"]
        partial = [r.topic for r in results if r.verdict == "partial"]
        supported = [r.topic for r in results if r.verdict != "unsupported"]

        updated = req.model_copy(deep=True)
        updated.must_answer_topics = supported
        updated.knowledge_gaps = gaps + [f"(partially covered) {t}" for t in partial]
        for g in gaps:
            refusal = f"{g} (requested, but not covered by the documents)"
            if refusal not in updated.must_refuse_topics:
                updated.must_refuse_topics.append(refusal)

        summary = (f"{len(results)} requested topics checked: {len(results) - len(gaps) - len(partial)} supported, "
                   f"{len(partial)} partially supported, {len(gaps)} unsupported.")
        if gaps:
            summary += " Unsupported topics will be refused by the generated agent: " + "; ".join(gaps) + "."
        if not supported:
            summary += " WARNING: no requested topic is supported by the documents."
        report = GroundabilityReport(topics=results, knowledge_gaps=updated.knowledge_gaps,
                                     supported_topics=supported, summary=summary)
        log.info(summary)
        return updated, report
