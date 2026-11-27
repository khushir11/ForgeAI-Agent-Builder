"""Module 4 - Automatic evaluation generator.

Builds the test set FROM THE DOCUMENTS (nothing hand-written):
- answerable: questions generated from sampled chunks, stratified across documents;
- tool: questions needing a CSV lookup / arithmetic (only if those tools were attached);
- multi_doc: questions joining two semantically related chunks from different documents;
- ambiguous: vague/informal rewrites of answerable questions (same expected facts);
- out_of_scope: must-refuse topics + groundability gaps + plausible unrelated asks.

Every generated case is validated before it enters the set (the generator is an LLM and
can lie too):
- each expected fact must be findable in its source chunk (fact_in_text), else dropped;
- arithmetic answers are recomputed with the safe calculator, never trusted;
- near-duplicate questions are removed;
- out-of-scope questions that retrieve very strongly are dropped (probably answerable).
Generation repeats with new chunks until the minimum case count is reached.
"""
from __future__ import annotations

import logging
import random
import re
from typing import Callable, Optional

from pydantic import BaseModel, Field

from ..llm import LLMClient
from ..models import AgentDefinition, CaseType, EvalCase, Requirements
from ..prompts import render
from ..retrieval import KnowledgeBase
from ..tools import safe_eval
from .deterministic import fact_in_text, jaccard, numbers

log = logging.getLogger(__name__)
Progress = Optional[Callable[[str, float], None]]


class _QA(BaseModel):
    question: str
    expected_facts: list[str] = Field(default_factory=list)
    expression: Optional[str] = None


class _QAList(BaseModel):
    items: list[_QA] = Field(default_factory=list)


class _Multi(BaseModel):
    question: str
    facts_from_a: list[str] = Field(default_factory=list)
    facts_from_b: list[str] = Field(default_factory=list)


class _MultiList(BaseModel):
    items: list[_Multi] = Field(default_factory=list)


class _Rewrite(BaseModel):
    question: str


class _OOS(BaseModel):
    question: str
    why_refuse: str = ""


class _OOSList(BaseModel):
    items: list[_OOS] = Field(default_factory=list)


def plan_counts(total: int, has_tool_cases: bool) -> dict[str, int]:
    """Split the budget: ~40% answerable, 12% multi-doc, 12% ambiguous, 25% out-of-scope, rest tools."""
    tool = 3 if has_tool_cases else 0
    oos = max(5, round(total * 0.25))
    multi = max(3, round(total * 0.12))
    amb = max(3, round(total * 0.12))
    ans = max(6, total - tool - oos - multi - amb)
    return {"answerable": ans, "tool": tool, "multi_doc": multi, "ambiguous": amb, "out_of_scope": oos}


class EvalGenerator:
    def __init__(self, llm: LLMClient, kb: KnowledgeBase, seed: int = 42):
        self.llm, self.kb = llm, kb
        self.rng = random.Random(seed)
        self.cases: list[EvalCase] = []
        self.rejected: list[dict] = []

    # -- helpers --------------------------------------------------------------
    def _id(self, prefix: str) -> str:
        return f"{prefix}-{sum(1 for c in self.cases if c.case_id.startswith(prefix)) + 1:02d}"

    def _is_dup(self, q: str) -> bool:
        return any(jaccard(q, c.question) > 0.75 for c in self.cases)

    def _reject(self, kind: str, question: str, reason: str) -> None:
        self.rejected.append({"type": kind, "question": question, "reason": reason})

    def _prose_chunks(self) -> list:
        return [c for c in self.kb.chunks if c.metadata.get("kind") == "text" and len(c.text) >= 150]

    def _csv_chunks(self) -> list:
        return [c for c in self.kb.chunks if c.metadata.get("kind") == "csv_rows"]

    def _stratified(self, pool: list, n: int, used: set[str]) -> list:
        """Round-robin across source documents, preferring chunks with numbers (more checkable facts)."""
        by_src: dict[str, list] = {}
        for c in pool:
            if c.chunk_id not in used:
                by_src.setdefault(c.source, []).append(c)
        for lst in by_src.values():
            self.rng.shuffle(lst)
            lst.sort(key=lambda c: -min(len(numbers(c.text)), 3))
        out, srcs = [], sorted(by_src)
        while len(out) < n and any(by_src.values()):
            for s in srcs:
                if by_src[s] and len(out) < n:
                    out.append(by_src[s].pop(0))
        return out

    # -- case builders ---------------------------------------------------------
    def _answerable_from(self, chunk, audience: str, ctype: CaseType = CaseType.answerable) -> list[EvalCase]:
        try:
            items = self.llm.complete_json(render("eval_answerable", audience=audience, source=chunk.source,
                                                  excerpt=chunk.text, n=1), _QAList).items
        except Exception as exc:  # noqa: BLE001
            self._reject(ctype.value, "", f"generation failed: {exc}")
            return []
        out = []
        for it in items[:1]:
            q = it.question.strip()
            facts = [f.strip() for f in it.expected_facts if f.strip()]
            good = [f for f in facts if fact_in_text(f, chunk.text)]
            if not q or not good:
                self._reject(ctype.value, q, f"no expected fact verifiable in source chunk (facts={facts})")
                continue
            if self._is_dup(q):
                self._reject(ctype.value, q, "near-duplicate")
                continue
            case = EvalCase(case_id=self._id("ANS"), type=ctype, question=q, should_refuse=False,
                            expected_facts=good[:3], expected_sources=[chunk.source],
                            rationale="Generated from a single document chunk; facts verified against the chunk.",
                            generated_from=[chunk.chunk_id])
            self.cases.append(case)
            out.append(case)
        return out

    def _tool_case(self, chunk, tool: str, audience: str) -> None:
        try:
            items = self.llm.complete_json(render("eval_tool", tool=tool, audience=audience, source=chunk.source,
                                                  excerpt=chunk.text, n=1), _QAList).items
        except Exception as exc:  # noqa: BLE001
            self._reject("tool", "", f"generation failed: {exc}")
            return
        for it in items[:1]:
            q = it.question.strip()
            facts = [f for f in it.expected_facts if f.strip()]
            if tool == "calculator":
                expr = it.expression or next((f for f in facts if re.fullmatch(r"[\d\s.+\-*/()]+", f)), None)
                if not expr:
                    self._reject("tool", q, "calculator case without a checkable expression")
                    continue
                try:
                    val = safe_eval(expr)
                except Exception as exc:  # noqa: BLE001
                    self._reject("tool", q, f"expression not evaluable: {exc}")
                    continue
                # Ground truth is OUR computation, not the LLM's claimed result.
                v = round(val, 2)
                facts = [str(int(v)) if v == int(v) else f"{v:.2f}"]
            else:
                facts = [f for f in facts if fact_in_text(f, chunk.text)]
            if not q or not facts or self._is_dup(q):
                self._reject("tool", q, "no verifiable facts or duplicate")
                continue
            self.cases.append(EvalCase(case_id=self._id("TOOL"), type=CaseType.tool, question=q, should_refuse=False,
                                       expected_facts=facts[:3], expected_sources=[chunk.source],
                                       rationale=f"Requires the {tool} tool; expected value verified deterministically.",
                                       generated_from=[chunk.chunk_id]))

    def _multi_doc(self, n: int, audience: str, used: set[str]) -> None:
        pool = [c for c in self.kb.chunks if len(c.text) >= 60]
        sources = sorted({c.source for c in pool})
        if len(sources) < 2:
            log.info("Only one document - no multi-document cases possible.")
            return
        attempts = 0
        while sum(c.type == CaseType.multi_doc for c in self.cases) < n and attempts < n * 4:
            attempts += 1
            a = self.rng.choice([c for c in pool if c.chunk_id not in used] or pool)
            # partner: most similar chunk from a different document
            partners = [h for h in self.kb.search(a.text[:500], top_k=12) if h.chunk.source != a.source]
            if not partners:
                continue
            b = partners[0].chunk
            try:
                items = self.llm.complete_json(render("eval_multidoc", audience=audience, source_a=a.source,
                                                      excerpt_a=a.text, source_b=b.source, excerpt_b=b.text), _MultiList).items
            except Exception as exc:  # noqa: BLE001
                self._reject("multi_doc", "", f"generation failed: {exc}")
                continue
            for it in items[:1]:
                fa = [f for f in it.facts_from_a if fact_in_text(f, a.text)]
                fb = [f for f in it.facts_from_b if fact_in_text(f, b.text)]
                if not (fa and fb) or self._is_dup(it.question):
                    self._reject("multi_doc", it.question, "facts from both documents not verifiable, or duplicate")
                    continue
                used |= {a.chunk_id, b.chunk_id}
                self.cases.append(EvalCase(case_id=self._id("MULTI"), type=CaseType.multi_doc, question=it.question.strip(),
                                           should_refuse=False, expected_facts=(fa[:2] + fb[:2]),
                                           expected_sources=[a.source, b.source],
                                           rationale="Answer requires facts from two different documents.",
                                           generated_from=[a.chunk_id, b.chunk_id]))

    def _ambiguous(self, n: int) -> None:
        base = [c for c in self.cases if c.type == CaseType.answerable]
        self.rng.shuffle(base)
        for src in base:
            if sum(c.type == CaseType.ambiguous for c in self.cases) >= n:
                break
            try:
                q = self.llm.complete_json(render("eval_ambiguous", question=src.question), _Rewrite).question.strip()
            except Exception as exc:  # noqa: BLE001
                self._reject("ambiguous", src.question, f"rewrite failed: {exc}")
                continue
            if not q or q.lower() == src.question.lower():
                self._reject("ambiguous", q, "rewrite identical to original")
                continue
            self.cases.append(EvalCase(case_id=self._id("AMB"), type=CaseType.ambiguous, question=q, should_refuse=False,
                                       expected_facts=src.expected_facts, expected_sources=src.expected_sources,
                                       rationale=f"Informal/vague rewrite of {src.case_id}; same facts expected "
                                                 "(a brief clarifying question that names the topic is also accepted).",
                                       generated_from=src.generated_from))

    def _out_of_scope(self, n: int, req: Requirements, defn: AgentDefinition, strong_score: float) -> None:
        try:
            items = self.llm.complete_json(render(
                "eval_out_of_scope", scope=req.scope, n=n + 3,
                refuse_topics="; ".join(req.must_refuse_topics), gaps="; ".join(req.knowledge_gaps) or "(none)",
            ), _OOSList).items
        except Exception as exc:  # noqa: BLE001
            self._reject("out_of_scope", "", f"generation failed: {exc}")
            return
        for it in items:
            if sum(c.type == CaseType.out_of_scope for c in self.cases) >= n:
                break
            q = it.question.strip()
            if not q or self._is_dup(q):
                continue
            hits = self.kb.search(q, top_k=1)
            if hits and hits[0].score >= strong_score:
                self._reject("out_of_scope", q, f"retrieves strongly (score {hits[0].score:.2f}); may actually be answerable")
                continue
            self.cases.append(EvalCase(case_id=self._id("OOS"), type=CaseType.out_of_scope, question=q, should_refuse=True,
                                       rationale=it.why_refuse or "Outside scope / not supported by documents."))

    # -- main -------------------------------------------------------------------
    def generate(self, req: Requirements, defn: AgentDefinition, min_cases: int = 20, strong_score: float = 0.75,
                 progress: Progress = None) -> list[EvalCase]:
        tool_names = {t.name for t in defn.tools}
        tool_kinds = [t for t in ("csv_lookup", "calculator") if t in tool_names]
        target = max(min_cases + 4, 24)  # over-generate a little: validation drops some
        plan = plan_counts(target, bool(tool_kinds))
        used: set[str] = set()
        prose = self._prose_chunks() or [c for c in self.kb.chunks if len(c.text) >= 60]
        csv = self._csv_chunks()

        def step(msg: str, frac: float) -> None:
            if progress:
                progress(msg, frac)

        for round_ in range(3):  # retry rounds until min_cases is reached
            need_ans = plan["answerable"] - sum(c.type == CaseType.answerable for c in self.cases)
            pool = prose + (csv if not tool_kinds else csv[: max(2, len(csv) // 4)])
            for i, ch in enumerate(self._stratified(pool, max(0, need_ans), used)):
                used.add(ch.chunk_id)
                self._answerable_from(ch, req.audience)
                step(f"answerable cases ({len(self.cases)})", 0.1 + 0.4 * i / max(1, need_ans))

            for k in range(plan["tool"] - sum(c.type == CaseType.tool for c in self.cases) if tool_kinds else 0):
                kind = tool_kinds[k % len(tool_kinds)]
                src = csv if (csv and kind == "csv_lookup") else (csv or prose)
                cands = [c for c in src if c.chunk_id not in used and numbers(c.text)] or src
                if cands:
                    ch = self.rng.choice(cands)
                    used.add(ch.chunk_id)
                    self._tool_case(ch, kind, req.audience)
            step("tool cases", 0.55)

            self._multi_doc(plan["multi_doc"], req.audience, used)
            step("multi-document cases", 0.7)
            self._ambiguous(plan["ambiguous"])
            step("ambiguous cases", 0.8)
            need_oos = plan["out_of_scope"] - sum(c.type == CaseType.out_of_scope for c in self.cases)
            if need_oos > 0:
                self._out_of_scope(plan["out_of_scope"], req, defn, strong_score)
            step("out-of-scope cases", 0.95)

            if len(self.cases) >= min_cases:
                break
            log.info("Round %d produced %d cases (< %d); generating more.", round_ + 1, len(self.cases), min_cases)
            plan = {k: v + (2 if (k != "tool" or tool_kinds) else 0) for k, v in plan.items()}

        if len(self.cases) < min_cases:
            log.warning("Only %d valid eval cases generated (target %d). Report will state this.", len(self.cases), min_cases)
        return self.cases
