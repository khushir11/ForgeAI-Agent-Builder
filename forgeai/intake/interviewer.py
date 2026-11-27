"""Module 1 - Intake interviewer.

Flow: inspect documents -> LLM drafts <=5 clarifying questions -> answers come from the
requester (CLI/UI callback) or, when unattended, from an LLM that writes *labelled
assumptions* -> LLM writes the structured requirements document -> deterministic validation.

The 5-question cap is enforced in code (slicing), not trusted to the prompt.
"""
from __future__ import annotations

import logging
import re
from typing import Callable, Optional

from pydantic import BaseModel, Field

from ..config import MAX_CLARIFYING_QUESTIONS
from ..ingestion import LoadedDocument
from ..llm import LLMClient
from ..models import ClarifyingQA, Requirements
from ..prompts import render

log = logging.getLogger(__name__)

AskFn = Callable[[str], Optional[str]]


class _Questions(BaseModel):
    questions: list[str] = Field(default_factory=list)


class _Answers(BaseModel):
    answers: list[str] = Field(default_factory=list)


class _ReqDraft(BaseModel):
    agent_name: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    assumptions: list[str] = Field(default_factory=list)


def describe_documents(docs: list[LoadedDocument]) -> str:
    lines = []
    for d in docs:
        i = d.info
        if i.status != "ok":
            lines.append(f"- {i.filename} [{i.file_type}] UNUSABLE: {i.error}")
            continue
        extra = f", {i.rows} rows, columns={i.columns}" if i.rows is not None else (f", {i.pages} pages" if i.pages else "")
        preview = re.sub(r"\s+", " ", i.preview[:220])
        lines.append(f"- {i.filename} [{i.file_type}, {i.chars} chars{extra}]: {preview}")
    return "\n".join(lines) or "(no documents)"


_HEADING = re.compile(r"^(#{1,3}\s+.+|(\d+(\.\d+)*[.)]?\s+[A-Z][^.]{3,80})|([A-Z][A-Za-z /&-]{3,60}:?))$")


def document_outline(docs: list[LoadedDocument], max_lines: int = 60) -> str:
    """Headings / section titles found in documents: cheap topic map for the LLM."""
    out: list[str] = []
    for d in docs:
        if not d.ok:
            continue
        if d.rows is not None:
            out.append(f"{d.info.filename}: table with columns {d.info.columns}; sample: {d.text.splitlines()[0][:200]}")
            continue
        heads = []
        for line in d.text.splitlines():
            s = line.strip()
            if 4 <= len(s) <= 90 and _HEADING.match(s) and not s.endswith("."):
                heads.append(s.lstrip("# "))
        heads = list(dict.fromkeys(heads))[:15]
        out.append(f"{d.info.filename}: " + (" | ".join(heads) if heads else re.sub(r"\s+", " ", d.text[:300])))
    return "\n".join(out)[: max_lines * 200]


def _clean_list(items: list[str], limit: int) -> list[str]:
    seen, out = set(), []
    for it in items:
        s = re.sub(r"\s+", " ", str(it)).strip(" -•.")
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out[:limit]


class IntakeInterviewer:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def draft_questions(self, brief: str, docs: list[LoadedDocument]) -> list[str]:
        prompt = render("intake_questions", brief=brief, documents=describe_documents(docs),
                        max_questions=MAX_CLARIFYING_QUESTIONS)
        qs = self.llm.complete_json(prompt, _Questions).questions
        return _clean_list(qs, MAX_CLARIFYING_QUESTIONS)  # hard cap

    def auto_answer(self, brief: str, docs: list[LoadedDocument], questions: list[str]) -> list[str]:
        if not questions:
            return []
        prompt = render("intake_auto_answer", brief=brief, documents=describe_documents(docs),
                        questions="\n".join(f"{i+1}. {q}" for i, q in enumerate(questions)))
        ans = self.llm.complete_json(prompt, _Answers).answers
        ans = [a if a.lower().startswith("assumption") else f"Assumption: {a}" for a in ans]
        # pad/truncate so answers align with questions
        return (ans + ["Assumption: no specific preference; use conservative defaults."] * len(questions))[: len(questions)]

    def interview(self, brief: str, docs: list[LoadedDocument], ask: Optional[AskFn] = None,
                  questions: Optional[list[str]] = None) -> list[ClarifyingQA]:
        """`ask` returns the user's answer, or None/'' to let the factory assume."""
        questions = (questions if questions is not None else self.draft_questions(brief, docs))[:MAX_CLARIFYING_QUESTIONS]
        answers: list[Optional[str]] = [ask(q) if ask else None for q in questions]
        missing = [q for q, a in zip(questions, answers) if not (a and a.strip())]
        auto = iter(self.auto_answer(brief, docs, missing)) if missing else iter([])
        qa = []
        for q, a in zip(questions, answers):
            if a and a.strip():
                qa.append(ClarifyingQA(question=q, answer=a.strip(), answered_by="user"))
            else:
                qa.append(ClarifyingQA(question=q, answer=next(auto), answered_by="auto-assumption"))
        return qa

    def write_requirements(self, brief: str, docs: list[LoadedDocument], qa: list[ClarifyingQA]) -> Requirements:
        prompt = render(
            "intake_requirements", brief=brief,
            qa="\n".join(f"Q: {x.question}\nA ({x.answered_by}): {x.answer}" for x in qa) or "(none)",
            documents=describe_documents(docs), outline=document_outline(docs),
        )
        d = self.llm.complete_json(prompt, _ReqDraft)
        name = re.sub(r"[^a-z0-9_]", "_", d.agent_name.lower()).strip("_") or "generated_agent"
        req = Requirements(
            agent_name=name[:48], brief=brief, scope=d.scope.strip(), audience=d.audience.strip(), tone=d.tone.strip(),
            must_answer_topics=_clean_list(d.must_answer_topics, 12),
            must_refuse_topics=_clean_list(d.must_refuse_topics, 10),
            clarifications=qa,
            assumptions=_clean_list(d.assumptions + [x.answer for x in qa if x.answered_by == "auto-assumption"], 12),
            documents=[x.info for x in docs],
        )
        if not req.must_answer_topics:
            raise ValueError("Requirements have no must-answer topics; the brief may be too vague.")
        # Always refuse questions outside the documents - this is the factory's baseline policy.
        baseline = "questions not covered by the provided documents"
        if not any("not covered" in t.lower() or "outside" in t.lower() for t in req.must_refuse_topics):
            req.must_refuse_topics.append(baseline)
        return req

    def run(self, brief: str, docs: list[LoadedDocument], ask: Optional[AskFn] = None) -> Requirements:
        if not brief.strip():
            raise ValueError("The brief is empty.")
        if not any(d.ok for d in docs):
            raise ValueError("None of the documents could be read; nothing to ground an agent on.")
        qa = self.interview(brief, docs, ask)
        return self.write_requirements(brief, docs, qa)
