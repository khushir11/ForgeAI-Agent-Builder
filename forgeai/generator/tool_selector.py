"""Tool selection = deterministic evidence + LLM opinion.

A small model asked "which tools does an HR assistant need?" will sometimes say "weather,
it could be useful". So the LLM only gets a vote; the final rule is:

    attach  <=>  hard requirements met  AND  ( >=2 signal phrases in the requirements
                                              OR (>=1 signal AND LLM says yes)
                                              OR (csv_lookup with a CSV present AND LLM says yes) )

Signals are counted only in the brief/scope/must-answer topics - never in must-refuse topics,
so "must refuse weather questions" cannot attach a weather tool.
"""
from __future__ import annotations

import logging
import re

from pydantic import BaseModel, Field

from ..ingestion import LoadedDocument
from ..llm import LLMClient
from ..models import Requirements, ToolSpec
from ..prompts import render
from ..tools import REGISTRY

log = logging.getLogger(__name__)


class _Decision(BaseModel):
    name: str
    attach: bool
    reason: str = ""


class _Decisions(BaseModel):
    decisions: list[_Decision] = Field(default_factory=list)


def _signal_hits(text: str, signals: list[str]) -> list[str]:
    t = text.lower()
    return [s for s in signals if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", t)]


def select_tools(req: Requirements, docs: list[LoadedDocument], llm: LLMClient | None) -> tuple[list[ToolSpec], list[dict]]:
    has_csv = any(d.ok and d.rows is not None for d in docs)
    csv_files = [d.info.filename for d in docs if d.ok and d.rows is not None]
    text = " ".join([req.brief, req.scope, " ".join(req.must_answer_topics),
                     " ".join(c.answer for c in req.clarifications if c.answered_by == "user")])

    llm_votes: dict[str, _Decision] = {}
    if llm is not None:
        try:
            out = llm.complete_json(render(
                "tool_selection", scope=req.scope, topics="; ".join(req.must_answer_topics),
                doc_types=", ".join(sorted({d.info.file_type for d in docs if d.ok})),
                tools="\n".join(t.prompt_spec() for t in REGISTRY.values()),
            ), _Decisions)
            llm_votes = {d.name: d for d in out.decisions if d.name in REGISTRY}
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM tool selection failed, using signals only: %s", exc)

    selected: list[ToolSpec] = []
    audit: list[dict] = []
    for name, tool in REGISTRY.items():
        hits = _signal_hits(text, tool.signals)
        vote = llm_votes.get(name)
        llm_yes = bool(vote and vote.attach)
        req_ok = all({"csv_file": has_csv, "network": True}.get(r, True) for r in tool.requires)
        attach = req_ok and (len(hits) >= 2 or (len(hits) >= 1 and llm_yes) or (name == "csv_lookup" and has_csv and llm_yes))
        reason_bits = [f"signals={hits}" if hits else "no signals in requirements",
                       f"LLM={'yes' if llm_yes else 'no'}" + (f" ({vote.reason})" if vote and vote.reason else "")]
        if not req_ok:
            reason_bits.append("hard requirement not met: " + ", ".join(tool.requires))
        audit.append({"tool": name, "attached": attach, "signals": hits, "llm_vote": llm_yes,
                      "requirements_met": req_ok, "reason": "; ".join(reason_bits)})
        if attach:
            cfg = {"files": csv_files} if name == "csv_lookup" else {}
            selected.append(ToolSpec(name=name, reason="; ".join(reason_bits), config=cfg))
    log.info("Tools selected: %s", [t.name for t in selected])
    return selected, audit
