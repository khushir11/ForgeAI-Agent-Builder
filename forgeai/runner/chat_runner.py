"""Module 8 - Generic chat runner.

Loads ANY AgentDefinition JSON and runs it. Nothing in this file knows about a specific
agent: the system prompt, retrieval parameters, refusal threshold and tool list all come
from the definition. The same class is used by the evaluator, the CLI chat and the UI,
so what gets evaluated is exactly what gets shipped.

Per question:
1. hybrid retrieval (optionally with LLM query expansion),
2. retrieval gate: if nothing in the KB is even remotely relevant, refuse without an LLM
   call (cheap, and immune to the model's urge to be helpful),
3. LLM turn with a tiny JSON tool protocol (max 3 tool calls) - chosen over native tool
   calling because small Ollama models are far more reliable at "emit this JSON",
4. output contract enforcement: parse, validate citations against real sources.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from ..llm import LLMClient, extract_json
from ..models import AgentDefinition, AgentResponse
from ..prompts import render
from ..retrieval import Hit, KnowledgeBase
from ..tools import REGISTRY, ToolContext

log = logging.getLogger(__name__)

MAX_TOOL_STEPS = 3
_REFUSAL_RE = re.compile(
    r"\b(i('m| am) (sorry|unable|not able)|i can(no|')t (help|answer|assist|provide)|outside (of )?(my|the) (scope|documents)|"
    r"not (covered|available|mentioned|included) in (my|the) (documents|context|information)|"
    r"(do|does) not (contain|cover|include|mention)|no information (about|on)|unable to (help|answer|find))\b",
    re.I,
)


def looks_like_refusal(text: str) -> bool:
    return bool(_REFUSAL_RE.search(text or ""))


class _Expansion(BaseModel):
    queries: list[str] = Field(default_factory=list)


def resolve(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p)


class AgentRunner:
    def __init__(self, definition: AgentDefinition, llm: LLMClient, base_dir: Path, kb: Optional[KnowledgeBase] = None):
        self.defn = definition
        self.llm = llm
        self.base_dir = Path(base_dir)
        self.documents_dir = resolve(definition.knowledge_base.documents_dir, self.base_dir)
        self.index_dir = resolve(definition.knowledge_base.index_dir, self.base_dir)
        self.kb = kb or self._load_kb()
        self.tools = {t.name: REGISTRY[t.name] for t in definition.tools if t.name in REGISTRY}
        self.tool_cfg = {t.name: t.config for t in definition.tools}
        unknown = [t.name for t in definition.tools if t.name not in REGISTRY]
        if unknown:
            log.warning("Definition references unknown tools %s - they are ignored.", unknown)

    @classmethod
    def from_file(cls, path: str | Path, llm: LLMClient) -> "AgentRunner":
        path = Path(path)
        defn = AgentDefinition.model_validate_json(path.read_text(encoding="utf-8"))
        return cls(defn, llm, path.parent)

    def _load_kb(self) -> KnowledgeBase:
        kb = KnowledgeBase(self.index_dir, self.defn.knowledge_base.collection, self.defn.retrieval)
        if (self.index_dir / "chunks.json").is_file():
            return kb.load()
        # Index missing (e.g. a definition copied to another machine): rebuild from documents.
        from ..ingestion import load_folder

        log.info("No index at %s - building from %s", self.index_dir, self.documents_dir)
        docs = [d for d in load_folder(self.documents_dir) if d.info.filename in self.defn.knowledge_base.documents]
        return kb.build(docs, self.defn.chunking)

    # ------------------------------------------------------------------------
    def retrieve(self, question: str) -> list[Hit]:
        queries = [question]
        if self.defn.retrieval.query_expansion:
            try:
                queries += self.llm.complete_json(render("query_expansion", question=question), _Expansion).queries[:2]
            except Exception as exc:  # noqa: BLE001
                log.info("Query expansion failed: %s", exc)
        return self.kb.search(queries, top_k=self.defn.retrieval.top_k, alpha=self.defn.retrieval.hybrid_alpha)

    def _protocol(self) -> str:
        if self.tools:
            return ('Either call a tool: {"action": "tool", "tool": "<name>", "args": {...}}\n'
                    'or answer: {"action": "answer", "answer": "...", "citations": ["<source file>"], "refused": false}')
        return '{"action": "answer", "answer": "...", "citations": ["<source file>"], "refused": false}'

    def ask(self, question: str, history: Optional[list[dict[str, str]]] = None) -> AgentResponse:
        hits = self.retrieve(question)
        best = hits[0].score if hits else 0.0
        retrieved = [h.as_dict() for h in hits]

        if best < self.defn.retrieval.refusal_threshold:
            return AgentResponse(answer=self.defn.output_contract.refusal_message, refused=True, gated=True,
                                 retrieved=retrieved, best_score=best)

        context = "\n\n".join(f"[source: {h.chunk.source}]\n{h.chunk.text}" for h in hits)
        tool_section = ("TOOLS AVAILABLE: " + ", ".join(self.tools) + "\n") if self.tools else ""
        user = render("agent_turn", context=context, tool_section=tool_section, question=question, protocol=self._protocol())
        msgs = [{"role": "system", "content": self.defn.system_prompt}]
        for turn in (history or [])[-6:]:
            msgs.append({"role": turn["role"], "content": turn["content"][:1500]})
        msgs.append({"role": "user", "content": user})

        tool_calls: list[dict] = []
        raw = ""
        for step in range(MAX_TOOL_STEPS + 1):
            raw = self.llm.chat(msgs, json_mode=True)
            try:
                data = extract_json(raw)
                if not isinstance(data, dict):
                    raise ValueError("not an object")
            except Exception:  # noqa: BLE001 - treat non-JSON output as a plain answer
                data = {"action": "answer", "answer": raw.strip(), "citations": [], "refused": looks_like_refusal(raw)}

            if data.get("action") == "tool" and step < MAX_TOOL_STEPS:
                name = str(data.get("tool", ""))
                args = data.get("args") or {}
                if name in self.tools:
                    ctx = ToolContext(self.documents_dir, self.tool_cfg.get(name, {}))
                    result = self.tools[name].run(args if isinstance(args, dict) else {}, ctx)
                else:
                    result = {"ok": False, "error": f"Tool '{name}' is not available. Available: {list(self.tools)}"}
                tool_calls.append({"tool": name, "args": args, "result": result})
                msgs.append({"role": "assistant", "content": json.dumps({"action": "tool", "tool": name, "args": args})})
                msgs.append({"role": "user", "content": f"TOOL RESULT ({name}): {json.dumps(result, default=str)[:3000]}\n"
                                                        "Now give the final answer as the JSON object described."})
                continue
            break

        return self._finalize(data, hits, tool_calls, raw, best, retrieved)

    def _finalize(self, data: dict, hits: list[Hit], tool_calls: list[dict], raw: str, best: float, retrieved: list[dict]) -> AgentResponse:
        answer = str(data.get("answer") or "").strip()
        if not answer and data.get("action") == "tool":
            answer = "I could not complete the request within the tool-call limit."
        refused = data.get("refused")
        refused = bool(refused) if isinstance(refused, bool) else looks_like_refusal(answer)
        valid_sources = {h.chunk.source for h in hits} | set(self.defn.knowledge_base.documents)
        cites = data.get("citations") or []
        if isinstance(cites, str):
            cites = [cites]
        citations = []
        for c in cites:
            c = str(c).strip().strip("[]").replace("source:", "").strip()
            if c in valid_sources or c.startswith("tool:"):
                citations.append(c)
            else:  # tolerate citations like "leave_policy" for "leave_policy.pdf"
                match = next((s for s in valid_sources if c and (c in s or Path(s).stem == c)), None)
                if match:
                    citations.append(match)
        if tool_calls:
            citations += [f"tool:{t['tool']}" for t in tool_calls if t["result"].get("ok")]
        return AgentResponse(answer=answer, citations=list(dict.fromkeys(citations)), refused=refused,
                             tool_calls=tool_calls, retrieved=retrieved, best_score=best, raw=raw[:4000])
