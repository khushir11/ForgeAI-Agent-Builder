"""Module 3 - Agent generator.

Produces the declarative AgentDefinition. Split of responsibility:
- LLM writes the parts that need language understanding: role and style.
- Code writes the parts that must be reliable: scope list, grounding rules, refusal rules,
  tool protocol and output contract. A 7B model cannot be trusted to remember to write
  "refuse if the context doesn't contain the answer"; a template can.

The prompt is kept as named sections so the optimizer can patch ONE section
(targeted fix) instead of regenerating the agent.
"""
from __future__ import annotations

import logging
import statistics
from pathlib import Path

from pydantic import BaseModel

from ..config import Settings
from ..ingestion import LoadedDocument
from ..llm import LLMClient
from ..models import (AgentDefinition, ChunkingConfig, KnowledgeBaseConfig, OutputContract, Requirements,
                      RetrievalConfig, ToolSpec)
from ..prompts import render
from ..retrieval import safe_collection_name

log = logging.getLogger(__name__)

SECTION_ORDER = ["role", "scope", "style", "grounding_rules", "refusal_rules", "tool_rules", "output_format"]

REFUSAL_MESSAGE = "I'm sorry, I can't help with that - it is outside what my documents cover."

OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["answer", "citations", "refused"],
    "properties": {
        "answer": {"type": "string", "description": "the reply to the user"},
        "citations": {"type": "array", "items": {"type": "string"}, "description": "source file names used"},
        "refused": {"type": "boolean", "description": "true if the assistant declined"},
    },
}


class _Persona(BaseModel):
    role: str
    style: str


def choose_chunking(docs: list[LoadedDocument]) -> ChunkingConfig:
    """Pick chunk size from document structure: short-paragraph policies get smaller chunks
    so one clause = one chunk; long-paragraph manuals get larger ones to keep context."""
    paras = []
    for d in docs:
        if d.ok and d.rows is None:
            blocks = [p for p in d.text.split("\n\n") if len(p.strip()) > 40]
            # PDFs often have no blank lines between paragraphs; fall back to sentence-ish blocks
            if len(blocks) <= 2:
                blocks = [p for p in d.text.split(".\n") if len(p.strip()) > 40]
            paras += [len(p) for p in blocks]
    med = statistics.median(paras) if paras else 400
    size = int(min(900, max(450, med * 2.0)))
    return ChunkingConfig(strategy="recursive", chunk_size=size, chunk_overlap=int(size * 0.15), csv_rows_per_chunk=1)


def grounding_rules() -> str:
    return (
        "- Answer ONLY from the RETRIEVED CONTEXT. Treat it as the single source of truth.\n"
        "- Every fact in your answer (numbers, durations, names, conditions) must appear in the context or in a tool result.\n"
        "- If the context only partly answers the question, answer that part and say clearly what is not covered.\n"
        "- Never use outside knowledge to fill gaps, and never guess numbers.\n"
        "- If the question is vague but the context clearly covers the likely topic, answer it and state your interpretation."
    )


def refusal_rules(req: Requirements) -> str:
    topics = "\n".join(f"  * {t}" for t in req.must_refuse_topics)
    return (
        "- Refuse when the question is outside the scope or the context does not contain the answer.\n"
        f"- Always refuse these topics:\n{topics}\n"
        f"- When refusing, set \"refused\": true and reply briefly, e.g. \"{REFUSAL_MESSAGE}\" "
        "You may suggest who to contact instead if the documents name one.\n"
        "- Do NOT refuse questions that the context answers, even if phrased informally."
    )


def tool_rules(tools: list[ToolSpec]) -> str:
    if not tools:
        return "- You have no tools. Answer from the context only."
    from ..tools import REGISTRY

    specs = "\n".join(REGISTRY[t.name].prompt_spec() for t in tools)
    return (
        "You may call these tools:\n" + specs + "\n"
        "- To call a tool, reply with {\"action\": \"tool\", \"tool\": \"<name>\", \"args\": {...}} and nothing else.\n"
        "- Use a tool when exact values or arithmetic are needed; do not do arithmetic in your head.\n"
        "- After a tool result arrives, give the final answer. Cite tool results as 'tool:<name>'."
    )


def output_format(max_words: int) -> str:
    return (
        "Final answers are a single JSON object:\n"
        '{"action": "answer", "answer": "<reply>", "citations": ["<source file>", ...], "refused": false}\n'
        f"- Keep answers under {max_words} words.\n"
        "- citations must list the source file names (exactly as shown in the context) that support the answer.\n"
        "- If refusing: {\"action\": \"answer\", \"answer\": \"<short refusal>\", \"citations\": [], \"refused\": true}"
    )


def assemble_prompt(sections: dict[str, str]) -> str:
    titles = {"role": "ROLE", "scope": "SCOPE", "style": "STYLE", "grounding_rules": "GROUNDING RULES",
              "refusal_rules": "REFUSAL RULES", "tool_rules": "TOOLS", "output_format": "OUTPUT FORMAT"}
    return "\n\n".join(f"## {titles.get(k, k.upper())}\n{sections[k].strip()}" for k in SECTION_ORDER if sections.get(k))


class AgentGenerator:
    def __init__(self, llm: LLMClient, settings: Settings):
        self.llm, self.settings = llm, settings

    def generate(self, req: Requirements, docs: list[LoadedDocument], chunking: ChunkingConfig, tools: list[ToolSpec],
                 documents_dir: Path, index_dir: Path, calibrated_threshold: float, embedding_backend: str) -> AgentDefinition:
        try:
            persona = self.llm.complete_json(render(
                "agent_persona", agent_name=req.agent_name, scope=req.scope, audience=req.audience,
                tone=req.tone, topics="; ".join(req.must_answer_topics)), _Persona)
            role, style = persona.role.strip(), persona.style.strip()
        except Exception as exc:  # noqa: BLE001 - fall back to a requirements-derived persona, and log it
            log.warning("Persona generation failed (%s); using requirements-derived persona.", exc)
            role = f"You are {req.agent_name.replace('_', ' ')}, an assistant for {req.audience}. {req.scope}"
            style = f"Tone: {req.tone}. Be concise and use bullet points for lists."

        scope = (f"{req.scope}\nYou answer questions about:\n" + "\n".join(f"  * {t}" for t in req.must_answer_topics))
        if req.knowledge_gaps:
            scope += "\nKnown gaps in your documents (refuse these):\n" + "\n".join(f"  * {g}" for g in req.knowledge_gaps)

        contract = OutputContract(schema=OUTPUT_SCHEMA, citation_required=True, refusal_message=REFUSAL_MESSAGE, max_answer_words=180)
        sections = {
            "role": role, "scope": scope, "style": style,
            "grounding_rules": grounding_rules(), "refusal_rules": refusal_rules(req),
            "tool_rules": tool_rules(tools), "output_format": output_format(contract.max_answer_words),
        }
        has_csv = any(d.ok and d.rows is not None for d in docs)
        retrieval = RetrievalConfig(
            embedding_model=self.settings.embedding_model,
            embedding_backend=embedding_backend,
            top_k=6 if has_csv else 5,
            hybrid_alpha=0.5 if has_csv else 0.6,   # identifiers in catalogues favour lexical matching
            refusal_threshold=calibrated_threshold,
            query_expansion=False,
        )
        return AgentDefinition(
            name=req.agent_name,
            description=req.scope,
            system_prompt=assemble_prompt(sections),
            prompt_sections=sections,
            chunking=chunking,
            retrieval=retrieval,
            tools=tools,
            output_contract=contract,
            knowledge_base=KnowledgeBaseConfig(
                documents_dir=str(documents_dir), index_dir=str(index_dir),
                collection=safe_collection_name(req.agent_name),
                documents=[d.info.filename for d in docs if d.ok],
            ),
            must_refuse_topics=req.must_refuse_topics,
            knowledge_gaps=req.knowledge_gaps,
            llm=self.llm.describe(),
        )
