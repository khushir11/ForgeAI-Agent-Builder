"""Typed data models for every artifact ForgeAI produces.

Each stage of the factory reads and writes one of these models as JSON. Keeping them
explicit (instead of passing dicts around) means a malformed LLM output fails loudly at the
stage boundary instead of corrupting a later stage silently.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
class DocumentInfo(BaseModel):
    filename: str
    file_type: str
    chars: int
    pages: Optional[int] = None
    rows: Optional[int] = None
    columns: list[str] = Field(default_factory=list)
    status: Literal["ok", "empty", "error", "unsupported"] = "ok"
    error: Optional[str] = None
    preview: str = ""


class Chunk(BaseModel):
    chunk_id: str
    source: str
    text: str
    position: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Intake
# ---------------------------------------------------------------------------
class ClarifyingQA(BaseModel):
    question: str
    answer: str
    answered_by: Literal["user", "auto-assumption"] = "user"


class Requirements(BaseModel):
    agent_name: str
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    knowledge_gaps: list[str] = Field(default_factory=list)
    clarifications: list[ClarifyingQA] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    documents: list[DocumentInfo] = Field(default_factory=list)
    approved_by_human: bool = False
    created_at: str = Field(default_factory=now_iso)


# ---------------------------------------------------------------------------
# Groundability
# ---------------------------------------------------------------------------
class TopicSupport(BaseModel):
    topic: str
    verdict: Literal["supported", "partial", "unsupported"]
    best_score: float
    evidence_sources: list[str] = Field(default_factory=list)
    evidence_snippet: str = ""
    reasoning: str = ""


class GroundabilityReport(BaseModel):
    topics: list[TopicSupport]
    knowledge_gaps: list[str]
    supported_topics: list[str]
    summary: str


# ---------------------------------------------------------------------------
# Agent definition (the declarative output of the factory)
# ---------------------------------------------------------------------------
class ChunkingConfig(BaseModel):
    strategy: Literal["recursive", "row"] = "recursive"
    chunk_size: int = 800           # characters
    chunk_overlap: int = 120
    csv_rows_per_chunk: int = 1


class RetrievalConfig(BaseModel):
    embedding_model: str
    embedding_backend: str = "auto"
    top_k: int = 5
    hybrid_alpha: float = 0.6       # weight of dense score vs BM25
    refusal_threshold: float = 0.25  # below this best fused score, the runner refuses before calling the LLM
    query_expansion: bool = False


class ToolSpec(BaseModel):
    name: str
    reason: str
    config: dict[str, Any] = Field(default_factory=dict)


class OutputContract(BaseModel):
    format: Literal["json"] = "json"
    schema_: dict[str, Any] = Field(alias="schema")
    citation_required: bool = True
    refusal_message: str
    max_answer_words: int = 180

    model_config = {"populate_by_name": True}


class KnowledgeBaseConfig(BaseModel):
    documents_dir: str
    index_dir: str
    collection: str
    documents: list[str]


class AgentDefinition(BaseModel):
    name: str
    version: int = 1
    description: str
    system_prompt: str
    prompt_sections: dict[str, str] = Field(default_factory=dict)
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    tools: list[ToolSpec]
    output_contract: OutputContract
    knowledge_base: KnowledgeBaseConfig
    must_refuse_topics: list[str] = Field(default_factory=list)
    knowledge_gaps: list[str] = Field(default_factory=list)
    llm: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=now_iso)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
class CaseType(str, Enum):
    answerable = "answerable"
    multi_doc = "multi_doc"
    ambiguous = "ambiguous"
    out_of_scope = "out_of_scope"
    tool = "tool"


class EvalCase(BaseModel):
    case_id: str
    type: CaseType
    question: str
    should_refuse: bool
    expected_facts: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    rationale: str = ""
    generated_from: list[str] = Field(default_factory=list)  # chunk ids used to create the case


class AgentResponse(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    refused: bool = False
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    retrieved: list[dict[str, Any]] = Field(default_factory=list)
    best_score: float = 0.0
    gated: bool = False  # True if refused by the retrieval gate without calling the LLM
    raw: str = ""


class FailureCategory(str, Enum):
    retrieval_miss = "retrieval_miss"
    prompt_defect = "prompt_defect"
    hallucination = "hallucination"
    wrong_refusal = "wrong_refusal"


class CaseResult(BaseModel):
    case_id: str
    type: CaseType
    question: str
    passed: bool
    score: float
    response: AgentResponse
    checks: dict[str, Any] = Field(default_factory=dict)
    explanation: str = ""
    failure_category: Optional[FailureCategory] = None


class Scorecard(BaseModel):
    iteration: int
    label: str
    overall_score: float
    pass_rate: float
    passed: int
    total: int
    by_type: dict[str, dict[str, float]]
    failures_by_category: dict[str, int]
    results: list[CaseResult]
    agent_version: int
    created_at: str = Field(default_factory=now_iso)


class ChangeLogEntry(BaseModel):
    iteration: int
    target_category: str
    what_changed: str
    why: str
    addressed_cases: list[str]
    diff: dict[str, Any]
    score_before: float
    score_after: Optional[float] = None
    kept: Optional[bool] = None


class RunStatus(BaseModel):
    run_id: str
    stage: str
    progress: float
    message: str
    updated_at: str = Field(default_factory=now_iso)
    error: Optional[str] = None
