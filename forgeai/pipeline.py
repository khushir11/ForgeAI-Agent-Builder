"""The factory orchestrator: brief + folder -> tested agent + honest report.

`FactoryRun` exposes each stage as a method so the Streamlit UI can step through it
(with a human checkpoint on the requirements), while `run_all()` runs it unattended - the
mode used at the review. Every stage writes its artifact to the run directory immediately,
so a crash mid-run still leaves evidence of everything before it.

Paths stored inside the agent definition are RELATIVE to the run directory, so a committed
run folder can be loaded by the chat runner on any machine.
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

from .config import Settings, settings as default_settings
from .evaluation import EvalGenerator, Judge, run_eval
from .generator import AgentGenerator, choose_chunking, select_tools
from .groundability import GroundabilityGuard
from .ingestion import SUPPORTED, LoadedDocument, load_folder
from .intake import IntakeInterviewer
from .intake.interviewer import AskFn
from .llm import LLMClient, UsageMeter, make_judge_llm, make_llm
from .models import (AgentDefinition, ClarifyingQA, EvalCase, GroundabilityReport, Requirements, RunStatus, Scorecard)
from .optimizer import Optimizer
from .reporting import build_report, render_markdown
from .retrieval import KnowledgeBase
from .retrieval.calibration import calibrate
from .runner import AgentRunner
from .storage import RunIndex, new_run_id, write_json

log = logging.getLogger(__name__)
StatusFn = Optional[Callable[[RunStatus], None]]


class FactoryRun:
    def __init__(self, brief: str, docs_dir: Path, settings: Optional[Settings] = None, run_id: Optional[str] = None,
                 llm: Optional[LLMClient] = None, judge_llm: Optional[LLMClient] = None, on_status: StatusFn = None,
                 runs_dir: Optional[Path] = None):
        self.s = settings or default_settings
        self.brief = brief.strip()
        self.src_docs_dir = Path(docs_dir)
        self.meter = UsageMeter(self.s.token_budget)
        self.llm = llm or make_llm(self.s, self.meter)
        self.llm.meter = self.meter
        if judge_llm is None:
            judge_llm = make_judge_llm(self.s, self.meter)
        judge_llm.meter = self.meter
        self.judge_llm = judge_llm
        self.on_status = on_status
        self.runs_dir = Path(runs_dir or self.s.runs_dir)
        self.run_id = run_id or new_run_id("forge")
        self.dir = self.runs_dir / self.run_id
        self.index = RunIndex(self.runs_dir)
        self.t0 = time.time()

        # state
        self.docs: list[LoadedDocument] = []
        self.questions: list[str] = []
        self.requirements: Optional[Requirements] = None
        self.groundability: Optional[GroundabilityReport] = None
        self.kb: Optional[KnowledgeBase] = None
        self.calibration: dict = {}
        self.tool_audit: list[dict] = []
        self.tools: list = []
        self.initial_def: Optional[AgentDefinition] = None
        self.definition: Optional[AgentDefinition] = None
        self.cases: list[EvalCase] = []
        self.rejected_cases: list[dict] = []
        self.baseline: Optional[Scorecard] = None
        self.iterations: list[Scorecard] = []
        self.final_card: Optional[Scorecard] = None
        self.changes = []
        self.stop_reason = ""
        self.report: dict = {}
        self._kbs: dict[str, KnowledgeBase] = {}
        self._file_log: Optional[logging.Handler] = None

    # ------------------------------------------------------------------ utils
    def status(self, stage: str, progress: float, message: str, error: Optional[str] = None) -> None:
        st = RunStatus(run_id=self.run_id, stage=stage, progress=round(progress, 3), message=message, error=error)
        write_json(self.dir / "status.json", st)
        self.index.upsert(self.run_id, self.dir, stage=stage)
        log.info("[%s %.0f%%] %s", stage, progress * 100, message)
        if self.on_status:
            self.on_status(st)

    def _attach_log(self) -> None:
        if self._file_log is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            h = logging.FileHandler(self.dir / "factory.log", encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            logging.getLogger("forgeai").addHandler(h)
            self._file_log = h

    def close(self) -> None:
        if self._file_log:
            logging.getLogger("forgeai").removeHandler(self._file_log)
            self._file_log.close()
            self._file_log = None

    # ------------------------------------------------------------- stage 0
    def ingest(self) -> list[LoadedDocument]:
        self._attach_log()
        self.status("ingest", 0.02, f"Reading documents from {self.src_docs_dir}")
        if not self.brief:
            raise ValueError("Brief is empty.")
        dst = self.dir / "documents"
        dst.mkdir(parents=True, exist_ok=True)
        for p in sorted(self.src_docs_dir.rglob("*")):
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED:
                shutil.copy2(p, dst / p.name)
        (self.dir / "input").mkdir(exist_ok=True)
        (self.dir / "input" / "brief.txt").write_text(self.brief, encoding="utf-8")
        all_docs = load_folder(self.src_docs_dir)
        self.docs = all_docs
        usable = [d for d in self.docs if d.ok]
        write_json(self.dir / "00_documents.json", [d.info for d in self.docs])
        if not usable:
            raise ValueError("No readable documents (PDF, DOCX, TXT, MD, CSV) found in the folder.")
        bad = [f"{d.info.filename}: {d.info.error}" for d in self.docs if not d.ok]
        self.status("ingest", 0.05, f"{len(usable)} usable document(s)" + (f"; skipped: {bad}" if bad else ""))
        return self.docs

    def _build_kb(self) -> None:
        if self.kb is not None:
            return
        chunking = choose_chunking(self.docs)
        from .models import RetrievalConfig

        rc = RetrievalConfig(embedding_model=self.s.embedding_model, embedding_backend=self.s.embedding_backend)
        self.kb = KnowledgeBase(self.dir / "kb", "kb_" + self.run_id[-20:], rc).build(self.docs, chunking)
        self._kbs[str(self.dir / "kb")] = self.kb
        self._chunking = chunking
        self.calibration = calibrate(self.kb)
        write_json(self.dir / "kb" / "calibration.json", self.calibration)

    # ------------------------------------------------------------- stage 1
    def draft_questions(self) -> list[str]:
        self.status("intake", 0.08, "Drafting clarifying questions")
        self.questions = IntakeInterviewer(self.llm).draft_questions(self.brief, self.docs)
        return self.questions

    def build_requirements(self, answers: Optional[list[Optional[str]]] = None, ask: Optional[AskFn] = None) -> Requirements:
        it = IntakeInterviewer(self.llm)
        if not self.questions and answers is None and ask is None:
            self.draft_questions()
        if answers is not None:
            amap = dict(zip(self.questions, answers))
            qa = it.interview(self.brief, self.docs, ask=lambda q: amap.get(q), questions=self.questions)
        else:
            qa = it.interview(self.brief, self.docs, ask=ask, questions=self.questions or None)
        self.status("intake", 0.12, "Writing requirements document")
        self.requirements = it.write_requirements(self.brief, self.docs, qa)
        write_json(self.dir / "01_requirements_draft.json", self.requirements)
        self.index.upsert(self.run_id, self.dir, agent_name=self.requirements.agent_name)
        return self.requirements

    # ------------------------------------------------------------- stage 2
    def check_groundability(self) -> GroundabilityReport:
        assert self.requirements is not None, "build_requirements first"
        self.status("groundability", 0.15, "Indexing documents and checking topic coverage")
        self._build_kb()
        # Tools are chosen from the requester's full topic list BEFORE the guard prunes it, so a
        # topic answerable by a tool (e.g. live weather) is not mistaken for a documentation gap.
        self.tools, self.tool_audit = select_tools(self.requirements, self.docs, self.llm)
        write_json(self.dir / "03_tool_selection.json", self.tool_audit)
        from .tools import REGISTRY

        guard = GroundabilityGuard(self.llm, self.kb, self.calibration["threshold"],
                                   tool_signals={t.name: REGISTRY[t.name].signals for t in self.tools})
        self.requirements, self.groundability = guard.run(self.requirements)
        write_json(self.dir / "02_groundability.json", self.groundability)
        write_json(self.dir / "01_requirements.json", self.requirements)
        self.status("groundability", 0.2, self.groundability.summary)
        return self.groundability

    def approve_requirements(self, edited: Requirements) -> None:
        """Human checkpoint (stretch goal): the requester can edit before generation."""
        changed = self.requirements is None or (
            edited.must_answer_topics != self.requirements.must_answer_topics or edited.scope != self.requirements.scope)
        edited.approved_by_human = True
        self.requirements = edited
        write_json(self.dir / "01_requirements.json", self.requirements)
        if changed and self.kb is not None:
            # The human changed what the agent must do -> tool needs may have changed too.
            self.tools, self.tool_audit = select_tools(self.requirements, self.docs, self.llm)
            write_json(self.dir / "03_tool_selection.json", self.tool_audit)

    # ------------------------------------------------------------- stage 3
    def generate_agent(self) -> AgentDefinition:
        assert self.requirements is not None and self.kb is not None
        self.status("generate", 0.25, "Generating agent definition")
        tools = self.tools
        defn = AgentGenerator(self.llm, self.s).generate(
            self.requirements, self.docs, self._chunking, tools,
            documents_dir=Path("documents"), index_dir=Path("kb"),
            calibrated_threshold=self.calibration["threshold"], embedding_backend=self.kb.embedding_backend)
        defn.knowledge_base.collection = self.kb.store.collection_name
        self.initial_def = defn.model_copy(deep=True)
        self.definition = defn
        write_json(self.dir / "03_agent_definition.v1.json", defn)
        write_json(self.dir / "agent_definition.json", defn)
        self.status("generate", 0.3, f"Agent '{defn.name}' generated with tools {[t.name for t in tools] or 'none'}")
        return defn

    # ------------------------------------------------------------- stage 4
    def generate_evals(self) -> list[EvalCase]:
        assert self.definition is not None and self.requirements is not None
        self.status("evalgen", 0.32, "Generating evaluation cases from the documents")
        gen = EvalGenerator(self.llm, self.kb)
        strong = max(0.75, self.calibration.get("in_domain_median", 0.75))
        self.cases = gen.generate(self.requirements, self.definition, self.s.min_eval_cases, strong_score=strong,
                                  progress=lambda m, f: self.status("evalgen", 0.32 + 0.13 * f, m))
        self.rejected_cases = gen.rejected
        write_json(self.dir / "04_eval_set.json", self.cases)
        write_json(self.dir / "04_eval_rejected.json", self.rejected_cases)
        self.status("evalgen", 0.45, f"{len(self.cases)} evaluation cases generated ({len(gen.rejected)} rejected by validation)")
        return self.cases

    # ------------------------------------------------------------- stage 5/6
    def _kb_for(self, defn: AgentDefinition) -> KnowledgeBase:
        key = str(self.dir / defn.knowledge_base.index_dir)
        if key not in self._kbs:
            self._kbs[key] = KnowledgeBase(Path(key), defn.knowledge_base.collection, defn.retrieval).load()
        return self._kbs[key]

    def _rebuild_kb(self, defn: AgentDefinition) -> None:
        rel = f"kb_v{defn.version}"
        kb = KnowledgeBase(self.dir / rel, f"{defn.knowledge_base.collection}_v{defn.version}", defn.retrieval).build(self.docs, defn.chunking)
        self._kbs[str(self.dir / rel)] = kb
        defn.knowledge_base.index_dir = rel
        defn.knowledge_base.collection = kb.store.collection_name

    def _evaluate(self, defn: AgentDefinition, iteration: int, label: str) -> Scorecard:
        runner = AgentRunner(defn, self.llm, self.dir, kb=self._kb_for(defn))
        judge = Judge(self.judge_llm, max_words=defn.output_contract.max_answer_words)
        base, span = (0.45, 0.12) if iteration == 0 else (0.58 + 0.115 * (iteration - 1), 0.115)
        card = run_eval(runner, judge, self.cases, iteration, label,
                        progress=lambda m, f: self.status("evaluate" if iteration == 0 else "optimize", base + span * f, m))
        name = "00_baseline.json" if iteration == 0 else f"{iteration:02d}_iteration_{iteration}.json"
        write_json(self.dir / "scorecards" / name, card)
        write_json(self.dir / "agent_versions" / f"agent_definition.v{defn.version}.json", defn)
        return card

    def evaluate_baseline(self) -> Scorecard:
        assert self.definition is not None and self.cases
        self.status("evaluate", 0.45, "Running baseline evaluation")
        self.baseline = self._evaluate(self.definition, 0, "baseline")
        self.index.upsert(self.run_id, self.dir, baseline_score=self.baseline.overall_score)
        self.status("evaluate", 0.57, f"Baseline score {self.baseline.overall_score:.1%} (pass rate {self.baseline.pass_rate:.1%})")
        return self.baseline

    def optimize(self) -> AgentDefinition:
        assert self.baseline is not None and self.definition is not None
        self.status("optimize", 0.58, "Critic-optimizer loop")
        opt = Optimizer(self.llm, self.calibration, self._rebuild_kb, self.s.min_improvement)
        best, self.final_card, self.iterations, self.changes, self.stop_reason = opt.run(
            self.definition, self.cases, self.baseline, self._evaluate,
            progress=lambda m, f: self.status("optimize", 0.58 + 0.35 * f, m))
        self.definition = best
        write_json(self.dir / "05_iteration_log.json", self.changes)
        write_json(self.dir / "agent_definition.json", best)
        self.status("optimize", 0.93, f"Optimization finished: {self.stop_reason}")
        return best

    # ------------------------------------------------------------- stage 7
    def write_report(self) -> dict:
        self.status("report", 0.95, "Writing quality report")
        usage = self.meter.as_dict() | {"wall_seconds": round(time.time() - self.t0, 1)}
        final = self.final_card or self.baseline
        self.report = build_report(
            run_id=self.run_id, requirements=self.requirements, groundability=self.groundability, tool_audit=self.tool_audit,
            initial_def=self.initial_def, final_def=self.definition, cases=self.cases, rejected_cases=self.rejected_cases,
            baseline=self.baseline, iterations=self.iterations, final=final, changes=self.changes, stop_reason=self.stop_reason,
            calibration=self.calibration, usage=usage, judge_info=self.judge_llm.describe(), generator_info=self.llm.describe(),
            min_cases=self.s.min_eval_cases)
        write_json(self.dir / "report.json", self.report)
        (self.dir / "report.md").write_text(render_markdown(self.report, self.definition), encoding="utf-8")
        write_json(self.dir / "usage.json", usage)
        self.index.upsert(self.run_id, self.dir, final_score=final.overall_score)
        self.status("done", 1.0, self.report["headline"])
        return self.report

    # ------------------------------------------------------------- all
    def run_all(self, ask: Optional[AskFn] = None, approve: Optional[Callable[[Requirements], Requirements]] = None) -> dict:
        try:
            self.ingest()
            self.draft_questions()
            self.build_requirements(ask=ask)
            self.check_groundability()
            if approve is not None:
                self.approve_requirements(approve(self.requirements))
            self.generate_agent()
            self.generate_evals()
            self.evaluate_baseline()
            self.optimize()
            return self.write_report()
        except Exception as exc:
            log.exception("Factory run failed")
            self.status("failed", 1.0, "Factory run failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.close()
