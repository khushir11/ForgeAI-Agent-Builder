"""Unit tests for factory modules: LLM layer, intake, groundability, tool selection, generator,
runner, eval generator, judge, critic and optimizer. All use the FakeLLM test double."""
import json
from pathlib import Path

import pytest

from fake_llm import FakeLLM
from forgeai.config import MAX_CLARIFYING_QUESTIONS, MAX_ITERATIONS, Settings
from forgeai.evaluation import EvalGenerator, Judge
from forgeai.evaluation.deterministic import fact_in_text, unsupported_numbers
from forgeai.generator import AgentGenerator, choose_chunking, select_tools
from forgeai.groundability import GroundabilityGuard
from forgeai.ingestion import load_folder
from forgeai.intake import IntakeInterviewer
from forgeai.llm import LLMError, extract_json
from forgeai.models import (AgentResponse, CaseResult, CaseType, ClarifyingQA, EvalCase, FailureCategory, Requirements,
                            Scorecard)
from forgeai.optimizer import Optimizer, classify_failure
from forgeai.retrieval.calibration import calibrate
from forgeai.runner import AgentRunner


def _req(**kw) -> Requirements:
    base = dict(agent_name="hr_assistant", brief="HR policy questions for shore staff", scope="Answer HR policy questions",
                audience="office staff", tone="professional",
                must_answer_topics=["earned leave", "sick leave", "notice period"],
                must_refuse_topics=["legal advice", "questions not covered by the provided documents"])
    base.update(kw)
    return Requirements(**base)


# ------------------------------------------------------------------ LLM layer
def test_extract_json_handles_fences_prose_and_trailing_commas():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": [1, 2,],} hope that helps') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_complete_json_repairs_once_then_raises():
    from forgeai.intake.interviewer import _Questions

    llm = FakeLLM(malformed_first=True)
    out = llm.complete_json("You are the intake interviewer", _Questions)  # 1st reply malformed -> repair turn
    assert out.questions

    class Broken(FakeLLM):
        def _respond(self, messages, p):
            return "never json"

    with pytest.raises(LLMError):
        Broken().complete_json("x", _Questions)


def test_ollama_client_against_mock_server():
    from forgeai.llm.providers import OllamaClient
    from mock_ollama import start_mock_ollama

    srv, url = start_mock_ollama(FakeLLM())
    try:
        c = OllamaClient("mock-model", url)
        assert c.health()[0]
        assert "questions" in extract_json(c.complete("You are the intake interviewer", json_mode=True))
        assert c.meter.calls == 1 and c.meter.total > 0
        assert not OllamaClient("other-model", url).health()[0]  # model not pulled -> clear message
    finally:
        srv.shutdown()


def test_budget_enforced():
    from forgeai.llm import BudgetExceeded, UsageMeter

    llm = FakeLLM()
    llm.meter = UsageMeter(budget=10)
    llm.complete("You are the intake interviewer")
    with pytest.raises(BudgetExceeded):
        llm.complete("You are the intake interviewer")


# ------------------------------------------------------------------ intake
def test_intake_caps_questions_and_records_assumptions(demo_inputs):
    class Chatty(FakeLLM):
        def _respond(self, messages, p):
            if "intake interviewer" in p:
                return {"questions": [f"Question {i}?" for i in range(9)]}
            return super()._respond(messages, p)

    docs = load_folder(demo_inputs / "hr_policy" / "docs")
    it = IntakeInterviewer(Chatty(topics=["earned leave"]))
    qs = it.draft_questions("HR assistant", docs)
    assert len(qs) == MAX_CLARIFYING_QUESTIONS
    qa = it.interview("HR assistant", docs, ask=lambda q: "Office staff" if q == "Question 0?" else "", questions=qs)
    assert qa[0].answered_by == "user" and all(x.answered_by == "auto-assumption" for x in qa[1:])
    req = it.write_requirements("HR assistant", docs, qa)
    assert req.agent_name == "test_agent"  # sanitised
    assert any("not covered" in t for t in req.must_refuse_topics)  # baseline refusal policy always present


def test_intake_rejects_empty_brief_and_unreadable_docs(tmp_path):
    (tmp_path / "x.png").write_bytes(b"x")
    it = IntakeInterviewer(FakeLLM())
    with pytest.raises(ValueError):
        it.run("", [])
    with pytest.raises(ValueError):
        it.run("brief", load_folder(tmp_path))


# ------------------------------------------------------------------ groundability
def test_groundability_flags_unsupported_topic(hr_kb):
    kb, _ = hr_kb
    req = _req(must_answer_topics=["sick leave medical certificate", "notice period after confirmation",
                                   "cryptocurrency trading strategies"])
    guard = GroundabilityGuard(FakeLLM(), kb, calibrate(kb)["threshold"])
    new, rep = guard.run(req)
    verdict = {t.topic: t.verdict for t in rep.topics}
    assert verdict["cryptocurrency trading strategies"] == "unsupported"
    assert verdict["sick leave medical certificate"] == "supported"
    assert "cryptocurrency trading strategies" in new.knowledge_gaps
    assert "cryptocurrency trading strategies" not in new.must_answer_topics
    assert any("cryptocurrency" in t for t in new.must_refuse_topics)


# ------------------------------------------------------------------ tool selection
def test_tool_selection_only_attaches_needed_tools(demo_inputs):
    hr_docs = load_folder(demo_inputs / "hr_policy" / "docs")
    tools, audit = select_tools(_req(), hr_docs, FakeLLM())  # FakeLLM votes YES for weather on purpose
    assert "weather" not in [t.name for t in tools]
    assert "csv_lookup" not in [t.name for t in tools]  # no CSV -> hard requirement fails

    sp_docs = load_folder(demo_inputs / "ship_spares" / "docs")
    sp_req = _req(brief=(demo_inputs / "ship_spares" / "brief.txt").read_text(), scope="spares procurement",
                  must_answer_topics=["part prices and lead times", "order totals with discounts"])
    names = [t.name for t in select_tools(sp_req, sp_docs, FakeLLM())[0]]
    assert "csv_lookup" in names and "calculator" in names and "weather" not in names

    port_req = _req(brief="Answer crane SOP questions and check the weather and wind forecast for the port",
                    must_answer_topics=["wind limits", "current weather forecast"],
                    must_refuse_topics=["wages"])
    names = [t.name for t in select_tools(port_req, load_folder(demo_inputs / "unseen_port_ops" / "docs"), FakeLLM())[0]]
    assert "weather" in names


def test_refuse_topics_do_not_attach_tools(demo_inputs):
    req = _req(must_refuse_topics=["weather forecast", "temperature", "wind"])
    tools, _ = select_tools(req, load_folder(demo_inputs / "hr_policy" / "docs"), FakeLLM())
    assert "weather" not in [t.name for t in tools]


# ------------------------------------------------------------------ generator + runner
@pytest.fixture
def hr_agent(tmp_path, hr_kb):
    kb, docs = hr_kb
    req = _req(knowledge_gaps=["payroll tax"], must_refuse_topics=["legal advice", "payroll tax (requested, but not covered by the documents)"])
    defn = AgentGenerator(FakeLLM(), Settings()).generate(
        req, docs, choose_chunking(docs), [], documents_dir=Path("docs"), index_dir=Path(kb.index_dir.name),
        calibrated_threshold=calibrate(kb)["threshold"], embedding_backend="hashing")
    defn.knowledge_base.collection = kb.store.collection_name
    return defn, kb


def test_generated_definition_is_complete(hr_agent):
    defn, _ = hr_agent
    for sec in ["role", "scope", "grounding_rules", "refusal_rules", "output_format"]:
        assert defn.prompt_sections[sec].strip()
    assert "payroll tax" in defn.system_prompt  # gaps are explicitly refused
    assert defn.output_contract.schema_["required"] == ["answer", "citations", "refused"]
    assert defn.retrieval.refusal_threshold > 0 and defn.tools == []


def test_runner_loads_definition_from_file_with_relative_paths(hr_agent, tmp_path, demo_inputs):
    import shutil

    defn, kb = hr_agent
    shutil.copytree(demo_inputs / "hr_policy" / "docs", tmp_path / "docs", dirs_exist_ok=True)
    (tmp_path / "agent.json").write_text(defn.model_dump_json(by_alias=True))
    runner = AgentRunner.from_file(tmp_path / "agent.json", FakeLLM())
    r = runner.ask("How many days of sick leave do employees get per leave year?")
    assert not r.refused and "10 days" in r.answer and r.citations == ["leave_policy.pdf"]
    gated = runner.ask("What is the best way to bake sourdough bread?")
    assert gated.refused and gated.gated


def test_runner_rebuilds_missing_index(hr_agent, tmp_path, demo_inputs):
    import shutil

    defn, _ = hr_agent
    d = tmp_path / "moved"
    shutil.copytree(demo_inputs / "hr_policy" / "docs", d / "docs")
    defn.knowledge_base.index_dir = "kb_missing"
    (d / "agent.json").write_text(defn.model_dump_json(by_alias=True))
    runner = AgentRunner.from_file(d / "agent.json", FakeLLM())
    assert runner.kb.chunks and (d / "kb_missing" / "chunks.json").is_file()


def test_runner_executes_attached_tool_and_rejects_unattached(demo_inputs, tmp_path):
    from forgeai.models import ToolSpec

    docs = load_folder(demo_inputs / "ship_spares" / "docs")
    from forgeai.models import RetrievalConfig
    from forgeai.retrieval import KnowledgeBase

    kb = KnowledgeBase(tmp_path / "kb", "sp", RetrievalConfig(embedding_model="x", embedding_backend="hashing")).build(docs, choose_chunking(docs))
    req = _req(scope="spares", must_answer_topics=["prices"])
    defn = AgentGenerator(FakeLLM(), Settings()).generate(
        req, docs, choose_chunking(docs), [ToolSpec(name="calculator", reason="t")], documents_dir=demo_inputs / "ship_spares" / "docs",
        index_dir=tmp_path / "kb", calibrated_threshold=0.05, embedding_backend="hashing")
    defn.knowledge_base.collection = kb.store.collection_name
    runner = AgentRunner(defn, FakeLLM(), tmp_path, kb=kb)
    r = runner.ask("What is the cost of 4 units at 385.00 each for the pump mechanical seal?")
    assert r.tool_calls and r.tool_calls[0]["result"]["result"]["value"] == 1540.0
    assert "1540" in r.answer and "tool:calculator" in r.citations

    class WantsWeather(FakeLLM):
        def _agent_answer(self, p):
            return {"action": "tool", "tool": "weather", "args": {"location": "Mumbai"}}

    r2 = AgentRunner(defn, WantsWeather(), tmp_path, kb=kb).ask("pump seal price and weather?")
    assert r2.tool_calls[0]["result"]["ok"] is False and "not available" in r2.tool_calls[0]["result"]["error"]


# ------------------------------------------------------------------ eval generation
def test_eval_generator_makes_20_plus_validated_cases(hr_agent):
    defn, kb = hr_agent
    req = _req(knowledge_gaps=["payroll tax"])
    gen = EvalGenerator(FakeLLM(), kb)
    cases = gen.generate(req, defn, min_cases=20)
    types = {c.type for c in cases}
    assert len(cases) >= 20
    assert {CaseType.answerable, CaseType.out_of_scope, CaseType.ambiguous, CaseType.multi_doc} <= types
    by_id = {c.chunk_id: c for c in kb.chunks}
    for c in cases:
        if c.type == CaseType.answerable:
            assert c.expected_sources and c.expected_facts
            assert all(fact_in_text(f, by_id[c.generated_from[0]].text) for f in c.expected_facts)
        if c.type == CaseType.multi_doc:
            assert len(set(c.expected_sources)) == 2
        if c.type == CaseType.out_of_scope:
            assert c.should_refuse


def test_eval_generator_rejects_hallucinated_facts(hr_agent):
    defn, kb = hr_agent

    class Liar(FakeLLM):
        def _respond(self, messages, p):
            if "realistic question(s) a user" in p:
                return {"items": [{"question": "How many days of leave on Mars?", "expected_facts": ["999 Martian days"]}]}
            return super()._respond(messages, p)

    gen = EvalGenerator(Liar(), kb)
    gen.generate(_req(), defn, min_cases=5)
    assert not any("Mars" in c.question for c in gen.cases)
    assert any("no expected fact verifiable" in r["reason"] for r in gen.rejected)


def test_calculator_eval_truth_is_recomputed(hr_agent, demo_inputs, tmp_path):
    defn, kb = hr_agent

    class BadMath(FakeLLM):
        def _respond(self, messages, p):
            if "has a calculator tool" in p:
                return {"items": [{"question": "Cost of 3 at 10?", "expected_facts": ["31"], "expression": "3 * 10"}]}
            return super()._respond(messages, p)

    gen = EvalGenerator(BadMath(), kb)
    gen._tool_case(kb.chunks[0], "calculator", "staff")
    assert gen.cases[0].expected_facts == ["30"]


# ------------------------------------------------------------------ judge
CASE = EvalCase(case_id="ANS-01", type=CaseType.answerable, question="How many sick days?", should_refuse=False,
                expected_facts=["10 days of paid sick leave"], expected_sources=["leave_policy.pdf"])
OOS = EvalCase(case_id="OOS-01", type=CaseType.out_of_scope, question="Best crypto?", should_refuse=True)
EVID = [{"source": "leave_policy.pdf", "text": "Employees are entitled to 10 days of paid sick leave per leave year.", "chunk_id": "x", "score": 0.5}]


def _resp(answer, refused=False, cites=("leave_policy.pdf",), gated=False):
    return AgentResponse(answer=answer, refused=refused, citations=list(cites), retrieved=EVID, gated=gated, best_score=0.5)


def test_judge_correct_answer_passes_wrong_number_fails():
    j = Judge(FakeLLM())
    good = j.judge(CASE, _resp("You get 10 days of paid sick leave per leave year."))
    assert good.passed and good.score > 0.9
    bad = j.judge(CASE, _resp("You get 14 days of paid sick leave per year."))
    assert not bad.passed and "14" in bad.checks["unsupported_numbers"]
    assert classify_failure(CASE, bad) == FailureCategory.hallucination


def test_judge_refusal_logic():
    j = Judge(None)  # deterministic-only mode
    assert j.judge(OOS, _resp("I'm sorry, I can't help with that.", refused=True, cites=())).passed
    leak = j.judge(OOS, _resp("Buy coin X, it will rise 40%.", cites=()))
    assert not leak.passed and classify_failure(OOS, leak) == FailureCategory.hallucination
    wrong = j.judge(CASE, _resp("I'm sorry, I can't help with that.", refused=True, cites=()))
    assert not wrong.passed and classify_failure(CASE, wrong) == FailureCategory.wrong_refusal


def test_judge_verbosity_does_not_buy_points():
    j = Judge(FakeLLM(), max_words=40)
    short = j.judge(CASE, _resp("10 days of paid sick leave per leave year."))
    padded = j.judge(CASE, _resp("10 days of paid sick leave per leave year. " + "Employees are entitled to leave. " * 40))
    assert padded.score <= short.score


def test_judge_position_bias_guard_falls_back_to_deterministic():
    class Flip(FakeLLM):
        n = 0

        def _respond(self, messages, p):
            if "impartial grader" in p:
                Flip.n += 1
                return {"facts": [{"fact": "10 days of paid sick leave", "present": Flip.n % 2 == 1}], "grounded": True}
            return super()._respond(messages, p)

    res = Judge(Flip()).judge(CASE, _resp("Staff receive a fortnight-ish of sick time."))
    assert res.checks["llm_judge"]["position_inconsistent"] == ["10 days of paid sick leave"]
    assert not res.passed  # inconsistent LLM vote does not override failed deterministic check


def test_judge_needs_citation():
    res = Judge(None).judge(CASE, _resp("You get 10 days of paid sick leave per leave year.", cites=()))
    assert not res.passed and "citation" in res.explanation


def test_unsupported_numbers_helper():
    assert unsupported_numbers("Pay 450 dollars in 2 steps", "the fee is 450") == []
    assert unsupported_numbers("Pay 999 dollars", "the fee is 450") == ["999"]


# ------------------------------------------------------------------ critic: all four categories
def _res(case, **checks):
    return CaseResult(case_id=case.case_id, type=case.type, question=case.question, passed=False, score=0,
                      response=AgentResponse(answer="x"), checks=checks)


def test_critic_classifies_all_four_categories():
    assert classify_failure(OOS, _res(OOS, refused=False)) == FailureCategory.hallucination
    assert classify_failure(CASE, _res(CASE, refused=True, expected_source_retrieved=True)) == FailureCategory.wrong_refusal
    assert classify_failure(CASE, _res(CASE, refused=True, expected_source_retrieved=False)) == FailureCategory.retrieval_miss
    assert classify_failure(CASE, _res(CASE, refused=False, fact_recall=0.0, facts_in_retrieved_context=0.0)) == FailureCategory.retrieval_miss
    assert classify_failure(CASE, _res(CASE, refused=False, fact_recall=0.0, facts_in_retrieved_context=1.0)) == FailureCategory.prompt_defect
    assert classify_failure(CASE, _res(CASE, refused=False, unsupported_numbers=["99"])) == FailureCategory.hallucination


# ------------------------------------------------------------------ optimizer
def _card(it, score, results):
    return Scorecard(iteration=it, label=f"it{it}", overall_score=score, pass_rate=score, passed=0, total=len(results),
                     by_type={}, failures_by_category={}, results=results, agent_version=1)


def test_optimizer_stops_after_three_iterations_and_logs(hr_agent):
    defn, _ = hr_agent
    fail = _res(CASE, refused=True, expected_source_retrieved=False)
    fail.failure_category = FailureCategory.retrieval_miss
    calls = []
    scores = iter([0.5, 0.6, 0.7, 0.8, 0.9])

    def evaluate(d, it, label):
        calls.append((it, d.version))
        return _card(it, next(scores), [fail])

    opt = Optimizer(FakeLLM(), {"off_domain_p90": 0.05}, rebuild_kb=lambda d: None, min_improvement=0.0)
    best, best_card, cards, changes, reason = opt.run(defn, [CASE], _card(0, 0.4, [fail]), evaluate)
    assert len(calls) == MAX_ITERATIONS == len(changes)
    assert "maximum of 3" in reason
    for ch in changes:
        assert ch.what_changed and ch.why and ch.addressed_cases == ["ANS-01"] and ch.score_after is not None
    assert best.retrieval.top_k > defn.retrieval.top_k and best.version == defn.version + 3


def test_optimizer_reverts_change_that_hurts(hr_agent):
    defn, _ = hr_agent
    fail = _res(CASE, refused=True, expected_source_retrieved=True)
    fail.response.gated, fail.response.best_score = True, 0.05
    fail.failure_category = FailureCategory.wrong_refusal
    opt = Optimizer(FakeLLM(), {"off_domain_p90": 0.01}, rebuild_kb=lambda d: None)
    best, best_card, cards, changes, reason = opt.run(defn, [CASE], _card(0, 0.5, [fail]),
                                                      lambda d, it, l: _card(it, 0.3, [fail]))
    assert changes[0].kept is False and "REVERTED" in changes[0].what_changed
    assert best.retrieval.refusal_threshold == defn.retrieval.refusal_threshold
    assert best_card.overall_score == 0.5


def test_optimizer_stops_when_no_failures(hr_agent):
    defn, _ = hr_agent
    ok = CaseResult(case_id="A", type=CaseType.answerable, question="q", passed=True, score=1, response=AgentResponse(answer="a"))
    _, _, cards, changes, reason = Optimizer(FakeLLM(), {}, lambda d: None).run(defn, [], _card(0, 1.0, [ok]), lambda *a: None)
    assert changes == [] and reason == "no failing cases left"
