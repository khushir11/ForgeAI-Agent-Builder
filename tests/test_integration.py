"""Integration tests: the full factory on all three example folders (two demos + the unseen
set) with the FakeLLM test double, the CLI through a mock Ollama server, and the API."""
import json
from pathlib import Path

import pytest

from fake_llm import FakeLLM
from forgeai.pipeline import FactoryRun

REQUIRED = ["input/brief.txt", "00_documents.json", "01_requirements.json", "02_groundability.json",
            "03_tool_selection.json", "03_agent_definition.v1.json", "agent_definition.json", "04_eval_set.json",
            "scorecards/00_baseline.json", "05_iteration_log.json", "report.json", "report.md", "factory.log"]


def _run(example, topics, settings, demo_inputs, run_id):
    ex = demo_inputs / example
    llm = FakeLLM(topics=topics)
    run = FactoryRun((ex / "brief.txt").read_text(), ex / "docs", settings, run_id=run_id, llm=llm, judge_llm=llm)
    return run, run.run_all()


def test_full_factory_hr(settings_offline, demo_inputs):
    run, rep = _run("hr_policy", ["earned leave", "sick leave", "notice period", "payroll income tax deductions"],
                    settings_offline, demo_inputs, "hr")
    for f in REQUIRED:
        assert (run.dir / f).exists(), f
    assert rep["eval_set"]["total"] >= 20
    assert "payroll income tax deductions" in rep["groundability"]["knowledge_gaps"]
    attached = [a["tool"] for a in rep["tool_selection_audit"] if a["attached"]]
    assert "weather" not in attached
    assert len(rep["optimization_history"]) <= 3
    assert 0 <= rep["final_score"]["overall"] <= 1 and rep["caveats"]
    # every non-passing case in the final scorecard has an explanation and a category
    for f in rep["remaining_failures"]:
        assert f["why"] and f["category"] in {"retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"}


def test_full_factory_ship_spares_gets_csv_and_calculator(settings_offline, demo_inputs):
    run, rep = _run("ship_spares", ["part prices and stock", "supplier payment terms", "order totals with discounts",
                                    "live vessel positions"], settings_offline, demo_inputs, "sp")
    attached = {a["tool"] for a in rep["tool_selection_audit"] if a["attached"]}
    assert {"csv_lookup", "calculator"} <= attached and "weather" not in attached
    assert "live vessel positions" in rep["groundability"]["knowledge_gaps"]
    cases = json.loads((run.dir / "04_eval_set.json").read_text())
    assert any(c["type"] == "tool" for c in cases)


def test_unseen_brief_runs_without_code_changes(settings_offline, demo_inputs):
    run, rep = _run("unseen_port_ops", ["wind limits", "rest breaks", "current weather forecast", "overtime pay rates"],
                    settings_offline, demo_inputs, "port")
    attached = {a["tool"] for a in rep["tool_selection_audit"] if a["attached"]}
    assert "weather" in attached and "csv_lookup" not in attached
    assert rep["eval_set"]["total"] >= 20
    # generic runner loads the produced definition
    from forgeai.runner import AgentRunner

    r = AgentRunner.from_file(run.dir / "agent_definition.json", FakeLLM()).ask("What is the maximum continuous operating time for a crane operator?")
    assert "4 hours" in r.answer


def test_cli_build_and_chat_via_mock_ollama(tmp_path, demo_inputs, monkeypatch, capsys):
    from mock_ollama import start_mock_ollama

    srv, url = start_mock_ollama(FakeLLM(topics=["sick leave", "notice period"]))
    try:
        import forgeai.config as cfg

        s = cfg.Settings()
        s.ollama_base_url, s.llm_model, s.embedding_backend, s.runs_dir = url, "mock-model", "hashing", tmp_path / "runs"
        monkeypatch.setattr(cfg, "settings", s)
        import forgeai.cli as cli
        import forgeai.llm as llm_mod
        import forgeai.pipeline as pl

        monkeypatch.setattr(llm_mod, "default_settings", s)
        monkeypatch.setattr(pl, "default_settings", s)
        monkeypatch.setattr(cli, "settings", s)
        ex = demo_inputs / "hr_policy"
        assert cli.main(["build", "--brief", str(ex / "brief.txt"), "--docs", str(ex / "docs"), "--run-id", "cli"]) == 0
        defn = tmp_path / "runs" / "cli" / "agent_definition.json"
        assert defn.is_file()
        assert cli.main(["chat", "--agent", str(defn), "-q", "How many days of sick leave do employees get per year?"]) == 0
        out = capsys.readouterr().out
        assert "10 days" in out
        assert cli.main(["list", "--runs-dir", str(tmp_path / "runs")]) == 0
    finally:
        srv.shutdown()


def test_api_upload_validation_and_listing(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import forgeai.config as cfg

    s = cfg.Settings()
    s.runs_dir = tmp_path / "runs"
    import api.main as api

    monkeypatch.setattr(api, "settings", s)
    c = TestClient(api.app)
    r = c.post("/runs", data={"brief": "x"}, files=[("files", ("a.exe", b"MZ", "application/octet-stream"))])
    assert r.status_code == 400 and "no supported files" in r.json()["detail"]
    assert c.get("/runs").status_code == 200
    assert c.get("/runs/nope/status").status_code == 404
