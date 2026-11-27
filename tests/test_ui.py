"""UI test: drive the Streamlit dashboard through a complete step-by-step run (FakeLLM)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from fake_llm import FakeLLM
from forgeai.pipeline import FactoryRun

APP = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")


def _goto(at: AppTest, page: str) -> AppTest:
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _click(at: AppTest, label: str) -> AppTest:
    btn = next(b for b in at.button if b.label.startswith(label))
    btn.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def test_step_by_step_run_in_dashboard(settings_offline, demo_inputs):
    ex = demo_inputs / "hr_policy"
    llm = FakeLLM(topics=["sick leave", "notice period", "earned leave"])
    f = FactoryRun((ex / "brief.txt").read_text(), ex / "docs", settings_offline, run_id="ui", llm=llm, judge_llm=llm)
    f.ingest()

    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["factory"] = f
    at.session_state["run_dir"] = str(f.dir)
    at.run()

    _goto(at, "Document Library")
    assert any("leave_policy.pdf" in m.value for m in at.markdown)

    _goto(at, "Intake Interview")
    _click(at, "Draft clarifying questions")
    assert len([t for t in at.text_input]) == len(f.questions) <= 5
    at.text_input[0].input("Shore-based office staff")
    _click(at, "Write requirements document")
    assert f.groundability is not None

    _goto(at, "Requirements")
    _click(at, "Approve requirements")  # form submit (human checkpoint)
    assert f.requirements.approved_by_human

    _goto(at, "Groundability")
    _goto(at, "Agent Configuration")
    _click(at, "Generate agent definition")
    assert f.definition is not None

    _goto(at, "Evaluations")
    _click(at, "Generate evaluation set")
    assert len(f.cases) >= 20
    _click(at, "Run baseline evaluation")
    assert f.baseline is not None
    assert at.dataframe, "per-case results table is rendered"

    _goto(at, "Optimization")
    _click(at, "Run critic-optimizer loop")
    assert (f.dir / "report.md").is_file()

    _goto(at, "Reports")
    assert any("ForgeAI quality report" in m.value for m in at.markdown)

    # every page renders for a finished run without exceptions or error boxes
    for page in ["Dashboard", "Create Agent", "Document Library", "Intake Interview", "Requirements", "Groundability",
                 "Agent Configuration", "Evaluations", "Optimization", "Reports", "Agent Playground"]:
        _goto(at, page)
        assert not at.error, (page, [e.value for e in at.error])


def test_dashboard_without_runs(settings_offline):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    for page in ["Evaluations", "Reports", "Agent Playground"]:
        _goto(at, page)  # empty states, no crash


def test_playground_chat_uses_generated_agent(settings_offline, demo_inputs, monkeypatch):
    ex = demo_inputs / "hr_policy"
    llm = FakeLLM(topics=["sick leave", "notice period"])
    f = FactoryRun((ex / "brief.txt").read_text(), ex / "docs", settings_offline, run_id="chat", llm=llm, judge_llm=llm)
    f.run_all()
    import forgeai.llm

    monkeypatch.setattr(forgeai.llm, "make_llm", lambda *a, **k: llm)  # the playground builds its runner via make_llm()
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["run_dir"] = str(f.dir)
    at.run()
    _goto(at, "Agent Playground")
    at.chat_input[0].set_value("How many days of sick leave do employees get?").run()
    assert not at.exception, [e.value for e in at.exception]
    chat = at.session_state["chat"]
    assert [m["role"] for m in chat] == ["user", "assistant"] and chat[1]["content"]
    at.chat_input[0].set_value("What is the weather on Mars?").run()
    assert at.session_state["chat"][-1]["refused"]  # out-of-scope -> refusal surfaced to the UI
    _click(at, "Clear conversation")
    assert at.session_state["chat"] == []
