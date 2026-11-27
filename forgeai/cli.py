"""ForgeAI command line.

  python -m forgeai check                                   # is Ollama up, model pulled, embeddings OK?
  python -m forgeai build --brief brief.txt --docs folder/  # unattended factory run (review mode)
  python -m forgeai build ... --interactive --approve       # answer intake questions + approve requirements
  python -m forgeai chat --agent runs/<id>/agent_definition.json [-q "question"]
  python -m forgeai regress --agent <definition.json> --evals <04_eval_set.json>
  python -m forgeai list
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import settings


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("chromadb", "httpx", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _read_brief(value: str) -> str:
    p = Path(value)
    return p.read_text(encoding="utf-8") if p.is_file() else value


def cmd_check(args: argparse.Namespace) -> int:
    from .llm import make_judge_llm, make_llm
    from .retrieval import get_embedder

    ok = True
    for label, client in (("agent/factory LLM", make_llm()), ("judge LLM", make_judge_llm())):
        healthy, msg = client.health() if hasattr(client, "health") else (True, "n/a")
        print(f"[{'OK' if healthy else 'FAIL'}] {label}: {client.provider}/{client.model} - {msg}")
        ok &= healthy
    emb = get_embedder(settings.embedding_model, settings.embedding_backend)
    print(f"[{'OK' if emb.backend == 'sentence-transformers' else 'WARN'}] embeddings: {emb.backend} ({emb.name})")
    try:
        import chromadb  # noqa: F401
        print("[OK] chromadb available")
    except ImportError:
        print("[WARN] chromadb missing - numpy fallback store will be used")
    return 0 if ok else 1


def cmd_build(args: argparse.Namespace) -> int:
    from .models import Requirements
    from .pipeline import FactoryRun

    brief = _read_brief(args.brief)
    run = FactoryRun(brief, Path(args.docs), run_id=args.run_id, runs_dir=Path(args.runs_dir) if args.runs_dir else None)
    print(f"ForgeAI run {run.run_id} -> {run.dir}")

    ask = None
    if args.interactive:
        def ask(q: str) -> str:
            return input(f"\n[intake] {q}\n  (Enter = let the factory assume) > ").strip()

    approve = None
    if args.approve:
        def approve(req: Requirements) -> Requirements:
            print("\n===== REQUIREMENTS (after groundability check) =====")
            print(json.dumps(req.model_dump(exclude={"documents", "brief"}), indent=2))
            while True:
                choice = input("\nApprove? [y]es / [a]dd must-answer topic / [r]efuse topic / [d]rop must-answer topic > ").strip().lower()
                if choice in {"", "y", "yes"}:
                    return req
                if choice.startswith("a"):
                    req.must_answer_topics.append(input("topic to add > ").strip())
                elif choice.startswith("r"):
                    req.must_refuse_topics.append(input("topic to refuse > ").strip())
                elif choice.startswith("d"):
                    t = input("exact topic to drop > ").strip()
                    req.must_answer_topics = [x for x in req.must_answer_topics if x != t]

    report = run.run_all(ask=ask, approve=approve)
    print("\n" + report["headline"])
    print(f"Stop reason: {report['stop_reason']}")
    print(f"Artifacts: {run.dir}\nReport:    {run.dir / 'report.md'}")
    print(f"Chat:      python -m forgeai chat --agent {run.dir / 'agent_definition.json'}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from .llm import make_llm
    from .runner import AgentRunner

    runner = AgentRunner.from_file(args.agent, make_llm())
    d = runner.defn
    print(f"Loaded agent '{d.name}' v{d.version} | tools: {[t.name for t in d.tools] or 'none'} | "
          f"{len(runner.kb.chunks)} chunks | gate {d.retrieval.refusal_threshold}")

    def show(q: str, history: list) -> None:
        r = runner.ask(q, history)
        tag = " [REFUSED]" if r.refused else ""
        print(f"\nAgent{tag}: {r.answer}")
        if r.citations:
            print(f"  sources: {', '.join(r.citations)}")
        for t in r.tool_calls:
            print(f"  tool {t['tool']}({t['args']}) -> {json.dumps(t['result'], default=str)[:200]}")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": r.answer}]

    history: list = []
    if args.question:
        show(args.question, history)
        return 0
    print("Type a question (empty line or 'exit' to quit).")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        show(q, history)
    return 0


def cmd_regress(args: argparse.Namespace) -> int:
    """Regression mode: re-run an old eval set against a (re)generated agent and report what broke."""
    from .evaluation import Judge, run_eval
    from .llm import make_judge_llm, make_llm
    from .models import EvalCase, Scorecard
    from .runner import AgentRunner

    runner = AgentRunner.from_file(args.agent, make_llm())
    cases = [EvalCase(**c) for c in json.loads(Path(args.evals).read_text(encoding="utf-8"))]
    card = run_eval(runner, Judge(make_judge_llm()), cases, 0, "regression",
                    progress=lambda m, f: print(f"\r{m}", end="", flush=True))
    print(f"\nRegression score {card.overall_score:.1%}, pass rate {card.pass_rate:.1%}")
    if args.previous:
        prev = Scorecard.model_validate_json(Path(args.previous).read_text(encoding="utf-8"))
        before = {r.case_id: r.passed for r in prev.results}
        broke = [r.case_id for r in card.results if before.get(r.case_id) and not r.passed]
        fixed = [r.case_id for r in card.results if before.get(r.case_id) is False and r.passed]
        print(f"Newly failing: {broke or 'none'}\nNewly passing: {fixed or 'none'}")
    if args.out:
        Path(args.out).write_text(card.model_dump_json(indent=2), encoding="utf-8")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    from .storage import RunIndex

    for r in RunIndex(Path(args.runs_dir) if args.runs_dir else settings.runs_dir).list():
        fs = f"{r['final_score']:.1%}" if r.get("final_score") is not None else "-"
        print(f"{r['run_id']:40s} {str(r.get('agent_name')):30s} {str(r.get('stage')):14s} final={fs}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="forgeai", description="ForgeAI - the agent that builds agents")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="check LLM / embedding setup")

    b = sub.add_parser("build", help="run the factory: brief + documents -> tested agent + report")
    b.add_argument("--brief", required=True, help="brief text or path to a text file")
    b.add_argument("--docs", required=True, help="folder with PDF/DOCX/TXT/MD/CSV documents")
    b.add_argument("--run-id", default=None)
    b.add_argument("--runs-dir", default=None)
    b.add_argument("--interactive", action="store_true", help="answer the clarifying questions yourself")
    b.add_argument("--approve", action="store_true", help="human checkpoint: review/edit requirements before generation")

    c = sub.add_parser("chat", help="chat with any generated agent definition")
    c.add_argument("--agent", required=True, help="path to agent_definition.json")
    c.add_argument("-q", "--question", default=None, help="ask one question and exit")

    r = sub.add_parser("regress", help="re-run an eval set against an agent (regression mode)")
    r.add_argument("--agent", required=True)
    r.add_argument("--evals", required=True)
    r.add_argument("--previous", default=None, help="previous scorecard JSON to diff against")
    r.add_argument("--out", default=None)

    ls = sub.add_parser("list", help="list factory runs")
    ls.add_argument("--runs-dir", default=None)

    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    handlers = {"check": cmd_check, "build": cmd_build, "chat": cmd_chat, "regress": cmd_regress, "list": cmd_list}
    try:
        return handlers[args.cmd](args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - top-level: print a clean error
        logging.getLogger("forgeai").error("%s: %s", type(exc).__name__, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
