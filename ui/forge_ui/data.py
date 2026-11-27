"""Read-only access to run artifacts for the dashboard.

Every number the UI shows comes from the JSON artifacts a FactoryRun writes to disk. Nothing in
this module calls an LLM or invents values: when an artifact is missing the functions return
None / empty collections and the views render an empty state instead.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from forgeai.storage import RunIndex, read_json

FAILURE_LABELS = {
    "retrieval_miss": "Retrieval miss",
    "prompt_defect": "Prompt defect",
    "hallucination": "Hallucination",
    "wrong_refusal": "Wrong refusal",
}
TYPE_LABELS = {
    "answerable": "Answerable",
    "multi_doc": "Multi-document",
    "ambiguous": "Ambiguous",
    "out_of_scope": "Out of scope",
    "tool": "Tool use",
}
STAGE_LABELS = {
    "ingest": "Reading documents", "intake": "Intake interview", "groundability": "Groundability check",
    "generate": "Generating agent", "evalgen": "Generating eval set", "evaluate": "Baseline evaluation",
    "optimize": "Optimizing", "report": "Writing report", "done": "Complete", "failed": "Failed", "partial": "Partial",
}


# ----------------------------------------------------------------------------- single run
def art(run_dir: Optional[str], name: str) -> Any:
    if not run_dir:
        return None
    p = Path(run_dir) / name
    try:
        return read_json(p) if p.is_file() else None
    except (OSError, ValueError):  # half-written file while a background run is writing it
        return None


def scorecards(run_dir: Optional[str]) -> list[dict]:
    if not run_dir:
        return []
    d = Path(run_dir) / "scorecards"
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            out.append(read_json(p))
        except (OSError, ValueError):
            continue
    return out


def case_index(run_dir: Optional[str]) -> dict[str, dict]:
    """Eval cases by id (to join expected facts / should_refuse onto results)."""
    return {c["case_id"]: c for c in (art(run_dir, "04_eval_set.json") or [])}


def derived_metrics(card: dict, cases: dict[str, dict]) -> dict[str, Any]:
    """Grounding / refusal accuracy computed from a scorecard's per-case results.

    grounding accuracy = share of cases that should be answered which passed the judge.
    refusal accuracy   = share of cases that should be refused where the agent did refuse.
    """
    answer, refuse = [], []
    for r in card.get("results", []):
        c = cases.get(r["case_id"], {})
        should_refuse = c.get("should_refuse", r.get("type") == "out_of_scope")
        (refuse if should_refuse else answer).append(r)
    ga = sum(r["passed"] for r in answer) / len(answer) if answer else None
    ra = sum(bool(r["response"].get("refused")) for r in refuse) / len(refuse) if refuse else None
    return {"grounding_accuracy": ga, "grounding_n": len(answer), "refusal_accuracy": ra, "refusal_n": len(refuse),
            "failed": card.get("total", 0) - card.get("passed", 0)}


def run_summary(run_dir: str) -> dict[str, Any]:
    d = Path(run_dir)
    status = art(run_dir, "status.json") or {}
    defn = art(run_dir, "agent_definition.json")
    req = art(run_dir, "01_requirements.json") or art(run_dir, "01_requirements_draft.json")
    rep = art(run_dir, "report.json")
    cards = scorecards(run_dir)
    log = art(run_dir, "05_iteration_log.json") or []
    baseline = cards[0]["overall_score"] if cards else None
    final = rep["final_score"]["overall"] if rep else (cards[-1]["overall_score"] if cards else None)
    updated = status.get("updated_at") or ""
    # the scorecard of the agent that was actually kept (the report names its iteration)
    final_card = cards[-1] if cards else None
    if rep and cards:
        it = rep["final_score"].get("from_iteration")
        final_card = next((c for c in cards if c["iteration"] == it), final_card)
    return {
        "run_dir": str(d), "run_id": d.name, "location": str(d.parent),
        "agent_name": (defn or {}).get("name") or (req or {}).get("agent_name") or "Untitled agent",
        "stage": status.get("stage") or ("done" if rep else "partial"), "progress": status.get("progress", 0.0),
        "message": status.get("message", ""), "error": status.get("error"), "updated_at": updated,
        "has_agent": defn is not None, "version": (defn or {}).get("version"),
        "baseline": baseline, "final": final, "evaluations": len(cards),
        "cases_judged": sum(c.get("total", 0) for c in cards), "iterations": len(log),
        "iterations_kept": sum(1 for c in log if c.get("kept")), "has_report": rep is not None,
        "last_card": cards[-1] if cards else None, "final_card": final_card,
    }


# ----------------------------------------------------------------------------- workspace
def discover_runs(run_dirs: list[Path]) -> list[str]:
    """All run directories under the configured locations, newest first (deduplicated)."""
    seen: dict[str, float] = {}
    for base in run_dirs:
        if not base.is_dir():
            continue
        try:
            listed = RunIndex(base).list()
        except Exception:  # noqa: BLE001 - an unreadable index must not take the dashboard down
            listed = []
        paths = {str(base / r["run_id"]) for r in listed}
        paths |= {str(p) for p in base.iterdir() if p.is_dir() and (p / "status.json").is_file()}
        for p in paths:
            pp = Path(p)
            if pp.is_dir():
                st = pp / "status.json"
                seen[str(pp)] = (st.stat().st_mtime if st.is_file() else pp.stat().st_mtime)
    return sorted(seen, key=lambda p: seen[p], reverse=True)


def workspace_stats(summaries: list[dict]) -> dict[str, Any]:
    finals = [s["final"] for s in summaries if s["final"] is not None]
    return {
        "agents": sum(1 for s in summaries if s["has_agent"]),
        "runs": len(summaries),
        "evaluations": sum(s["evaluations"] for s in summaries),
        "cases_judged": sum(s["cases_judged"] for s in summaries),
        "avg_score": sum(finals) / len(finals) if finals else None,
        "scored_runs": len(finals),
        "iterations": sum(s["iterations"] for s in summaries),
        "iterations_kept": sum(s["iterations_kept"] for s in summaries),
    }


def run_date(s: dict) -> Optional[str]:
    """Calendar day of a run: status timestamp, else the run-id prefix written by new_run_id()."""
    if s.get("updated_at"):
        try:
            return datetime.fromisoformat(s["updated_at"]).astimezone().strftime("%Y-%m-%d")
        except ValueError:
            pass
    try:
        return datetime.strptime(s["run_id"][:8], "%Y%m%d").strftime("%Y-%m-%d")
    except ValueError:
        return None


def activity_by_day(summaries: list[dict]) -> list[dict]:
    counts = Counter(d for s in summaries if s["has_agent"] and (d := run_date(s)))
    return [{"day": d, "agents": n} for d, n in sorted(counts.items())]


def relative_time(iso: str) -> str:
    if not iso:
        return ""
    try:
        t = datetime.fromisoformat(iso)
    except ValueError:
        return ""
    secs = (datetime.now(t.tzinfo) - t).total_seconds()
    if secs < 60:
        return "just now"
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if secs >= n:
            return f"{int(secs // n)}{unit} ago"
    return ""


def pct(x: Optional[float], digits: int = 1) -> str:
    return "—" if x is None else f"{x:.{digits}%}"
