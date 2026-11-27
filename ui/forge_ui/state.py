"""Session state, navigation and run selection.

Session-state keys are unchanged from the original dashboard so existing flows (and tests)
keep working:
    run_dir   - path of the run every page renders from
    factory   - live FactoryRun for a step-by-step run (None for inspected/background runs)
    brief     - brief text being drafted on Create Agent
    docs_dir  - folder of documents for the next run
    chat      - playground conversation for the selected run
New keys: nav (current page), uploaded (names of files staged from the uploader).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

from forgeai.config import settings
from forgeai.pipeline import FactoryRun

from . import data

ROOT = Path(__file__).resolve().parents[2]
RUN_DIRS = [settings.runs_dir, ROOT / "demos"]

# (key, material icon). Order matters: theme.py inserts group gaps at items 2, 8 and 11.
PAGES: list[tuple[str, str]] = [
    ("Dashboard", "space_dashboard"),
    ("Create Agent", "add_circle"),
    ("Document Library", "folder_open"),
    ("Intake Interview", "forum"),
    ("Requirements", "checklist"),
    ("Groundability", "fact_check"),
    ("Agent Configuration", "tune"),
    ("Evaluations", "science"),
    ("Optimization", "conversion_path"),
    ("Reports", "description"),
    ("Agent Playground", "chat"),
]
PAGE_KEYS = [p for p, _ in PAGES]
PAGE_ICONS = dict(PAGES)

ss = st.session_state


def init() -> None:
    ss.setdefault("run_dir", None)
    ss.setdefault("factory", None)
    ss.setdefault("brief", "")
    ss.setdefault("docs_dir", None)
    ss.setdefault("chat", [])
    ss.setdefault("nav", PAGE_KEYS[0])
    ss.setdefault("uploaded", [])


def go(page: str) -> None:
    """on_click callback: switch page (runs before the nav radio is drawn)."""
    ss.nav = page


def open_run(run_dir: str) -> None:
    if ss.run_dir != run_dir:
        ss.run_dir, ss.chat = run_dir, []


def run_dir() -> Optional[str]:
    return ss.run_dir


def factory() -> Optional[FactoryRun]:
    f = ss.factory
    return f if f is not None and ss.run_dir and Path(ss.run_dir) == f.dir else None


def art(name: str):
    return data.art(ss.run_dir, name)


def _stamp(run_dir: str) -> float:
    p = Path(run_dir)
    return max((q.stat().st_mtime for q in (p / "status.json", p / "report.json", p / "agent_definition.json") if q.is_file()),
               default=0.0)


@st.cache_data(show_spinner=False, max_entries=256)
def _summary_cached(run_dir: str, stamp: float) -> dict:
    return data.run_summary(run_dir)


def summary(run_dir: str) -> dict:
    return _summary_cached(run_dir, _stamp(run_dir))


def all_summaries() -> list[dict]:
    dirs = data.discover_runs(RUN_DIRS)
    if ss.run_dir and str(Path(ss.run_dir)) not in dirs and Path(ss.run_dir).is_dir():
        dirs.insert(0, str(Path(ss.run_dir)))
    return [summary(d) for d in dirs]


def run_label(s: dict) -> str:
    try:
        when = datetime.strptime(s["run_id"][:15], "%Y%m%d_%H%M%S").strftime("%d %b %H:%M")
    except ValueError:
        when = s["run_id"]
    return f"{s['agent_name']}  ({when})"


@st.cache_data(ttl=60, show_spinner=False)
def connection_status() -> tuple[bool, str]:
    """Health of the agent LLM endpoint (cached for a minute so the sidebar stays fast)."""
    try:
        from forgeai.llm import make_llm

        return make_llm().health()
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
