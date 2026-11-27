"""Run storage: one directory of JSON artifacts per factory run + a SQLite index.

JSON because every artifact must be committed and human-reviewable; SQLite only as an index
so the dashboard/API can list runs quickly without walking directories.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel


def new_run_id(name_hint: str = "run") -> str:
    slug = "".join(ch if ch.isalnum() else "_" for ch in name_hint.lower())[:30].strip("_") or "run"
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{slug}"


def write_json(path: Path, obj: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, BaseModel):
        text = obj.model_dump_json(indent=2, by_alias=True)
    elif isinstance(obj, list) and obj and isinstance(obj[0], BaseModel):
        text = json.dumps([o.model_dump(mode="json", by_alias=True) for o in obj], indent=2, ensure_ascii=False)
    else:
        text = json.dumps(obj, indent=2, default=str, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


class RunIndex:
    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.db = self.runs_dir / "runs.db"
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, agent_name TEXT, created_at TEXT, stage TEXT,
                baseline_score REAL, final_score REAL, path TEXT)""")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db)

    def upsert(self, run_id: str, path: Path, **fields: Any) -> None:
        with self._conn() as c:
            c.execute("INSERT OR IGNORE INTO runs (run_id, created_at, path) VALUES (?, ?, ?)",
                      (run_id, datetime.now().isoformat(timespec="seconds"), str(path)))
            for k, v in fields.items():
                if k in {"agent_name", "stage", "baseline_score", "final_score"}:
                    c.execute(f"UPDATE runs SET {k} = ? WHERE run_id = ?", (v, run_id))  # noqa: S608 - k is whitelisted

    def list(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            rows = [dict(r) for r in c.execute("SELECT * FROM runs ORDER BY created_at DESC")]
        # also surface run folders not in the index (e.g. committed demo runs)
        known = {r["run_id"] for r in rows}
        for d in sorted(self.runs_dir.iterdir()) if self.runs_dir.is_dir() else []:
            if d.is_dir() and d.name not in known and (d / "agent_definition.json").is_file():
                rep = d / "report.json"
                fs = read_json(rep)["final_score"]["overall"] if rep.is_file() else None
                rows.append({"run_id": d.name, "agent_name": read_json(d / "agent_definition.json").get("name"),
                             "created_at": "", "stage": "done" if rep.is_file() else "partial",
                             "baseline_score": None, "final_score": fs, "path": str(d)})
        return rows

    def get_path(self, run_id: str) -> Optional[Path]:
        p = self.runs_dir / run_id
        return p if p.is_dir() else None
