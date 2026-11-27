"""FastAPI backend: headless access to the factory and to generated agents.

    uvicorn api.main:app --reload --port 8000

Factory runs take minutes on a local model, so POST /runs starts a background thread and
returns the run id immediately; clients poll GET /runs/{id}/status (the same status.json
the CLI and the dashboard read).
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from forgeai.config import settings
from forgeai.ingestion import SUPPORTED
from forgeai.llm import make_llm
from forgeai.pipeline import FactoryRun
from forgeai.runner import AgentRunner
from forgeai.storage import RunIndex, new_run_id, read_json

log = logging.getLogger("forgeai.api")
app = FastAPI(title="ForgeAI", version="1.0.0", description="The agent that builds agents")
_runners: dict[str, AgentRunner] = {}
_lock = threading.Lock()


def _index() -> RunIndex:
    return RunIndex(settings.runs_dir)


def _run_dir(run_id: str) -> Path:
    p = settings.runs_dir / run_id
    if not p.is_dir() or ".." in run_id:
        raise HTTPException(404, f"run '{run_id}' not found")
    return p


def _start(brief: str, docs_dir: Path, run_id: str, cleanup: Optional[Path] = None) -> None:
    def work() -> None:
        try:
            FactoryRun(brief, docs_dir, run_id=run_id).run_all()
        except Exception:  # noqa: BLE001 - status.json already records the failure
            log.exception("run %s failed", run_id)
        finally:
            if cleanup:
                shutil.rmtree(cleanup, ignore_errors=True)

    threading.Thread(target=work, name=f"forge-{run_id}", daemon=True).start()


@app.get("/health")
def health() -> dict:
    llm = make_llm()
    ok, msg = llm.health() if hasattr(llm, "health") else (True, "n/a")
    return {"status": "ok" if ok else "degraded", "llm": llm.describe(), "detail": msg}


@app.post("/runs")
async def create_run(brief: str = Form(...), files: list[UploadFile] = File(...)) -> dict:
    if not brief.strip():
        raise HTTPException(400, "brief is empty")
    tmp = Path(tempfile.mkdtemp(prefix="forge_upload_"))
    accepted, rejected = [], []
    for f in files:
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() not in SUPPORTED:
            rejected.append(name)
            continue
        (tmp / name).write_bytes(await f.read())
        accepted.append(name)
    if not accepted:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(400, f"no supported files (allowed: {sorted(SUPPORTED)}); rejected: {rejected}")
    run_id = new_run_id("api")
    _start(brief, tmp, run_id, cleanup=tmp)
    return {"run_id": run_id, "accepted": accepted, "rejected": rejected}


class FolderRun(BaseModel):
    brief: str
    docs_dir: str


@app.post("/runs/from-folder")
def create_run_from_folder(body: FolderRun) -> dict:
    d = Path(body.docs_dir)
    if not d.is_dir():
        raise HTTPException(400, f"folder not found: {d}")
    run_id = new_run_id("api")
    _start(body.brief, d, run_id)
    return {"run_id": run_id}


@app.get("/runs")
def list_runs() -> list[dict]:
    return _index().list()


@app.get("/runs/{run_id}/status")
def run_status(run_id: str) -> dict:
    p = _run_dir(run_id) / "status.json"
    return read_json(p) if p.is_file() else {"run_id": run_id, "stage": "starting", "progress": 0.0}


@app.get("/runs/{run_id}/report")
def run_report(run_id: str) -> dict:
    p = _run_dir(run_id) / "report.json"
    if not p.is_file():
        raise HTTPException(409, "report not ready")
    return read_json(p)


@app.get("/runs/{run_id}/report.md", response_class=PlainTextResponse)
def run_report_md(run_id: str) -> str:
    p = _run_dir(run_id) / "report.md"
    if not p.is_file():
        raise HTTPException(409, "report not ready")
    return p.read_text(encoding="utf-8")


@app.get("/runs/{run_id}/artifacts/{path:path}")
def artifact(run_id: str, path: str):
    base = _run_dir(run_id).resolve()
    target = (base / path).resolve()
    if base not in target.parents or not target.is_file():
        raise HTTPException(404, "artifact not found")
    return FileResponse(target)


class ChatIn(BaseModel):
    question: str
    history: list[dict] = []


@app.post("/agents/{run_id}/chat")
def chat(run_id: str, body: ChatIn) -> dict:
    defn = _run_dir(run_id) / "agent_definition.json"
    if not defn.is_file():
        raise HTTPException(409, "agent not generated yet")
    with _lock:
        if run_id not in _runners:
            _runners[run_id] = AgentRunner.from_file(defn, make_llm())
    r = _runners[run_id].ask(body.question, body.history)
    return r.model_dump(exclude={"raw"})
