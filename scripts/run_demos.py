"""Run the factory end to end on the demo inputs and save complete artifacts under demos/.

    python scripts/run_demos.py                 # both demos
    python scripts/run_demos.py --only hr       # one demo
    python scripts/run_demos.py --unseen        # also the held-out port-ops brief

Requires a running LLM (default: Ollama with FORGE_LLM_MODEL pulled). Runs unattended, exactly
as at the review: the factory answers its own clarifying questions with logged assumptions.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from forgeai.config import settings  # noqa: E402
from forgeai.llm import make_llm  # noqa: E402
from forgeai.pipeline import FactoryRun  # noqa: E402

DEMOS = {
    "hr": ("hr_policy", "demo1_hr_policy_assistant"),
    "spares": ("ship_spares", "demo2_ship_spares_procurement"),
}
UNSEEN = ("unseen_port_ops", "test3_unseen_port_ops")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(DEMOS))
    ap.add_argument("--unseen", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "demos"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for n in ("chromadb", "sentence_transformers", "httpx"):
        logging.getLogger(n).setLevel(logging.WARNING)

    ok, msg = make_llm().health()
    if not ok:
        print(f"LLM not ready: {msg}")
        return 1

    jobs = [DEMOS[args.only]] if args.only else list(DEMOS.values())
    if args.unseen:
        jobs.append(UNSEEN)
    out = Path(args.out)
    summary = []
    for folder, run_id in jobs:
        ex = ROOT / "examples" / folder
        if (out / run_id).exists():
            shutil.rmtree(out / run_id)  # a demo folder always holds exactly one complete run
        print(f"\n=== {run_id} ({settings.llm_provider}/{settings.llm_model}) ===")
        run = FactoryRun((ex / "brief.txt").read_text(encoding="utf-8"), ex / "docs", run_id=run_id, runs_dir=out)
        rep = run.run_all()
        summary.append(f"{run_id}: {rep['headline']} [{rep['stop_reason']}]")
    print("\n" + "\n".join(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
