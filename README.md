# ForgeAI — the agent that builds agents

ForgeAI takes a **one-paragraph brief** and a **folder of documents** (PDF, DOCX, TXT/MD, CSV) and,
unattended, produces a **working, tested agent** plus an **honest quality report**:

```
brief + docs ─► intake (≤5 questions) ─► requirements ─► groundability guard ─► agent definition
             ─► auto-generated eval set (≥20 cases) ─► judge ─► critic–optimizer (≤3 iterations) ─► report
                                                                                       │
                                               generic chat runner (CLI / UI / API) ◄──┘
```

All nine mandatory requirements are implemented. Stretch goals implemented: **human checkpoint**,
**budget enforcement / early stopping**, **regression mode**, **Streamlit UI**.

---

## 1. Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                      # edit model names if needed

# local models (Ollama: https://ollama.com)
ollama pull qwen2.5:7b-instruct      # agent + factory model
ollama pull llama3.1:8b              # judge model (different family -> less self-preference)

python -m forgeai check              # verifies Ollama, models, embeddings, ChromaDB
python scripts/make_demo_docs.py     # (re)creates the demo input folders under examples/
```

### Run the factory (review mode: unattended)

```bash
python -m forgeai build --brief examples/hr_policy/brief.txt --docs examples/hr_policy/docs
```

Options: `--interactive` (you answer the clarifying questions), `--approve` (human checkpoint:
review/edit requirements before generation), `--run-id NAME`.

### Chat with any generated agent

```bash
python -m forgeai chat --agent runs/<run_id>/agent_definition.json
python -m forgeai chat --agent runs/<run_id>/agent_definition.json -q "How many sick days do I get?"
```

### The two demos (+ unseen test)

```bash
python scripts/run_demos.py --unseen      # writes demos/demo1_..., demos/demo2_..., demos/test3_...
```

### Dashboard and API

```bash
streamlit run ui/app.py                   # 11-page dark dashboard: step-by-step or unattended runs, inspection, chat
uvicorn api.main:app --port 8000          # REST: POST /runs, GET /runs/{id}/status|report, POST /agents/{id}/chat
```

Run `streamlit` from the project root so `.streamlit/config.toml` (the dark theme) is picked up. The UI lives in
`ui/forge_ui/`: `theme.py` (tokens + stylesheet), `components.py` (reusable cards, badges, timeline), `data.py`
(read-only artifact access and derived metrics, no LLM calls), `state.py` (session state + navigation) and
`views/` (one module per page). Every number on every page is read from the selected run's artifacts.

### Regression mode (documents changed)

```bash
python -m forgeai regress --agent runs/<new>/agent_definition.json \
    --evals runs/<old>/04_eval_set.json --previous runs/<old>/scorecards/00_baseline.json
```

### Tests

```bash
pytest -q        # 50 tests, offline, ~10 s (uses a rule-based LLM test double + mock Ollama server)
```

---

## 2. Status — read this

| Item | Status |
|---|---|
| All 9 modules, CLI, API, dashboard | Implemented; 48 automated tests pass (see `docs/TEST_RESULTS.md`) |
| Full pipeline on HR, ship-spares **and** an unseen brief | Verified end-to-end with an LLM **test double** |
| Demo artifacts with a real model in `demos/` | **Not yet generated** — the development sandbox had no access to Ollama or Hugging Face. Run `python scripts/run_demos.py --unseen` and commit `demos/`. Nothing fake is committed in their place. |

The test double (`tests/fake_llm.py`) proves orchestration, artifact contracts and guardrails work;
it says nothing about answer quality with a real model. Expect to tune once against real output
(see "Known limitations").

---

## 3. What each requirement maps to

| # | Requirement | Where | Key idea |
|---|---|---|---|
| 1 | Intake interviewer | `forgeai/intake/` | ≤5 questions **enforced in code**; unattended mode records answers as labelled *assumptions* |
| 2 | Groundability guard | `forgeai/groundability/` | retrieval score vs **calibrated off-domain threshold** first, LLM audit second; gaps → must-refuse |
| 3 | Agent generator | `forgeai/generator/` | LLM writes role/style; **code** writes grounding/refusal/output rules; named prompt sections |
| 3 | Tool selection | `generator/tool_selector.py` | hard requirements + signal phrases + LLM vote; LLM alone can't attach a tool |
| 4 | Eval generator | `forgeai/evaluation/generator.py`, prompts `forgeai/prompts/eval_*.md` | facts verified against source chunk; arithmetic recomputed; dedup; ≥20 cases |
| 5 | Judge | `forgeai/evaluation/judge.py` | deterministic veto (numbers, refusal, citations) + 2-order LLM consensus, truncation |
| 6 | Critic–optimizer | `forgeai/optimizer/` | deterministic failure classes; per-category fix ladders; keep only if score improves |
| 7 | Honest report | `forgeai/reporting/` | built only from artifacts; auto-detected caveats; no LLM-written summary of scores |
| 8 | Runnable agent | `forgeai/runner/` | one generic runner; retrieval gate; JSON tool protocol; relative paths → portable |
| 9 | Two demos | `examples/`, `scripts/run_demos.py`, `demos/` | HR (PDF+PDF+DOCX) and ship spares (CSV+PDF+PDF) + unseen port-ops (TXT+DOCX) |

Architecture and the reasoning behind each decision: **`docs/ARCHITECTURE.md`**.
Decision log for interview preparation: **`docs/IMPLEMENTATION_LOG.md`**.

---

## 4. Run artifacts

Every run writes `runs/<run_id>/`:

```
input/brief.txt                 documents/ (copies of originals)     00_documents.json (ingestion status)
01_requirements.json            02_groundability.json                03_tool_selection.json (audit)
03_agent_definition.v1.json     agent_definition.json (final)        agent_versions/agent_definition.vN.json
04_eval_set.json                04_eval_rejected.json                scorecards/00_baseline.json, 01_iteration_1.json …
05_iteration_log.json           report.json, report.md               usage.json, status.json, factory.log
kb/ (chunks.json, vectors.npy, chroma/, calibration.json)
```

## 5. Configuration

All configuration is environment variables (see `.env.example`): provider (`ollama` or any
OpenAI-compatible server), agent model, **separate judge model**, embedding model/backend,
minimum eval cases, early-stop threshold, token budget, runs directory. No API keys are required
or hard-coded.

## 6. Runtime expectations

A run makes roughly 150–300 LLM calls (eval generation ≈ 30, each evaluation pass ≈ 1 agent call
per case + up to 2 judge calls when the deterministic check is inconclusive). On a GPU with a 7B
model this is a few minutes; on CPU it can take 30+ minutes. `usage.json` records the real numbers.

## 7. Known limitations

- **Not yet measured with a real model** (see Status). The deterministic checks and prompts were
  designed for 7B-class models but have not been tuned on their actual output.
- The optimizer selects fixes using the same eval set it is scored on; the report says so and
  presents the baseline as the unbiased estimate.
- Weather/current-date answers are not covered by generated eval cases (their ground truth
  changes); tool *selection* for them is tested.
- Scanned (image-only) PDFs are detected and reported but not OCR'd.
- The deterministic fact check is lexical; paraphrases rely on the LLM judge's two-order consensus.
