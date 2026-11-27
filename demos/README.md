# Demo runs

This folder holds the complete artifacts of the two required demonstrations (and the optional
unseen-brief test run). They are produced by:

```bash
python scripts/run_demos.py --unseen
```

Each run folder contains: `input/brief.txt`, `documents/` (originals), `00_documents.json`,
`01_requirements.json`, `02_groundability.json`, `03_tool_selection.json`,
`03_agent_definition.v1.json` (first draft), `agent_definition.json` (final), `04_eval_set.json`,
`04_eval_rejected.json`, `scorecards/`, `agent_versions/`, `05_iteration_log.json`, `report.json`,
`report.md`, `usage.json`, `factory.log`, and the `kb/` index.

**Status:** these runs must be executed on a machine with Ollama and the configured model. They
were *not* generated in the development sandbox (no LLM was reachable there), and no placeholder
results are committed here - an empty folder is more honest than fabricated scores.
