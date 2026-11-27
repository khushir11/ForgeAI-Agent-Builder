# ForgeAI architecture

## Guiding principle

Every stage runs on a small, imperfect open model, so **each LLM output is treated as a claim to
be checked, not a fact**. The architecture pairs every LLM step with a deterministic check that can
veto it:

| LLM step | Deterministic counterpart |
|---|---|
| clarifying questions | hard cap of 5 (slicing) |
| requirements | schema validation; baseline "refuse what the documents don't cover" always added |
| groundability verdict | retrieval score below calibrated off-domain threshold ⇒ unsupported without asking |
| tool choice | hard preconditions (CSV present) + ≥1 signal phrase in requirements (never in refuse topics) |
| system prompt | grounding / refusal / tool / output rules are templates, not generated |
| eval questions & facts | facts must be found in the source chunk; arithmetic recomputed; dedup; OOS questions that retrieve strongly are dropped |
| agent answer | retrieval gate before the LLM; citations validated against real file names |
| judge verdict | numbers absent from evidence ⇒ fail; refusal judged by contract flag + regex; two-order consensus |
| optimizer fix | change kept only if the re-run score improves; otherwise reverted and logged |
| report | assembled from artifacts only; caveats auto-detected |

## Module map

```
forgeai/
  config.py            env-driven settings (model, judge model, budgets)
  models.py            pydantic schemas for every artifact
  llm/                 LLMClient interface, Ollama + OpenAI-compatible providers, JSON repair, usage meter/budget
  ingestion/           loaders (PDF reflow, DOCX headings+tables, TXT/MD, CSV rows) + recursive / row chunker
  retrieval/           embeddings (Sentence-Transformers | offline hashing), BM25, Chroma store, hybrid retriever, calibration
  tools/               registry: csv_lookup, calculator (AST-safe), weather (Open-Meteo), current_date
  intake/              Module 1
  groundability/       Module 2
  generator/           Module 3 (agent definition + tool selection)
  runner/              Module 8 (generic chat runner)
  evaluation/          Module 4 (generator) + Module 5 (judge, deterministic checks)
  optimizer/           Module 6 (critic classification + optimizer loop)
  reporting/           Module 7
  prompts/*.md         every prompt template, committed (incl. eval-generation prompts)
  pipeline.py          FactoryRun: stage methods + run_all()
  storage.py           run folders + SQLite index
  cli.py               check | build | chat | regress | list
api/main.py            FastAPI
ui/app.py              Streamlit dashboard
```

## Execution flow

1. **Ingest** — copy originals into the run, extract text, report unreadable/empty/unsupported files.
2. **Intake** — LLM drafts ≤5 questions from brief + document previews. Answers come from the user
   (CLI `--interactive`, UI) or, unattended, from an LLM that writes conservative *assumptions*,
   which are recorded in the requirements and the report. LLM then writes requirements JSON.
3. **Index + calibrate** — chunk (size chosen from document structure), embed, store in Chroma,
   build BM25. Calibrate the refusal threshold: generic off-domain probes vs. phrases sampled from
   the corpus. This makes thresholds valid for any embedder/corpus.
4. **Tool selection** (before pruning topics, so tool-served topics aren't misread as gaps).
5. **Groundability** — per must-answer topic: retrieve; below threshold ⇒ unsupported; else LLM
   audit. If documents don't support a topic but an attached live tool does (weather), it's
   supported-by-tool. Unsupported topics move to `knowledge_gaps` and `must_refuse_topics`.
6. **(Optional) human checkpoint** — approve/edit requirements; tools reselected if topics change.
7. **Generate** the `AgentDefinition`: prompt sections, chunking, retrieval (top_k, hybrid α,
   calibrated gate), tools, output contract, KB location (relative paths).
8. **Generate evals** — stratified chunk sampling across documents; answerable, tool,
   multi-document (most similar chunk from another document), ambiguous rewrites, out-of-scope
   (refuse topics + gaps + unrelated). Validation as above. Repeats until ≥20 valid cases.
9. **Baseline evaluation** — generic runner answers every case; judge scores; critic classifies.
10. **Optimize** ≤3 iterations — dominant failure category → next fix on its ladder → re-run →
    keep/revert. Early stop on no failures, exhausted ladders, two non-improving iterations, or
    token budget.
11. **Report** — JSON + Markdown.

## Key design decisions (why)

**Hybrid retrieval with absolute scores.** Small embedders are weak on identifiers ("NMP-1104",
"Section 7"); BM25 isn't. BM25 is divided by a per-query upper bound rather than min-max normalised
so an off-topic query genuinely scores low — that's what makes a retrieval gate possible.

**Retrieval gate before the LLM.** If nothing in the KB is relevant, the runner refuses without
calling the model. It's cheap and immune to a small model's urge to help. The gate is calibrated per
KB and is one of the optimizer's knobs (lowered for wrong refusals, raised for leaks — but never
above 90 % of passing in-scope questions' scores).

**Prompt as named sections.** The optimizer patches one section (e.g. `refusal_rules`) instead of
regenerating the prompt, so each change is attributable. For guardrail sections the critic may only
*append* rules — it cannot delete the factory's baseline grounding/refusal rules.

**JSON tool protocol instead of native tool calling.** Ollama's native tool calling is
model-dependent; "emit this JSON object" works across 7B models and is what Ollama's `format: json`
enforces.

**Judge design.** Per-fact binary presence (not a 1-10 holistic score) removes most verbosity bias;
answers are truncated to the contract length; facts are shown in two orders and an LLM "present"
vote counts only if both agree (position bias); the judge prompt never reveals which system wrote
the answer and a different judge model is configurable (self-preference). Deterministic checks veto
the LLM: an answer with a number that appears in no retrieved evidence fails regardless of the
judge's opinion. When the deterministic check is conclusive the LLM judge is skipped (cost).

**Failure classification is deterministic.** Based on recorded evidence: was the expected source
retrieved? were the expected facts in the retrieved context? were numbers unsupported? did it
refuse? This makes categories reproducible and explainable in the report.

**Fix ladders.**

| Category | Ladder (one step per iteration targeting it) |
|---|---|
| retrieval_miss | top_k +3 → LLM query expansion → favour BM25 (α −0.2) → smaller chunks (re-index) |
| wrong_refusal | lower gate → patch refusal rules → lower gate again |
| hallucination | raise gate (capped) → patch grounding rules → patch refusal rules |
| prompt_defect | patch grounding rules → strengthen output format (+ worked example) → patch style |

**Relative paths in definitions.** A run folder (definition + documents + index) can be copied to
another machine and loaded by the runner; a missing index is rebuilt from the documents.

**Offline fallbacks, disclosed.** If Sentence-Transformers can't load, a deterministic hashing
embedder is used; if Chroma is unavailable, a numpy store. Both are written into the definition and
flagged in the report's caveats.

**Storage.** JSON per artifact (reviewable, committable), SQLite only as a run index.

## Why these libraries and not more

No LangChain/LlamaIndex: the orchestration is the assignment, and owning it keeps every behaviour
explainable. HTTP to Ollama uses the standard library (two POST endpoints don't justify a client
library). BM25 is 40 lines. The dependency list is the stack the brief recommended plus
`python-multipart` for FastAPI uploads.
