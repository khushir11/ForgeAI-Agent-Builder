# Implementation log

A chronological record of the technical decisions and the problems found while building ForgeAI —
written so the author can explain and defend each choice.

## 1. Reading the assignment

- The deliverable is the *factory*, judged on an **unseen brief run unattended**. So: no demo-specific
  code paths, every threshold derived from data, and an unattended intake mode.
- "A factory that explains its 78 % is hired" ⇒ the report is built only from artifacts, and caveats
  are detected automatically.
- "Distrust your own pipeline" ⇒ every LLM step has a deterministic check (table in ARCHITECTURE.md).

## 2. Environment constraint

The development sandbox could not reach Ollama's model registry or Hugging Face. Decisions:
- Build a provider abstraction with Ollama as default and any OpenAI-compatible server as alternative.
- Build an **offline embedding fallback** (feature-hashing) so the factory degrades instead of crashing
  when a model can't download — useful at a review on an unknown network too.
- Verify orchestration with a **rule-based LLM test double** and a **mock Ollama HTTP server**, and do
  **not** commit demo results produced by the test double. Real demo runs are one command.

## 3. Decisions and the reasoning behind them

| Decision | Alternatives considered | Why |
|---|---|---|
| Pydantic models for every artifact | dicts | malformed LLM output fails at the stage boundary, not three stages later |
| `complete_json` with one repair turn | retries with same prompt; grammar-constrained decoding | the validation error is the most useful feedback for the model; Ollama `format: json` already constrains syntax |
| Prompts as `.md` files with `{{var}}` | f-strings in code | the assignment requires committed generation prompts; `{{}}` avoids escaping JSON braces |
| Hybrid BM25 + dense | dense only | identifiers (part numbers, section numbers) |
| Absolute BM25 normalisation | min-max per query | needed for a meaningful refusal gate |
| Calibrated gate (off-domain probes vs corpus probes) | fixed 0.3 | cosine ranges differ ~3× between MiniLM and the hashing fallback |
| PDF line reflow + blank line before headings | raw PyMuPDF text | test caught "10 days of" / "paid sick leave" split across chunks |
| Chunk size from paragraph statistics | fixed size | short policy clauses vs long manual paragraphs |
| CSV rows as individual chunks + `csv_lookup` tool | CSV as prose | price and part number must stay together; exact lookups beat retrieval |
| Tools chosen before groundability | after | "check the weather" would otherwise be flagged a documentation gap |
| Tool rule: requirements + signals + LLM vote | LLM only | small models attach "useful" tools (weather to HR) — the test double does this on purpose |
| Signals not counted in must-refuse topics | count everywhere | "must refuse weather questions" must not attach a weather tool |
| Generated persona, templated guardrails | fully generated prompt | a 7B model forgets "refuse if not in context"; a template doesn't |
| Eval facts verified in the source chunk | trust generator | the eval generator is an LLM and can invent facts (tested with a "Liar" double) |
| Calculator ground truth recomputed | trust LLM arithmetic | tested with a double that claims 3×10=31 |
| Ambiguous cases accept a clarifying question | require an answer | asking "which leave type?" is correct behaviour for a vague question |
| Judge: per-fact binary, 2 orders, truncation, deterministic veto | holistic 1–10 score | addresses position, verbosity and self-preference bias explicitly |
| Skip LLM judge when deterministic check is conclusive | always call | halves judge cost; can't change a verbatim match with verified numbers |
| Citation required to pass | score-only | the output contract requires it; it becomes a prompt_defect the optimizer can fix |
| Deterministic failure classification | LLM classifier | reproducible and explainable; the evidence is already recorded |
| Fix ladders, one change per iteration | apply many fixes at once | attribution: the log can say which change moved which cases |
| Keep only if score strictly improves | keep if not worse | Occam: an unhelpful prompt rule is complexity with no evidence of value |
| Critic may only append to guardrail sections | free rewrite | prevents the optimizer from deleting the refusal rules to "fix" wrong refusals |
| Early stop after 2 non-improving iterations; token budget | always 3 | budget-enforcement stretch goal |
| Human checkpoint reselects tools if topics change | keep tools | edited requirements can change tool needs |
| Relative paths in the agent definition | absolute | committed demo runs must load on the reviewer's machine |
| Streamlit renders from on-disk artifacts | in-memory state | one rendering path for live, background and committed runs |
| FastAPI runs factory in a background thread | synchronous | runs take minutes on a local model |
| urllib for Ollama, bypassing proxies for localhost | requests/httpx | two endpoints; corporate proxies break localhost calls |

## 4. Problems found by testing (and fixes)

1. **Chunks split mid-sentence in PDFs** → PDF reflow; headings kept with their body.
2. **PDF chunk size too large** (no blank lines ⇒ "one paragraph per page") → sentence-block fallback
   in `choose_chunking`.
3. **Multi-document cases = 0 on small corpora** — all chunks were "used" by answerable cases → allow
   reusing a partner chunk.
4. **ZeroDivisionError when no tools attached** in eval-generation retry rounds → tool budget only
   grows when tool cases are possible.
5. **Weather-related document topics ("wind limits") were credited to the weather tool** → tools
   only rescue topics the documents don't support.
6. **Dashboard progress went backwards** during optimisation → separate progress bands per iteration.
7. **`.env` inline comments leaked into values** → loader strips ` #…`.

## 5. What I'd do next

- Run the demos on real models, inspect `04_eval_rejected.json` and the remaining failures, and tune
  prompts/thresholds where the deterministic checks disagree with human judgement.
- Hold out ~30 % of eval cases from fix selection to report an unbiased final score.
- Prompt tournament (stretch): 2–3 persona variants scored on a subset at generation time.
- Factory-vs-human baseline (stretch) for one demo.
