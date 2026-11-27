# Test results

Actual output of `pytest -v` in the development sandbox (Python 3.13.18, 2026-11-26).

All tests run offline: LLM calls go to `tests/fake_llm.py` (a rule-based test double) or to `tests/mock_ollama.py` (a mock Ollama HTTP server answering with that double); embeddings use the offline hashing backend. These tests verify orchestration, guardrails and artifact contracts, **not** answer quality with a real model.

```
tests/test_factory_modules.py::test_extract_json_handles_fences_prose_and_trailing_commas PASSED [  2%]
tests/test_factory_modules.py::test_complete_json_repairs_once_then_raises PASSED [  4%]
tests/test_factory_modules.py::test_ollama_client_against_mock_server PASSED [  6%]
tests/test_factory_modules.py::test_budget_enforced PASSED               [  8%]
tests/test_factory_modules.py::test_intake_caps_questions_and_records_assumptions PASSED [ 10%]
tests/test_factory_modules.py::test_intake_rejects_empty_brief_and_unreadable_docs PASSED [ 12%]
tests/test_factory_modules.py::test_groundability_flags_unsupported_topic PASSED [ 14%]
tests/test_factory_modules.py::test_tool_selection_only_attaches_needed_tools PASSED [ 16%]
tests/test_factory_modules.py::test_refuse_topics_do_not_attach_tools PASSED [ 18%]
tests/test_factory_modules.py::test_generated_definition_is_complete PASSED [ 20%]
tests/test_factory_modules.py::test_runner_loads_definition_from_file_with_relative_paths PASSED [ 22%]
tests/test_factory_modules.py::test_runner_rebuilds_missing_index PASSED [ 25%]
tests/test_factory_modules.py::test_runner_executes_attached_tool_and_rejects_unattached PASSED [ 27%]
tests/test_factory_modules.py::test_eval_generator_makes_20_plus_validated_cases PASSED [ 29%]
tests/test_factory_modules.py::test_eval_generator_rejects_hallucinated_facts PASSED [ 31%]
tests/test_factory_modules.py::test_calculator_eval_truth_is_recomputed PASSED [ 33%]
tests/test_factory_modules.py::test_judge_correct_answer_passes_wrong_number_fails PASSED [ 35%]
tests/test_factory_modules.py::test_judge_refusal_logic PASSED           [ 37%]
tests/test_factory_modules.py::test_judge_verbosity_does_not_buy_points PASSED [ 39%]
tests/test_factory_modules.py::test_judge_position_bias_guard_falls_back_to_deterministic PASSED [ 41%]
tests/test_factory_modules.py::test_judge_needs_citation PASSED          [ 43%]
tests/test_factory_modules.py::test_unsupported_numbers_helper PASSED    [ 45%]
tests/test_factory_modules.py::test_critic_classifies_all_four_categories PASSED [ 47%]
tests/test_factory_modules.py::test_optimizer_stops_after_three_iterations_and_logs PASSED [ 50%]
tests/test_factory_modules.py::test_optimizer_reverts_change_that_hurts PASSED [ 52%]
tests/test_factory_modules.py::test_optimizer_stops_when_no_failures PASSED [ 54%]
tests/test_ingestion_retrieval_tools.py::test_each_format_extracts_text[hr_policy/docs/leave_policy.pdf-pdf-18 days of earned leave] PASSED [ 56%]
tests/test_ingestion_retrieval_tools.py::test_each_format_extracts_text[hr_policy/docs/employee_handbook.docx-docx-notice period] PASSED [ 58%]
tests/test_ingestion_retrieval_tools.py::test_each_format_extracts_text[unseen_port_ops/docs/crane_operations_sop.txt-txt-20 m/s] PASSED [ 60%]
tests/test_ingestion_retrieval_tools.py::test_each_format_extracts_text[ship_spares/docs/spare_parts_catalogue.csv-csv-NMP-1104] PASSED [ 62%]
tests/test_ingestion_retrieval_tools.py::test_csv_keeps_rows_and_columns PASSED [ 64%]
tests/test_ingestion_retrieval_tools.py::test_bad_files_are_reported_not_raised PASSED [ 66%]
tests/test_ingestion_retrieval_tools.py::test_missing_folder_raises PASSED [ 68%]
tests/test_ingestion_retrieval_tools.py::test_chunking_ids_deterministic_and_csv_row_cards PASSED [ 70%]
tests/test_ingestion_retrieval_tools.py::test_hashing_embedder_is_deterministic_and_normalised PASSED [ 72%]
tests/test_ingestion_retrieval_tools.py::test_bm25_prefers_exact_identifier PASSED [ 75%]
tests/test_ingestion_retrieval_tools.py::test_kb_retrieves_right_document_and_rejects_off_domain PASSED [ 77%]
tests/test_ingestion_retrieval_tools.py::test_kb_persists_and_reloads PASSED [ 79%]
tests/test_ingestion_retrieval_tools.py::test_calculator_is_safe_and_correct PASSED [ 81%]
tests/test_ingestion_retrieval_tools.py::test_csv_lookup_finds_row PASSED [ 83%]
tests/test_ingestion_retrieval_tools.py::test_tool_errors_are_returned_not_raised PASSED [ 85%]
tests/test_ingestion_retrieval_tools.py::test_current_date_tool PASSED   [ 87%]
tests/test_integration.py::test_full_factory_hr PASSED                   [ 89%]
tests/test_integration.py::test_full_factory_ship_spares_gets_csv_and_calculator PASSED [ 91%]
tests/test_integration.py::test_unseen_brief_runs_without_code_changes PASSED [ 93%]
tests/test_integration.py::test_cli_build_and_chat_via_mock_ollama PASSED [ 95%]
tests/test_integration.py::test_api_upload_validation_and_listing PASSED [ 97%]
tests/test_ui.py::test_step_by_step_run_in_dashboard PASSED              [100%]
============================== 48 passed in 6.91s ==============================
```

## Mapping to the validation checklist

| Checklist item | Test(s) |
|---|---|
| 1. Each module independently | `test_factory_modules.py` (intake, groundability, generator, runner, eval gen, judge, critic, optimizer) |
| 2. PDF, DOCX, TXT, CSV ingestion | `test_each_format_extracts_text[*]`, `test_bad_files_are_reported_not_raised` (also MD, empty, corrupt, unsupported) |
| 3. Unsupported-topic detection | `test_groundability_flags_unsupported_topic`, integration tests assert gaps |
| 4. Automatic eval generation | `test_eval_generator_makes_20_plus_validated_cases`, `..._rejects_hallucinated_facts`, `test_calculator_eval_truth_is_recomputed` |
| 5. ≥20 cases | same + all three integration runs |
| 6. Judge on correct and incorrect answers | `test_judge_*` (correct, wrong number, refusal logic, verbosity, position bias, citation) |
| 7. All four failure categories | `test_critic_classifies_all_four_categories` |
| 8. Optimization stops after 3 iterations | `test_optimizer_stops_after_three_iterations_and_logs` (+ revert, no-failure stop) |
| 9. Only relevant tools | `test_tool_selection_only_attaches_needed_tools`, `test_refuse_topics_do_not_attach_tools` |
| 10. Generic runner loads generated agents | `test_runner_loads_definition_from_file_with_relative_paths`, `test_runner_rebuilds_missing_index`, unseen integration test |
| 11. Both demonstrations | `test_full_factory_hr`, `test_full_factory_ship_spares_gets_csv_and_calculator` (test double) — real-model runs: `scripts/run_demos.py` |
| 12. Unseen brief and documents | `test_unseen_brief_runs_without_code_changes` |
| CLI / Ollama provider | `test_cli_build_and_chat_via_mock_ollama`, `test_ollama_client_against_mock_server` |
| API / UI | `test_api_upload_validation_and_listing`, `test_step_by_step_run_in_dashboard` |

## Also checked manually

- `uvicorn api.main:app` boots; `/health` reports Ollama unreachable clearly; `/runs` responds.
- `streamlit run ui/app.py` boots (HTTP 200); all 11 pages render with and without a selected run.
- `python -m forgeai check` reports LLM, embedding and ChromaDB status.
