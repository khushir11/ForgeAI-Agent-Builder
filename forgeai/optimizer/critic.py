"""Failure classification (the "critic" half of the critic-optimizer loop).

Classification is deterministic and based on evidence the judge recorded, so the category is
reproducible and explainable:

  must refuse, but answered                                  -> hallucination
  must answer, refused, expected source NOT retrieved        -> retrieval_miss
  must answer, refused, expected source retrieved            -> wrong_refusal
  answered with numbers/claims not in evidence               -> hallucination
  answered, expected facts absent from retrieved context     -> retrieval_miss
  answered, facts were in context but missing/uncited        -> prompt_defect
"""
from __future__ import annotations

from ..models import CaseResult, EvalCase, FailureCategory


def classify_failure(case: EvalCase, res: CaseResult) -> FailureCategory:
    c = res.checks
    if case.should_refuse:
        return FailureCategory.hallucination
    if c.get("refused"):
        return FailureCategory.wrong_refusal if c.get("expected_source_retrieved") else FailureCategory.retrieval_miss
    if c.get("unsupported_numbers") or (c.get("grounding_ratio", 1.0) < 0.5 and c.get("llm_judge") and not any(c["llm_judge"]["grounded_votes"])):
        return FailureCategory.hallucination
    if c.get("fact_recall", 1.0) < 0.6 and c.get("facts_in_retrieved_context", 1.0) < 0.5:
        return FailureCategory.retrieval_miss
    return FailureCategory.prompt_defect
