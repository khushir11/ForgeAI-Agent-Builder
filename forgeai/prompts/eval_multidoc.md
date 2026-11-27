You are a QA engineer. Write ONE question whose complete answer needs facts from BOTH excerpts below
(they come from two different documents). The question must sound natural for the audience.

ASSISTANT AUDIENCE: {{audience}}

EXCERPT A (from {{source_a}}):
"""
{{excerpt_a}}
"""

EXCERPT B (from {{source_b}}):
"""
{{excerpt_b}}
"""

List expected_facts: at least one short fact copied from A and at least one from B.
If the two excerpts cannot be combined into one sensible question, return {"items": []}.

Return JSON only:
{"items": [{"question": "...", "facts_from_a": ["..."], "facts_from_b": ["..."]}]}
