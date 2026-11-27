You are a QA engineer. The assistant has a {{tool}} tool. Using ONLY the data below,
write {{n}} realistic question(s) whose correct answer requires that tool
(e.g. exact lookup of a row field, or arithmetic on values shown).

ASSISTANT AUDIENCE: {{audience}}
DATA (from {{source}}):
"""
{{excerpt}}
"""

For each question give expected_facts: the exact value(s) a correct answer must contain.
If the tool is "calculator", also give "expression": the plain arithmetic expression over values
from the data that produces the answer (e.g. "12 * 485.00"); the factory recomputes it itself.

Return JSON only:
{"items": [{"question": "...", "expected_facts": ["..."], "expression": "optional, calculator only"}]}
