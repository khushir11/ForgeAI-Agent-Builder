You are improving ONE section of an AI assistant's system prompt. Do not rewrite anything else.

SECTION NAME: {{section}}
CURRENT SECTION TEXT:
"""
{{current}}
"""

FAILED TEST CASES (question / what the assistant did / why it failed):
{{failures}}

Write an improved version of this section that would fix these failures without breaking
correct behaviour. Keep it concise (under 120 words). Add concrete rules, not vague advice.
Do not reference the specific test questions.

Return JSON only:
{"new_text": "...", "rationale": "one sentence"}
