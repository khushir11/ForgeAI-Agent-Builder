You are a QA engineer writing test questions for an AI assistant, using ONLY the excerpt below.

ASSISTANT AUDIENCE: {{audience}}
SOURCE DOCUMENT: {{source}}
EXCERPT:
"""
{{excerpt}}
"""

Write {{n}} realistic question(s) a user from the audience would ask that this excerpt answers.
For each, list 1-3 expected_facts: short, specific facts (numbers, names, durations, conditions)
copied as closely as possible from the excerpt, which a correct answer must contain.
Do not ask about anything the excerpt does not state. Do not mention "the excerpt" or "the document" in the question.

Return JSON only:
{"items": [{"question": "...", "expected_facts": ["...", "..."]}]}
