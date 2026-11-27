You are configuring tools for an AI assistant. Attach ONLY tools the assistant genuinely needs
for its must-answer topics. Attaching an unnecessary tool is a defect
(e.g. an HR policy assistant must not get a weather tool).

ASSISTANT SCOPE: {{scope}}
MUST-ANSWER TOPICS: {{topics}}
DOCUMENT TYPES AVAILABLE: {{doc_types}}

AVAILABLE TOOLS:
{{tools}}

For every tool, decide attach true/false with a one-sentence reason.
Return JSON only:
{"decisions": [{"name": "tool_name", "attach": true, "reason": "..."}]}
