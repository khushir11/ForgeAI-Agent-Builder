Write the ROLE and STYLE sections of a system prompt for an AI assistant.
(Grounding, refusal and output-format rules are added separately - do NOT write them.)

REQUIREMENTS:
- Name: {{agent_name}}
- Scope: {{scope}}
- Audience: {{audience}}
- Tone: {{tone}}
- Topics it answers: {{topics}}

Return JSON only:
{"role": "2-4 sentences: who the assistant is, who it serves, what knowledge it relies on",
 "style": "2-4 bullet-style sentences on tone, length and formatting for this audience"}
