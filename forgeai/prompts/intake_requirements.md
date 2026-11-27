You are writing the requirements document for an AI assistant that a factory will build.
Use the brief, the clarifying answers and the documents. Be specific and conservative.

BRIEF:
{{brief}}

CLARIFYING Q&A:
{{qa}}

DOCUMENTS (name, type, size, first lines):
{{documents}}

DOCUMENT TOPIC OUTLINE (headings / sample lines found in the documents):
{{outline}}

Write:
- agent_name: short snake_case name, e.g. "hr_policy_assistant"
- scope: 1-3 sentences on what the assistant does and its knowledge source
- audience: who will use it
- tone: e.g. "professional, concise, friendly"
- must_answer_topics: 4-10 concrete topics users will ask about that the assistant MUST handle.
  Include topics the requester explicitly asked for, even if you are not sure the documents cover them
  (a later stage checks coverage). Each topic is a short noun phrase.
- must_refuse_topics: 3-8 topics the assistant must decline (out of scope, legal/medical advice,
  personal data about named people, anything not in the documents, etc.)
- assumptions: any assumption you had to make

Return JSON only with exactly these keys:
{"agent_name": "...", "scope": "...", "audience": "...", "tone": "...",
 "must_answer_topics": ["..."], "must_refuse_topics": ["..."], "assumptions": ["..."]}
