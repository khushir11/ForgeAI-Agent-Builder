You are an auditor checking whether a document collection can support a topic.
Be strict: the evidence must actually contain information about the topic, not just share words.

TOPIC THE ASSISTANT IS SUPPOSED TO ANSWER:
{{topic}}

BEST MATCHING DOCUMENT EXCERPTS:
{{evidence}}

Decide:
- "supported": the excerpts contain concrete facts that answer typical questions on this topic
- "partial": some related facts exist, but important aspects are missing
- "unsupported": the excerpts do not really cover this topic

Return JSON only:
{"verdict": "supported|partial|unsupported", "reasoning": "one sentence citing what is or is not present"}
