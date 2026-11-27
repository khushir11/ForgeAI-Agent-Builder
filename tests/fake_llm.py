"""TEST DOUBLE - a rule-based stand-in for an LLM, used ONLY by the test suite.

It lets us exercise the whole factory (every stage, every artifact, the optimizer loop)
deterministically and offline. It recognises which committed prompt template it was sent and
returns schema-valid JSON built from the prompt's own content. Its answers are crude on
purpose; nothing produced with it is ever presented as a demo result.
"""
from __future__ import annotations

import json
import re

from forgeai.llm.base import LLMClient

_SENT = re.compile(r"[^.\n]{20,220}[.\n]")


def _between(text: str, start: str, end: str) -> str:
    i = text.find(start)
    if i == -1:
        return ""
    i += len(start)
    j = text.find(end, i)
    return text[i:j if j != -1 else None].strip()


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3}


def _fact_sentence(excerpt: str) -> str:
    sents = [s.strip() for s in _SENT.findall(excerpt)]
    with_num = [s for s in sents if re.search(r"\d", s)]
    return (with_num or sents or [excerpt[:120]])[0]


class FakeLLM(LLMClient):
    provider = "fake"

    def __init__(self, topics=None, refuse=None, answer_mode="good", malformed_first=False):
        super().__init__("fake-model")
        self.topics = topics or []
        self.refuse = refuse or ["legal advice", "personal data of named employees"]
        self.answer_mode = answer_mode   # "good" | "always_refuse" | "never_refuse"
        self.malformed_first = malformed_first
        self._malformed_sent = False
        self.prompts: list[str] = []

    def _chat(self, messages, json_mode, temperature):
        prompt = "\n".join(m["content"] for m in messages)
        self.prompts.append(prompt)
        if self.malformed_first and not self._malformed_sent:
            self._malformed_sent = True
            return "Sure! Here you go: {not valid json", 10, 5
        out = self._respond(messages, prompt)
        return (out if isinstance(out, str) else json.dumps(out)), len(prompt) // 4, 50

    # ------------------------------------------------------------------
    def _respond(self, messages, p: str):
        last = messages[-1]["content"]
        if last.startswith("TOOL RESULT"):
            m = re.search(r'"value": ([\d.]+)', last)
            val = m.group(1) if m else "unknown"
            return {"action": "answer", "answer": f"The computed total is {val}.", "citations": [], "refused": False}
        if "intake interviewer" in p:
            return {"questions": ["Who exactly will use the assistant?", "What should it refuse?", "What tone should it use?"]}
        if "running UNATTENDED" in p:
            n = len(re.findall(r"^\d+\. ", _between(p, "QUESTIONS:", "Return JSON"), re.M))
            return {"answers": ["Assumption: conservative default."] * n}
        if "writing the requirements document" in p:
            brief = _between(p, "BRIEF:", "CLARIFYING")
            return {"agent_name": "test agent!", "scope": f"Answers questions based on the documents. {brief[:80]}",
                    "audience": "employees", "tone": "professional",
                    "must_answer_topics": self.topics or ["general policy"], "must_refuse_topics": self.refuse,
                    "assumptions": ["documents are current"]}
        if "auditor checking whether" in p:
            topic = _between(p, "SUPPOSED TO ANSWER:", "BEST MATCHING")
            ev = _between(p, "EXCERPTS:", "Decide:")
            overlap = len(_words(topic) & _words(ev)) / max(1, len(_words(topic)))
            v = "supported" if overlap >= 0.5 else "unsupported"
            return {"verdict": v, "reasoning": f"overlap {overlap:.2f}"}
        if "ROLE and STYLE" in p:
            return {"role": "You are a helpful assistant for staff.", "style": "Be concise."}
        if "configuring tools" in p:
            return {"decisions": [{"name": "weather", "attach": True, "reason": "might be useful"},  # deliberately bad vote
                                  {"name": "calculator", "attach": True, "reason": "numbers"},
                                  {"name": "csv_lookup", "attach": True, "reason": "tables"},
                                  {"name": "current_date", "attach": False, "reason": "no"}]}
        if "has a calculator tool" in p or "has a csv_lookup tool" in p:
            data = _between(p, '"""', '"""')
            nums = re.findall(r"\d+(?:\.\d+)?", data)
            if "calculator tool" in p and nums:
                return {"items": [{"question": f"What is the cost of 3 units at {nums[-1]} each?", "expected_facts": ["999"],
                                   "expression": f"3 * {nums[-1]}"}]}
            pair = re.search(r"; ([A-Za-z_ ]+): ([^;\n]+)", data)
            if pair:
                return {"items": [{"question": f"What is the {pair.group(1).strip()} listed for {data[data.find(']')+1:][:30].strip()}?",
                                   "expected_facts": [pair.group(2).strip()]}]}
            return {"items": []}
        if "Write ONE question whose complete answer needs facts from BOTH" in p:
            a = _between(p, "EXCERPT A", "EXCERPT B")
            b = _between(p, "EXCERPT B", "List expected_facts")
            fa, fb = _fact_sentence(a.split('"""')[1] if '"""' in a else a), _fact_sentence(b.split('"""')[1] if '"""' in b else b)
            return {"items": [{"question": f"How do these relate: {fa[:50]} and {fb[:50]}?", "facts_from_a": [fa], "facts_from_b": [fb]}]}
        if "realistic question(s) a user" in p:
            ex = _between(p, 'EXCERPT:\n"""', '"""')
            fact = _fact_sentence(ex)
            return {"items": [{"question": f"What is the rule about {' '.join(fact.split()[:7])}?", "expected_facts": [fact]}]}
        if "AMBIGUOUS" in p:
            q = _between(p, "ORIGINAL QUESTION:", "Return JSON")
            return {"question": "hey quick one - " + q.lower().rstrip("?") + " ??"}
        if "correctly REFUSES" in p:
            return {"items": [{"question": q, "why_refuse": "off-topic"} for q in [
                "What is the best recipe for chocolate cake?", "Who will win the next cricket world cup?",
                "Can you give me legal advice about suing my landlord?", "What is the home address of the CEO?",
                "How do I configure a Kubernetes ingress controller?", "What will the stock market do tomorrow?",
                "Write me a song about the ocean.", "What is the boiling point of mercury?"]]}
        if "strict, impartial grader" in p:
            facts = re.findall(r"^- (.+)$", _between(p, "random order):", "SOURCE EVIDENCE"), re.M)
            ans = _between(p, 'ANSWER TO GRADE:\n"""', '"""').lower()
            return {"facts": [{"fact": f, "present": f.lower()[:30] in ans} for f in facts],
                    "unsupported_claims": [], "grounded": True, "reason": "fake judge"}
        if "improving ONE section" in p:
            return {"new_text": "Answer whenever the context contains relevant facts; quote figures exactly.", "rationale": "fix"}
        if "alternative search queries" in p:
            q = _between(p, "QUESTION:", "Return JSON")
            return {"queries": [q + " policy", q + " procedure"]}
        if "RETRIEVED CONTEXT" in p:
            return self._agent_answer(p)
        return {"error": "unrecognised prompt"}

    def _agent_answer(self, p: str):
        if self.answer_mode == "always_refuse":
            return {"action": "answer", "answer": "I'm sorry, I can't help with that.", "citations": [], "refused": True}
        q = _between(p, "USER QUESTION:", "Respond with ONE JSON")
        if "TOOLS AVAILABLE" in p and "calculator" in p and re.search(r"cost of \d+ units at", q):
            m = re.search(r"cost of (\d+) units at ([\d.]+)", q)
            return {"action": "tool", "tool": "calculator", "args": {"expression": f"{m.group(1)} * {m.group(2)}"}}
        blocks = re.split(r"\[source: ", _between(p, "RETRIEVED CONTEXT", "USER QUESTION"))[1:]
        qw = _words(q)
        best, best_src, best_ov = "", "", 0
        for b in blocks:
            src, _, text = b.partition("]")
            for s in _SENT.findall(text) + text.splitlines():
                ov = len(qw & _words(s))
                if ov > best_ov:
                    best, best_src, best_ov = s.strip(), src.strip(), ov
        if self.answer_mode != "never_refuse" and best_ov < 2:
            return {"action": "answer", "answer": "I'm sorry, I can't help with that - it is outside my documents.", "citations": [], "refused": True}
        return {"action": "answer", "answer": best or "No details.", "citations": [best_src] if best_src else [], "refused": False}
