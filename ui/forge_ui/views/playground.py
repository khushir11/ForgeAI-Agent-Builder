"""Agent Playground: chat with any generated agent through the same runner used for evaluation."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from .. import state
from ..components import badge, esc, md
from ..icons import icon
from ._common import header, need_run, note

ss = st.session_state


@st.cache_resource(show_spinner="Loading agent…")
def load_runner(path: str, mtime: float):
    from forgeai.llm import make_llm
    from forgeai.runner import AgentRunner

    return AgentRunner.from_file(path, make_llm())


def _meta_html(m: dict) -> str:
    parts = []
    if m.get("refused"):
        parts.append(badge("Refused by retrieval gate" if m.get("gated") else "Refused", "warn", "ban"))
    for t in m.get("tools", []):
        parts.append(badge(f"tool: {t}", "info", "wrench"))
    for c in m.get("citations", []):
        parts.append(f'<span class="f-cite">{icon("file", 12)}{esc(c)}</span>')
    if not parts and m.get("meta"):  # entries written by the previous dashboard version
        return f'<div class="sub" style="color:var(--faint);font-size:.8rem">{esc(m["meta"])}</div>'
    return f'<div style="margin-top:.45rem;display:flex;flex-wrap:wrap;gap:.3rem;align-items:center">{"".join(parts)}</div>' if parts else ""


def render() -> None:
    header("Agent playground", "Chat with a generated agent. Answers go through the same runner, retrieval gate and output "
           "contract that were evaluated.")
    agents = [s for s in state.all_summaries() if s["has_agent"]]
    if not agents and not need_run():
        return
    if not agents:
        st.info("No generated agents yet. Generate one on Agent Configuration first.")
        return

    paths = [a["run_dir"] for a in agents]
    labels = {a["run_dir"]: state.run_label(a) for a in agents}
    cur = str(Path(ss.run_dir)) if ss.run_dir else None
    c1, c2, c3 = st.columns([2.4, 2, 1], vertical_alignment="bottom")
    pick = c1.selectbox("Agent", paths, index=paths.index(cur) if cur in paths else 0, format_func=lambda p: labels[p])
    if pick != cur:
        state.open_run(pick)
        st.rerun()
    c3.button("Clear conversation", icon=":material/delete_sweep:", disabled=not ss.chat, width="stretch",
              on_click=lambda: ss.update(chat=[]))

    defn = Path(ss.run_dir) / "agent_definition.json"
    try:
        runner = load_runner(str(defn), defn.stat().st_mtime)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load this agent: {type(exc).__name__}: {exc}")
        return
    d = runner.defn
    with c2:
        md(f'<div style="display:flex;flex-wrap:wrap;gap:.35rem;padding-bottom:.55rem">{badge(f"v{d.version}", "info")}'
           f'{badge(f"top-k {d.retrieval.top_k}", "neutral")}{badge(f"gate {d.retrieval.refusal_threshold}", "neutral")}'
           f'{badge("tools: " + (", ".join(t.name for t in d.tools) or "none"), "neutral", "wrench")}</div>')

    box = st.container(border=True, height=520)
    with box:
        if not ss.chat:
            _empty(d)
        for m in ss.chat:
            with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/smart_toy:"):
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    md(_meta_html(m))
                    if m.get("retrieved"):
                        with st.expander("Retrieved context"):
                            for h in m["retrieved"]:
                                st.caption(f"{h.get('source')} (score {h.get('score', 0):.3f})")
                                st.text(h.get("text", "")[:600])

    q = st.chat_input(f"Ask {d.name}…")
    q = q or ss.pop("_pending_q", None)
    if q:
        ss.chat.append({"role": "user", "content": q})
        with box:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(q)
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                try:
                    with st.spinner("Retrieving context and answering…"):
                        r = runner.ask(q, [{"role": m["role"], "content": m["content"]} for m in ss.chat[:-1]])
                    meta = ("🚫 refused" + (" by retrieval gate" if r.gated else "") if r.refused else "") + \
                           (f" · sources: {', '.join(r.citations)}" if r.citations else "") + \
                           (f" · tools: {', '.join(t['tool'] for t in r.tool_calls)}" if r.tool_calls else "")
                    entry = {"role": "assistant", "content": r.answer, "meta": meta, "citations": r.citations,
                             "refused": r.refused, "gated": r.gated, "tools": [t["tool"] for t in r.tool_calls],
                             "retrieved": r.retrieved}
                    st.markdown(r.answer)
                    md(_meta_html(entry))
                    ss.chat.append(entry)
                except Exception as exc:  # noqa: BLE001
                    ss.chat.pop()
                    st.error(f"{type(exc).__name__}: {exc}")
        if ss.chat and ss.chat[-1]["role"] == "assistant":
            st.rerun()  # redraw without the empty-state suggestions


def _empty(d) -> None:
    md(f'<div style="text-align:center;padding:2.2rem 1rem 1rem"><div class="f-empty" style="border:none;background:none;padding:0">'
       f'<div class="ic">{icon("bot", 20)}</div><h4>{esc(d.name)}</h4><p>{esc(d.description)}</p></div></div>')
    cases = state.art("04_eval_set.json") or []
    picks, seen = [], set()
    for c in cases:  # one real question per case type from the run's own eval set
        if c["type"] not in seen:
            seen.add(c["type"])
            picks.append(c["question"])
    if picks:
        note('<div style="text-align:center">Try a question from this agent\'s eval set</div>')
        cols = st.columns(min(2, len(picks)))
        for i, qtext in enumerate(picks[:4]):
            cols[i % len(cols)].button(qtext, key=f"sugg_{i}", width="stretch", on_click=lambda t=qtext: ss.update(_pending_q=t))
