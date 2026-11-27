"""Reusable UI building blocks. Views compose these; none of them touch the backend."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Iterable, Optional

import streamlit as st

from .data import pct
from .icons import icon

esc = html.escape


def md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def page_header(title: str, desc: str = "", crumb: Optional[str] = None) -> None:
    c = f'<div class="f-crumb">{crumb}</div>' if crumb else ""
    p = f"<p>{esc(desc)}</p>" if desc else ""
    md(f'<div class="f-ph">{c}<h1>{esc(title)}</h1>{p}</div>')


def section(title: str, ic: str = "", hint: str = "") -> None:
    h = f'<span class="hint">{esc(hint)}</span>' if hint else ""
    md(f'<div class="f-sec">{icon(ic) if ic else ""}{esc(title)}{h}</div>')


def badge(text: str, kind: str = "neutral", ic: Optional[str] = None) -> str:
    return f'<span class="f-badge {kind}">{icon(ic, 12) if ic else ""}{esc(text)}</span>'


VERDICT = {"supported": ("Supported", "ok", "check"), "partial": ("Partial", "warn", "minus"),
           "unsupported": ("Unsupported", "bad", "x")}
STAGE_KIND = {"done": "ok", "failed": "bad", "partial": "neutral"}


def stage_badge(stage: str, label: str) -> str:
    kind = STAGE_KIND.get(stage, "info")
    ic = {"ok": "check", "bad": "x"}.get(kind, "clock" if kind == "info" else None)
    return badge(label, kind, ic)


def stat(label: str, value: str, ic: str = "", foot: str = "") -> str:
    return (f'<div class="f-stat"><div class="top"><span>{esc(label)}</span>{icon(ic, 15) if ic else ""}</div>'
            f'<div class="val">{value}</div><div class="foot">{foot}</div></div>')


def stat_row(items: list[str]) -> None:
    cols = st.columns(len(items))
    for c, h in zip(cols, items):
        with c:
            md(h)


def card(title: str, body: str, ic: str = "", extra: str = "") -> str:
    head = f'<h4>{icon(ic, 15) if ic else ""}{esc(title)}{extra}</h4>' if title else ""
    return f'<div class="f-card">{head}{body}</div>'


def chips(items: Iterable[str], empty: str = "None") -> str:
    items = [i for i in items if i]
    if not items:
        return f'<span class="sub">{esc(empty)}</span>'
    return '<div class="f-chips">' + "".join(f'<span class="f-chip">{esc(i)}</span>' for i in items) + "</div>"


def item_list(rows: list[tuple[str, str, str, str]], empty: str = "Nothing here yet.") -> str:
    """rows: (icon_html, title, detail, meta_right)."""
    if not rows:
        return f'<span class="sub">{esc(empty)}</span>'
    li = "".join(f'<li>{ic}<div class="grow"><div>{t}</div>{f"<div class=d>{d}</div>" if d else ""}</div>'
                 f'{f"<span class=m>{m}</span>" if m else ""}</li>' for ic, t, d, m in rows)
    return f'<ul class="f-list">{li}</ul>'


def kv(pairs: list[tuple[str, str]]) -> str:
    return '<div class="f-kv">' + "".join(f'<div class="k">{esc(k)}</div><div class="v">{v}</div>' for k, v in pairs) + "</div>"


def empty_state(title: str, desc: str, ic: str = "inbox") -> None:
    md(f'<div class="f-empty"><div class="ic">{icon(ic, 20)}</div><h4>{esc(title)}</h4><p>{esc(desc)}</p></div>')


def delta(before: Optional[float], after: Optional[float]) -> str:
    if before is None or after is None:
        return '<span class="f-delta flat">—</span>'
    d = after - before
    cls = "up" if d > 1e-9 else "down" if d < -1e-9 else "flat"
    return f'<span class="f-delta {cls}">{d * 100:+.1f} pts</span>'


def trajectory(steps: list[dict]) -> None:
    """The score path baseline → iterations → final. steps: {label, score, meta, reverted}."""
    cells = []
    for s in steps:
        w = max(0.0, min(1.0, s["score"] or 0)) * 100
        cells.append(f'<div class="step{" rev" if s.get("reverted") else ""}"><div class="lbl">{esc(s["label"])}</div>'
                     f'<div class="num">{pct(s["score"])}</div><div class="meta">{s.get("meta", "")}</div>'
                     f'<div class="bar"><i style="width:{w:.1f}%"></i></div></div>')
    md(f'<div class="f-traj">{"".join(cells)}</div>')


def file_row(name: str, right: str = "", status_html: str = "") -> str:
    ext = Path(name).suffix.lstrip(".").upper()[:4] or "FILE"
    return (f'<div class="f-file"><span class="ext">{esc(ext)}</span><span class="nm">{esc(name)}</span>'
            f'{status_html}<span class="sz">{right}</span></div>')


def steps(labels: list[str], current: int) -> None:
    parts = []
    for i, lb in enumerate(labels):
        cls = "done" if i < current else "cur" if i == current else ""
        mark = icon("check", 11) if i < current else str(i + 1)
        parts.append(f'<span class="s {cls}"><b>{mark}</b>{esc(lb)}</span>')
    md(f'<div class="f-steps">{"".join(parts)}</div>')


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def guarded(fn, msg: str):
    """Run a backend call with a spinner; show failures inline instead of a stack trace."""
    try:
        with st.spinner(msg):
            return fn()
    except Exception as exc:  # noqa: BLE001
        st.error(f"{type(exc).__name__}: {exc}")
        return None


def download(run_dir: Optional[str], label: str, name: str, icon_name: str = ":material/download:", key: str = "") -> None:
    p = Path(run_dir) / name if run_dir else None
    if p and p.is_file():
        mime = "application/json" if p.suffix == ".json" else "text/markdown"
        st.download_button(label, p.read_bytes(), file_name=p.name, mime=mime, key=key or f"dl_{name}", icon=icon_name)
