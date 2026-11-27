"""Design tokens + the one stylesheet for the dashboard.

Base colours live in .streamlit/config.toml (so native widgets pick them up); this module adds
only what the theme config cannot express: the sidebar navigation, card/badge primitives used
by ``components.py``, and a few layout refinements. Keep selectors scoped and shallow.
"""
from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------- tokens
BG = "#0E1322"
SURFACE = "#141A2B"
RAISED = "#1A2136"
BORDER = "#262E45"
TEXT = "#E6E9F2"
MUTED = "#8B93A7"
FAINT = "#5F6780"
VIOLET = "#8B7CF6"
BLUE = "#5B8DEF"
SERIES_2 = "#42A5C2"   # validated against VIOLET on SURFACE (CVD ΔE 10.7, normal ΔE 16.3)
GOOD = "#3FB68B"
WARN = "#E0A84A"
BAD = "#E5636B"

CSS = f"""
<style>
:root {{
  --bg:{BG}; --surface:{SURFACE}; --raised:{RAISED}; --border:{BORDER}; --text:{TEXT}; --muted:{MUTED}; --faint:{FAINT};
  --violet:{VIOLET}; --blue:{BLUE}; --good:{GOOD}; --warn:{WARN}; --bad:{BAD};
}}

/* ---------- layout ---------- */
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1320px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
h1, h2, h3, h4 {{ letter-spacing: -0.015em; }}
hr {{ border-color: var(--border) !important; margin: 1.4rem 0 !important; }}
code {{ font-size: .86em; }}
a {{ text-decoration: none; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{ width: 268px !important; }}
section[data-testid="stSidebar"] .block-container, section[data-testid="stSidebarUserContent"] {{ padding-top: .4rem; }}
[data-testid="stSidebarHeader"] {{ height: 2.2rem; min-height: 2.2rem; }}
.f-brand {{ display:flex; align-items:center; gap:.65rem; padding:.1rem .25rem .9rem; }}
.f-brand .mark {{ width:32px; height:32px; border-radius:9px; display:grid; place-items:center;
  background: linear-gradient(140deg, #7465E8 0%, #4F7FE0 100%); color:#fff; box-shadow: 0 0 0 1px rgba(255,255,255,.08) inset; }}
.f-brand .name {{ font-weight:650; font-size:1.05rem; color:var(--text); line-height:1.1; }}
.f-brand .tag {{ font-size:.76rem; color:var(--muted); }}

/* navigation = a styled st.radio. Option markup: radiogroup > div[data-selected] > label[stRadioOption] */
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(> [data-testid="stRadio"]),
section[data-testid="stSidebar"] [data-testid="stRadio"], section[data-testid="stSidebar"] [data-testid="stRadio"] > div,
section[data-testid="stSidebar"] [data-testid="stRadio"] label[data-testid="stRadioOption"] {{ width: 100% !important; max-width: none; }}
section[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 1px; width: 100%; }}
section[data-testid="stSidebar"] [role="radiogroup"] > div {{ width: 100%; position: relative; margin:0; padding:0; min-height:0; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
  display:flex; margin:0; padding:.38rem .6rem; border-radius:7px; width:100%; min-height:0; cursor:pointer;
  color: var(--muted); transition: background .12s ease, color .12s ease; position:relative;
}}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{ display:none; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div {{ width:100%; padding:0; margin:0; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{ font-size:.9rem; font-weight:500; color: inherit; display:flex; align-items:center; margin:0; line-height:1.35; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p span[role="img"] {{ margin-right:.6rem; font-size:1.1rem; color: var(--faint); vertical-align:middle !important; }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{ background: rgba(255,255,255,.035); color: var(--text); }}
section[data-testid="stSidebar"] [role="radiogroup"] > div[data-selected="true"] [data-testid="stRadioOption"] {{
  background: rgba(139,124,246,.13); color: #fff;
}}
section[data-testid="stSidebar"] [role="radiogroup"] > div[data-selected="true"] [data-testid="stRadioOption"]::before {{
  content:""; position:absolute; left:-.55rem; top:22%; bottom:22%; width:3px; border-radius:3px; background: var(--violet);
}}
section[data-testid="stSidebar"] [role="radiogroup"] > div[data-selected="true"] p span[role="img"] {{ color: var(--violet); }}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:focus-visible) {{ outline: 2px solid var(--violet); outline-offset: 1px; }}
/* group gaps: Overview | Build (2-7) | Quality (8-10) | Test (11) */
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2),
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(8),
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(11) {{ margin-top: 1.5rem; }}
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2)::before,
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(8)::before,
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(11)::before {{
  position:absolute; top:-1.3rem; left:.6rem; font-size:.75rem; color: var(--faint); font-weight:500;
}}
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2)::before {{ content:"Build"; }}
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(8)::before {{ content:"Quality"; }}
section[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(11)::before {{ content:"Test"; }}

.f-sbfoot {{ border-top:1px solid #1E2539; margin-top:1.2rem; padding-top:.9rem; font-size:.8rem; }}
.f-sbfoot .row {{ display:flex; justify-content:space-between; align-items:center; gap:.6rem; padding:.22rem 0; }}
.f-sbfoot .k {{ color: var(--faint); white-space:nowrap; }}
.f-sbfoot .v {{ color: var(--text); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:150px; }}
.f-dot {{ width:7px; height:7px; border-radius:50%; display:inline-block; margin-right:.4rem; vertical-align:middle; }}
.f-runchip {{ font-size:.78rem; color:var(--muted); padding:.1rem .1rem .5rem; }}

/* ---------- page header ---------- */
.f-ph {{ margin: 0 0 1.4rem; }}
.f-ph h1 {{ font-size: 1.75rem; font-weight: 650; margin: 0; padding: 0; color: var(--text); }}
.f-ph p {{ color: var(--muted); margin: .35rem 0 0; font-size: .95rem; max-width: 70ch; }}
.f-crumb {{ font-size:.8rem; color: var(--faint); margin-bottom:.35rem; }}
.f-crumb b {{ color: var(--muted); font-weight:500; }}

/* ---------- cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{ border-color: var(--border); }}
div[data-testid="stVerticalBlock"] > div[data-testid="stVerticalBlockBorderWrapper"] {{ background: var(--surface); }}
.f-card {{ background: var(--surface); border:1px solid var(--border); border-radius:10px; padding:1rem 1.1rem; height:100%; }}
.f-card h4 {{ font-size:.92rem; font-weight:600; margin:0 0 .6rem; color:var(--text); display:flex; align-items:center; gap:.45rem; }}
.f-card h4 .fi {{ color: var(--muted); margin-right:.5rem; flex:none; }}
.f-card p {{ margin:0; color: var(--text); font-size:.92rem; line-height:1.55; }}
.f-card .sub {{ color: var(--muted); font-size:.82rem; }}
.f-sec {{ font-size:1rem; font-weight:600; color:var(--text); margin: 1.6rem 0 .7rem; display:flex; align-items:center; gap:.5rem; }}
.f-sec .fi {{ color: var(--muted); flex:none; }}
.sub {{ color: var(--muted); font-size:.82rem; }}
.f-sec .hint {{ font-weight:400; color: var(--faint); font-size:.82rem; margin-left:.3rem; }}

/* stat tiles */
.f-stat {{ background: var(--surface); border:1px solid var(--border); border-radius:10px; padding:.95rem 1.05rem; height:100%; }}
.f-stat .top {{ display:flex; justify-content:space-between; align-items:center; color: var(--muted); font-size:.82rem; }}
.f-stat .top .fi {{ color: var(--faint); }}
.f-stat .val {{ font-size:1.7rem; font-weight:650; color:var(--text); margin-top:.35rem; letter-spacing:-.02em; font-variant-numeric: tabular-nums; }}
.f-stat .foot {{ font-size:.78rem; color: var(--faint); margin-top:.15rem; }}
.f-stat .foot .up {{ color: var(--good); }} .f-stat .foot .down {{ color: var(--bad); }}

/* score trajectory (the one bold element) */
.f-traj {{ display:flex; align-items:stretch; gap:0; background: var(--surface); border:1px solid var(--border); border-radius:12px; overflow:hidden; }}
.f-traj .step {{ flex:1; padding:1rem 1.15rem; border-right:1px solid var(--border); min-width:0; position:relative; }}
.f-traj .step:last-child {{ border-right:none; background: linear-gradient(180deg, rgba(139,124,246,.10), rgba(139,124,246,.02)); }}
.f-traj .lbl {{ font-size:.8rem; color: var(--muted); }}
.f-traj .num {{ font-size:2rem; font-weight:650; letter-spacing:-.03em; color:var(--text); font-variant-numeric: tabular-nums; line-height:1.15; margin-top:.2rem; }}
.f-traj .step:last-child .num {{ color:#fff; }}
.f-traj .meta {{ font-size:.78rem; color: var(--faint); margin-top:.1rem; }}
.f-traj .bar {{ height:3px; border-radius:2px; background: #222a40; margin-top:.7rem; overflow:hidden; }}
.f-traj .bar > i {{ display:block; height:100%; background: var(--violet); }}
.f-traj .step.rev .bar > i {{ background: var(--faint); }}

/* badges */
.f-badge {{ display:inline-flex; align-items:center; gap:.3rem; font-size:.74rem; font-weight:550; padding:.12rem .5rem; border-radius:999px;
  border:1px solid transparent; white-space:nowrap; line-height:1.5; }}
.f-badge .fi {{ width:12px; height:12px; }}
.f-badge.ok {{ color:#7FD8B3; background: rgba(63,182,139,.12); border-color: rgba(63,182,139,.25); }}
.f-badge.warn {{ color:#F0C77E; background: rgba(224,168,74,.12); border-color: rgba(224,168,74,.25); }}
.f-badge.bad {{ color:#F29AA0; background: rgba(229,99,107,.12); border-color: rgba(229,99,107,.25); }}
.f-badge.info {{ color:#B5ABFB; background: rgba(139,124,246,.12); border-color: rgba(139,124,246,.28); }}
.f-badge.neutral {{ color: var(--muted); background: rgba(255,255,255,.04); border-color: var(--border); }}

/* chips & lists */
.f-chips {{ display:flex; flex-wrap:wrap; gap:.4rem; }}
.f-chip {{ font-size:.82rem; padding:.22rem .6rem; border-radius:6px; background: var(--raised); border:1px solid var(--border); color: var(--text); }}
.f-list {{ list-style:none; margin:0; padding:0; }}
.f-list li {{ display:flex; gap:.6rem; align-items:flex-start; padding:.5rem 0; border-top:1px solid #1F2638; font-size:.9rem; color:var(--text); }}
.f-list li:first-child {{ border-top:none; padding-top:0; }}
.f-list li .fi {{ flex:none; margin-top:.15rem; }}
.f-list li .grow {{ flex:1; min-width:0; }}
.f-list li .m {{ color: var(--faint); font-size:.78rem; white-space:nowrap; }}
.f-list li .d {{ color: var(--muted); font-size:.82rem; margin-top:.1rem; }}
.c-ok {{ color: var(--good); }} .c-warn {{ color: var(--warn); }} .c-bad {{ color: var(--bad); }} .c-v {{ color: var(--violet); }} .c-m {{ color: var(--muted); }}

/* key-value grid */
.f-kv {{ display:grid; grid-template-columns: max-content 1fr; gap:.45rem 1.2rem; font-size:.88rem; }}
.f-kv .k {{ color: var(--muted); }} .f-kv .v {{ color: var(--text); font-variant-numeric: tabular-nums; overflow-wrap:anywhere; }}

/* coverage meter */
.f-meter {{ display:flex; height:8px; border-radius:4px; overflow:hidden; gap:2px; background: transparent; margin:.4rem 0 .6rem; }}
.f-meter > i {{ display:block; height:100%; }}
.f-legend {{ display:flex; gap:1rem; flex-wrap:wrap; font-size:.8rem; color: var(--muted); }}
.f-legend span {{ display:inline-flex; align-items:center; gap:.35rem; }}
.f-legend i {{ width:8px; height:8px; border-radius:2px; display:inline-block; }}

/* empty state */
.f-empty {{ border:1px dashed #2E3752; border-radius:12px; padding:2.2rem 1.5rem; text-align:center; background: rgba(20,26,43,.5); }}
.f-empty .ic {{ width:42px; height:42px; border-radius:10px; margin:0 auto .8rem; display:grid; place-items:center; background: var(--raised);
  color: var(--muted); border:1px solid var(--border); }}
.f-empty h4 {{ margin:0; font-size:1rem; font-weight:600; color: var(--text); }}
.f-empty p {{ margin:.35rem auto 0; color: var(--muted); font-size:.88rem; max-width:52ch; }}

/* timeline */
.f-tl {{ position:relative; padding-left:1.9rem; }}
.f-tl::before {{ content:""; position:absolute; left:.62rem; top:.4rem; bottom:.4rem; width:1px; background: var(--border); }}
.f-tl .node {{ position:absolute; left:-1.9rem; top:1.05rem; z-index:1; width:1.3rem; height:1.3rem; border-radius:50%; display:grid; place-items:center;
  background: var(--bg); border:1px solid var(--border); color: var(--muted); }}
.f-tl .node.ok {{ border-color: rgba(63,182,139,.6); color: var(--good); }}
.f-tl .node.rev {{ border-color: #3A435E; color: var(--faint); }}
.f-tl .node.base {{ border-color: rgba(139,124,246,.6); color: var(--violet); }}
.f-tl .item {{ position:relative; margin-bottom: .85rem; }}
.f-tl .item .f-card {{ margin-left:.2rem; }}
.f-delta {{ font-variant-numeric: tabular-nums; font-weight:600; }}
.f-delta.up {{ color: var(--good); }} .f-delta.down {{ color: var(--bad); }} .f-delta.flat {{ color: var(--muted); }}

/* steps (create flow) */
.f-steps {{ display:flex; gap:.5rem; flex-wrap:wrap; margin:.2rem 0 1.2rem; }}
.f-steps .s {{ font-size:.8rem; color: var(--muted); display:flex; align-items:center; gap:.4rem; padding:.25rem .65rem .25rem .3rem;
  border:1px solid var(--border); border-radius:999px; background: var(--surface); }}
.f-steps .s b {{ width:1.25rem; height:1.25rem; border-radius:50%; display:grid; place-items:center; font-size:.7rem; background: var(--raised); color: var(--muted); font-weight:600; }}
.f-steps .s.done {{ color: var(--text); }} .f-steps .s.done b {{ background: rgba(63,182,139,.18); color: var(--good); }}
.f-steps .s.cur {{ color: #fff; border-color: rgba(139,124,246,.5); }} .f-steps .s.cur b {{ background: var(--violet); color:#fff; }}

/* file chips */
.f-file {{ display:flex; align-items:center; gap:.7rem; padding:.55rem .7rem; border:1px solid var(--border); border-radius:8px; background: var(--raised); margin-bottom:.4rem; }}
.f-file .ext {{ font-size:.68rem; font-weight:650; width:2.4rem; text-align:center; padding:.3rem 0; border-radius:5px; background:#232B44; color: #B5ABFB; }}
.f-file .nm {{ flex:1; min-width:0; font-size:.88rem; color: var(--text); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.f-file .sz {{ font-size:.78rem; color: var(--faint); white-space:nowrap; }}

/* ---------- native widget refinements ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{ font-weight:550; font-size:.88rem; }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] {{ box-shadow: 0 1px 0 rgba(255,255,255,.12) inset; }}
[data-testid="stFileUploaderDropzone"] {{ border:1.5px dashed #343D5A; background: rgba(20,26,43,.6); border-radius:10px; padding:1.6rem 1.2rem; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: var(--violet); background: rgba(139,124,246,.05); }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.2rem; border-bottom:1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{ padding: .5rem 0; font-weight:500; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--violet); }}
[data-testid="stExpander"] details {{ border-color: var(--border); background: var(--surface); border-radius:10px; }}
[data-testid="stExpander"] summary p {{ font-weight:550; font-size:.9rem; }}
[data-testid="stCode"] pre, .stCode pre {{ border:1px solid #1F2740; }}
[data-testid="stJson"] {{ background: #0B1020; border:1px solid #1F2740; border-radius:8px; padding:.5rem; }}
[data-testid="stAlert"] {{ border-radius:10px; }}
[data-testid="stTextArea"] textarea {{ line-height:1.55; }}
[data-testid="stProgress"] > div > div > div > div {{ background: var(--violet); }}

/* chat */
[data-testid="stChatMessage"] {{ background: transparent; padding: .6rem .2rem; gap:.8rem; }}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {{ flex-direction: row-reverse; justify-content: flex-start; }}
[data-testid="stChatMessageContent"][aria-label="Chat message from user"] {{
  background: rgba(139,124,246,.14); border:1px solid rgba(139,124,246,.28); border-radius:12px 12px 4px 12px; padding:.55rem .85rem;
  margin-left:auto !important; margin-right:0 !important; max-width: 75%; flex: 0 1 auto; width:auto;
}}
[data-testid="stChatMessageContent"][aria-label="Chat message from assistant"] {{
  background: var(--surface); border:1px solid var(--border); border-radius:12px 12px 12px 4px; padding:.65rem .95rem; max-width: 82%; margin-left:0 !important; margin-right:auto !important;
}}
.f-cite {{ display:inline-flex; align-items:center; gap:.3rem; font-size:.76rem; padding:.12rem .5rem; border-radius:6px; background: var(--raised);
  border:1px solid var(--border); color: var(--muted); margin:.15rem .3rem 0 0; }}
.f-cite .fi {{ width:12px; height:12px; }}

/* ---------- responsive / accessibility ---------- */
@media (max-width: 900px) {{
  .block-container {{ padding-left: 1rem; padding-right: 1rem; padding-top: 1.2rem; }}
  .f-traj {{ flex-direction: column; }}
  .f-traj .step {{ border-right:none; border-bottom:1px solid var(--border); }}
  [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {{ max-width: 100% !important; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def apply() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def chart(c):
    """Apply the dashboard chart style to an Altair chart (recessive axes, transparent background)."""
    return (c.configure(background="transparent", font="Geist, system-ui, sans-serif")
             .configure_view(stroke=None)
             .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#1F2638", domainColor=BORDER, tickColor=BORDER,
                             labelFontSize=11, titleFontSize=11, titleFontWeight=500, labelPadding=6)
             .configure_legend(labelColor=MUTED, titleColor=MUTED, labelFontSize=11, orient="top", symbolType="circle", title=None)
             .configure_title(color=TEXT, fontSize=13, fontWeight=600, anchor="start"))
