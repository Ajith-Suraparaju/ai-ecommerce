"""Visual theme: white + blue, matching ajithraju.com (Space Grotesk / Inter, blue gradient
accents, pill buttons), with a light-blue snowfall drawn in pure CSS (no JavaScript).

    from theme import apply_theme
    apply_theme()            # call once, right after st.set_page_config(...)

Set SNOW=false in the environment to switch the snow off. Visitors whose system asks for
reduced motion never see it move.
"""
from __future__ import annotations

import os
import random

import streamlit as st

INK = "#0B1B3F"          # headings / text
INK_SOFT = "#475A84"     # secondary text
BLUE = "#2F5BFF"         # primary
BLUE_2 = "#5B7CFF"
SKY = "#7C9CFF"          # the accent blue from ajithraju.com
LINE = "#E3EAFB"         # hairlines
PANEL = "#F5F8FF"        # sidebar / soft panels

FONTS = ("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700"
         "&family=Space+Grotesk:wght@500;600;700&display=swap")

CSS = f"""
@import url('{FONTS}');

:root {{ --ink:{INK}; --ink-soft:{INK_SOFT}; --blue:{BLUE}; --sky:{SKY}; --line:{LINE}; }}

/* ---------- canvas: white with soft blue light, like a winter morning ---------- */
html, body, .stApp {{
  background:
    radial-gradient(1100px 520px at 12% -8%, rgba(124,156,255,.20), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(147,197,253,.22), transparent 55%),
    radial-gradient(800px 600px at 50% 120%, rgba(191,219,254,.35), transparent 60%),
    #FFFFFF !important;
  background-attachment: fixed !important;
}}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stBottomBlockContainer"] {{
  background: transparent !important;
}}
[data-testid="stHeader"] {{ background: transparent !important; }}
.block-container {{ padding-top: 1.6rem; max-width: 1300px; }}

/* ---------- type ---------- */
html, body, [class*="st-"], .stMarkdown, button, input, textarea {{
  font-family: "Inter", system-ui, sans-serif; color: var(--ink);
}}
/* icons are a font too - keep Streamlit's icon font, or icons turn into words like "smart_toy" */
[data-testid="stIconMaterial"], [class*="material-symbols"], [class*="material-icons"] {{
  font-family: "Material Symbols Rounded", "Material Icons" !important;
}}
[data-testid="stChatMessageAvatarAssistant"] {{ background: linear-gradient(135deg, {BLUE}, {SKY}) !important; }}
[data-testid="stChatMessageAvatarUser"] {{ background: {INK} !important; }}
h1, h2, h3, h4 {{
  font-family: "Space Grotesk", system-ui, sans-serif !important; color: var(--ink) !important;
  letter-spacing: -0.02em; font-weight: 600 !important;
}}
h1 {{ letter-spacing: -0.035em; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: var(--ink-soft) !important; }}
a {{ color: var(--blue) !important; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}

/* ---------- hero: the original deep navy -> blue -> teal banner ---------- */
.hero {{
  position: relative; overflow: hidden; padding: 1.8rem 2rem; border-radius: 22px; color: #fff;
  background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #0e7490 100%);
  box-shadow: 0 24px 60px -28px rgba(15,23,42,.55);
}}
.hero::after {{  /* a soft light in the corner */
  content: ""; position: absolute; inset: -40% -8% auto auto; width: 460px; height: 460px;
  background: radial-gradient(circle, rgba(124,156,255,.35), transparent 65%); pointer-events: none;
}}
.hero h1, .hero h1 * {{ margin: 0 0 .45rem 0; font-size: 2.35rem; line-height: 1.05; color: #fff !important; }}
.hero p, .hero p * {{ margin: 0; color: rgba(255,255,255,.88) !important; font-size: 1.02rem; }}

/* ---------- page headers: light card + ink -> blue gradient title (the first preview) ---------- */
.page-hero {{
  position: relative; overflow: hidden; margin: .2rem 0 1.1rem 0; padding: 1.5rem 2rem; border-radius: 22px;
  background: linear-gradient(135deg, rgba(255,255,255,.94), rgba(238,243,255,.94));
  border: 1px solid var(--line); box-shadow: 0 20px 60px -30px rgba(47,91,255,.35);
}}
.page-hero::after {{
  content: ""; position: absolute; inset: auto -6% -70% auto; width: 420px; height: 420px;
  background: radial-gradient(circle, rgba(124,156,255,.28), transparent 65%); pointer-events: none;
}}
.page-title {{ display: flex; align-items: center; gap: .6rem; position: relative; z-index: 1; }}
.page-title .emoji {{ font-size: 2.1rem; line-height: 1; }}
.page-title h2 {{
  margin: 0 !important; padding: 0 0 .08em 0 !important; font-size: 2.35rem !important; line-height: 1.1;
  letter-spacing: -0.035em; display: inline-block;
  background: linear-gradient(110deg, {INK} 0%, {BLUE} 55%, {SKY} 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: transparent !important;
}}
.page-title h2 * {{ -webkit-text-fill-color: transparent; color: transparent !important; }}
.page-hero p {{ position: relative; z-index: 1; margin: .5rem 0 0 0; color: var(--ink-soft); font-size: 1.02rem; }}

.pill {{
  display: inline-block; padding: 4px 12px; margin: 10px 6px 0 0; border-radius: 999px; font-size: .78rem;
  font-weight: 500; color: #fff; background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.18);
}}
.tok {{ display:inline-block; padding: 2px 6px; margin: 2px; border-radius: 6px; font-family: ui-monospace, monospace; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, #F5F8FF, #ECF2FF) !important;
  border-right: 1px solid var(--line);
}}
[data-testid="stSidebarNav"] a {{ border-radius: 10px; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{
  background: rgba(47,91,255,.10) !important; box-shadow: inset 3px 0 0 {BLUE};
}}

/* ---------- buttons: pill + blue gradient (ajithraju.com style) ---------- */
.stButton button, .stFormSubmitButton button, .stDownloadButton button, [data-testid^="stBaseButton"] {{
  border-radius: 999px !important; padding: .45rem 1.15rem !important; font-weight: 600 !important;
  border: 1px solid rgba(47,91,255,.22) !important; color: {BLUE} !important;
  background: rgba(255,255,255,.85) !important; transition: transform .15s ease, box-shadow .15s ease;
}}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"], .stFormSubmitButton button {{
  color: #fff !important; border: 0 !important;
  background: linear-gradient(110deg, {BLUE} 0%, {BLUE_2} 60%, {SKY} 100%) !important;
  box-shadow: 0 10px 24px -12px rgba(47,91,255,.75);
}}
.stButton button:hover, .stFormSubmitButton button:hover, [data-testid^="stBaseButton"]:hover {{
  transform: translateY(-1px); box-shadow: 0 12px 28px -12px rgba(47,91,255,.6);
}}

[data-testid="stBaseButton-header"], [data-testid="stBaseButton-headerNoPadding"],
[data-testid="stBaseButton-minimal"], [data-testid="stBaseButton-borderlessIcon"], [data-testid="stChatInputSubmitButton"] {{
  border: 0 !important; background: transparent !important; box-shadow: none !important; padding: 0 !important;
}}

/* ---------- cards: metrics, expanders, tables, chat ---------- */
[data-testid="stMetric"] {{
  background: rgba(255,255,255,.88); border: 1px solid var(--line); border-radius: 18px;
  padding: 14px 18px; box-shadow: 0 12px 32px -24px rgba(11,27,63,.35);
}}
[data-testid="stMetricLabel"] p {{ color: var(--ink-soft) !important; font-weight: 500; }}
[data-testid="stMetricValue"] {{ font-family: "Space Grotesk", sans-serif; font-size: 1.6rem; color: var(--ink); }}
[data-testid="stExpander"] details, [data-testid="stDataFrame"], [data-testid="stTable"],
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
  border-radius: 16px !important;
}}
[data-testid="stExpander"] details {{ background: rgba(255,255,255,.85); border: 1px solid var(--line) !important; }}
[data-testid="stChatMessage"] {{
  background: rgba(255,255,255,.85); border: 1px solid var(--line); border-radius: 18px;
}}
[data-testid="stChatInput"] textarea, .stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {{
  border-radius: 14px !important;
}}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 999px; padding: 6px 14px; }}
.stTabs [aria-selected="true"] {{ background: rgba(47,91,255,.08); }}
[data-testid="stAlert"] {{ border-radius: 14px; }}
code {{ color: {BLUE}; background: rgba(47,91,255,.06); border-radius: 6px; }}

.arch svg {{ border: 1px solid var(--line); border-radius: 20px; box-shadow: 0 12px 32px -24px rgba(11,27,63,.35);
  background: #fff; }}

/* ---------- snow ---------- */
.snow {{ position: fixed; inset: 0; pointer-events: none; z-index: -1; overflow: hidden; }}  /* behind all content */
.snow i {{
  position: absolute; top: -12px; border-radius: 50%; will-change: transform;
  background: radial-gradient(circle at 35% 35%, #FFFFFF 0%, #BFDBFE 40%, #7FB2FF 100%);
  box-shadow: 0 0 8px 1px rgba(96,165,250,.55);
  animation: snow linear infinite;
}}
/* fall + drift in ONE transform: runs on the graphics card, no page re-layout per frame */
@keyframes snow {{
  0%   {{ transform: translate3d(0, 0, 0); }}
  25%  {{ transform: translate3d(14px, 27vh, 0); }}
  50%  {{ transform: translate3d(-12px, 54vh, 0); }}
  75%  {{ transform: translate3d(12px, 81vh, 0); }}
  100% {{ transform: translate3d(0, 108vh, 0); }}
}}
/* content above the snow */
[data-testid="stMainBlockContainer"] {{ position: relative; z-index: 1; }}
/* header and chat bar keep Streamlit's own positioning (absolute / sticky) - only lift them above the snow */
[data-testid="stHeader"], [data-testid="stBottom"] {{ z-index: 3; }}
/* the chat input sits a little higher, with breathing room under it */
[data-testid="stBottomBlockContainer"] {{ padding-bottom: 1.25rem !important; padding-top: 1rem !important; }}
[data-testid="stSidebar"] {{ z-index: 2 !important; }}  /* flakes never cross the sidebar text */
@media (prefers-reduced-motion: reduce) {{ .snow {{ display: none; }} }}
@media (max-width: 760px) {{ .snow i:nth-child(n+25) {{ display: none; }} }}  /* phones: 24 flakes, not 64 */
"""


def _snowflakes(n: int = 64, seed: int = 7) -> str:
    """Fixed random layout (same on every rerun, so the snow never 'jumps')."""
    rnd = random.Random(seed)
    flakes = []
    for _ in range(n):
        size = rnd.choice([3, 4, 4, 5, 5, 6, 7, 9])
        fall = rnd.uniform(9, 22) * (1.25 if size <= 4 else 1.0)  # small flakes = far away = slower
        flakes.append(
            f'<i style="left:{rnd.uniform(0, 100):.2f}%;width:{size}px;height:{size}px;'
            f'opacity:{rnd.uniform(.5, .95):.2f};'
            f'animation-duration:{fall:.1f}s;animation-delay:-{rnd.uniform(0, fall):.1f}s"></i>')
    return f'<div class="snow" aria-hidden="true">{"".join(flakes)}</div>'


def page_header(title: str, subtitle: str | None = None) -> None:
    """Page header card (white -> light blue, gradient title). Use instead of st.header("📈 Title").

    The leading emoji is kept outside the gradient: background-clip:text would paint it as a block."""
    import html

    first, _, rest = title.partition(" ")
    is_emoji = bool(first) and not first[0].isascii()
    icon, text = (first, rest) if is_emoji and rest else ("", title)
    icon_html = f'<span class="emoji">{icon}</span>' if icon else ""
    sub = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(f'<div class="page-hero"><div class="page-title">{icon_html}<h2>{html.escape(text)}</h2></div>'
                f'{sub}</div>', unsafe_allow_html=True)


def apply_theme(snow: bool | None = None) -> None:
    if snow is None:
        snow = os.getenv("SNOW", "true").lower() != "false"
    st.markdown(f"<style>{CSS}</style>{_snowflakes() if snow else ''}", unsafe_allow_html=True)
