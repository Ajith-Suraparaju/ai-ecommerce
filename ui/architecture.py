"""Animated architecture diagram (SVG + CSS/SMIL, no JavaScript).

A glowing dot follows one visitor question through the system, step by step: each box lights up
when the dot reaches it and a caption explains the step. All arrows show a slow flowing motion.
The same SVG works on the website and in the GitHub README:

    python ui/architecture.py        # writes docs/architecture.svg
"""
from __future__ import annotations

import math
from pathlib import Path

INK, BLUE, SKY, SOFT = "#0B1B3F", "#2F5BFF", "#7C9CFF", "#475A84"
W, H = 1320, 600
BOX_W, BOX_H = 176, 58
LOOP = 16.0  # seconds for one full question → answer cycle

# name: (x, y, title, subtitle, kind)
NODES = {
    "visitor": (80, 260, "Visitor", "asks a question", "person"),
    "ui": (265, 260, "Streamlit UI", "chat · 3-D vector view", "ui"),
    "api": (470, 260, "FastAPI", "JWT · limits · async", "ui"),
    "cache": (470, 105, "Semantic cache", "similar question saved?", "cache"),
    "agents": (680, 260, "LangGraph agents", "supervisor · HITL", "ai"),
    "llm": (680, 445, "LLM API", "Gemini | OpenRouter", "ai"),
    "tools": (890, 260, "Tool layer", "SQL · RAG · ML", "ai"),
    "mcp": (890, 105, "MCP server", "Claude Desktop / Cursor", "ai"),
    "duck": (1110, 105, "DuckDB warehouse", "1 M orders · read-only", "data"),
    "vec": (1110, 260, "Vector DB", "Chroma | FAISS", "data"),
    "ml": (1110, 415, "ML models", "sklearn · PyTorch · LoRA", "data"),
    "raw": (1110, 540, "Raw tables", "csv / xlsx / parquet", "raw"),
}
FILL = {"person": "#FFFFFF", "ui": "#EEF3FF", "cache": "#FFF6DD", "ai": "#F1ECFF", "data": "#E9F8F0",
        "raw": "#FFF8E6"}
EDGE = {"person": BLUE, "ui": BLUE, "cache": "#D9A400", "ai": "#7B5CFF", "data": "#1F9D60", "raw": "#C79A2B"}

# static arrows (from, to, label)
EDGES = [("visitor", "ui", ""), ("ui", "api", ""), ("api", "cache", "check"), ("api", "agents", ""),
         ("agents", "llm", "plan / write"), ("agents", "tools", ""), ("mcp", "tools", ""),
         ("tools", "duck", "SQL"), ("tools", "vec", "search"), ("tools", "ml", "predict"),
         ("raw", "ml", ""), ("duck", "vec", "embed")]
BUILD_EDGES = {("raw", "ml"), ("duck", "vec")}

# the question's journey: (node, caption shown while the dot travels to / waits at it)
JOURNEY = [
    ("visitor", "1 · A visitor asks: “Which states have the most late deliveries?”"),
    ("ui", "1 · A visitor asks: “Which states have the most late deliveries?”"),
    ("api", "2 · FastAPI checks the login, the daily limit, then the answer cache"),
    ("cache", "2 · Semantic cache: a similar question with the same numbers? (here: no)"),
    ("api", "3 · Not saved yet, so the LangGraph supervisor takes over"),
    ("agents", "3 · Not saved yet, so the LangGraph supervisor takes over"),
    ("llm", "4 · The LLM plans the steps and picks the tools"),
    ("agents", "4 · The LLM plans the steps and picks the tools"),
    ("tools", "5 · Tools run on real data: guarded SQL, document search, ML models"),
    ("duck", "5 · Tools run on real data: guarded SQL, document search, ML models"),
    ("tools", "5 · Tools run on real data: guarded SQL, document search, ML models"),
    ("vec", "5 · Tools run on real data: guarded SQL, document search, ML models"),
    ("tools", "6 · The LLM writes an answer grounded in the tool results"),
    ("agents", "6 · The LLM writes an answer grounded in the tool results"),
    ("llm", "6 · The LLM writes an answer grounded in the tool results"),
    ("agents", "7 · The verified answer is saved, so the next similar question costs 0 tokens"),
    ("api", "7 · The verified answer is saved, so the next similar question costs 0 tokens"),
    ("ui", "8 · The visitor sees the answer, the steps taken and a 3-D map of the question"),
    ("visitor", "8 · The visitor sees the answer, the steps taken and a 3-D map of the question"),
]


def _edge_points(a: str, b: str) -> tuple[float, float, float, float]:
    """Start/end on the box borders (not the centres), so arrowheads stay visible."""
    (x1, y1), (x2, y2) = NODES[a][:2], NODES[b][:2]
    dx, dy = x2 - x1, y2 - y1

    def clip(name: str) -> float:
        if NODES[name][4] == "person":        # a circle (r≈30), not a box
            return 34 / math.hypot(dx, dy)
        tx = (BOX_W / 2 + 6) / abs(dx) if dx else math.inf
        ty = (BOX_H / 2 + 6) / abs(dy) if dy else math.inf
        return min(tx, ty)

    ta, tb = clip(a), clip(b)
    return x1 + dx * ta, y1 + dy * ta, x2 - dx * tb, y2 - dy * tb


def _box(name: str) -> str:
    x, y, title, sub, kind = NODES[name]
    if kind == "person":
        body = (f'<circle cx="{x}" cy="{y - 8}" r="22" fill="#fff" stroke="{BLUE}" stroke-width="2"/>'
                f'<text x="{x}" y="{y - 1}" text-anchor="middle" font-size="22">🧑‍💻</text>')
        label = (f'<text x="{x}" y="{y + 34}" class="t">{title}</text>'
                 f'<text x="{x}" y="{y + 50}" class="s">{sub}</text>')
        return f'<g id="n-{name}" class="node">{body}{label}</g>'
    return (f'<g id="n-{name}" class="node">'
            f'<rect class="glow" x="{x - BOX_W / 2 - 5}" y="{y - BOX_H / 2 - 5}" width="{BOX_W + 10}" '
            f'height="{BOX_H + 10}" rx="18" fill="none" stroke="{BLUE}" stroke-width="3"/>'
            f'<rect x="{x - BOX_W / 2}" y="{y - BOX_H / 2}" width="{BOX_W}" height="{BOX_H}" rx="14" '
            f'fill="{FILL[kind]}" stroke="{EDGE[kind]}" stroke-width="1.4"/>'
            f'<text x="{x}" y="{y - 3}" class="t">{title}</text>'
            f'<text x="{x}" y="{y + 15}" class="s">{sub}</text></g>')


def build_svg() -> str:
    # journey path through node centres, with arrival time at each stop
    pts = [NODES[n][:2] for n, _ in JOURNEY]
    seg = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    total, pause = sum(seg), 0.55                  # the dot rests briefly at every stop
    move = LOOP - pause * len(pts) - 1.2           # 1.2 s blank at the end of the loop
    times, t = [], 0.0
    for i in range(len(pts)):
        times.append(t)
        t += pause + (seg[i] / total * move if i < len(seg) else 0)

    # dot motion: keyPoints/keyTimes so it pauses at each stop
    cum = [0.0]
    for s in seg:
        cum.append(cum[-1] + s)
    kp, kt = [], []
    for i in range(len(pts)):
        frac = cum[i] / total
        kp += [frac, frac]
        kt += [times[i] / LOOP, min((times[i] + pause) / LOOP, 1)]
    kp.append(1.0)
    kt.append(1.0)
    path_d = "M " + " L ".join(f"{x},{y}" for x, y in pts)

    css_nodes, css_caps, caps = [], [], []
    # highlight each node while the dot sits on it
    for i, (n, _) in enumerate(JOURNEY):
        a, b = times[i] / LOOP * 100, (times[i] + pause + .35) / LOOP * 100
        css_nodes.append(f"@keyframes hl{i}{{0%,{max(a - .01, 0):.2f}%{{opacity:0}}"
                         f"{a:.2f}%,{b:.2f}%{{opacity:1}}{min(b + 2, 100):.2f}%,100%{{opacity:0}}}}"
                         f".glow.g{i}{{animation:hl{i} {LOOP}s linear infinite}}")
    # captions: one per distinct text, visible from first to last stop that uses it
    order = list(dict.fromkeys(c for _, c in JOURNEY))
    for k, text in enumerate(order):
        idx = [i for i, (_, c) in enumerate(JOURNEY) if c == text]
        a = times[idx[0]] / LOOP * 100
        nxt = idx[-1] + 1
        b = (times[nxt] if nxt < len(times) else LOOP - .6) / LOOP * 100
        css_caps.append(f"@keyframes c{k}{{0%,{max(a - .01, 0):.2f}%{{opacity:0}}{a + .8:.2f}%,"
                        f"{max(b - .8, a + .9):.2f}%{{opacity:1}}{b:.2f}%,100%{{opacity:0}}}}"
                        f".cap{k}{{animation:c{k} {LOOP}s linear infinite}}")
        caps.append(f'<text x="{W / 2}" y="{H - 14}" class="cap cap{k}">{text}</text>')

    nodes_svg = "".join(_box(n) for n in NODES)
    # extra glow rings so a node can light up several times in one loop
    extra = []
    for i, (n, _) in enumerate(JOURNEY):
        x, y, *_r, kind = NODES[n]
        if kind == "person":
            extra.append(f'<circle class="glow g{i}" cx="{x}" cy="{y - 8}" r="29" fill="none" '
                         f'stroke="{BLUE}" stroke-width="3"/>')
        else:
            extra.append(f'<rect class="glow g{i}" x="{x - BOX_W / 2 - 5}" y="{y - BOX_H / 2 - 5}" '
                         f'width="{BOX_W + 10}" height="{BOX_H + 10}" rx="18" fill="none" stroke="{BLUE}" '
                         f'stroke-width="3"/>')
    nodes_svg = nodes_svg.replace('<rect class="glow"', '<rect class="glow base"')
    glow_layer = "".join(extra)

    edges = []
    for a, b, label in EDGES:
        x1, y1, x2, y2 = _edge_points(a, b)
        cls = "edge build" if (a, b) in BUILD_EDGES else "edge"
        edges.append(f'<line class="{cls}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                     f'marker-end="url(#arrow)"/>')
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            edges.append(f'<text x="{mx + (10 if x1 == x2 else 0):.1f}" y="{my - 6:.1f}" class="el" '
                         f'text-anchor="{"start" if x1 == x2 else "middle"}">{label}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" role="img"
 aria-label="Animated architecture: how a visitor question flows through the E-commerce AI Playground">
<defs>
  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="{SOFT}"/></marker>
  <radialGradient id="dotg"><stop offset="0" stop-color="#fff"/><stop offset=".45" stop-color="{SKY}"/>
    <stop offset="1" stop-color="{BLUE}" stop-opacity="0"/></radialGradient>
</defs>
<style>
  text {{ font-family: Inter, "Segoe UI", system-ui, sans-serif; }}
  .t {{ font-size: 15px; font-weight: 600; fill: {INK}; text-anchor: middle; }}
  .s {{ font-size: 11.5px; fill: {SOFT}; text-anchor: middle; }}
  .el {{ font-size: 11px; fill: {SOFT}; font-style: italic; }}
  .cap {{ font-size: 17px; font-weight: 600; fill: {BLUE}; text-anchor: middle; opacity: 0; }}
  .edge {{ stroke: {SOFT}; stroke-width: 1.5; stroke-dasharray: 7 6; animation: flow 1.6s linear infinite; opacity: .75; }}
  .edge.build {{ stroke-dasharray: 3 6; opacity: .45; }}
  @keyframes flow {{ to {{ stroke-dashoffset: -26; }} }}
  .glow {{ opacity: 0; }}
  .glow.base {{ display: none; }}
  {"".join(css_nodes)}
  {"".join(css_caps)}
  .legend {{ font-size: 11.5px; fill: {SOFT}; }}
  @media (prefers-reduced-motion: reduce) {{ .edge, .glow, .cap {{ animation: none !important; }}
    .cap0 {{ opacity: 1; }} #dot {{ display: none; }} }}
</style>
<rect width="{W}" height="{H}" rx="20" fill="#FFFFFF"/>
<text x="24" y="34" style="font-size:13px;font-weight:600;fill:{SOFT}">HOW ONE QUESTION IS ANSWERED</text>
<g class="legend"><line x1="1010" y1="30" x2="1040" y2="30" class="edge"/><text x="1046" y="34">request path</text>
  <line x1="1140" y1="30" x2="1170" y2="30" class="edge build"/><text x="1176" y="34">built offline</text></g>
{"".join(edges)}
<g id="dot"><circle r="13" fill="url(#dotg)"/><circle r="5" fill="{BLUE}"/>
  <animateMotion dur="{LOOP}s" repeatCount="indefinite" path="{path_d}" calcMode="linear"
    keyPoints="{';'.join(f'{p:.4f}' for p in kp)}" keyTimes="{';'.join(f'{t:.4f}' for t in kt)}"/></g>
{nodes_svg}
{glow_layer}
{"".join(caps)}
</svg>"""


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "docs" / "architecture.svg"
    out.write_text(build_svg(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
