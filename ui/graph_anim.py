"""Animated LangGraph workflow (SVG + CSS/SMIL, no JavaScript).

A dot plays four real routes through the graph, one after another: analytics with SQL self-repair,
knowledge (RAG), prediction (ML) and a refund over $500 that pauses for human approval.

    python ui/graph_anim.py          # writes docs/langgraph.svg
"""
from __future__ import annotations

import math
from pathlib import Path

INK, BLUE, SKY, SOFT = "#0B1B3F", "#2F5BFF", "#7C9CFF", "#475A84"
W, H = 1000, 640
BW, BH = 150, 46

# name: (x, y, label, kind)
N = {
    "start": (500, 42, "start", "term"),
    "supervisor": (500, 132, "supervisor", "router"),
    "sql_analyst": (140, 272, "sql_analyst", "agent"),
    "knowledge": (320, 272, "knowledge", "agent"),
    "predictor": (500, 272, "predictor", "agent"),
    "refund_agent": (720, 252, "refund_agent", "agent"),
    "human_approval": (610, 372, "human_approval", "human"),
    "auto_approve": (830, 372, "auto_approve", "agent"),
    "responder": (500, 472, "responder", "resp"),
    "end": (500, 562, "end", "term"),
}
FILL = {"term": "#F3F6FF", "router": "#E3EAFF", "agent": "#FFFFFF", "human": "#FFE8E8", "resp": "#E6F7EE"}
STROKE = {"term": SOFT, "router": BLUE, "agent": SOFT, "human": "#E05656", "resp": "#1F9D60"}

EDGES = [("start", "supervisor", ""), ("supervisor", "sql_analyst", "analytics"),
         ("supervisor", "knowledge", "knowledge"), ("supervisor", "predictor", "prediction"),
         ("supervisor", "refund_agent", "refund"), ("sql_analyst", "responder", "done"),
         ("knowledge", "responder", ""), ("predictor", "responder", ""),
         ("refund_agent", "human_approval", "> $500"), ("refund_agent", "auto_approve", "≤ $500"),
         ("human_approval", "responder", ""), ("auto_approve", "responder", ""), ("responder", "end", "")]
RETRY = [(140 - BW / 2, 258), (6, 226), (6, 318), (140 - BW / 2, 286)]   # self-loop left of sql_analyst

# each route: list of (point, pause_seconds, caption); a point is a node name or (x, y)
ROUTES = [
    [("start", .4, "Analytics · “How many orders per state?” → the supervisor routes it to the SQL agent"),
     ("supervisor", .6, None), ("sql_analyst", .7, "The query fails (unknown column), so the agent reads the error…"),
     ((24, 248), 0, "…loops back and repairs its own SQL (up to 3 attempts)"), ((24, 296), 0, None),
     ("sql_analyst", .6, None), ("responder", .6, "Second attempt works → the responder writes the answer"),
     ("end", .5, None)],
    [("start", .4, "Knowledge · “What does the returns policy allow?” → document search (RAG)"),
     ("supervisor", .5, None), ("knowledge", .7, None),
     ("responder", .6, "The answer cites the policy sections it used"), ("end", .5, None)],
    [("start", .4, "Prediction · “Delivery time for 3 kg over 1,800 km?” → the ML model"),
     ("supervisor", .5, None), ("predictor", .7, None),
     ("responder", .6, "The predicted delivery days come back from the trained model"), ("end", .5, None)],
    [("start", .4, "Refund · “Order 40a5e375… arrived damaged” → the refund agent checks the policy"),
     ("supervisor", .5, None), ("refund_agent", .7, "Full refund of $2,080.65 is over $500, so a person must approve"),
     ("human_approval", 2.6, "Paused with interrupt(): the state is saved until a reviewer clicks Approve or Deny"),
     ("responder", .6, "Approved → refund to the original payment method in 3-5 business days"),
     ("end", .6, None)],
]
SPEED = 260.0     # px per second
GAP = .7          # blank between routes


def _xy(p):
    return N[p][:2] if isinstance(p, str) else p


def _clip(a, b):
    (x1, y1), (x2, y2) = _xy(a), _xy(b)
    dx, dy = x2 - x1, y2 - y1

    def t(name):
        if N[name][3] == "term":
            return min(46 / abs(dx) if dx else math.inf, 22 / abs(dy) if dy else math.inf)
        return min((BW / 2 + 5) / abs(dx) if dx else math.inf, (BH / 2 + 5) / abs(dy) if dy else math.inf)

    ta, tb = t(a), t(b)
    return x1 + dx * ta, y1 + dy * ta, x2 - dx * tb, y2 - dy * tb


def _node(name):
    x, y, label, kind = N[name]
    if kind == "term":
        shape = f'<ellipse cx="{x}" cy="{y}" rx="44" ry="20" fill="{FILL[kind]}" stroke="{STROKE[kind]}" stroke-width="1.4"/>'
    else:
        shape = (f'<rect x="{x - BW / 2}" y="{y - BH / 2}" width="{BW}" height="{BH}" rx="14" '
                 f'fill="{FILL[kind]}" stroke="{STROKE[kind]}" stroke-width="1.4"/>')
    return f'{shape}<text x="{x}" y="{y + 5}" class="t">{label}</text>'


def _ring(name, cls):
    x, y, _, kind = N[name]
    if kind == "term":
        return f'<ellipse class="glow {cls}" cx="{x}" cy="{y}" rx="51" ry="27"/>'
    return f'<rect class="glow {cls}" x="{x - BW / 2 - 6}" y="{y - BH / 2 - 6}" width="{BW + 12}" height="{BH + 12}" rx="18"/>'


def build_svg() -> str:
    # ---- timeline: every stop gets an arrival time; routes are separate sub-paths
    stops, t = [], 0.0            # (route, point, arrive, leave, caption)
    for r, route in enumerate(ROUTES):
        prev = None
        for p, pause, cap in route:
            if prev is not None:
                t += math.dist(_xy(prev), _xy(p)) / SPEED
            stops.append((r, p, t, t + pause, cap))
            t += pause
            prev = p
        t += GAP
    loop = t

    # ---- dot path (sub-path per route) with keyPoints by distance, keyTimes by schedule
    lengths, d, total = [], [], 0.0
    for r in range(len(ROUTES)):
        pts = [_xy(s[1]) for s in stops if s[0] == r]
        d.append("M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts))
        for i in range(len(pts) - 1):
            total += math.dist(pts[i], pts[i + 1])
        lengths.append(total)
    kp, kt, dist_so_far = [], [], 0.0
    last = None
    for r, p, arrive, leave, _ in stops:
        if last is not None and last[0] == r:
            dist_so_far += math.dist(_xy(last[1]), _xy(p))
        kp += [dist_so_far / total, dist_so_far / total]
        kt += [arrive / loop, leave / loop]
        last = (r, p)
    kp.append(1.0)
    kt.append(1.0)

    # ---- dot visibility: hidden in the gap between routes
    vis = []
    for r in range(len(ROUTES)):
        rs = [s for s in stops if s[0] == r]
        a, b = rs[0][2] / loop * 100, rs[-1][3] / loop * 100
        vis.append((a, b))
    frames = ["0%{opacity:0}"]
    for a, b in vis:
        frames += [f"{a:.2f}%{{opacity:1}}", f"{b:.2f}%{{opacity:1}}", f"{min(b + .5, 100):.2f}%{{opacity:0}}"]
    dot_css = "@keyframes dotv{" + "".join(frames) + "}#dot{animation:dotv %.2fs linear infinite}" % loop

    # ---- glow rings at named stops
    rings, css = [], []
    for i, (r, p, arrive, leave, _) in enumerate(stops):
        if not isinstance(p, str):
            continue
        a, b = arrive / loop * 100, (leave + .3) / loop * 100
        css.append(f"@keyframes h{i}{{0%,{max(a - .01, 0):.2f}%{{opacity:0}}{a:.2f}%,{b:.2f}%{{opacity:1}}"
                   f"{min(b + 1.5, 100):.2f}%,100%{{opacity:0}}}}.g{i}{{animation:h{i} {loop:.2f}s linear infinite}}")
        rings.append(_ring(p, f"g{i}"))

    # ---- captions: each stays until the next caption (or the end of its route)
    caps, ccss = [], []
    capped = [(i, s) for i, s in enumerate(stops) if s[4]]
    for k, (i, s) in enumerate(capped):
        start = s[2]
        nxt = capped[k + 1][1] if k + 1 < len(capped) else None
        end = nxt[2] if nxt and nxt[0] == s[0] else max(x[3] for x in stops if x[0] == s[0]) + .3
        a, b = start / loop * 100, end / loop * 100
        ccss.append(f"@keyframes c{k}{{0%,{max(a - .01, 0):.2f}%{{opacity:0}}{a + .6:.2f}%,{max(b - .6, a + .7):.2f}%"
                    f"{{opacity:1}}{b:.2f}%,100%{{opacity:0}}}}.c{k}{{animation:c{k} {loop:.2f}s linear infinite}}")
        caps.append(f'<text x="{W / 2}" y="{H - 22}" class="cap c{k}">{s[4]}</text>')

    # ---- "waiting for a person" badge during the human pause
    hp = next(s for s in stops if s[1] == "human_approval")
    a, b = hp[2] / loop * 100, hp[3] / loop * 100
    badge_css = (f"@keyframes bd{{0%,{a:.2f}%{{opacity:0}}{a + .5:.2f}%,{b:.2f}%{{opacity:1}}"
                 f"{b + .5:.2f}%,100%{{opacity:0}}}}"
                 f"@keyframes pulse{{50%{{transform:scale(1.07)}}}}"
                 f".badge{{animation:bd {loop:.2f}s linear infinite, pulse 1s ease-in-out infinite;"
                 f"transform-box:fill-box;transform-origin:center}}")
    hx, hy = N["human_approval"][:2]
    bx = hx + 40                                   # right of the arrow into the responder
    badge = (f'<g class="badge"><rect x="{bx - 92}" y="{hy + 32}" width="184" height="28" rx="14" fill="#E05656"/>'
             f'<rect x="{bx - 74}" y="{hy + 40}" width="3.5" height="12" rx="1" fill="#fff"/>'
             f'<rect x="{bx - 67}" y="{hy + 40}" width="3.5" height="12" rx="1" fill="#fff"/>'
             f'<text x="{bx + 8}" y="{hy + 51}" class="bt">waiting for a person</text></g>')

    # ---- edges
    out = []
    for a_, b_, label in EDGES:
        x1, y1, x2, y2 = _clip(a_, b_)
        out.append(f'<line class="edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" marker-end="url(#ar)"/>')
        if label:
            mx, my = x1 + (x2 - x1) * .45, y1 + (y2 - y1) * .45
            out.append(f'<text x="{mx + 6:.1f}" y="{my - 4:.1f}" class="el">{label}</text>')
    # general: supervisor → responder, curved down the right side
    sx, sy = N["supervisor"][:2]
    rx, ry = N["responder"][:2]
    out.append(f'<path class="edge" d="M {sx + BW / 2 + 4},{sy} C 960,{sy + 30} 960,{ry - 30} {rx + BW / 2 + 6},{ry}" '
               f'fill="none" marker-end="url(#ar)"/><text x="935" y="300" class="el">general</text>')
    retry = "M " + " C ".join([f"{RETRY[0][0]:.0f},{RETRY[0][1]}",
                                f"{RETRY[1][0]},{RETRY[1][1]} {RETRY[2][0]},{RETRY[2][1]} {RETRY[3][0]:.0f},{RETRY[3][1]}"])
    out.append(f'<path class="edge" d="{retry}" fill="none" marker-end="url(#ar)"/>'
               f'<text x="10" y="222" class="el">retry</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" role="img"
 aria-label="Animated LangGraph workflow: analytics with SQL self-repair, knowledge, prediction, and a refund paused for human approval">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
  <path d="M0,0 L10,5 L0,10 z" fill="{SOFT}"/></marker>
  <radialGradient id="dg"><stop offset="0" stop-color="#fff"/><stop offset=".45" stop-color="{SKY}"/>
  <stop offset="1" stop-color="{BLUE}" stop-opacity="0"/></radialGradient></defs>
<style>
  text {{ font-family: Inter, "Segoe UI", system-ui, sans-serif; }}
  .t {{ font-size: 14px; font-weight: 600; fill: {INK}; text-anchor: middle; }}
  .el {{ font-size: 11.5px; fill: {SOFT}; font-style: italic; }}
  .cap {{ font-size: 16px; font-weight: 600; fill: {BLUE}; text-anchor: middle; opacity: 0; }}
  .bt {{ font-size: 12.5px; font-weight: 700; fill: #fff; text-anchor: middle; }}
  .edge {{ stroke: {SOFT}; stroke-width: 1.5; stroke-dasharray: 7 6; animation: flow 1.6s linear infinite; opacity: .75; }}
  @keyframes flow {{ to {{ stroke-dashoffset: -26; }} }}
  .glow {{ fill: none; stroke: {BLUE}; stroke-width: 3; opacity: 0; }}
  .badge {{ opacity: 0; }}
  {"".join(css)}{"".join(ccss)}{dot_css}{badge_css}
  @media (prefers-reduced-motion: reduce) {{ .edge, .glow, .cap, #dot, .badge, .badge rect {{ animation: none !important; }}
    .c0 {{ opacity: 1; }} #dot {{ opacity: 0; }} }}
</style>
<rect width="{W}" height="{H}" rx="20" fill="#FFFFFF"/>
<text x="22" y="30" style="font-size:12.5px;font-weight:600;fill:{SOFT}">FOUR ROUTES THROUGH THE GRAPH</text>
{"".join(out)}
<g id="dot"><circle r="12" fill="url(#dg)"/><circle r="4.5" fill="{BLUE}"/>
  <animateMotion dur="{loop:.2f}s" repeatCount="indefinite" path="{' '.join(d)}" calcMode="linear"
   keyPoints="{';'.join(f'{x:.4f}' for x in kp)}" keyTimes="{';'.join(f'{x:.4f}' for x in kt)}"/></g>
{"".join(_node(n) for n in N)}
{"".join(rings)}
{badge}
{"".join(caps)}
</svg>"""


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "docs" / "langgraph.svg"
    out.write_text(build_svg(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
