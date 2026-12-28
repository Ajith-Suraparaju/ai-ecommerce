"""Streamlit front-end for the E-commerce AI Playground. Talks to the FastAPI backend only.

    streamlit run ui/app.py
"""
from __future__ import annotations

import json
import os
import uuid

import altair as alt
import httpx
import numpy as np
import pandas as pd
import streamlit as st
from architecture import build_svg as architecture_svg
from graph_anim import build_svg as langgraph_svg
from theme import apply_theme, page_header

API = os.getenv("API_BASE_URL", "http://localhost:8000")
PUBLIC = os.getenv("PUBLIC_MODE", "false").lower() == "true"  # public demo: no internal links, no owner buttons


def compact(n: float, prefix: str = "") -> str:
    """1234567 -> 1.23M, so big numbers fit in a metric tile."""
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= div:
            return f"{prefix}{n / div:.3g}{unit}"
    return f"{prefix}{n:,.0f}"


def error_text(raw: str) -> str:
    """The friendly message from an API error body - never raw JSON."""
    try:
        body = json.loads(raw)
    except ValueError:
        return raw
    detail = body.get("detail", body) if isinstance(body, dict) else body
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("detail") or detail
    if isinstance(detail, list):  # validation errors
        detail = "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
    return str(detail)


def owner_only(what: str) -> None:
    st.caption(f"🔒 {what} is owner-only in the public demo.")
USER, PASSWORD = os.getenv("DEMO_USERNAME", "recruiter"), os.getenv("DEMO_PASSWORD", "hire-me")
GITHUB = os.getenv("GITHUB_URL", "https://github.com/Ajith-Suraparaju/ai-ecommerce")

st.set_page_config(page_title="E-commerce AI Playground", page_icon="🛒", layout="wide")
apply_theme()  # white + blue, Space Grotesk / Inter, light-blue snow (ui/theme.py)


# ------------------------------------------------------------------ API helpers
def _token() -> str | None:
    if "token" not in st.session_state:
        try:
            r = httpx.post(f"{API}/auth/token", data={"username": USER, "password": PASSWORD}, timeout=10)
            st.session_state.token = r.json().get("access_token")
        except httpx.HTTPError:
            return None
    return st.session_state.token


def visitor_headers() -> dict:
    """Identify the visitor to the API (for fair-use limits): a random ID for this browser session and the
    visitor's IP. Locally there is no IP, which the API treats as the owner (no per-visitor limits)."""
    st.session_state.setdefault("visitor_id", uuid.uuid4().hex)
    headers = {"X-Visitor-Id": st.session_state.visitor_id}
    ip = None
    try:
        ip = st.context.ip_address
        if not ip or ip in ("127.0.0.1", "::1"):  # behind a reverse proxy everyone looks local: use its header
            ip = (st.context.headers.get("X-Forwarded-For") or "").split(",")[0].strip() or ip
    except Exception:  # noqa: BLE001 - older Streamlit versions
        pass
    if ip:
        headers["X-Visitor-IP"] = ip
    return headers


def api(method: str, path: str, auth: bool = False, timeout: float = 180, show_error: bool = True, **kw):
    """Call the backend. Renews an expired login token automatically; errors go to st.session_state.last_error."""
    st.session_state["last_error"] = None
    st.session_state["last_error_status"] = None
    for attempt in range(2):
        headers = visitor_headers() | ({"Authorization": f"Bearer {_token()}"} if auth else {})
        try:
            r = httpx.request(method, f"{API}{path}", headers=headers, timeout=timeout, **kw)
        except httpx.TimeoutException:
            msg = f"The request took longer than {int(timeout)} s. The AI model may be slow or rate-limited, try again shortly."
            st.session_state["last_error"] = msg
            if show_error:
                st.error(msg)
            return None
        except httpx.HTTPError as exc:
            st.error(f"Backend not reachable at {API} - start it with `run.ps1`. ({exc})")
            st.stop()
        if r.status_code == 401 and auth and attempt == 0:  # token expired -> log in again and retry once
            st.session_state.pop("token", None)
            continue
        break
    if r.status_code >= 400:
        detail = error_text(r.text)
        st.session_state["last_error_status"] = r.status_code
        msg = f"{r.status_code} · {detail}"
        st.session_state["last_error"] = msg
        if show_error:
            st.error(msg)
        return None
    st.session_state["last_headers"] = dict(r.headers)
    return r.json() if r.content else {}


@st.cache_data(ttl=120, show_spinner=False)
def cached(path: str):
    r = httpx.get(f"{API}{path}", timeout=120)
    return r.json() if r.status_code == 200 else None


def graph_dot(g: dict) -> str:
    """LangGraph topology -> Graphviz DOT (rendered natively by Streamlit, no CDN needed)."""
    colors = {"supervisor": "#e0e7ff", "human_approval": "#fee2e2", "responder": "#dcfce7"}
    lines = ['digraph G { rankdir=TB; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=11];']
    for n in g["nodes"]:
        shape = ', shape=oval, fillcolor="#f1f5f9"' if n.startswith("__") else f', fillcolor="{colors.get(n, "#f8fafc")}"'
        lines.append(f'"{n}" [label="{n.strip("_")}"{shape}];')
    for e in g["edges"]:
        style = ', style=dashed' if e["conditional"] else ""
        lab = f', label="{e["label"]}", fontsize=9' if e.get("label") else ""
        lines.append(f'"{e["source"]}" -> "{e["target"]}" [{style.strip(", ")}{lab}];'.replace("[, ", "["))
    return "\n".join(lines) + "}"


def show_steps(steps: list[dict]) -> None:
    for i, s in enumerate(steps or [], 1):
        with st.expander(f"🔧 Step {i}: `{s.get('tool')}`"):
            st.code(json.dumps(s.get("args", {}), indent=2), language="json")
            if s.get("observation"):
                st.caption("Observation")
                st.code(s["observation"][:1500])


# ------------------------------------------------------------------------ pages
def page_overview():
    st.markdown(f"""<div class="hero"><h1>🛒 E-commerce AI Playground</h1>
      <p>One real marketplace dataset (8 tables) → nine AI-engineering capabilities, served by FastAPI and
      explorable here. Every button below calls a live API endpoint.</p>
      {''.join(f'<span class="pill">{p}</span>' for p in ["Python · Pandas · NumPy", "FastAPI · Pydantic · JWT",
        "scikit-learn · PyTorch", "Gemini · OpenRouter", "LangChain RAG · Chroma · FAISS", "Agents · Tool calling",
        "LangGraph · HITL", "MCP server + client", "LoRA · QLoRA · PEFT"])}</div>""", unsafe_allow_html=True)
    st.write("")
    health = cached("/health") or {}
    k = cached("/data/kpis") or {}
    cur = health.get("currency", "$")
    tiles = [("Orders", "orders", compact), ("Customers", "customers", compact),
             ("GMV", "gmv", lambda v: compact(v, cur)), ("Avg order", "avg_order_value", lambda v: f"{cur}{v:,.0f}"),
             ("Delivery days", "avg_delivery_days", lambda v: f"{v:.1f}"),
             ("Late %", "late_pct", lambda v: f"{v:.1f}%"), ("Review score", "avg_review_score", lambda v: f"{v:.2f} ★")]
    for row in (tiles[:4], tiles[4:]):  # two rows, so numbers are never cut off
        for c, (label, key, fmt) in zip(st.columns(4), row):
            c.metric(label, fmt(k[key]) if k.get(key) is not None else "—",
                     help="Late % = delivered orders that arrived after the promised date" if key == "late_pct" else None)

    st.subheader("Architecture: how one question is answered")
    st.caption("Follow the dot: each box lights up as the question reaches it.")
    st.markdown(f'<div class="arch">{architecture_svg()}</div>', unsafe_allow_html=True)
    with st.container():
        st.subheader("Skills → where to look")
        st.dataframe(pd.DataFrame([
            ["Python, OOP, async", "src/ecomai/data/loader.py", "/data/profile"],
            ["FastAPI, auth, CRUD", "src/ecomai/api/", "/prompts"],
            ["ML + PyTorch", "src/ecomai/ml/", "/ml/metrics"],
            ["LLM fundamentals", "src/ecomai/llm/", "/llm/attention"],
            ["RAG + evaluation", "src/ecomai/rag/", "/rag/evaluate"],
            ["AI agents", "src/ecomai/agents/", "/agents/ask"],
            ["LangGraph", "src/ecomai/graph/workflow.py", "/graph/run"],
            ["MCP", "src/ecomai/mcp_server/", "/mcp/inspect"],
            ["Fine-tuning", "src/ecomai/finetune/", "/finetune/results"],
        ], columns=["Skill", "Code", "Endpoint"]), hide_index=True, width="stretch")
        api_link = "API docs: private in the public demo" if PUBLIC else f"API: [{API}/docs]({API}/docs)"
        st.caption(f"{api_link} · LLM configured: **{health.get('llm_configured')}** "
                   f"({health.get('llm_model')}) · Code: [{GITHUB}]({GITHUB})")


def page_data():
    page_header("🐍 Data engineering with Python, Pandas & DuckDB")
    st.caption("`DataRepository` auto-discovers the files, validates the schema, and loads tables concurrently with asyncio.")
    prof = cached("/data/profile")
    if prof:
        st.dataframe(pd.DataFrame(prof).dropna(axis=1, how="all"), hide_index=True, width="stretch")
    t1, t2, t3, t4 = st.tabs(["Revenue trend", "By state", "Categories", "Review vs delay"])
    with t1:
        df = pd.DataFrame(cached("/data/charts/monthly_revenue") or [])
        if not df.empty:
            st.altair_chart(alt.Chart(df).mark_area(opacity=.35, line=True).encode(
                x="month:T", y=alt.Y("gmv:Q", title="GMV"), tooltip=["month", "gmv", "orders"]), width="stretch")
    with t2:
        df = pd.DataFrame(cached("/data/charts/orders_by_state") or [])
        if not df.empty:
            st.altair_chart(alt.Chart(df).mark_bar().encode(
                x=alt.X("state:N", sort="-y"), y="orders:Q", color=alt.Color("late_pct:Q", scale=alt.Scale(scheme="orangered")),
                tooltip=list(df.columns)), width="stretch")
    with t3:
        df = pd.DataFrame(cached("/data/charts/category_performance") or [])
        if not df.empty:
            st.altair_chart(alt.Chart(df).mark_circle(size=240).encode(
                x="revenue:Q", y="avg_score:Q", size="items:Q", color="category:N", tooltip=list(df.columns)),
                width="stretch")
    with t4:
        df = pd.DataFrame(cached("/data/charts/review_vs_delay") or [])
        if not df.empty:
            df["share"] = df.n / df.groupby("delivery").n.transform("sum")
            st.altair_chart(alt.Chart(df).mark_bar().encode(
                x="score:O", y=alt.Y("share:Q", axis=alt.Axis(format="%")), color="delivery:N", xOffset="delivery:N"),
                width="stretch")
            st.info("Late orders concentrate in 1–2★ reviews: this is the signal the ML and agent modules exploit.")

    st.subheader("SQL console (read-only guardrail, JWT-protected)")
    sql = st.text_area("DuckDB SQL", "SELECT customer_segment, COUNT(*) AS orders,\n       ROUND(AVG(net_item_value),2) AS avg_value,\n"
                       "       ROUND(AVG(is_late::INT)*100,1) AS late_pct\nFROM order_facts GROUP BY 1 ORDER BY 2 DESC", height=130)
    if st.button("Run query", type="primary"):
        res = api("POST", "/data/sql", auth=True, json={"sql": sql})
        if res:
            st.dataframe(pd.DataFrame(res["rows"]), width="stretch")


def page_backend():
    page_header("⚙️ Backend: FastAPI")
    if PUBLIC:  # the API has no public address: visitors reach it only through this website
        st.markdown(f"The API runs privately behind this website. Every endpoint is in the code: "
                    f"**[src/ecomai/api]({GITHUB}/tree/main/src/ecomai/api)**")
    else:
        st.markdown(f"Open the interactive docs: **[{API}/docs]({API}/docs)** (OAuth2 → `{USER}` / `{PASSWORD}`)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**What's implemented**\n- Routers per domain, Pydantic v2 schemas\n- JWT auth (OAuth2 password flow), "
                    "PBKDF2 hashing\n- Middleware: request-ID, timing, sliding-window rate limiter on LLM routes\n"
                    "- Async endpoints (`asyncio.to_thread`, `gather`), SSE streaming\n- Background tasks (model training)\n"
                    "- Central exception → HTTP mapping")
        if st.button("Ping /health"):
            st.json(api("GET", "/health"))
            st.caption("Response headers from middleware")
            h = st.session_state.get("last_headers", {})
            st.json({k: v for k, v in h.items() if k.lower().startswith("x-")})
    with c2:
        st.markdown("**CRUD · Prompt library** (JSON-file repository with an async lock)")
        prompts = api("GET", "/prompts") or []
        for p in prompts:
            with st.expander(f"📝 {p['name']}  ·  `{p['id']}`"):
                new_tpl = st.text_area("template", p["template"], key=f"t{p['id']}", disabled=PUBLIC)
                if PUBLIC:
                    continue
                a, b = st.columns(2)
                if a.button("Update", key=f"u{p['id']}"):
                    api("PUT", f"/prompts/{p['id']}", auth=True, json={"name": p["name"], "template": new_tpl, "tags": p["tags"]})
                    st.rerun()
                if b.button("Delete", key=f"d{p['id']}"):
                    api("DELETE", f"/prompts/{p['id']}", auth=True)
                    st.rerun()
        if PUBLIC:
            owner_only("Creating, editing and deleting prompts")
        else:
            with st.form("new_prompt", clear_on_submit=True):
                name = st.text_input("Name")
                tpl = st.text_area("Template", "Summarise the complaints about {product}")
                if st.form_submit_button("Create") and name:
                    api("POST", "/prompts", auth=True, json={"name": name, "template": tpl, "tags": []})
                    st.rerun()


def page_ml():
    page_header("📈 Machine learning & neural networks")
    m = api("GET", "/ml/metrics") or {}
    if PUBLIC:
        owner_only("Retraining")
    elif st.button("🚀 Train / retrain all models (background task)"):
        api("POST", "/ml/train", auth=True, json={})
        st.info("Training started — refresh in ~30 s. Status: /ml/status")
    if not any(m.values()):
        st.warning("No trained models yet — click train.")
        return
    t1, t2, t3, t4, t5 = st.tabs(["Delivery-time regression", "Bad-review classification", "PyTorch MLP",
                                  "Customer segments", "Statistics & linear algebra"])
    with t1:
        d = m["delivery"]
        st.markdown(f"Best: **{d['best_model']}** · CV MAE {d['cv_mae_mean']} ± {d['cv_mae_std']} days "
                    f"(baseline MAE {d['baseline_mae']})")
        st.dataframe(pd.DataFrame(d["leaderboard"]).T, width="stretch")
        fi = pd.DataFrame(d["feature_importance"].items(), columns=["feature", "importance"])
        st.altair_chart(alt.Chart(fi).mark_bar().encode(x="importance:Q", y=alt.Y("feature:N", sort="-x")),
                        width="stretch")
        st.subheader("What-if")
        a, b, c = st.columns(3)
        dist = a.slider("Distance (km)", 0, 3500, 1200)
        w = b.slider("Weight (kg)", 0.1, 30.0, 2.0)
        n = c.slider("Items", 1, 5, 1)
        p = api("POST", "/ml/predict/delivery", json={"records": [{"distance_km": dist, "weight_kg": w, "n_items": n}]})
        if p:
            st.metric("Predicted delivery", f"{p['predictions'][0]} days")
    with t2:
        r = m["review"]
        st.markdown(f"Imbalanced target (positive rate {r['positive_rate']:.1%}) → class weights; best **{r['best_model']}**")
        lb = pd.DataFrame(r["leaderboard"]).T.drop(columns="confusion_matrix")
        st.dataframe(lb, width="stretch")
        cm = r["leaderboard"][r["best_model"]]["confusion_matrix"]
        cmdf = pd.DataFrame([(a_, p_, cm[i][j]) for i, a_ in enumerate(["ok", "bad"]) for j, p_ in enumerate(["ok", "bad"])],
                            columns=["actual", "predicted", "n"])
        order = ["ok", "bad"]
        base = alt.Chart(cmdf).encode(x=alt.X("predicted:N", sort=order, axis=alt.Axis(labelAngle=0, labelFontSize=14)),
                                      y=alt.Y("actual:N", sort=order, axis=alt.Axis(labelFontSize=14)))
        st.markdown("**Confusion matrix** (test set)")
        st.altair_chart((base.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(scheme="blues"), legend=None),
                                                 tooltip=["actual", "predicted", "n"])
                         + base.mark_text(fontSize=20, fontWeight="bold").encode(
                             text=alt.Text("n:Q", format=","),
                             color=alt.condition(alt.datum.n > cmdf.n.max() / 2, alt.value("white"), alt.value("black"))))
                        .properties(width=360, height=280), width="content")
        a, b = st.columns(2)
        dd = a.slider("Actual delivery days", 1, 60, 25)
        ed = b.slider("Promised days", 5, 40, 15)
        p = api("POST", "/ml/predict/review", json={"records": [{"delivery_days": dd, "estimated_days": ed, "is_late": int(dd > ed)}]})
        if p:
            st.progress(p["predictions"][0]["bad_review_probability"], text=f"Bad-review risk {p['predictions'][0]['bad_review_probability']:.0%}")
    with t3:
        nn = m.get("neural_review")
        if nn:
            st.code(nn["architecture"])
            st.markdown(f"{nn['n_parameters']:,} parameters · early-stopped after {nn['epochs_run']} epochs · "
                        f"ROC-AUC **{nn['test_metrics']['roc_auc']}**")
            h = pd.DataFrame(nn["history"]).melt("epoch", var_name="split", value_name="loss")
            st.altair_chart(alt.Chart(h).mark_line(point=True).encode(x="epoch:Q", y="loss:Q", color="split:N"),
                            width="stretch")
    with t4:
        s = m.get("segments")
        if s:
            st.markdown(f"K-Means on log-RFM, k chosen by silhouette → **k = {s['best_k']}**")
            sil = pd.DataFrame(s["silhouette_by_k"].items(), columns=["k", "silhouette"])
            c1, c2 = st.columns([1, 1.4])
            c1.altair_chart(alt.Chart(sil).mark_line(point=True).encode(x="k:O", y="silhouette:Q"), width="stretch")
            c2.dataframe(pd.DataFrame(s["cluster_profile"]), hide_index=True, width="stretch")
    with t5:
        stats = api("GET", "/ml/stats")
        if stats:
            t = stats["review_score_late_vs_on_time"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Avg score · late", f"{t['late_mean']:.2f}")
            c2.metric("Avg score · on time", f"{t['on_time_mean']:.2f}")
            c3.metric("Welch t-test p-value", f"{t['p_value']:.1e}", f"Cohen's d {t['cohens_d']:.2f}")
            st.markdown(f"Hand-written Welch t-test matches SciPy: **{t['matches_scipy']}** · OLS via normal equation "
                        f"matches sklearn: **{stats['ols_delivery_days']['matches_sklearn']}** · PCA via SVD matches sklearn: "
                        f"**{stats['pca']['matches_sklearn']}**")
            corr = pd.DataFrame(stats["pearson_correlation"]).reset_index().melt("index")
            st.altair_chart(alt.Chart(corr).mark_rect().encode(x="index:N", y="variable:N",
                            color=alt.Color("value:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1]))),
                            width="stretch")


def page_llm():
    page_header("🧠 LLM fundamentals")
    t = st.tabs(["Playground", "Prompt lab", "Tokenization", "Attention", "Sampling", "Context window", "Embeddings"])
    with t[0]:
        c1, c2 = st.columns([2, 1])
        with c2:
            temp = st.slider("temperature", 0.0, 2.0, 0.7, 0.1)
            top_p = st.slider("top_p", 0.05, 1.0, 0.95, 0.05)
            max_t = st.slider("max tokens", 64, 2048, 512, 64)
            system = st.text_area("System prompt", "You are a concise e-commerce analyst.", height=90)
            stream = st.toggle("Stream tokens (SSE)", True)
        with c1:
            prompt = st.text_area("Prompt", "Write 3 ideas to reduce late deliveries for a US e-commerce marketplace.", height=150)
            if st.button("Generate", type="primary"):
                body = {"prompt": prompt, "system": system, "temperature": temp, "top_p": top_p, "max_tokens": max_t}
                if stream:
                    def gen():
                        with httpx.stream("POST", f"{API}/llm/stream", json=body, timeout=120,
                                          headers=visitor_headers() | {"Authorization": f"Bearer {_token()}"}) as r:
                            if r.status_code >= 400:
                                yield f"⚠️ {error_text(r.read().decode())}"
                                return
                            for line in r.iter_lines():
                                if line.startswith("data: ") and line != "data: [DONE]":
                                    try:
                                        yield json.loads(line[6:])
                                    except ValueError:  # an older API that sends plain text
                                        yield line[6:]
                    st.write_stream(gen())
                else:
                    res = api("POST", "/llm/generate", auth=True, json=body)
                    if res:
                        if res.get("text"):
                            st.markdown(res["text"])
                        if res.get("warning"):
                            st.warning(res["warning"])
                        st.caption(f"{res['latency_s']} s")
    with t[1]:
        review = st.text_area("Customer review", "Box arrived crushed and two weeks late. I want my money back!!")
        if st.button("Compare techniques"):
            res = api("POST", "/llm/prompt-lab", auth=True, json={"review": review})
            for r in (res or {}).get("results", []):
                with st.container(border=True):
                    st.markdown(f"**{r['technique'].replace('_', ' ').title()}**")
                    st.code(r["prompt"], language="text")
                    st.json(r["output"]) if isinstance(r["output"], dict) else st.markdown(r["output"])
    with t[2]:
        text = st.text_input("Text", "The delivery arrived late and the freight was expensive - refund please!")
        res = api("POST", "/llm/tokenize", json={"text": text})
        if res:
            palette = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fbcfe8", "#ddd6fe", "#fed7aa"]
            st.markdown("".join(f'<span class="tok" style="background:{palette[i % 6]}">{tk.replace("</w>", "␣")}</span>'
                                for i, tk in enumerate(res["bpe_tokens"])), unsafe_allow_html=True)
            c = st.columns(4)
            c[0].metric("Characters", res["chars"])
            c[1].metric("Words", res["words"])
            c[2].metric("BPE tokens (from scratch)", res["bpe_count"])
            if res.get("gemini_token_count") is not None:  # only the Gemini API exposes a token counter
                c[3].metric("Gemini tokens", res["gemini_token_count"])
            st.caption(f"BPE tokenizer trained from scratch on the review corpus · vocab {res['bpe_vocab_size']}")
    with t[3]:
        txt = st.text_input("Sentence", "the seller shipped my order late again")
        h = st.select_slider("Heads", [1, 2, 4, 8], 4)
        causal = st.toggle("Causal mask (decoder)", True)
        res = api("POST", f"/llm/attention?heads={h}&causal={str(causal).lower()}", json={"text": txt})
        if res:
            head = st.slider("Head", 0, res["n_heads"] - 1, 0)
            toks = [f"{i}:{w}" for i, w in enumerate(res["tokens"])]
            rows = [(toks[i], toks[j], v) for i, r in enumerate(res["attention"][head]) for j, v in enumerate(r)]
            df = pd.DataFrame(rows, columns=["query", "key", "weight"])
            st.altair_chart(alt.Chart(df).mark_rect().encode(x=alt.X("key:N", sort=toks), y=alt.Y("query:N", sort=toks),
                            color=alt.Color("weight:Q", scale=alt.Scale(scheme="blues")), tooltip=["weight"]),
                            width="stretch")
            st.caption("softmax(QKᵀ/√dₖ)V with sinusoidal positions, implemented in NumPy (random weights).")
    with t[4]:
        c1, c2, c3 = st.columns(3)
        temp = c1.slider("Temperature", 0.05, 3.0, 1.0, 0.05)
        tk = c2.slider("top-k (0 = off)", 0, 5, 0)
        tp = c3.slider("top-p", 0.1, 1.0, 1.0, 0.05)
        res = api("POST", "/llm/sampling", json={"temperature": temp, "top_k": tk or None, "top_p": tp})
        if res:
            df = pd.DataFrame(res["distribution"].items(), columns=["next token", "p"])
            st.altair_chart(alt.Chart(df).mark_bar().encode(x=alt.X("next token:N", sort="-y"), y=alt.Y("p:Q", scale=alt.Scale(domain=[0, 1]))),
                            width="stretch")
            st.write("30 samples:", " ".join(res["samples"]))
    with t[5]:
        c1, c2, c3 = st.columns(3)
        window = c1.selectbox("Context window", [8_192, 32_768, 128_000, 1_000_000], index=3)
        doc = c2.number_input("Tokens per review", 50, 2000, 120)
        n = c3.number_input("Reviews available", 100, 200_000, 50_000)
        res = api("GET", f"/llm/context-window?window={window}&doc_tokens={doc}&n_docs={n}")
        if res:
            st.progress(min(res["docs_that_fit"] / res["docs_total"], 1.0),
                        text=f"{res['docs_that_fit']:,} of {res['docs_total']:,} reviews fit → this is why we need RAG")
    with t[6]:
        texts = st.text_area("One text per line", "package arrived late\ndelivery was delayed\nexcellent quality product\n"
                             "the item broke after two days").splitlines()
        prov = st.radio("Embedding provider", ["huggingface", "gemini", "hash"], horizontal=True)
        if st.button("Embed") and len(texts) >= 2:
            res = api("POST", "/llm/embeddings/similarity", json={"texts": texts, "provider": prov})
            if res:
                df = pd.DataFrame(res["cosine_similarity"], index=texts, columns=texts).reset_index().melt("index")
                st.altair_chart(alt.Chart(df).mark_rect().encode(x="variable:N", y="index:N", color="value:Q", tooltip=["value"])
                                + alt.Chart(df).mark_text().encode(x="variable:N", y="index:N", text=alt.Text("value:Q", format=".2f")),
                                width="stretch")
                st.caption(f"{res['dimensions']}-dimensional vectors · cosine similarity")


def page_rag():
    page_header("📚 Retrieval-Augmented Generation")
    store = st.radio("Vector store", ["chroma", "faiss"], horizontal=True)
    if PUBLIC:
        owner_only("Building the index")
    else:
        c1, c2 = st.columns([1, 3])
        if c1.button("Build / load index"):
            with st.spinner("Embedding documents…"):
                if res := api("POST", "/rag/index", auth=True, json={"store": store}, timeout=900):
                    st.json(res)
        if c2.button("Rebuild from scratch"):
            with st.spinner("Re-embedding all documents…"):
                if res := api("POST", "/rag/index", auth=True, json={"store": store, "rebuild": True}, timeout=1800):
                    st.json(res)
    q = st.text_input("Question", "What can a customer do if the order arrives more than 10 days late?")
    a, b, c = st.columns(3)
    doc_type = a.selectbox("Filter", ["any", "policy", "product", "seller", "review"])
    k = b.slider("k", 1, 10, 5)
    search = c.radio("Search", ["similarity", "mmr"], horizontal=True)
    t1, t2, t4 = st.tabs(["Ask (RAG)", "Retrieve only", "Evaluation"])
    body = {"question": q, "store": store, "k": k, "doc_type": doc_type, "search": search}
    with t1:
        if st.button("Ask", type="primary"):
            res = api("POST", "/rag/ask", auth=True, json=body)
            if res:
                st.markdown(res["answer"])
                st.caption(("⚡ Instant: saved answer · " if res.get("cached") else "")
                           + f"retrieval {res['retrieval_ms']} ms · total {res['total_ms']} ms · {res['store']}")
                st.dataframe(pd.DataFrame(res["sources"]), hide_index=True, width="stretch")
    with t2:
        if st.button("Search"):
            st.dataframe(pd.DataFrame(api("POST", "/rag/search", json=body) or []), hide_index=True, width="stretch")
    with t4:
        saved = api("GET", "/rag/evaluate/latest", show_error=False)
        if saved:
            st.caption(f"Chroma vs FAISS on the same {saved['retrieval'][0]['n_questions']} test questions "
                       f"(hit rate, MRR, latency) · last run {saved['run_at']}")
            st.dataframe(pd.DataFrame(saved["retrieval"]), hide_index=True, width="stretch")
            if saved.get("generation"):
                st.markdown("**LLM-as-judge** - answers scored by a second model")
                st.json(saved["generation"]["averages"])
                st.dataframe(pd.DataFrame(saved["generation"]["rows"]), width="stretch")
        else:
            st.info("No evaluation saved yet. Run: python -m ecomai.rag.evaluation --judge")
        if os.getenv("PUBLIC_MODE", "false").lower() != "true":  # the run itself is owner-only
            judge = st.toggle("Also run LLM-as-judge (uses ~10 AI calls)")
            if st.button("Run evaluation again"):
                with st.spinner("Running evaluation…"):
                    if api("POST", "/rag/evaluate", auth=True, json={"with_llm_judge": judge}, timeout=1800):
                        st.rerun()


TYPE_COLORS = {"policy": "#7c3aed", "product": "#0ea5e9", "seller": "#f59e0b", "review": "#10b981"}


def vector_heatmap(sp: dict) -> None:
    """The question's embedding as a grid of coloured squares (one per dimension)."""
    vec = np.array(sp["query"]["vector"])
    cols = 32
    grid = np.pad(vec, (0, (-len(vec)) % cols)).reshape(-1, cols)
    df = pd.DataFrame([(r, c_, grid[r, c_], r * cols + c_) for r in range(grid.shape[0]) for c_ in range(cols)
                       if r * cols + c_ < len(vec)], columns=["row", "col", "value", "dimension"])
    lim = float(np.abs(vec).max()) or 1.0
    st.altair_chart(alt.Chart(df).mark_rect().encode(
        x=alt.X("col:O", axis=None), y=alt.Y("row:O", axis=None),
        color=alt.Color("value:Q", scale=alt.Scale(scheme="redblue", domain=[-lim, lim], reverse=True), legend=None),
        tooltip=["dimension", alt.Tooltip("value:Q", format=".4f")]).properties(height=max(60, grid.shape[0] * 10)),
        width="stretch")


def space_figure(sp: dict, height: int = 380):
    """3-D scatter: documents by type, the question, and lines to its nearest documents."""
    import plotly.graph_objects as go

    pts = pd.DataFrame(sp["points"])
    fig = go.Figure()

    # all documents, one colour per type
    others = pts[pts["rank"].isna()]
    for doc_type, g in others.groupby("type"):
        fig.add_trace(go.Scatter3d(
            x=g["x"], y=g["y"], z=g["z"], mode="markers", name=str(doc_type),
            marker=dict(size=2.2, color=TYPE_COLORS.get(str(doc_type), "#94a3b8"), opacity=0.45),
            text=[f"<b>{doc_type}</b> · similarity {c:.2f}<br>{lbl[:100]}"
                  for c, lbl in zip(g["cosine"], g["label"])],
            hovertemplate="%{text}<extra></extra>"))

    # red lines from the question to each nearest document
    hits = pts[pts["rank"].notna()].sort_values("rank")
    q = sp["query"]
    for hx, hy, hz in zip(hits["x"], hits["y"], hits["z"]):
        fig.add_trace(go.Scatter3d(x=[q["x"], hx], y=[q["y"], hy], z=[q["z"], hz], mode="lines",
                                   line=dict(color="#dc2626", width=3), showlegend=False, hoverinfo="skip"))

    # the nearest documents, numbered
    fig.add_trace(go.Scatter3d(
        x=hits["x"], y=hits["y"], z=hits["z"], mode="markers+text", name="nearest documents",
        text=[str(int(r)) for r in hits["rank"]], textposition="top center",
        marker=dict(size=6, color=[TYPE_COLORS.get(t, "#94a3b8") for t in hits["type"]],
                    line=dict(color="#dc2626", width=2)),
        customdata=[f"<b>#{int(r)} {t}</b> · similarity {c:.2f}<br>{lbl[:130]}"
                    for r, t, c, lbl in zip(hits["rank"], hits["type"], hits["cosine"], hits["label"])],
        hovertemplate="%{customdata}<extra></extra>"))

    # the question itself
    fig.add_trace(go.Scatter3d(x=[q["x"]], y=[q["y"]], z=[q["z"]], mode="markers", name="your question",
                               marker=dict(size=9, color="#dc2626", symbol="diamond"),
                               hovertemplate="<b>your question</b><extra></extra>"))

    axis = dict(showticklabels=False, title="")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      scene=dict(xaxis=axis, yaxis=axis, zaxis=axis))
    return fig


def space_panel(sp: dict, key: str) -> None:
    """Compact 3-D view shown beside an answer in Marketplace AI."""
    st.markdown("**🧭 Where your question sits**")
    st.plotly_chart(space_figure(sp), width="stretch", key=key)
    st.caption("🔴 your question · 🟣 policy · 🔵 product · 🟠 seller · 🟢 review  \n"
               f"Your question became a {sp['dimensions']}-number vector; red lines join it to the "
               f"{len(sp['hits'])} most similar documents. Drag to rotate, hover for details.  \n"
               "_The answer itself comes from the tools listed under “How I answered this” "
               "(SQL, document search or ML models)._")
    with st.expander("Nearest documents & the vector"):
        st.dataframe(pd.DataFrame(sp["hits"])[["rank", "type", "score", "text"]]
                     .rename(columns={"score": "similarity"}), hide_index=True, width="stretch")
        st.caption(f"Your question as {sp['dimensions']} numbers (one square each):")
        vector_heatmap(sp)
        st.caption(f"The 3-D view keeps {sum(sp['explained_variance_3d']):.0%} of the variation of the "
                   f"{sp['dimensions']}-d space, so distances are approximate; similarity values are exact.")


CHART_COLORS = ["#2F5BFF", "#7C9CFF", "#0B1B3F", "#16A3B8", "#F59E0B", "#E05656", "#1F9D60", "#9B5CFF"]


def render_chart(spec: dict, key: str) -> None:
    """Draw a chart the agent made (make_chart tool) with Altair, in the site's colours."""
    df = pd.DataFrame(spec["rows"])
    if df.empty:
        return
    x, y, color, kind = spec["x"], spec["y"], spec.get("color"), spec["type"]
    xk = {"temporal": "T", "quantitative": "Q", "ordinal": "O"}.get(spec.get("x_kind"), "N")
    tips = [alt.Tooltip(c, format=",.2f") if pd.api.types.is_float_dtype(df[c]) else c for c in df.columns]
    pal = alt.Scale(range=CHART_COLORS)
    base = alt.Chart(df, title=alt.TitleParams(spec["title"], anchor="start", fontSize=15))
    if kind == "pie":
        ch = base.mark_arc(innerRadius=60, stroke="#fff").encode(
            theta=alt.Theta(f"{y}:Q", stack=True), order=alt.Order(f"{y}:Q", sort="descending"),
            color=alt.Color(f"{x}:N", scale=pal, sort=None), tooltip=tips)
        height = 340
    elif kind == "bar":
        horizontal = xk == "N" and (len(df) > 8 or df[x].astype(str).str.len().max() > 12)
        cat = alt.X(f"{x}:{xk}", sort="-y" if xk == "N" else None, title=x) if not horizontal else \
            alt.Y(f"{x}:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160))
        val = alt.Y(f"{y}:Q", title=y) if not horizontal else alt.X(f"{y}:Q", title=y)
        enc = {"x": val, "y": cat} if horizontal else {"x": cat, "y": val}
        col = alt.Color(f"{color}:N", scale=pal) if color else alt.value(CHART_COLORS[0])
        ch = base.mark_bar(cornerRadius=4).encode(**enc, color=col, tooltip=tips)
        height = max(260, 26 * df[x].nunique()) if horizontal else 340   # every label gets room
    else:
        mark = {"line": base.mark_line(point=True, strokeWidth=2.5),
                "area": base.mark_area(opacity=.35, line={"strokeWidth": 2}),
                "scatter": base.mark_circle(size=70, opacity=.75)}[kind]
        col = alt.Color(f"{color}:N", scale=pal) if color else alt.value(CHART_COLORS[0])
        ch = mark.encode(x=alt.X(f"{x}:{xk}", title=x), y=alt.Y(f"{y}:Q", title=y), color=col, tooltip=tips)
        height = 340
    try:
        st.altair_chart(ch.properties(height=height), width="stretch", height=height, key=key)
    except Exception:  # noqa: BLE001 - a chart that can't be drawn must never break the chat
        st.info("This chart couldn't be drawn, so here is its data.")
    if spec.get("note"):
        st.caption(spec["note"])
    with st.expander("Show data"):
        st.dataframe(df, hide_index=True, width="stretch")


def ask_agent(question: str, thread_id: str, path: str = "/agents/ask") -> tuple[str, list]:
    """Send one question to the agent API; returns (markdown answer with badge, tool steps). Errors stay visible."""
    res = api("POST", path, auth=True, show_error=False, json={"question": question, "thread_id": thread_id})
    if not res:
        status, err = st.session_state.get("last_error_status"), st.session_state.get("last_error") or ""
        if status in (429, 503) and " · " in err:  # usage limits: show the message itself, kindly
            return f"⏳ {err.split(' · ', 1)[1]}", []
        return f"⚠️ **Could not get an answer.**\n\n`{err}`", []
    if res.get("match") == "similar":
        badge = (f"⚡ Saved answer to a similar question: “{res['matched_question']}” "
                 f"(similarity {res['similarity']:.2f}), no tokens used")
    elif res.get("cached"):
        badge = "⚡ Instant: saved answer, no tokens used"
    else:
        badge = f"⏱ {res['latency_s']} s"
    st.session_state.last_charts = res.get("charts") or []   # drawn under the answer by the caller
    return res["answer"] + f"\n\n_{badge}_", res.get("steps", [])


EXAMPLE_QUESTIONS = [
    "Which 3 states have the highest late-delivery rate, and what does our policy offer late customers?",
    "Which product category has the worst average review score? Give numbers.",
    "If an order travels 2,000 km and weighs 5 kg, how many days will it take?",
    "Show a line chart of monthly GMV (revenue) for the last 12 complete months.",
]


def page_agents():
    page_header("🤖 AI agents with tool calling")
    st.caption("Developer view: pick the implementation and inspect every tool call. "
               "Visitors can use the simpler 🛒 Marketplace AI page.")
    mode = st.radio("Implementation", ["LangChain create_agent (with memory)", "From scratch: raw tool-calling loop (Gemini or OpenAI format)"],
                    horizontal=True)
    st.caption("Tools: get_database_schema · run_sql_query · get_business_kpis · lookup_order · search_knowledge_base · "
               "predict_delivery_days · predict_bad_review_risk")
    st.session_state.setdefault("agent_thread", uuid.uuid4().hex[:8])
    st.session_state.setdefault("agent_chat", [])
    if st.button("🆕 New conversation"):
        st.session_state.agent_thread, st.session_state.agent_chat = uuid.uuid4().hex[:8], []
        st.rerun()
    for role, content, steps in st.session_state.agent_chat:
        with st.chat_message(role):
            st.markdown(content)
            show_steps(steps)
    q = st.chat_input("Ask the ops agent…")
    st.caption("Or try an example:")
    for i, ex in enumerate(EXAMPLE_QUESTIONS):
        if st.button(ex, key=f"agent_example_{i}"):
            q = ex
    if q:
        st.session_state.agent_chat.append(("user", q, []))
        path = "/agents/ask" if mode.startswith("LangChain") else "/agents/function-calling"
        with st.spinner("Agent reasoning…"):
            answer, steps = ask_agent(q, st.session_state.agent_thread, path)
        st.session_state.agent_chat.append(("assistant", answer, steps))
        st.rerun()


def page_chat():
    page_header("🛒 Marketplace AI")
    st.markdown("Ask anything about this marketplace: **orders, deliveries, reviews, sellers, products and store "
                "policies**. The assistant looks up the real data (SQL, document search and ML models) before "
                "answering, and shows how it got there.")
    show_space = st.toggle("🧭 Show the vector space beside each answer", True,
                           help="A 3-D map of where your question lands among the documents. Uses no AI tokens.")
    st.session_state.setdefault("chat_thread", uuid.uuid4().hex[:8])
    st.session_state.setdefault("chat_history", [])
    usage = api("GET", "/agents/usage", show_error=False, timeout=10)
    if usage and usage.get("enabled"):
        if usage["global_left"] == 0:
            st.warning("Today's AI budget is used up. The suggested questions still answer instantly - "
                       "new questions are back tomorrow.")
        
    # older sessions stored tuples - convert so a code reload never breaks an open chat
    st.session_state.chat_history = [m if isinstance(m, dict) else {"role": m[0], "content": m[1], "steps": m[2]}
                                     for m in st.session_state.chat_history]

    if not st.session_state.chat_history:
        with st.chat_message("assistant"):
            st.markdown("Hi! 👋 I'm the marketplace assistant. Pick a question below or type your own.")
    for i, m in enumerate(st.session_state.chat_history):
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
                continue
            sp = m.get("space") if show_space else None
            left, right = st.columns([3, 2]) if sp else (st.container(), None)
            with left:
                st.markdown(m["content"])
                if m.get("steps"):
                    n = len(m["steps"])
                    with st.expander(f"🔍 How I answered this ({n} step{'s' if n != 1 else ''})"):
                        for j, step in enumerate(m["steps"], 1):
                            st.markdown(f"**{j}. `{step.get('tool')}`**")
                            st.code(json.dumps(step.get("args", {}), indent=2), language="json")
            if right is not None:
                with right:
                    space_panel(sp, key=f"chat_space_{i}")
            for c, spec in enumerate(m.get("charts") or []):   # full width under the answer
                render_chart(spec, key=f"chat_chart_{i}_{c}")

    q = st.chat_input("Type your question…", max_chars=500)
    st.caption("Suggested questions (answered instantly)")
    labels = ["📍 Late deliveries by state", "⭐ Worst-rated product category", "🚚 Delivery time for 2,000 km / 5 kg",
              "📊 Monthly revenue chart"]
    for i, (col, label, ex) in enumerate(zip(st.columns(len(labels)), labels, EXAMPLE_QUESTIONS)):
        if col.button(label, key=f"chat_example_{i}", help=ex, width="stretch"):
            q = ex
    if st.session_state.chat_history and st.button("🗑️ Clear chat"):
        st.session_state.chat_thread, st.session_state.chat_history = uuid.uuid4().hex[:8], []
        st.rerun()

    if q:
        st.session_state.chat_history.append({"role": "user", "content": q})
        with st.spinner("Looking it up…"):
            answer, steps = ask_agent(q, st.session_state.chat_thread)
            charts = st.session_state.pop("last_charts", [])
            # embeddings run locally: the 3-D view costs no tokens; skip quietly if the index isn't built
            space = api("POST", "/rag/space", show_error=False, timeout=120,
                        json={"question": q, "k": 5, "sample": 800}) if show_space else None
        st.session_state.chat_history.append({"role": "assistant", "content": answer, "steps": steps, "space": space,
                                              "charts": charts})
        st.rerun()


REFUND_EXAMPLE = "My order 40a5e375-be87-47f8-87a7-732711866235 arrived damaged, I want a refund"


@st.dialog("Refund approved")
def refund_approved_dialog(refund: dict, approval: dict) -> None:
    st.markdown(f"### ✅ {money(refund['amount'])} will be refunded")
    st.markdown(f"The refund goes back to the **original payment method ({refund['payment_method']})** "
                f"within **{refund.get('refund_eta', '3-5 business days')}**.")
    st.markdown(f"Order `{refund['order_id']}`  \nReference `{approval.get('reference')}`")
    st.caption("Demo only: no real money moves. In production this step would call the payment provider.")
    if st.button("Done", type="primary", width="stretch"):
        st.rerun()


DENIAL_REASONS = ["No photos of the damage were provided",
                  "The return window (30 days after delivery) has passed",
                  "Inspection found the item undamaged",
                  "A refund was already issued for this order"]


@st.dialog("Refund denied")
def refund_denied_dialog(refund: dict, approval: dict) -> None:
    st.markdown(f"### ❌ The refund of {money(refund['amount'])} was not approved")
    st.markdown(f"**Reason:** {approval.get('note') or 'Not specified'}")
    st.markdown(f"Order `{refund['order_id']}`")
    st.markdown("The customer is told the reason by email. They can reply with new information "
                "(for example, photos of the damage) to reopen the request.")
    st.caption("Demo only: no email is sent.")
    if st.button("Close", type="primary", width="stretch"):
        st.rerun()


def money(v: float) -> str:
    return f"{health_currency()}{v:,.2f}"


def health_currency() -> str:
    return (cached("/health") or {}).get("currency", "$")


def page_graph():
    page_header("🕸️ LangGraph multi-agent workflow")
    st.markdown(f'<div class="arch">{langgraph_svg()}</div>', unsafe_allow_html=True)
    g = cached("/graph/mermaid")
    if g:
        with st.expander("The graph as LangGraph compiles it (static view + Mermaid source)"):
            st.graphviz_chart(graph_dot(g))
            st.code(g["mermaid"], language="text")
    with st.container():
        st.markdown("Supervisor routes to specialist agents · SQL agent self-repairs on errors · refunds > $500 "
                    "**pause for human approval** (`interrupt`) · state is checkpointed in SQLite.")
        st.session_state.setdefault("graph_thread", uuid.uuid4().hex[:8])
        examples = ["What is the average delivery time by customer segment?",
                    "What do customers say about damaged items, and what does the returns policy allow?",
                    "Predict the delivery time for a 3 kg package travelling 1,800 km"]
        st.session_state.setdefault("graph_request_box", examples[0])
        if st.button("💳 Try the human-approval path: a refund for a damaged order"):
            st.session_state.graph_request_box = REFUND_EXAMPLE   # set before the text box is drawn
        q = st.text_area("Request", key="graph_request_box")
        if st.button("Run graph", type="primary"):
            st.session_state.graph_thread = uuid.uuid4().hex[:8]
            st.session_state.graph_res = api("POST", "/graph/run", auth=True,
                                             json={"question": q, "thread_id": st.session_state.graph_thread})
        res = st.session_state.get("graph_res")
        if res:
            st.markdown("**Trace**")
            for step in res.get("trace", []):
                st.markdown(f"→ `{step}`")
            if res["status"] == "awaiting_approval":
                rf = res["interrupt"]["refund"]
                with st.container(border=True):
                    st.markdown("#### 💳 Refund request · ⏳ waiting for human approval")
                    c1, c2 = st.columns(2)
                    c1.metric("Refund amount", money(rf["amount"]))
                    c2.metric("Paid with", rf.get("payment_method", "—").title())
                    st.markdown(f"**Order** `{rf['order_id']}` · status *{rf.get('order_status', '')}*  \n"
                                f"**Reason:** {rf['reason']}")
                    st.caption(f"Refunds over $500 need a person to approve them. You are the reviewer. "
                               f"Once approved, the money goes back to the {rf.get('payment_method', 'original payment method')} "
                               f"within {rf.get('refund_eta', '3-5 business days')}.")
                    reason = st.selectbox("If you deny it, why?", DENIAL_REASONS)
                    a, b = st.columns(2)
                    for col, ok in ((a, True), (b, False)):
                        if col.button("✅ Approve refund" if ok else "❌ Deny refund", type="primary" if ok else "secondary",
                                      width="stretch"):
                            new = api("POST", "/graph/resume", auth=True,
                                      json={"thread_id": res["thread_id"], "approved": ok,
                                            "note": "Photos checked, damage confirmed." if ok else reason})
                            if new:
                                st.session_state.graph_res = new
                                st.session_state.show_refund_popup = "approved" if ok else "denied"
                            st.rerun()
            else:
                st.success("Completed · ⚡ instant saved answer" if res.get("cached") else "Completed")
                st.markdown(res.get("answer") or "")
                appr = res.get("approval") or {}
                popup = st.session_state.pop("show_refund_popup", None)
                if popup and res.get("refund") and appr.get("by") == "human reviewer":
                    (refund_approved_dialog if appr.get("approved") else refund_denied_dialog)(res["refund"], appr)
                if res.get("sql"):
                    st.code(res["sql"], language="sql")
                with st.expander("Checkpoint history (time travel)"):
                    st.dataframe(pd.DataFrame(api("GET", f"/graph/history/{res['thread_id']}") or []), hide_index=True)


def page_mcp():
    page_header("🔌 Model Context Protocol")
    st.markdown("The same business tools are exposed through an **MCP server** (`MCPServer`, stdio + streamable HTTP). "
                "The API below acts as an **MCP client**, spawning the server as a subprocess and talking JSON-RPC.")
    info = cached("/mcp/inspect")
    if info:
        c1, c2, c3 = st.columns(3)
        c1.markdown("**Tools**")
        c1.markdown(f"**{len(info['tools'])} tools**")
        for t_ in info["tools"]:
            c1.markdown(f"`{t_['name']}`  \n<span style='font-size:0.85em;color:gray'>{t_['description']}</span>",
                        unsafe_allow_html=True)
        c2.markdown("**Resources**")
        c2.write(info["resources"])
        c3.markdown("**Prompts**")
        c3.write(info["prompts"])
        tool = st.selectbox("Call a tool", [t["name"] for t in info["tools"]], index=1)
        schema = next(t["input_schema"] for t in info["tools"] if t["name"] == tool)
        default = {k: v.get("default", "SELECT COUNT(*) FROM orders" if k == "sql" else "") for k, v in schema.get("properties", {}).items()}
        args = st.text_area("Arguments (JSON)", json.dumps(default, indent=2))
        if st.button("Call via MCP"):
            st.json(api("POST", "/mcp/call", auth=True, json={"tool": tool, "arguments": json.loads(args)}))
        uri = st.text_input("Read resource", "policy://returns_policy")
        if st.button("Read"):
            st.markdown((api("GET", "/mcp/resource", params={"uri": uri}) or {}).get("content", ""))
            q = st.text_input("Agent that only sees MCP tools", "How many sellers are in CA and what is their average review score?")
        if st.button("Run MCP agent"):
            st.json(api("POST", "/mcp/agent", auth=True, json={"question": q}))
    st.subheader("Use it from Claude Desktop / Cursor")
    st.code(json.dumps({"mcpServers": {"ecommerce-ai": {"command": "python", "args": ["-m", "ecomai.mcp_server.server"],
                        "env": {"PYTHONPATH": "C:/path/to/ai-ecommerce-playground/src",
                                "DATA_RAW_DIR": "C:/AI Project/Data/Raw"}}}}, indent=2), language="json")


def page_finetune():
    page_header("🎯 Fine-tuning with LoRA / QLoRA (PEFT)")
    st.markdown("Two experiments on the reviews: **(1)** transfer learning a pre-trained encoder for sentiment "
                "classification, **(2)** supervised instruction-tuning of a small causal LM (Qwen2.5-0.5B), optionally "
                "**distilling Gemini** as a teacher. Only ~0.1–2 % of weights are trained.")
    res = api("GET", "/finetune/results") or {}
    if not res:
        st.info("No runs yet. Try: `python -m ecomai.finetune.lora_classifier --smoke`")
    for name, r in res.items():
        with st.container(border=True):
            title = r["base_model"] if name in r["base_model"] else f"{name} · {r['base_model']}"
            st.markdown(f"### {title} · {r['method']}")
            d = r.get("data") or {}
            if d.get("dropped"):
                st.caption("Trained on distinct review texts only (no sentence in both train and test). Left out: "
                           + "; ".join(f"{k}: {v}" for k, v in d["dropped"].items()))
            if r.get("after", {}).get("accuracy", 0) >= 0.99 and d.get("deduplicated"):
                st.caption(f"Why a near-perfect score is not leakage: duplicates were removed before the split, "
                           f"so every test sentence is new to the model. The reviews are template-based "
                           f"({sum(d.get('distinct_texts', {}).values()):,} distinct texts behind "
                           f"{d.get('rows_with_text', 0):,} reviews), which makes negative vs positive easy to "
                           f"separate. Real, free-form reviews would score lower.")
            c = st.columns(4)
            c[0].metric("Trainable params", f"{r['trainable_params']:,}", f"{r['trainable_pct']}% of {r['total_params']:,}")
            c[1].metric("Train time", f"{r['train_seconds']} s")
            if "accuracy" in r["before"]:
                c[2].metric("Accuracy", r["after"]["accuracy"], f"{r['after']['accuracy'] - r['before']['accuracy']:+.3f} vs before")
                c[3].metric("Macro-F1", r["after"]["macro_f1"], f"{r['after']['macro_f1'] - r['before']['macro_f1']:+.3f}")
                hist = pd.DataFrame([h for h in r.get("log_history", []) if "loss" in h])
                if not hist.empty:
                    st.altair_chart(alt.Chart(hist).mark_line().encode(x="step:Q", y="loss:Q"), width="stretch")
            else:
                c[2].metric("Valid JSON", r["after"]["json_valid_rate"], f"{r['after']['json_valid_rate'] - r['before']['json_valid_rate']:+.2f}")
                c[3].metric("Sentiment acc.", r["after"]["sentiment_accuracy"])
                st.json(r["after"]["samples"][:1])
    txt = st.text_input("Try the fine-tuned classifier", "Late delivery. The order arrived very late, well after the estimated date.")
    if st.button("Classify"):
        out = api("POST", "/finetune/predict", json={"texts": [txt]})
        if out:  # on an error, api() already showed the message
            st.json(out)
    st.code("""# Real runs (GPU recommended - e.g. free Google Colab T4)
python -m ecomai.finetune.lora_classifier --base distilbert-base-multilingual-cased --epochs 2
python -m ecomai.finetune.lora_classifier --base neuralmind/bert-base-portuguese-cased --qlora
python -m ecomai.finetune.sft_generator --base Qwen/Qwen2.5-0.5B-Instruct --teacher gemini --rows 800 --qlora""", language="bash")


NAVIGATION = {
    "": [st.Page(page_chat, title="Marketplace AI", icon="🛒", url_path="chat")],
    "🏠 Overview": [
        st.Page(page_overview, title="Project overview", icon="🏠", url_path="overview", default=True),
        st.Page(page_data, title="Data & Python", icon="🐍", url_path="data"),
        st.Page(page_backend, title="FastAPI backend", icon="⚙️", url_path="backend"),
        st.Page(page_ml, title="ML & PyTorch", icon="📈", url_path="ml"),
        st.Page(page_llm, title="LLM fundamentals", icon="🧠", url_path="llm"),
        st.Page(page_rag, title="RAG", icon="📚", url_path="rag"),
        st.Page(page_agents, title="Agents", icon="🤖", url_path="agents"),
        st.Page(page_graph, title="LangGraph", icon="🕸️", url_path="langgraph"),
        st.Page(page_mcp, title="MCP", icon="🔌", url_path="mcp"),
        st.Page(page_finetune, title="Fine-tuning", icon="🎯", url_path="finetune"),
    ],
}

page = st.navigation(NAVIGATION, expanded=True)
with st.sidebar:
    if os.getenv("PUBLIC_MODE", "false").lower() != "true":  # don't show internal addresses to visitors
        st.caption(f"Backend: `{API}`")
    st.caption("Built by **Ajith Raju** · AI Engineer  \n"
           "[🌐 ajithraju.com](https://ajithraju.com)  \n"
           "[GitHub](https://github.com/Ajith-Suraparaju) · "
           "[LinkedIn](https://www.linkedin.com/in/rajus75/) · "
           "[Source code](https://github.com/Ajith-Suraparaju/ai-ecommerce)")
page.run()
