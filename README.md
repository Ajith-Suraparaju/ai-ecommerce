# 🛒 E-commerce AI Playground

**One 1-million-order marketplace dataset → nine production-style AI capabilities, served by a FastAPI backend and an interactive Streamlit playground, deployed with Docker and HTTPS.**

[![Live demo](https://img.shields.io/badge/Live%20demo-ai.ajithraju.com-2F5BFF?style=for-the-badge)](https://ai.ajithraju.com)
[![CI](https://github.com/Ajith-Suraparaju/ai-ecommerce/actions/workflows/ci.yml/badge.svg)](https://github.com/Ajith-Suraparaju/ai-ecommerce/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-0B1B3F)
![Tests](https://img.shields.io/badge/tests-148%20offline-2F5BFF)

Classical ML and a PyTorch network, LLM internals built from scratch, RAG over two vector databases with an evaluation harness, tool-calling agents (with a framework *and* from scratch), a LangGraph multi-agent workflow with human-in-the-loop approval, an MCP server and client, and LoRA fine-tuning. All of it runs on the same 8-table e-commerce dataset, and every capability is reachable through a REST endpoint.

**Try it now: [ai.ajithraju.com](https://ai.ajithraju.com).** Ask the marketplace assistant a question and watch it query the data, then see in 3-D where your question lands in embedding space.

![Marketplace AI: a grounded answer with the 3-D embedding view](docs/screenshots/10_chat_box.png)

<p align="center">
  <img src="docs/screenshots/01_overview.png" width="49%" alt="Project overview"/>
  <img src="docs/screenshots/11_rag_eval.png" width="49%" alt="RAG evaluation: Chroma vs FAISS"/>
</p>

---

## 📦 Dataset

| Table | Rows | | Table | Rows |
|---|---:|---|---|---:|
| orders | 1,000,000 | | order_reviews | 933,748 |
| order_items | 2,199,819 | | geolocation | 11,500 |
| order_payment | 1,149,371 | | products | 2,000 |
| customers | 1,000,000 | | sellers | 500 |

The raw files are converted once into a single compressed, typed **DuckDB file** (6.3 M rows, 302 MB, built in 45 s). The app attaches it read-only, so the server never needs the raw CSVs.

**Headline KPIs:** GMV **$1.22 B** · average order **$1,217.56** · average delivery **7.9 days** · late deliveries **9.9 %** (late ÷ delivered orders) · average review **4.03 ★**.

---

## 📊 Results on the full dataset

All numbers come from the live deployment (models trained on a 200 k-row sample of the 1 M orders).

| Task | Best model | Result |
|---|---|---|
| Delivery-time regression | Random forest (vs. linear, ridge, gradient boosting) | CV MAE **0.26 days** vs 2.51 baseline · R² **0.95** |
| Bad-review (1–2 ★) classification, 17 % positives | Histogram gradient boosting, class-weighted | ROC-AUC **0.89** · PR-AUC **0.76** (4.5× the base rate) |
| Same task, PyTorch MLP | 3,457 params, BatchNorm + dropout, early-stopped at epoch 18 | ROC-AUC **0.89** |
| Customer segmentation | K-Means on log-RFM, k by silhouette | k = 4 → Champions · Loyal-at-risk · New · Hibernating |
| Late vs on-time review score | Welch t-test (hand-written, matches SciPy) | 1.50 vs 4.32 ★ · Cohen's d = −3.77 |
| RAG retrieval, 57 auto-labelled questions | **FAISS** vs Chroma, k = 5 | Hit@5 **0.95** vs 0.86 · MRR **0.85** vs 0.77 · ~35 ms |
| RAG answers, LLM-as-judge | Second model scores faithfulness / relevance | 5 / 5 on all three criteria |
| Sentiment fine-tuning | DistilBERT (136 M) + **LoRA**, trained on CPU | **0.54 %** of weights trained · accuracy 0.47 → **1.00** |

**Read the numbers honestly**
- The delivery model leans on `estimated_days` (the promised date, known at purchase), which is why the error is so low.
- The reviews are template-based: 3,349 distinct texts behind 933,748 reviews, and all neutral reviews share one sentence. The fine-tuning pipeline therefore **deduplicates before splitting** (no sentence in both train and test), **drops classes with fewer than 30 distinct texts** and says so on the page. The perfect score reflects easy-to-separate templates, not leakage.

<p align="center"><img src="docs/screenshots/09_finetune.png" width="80%" alt="LoRA fine-tuning results"/></p>

---

## ✨ What's inside

| | |
|---|---|
| 💬 **Marketplace AI** | Public chat with the tool-calling agent. Each answer shows **how it was produced** (tools, arguments, results) and, beside it, a **3-D map of the embedding space**: the question's vector, every document as a dot, and lines to its 5 nearest neighbours. |
| ⚡ **Semantic answer cache** | Repeated *or similar* questions are answered from disk with **zero LLM calls**. Local embeddings + cosine ≥ 0.92 **plus a guard**: numbers, IDs, state codes and direction words (highest/lowest…) must match, so "2,000 km" never reuses "3,000 km". |
| ✅ **Quality gate** | Only verified answers are saved: completed, used real data, every tool succeeded, and every number in the answer appears in the tool results. Optional LLM-as-judge, consistency check and human review. |
| 🧠 **LLMs** | **Gemini** (`google-genai`) or **OpenRouter** free models with automatic fallback routing. Sync / async / streaming (SSE), structured output into Pydantic, backoff on 429s, and clear messages when a reply is empty or cut off. BPE tokenizer, multi-head attention and nucleus sampling **written from scratch in NumPy**. |
| 📚 **RAG** | Custom LangChain loader turns relational rows into documents (joins run in DuckDB); header-aware splitting; **Chroma and FAISS** behind one interface; similarity, MMR and metadata filters; citation-grounded answers; **Hit@k / MRR harness** on auto-labelled questions + LLM-as-judge. |
| 🤖 **Agents** | 7 typed business tools (guarded text-to-SQL, KPIs, order lookup, semantic search, two ML predictors). One implementation used three ways: a **from-scratch ReAct loop on raw function calling**, a LangChain agent with memory, and MCP. |
| 🕸️ **LangGraph** | Supervisor → specialist agents; the SQL agent **repairs its own queries** from database errors (a cycle); refunds over $500 **pause with `interrupt()` for human approval** (the reviewer sees the order, amount and payment method; approval promises the refund to the original payment method within 3-5 business days) and resume with `Command`; state checkpointed to SQLite with history ("time travel"). |
| 🔌 **MCP** | Server exposing tools, resources (`schema://`, `kpi://`, `policy://{name}`) and prompts over stdio / streamable HTTP; client + **adapter that turns MCP tools into LangChain tools**. Works in Claude Desktop and Cursor. |
| 🎯 **Fine-tuning** | PEFT **LoRA / QLoRA (4-bit NF4)**: (1) transfer learning a pre-trained encoder for review sentiment, (2) instruction SFT of Qwen2.5-0.5B with prompt-masked loss, optionally **distilling an LLM teacher**. Before/after evaluation. |
| 📈 **ML** | 4-model regression leaderboard with CV and permutation importance; imbalanced classification (PR-AUC, class weights); RFM K-Means; **PyTorch MLP** with early stopping and an LR scheduler. Welch t-test, OLS normal equation and PCA-via-SVD written by hand and **verified against SciPy / scikit-learn**. |
| ⚙️ **Backend** | FastAPI routers, Pydantic v2, **JWT (OAuth2 password flow)**, middleware (request ID, timing, rate limiting), async endpoints, background training jobs, domain-exception → HTTP mapping. |

---

## 🏭 Production engineering

| Concern | What the project does |
|---|---|
| **Data storage** | Raw files → one DuckDB file with validated schema and typed timestamps. On a 60 k-order test: **43 MB → 16 MB on disk**, startup + first query **1.2 s → 0.5 s**. |
| **Memory** | Feature joins and sampling run **inside DuckDB**, so Python only receives the 200 k training rows. DuckDB is capped at 1 GB and spills to disk. Training parallelism is capped: one `n_jobs=-1` call was starting 16 processes and running out of memory on a 16-core machine. Full training now peaks at ~1.8 GB. |
| **SQL safety** | Agent SQL is checked (single `SELECT` / `WITH`, keyword deny-list, row limit), runs read-only with **external file access disabled and the configuration locked**, and is interrupted after 15 s. |
| **Public mode** | Owner-only endpoints for training, indexing and prompt editing (hidden in the UI as well), names stripped from the data file, and daily limits per site / IP / visitor that reset at midnight Pacific. |
| **Graceful degradation** | Keyword router fallback when the LLM call fails; saved answers keep working when the free LLM quota is used up; LLM endpoints return a clean 503. |
| **Deployment** | Docker Compose with a separate production override: **Caddy** in front with automatic HTTPS, website and API with **no public ports**, containers restart on reboot. Live on an **Oracle Cloud Arm** server at [ai.ajithraju.com](https://ai.ajithraju.com). |
| **Testing** | **148 tests run fully offline** (synthetic data, hash embeddings, a scripted fake LLM that drives agents, LangGraph interrupt/resume and the MCP agent). GitHub Actions CI + ruff. |

---

## 🏗️ Architecture

**How one question is answered.** Follow the dot: each box lights up as the question reaches it.

<p align="center"><img src="docs/architecture.svg" width="100%" alt="Animated architecture: a visitor question flows through FastAPI, the semantic cache, LangGraph agents, the LLM and the tools, then back"/></p>

### Full component map

```mermaid
flowchart LR
    RAW[(Raw tables<br/>csv / xlsx / parquet)] --> BUILD[build_warehouse.py<br/>validate · type · compress]
    BUILD --> DUCK[(DuckDB file<br/>read-only · order_facts view)]
    DUCK --> FEAT[Features + sampling<br/>in SQL]
    FEAT --> ML[scikit-learn models<br/>+ PyTorch MLP]
    DUCK --> DOCS[Document loaders<br/>+ splitters]
    DOCS --> VEC[(Chroma / FAISS)]
    EMB{{Local embeddings<br/>multilingual MiniLM}} -.-> VEC
    DUCK & ML & VEC --> TOOLS[[Tool layer<br/>SQL · RAG · ML]]
    TOOLS --> AG[Agents<br/>LangChain + from scratch]
    TOOLS --> LG[LangGraph<br/>supervisor · HITL · checkpoints]
    TOOLS --> MCP[MCP server]
    LLM{{Gemini / OpenRouter}} --> AG & LG
    DUCK --> FT[LoRA / QLoRA<br/>fine-tuning]
    CACHE[(Semantic cache<br/>+ quality gate)] <--> API
    AG & LG & ML & FT & MCP --> API[FastAPI<br/>JWT · limits · async]
    API --> UI[Streamlit playground]
    UI --> CADDY[Caddy · HTTPS] --> WEB((ai.ajithraju.com))
    MCP --> EXT[Claude Desktop / Cursor]
```

### How a chat question is answered

```mermaid
flowchart LR
    Q[Visitor question] --> C{Saved answer?<br/>exact, or similar ≥ 0.92<br/>with same numbers and keywords}
    C -- yes --> A1[Instant answer<br/>0 LLM calls]
    C -- no --> L{Daily limit left?}
    L -- no --> M[Friendly message<br/>saved answers still work]
    L -- yes --> AG[Agent plans and calls tools<br/>SQL · search · ML]
    AG --> A2[Grounded answer]
    Q --> V[Embed locally → nearest documents → 3-D map]
```

### LangGraph workflow

```mermaid
flowchart TD
    S([start]) --> SUP[supervisor<br/>LLM router + keyword fallback]
    SUP -- analytics --> SQL[sql_analyst]
    SQL -- error and attempts < 3 --> SQL
    SUP -- knowledge --> RAG[knowledge / RAG]
    SUP -- prediction --> PRED[predictor / ML]
    SUP -- refund --> REF[refund_agent<br/>policy rules]
    REF -- "> $500" --> HUM[human_approval<br/>interrupt]
    REF -- "≤ $500" --> AUTO[auto_approve]
    SUP -- general --> RESP
    SQL & RAG & PRED & HUM & AUTO --> RESP[responder] --> E([end])
```

---

## 🧭 Skill map: where each topic lives

| # | Topic | Implementation | Endpoint |
|---|---|---|---|
| 1 | Python, OOP, exceptions, files/JSON, NumPy / pandas, **async** | [`data/loader.py`](src/ecomai/data/loader.py), [`data/warehouse.py`](src/ecomai/data/warehouse.py), [`data/features.py`](src/ecomai/data/features.py), [`core/cache.py`](src/ecomai/core/cache.py), [`scripts/build_warehouse.py`](scripts/build_warehouse.py) | `GET /data/profile` |
| 2 | FastAPI, REST, Pydantic, CRUD, routers, middleware, auth, async | [`api/main.py`](src/ecomai/api/main.py), [`api/security.py`](src/ecomai/api/security.py), [`api/routers/`](src/ecomai/api/routers), [`core/usage.py`](src/ecomai/core/usage.py) | `GET /health` |
| 3 | Statistics, linear algebra, supervised / unsupervised ML, evaluation, PyTorch | [`ml/stats.py`](src/ecomai/ml/stats.py), [`ml/classical.py`](src/ecomai/ml/classical.py), [`ml/neural.py`](src/ecomai/ml/neural.py), [`ml/base.py`](src/ecomai/ml/base.py) | `GET /ml/metrics` |
| 4 | Transformers, attention, tokenization, embeddings, sampling, prompting, LLM APIs | [`llm/concepts.py`](src/ecomai/llm/concepts.py), [`llm/prompts.py`](src/ecomai/llm/prompts.py), [`llm/client.py`](src/ecomai/llm/client.py) | `POST /llm/prompt-lab` |
| 5 | Loaders, splitters, embeddings, Chroma + FAISS, RAG, **RAG evaluation**, embedding visualisation | [`rag/documents.py`](src/ecomai/rag/documents.py), [`rag/pipeline.py`](src/ecomai/rag/pipeline.py), [`rag/evaluation.py`](src/ecomai/rag/evaluation.py), [`rag/space.py`](src/ecomai/rag/space.py) | `POST /rag/ask` |
| 6 | Agents, function calling, memory, planning, **semantic caching**, quality gate | [`agents/tools.py`](src/ecomai/agents/tools.py), [`agents/function_calling.py`](src/ecomai/agents/function_calling.py), [`agents/agent.py`](src/ecomai/agents/agent.py), [`core/quality.py`](src/ecomai/core/quality.py) | `POST /agents/ask` |
| 7 | StateGraph, conditional edges, cycles, checkpointing, HITL, multi-agent | [`graph/workflow.py`](src/ecomai/graph/workflow.py) | `POST /graph/run` |
| 8 | MCP servers, clients, resources / tools / prompts, MCP + agents | [`mcp_server/server.py`](src/ecomai/mcp_server/server.py), [`mcp_server/client.py`](src/ecomai/mcp_server/client.py) | `GET /mcp/inspect` |
| 9 | Pre-trained models, transfer learning, SFT, LoRA / QLoRA, PEFT | [`finetune/lora_classifier.py`](src/ecomai/finetune/lora_classifier.py), [`finetune/sft_generator.py`](src/ecomai/finetune/sft_generator.py), [`finetune/dataset.py`](src/ecomai/finetune/dataset.py) | `GET /finetune/results` |

---

## 🚀 Run it yourself

### With Docker (recommended)

```bash
git clone https://github.com/Ajith-Suraparaju/ai-ecommerce.git
cd ai-ecommerce
cp .env.example .env          # add OPENROUTER_API_KEY or GOOGLE_API_KEY (both have free tiers)
# put the 8 data files in data/raw  (or: python scripts/generate_sample_data.py)

docker compose build
docker compose run --rm api python scripts/bootstrap.py   # DuckDB file, ML models, search index
docker compose up -d                                       # UI → http://127.0.0.1:8501
```

**Production:** set `SITE_ADDRESS` in `.env` (your domain, or `<server-ip-with-dashes>.sslip.io`), then
`docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build`. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

### Without Docker (Windows)

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
$env:PYTHONPATH="src"
python scripts\bootstrap.py                         # builds the DuckDB file first, then models and index
powershell -ExecutionPolicy Bypass -File run.ps1   # API on :8000, UI on :8501
```

macOS / Linux: `make install bootstrap`, then `make api` and `make ui`.

**No data?** `python scripts/generate_sample_data.py` writes a synthetic dataset with the identical schema. If your file names differ, add a `table_map.json` to the data folder: `{"orders": "my_orders_file.csv", ...}`.

### Useful commands

```bash
python scripts/build_warehouse.py --status            # is the DuckDB file up to date?
python scripts/warm_cache.py                          # pre-generate verified answers for the suggested questions
python scripts/warm_cache.py --stats                  # what is saved
python -m ecomai.rag.evaluation --judge               # Chroma vs FAISS + LLM-as-judge, saved for the UI
python -m ecomai.finetune.lora_classifier --base distilbert-base-multilingual-cased --epochs 1 --max-rows 4000
pytest -q                                             # 148 tests, fully offline
```

### MCP server in Claude Desktop

```json
{ "mcpServers": { "ecommerce-ai": {
    "command": "python", "args": ["-m", "ecomai.mcp_server.server"],
    "env": { "PYTHONPATH": "C:/path/to/ai-ecommerce/src" } } } }
```

---

## 🧩 Design decisions

- **One tool implementation, three protocols.** Business tools are plain typed Python functions, adapted to LangChain tools, raw function-calling declarations and MCP tools without duplication.
- **Agents can't hurt the database.** Read-only, guarded, time-limited SQL. Tool errors come back as observations, so the agent can correct itself instead of crashing.
- **No hallucinated cache hits.** Similarity alone isn't trusted: "highest" vs "lowest" late-delivery rate scored 0.956, so numbers and direction words must also match. Only answers that pass the quality gate are stored.
- **One definition per metric.** The late rate is defined once (late ÷ delivered orders) and the same rule is given to the KPIs, the charts and the agents, with a test that keeps them in agreement.
- **Honest evaluation.** Every model has a baseline. RAG has a retrieval harness with auto-generated ground truth. Fine-tuning deduplicates before splitting and reports why classes were dropped.
- **Free-tier aware.** Local embeddings (no quota), backoff on 429s, fallback model routing, saved answers that work when the quota is gone, and a usage limiter that protects the daily budget.
- **Testable AI.** A scripted fake chat model drives agents, LangGraph (including interrupt / resume) and the MCP agent in CI. No network, no cost, deterministic.

## 🗂️ Project structure

```
src/ecomai/
  core/         settings, logging, exceptions, semantic cache, quality gate, usage limits
  data/         schema, loader, DuckDB warehouse, SQL feature engineering
  ml/           base class, scikit-learn models, PyTorch MLP, statistics
  llm/          Gemini + OpenRouter clients, prompt techniques, from-scratch internals, fake LLM
  rag/          loaders, embeddings, Chroma / FAISS pipeline, evaluation, 3-D embedding space
  agents/       tools, from-scratch function-calling agent, LangChain agent
  graph/        LangGraph multi-agent workflow
  mcp_server/   MCP server, client and LangChain adapter
  finetune/     datasets, LoRA classifier, SFT generator
  api/          FastAPI app, security, schemas, routers
ui/             Streamlit playground (app.py) and theme (theme.py)
scripts/        build_warehouse, bootstrap, warm_cache, sample-data generator
deploy/         Caddyfile (HTTPS)
tests/          148 offline tests
data/knowledge  policy documents for RAG
```

## 🛣️ Roadmap

Hybrid search (BM25 + dense) with a cross-encoder re-ranker · LangSmith / OpenTelemetry tracing · streaming agent steps over WebSocket · a free-form review dataset for a harder fine-tuning benchmark.

---

Built by **Ajith Raju**, Agentic AI Engineer · [ajithraju.com](https://ajithraju.com) · [GitHub](https://github.com/Ajith-Suraparaju) · [LinkedIn](https://www.linkedin.com/in/rajus75/) · [Live demo](https://ai.ajithraju.com)
