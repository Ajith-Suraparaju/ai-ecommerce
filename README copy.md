# 🛒 E-commerce AI Playground

**One marketplace dataset (1 million orders) → nine production-style AI capabilities, behind a FastAPI backend and an interactive Streamlit playground with a public chat box.**

Classical ML, a PyTorch network, LLM internals built from scratch, RAG with two vector databases and an evaluation harness, tool-calling agents (framework *and* from-scratch), a LangGraph multi-agent workflow with human-in-the-loop, an MCP server/client, and LoRA/QLoRA fine-tuning. Every capability works on the same 8-table e-commerce dataset and is reachable through a REST endpoint. Visitors can chat with the agent and **see in 3-D how their question is matched in embedding space**, while a **semantic answer cache** keeps repeated questions free.

![Chat box](docs/screenshots/10_chat_box.png)

<p align="center">
  <img src="docs/screenshots/01_overview.png" width="49%"/> <img src="docs/screenshots/07_langgraph.png" width="49%"/>
</p>

---

## 📦 Dataset

| Table | Rows | | Table | Rows |
|---|---:|---|---|---:|
| orders | 1,000,000 | | order_reviews | 933,748 |
| order_items | 2,199,819 | | geolocation | 11,500 |
| order_payment | 1,149,371 | | products | 2,000 |
| customers | 1,000,000 | | sellers | 500 |

**Headline KPIs** (computed in DuckDB): GMV **R$ 1.22 B** · average order value **R$ 1,217.56** · average delivery **7.9 days** · late deliveries **9.2 %** · average review **4.03 ★**.

---

## ✨ Highlights

| | |
|---|---|
| 💬 **Chat box** | Visitor-facing chat with the tool-calling agent. Every answer shows **how it was produced** (which tools ran, with what arguments) and, beside it, a **3-D map of the embedding space**: the question's vector, every document as a dot, and lines to its nearest neighbours. |
| ⚡ **Semantic cache** | Answers are saved; a repeated *or similar* question is served from disk with **zero LLM tokens**. Matching uses local embeddings + cosine similarity (≥ 0.92) **plus a guard**: numbers, IDs, state codes and direction words (highest/lowest, most/least…) must match, so "2,000 km" never reuses the answer for "3,000 km". Only answers grounded in a tool call or retrieved sources are saved. |
| 🧭 **Embedding visualisation** | Reads the **stored vectors straight from Chroma / FAISS**, projects 384-/768-d embeddings to 3-D with PCA (from scratch with NumPy SVD), and reports exact cosine similarities in the original space. Verified to equal the retriever's own scores. |
| 🧠 **LLMs** | Gemini via `google-genai`: sync/async/streaming (SSE), JSON-mode structured output into Pydantic, retries with exponential backoff for free-tier 429s. BPE tokenizer, multi-head attention and nucleus sampling **implemented from scratch in NumPy**. |
| 📚 **RAG** | Custom LangChain `BaseLoader` turns relational rows into documents; Markdown header-aware splitting; **Chroma *and* FAISS** behind one interface; similarity + MMR + metadata filters; citation-grounded answers; **retrieval eval (Hit@k, MRR) on an auto-labelled question set** + LLM-as-judge (faithfulness / relevance). |
| 🤖 **Agents** | 7 typed business tools (guarded text-to-SQL, semantic search, ML predictions, order lookup). Same tools used three ways: a **from-scratch ReAct loop on raw Gemini function calling**, a LangChain `create_agent` with conversation memory, and MCP. |
| 🕸️ **LangGraph** | Supervisor → specialist agents; **SQL agent self-repairs** from DB errors (cycle); refunds > R$500 **pause with `interrupt()` for human approval** and resume with `Command`; state checkpointed to **SQLite**; checkpoint history ("time travel"). |
| 🔌 **MCP** | `MCPServer` exposing tools, resources (`schema://`, `kpi://`, `policy://{name}` template) and prompts over stdio / streamable HTTP; MCP client + **adapter that turns MCP tools into LangChain tools** for an agent. Works in Claude Desktop / Cursor. |
| 🎯 **Fine-tuning** | PEFT **LoRA / QLoRA (4-bit NF4)**: (1) transfer learning a pre-trained encoder for review sentiment, (2) instruction SFT of Qwen2.5-0.5B with prompt-masked loss, optionally **distilling Gemini as a teacher**. Before/after evaluation. |
| 📈 **ML** | Delivery-time regression (4-model leaderboard, CV, permutation importance), imbalanced bad-review classification (PR-AUC, class weights), RFM K-Means (silhouette-selected k), **PyTorch MLP** (BatchNorm, dropout, early stopping, LR scheduler). Trained on a 200k-row random sample of the 1M orders for speed. Welch t-test, OLS normal equation and PCA-via-SVD written by hand and **verified against SciPy/sklearn**. |
| ⚙️ **Backend** | FastAPI routers, Pydantic v2, **JWT (OAuth2 password flow)** with automatic token renewal in the UI, middleware (request-ID, timing, sliding-window rate limiter protecting the free LLM quota), async endpoints, background training jobs, async-safe JSON CRUD, domain-exception → HTTP mapping. |
| ✅ **Quality** | **64 tests run fully offline in ~15 s** (synthetic data, hash embeddings, scripted fake LLM) · GitHub Actions CI · Docker Compose · ruff. |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    RAW[(Raw tables<br/>csv/xlsx/parquet)] --> REPO[DataRepository<br/>discover · validate · async load]
    REPO --> DUCK[(DuckDB warehouse<br/>+ order_facts view)]
    REPO --> FEAT[Feature engineering<br/>pandas · NumPy]
    FEAT --> ML[sklearn models<br/>+ PyTorch MLP]
    REPO --> DOCS[Document loaders<br/>+ splitters]
    DOCS --> VEC[(Chroma / FAISS)]
    EMB{{Local embeddings<br/>MiniLM}} -.-> VEC
    DUCK & ML & VEC --> TOOLS[[Tool layer<br/>SQL · RAG · ML]]
    TOOLS --> AG[Agents<br/>LangChain + from-scratch]
    TOOLS --> LG[LangGraph<br/>supervisor · HITL · checkpoints]
    TOOLS --> MCP[MCP server]
    GEM{{Gemini API}} --> AG & LG
    REPO --> FT[LoRA / QLoRA<br/>fine-tuning]
    CACHE[(Semantic answer cache<br/>embeddings + guard)] <--> API
    AG & LG & ML & FT & MCP --> API[FastAPI<br/>JWT · middleware · async]
    VEC -- 3-D projection --> API
    API --> UI[Streamlit playground<br/>💬 Chat box + 10 pages]
    MCP --> EXT[Claude Desktop / Cursor]
```

### How a chat question is answered

```mermaid
flowchart LR
    Q[Visitor question] --> C{Saved answer?<br/>exact, or similar ≥ 0.92<br/>with same numbers & keywords}
    C -- yes --> A1[Answer instantly<br/>0 tokens]
    C -- no --> AG[Agent plans and calls tools<br/>SQL · search · ML]
    AG --> A2[Grounded answer]
    A2 -- used real data --> S[(Save to cache)]
    Q --> V[Embed locally → nearest documents → 3-D map]
```

### LangGraph workflow

```mermaid
flowchart TD
    S([start]) --> SUP[supervisor<br/>LLM router + keyword fallback]
    SUP -- analytics --> SQL[sql_analyst]
    SQL -- error & attempts<3 --> SQL
    SUP -- knowledge --> RAG[knowledge / RAG]
    SUP -- prediction --> PRED[predictor / ML]
    SUP -- refund --> REF[refund_agent<br/>policy rules]
    REF -- "> R$500" --> HUM[human_approval<br/>interrupt]
    REF -- "≤ R$500" --> AUTO[auto_approve]
    SUP -- general --> RESP
    SQL & RAG & PRED & HUM & AUTO --> RESP[responder] --> E([end])
```

---

## 🧭 Skill map: where each topic lives

| # | Topic | Implementation | Try it |
|---|---|---|---|
| 1 | Python fundamentals, OOP, exceptions, file/JSON, NumPy/Pandas, **async** | [`data/loader.py`](src/ecomai/data/loader.py) (repository class, `asyncio.gather` loading), [`core/exceptions.py`](src/ecomai/core/exceptions.py), [`data/features.py`](src/ecomai/data/features.py) (vectorised haversine), [`core/cache.py`](src/ecomai/core/cache.py) (atomic JSON writes, thread lock) | `GET /data/profile` |
| 2 | FastAPI, REST, Pydantic, CRUD, routers, middleware, auth, async, API integration | [`api/main.py`](src/ecomai/api/main.py), [`api/security.py`](src/ecomai/api/security.py), [`api/routers/`](src/ecomai/api/routers) | `/docs` |
| 3 | Statistics, linear algebra, supervised/unsupervised, evaluation, neural nets, PyTorch | [`ml/stats.py`](src/ecomai/ml/stats.py), [`ml/classical.py`](src/ecomai/ml/classical.py), [`ml/neural.py`](src/ecomai/ml/neural.py), [`ml/base.py`](src/ecomai/ml/base.py) (ABC + template method) | `GET /ml/metrics` |
| 4 | Transformers & attention, tokenization, context windows, embeddings, temperature/sampling, prompt engineering, LLM APIs | [`llm/concepts.py`](src/ecomai/llm/concepts.py), [`llm/prompts.py`](src/ecomai/llm/prompts.py), [`llm/client.py`](src/ecomai/llm/client.py) | `POST /llm/prompt-lab` |
| 5 | Loaders, splitters, embeddings, vector DBs (Chroma + FAISS), similarity search, RAG, **RAG evaluation**, **embedding visualisation** | [`rag/documents.py`](src/ecomai/rag/documents.py), [`rag/embeddings.py`](src/ecomai/rag/embeddings.py), [`rag/pipeline.py`](src/ecomai/rag/pipeline.py), [`rag/evaluation.py`](src/ecomai/rag/evaluation.py), [`rag/space.py`](src/ecomai/rag/space.py) | `POST /rag/space` |
| 6 | Agents, tool/function calling, reasoning, memory, planning, multi-step, **semantic caching** | [`agents/tools.py`](src/ecomai/agents/tools.py), [`agents/function_calling.py`](src/ecomai/agents/function_calling.py), [`agents/agent.py`](src/ecomai/agents/agent.py), [`core/cache.py`](src/ecomai/core/cache.py) | `POST /agents/ask` |
| 7 | StateGraph, nodes/edges, conditional edges, state, checkpointing, HITL, multi-agent | [`graph/workflow.py`](src/ecomai/graph/workflow.py) | `POST /graph/run` |
| 8 | MCP architecture, servers, clients, resources/tools/prompts, MCP + agents | [`mcp_server/server.py`](src/ecomai/mcp_server/server.py), [`mcp_server/client.py`](src/ecomai/mcp_server/client.py) | `GET /mcp/inspect` |
| 9 | Pre-trained models, transfer learning, SFT, LoRA/QLoRA, PEFT, HF Transformers, evaluation | [`finetune/lora_classifier.py`](src/ecomai/finetune/lora_classifier.py), [`finetune/sft_generator.py`](src/ecomai/finetune/sft_generator.py), [`finetune/dataset.py`](src/ecomai/finetune/dataset.py) | `GET /finetune/results` |

---

## 🚀 Quickstart (Windows)

```powershell
git clone https://github.com/Ajith-Suraparaju/ai-ecommerce-playground.git
cd ai-ecommerce-playground
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy .env.example .env      # set GOOGLE_API_KEY (free: https://aistudio.google.com/apikey)
                            # and DATA_RAW_DIR, e.g. C:/path/to/data/Raw  (forward slashes)

$env:PYTHONPATH="src"
python scripts\bootstrap.py           # validate data, train ML models, build the RAG index
python scripts\warm_cache.py          # pre-generate answers for the suggested questions (once)
powershell -ExecutionPolicy Bypass -File run.ps1   # API on :8000, UI on :8501 (opens when ready)
```

`run.ps1` points to the virtual environment at the top of the file - edit `$venv` if yours lives elsewhere.

macOS / Linux: `make install bootstrap`, then `make api` and `make ui` in two terminals. Docker: `DATA_HOST_DIR="C:/path/to/data/Raw" docker compose up --build`.

No private data? `python scripts/generate_sample_data.py` writes a realistic synthetic dataset with the identical schema to `data/raw` (set `DATA_RAW_DIR=data/raw`).

**Data discovery:** the loader matches files by name (`orders.csv`, `olist_orders_dataset.csv`, `order_items.xlsx`, …). If your file names differ, drop a `table_map.json` in the data folder: `{"orders": "my_orders_file.csv", ...}`.

### Answer cache

```powershell
python scripts\warm_cache.py --stats                         # what is saved
python scripts\warm_cache.py --check "most delayed states"   # would this reuse a saved answer? (0 tokens)
python scripts\warm_cache.py --clear                         # after loading new data
```

Settings in `.env`: `SEMANTIC_CACHE_THRESHOLD=0.92` (higher = stricter), `SEMANTIC_CACHE=false` (exact matches only), `RESPONSE_CACHE=false` (off). Saved answers live in `artifacts/response_cache.json`.

### Fine-tuning runs

```bash
python -m ecomai.finetune.lora_classifier --smoke          # offline pipeline check, ~1 min on CPU
python -m ecomai.finetune.lora_classifier --base distilbert-base-multilingual-cased --epochs 2
python -m ecomai.finetune.sft_generator --base Qwen/Qwen2.5-0.5B-Instruct --teacher gemini --rows 800 --qlora   # GPU / Colab
```

### Use the MCP server from Claude Desktop

```json
{ "mcpServers": { "ecommerce-ai": {
    "command": "python", "args": ["-m", "ecomai.mcp_server.server"],
    "env": { "PYTHONPATH": "C:/path/to/ai-ecommerce-playground/src", "DATA_RAW_DIR": "C:/path/to/data/Raw" } } } }
```

---

## 📊 Results

> Model metrics below are from the bundled synthetic sample (6k orders). Re-run `scripts/bootstrap.py` on the full dataset and update this table with your numbers.

| Task | Model | Metric |
|---|---|---|
| Delivery-time regression | Random Forest (vs. linear, ridge, HGB) | MAE **2.3 days** vs 4.8 baseline · R² 0.75 |
| Bad-review (1–2★) classification, 10% positives | Logistic regression (balanced) | ROC-AUC 0.67 · PR-AUC 0.33 (3.2× the base rate) |
| Same task, PyTorch MLP | 3.4k params, early-stopped | ROC-AUC 0.67 |
| Customer segmentation | K-Means on log-RFM | k = 4 (silhouette) → Champions / Loyal-at-risk / New / Hibernating |
| Late vs on-time review score | Welch t-test | 2.64 vs 4.16 ★, p ≈ 1e-78, Cohen's d = −1.45 |
| RAG retrieval, 57 auto-labelled questions | FAISS vs Chroma | Hit@5 0.86 / 0.83 (lexical baseline embeddings) |

---

## 🧩 Design decisions

- **One tool implementation, three protocols.** Business tools are plain typed Python functions, adapted to LangChain tools, Gemini function declarations and MCP tools without duplication.
- **Agents can't hurt the database.** Text-to-SQL runs through a read-only guardrail (single `SELECT`/`WITH`, keyword deny-list, row limit). Tool errors come back as observations, so the agent can self-correct instead of crashing.
- **Cache without hallucinated reuse.** Semantic similarity alone is not trusted: in testing, "highest" vs "lowest" late-delivery rate scored 0.956 similarity, so a keyword/number guard must also match. Only grounded answers are stored, and visitors are shown which saved question was matched.
- **Free-tier aware.** Local sentence-transformer embeddings by default (no quota), Gemini embeddings optional; backoff on 429s; an API rate limiter; saved answers keep working even when the LLM is unavailable; teacher labels cached to JSONL so distillation calls the API once per review.
- **Honest visualisation.** The 3-D view is a PCA projection, so it reports how much variance it keeps and shows exact similarities from the full-dimensional space, and the chat labels which tools actually produced each answer.
- **Graceful degradation.** The router falls back to keyword rules if the LLM call fails; the whole stack (ML, RAG retrieval, MCP, LLM internals) works without an API key, and LLM endpoints return a clean 503.
- **Testable AI.** A scripted fake chat model drives agents, LangGraph (including interrupt/resume) and the MCP agent in CI. No network, no cost, deterministic.
- **Evaluation first.** Every model ships with a baseline and a leaderboard; RAG has a retrieval harness with auto-generated ground truth; fine-tuning reports before/after metrics.

## 🗂️ Project structure

```
src/ecomai/
  core/         config (pydantic-settings), logging, exceptions, semantic answer cache
  data/         schema, loader, DuckDB warehouse, feature engineering
  ml/           base class, sklearn models, PyTorch MLP, statistics
  llm/          Gemini client, prompt techniques, from-scratch internals, fake LLM
  rag/          loaders, embeddings, Chroma/FAISS pipeline, evaluation, 3-D embedding space
  agents/       tools, from-scratch function-calling agent, LangChain agent
  graph/        LangGraph multi-agent workflow
  mcp_server/   MCP server + client + LangChain adapter
  finetune/     datasets, LoRA classifier, SFT generator
  api/          FastAPI app, security, schemas, routers, CRUD store
ui/app.py       Streamlit playground: 💬 Chat box + 10 module pages
scripts/        bootstrap, cache warm-up / inspection, synthetic data generator
tests/          64 offline tests
data/knowledge  policy documents for RAG
```

## 🛣️ Roadmap

Hybrid search (BM25 + dense) with a cross-encoder re-ranker · LangSmith / OpenTelemetry tracing · Postgres + pgvector · streaming agent events over WebSocket · deploy to Cloud Run.

---

Built by **Ajith Raju** · [GitHub](https://github.com/Ajith-Suraparaju) · [LinkedIn](https://www.linkedin.com/in/rajus75/) · [Email](mailto:your-email)
