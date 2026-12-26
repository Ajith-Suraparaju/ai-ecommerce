"""RAG, agents, LangGraph, MCP and fine-tuning endpoints."""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException

from ecomai.api.schemas import (
    AgentRequest, FinetunePredictRequest, MCPCallRequest, RAGEvalRequest, RAGIndexRequest, RAGQuery, RAGSpaceRequest,
    ResumeRequest,
)
from ecomai.api.security import User, get_current_user, require_owner
from ecomai.api.visitor import get_visitor
from ecomai.core.cache import cached, get_cache
from ecomai.core.usage import Visitor, get_limiter
from ecomai.core.config import get_settings
from ecomai.core.exceptions import ModelNotTrainedError

rag = APIRouter(prefix="/rag", tags=["5 · RAG (LangChain, Chroma, FAISS)"])
agents = APIRouter(prefix="/agents", tags=["6 · AI Agents"])
graph = APIRouter(prefix="/graph", tags=["7 · LangGraph"])
mcp = APIRouter(prefix="/mcp", tags=["8 · MCP"])
finetune = APIRouter(prefix="/finetune", tags=["9 · Fine-tuning"])
cache_router = APIRouter(prefix="/cache", tags=["Response cache"])


# ------------------------------------------------------------------- RAG
@rag.post("/index")
async def build_index(req: RAGIndexRequest, _: User = Depends(require_owner)) -> dict:
    from ecomai.rag.documents import build_corpus
    from ecomai.rag.pipeline import get_pipeline

    pipe = get_pipeline(req.store)
    docs = None
    if req.rebuild:
        docs = await asyncio.to_thread(build_corpus, req.max_reviews)
    return await asyncio.to_thread(pipe.build, docs, req.rebuild)


@rag.post("/search")
async def search(req: RAGQuery) -> list[dict]:
    from ecomai.rag.pipeline import get_pipeline

    flt = None if req.doc_type == "any" else {"type": req.doc_type}
    hits = await asyncio.to_thread(get_pipeline(req.store).retrieve, req.question, req.k, flt, req.search)
    return [{"doc_id": d.metadata.get("doc_id"), "type": d.metadata.get("type"),
             "score": None if s != s else s, "text": d.page_content} for d, s in hits]


@rag.post("/ask")
async def ask(req: RAGQuery, _: User = Depends(get_current_user), visitor: Visitor = Depends(get_visitor)) -> dict:
    from ecomai.rag.pipeline import get_pipeline

    flt = None if req.doc_type == "any" else {"type": req.doc_type}
    store = req.store or get_settings().vector_store
    return await asyncio.to_thread(
        cached, "rag", req.question,
        lambda: get_pipeline(store).answer(req.question, req.k, flt, req.search),
        params={"store": store, "k": req.k, "doc_type": req.doc_type, "search": req.search},
        before_compute=lambda: get_limiter().consume(visitor))


@rag.post("/space")
async def space(req: RAGSpaceRequest) -> dict:
    """Question + document vectors projected to 3-D, with the retrieved neighbours. No LLM call, no tokens."""
    from ecomai.rag.space import explore

    return await asyncio.to_thread(explore, req.question, req.store, req.k, req.doc_type, req.sample)


@rag.post("/evaluate")
async def evaluate(req: RAGEvalRequest, _: User = Depends(require_owner),
                   visitor: Visitor = Depends(get_visitor)) -> dict:
    """Owner only (slow; the judge uses AI calls). The result is saved for /rag/evaluate/latest."""
    from ecomai.rag.evaluation import run_and_save

    if req.with_llm_judge:
        get_limiter().consume(visitor, cost=10)
    return await asyncio.to_thread(run_and_save, tuple(req.stores), req.k, req.with_llm_judge)


@rag.get("/evaluate/latest")
def evaluate_latest() -> dict:
    """The last saved evaluation - public, costs nothing."""
    from ecomai.rag.evaluation import load_saved

    saved = load_saved()
    if saved is None:
        raise HTTPException(404, "No saved evaluation yet: run python -m ecomai.rag.evaluation")
    return saved


# ---------------------------------------------------------------- agents
@agents.post("/ask")
async def agent_ask(req: AgentRequest, _: User = Depends(get_current_user),
                    visitor: Visitor = Depends(get_visitor)) -> dict:
    from ecomai.agents.agent import get_agent

    def run() -> dict:
        from ecomai.core.exceptions import LLMUnavailableError

        try:
            agent = get_agent()
        except LLMUnavailableError:  # no key / Gemini down: saved answers still work
            agent = None
        # 1. Saved answer? Checked for EVERY question - also later questions in the same chat - so suggested
        #    and repeated questions are always free. Real follow-ups ("and for 10 kg?") don't match saved
        #    questions: the similarity threshold and the number/keyword guard prevent it.
        hit = get_cache().get("agent", req.question)
        if hit is not None:
            if agent is not None:
                agent.remember(req.thread_id, req.question, hit["answer"])
            return {**hit, "thread_id": req.thread_id}
        if agent is None:
            raise LLMUnavailableError("The AI model is unavailable right now and no saved answer matches this "
                                      "question. Try one of the suggested questions.")
        # 2. Follow-up in an ongoing chat: uses the conversation memory, counted, never saved
        if agent.history(req.thread_id):
            get_limiter().consume(visitor)
            return {**agent.ask(req.question, req.thread_id), "cached": False, "thread_id": req.thread_id}
        # 3. First question of a chat: counted, and saved if it was answered from real data
        res = cached("agent", req.question, lambda: agent.ask(req.question, req.thread_id),
                     before_compute=lambda: get_limiter().consume(visitor))
        return {**res, "thread_id": req.thread_id}

    return await asyncio.to_thread(run)


@agents.get("/usage")
async def usage(visitor: Visitor = Depends(get_visitor)) -> dict:
    """How many new AI questions this visitor has left today (saved answers are always free)."""
    return get_limiter().status(visitor)


@agents.get("/history/{thread_id}")
async def agent_history(thread_id: str) -> list[dict]:
    from ecomai.agents.agent import get_agent

    return get_agent().history(thread_id)


@agents.post("/function-calling")
async def function_calling(req: AgentRequest, _: User = Depends(get_current_user),
                           visitor: Visitor = Depends(get_visitor)) -> dict:
    from ecomai.agents.function_calling import run_function_calling_agent

    return await asyncio.to_thread(cached, "function_calling", req.question,
                                   lambda: run_function_calling_agent(req.question),
                                   before_compute=lambda: get_limiter().consume(visitor))


# ------------------------------------------------------------- LangGraph
@graph.post("/run")
async def graph_run(req: AgentRequest, _: User = Depends(get_current_user),
                    visitor: Visitor = Depends(get_visitor)) -> dict:
    from ecomai.graph.workflow import get_workflow

    # is_grounded() skips refunds (human approval is stateful) and ungrounded "general" answers.
    res = await asyncio.to_thread(
        cached, "graph", req.question, lambda: get_workflow().run(req.question, req.thread_id),
        before_compute=lambda: get_limiter().consume(visitor))
    return {**res, "thread_id": req.thread_id}


@graph.post("/resume")
async def graph_resume(req: ResumeRequest, _: User = Depends(get_current_user),
                       visitor: Visitor = Depends(get_visitor)) -> dict:
    from ecomai.graph.workflow import get_workflow

    # no limiter charge: the refund reply after approval is written without an AI call
    return await asyncio.to_thread(get_workflow().resume, req.thread_id, req.approved, req.note)


@graph.get("/mermaid")
async def graph_mermaid() -> dict:
    from ecomai.graph.workflow import CXWorkflow, get_workflow
    from ecomai.llm.fake import ScriptedChatModel

    try:
        wf = get_workflow()
    except Exception:  # noqa: BLE001 - render the topology even without an API key
        from langgraph.checkpoint.memory import InMemorySaver

        wf = CXWorkflow(llm=ScriptedChatModel(), checkpointer=InMemorySaver())
    g = wf.graph.get_graph()
    return {"mermaid": wf.mermaid(), "nodes": list(g.nodes),
            "edges": [{"source": e.source, "target": e.target, "conditional": e.conditional,
                       "label": e.data if isinstance(e.data, str) else None} for e in g.edges]}


@graph.get("/history/{thread_id}")
async def graph_history(thread_id: str) -> list[dict]:
    from ecomai.graph.workflow import get_workflow

    return await asyncio.to_thread(get_workflow().history, thread_id)


# ------------------------------------------------------------------- MCP
@mcp.get("/inspect")
async def mcp_inspect() -> dict:
    from ecomai.mcp_server.client import inspect_server

    return await inspect_server()  # spawns the MCP server over stdio


@mcp.post("/call")
async def mcp_call(req: MCPCallRequest, _: User = Depends(get_current_user)) -> dict:
    from ecomai.mcp_server.client import call_tool

    return await call_tool(req.tool, req.arguments)


@mcp.get("/resource")
async def mcp_resource(uri: str) -> dict:
    from ecomai.mcp_server.client import read_resource

    return {"uri": uri, "content": await read_resource(uri)}


@mcp.post("/agent")
async def mcp_agent(req: AgentRequest, _: User = Depends(get_current_user),
                    visitor: Visitor = Depends(get_visitor)) -> dict:
    from ecomai.mcp_server.client import run_mcp_agent

    cache = get_cache()
    if (hit := cache.get("mcp_agent", req.question)) is not None:
        return hit
    get_limiter().consume(visitor)
    res = await run_mcp_agent(req.question)
    from ecomai.core.quality import check_answer, verification_record

    verdict = check_answer("mcp_agent", req.question, res)
    if verdict.ok:
        cache.set("mcp_agent", req.question, {**res, "verification": verification_record(verdict, ["auto"])})
    return {**res, "cached": False}


# ------------------------------------------------------------- fine-tune
@finetune.get("/results")
async def ft_results() -> dict:
    root = get_settings().artifacts_dir / "finetune"
    return {p.parent.name: json.loads(p.read_text()) for p in root.glob("*/metrics.json")} if root.exists() else {}


@finetune.post("/predict")
async def ft_predict(req: FinetunePredictRequest) -> list[dict]:
    from ecomai.finetune.lora_classifier import predict

    latest = get_settings().artifacts_dir / "finetune" / "latest_classifier.json"
    if not latest.exists():
        raise ModelNotTrainedError("No fine-tuned classifier yet: run `python -m ecomai.finetune.lora_classifier`.")
    return await asyncio.to_thread(predict, req.texts)


# ------------------------------------------------------------ cache admin
@cache_router.get("/stats")
async def cache_stats() -> dict:
    return get_cache().stats()


@cache_router.delete("")
async def cache_clear(namespace: str | None = None, _: User = Depends(require_owner)) -> dict:
    return {"removed": get_cache().clear(namespace)}
