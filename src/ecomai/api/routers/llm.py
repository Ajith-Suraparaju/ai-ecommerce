"""LLM fundamentals: generation, streaming, prompt lab, tokens, attention, sampling, embeddings, prompt CRUD."""
from __future__ import annotations


import asyncio
import json
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, Depends, status
from fastapi.responses import StreamingResponse

from ecomai.api.prompt_store import store
from ecomai.api.schemas import (
    GenerateRequest, PromptLabRequest, PromptTemplateIn, PromptTemplateOut, SamplingRequest,
    SimilarityRequest, TextRequest,
)
from ecomai.api.security import User, get_current_user, require_owner
from ecomai.api.visitor import get_visitor
from ecomai.core.usage import Visitor, get_limiter
from ecomai.core.config import get_settings
from ecomai.llm import concepts
from ecomai.llm.prompts import SYSTEM_ANALYST, TECHNIQUES, ReviewInsight

router = APIRouter(prefix="/llm", tags=["4 · LLM Fundamentals"])
prompts_router = APIRouter(prefix="/prompts", tags=["2 · CRUD: Prompt Library"])


@lru_cache(maxsize=1)
def _bpe() -> concepts.BPETokenizer:
    from ecomai.data.warehouse import get_warehouse

    # only the 3,000 reviews it needs - not the whole table
    corpus = get_warehouse().query("SELECT review_comment_message FROM order_reviews "
                                   "WHERE review_comment_message IS NOT NULL", limit=3000
                                   ).review_comment_message.tolist()
    return concepts.BPETokenizer(vocab_size=400).train(corpus)


# ------------------------------------------------------------- generation
@router.post("/generate")
async def generate(req: GenerateRequest, _: User = Depends(get_current_user),
                        visitor: Visitor = Depends(get_visitor)) -> dict:
    from ecomai.llm.client import get_gemini

    get_limiter().consume(visitor)
    return await get_gemini().agenerate(req.prompt, system=req.system, temperature=req.temperature,
                                        top_p=req.top_p, top_k=req.top_k, max_tokens=req.max_tokens)


@router.post("/stream")
async def stream(req: GenerateRequest, _: User = Depends(get_current_user),
                      visitor: Visitor = Depends(get_visitor)) -> StreamingResponse:
    """Server-Sent Events token streaming."""
    from ecomai.llm.client import get_gemini

    get_limiter().consume(visitor)

    async def events():
        # each chunk is JSON-encoded so text with line breaks survives the SSE framing
        try:
            async for chunk in get_gemini().astream(req.prompt, system=req.system, temperature=req.temperature,
                                                    max_tokens=req.max_tokens):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as exc:  # noqa: BLE001 - the stream has started: report in-band, not as HTTP 500
            from ecomai.api.errors import classify

            yield f"data: {json.dumps('⚠️ ' + classify(exc)[1])}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/prompt-lab")
async def prompt_lab(req: PromptLabRequest, _: User = Depends(get_current_user),
                     visitor: Visitor = Depends(get_visitor)) -> dict:
    """Run the same review through several prompting techniques *concurrently* (asyncio.gather)."""
    from ecomai.llm.client import get_gemini

    get_limiter().consume(visitor, cost=len(req.techniques))
    gem = get_gemini()

    async def run(name: str) -> dict:
        prompt = TECHNIQUES[name](req.review)
        if name == "structured":
            obj = await asyncio.to_thread(gem.structured, prompt, ReviewInsight, system=SYSTEM_ANALYST, temperature=0)
            return {"technique": name, "prompt": prompt, "output": obj.model_dump()}
        res = await gem.agenerate(prompt, system=SYSTEM_ANALYST, temperature=0)
        return {"technique": name, "prompt": prompt, "output": res["text"], "latency_s": res["latency_s"]}

    return {"results": await asyncio.gather(*(run(t) for t in req.techniques))}


# -------------------------------------------------------------- internals
@router.post("/tokenize")
async def tokenize(req: TextRequest) -> dict:
    bpe = await asyncio.to_thread(_bpe)
    toks = bpe.tokenize(req.text)
    out = {"bpe_tokens": toks, "bpe_ids": bpe.encode(req.text), "bpe_count": len(toks),
           "bpe_vocab_size": len(bpe.vocab), "chars": len(req.text), "words": len(req.text.split())}
    if get_settings().has_llm and get_settings().llm_provider == "gemini":  # OpenRouter has no count API
        from ecomai.llm.client import get_gemini

        try:
            out["gemini_token_count"] = await asyncio.to_thread(get_gemini().count_tokens, req.text)
        except Exception as exc:  # noqa: BLE001
            out["gemini_token_count_error"] = str(exc)[:200]
    return out


@router.post("/attention")
async def attention(req: TextRequest, heads: int = 4, causal: bool = True) -> dict:
    tokens = req.text.split()[:16] or ["empty"]
    return concepts.multi_head_self_attention(tokens, n_heads=heads, causal=causal)


@router.post("/sampling")
async def sampling(req: SamplingRequest) -> dict:
    dist = concepts.sampling_distribution(req.logits, req.temperature, req.top_k, req.top_p)
    return {"distribution": dist, "samples": concepts.sample(dist, req.n_samples, seed=0)}


@router.get("/context-window")
async def context_window(window: int = 1_000_000, doc_tokens: int = 350, n_docs: int = 5000,
                         prompt_tokens: int = 800, answer_tokens: int = 2000) -> dict:
    return concepts.context_budget([doc_tokens] * n_docs, window, prompt_tokens, answer_tokens)


@router.post("/embeddings/similarity")
async def similarity(req: SimilarityRequest) -> dict:
    from ecomai.rag.embeddings import get_embeddings

    emb = get_embeddings(req.provider)
    vecs = np.array(await asyncio.to_thread(emb.embed_documents, req.texts))
    return {"texts": req.texts, "dimensions": int(vecs.shape[1]),
            "cosine_similarity": concepts.cosine_similarity_matrix(vecs).round(4).tolist()}


# ------------------------------------------------------------ prompt CRUD
@prompts_router.get("", response_model=list[PromptTemplateOut])
async def list_prompts():
    return await store.list()


@prompts_router.post("", response_model=PromptTemplateOut, status_code=status.HTTP_201_CREATED)
async def create_prompt(item: PromptTemplateIn, _: User = Depends(require_owner)):
    return await store.create(item.model_dump())


@prompts_router.get("/{pid}", response_model=PromptTemplateOut)
async def get_prompt(pid: str):
    return await store.get(pid)


@prompts_router.put("/{pid}", response_model=PromptTemplateOut)
async def update_prompt(pid: str, item: PromptTemplateIn, _: User = Depends(require_owner)):
    return await store.update(pid, item.model_dump())


@prompts_router.delete("/{pid}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_prompt(pid: str, _: User = Depends(require_owner)) -> None:
    await store.delete(pid)
