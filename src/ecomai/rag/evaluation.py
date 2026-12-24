"""RAG evaluation.

Retrieval  : Hit@k, MRR and latency on an auto-generated, labelled question set
             (ground truth comes from the database, so no manual labelling needed).
Generation : LLM-as-a-judge scoring faithfulness (grounded in context?) and answer
             relevance, returned as a validated Pydantic object.
"""
from __future__ import annotations

import random
import statistics
import time
from typing import Any

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from ecomai.rag.pipeline import RAGPipeline, format_context

POLICY_QUESTIONS = [
    ("How many days do customers have to return a product?", "returns_policy.md"),
    ("Who pays the return shipping when an item arrives damaged?", "returns_policy.md"),
    ("Which refunds need supervisor approval?", "returns_policy.md"),
    ("When is an order considered late?", "shipping_policy.md"),
    ("What happens if a package has no tracking update for 15 days?", "shipping_policy.md"),
    ("What late delivery rate must sellers stay under?", "seller_guidelines.md"),
    ("When is a seller placed on a performance improvement plan?", "seller_guidelines.md"),
]


def make_eval_set(docs: list[Document], n_per_type: int = 25, seed: int = 7) -> list[dict]:
    rnd = random.Random(seed)
    products = [d for d in docs if d.metadata["type"] == "product"]
    sellers = [d for d in docs if d.metadata["type"] == "seller"]
    qs = [{"question": q, "expected": f"policy:{src}", "kind": "policy"} for q, src in POLICY_QUESTIONS]
    for d in rnd.sample(products, min(n_per_type, len(products))):
        qs.append({"question": f"What is the price and rating of {d.metadata['product_name']}?",
                   "expected": d.metadata["doc_id"], "kind": "product"})
    for d in rnd.sample(sellers, min(n_per_type, len(sellers))):
        qs.append({"question": f"How is the seller {d.metadata['seller_name']} performing?",
                   "expected": d.metadata["doc_id"], "kind": "seller"})
    return qs


def _match(doc_id: str, expected: str) -> bool:
    return doc_id.startswith(expected) if expected.startswith("policy:") else doc_id == expected


def evaluate_retrieval(pipe: RAGPipeline, questions: list[dict], k: int = 5) -> dict[str, Any]:
    hits, rr, lat, per_kind = [], [], [], {}
    for q in questions:
        t0 = time.perf_counter()
        ids = [d.metadata["doc_id"] for d, _ in pipe.retrieve(q["question"], k=k)]
        lat.append((time.perf_counter() - t0) * 1000)
        rank = next((i for i, x in enumerate(ids, 1) if _match(x, q["expected"])), None)
        hits.append(rank is not None)
        rr.append(1 / rank if rank else 0.0)
        per_kind.setdefault(q["kind"], []).append(rank is not None)
    return {
        "store": pipe.kind, "k": k, "n_questions": len(questions),
        f"hit_rate@{k}": round(sum(hits) / len(hits), 3),
        "mrr": round(statistics.mean(rr), 3),
        "latency_ms_p50": round(statistics.median(lat), 2),
        "hit_rate_by_kind": {kk: round(sum(v) / len(v), 3) for kk, v in per_kind.items()},
    }


class JudgeScore(BaseModel):
    faithfulness: int = Field(ge=1, le=5, description="Is every claim supported by the context?")
    answer_relevance: int = Field(ge=1, le=5, description="Does it answer the question?")
    context_relevance: int = Field(ge=1, le=5, description="Was the retrieved context useful?")
    reasoning: str


JUDGE_PROMPT = """You are a strict RAG evaluator. Score 1-5.
Question: {question}
Retrieved context:
{context}
Answer: {answer}"""


def judge_answer(question: str, answer: str, contexts: list[Document]) -> JudgeScore:
    from ecomai.llm.client import get_gemini

    return get_gemini().structured(
        JUDGE_PROMPT.format(question=question, context=format_context(contexts), answer=answer),
        JudgeScore, temperature=0)


def evaluate_generation(pipe: RAGPipeline, questions: list[dict], n: int = 5) -> dict[str, Any]:
    rows = []
    for q in questions[:n]:
        res = pipe.answer(q["question"])
        ctx = [d for d, _ in pipe.retrieve(q["question"])]
        score = judge_answer(q["question"], res["answer"], ctx)
        rows.append({"question": q["question"], "answer": res["answer"], **score.model_dump()})
    avg = {m: round(statistics.mean(r[m] for r in rows), 2)
           for m in ("faithfulness", "answer_relevance", "context_relevance")}
    return {"averages": avg, "rows": rows}


# ------------------------------------------------------------------ saved results
def results_path():
    from ecomai.core.config import get_settings

    return get_settings().artifacts_dir / "rag_eval.json"


def run_and_save(stores: tuple[str, ...] = ("chroma", "faiss"), k: int = 5, judge: bool = False) -> dict[str, Any]:
    """Run the evaluation and keep the result, so visitors of the public demo can see it
    without starting the (slow, AI-call-using) run themselves."""
    import json
    from datetime import datetime, timezone

    from ecomai.rag.documents import build_corpus
    from ecomai.rag.pipeline import get_pipeline

    qs = make_eval_set(build_corpus())
    out: dict[str, Any] = {"retrieval": [evaluate_retrieval(get_pipeline(s), qs, k) for s in stores]}
    if judge:
        out["generation"] = evaluate_generation(get_pipeline(stores[0]), qs, n=5)
    out["run_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    path = results_path()
    old = json.loads(path.read_text()) if path.exists() else {}
    if not judge and "generation" in old:          # a retrieval-only run keeps the last judge scores
        out["generation"] = old["generation"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def load_saved() -> dict[str, Any] | None:
    import json

    path = results_path()
    return json.loads(path.read_text()) if path.exists() else None


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Evaluate Chroma vs FAISS retrieval and save the result")
    ap.add_argument("--judge", action="store_true", help="also score 5 answers with LLM-as-judge (~10 AI calls)")
    ap.add_argument("-k", type=int, default=5)
    res = run_and_save(k=ap.parse_args().k, judge=ap.parse_args().judge)
    print(json.dumps(res["retrieval"], indent=2))
    print(f"Saved to {results_path()}")
