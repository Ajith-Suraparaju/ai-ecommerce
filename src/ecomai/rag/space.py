"""Embedding-space explorer: makes RAG retrieval visible.

Reads the *stored* document vectors straight from the vector database (Chroma or FAISS),
embeds the question, finds its nearest neighbours, and projects everything from the
model's full dimensionality (384 for MiniLM, 768 for Gemini) down to 3-D with PCA so it can
be plotted. True cosine similarities are computed in the original space and returned
alongside the 3-D coordinates, because a 3-D projection only approximates distances.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from ecomai.core.config import get_settings
from ecomai.rag.pipeline import RAGPipeline


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def _fetch(pipe: RAGPipeline, sample: int, must_include: list[str], seed: int = 0):
    """Return (ids, vectors, metadatas, texts) for a random sample plus the given ids."""
    rng = np.random.default_rng(seed)
    vs = pipe._ensure()
    if pipe.kind == "chroma":
        col = vs._collection
        all_ids = col.get(include=[])["ids"]
        pick = set(rng.choice(all_ids, size=min(sample, len(all_ids)), replace=False).tolist()) | set(must_include)
        res = col.get(ids=list(pick), include=["embeddings", "metadatas", "documents"])
        return res["ids"], np.asarray(res["embeddings"], dtype=float), res["metadatas"], res["documents"]
    # FAISS: vectors live in the index, documents in the docstore
    pos_of = {doc_id: pos for pos, doc_id in vs.index_to_docstore_id.items()}
    n = vs.index.ntotal
    positions = set(rng.choice(n, size=min(sample, n), replace=False).tolist())
    positions |= {pos_of[i] for i in must_include if i in pos_of}
    positions = sorted(positions)
    vectors = np.vstack([vs.index.reconstruct(int(p)) for p in positions]).astype(float)
    ids = [vs.index_to_docstore_id[p] for p in positions]
    docs = [vs.docstore.search(i) for i in ids]
    return ids, vectors, [d.metadata for d in docs], [d.page_content for d in docs]


def explore(question: str, store: str | None = None, k: int = 5, doc_type: str = "any",
            sample: int = 1500) -> dict[str, Any]:
    from ecomai.rag.pipeline import get_pipeline

    pipe = get_pipeline(store)
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    q = np.asarray(pipe.embeddings.embed_query(question), dtype=float)
    timings["embed_question_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    t0 = time.perf_counter()
    flt = None if doc_type == "any" else {"type": doc_type}
    hits = pipe.retrieve(question, k=k, filter=flt)
    timings["vector_search_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    hit_rank = {d.metadata["doc_id"]: r for r, (d, _) in enumerate(hits, 1)}

    t0 = time.perf_counter()
    ids, vectors, metas, texts = _fetch(pipe, sample, list(hit_rank))
    V, qn = _normalise(vectors), _normalise(q[None, :])[0]
    cosine = V @ qn                                    # similarity in the ORIGINAL space

    # PCA to 3-D: centre on the documents, SVD, project documents and question with the same axes
    mean = V.mean(axis=0)
    _, S, Vt = np.linalg.svd(V - mean, full_matrices=False)
    axes = Vt[:3]
    xyz = (V - mean) @ axes.T
    q_xyz = (qn - mean) @ axes.T
    explained = (S[:3] ** 2) / (S ** 2).sum()
    timings["projection_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    s = get_settings()
    points = [{
        "doc_id": i, "type": (m or {}).get("type", "?"), "label": (t or "")[:160],
        "x": round(float(a), 4), "y": round(float(b), 4), "z": round(float(c), 4),
        "cosine": round(float(cs), 4), "rank": hit_rank.get(i),
    } for i, m, t, (a, b, c), cs in zip(ids, metas, texts, xyz, cosine)]
    return {
        "embedding_model": s.hf_embedding_model if s.embedding_provider == "huggingface"
        else f"{s.embedding_provider} embeddings",
        "dimensions": int(q.shape[0]),
        "store": pipe.kind,
        "n_points": len(points),
        "explained_variance_3d": [round(float(e), 4) for e in explained],
        "query": {"text": question, "x": float(q_xyz[0]), "y": float(q_xyz[1]), "z": float(q_xyz[2]),
                  "vector": np.round(q, 4).tolist(), "norm": round(float(np.linalg.norm(q)), 4)},
        "hits": [{"rank": r, "doc_id": d.metadata.get("doc_id"), "type": d.metadata.get("type"),
                  "score": sc, "text": d.page_content[:300]} for r, (d, sc) in enumerate(hits, 1)],
        "points": points,
        "timings_ms": timings,
    }
