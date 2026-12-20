"""Retrieval-Augmented Generation pipeline with swappable vector stores (Chroma | FAISS).

    question -> embed -> vector search (similarity | MMR, metadata filters)
             -> context packing with numbered citations -> Gemini -> answer + sources
"""
from __future__ import annotations

import shutil
import time
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

from ecomai.core.config import get_settings
from ecomai.core.logging import get_logger, timed
from ecomai.rag.documents import build_corpus
from ecomai.rag.embeddings import get_embeddings

log = get_logger(__name__)
StoreKind = Literal["chroma", "faiss"]

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the knowledge assistant of an e-commerce marketplace. Answer ONLY from the "
     "numbered context. Cite sources inline like [1], [2]. If the context is insufficient, "
     "say so plainly. Use {currency} for money."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] ({d.metadata.get('type')}) {d.page_content}" for i, d in enumerate(docs, 1))


class RAGPipeline:
    def __init__(self, store: StoreKind | None = None, embeddings: Embeddings | None = None,
                 collection: str = "ecommerce") -> None:
        s = get_settings()
        self.kind: StoreKind = store or s.vector_store
        self.embeddings = embeddings or get_embeddings()
        self.collection = collection
        self.dir = s.vector_dir / f"{self.kind}_{collection}"
        self.vs: VectorStore | None = None

    # ------------------------------------------------------------------ index
    @timed
    def build(self, docs: list[Document] | None = None, rebuild: bool = False) -> dict[str, Any]:
        if self.dir.exists() and not rebuild:
            self.load()
            return {"store": self.kind, "status": "loaded", "path": str(self.dir)}
        docs = docs if docs is not None else build_corpus()
        docs = list({d.metadata["doc_id"]: d for d in docs}.values())  # de-duplicate
        shutil.rmtree(self.dir, ignore_errors=True)
        t0 = time.perf_counter()
        if self.kind == "chroma":
            from langchain_chroma import Chroma

            self.vs = Chroma(collection_name=self.collection, embedding_function=self.embeddings,
                             persist_directory=str(self.dir), collection_metadata={"hnsw:space": "cosine"})
            for i in range(0, len(docs), 1000):
                batch = docs[i:i + 1000]
                self.vs.add_documents(batch, ids=[d.metadata["doc_id"] for d in batch])
        else:
            from langchain_community.vectorstores import FAISS
            from langchain_community.vectorstores.utils import DistanceStrategy

            # cosine similarity == inner product of L2-normalised vectors
            self.vs = FAISS.from_documents(docs, self.embeddings, ids=[d.metadata["doc_id"] for d in docs],
                                           distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
                                           normalize_L2=True)
            self.vs.save_local(str(self.dir))
        by_type: dict[str, int] = {}
        for d in docs:
            by_type[d.metadata["type"]] = by_type.get(d.metadata["type"], 0) + 1
        return {"store": self.kind, "status": "built", "documents": len(docs), "by_type": by_type,
                "index_seconds": round(time.perf_counter() - t0, 2), "path": str(self.dir)}

    def load(self) -> "RAGPipeline":
        if self.kind == "chroma":
            from langchain_chroma import Chroma

            self.vs = Chroma(collection_name=self.collection, embedding_function=self.embeddings,
                             persist_directory=str(self.dir))
        else:
            from langchain_community.vectorstores import FAISS

            from langchain_community.vectorstores.utils import DistanceStrategy

            # index files are produced by this app only, so pickle deserialisation is trusted
            self.vs = FAISS.load_local(str(self.dir), self.embeddings, allow_dangerous_deserialization=True,
                                       distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT, normalize_L2=True)
        return self

    def _ensure(self) -> VectorStore:
        if self.vs is None:
            self.build()
        return self.vs  # type: ignore[return-value]

    # --------------------------------------------------------------- retrieve
    def retrieve(self, query: str, k: int | None = None, filter: dict | None = None,
                 search: Literal["similarity", "mmr"] = "similarity") -> list[tuple[Document, float]]:
        vs, k = self._ensure(), k or get_settings().rag_top_k
        if search == "mmr":  # diversity-aware re-ranking
            docs = vs.max_marginal_relevance_search(query, k=k, fetch_k=k * 4, filter=filter)
            return [(d, float("nan")) for d in docs]
        # Both branches return cosine similarity so scores are comparable across stores.
        if self.kind == "faiss":  # raw inner product of normalised vectors
            # FAISS filters *after* search, so scan the full index when a filter is set
            fetch_k = vs.index.ntotal if filter else k
            hits = vs.similarity_search_with_score(query, k=k, filter=filter, fetch_k=fetch_k)
        else:
            hits = vs.similarity_search_with_relevance_scores(query, k=k, filter=filter)
        return [(d, round(float(sc), 4)) for d, sc in hits]

    # ----------------------------------------------------------------- answer
    def answer(self, question: str, k: int | None = None, filter: dict | None = None,
               search: Literal["similarity", "mmr"] = "similarity", llm=None) -> dict[str, Any]:
        from ecomai.llm.client import get_chat_model

        t0 = time.perf_counter()
        hits = self.retrieve(question, k, filter, search)
        docs = [d for d, _ in hits]
        t_retrieval = time.perf_counter() - t0
        chain = RAG_PROMPT | (llm or get_chat_model(temperature=0)) | StrOutputParser()
        answer = chain.invoke({"context": format_context(docs), "question": question,
                               "currency": get_settings().currency_symbol})
        return {
            "answer": answer,
            "sources": [{"rank": i, "doc_id": d.metadata.get("doc_id"), "type": d.metadata.get("type"),
                         "score": sc, "snippet": d.page_content[:240]} for i, (d, sc) in enumerate(hits, 1)],
            "evidence": format_context(docs)[:6000],
            "retrieval_ms": round(t_retrieval * 1000, 1),
            "total_ms": round((time.perf_counter() - t0) * 1000, 1),
            "store": self.kind,
        }


_pipelines: dict[str, RAGPipeline] = {}


def get_pipeline(store: StoreKind | None = None) -> RAGPipeline:
    kind = store or get_settings().vector_store
    if kind not in _pipelines:
        _pipelines[kind] = RAGPipeline(kind)
    return _pipelines[kind]
