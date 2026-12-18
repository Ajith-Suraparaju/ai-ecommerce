"""Embedding providers behind LangChain's ``Embeddings`` interface (strategy pattern)."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np
from langchain_core.embeddings import Embeddings

from ecomai.core.config import get_settings


class HashEmbeddings(Embeddings):
    """Deterministic, dependency-free 'hashing trick' embeddings (unigrams + bigrams).

    Not semantic - but perfect for offline tests/CI and as a lexical baseline in RAG eval.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = re.findall(r"\w+", text.lower())
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim)
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dim] += 1 if (h >> 64) % 2 else -1
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class SentenceTransformerEmbeddings(Embeddings):
    """Free local semantic embeddings (no API quota)."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=4)
def get_embeddings(provider: str | None = None) -> Embeddings:
    s = get_settings()
    provider = provider or s.embedding_provider
    if provider == "hash":
        return HashEmbeddings()
    if provider == "huggingface":
        return SentenceTransformerEmbeddings(s.hf_embedding_model)
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=f"models/{s.gemini_embedding_model}",
                                            google_api_key=s.google_api_key.get_secret_value(),
                                            output_dimensionality=768)
    raise ValueError(f"Unknown embedding provider {provider}")
