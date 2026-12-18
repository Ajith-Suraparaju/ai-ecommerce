"""LLM internals implemented from scratch in NumPy - runs without any API key.

* Byte-Pair-Encoding tokenizer trained on the customer reviews
* Scaled dot-product + multi-head self-attention (with causal mask)
* Sinusoidal positional encodings
* Temperature / top-k / top-p (nucleus) sampling
* Context-window budgeting
* Cosine similarity for embeddings
"""
from __future__ import annotations

import re
import zlib
from collections import Counter

import numpy as np


# ----------------------------------------------------------------- tokenizer
class BPETokenizer:
    """Minimal byte-pair-encoding tokenizer (the algorithm behind GPT-style vocabularies)."""

    def __init__(self, vocab_size: int = 300) -> None:
        self.vocab_size = vocab_size
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}

    @staticmethod
    def _words(text: str) -> list[str]:
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def train(self, corpus: list[str]) -> "BPETokenizer":
        words = Counter(w for t in corpus for w in self._words(t))
        splits = {w: list(w) + ["</w>"] for w in words}
        symbols = {s for sp in splits.values() for s in sp}
        while len(symbols) + len(self.merges) < self.vocab_size:
            pairs: Counter = Counter()
            for w, freq in words.items():
                sp = splits[w]
                for a, b in zip(sp, sp[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            self.merges.append(best)
            for w in splits:
                splits[w] = self._merge(splits[w], best)
        toks = sorted(symbols | {a + b for a, b in self.merges})
        self.vocab = {t: i for i, t in enumerate(toks)}
        return self

    @staticmethod
    def _merge(sp: list[str], pair: tuple[str, str]) -> list[str]:
        out, i = [], 0
        while i < len(sp):
            if i < len(sp) - 1 and (sp[i], sp[i + 1]) == pair:
                out.append(sp[i] + sp[i + 1])
                i += 2
            else:
                out.append(sp[i])
                i += 1
        return out

    def tokenize(self, text: str) -> list[str]:
        out = []
        for w in self._words(text):
            sp = list(w) + ["</w>"]
            for pair in self.merges:
                sp = self._merge(sp, pair)
            out += sp
        return out

    def encode(self, text: str) -> list[int]:
        return [self.vocab.get(t, -1) for t in self.tokenize(text)]


# ----------------------------------------------------------------- attention
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    pos = np.arange(seq_len)[:, None]
    i = np.arange(d_model)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / d_model)
    return np.where(i % 2 == 0, np.sin(angle), np.cos(angle))


def scaled_dot_product_attention(Q, K, V, causal: bool = False):
    """softmax(QK^T / sqrt(d_k)) V - returns (output, attention_weights)."""
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)
    if causal:
        n = scores.shape[-1]
        scores = np.where(np.triu(np.ones((n, n), bool), k=1), -1e9, scores)
    w = softmax(scores)
    return w @ V, w


def multi_head_self_attention(tokens: list[str], d_model: int = 32, n_heads: int = 4,
                              causal: bool = True, seed: int = 0) -> dict:
    """Random-weight transformer attention block over real tokens, for visualisation."""
    rng = np.random.default_rng(seed)
    n = len(tokens)
    # Deterministic "embeddings" per token + positional encoding
    emb = np.stack([np.random.default_rng(zlib.crc32(t.encode())).normal(size=d_model) for t in tokens])
    x = emb + positional_encoding(n, d_model)
    d_head = d_model // n_heads
    Wq, Wk, Wv, Wo = (rng.normal(scale=d_model**-0.5, size=(d_model, d_model)) for _ in range(4))
    split = lambda m: m.reshape(n, n_heads, d_head).transpose(1, 0, 2)  # noqa: E731
    out, weights = scaled_dot_product_attention(split(x @ Wq), split(x @ Wk), split(x @ Wv), causal)
    y = out.transpose(1, 0, 2).reshape(n, d_model) @ Wo
    return {"tokens": tokens, "attention": weights.round(4).tolist(), "output_shape": list(y.shape),
            "n_heads": n_heads, "d_model": d_model, "causal": causal}


# ------------------------------------------------------------------ sampling
def sampling_distribution(logits: dict[str, float], temperature: float = 1.0,
                          top_k: int | None = None, top_p: float | None = None) -> dict[str, float]:
    """Next-token probabilities after temperature, top-k and nucleus filtering."""
    toks = list(logits)
    z = np.array([logits[t] for t in toks], float) / max(temperature, 1e-6)
    p = softmax(z)
    order = np.argsort(-p)
    keep = np.ones_like(p, bool)
    if top_k:
        keep[order[top_k:]] = False
    if top_p is not None and top_p < 1:
        cum = np.cumsum(p[order])
        cutoff = np.searchsorted(cum, top_p) + 1
        keep[order[cutoff:]] = False
    p = np.where(keep, p, 0)
    p /= p.sum()
    return {t: round(float(v), 4) for t, v in sorted(zip(toks, p), key=lambda kv: -kv[1])}


def sample(dist: dict[str, float], n: int = 20, seed: int | None = None) -> list[str]:
    rng = np.random.default_rng(seed)
    return list(rng.choice(list(dist), size=n, p=list(dist.values())))


# ------------------------------------------------------------ context window
def context_budget(doc_tokens: list[int], window: int, reserved_for_prompt: int,
                   reserved_for_answer: int) -> dict:
    """Greedy packing: how many docs fit before the context window overflows."""
    budget = window - reserved_for_prompt - reserved_for_answer
    used, fit = 0, 0
    for t in doc_tokens:
        if used + t > budget:
            break
        used, fit = used + t, fit + 1
    return {"budget_tokens": budget, "docs_that_fit": fit, "docs_total": len(doc_tokens),
            "tokens_used": used, "utilisation_pct": round(100 * used / max(budget, 1), 1)}


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    v = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return v @ v.T
