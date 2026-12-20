"""Semantic response cache: a question that was answered before - or a very similar one - is served
from disk with no LLM call.

How a lookup works
1. Exact match on the normalised question ("How many orders?" == "how many orders").
2. Otherwise a *semantic* match: the question is embedded (local model by default, so no API tokens)
   and compared with saved questions by cosine similarity. A saved answer is reused only if
   - similarity >= SEMANTIC_CACHE_THRESHOLD (default 0.92), and
   - the "guard signature" is identical: same numbers, IDs, state codes and direction words
     (highest/lowest, most/least, not ...; synonyms like delayed/late count as equal).
     So "2,000 km" never reuses the answer for "3,000 km".
3. Otherwise the LLM generates a fresh answer.

Only *grounded* answers are saved (the agent used a tool / RAG returned sources) - never errors,
refusals or answers produced without looking at the data.

Storage: artifacts/response_cache.json (plain JSON text). Settings via .env:
RESPONSE_CACHE=false disables everything, SEMANTIC_CACHE=false keeps exact matching only,
SEMANTIC_CACHE_THRESHOLD=0.95 makes matching stricter.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ecomai.core.config import get_settings, is_public
from ecomai.core.logging import get_logger

log = get_logger(__name__)

# Words that change the meaning of a question; they must match for a cache hit.
# Synonyms map to one canonical word, so "delayed" == "late" but "most" != "least".
GUARD_SYNONYMS = {
    "highest": "highest", "biggest": "highest", "largest": "highest", "greatest": "highest", "maximum": "highest",
    "max": "highest", "top": "highest",
    "lowest": "lowest", "smallest": "lowest", "minimum": "lowest", "min": "lowest", "bottom": "lowest",
    "most": "most", "least": "least", "fewest": "least",
    "more": "more", "less": "less", "fewer": "less",
    "best": "best", "worst": "worst",
    "late": "late", "delayed": "late", "delay": "late", "delays": "late", "overdue": "late",
    "on-time": "on-time", "punctual": "on-time", "early": "early",
    "fastest": "fastest", "quickest": "fastest", "slowest": "slowest",
    "cheapest": "cheapest", "expensive": "expensive", "priciest": "expensive",
    "average": "average", "mean": "average", "avg": "average", "median": "median",
    "total": "total", "sum": "total", "count": "count", "number": "count",
    "rate": "rate", "percentage": "rate", "percent": "rate", "share": "rate", "ratio": "rate",
    "not": "not", "no": "not", "without": "not", "except": "not", "excluding": "not",
    "only": "only", "first": "first", "last": "last", "before": "before", "after": "after",
    "above": "above", "over": "above", "below": "below", "under": "below",
    "increase": "increase", "decrease": "decrease",
}


def normalise(text: str) -> str:
    t = re.sub(r"\s+", " ", text.strip().lower())
    return t.rstrip(" ?.!")


def guard_signature(text: str) -> list[list[str]]:
    """Facts in the question that must be identical for a cached answer to be valid."""
    numbers = sorted(n.replace(",", "") for n in re.findall(r"\d+(?:[.,]\d+)*", text))
    ids = sorted(re.findall(r"\b[0-9a-f]{8,}\b", text.lower()))
    codes = sorted(re.findall(r"\b[A-Z]{2}\b", text))  # e.g. state codes CA, NY
    low = text.lower().replace("on time", "on-time").replace("how many", "count")
    words = sorted({GUARD_SYNONYMS[w] for w in re.findall(r"[a-z][a-z-]*", low) if w in GUARD_SYNONYMS})
    return [numbers, ids, codes, words]


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


# An answer that says it could not do the job is an apology, not an answer: never save it.
_UNABLE = re.compile(
    r"\b(can't|cannot|can not|unable to|couldn't|could not|isn't (currently )?(trained|available)|"
    r"(is|are) not (currently )?(trained|available)|not been trained|no data (is )?available|"
    r"don't have access|do not have access)\b", re.IGNORECASE)


def _failed_step(step: Any) -> bool:
    obs = step.get("observation") if isinstance(step, dict) else None
    return isinstance(obs, str) and obs.lstrip().startswith('{"error"')


def is_grounded(namespace: str, res: dict) -> bool:
    """Save only answers that were produced from real data, never errors or ungrounded replies."""
    if res.get("status") not in (None, "completed"):
        return False
    answer = str(res.get("answer") or "").strip()
    if not answer or answer.lower().startswith(("stopped", "error", "sorry", "i couldn't", "i could not")):
        return False
    if _UNABLE.search(answer[:400]):
        return False
    if namespace in ("agent", "function_calling"):
        # at least one tool must have SUCCEEDED - calling tools that all failed (e.g. data folder missing)
        # produces an apology, not an answer, and must never be served to other visitors
        return any(not _failed_step(step) for step in res.get("steps") or [])
    if namespace == "mcp_agent":
        return bool(res.get("mcp_tool_calls"))
    if namespace == "rag":
        return bool(res.get("sources"))
    if namespace == "graph":
        return res.get("route") not in ("general", "refund")
    return True


class ResponseCache:
    def __init__(self, path: Path | None = None, embeddings=None) -> None:
        self.path = path or get_settings().artifacts_dir / "response_cache.json"
        self._lock = threading.Lock()
        self._data: dict[str, dict] = self._load()
        self._embeddings = embeddings
        self._vectors: dict[str, np.ndarray] = {}

    # ---------------------------------------------------------------- settings
    @staticmethod
    def _flag(name: str, default: str = "true") -> bool:
        return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")

    @property
    def enabled(self) -> bool:
        return self._flag("RESPONSE_CACHE")

    @property
    def saving(self) -> bool:
        """Public mode: visitors' answers are served but not saved (no cache poisoning); the owner fills the
        cache with scripts/warm_cache.py. Override with CACHE_SAVE_ANSWERS=true/false."""
        return self._flag("CACHE_SAVE_ANSWERS", "false" if is_public() else "true")

    @property
    def semantic(self) -> bool:
        return self._flag("SEMANTIC_CACHE")

    @property
    def threshold(self) -> float:
        return float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92"))

    # ----------------------------------------------------------------- storage
    def _load(self) -> dict[str, dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def key(namespace: str, question: str, **params: Any) -> str:
        payload = _canon({"ns": namespace, "q": normalise(question), **params})
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    # -------------------------------------------------------------- embeddings
    def _model_id(self) -> str:
        s = get_settings()
        return "custom" if self._embeddings else f"{s.embedding_provider}:{s.hf_embedding_model}"

    def _embed(self, text: str) -> np.ndarray | None:
        try:
            if self._embeddings is None:
                from ecomai.rag.embeddings import get_embeddings

                self._embeddings = get_embeddings()
            v = np.asarray(self._embeddings.embed_query(normalise(text)), dtype=float)
            n = np.linalg.norm(v)
            return v / n if n else None
        except Exception as exc:  # noqa: BLE001 - never let the cache break a request
            log.warning("Semantic cache embedding failed (%s); using exact matching only", exc)
            return None

    def _vector(self, k: str, entry: dict) -> np.ndarray | None:
        if k in self._vectors:
            return self._vectors[k]
        if entry.get("vector") and entry.get("vector_model") == self._model_id():
            v = np.asarray(entry["vector"], dtype=float)
        else:  # saved before semantic matching, or the embedding model changed -> recompute
            v = self._embed(entry["question"])
            if v is None:
                return None
            entry["vector"], entry["vector_model"] = np.round(v, 5).tolist(), self._model_id()
        self._vectors[k] = v
        return v

    # ------------------------------------------------------------------ lookup
    @staticmethod
    def _hit(entry: dict, match: str, similarity: float) -> dict:
        return {**entry["response"], "cached": True, "cached_at": entry["cached_at"], "match": match,
                "similarity": round(similarity, 4), "matched_question": entry["question"]}

    def get(self, namespace: str, question: str, **params: Any) -> dict | None:
        if not self.enabled:
            return None
        entry = self._data.get(self.key(namespace, question, **params))
        if entry is not None:
            log.info("Cache hit (exact) [%s] %s", namespace, question[:60])
            return self._hit(entry, "exact", 1.0)
        return self._similar(namespace, question, params) if self.semantic else None

    def _similar(self, namespace: str, question: str, params: dict) -> dict | None:
        guard, p = _canon(guard_signature(question)), _canon(params)
        candidates = [(k, e) for k, e in self._data.items()
                      if e["namespace"] == namespace and _canon(e.get("params", {})) == p
                      and _canon(e.get("guard", guard_signature(e["question"]))) == guard]
        if not candidates:
            return None
        qv = self._embed(question)
        if qv is None:
            return None
        best_sim, best = -1.0, None
        for k, e in candidates:
            v = self._vector(k, e)
            if v is not None and v.shape == qv.shape and (sim := float(qv @ v)) > best_sim:
                best_sim, best = sim, e
        if best is not None and best_sim >= self.threshold:
            log.info("Cache hit (similar %.3f) [%s] %r ~ %r", best_sim, namespace, question[:50], best["question"][:50])
            return self._hit(best, "similar", best_sim)
        return None

    def explain(self, question: str, top: int = 5) -> list[dict]:
        """Nearest saved questions with similarity and whether the guard allows reuse (for tuning)."""
        qv, guard = self._embed(question), _canon(guard_signature(question))
        rows = []
        for k, e in self._data.items():
            v = self._vector(k, e)
            sim = float(qv @ v) if qv is not None and v is not None and v.shape == qv.shape else 0.0
            guard_ok = _canon(e.get("guard", guard_signature(e["question"]))) == guard
            rows.append({"namespace": e["namespace"], "saved_question": e["question"], "similarity": round(sim, 3),
                         "guard_ok": guard_ok, "would_reuse": guard_ok and sim >= self.threshold})
        return sorted(rows, key=lambda r: -r["similarity"])[:top]

    # ------------------------------------------------------------------- write
    def set(self, namespace: str, question: str, response: dict, **params: Any) -> None:
        if not self.enabled or not self.saving:
            return
        k = self.key(namespace, question, **params)
        entry = {"namespace": namespace, "question": question, "params": params,
                 "guard": guard_signature(question),
                 "cached_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "response": {kk: vv for kk, vv in response.items()
                              if kk not in ("cached", "cached_at", "match", "similarity", "matched_question")}}
        if self.semantic and (v := self._embed(question)) is not None:
            entry["vector"], entry["vector_model"] = np.round(v, 5).tolist(), self._model_id()
            self._vectors[k] = v
        with self._lock:
            self._data[k] = entry
            self._save()

    def remove(self, question: str) -> int:
        """Delete every saved answer to this exact question (any feature, any settings)."""
        q = normalise(question)
        with self._lock:
            keys = [k for k, v in self._data.items() if normalise(v["question"]) == q]
            for k in keys:
                del self._data[k]
                self._vectors.pop(k, None)
            self._save()
            return len(keys)

    def entries(self) -> list[tuple[str, dict]]:
        return list(self._data.items())

    def delete_key(self, key: str) -> None:
        with self._lock:
            if self._data.pop(key, None) is not None:
                self._vectors.pop(key, None)
                self._save()

    def clear(self, namespace: str | None = None) -> int:
        with self._lock:
            keys = [k for k, v in self._data.items() if namespace in (None, v["namespace"])]
            for k in keys:
                del self._data[k]
                self._vectors.pop(k, None)
            self._save()
            return len(keys)

    def stats(self) -> dict:
        by_ns: dict[str, int] = {}
        for v in self._data.values():
            by_ns[v["namespace"]] = by_ns.get(v["namespace"], 0) + 1
        return {"enabled": self.enabled, "semantic": self.semantic, "threshold": self.threshold,
                "entries": len(self._data), "by_namespace": by_ns,
                "questions": sorted({v["question"] for v in self._data.values()})}


_cache: ResponseCache | None = None


def get_cache() -> ResponseCache:
    global _cache
    if _cache is None:
        _cache = ResponseCache()
    return _cache


def cached(namespace: str, question: str, compute: Callable[[], dict], *,
           params: dict | None = None, should_store: Callable[[dict], bool] | None = None,
           before_compute: Callable[[], None] | None = None) -> dict:
    """Return a saved answer (exact or similar question), or compute, save if grounded, and return it.

    ``before_compute`` runs only on a cache miss, right before the LLM is called (used for usage limits),
    so saved answers never count against any limit.
    """
    params = params or {}
    cache = get_cache()
    hit = cache.get(namespace, question, **params)
    if hit is not None:
        return hit
    if before_compute is not None:
        before_compute()
    result = compute()
    if should_store is None:  # default: the automatic quality gate (grounded, no errors, numbers in the data)
        from ecomai.core.quality import check_answer, verification_record

        verdict = check_answer(namespace, question, result)
        if verdict.ok:
            cache.set(namespace, question, {**result, "verification": verification_record(verdict, ["auto"])},
                      **params)
        else:
            log.info("Not saved [%s] %s -> %s", namespace, question[:50], "; ".join(verdict.reasons))
    elif should_store(result):
        cache.set(namespace, question, result, **params)
    return {**result, "cached": False}
