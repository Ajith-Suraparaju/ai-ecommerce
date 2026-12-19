"""Pre-generate answers for the playground's example questions, so visitors get them
instantly and without using any Gemini tokens.

    python scripts/warm_cache.py            # generate missing answers (skips ones already saved)
    python scripts/warm_cache.py --clear    # delete all saved answers (then run without --clear to regenerate)
    python scripts/warm_cache.py --stats    # just show what is saved
    python scripts/warm_cache.py --remove "exact question"   # delete one bad saved answer
    python scripts/warm_cache.py --check "which state has most delayed orders"
                                            # which saved answer would be reused, and why (no tokens used)

Run it again after re-running bootstrap.py on new data, with --clear, so answers stay current.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ["CACHE_SAVE_ANSWERS"] = "true"  # the owner's warm-up always saves, also in public mode

from ecomai.core.cache import cached, get_cache  # noqa: E402
from ecomai.core.config import get_settings  # noqa: E402

# Keep these identical to the example questions shown in ui/app.py
AGENT_EXAMPLES = [
    "Which 3 states have the highest late-delivery rate, and what does our policy offer late customers?",
    "Which product category has the worst average review score? Give numbers.",
    "If an order travels 2,000 km and weighs 5 kg, how many days will it take?",
]
GRAPH_EXAMPLES = [
    "What is the average delivery time by customer segment?",
    "What do customers say about damaged items, and what does the returns policy allow?",
    "Predict the delivery time for a 3 kg package travelling 1,800 km",
]
RAG_EXAMPLES = ["What can a customer do if the order arrives more than 10 days late?"]
MCP_EXAMPLES = ["How many sellers are in CA and what is their average review score?"]


def jobs():
    from ecomai.agents.agent import get_agent
    from ecomai.agents.function_calling import run_function_calling_agent
    from ecomai.graph.workflow import get_workflow
    from ecomai.mcp_server.client import run_mcp_agent
    from ecomai.rag.pipeline import get_pipeline

    store = get_settings().vector_store
    for q in AGENT_EXAMPLES:
        yield "agent", q, {}, lambda q=q: get_agent().ask(q, f"warm-{uuid.uuid4().hex[:8]}")
        yield "function_calling", q, {}, lambda q=q: run_function_calling_agent(q)
    for q in GRAPH_EXAMPLES:
        yield "graph", q, {}, lambda q=q: get_workflow().run(q, f"warm-{uuid.uuid4().hex[:8]}")
    for q in RAG_EXAMPLES:
        params = {"store": store, "k": 5, "doc_type": "any", "search": "similarity"}
        yield "rag", q, params, lambda q=q: get_pipeline(store).answer(q, 5, None, "similarity")
    for q in MCP_EXAMPLES:
        yield "mcp_agent", q, {}, lambda q=q: asyncio.run(run_mcp_agent(q))


def _root_message(exc: BaseException) -> str:
    """Unwrap exception groups (e.g. from the MCP client's TaskGroup) to show the real cause."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}" if not str(exc) else str(exc)


def _daily_limit(msg: str) -> bool:
    m = msg.lower()
    return "per-day" in m or "per day" in m or "quota is used up" in m or "free-models-per-day" in m


def main(pause: float) -> None:
    cache = get_cache()
    if not get_settings().has_llm:
        sys.exit("GOOGLE_API_KEY is not set in .env - cannot generate answers.")
    done = skipped = failed = 0
    for ns, q, params, compute in jobs():
        if cache.get(ns, q, **params) is not None:
            print(f"  = already saved  [{ns}] {q[:70]}")
            skipped += 1
            continue
        print(f"  … generating     [{ns}] {q[:70]}", flush=True)
        t0 = time.perf_counter()
        try:
            res = cached(ns, q, compute, params=params)
            if cache.get(ns, q, **params) is None:
                print(f"    - not saved: the answer did not use your data (no tool / no sources). {str(res.get('answer', ''))[:80]!r}")
                failed += 1
            else:
                print(f"    ✓ {time.perf_counter() - t0:.1f}s  {str(res.get('answer', ''))[:90]!r}")
                done += 1
        except Exception as exc:  # noqa: BLE001 - keep going with the other questions
            msg = _root_message(exc)
            print(f"    ✗ failed: {msg[:200]}")
            failed += 1
            if _daily_limit(msg):
                print("\nThe AI provider's DAILY limit is used up - stopping here (retrying today can't succeed).\n"
                      "Run this script again after the daily reset; answers already saved are skipped.")
                break
        time.sleep(pause)  # stay under the free tier's requests-per-minute limit
    print(f"\nSaved {done} new answers, {skipped} already saved, {failed} failed.")
    if failed:
        print("Failures are usually the free-tier rate limit: wait a few minutes and run the script again.")
    print(f"Cache file: {cache.path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", action="store_true", help="delete all saved answers and exit")
    ap.add_argument("--stats", action="store_true", help="show saved answers and exit")
    ap.add_argument("--pause", type=float, default=15, help="seconds to wait between questions")
    ap.add_argument("--check", metavar="QUESTION", help="show the closest saved questions and exit")
    ap.add_argument("--remove", metavar="QUESTION", help="delete the saved answer(s) to this exact question and exit")
    a = ap.parse_args()
    if a.remove:
        print(f"Removed {get_cache().remove(a.remove)} saved answer(s) for: {a.remove}")
        sys.exit(0)
    if a.check:
        c = get_cache()
        print(f"Threshold {c.threshold}  (change with SEMANTIC_CACHE_THRESHOLD in .env)\n")
        for r in c.explain(a.check):
            verdict = "REUSE" if r["would_reuse"] else ("blocked: numbers/keywords differ" if not r["guard_ok"]
                                                        else "too different")
            print(f"  {r['similarity']:.3f}  [{r['namespace']}] {r['saved_question'][:70]}  ->  {verdict}")
        sys.exit(0)
    if a.stats:
        for k, v in get_cache().stats().items():
            print(f"{k}: {v}")
        sys.exit(0)
    if a.clear:  # only clears; generate new answers with a separate run (e.g. after the daily quota resets)
        print(f"Removed {get_cache().clear()} saved answers. Run the script without --clear to generate new ones.")
        sys.exit(0)
    main(a.pause)
