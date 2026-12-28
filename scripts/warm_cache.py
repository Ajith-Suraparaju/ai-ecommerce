"""Pre-generate answers for the playground's example questions - and save ONLY verified ones.

Every answer must pass the quality gate before it is saved (see src/ecomai/core/quality.py):
  automatic (free): completed, has content, no apology/error text, used real data, every tool error fixed,
                    every number in the answer found in the data the tools returned
  optional:         --judge        a second AI call fact-checks the answer against that data   (+1 request)
                    --consistency  the question is answered twice; the numbers must agree        (x2 requests)
                    --review       you read each answer and approve it with y/n                   (free)
Rejected answers are never saved; they are logged with the reasons in artifacts/cache_rejected.jsonl.

    python scripts/warm_cache.py                          # generate missing answers, automatic checks
    python scripts/warm_cache.py --review                 # ...and approve each one yourself (recommended)
    python scripts/warm_cache.py --judge --review         # strictest
    python scripts/warm_cache.py --audit                  # re-check every saved answer
    python scripts/warm_cache.py --audit --fix            # ...and delete the ones that fail
    python scripts/warm_cache.py --stats | --check "question" | --remove "question" | --clear
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ["CACHE_SAVE_ANSWERS"] = "true"  # the owner's warm-up always saves, also in public mode

from ecomai.core.cache import get_cache  # noqa: E402
from ecomai.core.config import get_settings  # noqa: E402

# Keep these identical to the example questions shown in ui/app.py
AGENT_EXAMPLES = [
    "Which 3 states have the highest late-delivery rate, and what does our policy offer late customers?",
    "Which product category has the worst average review score? Give numbers.",
    "If an order travels 2,000 km and weighs 5 kg, how many days will it take?",
    "Show a line chart of monthly GMV (revenue) for the last 12 complete months.",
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


def _log_rejected(ns: str, q: str, res: dict, reasons: list[str]) -> None:
    path = get_cache().path.with_name("cache_rejected.jsonl")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "namespace": ns, "question": q,
                             "answer": str(res.get("answer", ""))[:2000], "reasons": reasons},
                            ensure_ascii=False) + "\n")


def _show_for_review(ns: str, q: str, res: dict, verdict) -> bool:
    print("\n" + "-" * 78)
    print(f"QUESTION [{ns}]: {q}\n")
    print(str(res.get("answer", "")).strip() + "\n")
    for st in (res.get("steps") or [])[:6]:
        print(f"  tool {st.get('tool')}  args={json.dumps(st.get('args', {}))[:100]}")
        print(f"       -> {str(st.get('observation', ''))[:160]}")
    if res.get("sql"):
        print(f"  SQL: {res['sql'][:160]}")
    print("  checks: " + ", ".join(f"{c.name} {'OK' if c.ok else 'FAIL'}" for c in verdict.checks))
    print("-" * 78)
    return input("Save this answer for visitors? [y/N] ").strip().lower() in ("y", "yes")


def main(pause: float, use_judge: bool, use_consistency: bool, review: bool) -> None:
    from ecomai.core.quality import check_answer, consistent, judge, verification_record

    cache = get_cache()
    s = get_settings()
    if not s.has_llm:
        key = "OPENROUTER_API_KEY" if s.llm_provider == "openrouter" else "GOOGLE_API_KEY"
        sys.exit(f"{key} is not set in .env - cannot generate answers.")
    extras = [n for n, on in (("judge", use_judge), ("consistency", use_consistency), ("human review", review)) if on]
    print(f"Quality gate: automatic checks{' + ' + ' + '.join(extras) if extras else ''}  "
          f"({s.llm_provider}: {s.active_model})\n")
    done = skipped = rejected = failed = 0
    for ns, q, params, compute in jobs():
        if cache.get(ns, q, **params) is not None:
            print(f"  = already saved  [{ns}] {q[:70]}")
            skipped += 1
            continue
        print(f"  … generating     [{ns}] {q[:70]}", flush=True)
        t0 = time.perf_counter()
        try:
            res = compute()
            verdict = check_answer(ns, q, res)
            method = ["auto"]
            if verdict.ok and use_consistency:
                time.sleep(pause)
                verdict.checks.append(consistent(res, compute()))
                method.append("consistency")
            if verdict.ok and use_judge:
                verdict.checks.append(judge(q, res))
                method.append("judge")
            if verdict.ok and review:
                approved = _show_for_review(ns, q, res, verdict)
                from ecomai.core.quality import Check

                verdict.checks.append(Check("human_review", approved, "" if approved else "rejected by reviewer"))
                method.append("human")
            if verdict.ok:
                cache.set(ns, q, {**res, "verification": verification_record(verdict, method)}, **params)
                print(f"    ✓ saved ({time.perf_counter() - t0:.1f}s, {' + '.join(method)})  "
                      f"{str(res.get('answer', ''))[:80]!r}")
                done += 1
            else:
                _log_rejected(ns, q, res, verdict.reasons)
                print(f"    ✗ NOT saved - {'; '.join(verdict.reasons)[:200]}")
                rejected += 1
        except Exception as exc:  # noqa: BLE001 - keep going with the other questions
            msg = _root_message(exc)
            print(f"    ✗ failed: {msg[:200]}")
            failed += 1
            if _daily_limit(msg):
                print("\nThe AI provider's DAILY limit is used up - stopping here (retrying today can't succeed).\n"
                      "Run this script again after the daily reset; answers already saved are skipped.")
                break
        time.sleep(pause)  # stay under the free tier's requests-per-minute limit
    print(f"\nSaved {done} verified answers · {skipped} already saved · {rejected} rejected by the quality gate"
          f" · {failed} failed")
    if rejected:
        print(f"Rejected answers and reasons: {cache.path.with_name('cache_rejected.jsonl')}  "
              "(run the script again later to retry them)")
    if failed:
        print("Failures are usually the free-tier rate limit: wait a few minutes and run the script again.")
    print(f"Cache file: {cache.path}")


def audit(fix: bool) -> None:
    """Re-check every saved answer with the automatic quality gate."""
    from ecomai.core.quality import check_answer

    cache = get_cache()
    bad = 0
    for key, e in cache.entries():
        v = check_answer(e["namespace"], e["question"], e["response"])
        mark = "OK  " if v.ok else "FAIL"
        print(f"  {mark} [{e['namespace']}] {e['question'][:70]}")
        if not v.ok:
            bad += 1
            print(f"        {'; '.join(v.reasons)[:180]}")
            if fix:
                cache.delete_key(key)
                print("        -> deleted")
    print(f"\n{len(cache.entries())} answers now saved · {bad} failed the checks"
          + ("" if fix or not bad else " - run with --fix to delete them, then regenerate"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", action="store_true", help="delete all saved answers and exit")
    ap.add_argument("--stats", action="store_true", help="show saved answers and exit")
    ap.add_argument("--pause", type=float, default=15, help="seconds to wait between questions")
    ap.add_argument("--check", metavar="QUESTION", help="show the closest saved questions and exit")
    ap.add_argument("--remove", metavar="QUESTION", help="delete the saved answer(s) to this exact question and exit")
    ap.add_argument("--judge", action="store_true", help="also fact-check each answer with a second AI call")
    ap.add_argument("--consistency", action="store_true", help="answer each question twice; numbers must agree")
    ap.add_argument("--review", action="store_true", help="approve every answer yourself before it is saved")
    ap.add_argument("--audit", action="store_true", help="re-check all saved answers and exit")
    ap.add_argument("--fix", action="store_true", help="with --audit: delete saved answers that fail")
    a = ap.parse_args()
    if a.audit:
        audit(a.fix)
        sys.exit(0)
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
    main(a.pause, a.judge, a.consistency, a.review)
