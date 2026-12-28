"""Quality gate for saved answers: only verified answers go into the cache.

Automatic checks (free, no LLM call) - run on every answer before it can be saved:
  1. not_empty          the answer has real content (20+ characters)
  2. no_failure_text    not an apology / error / "I couldn't" / "I don't have access"
  3. used_data          the answer came from tools, retrieved documents or the database
  4. tools_succeeded    no tool ended in an error that was never fixed by a later successful call
  5. numbers_grounded   every number in the answer appears in the data the tools returned
                        (rounding, thousands separators, %, k/M/B and "billion" are understood)

Optional checks (used by scripts/warm_cache.py):
  6. judge              a second LLM call grades the answer against the evidence (costs 1 request)
  7. consistent         the question is answered twice and the key numbers must agree (costs 2x)
  8. human review       you approve each answer in the terminal before it is saved
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

FAILURE_PHRASES = (
    "sorry", "i couldn't", "i could not", "i can't", "i cannot", "unable to", "i'm not able", "i am not able",
    "i don't have access", "i do not have access", "as an ai", "error", "stopped:", "something went wrong",
    "no data available", "i don't know", "i do not know",
)
SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_NUM = re.compile(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s*(%|(?:k|m|mn|b|bn|thousand|million|billion)\b)?", re.I)


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class Verdict:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def reasons(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.ok]

    def as_dict(self) -> dict:
        return {"ok": self.ok, "checks": [c.__dict__ for c in self.checks]}


# ------------------------------------------------------------------ numbers
def extract_numbers(text: str) -> list[float]:
    """All numbers in a text, scaled (1.2M -> 1200000). '9.2%' -> 9.2."""
    out = []
    for raw, unit in _NUM.findall(text or ""):
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        unit = (unit or "").lower()
        out.append(v * SCALE.get(unit, 1))
    return out


def _close(a: float, b: float, tol: float) -> bool:
    if abs(a - b) <= tol + 1e-12:
        return True
    return abs(b) >= 1000 and abs(a - b) <= 0.005 * abs(b)  # large figures rounded in words ("1.22 billion")


def _tolerance(raw: str, scale: float = 1.0) -> float:
    """One unit of the last digit the answer shows: '12.5' -> 0.1, '21' -> 1, '1.22 billion' -> 0.01e9.
    That accepts honest rounding/truncation but not a different number."""
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    return (10 ** -decimals) * scale


def number_supported(n: float, evidence: list[float], tol: float = 0.05) -> bool:
    # also try 9.2 (%) vs 0.092 in the data and the reverse, scaling the tolerance with the number
    candidates = ((n, tol), (n / 100, tol / 100), (n * 100, tol * 100))
    return any(_close(c, e, t) for c, t in candidates for e in evidence)


def evidence_text(res: dict) -> str:
    """Everything the answer was allowed to use: tool outputs, retrieved context, SQL results."""
    parts = [str(s.get("observation", "")) for s in res.get("steps") or []]
    parts.append(str(res.get("evidence", "")))
    parts += [str(s.get("snippet", "")) for s in res.get("sources") or []]
    parts += [json.dumps(c.get("rows", []), default=str) for c in res.get("charts") or []]  # charted data
    return "\n".join(p for p in parts if p)


CHART_WORDS = re.compile(r"\b(chart|graph|plot|visuali[sz]e|visual|dashboard|histogram|pie)\b", re.I)


def ungrounded_numbers(answer: str, evidence: str, question: str = "") -> list[str]:
    ev = extract_numbers(evidence) + extract_numbers(question)
    bad = []
    for raw, unit in _NUM.findall(answer or ""):
        scale = SCALE.get((unit or "").lower(), 1)
        n = float(raw.replace(",", "")) * scale
        if n.is_integer() and 0 <= n <= 10:  # list markers, "top 3", "1-5 stars"
            continue
        if 1990 <= n <= 2100 and n.is_integer():  # years
            continue
        if not number_supported(n, ev, _tolerance(raw.replace(",", ""), scale)):
            bad.append(f"{raw}{unit or ''}")
    return bad


# ------------------------------------------------------------- answer check
def check_answer(namespace: str, question: str, res: dict) -> Verdict:
    """Automatic, free checks. All must pass for an answer to be saved."""
    v = Verdict()
    answer = str(res.get("answer") or "").strip()
    v.checks.append(Check("completed", res.get("status") in (None, "completed"), f"status={res.get('status')}"))
    v.checks.append(Check("not_empty", len(answer) >= 20, f"{len(answer)} characters"))
    low = answer.lower()
    hit = next((p for p in FAILURE_PHRASES if low.startswith(p) or f" {p} " in f" {low[:200]} "), None)
    v.checks.append(Check("no_failure_text", hit is None, f"contains '{hit}'" if hit else ""))

    steps = res.get("steps") or []
    if namespace in ("agent", "function_calling", "mcp_agent"):
        used = bool(steps or res.get("mcp_tool_calls"))
    elif namespace == "rag":
        used = bool(res.get("sources"))
    elif namespace == "graph":
        used = res.get("route") not in ("general", "refund", None)
    else:
        used = True
    v.checks.append(Check("used_data", used, "" if used else "answered without looking at the data"))
    if namespace in ("agent", "function_calling") and CHART_WORDS.search(question):
        made = bool(res.get("charts"))
        v.checks.append(Check("chart_delivered", made, "" if made else "a chart was asked for but none was made"))

    failed_tools = []
    for i, s in enumerate(steps):
        obs = str(s.get("observation", ""))
        if obs.startswith('{"error"') and not any(
                later.get("tool") == s.get("tool") and not str(later.get("observation", "")).startswith('{"error"')
                for later in steps[i + 1:]):
            failed_tools.append(s.get("tool"))
    v.checks.append(Check("tools_succeeded", not failed_tools,
                          f"unresolved tool errors: {failed_tools}" if failed_tools else ""))

    ev = evidence_text(res)
    if ev:
        bad = ungrounded_numbers(answer, ev, question)
        v.checks.append(Check("numbers_grounded", not bad,
                              f"not found in the data: {', '.join(bad[:6])}" if bad else ""))
    else:
        has_numbers = bool(ungrounded_numbers(answer, "", question))
        v.checks.append(Check("numbers_grounded", not has_numbers,
                              "answer has numbers but no evidence to check them against" if has_numbers else ""))
    return v


# --------------------------------------------------------------- LLM judge
class JudgeVerdict(BaseModel):
    faithful: bool = Field(description="True only if every claim in the answer is supported by the evidence")
    answers_question: bool = Field(description="True if the answer actually answers the question")
    score: int = Field(ge=1, le=5, description="5 = fully supported and complete, 1 = wrong or invented")
    unsupported_claims: list[str] = Field(default_factory=list)


JUDGE_PROMPT = """You are a strict fact-checker for an e-commerce analytics assistant.
Judge the ANSWER only against the EVIDENCE (the exact data the assistant retrieved). Anything not in the
evidence - numbers, names, trends, causes - counts as unsupported.

QUESTION:
{question}

EVIDENCE:
{evidence}

ANSWER:
{answer}"""


def judge(question: str, res: dict) -> Check:
    from ecomai.llm.client import get_gemini

    try:
        j = get_gemini().structured(
            JUDGE_PROMPT.format(question=question, evidence=evidence_text(res)[:8000], answer=res.get("answer", "")),
            JudgeVerdict, temperature=0)
    except Exception as exc:  # noqa: BLE001 - a judge that can't run must not approve anything
        return Check("judge", False, f"judge unavailable: {str(exc)[:120]}")
    ok = j.faithful and j.answers_question and j.score >= 4
    detail = f"score {j.score}/5" + (f"; unsupported: {'; '.join(j.unsupported_claims[:3])}" if j.unsupported_claims else "")
    return Check("judge", ok, detail)


def consistent(first: dict, second: dict) -> Check:
    """Same question answered twice: the important numbers must agree (catches random / unstable answers)."""
    a = {round(n, 1) for n in extract_numbers(str(first.get("answer", ""))) if not (n.is_integer() and n <= 10)}
    b = {round(n, 1) for n in extract_numbers(str(second.get("answer", ""))) if not (n.is_integer() and n <= 10)}
    if not a and not b:
        return Check("consistent", True, "no numbers to compare")
    missing = [x for x in a if not any(_close(x, y, 0.1) for y in b)]
    ok = len(missing) <= max(0, len(a) // 5)  # allow 1 in 5 to differ (e.g. an extra detail)
    return Check("consistent", ok, f"numbers differ between runs: {missing[:5]}" if not ok else "")


def verification_record(verdict: Verdict, method: list[str]) -> dict[str, Any]:
    from datetime import datetime, timezone

    return {"method": method, "checks": [c.name for c in verdict.checks],
            "verified_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def to_json(v: Verdict) -> str:
    return json.dumps(v.as_dict())
