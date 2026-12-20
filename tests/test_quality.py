"""The quality gate that decides which answers may be saved and shown to visitors."""
import pytest

from ecomai.core import quality
from ecomai.core.cache import cached, get_cache
from ecomai.core.quality import JudgeVerdict, check_answer, consistent, ungrounded_numbers

DATA = '{"rows": [{"state": "RR", "late_pct": 21.43}, {"state": "AP", "late_pct": 19.4}], ' \
       '"gmv": 1217564381.97, "avg_days": 7.9012, "share": 0.092, "orders": 1000000}'


@pytest.mark.parametrize("answer", [
    "RR leads with 21.4% late deliveries, then AP at 19.4%.",
    "GMV is R$ 1.22 billion; deliveries take 7.9 days on average.",
    "About 9.2% of orders are late across 1,000,000 orders.",
    "The top 3 states in 2023 were RR, AP and AM.",          # small integers and years are allowed
])
def test_grounded_numbers_pass(answer):
    assert ungrounded_numbers(answer, DATA) == []


@pytest.mark.parametrize("answer,bad", [
    ("RR leads with 35.0% late deliveries.", "35.0%"),
    ("GMV is R$ 2.9 billion.", "2.9billion"),
    ("Deliveries take 12.5 days on average.", "12.5"),
])
def test_invented_numbers_are_caught(answer, bad):
    assert ungrounded_numbers(answer, DATA) == [bad]


def _res(answer, obs=DATA, **extra):
    return {"answer": answer, "steps": [{"tool": "run_sql_query", "observation": obs}], **extra}


def test_good_answer_passes_every_check():
    v = check_answer("agent", "Which states are late?", _res("RR leads with 21.4% late deliveries, then AP at 19.4%."))
    assert v.ok and {c.name for c in v.checks} >= {"not_empty", "no_failure_text", "used_data",
                                                   "tools_succeeded", "numbers_grounded"}


@pytest.mark.parametrize("res,reason", [
    (_res("Sorry, I could not compute that right now."), "no_failure_text"),
    (_res("I couldn't finish this one within my step limit."), "no_failure_text"),
    (_res("Too short"), "not_empty"),
    ({"answer": "Delivery normally takes around two weeks.", "steps": []}, "used_data"),
    (_res("The query returned the latest state figures.", obs='{"error": "Binder Error"}'), "tools_succeeded"),
    (_res("RR leads with 35.0% late deliveries overall."), "numbers_grounded"),
])
def test_bad_answers_are_rejected(res, reason):
    v = check_answer("agent", "q", res)
    assert not v.ok and any(r.startswith(reason) for r in v.reasons)


def test_tool_error_fixed_by_a_retry_is_fine():
    res = {"answer": "RR leads with 21.4% late deliveries overall.",
           "steps": [{"tool": "run_sql_query", "observation": '{"error": "bad column"}'},
                     {"tool": "run_sql_query", "observation": DATA}]}
    assert check_answer("agent", "q", res).ok


def test_graph_and_rag_answers_are_checked_against_their_evidence():
    graph = {"status": "completed", "route": "analytics", "answer": "RR leads with 21.4% late deliveries.",
             "evidence": DATA}
    assert check_answer("graph", "q", graph).ok
    assert not check_answer("graph", "q", {**graph, "answer": "RR leads with 44.0% late deliveries."}).ok
    rag = {"answer": "Customers have 30 days to return an item [1].", "sources": [{"snippet": "x"}],
           "evidence": "[1] (policy) Customers may return any product within 30 days of delivery."}
    assert check_answer("rag", "q", rag).ok


def test_consistency_check():
    a = {"answer": "RR has 21.4% late and AP 19.4% late."}
    assert consistent(a, {"answer": "AP 19.4% and RR 21.4% are the latest states."}).ok
    assert not consistent(a, {"answer": "RR has 31.0% late and AP 12.2% late."}).ok


def test_judge_pass_fail_and_unavailable(monkeypatch):
    class FakeLLM:
        def __init__(self, verdict):
            self.verdict = verdict

        def structured(self, prompt, schema, **kw):
            if isinstance(self.verdict, Exception):
                raise self.verdict
            assert "EVIDENCE" in prompt and "21.43" in prompt   # the judge sees the real data
            return self.verdict

    res = _res("RR leads with 21.4% late deliveries.")
    for verdict, ok in [(JudgeVerdict(faithful=True, answers_question=True, score=5), True),
                        (JudgeVerdict(faithful=False, answers_question=True, score=2,
                                      unsupported_claims=["mentions a trend"]), False),
                        (RuntimeError("quota"), False)]:            # a judge that can't run never approves
        monkeypatch.setattr("ecomai.llm.client.get_gemini", lambda v=verdict: FakeLLM(v))
        assert quality.judge("Which states are late?", res).ok is ok


def test_cache_only_saves_answers_that_pass_the_gate():
    get_cache().clear()
    cached("agent", "Late states please", lambda: _res("RR leads with 21.4% late deliveries, AP 19.4%."))
    cached("agent", "Invented please", lambda: _res("RR leads with 55.5% late deliveries overall."))
    assert get_cache().get("agent", "Late states please")["verification"]["method"] == ["auto"]
    assert get_cache().get("agent", "Invented please") is None
