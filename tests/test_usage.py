import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import ecomai.core.usage as usage
from ecomai.core.cache import get_cache
from ecomai.core.exceptions import BudgetExhaustedError, RateLimitedError
from ecomai.core.usage import UsageLimiter, Visitor

ALICE, BOB, OWNER = Visitor("alice", "1.1.1.1"), Visitor("bob", "1.1.1.1"), Visitor("me", "127.0.0.1")


@pytest.fixture
def limiter(tmp_path, monkeypatch):
    monkeypatch.setenv("LIMITS_ENABLED", "true")
    monkeypatch.setenv("LIMIT_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("LIMIT_VISITOR_PER_DAY", "2")
    monkeypatch.setenv("LIMIT_IP_PER_DAY", "3")
    monkeypatch.setenv("LIMIT_GLOBAL_PER_DAY", "5")
    return UsageLimiter(tmp_path / "u.sqlite")


def test_per_visitor_limit(limiter):
    limiter.consume(ALICE)
    limiter.consume(ALICE)
    with pytest.raises(RateLimitedError):
        limiter.consume(ALICE)


def test_shared_ip_has_higher_cap(limiter):
    limiter.consume(ALICE)
    limiter.consume(ALICE)
    limiter.consume(BOB)                      # same IP, new visitor: allowed (IP 3/3)
    with pytest.raises(RateLimitedError):
        limiter.consume(BOB)                  # IP cap reached even though Bob has 1 left


def test_global_budget_applies_to_everyone(limiter):
    for i in range(5):
        limiter.consume(Visitor(f"v{i}", f"2.2.2.{i}"))
    with pytest.raises(BudgetExhaustedError):
        limiter.consume(OWNER)                # even the owner cannot exceed the real quota


def test_owner_skips_per_visitor_limits(limiter):
    for _ in range(4):
        limiter.consume(OWNER)                # more than the visitor cap of 2
    assert limiter.status(OWNER)["global_left"] == 1


def test_cooldown(limiter, monkeypatch):
    monkeypatch.setenv("LIMIT_COOLDOWN_SECONDS", "60")
    limiter.consume(ALICE)
    with pytest.raises(RateLimitedError, match="wait"):
        limiter.consume(ALICE)


def test_cost_and_status(limiter):
    limiter.consume(ALICE, cost=2)
    st = limiter.status(ALICE)
    assert st["visitor_left"] == 0 and st["global_used"] == 2


def test_disabled_never_blocks(limiter, monkeypatch):
    monkeypatch.setenv("LIMITS_ENABLED", "false")
    for _ in range(20):
        limiter.consume(ALICE)


@pytest.fixture
def api(limiter, scripted):
    import ecomai.agents.agent as agent_mod
    from ecomai.api.main import app

    usage._limiter = limiter
    get_cache().clear()
    llm = scripted([AIMessage("", tool_calls=[{"name": "get_business_kpis", "args": {}, "id": "1"}]),
                    AIMessage("Here are the business KPIs you asked for.")])
    agent_mod._agent = agent_mod.OpsAgent(llm=llm)
    with TestClient(app) as c:
        c.headers["Authorization"] = "Bearer " + c.post(
            "/auth/token", data={"username": "recruiter", "password": "hire-me"}).json()["access_token"]
        # a fresh visitor per test, so the per-minute middleware limit never carries over between tests
        c.headers.update({"X-Visitor-Id": f"alice-{uuid.uuid4().hex[:6]}", "X-Visitor-IP": "1.1.1.1"})
        yield c
    usage._limiter = None
    agent_mod._agent = None


def test_saved_answers_are_free_and_limits_return_friendly_errors(api):
    ask = lambda q, t: api.post("/agents/ask", json={"question": q, "thread_id": t})  # noqa: E731
    assert ask("Show me the KPIs", "t1").json()["cached"] is False       # 1st model call
    for i in range(5):
        assert ask("show me the kpis", f"x{i}").json()["cached"] is True  # saved: never counted
    assert api.get("/agents/usage").json()["visitor_left"] == 1
    assert ask("Something new", "t2").status_code == 200                  # 2nd model call
    blocked = ask("Another new one", "t3")
    assert blocked.status_code == 429 and "limit" in blocked.json()["detail"]
    assert ask("Show me the KPIs!", "t4").json()["cached"] is True        # saved answers still work


def test_saved_answers_stay_free_later_in_the_same_chat(api):
    ask = lambda q: api.post("/agents/ask", json={"question": q, "thread_id": "one-chat"})  # noqa: E731
    assert ask("Show me the KPIs").json()["cached"] is False          # first question: 1 model call
    left = api.get("/agents/usage").json()["visitor_left"]
    for _ in range(3):                                                 # same chat, repeated / suggested
        assert ask("Show me the KPIs").json()["cached"] is True
    assert api.get("/agents/usage").json()["visitor_left"] == left   # nothing was counted


def test_question_length_is_capped(api):
    assert api.post("/agents/ask", json={"question": "x" * 1001, "thread_id": "t"}).status_code == 422


def test_agent_memory_keeps_only_recent_turns(scripted):
    from ecomai.agents.agent import OpsAgent

    agent = OpsAgent(llm=scripted([AIMessage("ok")]))
    for i in range(6):
        agent.ask(f"question {i}", "mem")
    humans = [m["content"] for m in agent.history("mem") if m["role"] == "human"]
    assert humans == ["question 3", "question 4", "question 5"]
