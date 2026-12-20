import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from ecomai.core.cache import ResponseCache, cached, get_cache, guard_signature, is_grounded, normalise


def test_normalise_ignores_case_spacing_and_punctuation():
    assert normalise("  How many   ORDERS? ") == normalise("how many orders")


def test_cache_roundtrip_and_params(tmp_path):
    c = ResponseCache(tmp_path / "c.json")
    c.set("rag", "Q?", {"answer": "A"}, k=5)
    assert c.get("rag", "q", k=5)["answer"] == "A" and c.get("rag", "q", k=5)["cached"]
    assert c.get("rag", "q", k=3) is None          # different params -> different entry
    assert ResponseCache(tmp_path / "c.json").get("rag", "q", k=5)  # persisted to disk
    assert c.clear("rag") == 1 and c.get("rag", "q", k=5) is None


def test_cache_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("RESPONSE_CACHE", "false")
    c = ResponseCache(tmp_path / "c.json")
    c.set("x", "q", {"answer": "A"})
    assert c.get("x", "q") is None


def test_cached_helper_computes_once():
    calls = []
    compute = lambda: calls.append(1) or {"answer": "The answer is forty-two in total."}  # noqa: E731
    first, second = cached("t", "unique q 1", compute), cached("t", "Unique Q 1?", compute)
    assert len(calls) == 1 and first["cached"] is False and second["cached"] is True


@pytest.fixture
def client(scripted):
    import ecomai.agents.agent as agent_mod
    import ecomai.graph.workflow as wf_mod
    from ecomai.api.main import app
    from ecomai.graph.workflow import RouteDecision, SQLQuery

    get_cache().clear()
    llm = scripted([AIMessage("", tool_calls=[{"name": "run_sql_query",
                                               "args": {"sql": "SELECT COUNT(*) AS n FROM orders"}, "id": "1"}]),
                    AIMessage("The answer is 7 days.")])
    agent_mod._agent = agent_mod.OpsAgent(llm=llm)
    wf_mod._wf = wf_mod.CXWorkflow(llm=scripted([AIMessage("There are 1,500 orders in total.")], {
        "RouteDecision": lambda m: RouteDecision(route="analytics", reason="t"),
        "SQLQuery": lambda _: SQLQuery(sql="SELECT COUNT(*) AS n FROM orders")}), checkpointer=InMemorySaver())
    with TestClient(app) as c:
        tok = c.post("/auth/token", data={"username": "recruiter", "password": "hire-me"}).json()["access_token"]
        c.headers["Authorization"] = f"Bearer {tok}"
        yield c, llm
    agent_mod._agent = wf_mod._wf = None


def test_repeated_agent_question_uses_no_llm_calls(client):
    c, llm = client
    q = "If an order travels 2,000 km and weighs 5 kg, how many days will it take?"
    first = c.post("/agents/ask", json={"question": q, "thread_id": "visitor1"}).json()
    calls_after_first = llm.index
    second = c.post("/agents/ask", json={"question": q, "thread_id": "visitor2"}).json()
    assert first["cached"] is False and second["cached"] is True
    assert llm.index == calls_after_first                      # zero model calls for visitor 2
    assert second["answer"] == first["answer"] and second["thread_id"] == "visitor2"
    # visitor 2's memory contains the cached turn, so follow-ups keep context
    llm.responses, llm.index = [AIMessage("About 8 days.")], 0
    follow = c.post("/agents/ask", json={"question": "and for 10 kg?", "thread_id": "visitor2"}).json()
    assert follow["cached"] is False and follow["memory_messages"] >= 4


def test_graph_runs_are_cached_and_stats_endpoint(client):
    c, _ = client
    body = {"question": "How many orders do we have?", "thread_id": "a"}
    assert c.post("/graph/run", json=body).json()["cached"] is False
    assert c.post("/graph/run", json={**body, "thread_id": "b"}).json()["cached"] is True
    stats = c.get("/cache/stats").json()
    assert stats["by_namespace"]["graph"] == 1
    assert c.delete("/cache").json()["removed"] >= 1


# ----------------------------------------------------------- semantic matching
class FakeEmbeddings:
    """Questions in the same group get the same direction; others are orthogonal."""

    GROUPS = [["which state has the most late deliveries", "what state has the most delayed deliveries",
               "which state has the least late deliveries"],
              ["how long for 2,000 km and 5 kg", "delivery time for 2000 km 5 kg", "how long for 3,000 km and 5 kg"]]

    def embed_query(self, text):
        for i, group in enumerate(self.GROUPS):
            if text in [normalise(g) for g in group]:
                return [1.0 if j == i else 0.0 for j in range(4)]
        return [0.0, 0.0, 0.0, 1.0]


@pytest.fixture
def sem(tmp_path, monkeypatch):
    monkeypatch.setenv("SEMANTIC_CACHE_THRESHOLD", "0.9")
    c = ResponseCache(tmp_path / "s.json", embeddings=FakeEmbeddings())
    c.set("agent", "Which state has the most late deliveries?", {"answer": "SP", "steps": [1]})
    c.set("agent", "How long for 2,000 km and 5 kg?", {"answer": "7 days", "steps": [1]})
    return c


def test_similar_question_reuses_answer(sem):
    hit = sem.get("agent", "What state has the most delayed deliveries?")
    assert hit["answer"] == "SP" and hit["match"] == "similar"
    assert hit["matched_question"] == "Which state has the most late deliveries?"
    assert sem.get("agent", "Delivery time for 2000 km 5 kg")["answer"] == "7 days"  # 2,000 == 2000


def test_guard_blocks_different_numbers_and_opposite_words(sem):
    assert sem.get("agent", "How long for 3,000 km and 5 kg?") is None             # different number
    assert sem.get("agent", "Which state has the least late deliveries?") is None  # most vs least
    assert sem.get("agent", "Tell me a joke") is None                              # unrelated


def test_similar_match_respects_namespace_and_params(sem):
    assert sem.get("graph", "What state has the most delayed deliveries?") is None


def test_explain_shows_why(sem):
    rows = sem.explain("How long for 3,000 km and 5 kg?")
    top = rows[0]
    assert top["similarity"] == 1.0 and top["guard_ok"] is False and top["would_reuse"] is False


def test_semantic_can_be_switched_off(sem, monkeypatch):
    monkeypatch.setenv("SEMANTIC_CACHE", "false")
    assert sem.get("agent", "What state has the most delayed deliveries?") is None


def test_guard_signature():
    assert guard_signature("Top 3 states in SP with 2,000 km, not late") == [
        ["2000", "3"], [], ["SP"], ["highest", "late", "not"]]
    assert guard_signature("How many delayed orders?") == guard_signature("count of late orders")


@pytest.mark.parametrize("ns,res,ok", [
    ("agent", {"answer": "SP", "steps": [{"tool": "run_sql_query"}]}, True),
    ("agent", {"answer": "I think it is SP", "steps": []}, False),          # no data looked up
    ("agent", {"answer": "Stopped: step limit reached.", "steps": [1]}, False),
    ("rag", {"answer": "30 days [1]", "sources": [{"doc_id": "x"}]}, True),
    ("rag", {"answer": "30 days", "sources": []}, False),
    ("graph", {"status": "completed", "route": "analytics", "answer": "x"}, True),
    ("graph", {"status": "completed", "route": "general", "answer": "hello"}, False),
    ("graph", {"status": "awaiting_approval", "route": "refund"}, False),
])
def test_only_grounded_answers_are_saved(ns, res, ok):
    assert is_grounded(ns, res) is ok


def test_saved_answers_work_without_api_key(scripted):
    import ecomai.agents.agent as agent_mod
    from ecomai.api.main import app

    get_cache().clear()
    get_cache().set("agent", "How many orders?", {"answer": "1500 orders", "steps": [{"tool": "run_sql_query"}]})
    agent_mod._agent = None  # no key configured in tests -> get_agent() raises
    with TestClient(app) as c:
        c.headers["Authorization"] = "Bearer " + c.post(
            "/auth/token", data={"username": "recruiter", "password": "hire-me"}).json()["access_token"]
        hit = c.post("/agents/ask", json={"question": "how many orders", "thread_id": "v"})
        miss = c.post("/agents/ask", json={"question": "Something never asked", "thread_id": "v2"})
    assert hit.status_code == 200 and hit.json()["answer"] == "1500 orders"
    assert miss.status_code == 503 and "suggested questions" in miss.json()["detail"]


def test_answers_from_failed_tools_are_never_saved(tmp_path):
    failed = {"answer": "I can't access the data folder right now.",
              "steps": [{"tool": "run_sql_query", "observation": '{"error": "Raw data folder not found"}'}]}
    ok = {"answer": "SP, RJ and MG.", "steps": [{"tool": "run_sql_query", "observation": '{"rows": [1]}'}]}
    assert not is_grounded("agent", failed) and is_grounded("agent", ok)
    c = ResponseCache(tmp_path / "c.json")
    c.set("agent", "Which states are late?", ok)
    c.set("graph", "which states are late", ok)
    assert c.remove("WHICH states are late?") == 2 and c.get("agent", "Which states are late?") is None


@pytest.mark.parametrize("answer", [
    "The delivery-time model isn't currently trained, so I can't generate a precise prediction.",
    "I'm unable to access the warehouse right now.",
    "Unfortunately the model has not been trained yet."])
def test_apologies_are_never_saved_even_if_some_tool_worked(answer):
    res = {"answer": answer, "steps": [{"tool": "search_knowledge_base", "observation": '[{"doc_id": "x"}]'}]}
    assert not is_grounded("agent", res)
