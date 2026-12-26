import json

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from ecomai.data.warehouse import get_warehouse
from ecomai.graph.workflow import CXWorkflow, PredictionRequest, RouteDecision, SQLQuery, keyword_route


def test_tools_return_errors_as_observations():
    from ecomai.agents.tools import run_sql_query

    assert "error" in json.loads(run_sql_query("DELETE FROM orders"))


def test_agent_calls_tools_and_remembers(scripted):
    from ecomai.agents.agent import OpsAgent

    llm = scripted([AIMessage("", tool_calls=[{"name": "run_sql_query", "args": {"sql": "SELECT COUNT(*) n FROM orders"},
                                               "id": "1"}]), AIMessage("1500 orders")])
    agent = OpsAgent(llm=llm)
    r = agent.ask("How many orders?", "t")
    assert r["answer"] == "1500 orders" and r["steps"][0]["tool"] == "run_sql_query"
    assert '"n": 1500' in r["steps"][0]["observation"]
    llm.responses, llm.index = [AIMessage("You're welcome")], 0
    second = agent.ask("thanks", "t")
    assert second["memory_messages"] > r["memory_messages"]  # same thread keeps earlier turns
    assert [m["role"] for m in agent.history("t")] == ["human", "ai", "human", "ai"]


@pytest.mark.parametrize("q,route", [("I want a refund for order x", "refund"), ("How many orders per month?", "analytics"),
                                     ("Predict delivery time for 900 km", "prediction"), ("hello", "general")])
def test_keyword_router(q, route):
    assert keyword_route(q) == route


def _workflow(scripted, sqls=("SELECT 1",)):
    it = iter(sqls)
    llm = scripted([AIMessage("final")], {
        "RouteDecision": lambda m: RouteDecision(route=keyword_route(m[-1].content), reason="test"),
        "SQLQuery": lambda _: SQLQuery(sql=next(it)),
        "PredictionRequest": lambda _: PredictionRequest(model="delivery", distance_km=1000)})
    return CXWorkflow(llm=llm, checkpointer=InMemorySaver())


def test_graph_sql_self_repair(scripted):
    wf = _workflow(scripted, ["SELECT bad_col FROM orders", "SELECT COUNT(*) AS n FROM orders"])
    r = wf.run("How many orders in total?", "g1")
    assert r["status"] == "completed" and "attempt 2" in r["trace"][2]


def test_graph_human_in_the_loop(scripted):
    oid = get_warehouse().query("SELECT order_id FROM order_payment GROUP BY 1 HAVING SUM(payment_value) > 600 LIMIT 1").order_id[0]
    wf = _workflow(scripted)
    r = wf.run(f"Order {oid} arrived damaged, refund please", "g2")
    assert r["status"] == "awaiting_approval" and r["interrupt"]["refund"]["amount"] > 500
    r = wf.resume("g2", approved=False, note="no photos")
    assert r["status"] == "completed" and r["approval"]["approved"] is False and r["approval"]["note"] == "no photos"
    assert "Refund denied" in r["answer"] and "no photos" in r["answer"]
    assert len(wf.history("g2")) > 4  # checkpoints persisted


def _dashed(oid: str) -> str:
    return f"{oid[:8]}-{oid[8:12]}-{oid[12:16]}-{oid[16:20]}-{oid[20:]}"


def test_order_ids_with_or_without_dashes_are_recognised():
    from ecomai.graph.workflow import order_id_candidates

    real = "40a5e375-be87-47f8-87a7-732711866235"                  # the live data's format
    assert real in order_id_candidates(f"My order {real} arrived damaged")
    assert real in order_id_candidates(f"order {real.upper().replace('-', '')} please")
    assert order_id_candidates("I want a refund") is None


def test_refund_with_dashed_order_id_pauses_then_promises_original_payment_method(scripted):
    """The live bug: dashed IDs were never found, so refunds stopped at 'missing order id'."""
    oid = get_warehouse().query("SELECT order_id FROM order_payment GROUP BY 1 HAVING SUM(payment_value) > 600 "
                                "LIMIT 1").order_id[0]
    wf = _workflow(scripted)
    r = wf.run(f"My order {_dashed(oid)} arrived damaged, I want a refund", "g4")
    assert r["status"] == "awaiting_approval"
    rf = r["interrupt"]["refund"]
    assert rf["order_id"] == oid and rf["refund_eta"] == "3-5 business days" and rf["payment_method"]
    r = wf.resume("g4", approved=True, note="photos checked")
    assert r["approval"]["approved"] and r["approval"]["reference"].startswith("RF-")
    # written directly, not by the (scripted) LLM, so it is exact
    assert rf["payment_method"] in r["answer"] and "3-5 business days" in r["answer"] and oid in r["answer"]


def test_refund_without_order_id_asks_for_it(scripted):
    r = _workflow(scripted).run("I want a refund for my broken lamp", "g5")
    assert r["status"] == "completed" and "order ID" in r["answer"]


def test_graph_small_refund_auto_approved(scripted):
    oid = get_warehouse().query("SELECT order_id FROM order_payment GROUP BY 1 HAVING SUM(payment_value) < 300 LIMIT 1").order_id[0]
    r = _workflow(scripted).run(f"refund order {oid} please", "g3")
    assert r["status"] == "completed" and r["approval"]["by"].startswith("policy")


async def test_mcp_server_primitives():
    from mcp import Client

    from ecomai.mcp_server.server import mcp

    async with Client(mcp) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert {"run_sql_query", "search_knowledge_base", "predict_delivery_days"} <= names
        res = await c.call_tool("run_sql_query", {"sql": "SELECT COUNT(*) AS n FROM sellers"})
        assert '"n"' in res.content[0].text
        doc = await c.read_resource("policy://returns_policy")
        assert "30 days" in doc.contents[0].text
        assert {p.name for p in (await c.list_prompts()).prompts} == {"seller_audit", "reply_to_review"}


async def test_mcp_tools_drive_langchain_agent(scripted):
    from ecomai.mcp_server.client import run_mcp_agent
    from ecomai.mcp_server.server import mcp

    llm = scripted([AIMessage("", tool_calls=[{"name": "get_business_kpis", "args": {}, "id": "k"}]), AIMessage("done")])
    out = await run_mcp_agent("kpis?", llm=llm, target=mcp)
    assert out["mcp_tool_calls"][0]["tool"] == "get_business_kpis" and out["answer"] == "done"


def test_prediction_request_accepts_text_none():
    req = PredictionRequest.model_validate({"model": "delivery", "distance_km": "1800", "weight_kg": 3,
                                            "delivery_days": "None", "estimated_days": "null"})
    assert req.distance_km == 1800 and req.delivery_days is None and req.estimated_days is None


@pytest.fixture
def fake_predict(monkeypatch):
    import ecomai.ml.service as svc

    monkeypatch.setattr(svc, "predict", lambda name, recs: [7.5] if name == "delivery" else [{"bad_review_probability": .3}])


def test_graph_survives_a_model_that_skips_structured_output(scripted, fake_predict):
    """Free models sometimes answer in text instead of calling the schema tool (LangChain -> None)."""
    from ecomai.graph.workflow import parse_prediction_request

    llm = scripted([AIMessage("final")], {"RouteDecision": lambda m: None, "SQLQuery": lambda _: None,
                                          "PredictionRequest": lambda _: None})
    wf = CXWorkflow(llm=llm, checkpointer=InMemorySaver())
    r = wf.run("Predict the delivery time for a 3 kg package travelling 1,800 km", "n1")
    assert r["status"] == "completed" and any("parsed from the question" in t for t in r["trace"])
    assert any("keyword fallback" in t for t in r["trace"])                # router fell back too
    r = wf.run("How many orders in total?", "n2")                           # SQL node: no crash either
    assert r["status"] == "completed" and any("no query from the model" in t for t in r["trace"])
    req = parse_prediction_request("Predict the delivery time for a 3 kg package travelling 1,800 km")
    assert (req.model, req.distance_km, req.weight_kg) == ("delivery", 1800.0, 3.0)
    assert parse_prediction_request("bad review risk if it took 25 days but promised 15 days").model == "review"


def test_structured_retry_recovers_on_second_try(scripted, fake_predict):
    calls = iter([None, PredictionRequest(model="delivery", distance_km=500)])
    llm = scripted([AIMessage("final")], {"RouteDecision": lambda m: RouteDecision(route="prediction", reason="t"),
                                          "PredictionRequest": lambda _: next(calls)})
    r = CXWorkflow(llm=llm, checkpointer=InMemorySaver()).run("Predict delivery for 500 km", "n3")
    assert any("(inputs: llm)" in t for t in r["trace"])
