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
    assert r["status"] == "completed" and r["approval"] == {"approved": False, "by": "human", "note": "no photos"}
    assert len(wf.history("g2")) > 4  # checkpoints persisted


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
