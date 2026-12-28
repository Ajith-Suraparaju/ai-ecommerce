"""Charts the agent builds: validated specs from real query results, never invented data."""
import json

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from ecomai.agents import charts
from ecomai.agents.charts import ChartError, build_chart
from ecomai.agents.tools import TOOL_FUNCTIONS, TOOLS_BY_NAME, make_chart

MONTHLY_SQL = ("SELECT order_month AS month, ROUND(SUM(net_item_value), 2) AS gmv FROM order_facts "
               "GROUP BY 1 ORDER BY 1")


def test_bar_chart_keeps_the_top_categories():
    df = pd.DataFrame({"state": [f"S{i}" for i in range(50)], "orders": range(50)})
    spec = build_chart(df, "bar", "state", "orders", "Orders by state")
    assert len(spec["rows"]) == charts.MAX_BARS and spec["rows"][0]["orders"] == 49 and "top 30" in spec["note"]


def test_pie_groups_small_slices_into_other():
    df = pd.DataFrame({"cat": list("abcdefghij"), "n": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]})
    spec = build_chart(df, "pie", "cat", "n", "Share")
    assert len(spec["rows"]) == charts.MAX_SLICES and spec["rows"][-1] == {"cat": "Other", "n": 6}
    assert sum(r["n"] for r in spec["rows"]) == 55                    # nothing lost


def test_line_chart_is_sorted_and_typed():
    df = pd.DataFrame({"month": ["2025-03", "2025-01", "2025-02"], "gmv": [3.0, 1.0, 2.0]})
    spec = build_chart(df, "line", "month", "gmv", "")
    assert [r["month"] for r in spec["rows"]] == ["2025-01", "2025-02", "2025-03"]
    assert spec["x_kind"] == "ordinal" and spec["title"] == "gmv by month"


@pytest.mark.parametrize("kwargs, msg", [
    ({"x": "nope", "y": "n"}, "not a column"),
    ({"x": "cat", "y": "cat"}, "must be a numeric"),
    ({"x": "cat", "y": "n", "chart_type": "radar"}, "chart_type must be"),
])
def test_bad_requests_get_a_fixable_message(kwargs, msg):
    df = pd.DataFrame({"cat": ["a", "b"], "n": [1, 2]})
    args = {"chart_type": "bar", "title": "t", **kwargs}
    with pytest.raises(ChartError, match=msg):
        build_chart(df, args.pop("chart_type"), args.pop("x"), args.pop("y"), args.pop("title"))


def test_make_chart_tool_runs_real_sql_and_returns_a_short_summary():
    out = json.loads(make_chart(MONTHLY_SQL, "line", "month", "gmv", "Monthly GMV"))
    spec = charts.get(out["chart_id"])
    assert spec["type"] == "line" and len(spec["rows"]) == out["points"] > 1
    assert len(out["preview"]) <= 12 and out["highest"]["gmv"] == max(r["gmv"] for r in spec["rows"])
    # errors come back as observations the agent can fix, never exceptions
    assert "error" in json.loads(make_chart(MONTHLY_SQL, "line", "month", "revenue", "x"))
    assert "error" in json.loads(make_chart("DELETE FROM orders", "bar", "a", "b", "x"))   # same SQL guard


def test_chart_tool_is_for_the_website_agents_not_mcp():
    assert "make_chart" in TOOLS_BY_NAME and make_chart not in TOOL_FUNCTIONS


def test_agent_answer_carries_the_chart_and_passes_the_quality_gate(scripted):
    from ecomai.agents.agent import OpsAgent
    from ecomai.core.quality import check_answer

    call = {"name": "make_chart", "id": "c1",
            "args": {"sql": MONTHLY_SQL, "chart_type": "line", "x": "month", "y": "gmv", "title": "Monthly GMV"}}
    llm = scripted([AIMessage("", tool_calls=[call]), AIMessage("The chart shows monthly GMV across the period.")])
    q = "Show a line chart of monthly GMV"
    r = OpsAgent(llm=llm).ask(q, "chart-thread")
    assert len(r["charts"]) == 1 and r["charts"][0]["title"] == "Monthly GMV" and r["charts"][0]["rows"]
    assert check_answer("agent", q, r).ok
    # promising a chart without making one is never saved
    no_chart = {**r, "charts": []}
    verdict = check_answer("agent", q, no_chart)
    assert not verdict.ok and any(c.name == "chart_delivered" and not c.ok for c in verdict.checks)
