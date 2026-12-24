"""Plain-Python business tools, exposed three ways from one implementation:

1. LangChain tools        (``LANGCHAIN_TOOLS``) for create_agent / LangGraph
2. Gemini function calls  (``TOOL_FUNCTIONS``)  for the hand-written agent loop
3. MCP tools              (see ecomai.mcp_server.server)
"""
from __future__ import annotations

import functools
import json
from typing import Any, Literal

import pandas as pd
from langchain_core.tools import StructuredTool

from ecomai.core.exceptions import EcomAIError
from ecomai.data.schema import schema_prompt
from ecomai.data.warehouse import get_warehouse

MAX_ROWS = 30


def _json(obj: Any) -> str:
    if isinstance(obj, pd.DataFrame):
        obj = {"rows": obj.head(MAX_ROWS).to_dict(orient="records"), "total_rows": len(obj)}
    return json.dumps(obj, default=str)[:6000]


def _safe(fn):
    """Tools never raise into the LLM loop: errors come back as observations it can fix."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except EcomAIError as e:
            return _json({"error": e.message})
        except Exception as e:  # noqa: BLE001
            return _json({"error": f"{type(e).__name__}: {e}"})
    return wrapper


@_safe
def get_database_schema() -> str:
    """Return the tables and columns of the e-commerce DuckDB warehouse. Call this before writing SQL.
    There is also a view order_facts(order_id, customer_id, customer_state, customer_segment, order_status,
    order_purchase_timestamp, order_month, net_item_value, freight, n_items, delivery_days, is_late).
    is_late is NULL for undelivered orders: late rate = AVG(is_late::INT)*100 (late / delivered orders)."""
    return schema_prompt()


@_safe
def run_sql_query(sql: str) -> str:
    """Run a read-only DuckDB SQL SELECT query against the e-commerce warehouse and return rows as JSON.

    Args:
        sql: a single SELECT or WITH statement (DuckDB dialect).
    """
    return _json(get_warehouse().query(sql, limit=200))


@_safe
def get_business_kpis() -> str:
    """Return headline KPIs: orders, customers, GMV, average order value, delivery days,
    late % (late deliveries / delivered orders) and review score."""
    return _json(get_warehouse().kpis())


@_safe
def lookup_order(order_id: str) -> str:
    """Get everything about one order: status, timestamps, items, payments and review.

    Args:
        order_id: the order identifier.
    """
    wh = get_warehouse()
    oid = order_id.replace("'", "")
    order = wh.query(f"SELECT * FROM orders WHERE order_id = '{oid}'")
    if order.empty:
        return _json({"error": f"order {oid} not found"})
    return _json({
        "order": order.to_dict(orient="records")[0],
        "items": wh.query(f"""SELECT i.*, p.product_name, p.product_category_name FROM order_items i
                             LEFT JOIN products p USING(product_id) WHERE order_id = '{oid}'""").to_dict("records"),
        "payments": wh.query(f"SELECT * FROM order_payment WHERE order_id = '{oid}'").to_dict("records"),
        "review": wh.query(f"SELECT review_score, review_comment_title, review_comment_message "
                           f"FROM order_reviews WHERE order_id = '{oid}'").to_dict("records"),
    })


@_safe
def search_knowledge_base(query: str, doc_type: Literal["any", "policy", "product", "seller", "review"] = "any") -> str:
    """Semantic search over store policies, product catalogue, seller profiles and customer reviews.

    Args:
        query: natural-language search query.
        doc_type: restrict to one document type, or 'any'.
    """
    from ecomai.rag.pipeline import get_pipeline

    flt = None if doc_type == "any" else {"type": doc_type}
    hits = get_pipeline().retrieve(query, k=5, filter=flt)
    return _json([{"doc_id": d.metadata.get("doc_id"), "score": s, "text": d.page_content} for d, s in hits])


@_safe
def predict_delivery_days(distance_km: float, weight_kg: float = 1.0, n_items: int = 1,
                          same_state: int = 0, freight_value: float = 20.0) -> str:
    """Predict delivery time in days with the trained ML model.

    Args:
        distance_km: seller-to-customer distance in km.
        weight_kg: total package weight in kg.
        n_items: number of items in the order.
        same_state: 1 if seller and customer are in the same state else 0.
        freight_value: freight paid, in the store currency.
    """
    from ecomai.ml.service import predict

    rec = dict(distance_km=distance_km, weight_kg=weight_kg, n_items=n_items,
               same_state=same_state, freight_value=freight_value)
    return _json({"predicted_delivery_days": predict("delivery", [rec])[0], "inputs": rec})


@_safe
def predict_bad_review_risk(delivery_days: float, estimated_days: float, freight_value: float = 20.0,
                            item_price: float = 100.0) -> str:
    """Estimate the probability that an order receives a 1-2 star review.

    Args:
        delivery_days: actual (or expected) days to deliver.
        estimated_days: promised days to deliver.
        freight_value: freight paid, in the store currency.
        item_price: order value, in the store currency.
    """
    from ecomai.ml.service import predict

    rec = dict(delivery_days=delivery_days, estimated_days=estimated_days, freight_value=freight_value,
               item_price=item_price, is_late=int(delivery_days > estimated_days))
    return _json(predict("review", [rec])[0])


TOOL_FUNCTIONS = [get_database_schema, run_sql_query, get_business_kpis, lookup_order,
                  search_knowledge_base, predict_delivery_days, predict_bad_review_risk]
TOOLS_BY_NAME = {f.__name__: f for f in TOOL_FUNCTIONS}
LANGCHAIN_TOOLS = [StructuredTool.from_function(f, parse_docstring=True) for f in TOOL_FUNCTIONS]
