"""Data & analytics endpoints (DuckDB warehouse)."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends

from ecomai.api.schemas import SQLRequest
from ecomai.api.security import User, get_current_user
from ecomai.data.loader import get_repository
from ecomai.data.schema import TABLES
from ecomai.data.warehouse import get_warehouse

router = APIRouter(prefix="/data", tags=["1 · Data & Python"])

CHARTS = {
    "monthly_revenue": """SELECT strftime(order_month, '%Y-%m') AS month, ROUND(SUM(net_item_value + freight), 2) AS gmv,
                                 COUNT(*) AS orders FROM order_facts GROUP BY 1 ORDER BY 1""",
    "orders_by_state": """SELECT customer_state AS state, COUNT(*) AS orders, ROUND(AVG(delivery_days), 1) AS avg_days,
                                 ROUND(AVG(is_late::INT) * 100, 1) AS late_pct FROM order_facts GROUP BY 1 ORDER BY 2 DESC""",
    "category_performance": """SELECT p.product_category_name AS category, COUNT(*) AS items,
                                      ROUND(SUM(i.price * (1 - COALESCE(i.discount_rate, 0))), 2) AS revenue,
                                      ROUND(SUM((i.price * (1 - COALESCE(i.discount_rate, 0))) - p.cost), 2) AS gross_profit,
                                      ROUND(AVG(r.review_score), 2) AS avg_score
                               FROM order_items i JOIN products p USING (product_id)
                               LEFT JOIN order_reviews r USING (order_id) GROUP BY 1 ORDER BY revenue DESC""",
    "review_vs_delay": """SELECT CASE WHEN is_late THEN 'late' ELSE 'on time' END AS delivery, r.review_score AS score,
                                 COUNT(*) AS n FROM order_facts f JOIN order_reviews r USING (order_id)
                          WHERE delivery_days IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2""",
    "payment_mix": """SELECT payment_type, COUNT(*) AS payments, ROUND(SUM(payment_value), 2) AS value,
                             ROUND(AVG(payment_installments), 2) AS avg_installments
                      FROM order_payment GROUP BY 1 ORDER BY 2 DESC""",
}


@router.get("/tables")
async def tables() -> dict:
    files = get_repository().discover()
    return {name: {"file": str(files.get(name, "missing")), "columns": list(t.columns),
                   "primary_key": list(t.primary_key)} for name, t in TABLES.items()}


@router.get("/profile")
async def profile() -> list[dict]:
    return await asyncio.to_thread(get_repository().profile)


@router.get("/kpis")
async def kpis() -> dict:
    return await asyncio.to_thread(get_warehouse().kpis)


@router.get("/charts/{name}")
async def chart(name: str) -> list[dict]:
    if name not in CHARTS:
        from ecomai.core.exceptions import DataNotFoundError

        raise DataNotFoundError(f"Unknown chart '{name}'. Options: {list(CHARTS)}")
    df = await asyncio.to_thread(get_warehouse().query, CHARTS[name], 1000)
    return df.to_dict(orient="records")


@router.post("/sql")
async def sql(req: SQLRequest, user: User = Depends(get_current_user)) -> dict:
    df = await asyncio.to_thread(get_warehouse().query, req.sql, req.limit)
    return {"columns": list(df.columns), "rows": df.astype(object).where(df.notna(), None).to_dict("records"),
            "row_count": len(df), "run_by": user.username}
