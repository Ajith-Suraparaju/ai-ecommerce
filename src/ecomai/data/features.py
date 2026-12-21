"""Feature engineering: joins in DuckDB SQL, final touches in pandas + NumPy.

Builds two modelling tables:
* ``order_features``  - one row per delivered order (delivery + review models)
* ``customer_rfm``    - one row per customer (segmentation)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ecomai.data.loader import DataRepository

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lng1, lat2, lng2) -> np.ndarray:
    """Vectorised great-circle distance (linear-algebra friendly NumPy code)."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


ORDER_NUMERIC_FEATURES = [
    "n_items", "item_price", "freight_value", "freight_ratio", "discount_rate",
    "weight_kg", "volume_l", "distance_km", "same_state", "estimated_days",
    "purchase_dow", "purchase_month", "customer_age", "payment_installments",
]


def _sample_clause(sample: int | None, key: str) -> str:
    """Deterministic random sample, done inside DuckDB (same rows every run)."""
    return f"ORDER BY hash({key}) LIMIT {int(sample)}" if sample else ""


def build_order_features(repo: DataRepository | None = None, sample: int | None = None) -> pd.DataFrame:
    """One row per delivered order. The joins run inside DuckDB, so memory stays low even for
    millions of orders; with ``sample`` only that many rows ever reach Python."""
    from ecomai.data.warehouse import Warehouse, get_warehouse

    wh = Warehouse(repo) if repo is not None else get_warehouse()
    tables = set(wh.tables())
    has_pay, has_rev = "order_payment" in tables, "order_reviews" in tables
    keep = "WHERE order_id IN (SELECT order_id FROM o)"   # only the sampled orders are joined
    sql = f"""
    WITH o AS (
        SELECT * FROM orders
        WHERE order_status = 'delivered' AND order_delivered_customer_date IS NOT NULL
        {_sample_clause(sample, "order_id")}),
    geo AS (
        SELECT zip_code_prefix, AVG(geolocation_lat) AS lat, AVG(geolocation_lng) AS lng
        FROM geolocation GROUP BY 1),
    it AS (
        SELECT i.order_id,
               COUNT(i.order_item_id)                       AS n_items,
               SUM(i.price)                                 AS item_price,
               SUM(i.freight_value)                         AS freight_value,
               AVG(i.discount_rate)                         AS discount_rate,
               SUM(p.product_weight_g / 1000.0)             AS weight_kg,
               SUM(p.product_length_cm * p.product_height_cm * p.product_width_cm / 1000.0) AS volume_l,
               arg_min(s.seller_state, i.order_item_id)     AS seller_state,
               arg_min(s.seller_zip_code_prefix, i.order_item_id) AS seller_zip
        FROM (SELECT * FROM order_items {keep}) i
        LEFT JOIN products p USING (product_id)
        LEFT JOIN sellers  s USING (seller_id)
        GROUP BY 1),
    {"pay AS (SELECT order_id, MAX(payment_installments) AS payment_installments FROM order_payment " + keep + " GROUP BY 1)," if has_pay else ""}
    {"rev AS (SELECT order_id, AVG(review_score) AS review_score FROM order_reviews " + keep + " GROUP BY 1)," if has_rev else ""}
    base AS (
        SELECT o.*, it.* EXCLUDE (order_id),
               c.customer_state, c.customer_zip_code_prefix, c.customer_age, c.customer_segment,
               {"pay.payment_installments" if has_pay else "1"} AS payment_installments,
               {"rev.review_score" if has_rev else "NULL::DOUBLE"} AS review_score,
               cg.lat AS c_lat, cg.lng AS c_lng, sg.lat AS s_lat, sg.lng AS s_lng
        FROM o
        JOIN it USING (order_id)
        LEFT JOIN customers c USING (customer_id)
        {"LEFT JOIN pay USING (order_id)" if has_pay else ""}
        {"LEFT JOIN rev USING (order_id)" if has_rev else ""}
        LEFT JOIN geo cg ON cg.zip_code_prefix = c.customer_zip_code_prefix
        LEFT JOIN geo sg ON sg.zip_code_prefix = it.seller_zip)
    SELECT * EXCLUDE (c_lat, c_lng, s_lat, s_lng),
           2 * {EARTH_RADIUS_KM} * asin(sqrt(
               pow(sin(radians(s_lat - c_lat) / 2), 2)
               + cos(radians(c_lat)) * cos(radians(s_lat)) * pow(sin(radians(s_lng - c_lng) / 2), 2)
           )) AS distance_km,
           (customer_state = seller_state)::INT AS same_state,
           freight_value / NULLIF(item_price, 0) AS freight_ratio,
           floor((epoch(order_estimated_delivery_date) - epoch(order_purchase_timestamp)) / 86400) AS estimated_days,
           isodow(order_purchase_timestamp) - 1 AS purchase_dow,
           month(order_purchase_timestamp) AS purchase_month,
           (epoch(order_delivered_customer_date) - epoch(order_purchase_timestamp)) / 86400 AS delivery_days,
           COALESCE((order_delivered_customer_date > order_estimated_delivery_date)::INT, 0) AS is_late,
           CASE WHEN review_score IS NULL THEN NULL ELSE (review_score <= 2)::INT END AS is_bad_review
    FROM base
    """
    df = wh.internal_frame(sql)
    df["same_state"] = df["same_state"].fillna(0).astype(int)
    df["is_bad_review"] = df["is_bad_review"].astype("Int64")
    df[ORDER_NUMERIC_FEATURES] = df[ORDER_NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    df[ORDER_NUMERIC_FEATURES] = df[ORDER_NUMERIC_FEATURES].fillna(df[ORDER_NUMERIC_FEATURES].median())
    return df.sort_values("order_id").reset_index(drop=True)


def build_customer_rfm(repo: DataRepository | None = None, sample: int | None = None) -> pd.DataFrame:
    """Recency / Frequency / Monetary per unique customer, computed inside DuckDB."""
    from ecomai.data.warehouse import Warehouse, get_warehouse

    wh = Warehouse(repo) if repo is not None else get_warehouse()
    sql = f"""
    WITH cu AS (
        SELECT DISTINCT c.customer_unique_id FROM customers c JOIN orders o USING (customer_id)
        {_sample_clause(sample, "customer_unique_id")}),
    snap AS (
        SELECT MAX(order_purchase_timestamp) + INTERVAL 1 DAY AS snapshot FROM orders
        WHERE order_id IN (SELECT order_id FROM order_items)),
    df AS (
        SELECT o.order_id, o.order_purchase_timestamp AS ts,
               c.customer_unique_id, c.customer_age, c.customer_segment
        FROM customers c JOIN cu USING (customer_unique_id) JOIN orders o USING (customer_id)),
    v AS (
        SELECT order_id, SUM(price * (1 - COALESCE(discount_rate, 0)) + freight_value) AS v
        FROM order_items WHERE order_id IN (SELECT order_id FROM df) GROUP BY 1)
    SELECT customer_unique_id,
           floor((epoch(any_value(snapshot)) - epoch(MAX(ts))) / 86400)::BIGINT AS recency_days,
           COUNT(DISTINCT order_id) AS frequency,
           SUM(v) AS monetary,
           arg_min(customer_age, order_id) AS age,
           arg_min(customer_segment, order_id) AS segment
    FROM df JOIN v USING (order_id), snap
    GROUP BY customer_unique_id
    """
    df = wh.internal_frame(sql)
    return df.sort_values("customer_unique_id").reset_index(drop=True)
