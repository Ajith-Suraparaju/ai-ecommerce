"""Feature engineering with pandas + NumPy (vectorised, no loops).

Builds two modelling tables:
* ``order_features``  - one row per delivered order (delivery + review models)
* ``customer_rfm``    - one row per customer (segmentation)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ecomai.data.loader import DataRepository, get_repository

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


def build_order_features(repo: DataRepository | None = None) -> pd.DataFrame:
    repo = repo or get_repository()
    orders = repo.load("orders")
    items = repo.load("order_items")
    products = repo.load("products")
    customers = repo.load("customers")
    sellers = repo.load("sellers")
    geo = repo.load("geolocation").groupby("zip_code_prefix", as_index=False)[
        ["geolocation_lat", "geolocation_lng"]].mean()

    p = products.assign(
        weight_kg=products.product_weight_g / 1000,
        volume_l=products.product_length_cm * products.product_height_cm * products.product_width_cm / 1000,
    )[["product_id", "weight_kg", "volume_l"]]

    it = items.merge(p, on="product_id", how="left").merge(
        sellers[["seller_id", "seller_state", "seller_zip_code_prefix"]], on="seller_id", how="left")
    agg = it.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        item_price=("price", "sum"),
        freight_value=("freight_value", "sum"),
        discount_rate=("discount_rate", "mean"),
        weight_kg=("weight_kg", "sum"),
        volume_l=("volume_l", "sum"),
        seller_state=("seller_state", "first"),
        seller_zip=("seller_zip_code_prefix", "first"),
    ).reset_index()

    df = (orders.merge(agg, on="order_id", how="inner")
          .merge(customers[["customer_id", "customer_state", "customer_zip_code_prefix",
                            "customer_age", "customer_segment"]], on="customer_id", how="left"))

    g = geo.set_index("zip_code_prefix")
    c_lat = df.customer_zip_code_prefix.map(g.geolocation_lat)
    c_lng = df.customer_zip_code_prefix.map(g.geolocation_lng)
    s_lat = df.seller_zip.map(g.geolocation_lat)
    s_lng = df.seller_zip.map(g.geolocation_lng)
    df["distance_km"] = haversine_km(c_lat, c_lng, s_lat, s_lng)

    if "order_payment" in repo.discover():
        pay = repo.load("order_payment").groupby("order_id", as_index=False)["payment_installments"].max()
        df = df.merge(pay, on="order_id", how="left")
    else:
        df["payment_installments"] = 1

    ts = df.order_purchase_timestamp
    df["same_state"] = (df.customer_state == df.seller_state).astype(int)
    df["freight_ratio"] = df.freight_value / df.item_price.replace(0, np.nan)
    df["estimated_days"] = (df.order_estimated_delivery_date - ts).dt.days
    df["purchase_dow"] = ts.dt.dayofweek
    df["purchase_month"] = ts.dt.month
    df["delivery_days"] = (df.order_delivered_customer_date - ts).dt.total_seconds() / 86400
    df["is_late"] = (df.order_delivered_customer_date > df.order_estimated_delivery_date).astype(int)

    if "order_reviews" in repo.discover():
        rev = repo.load("order_reviews").groupby("order_id", as_index=False)["review_score"].mean()
        df = df.merge(rev, on="order_id", how="left")
        df["is_bad_review"] = (df.review_score <= 2).astype("Int64").where(df.review_score.notna())

    df = df[df.order_status.eq("delivered") & df.delivery_days.notna()]
    df[ORDER_NUMERIC_FEATURES] = df[ORDER_NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    df[ORDER_NUMERIC_FEATURES] = df[ORDER_NUMERIC_FEATURES].fillna(df[ORDER_NUMERIC_FEATURES].median())
    return df.reset_index(drop=True)


def build_customer_rfm(repo: DataRepository | None = None) -> pd.DataFrame:
    """Recency / Frequency / Monetary per unique customer."""
    repo = repo or get_repository()
    orders = repo.load("orders")
    items = repo.load("order_items")
    customers = repo.load("customers")
    value = items.assign(v=items.price * (1 - items.discount_rate.fillna(0)) + items.freight_value) \
        .groupby("order_id", as_index=False).v.sum()
    df = orders.merge(value, on="order_id").merge(
        customers[["customer_id", "customer_unique_id", "customer_age", "customer_segment"]],
        on="customer_id")
    snapshot = df.order_purchase_timestamp.max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_unique_id").agg(
        recency_days=("order_purchase_timestamp", lambda s: (snapshot - s.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("v", "sum"),
        age=("customer_age", "first"),
        segment=("customer_segment", "first"),
    ).reset_index()
    return rfm
