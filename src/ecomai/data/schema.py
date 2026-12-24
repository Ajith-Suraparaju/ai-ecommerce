"""Declarative schema for the 8 e-commerce tables.

A single source of truth used by the loader (validation + dtype parsing),
the text-to-SQL agent (schema prompt), the MCP server (resource) and docs.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[str, ...]
    primary_key: tuple[str, ...]
    datetime_cols: tuple[str, ...] = ()
    description: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def describe(self) -> str:
        return f"{self.name}({', '.join(self.columns)}) -- {self.description}"


TABLES: dict[str, TableSchema] = {
    t.name: t
    for t in [
        TableSchema(
            "customers",
            ("customer_id", "customer_unique_id", "customer_name", "customer_gender",
             "customer_age", "customer_zip_code_prefix", "customer_city", "customer_state",
             "customer_segment"),
            ("customer_id",),
            description="One row per customer account; join orders.customer_id.",
            aliases=("customer",),
        ),
        TableSchema(
            "geolocation",
            ("zip_code_prefix", "geolocation_lat", "geolocation_lng", "geolocation_city",
             "geolocation_state"),
            ("zip_code_prefix",),
            description="Lat/lng per zip prefix; join customer_/seller_zip_code_prefix.",
            aliases=("geo", "geolocations"),
        ),
        TableSchema(
            "order_items",
            ("order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date",
             "price", "freight_value", "discount_rate"),
            ("order_id", "order_item_id"),
            datetime_cols=("shipping_limit_date",),
            description="Line items; revenue = price*(1-discount_rate)+freight_value.",
            aliases=("items", "orderitems"),
        ),
        TableSchema(
            "order_payment",
            ("order_id", "payment_sequential", "payment_type", "payment_installments",
             "payment_value"),
            ("order_id", "payment_sequential"),
            description="Payments per order (an order can have several).",
            aliases=("order_payments", "payments", "payment"),
        ),
        TableSchema(
            "order_reviews",
            ("review_id", "order_id", "review_score", "review_comment_title",
             "review_comment_message", "review_creation_date", "review_answer_timestamp"),
            ("review_id",),
            datetime_cols=("review_creation_date", "review_answer_timestamp"),
            description="Customer reviews, score 1-5 with optional free text.",
            aliases=("reviews", "order_review"),
        ),
        TableSchema(
            "orders",
            ("order_id", "customer_id", "order_status", "order_purchase_timestamp",
             "order_approved_at", "order_delivered_carrier_date",
             "order_delivered_customer_date", "order_estimated_delivery_date"),
            ("order_id",),
            datetime_cols=("order_purchase_timestamp", "order_approved_at",
                           "order_delivered_carrier_date", "order_delivered_customer_date",
                           "order_estimated_delivery_date"),
            description="Order header with lifecycle timestamps.",
            aliases=("order",),
        ),
        TableSchema(
            "products",
            ("product_id", "product_category_name", "product_name", "product_brand",
             "product_weight_g", "product_length_cm", "product_height_cm",
             "product_width_cm", "cost", "price"),
            ("product_id",),
            description="Product catalogue with cost and list price.",
            aliases=("product",),
        ),
        TableSchema(
            "sellers",
            ("seller_id", "seller_company_name", "seller_contact_name",
             "seller_contact_gender", "seller_contact_age", "seller_zip_code_prefix",
             "seller_city", "seller_state"),
            ("seller_id",),
            description="Marketplace sellers.",
            aliases=("seller",),
        ),
    ]
}


def schema_prompt() -> str:
    """Compact schema description injected into LLM prompts (text-to-SQL)."""
    return "\n".join(t.describe() for t in TABLES.values()) + "\n" + METRIC_RULES


METRIC_RULES = ('Metric definitions (use exactly these): late rate = AVG(is_late::INT) * 100 over order_facts - is_late is NULL for orders not delivered yet and AVG skips them, so the rate is "late deliveries / delivered orders"; never divide by COUNT(*) of all orders.')
