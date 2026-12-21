"""Facade used by the API, agents and MCP server."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from ecomai.core.config import get_settings
from ecomai.core.logging import get_logger
from ecomai.data.features import build_customer_rfm, build_order_features
from ecomai.ml.classical import BadReviewClassifier, CustomerSegmenter, DeliveryTimeRegressor
from ecomai.ml.neural import NeuralReviewClassifier
from ecomai.ml.stats import run_stats_report

log = get_logger(__name__)

MODELS = {
    "delivery": DeliveryTimeRegressor,
    "review": BadReviewClassifier,
    "neural_review": NeuralReviewClassifier,
    "segments": CustomerSegmenter,
}


@lru_cache(maxsize=1)
def order_features():
    """Training rows. DuckDB joins and samples (ML_MAX_ROWS), so only the sample reaches Python."""
    n = get_settings().ml_max_rows
    df = build_order_features(sample=n)
    log.info("order_features: %d training rows (sampled inside DuckDB, max %d)", len(df), n)
    return df


@lru_cache(maxsize=1)
def customer_rfm():
    n = get_settings().ml_max_rows
    df = build_customer_rfm(sample=n)
    log.info("customer_rfm: %d training rows (sampled inside DuckDB, max %d)", len(df), n)
    return df


def train(which: list[str] | None = None) -> dict[str, Any]:
    which = which or list(MODELS)
    out = {}
    for key in which:
        log.info("Training %s ...", key)
        model = MODELS[key]()
        data = customer_rfm() if key == "segments" else order_features()
        out[key] = model.train(data)
        model.save()
        get_model.cache_clear()
    return out


@lru_cache(maxsize=None)
def get_model(key: str):
    return MODELS[key]().load()


def predict(key: str, records: list[dict]) -> list[Any]:
    return get_model(key).predict(records)


def stats_report() -> dict:
    return run_stats_report(order_features())
