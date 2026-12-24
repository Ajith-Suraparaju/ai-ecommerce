import numpy as np
import pandas as pd
import pytest

from ecomai.core.exceptions import SchemaValidationError, UnsafeQueryError
from ecomai.data.features import build_order_features, haversine_km
from ecomai.data.loader import DataRepository, get_repository
from ecomai.data.warehouse import get_warehouse


def test_discovers_all_tables():
    assert set(get_repository().discover()) == {
        "customers", "geolocation", "order_items", "order_payment", "order_reviews", "orders", "products", "sellers"}


def test_schema_validation_rejects_missing_columns(tmp_path):
    pd.DataFrame({"order_id": [1]}).to_csv(tmp_path / "orders.csv", index=False)
    with pytest.raises(SchemaValidationError):
        DataRepository(tmp_path).load("orders")


async def test_async_loading_matches_sync():
    repo = DataRepository(get_repository().raw_dir)
    frames = await repo.aload_all()
    assert len(frames["orders"]) == 1500


@pytest.mark.parametrize("sql", ["DROP TABLE orders", "SELECT 1; DELETE FROM orders", "INSERT INTO x VALUES (1)",
                                 "WITH x AS (SELECT 1) DELETE FROM orders"])
def test_sql_guardrail(sql):
    with pytest.raises(UnsafeQueryError):
        get_warehouse().query(sql)


def test_kpis_are_consistent():
    k = get_warehouse().kpis()
    assert k["orders"] == 1500 and 1 <= k["avg_review_score"] <= 5 and k["gmv"] > 0


def test_haversine_known_distance():
    # Sao Paulo -> Rio de Janeiro ~ 360 km
    assert 340 < haversine_km(-23.55, -46.63, -22.91, -43.17) < 380


def test_features_no_missing_values():
    f = build_order_features()
    assert f.delivery_days.notna().all() and f.distance_km.ge(0).all()


def test_models_beat_baselines(trained_models):
    d = trained_models["delivery"]
    assert d["leaderboard"][d["best_model"]]["mae"] < d["baseline_mae"]
    r = trained_models["review"]
    assert r["leaderboard"][r["best_model"]]["roc_auc"] > 0.6
    assert trained_models["segments"]["best_k"] >= 3


def test_prediction_imputes_missing_inputs(trained_models):
    from ecomai.ml.service import predict

    late, on_time = predict("review", [{"delivery_days": 40, "estimated_days": 15, "is_late": 1},
                                       {"delivery_days": 5, "estimated_days": 15, "is_late": 0}])
    assert late["bad_review_probability"] > on_time["bad_review_probability"]
    assert predict("delivery", [{"distance_km": 2500}])[0] > predict("delivery", [{"distance_km": 10}])[0]


def test_neural_network_trains():
    from ecomai.ml.neural import NeuralReviewClassifier

    m = NeuralReviewClassifier(epochs=5)
    metrics = m.train(build_order_features())
    assert metrics["history"][-1]["train_loss"] < metrics["history"][0]["train_loss"] * 1.5
    assert 0 <= m.predict([{"delivery_days": 30, "estimated_days": 10}])[0]["bad_review_probability"] <= 1


def test_stats_match_libraries():
    from ecomai.ml.stats import ols_normal_equation, pca_svd, welch_t_test

    rng = np.random.default_rng(0)
    assert welch_t_test(rng.normal(0, 1, 200), rng.normal(0.3, 2, 150))["matches_scipy"]
    X = rng.normal(size=(100, 3))
    assert ols_normal_equation(X, X @ [1, -2, 3] + 4)["matches_sklearn"]
    assert pca_svd(rng.normal(size=(200, 5)))["matches_sklearn"]


def test_features_are_sampled_inside_duckdb():
    from ecomai.data.features import build_customer_rfm

    full, s = build_order_features(), build_order_features(sample=300)
    assert len(s) == 300 and s.order_id.is_unique and set(s.order_id) <= set(full.order_id)
    assert s.equals(build_order_features(sample=300))            # same rows every run
    assert s.delivery_days.notna().all() and s[["distance_km", "item_price"]].notna().all().all()
    rfm = build_customer_rfm(sample=200)
    assert len(rfm) == 200 and rfm.customer_unique_id.is_unique and rfm.frequency.ge(1).all()


def test_late_rate_counts_delivered_orders_only():
    from ecomai.data.warehouse import get_warehouse

    wh = get_warehouse()
    ref = wh.query("SELECT 100.0 * SUM(is_late::INT) / COUNT(is_late) AS r, COUNT(*) - COUNT(is_late) AS undelivered "
                   "FROM order_facts")
    assert ref.undelivered[0] > 0                                   # the test data has undelivered orders
    assert wh.kpis()["late_pct"] == round(float(ref.r[0]), 2)       # same definition as the "By state" chart
    from ecomai.data.schema import schema_prompt
    assert "late deliveries / delivered orders" in schema_prompt()  # and the agents are told so
