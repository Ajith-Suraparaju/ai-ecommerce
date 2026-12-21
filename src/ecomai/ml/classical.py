"""Supervised (regression + classification) and unsupervised (clustering) learning.

* DeliveryTimeRegressor   - predict delivery days     (regression)
* BadReviewClassifier     - predict 1-2 star reviews  (imbalanced classification)
* CustomerSegmenter       - RFM K-Means segmentation  (unsupervised)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, mean_absolute_error,
    precision_score, r2_score, recall_score, roc_auc_score, root_mean_squared_error, silhouette_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ecomai.core.config import get_settings
from ecomai.data.features import ORDER_NUMERIC_FEATURES
from ecomai.ml.base import BaseModel

SEED = 42


class DeliveryTimeRegressor(BaseModel):
    """Compares linear vs. tree models and keeps the best by validation MAE."""

    name = "delivery_regressor"
    target = "delivery_days"

    def _fit_and_evaluate(self, df: pd.DataFrame) -> dict[str, Any]:
        self.features = ORDER_NUMERIC_FEATURES
        X, y = df[self.features], df[self.target]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
        candidates = {
            "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "random_forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=10, max_samples=0.5,
                                                   n_jobs=get_settings().ml_n_jobs, random_state=SEED),
            "hist_gradient_boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED),
        }
        leaderboard = {}
        for name, est in candidates.items():
            est.fit(X_tr, y_tr)
            pred = est.predict(X_te)
            leaderboard[name] = {
                "mae": round(mean_absolute_error(y_te, pred), 3),
                "rmse": round(root_mean_squared_error(y_te, pred), 3),
                "r2": round(r2_score(y_te, pred), 3),
            }
        best = min(leaderboard, key=lambda k: leaderboard[k]["mae"])
        self.model = candidates[best]
        cv = cross_val_score(self.model, X, y, cv=KFold(5, shuffle=True, random_state=SEED),
                             scoring="neg_mean_absolute_error")
        baseline = mean_absolute_error(y_te, np.full_like(y_te, y_tr.mean()))
        importances = self._importances(X_te, y_te)
        return {"best_model": best, "leaderboard": leaderboard, "baseline_mae": round(baseline, 3),
                "cv_mae_mean": round(-cv.mean(), 3), "cv_mae_std": round(cv.std(), 3),
                "feature_importance": importances}

    def _importances(self, X, y) -> dict[str, float]:
        from sklearn.inspection import permutation_importance

        # n_jobs=None: one process. With n_jobs=-1 joblib starts one Python process per CPU core,
        # each with its own copy of the model + data (16 cores -> out of memory in Docker).
        r = permutation_importance(self.model, X, y, n_repeats=3, random_state=SEED, n_jobs=None)
        imp = dict(zip(self.features, np.round(r.importances_mean, 4)))
        return dict(sorted(imp.items(), key=lambda kv: -kv[1])[:8])

    def predict(self, records: list[dict]) -> list[float]:
        self._require()
        return [round(float(v), 2) for v in self.model.predict(self._frame(records))]


class BadReviewClassifier(BaseModel):
    """Predicts whether an order will get a 1-2 star review (class-imbalanced)."""

    name = "bad_review_classifier"
    target = "is_bad_review"
    extra = ["delivery_days", "is_late", "delay_days"]

    @staticmethod
    def _prep(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "delay_days" not in df and {"delivery_days", "estimated_days"} <= set(df.columns):
            df["delay_days"] = (df["delivery_days"] - df["estimated_days"]).clip(lower=0)
        return df

    def _fit_and_evaluate(self, df: pd.DataFrame) -> dict[str, Any]:
        df = self._prep(df[df[self.target].notna()])
        self.features = ORDER_NUMERIC_FEATURES + self.extra
        X, y = df[self.features], df[self.target].astype(int)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
        candidates = {
            "logistic_regression": make_pipeline(
                StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
            "hist_gradient_boosting": HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=SEED),
        }
        leaderboard = {}
        for name, est in candidates.items():
            est.fit(X_tr, y_tr)
            proba = est.predict_proba(X_te)[:, 1]
            leaderboard[name] = self.score(y_te, proba)
        best = max(leaderboard, key=lambda k: leaderboard[k]["roc_auc"])
        self.model = candidates[best]
        return {"best_model": best, "leaderboard": leaderboard,
                "positive_rate": round(float(y.mean()), 4)}

    @staticmethod
    def score(y_true, proba, threshold: float = 0.5) -> dict[str, Any]:
        pred = (proba >= threshold).astype(int)
        return {
            "accuracy": round(accuracy_score(y_true, pred), 4),
            "precision": round(precision_score(y_true, pred, zero_division=0), 4),
            "recall": round(recall_score(y_true, pred), 4),
            "f1": round(f1_score(y_true, pred), 4),
            "roc_auc": round(roc_auc_score(y_true, proba), 4),
            "pr_auc": round(average_precision_score(y_true, proba), 4),
            "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        }

    def predict(self, records: list[dict]) -> list[dict]:
        self._require()
        proba = self.model.predict_proba(self._frame(records))[:, 1]
        return [{"bad_review_probability": round(float(p), 4), "is_bad_review": bool(p >= 0.5)} for p in proba]


class CustomerSegmenter(BaseModel):
    """K-Means on log-scaled RFM; k chosen by silhouette score; PCA for 2-D plots."""

    name = "customer_segmenter"
    features_ = ["recency_days", "frequency", "monetary"]

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        return np.log1p(df[self.features_].to_numpy(dtype=float))

    def _fit_and_evaluate(self, df: pd.DataFrame, k_range=range(3, 8)) -> dict[str, Any]:
        self.features = self.features_
        X = self._transform(df)
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)
        sample = Xs if len(Xs) <= 4000 else Xs[np.random.default_rng(SEED).choice(len(Xs), 4000, replace=False)]
        scores, inertias = {}, {}
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(sample)
            scores[k] = round(float(silhouette_score(sample, km.labels_)), 4)
            inertias[k] = round(float(km.inertia_), 1)
        best_k = max(scores, key=scores.get)
        km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(Xs)
        pca = PCA(n_components=2, random_state=SEED).fit(Xs)
        self.model = {"scaler": scaler, "kmeans": km, "pca": pca}
        labels = km.labels_
        profile = df.assign(cluster=labels).groupby("cluster")[self.features_].mean().round(2)
        profile["size"] = np.bincount(labels)
        profile["label"] = self._name_clusters(profile)
        return {"best_k": best_k, "silhouette_by_k": scores, "inertia_by_k": inertias,
                "pca_explained_variance": np.round(pca.explained_variance_ratio_, 4).tolist(),
                "cluster_profile": profile.reset_index().to_dict(orient="records")}

    @staticmethod
    def _name_clusters(p: pd.DataFrame) -> list[str]:
        names = []
        for _, r in p.iterrows():
            if r.frequency >= p.frequency.median() and r.monetary >= p.monetary.median():
                names.append("Champions" if r.recency_days <= p.recency_days.median() else "Loyal - at risk")
            elif r.recency_days <= p.recency_days.median():
                names.append("New / promising")
            else:
                names.append("Hibernating")
        return names

    def predict(self, records: list[dict]) -> list[dict]:
        self._require()
        X = self.model["scaler"].transform(self._transform(self._frame(records)))
        labels = self.model["kmeans"].predict(X)
        xy = self.model["pca"].transform(X)
        lookup = {r["cluster"]: r["label"] for r in self.metrics.get("cluster_profile", [])}
        return [{"cluster": int(c), "label": lookup.get(int(c), str(c)), "pc1": float(a), "pc2": float(b)}
                for c, (a, b) in zip(labels, xy)]
