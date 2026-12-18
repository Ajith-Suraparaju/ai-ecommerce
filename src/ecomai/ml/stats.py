"""Statistics + linear algebra from first principles (NumPy), checked against libraries.

Shows I understand what the libraries do under the hood.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression


def descriptive(series: pd.Series) -> dict:
    s = series.dropna().to_numpy(dtype=float)
    q1, med, q3 = np.percentile(s, [25, 50, 75])
    return {"n": int(s.size), "mean": float(s.mean()), "std": float(s.std(ddof=1)), "median": float(med),
            "iqr": float(q3 - q1), "skew": float(sps.skew(s)), "kurtosis": float(sps.kurtosis(s))}


def welch_t_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Welch's t-test written out by hand, then verified with SciPy."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    t = (a.mean() - b.mean()) / np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    p = 2 * sps.t.sf(abs(t), dof)
    scipy_t, scipy_p = sps.ttest_ind(a, b, equal_var=False)
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return {"t": float(t), "dof": float(dof), "p_value": float(p), "cohens_d": float((a.mean() - b.mean()) / pooled),
            "matches_scipy": bool(np.isclose(t, scipy_t) and np.isclose(p, scipy_p))}


def ols_normal_equation(X: np.ndarray, y: np.ndarray) -> dict:
    """beta = (X^T X)^-1 X^T y  -- solved with lstsq for numerical stability."""
    Xb = np.c_[np.ones(len(X)), X]
    beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    sk = LinearRegression().fit(X, y)
    return {"intercept": float(beta[0]), "coef": beta[1:].round(5).tolist(),
            "matches_sklearn": bool(np.allclose(beta[1:], sk.coef_, atol=1e-6))}


def pca_svd(X: np.ndarray, k: int = 2) -> dict:
    """PCA via SVD of the centred matrix; compared with scikit-learn."""
    Xc = (X - X.mean(0)) / X.std(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    explained = (S**2) / (S**2).sum()
    sk = PCA(n_components=k).fit(Xc)
    return {"explained_variance_ratio": explained[:k].round(4).tolist(),
            "components": Vt[:k].round(4).tolist(),
            "matches_sklearn": bool(np.allclose(explained[:k], sk.explained_variance_ratio_, atol=1e-6))}


def run_stats_report(order_features: pd.DataFrame) -> dict:
    df = order_features.dropna(subset=["review_score"])
    late, on_time = df[df.is_late == 1].review_score, df[df.is_late == 0].review_score
    num = ["delivery_days", "distance_km", "freight_value", "weight_kg", "item_price", "review_score"]
    X = df[["distance_km", "weight_kg", "n_items"]].to_numpy(float)
    return {
        "delivery_days": descriptive(df.delivery_days),
        "review_score_late_vs_on_time": {
            "late_mean": float(late.mean()), "on_time_mean": float(on_time.mean()),
            **welch_t_test(late, on_time)},
        "pearson_correlation": df[num].corr().round(3).to_dict(),
        "ols_delivery_days": ols_normal_equation(X, df.delivery_days.to_numpy(float)),
        "pca": pca_svd(df[num].to_numpy(float)),
    }
