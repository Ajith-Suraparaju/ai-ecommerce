"""Abstract base class shared by every model (OOP: abstraction + template method)."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ecomai.core.config import get_settings
from ecomai.core.exceptions import ModelNotTrainedError


class BaseModel(ABC):
    name: str = "base"

    def __init__(self) -> None:
        self.model: Any = None
        self.metrics: dict[str, Any] = {}
        self.features: list[str] = []
        self.defaults: dict[str, float] = {}  # training medians, used to impute missing inputs

    # --- template method -------------------------------------------------
    def train(self, df: pd.DataFrame) -> dict[str, Any]:
        self.metrics = self._fit_and_evaluate(df)
        self.defaults = self._prep(df).reindex(columns=self.features).median(numeric_only=True).to_dict()
        self.metrics["trained_at"] = datetime.now(timezone.utc).isoformat()
        self.metrics["n_rows"] = int(len(df))
        return self.metrics

    @abstractmethod
    def _fit_and_evaluate(self, df: pd.DataFrame) -> dict[str, Any]: ...

    @staticmethod
    def _prep(df: pd.DataFrame) -> pd.DataFrame:
        """Hook for derived features; identity by default."""
        return df

    def _frame(self, records: list[dict]) -> pd.DataFrame:
        """Records -> model-ready frame; unknown fields are imputed with training medians."""
        X = self._prep(pd.DataFrame(records)).reindex(columns=self.features)
        return X.astype(float).fillna(self.defaults)

    @abstractmethod
    def predict(self, records: list[dict]) -> list[Any]: ...

    # --- persistence -----------------------------------------------------
    @property
    def path(self) -> Path:
        return get_settings().models_dir / f"{self.name}.joblib"

    def save(self) -> Path:
        joblib.dump({"model": self.model, "features": self.features, "metrics": self.metrics,
                     "defaults": self.defaults}, self.path)
        self.path.with_suffix(".json").write_text(json.dumps(self.metrics, indent=2, default=str))
        return self.path

    def load(self) -> "BaseModel":
        if not self.path.exists():
            raise ModelNotTrainedError(f"Model '{self.name}' not trained yet. POST /ml/train first.")
        blob = joblib.load(self.path)
        self.model, self.features, self.metrics = blob["model"], blob["features"], blob["metrics"]
        self.defaults = blob.get("defaults", {})
        return self

    def _require(self) -> None:
        if self.model is None:
            self.load()
