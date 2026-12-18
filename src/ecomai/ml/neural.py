"""PyTorch neural network for the bad-review task.

Covers: custom nn.Module, Dataset/DataLoader, BCEWithLogits + pos_weight for class
imbalance, AdamW, LR scheduler, dropout, batch-norm, early stopping, and the same
evaluation metrics as the scikit-learn models so they can be compared fairly.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ecomai.data.features import ORDER_NUMERIC_FEATURES
from ecomai.ml.base import BaseModel
from ecomai.ml.classical import BadReviewClassifier

torch.manual_seed(42)


class ReviewMLP(nn.Module):
    def __init__(self, n_in: int, hidden: tuple[int, ...] = (64, 32), dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))  # logits
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class NeuralReviewClassifier(BaseModel):
    name = "neural_review_classifier"

    def __init__(self, epochs: int = 60, batch_size: int = 128, lr: float = 3e-3, patience: int = 8) -> None:
        super().__init__()
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience
        self.features = ORDER_NUMERIC_FEATURES + BadReviewClassifier.extra

    _prep = staticmethod(BadReviewClassifier._prep)

    def _fit_and_evaluate(self, df: pd.DataFrame) -> dict[str, Any]:
        df = BadReviewClassifier._prep(df[df["is_bad_review"].notna()])
        X = df[self.features].to_numpy(np.float32)
        y = df["is_bad_review"].astype(int).to_numpy(np.float32)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=42)

        scaler = StandardScaler().fit(X_tr)
        t = lambda a: torch.tensor(scaler.transform(a), dtype=torch.float32)  # noqa: E731
        train_dl = DataLoader(TensorDataset(t(X_tr), torch.tensor(y_tr)), batch_size=self.batch_size, shuffle=True)

        model = ReviewMLP(X.shape[1])
        pos_weight = torch.tensor((1 - y_tr.mean()) / y_tr.mean())
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

        best_loss, best_state, bad_epochs, history = float("inf"), None, 0, []
        for epoch in range(self.epochs):
            model.train()
            running = 0.0
            for xb, yb in train_dl:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
                running += loss.item() * len(xb)
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(t(X_va)), torch.tensor(y_va)).item()
            sched.step(val_loss)
            history.append({"epoch": epoch + 1, "train_loss": round(running / len(X_tr), 4),
                            "val_loss": round(val_loss, 4)})
            if val_loss < best_loss - 1e-4:
                best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            proba = torch.sigmoid(model(t(X_te))).numpy()
        self.model = {"state_dict": model.state_dict(), "scaler": scaler, "n_in": X.shape[1]}
        self._net = model
        n_params = sum(p.numel() for p in model.parameters())
        return {"architecture": str(model), "n_parameters": n_params, "epochs_run": len(history),
                "history": history, "test_metrics": BadReviewClassifier.score(y_te, proba)}

    def _network(self) -> ReviewMLP:
        if getattr(self, "_net", None) is None:
            net = ReviewMLP(self.model["n_in"])
            net.load_state_dict(self.model["state_dict"])
            net.eval()
            self._net = net
        return self._net

    def predict(self, records: list[dict]) -> list[dict]:
        self._require()
        X = self._frame(records).to_numpy(np.float32)
        with torch.no_grad():
            p = torch.sigmoid(self._network()(torch.tensor(self.model["scaler"].transform(X),
                                                           dtype=torch.float32))).numpy()
        return [{"bad_review_probability": round(float(v), 4)} for v in np.atleast_1d(p)]
