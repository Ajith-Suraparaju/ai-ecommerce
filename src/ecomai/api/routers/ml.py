"""Machine-learning endpoints: train (background task), metrics, predictions, statistics."""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, BackgroundTasks, Depends

from ecomai.api.schemas import PredictRequest, TrainRequest
from ecomai.api.security import User, require_owner
from ecomai.core.config import get_settings
from ecomai.core.exceptions import DataNotFoundError
from ecomai.ml import service

router = APIRouter(prefix="/ml", tags=["3 · Machine Learning & PyTorch"])
_status: dict = {"state": "idle"}


def _train_job(models: list[str] | None) -> None:
    _status.update(state="running", models=models or list(service.MODELS))
    try:
        service.train(models)
        _status.update(state="done")
    except Exception as exc:  # noqa: BLE001
        _status.update(state="failed", error=str(exc))


@router.post("/train", status_code=202)
async def train(req: TrainRequest, bg: BackgroundTasks, _: User = Depends(require_owner)) -> dict:
    if _status.get("state") == "running":
        return {"message": "training already running", **_status}
    bg.add_task(_train_job, req.models)
    return {"message": "training started", "poll": "/ml/status"}


@router.get("/status")
async def status() -> dict:
    return _status


@router.get("/metrics")
async def metrics() -> dict:
    out = {}
    for key, cls in service.MODELS.items():
        path = get_settings().models_dir / f"{cls.name}.json"
        out[key] = json.loads(path.read_text()) if path.exists() else None
    return out


@router.post("/predict/{model}")
async def predict(model: str, req: PredictRequest) -> dict:
    if model not in service.MODELS:
        raise DataNotFoundError(f"Unknown model '{model}'. Options: {list(service.MODELS)}")
    preds = await asyncio.to_thread(service.predict, model, req.records)
    return {"model": model, "predictions": preds}


@router.get("/stats")
async def stats() -> dict:
    return await asyncio.to_thread(service.stats_report)
