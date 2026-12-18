"""Async-safe JSON file repository for the prompt library (CRUD + file handling)."""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ecomai.core.config import get_settings
from ecomai.core.exceptions import DataNotFoundError

SEED = [
    {"name": "Review triage", "tags": ["cx"],
     "template": "Classify this review by sentiment and main issue, then suggest the owning team.\nReview: {review}"},
    {"name": "Seller coaching email", "tags": ["sellers"],
     "template": "Write a friendly coaching email to seller {seller} whose late rate is {late_rate}%."},
]


class PromptStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or get_settings().artifacts_dir / "prompts.json"
        self._lock = asyncio.Lock()

    def _read(self) -> dict[str, dict]:
        if not self.path.exists():
            now = datetime.now(timezone.utc).isoformat()
            data = {(pid := uuid.uuid4().hex[:8]): {"id": pid, **p, "created_at": now, "updated_at": now}
                    for p in SEED}
            self._write(data)
            return data
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, data: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)  # atomic on POSIX and Windows

    async def list(self) -> list[dict]:
        async with self._lock:
            return list(self._read().values())

    async def get(self, pid: str) -> dict:
        async with self._lock:
            data = self._read()
        if pid not in data:
            raise DataNotFoundError(f"Prompt {pid} not found")
        return data[pid]

    async def create(self, item: dict) -> dict:
        async with self._lock:
            data = self._read()
            now = datetime.now(timezone.utc).isoformat()
            pid = uuid.uuid4().hex[:8]
            data[pid] = {"id": pid, **item, "created_at": now, "updated_at": now}
            self._write(data)
            return data[pid]

    async def update(self, pid: str, item: dict) -> dict:
        async with self._lock:
            data = self._read()
            if pid not in data:
                raise DataNotFoundError(f"Prompt {pid} not found")
            data[pid].update(item, updated_at=datetime.now(timezone.utc).isoformat())
            self._write(data)
            return data[pid]

    async def delete(self, pid: str) -> None:
        async with self._lock:
            data = self._read()
            if data.pop(pid, None) is None:
                raise DataNotFoundError(f"Prompt {pid} not found")
            self._write(data)


store = PromptStore()
