"""Load the raw tables from disk (csv / xlsx / parquet) into pandas.

Highlights: OOP repository pattern, file-name auto discovery, schema validation,
custom exceptions, JSON override file and *async* concurrent loading.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pandas as pd

from ecomai.core.config import get_settings
from ecomai.core.exceptions import DataNotFoundError, SchemaValidationError
from ecomai.core.logging import get_logger, timed
from ecomai.data.schema import TABLES, TableSchema

log = get_logger(__name__)
SUPPORTED = (".csv", ".parquet", ".xlsx", ".xls")


def _normalise(stem: str) -> str:
    s = stem.lower()
    s = re.sub(r"^olist_", "", s)
    s = re.sub(r"(_dataset|_data|_table|_raw)$", "", s)
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


class DataRepository:
    """Discovers, loads, validates and caches the 8 e-commerce tables."""

    def __init__(self, raw_dir: Path | None = None) -> None:
        self.raw_dir = Path(raw_dir or get_settings().data_raw_dir)
        self._cache: dict[str, pd.DataFrame] = {}
        self._files: dict[str, Path] | None = None

    # ------------------------------------------------------------------ files
    def discover(self) -> dict[str, Path]:
        """Map table name -> file. A `table_map.json` in the folder wins if present."""
        if self._files is not None:
            return self._files
        if not self.raw_dir.exists():
            raise DataNotFoundError(
                f"Raw data folder not found: {self.raw_dir}. Set DATA_RAW_DIR in .env "
                "or run `python scripts/generate_sample_data.py`."
            )
        override = self.raw_dir / "table_map.json"
        if override.exists():
            mapping = json.loads(override.read_text(encoding="utf-8"))
            self._files = {k: self.raw_dir / v for k, v in mapping.items()}
            return self._files

        files = [p for p in self.raw_dir.iterdir() if p.suffix.lower() in SUPPORTED]
        found: dict[str, Path] = {}
        for table in TABLES.values():
            names = {table.name, *table.aliases}
            match = next((f for f in files if _normalise(f.stem) in names), None)
            if match:
                found[table.name] = match
        missing = set(TABLES) - set(found)
        if missing:
            log.warning("Tables not found in %s: %s", self.raw_dir, sorted(missing))
        self._files = found
        return found

    # ------------------------------------------------------------------- load
    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            try:
                return pd.read_csv(path, low_memory=False)
            except UnicodeDecodeError:
                return pd.read_csv(path, low_memory=False, encoding="latin-1")
        if suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_excel(path)

    @staticmethod
    def _validate(df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
        df.columns = [c.strip().lower() for c in df.columns]
        missing = [c for c in schema.columns if c not in df.columns]
        if missing:
            raise SchemaValidationError(
                f"Table '{schema.name}' is missing columns {missing}",
                details={"found": list(df.columns)},
            )
        for col in schema.datetime_cols:
            df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    def load(self, name: str) -> pd.DataFrame:
        if name in self._cache:
            return self._cache[name]
        if name not in TABLES:
            raise DataNotFoundError(f"Unknown table '{name}'. Options: {list(TABLES)}")
        path = self.discover().get(name)
        if path is None:
            raise DataNotFoundError(f"No file found for table '{name}' in {self.raw_dir}")
        df = self._validate(self._read(path), TABLES[name])
        self._cache[name] = df
        log.info("Loaded %-14s %8d rows from %s", name, len(df), path.name)
        return df

    @timed
    def load_all(self) -> dict[str, pd.DataFrame]:
        return {name: self.load(name) for name in self.discover()}

    @timed
    async def aload_all(self) -> dict[str, pd.DataFrame]:
        """Read all tables concurrently in worker threads (I/O bound)."""
        names = list(self.discover())
        frames = await asyncio.gather(*(asyncio.to_thread(self.load, n) for n in names))
        return dict(zip(names, frames))

    def profile(self) -> list[dict]:
        """Lightweight data-quality profile per table."""
        out = []
        for name, df in self.load_all().items():
            out.append({
                "table": name,
                "rows": int(len(df)),
                "columns": int(df.shape[1]),
                "null_pct": round(float(df.isna().mean().mean() * 100), 2),
                "duplicate_rows": int(df.duplicated().sum()),
                "memory_mb": round(df.memory_usage(deep=True).sum() / 1e6, 2),
            })
        return out


_repo: DataRepository | None = None


def get_repository() -> DataRepository:
    global _repo
    if _repo is None:
        _repo = DataRepository()
    return _repo
