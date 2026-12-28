"""Charts the agent can build: SQL result -> a small, validated chart spec the UI draws with Altair.

The agent never writes plotting code. It sends a SELECT query plus chart type and column names;
this module runs the query (same read-only guards as every agent query), checks the columns
exist and the measure is numeric, trims the data to something readable, and keeps the finished
spec in a small in-memory registry. The LLM only sees a short summary (chart id, row count,
a few values) so it can describe the chart; the API attaches the full spec to the answer.
"""
from __future__ import annotations

import uuid
from collections import OrderedDict
from threading import Lock
from typing import Any, Literal

import pandas as pd

from ecomai.core.exceptions import EcomAIError

ChartType = Literal["bar", "line", "area", "scatter", "pie"]
CHART_TYPES = ("bar", "line", "area", "scatter", "pie")
MAX_POINTS = 500       # rows fetched for line / area / scatter
MAX_BARS = 30          # more categories than this become unreadable
MAX_SLICES = 8         # pie: top 7 + "Other"

_registry: OrderedDict[str, dict] = OrderedDict()
_lock = Lock()


class ChartError(EcomAIError):
    """A chart request the agent can fix (wrong column, non-numeric measure...)."""


def _kind(s: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(s):
        return "temporal"
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return "quantitative"
    return "nominal"


def _clean(v: Any) -> Any:
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, float):
        return round(v, 4)
    return v


def build_chart(df: pd.DataFrame, chart_type: str, x: str, y: str, title: str, color: str = "") -> dict:
    """Validate and shape a query result into a chart spec (pure function, easy to test)."""
    if chart_type not in CHART_TYPES:
        raise ChartError(f"chart_type must be one of {', '.join(CHART_TYPES)}")
    if df.empty:
        raise ChartError("The query returned no rows, so there is nothing to chart.")
    cols = list(df.columns)
    for name, col in (("x", x), ("y", y)) + ((("color", color),) if color else ()):
        if col not in cols:
            raise ChartError(f"{name}='{col}' is not a column of the query result. Columns: {cols}")
    if not pd.api.types.is_numeric_dtype(df[y]) or pd.api.types.is_bool_dtype(df[y]):
        raise ChartError(f"y='{y}' must be a numeric column (a count, sum, average or rate).")

    keep = [c for c in dict.fromkeys([x, y, color]) if c]
    df = df[keep].dropna(subset=[x, y]).copy()
    note = ""
    if chart_type == "bar" and df[x].nunique() > MAX_BARS and not color:
        df = df.nlargest(MAX_BARS, y)
        note = f"Showing the top {MAX_BARS} by {y}."
    if chart_type == "pie":
        df = df.groupby(x, as_index=False)[y].sum().sort_values(y, ascending=False)
        if len(df) > MAX_SLICES:
            rest = df.iloc[MAX_SLICES - 1:][y].sum()
            df = pd.concat([df.iloc[:MAX_SLICES - 1], pd.DataFrame({x: ["Other"], y: [rest]})])
            note = f"Top {MAX_SLICES - 1} slices plus 'Other'."
        if (df[y] < 0).any():
            raise ChartError("A pie chart needs non-negative values; use a bar chart instead.")
    if chart_type in ("line", "area"):
        df = df.sort_values(x)              # dates, numbers and '2025-01'-style strings all sort correctly

    x_kind = _kind(df[x])
    if chart_type in ("line", "area") and x_kind == "nominal":
        x_kind = "ordinal"
    spec = {"type": chart_type, "title": title.strip()[:120] or f"{y} by {x}",
            "x": x, "y": y, "color": color or None, "x_kind": x_kind, "y_kind": "quantitative",
            "rows": [{k: _clean(v) for k, v in r.items()} for r in df.to_dict(orient="records")],
            "note": note}
    return spec


def store(spec: dict) -> str:
    chart_id = uuid.uuid4().hex[:10]
    with _lock:
        _registry[chart_id] = spec
        while len(_registry) > 300:
            _registry.popitem(last=False)
    return chart_id


def get(chart_id: str) -> dict | None:
    with _lock:
        return _registry.get(chart_id)


def summary(chart_id: str, spec: dict) -> dict:
    """What the LLM sees: enough to describe the chart truthfully, not the whole data."""
    rows = spec["rows"]
    preview = rows[:12]
    out = {"chart_id": chart_id, "status": "chart created and shown to the user", "type": spec["type"],
           "title": spec["title"], "points": len(rows), "preview": preview}
    if rows and spec["type"] != "scatter":
        hi = max(rows, key=lambda r: r[spec["y"]])
        lo = min(rows, key=lambda r: r[spec["y"]])
        out["highest"], out["lowest"] = hi, lo
    if spec["note"]:
        out["note"] = spec["note"]
    return out


def collect(steps: list[dict]) -> list[dict]:
    """Full specs for the charts made during one agent run (attached to the API response)."""
    import json

    charts = []
    for s in steps:
        if s.get("tool") != "make_chart":
            continue
        try:
            obs = json.loads(s.get("observation") or "{}")
        except ValueError:
            continue
        spec = get(obs.get("chart_id", "")) if isinstance(obs, dict) else None
        if spec:
            charts.append(spec)
    return charts
