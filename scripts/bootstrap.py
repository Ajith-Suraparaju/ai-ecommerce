"""One-shot setup: validate data -> build warehouse -> train ML models -> build the RAG index.

    python scripts/bootstrap.py               # everything
    python scripts/bootstrap.py --skip-rag    # skip embeddings (fastest)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # build_warehouse.py

from ecomai.core.config import get_settings  # noqa: E402


def step(title: str):
    print(f"\n=== {title} " + "=" * (60 - len(title)))
    return time.perf_counter()


def main(skip_rag: bool, rebuild_warehouse: bool = False) -> None:
    s = get_settings()
    t = step("0. DuckDB warehouse file")
    import build_warehouse

    build_warehouse.build(force=rebuild_warehouse)
    print(f"  ({time.perf_counter() - t:.1f}s)")

    t = step("1. Data")
    from ecomai.data.loader import get_repository

    repo = get_repository()
    print(f"Folder: {repo.raw_dir}")
    for row in repo.profile():
        print(f"  {row['table']:14s} {row['rows']:>9,} rows  {row['columns']:>2} cols  nulls {row['null_pct']:>5}%")
    print(f"  ({time.perf_counter() - t:.1f}s)")

    t = step("2. DuckDB warehouse")
    from ecomai.data.warehouse import get_warehouse

    print(json.dumps(get_warehouse().kpis(), indent=2))

    t = step("3. Train ML models (sklearn + PyTorch)")
    from ecomai.ml import service

    for name, m in service.train().items():
        if "best_model" in m:
            summary = f"best={m['best_model']}"
        elif "best_k" in m:
            summary = f"k={m['best_k']} clusters"
        else:
            summary = f"ROC-AUC={m['test_metrics']['roc_auc']} after {m['epochs_run']} epochs"
        print(f"  {name:14s} {summary}")
    print(f"  ({time.perf_counter() - t:.1f}s)  -> {s.models_dir}")

    if not skip_rag:
        t = step(f"4. RAG index ({s.vector_store}, {s.embedding_provider} embeddings)")
        from ecomai.rag.pipeline import get_pipeline

        print(json.dumps(get_pipeline().build(rebuild=True), indent=2))

    print(f"\nDone. LLM key configured: {s.has_llm}. Next:\n"
          "  uvicorn ecomai.api.main:app --reload --app-dir src\n  streamlit run ui/app.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rag", action="store_true")
    ap.add_argument("--rebuild-warehouse", action="store_true", help="rebuild the DuckDB file even if up to date")
    a = ap.parse_args()
    main(a.skip_rag, a.rebuild_warehouse)
