"""DuckDB analytical warehouse + a guarded read-only SQL executor.

The guardrail is what lets an LLM agent run SQL safely (text-to-SQL).
"""
from __future__ import annotations

import os
import re
import threading

import duckdb
import pandas as pd

from ecomai.core.config import get_settings, hide_pii
from ecomai.core.exceptions import UnsafeQueryError
from ecomai.core.logging import get_logger
from ecomai.data.loader import DataRepository, get_repository

log = get_logger(__name__)

PII_COLUMNS = [("customers", "customer_name"), ("sellers", "seller_contact_name")]

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|copy|export|install|load|"
    r"pragma|set|call|replace|truncate|grant|revoke)\b",
    re.IGNORECASE,
)


class Warehouse:
    """In-process DuckDB with every raw table registered + handy analytic views."""

    def __init__(self, repo: DataRepository | None = None) -> None:
        self.repo = repo or get_repository()
        self.con = duckdb.connect(database=":memory:")
        self._lock = threading.Lock()  # duckdb connections are not thread-safe
        self._build()

    def _build(self) -> None:
        tables = set(self.repo.discover())
        if self.repo.source == "duckdb":
            self._attach_file(tables)
        else:
            self._load_frames()
        if {"orders", "order_items", "customers"} <= tables:
            self.con.execute("""
                CREATE OR REPLACE VIEW order_facts AS
                SELECT o.order_id, o.customer_id, c.customer_state, c.customer_segment,
                       o.order_status, o.order_purchase_timestamp,
                       date_trunc('month', o.order_purchase_timestamp) AS order_month,
                       SUM(i.price * (1 - COALESCE(i.discount_rate, 0))) AS net_item_value,
                       SUM(i.freight_value) AS freight,
                       COUNT(*) AS n_items,
                       date_diff('day', o.order_purchase_timestamp,
                                 o.order_delivered_customer_date) AS delivery_days,
                       o.order_delivered_customer_date > o.order_estimated_delivery_date
                           AS is_late
                FROM orders o
                JOIN order_items i USING (order_id)
                LEFT JOIN customers c USING (customer_id)
                GROUP BY ALL
            """)
        if hide_pii() and self.repo.source != "duckdb":  # file mode handles names in _attach_file
            for table, col in PII_COLUMNS:
                if table in tables and col in [c[0] for c in self.con.execute(f"DESCRIBE {table}").fetchall()]:
                    self.con.execute(f"ALTER TABLE {table} DROP COLUMN {col}")
        # Memory cap: past this DuckDB spills to a temp folder instead of the OS killing the process
        # (important in Docker / small servers). Set DUCKDB_MEMORY_LIMIT, e.g. 2GB, to change it.
        tmp = get_settings().artifacts_dir / "duckdb_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        self.con.execute(f"SET temp_directory='{tmp.as_posix()}'")
        self.con.execute(f"SET memory_limit='{os.getenv('DUCKDB_MEMORY_LIMIT', '1GB')}'")
        # Security: everything is loaded, so cut DuckDB off from the file system and network.
        # Without this an LLM-written query like read_text('.env') could leak secrets.
        # lock_configuration stops any later query from switching it back on.
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")
        log.info("Warehouse ready with tables: %s", self.tables())

    def _load_frames(self) -> None:
        """CSV mode: read every raw file into pandas, then into in-memory DuckDB tables."""
        for name, df in self.repo.load_all().items():
            self.con.register(f"_{name}_df", df)
            self.con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _{name}_df")
            self.con.unregister(f"_{name}_df")

    def _attach_file(self, tables: set[str]) -> None:
        """File mode: attach the warehouse file read-only and expose each table as a view - data stays on disk,
        so startup is instant and memory stays low."""
        self.con.execute(f"ATTACH '{self.repo.db_path.as_posix()}' AS wh (READ_ONLY)")
        names_in_file = [(t, c) for t, c in PII_COLUMNS if t in tables and c in
                         [r[0] for r in self.con.execute(f"DESCRIBE wh.main.{t}").fetchall()]]
        if hide_pii() and names_in_file:
            # The attached file itself would still be queryable (wh.main.customers), so copy only the safe
            # columns into memory and detach the file completely. Rebuild the file to avoid this cost.
            log.warning("Warehouse file contains people's names but HIDE_PII is on - copying safe columns into "
                        "memory. Rebuild with PUBLIC_MODE=true: python scripts/build_warehouse.py --force")
            for t in tables:
                cols = [r[0] for r in self.con.execute(f"DESCRIBE wh.main.{t}").fetchall()
                        if (t, r[0]) not in PII_COLUMNS]
                self.con.execute(f"CREATE TABLE {t} AS SELECT {', '.join(cols)} FROM wh.main.{t}")
            self.con.execute("DETACH wh")
        else:
            for t in tables:
                self.con.execute(f"CREATE VIEW {t} AS SELECT * FROM wh.main.{t}")
        log.info("Warehouse: using DuckDB file %s", self.repo.db_path)

    def tables(self) -> list[str]:
        return [r[0] for r in self.con.execute("SHOW TABLES").fetchall()
                if not r[0].startswith("_")]

    def internal_frame(self, sql: str) -> pd.DataFrame:
        """Run a query written by *our own code* (never user/LLM text): no row limit, no timeout.

        Used for feature engineering, where DuckDB does the joins and sampling so that Python
        only receives the final rows instead of millions of raw ones.
        """
        with self._lock:
            return self.con.execute(sql).df()

    def query(self, sql: str, limit: int = 500) -> pd.DataFrame:
        """Execute a *read-only* SELECT/WITH query with a row limit."""
        clean = sql.strip().rstrip(";").strip()
        clean = re.sub(r"^```(sql)?|```$", "", clean, flags=re.IGNORECASE).strip()
        if ";" in clean:
            raise UnsafeQueryError("Only a single statement is allowed.")
        if not re.match(r"^(select|with)\b", clean, re.IGNORECASE):
            raise UnsafeQueryError("Only SELECT / WITH queries are allowed.")
        if _FORBIDDEN.search(clean):
            raise UnsafeQueryError("Query contains a forbidden keyword.")
        timeout = float(os.getenv("SQL_TIMEOUT_SECONDS", "15"))
        with self._lock:
            timer = threading.Timer(timeout, self.con.interrupt)  # cancel runaway queries (e.g. huge joins)
            timer.start()
            try:
                return self.con.execute(f"SELECT * FROM ({clean}) LIMIT {int(limit)}").df()
            except duckdb.InterruptException as exc:
                raise UnsafeQueryError(f"Query took longer than {timeout:.0f} s and was stopped. "
                                       "Add filters or aggregate instead.") from exc
            finally:
                timer.cancel()

    def kpis(self) -> dict:
        df = self.query("""
            SELECT COUNT(DISTINCT order_id) AS orders,
                   COUNT(DISTINCT customer_id) AS customers,
                   ROUND(SUM(net_item_value + freight), 2) AS gmv,
                   ROUND(AVG(net_item_value + freight), 2) AS avg_order_value,
                   ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
                   ROUND(AVG(is_late::INT) * 100, 2) AS late_pct  -- delivered orders only (NULL = not delivered)
            FROM order_facts
        """)
        out = df.iloc[0].to_dict()
        if "order_reviews" in self.tables():
            out["avg_review_score"] = round(
                float(self.query("SELECT AVG(review_score) s FROM order_reviews").s[0]), 2)
        return {k: (None if pd.isna(v) else float(v)) for k, v in out.items()}


_wh: Warehouse | None = None


def get_warehouse() -> Warehouse:
    global _wh
    if _wh is None:
        _wh = Warehouse()
    return _wh


def reset_warehouse() -> None:
    """Drop cached state (used by tests and after the data folder changes)."""
    global _wh
    _wh = None
    import ecomai.data.loader as loader

    loader._repo = None
