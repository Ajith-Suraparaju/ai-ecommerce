"""The DuckDB warehouse file: built once from the raw files, then used instead of them."""
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

from ecomai.core.exceptions import SchemaValidationError
from ecomai.data.loader import DataRepository, data_source
from ecomai.data.warehouse import Warehouse

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_warehouse", ROOT / "scripts" / "build_warehouse.py")
bw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bw)


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "warehouse.duckdb"
    monkeypatch.setenv("WAREHOUSE_PATH", str(path))
    bw.build(force=True, drop_names=False)
    return path


def test_build_creates_file_and_app_switches_to_it(db):
    assert db.exists() and data_source() == "duckdb"
    assert DataRepository().source == "duckdb"


def test_file_mode_gives_identical_answers(db):
    csv, file = Warehouse(DataRepository(source="csv")), Warehouse(DataRepository(source="duckdb"))
    assert csv.kpis() == file.kpis()
    q = "SELECT customer_state, COUNT(*) AS n, ROUND(AVG(delivery_days), 3) AS d FROM order_facts GROUP BY 1 ORDER BY 1"
    assert csv.query(q).equals(file.query(q))
    a, b = DataRepository(source="csv").load("order_items"), DataRepository(source="duckdb").load("order_items")
    assert a.shape == b.shape and str(b.shipping_limit_date.dtype).startswith("datetime64")


def test_up_to_date_detection(db, capsys):
    bw.build()                                             # nothing changed
    assert "Up to date" in capsys.readouterr().out
    raw = DataRepository(source="csv").discover()["orders"]
    later = time.time() + 5
    os.utime(raw, (later, later))                          # a raw file changed after the build
    assert bw._stale(db, DataRepository(source="csv").discover())


def test_build_rejects_files_with_missing_columns(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "orders.csv").write_text("order_id,customer_id\n1,2\n")
    (raw / "table_map.json").write_text(json.dumps({"orders": "orders.csv"}))
    monkeypatch.setenv("WAREHOUSE_PATH", str(tmp_path / "w.duckdb"))
    monkeypatch.setattr(bw, "DataRepository", lambda source="csv": DataRepository(raw, source="csv"))
    with pytest.raises(SchemaValidationError, match="missing columns"):
        bw.build(force=True)


def test_public_build_leaves_names_out_of_the_file(tmp_path, monkeypatch):
    path = tmp_path / "public.duckdb"
    monkeypatch.setenv("WAREHOUSE_PATH", str(path))
    monkeypatch.setenv("PUBLIC_MODE", "true")
    bw.build(force=True)
    import duckdb

    con = duckdb.connect(str(path), read_only=True)
    cols = [r[0] for r in con.execute("DESCRIBE customers").fetchall()]
    assert "customer_name" not in cols and "customer_state" in cols
    assert dict(con.execute("SELECT * FROM _meta").fetchall())["names_removed"] == "true"
    con.close()


def test_public_mode_never_exposes_names_from_an_older_file(db, monkeypatch):
    monkeypatch.setenv("PUBLIC_MODE", "true")              # file was built WITH names
    wh = Warehouse(DataRepository(source="duckdb"))
    assert "customer_name" not in wh.query("SELECT * FROM customers LIMIT 1").columns
    with pytest.raises(Exception):                         # the raw file is detached: no back door
        wh.query("SELECT customer_name FROM wh.main.customers")


def test_file_mode_keeps_the_security_lock(db):
    wh = Warehouse(DataRepository(source="duckdb"))
    for sql in ["SELECT * FROM read_text('.env')", "SELECT * FROM read_csv('pyproject.toml')"]:
        with pytest.raises(Exception):
            wh.query(sql)
    assert wh.query("SELECT COUNT(*) AS n FROM orders").n[0] == 1500


def test_profile_is_computed_inside_duckdb(db):
    prof = {p["table"]: p for p in DataRepository(source="duckdb").profile()}
    assert prof["orders"]["rows"] == 1500 and prof["orders"]["columns"] == 8


def test_server_with_only_the_warehouse_file(db, tmp_path, monkeypatch, capsys):
    empty = tmp_path / "no_raw"
    empty.mkdir()
    monkeypatch.setattr(bw, "DataRepository", lambda source="csv": DataRepository(empty, source="csv"))
    assert bw.build() == db                                   # keeps the uploaded file, no error
    assert "using the existing warehouse file" in capsys.readouterr().out
    with pytest.raises(Exception):                            # --force with no raw files must not wipe it
        bw.build(force=True)
    assert db.exists()
