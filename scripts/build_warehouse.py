"""Convert the raw tables (csv / xlsx / parquet) into ONE compressed DuckDB file: artifacts/warehouse.duckdb.

After this, the app reads the file instead of the raw files: startup is near-instant, memory use drops,
and the raw files are no longer needed on the server.

    python scripts/build_warehouse.py              # build if missing or out of date
    python scripts/build_warehouse.py --force      # always rebuild
    python scripts/build_warehouse.py --status     # show what is there and whether it is up to date

People's names (customer_name, seller_contact_name) are left out of the file when HIDE_PII / PUBLIC_MODE is on,
so a public deployment never even stores them. Close the app before rebuilding (Windows locks open files).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb  # noqa: E402

from ecomai.core.config import get_settings, hide_pii  # noqa: E402
from ecomai.core.exceptions import DataNotFoundError, SchemaValidationError  # noqa: E402
from ecomai.data.loader import DataRepository  # noqa: E402
from ecomai.data.schema import TABLES  # noqa: E402
from ecomai.data.warehouse import PII_COLUMNS  # noqa: E402


def _source_sql(con: duckdb.DuckDBPyConnection, path: Path, name: str) -> str:
    """A SELECT that reads one raw file with DuckDB's own readers (streamed, low memory)."""
    p = path.as_posix().replace("'", "''")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return f"SELECT * FROM read_parquet('{p}')"
    if suffix == ".csv":
        for enc in ("utf-8", "latin-1"):
            sql = f"SELECT * FROM read_csv('{p}', header=true, sample_size=-1, encoding='{enc}')"
            try:
                con.execute(f"DESCRIBE {sql}")
                return sql
            except duckdb.Error:
                continue
        raise SchemaValidationError(f"Could not read {path.name} as UTF-8 or Latin-1 CSV")
    import pandas as pd  # Excel: DuckDB has no built-in reader for every Excel flavour, use pandas

    con.register(f"_xl_{name}", pd.read_excel(path))
    return f"SELECT * FROM _xl_{name}"


def _warn_if_names(out: Path) -> None:
    """Public server + a file that still contains people's names -> say how to fix it."""
    if not hide_pii():
        return
    con = duckdb.connect(str(out), read_only=True)
    try:
        meta = dict(con.execute("SELECT * FROM _meta").fetchall())
    except duckdb.Error:
        meta = {}
    finally:
        con.close()
    if meta.get("names_removed") != "true":
        print("WARNING: this file still contains customer/seller names. The app hides them, but rebuild it\n"
              "  with PUBLIC_MODE=true before uploading:  python scripts/build_warehouse.py --force")


def build(force: bool = False, drop_names: bool | None = None) -> Path:
    s = get_settings()
    out = s.warehouse_path
    raw = DataRepository(source="csv")
    try:
        files = raw.discover()
        if not files:
            raise DataNotFoundError(f"No data files found in {raw.raw_dir}")
    except DataNotFoundError:
        if out.exists() and not force:  # e.g. a server that only received the warehouse file
            print(f"No raw files here - using the existing warehouse file: {out}")
            _warn_if_names(out)
            return out
        raise
    if not force and out.exists() and not _stale(out, files):
        print(f"Up to date: {out}  (use --force to rebuild)")
        return out
    drop_names = hide_pii() if drop_names is None else drop_names
    tmp = out.with_name(out.stem + ".building.duckdb")
    tmp.unlink(missing_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(tmp))
    t0 = time.perf_counter()
    counts: dict[str, int] = {}
    try:
        for name, path in files.items():
            schema = TABLES[name]
            src = _source_sql(con, path, name)
            found = {r[0].strip().lower(): r[0] for r in con.execute(f"DESCRIBE {src}").fetchall()}
            missing = [c for c in schema.columns if c not in found]
            if missing:
                raise SchemaValidationError(f"{path.name}: missing columns {missing} (found {list(found)})")
            cols = []
            for col in schema.columns:  # the schema's columns, lower-case names, datetimes typed
                if drop_names and (name, col) in PII_COLUMNS:
                    continue
                ref = '"' + found[col].replace('"', '""') + '"'
                cols.append(f"TRY_CAST({ref} AS TIMESTAMP) AS {col}" if col in schema.datetime_cols
                            else f"{ref} AS {col}")
            con.execute(f"CREATE TABLE {name} AS SELECT {', '.join(cols)} FROM ({src})")
            counts[name] = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            print(f"  {name:14s} {counts[name]:>10,} rows  <- {path.name}")
        con.execute("CREATE TABLE _meta (key VARCHAR, value VARCHAR)")
        meta = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source_dir": str(raw.raw_dir), "names_removed": str(drop_names).lower()}
        con.executemany("INSERT INTO _meta VALUES (?, ?)", list(meta.items()))
        con.execute("CHECKPOINT")
    finally:
        con.close()
    try:
        os.replace(tmp, out)
    except PermissionError:
        sys.exit(f"\nCould not replace {out} - it is in use. Close the app (both windows) and run this again.")
    mb = out.stat().st_size / 1e6
    print(f"\nBuilt {out}  ({mb:,.0f} MB, {sum(counts.values()):,} rows, {time.perf_counter() - t0:.0f}s)"
          + ("  - people's names left out" if drop_names else ""))
    return out


def _stale(out: Path, files: dict[str, Path]) -> bool:
    built = out.stat().st_mtime
    return any(p.exists() and p.stat().st_mtime > built for p in files.values())


def status() -> None:
    s = get_settings()
    out = s.warehouse_path
    if not out.exists():
        print(f"No warehouse file yet ({out}). The app reads the raw files. Build it with:\n"
              "  python scripts/build_warehouse.py")
        return
    con = duckdb.connect(str(out), read_only=True)
    meta = dict(con.execute("SELECT key, value FROM _meta").fetchall()) if \
        "_meta" in {r[0] for r in con.execute("SHOW TABLES").fetchall()} else {}
    print(f"File: {out}  ({out.stat().st_size / 1e6:,.0f} MB)")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    for (t,) in con.execute("SHOW TABLES").fetchall():
        if not t.startswith("_"):
            print(f"  {t:14s} {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>10,} rows")
    con.close()
    try:
        files = DataRepository(source="csv").discover()
        print("  up to date with the raw files" if not _stale(out, files) else
              "  OUT OF DATE: raw files changed since the build - run with --force")
    except Exception:  # noqa: BLE001 - raw folder may not exist on a server, which is fine
        print("  (raw files not available here - nothing to compare against)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild even if the file is up to date")
    ap.add_argument("--status", action="store_true", help="show the current file and exit")
    ap.add_argument("--keep-names", action="store_true", help="keep people's names even if HIDE_PII is on")
    a = ap.parse_args()
    if a.status:
        status()
    else:
        build(force=a.force, drop_names=False if a.keep_names else None)
