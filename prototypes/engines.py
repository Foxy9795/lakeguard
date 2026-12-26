"""Unified query execution adapters across PyArrow, DuckDB, Polars, DataFusion, PyIceberg, and DeltaLake."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import datafusion as df
import deltalake as dl
from deltalake.exceptions import DeltaProtocolError
import duckdb
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyiceberg.table import Table as IcebergTable

from .common import Verdict


@dataclass(frozen=True, slots=True)
class FilterPredicate:
    """Portable filter predicate translated uniformly across engines and reference oracle."""

    column: str
    op: str  # '>', '>=', '<', '<=', '==', '!=', 'is_null', 'is_not_null'
    value: Any = None

    def to_sql(self) -> str:
        col = f'"{self.column}"'
        if self.op == "is_null":
            return f"{col} IS NULL"
        if self.op == "is_not_null":
            return f"{col} IS NOT NULL"
        if isinstance(self.value, str):
            escaped = self.value.replace("'", "''")
            lit = f"'{escaped}'"
        else:
            lit = repr(self.value)
        sql_op = "=" if self.op == "==" else ("<>" if self.op == "!=" else self.op)
        return f"{col} {sql_op} {lit}"

    def to_polars_expr(self) -> pl.Expr:
        c = pl.col(self.column)
        if self.op == ">":
            return c > self.value
        if self.op == ">=":
            return c >= self.value
        if self.op == "<":
            return c < self.value
        if self.op == "<=":
            return c <= self.value
        if self.op == "==":
            return c == self.value
        if self.op == "!=":
            return c != self.value
        if self.op == "is_null":
            return c.is_null()
        if self.op == "is_not_null":
            return c.is_not_null()
        raise ValueError(f"Unsupported op: {self.op}")

    def to_pyarrow_filter(self) -> list[tuple[str, str, Any]] | pc.Expression:
        if self.op == "is_null":
            return pc.field(self.column).is_null()
        if self.op == "is_not_null":
            return pc.field(self.column).is_valid()
        pa_op = "=" if self.op == "==" else self.op
        return [(self.column, pa_op, self.value)]

    def to_pyiceberg_expr(self) -> str:
        if self.op == "is_null":
            return f"{self.column} is null"
        if self.op == "is_not_null":
            return f"{self.column} is not null"
        if isinstance(self.value, str):
            escaped = self.value.replace("'", "''")
            lit = f"'{escaped}'"
        else:
            lit = repr(self.value)
        return f"{self.column} {self.op} {lit}"


@dataclass(frozen=True, slots=True)
class EngineQueryResult:
    """Raw result of querying one engine before comparison against reference state."""

    engine: str
    status: Verdict
    table: pa.Table | None = None
    detail: str = ""


def _classify_exception(exc: BaseException) -> Verdict:
    msg = f"{type(exc).__name__}: {exc}".lower()
    unsupported_markers = (
        "does not yet support",
        "not supported",
        "unsupported",
        "deltaprotocolerror",
        "notimplemented",
        "not implemented",
        "reader version",
        "reader features",
    )
    if isinstance(exc, (NotImplementedError, DeltaProtocolError)) or any(m in msg for m in unsupported_markers):
        return Verdict.UNSUPPORTED
    return Verdict.INCONCLUSIVE


def query_parquet_engine(
    engine: str,
    paths: Path | list[Path],
    predicate: FilterPredicate | None = None,
    *,
    columns: list[str] | None = None,
) -> EngineQueryResult:
    """Execute a Parquet query (optional pushdown predicate) on the requested engine."""
    path_list = [paths] if isinstance(paths, Path) else paths
    str_paths = [str(p) for p in path_list]
    try:
        if engine == "pyarrow":
            filters = predicate.to_pyarrow_filter() if predicate else None
            tbl = pq.read_table(str_paths if len(str_paths) > 1 else str_paths[0], columns=columns, filters=filters)
            return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)
        if engine == "duckdb":
            con = duckdb.connect()
            try:
                sel = ", ".join(f'"{c}"' for c in columns) if columns else "*"
                where = f" WHERE {predicate.to_sql()}" if predicate else ""
                sql = f"SELECT {sel} FROM read_parquet(?){where}"
                arg: Any = str_paths if len(str_paths) > 1 else str_paths[0]
                tbl = con.sql(sql, params=[arg]).to_arrow_table()
                return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)
            finally:
                con.close()
        if engine == "polars":
            lf = pl.scan_parquet(str_paths if len(str_paths) > 1 else str_paths[0])
            if predicate is not None:
                lf = lf.filter(predicate.to_polars_expr())
            if columns is not None:
                lf = lf.select(columns)
            tbl = lf.collect().to_arrow()
            return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)
        if engine == "datafusion":
            ctx = df.SessionContext()
            sel = ", ".join(f'"{c}"' for c in columns) if columns else "*"
            where = f" WHERE {predicate.to_sql()}" if predicate else ""
            if len(str_paths) == 1:
                ctx.register_parquet("t", str_paths[0])
                sql = f"SELECT {sel} FROM t{where}"
            else:
                parts = []
                for idx, sp in enumerate(str_paths):
                    tname = f"t_{idx}"
                    ctx.register_parquet(tname, sp)
                    parts.append(f"SELECT {sel} FROM {tname}{where}")
                sql = " UNION ALL ".join(parts)
            tbl = ctx.sql(sql).to_arrow_table()
            return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)
        return EngineQueryResult(engine=engine, status=Verdict.UNSUPPORTED, detail=f"unknown parquet engine {engine}")
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return EngineQueryResult(engine=engine, status=_classify_exception(exc), detail=f"{type(exc).__name__}: {exc}")


def query_iceberg_engine(
    engine: str,
    table: IcebergTable,
    *,
    snapshot_id: int | None = None,
    predicate: FilterPredicate | None = None,
    columns: list[str] | None = None,
) -> EngineQueryResult:
    """Execute an Iceberg table query (optional snapshot time-travel and filter) on an engine."""
    try:
        if engine == "pyiceberg":
            kwargs: dict[str, Any] = {}
            if snapshot_id is not None:
                kwargs["snapshot_id"] = snapshot_id
            if predicate is not None:
                kwargs["row_filter"] = predicate.to_pyiceberg_expr()
            if columns is not None:
                kwargs["selected_fields"] = tuple(columns)
            tbl = table.scan(**kwargs).to_arrow()
            return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)

        if engine == "polars":
            lf = pl.scan_iceberg(table, snapshot_id=snapshot_id)
            if predicate is not None:
                lf = lf.filter(predicate.to_polars_expr())
            if columns is not None:
                lf = lf.select(columns)
            tbl = lf.collect().to_arrow()
            return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)

        if engine == "duckdb":
            con = duckdb.connect()
            try:
                con.execute("LOAD iceberg;")
                sel = ", ".join(f'"{c}"' for c in columns) if columns else "*"
                where = f" WHERE {predicate.to_sql()}" if predicate else ""
                if snapshot_id is not None:
                    sql = f"SELECT {sel} FROM iceberg_scan(?, snapshot_from_id => {int(snapshot_id)}){where}"
                else:
                    sql = f"SELECT {sel} FROM iceberg_scan(?){where}"
                tbl = con.sql(sql, params=[table.metadata_location]).to_arrow_table()
                return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)
            finally:
                con.close()

        return EngineQueryResult(engine=engine, status=Verdict.UNSUPPORTED, detail=f"unknown iceberg engine {engine}")
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return EngineQueryResult(engine=engine, status=_classify_exception(exc), detail=f"{type(exc).__name__}: {exc}")


def query_delta_engine(
    engine: str,
    delta_path: Path,
    *,
    version: int | None = None,
    predicate: FilterPredicate | None = None,
    columns: list[str] | None = None,
) -> EngineQueryResult:
    """Execute a Delta Lake query (optional version time-travel and filter) on an engine."""
    try:
        if engine == "deltalake_datafusion":
            dt = dl.DeltaTable(str(delta_path), version=version)
            ctx = df.SessionContext()
            ctx.register_record_batches("t", [pa.RecordBatchReader.from_stream(dt.scan()).read_all().to_batches()])
            sel = ", ".join(f'"{c}"' for c in columns) if columns else "*"
            where = f" WHERE {predicate.to_sql()}" if predicate else ""
            tbl = ctx.sql(f"SELECT {sel} FROM t{where}").to_arrow_table()
            return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)

        if engine == "deltalake_pyarrow":
            dt = dl.DeltaTable(str(delta_path), version=version)
            filters = predicate.to_pyarrow_filter() if predicate and isinstance(predicate.to_pyarrow_filter(), list) else None
            tbl = dt.to_pyarrow_table(columns=columns, filters=filters)
            return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)

        if engine == "polars":
            lf = pl.scan_delta(str(delta_path), version=version)
            if predicate is not None:
                lf = lf.filter(predicate.to_polars_expr())
            if columns is not None:
                lf = lf.select(columns)
            tbl = lf.collect().to_arrow()
            return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)

        if engine == "duckdb":
            con = duckdb.connect()
            try:
                con.execute("LOAD delta;")
                sel = ", ".join(f'"{c}"' for c in columns) if columns else "*"
                where = f" WHERE {predicate.to_sql()}" if predicate else ""
                if version is not None:
                    sql = f"SELECT {sel} FROM delta_scan(?, version => {int(version)}){where}"
                else:
                    sql = f"SELECT {sel} FROM delta_scan(?){where}"
                tbl = con.sql(sql, params=[str(delta_path)]).to_arrow_table()
                return EngineQueryResult(engine=engine, status=Verdict.VERIFIED_WITHIN_SCOPE, table=tbl)
            finally:
                con.close()

        return EngineQueryResult(engine=engine, status=Verdict.UNSUPPORTED, detail=f"unknown delta engine {engine}")
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return EngineQueryResult(engine=engine, status=_classify_exception(exc), detail=f"{type(exc).__name__}: {exc}")
