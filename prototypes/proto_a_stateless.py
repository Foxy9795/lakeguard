"""Proto A: Stateless file-level Parquet interop baseline (Parquity-style + direct Parquity runner)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any

import datafusion as df
import duckdb
import parquity.case as pq_case
from parquity.case.arrow import arrow_to_rows as parquity_arrow_to_rows
from parquity.engines import resolve_engine_selection, resolve_reader_selection
from parquity.matrix import run_matrix as parquity_run_matrix
from parquity.model import Case as ParquityCase
from parquity.scans.discovery import ScanConfigurationError
from parquity.scans.workflow import execute_scan as parquity_execute_scan
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .common import (
    EngineOutcome,
    Verdict,
    arrow_table_to_multiset,
    measure_execution,
)


@dataclass(frozen=True, slots=True)
class ProtoAConfig:
    """Configuration for stateless file-level Parquet checks."""

    writers: tuple[str, ...] = ("pyarrow", "duckdb", "polars")
    readers: tuple[str, ...] = ("pyarrow", "duckdb", "polars", "datafusion")
    positional_row_check: bool = True


def _write_parquet(engine: str, table: pa.Table, path: Path) -> None:
    if engine == "pyarrow":
        pq.write_table(table, path)
    elif engine == "duckdb":
        con = duckdb.connect()
        try:
            con.register("src_tbl", table)
            con.execute(f"COPY src_tbl TO '{path.as_posix()}' (FORMAT PARQUET)")
        finally:
            con.close()
    elif engine == "polars":
        pl.from_arrow(table).write_parquet(path)
    else:
        raise ValueError(f"Unsupported writer engine: {engine}")


def _read_parquet(engine: str, path: Path) -> pa.Table:
    if engine == "pyarrow":
        return pq.read_table(path)
    if engine == "duckdb":
        con = duckdb.connect()
        try:
            return con.sql(f"SELECT * FROM read_parquet('{path.as_posix()}')").to_arrow_table()
        finally:
            con.close()
    if engine == "polars":
        return pl.read_parquet(path).to_arrow()
    if engine == "datafusion":
        ctx = df.SessionContext()
        ctx.register_parquet("t", str(path))
        return ctx.sql("SELECT * FROM t").to_arrow_table()
    raise ValueError(f"Unsupported reader engine: {engine}")


def _tables_equal_positional(expected: pa.Table, actual: pa.Table) -> tuple[bool, str]:
    if expected.column_names != actual.column_names:
        return False, f"column names differ: {expected.column_names} vs {actual.column_names}"
    if expected.num_rows != actual.num_rows:
        return False, f"row count differs: {expected.num_rows} vs {actual.num_rows}"
    if expected.schema.types != actual.schema.types:
        return False, f"schema types differ: {expected.schema.types} vs {actual.schema.types}"
    if expected.to_pylist() != actual.to_pylist():
        # Handle NaN positional equality like Parquity does
        for idx, (r1, r2) in enumerate(zip(expected.to_pylist(), actual.to_pylist(), strict=True)):
            if arrow_table_to_multiset(expected.slice(idx, 1)) != arrow_table_to_multiset(actual.slice(idx, 1)):
                return False, f"positional row {idx} mismatch: {r1!r} vs {r2!r}"
    return True, "positional schema and values match"


def run_proto_a_matrix(
    expected_table: pa.Table,
    *,
    config: ProtoAConfig | None = None,
) -> tuple[Verdict, str, list[EngineOutcome], float, float, float]:
    """Run Parquity-style writer x reader stateless Parquet matrix on an in-memory Arrow table."""
    cfg = config or ProtoAConfig()
    outcomes: list[EngineOutcome] = []

    def _run() -> tuple[Verdict, str]:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            any_error = False
            for writer in cfg.writers:
                fpath = root / f"{writer}.parquet"
                try:
                    _write_parquet(writer, expected_table, fpath)
                except Exception as exc:
                    any_error = True
                    outcomes.append(
                        EngineOutcome(
                            engine=f"write:{writer}",
                            verdict=Verdict.UNSUPPORTED,
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    continue
                for reader in cfg.readers:
                    try:
                        observed = _read_parquet(reader, fpath)
                        if cfg.positional_row_check:
                            ok, detail = _tables_equal_positional(expected_table, observed)
                        else:
                            ok = (
                                expected_table.column_names == observed.column_names
                                and expected_table.schema.types == observed.schema.types
                                and arrow_table_to_multiset(expected_table) == arrow_table_to_multiset(observed)
                            )
                            detail = "multiset match" if ok else "multiset/schema mismatch"
                        verdict = Verdict.VERIFIED_WITHIN_SCOPE if ok else Verdict.INCORRECT
                        if not ok:
                            any_error = True
                        outcomes.append(
                            EngineOutcome(
                                engine=f"{writer}->{reader}",
                                verdict=verdict,
                                detail=detail,
                                row_count=observed.num_rows,
                                schema_str=str(observed.schema),
                            )
                        )
                    except Exception as exc:
                        any_error = True
                        outcomes.append(
                            EngineOutcome(
                                engine=f"{writer}->{reader}",
                                verdict=Verdict.UNSUPPORTED,
                                detail=f"{type(exc).__name__}: {exc}",
                            )
                        )
            if any_error:
                bad = [o for o in outcomes if o.verdict is not Verdict.VERIFIED_WITHIN_SCOPE]
                return bad[0].verdict, f"{len(bad)}/{len(outcomes)} matrix cells failed: {bad[0].detail}"
            return Verdict.VERIFIED_WITHIN_SCOPE, f"all {len(outcomes)} writer->reader cells passed"

    (verdict, detail), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, outcomes, elapsed_ms, peak_mib, py_kib


def run_proto_a_scan_directory(
    directory: Path,
    *,
    readers: tuple[str, ...] = ("pyarrow", "duckdb", "polars", "datafusion"),
    filter_sql: str | None = None,
) -> tuple[Verdict, str, list[EngineOutcome], float, float, float]:
    """Stateless directory scan: inspects every .parquet file independently across readers.

    Models Parquity's `scan` behavior: ignores Iceberg/Delta logs, delete-file roles,
    field-ID lineage, and snapshot boundaries; detects only per-file reader disagreements.
    """
    outcomes: list[EngineOutcome] = []

    def _run() -> tuple[Verdict, str]:
        parquet_files = sorted(directory.rglob("*.parquet"))
        if not parquet_files:
            return Verdict.INCONCLUSIVE, f"no parquet files found in {directory}"
        disagreements: list[str] = []
        for pf in parquet_files:
            signatures: dict[str, Any] = {}
            for reader in readers:
                try:
                    tbl = _read_parquet(reader, pf)
                    sig = (
                        tuple(tbl.column_names),
                        tuple(str(t) for t in tbl.schema.types),
                        frozenset(arrow_table_to_multiset(tbl).items()),
                    )
                    signatures[reader] = sig
                    outcomes.append(
                        EngineOutcome(
                            engine=f"{pf.name}:{reader}",
                            verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                            detail=f"rows={tbl.num_rows}, cols={tbl.column_names}",
                            row_count=tbl.num_rows,
                        )
                    )
                except Exception as exc:
                    signatures[reader] = f"ERR:{type(exc).__name__}:{exc}"
                    outcomes.append(
                        EngineOutcome(
                            engine=f"{pf.name}:{reader}",
                            verdict=Verdict.UNSUPPORTED,
                            detail=f"{type(exc).__name__}: {exc}",
                        )
                    )
            if len(set(signatures.values())) > 1:
                disagreements.append(f"{pf.name}: {len(set(signatures.values()))} distinct reader outputs")
        if filter_sql:
            # Stateless file-level scanner has no query-plan filter oracle across table snapshots
            pass
        if disagreements:
            return Verdict.INCORRECT, "; ".join(disagreements)
        return (
            Verdict.VERIFIED_WITHIN_SCOPE,
            f"stateless scan saw {len(parquet_files)} raw parquet file(s) with full reader agreement",
        )

    (verdict, detail), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, outcomes, elapsed_ms, peak_mib, py_kib


def run_parquity_scan_baseline(
    source_path: Path,
    *,
    readers: tuple[str, ...] = ("pyarrow", "duckdb", "polars", "datafusion"),
) -> tuple[Verdict, str, float, float, float, dict[str, Any]]:
    """Execute the real installed `parquity` 0.2.2 `execute_scan` API on a file or directory."""

    def _run() -> tuple[Verdict, str, dict[str, Any]]:
        selection = resolve_reader_selection(readers)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            dest = Path(tmp) / "parquity_scan_out"
            try:
                execution = parquity_execute_scan(
                    source_path,
                    dest,
                    selection,
                    timeout_seconds=30,
                    max_saved=16,
                )
            except ScanConfigurationError as exc:
                return (
                    Verdict.UNSUPPORTED,
                    f"parquity scan unsupported on host OS ({exc.kind}): {exc.detail}",
                    {"parquity_scan_error": exc.kind},
                )
            saved_diffs = 0 if execution.run is None else len(execution.run.files)
            extra = {
                "parquity_evaluated_files": execution.evaluated_files,
                "parquity_saved_differences": saved_diffs,
            }
            if saved_diffs > 0:
                return (
                    Verdict.INCORRECT,
                    f"parquity scan flagged {saved_diffs}/{execution.evaluated_files} file(s)",
                    extra,
                )
            return (
                Verdict.VERIFIED_WITHIN_SCOPE,
                f"parquity scan found 0 disagreements across {execution.evaluated_files} file(s)",
                extra,
            )

    (verdict, detail, extra), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, elapsed_ms, peak_mib, py_kib, extra


def arrow_to_parquity_case(table: pa.Table) -> ParquityCase | None:
    """Convert simple Arrow tables into a Parquity `Case` for `parquity.matrix.run_matrix` baseline."""
    type_map: dict[Any, pq_case.TypeSpec] = {
        pa.bool_(): pq_case.TypeSpec(pq_case.Kind.BOOL),
        pa.int32(): pq_case.TypeSpec(pq_case.Kind.INT32),
        pa.int64(): pq_case.TypeSpec(pq_case.Kind.INT64),
        pa.float32(): pq_case.TypeSpec(pq_case.Kind.FLOAT32),
        pa.float64(): pq_case.TypeSpec(pq_case.Kind.FLOAT64),
        pa.string(): pq_case.TypeSpec(pq_case.Kind.STRING),
        pa.binary(): pq_case.TypeSpec(pq_case.Kind.BINARY),
        pa.date32(): pq_case.TypeSpec(pq_case.Kind.DATE32),
    }
    fields: list[pq_case.Field] = []
    for f in table.schema:
        spec = type_map.get(f.type)
        if spec is None and pa.types.is_decimal(f.type):
            spec = pq_case.TypeSpec(pq_case.Kind.DECIMAL128, precision=f.type.precision, scale=f.type.scale)
        elif spec is None and pa.types.is_timestamp(f.type):
            spec = pq_case.TypeSpec(
                pq_case.Kind.TIMESTAMP,
                unit=f.type.unit,
                timezone=f.type.tz,
            )
        if spec is None:
            return None
        fields.append(pq_case.Field(f.name, spec, nullable=f.nullable))
    field_tuple = tuple(fields)
    rows = parquity_arrow_to_rows(table, field_tuple)
    return ParquityCase(field_tuple, rows)


def run_parquity_matrix_baseline(
    table: pa.Table,
    *,
    writers: tuple[str, ...] = ("pyarrow", "duckdb", "polars"),
    readers: tuple[str, ...] = ("pyarrow", "duckdb", "polars", "datafusion"),
) -> tuple[Verdict, str, float, float, float, dict[str, Any]]:
    """Run real `parquity.matrix.run_matrix` when table types fall within Parquity's case schema."""
    case = arrow_to_parquity_case(table)
    if case is None:
        return (
            Verdict.UNSUPPORTED,
            "table schema outside Parquity Case types",
            0.0,
            0.0,
            0.0,
            {"parquity_supported": False},
        )

    def _run() -> tuple[Verdict, str, dict[str, Any]]:
        sel = resolve_engine_selection(writers, readers)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            run = parquity_run_matrix(case, Path(tmp), sel.writers, sel.readers)
            failed = [r for r in run.results if r.verdict.value != "PASS"]
            extra = {
                "parquity_cells": len(run.results),
                "parquity_failed_cells": len(failed),
                "parquity_first_failure": failed[0].detail if failed else None,
            }
            if failed:
                return (
                    Verdict.INCORRECT,
                    f"parquity matrix failed {len(failed)}/{len(run.results)} cells: {failed[0].detail}",
                    extra,
                )
            return (
                Verdict.VERIFIED_WITHIN_SCOPE,
                f"parquity matrix passed all {len(run.results)} cells",
                extra,
            )

    (verdict, detail, extra), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, elapsed_ms, peak_mib, py_kib, extra
