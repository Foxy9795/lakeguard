"""Real DuckDB adapter supporting Parquet, Apache Iceberg, and Delta Lake."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import duckdb
import pyarrow as pa

from lakeguard.adapters.base import EngineAdapter, EngineCapabilities, TableRef
from lakeguard.adapters.sql_compiler import compile_query_to_sql
from lakeguard.core.verdict import NaNPolicy
from lakeguard.oracle.query_ast import QueryNode


class DuckDBAdapter(EngineAdapter):
    """Executes relational ASTs against Parquet, Iceberg, and Delta Lake via DuckDB."""

    def __init__(
        self,
        *,
        disable_stats_pruning: bool = False,
        threads: int = 2,
        session_tz: str | None = "UTC",
    ) -> None:
        self._disable_stats_pruning = disable_stats_pruning
        self._threads = threads
        self._session_tz = session_tz

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_name="duckdb",
            engine_version=duckdb.__version__,
            supported_formats=frozenset({"parquet", "iceberg", "delta"}),
            supported_nodes=frozenset(
                {
                    "ScanNode",
                    "FilterNode",
                    "ProjectNode",
                    "JoinNode",
                    "AggregateNode",
                    "DistinctNode",
                    "UnionAllNode",
                    "SortNode",
                    "LimitNode",
                }
            ),
            supported_exprs=frozenset(
                {
                    "ColRef",
                    "Literal",
                    "BinaryOp",
                    "UnaryOp",
                    "IsNull",
                    "IsNotNull",
                    "IsNan",
                    "IsNotNan",
                    "IsDistinctFrom",
                    "IsNotDistinctFrom",
                    "Coalesce",
                    "Cast",
                    "GetField",
                    "DateTrunc",
                }
            ),
            supported_join_types=frozenset({"inner", "left", "right", "full", "semi", "anti", "cross"}),
            supported_agg_funcs=frozenset({"COUNT", "COUNT_COL", "SUM", "AVG", "MIN", "MAX", "BOOL_AND", "BOOL_OR"}),
            supports_explain=True,
            supports_time_travel=True,
            nan_policy=NaNPolicy.TOTAL_ORDER,
            notes="DuckDB native Parquet, iceberg_scan (allow_moved_paths=true), and delta_scan",
        )

    def _table_expr_for_ref(self, tref: TableRef, con: duckdb.DuckDBPyConnection) -> str:
        lp = tref.local_path()
        p_posix = lp.resolve().as_posix()
        if tref.format == "parquet":
            target = (lp.resolve() / "*.parquet").as_posix() if lp.is_dir() else p_posix
            extra = ", can_have_nan=true" if self._disable_stats_pruning else ""
            return f"read_parquet('{target}'{extra})"

        if tref.format == "iceberg":
            con.execute("LOAD iceberg; SET unsafe_enable_version_guessing = true;")
            tbl_root = (
                lp.parent.parent
                if (lp.is_file() and lp.name.endswith(".metadata.json") and lp.parent.name == "metadata")
                else lp
            )
            opts = ["allow_moved_paths=true"]
            if tref.snapshot_id is not None:
                opts.append(f"snapshot_from_id={int(tref.snapshot_id)}")
            return f"iceberg_scan('{tbl_root.resolve().as_posix()}', {', '.join(opts)})"

        if tref.format == "delta":
            con.execute("LOAD delta;")
            if tref.version is not None:
                return f"delta_scan('{p_posix}', version={int(tref.version)})"
            return f"delta_scan('{p_posix}')"

        raise ValueError(f"Unsupported format {tref.format!r} for DuckDB")

    def _execute_impl(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef],
        *,
        timeout_s: float | None,
        max_memory_mib: float | None,
        capture_plan: bool,
    ) -> tuple[pa.Table, str | None, str | None]:
        con = duckdb.connect(":memory:")
        try:
            con.execute(f"SET threads={int(self._threads)};")
            if self._session_tz is not None:
                safe_tz = self._session_tz.replace("'", "")
                con.execute(f"SET TimeZone='{safe_tz}';")
            if max_memory_mib is not None and max_memory_mib > 32:
                con.execute(f"SET memory_limit='{int(max_memory_mib)}MB';")
            if self._disable_stats_pruning:
                con.execute("SET disabled_optimizers='statistics_propagation';")

            table_sources: dict[str, str] = {}
            for tname, tref in tables.items():
                table_sources[tname] = self._table_expr_for_ref(tref, con)

            sql = compile_query_to_sql(query, table_sources, dialect="duckdb")
            plan_text: str | None = None
            if capture_plan:
                rows = con.sql(f"EXPLAIN {sql}").fetchall()
                plan_text = "\n".join(str(r[-1]) for r in rows)
            pa_tbl = con.sql(sql).to_arrow_table()
            return pa_tbl, plan_text, sql
        finally:
            con.close()
