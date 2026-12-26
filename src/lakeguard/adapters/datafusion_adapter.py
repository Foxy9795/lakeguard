"""Real Apache DataFusion adapter supporting Parquet (and optional Arrow datasets)."""

from __future__ import annotations

from typing import Mapping

import datafusion
import pyarrow as pa
import pyarrow.dataset as ds

from lakeguard.adapters.base import EngineAdapter, EngineCapabilities, TableRef
from lakeguard.adapters.sql_compiler import compile_query_to_sql
from lakeguard.core.verdict import NaNPolicy
from lakeguard.oracle.query_ast import QueryNode


class DataFusionAdapter(EngineAdapter):
    """Executes relational ASTs over Parquet via Apache DataFusion 55+."""

    def __init__(self, *, disable_parquet_pruning: bool = False) -> None:
        self._disable_parquet_pruning = disable_parquet_pruning

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_name="datafusion",
            engine_version=datafusion.__version__,
            supported_formats=frozenset({"parquet"}),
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
            supports_time_travel=False,
            nan_policy=NaNPolicy.TOTAL_ORDER,
            notes="Apache DataFusion native Parquet SQL engine (with optional parquet_pruning toggle)",
        )

    def _execute_impl(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef],
        *,
        timeout_s: float | None,
        max_memory_mib: float | None,
        capture_plan: bool,
    ) -> tuple[pa.Table, str | None, str | None]:
        cfg = datafusion.SessionConfig()
        if self._disable_parquet_pruning:
            cfg = cfg.set("datafusion.execution.parquet.pruning", "false")
            cfg = cfg.set("datafusion.execution.parquet.pushdown_filters", "false")
        ctx = datafusion.SessionContext(cfg)

        table_sources: dict[str, str] = {}
        for idx, (tname, tref) in enumerate(tables.items()):
            reg_name = f"_lg_tbl_{idx}"
            lp = tref.local_path().resolve()
            if lp.is_dir():
                ctx.register_parquet(reg_name, str(lp))
            else:
                ctx.register_parquet(reg_name, str(lp))
            table_sources[tname] = reg_name

        sql = compile_query_to_sql(query, table_sources, dialect="datafusion")
        plan_text: str | None = None
        if capture_plan:
            try:
                plan_df = ctx.sql(f"EXPLAIN {sql}").to_arrow_table()
                plan_text = "\n".join(str(r) for r in plan_df.to_pylist())
            except Exception as exc:
                plan_text = f"explain unavailable: {exc}"
        pa_tbl = ctx.sql(sql).to_arrow_table()
        return pa_tbl, plan_text, sql
