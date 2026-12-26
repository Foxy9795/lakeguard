"""Real Polars LazyFrame adapter supporting Parquet, Apache Iceberg, and Delta Lake."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa
import polars as pl

from lakeguard.adapters.base import (
    EngineAdapter,
    EngineCapabilities,
    TableRef,
    UnsupportedFeatureError,
    _find_latest_iceberg_metadata,
)
from lakeguard.core.types import DecimalType, FloatType, IntType, StringType
from lakeguard.core.verdict import NaNPolicy
from lakeguard.oracle.query_ast import (
    AggregateNode,
    BinaryOp,
    Cast,
    Coalesce,
    ColRef,
    DateTrunc,
    DistinctNode,
    Expr,
    FilterNode,
    GetField,
    IsDistinctFrom,
    IsNan,
    IsNotDistinctFrom,
    IsNotNan,
    IsNotNull,
    IsNull,
    JoinNode,
    LimitNode,
    Literal as AstLiteral,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
    UnaryOp,
    UnionAllNode,
)


def _to_polars_dtype(lt: Any) -> pl.DataType:
    if isinstance(lt, IntType):
        return pl.Int32() if lt.bits <= 32 else pl.Int64()
    if isinstance(lt, FloatType):
        return pl.Float32() if lt.bits <= 32 else pl.Float64()
    if isinstance(lt, DecimalType):
        return pl.Decimal(lt.precision, lt.scale)
    if isinstance(lt, StringType):
        return pl.String()
    raise UnsupportedFeatureError(f"Unsupported Polars cast target type: {lt}")


def _compile_polars_expr(expr: Expr) -> pl.Expr:
    if isinstance(expr, ColRef):
        return pl.col(expr.name)
    if isinstance(expr, AstLiteral):
        return pl.lit(expr.value)
    if isinstance(expr, UnaryOp):
        inner = _compile_polars_expr(expr.expr)
        if expr.op == "NOT":
            return ~inner
        if expr.op == "-":
            return -inner
        return inner
    if isinstance(expr, BinaryOp):
        l = _compile_polars_expr(expr.left)
        r = _compile_polars_expr(expr.right)
        ops = {
            "+": lambda a, b: a + b,
            "-": lambda a, b: a - b,
            "*": lambda a, b: a * b,
            "/": lambda a, b: a / b,
            "=": lambda a, b: a == b,
            "!=": lambda a, b: a != b,
            "<": lambda a, b: a < b,
            "<=": lambda a, b: a <= b,
            ">": lambda a, b: a > b,
            ">=": lambda a, b: a >= b,
            "AND": lambda a, b: a & b,
            "OR": lambda a, b: a | b,
        }
        return ops[expr.op](l, r)
    if isinstance(expr, IsNull):
        return _compile_polars_expr(expr.expr).is_null()
    if isinstance(expr, IsNotNull):
        return _compile_polars_expr(expr.expr).is_not_null()
    if isinstance(expr, IsNan):
        return _compile_polars_expr(expr.expr).is_nan()
    if isinstance(expr, IsNotNan):
        return _compile_polars_expr(expr.expr).is_not_nan()
    if isinstance(expr, IsDistinctFrom):
        return _compile_polars_expr(expr.left).ne_missing(_compile_polars_expr(expr.right))
    if isinstance(expr, IsNotDistinctFrom):
        return _compile_polars_expr(expr.left).eq_missing(_compile_polars_expr(expr.right))
    if isinstance(expr, Coalesce):
        return pl.coalesce([_compile_polars_expr(e) for e in expr.exprs])
    if isinstance(expr, Cast):
        return _compile_polars_expr(expr.expr).cast(_to_polars_dtype(expr.target_type))
    if isinstance(expr, GetField):
        return _compile_polars_expr(expr.expr).struct.field(expr.field_name)
    if isinstance(expr, DateTrunc):
        unit_map = {"year": "1y", "month": "1mo", "day": "1d", "hour": "1h"}
        return _compile_polars_expr(expr.expr).dt.truncate(unit_map[expr.unit])
    raise UnsupportedFeatureError(f"Unsupported Polars expression {type(expr).__name__}")


class PolarsAdapter(EngineAdapter):
    """Executes relational ASTs over Parquet, Iceberg, and Delta Lake using Polars LazyFrame."""

    def __init__(self, *, streaming: bool = False) -> None:
        self._streaming = streaming

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_name="polars",
            engine_version=pl.__version__,
            supported_formats=frozenset({"parquet", "iceberg", "delta"}),
            supported_nodes=frozenset(
                {
                    "ScanNode",
                    "FilterNode",
                    "ProjectNode",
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
            supported_join_types=frozenset(),
            supported_agg_funcs=frozenset({"COUNT", "COUNT_COL", "SUM", "AVG", "MIN", "MAX", "BOOL_AND", "BOOL_OR"}),
            supports_explain=True,
            supports_time_travel=True,
            nan_policy=NaNPolicy.TOTAL_ORDER,
            notes="Polars LazyFrame optimizer; relies on pyiceberg/deltalake bindings for lakehouse scans; no equality deletes in Iceberg scan",
        )

    def _scan_table(self, tref: TableRef) -> pl.LazyFrame:
        lp = tref.local_path().resolve()
        if tref.format == "parquet":
            src = str(lp / "*.parquet") if lp.is_dir() else str(lp)
            return pl.scan_parquet(src)
        if tref.format == "iceberg":
            meta_p = _find_latest_iceberg_metadata(lp) if lp.is_dir() else lp
            if tref.snapshot_id is not None:
                return pl.scan_iceberg(str(meta_p), snapshot_id=tref.snapshot_id)
            return pl.scan_iceberg(str(meta_p))
        if tref.format == "delta":
            if tref.version is not None:
                return pl.scan_delta(str(lp), version=tref.version)
            return pl.scan_delta(str(lp))
        raise UnsupportedFeatureError(f"Unsupported format {tref.format!r} for Polars")

    def _build_lazy(self, node: QueryNode, tables: Mapping[str, TableRef]) -> pl.LazyFrame:
        if isinstance(node, ScanNode):
            lf = self._scan_table(tables[node.table_name])
            if node.columns is not None:
                lf = lf.select(list(node.columns))
            return lf
        if isinstance(node, FilterNode):
            return self._build_lazy(node.child, tables).filter(_compile_polars_expr(node.predicate))
        if isinstance(node, ProjectNode):
            exprs = [_compile_polars_expr(it.expr).alias(it.alias) for it in node.items]
            return self._build_lazy(node.child, tables).select(exprs)
        if isinstance(node, AggregateNode):
            child_lf = self._build_lazy(node.child, tables)
            gb_exprs = []
            for idx, g in enumerate(node.group_by):
                e = _compile_polars_expr(g)
                if node.group_by_aliases:
                    e = e.alias(node.group_by_aliases[idx])
                gb_exprs.append(e)
            agg_exprs = []
            for agg in node.aggregations:
                if agg.func == "COUNT":
                    agg_exprs.append(pl.len().cast(pl.Int64).alias(agg.alias))
                else:
                    assert agg.expr is not None
                    ce = _compile_polars_expr(agg.expr)
                    if agg.distinct:
                        ce = ce.unique()
                    if agg.func == "COUNT_COL":
                        agg_exprs.append(ce.drop_nulls().count().cast(pl.Int64).alias(agg.alias))
                    elif agg.func == "SUM":
                        agg_exprs.append(ce.sum().alias(agg.alias))
                    elif agg.func == "AVG":
                        agg_exprs.append(ce.mean().alias(agg.alias))
                    elif agg.func == "MIN":
                        agg_exprs.append(ce.min().alias(agg.alias))
                    elif agg.func == "MAX":
                        agg_exprs.append(ce.max().alias(agg.alias))
                    elif agg.func == "BOOL_AND":
                        agg_exprs.append(ce.all().alias(agg.alias))
                    elif agg.func == "BOOL_OR":
                        agg_exprs.append(ce.any().alias(agg.alias))
            if not gb_exprs:
                return child_lf.select(agg_exprs)
            return child_lf.group_by(gb_exprs).agg(agg_exprs)
        if isinstance(node, DistinctNode):
            return self._build_lazy(node.child, tables).unique(maintain_order=False)
        if isinstance(node, UnionAllNode):
            return pl.concat([self._build_lazy(node.left, tables), self._build_lazy(node.right, tables)], how="vertical")
        if isinstance(node, SortNode):
            child_lf = self._build_lazy(node.child, tables)
            by = [_compile_polars_expr(ob.expr) for ob in node.order_by]
            desc = [not ob.ascending for ob in node.order_by]
            nl = [
                not (ob.nulls_first if ob.nulls_first is not None else (not ob.ascending))
                for ob in node.order_by
            ]
            return child_lf.sort(by=by, descending=desc, nulls_last=nl)
        if isinstance(node, LimitNode):
            child_lf = self._build_lazy(node.child, tables)
            return child_lf.slice(node.offset, node.limit)
        raise UnsupportedFeatureError(f"Unsupported Polars node {type(node).__name__}")

    def _execute_impl(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef],
        *,
        timeout_s: float | None,
        max_memory_mib: float | None,
        capture_plan: bool,
    ) -> tuple[pa.Table, str | None, str | None]:
        lf = self._build_lazy(query, tables)
        plan_text: str | None = None
        if capture_plan:
            try:
                plan_text = lf.explain()
            except Exception as exc:
                plan_text = f"explain unavailable: {exc}"
        df = lf.collect(engine="streaming" if self._streaming else "in-memory")
        return df.to_arrow(), plan_text, plan_text
