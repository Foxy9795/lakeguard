"""Real PyIceberg StaticTable adapter supporting Iceberg v1/v2 metadata scans."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa
import pyiceberg
from pyiceberg import expressions as ice_expr
from pyiceberg.table import StaticTable

from lakeguard.adapters.base import EngineAdapter, EngineCapabilities, TableRef, UnsupportedFeatureError, _find_latest_iceberg_metadata
from lakeguard.core.canonical import ExactTimestampNTZ, ExactTimestampTZ
from lakeguard.core.verdict import NaNPolicy
from lakeguard.oracle.query_ast import (
    BinaryOp,
    ColRef,
    Expr,
    FilterNode,
    IsNan,
    IsNotNan,
    IsNotNull,
    IsNull,
    LimitNode,
    Literal as AstLiteral,
    ProjectNode,
    QueryNode,
    ScanNode,
    UnaryOp,
)


def _compile_iceberg_expr(expr: Expr) -> ice_expr.BooleanExpression:
    if isinstance(expr, IsNull) and isinstance(expr.expr, ColRef):
        return ice_expr.IsNull(expr.expr.name)
    if isinstance(expr, IsNotNull) and isinstance(expr.expr, ColRef):
        return ice_expr.NotNull(expr.expr.name)
    if isinstance(expr, IsNan) and isinstance(expr.expr, ColRef):
        return ice_expr.IsNaN(expr.expr.name)
    if isinstance(expr, IsNotNan) and isinstance(expr.expr, ColRef):
        return ice_expr.NotNaN(expr.expr.name)
    if isinstance(expr, UnaryOp) and expr.op == "NOT":
        return ice_expr.Not(_compile_iceberg_expr(expr.expr))
    if isinstance(expr, BinaryOp):
        if expr.op == "AND":
            return ice_expr.And(_compile_iceberg_expr(expr.left), _compile_iceberg_expr(expr.right))
        if expr.op == "OR":
            return ice_expr.Or(_compile_iceberg_expr(expr.left), _compile_iceberg_expr(expr.right))
        if isinstance(expr.left, ColRef) and isinstance(expr.right, AstLiteral):
            col = expr.left.name
            val = expr.right.value
            if val is None:
                return ice_expr.AlwaysFalse()
            if isinstance(val, ExactTimestampTZ):
                val = datetime.fromtimestamp(val.epoch_sec, tz=timezone.utc).replace(
                    microsecond=val.nano_of_sec // 1000
                ).isoformat()
            elif isinstance(val, ExactTimestampNTZ):
                val = datetime(
                    val.year, val.month, val.day, val.hour, val.minute, val.second, val.nanosecond // 1000
                ).isoformat()
            if expr.op == "=":
                return ice_expr.EqualTo(col, val)
            if expr.op == "!=":
                return ice_expr.NotEqualTo(col, val)
            if expr.op == "<":
                return ice_expr.LessThan(col, val)
            if expr.op == "<=":
                return ice_expr.LessThanOrEqual(col, val)
            if expr.op == ">":
                return ice_expr.GreaterThan(col, val)
            if expr.op == ">=":
                return ice_expr.GreaterThanOrEqual(col, val)
    raise UnsupportedFeatureError(f"Unsupported PyIceberg filter expression: {type(expr).__name__}")


def _to_static_table_uri(lp: Path) -> str:
    meta = _find_latest_iceberg_metadata(lp) if lp.is_dir() else lp.resolve()
    p_posix = meta.resolve().as_posix()
    return f"file://{p_posix}"


class PyIcebergAdapter(EngineAdapter):
    """Executes Iceberg metadata scans using PyIceberg's native `StaticTable` scanner."""

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_name="pyiceberg",
            engine_version=pyiceberg.__version__,
            supported_formats=frozenset({"iceberg"}),
            supported_nodes=frozenset({"ScanNode", "FilterNode", "ProjectNode", "LimitNode"}),
            supported_exprs=frozenset({"ColRef", "Literal", "BinaryOp", "UnaryOp", "IsNull", "IsNotNull", "IsNan", "IsNotNan"}),
            supports_explain=False,
            supports_time_travel=True,
            nan_policy=NaNPolicy.IEEE_754,
            notes="PyIceberg StaticTable native reader (position deletes supported; no equality delete support; v1/v2 only)",
        )

    def _unwrap_scan_chain(self, node: QueryNode) -> tuple[TableRef | None, list[str] | None, Any, int | None]:
        row_filter: Any = ice_expr.AlwaysTrue()
        selected: list[str] | None = None
        limit: int | None = None
        cur: QueryNode = node
        filters: list[ice_expr.BooleanExpression] = []
        while True:
            if isinstance(cur, LimitNode):
                if cur.offset != 0:
                    raise UnsupportedFeatureError("PyIceberg scan does not support non-zero OFFSET")
                limit = cur.limit
                cur = cur.child
            elif isinstance(cur, ProjectNode):
                cols = []
                for it in cur.items:
                    if not isinstance(it.expr, ColRef) or it.alias != it.expr.name:
                        raise UnsupportedFeatureError("PyIceberg ProjectNode supports plain column selection only")
                    cols.append(it.expr.name)
                selected = cols
                cur = cur.child
            elif isinstance(cur, FilterNode):
                filters.append(_compile_iceberg_expr(cur.predicate))
                cur = cur.child
            elif isinstance(cur, ScanNode):
                if cur.columns is not None and selected is None:
                    selected = list(cur.columns)
                break
            else:
                raise UnsupportedFeatureError(f"Unsupported PyIceberg AST node: {type(cur).__name__}")
        for f in filters:
            row_filter = f if row_filter == ice_expr.AlwaysTrue() else ice_expr.And(row_filter, f)
        return None, selected, row_filter, limit

    def _execute_impl(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef],
        *,
        timeout_s: float | None,
        max_memory_mib: float | None,
        capture_plan: bool,
    ) -> tuple[pa.Table, str | None, str | None]:
        tref = next(iter(tables.values()))
        _, selected, row_filter, limit = self._unwrap_scan_chain(query)
        uri = _to_static_table_uri(tref.local_path())
        tbl = StaticTable.from_metadata(uri)
        kwargs: dict[str, Any] = {"row_filter": row_filter}
        if selected is not None:
            kwargs["selected_fields"] = tuple(selected)
        if tref.snapshot_id is not None:
            kwargs["snapshot_id"] = tref.snapshot_id
        if limit is not None:
            kwargs["limit"] = limit
        scan = tbl.scan(**kwargs)
        try:
            pa_tbl = scan.to_arrow()
        except (NotImplementedError, ValueError) as exc:
            msg = str(exc).lower()
            if "equality delete" in msg or "does not yet support" in msg or "unsupported" in msg:
                raise UnsupportedFeatureError(str(exc)) from exc
            raise
        desc = f"StaticTable({uri}).scan(row_filter={row_filter}, snapshot_id={tref.snapshot_id}, limit={limit})"
        return pa_tbl, desc, desc
