"""Real PyArrow Dataset + Arrow Compute adapter supporting Parquet."""

from __future__ import annotations

from typing import Any, Mapping

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds

from lakeguard.adapters.base import EngineAdapter, EngineCapabilities, TableRef, UnsupportedFeatureError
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
    SortNode,
    UnaryOp,
)


def _compile_pa_expr(expr: Expr) -> pc.Expression:
    if isinstance(expr, ColRef):
        return pds.field(expr.name)
    if isinstance(expr, AstLiteral):
        return pds.scalar(expr.value)
    if isinstance(expr, UnaryOp):
        inner = _compile_pa_expr(expr.expr)
        if expr.op == "NOT":
            return ~inner
        if expr.op == "-":
            return pc.negate(inner)  # type: ignore[return-value]
        return inner
    if isinstance(expr, IsNull):
        return _compile_pa_expr(expr.expr).is_null(nan_is_null=False)
    if isinstance(expr, IsNotNull):
        return _compile_pa_expr(expr.expr).is_valid()
    if isinstance(expr, IsNan):
        return _compile_pa_expr(expr.expr).is_nan()
    if isinstance(expr, IsNotNan):
        return ~_compile_pa_expr(expr.expr).is_nan()
    if isinstance(expr, BinaryOp):
        l = _compile_pa_expr(expr.left)
        r = _compile_pa_expr(expr.right)
        if expr.op == "=":
            return l == r
        if expr.op == "!=":
            return l != r
        if expr.op == "<":
            return l < r
        if expr.op == "<=":
            return l <= r
        if expr.op == ">":
            return l > r
        if expr.op == ">=":
            return l >= r
        if expr.op == "AND":
            return l & r
        if expr.op == "OR":
            return l | r
        if expr.op in ("+", "-", "*", "/"):
            fn_name = {"+": "add", "-": "subtract", "*": "multiply", "/": "divide"}[expr.op]
            return pc.Expression._call(fn_name, [l, r])  # type: ignore[return-value]
    raise UnsupportedFeatureError(f"Unsupported PyArrow dataset expression: {type(expr).__name__}")


def _eval_pa_project_expr(expr: Expr, tbl: pa.Table) -> pa.Array:
    if isinstance(expr, ColRef):
        return tbl.column(expr.name)
    if isinstance(expr, AstLiteral):
        return pa.array([expr.value] * tbl.num_rows)
    if isinstance(expr, UnaryOp):
        arr = _eval_pa_project_expr(expr.expr, tbl)
        if expr.op == "NOT":
            return pc.invert(arr)
        if expr.op == "-":
            return pc.negate(arr)
        return arr
    if isinstance(expr, BinaryOp):
        l = _eval_pa_project_expr(expr.left, tbl)
        r = _eval_pa_project_expr(expr.right, tbl)
        fn = {
            "+": pc.add,
            "-": pc.subtract,
            "*": pc.multiply,
            "/": pc.divide,
            "=": pc.equal,
            "!=": pc.not_equal,
            "<": pc.less,
            "<=": pc.less_equal,
            ">": pc.greater,
            ">=": pc.greater_equal,
            "AND": pc.and_kleene,
            "OR": pc.or_kleene,
        }[expr.op]
        return fn(l, r)
    raise UnsupportedFeatureError(f"Unsupported PyArrow projection expr: {type(expr).__name__}")


class PyArrowAdapter(EngineAdapter):
    """Executes relational ASTs against Parquet datasets via PyArrow Dataset & Compute."""

    def __init__(self, *, use_threads: bool = True) -> None:
        self._use_threads = use_threads

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_name="pyarrow",
            engine_version=pa.__version__,
            supported_formats=frozenset({"parquet"}),
            supported_nodes=frozenset({"ScanNode", "FilterNode", "ProjectNode", "SortNode", "LimitNode"}),
            supported_exprs=frozenset({"ColRef", "Literal", "BinaryOp", "UnaryOp", "IsNull", "IsNotNull", "IsNan", "IsNotNan"}),
            supported_join_types=frozenset(),
            supported_agg_funcs=frozenset(),
            supports_explain=False,
            supports_time_travel=False,
            nan_policy=NaNPolicy.IEEE_754,
            notes="PyArrow Dataset Parquet reader & Arrow Compute evaluator (IEEE-754 float predicates)",
        )

    def _run_node(self, node: QueryNode, tables: Mapping[str, TableRef]) -> tuple[pa.Table, str]:
        if isinstance(node, ScanNode):
            lp = tables[node.table_name].local_path().resolve()
            dataset = pds.dataset(str(lp), format="parquet")
            cols = list(node.columns) if node.columns is not None else None
            return dataset.to_table(columns=cols, use_threads=self._use_threads), f"pds.dataset({lp.name}).to_table(columns={cols})"

        if isinstance(node, FilterNode) and isinstance(node.child, ScanNode):
            lp = tables[node.child.table_name].local_path().resolve()
            dataset = pds.dataset(str(lp), format="parquet")
            cols = list(node.child.columns) if node.child.columns is not None else None
            filt = _compile_pa_expr(node.predicate)
            return dataset.to_table(columns=cols, filter=filt, use_threads=self._use_threads), f"pds.dataset({lp.name}).to_table(filter={filt})"

        if isinstance(node, FilterNode):
            tbl, desc = self._run_node(node.child, tables)
            # Materialize in-memory dataset to evaluate filter uniformly via pyarrow.dataset
            mem_ds = pds.dataset(tbl)
            filt = _compile_pa_expr(node.predicate)
            return mem_ds.to_table(filter=filt), f"{desc} -> filter({filt})"

        if isinstance(node, ProjectNode):
            tbl, desc = self._run_node(node.child, tables)
            arrays = [_eval_pa_project_expr(it.expr, tbl) for it in node.items]
            names = [it.alias for it in node.items]
            return pa.Table.from_arrays(arrays, names=names), f"{desc} -> project({names})"

        if isinstance(node, SortNode):
            tbl, desc = self._run_node(node.child, tables)
            sort_keys = []
            for ob in node.order_by:
                if not isinstance(ob.expr, ColRef):
                    raise UnsupportedFeatureError("PyArrow SortNode supports ColRef sort keys only")
                nf = ob.nulls_first if ob.nulls_first is not None else (not ob.ascending)
                sort_keys.append(
                    (ob.expr.name, "ascending" if ob.ascending else "descending", "at_start" if nf else "at_end")
                )
            return tbl.sort_by(sort_keys), f"{desc} -> sort_by({sort_keys})"

        if isinstance(node, LimitNode):
            tbl, desc = self._run_node(node.child, tables)
            return tbl.slice(node.offset, node.limit), f"{desc} -> slice({node.offset}, {node.limit})"

        raise UnsupportedFeatureError(f"Unsupported PyArrow node: {type(node).__name__}")

    def _execute_impl(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef],
        *,
        timeout_s: float | None,
        max_memory_mib: float | None,
        capture_plan: bool,
    ) -> tuple[pa.Table, str | None, str | None]:
        tbl, desc = self._run_node(query, tables)
        return tbl, desc, desc
