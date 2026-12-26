"""Scoped relational query AST and expression definitions for F_ref."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from lakeguard.core.types import LogicalType


class Expr:
    """Base expression node in LakeGuard's scoped relational fragment F_ref."""


@dataclass(frozen=True, slots=True)
class ColRef(Expr):
    name: str
    qualifier: str | None = None


@dataclass(frozen=True, slots=True)
class Literal(Expr):
    value: Any
    logical_type: LogicalType | None = None


@dataclass(frozen=True, slots=True)
class BinaryOp(Expr):
    op: Literal["+", "-", "*", "/", "=", "!=", "<", "<=", ">", ">=", "AND", "OR"]
    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class UnaryOp(Expr):
    op: Literal["NOT", "-", "+"]
    expr: Expr


@dataclass(frozen=True, slots=True)
class IsNull(Expr):
    expr: Expr


@dataclass(frozen=True, slots=True)
class IsNotNull(Expr):
    expr: Expr


@dataclass(frozen=True, slots=True)
class IsNan(Expr):
    expr: Expr


@dataclass(frozen=True, slots=True)
class IsNotNan(Expr):
    expr: Expr


@dataclass(frozen=True, slots=True)
class IsDistinctFrom(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class IsNotDistinctFrom(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True, slots=True)
class Coalesce(Expr):
    exprs: tuple[Expr, ...]


@dataclass(frozen=True, slots=True)
class Cast(Expr):
    expr: Expr
    target_type: LogicalType


@dataclass(frozen=True, slots=True)
class GetField(Expr):
    expr: Expr
    field_name: str


@dataclass(frozen=True, slots=True)
class DateTrunc(Expr):
    unit: Literal["year", "month", "day", "hour"]
    expr: Expr


@dataclass(frozen=True, slots=True)
class BucketExpr(Expr):
    num_buckets: int
    expr: Expr


@dataclass(frozen=True, slots=True)
class UnsupportedExpr(Expr):
    sql_repr: str


@dataclass(frozen=True, slots=True)
class ProjectItem:
    expr: Expr
    alias: str


@dataclass(frozen=True, slots=True)
class AggItem:
    func: Literal["COUNT", "COUNT_COL", "SUM", "AVG", "MIN", "MAX", "BOOL_AND", "BOOL_OR"]
    expr: Expr | None
    alias: str
    distinct: bool = False


@dataclass(frozen=True, slots=True)
class OrderByItem:
    expr: Expr
    ascending: bool = True
    nulls_first: bool | None = None


class QueryNode:
    """Base relational algebra AST node."""


@dataclass(frozen=True, slots=True)
class ScanNode(QueryNode):
    table_name: str = "t"
    alias: str | None = None
    columns: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class FilterNode(QueryNode):
    child: QueryNode
    predicate: Expr


@dataclass(frozen=True, slots=True)
class ProjectNode(QueryNode):
    child: QueryNode
    items: tuple[ProjectItem, ...]


@dataclass(frozen=True, slots=True)
class JoinNode(QueryNode):
    left: QueryNode
    right: QueryNode
    join_type: Literal["inner", "left", "right", "full", "semi", "anti", "cross"] = "inner"
    condition: Expr | None = None


@dataclass(frozen=True, slots=True)
class AggregateNode(QueryNode):
    child: QueryNode
    group_by: tuple[Expr, ...]
    aggregations: tuple[AggItem, ...]
    group_by_aliases: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class DistinctNode(QueryNode):
    child: QueryNode


@dataclass(frozen=True, slots=True)
class UnionAllNode(QueryNode):
    left: QueryNode
    right: QueryNode


@dataclass(frozen=True, slots=True)
class SortNode(QueryNode):
    child: QueryNode
    order_by: tuple[OrderByItem, ...]


@dataclass(frozen=True, slots=True)
class LimitNode(QueryNode):
    child: QueryNode
    limit: int
    offset: int = 0


def expr_referenced_columns(expr: Expr) -> set[str]:
    """Collect all top-level column names referenced by an expression."""
    if isinstance(expr, ColRef):
        return {expr.name}
    if isinstance(expr, (Literal, UnsupportedExpr)):
        return set()
    if isinstance(expr, (BinaryOp, IsDistinctFrom, IsNotDistinctFrom)):
        return expr_referenced_columns(expr.left) | expr_referenced_columns(expr.right)
    if isinstance(expr, (UnaryOp, IsNull, IsNotNull, IsNan, IsNotNan, Cast, GetField, DateTrunc, BucketExpr)):
        return expr_referenced_columns(expr.expr)
    if isinstance(expr, Coalesce):
        out: set[str] = set()
        for e in expr.exprs:
            out |= expr_referenced_columns(e)
        return out
    return set()


def query_referenced_columns(node: QueryNode) -> set[str] | None:
    """Collect column names referenced by `node`, or `None` if `SELECT *` (all columns)."""
    if isinstance(node, ScanNode):
        return set(node.columns) if node.columns is not None else None
    if isinstance(node, FilterNode):
        child_cols = query_referenced_columns(node.child)
        if child_cols is None:
            return None
        return child_cols | expr_referenced_columns(node.predicate)
    if isinstance(node, ProjectNode):
        child_cols = query_referenced_columns(node.child)
        if child_cols is None:
            out: set[str] = set()
            for it in node.items:
                out |= expr_referenced_columns(it.expr)
            return out
        return child_cols
    if isinstance(node, JoinNode):
        lc = query_referenced_columns(node.left)
        rc = query_referenced_columns(node.right)
        if lc is None or rc is None:
            return None
        cond_cols = expr_referenced_columns(node.condition) if node.condition is not None else set()
        return lc | rc | cond_cols
    if isinstance(node, AggregateNode):
        child_cols = query_referenced_columns(node.child)
        if child_cols is not None:
            return child_cols
        out = set()
        for g in node.group_by:
            out |= expr_referenced_columns(g)
        for a in node.aggregations:
            if a.expr is not None:
                out |= expr_referenced_columns(a.expr)
        return out
    if isinstance(node, (DistinctNode, SortNode, LimitNode)):
        return query_referenced_columns(node.child)
    if isinstance(node, UnionAllNode):
        lc = query_referenced_columns(node.left)
        rc = query_referenced_columns(node.right)
        if lc is None or rc is None:
            return None
        return lc | rc
    return None


def is_full_table_scan(node: QueryNode) -> bool:
    """Return True iff `node` is strictly a trivial full-table scan `SELECT *` (Tier 0A eligible)."""
    return isinstance(node, ScanNode) and node.columns is None
