"""Shared parameterized relational SQL compiler for SQL-backed adapters (DuckDB, DataFusion)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import math
from typing import Any, Literal, Mapping

from lakeguard.core.canonical import ExactTimestampNTZ, ExactTimestampTZ
from lakeguard.core.types import DateType, DecimalType, FloatType, IntType, StringType, TimestampType
from lakeguard.oracle.query_ast import (
    AggItem,
    AggregateNode,
    BinaryOp,
    BucketExpr,
    Cast,
    ColRef,
    Coalesce,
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

SQLDialect = Literal["duckdb", "datafusion"]


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def quote_str(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def compile_literal_sql(lit: AstLiteral, dialect: SQLDialect) -> str:
    v = lit.value
    lt = lit.logical_type
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, int):
        if isinstance(lt, IntType) and lt.bits <= 32:
            return f"CAST({v} AS INT)"
        return f"CAST({v} AS BIGINT)"
    if isinstance(v, float):
        cast_t = "FLOAT" if (isinstance(lt, FloatType) and lt.bits <= 32) else "DOUBLE"
        if math.isnan(v):
            return f"CAST('NaN' AS {cast_t})"
        if math.isinf(v):
            return f"CAST('{'Infinity' if v > 0 else '-Infinity'}' AS {cast_t})"
        return f"CAST({repr(v)} AS {cast_t})"
    if isinstance(v, Decimal):
        p = lt.precision if isinstance(lt, DecimalType) else max(18, len(str(v).replace("-", "").replace(".", "")))
        s = lt.scale if isinstance(lt, DecimalType) else max(0, -v.as_tuple().exponent if isinstance(v.as_tuple().exponent, int) else 0)
        return f"CAST('{str(v)}' AS DECIMAL({p}, {s}))"
    if isinstance(v, date):
        return f"DATE '{v.isoformat()}'"
    if isinstance(v, ExactTimestampTZ):
        from datetime import datetime, timezone
        # Format ISO timestamp accurately when within standard Gregorian bounds
        sec = v.epoch_sec
        ns = v.nano_of_sec
        from lakeguard.core.canonical import _civil_from_days
        days, sod = divmod(sec, 86400)
        yr, mo, dy = _civil_from_days(days)
        hh, rem = divmod(sod, 3600)
        mm, ss = divmod(rem, 60)
        frac = f"{ns:09d}" if v.unit == "ns" else f"{ns // 1000:06d}"
        s_val = f"{yr:04d}-{mo:02d}-{dy:02d} {hh:02d}:{mm:02d}:{ss:02d}.{frac}+00:00"
        return f"CAST('{s_val}' AS TIMESTAMPTZ)"
    if isinstance(v, ExactTimestampNTZ):
        frac = f"{v.nanosecond:09d}" if v.unit == "ns" else f"{v.nanosecond // 1000:06d}"
        s_val = f"{v.year:04d}-{v.month:02d}-{v.day:02d} {v.hour:02d}:{v.minute:02d}:{v.second:02d}.{frac}"
        return f"CAST('{s_val}' AS TIMESTAMP)"
    if isinstance(v, bytes):
        return f"FROM_HEX('{v.hex()}')" if dialect == "duckdb" else f"X'{v.hex()}'"
    return quote_str(str(v))


def compile_expr_sql(expr: Expr, dialect: SQLDialect, *, col_prefix: str | None = None) -> str:
    if isinstance(expr, ColRef):
        ident = quote_ident(expr.name)
        if expr.qualifier:
            return f"{quote_ident(expr.qualifier)}.{ident}"
        if col_prefix:
            return f"{col_prefix}.{ident}"
        return ident
    if isinstance(expr, AstLiteral):
        return compile_literal_sql(expr, dialect)
    if isinstance(expr, UnaryOp):
        inner = compile_expr_sql(expr.expr, dialect, col_prefix=col_prefix)
        if expr.op == "NOT":
            return f"(NOT ({inner}))"
        return f"({expr.op}({inner}))"
    if isinstance(expr, BinaryOp):
        l = compile_expr_sql(expr.left, dialect, col_prefix=col_prefix)
        r = compile_expr_sql(expr.right, dialect, col_prefix=col_prefix)
        op = "<>" if expr.op == "!=" else expr.op
        return f"({l} {op} {r})"
    if isinstance(expr, IsNull):
        return f"(({compile_expr_sql(expr.expr, dialect, col_prefix=col_prefix)}) IS NULL)"
    if isinstance(expr, IsNotNull):
        return f"(({compile_expr_sql(expr.expr, dialect, col_prefix=col_prefix)}) IS NOT NULL)"
    if isinstance(expr, IsNan):
        return f"isnan({compile_expr_sql(expr.expr, dialect, col_prefix=col_prefix)})"
    if isinstance(expr, IsNotNan):
        return f"(NOT isnan({compile_expr_sql(expr.expr, dialect, col_prefix=col_prefix)}))"
    if isinstance(expr, IsDistinctFrom):
        l = compile_expr_sql(expr.left, dialect, col_prefix=col_prefix)
        r = compile_expr_sql(expr.right, dialect, col_prefix=col_prefix)
        return f"({l} IS DISTINCT FROM {r})"
    if isinstance(expr, IsNotDistinctFrom):
        l = compile_expr_sql(expr.left, dialect, col_prefix=col_prefix)
        r = compile_expr_sql(expr.right, dialect, col_prefix=col_prefix)
        return f"({l} IS NOT DISTINCT FROM {r})"
    if isinstance(expr, Coalesce):
        parts = ", ".join(compile_expr_sql(e, dialect, col_prefix=col_prefix) for e in expr.exprs)
        return f"COALESCE({parts})"
    if isinstance(expr, Cast):
        inner = compile_expr_sql(expr.expr, dialect, col_prefix=col_prefix)
        t_sql = _logical_type_to_sql(expr.target_type, dialect)
        return f"CAST({inner} AS {t_sql})"
    if isinstance(expr, GetField):
        inner = compile_expr_sql(expr.expr, dialect, col_prefix=col_prefix)
        if dialect == "duckdb":
            return f"struct_extract({inner}, {quote_str(expr.field_name)})"
        return f"({inner})[{quote_str(expr.field_name)}]"
    if isinstance(expr, DateTrunc):
        inner = compile_expr_sql(expr.expr, dialect, col_prefix=col_prefix)
        return f"DATE_TRUNC({quote_str(expr.unit)}, {inner})"
    if isinstance(expr, BucketExpr):
        raise ValueError("BucketExpr SQL pushdown requires engine-specific Murmur3 UDF")
    raise ValueError(f"Unsupported AST expression for SQL compilation: {type(expr).__name__}")


def _logical_type_to_sql(lt: Any, dialect: SQLDialect) -> str:
    if isinstance(lt, IntType):
        return "INTEGER" if lt.bits <= 32 else "BIGINT"
    if isinstance(lt, FloatType):
        return "FLOAT" if lt.bits <= 32 else "DOUBLE"
    if isinstance(lt, DecimalType):
        return f"DECIMAL({lt.precision}, {lt.scale})"
    if isinstance(lt, StringType):
        return "VARCHAR"
    if isinstance(lt, DateType):
        return "DATE"
    if isinstance(lt, TimestampType):
        return "TIMESTAMPTZ" if lt.is_tz else "TIMESTAMP"
    return "VARCHAR"


def _agg_item_sql(agg: AggItem, dialect: SQLDialect) -> str:
    alias = quote_ident(agg.alias)
    if agg.func == "COUNT":
        return f"COUNT(*) AS {alias}"
    assert agg.expr is not None
    inner = compile_expr_sql(agg.expr, dialect)
    dist = "DISTINCT " if agg.distinct else ""
    if agg.func == "COUNT_COL":
        return f"COUNT({dist}{inner}) AS {alias}"
    return f"{agg.func}({dist}{inner}) AS {alias}"


def compile_query_to_sql(
    node: QueryNode,
    table_sources: Mapping[str, str],
    dialect: SQLDialect = "duckdb",
    *,
    col_names_by_table: Mapping[str, list[str]] | None = None,
) -> str:
    """Compile a `QueryNode` AST into a stand-alone SQL query against `table_sources`."""
    counter = 0

    def _next_sub() -> str:
        nonlocal counter
        counter += 1
        return f"_lg_q{counter}"

    def _from_item(n: QueryNode) -> tuple[str, str | None]:
        if isinstance(n, ScanNode):
            al = n.alias or n.table_name
            if n.columns is None:
                return f"{table_sources[n.table_name]} AS {quote_ident(al)}", al
            return f"({_compile(n)}) AS {quote_ident(al)}", al
        if isinstance(n, JoinNode):
            l_from, la = _from_item(n.left)
            r_from, ra = _from_item(n.right)
            if la and ra and la == ra:
                r_al = _next_sub()
                r_from = f"({_compile(n.right)}) AS {r_al}"
            jt = n.join_type.upper()
            cond_sql = compile_expr_sql(n.condition, dialect) if n.condition is not None else "TRUE"
            if n.join_type == "cross":
                return f"{l_from} CROSS JOIN {r_from}", None
            if n.join_type == "semi":
                return f"{l_from} SEMI JOIN {r_from} ON {cond_sql}", None
            if n.join_type == "anti":
                return f"{l_from} ANTI JOIN {r_from} ON {cond_sql}", None
            return f"{l_from} {jt} JOIN {r_from} ON {cond_sql}", None
        return f"({_compile(n)}) AS {_next_sub()}", None

    def _compile(n: QueryNode) -> str:
        if isinstance(n, ScanNode):
            src = table_sources[n.table_name]
            if n.columns is None:
                return f"SELECT * FROM {src}"
            cols = ", ".join(quote_ident(c) for c in n.columns)
            return f"SELECT {cols} FROM {src}"

        if isinstance(n, FilterNode):
            from_sql, _ = _from_item(n.child)
            pred_sql = compile_expr_sql(n.predicate, dialect)
            return f"SELECT * FROM {from_sql} WHERE {pred_sql}"

        if isinstance(n, ProjectNode):
            from_sql, _ = _from_item(n.child)
            projs = ", ".join(
                f"{compile_expr_sql(it.expr, dialect)} AS {quote_ident(it.alias)}"
                for it in n.items
            )
            return f"SELECT {projs} FROM {from_sql}"

        if isinstance(n, AggregateNode):
            from_sql, _ = _from_item(n.child)
            gb_exprs = [compile_expr_sql(g, dialect) for g in n.group_by]
            if n.group_by_aliases:
                gb_sel = [f"{g_sql} AS {quote_ident(al)}" for g_sql, al in zip(gb_exprs, n.group_by_aliases)]
            else:
                gb_sel = list(gb_exprs)
            agg_sel = [_agg_item_sql(a, dialect) for a in n.aggregations]
            sel_clause = ", ".join([*gb_sel, *agg_sel])
            gb_clause = f" GROUP BY {', '.join(gb_exprs)}" if gb_exprs else ""
            return f"SELECT {sel_clause} FROM {from_sql}{gb_clause}"

        if isinstance(n, DistinctNode):
            sub = _compile(n.child)
            return f"SELECT DISTINCT * FROM ({sub}) AS {_next_sub()}"

        if isinstance(n, UnionAllNode):
            l_sql = _compile(n.left)
            r_sql = _compile(n.right)
            return f"({l_sql}) UNION ALL ({r_sql})"

        def _order_clause(ob_items: tuple[Any, ...], child_n: QueryNode) -> str:
            proj_map: dict[tuple[str, str], str] = {}
            if isinstance(child_n, ProjectNode):
                for it in child_n.items:
                    if isinstance(it.expr, ColRef) and it.expr.qualifier:
                        proj_map[(it.expr.qualifier, it.expr.name)] = it.alias
            order_parts: list[str] = []
            for ob in ob_items:
                ob_e = ob.expr
                if isinstance(ob_e, ColRef) and ob_e.qualifier and (ob_e.qualifier, ob_e.name) in proj_map:
                    ob_e = ColRef(name=proj_map[(ob_e.qualifier, ob_e.name)], qualifier=None)
                es = compile_expr_sql(ob_e, dialect)
                dir_s = "ASC" if ob.ascending else "DESC"
                nf = ob.nulls_first if ob.nulls_first is not None else (not ob.ascending)
                null_s = "NULLS FIRST" if nf else "NULLS LAST"
                order_parts.append(f"{es} {dir_s} {null_s}")
            return ", ".join(order_parts)

        if isinstance(n, SortNode):
            from_sql, _ = _from_item(n.child)
            return f"SELECT * FROM {from_sql} ORDER BY {_order_clause(n.order_by, n.child)}"

        if isinstance(n, LimitNode):
            off_s = f" OFFSET {n.offset}" if n.offset > 0 else ""
            if isinstance(n.child, SortNode):
                from_sql, _ = _from_item(n.child.child)
                return f"SELECT * FROM {from_sql} ORDER BY {_order_clause(n.child.order_by, n.child.child)} LIMIT {n.limit}{off_s}"
            from_sql, _ = _from_item(n.child)
            return f"SELECT * FROM {from_sql} LIMIT {n.limit}{off_s}"

        if isinstance(n, JoinNode):
            joined_from, _ = _from_item(n)
            return f"SELECT * FROM {joined_from}"

        raise ValueError(f"Unsupported QueryNode for SQL compilation: {type(n).__name__}")

    return _compile(node)
