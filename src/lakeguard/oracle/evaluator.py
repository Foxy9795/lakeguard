"""Pushdown-free scoped relational AST evaluator for F_ref."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
import math
import time
from typing import Any, Mapping, Sequence

from lakeguard.core.canonical import (
    CanonicalMode,
    ExactTimestampNTZ,
    ExactTimestampTZ,
    _civil_from_days,
    canonical_encode,
    canonicalize_value,
)
from lakeguard.core.multiset import SortKey, _sort_component_key
from lakeguard.core.types import (
    BinaryType,
    BoolType,
    DateType,
    DecimalType,
    FieldSpec,
    FloatType,
    IntType,
    ListType,
    LogicalType,
    MapType,
    SchemaSpec,
    StringType,
    StructType,
    TimestampType,
    TimeType,
    UnsupportedType,
    UuidType,
)
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.oracle.partitions import apply_partition_transform, partition_transform_result_type
from lakeguard.oracle.query_ast import (
    AggItem,
    AggregateNode,
    BinaryOp,
    BucketExpr,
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
    Literal,
    ProjectItem,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
    UnaryOp,
    UnionAllNode,
    UnsupportedExpr,
)


class _UnsupportedQueryError(Exception):
    pass


class _BudgetExceededError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Result of evaluating a scoped relational AST over reference tables."""

    verdict: Verdict
    schema: SchemaSpec | None
    rows: list[dict[str, Any]]
    sort_keys: tuple[SortKey, ...] = ()
    limit: int | None = None
    offset: int = 0
    fp_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    detail: str = ""
    unsupported_reason: str | None = None


def _infer_literal_type(val: Any) -> LogicalType:
    if val is None:
        return BoolType()
    if isinstance(val, bool):
        return BoolType()
    if isinstance(val, int):
        return IntType(bits=64, signed=True)
    if isinstance(val, float):
        return FloatType(bits=64)
    if isinstance(val, Decimal):
        tup = val.as_tuple()
        exp = int(tup.exponent) if isinstance(tup.exponent, int) else 0
        scale = max(0, -exp)
        digits = max(len(tup.digits), scale + 1)
        return DecimalType(precision=min(38, max(1, digits)), scale=scale)
    if isinstance(val, ExactTimestampTZ):
        return TimestampType(unit=val.unit, tz=val.tz)
    if isinstance(val, ExactTimestampNTZ):
        return TimestampType(unit=val.unit, tz=None)
    if isinstance(val, datetime):
        return TimestampType(unit="us", tz=str(val.tzinfo) if val.tzinfo is not None else None)
    if isinstance(val, date):
        return DateType()
    if isinstance(val, str):
        return StringType()
    if isinstance(val, (bytes, bytearray)):
        return BinaryType()
    return UnsupportedType(type(val).__name__)


def _common_numeric_type(lt: LogicalType, rt: LogicalType) -> LogicalType:
    if isinstance(lt, UnsupportedType) or isinstance(rt, UnsupportedType):
        raise _UnsupportedQueryError("Unsupported numeric operand type")
    if isinstance(lt, FloatType) or isinstance(rt, FloatType):
        bits = 64 if (isinstance(lt, FloatType) and lt.bits == 64) or (isinstance(rt, FloatType) and rt.bits == 64) else 32
        return FloatType(bits=bits)
    if isinstance(lt, DecimalType) or isinstance(rt, DecimalType):
        if isinstance(lt, DecimalType) and isinstance(rt, DecimalType):
            return lt
        return lt if isinstance(lt, DecimalType) else rt
    if isinstance(lt, IntType) and isinstance(rt, IntType):
        return IntType(bits=max(lt.bits, rt.bits), signed=True)  # type: ignore[arg-type]
    raise _UnsupportedQueryError(f"Incompatible numeric types: {lt}, {rt}")


def _infer_expr_type(expr: Expr, schema: SchemaSpec, qualifiers: dict[str, str] | None = None) -> LogicalType:
    if isinstance(expr, UnsupportedExpr):
        raise _UnsupportedQueryError(f"Unsupported expression: {expr.sql_repr}")
    if isinstance(expr, Literal):
        return expr.logical_type if expr.logical_type is not None else _infer_literal_type(expr.value)
    if isinstance(expr, ColRef):
        matches = [f for f in schema.fields if f.name == expr.name]
        if len(matches) == 1:
            t = matches[0].logical_type
            if t.contains_unsupported():
                raise _UnsupportedQueryError(f"Column {expr.name!r} has unsupported type {t}")
            return t
        if expr.qualifier and qualifiers:
            q_col = f"{expr.qualifier}.{expr.name}"
            f = schema.field_by_name(q_col)
            if f is not None:
                return f.logical_type
        raise _UnsupportedQueryError(f"Column {expr.name!r} not found or ambiguous in schema {schema.names}")
    if isinstance(expr, GetField):
        base_t = _infer_expr_type(expr.expr, schema, qualifiers)
        if not isinstance(base_t, StructType):
            raise _UnsupportedQueryError(f"GetField requires StructType, got {base_t}")
        sub = base_t.field_by_name(expr.field_name)
        if sub is None:
            raise _UnsupportedQueryError(f"Struct field {expr.field_name!r} not found")
        if sub.logical_type.contains_unsupported():
            raise _UnsupportedQueryError(f"Struct field {expr.field_name!r} has unsupported type")
        return sub.logical_type
    if isinstance(expr, (IsNull, IsNotNull, IsNan, IsNotNan, IsDistinctFrom, IsNotDistinctFrom)):
        _infer_expr_type(expr.expr if hasattr(expr, "expr") else expr.left, schema, qualifiers)
        if hasattr(expr, "right"):
            _infer_expr_type(expr.right, schema, qualifiers)
        return BoolType()
    if isinstance(expr, UnaryOp):
        t = _infer_expr_type(expr.expr, schema, qualifiers)
        if expr.op == "NOT":
            return BoolType()
        return t
    if isinstance(expr, BinaryOp):
        lt = _infer_expr_type(expr.left, schema, qualifiers)
        rt = _infer_expr_type(expr.right, schema, qualifiers)
        if expr.op in ("AND", "OR", "=", "!=", "<", "<=", ">", ">="):
            return BoolType()
        if isinstance(lt, DecimalType) and isinstance(rt, DecimalType):
            p1, s1 = lt.precision, lt.scale
            p2, s2 = rt.precision, rt.scale
            if expr.op in ("+", "-"):
                s = max(s1, s2)
                p = min(38, max(p1 - s1, p2 - s2) + s + 1)
                return DecimalType(p, s)
            if expr.op == "*":
                s = s1 + s2
                if s > 38:
                    raise _UnsupportedQueryError("Decimal multiplication scale exceeds 38")
                return DecimalType(min(38, p1 + p2 + 1), s)
            if expr.op == "/":
                s = min(38, max(6, s1 + p2))
                return DecimalType(38, s)
        if expr.op == "/" and isinstance(lt, IntType) and isinstance(rt, IntType):
            return FloatType(bits=64)
        return _common_numeric_type(lt, rt)
    if isinstance(expr, Coalesce):
        types = [_infer_expr_type(e, schema, qualifiers) for e in expr.exprs if not (isinstance(e, Literal) and e.value is None)]
        return types[0] if types else BoolType()
    if isinstance(expr, Cast):
        if expr.target_type.contains_unsupported():
            raise _UnsupportedQueryError(f"Unsupported cast target type: {expr.target_type}")
        _infer_expr_type(expr.expr, schema, qualifiers)
        return expr.target_type
    if isinstance(expr, DateTrunc):
        src_t = _infer_expr_type(expr.expr, schema, qualifiers)
        return partition_transform_result_type(expr.unit, src_t)
    if isinstance(expr, BucketExpr):
        src_t = _infer_expr_type(expr.expr, schema, qualifiers)
        return partition_transform_result_type(f"bucket[{expr.num_buckets}]", src_t)
    raise _UnsupportedQueryError(f"Unsupported Expr node: {type(expr).__name__}")


def _is_nan_val(v: Any) -> bool:
    return isinstance(v, float) and math.isnan(v)


def _compare_values(
    lv: Any,
    rv: Any,
    ltype: LogicalType,
    rtype: LogicalType,
    nan_policy: NaNPolicy,
    *,
    op: str,
) -> bool | None:
    if lv is None or rv is None:
        return None
    if _is_nan_val(lv) or _is_nan_val(rv):
        if nan_policy is NaNPolicy.IEEE_754:
            return op == "!="
        # TOTAL_ORDER: NaN == NaN, finite < NaN
        if _is_nan_val(lv) and _is_nan_val(rv):
            return op in ("=", "<=", ">=")
        if _is_nan_val(lv):
            return op in (">", ">=", "!=")
        return op in ("<", "<=", "!=")

    # Normalize timestamps across units or decimals for comparison
    if isinstance(lv, ExactTimestampTZ) and isinstance(rv, ExactTimestampTZ):
        lhs: Any = (lv.epoch_sec, lv.nano_of_sec)
        rhs: Any = (rv.epoch_sec, rv.nano_of_sec)
    elif isinstance(lv, ExactTimestampNTZ) and isinstance(rv, ExactTimestampNTZ):
        lhs = (lv.year, lv.month, lv.day, lv.hour, lv.minute, lv.second, lv.nanosecond)
        rhs = (rv.year, rv.month, rv.day, rv.hour, rv.minute, rv.second, rv.nanosecond)
    elif isinstance(lv, Decimal) or isinstance(rv, Decimal):
        lhs = lv if isinstance(lv, Decimal) else Decimal(lv)
        rhs = rv if isinstance(rv, Decimal) else Decimal(rv)
    else:
        lhs, rhs = lv, rv

    if op == "=":
        return bool(lhs == rhs)
    if op == "!=":
        return bool(lhs != rhs)
    if op == "<":
        return bool(lhs < rhs)
    if op == "<=":
        return bool(lhs <= rhs)
    if op == ">":
        return bool(lhs > rhs)
    if op == ">=":
        return bool(lhs >= rhs)
    raise _UnsupportedQueryError(f"Unsupported comparison operator {op!r}")


def _eval_expr(
    expr: Expr,
    row: Mapping[str, Any],
    schema: SchemaSpec,
    nan_policy: NaNPolicy,
    canonical_mode: CanonicalMode,
) -> Any:
    if isinstance(expr, UnsupportedExpr):
        raise _UnsupportedQueryError(f"Unsupported expression: {expr.sql_repr}")
    if isinstance(expr, Literal):
        return expr.value
    if isinstance(expr, ColRef):
        if expr.qualifier:
            qname = f"{expr.qualifier}.{expr.name}"
            if qname in row:
                return row[qname]
        if expr.name in row:
            return row[expr.name]
        raise _UnsupportedQueryError(f"Missing column {expr.name!r} in row")
    if isinstance(expr, GetField):
        parent = _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode)
        if parent is None:
            return None
        if isinstance(parent, Mapping):
            return parent.get(expr.field_name)
        raise _UnsupportedQueryError(f"GetField target is not a struct: {type(parent).__name__}")
    if isinstance(expr, IsNull):
        return _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode) is None
    if isinstance(expr, IsNotNull):
        return _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode) is not None
    if isinstance(expr, IsNan):
        v = _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode)
        return _is_nan_val(v)
    if isinstance(expr, IsNotNan):
        v = _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode)
        return not _is_nan_val(v)
    if isinstance(expr, (IsDistinctFrom, IsNotDistinctFrom)):
        lv = _eval_expr(expr.left, row, schema, nan_policy, canonical_mode)
        rv = _eval_expr(expr.right, row, schema, nan_policy, canonical_mode)
        lt = _infer_expr_type(expr.left, schema)
        rt = _infer_expr_type(expr.right, schema)
        if lv is None and rv is None:
            same = True
        elif lv is None or rv is None:
            same = False
        elif _is_nan_val(lv) and _is_nan_val(rv):
            same = True
        elif _is_nan_val(lv) or _is_nan_val(rv):
            same = False
        else:
            same = canonicalize_value(lv, lt, canonical_mode) == canonicalize_value(rv, rt, canonical_mode)
        return same if isinstance(expr, IsNotDistinctFrom) else (not same)
    if isinstance(expr, UnaryOp):
        v = _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode)
        if v is None:
            return None
        if expr.op == "NOT":
            return not bool(v)
        if expr.op == "-":
            return -v
        if expr.op == "+":
            return +v
        raise _UnsupportedQueryError(f"Unsupported unary op {expr.op!r}")
    if isinstance(expr, BinaryOp):
        if expr.op == "AND":
            lv = _eval_expr(expr.left, row, schema, nan_policy, canonical_mode)
            if lv is False:
                return False
            rv = _eval_expr(expr.right, row, schema, nan_policy, canonical_mode)
            if rv is False:
                return False
            if lv is True and rv is True:
                return True
            return None
        if expr.op == "OR":
            lv = _eval_expr(expr.left, row, schema, nan_policy, canonical_mode)
            if lv is True:
                return True
            rv = _eval_expr(expr.right, row, schema, nan_policy, canonical_mode)
            if rv is True:
                return True
            if lv is False and rv is False:
                return False
            return None

        lv = _eval_expr(expr.left, row, schema, nan_policy, canonical_mode)
        rv = _eval_expr(expr.right, row, schema, nan_policy, canonical_mode)
        if lv is None or rv is None:
            return None
        lt = _infer_expr_type(expr.left, schema)
        rt = _infer_expr_type(expr.right, schema)
        if expr.op in ("=", "!=", "<", "<=", ">", ">="):
            return _compare_values(lv, rv, lt, rt, nan_policy, op=expr.op)

        out_t = _infer_expr_type(expr, schema)
        if isinstance(out_t, DecimalType):
            dl = lv if isinstance(lv, Decimal) else Decimal(lv)
            dr = rv if isinstance(rv, Decimal) else Decimal(rv)
            if expr.op == "+":
                res = dl + dr
            elif expr.op == "-":
                res = dl - dr
            elif expr.op == "*":
                res = dl * dr
            elif expr.op == "/":
                if dr == 0:
                    return None
                res = dl / dr
            else:
                raise _UnsupportedQueryError(f"Unsupported binary op {expr.op!r}")
            return res.quantize(Decimal(10) ** (-out_t.scale))

        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op == "/":
            if isinstance(out_t, FloatType):
                fl = float(lv)
                fr = float(rv)
                if fr == 0.0:
                    if fl == 0.0 or math.isnan(fl):
                        return float("nan")
                    sign = math.copysign(1.0, fl) * math.copysign(1.0, fr)
                    return float("inf") if sign > 0 else float("-inf")
                return fl / fr
            if rv == 0:
                return None
            return lv / rv
        raise _UnsupportedQueryError(f"Unsupported binary op {expr.op!r}")

    if isinstance(expr, Coalesce):
        for e in expr.exprs:
            v = _eval_expr(e, row, schema, nan_policy, canonical_mode)
            if v is not None:
                return v
        return None

    if isinstance(expr, Cast):
        v = _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode)
        if v is None:
            return None
        dst = expr.target_type
        if isinstance(dst, IntType):
            return int(v)
        if isinstance(dst, FloatType):
            return float(v)
        if isinstance(dst, DecimalType):
            return (v if isinstance(v, Decimal) else Decimal(str(v))).quantize(Decimal(10) ** (-dst.scale))
        if isinstance(dst, StringType):
            return str(v)
        if isinstance(dst, BoolType):
            return bool(v)
        raise _UnsupportedQueryError(f"Unsupported Cast target {dst}")

    if isinstance(expr, DateTrunc):
        v = _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode)
        src_t = _infer_expr_type(expr.expr, schema)
        return apply_partition_transform(expr.unit, v, src_t)

    if isinstance(expr, BucketExpr):
        v = _eval_expr(expr.expr, row, schema, nan_policy, canonical_mode)
        src_t = _infer_expr_type(expr.expr, schema)
        return apply_partition_transform(f"bucket[{expr.num_buckets}]", v, src_t)

    raise _UnsupportedQueryError(f"Unsupported expression node {type(expr).__name__}")


def _expr_default_alias(expr: Expr, idx: int) -> str:
    if isinstance(expr, ColRef):
        return expr.name
    if isinstance(expr, GetField):
        return expr.field_name
    return f"_col_{idx}"


def _qual_col_name(expr: Expr, qual_map: Mapping[tuple[str, str], str] | None) -> Expr:
    """Resolve `ColRef(name, qualifier)` against join/table alias map into disambiguated column name."""
    if not qual_map:
        return expr
    if isinstance(expr, ColRef):
        if expr.qualifier:
            key = (expr.qualifier, expr.name)
            if key in qual_map:
                return ColRef(name=qual_map[key], qualifier=None)
        return expr
    if isinstance(expr, GetField):
        return GetField(expr=_qual_col_name(expr.expr, qual_map), field_name=expr.field_name)
    if isinstance(expr, UnaryOp):
        return UnaryOp(op=expr.op, expr=_qual_col_name(expr.expr, qual_map))
    if isinstance(expr, BinaryOp):
        return BinaryOp(op=expr.op, left=_qual_col_name(expr.left, qual_map), right=_qual_col_name(expr.right, qual_map))
    if isinstance(expr, (IsNull, IsNotNull, IsNan, IsNotNan)):
        return type(expr)(_qual_col_name(expr.expr, qual_map))
    if isinstance(expr, (IsDistinctFrom, IsNotDistinctFrom)):
        return type(expr)(_qual_col_name(expr.left, qual_map), _qual_col_name(expr.right, qual_map))
    if isinstance(expr, Coalesce):
        return Coalesce(exprs=tuple(_qual_col_name(e, qual_map) for e in expr.exprs))
    if isinstance(expr, Cast):
        return Cast(expr=_qual_col_name(expr.expr, qual_map), target_type=expr.target_type)
    if isinstance(expr, DateTrunc):
        return DateTrunc(unit=expr.unit, expr=_qual_col_name(expr.expr, qual_map))
    if isinstance(expr, BucketExpr):
        return BucketExpr(num_buckets=expr.num_buckets, expr=_qual_col_name(expr.expr, qual_map))
    return expr


def _eval_node(
    node: QueryNode,
    tables: Mapping[str, tuple[SchemaSpec, Sequence[dict[str, Any]]]],
    *,
    nan_policy: NaNPolicy,
    canonical_mode: CanonicalMode,
    allow_fp_agg_interval: bool,
    max_rows_budget: int | None,
    deadline: float | None,
) -> tuple[SchemaSpec, list[dict[str, Any]], tuple[SortKey, ...], int | None, int, dict[str, tuple[float, float]]]:
    sch, rows, sk, lim, off, fp_int, _ = _eval_node_with_quals(
        node,
        tables,
        nan_policy=nan_policy,
        canonical_mode=canonical_mode,
        allow_fp_agg_interval=allow_fp_agg_interval,
        max_rows_budget=max_rows_budget,
        deadline=deadline,
    )
    return sch, rows, sk, lim, off, fp_int


def _eval_node_with_quals(
    node: QueryNode,
    tables: Mapping[str, tuple[SchemaSpec, Sequence[dict[str, Any]]]],
    *,
    nan_policy: NaNPolicy,
    canonical_mode: CanonicalMode,
    allow_fp_agg_interval: bool,
    max_rows_budget: int | None,
    deadline: float | None,
) -> tuple[
    SchemaSpec,
    list[dict[str, Any]],
    tuple[SortKey, ...],
    int | None,
    int,
    dict[str, tuple[float, float]],
    dict[tuple[str, str], str],
]:
    if deadline is not None and time.perf_counter() > deadline:
        raise _BudgetExceededError("evaluation timeout exceeded")

    if isinstance(node, ScanNode):
        if node.table_name not in tables:
            raise _UnsupportedQueryError(f"Unknown table {node.table_name!r}")
        sch, rows = tables[node.table_name]
        if sch.has_unsupported():
            if node.columns is None:
                raise _UnsupportedQueryError(f"Table {node.table_name!r} has unsupported columns: {sch.unsupported_fields()}")
            for c in node.columns:
                f = sch.field_by_name(c)
                if f is not None and f.logical_type.contains_unsupported():
                    raise _UnsupportedQueryError(f"Projected column {c!r} has unsupported type")
        if max_rows_budget is not None and len(rows) > max_rows_budget:
            raise _BudgetExceededError(f"scan row count {len(rows)} exceeds max_rows_budget {max_rows_budget}")
        al = node.alias or node.table_name
        if node.columns is not None:
            proj_sch = sch.project(node.columns)
            proj_rows = [{c: r.get(c) for c in node.columns} for r in rows]
            quals = {(al, c): c for c in node.columns}
            return proj_sch, proj_rows, (), None, 0, {}, quals
        quals = {(al, f.name): f.name for f in sch.fields}
        return sch, [dict(r) for r in rows], (), None, 0, {}, quals

    if isinstance(node, FilterNode):
        sch, rows, _, _, _, fp_int, quals = _eval_node_with_quals(
            node.child,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        pred_eff = _qual_col_name(node.predicate, quals)
        _infer_expr_type(pred_eff, sch)
        out: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            if deadline is not None and (idx & 1023) == 0 and time.perf_counter() > deadline:
                raise _BudgetExceededError("filter timeout exceeded")
            if _eval_expr(pred_eff, r, sch, nan_policy, canonical_mode) is True:
                out.append(r)
        return sch, out, (), None, 0, fp_int, quals

    if isinstance(node, ProjectNode):
        sch, rows, _, _, _, fp_int, quals = _eval_node_with_quals(
            node.child,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        out_fields: list[FieldSpec] = []
        eff_items: list[tuple[Expr, str]] = []
        out_quals: dict[tuple[str, str], str] = {}
        for idx, item in enumerate(node.items):
            expr_eff = _qual_col_name(item.expr, quals)
            t = _infer_expr_type(expr_eff, sch)
            fid = idx + 1
            if isinstance(expr_eff, ColRef):
                src_f = sch.field_by_name(expr_eff.name)
                if src_f is not None:
                    fid = src_f.field_id
            if isinstance(item.expr, ColRef) and item.expr.qualifier:
                out_quals[(item.expr.qualifier, item.expr.name)] = item.alias
            out_fields.append(FieldSpec(field_id=fid, name=item.alias, logical_type=t, nullable=True))
            eff_items.append((expr_eff, item.alias))
        out_sch = SchemaSpec(fields=tuple(out_fields), schema_id=sch.schema_id)
        out_rows = [
            {alias: _eval_expr(expr_eff, r, sch, nan_policy, canonical_mode) for expr_eff, alias in eff_items}
            for r in rows
        ]
        return out_sch, out_rows, (), None, 0, fp_int, out_quals

    if isinstance(node, JoinNode):
        lsch, lrows, _, _, _, _, lquals = _eval_node_with_quals(
            node.left,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        rsch, rrows, _, _, _, _, rquals = _eval_node_with_quals(
            node.right,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        out_fields = list(lsch.fields)
        used_names = {f.name for f in out_fields}
        r_out_names: list[str] = []
        r_name_map: dict[str, str] = {}
        for rf in rsch.fields:
            rname = rf.name if rf.name not in used_names else f"right_{rf.name}"
            used_names.add(rname)
            r_out_names.append(rname)
            r_name_map[rf.name] = rname
            out_fields.append(FieldSpec(field_id=rf.field_id, name=rname, logical_type=rf.logical_type, nullable=True))
        out_sch = SchemaSpec(fields=tuple(out_fields))

        comb_quals: dict[tuple[str, str], str] = dict(lquals)
        for (rq, rc), r_mapped in rquals.items():
            target = r_name_map.get(r_mapped, r_mapped)
            if (rq, rc) not in comb_quals:
                comb_quals[(rq, rc)] = target

        def _combine(lr: dict[str, Any] | None, rr: dict[str, Any] | None) -> dict[str, Any]:
            d: dict[str, Any] = {}
            for lf in lsch.fields:
                d[lf.name] = lr.get(lf.name) if lr is not None else None
            for rf, r_out in zip(rsch.fields, r_out_names):
                d[r_out] = rr.get(rf.name) if rr is not None else None
            return d

        cond_eff = _qual_col_name(node.condition, comb_quals) if node.condition is not None else None

        if node.join_type in ("semi", "anti"):
            out_rows_sa: list[dict[str, Any]] = []
            for lr in lrows:
                matched = False
                for rr in rrows:
                    if deadline is not None and time.perf_counter() > deadline:
                        raise _BudgetExceededError("join timeout exceeded")
                    merged = _combine(lr, rr)
                    if cond_eff is None or _eval_expr(cond_eff, merged, out_sch, nan_policy, canonical_mode) is True:
                        matched = True
                        break
                if (node.join_type == "semi" and matched) or (node.join_type == "anti" and not matched):
                    out_rows_sa.append(dict(lr))
            return lsch, out_rows_sa, (), None, 0, {}, lquals

        joined: list[dict[str, Any]] = []
        r_matched = [False] * len(rrows)
        for lr in lrows:
            l_matched = False
            for r_idx, rr in enumerate(rrows):
                if deadline is not None and (r_idx & 255) == 0 and time.perf_counter() > deadline:
                    raise _BudgetExceededError("join timeout exceeded")
                cand = _combine(lr, rr)
                cond_ok = (
                    True
                    if node.join_type == "cross" or cond_eff is None
                    else (_eval_expr(cond_eff, cand, out_sch, nan_policy, canonical_mode) is True)
                )
                if cond_ok:
                    l_matched = True
                    r_matched[r_idx] = True
                    joined.append(cand)
                    if max_rows_budget is not None and len(joined) > max_rows_budget:
                        raise _BudgetExceededError("join output exceeds max_rows_budget")
            if not l_matched and node.join_type in ("left", "full"):
                joined.append(_combine(lr, None))
        if node.join_type in ("right", "full"):
            for r_idx, rr in enumerate(rrows):
                if not r_matched[r_idx]:
                    joined.append(_combine(None, rr))
        return out_sch, joined, (), None, 0, {}, comb_quals

    if isinstance(node, AggregateNode):
        sch, rows, _, _, _, _, quals = _eval_node_with_quals(
            node.child,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        eff_gbs = tuple(_qual_col_name(g, quals) for g in node.group_by)
        eff_aggs = tuple(
            AggItem(
                func=a.func,
                expr=_qual_col_name(a.expr, quals) if a.expr is not None else None,
                alias=a.alias,
                distinct=a.distinct,
            )
            for a in node.aggregations
        )
        gb_aliases = (
            list(node.group_by_aliases)
            if node.group_by_aliases is not None
            else [_expr_default_alias(g, i) for i, g in enumerate(eff_gbs)]
        )
        gb_types = [_infer_expr_type(g, sch) for g in eff_gbs]

        agg_types: list[LogicalType] = []
        for agg in eff_aggs:
            if agg.func == "COUNT":
                agg_types.append(IntType(bits=64))
            elif agg.func == "COUNT_COL":
                assert agg.expr is not None
                _infer_expr_type(agg.expr, sch)
                agg_types.append(IntType(bits=64))
            elif agg.func in ("BOOL_AND", "BOOL_OR"):
                assert agg.expr is not None
                _infer_expr_type(agg.expr, sch)
                agg_types.append(BoolType())
            else:
                assert agg.expr is not None
                et = _infer_expr_type(agg.expr, sch)
                if agg.func in ("SUM", "AVG") and isinstance(et, FloatType):
                    if not allow_fp_agg_interval:
                        raise _UnsupportedQueryError(
                            f"Exact {agg.func} on floating-point {et} is non-associative and outside F_ref"
                        )
                    agg_types.append(FloatType(bits=64))
                elif agg.func == "SUM" and isinstance(et, IntType):
                    agg_types.append(IntType(bits=64))
                elif agg.func == "SUM" and isinstance(et, DecimalType):
                    agg_types.append(DecimalType(precision=min(38, et.precision + 10), scale=et.scale))
                elif agg.func == "AVG":
                    if isinstance(et, DecimalType):
                        agg_types.append(DecimalType(precision=38, scale=min(38, max(6, et.scale + 4))))
                    else:
                        agg_types.append(FloatType(bits=64))
                else:  # MIN / MAX
                    agg_types.append(et)

        out_fields = [
            FieldSpec(field_id=i + 1, name=alias, logical_type=t, nullable=True)
            for i, (alias, t) in enumerate(zip(gb_aliases, gb_types))
        ] + [
            FieldSpec(field_id=len(gb_aliases) + j + 1, name=agg.alias, logical_type=t, nullable=True)
            for j, (agg, t) in enumerate(zip(eff_aggs, agg_types))
        ]
        out_sch = SchemaSpec(fields=tuple(out_fields), schema_id=sch.schema_id)

        # Group input rows by canonicalized group-by tuple
        groups: dict[bytes, tuple[list[Any], list[dict[str, Any]]]] = {}
        if len(eff_gbs) == 0:
            # Empty-relation global scalar aggregate rule: always 1 group (even if rows == [])!
            groups[b""] = ([], list(rows))
        else:
            for r in rows:
                gvals = [_eval_expr(g, r, sch, nan_policy, canonical_mode) for g in eff_gbs]
                gkey = b"".join(canonical_encode(gv, gt, canonical_mode) for gv, gt in zip(gvals, gb_types))
                if gkey not in groups:
                    groups[gkey] = (gvals, [])
                groups[gkey][1].append(r)

        fp_intervals: dict[str, tuple[float, float]] = {}
        out_rows: list[dict[str, Any]] = []
        for gvals, grp_rows in groups.values():
            rec: dict[str, Any] = {alias: val for alias, val in zip(gb_aliases, gvals)}
            for agg, out_t in zip(eff_aggs, agg_types):
                if agg.func == "COUNT":
                    rec[agg.alias] = len(grp_rows)
                    continue
                assert agg.expr is not None
                src_t = _infer_expr_type(agg.expr, sch)
                vals = [_eval_expr(agg.expr, r, sch, nan_policy, canonical_mode) for r in grp_rows]
                non_null = [v for v in vals if v is not None]
                if agg.distinct:
                    seen_d: set[bytes] = set()
                    uniq: list[Any] = []
                    for v in non_null:
                        kb = canonical_encode(v, src_t, canonical_mode)
                        if kb not in seen_d:
                            seen_d.add(kb)
                            uniq.append(v)
                    non_null = uniq

                if agg.func == "COUNT_COL":
                    rec[agg.alias] = len(non_null)
                elif not non_null:
                    rec[agg.alias] = None
                elif agg.func == "SUM":
                    if isinstance(src_t, FloatType):
                        fvals = [float(v) for v in non_null]
                        s_val = math.fsum(fvals)
                        u = 2.0 ** -24 if src_t.bits == 32 else 2.0 ** -53
                        err = len(fvals) * u * math.fsum(abs(x) for x in fvals)
                        fp_intervals[agg.alias] = (s_val - err, s_val + err)
                        rec[agg.alias] = s_val
                    elif isinstance(src_t, DecimalType):
                        rec[agg.alias] = sum((v if isinstance(v, Decimal) else Decimal(v) for v in non_null), Decimal(0)).quantize(
                            Decimal(10) ** (-out_t.scale)  # type: ignore[union-attr]
                        )
                    else:
                        rec[agg.alias] = sum(int(v) for v in non_null)
                elif agg.func == "AVG":
                    if isinstance(src_t, FloatType):
                        fvals = [float(v) for v in non_null]
                        avg_val = math.fsum(fvals) / len(fvals)
                        u = 2.0 ** -24 if src_t.bits == 32 else 2.0 ** -53
                        err = (len(fvals) * u * math.fsum(abs(x) for x in fvals)) / len(fvals)
                        fp_intervals[agg.alias] = (avg_val - err, avg_val + err)
                        rec[agg.alias] = avg_val
                    elif isinstance(src_t, DecimalType):
                        s_dec = sum((v if isinstance(v, Decimal) else Decimal(v) for v in non_null), Decimal(0))
                        rec[agg.alias] = (s_dec / Decimal(len(non_null))).quantize(Decimal(10) ** (-out_t.scale))  # type: ignore[union-attr]
                    else:
                        rec[agg.alias] = sum(int(v) for v in non_null) / len(non_null)
                elif agg.func == "MIN":
                    sk = SortKey(agg.alias, ascending=True)
                    rec[agg.alias] = min(non_null, key=lambda v: _sort_component_key(v, src_t, sk, nan_policy, canonical_mode))
                elif agg.func == "MAX":
                    sk = SortKey(agg.alias, ascending=True)
                    rec[agg.alias] = max(non_null, key=lambda v: _sort_component_key(v, src_t, sk, nan_policy, canonical_mode))
                elif agg.func == "BOOL_AND":
                    rec[agg.alias] = all(bool(v) for v in non_null)
                elif agg.func == "BOOL_OR":
                    rec[agg.alias] = any(bool(v) for v in non_null)
                else:
                    raise _UnsupportedQueryError(f"Unsupported aggregate {agg.func!r}")
            out_rows.append(rec)
        return out_sch, out_rows, (), None, 0, fp_intervals, {}

    if isinstance(node, DistinctNode):
        sch, rows, _, _, _, fp_int, quals = _eval_node_with_quals(
            node.child,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        seen_r: set[bytes] = set()
        out_r: list[dict[str, Any]] = []
        for r in rows:
            kb = b"".join(canonical_encode(r.get(f.name), f.logical_type, canonical_mode) for f in sch.fields)
            if kb not in seen_r:
                seen_r.add(kb)
                out_r.append(r)
        return sch, out_r, (), None, 0, fp_int, quals

    if isinstance(node, UnionAllNode):
        lsch, lrows, _, _, _, _, lquals = _eval_node_with_quals(
            node.left,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        rsch, rrows, _, _, _, _, _ = _eval_node_with_quals(
            node.right,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        if len(lsch.fields) != len(rsch.fields):
            raise _UnsupportedQueryError("UNION ALL schema arity mismatch")
        for lf, rf in zip(lsch.fields, rsch.fields):
            if lf.logical_type != rf.logical_type:
                raise _UnsupportedQueryError(f"UNION ALL column type mismatch: {lf.logical_type} vs {rf.logical_type}")
        remapped_right = [{lf.name: rr.get(rf.name) for lf, rf in zip(lsch.fields, rsch.fields)} for rr in rrows]
        combined = lrows + remapped_right
        if max_rows_budget is not None and len(combined) > max_rows_budget:
            raise _BudgetExceededError("UNION ALL exceeds max_rows_budget")
        return lsch, combined, (), None, 0, {}, lquals

    if isinstance(node, SortNode):
        sch, rows, _, _, _, fp_int, quals = _eval_node_with_quals(
            node.child,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        sort_keys: list[SortKey] = []
        key_exprs: list[tuple[Expr, LogicalType, SortKey]] = []
        for item in node.order_by:
            eff_ob = _qual_col_name(item.expr, quals)
            if not isinstance(eff_ob, ColRef):
                raise _UnsupportedQueryError("SortNode currently requires ColRef order_by expressions")
            ft = _infer_expr_type(eff_ob, sch)
            sk = SortKey(column=eff_ob.name, ascending=item.ascending, nulls_first=item.nulls_first)
            sort_keys.append(sk)
            key_exprs.append((eff_ob, ft, sk))

        sorted_rows = sorted(
            rows,
            key=lambda r: tuple(
                _sort_component_key(r.get(e.name), ft, sk, nan_policy, canonical_mode)  # type: ignore[attr-defined]
                for e, ft, sk in key_exprs
            ),
        )
        return sch, sorted_rows, tuple(sort_keys), None, 0, fp_int, quals

    if isinstance(node, LimitNode):
        sch, rows, sort_keys, _, _, fp_int, quals = _eval_node_with_quals(
            node.child,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        if not sort_keys:
            raise _UnsupportedQueryError("LIMIT/OFFSET without ORDER BY is non-deterministic")
        # Verify sort keys have no ties / boundary ties
        keys_seen = []
        for r in rows:
            ktup = tuple(
                _sort_component_key(
                    r.get(sk.column),
                    sch.field_by_name(sk.column).logical_type,  # type: ignore[union-attr]
                    sk,
                    nan_policy,
                    canonical_mode,
                )
                for sk in sort_keys
            )
            keys_seen.append(ktup)
        if len(set(keys_seen)) < len(keys_seen):
            raise _UnsupportedQueryError("LIMIT/OFFSET without unique tie-free sort key is non-deterministic")
        end = node.offset + node.limit
        return sch, rows[node.offset : end], sort_keys, node.limit, node.offset, fp_int, quals

    raise _UnsupportedQueryError(f"Unknown QueryNode: {type(node).__name__}")


def evaluate_query(
    node: QueryNode,
    tables: Mapping[str, tuple[SchemaSpec, Sequence[dict[str, Any]]]],
    *,
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
    allow_fp_agg_interval: bool = False,
    max_rows_budget: int | None = None,
    timeout_s: float | None = None,
) -> EvaluationResult:
    """Evaluate a scoped relational AST over reference tables without predicate pushdown."""
    deadline = (time.perf_counter() + timeout_s) if timeout_s is not None else None
    try:
        sch, rows, sort_keys, lim, off, fp_int = _eval_node(
            node,
            tables,
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
            allow_fp_agg_interval=allow_fp_agg_interval,
            max_rows_budget=max_rows_budget,
            deadline=deadline,
        )
        return EvaluationResult(
            verdict=Verdict.VERIFIED_WITHIN_SCOPE,
            schema=sch,
            rows=rows,
            sort_keys=sort_keys,
            limit=lim,
            offset=off,
            fp_intervals=fp_int,
            detail=f"evaluated {len(rows)} reference rows",
        )
    except _UnsupportedQueryError as exc:
        return EvaluationResult(
            verdict=Verdict.UNSUPPORTED,
            schema=None,
            rows=[],
            detail=str(exc),
            unsupported_reason=str(exc),
        )
    except _BudgetExceededError as exc:
        return EvaluationResult(
            verdict=Verdict.INCONCLUSIVE,
            schema=None,
            rows=[],
            detail=str(exc),
        )
