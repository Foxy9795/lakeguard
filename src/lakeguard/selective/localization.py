"""Theorem 2 metadata/bounds-directed partition localization with conservative fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
import math
from pathlib import Path
import struct
from typing import Any

from lakeguard.core.canonical import ExactTimestampNTZ, ExactTimestampTZ
from lakeguard.core.types import (
    BinaryType,
    BoolType,
    DateType,
    DecimalType,
    FloatType,
    IntType,
    LogicalType,
    SchemaSpec,
    StringType,
    TimestampType,
)
from lakeguard.oracle.delta_reader import DeltaAddFile, DeltaSnapshotState
from lakeguard.oracle.iceberg_reader import IcebergDataFile, IcebergSnapshotState
from lakeguard.oracle.parquet_reader import ParquetAuditReport
from lakeguard.oracle.query_ast import (
    AggregateNode,
    BinaryOp,
    ColRef,
    DistinctNode,
    Expr,
    FilterNode,
    IsNull,
    JoinNode,
    LimitNode,
    Literal,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
    UnionAllNode,
    expr_referenced_columns,
    is_full_table_scan,
)


@dataclass(frozen=True, slots=True)
class LocalizationDecision:
    """Result of Theorem 2 query/bounds localization with explicit conservative fallback flag."""

    requires_full_table: bool
    selected_files: tuple[Path, ...]
    pruned_files: tuple[Path, ...]
    boundary_retained_files: tuple[Path, ...]
    reasons: tuple[str, ...]

    @property
    def localized(self) -> bool:
        return not self.requires_full_table and len(self.pruned_files) > 0


def _unwrap_top_filter(node: QueryNode) -> tuple[bool, Expr | None, bool]:
    """Return `(is_single_table_localizable, combined_filter_expr, has_empty_relation_agg)`."""
    if isinstance(node, (JoinNode, UnionAllNode, DistinctNode, LimitNode)):
        return False, None, False
    if isinstance(node, SortNode):
        return _unwrap_top_filter(node.child)
    if isinstance(node, ProjectNode):
        return _unwrap_top_filter(node.child)
    if isinstance(node, AggregateNode):
        has_global_agg = len(node.group_by) == 0
        ok, pred, _ = _unwrap_top_filter(node.child)
        # Global aggregates (no GROUP BY) over an empty set return 1 row instead of 0 rows:
        # forbid file-level dropping when all files might be pruned without checking empty semantics!
        return ok and (not has_global_agg), pred, has_global_agg
    if isinstance(node, FilterNode):
        ok, child_pred, empty_agg = _unwrap_top_filter(node.child)
        if not ok:
            return False, None, empty_agg
        if child_pred is None:
            return True, node.predicate, empty_agg
        return True, BinaryOp("AND", child_pred, node.predicate), empty_agg
    if isinstance(node, ScanNode):
        return True, None, False
    return False, None, False


def _extract_conjuncts(expr: Expr) -> list[Expr]:
    if isinstance(expr, BinaryOp) and expr.op == "AND":
        return _extract_conjuncts(expr.left) + _extract_conjuncts(expr.right)
    return [expr]


def _decode_iceberg_bound(raw: bytes | None, lt: LogicalType) -> Any:
    if raw is None:
        return None
    try:
        if isinstance(lt, BoolType):
            return raw[0] != 0
        if isinstance(lt, IntType):
            if lt.bits <= 32 and len(raw) == 4:
                return struct.unpack("<i" if lt.signed else "<I", raw)[0]
            if len(raw) == 8:
                return struct.unpack("<q" if lt.signed else "<Q", raw)[0]
        if isinstance(lt, FloatType):
            if lt.bits <= 32 and len(raw) == 4:
                return struct.unpack("<f", raw)[0]
            if len(raw) == 8:
                return struct.unpack("<d", raw)[0]
        if isinstance(lt, DateType) and len(raw) == 4:
            days = struct.unpack("<i", raw)[0]
            return date.fromordinal(date(1970, 1, 1).toordinal() + days)
        if isinstance(lt, TimestampType) and len(raw) == 8:
            ticks = struct.unpack("<q", raw)[0]
            if lt.is_tz:
                return ExactTimestampTZ.from_ticks(ticks, lt.unit, lt.tz or "UTC")
            return ExactTimestampNTZ.from_ticks(ticks, lt.unit)
        if isinstance(lt, DecimalType):
            unscaled = int.from_bytes(raw, "big", signed=True)
            return Decimal(unscaled).scaleb(-lt.scale)
        if isinstance(lt, StringType):
            return raw.decode("utf-8", errors="replace")
        if isinstance(lt, BinaryType):
            return raw
    except Exception:
        return None
    return None


def _file_might_match_simple_conjunct(
    conj: Expr,
    *,
    schema: SchemaSpec,
    lower_val: Any,
    upper_val: Any,
    null_count: int | None,
    nan_count: int | None,
    has_exact_bounds: bool,
    record_count: int | None,
    partition_vals: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Conservative interval test: returns `(True, boundary_reason_if_suspect)` when file MUST be scanned."""
    if isinstance(conj, IsNull) and isinstance(conj.expr, ColRef):
        cname = conj.expr.name
        if partition_vals and cname in partition_vals:
            return (partition_vals[cname] is None), None
        if null_count is None:
            return True, f"null_count omitted on IS NULL over {cname}"
        return (null_count > 0), None

    if not isinstance(conj, BinaryOp):
        return True, "complex non-binary predicate"
    if not isinstance(conj.left, ColRef) or not isinstance(conj.right, Literal):
        return True, "non-column-literal comparison"

    cname = conj.left.name
    fld = schema.field_by_name(cname)
    if fld is None:
        return True, f"column {cname} missing from active schema"
    lit = conj.right.value
    if lit is None:
        return False, None  # SQL `col <op> NULL` is UNKNOWN (unless IS DISTINCT FROM, not BinaryOp)

    # Check partition exact match first when partition value is identity
    if partition_vals and cname in partition_vals:
        pv = partition_vals[cname]
        if pv is None:
            return False, None
        op = conj.op
        try:
            if op == "=" and pv != lit:
                return False, None
            if op == "<" and not (pv < lit):
                return False, None
            if op == "<=" and not (pv <= lit):
                return False, None
            if op == ">" and not (pv > lit):
                return False, None
            if op == ">=" and not (pv >= lit):
                return False, None
        except TypeError:
            return True, f"partition type mismatch on {cname}"

    # Float NaN boundary protection (NaN > c holds under TOTAL_ORDER and fails stats pruning!)
    if isinstance(fld.logical_type, FloatType):
        if isinstance(lit, float) and math.isnan(lit):
            return True, f"NaN literal on {cname}"
        if nan_count is None or nan_count > 0:
            return True, f"float predicate on {cname} lacks nan_count==0 guarantee"

    # Inexact min/max bound protection for string/binary (Parquet truncation / missing is_exact)
    if isinstance(fld.logical_type, (StringType, BinaryType)) and not has_exact_bounds:
        return True, f"inexact string/binary bounds on {cname}"

    if lower_val is None or upper_val is None:
        return True, f"missing min/max bounds on {cname}"

    try:
        op = conj.op
        if op == "=":
            if lit < lower_val or lit > upper_val:
                return False, None
        elif op == "<":
            if upper_val >= lit and lower_val >= lit:
                return False, None
        elif op == "<=":
            if lower_val > lit:
                return False, None
        elif op == ">":
            if upper_val <= lit:
                return False, None
        elif op == ">=":
            if upper_val < lit:
                return False, None
        elif op == "!=":
            if has_exact_bounds and lower_val == upper_val == lit and (null_count == 0):
                return False, None
    except TypeError:
        return True, f"bound comparison exception on {cname}"

    return True, None


def localize_candidate_files(
    query: QueryNode,
    *,
    schema: SchemaSpec,
    format_name: str,
    iceberg_state: IcebergSnapshotState | None = None,
    delta_state: DeltaSnapshotState | None = None,
    parquet_files: list[Path] | None = None,
    parquet_audits: dict[Path, ParquetAuditReport] | None = None,
) -> LocalizationDecision:
    """Select the minimal sound subset of files required to verify `query` (Theorem 2).

    Conservatively retains any file whose bounds are non-tight, omit null/NaN counts, or use
    truncated string/binary bounds, and falls back to full-table verification for joins,
    global aggregates over potentially empty inputs, or unpartitioned equality deletes.
    """
    all_paths: list[Path] = []
    if format_name == "iceberg" and iceberg_state is not None:
        all_paths = [df.file_path.resolve() for df in iceberg_state.data_files]
    elif format_name == "delta" and delta_state is not None:
        all_paths = [df.file_path.resolve() for df in delta_state.active_files]
    elif parquet_files is not None:
        all_paths = [p.resolve() for p in parquet_files]

    # Global structural conditions forcing full-table reference scope:
    if is_full_table_scan(query):
        return LocalizationDecision(
            requires_full_table=True,
            selected_files=tuple(all_paths),
            pruned_files=(),
            boundary_retained_files=(),
            reasons=("full_table_scan_without_filter",),
        )

    if iceberg_state is not None and iceberg_state.equality_delete_files:
        return LocalizationDecision(
            requires_full_table=True,
            selected_files=tuple(all_paths),
            pruned_files=(),
            boundary_retained_files=(),
            reasons=("iceberg_equality_deletes_active",),
        )

    localizable, top_pred, has_empty_agg = _unwrap_top_filter(query)
    if not localizable or top_pred is None:
        reason = "global_empty_relation_agg_guard" if has_empty_agg else "non_localizable_query_shape"
        return LocalizationDecision(
            requires_full_table=True,
            selected_files=tuple(all_paths),
            pruned_files=(),
            boundary_retained_files=(),
            reasons=(reason,),
        )

    conjuncts = _extract_conjuncts(top_pred)
    selected: list[Path] = []
    pruned: list[Path] = []
    boundary_retained: list[Path] = []
    reasons: set[str] = set()

    if format_name == "iceberg" and iceberg_state is not None:
        for df in iceberg_state.data_files:
            p = df.file_path.resolve()
            keep = True
            file_boundary = False
            for conj in conjuncts:
                cols = expr_referenced_columns(conj)
                if len(cols) != 1:
                    continue
                cname = next(iter(cols))
                fld = schema.field_by_name(cname)
                if fld is None:
                    continue
                lb = _decode_iceberg_bound(df.lower_bounds.get(fld.field_id), fld.logical_type)
                ub = _decode_iceberg_bound(df.upper_bounds.get(fld.field_id), fld.logical_type)
                nc = df.null_value_counts.get(fld.field_id)
                nanc = df.nan_value_counts.get(fld.field_id)
                part_d = {k: v for k, v in df.partition if k == cname}
                c_keep, b_reason = _file_might_match_simple_conjunct(
                    conj,
                    schema=schema,
                    lower_val=lb,
                    upper_val=ub,
                    null_count=nc,
                    nan_count=nanc,
                    has_exact_bounds=False,  # Iceberg bounds may omit exactness metadata for strings
                    record_count=df.record_count,
                    partition_vals=part_d or None,
                )
                if b_reason:
                    file_boundary = True
                    reasons.add(b_reason)
                if not c_keep:
                    keep = False
                    break
            if keep:
                selected.append(p)
                if file_boundary:
                    boundary_retained.append(p)
            else:
                pruned.append(p)

    elif format_name == "delta" and delta_state is not None:
        for df in delta_state.active_files:
            p = df.file_path.resolve()
            if not df.tight_bounds or delta_state.has_non_tight_bounds:
                selected.append(p)
                boundary_retained.append(p)
                reasons.add("delta_non_tight_bounds")
                continue
            stats = df.stats or {}
            min_map = stats.get("minValues") or {}
            max_map = stats.get("maxValues") or {}
            null_map = stats.get("nullCount") or {}
            keep = True
            file_boundary = False
            for conj in conjuncts:
                cols = expr_referenced_columns(conj)
                if len(cols) != 1:
                    continue
                cname = next(iter(cols))
                lb = min_map.get(cname)
                ub = max_map.get(cname)
                nc = null_map.get(cname)
                part_v = df.partition_values.get(cname)
                c_keep, b_reason = _file_might_match_simple_conjunct(
                    conj,
                    schema=schema,
                    lower_val=lb,
                    upper_val=ub,
                    null_count=nc,
                    nan_count=None,  # Delta log stats omit Parquet NaN counts!
                    has_exact_bounds=False,
                    record_count=df.num_records,
                    partition_vals={cname: part_v} if cname in df.partition_values else None,
                )
                if b_reason:
                    file_boundary = True
                    reasons.add(b_reason)
                if not c_keep:
                    keep = False
                    break
            if keep:
                selected.append(p)
                if file_boundary:
                    boundary_retained.append(p)
            else:
                pruned.append(p)

    else:
        for p in all_paths:
            audit = parquet_audits.get(p) if parquet_audits else None
            if audit is None:
                selected.append(p)
                boundary_retained.append(p)
                reasons.add("missing_parquet_audit")
                continue
            keep = True
            file_boundary = False
            for conj in conjuncts:
                cols = expr_referenced_columns(conj)
                if len(cols) != 1:
                    continue
                cname = next(iter(cols))
                fld = schema.field_by_name(cname)
                if fld is None:
                    continue
                # Any row group matching retains the file
                rg_matches = False
                for rg_stats in audit.row_group_stats:
                    col_st = next((c for c in rg_stats if c.column_path == cname), None)
                    if col_st is None:
                        rg_matches = True
                        break
                    lb = _decode_iceberg_bound(col_st.min_value_bytes, fld.logical_type) if col_st.has_min_max else None
                    ub = _decode_iceberg_bound(col_st.max_value_bytes, fld.logical_type) if col_st.has_min_max else None
                    exact_b = bool(col_st.is_min_value_exact and col_st.is_max_value_exact)
                    c_keep, b_reason = _file_might_match_simple_conjunct(
                        conj,
                        schema=schema,
                        lower_val=lb,
                        upper_val=ub,
                        null_count=col_st.null_count,
                        nan_count=col_st.nan_count,
                        has_exact_bounds=exact_b,
                        record_count=None,
                    )
                    if b_reason:
                        file_boundary = True
                        reasons.add(b_reason)
                    if c_keep:
                        rg_matches = True
                        break
                if not rg_matches:
                    keep = False
                    break
            if keep:
                selected.append(p)
                if file_boundary:
                    boundary_retained.append(p)
            else:
                pruned.append(p)

    # Empty-relation aggregate protection if all files were pruned under AggregateNode
    if not selected and has_empty_agg:
        return LocalizationDecision(
            requires_full_table=True,
            selected_files=tuple(all_paths),
            pruned_files=(),
            boundary_retained_files=(),
            reasons=tuple(sorted(reasons | {"empty_relation_aggregate_protection"})),
        )

    return LocalizationDecision(
        requires_full_table=False,
        selected_files=tuple(selected),
        pruned_files=tuple(pruned),
        boundary_retained_files=tuple(boundary_retained),
        reasons=tuple(sorted(reasons)),
    )
