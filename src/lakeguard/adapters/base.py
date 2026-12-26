"""Base adapter abstractions, AST capability validation, telemetry, and error classification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import os
from pathlib import Path
import time
from typing import Any, Literal, Mapping

import psutil
import pyarrow as pa

from lakeguard.core.types import UnsupportedType
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.oracle.query_ast import (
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
    Literal as AstLiteral,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
    UnaryOp,
    UnionAllNode,
    UnsupportedExpr,
)

TableFormat = Literal["parquet", "iceberg", "delta"]


class UnsupportedASTError(Exception):
    """Raised when a QueryNode or Expr falls outside an adapter's declared AST capabilities."""


class UnsupportedFeatureError(Exception):
    """Raised when a table format, protocol feature, or engine capability is unsupported."""


@dataclass(frozen=True, slots=True)
class TableRef:
    """Reference to an on-disk Parquet, Iceberg, or Delta Lake table."""

    format: TableFormat
    location: str
    snapshot_id: int | None = None
    version: int | None = None
    catalog_uri: str | None = None
    warehouse: str | None = None
    table_identifier: str | None = None

    def local_path(self) -> Path:
        raw = self.location
        if raw.startswith("file:///"):
            raw = raw[8:] if len(raw) > 9 and raw[9] == ":" else raw[7:]
        elif raw.startswith("file://"):
            raw = raw[7:]
        return Path(raw)


def _find_latest_iceberg_metadata(table_root: Path) -> Path:
    meta_dir = table_root / "metadata" if (table_root / "metadata").is_dir() else table_root
    candidates = sorted(meta_dir.glob("*.metadata.json"), key=lambda p: (p.stat().st_mtime_ns, p.name))
    if not candidates:
        raise FileNotFoundError(f"No *.metadata.json found under Iceberg table root: {table_root}")
    return candidates[-1]


def resolve_table_ref(ref: TableRef | str | Path) -> TableRef:
    """Normalize a TableRef or filesystem path into a validated TableRef."""
    if isinstance(ref, TableRef):
        if "\x00" in ref.location:
            raise ValueError("Null byte in table location")
        return ref

    raw = str(ref)
    if "\x00" in raw:
        raise ValueError("Null byte in table path")

    if raw.startswith("file://"):
        local = TableRef(format="parquet", location=raw).local_path()
    else:
        local = Path(raw)

    if local.name.endswith(".metadata.json"):
        return TableRef(format="iceberg", location=local.resolve().as_posix())
    if (local / "_delta_log").is_dir():
        return TableRef(format="delta", location=local.resolve().as_posix())
    if (local / "metadata").is_dir() and list((local / "metadata").glob("*.metadata.json")):
        meta = _find_latest_iceberg_metadata(local)
        return TableRef(format="iceberg", location=meta.resolve().as_posix())
    return TableRef(format="parquet", location=local.resolve().as_posix())


def _collect_scan_table_names(node: QueryNode, out: set[str]) -> None:
    if isinstance(node, ScanNode):
        out.add(node.table_name)
        return
    if isinstance(node, (FilterNode, ProjectNode, AggregateNode, DistinctNode, SortNode, LimitNode)):
        _collect_scan_table_names(node.child, out)
        return
    if isinstance(node, (JoinNode, UnionAllNode)):
        _collect_scan_table_names(node.left, out)
        _collect_scan_table_names(node.right, out)


def normalize_tables_arg(
    tables: Mapping[str, TableRef | str | Path] | TableRef | str | Path,
    query: QueryNode,
) -> dict[str, TableRef]:
    """Normalize a mapping or single-table path into `{table_name: TableRef}`."""
    if isinstance(tables, Mapping):
        return {str(k): resolve_table_ref(v) for k, v in tables.items()}
    ref = resolve_table_ref(tables)
    names: set[str] = set()
    _collect_scan_table_names(query, names)
    if len(names) == 1:
        only_name = next(iter(names))
        return {only_name: ref}
    return {"t": ref}


@dataclass(frozen=True, slots=True)
class EngineCapabilities:
    """Declared AST, expression, format, and runtime capability matrix of an adapter."""

    engine_name: str
    engine_version: str
    supported_formats: frozenset[str]
    supported_nodes: frozenset[str]
    supported_exprs: frozenset[str]
    supported_join_types: frozenset[str] = frozenset()
    supported_agg_funcs: frozenset[str] = frozenset()
    supports_explain: bool = True
    supports_time_travel: bool = False
    nan_policy: NaNPolicy = NaNPolicy.TOTAL_ORDER
    available: bool = True
    unavailable_reason: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine_name": self.engine_name,
            "engine_version": self.engine_version,
            "supported_formats": sorted(self.supported_formats),
            "supported_nodes": sorted(self.supported_nodes),
            "supported_exprs": sorted(self.supported_exprs),
            "supported_join_types": sorted(self.supported_join_types),
            "supported_agg_funcs": sorted(self.supported_agg_funcs),
            "supports_explain": self.supports_explain,
            "supports_time_travel": self.supports_time_travel,
            "nan_policy": str(self.nan_policy),
            "available": self.available,
            "unavailable_reason": self.unavailable_reason,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class AdapterExecutionResult:
    """Result returned by an EngineAdapter execution."""

    verdict: Verdict
    table: pa.Table | None
    plan_text: str | None
    elapsed_ms: float
    peak_rss_kib: float
    nan_policy: NaNPolicy
    detail: str = ""
    error_kind: str | None = None
    engine_name: str = ""
    engine_version: str = ""
    translated_query: str | None = None


def get_process_rss_kib() -> float:
    """Measure current process RSS in KiB using psutil."""
    return psutil.Process(os.getpid()).memory_info().rss / 1024.0


def _validate_expr_support(expr: Expr, caps: EngineCapabilities) -> tuple[bool, str]:
    if isinstance(expr, UnsupportedExpr):
        return False, f"unsupported expression in AST: {expr.sql_repr}"
    ename = type(expr).__name__
    if ename == "Literal":
        ename = "Literal"
    if ename not in caps.supported_exprs:
        return False, f"engine {caps.engine_name} does not support expression {ename}"

    if isinstance(expr, (ColRef, AstLiteral)):
        if isinstance(expr, AstLiteral) and isinstance(expr.logical_type, UnsupportedType):
            return False, f"unsupported literal type: {expr.logical_type.raw_name}"
        return True, ""
    if isinstance(expr, (BinaryOp, IsDistinctFrom, IsNotDistinctFrom)):
        ok, msg = _validate_expr_support(expr.left, caps)
        if not ok:
            return False, msg
        return _validate_expr_support(expr.right, caps)
    if isinstance(expr, (UnaryOp, IsNull, IsNotNull, IsNan, IsNotNan, GetField, DateTrunc, BucketExpr)):
        return _validate_expr_support(expr.expr, caps)
    if isinstance(expr, Cast):
        if expr.target_type.contains_unsupported():
            return False, f"unsupported cast target type: {expr.target_type}"
        return _validate_expr_support(expr.expr, caps)
    if isinstance(expr, Coalesce):
        for child in expr.exprs:
            ok, msg = _validate_expr_support(child, caps)
            if not ok:
                return False, msg
        return True, ""
    return False, f"unrecognized expression node {ename}"


def validate_ast_support(node: QueryNode, capabilities: EngineCapabilities) -> tuple[bool, str]:
    """Validate that `node` and all nested expressions fall inside `capabilities`."""
    nname = type(node).__name__
    if nname not in capabilities.supported_nodes:
        return False, f"engine {capabilities.engine_name} does not support AST node {nname}"

    if isinstance(node, ScanNode):
        return True, ""

    if isinstance(node, FilterNode):
        ok, msg = validate_ast_support(node.child, capabilities)
        if not ok:
            return False, msg
        return _validate_expr_support(node.predicate, capabilities)

    if isinstance(node, ProjectNode):
        ok, msg = validate_ast_support(node.child, capabilities)
        if not ok:
            return False, msg
        for item in node.items:
            ok, msg = _validate_expr_support(item.expr, capabilities)
            if not ok:
                return False, msg
        return True, ""

    if isinstance(node, JoinNode):
        if node.join_type not in capabilities.supported_join_types:
            return False, f"engine {capabilities.engine_name} does not support join_type={node.join_type!r}"
        ok, msg = validate_ast_support(node.left, capabilities)
        if not ok:
            return False, msg
        ok, msg = validate_ast_support(node.right, capabilities)
        if not ok:
            return False, msg
        if node.condition is not None:
            return _validate_expr_support(node.condition, capabilities)
        return True, ""

    if isinstance(node, AggregateNode):
        ok, msg = validate_ast_support(node.child, capabilities)
        if not ok:
            return False, msg
        for g in node.group_by:
            ok, msg = _validate_expr_support(g, capabilities)
            if not ok:
                return False, msg
        for agg in node.aggregations:
            if agg.func not in capabilities.supported_agg_funcs:
                return False, f"engine {capabilities.engine_name} does not support aggregate {agg.func!r}"
            if agg.expr is not None:
                ok, msg = _validate_expr_support(agg.expr, capabilities)
                if not ok:
                    return False, msg
        return True, ""

    if isinstance(node, DistinctNode):
        return validate_ast_support(node.child, capabilities)

    if isinstance(node, UnionAllNode):
        ok, msg = validate_ast_support(node.left, capabilities)
        if not ok:
            return False, msg
        return validate_ast_support(node.right, capabilities)

    if isinstance(node, SortNode):
        ok, msg = validate_ast_support(node.child, capabilities)
        if not ok:
            return False, msg
        for item in node.order_by:
            ok, msg = _validate_expr_support(item.expr, capabilities)
            if not ok:
                return False, msg
        return True, ""

    if isinstance(node, LimitNode):
        return validate_ast_support(node.child, capabilities)

    return False, f"unrecognized AST node {nname}"


def classify_exception(exc: BaseException, engine_name: str) -> tuple[Verdict, str]:
    """Classify runtime exceptions strictly: never mask failures as VERIFIED_WITHIN_SCOPE."""
    if isinstance(exc, UnsupportedASTError):
        return Verdict.UNSUPPORTED, "unsupported_ast"
    if isinstance(exc, UnsupportedFeatureError):
        return Verdict.UNSUPPORTED, "unsupported_feature"
    if isinstance(exc, TimeoutError):
        return Verdict.INCONCLUSIVE, "timeout"
    if isinstance(exc, MemoryError):
        return Verdict.INCONCLUSIVE, "memory_budget"
    if isinstance(exc, (FileNotFoundError, IsADirectoryError, PermissionError)):
        return Verdict.INCONCLUSIVE, "io_error"
    if isinstance(exc, NotImplementedError):
        return Verdict.UNSUPPORTED, "unsupported_feature"

    msg = str(exc).lower()
    unsupported_markers = (
        "not implemented",
        "unsupported",
        "does not support",
        "only supports localhost authority",
        "cannot convert",
        "feature is not enabled",
        "unknown function",
        "not supported",
    )
    if any(m in msg for m in unsupported_markers):
        return Verdict.UNSUPPORTED, "unsupported_feature"

    io_markers = ("no such file", "cannot open file", "failed to open", "i/o error", "interrupted")
    if "interrupt" in msg:
        return Verdict.INCONCLUSIVE, "timeout"
    if any(m in msg for m in io_markers) or isinstance(exc, OSError):
        return Verdict.INCONCLUSIVE, "io_error"

    return Verdict.INCONCLUSIVE, f"{engine_name}_execution_error"


class EngineAdapter(ABC):
    """Abstract base class for LakeGuard execution engine adapters."""

    @property
    @abstractmethod
    def capabilities(self) -> EngineCapabilities:
        """Return declared capabilities and availability status."""

    def validate_query(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef] | None = None,
    ) -> tuple[bool, str]:
        caps = self.capabilities
        if not caps.available:
            return False, caps.unavailable_reason or f"{caps.engine_name} is unavailable on host"
        if tables is not None:
            for tname, tref in tables.items():
                if tref.format not in caps.supported_formats:
                    return False, f"engine {caps.engine_name} does not support format {tref.format!r} (table {tname!r})"
                if (tref.snapshot_id is not None or tref.version is not None) and not caps.supports_time_travel:
                    return False, f"engine {caps.engine_name} does not support snapshot/version time travel"
        return validate_ast_support(query, caps)

    def execute(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef | str | Path] | TableRef | str | Path,
        *,
        timeout_s: float | None = 30.0,
        max_rows: int | None = None,
        max_memory_mib: float | None = None,
        capture_plan: bool = True,
    ) -> AdapterExecutionResult:
        """Validate AST/format support, run under resource telemetry, and return AdapterExecutionResult."""
        caps = self.capabilities
        start = time.perf_counter()
        rss_start = get_process_rss_kib()

        if not caps.available:
            return AdapterExecutionResult(
                verdict=Verdict.UNSUPPORTED,
                table=None,
                plan_text=None,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
                peak_rss_kib=rss_start,
                nan_policy=caps.nan_policy,
                detail=caps.unavailable_reason or "external binary/runtime not installed on host",
                error_kind="unsupported_feature",
                engine_name=caps.engine_name,
                engine_version=caps.engine_version,
            )

        try:
            norm_tables = normalize_tables_arg(tables, query)
        except Exception as exc:
            verdict, err_kind = classify_exception(exc, caps.engine_name)
            return AdapterExecutionResult(
                verdict=verdict,
                table=None,
                plan_text=None,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
                peak_rss_kib=max(rss_start, get_process_rss_kib()),
                nan_policy=caps.nan_policy,
                detail=f"{type(exc).__name__}: {exc}",
                error_kind=err_kind,
                engine_name=caps.engine_name,
                engine_version=caps.engine_version,
            )

        ok, reason = self.validate_query(query, norm_tables)
        if not ok:
            is_fmt = "does not support format" in reason or "time travel" in reason
            return AdapterExecutionResult(
                verdict=Verdict.UNSUPPORTED,
                table=None,
                plan_text=None,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
                peak_rss_kib=max(rss_start, get_process_rss_kib()),
                nan_policy=caps.nan_policy,
                detail=reason,
                error_kind="unsupported_format" if is_fmt else "unsupported_ast",
                engine_name=caps.engine_name,
                engine_version=caps.engine_version,
            )

        if max_memory_mib is not None and (rss_start / 1024.0) > max_memory_mib:
            return AdapterExecutionResult(
                verdict=Verdict.INCONCLUSIVE,
                table=None,
                plan_text=None,
                elapsed_ms=(time.perf_counter() - start) * 1000.0,
                peak_rss_kib=rss_start,
                nan_policy=caps.nan_policy,
                detail=f"process RSS {rss_start / 1024.0:.1f} MiB exceeds max_memory_mib={max_memory_mib:.1f}",
                error_kind="memory_budget",
                engine_name=caps.engine_name,
                engine_version=caps.engine_version,
            )

        try:
            table, plan_text, translated_query = self._execute_impl(
                query,
                norm_tables,
                timeout_s=timeout_s,
                max_memory_mib=max_memory_mib,
                capture_plan=capture_plan,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            peak_rss_kib = max(rss_start, get_process_rss_kib())

            if timeout_s is not None and (elapsed_ms / 1000.0) > timeout_s:
                return AdapterExecutionResult(
                    verdict=Verdict.INCONCLUSIVE,
                    table=None,
                    plan_text=plan_text,
                    elapsed_ms=elapsed_ms,
                    peak_rss_kib=peak_rss_kib,
                    nan_policy=caps.nan_policy,
                    detail=f"execution elapsed {elapsed_ms:.1f} ms exceeded timeout_s={timeout_s}",
                    error_kind="timeout",
                    engine_name=caps.engine_name,
                    engine_version=caps.engine_version,
                    translated_query=translated_query,
                )

            if max_rows is not None and table is not None and table.num_rows > max_rows:
                return AdapterExecutionResult(
                    verdict=Verdict.INCONCLUSIVE,
                    table=None,
                    plan_text=plan_text,
                    elapsed_ms=elapsed_ms,
                    peak_rss_kib=peak_rss_kib,
                    nan_policy=caps.nan_policy,
                    detail=f"output rows {table.num_rows} exceeded max_rows={max_rows}",
                    error_kind="memory_budget",
                    engine_name=caps.engine_name,
                    engine_version=caps.engine_version,
                    translated_query=translated_query,
                )

            if max_memory_mib is not None and (peak_rss_kib / 1024.0) > max_memory_mib:
                return AdapterExecutionResult(
                    verdict=Verdict.INCONCLUSIVE,
                    table=None,
                    plan_text=plan_text,
                    elapsed_ms=elapsed_ms,
                    peak_rss_kib=peak_rss_kib,
                    nan_policy=caps.nan_policy,
                    detail=f"peak RSS {peak_rss_kib / 1024.0:.1f} MiB exceeded max_memory_mib={max_memory_mib:.1f}",
                    error_kind="memory_budget",
                    engine_name=caps.engine_name,
                    engine_version=caps.engine_version,
                    translated_query=translated_query,
                )

            return AdapterExecutionResult(
                verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                table=table,
                plan_text=plan_text,
                elapsed_ms=elapsed_ms,
                peak_rss_kib=peak_rss_kib,
                nan_policy=caps.nan_policy,
                detail=f"executed {table.num_rows if table is not None else 0} rows on {caps.engine_name}",
                error_kind=None,
                engine_name=caps.engine_name,
                engine_version=caps.engine_version,
                translated_query=translated_query,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            peak_rss_kib = max(rss_start, get_process_rss_kib())
            verdict, err_kind = classify_exception(exc, caps.engine_name)
            return AdapterExecutionResult(
                verdict=verdict,
                table=None,
                plan_text=None,
                elapsed_ms=elapsed_ms,
                peak_rss_kib=peak_rss_kib,
                nan_policy=caps.nan_policy,
                detail=f"{type(exc).__name__}: {exc}",
                error_kind=err_kind,
                engine_name=caps.engine_name,
                engine_version=caps.engine_version,
            )

    @abstractmethod
    def _execute_impl(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef],
        *,
        timeout_s: float | None,
        max_memory_mib: float | None,
        capture_plan: bool,
    ) -> tuple[pa.Table, str | None, str | None]:
        """Execute query and return `(arrow_table, plan_text, translated_query)`."""
