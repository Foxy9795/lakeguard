"""Runtime semantic protection, selective mitigation, and verified query rewrites."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import pyarrow as pa

from lakeguard.adapters.base import EngineAdapter, TableRef, normalize_tables_arg
from lakeguard.core.canonical import CanonicalMode, ExactTimestampNTZ, ExactTimestampTZ
from lakeguard.core.types import DateType, FloatType, IntType, SchemaSpec, TimestampType
from lakeguard.core.verdict import EpistemicReport, ExecutionMetrics, NaNPolicy, ScopeDescriptor, Verdict
from lakeguard.oracle.delta_reader import load_delta_snapshot_state
from lakeguard.oracle.evaluator import evaluate_query
from lakeguard.oracle.iceberg_reader import load_iceberg_snapshot_state
from lakeguard.oracle.parquet_reader import audit_parquet_metadata, read_parquet_file_pushdown_free
from lakeguard.oracle.query_ast import (
    BinaryOp,
    ColRef,
    Expr,
    FilterNode,
    IsNan,
    IsNotNan,
    Literal as AstLiteral,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
    LimitNode,
    AggregateNode,
    DistinctNode,
    expr_referenced_columns,
)
from lakeguard.selective.evidence_store import IncrementalEvidenceStore
from lakeguard.selective.risk_guard import RiskFinding, analyze_risks, verify_query_selective

GuardMode = Literal["protect", "verify_only"]


@dataclass(frozen=True, slots=True)
class ProtectionPlan:
    """Action plan produced by RuntimeGuard before trusting an engine result."""

    mode: GuardMode
    decision: Literal["ALLOW", "MITIGATE", "VERIFY_FULL", "REJECT_UNSUPPORTED"]
    risk_findings: tuple[RiskFinding, ...]
    mitigations: tuple[str, ...]
    rewritten_query: QueryNode | None = None
    adapter_overrides: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ProtectedExecutionResult:
    """Outcome of executing a query under LakeGuard runtime protection."""

    verdict: Verdict
    table: pa.Table | None
    plan: ProtectionPlan
    report: EpistemicReport
    used_reference_fallback: bool = False


def _rewrite_float_nan_safe_expr(
    expr: Expr,
    schema: SchemaSpec,
    nan_policy: NaNPolicy,
) -> tuple[Expr, bool]:
    """Provably semantics-preserving float predicate rewrite defeating bad Parquet min/max pruning.

    Under `TOTAL_ORDER` (NaN > all finite values), `col > c`, `col >= c`, `col != c` MUST include
    rows where `col IS NAN`, so `IsNan(col) OR (col <op> c)` is equivalent in `TOTAL_ORDER` AND
    blocks invalid row-group skipping when `max < c`.
    Under `IEEE_754` (order comparisons with NaN are FALSE), `IsNotNan(col) AND (col <op> c)`
    for `<op> in (<, <=, >, >=, =)` is strictly equivalent in `IEEE_754`.
    """
    if isinstance(expr, BinaryOp):
        l_new, l_ch = _rewrite_float_nan_safe_expr(expr.left, schema, nan_policy)
        r_new, r_ch = _rewrite_float_nan_safe_expr(expr.right, schema, nan_policy)
        cur = BinaryOp(expr.op, l_new, r_new)
        changed = l_ch or r_ch

        if isinstance(l_new, ColRef) and isinstance(r_new, AstLiteral) and r_new.value is not None:
            fld = schema.field_by_name(l_new.name)
            if fld is not None and isinstance(fld.logical_type, FloatType):
                if nan_policy is NaNPolicy.TOTAL_ORDER and expr.op in (">", ">=", "!="):
                    return BinaryOp("OR", IsNan(l_new), cur), True
                if nan_policy is NaNPolicy.IEEE_754 and expr.op in ("<", "<=", ">", ">=", "="):
                    return BinaryOp("AND", IsNotNan(l_new), cur), True
        return cur, changed
    return expr, False


def rewrite_query_safely(
    node: QueryNode,
    *,
    schema: SchemaSpec,
    nan_policy: NaNPolicy,
    triggers: set[str],
) -> tuple[QueryNode, tuple[str, ...]]:
    """Apply ONLY provably semantics-preserving rewrites justified by declared `nan_policy`."""
    if "R_NAN_PUSHDOWN" not in triggers:
        return node, ()

    notes: list[str] = []

    def _walk(n: QueryNode) -> QueryNode:
        if isinstance(n, FilterNode):
            new_pred, ch = _rewrite_float_nan_safe_expr(n.predicate, schema, nan_policy)
            if ch:
                notes.append(f"nan_safe_predicate_guard({nan_policy.value})")
            return FilterNode(child=_walk(n.child), predicate=new_pred)
        if isinstance(n, ProjectNode):
            return ProjectNode(child=_walk(n.child), items=n.items)
        if isinstance(n, SortNode):
            return SortNode(child=_walk(n.child), order_by=n.order_by)
        if isinstance(n, LimitNode):
            return LimitNode(child=_walk(n.child), limit=n.limit, offset=n.offset)
        if isinstance(n, AggregateNode):
            return AggregateNode(
                child=_walk(n.child),
                group_by=n.group_by,
                aggregations=n.aggregations,
                group_by_aliases=n.group_by_aliases,
            )
        if isinstance(n, DistinctNode):
            return DistinctNode(child=_walk(n.child))
        return n

    rewritten = _walk(node)
    return rewritten, tuple(dict.fromkeys(notes))


def inspect_protection_plan(
    query: QueryNode,
    tables: Mapping[str, TableRef | str | Path] | TableRef | str | Path,
    adapter: EngineAdapter,
    *,
    mode: GuardMode = "protect",
    nan_policy: NaNPolicy | None = None,
) -> ProtectionPlan:
    """Analyze table metadata + AST + adapter capabilities to determine minimal safe mitigation."""
    caps = adapter.capabilities
    eff_nan = nan_policy or caps.nan_policy
    norm = normalize_tables_arg(tables, query)
    ok, reason = adapter.validate_query(query, norm)
    if not ok:
        return ProtectionPlan(
            mode=mode,
            decision="REJECT_UNSUPPORTED",
            risk_findings=(),
            mitigations=(),
            reason=reason,
        )

    primary_ref = next(iter(norm.values()))
    local_p = primary_ref.local_path().resolve()

    schema: SchemaSpec | None = None
    audits: dict[str, Any] = {}
    ice_st = None
    delta_st = None

    try:
        if primary_ref.format == "iceberg":
            ice_st = load_iceberg_snapshot_state(local_p, snapshot_id=primary_ref.snapshot_id)
            schema = ice_st.schema
            audits = {str(df.file_path.resolve()): audit_parquet_metadata(df.file_path.resolve()) for df in ice_st.data_files}
        elif primary_ref.format == "delta":
            delta_st = load_delta_snapshot_state(local_p, version=primary_ref.version)
            schema = delta_st.schema
            audits = {str(df.file_path.resolve()): audit_parquet_metadata(df.file_path.resolve()) for df in delta_st.active_files}
        else:
            pfiles = sorted(local_p.rglob("*.parquet")) if local_p.is_dir() else [local_p]
            for pf in pfiles:
                audits[str(pf.resolve())] = audit_parquet_metadata(pf.resolve())
            if pfiles:
                dec0 = read_parquet_file_pushdown_free(pfiles[0].resolve())
                schema = dec0.schema
    except Exception as exc:
        return ProtectionPlan(
            mode=mode,
            decision="VERIFY_FULL",
            risk_findings=(),
            mitigations=("fallback_due_to_metadata_inspect_error",),
            reason=f"Metadata pre-inspection failed cleanly: {exc}",
        )

    findings = analyze_risks(
        query,
        schema=schema,
        format_name=primary_ref.format,
        file_audits=audits,
        iceberg_state=ice_st,
        delta_state=delta_st,
    )
    triggers = {f.rule_id for f in findings}

    # Check engine-level explicit support restrictions inferred from capabilities/notes:
    notes_l = caps.notes.lower()
    if "R_EQ_DELETES" in triggers and "no equality delete" in notes_l:
        return ProtectionPlan(
            mode=mode,
            decision="REJECT_UNSUPPORTED",
            risk_findings=tuple(findings),
            mitigations=("reject_unsupported_equality_deletes",),
            reason=f"Engine {caps.engine_name} lacks Iceberg equality-delete evaluation support",
        )
    if "R_DELTA_DV" in triggers and "no deletion vector" in notes_l:
        return ProtectionPlan(
            mode=mode,
            decision="REJECT_UNSUPPORTED",
            risk_findings=tuple(findings),
            mitigations=("reject_unsupported_delta_dv",),
            reason=f"Engine {caps.engine_name} lacks Delta deletion vector evaluation support",
        )

    if mode == "verify_only":
        return ProtectionPlan(
            mode=mode,
            decision="VERIFY_FULL" if findings else "ALLOW",
            risk_findings=tuple(findings),
            mitigations=(),
            reason="Verification-only mode: no optimizer/query mutations applied",
        )

    # Selective protection in "protect" mode (ONLY trigger-specific mitigations!)
    mitigations: list[str] = []
    overrides: dict[str, Any] = {}
    rewritten_q: QueryNode | None = None

    stats_risk_triggers = {"R_NAN_PUSHDOWN", "R_NULL_COUNT_OMIT", "R_INEXACT_BOUNDS", "R_NON_TIGHT_BOUNDS"}
    if triggers & stats_risk_triggers:
        overrides["disable_stats_pruning"] = True
        mitigations.append("disable_parquet_stats_pruning")

    if schema is not None and "R_NAN_PUSHDOWN" in triggers:
        rq, rnotes = rewrite_query_safely(query, schema=schema, nan_policy=eff_nan, triggers=triggers)
        if rnotes:
            rewritten_q = rq
            mitigations.extend(rnotes)

    if triggers & {"R_EQ_DELETES", "R_DELETE_BINDING", "R_DUPLICATE_COL_NAMES", "R_SCHEMA_EVOL", "R_INT96_TIMESTAMP", "R_TIMESTAMP_TZ", "R_TIMESTAMP_NS", "R_DELTA_COL_MAPPING", "R_DELTA_TYPE_WIDENING", "R_DELTA_DV", "R_EMPTY_RELATION_AGG"}:
        mitigations.append("require_independent_verification")
        decision: Literal["ALLOW", "MITIGATE", "VERIFY_FULL", "REJECT_UNSUPPORTED"] = "VERIFY_FULL"
    elif mitigations:
        decision = "MITIGATE"
    else:
        decision = "ALLOW"

    return ProtectionPlan(
        mode=mode,
        decision=decision,
        risk_findings=tuple(findings),
        mitigations=tuple(dict.fromkeys(mitigations)),
        rewritten_query=rewritten_q,
        adapter_overrides=overrides,
        reason="; ".join(f.rule_id for f in findings) if findings else "No static metadata risk triggers detected",
    )


def _apply_adapter_overrides(adapter: EngineAdapter, overrides: dict[str, Any]) -> EngineAdapter:
    """Return a safer adapter clone when `overrides['disable_stats_pruning']` is requested."""
    if not overrides or not overrides.get("disable_stats_pruning"):
        return adapter
    name = adapter.capabilities.engine_name
    if name == "duckdb":
        from lakeguard.adapters.duckdb_adapter import DuckDBAdapter
        return DuckDBAdapter(disable_stats_pruning=True)
    if name == "datafusion":
        from lakeguard.adapters.datafusion_adapter import DataFusionAdapter
        return DataFusionAdapter(disable_parquet_pruning=True)
    return adapter


class RuntimeGuard:
    """Runtime semantic verification & selective protection wrapper around an EngineAdapter."""

    def __init__(
        self,
        *,
        mode: GuardMode = "protect",
        evidence_store: IncrementalEvidenceStore | None = None,
        allow_reference_fallback: bool = False,
        canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
    ) -> None:
        self.mode = mode
        self.evidence_store = evidence_store
        self.allow_reference_fallback = allow_reference_fallback
        self.canonical_mode = canonical_mode

    def run(
        self,
        adapter: EngineAdapter,
        query: QueryNode,
        tables: Mapping[str, TableRef | str | Path] | TableRef | str | Path,
        *,
        nan_policy: NaNPolicy | None = None,
        timeout_s: float | None = 30.0,
        max_rows_budget: int | None = None,
    ) -> ProtectedExecutionResult:
        plan = inspect_protection_plan(query, tables, adapter, mode=self.mode, nan_policy=nan_policy)
        norm = normalize_tables_arg(tables, query)
        primary_ref = next(iter(norm.values()))
        eff_nan = nan_policy or adapter.capabilities.nan_policy

        if plan.decision == "REJECT_UNSUPPORTED":
            if self.allow_reference_fallback and self.mode == "protect":
                return self._execute_reference_fallback(query, norm, plan, eff_nan, reason=plan.reason)
            rep = EpistemicReport(
                verdict=Verdict.UNSUPPORTED,
                scope=ScopeDescriptor(primary_ref.format, None, primary_ref.snapshot_id or primary_ref.version, None, eff_nan, self.canonical_mode.value),
                detail=f"RuntimeGuard blocked unsupported operation: {plan.reason}",
            )
            return ProtectedExecutionResult(Verdict.UNSUPPORTED, None, plan, rep, used_reference_fallback=False)

        eff_adapter = _apply_adapter_overrides(adapter, plan.adapter_overrides if self.mode == "protect" else {})
        eff_query = plan.rewritten_query if (self.mode == "protect" and plan.rewritten_query is not None) else query
        summary = verify_query_selective(
            eff_query,
            norm,
            [eff_adapter],
            evidence_store=self.evidence_store,
            nan_policy=eff_nan,
            canonical_mode=self.canonical_mode,
            timeout_s=timeout_s,
            max_rows_budget=max_rows_budget,
        )
        if summary.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE:
            # Fetch verified table from protected adapter execution once cleanly
            exec_res = eff_adapter.execute(eff_query, norm, timeout_s=timeout_s, max_rows=max_rows_budget, capture_plan=False)
            return ProtectedExecutionResult(
                verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                table=exec_res.table,
                plan=plan,
                report=summary.report,
                used_reference_fallback=False,
            )

        # Violation or failure detected BEFORE untrusted results are returned!
        if self.allow_reference_fallback and self.mode == "protect" and summary.report.verdict is Verdict.INCORRECT:
            return self._execute_reference_fallback(
                query,
                norm,
                plan,
                eff_nan,
                reason=f"Blocked incorrect engine result ({summary.report.detail}); served pushdown-free reference result",
                blocked_witness=summary.report.witness,
            )

        return ProtectedExecutionResult(
            verdict=summary.report.verdict,
            table=None,
            plan=plan,
            report=summary.report,
            used_reference_fallback=False,
        )

    def _execute_reference_fallback(
        self,
        query: QueryNode,
        norm_tables: dict[str, TableRef],
        plan: ProtectionPlan,
        nan_policy: NaNPolicy,
        *,
        reason: str,
        blocked_witness: dict[str, Any] | None = None,
    ) -> ProtectedExecutionResult:
        primary_ref = next(iter(norm_tables.values()))
        # Decode physical storage cleanly without pushdown and run reference evaluator
        from lakeguard.selective.risk_guard import _decode_storage_table_selective

        store = self.evidence_store if self.evidence_store is not None else IncrementalEvidenceStore()
        loaded: dict[str, tuple[SchemaSpec, list[dict[str, Any]]]] = {}
        for tname, tref in norm_tables.items():
            if tref.format == "iceberg":
                from lakeguard.oracle.iceberg_reader import read_iceberg_table
                ir = read_iceberg_table(tref.local_path(), snapshot_id=tref.snapshot_id, canonical_mode=self.canonical_mode)
                if ir.verdict is not Verdict.VERIFIED_WITHIN_SCOPE or ir.schema is None:
                    rep = EpistemicReport(verdict=ir.verdict, scope=ScopeDescriptor(tref.format, None, tref.snapshot_id, None, nan_policy, self.canonical_mode.value), detail=ir.detail)
                    return ProtectedExecutionResult(ir.verdict, None, plan, rep, used_reference_fallback=False)
                loaded[tname] = (ir.schema, ir.rows)
            elif tref.format == "delta":
                from lakeguard.oracle.delta_reader import read_delta_table
                dr = read_delta_table(tref.local_path(), version=tref.version, canonical_mode=self.canonical_mode)
                if dr.verdict is not Verdict.VERIFIED_WITHIN_SCOPE or dr.schema is None:
                    rep = EpistemicReport(verdict=dr.verdict, scope=ScopeDescriptor(tref.format, None, tref.version, None, nan_policy, self.canonical_mode.value), detail=dr.detail)
                    return ProtectedExecutionResult(dr.verdict, None, plan, rep, used_reference_fallback=False)
                loaded[tname] = (dr.schema, dr.rows)
            else:
                v_dec, sch_dec, rows_dec, *_ = _decode_storage_table_selective(tref, store=IncrementalEvidenceStore(), canonical_mode=self.canonical_mode)
                if v_dec is not Verdict.VERIFIED_WITHIN_SCOPE or sch_dec is None:
                    rep = EpistemicReport(verdict=v_dec, scope=ScopeDescriptor(tref.format, None, None, None, nan_policy, self.canonical_mode.value), detail="Reference decode failed")
                    return ProtectedExecutionResult(v_dec, None, plan, rep, used_reference_fallback=False)
                loaded[tname] = (sch_dec, rows_dec)

        ev = evaluate_query(query, loaded, nan_policy=nan_policy, canonical_mode=self.canonical_mode)
        if ev.verdict is not Verdict.VERIFIED_WITHIN_SCOPE or ev.schema is None:
            rep = EpistemicReport(verdict=ev.verdict, scope=ScopeDescriptor(primary_ref.format, None, None, None, nan_policy, self.canonical_mode.value), detail=ev.detail)
            return ProtectedExecutionResult(ev.verdict, None, plan, rep, used_reference_fallback=False)

        pa_tbl = _reference_rows_to_arrow(ev.rows, ev.schema)
        rep = EpistemicReport(
            verdict=Verdict.VERIFIED_WITHIN_SCOPE,
            scope=ScopeDescriptor(primary_ref.format, None, primary_ref.snapshot_id or primary_ref.version, None, nan_policy, self.canonical_mode.value),
            assumptions=("Served from pushdown-free reference fallback after blocking unsafe engine path",),
            witness=blocked_witness,
            detail=reason,
            metrics=ExecutionMetrics(rows_compared=len(ev.rows)),
        )
        return ProtectedExecutionResult(Verdict.VERIFIED_WITHIN_SCOPE, pa_tbl, plan, rep, used_reference_fallback=True)


def _reference_rows_to_arrow(rows: list[dict[str, Any]], schema: SchemaSpec) -> pa.Table:
    from lakeguard.core.canonical import ExactTimestampNTZ, ExactTimestampTZ
    from lakeguard.core.types import FieldSpec, TimestampType
    from lakeguard.history.runner import _rows_to_pa_table

    adjusted_fields: list[FieldSpec] = []
    for f in schema.fields:
        if isinstance(f.logical_type, TimestampType) and f.logical_type.unit == "ns":
            out_of_ns_bounds = False
            for r in rows:
                v = r.get(f.name)
                if isinstance(v, ExactTimestampTZ):
                    if v.epoch_sec < -9_200_000_000 or v.epoch_sec > 9_200_000_000:
                        out_of_ns_bounds = True
                        break
                elif isinstance(v, ExactTimestampNTZ):
                    sec, _ = v.to_epoch_seconds_and_nano()
                    if sec < -9_200_000_000 or sec > 9_200_000_000:
                        out_of_ns_bounds = True
                        break
            if out_of_ns_bounds:
                adjusted_fields.append(
                    FieldSpec(
                        field_id=f.field_id,
                        name=f.name,
                        logical_type=TimestampType(unit="us", tz=f.logical_type.tz),
                        nullable=f.nullable,
                        physical_name=f.physical_name,
                        initial_default=f.initial_default,
                    )
                )
                continue
        adjusted_fields.append(f)

    return _rows_to_pa_table(rows, tuple(adjusted_fields))
