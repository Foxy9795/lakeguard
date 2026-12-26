"""Query-plan risk analyzer (`R_*` rules) and selective verification orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
import tracemalloc
from typing import Any, Mapping, Sequence

import pyarrow as pa
import psutil

from lakeguard.adapters.base import EngineAdapter, TableRef, normalize_tables_arg, resolve_table_ref
from lakeguard.core.canonical import CanonicalMode
from lakeguard.core.multiset import (
    ComparisonPolicy,
    TypedMultiset,
    compare_ordered_outputs,
    compare_outputs,
)
from lakeguard.core.types import BinaryType, FloatType, SchemaSpec, StringType, TimestampType
from lakeguard.core.verdict import (
    EpistemicReport,
    ExecutionMetrics,
    NaNPolicy,
    ScopeDescriptor,
    Verdict,
    aggregate_verdicts,
)
from lakeguard.oracle.delta_reader import (
    DeltaReadResult,
    DeltaSnapshotState,
    _parse_delta_partition_value,
    _read_delta_dv_positions,
    load_delta_snapshot_state,
    read_delta_table,
)
from lakeguard.oracle.evaluator import evaluate_query
from lakeguard.oracle.iceberg_reader import IcebergReadResult, IcebergSnapshotState, read_iceberg_table
from lakeguard.oracle.parquet_reader import (
    ParquetAuditReport,
    audit_parquet_metadata,
    read_parquet_file_pushdown_free,
)
from lakeguard.oracle.query_ast import (
    AggregateNode,
    BinaryOp,
    ColRef,
    Expr,
    FilterNode,
    IsNull,
    IsNotNull,
    IsDistinctFrom,
    IsNotDistinctFrom,
    JoinNode,
    LimitNode,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
    UnionAllNode,
    expr_referenced_columns,
    is_full_table_scan,
    query_referenced_columns,
)
from lakeguard.oracle.table_state import ReferenceTableState
from lakeguard.selective.evidence_store import (
    EngineSliceEvidence,
    IncrementalEvidenceStore,
    ReferenceSliceEvidence,
    build_reference_slice_evidence,
    compose_evidence_into_multiset,
    compute_additive_expected_hash,
)
from lakeguard.selective.invalidation import (
    PhysicalFileContext,
    build_delta_physical_contexts,
    build_engine_context,
    build_iceberg_physical_contexts,
    build_parquet_physical_context,
    physical_schema_signature,
    sha256_json,
)
from lakeguard.selective.localization import LocalizationDecision, localize_candidate_files


@dataclass(frozen=True, slots=True)
class RiskFinding:
    """Triggered metadata, schema, format, or query-plan semantic risk."""

    rule_id: str
    severity: str  # CRITICAL, HIGH, MEDIUM, LOW
    reason: str
    recommended_tier: int  # 0, 1, 2
    affected_files: tuple[str, ...] = ()
    affected_columns: tuple[str, ...] = ()


def _collect_filter_predicates(node: QueryNode, out: list[Expr]) -> None:
    if isinstance(node, FilterNode):
        out.append(node.predicate)
        _collect_filter_predicates(node.child, out)
    elif isinstance(node, (ProjectNode, AggregateNode, SortNode, LimitNode)):
        _collect_filter_predicates(node.child, out)
    elif isinstance(node, (JoinNode, UnionAllNode)):
        _collect_filter_predicates(node.left, out)
        _collect_filter_predicates(node.right, out)


def _has_null_predicate(expr: Expr) -> bool:
    if isinstance(expr, (IsNull, IsNotNull, IsDistinctFrom, IsNotDistinctFrom)):
        return True
    if isinstance(expr, BinaryOp):
        if expr.op == "!=":
            return True
        return _has_null_predicate(expr.left) or _has_null_predicate(expr.right)
    return False


def _has_agg_node(node: QueryNode) -> bool:
    if isinstance(node, AggregateNode):
        return True
    if isinstance(node, (ProjectNode, FilterNode, SortNode, LimitNode)):
        return _has_agg_node(node.child)
    if isinstance(node, (JoinNode, UnionAllNode)):
        return _has_agg_node(node.left) or _has_agg_node(node.right)
    return False


def _has_global_agg(node: QueryNode) -> bool:
    if isinstance(node, AggregateNode):
        return len(node.group_by) == 0 or _has_global_agg(node.child)
    if isinstance(node, (ProjectNode, FilterNode, SortNode, LimitNode)):
        return _has_global_agg(node.child)
    if isinstance(node, (JoinNode, UnionAllNode)):
        return _has_global_agg(node.left) or _has_global_agg(node.right)
    return False


def analyze_risks(
    query: QueryNode,
    *,
    schema: SchemaSpec | None,
    format_name: str,
    file_audits: Mapping[str, ParquetAuditReport] | None = None,
    iceberg_state: IcebergSnapshotState | None = None,
    delta_state: DeltaSnapshotState | None = None,
) -> list[RiskFinding]:
    """Evaluate all LakeGuard static metadata & query-plan risk triggers."""
    findings: list[RiskFinding] = []
    ref_cols = query_referenced_columns(query)
    predicates: list[Expr] = []
    _collect_filter_predicates(query, predicates)
    pred_cols: set[str] = set()
    for p in predicates:
        pred_cols.update(expr_referenced_columns(p))

    if schema is not None:
        # Check non-UTC named timezones on referenced or all schema columns
        tz_cols = [
            f.name
            for f in schema.fields
            if isinstance(f.logical_type, TimestampType)
            and f.logical_type.is_tz
            and f.logical_type.tz not in (None, "UTC", "Etc/UTC")
            and (not ref_cols or f.name in ref_cols)
        ]
        if tz_cols:
            findings.append(
                RiskFinding(
                    rule_id="R_TIMESTAMP_TZ",
                    severity="HIGH",
                    reason=f"Non-UTC named timezone column(s) {tz_cols} risk offset normalization divergence",
                    recommended_tier=1,
                    affected_columns=tuple(sorted(tz_cols)),
                )
            )
        ns_cols = [
            f.name
            for f in schema.fields
            if isinstance(f.logical_type, TimestampType)
            and f.logical_type.unit == "ns"
            and (not ref_cols or f.name in ref_cols)
        ]
        if ns_cols:
            findings.append(
                RiskFinding(
                    rule_id="R_TIMESTAMP_NS",
                    severity="HIGH",
                    reason=f"Nanosecond timestamp column(s) {ns_cols} risk silent truncation to microseconds",
                    recommended_tier=1,
                    affected_columns=tuple(sorted(ns_cols)),
                )
            )

    # Audit Parquet metadata for INT96, missing nan/null stats, inexact bounds, dup cols, 2-level lists
    if file_audits:
        int96_files: list[str] = []
        nan_files: list[str] = []
        null_omit_files: list[str] = []
        inexact_files: list[str] = []
        dup_col_files: list[str] = []
        two_lvl_files: list[str] = []

        needs_null_stats = any(_has_null_predicate(p) for p in predicates)
        for fp_str, audit in file_audits.items():
            fname = Path(fp_str).name
            if audit.has_int96:
                int96_files.append(fname)
            if audit.has_duplicate_col_names:
                dup_col_files.append(fname)
            if audit.has_2level_list:
                two_lvl_files.append(fname)
            for rg_stats in audit.row_group_stats:
                for cs in rg_stats:
                    col_root = cs.column_path.split(".")[0]
                    is_pred_target = (not pred_cols) or (col_root in pred_cols) or (cs.column_path in pred_cols)
                    if not predicates:
                        is_pred_target = False
                    if is_pred_target:
                        if cs.physical_type in ("FLOAT", "DOUBLE") and cs.has_min_max and cs.nan_count is None:
                            nan_files.append(fname)
                        if needs_null_stats and cs.null_count is None:
                            null_omit_files.append(fname)
                        if cs.physical_type in ("BYTE_ARRAY", "FIXED_LEN_BYTE_ARRAY") and cs.has_min_max:
                            if not (cs.is_min_value_exact and cs.is_max_value_exact):
                                inexact_files.append(fname)

        if int96_files:
            findings.append(
                RiskFinding(
                    rule_id="R_INT96_TIMESTAMP",
                    severity="HIGH",
                    reason="Parquet deprecated INT96 timestamps risk historical overflow or TZ ambiguity",
                    recommended_tier=1,
                    affected_files=tuple(sorted(set(int96_files))),
                )
            )
        if nan_files:
            findings.append(
                RiskFinding(
                    rule_id="R_NAN_PUSHDOWN",
                    severity="CRITICAL",
                    reason="Float predicate with min/max stats missing nan_count==0 guarantee",
                    recommended_tier=1,
                    affected_files=tuple(sorted(set(nan_files))),
                )
            )
        if null_omit_files:
            findings.append(
                RiskFinding(
                    rule_id="R_NULL_COUNT_OMIT",
                    severity="HIGH",
                    reason="Null-sensitive predicate with missing Parquet column null_count stats",
                    recommended_tier=1,
                    affected_files=tuple(sorted(set(null_omit_files))),
                )
            )
        if inexact_files:
            findings.append(
                RiskFinding(
                    rule_id="R_INEXACT_BOUNDS",
                    severity="HIGH",
                    reason="Binary/String min/max statistics lack is_min/max_value_exact confirmation",
                    recommended_tier=1,
                    affected_files=tuple(sorted(set(inexact_files))),
                )
            )
        if dup_col_files:
            findings.append(
                RiskFinding(
                    rule_id="R_DUPLICATE_COL_NAMES",
                    severity="CRITICAL",
                    reason="Duplicate column names in Parquet schema tree risk wrong column binding",
                    recommended_tier=2,
                    affected_files=tuple(sorted(set(dup_col_files))),
                )
            )
        if two_lvl_files:
            findings.append(
                RiskFinding(
                    rule_id="R_2LEVEL_LIST",
                    severity="MEDIUM",
                    reason="Legacy 2-level Parquet LIST encoding triggers nullable/empty-element divergence",
                    recommended_tier=1,
                    affected_files=tuple(sorted(set(two_lvl_files))),
                )
            )

    # Iceberg metadata risks
    if iceberg_state is not None:
        if len(iceberg_state.all_schemas) > 1:
            findings.append(
                RiskFinding(
                    rule_id="R_SCHEMA_EVOL",
                    severity="HIGH",
                    reason=f"Iceberg metadata has {len(iceberg_state.all_schemas)} schema versions (rename/drop/reuse/widen)",
                    recommended_tier=1,
                )
            )
        missing_fid_files = [Path(fp).name for fp, aud in file_audits.items() if not aud.has_field_ids]
        if missing_fid_files:
            findings.append(
                RiskFinding(
                    rule_id="R_MISSING_FIELD_IDS",
                    severity="HIGH",
                    reason="Iceberg Parquet data file(s) lack PARQUET:field_id metadata",
                    recommended_tier=1,
                    affected_files=tuple(sorted(set(missing_fid_files))),
                )
            )
            if iceberg_state.name_mapping_conflicts:
                findings.append(
                    RiskFinding(
                        rule_id="R_NAME_MAPPING_REUSE_CONFLICT",
                        severity="CRITICAL",
                        reason="; ".join(iceberg_state.name_mapping_conflicts[:2]),
                        recommended_tier=2,
                        affected_files=tuple(sorted(set(missing_fid_files))),
                    )
                )
        if iceberg_state.equality_delete_files:
            findings.append(
                RiskFinding(
                    rule_id="R_EQ_DELETES",
                    severity="CRITICAL",
                    reason=f"{len(iceberg_state.equality_delete_files)} active equality delete file(s) present",
                    recommended_tier=2,
                )
            )
        if iceberg_state.position_delete_files or iceberg_state.dv_files:
            findings.append(
                RiskFinding(
                    rule_id="R_DELETE_BINDING",
                    severity="HIGH",
                    reason="Position deletes or v3 Puffin DVs present (sequence/path binding required)",
                    recommended_tier=1,
                )
            )
        if len(iceberg_state.partition_specs) > 1:
            findings.append(
                RiskFinding(
                    rule_id="R_SPEC_EVOL",
                    severity="MEDIUM",
                    reason=f"{len(iceberg_state.partition_specs)} Iceberg partition specs active",
                    recommended_tier=1,
                )
            )

    # Delta metadata risks
    if delta_state is not None:
        if delta_state.column_mapping_mode != "none":
            findings.append(
                RiskFinding(
                    rule_id="R_DELTA_COL_MAPPING",
                    severity="HIGH",
                    reason=f"Delta columnMapping mode={delta_state.column_mapping_mode!r}",
                    recommended_tier=1,
                )
            )
        if delta_state.type_widening_enabled:
            findings.append(
                RiskFinding(
                    rule_id="R_DELTA_TYPE_WIDENING",
                    severity="HIGH",
                    reason="Delta typeWidening enabled across commits",
                    recommended_tier=1,
                )
            )
        if any(f.deletion_vector is not None for f in delta_state.active_files):
            findings.append(
                RiskFinding(
                    rule_id="R_DELTA_DV",
                    severity="CRITICAL",
                    reason="Active Delta Roaring64 deletion vector(s) present",
                    recommended_tier=1,
                )
            )
        if delta_state.has_non_tight_bounds:
            findings.append(
                RiskFinding(
                    rule_id="R_NON_TIGHT_BOUNDS",
                    severity="HIGH",
                    reason="Delta snapshot has non-tight file statistics (DV/uncompacted stats)",
                    recommended_tier=2,
                )
            )

    if _has_global_agg(query) and predicates:
        findings.append(
            RiskFinding(
                rule_id="R_EMPTY_RELATION_AGG",
                severity="MEDIUM",
                reason="Global ungrouped aggregate with filter forbids file-count pruning on empty inputs",
                recommended_tier=2,
            )
        )
    if isinstance(query, (JoinNode, UnionAllNode)):
        findings.append(
            RiskFinding(
                rule_id="R_MULTI_TABLE_OP",
                severity="MEDIUM",
                reason=f"Multi-relation {type(query).__name__} requires full relational comparison",
                recommended_tier=2,
            )
        )

    return findings


@dataclass(frozen=True, slots=True)
class SelectiveVerificationSummary:
    report: EpistemicReport
    tier_used: int
    risk_findings: tuple[RiskFinding, ...]
    localization: LocalizationDecision | None
    engine_outcomes: dict[str, EpistemicReport]
    files_reused: int
    files_scanned: int


def _decode_storage_table_selective(
    tref: TableRef,
    *,
    store: IncrementalEvidenceStore,
    canonical_mode: CanonicalMode,
    file_filter: set[Path] | None = None,
    allow_multiset_shortcut: bool = False,
    metadata_only: bool = False,
) -> tuple[
    Verdict,
    SchemaSpec | None,
    list[dict[str, Any]],
    dict[str, ParquetAuditReport],
    dict[str, PhysicalFileContext],
    IcebergSnapshotState | None,
    DeltaSnapshotState | None,
    TypedMultiset | None,
    str,
    dict[str, Any] | None,
    int,
    int,
]:
    """Decode physical table into ground truth while reusing `Ev_ref` for unchanged slices.

    Returns `(verdict, schema, rows, audits, phys_ctxs, ice_state, delta_state, cached_multiset, detail, witness, files_reused, files_scanned)`.
    """
    local_p = tref.local_path().resolve()
    files_reused = 0
    files_scanned = 0

    if tref.format == "iceberg":
        from lakeguard.oracle.iceberg_reader import load_iceberg_snapshot_state

        try:
            snap_state = load_iceberg_snapshot_state(local_p, snapshot_id=tref.snapshot_id)
        except Exception as exc:
            return Verdict.INCONCLUSIVE, None, [], {}, {}, None, None, None, f"Iceberg load error: {exc}", None, 0, 0
        if snap_state.schema.has_unsupported():
            return Verdict.UNSUPPORTED, snap_state.schema, [], {}, {}, snap_state, None, None, "Unsupported Iceberg schema types", None, 0, 0

        phys_ctxs = build_iceberg_physical_contexts(snap_state, local_p.parent.parent if local_p.is_file() else local_p, canonical_mode=canonical_mode)
        if metadata_only:
            audits_m = {str(df.file_path.resolve()): audit_parquet_metadata(df.file_path.resolve()) for df in snap_state.data_files}
            return Verdict.VERIFIED_WITHIN_SCOPE, snap_state.schema, [], audits_m, phys_ctxs, snap_state, None, None, "Iceberg metadata only (oracle-backed)", None, len(snap_state.data_files), 0
        # Try additive full-table cached multiset composition ONLY for trivial full-table scans
        if file_filter is None and allow_multiset_shortcut:
            cached_entries: list[ReferenceSliceEvidence] = []
            missing_paths: set[Path] = set()
            for df in snap_state.data_files:
                dp = df.file_path.resolve()
                ctx = phys_ctxs[str(dp)]
                ent = store.get_ref(
                    ctx.context_key,
                    expected_file_path=dp,
                    expected_file_size=ctx.file_size,
                    expected_file_sha256=ctx.file_sha256,
                )
                if ent is not None:
                    cached_entries.append(ent)
                    files_reused += 1
                else:
                    missing_paths.add(dp)

            # Audit headers cheaply for all data files so risk guard always inspects stats
            audits: dict[str, ParquetAuditReport] = {
                str(df.file_path.resolve()): audit_parquet_metadata(df.file_path.resolve())
                for df in snap_state.data_files
            }
            if not missing_paths:
                composed = compose_evidence_into_multiset(snap_state.schema, cached_entries, canonical_mode)
                if composed is not None:
                    return (
                        Verdict.VERIFIED_WITHIN_SCOPE,
                        snap_state.schema,
                        [],
                        audits,
                        phys_ctxs,
                        snap_state,
                        None,
                        composed,
                        f"Ev_ref full hit ({files_reused} slices reused)",
                        None,
                        files_reused,
                        0,
                    )
            else:
                # Decode ONLY changed/missing slices with bound deletes via `file_paths_filter`!
                part_res: IcebergReadResult = read_iceberg_table(
                    local_p,
                    snapshot_id=tref.snapshot_id,
                    file_paths_filter=missing_paths,
                    canonical_mode=canonical_mode,
                )
                if part_res.verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
                    return (
                        part_res.verdict,
                        part_res.schema,
                        [],
                        audits,
                        phys_ctxs,
                        snap_state,
                        None,
                        None,
                        part_res.detail,
                        part_res.witness,
                        files_reused,
                        len(missing_paths),
                    )
                files_scanned += len(missing_paths)
                # Note: when multiple missing files share decode, cache per single file cleanly if len==1,
                # or cache individual slices when needed:
                if len(missing_paths) == 1:
                    only_p = next(iter(missing_paths))
                    ctx = phys_ctxs[str(only_p)]
                    run_p = (store.exact_cache_dir / f"{ctx.context_key}.lgms") if store.exact_cache_dir else None
                    new_ent = build_reference_slice_evidence(
                        ctx_phys_key=ctx.context_key,
                        file_path=only_p,
                        file_sha256=ctx.file_sha256,
                        file_size=ctx.file_size,
                        schema=snap_state.schema,
                        schema_fid_sig=repr(ctx.schema_fid_sig),
                        rows=part_res.rows,
                        mode=canonical_mode,
                        run_file_path=run_p,
                    )
                    store.put_ref(new_ent)
                    all_ents = cached_entries + [new_ent]
                    composed = compose_evidence_into_multiset(snap_state.schema, all_ents, canonical_mode)
                    if composed is not None:
                        return (
                            Verdict.VERIFIED_WITHIN_SCOPE,
                            snap_state.schema,
                            [],
                            audits,
                            phys_ctxs,
                            snap_state,
                            None,
                            composed,
                            f"Ev_ref partial hit ({files_reused} reused, {files_scanned} decoded)",
                            None,
                            files_reused,
                            files_scanned,
                        )
                else:
                    # Cache each missing file individually cleanly so future snapshots reuse all of them!
                    new_ents: list[ReferenceSliceEvidence] = []
                    for mp in sorted(missing_paths):
                        sub_r = read_iceberg_table(
                            local_p,
                            snapshot_id=tref.snapshot_id,
                            file_paths_filter={mp},
                            canonical_mode=canonical_mode,
                        )
                        if sub_r.verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
                            return sub_r.verdict, sub_r.schema, [], audits, phys_ctxs, snap_state, None, None, sub_r.detail, sub_r.witness, files_reused, files_scanned
                        ctx = phys_ctxs[str(mp)]
                        run_p = (store.exact_cache_dir / f"{ctx.context_key}.lgms") if store.exact_cache_dir else None
                        ent = build_reference_slice_evidence(
                            ctx_phys_key=ctx.context_key,
                            file_path=mp,
                            file_sha256=ctx.file_sha256,
                            file_size=ctx.file_size,
                            schema=snap_state.schema,
                            schema_fid_sig=repr(ctx.schema_fid_sig),
                            rows=sub_r.rows,
                            mode=canonical_mode,
                            run_file_path=run_p,
                        )
                        store.put_ref(ent)
                        new_ents.append(ent)
                    composed = compose_evidence_into_multiset(snap_state.schema, cached_entries + new_ents, canonical_mode)
                    if composed is not None:
                        return (
                            Verdict.VERIFIED_WITHIN_SCOPE,
                            snap_state.schema,
                            [],
                            audits,
                            phys_ctxs,
                            snap_state,
                            None,
                            composed,
                            f"Ev_ref warm+composed ({files_reused} reused, {files_scanned} decoded)",
                            None,
                            files_reused,
                            files_scanned,
                        )

        res: IcebergReadResult = read_iceberg_table(
            local_p,
            snapshot_id=tref.snapshot_id,
            file_paths_filter=file_filter,
            canonical_mode=canonical_mode,
        )
        return (
            res.verdict,
            res.schema,
            res.rows,
            res.file_audits,
            phys_ctxs,
            snap_state,
            None,
            None,
            res.detail,
            res.witness,
            0,
            len(file_filter) if file_filter else len(snap_state.data_files),
        )

    if tref.format == "delta":
        try:
            snap_d = load_delta_snapshot_state(local_p, version=tref.version)
        except Exception as exc:
            return Verdict.INCONCLUSIVE, None, [], {}, {}, None, None, None, f"Delta load error: {exc}", None, 0, 0
        if snap_d.schema.has_unsupported():
            return Verdict.UNSUPPORTED, snap_d.schema, [], {}, {}, None, snap_d, None, "Unsupported Delta schema types", None, 0, 0

        phys_d = build_delta_physical_contexts(snap_d, canonical_mode=canonical_mode)
        if metadata_only:
            audits_dm = {str(df.file_path.resolve()): audit_parquet_metadata(df.file_path.resolve()) for df in snap_d.active_files}
            return Verdict.VERIFIED_WITHIN_SCOPE, snap_d.schema, [], audits_dm, phys_d, None, snap_d, None, "Delta metadata only (oracle-backed)", None, len(snap_d.active_files), 0
        if file_filter is None and allow_multiset_shortcut:
            cached_d_ents: list[ReferenceSliceEvidence] = []
            audits_d: dict[str, ParquetAuditReport] = {}
            all_d_rows: list[dict[str, Any]] = []
            for df in snap_d.active_files:
                dp = df.file_path.resolve()
                aud = audit_parquet_metadata(dp)
                audits_d[str(dp)] = aud
                ctx = phys_d[str(dp)]
                ent = store.get_ref(
                    ctx.context_key,
                    expected_file_path=dp,
                    expected_file_size=ctx.file_size,
                    expected_file_sha256=ctx.file_sha256,
                )
                if ent is not None:
                    files_reused += 1
                    cached_d_ents.append(ent)
                    continue
                files_scanned += 1
                dec = read_parquet_file_pushdown_free(
                    dp,
                    target_schema=snap_d.schema,
                    column_mapping_mode=snap_d.column_mapping_mode,
                    widen_types=True,
                    backfill_defaults=False,
                    canonical_mode=canonical_mode,
                )
                if dec.verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
                    return dec.verdict, snap_d.schema, [], audits_d, phys_d, None, snap_d, None, dec.detail, dec.witness, files_reused, files_scanned
                deleted_pos: set[int] = set()
                if df.deletion_vector is not None:
                    deleted_pos = _read_delta_dv_positions(df.deletion_vector, local_p)
                part_overrides: dict[str, Any] = {}
                for pcol in snap_d.partition_columns:
                    fld = snap_d.schema.field_by_name(pcol)
                    if fld is None:
                        continue
                    key_in_pv = fld.physical_name if (snap_d.column_mapping_mode != "none" and fld.physical_name and fld.physical_name in df.partition_values) else pcol
                    if key_in_pv in df.partition_values:
                        part_overrides[pcol] = _parse_delta_partition_value(df.partition_values[key_in_pv], fld.logical_type)
                slice_rows: list[dict[str, Any]] = []
                for idx, row in enumerate(dec.rows):
                    if idx in deleted_pos:
                        continue
                    slice_rows.append({**row, **part_overrides} if part_overrides else row)
                run_p = (store.exact_cache_dir / f"{ctx.context_key}.lgms") if store.exact_cache_dir else None
                new_ent = build_reference_slice_evidence(
                    ctx_phys_key=ctx.context_key,
                    file_path=dp,
                    file_sha256=ctx.file_sha256,
                    file_size=ctx.file_size,
                    schema=snap_d.schema,
                    schema_fid_sig=repr(ctx.schema_fid_sig),
                    rows=slice_rows,
                    mode=canonical_mode,
                    run_file_path=run_p,
                )
                store.put_ref(new_ent)
                cached_d_ents.append(new_ent)

            composed_d = compose_evidence_into_multiset(snap_d.schema, cached_d_ents, canonical_mode)
            if composed_d is not None:
                return (
                    Verdict.VERIFIED_WITHIN_SCOPE,
                    snap_d.schema,
                    [],
                    audits_d,
                    phys_d,
                    None,
                    snap_d,
                    composed_d,
                    f"Delta Ev_ref ({files_reused} reused, {files_scanned} decoded)",
                    None,
                    files_reused,
                    files_scanned,
                )

        res_d: DeltaReadResult = read_delta_table(local_p, version=tref.version, canonical_mode=canonical_mode)
        if res_d.snapshot_state is None:
            return res_d.verdict, res_d.schema, [], res_d.file_audits, {}, None, None, None, res_d.detail, res_d.witness, 0, 0
        return (
            res_d.verdict,
            res_d.schema,
            res_d.rows,
            res_d.file_audits,
            phys_d,
            None,
            res_d.snapshot_state,
            None,
            res_d.detail,
            res_d.witness,
            0,
            len(res_d.snapshot_state.active_files),
        )

    # Parquet file or directory
    pq_files = sorted(local_p.rglob("*.parquet")) if local_p.is_dir() else [local_p]
    all_rows: list[dict[str, Any]] = []
    audits_p: dict[str, ParquetAuditReport] = {}
    phys_p: dict[str, PhysicalFileContext] = {}
    schema_p: SchemaSpec | None = None
    if metadata_only:
        for pf in pq_files:
            p_res = pf.resolve()
            aud = audit_parquet_metadata(p_res)
            audits_p[str(p_res)] = aud
            if aud.has_duplicate_col_names:
                return Verdict.INCORRECT, None, [], audits_p, phys_p, None, None, None, f"Duplicate column names in Parquet schema: {aud.duplicate_col_names}", {"kind": "duplicate_column_names", "columns": list(aud.duplicate_col_names)}, 0, 1
        return Verdict.VERIFIED_WITHIN_SCOPE, SchemaSpec(fields=()), [], audits_p, phys_p, None, None, None, "Parquet metadata only (oracle-backed)", None, len(pq_files), 0
    cached_pq_ents: list[ReferenceSliceEvidence] = []
    for pf in pq_files:
        p_res = pf.resolve()
        aud = audit_parquet_metadata(p_res)
        audits_p[str(p_res)] = aud
        # Check Ev_ref cache if schema is already known from footer/previous file
        if schema_p is not None and file_filter is None and allow_multiset_shortcut:
            cand_ctx = build_parquet_physical_context(p_res, schema_p, canonical_mode=canonical_mode)
            ent = store.get_ref(
                cand_ctx.context_key,
                expected_file_path=p_res,
                expected_file_size=cand_ctx.file_size,
                expected_file_sha256=cand_ctx.file_sha256,
            )
            if ent is not None and repr(cand_ctx.schema_fid_sig) == ent.schema_fid_sig:
                phys_p[str(p_res)] = cand_ctx
                cached_pq_ents.append(ent)
                files_reused += 1
                continue

        dec = read_parquet_file_pushdown_free(p_res, target_schema=schema_p, canonical_mode=canonical_mode)
        if dec.verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
            return dec.verdict, dec.schema, [], audits_p, phys_p, None, None, None, dec.detail, dec.witness, files_reused, files_scanned + 1
        if schema_p is None:
            schema_p = dec.schema
        assert dec.schema is not None
        ctx = build_parquet_physical_context(p_res, dec.schema, canonical_mode=canonical_mode)
        phys_p[str(p_res)] = ctx
        # If first file already in Ev_ref cache, count cache hit or put fresh
        prev_ent = store.get_ref(
            ctx.context_key,
            expected_file_path=p_res,
            expected_file_size=ctx.file_size,
            expected_file_sha256=ctx.file_sha256,
        )
        if prev_ent is not None and file_filter is None and allow_multiset_shortcut and len(cached_pq_ents) == 0 and len(pq_files) > 1:
            files_reused += 1
            cached_pq_ents.append(prev_ent)
            continue

        files_scanned += 1
        all_rows.extend(dec.rows)
        run_p = (store.exact_cache_dir / f"{ctx.context_key}.lgms") if store.exact_cache_dir else None
        ent = build_reference_slice_evidence(
            ctx_phys_key=ctx.context_key,
            file_path=p_res,
            file_sha256=ctx.file_sha256,
            file_size=ctx.file_size,
            schema=dec.schema,
            schema_fid_sig=repr(ctx.schema_fid_sig),
            rows=dec.rows,
            mode=canonical_mode,
            run_file_path=run_p,
        )
        store.put_ref(ent)
        cached_pq_ents.append(ent)

    if file_filter is None and allow_multiset_shortcut and schema_p is not None and len(cached_pq_ents) == len(pq_files) and files_reused > 0:
        comp_pq = compose_evidence_into_multiset(schema_p, cached_pq_ents, canonical_mode)
        if comp_pq is not None:
            return Verdict.VERIFIED_WITHIN_SCOPE, schema_p, [], audits_p, phys_p, None, None, comp_pq, f"Parquet Ev_ref ({files_reused} reused, {files_scanned} decoded)", None, files_reused, files_scanned

    return Verdict.VERIFIED_WITHIN_SCOPE, schema_p, all_rows, audits_p, phys_p, None, None, None, f"decoded {len(pq_files)} Parquet file(s)", None, files_reused, files_scanned


def verify_query_selective(
    query: QueryNode,
    tables: Mapping[str, TableRef | str | Path] | TableRef | str | Path,
    adapters: Sequence[EngineAdapter],
    *,
    evidence_store: IncrementalEvidenceStore | None = None,
    oracle: ReferenceTableState | None = None,
    oracle_snapshot_id: int | str | None = None,
    nan_policy: NaNPolicy | None = None,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
    timeout_s: float | None = 30.0,
    max_rows_budget: int | None = None,
    max_memory_mib: float | None = None,
    allow_tier0_eng_cache: bool = True,
    capture_plan: bool = True,
) -> SelectiveVerificationSummary:
    """Execute LakeGuard's Architecture F selective verification over `adapters`.

    Separates:
      - `Ev_ref` (immutable physical file cache keyed by `Ctx^phys_t(d)`).
      - `Ev_eng` (engine+query cache keyed by `Ctx^eng_t(S, E, Q)`).
      - Conservative fail-closed guarantees (`UNSUPPORTED` & `INCONCLUSIVE` never collapse to pass).
    """
    store = evidence_store if evidence_store is not None else IncrementalEvidenceStore()
    owns_store = evidence_store is None
    t0 = time.perf_counter()
    tracemalloc.start()
    rss0 = psutil.Process().memory_info().rss / (1024.0 * 1024.0)

    try:
        if not adapters:
            report = EpistemicReport(
                verdict=Verdict.INCONCLUSIVE,
                scope=ScopeDescriptor("unknown", None, None, None, (nan_policy or NaNPolicy.TOTAL_ORDER), canonical_mode.value),
                detail="No engine adapters provided for verification",
            )
            return SelectiveVerificationSummary(report, 2, (), None, {}, 0, 0)

        norm_tables = normalize_tables_arg(tables, query)
        primary_name = next(iter(norm_tables))
        primary_ref = norm_tables[primary_name]

        # Reconstruct reference table state (or use external oracle rows if provided!)
        loaded_tables: dict[str, tuple[SchemaSpec, list[dict[str, Any]]]] = {}
        primary_composed_ms: TypedMultiset | None = None
        primary_schema: SchemaSpec | None = None
        audits: dict[str, ParquetAuditReport] = {}
        phys_ctxs: dict[str, PhysicalFileContext] = {}
        ice_state: IcebergSnapshotState | None = None
        delta_state: DeltaSnapshotState | None = None
        total_reused = 0
        total_scanned = 0

        for tname, tref in norm_tables.items():
            has_ext_oracle = (oracle is not None) and (tname == primary_name) and (oracle_snapshot_id is not None)
            use_composed_cache = (oracle is None) and is_full_table_scan(query) and (len(norm_tables) == 1)
            (
                v_dec,
                sch_dec,
                rows_dec,
                aud_dec,
                p_ctx,
                i_st,
                d_st,
                comp_ms,
                det_dec,
                wit_dec,
                reused_n,
                scanned_n,
            ) = _decode_storage_table_selective(
                tref,
                store=store if use_composed_cache else IncrementalEvidenceStore(),
                canonical_mode=canonical_mode,
                allow_multiset_shortcut=use_composed_cache,
                metadata_only=has_ext_oracle,
            )
            total_reused += reused_n
            total_scanned += scanned_n
            if v_dec is not Verdict.VERIFIED_WITHIN_SCOPE or sch_dec is None:
                _, py_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                rss_peak = max(rss0, psutil.Process().memory_info().rss / (1024.0 * 1024.0))
                rep = EpistemicReport(
                    verdict=v_dec,
                    scope=ScopeDescriptor(
                        primary_ref.format,
                        str(primary_ref.version or primary_ref.snapshot_id or ""),
                        primary_ref.snapshot_id or primary_ref.version,
                        None,
                        nan_policy or NaNPolicy.TOTAL_ORDER,
                        canonical_mode.value,
                    ),
                    assumptions=("SHA-256 second-preimage resistance" if not store.strict_exact else "exact_external_sort_zero_hash",),
                    witness=wit_dec,
                    detail=det_dec,
                    metrics=ExecutionMetrics(
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        python_peak_kib=py_peak / 1024.0,
                        process_peak_rss_mib=rss_peak,
                        files_scanned=total_scanned,
                        files_reused=total_reused,
                    ),
                )
                return SelectiveVerificationSummary(rep, 2, (), None, {}, total_reused, total_scanned)

            if tname == primary_name:
                primary_schema = sch_dec
                audits = aud_dec
                phys_ctxs = p_ctx
                ice_state = i_st
                delta_state = d_st
                primary_composed_ms = comp_ms

            if oracle is not None and tname == primary_name and oracle_snapshot_id is not None:
                o_sch, o_rows = oracle.rows_for_snapshot(oracle_snapshot_id)
                loaded_tables[tname] = (o_sch, o_rows)
                primary_schema = o_sch
                if primary_composed_ms is not None:
                    primary_composed_ms.close()
                    primary_composed_ms = None
            else:
                loaded_tables[tname] = (sch_dec, rows_dec)

        assert primary_schema is not None
        risks = analyze_risks(
            query,
            schema=primary_schema,
            format_name=primary_ref.format,
            file_audits=audits,
            iceberg_state=ice_state,
            delta_state=delta_state,
        )
        max_risk_tier = max((r.recommended_tier for r in risks), default=0)
        tier_used = max_risk_tier

        loc: LocalizationDecision | None = None
        if len(norm_tables) == 1:
            loc = localize_candidate_files(
                query,
                schema=primary_schema,
                format_name=primary_ref.format,
                iceberg_state=ice_state,
                delta_state=delta_state,
                parquet_files=[Path(k) for k in phys_ctxs] if primary_ref.format == "parquet" else None,
                parquet_audits={Path(k): v for k, v in audits.items()} if primary_ref.format == "parquet" else None,
            )

        # Evaluate expected query output (short-circuit directly with primary_composed_ms on pure ScanNode!)
        exp_eval = None
        if primary_composed_ms is None:
            eff_nan = nan_policy or adapters[0].capabilities.nan_policy
            exp_eval = evaluate_query(
                query,
                loaded_tables,
                nan_policy=eff_nan,
                canonical_mode=canonical_mode,
                max_rows_budget=max_rows_budget,
                timeout_s=timeout_s,
            )
            if exp_eval.verdict is not Verdict.VERIFIED_WITHIN_SCOPE or exp_eval.schema is None:
                _, py_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                rss_peak = max(rss0, psutil.Process().memory_info().rss / (1024.0 * 1024.0))
                rep = EpistemicReport(
                    verdict=exp_eval.verdict,
                    scope=ScopeDescriptor(
                        primary_ref.format,
                        None,
                        primary_ref.snapshot_id or primary_ref.version,
                        None,
                        eff_nan,
                        canonical_mode.value,
                    ),
                    detail=f"Reference evaluation returned {exp_eval.verdict.value}: {exp_eval.detail}",
                    metrics=ExecutionMetrics(
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        python_peak_kib=py_peak / 1024.0,
                        process_peak_rss_mib=rss_peak,
                        files_scanned=total_scanned,
                        files_reused=total_reused,
                    ),
                )
                return SelectiveVerificationSummary(rep, 2, tuple(risks), loc, {}, total_reused, total_scanned)

        # Execute & verify each adapter cleanly (checking `Ev_eng` when Tier 0 cache allowed & zero critical risks)
        engine_outcomes: dict[str, EpistemicReport] = {}
        verdicts: list[Verdict] = []
        first_witness: dict[str, Any] | None = None
        first_failure_detail = ""
        rows_compared_tot = 0

        for adapter in adapters:
            caps = adapter.capabilities
            eff_nan = nan_policy or caps.nan_policy

            # Re-evaluate reference if an engine uses a different NaN policy than the first adapter
            cur_exp_ms = primary_composed_ms
            cur_exp_eval = exp_eval
            if cur_exp_ms is None and cur_exp_eval is not None and len(adapters) > 1 and eff_nan != adapters[0].capabilities.nan_policy:
                cur_exp_eval = evaluate_query(
                    query,
                    loaded_tables,
                    nan_policy=eff_nan,
                    canonical_mode=canonical_mode,
                    max_rows_budget=max_rows_budget,
                    timeout_s=timeout_s,
                )

            eng_ctx = build_engine_context(
                engine_name=caps.engine_name,
                engine_version=caps.engine_version,
                format_name=primary_ref.format,
                format_version=(
                    ice_state.format_version
                    if ice_state is not None
                    else (delta_state.version if delta_state is not None else 1)
                ),
                logical_schema=primary_schema,
                query=query,
                physical_contexts=phys_ctxs,
                nan_policy=eff_nan,
                canonical_mode=canonical_mode,
            )

            # Tier 0A: Ev_eng cache hit only if allowed AND no HIGH/CRITICAL risk forced re-verify
            cached_eng = (
                store.get_eng(eng_ctx.context_key)
                if (allow_tier0_eng_cache and max_risk_tier == 0 and not store.strict_exact)
                else None
            )
            if cached_eng is not None and cached_eng.verdict is Verdict.VERIFIED_WITHIN_SCOPE:
                tier_used = 0
                rep_e = EpistemicReport(
                    verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                    scope=ScopeDescriptor(primary_ref.format, None, primary_ref.snapshot_id or primary_ref.version, None, eff_nan, canonical_mode.value),
                    assumptions=("Ev_eng Ctx^eng_t cache hit under SHA-256 SPR",),
                    detail=f"Tier 0A Ev_eng cache hit ({cached_eng.row_count} rows)",
                    metrics=ExecutionMetrics(rows_compared=cached_eng.row_count, files_reused=len(phys_ctxs)),
                )
                engine_outcomes[caps.engine_name] = rep_e
                verdicts.append(Verdict.VERIFIED_WITHIN_SCOPE)
                continue

            exec_res = adapter.execute(
                query,
                norm_tables,
                timeout_s=timeout_s,
                max_rows=max_rows_budget,
                max_memory_mib=max_memory_mib,
                capture_plan=capture_plan,
            )
            if exec_res.verdict is not Verdict.VERIFIED_WITHIN_SCOPE or exec_res.table is None:
                v_e = exec_res.verdict
                verdicts.append(v_e)
                rep_e = EpistemicReport(
                    verdict=v_e,
                    scope=ScopeDescriptor(primary_ref.format, None, primary_ref.snapshot_id or primary_ref.version, exec_res.translated_query, eff_nan, canonical_mode.value),
                    witness={"kind": exec_res.error_kind or "engine_error", "engine": caps.engine_name, "detail": exec_res.detail},
                    detail=f"{caps.engine_name}: {exec_res.detail}",
                    metrics=ExecutionMetrics(elapsed_ms=exec_res.elapsed_ms),
                )
                engine_outcomes[caps.engine_name] = rep_e
                if v_e is Verdict.INCORRECT and first_witness is None:
                    first_witness = rep_e.witness
                    first_failure_detail = rep_e.detail
                elif not first_failure_detail:
                    first_failure_detail = rep_e.detail
                continue

            pol = ComparisonPolicy(
                canonical_mode=canonical_mode,
                nan_policy=eff_nan,
                allow_iceberg_timestamptz_utc_alias=(primary_ref.format == "iceberg"),
                allow_decimal_widening=_has_agg_node(query),
                max_rows_budget=max_rows_budget,
            )

            if cur_exp_ms is not None:
                cmp_res = compare_outputs(exec_res.table, primary_schema, cur_exp_ms, policy=pol)
            else:
                assert cur_exp_eval is not None and cur_exp_eval.schema is not None
                if cur_exp_eval.sort_keys:
                    cmp_res = compare_ordered_outputs(
                        exec_res.table,
                        cur_exp_eval.schema,
                        cur_exp_eval.rows,
                        cur_exp_eval.sort_keys,
                        nan_policy=eff_nan,
                        canonical_mode=canonical_mode,
                        limit=cur_exp_eval.limit,
                        offset=cur_exp_eval.offset,
                        policy=pol,
                    )
                else:
                    cmp_res = compare_outputs(exec_res.table, cur_exp_eval.schema, cur_exp_eval.rows, policy=pol)

            rows_compared_tot += cmp_res.actual_rows
            verdicts.append(cmp_res.verdict)
            if cmp_res.verdict is Verdict.VERIFIED_WITHIN_SCOPE and allow_tier0_eng_cache:
                store.put_eng(
                    EngineSliceEvidence(
                        ctx_eng_key=eng_ctx.context_key,
                        engine_name=caps.engine_name,
                        engine_version=caps.engine_version,
                        query_digest=eng_ctx.query_digest,
                        verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                        row_count=cmp_res.actual_rows,
                        output_digest=sha256_json({"rows": cmp_res.actual_rows, "ctx": eng_ctx.context_key}),
                        plan_digest=sha256_json(exec_res.plan_text) if exec_res.plan_text else None,
                    )
                )

            wit_out = cmp_res.witness
            if wit_out is not None:
                wit_out = {**wit_out, "engine": caps.engine_name, "engine_version": caps.engine_version, "plan": exec_res.plan_text}
            rep_e = EpistemicReport(
                verdict=cmp_res.verdict,
                scope=ScopeDescriptor(primary_ref.format, None, primary_ref.snapshot_id or primary_ref.version, exec_res.translated_query, eff_nan, canonical_mode.value),
                assumptions=(
                    ("exact_external_sort_zero_hash",)
                    if store.strict_exact
                    else ("SHA-256 second-preimage resistance on Ev_ref/Ev_eng keys",)
                ),
                witness=wit_out,
                detail=f"{caps.engine_name}: {cmp_res.detail}",
                metrics=ExecutionMetrics(elapsed_ms=exec_res.elapsed_ms, rows_compared=cmp_res.actual_rows),
            )
            engine_outcomes[caps.engine_name] = rep_e
            if cmp_res.verdict is Verdict.INCORRECT and first_witness is None:
                first_witness = wit_out
                first_failure_detail = rep_e.detail
            elif cmp_res.verdict is not Verdict.VERIFIED_WITHIN_SCOPE and not first_failure_detail:
                first_failure_detail = rep_e.detail

        if primary_composed_ms is not None:
            primary_composed_ms.close()

        agg_v = aggregate_verdicts(verdicts)
        _, py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_peak = max(rss0, psutil.Process().memory_info().rss / (1024.0 * 1024.0))

        eff_tier = 0 if (total_reused > 0 and max_risk_tier == 0) else (1 if max_risk_tier == 1 else tier_used)
        if total_reused > 0 and max_risk_tier > 0:
            eff_tier = max_risk_tier  # Note: reused Ev_ref slices still accelerated ground-truth reconstruction!

        summary_detail = (
            first_failure_detail
            if agg_v is not Verdict.VERIFIED_WITHIN_SCOPE
            else f"Tier {eff_tier} verified ({len(engine_outcomes)} engine(s), {total_reused} slice(s) reused, {total_scanned} decoded)"
        )
        final_report = EpistemicReport(
            verdict=agg_v,
            scope=ScopeDescriptor(
                primary_ref.format,
                None,
                primary_ref.snapshot_id or primary_ref.version,
                None,
                nan_policy or adapters[0].capabilities.nan_policy,
                canonical_mode.value,
                evaluated_files=total_scanned,
                total_files=len(phys_ctxs),
                details={"risk_rules": [r.rule_id for r in risks]},
            ),
            assumptions=(
                ("exact_external_sort_zero_hash",)
                if store.strict_exact
                else ("SHA-256 second-preimage resistance on Ev_ref/Ev_eng keys",)
            ),
            witness=first_witness,
            detail=summary_detail,
            metrics=ExecutionMetrics(
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                python_peak_kib=py_peak / 1024.0,
                process_peak_rss_mib=rss_peak,
                rows_compared=rows_compared_tot,
                files_scanned=total_scanned,
                files_reused=total_reused,
            ),
        )
        return SelectiveVerificationSummary(
            report=final_report,
            tier_used=eff_tier,
            risk_findings=tuple(risks),
            localization=loc,
            engine_outcomes=engine_outcomes,
            files_reused=total_reused,
            files_scanned=total_scanned,
        )
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        if owns_store:
            store.close()
