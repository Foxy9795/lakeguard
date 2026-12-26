"""Proto C: Metadata-aware incremental selective verification and query-plan risk guard."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import deltalake as dl
import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.manifest import DataFile, DataFileContent, ManifestContent
from pyiceberg.table import Table as IcebergTable

from .common import (
    EngineOutcome,
    FieldContract,
    NaNPolicy,
    Verdict,
    aggregate_verdicts,
    arrow_table_to_multiset,
    compare_arrow_to_reference,
    measure_execution,
)
from .engines import FilterPredicate, query_delta_engine, query_iceberg_engine, query_parquet_engine
from .proto_b_stateful import (
    ReferenceTableState,
    verify_delta_engines_full,
    verify_iceberg_engines_full,
)


@dataclass(frozen=True, slots=True)
class RiskFinding:
    """Single risk localization finding raised by QueryPlanRiskGuard."""

    rule_id: str
    severity: str
    reason: str
    affected_files: tuple[str, ...]
    requires_tier: int  # 1 = localized verification, 2 = full scoped fallback


@dataclass(frozen=True, slots=True)
class VerifiedSliceEvidence:
    """Content-addressed verification record cached for an immutable data slice."""

    evidence_key: str
    file_path: str
    row_count: int
    multiset_digest: str
    engines_verified: tuple[str, ...]
    verdict: Verdict


class IncrementalEvidenceStore:
    """In-memory content-addressed evidence store keyed by data + dependency hashes."""

    def __init__(self) -> None:
        self._store: dict[str, VerifiedSliceEvidence] = {}
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: str) -> VerifiedSliceEvidence | None:
        hit = self._store.get(key)
        if hit is not None:
            self.hits += 1
        else:
            self.misses += 1
        return hit

    def put(self, evidence: VerifiedSliceEvidence) -> None:
        self._store[evidence.evidence_key] = evidence

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._store)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _multiset_digest(multiset: Counter[tuple[Any, ...]]) -> str:
    ordered = sorted((repr(k), v) for k, v in multiset.items())
    return _sha256_json(ordered)


def _normalize_local_path(uri_or_path: str) -> Path:
    if uri_or_path.startswith("file:///"):
        stripped = uri_or_path[len("file:///") :]
        return Path(stripped)
    if uri_or_path.startswith("file://"):
        return Path(uri_or_path[len("file://") :])
    return Path(uri_or_path)


def _inspect_parquet_risks(
    parquet_paths: list[Path],
    predicate: FilterPredicate | None,
    *,
    nan_counts_by_col_id: dict[int, int] | None = None,
    iceberg_col_id_by_name: dict[str, int] | None = None,
    strict_tz_names: bool = False,
) -> list[RiskFinding]:
    """Inspect Parquet footer stats and schema for pushdown/TZ/bounds hazards."""
    findings: list[RiskFinding] = []
    nan_risk_files: list[str] = []
    null_omit_files: list[str] = []
    inexact_bound_files: list[str] = []
    tz_files: list[str] = []

    for pf in parquet_paths:
        if not pf.exists():
            continue
        pq_meta = pq.read_metadata(pf)
        arrow_schema = pq.read_schema(pf)

        for field in arrow_schema:
            if pa.types.is_timestamp(field.type) and field.type.tz is not None:
                if strict_tz_names or field.type.tz not in ("UTC", "Etc/UTC"):
                    tz_files.append(pf.name)
                    break

        if predicate is not None and predicate.column in arrow_schema.names:
            col_idx = arrow_schema.get_field_index(predicate.column)
            col_type = arrow_schema.field(col_idx).type
            for rg_idx in range(pq_meta.num_row_groups):
                stats = pq_meta.row_group(rg_idx).column(col_idx).statistics
                if stats is None:
                    if predicate.op in ("is_null", "is_not_null"):
                        null_omit_files.append(pf.name)
                    continue
                if predicate.op in ("is_null", "is_not_null") and not stats.has_null_count:
                    null_omit_files.append(pf.name)
                if pa.types.is_floating(col_type) and predicate.op in (">", ">=", "<", "<=", "==", "!="):
                    # Parquet footers omit NaN counts; Iceberg nan_value_counts may exist or be omitted
                    col_id = iceberg_col_id_by_name.get(predicate.column) if iceberg_col_id_by_name else None
                    known_zero_nan = (
                        nan_counts_by_col_id is not None
                        and col_id is not None
                        and nan_counts_by_col_id.get(col_id) == 0
                    )
                    if stats.has_min_max and not known_zero_nan:
                        nan_risk_files.append(pf.name)
                if (pa.types.is_string(col_type) or pa.types.is_binary(col_type)) and stats.has_min_max:
                    if stats.min == stats.max and not hasattr(stats, "is_min_value_exact"):
                        inexact_bound_files.append(pf.name)

    if nan_risk_files:
        findings.append(
            RiskFinding(
                rule_id="R_NAN_PUSHDOWN",
                severity="HIGH",
                reason="Float/double comparison predicate with Parquet min/max stats lacking nan_count==0 guarantee",
                affected_files=tuple(sorted(set(nan_risk_files))),
                requires_tier=1,
            )
        )
    if null_omit_files:
        findings.append(
            RiskFinding(
                rule_id="R_NULL_COUNT_OMIT",
                severity="HIGH",
                reason="Null predicate over Parquet column chunk missing null_count statistics",
                affected_files=tuple(sorted(set(null_omit_files))),
                requires_tier=1,
            )
        )
    if inexact_bound_files:
        findings.append(
            RiskFinding(
                rule_id="R_INEXACT_BOUNDS",
                severity="MEDIUM",
                reason="String/binary min==max stats without is_min/max_value_exact proof forbids constant-folding/pruning",
                affected_files=tuple(sorted(set(inexact_bound_files))),
                requires_tier=1,
            )
        )
    if tz_files:
        findings.append(
            RiskFinding(
                rule_id="R_TIMESTAMP_TZ",
                severity="MEDIUM",
                reason="Timestamp with non-UTC named timezone risks zone-metadata loss across engines",
                affected_files=tuple(sorted(set(tz_files))),
                requires_tier=1,
            )
        )
    return findings


def analyze_parquet_risks(
    parquet_path: Path,
    predicate: FilterPredicate | None = None,
    *,
    strict_tz_names: bool = False,
) -> list[RiskFinding]:
    """Public query-plan risk guard entrypoint for Parquet files."""
    files = sorted(parquet_path.rglob("*.parquet")) if parquet_path.is_dir() else [parquet_path]
    return _inspect_parquet_risks(files, predicate, strict_tz_names=strict_tz_names)


def verify_parquet_selective(
    parquet_path: Path,
    oracle: ReferenceTableState,
    snapshot_id: int | str,
    *,
    evidence_store: IncrementalEvidenceStore | None = None,
    engines: tuple[str, ...] = ("pyarrow", "duckdb", "polars", "datafusion"),
    predicate: FilterPredicate | None = None,
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
    allow_tz_utc_normalization: bool = True,
    strict_tz_names: bool = False,
    max_rows_budget: int | None = None,
) -> tuple[Verdict, str, list[EngineOutcome], float, float, float, dict[str, Any]]:
    """Verify a Parquet query/dataset using Proto C's QueryPlanRiskGuard + EvidenceStore."""
    store = evidence_store if evidence_store is not None else IncrementalEvidenceStore()
    outcomes: list[EngineOutcome] = []

    def _run() -> tuple[Verdict, str, dict[str, Any]]:
        files = sorted(parquet_path.rglob("*.parquet")) if parquet_path.is_dir() else [parquet_path]
        risks = _inspect_parquet_risks(files, predicate, strict_tz_names=strict_tz_names)
        risk_ids = [r.rule_id for r in risks]

        if max_rows_budget is not None:
            total_rows = sum(pq.read_metadata(f).num_rows for f in files)
            if total_rows > max_rows_budget:
                return (
                    Verdict.INCONCLUSIVE,
                    f"row budget exceeded ({total_rows} > {max_rows_budget})",
                    {"risk_flags": risk_ids, "tier": 2, "cache_hits": 0, "cache_misses": 0},
                )

        dep_digest = _sha256_json(
            {
                "files": [(str(f), _sha256_file(f)) for f in files],
                "predicate": repr(predicate),
                "nan_policy": nan_policy.value,
                "engines": engines,
                "allow_tz_utc_normalization": allow_tz_utc_normalization,
            }
        )

        # If no risk flags were raised and cache has a verified entry, reuse evidence (Tier 0)
        if not risks:
            cached = store.get(dep_digest)
            if cached is not None and cached.verdict is Verdict.VERIFIED_WITHIN_SCOPE:
                return (
                    Verdict.VERIFIED_WITHIN_SCOPE,
                    f"Tier 0 cache hit ({cached.row_count} rows)",
                    {"risk_flags": [], "tier": 0, "cache_hits": store.hits, "cache_misses": store.misses},
                )
        else:
            store.misses += 1

        # Tier 1 / fresh execution with engine optimizers enabled so bugs are exposed
        exp_schema, exp_multiset = oracle.expected_for_snapshot(
            snapshot_id, predicate=predicate, nan_policy=nan_policy
        )
        all_verdicts: list[Verdict] = []
        failures: list[str] = []
        for eng in engines:
            res = query_parquet_engine(eng, parquet_path, predicate=predicate)
            if res.status is not Verdict.VERIFIED_WITHIN_SCOPE or res.table is None:
                all_verdicts.append(res.status)
                failures.append(f"{eng}: {res.status.value} ({res.detail})")
                outcomes.append(EngineOutcome(engine=eng, verdict=res.status, detail=res.detail))
                continue
            v, detail = compare_arrow_to_reference(
                res.table,
                exp_schema,
                exp_multiset,
                allow_tz_utc_normalization=allow_tz_utc_normalization,
            )
            all_verdicts.append(v)
            if v is not Verdict.VERIFIED_WITHIN_SCOPE:
                failures.append(f"{eng}: {detail}")
            outcomes.append(EngineOutcome(engine=eng, verdict=v, detail=detail, row_count=res.table.num_rows))

        final_v = aggregate_verdicts(all_verdicts)
        if final_v is Verdict.VERIFIED_WITHIN_SCOPE:
            store.put(
                VerifiedSliceEvidence(
                    evidence_key=dep_digest,
                    file_path=str(parquet_path),
                    row_count=sum(exp_multiset.values()),
                    multiset_digest=_multiset_digest(exp_multiset),
                    engines_verified=engines,
                    verdict=final_v,
                )
            )
        tier = 1 if risks else 0
        summary = "; ".join(failures[:3]) if failures else f"Tier {tier} verified ({len(outcomes)} engines)"
        return (
            final_v,
            summary,
            {"risk_flags": risk_ids, "tier": tier, "cache_hits": store.hits, "cache_misses": store.misses},
        )

    (verdict, detail, extra), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, outcomes, elapsed_ms, peak_mib, py_kib, extra


def _iceberg_snapshot_files(table: IcebergTable, snapshot_id: int) -> tuple[list[tuple[DataFile, int]], list[tuple[DataFile, int]]]:
    """Return (data_entries, delete_entries) with sequence numbers for a snapshot."""
    snap = table.metadata.snapshot_by_id(snapshot_id)
    if snap is None:
        raise ValueError(f"Snapshot {snapshot_id} not found in table metadata")
    data_files: list[tuple[DataFile, int]] = []
    delete_files: list[tuple[DataFile, int]] = []
    for manifest in snap.manifests(table.io):
        for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=True):
            seq = entry.sequence_number if entry.sequence_number is not None else (snap.sequence_number or 0)
            if entry.data_file.content == DataFileContent.DATA:
                data_files.append((entry.data_file, seq))
            else:
                delete_files.append((entry.data_file, seq))
    return data_files, delete_files


def _bound_deletes_for_file(
    data_file: DataFile,
    data_seq: int,
    delete_entries: list[tuple[DataFile, int]],
) -> list[tuple[DataFile, int]]:
    bound: list[tuple[DataFile, int]] = []
    for del_file, del_seq in delete_entries:
        if del_file.content == DataFileContent.POSITION_DELETES:
            if data_seq <= del_seq and del_file.spec_id == data_file.spec_id and del_file.partition == data_file.partition:
                bound.append((del_file, del_seq))
        elif del_file.content == DataFileContent.EQUALITY_DELETES:
            if data_seq < del_seq:
                bound.append((del_file, del_seq))
    return bound


def _iceberg_schema_risks(table: IcebergTable) -> list[RiskFinding]:
    findings: list[RiskFinding] = []
    schemas = table.metadata.schemas
    if len(schemas) > 1:
        findings.append(
            RiskFinding(
                rule_id="R_SCHEMA_EVOL",
                severity="HIGH",
                reason=f"Iceberg metadata records {len(schemas)} schema generations (rename/drop/reuse/widen)",
                affected_files=(),
                requires_tier=1,
            )
        )
        # Check for Decimal precision/scale widening across schema versions
        dec_sigs_by_fid: dict[int, set[tuple[int, int]]] = {}
        for sch in schemas:
            for fld in sch.fields:
                t_str = str(fld.field_type)
                if t_str.startswith("decimal("):
                    inner = t_str[len("decimal(") : -1]
                    p_str, s_str = inner.split(",")
                    dec_sigs_by_fid.setdefault(fld.field_id, set()).add((int(p_str.strip()), int(s_str.strip())))
        if any(len(sigs) > 1 for sigs in dec_sigs_by_fid.values()):
            findings.append(
                RiskFinding(
                    rule_id="R_DECIMAL_WIDENING",
                    severity="MEDIUM",
                    reason="Decimal precision/scale evolved across Iceberg schemas",
                    affected_files=(),
                    requires_tier=1,
                )
            )
    return findings


def verify_iceberg_incremental(
    table: IcebergTable,
    oracle: ReferenceTableState,
    snapshot_ids: list[int],
    *,
    file_tag_by_filename: dict[str, str] | None = None,
    evidence_store: IncrementalEvidenceStore | None = None,
    engines: tuple[str, ...] = ("pyiceberg", "polars", "duckdb"),
    predicate: FilterPredicate | None = None,
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
    allow_tz_utc_normalization: bool = True,
    max_rows_budget: int | None = None,
) -> tuple[Verdict, str, list[EngineOutcome], float, float, float, dict[str, Any]]:
    """Proto C incremental selective verification over Iceberg snapshot history.

    Reuses content-addressed evidence for immutable data files whose schema projection,
    partition spec, and bound delete-file set remain unchanged. Localizes verification to
    changed/risky files and falls back conservatively to Tier 2 on global structural risks
    or unpartitioned equality deletes.
    """
    store = evidence_store if evidence_store is not None else IncrementalEvidenceStore()
    outcomes: list[EngineOutcome] = []

    def _run() -> tuple[Verdict, str, dict[str, Any]]:
        all_verdicts: list[Verdict] = []
        failure_details: list[str] = []
        all_risk_flags: set[str] = set()
        files_scanned = 0
        files_reused = 0
        max_tier_used = 0

        schema_risks = _iceberg_schema_risks(table)
        for r in schema_risks:
            all_risk_flags.add(r.rule_id)

        schema_digest = _sha256_json(
            {
                "schema_id": table.metadata.current_schema_id,
                "fields": [(f.field_id, f.name, str(f.field_type)) for f in table.schema().fields],
                "predicate": repr(predicate),
                "nan_policy": nan_policy.value,
            }
        )
        col_id_by_name = {f.name: f.field_id for f in table.schema().fields}

        for snap_id in snapshot_ids:
            snap = table.metadata.snapshot_by_id(snap_id)
            if snap is None:
                all_verdicts.append(Verdict.INCONCLUSIVE)
                failure_details.append(f"snap={snap_id}: missing in metadata")
                continue

            data_entries, delete_entries = _iceberg_snapshot_files(table, snap_id)
            total_snap_rows = sum(df.record_count for df, _ in data_entries)
            if max_rows_budget is not None and total_snap_rows > max_rows_budget:
                all_verdicts.append(Verdict.INCONCLUSIVE)
                failure_details.append(f"snap={snap_id}: row budget exceeded ({total_snap_rows} > {max_rows_budget})")
                continue

            has_eq_deletes = any(df.content == DataFileContent.EQUALITY_DELETES for df, _ in delete_entries)
            has_pos_deletes = any(df.content == DataFileContent.POSITION_DELETES for df, _ in delete_entries)
            if has_eq_deletes or has_pos_deletes:
                all_risk_flags.add("R_DELETE_BINDING")

            # Global structural risk (equality deletes or multi-snapshot history needing cross-engine time travel)
            if has_eq_deletes:
                max_tier_used = max(max_tier_used, 2)
                store.misses += len(data_entries)
                files_scanned += len(data_entries)
                v_full, det_full, eng_out, _, _, _ = verify_iceberg_engines_full(
                    table,
                    oracle,
                    [snap_id],
                    engines=engines,
                    predicate=predicate,
                    nan_policy=nan_policy,
                    allow_tz_utc_normalization=allow_tz_utc_normalization,
                )
                all_verdicts.append(v_full)
                outcomes.extend(eng_out)
                if v_full is not Verdict.VERIFIED_WITHIN_SCOPE:
                    failure_details.append(f"snap={snap_id} Tier2: {det_full}")
                continue

            # Compute per-file content-addressed dependency keys
            uncached_files: list[tuple[DataFile, int, str, list[tuple[DataFile, int]]]] = []
            for df, seq in data_entries:
                local_path = _normalize_local_path(df.file_path)
                file_hash = _sha256_file(local_path) if local_path.exists() else df.file_path
                bound = _bound_deletes_for_file(df, seq, delete_entries)
                bound_hashes = [
                    (
                        b_df.file_path,
                        b_seq,
                        _sha256_file(_normalize_local_path(b_df.file_path))
                        if _normalize_local_path(b_df.file_path).exists()
                        else b_df.file_path,
                    )
                    for b_df, b_seq in bound
                ]
                ev_key = _sha256_json(
                    {
                        "file_path": df.file_path,
                        "file_hash": file_hash,
                        "seq": seq,
                        "spec_id": df.spec_id,
                        "partition": repr(df.partition),
                        "schema_digest": schema_digest,
                        "bound_deletes": bound_hashes,
                        "engines": engines,
                    }
                )
                # Inspect Parquet/manifest risks on this data file
                file_risks = _inspect_parquet_risks(
                    [local_path],
                    predicate,
                    nan_counts_by_col_id=df.nan_value_counts,
                    iceberg_col_id_by_name=col_id_by_name,
                )
                for fr in file_risks:
                    all_risk_flags.add(fr.rule_id)

                if local_path.exists():
                    footer_rows = pq.read_metadata(local_path).num_rows
                    if footer_rows != df.record_count:
                        all_verdicts.append(Verdict.INCORRECT)
                        failure_details.append(
                            f"snap={snap_id} manifest corruption on {local_path.name}: "
                            f"manifest record_count={df.record_count} != parquet num_rows={footer_rows}"
                        )
                        continue

                cached = store.get(ev_key)
                if cached is not None and cached.verdict is Verdict.VERIFIED_WITHIN_SCOPE:
                    files_reused += 1
                else:
                    uncached_files.append((df, seq, ev_key, bound))

            if not uncached_files:
                all_verdicts.append(Verdict.VERIFIED_WITHIN_SCOPE)
                outcomes.append(
                    EngineOutcome(
                        engine=f"cache@snap={snap_id}",
                        verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                        detail=f"reused {len(data_entries)} cached file evidence slice(s)",
                        row_count=total_snap_rows,
                    )
                )
                continue

            files_scanned += len(uncached_files)
            # Determine if localized slice verification can verify ONLY uncached files
            can_localize_by_file_tag = (
                file_tag_by_filename is not None
                and not has_pos_deletes
                and not schema_risks
                and len(snapshot_ids) == 1
                and predicate is None
            )
            if can_localize_by_file_tag and file_tag_by_filename is not None:
                # Tier 0 incremental append verification: verify newly added Parquet files + field-ID schema match
                max_tier_used = max(max_tier_used, 0)
                for df, _seq, ev_key, _bound in uncached_files:
                    local_path = _normalize_local_path(df.file_path)
                    tag = file_tag_by_filename.get(local_path.name)
                    if tag is None:
                        can_localize_by_file_tag = False
                        break
                    exp_schema, exp_multiset = oracle.expected_for_file_tags(
                        snap_id, {tag}, predicate=predicate, nan_policy=nan_policy
                    )
                    slice_verdicts: list[Verdict] = []
                    for pq_eng in ("pyarrow", "duckdb", "polars"):
                        qres = query_parquet_engine(pq_eng, local_path, predicate=predicate)
                        if qres.status is not Verdict.VERIFIED_WITHIN_SCOPE or qres.table is None:
                            slice_verdicts.append(qres.status)
                            outcomes.append(
                                EngineOutcome(engine=f"{pq_eng}@{local_path.name}", verdict=qres.status, detail=qres.detail)
                            )
                            continue
                        v_file, det_file = compare_arrow_to_reference(
                            qres.table, exp_schema, exp_multiset, allow_tz_utc_normalization=allow_tz_utc_normalization
                        )
                        slice_verdicts.append(v_file)
                        if v_file is not Verdict.VERIFIED_WITHIN_SCOPE:
                            failure_details.append(f"snap={snap_id} {pq_eng} {local_path.name}: {det_file}")
                        outcomes.append(
                            EngineOutcome(
                                engine=f"{pq_eng}@{local_path.name}",
                                verdict=v_file,
                                detail=det_file,
                                row_count=qres.table.num_rows,
                            )
                        )
                    slice_v = aggregate_verdicts(slice_verdicts)
                    all_verdicts.append(slice_v)
                    if slice_v is Verdict.VERIFIED_WITHIN_SCOPE:
                        store.put(
                            VerifiedSliceEvidence(
                                evidence_key=ev_key,
                                file_path=df.file_path,
                                row_count=df.record_count,
                                multiset_digest=_multiset_digest(exp_multiset),
                                engines_verified=("pyarrow", "duckdb", "polars"),
                                verdict=slice_v,
                            )
                        )
                if can_localize_by_file_tag:
                    continue

            # Tier 1 / Tier 2: Execute Iceberg engines directly against reference state for this snapshot.
            # If the table has a single identity partition field and all uncached files share one partition
            # value (and no caller predicate was passed), prune engine scan to that localized partition.
            tier_here = 1 if (all_risk_flags or has_pos_deletes) else 0
            max_tier_used = max(max_tier_used, tier_here)
            localized_predicate = predicate
            spec = table.spec()
            if (
                predicate is None
                and not schema_risks
                and len(spec.fields) == 1
                and str(spec.fields[0].transform) == "identity"
                and len(uncached_files) < len(data_entries)
            ):
                part_values = {df.partition[0] for df, _, _, _ in uncached_files if df.partition is not None and len(df.partition) == 1}
                if len(part_values) == 1:
                    src_col = table.schema().find_column_name(spec.fields[0].source_id)
                    if src_col is not None:
                        part_val = next(iter(part_values))
                        localized_predicate = (
                            FilterPredicate(src_col, "is_null")
                            if part_val is None
                            else FilterPredicate(src_col, "==", part_val)
                        )

            v_snap, det_snap, eng_out, _, _, _ = verify_iceberg_engines_full(
                table,
                oracle,
                [snap_id],
                engines=engines,
                predicate=localized_predicate,
                nan_policy=nan_policy,
                allow_tz_utc_normalization=allow_tz_utc_normalization,
            )
            all_verdicts.append(v_snap)
            outcomes.extend(eng_out)
            if v_snap is not Verdict.VERIFIED_WITHIN_SCOPE:
                failure_details.append(f"snap={snap_id}: {det_snap}")
            else:
                for df, _seq, ev_key, _bound in uncached_files:
                    store.put(
                        VerifiedSliceEvidence(
                            evidence_key=ev_key,
                            file_path=df.file_path,
                            row_count=df.record_count,
                            multiset_digest=f"snap:{snap_id}",
                            engines_verified=engines,
                            verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                        )
                    )

        final_v = aggregate_verdicts(all_verdicts)
        summary = (
            "; ".join(failure_details[:3])
            if failure_details
            else f"Tier {max_tier_used} verified (reused={files_reused}, scanned={files_scanned})"
        )
        return (
            final_v,
            summary,
            {
                "risk_flags": sorted(all_risk_flags),
                "tier": max_tier_used,
                "files_reused": files_reused,
                "files_scanned": files_scanned,
                "cache_hits": store.hits,
                "cache_misses": store.misses,
            },
        )

    (verdict, detail, extra), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, outcomes, elapsed_ms, peak_mib, py_kib, extra


def _inspect_delta_risks(delta_path: Path, predicate: FilterPredicate | None) -> list[RiskFinding]:
    findings: list[RiskFinding] = []
    dt = dl.DeltaTable(str(delta_path))
    proto = dt.protocol()
    config = dt.metadata().configuration
    if proto.min_reader_version >= 2 or "delta.columnMapping.mode" in config:
        findings.append(
            RiskFinding(
                rule_id="R_SCHEMA_EVOL",
                severity="HIGH",
                reason=f"Delta table uses readerVersion={proto.min_reader_version} / columnMapping={config.get('delta.columnMapping.mode')}",
                affected_files=(),
                requires_tier=1,
            )
        )
    if config.get("delta.enableDeletionVectors") == "true" or (
        proto.reader_features and "deletionVectors" in proto.reader_features
    ):
        findings.append(
            RiskFinding(
                rule_id="R_DELETE_BINDING",
                severity="HIGH",
                reason="Delta table enables deletionVectors (physical Parquet files contain logically deleted rows)",
                affected_files=(),
                requires_tier=1,
            )
        )
    # Check Parquet footers of active Delta files
    active_paths = [Path(p) for p in dt.file_uris()]
    findings.extend(_inspect_parquet_risks(active_paths, predicate))
    return findings


def verify_delta_selective(
    delta_path: Path,
    oracle: ReferenceTableState,
    versions: list[int],
    *,
    evidence_store: IncrementalEvidenceStore | None = None,
    engines: tuple[str, ...] = ("deltalake_datafusion", "deltalake_pyarrow", "duckdb", "polars"),
    predicate: FilterPredicate | None = None,
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
) -> tuple[Verdict, str, list[EngineOutcome], float, float, float, dict[str, Any]]:
    """Proto C metadata-aware Delta Lake verification with protocol/DV risk gating."""
    store = evidence_store if evidence_store is not None else IncrementalEvidenceStore()
    outcomes: list[EngineOutcome] = []

    def _run() -> tuple[Verdict, str, dict[str, Any]]:
        risks = _inspect_delta_risks(delta_path, predicate)
        risk_ids = sorted({r.rule_id for r in risks})
        dt = dl.DeltaTable(str(delta_path))
        active_uris = sorted(dt.file_uris())
        dep_digest = _sha256_json(
            {
                "versions": versions,
                "active_uris": active_uris,
                "predicate": repr(predicate),
                "engines": engines,
                "nan_policy": nan_policy.value,
            }
        )
        if not risks:
            cached = store.get(dep_digest)
            if cached is not None and cached.verdict is Verdict.VERIFIED_WITHIN_SCOPE:
                return (
                    Verdict.VERIFIED_WITHIN_SCOPE,
                    f"Tier 0 cache hit for Delta versions {versions}",
                    {"risk_flags": [], "tier": 0, "cache_hits": store.hits, "cache_misses": store.misses},
                )
        else:
            store.misses += 1

        v_full, det_full, eng_out, _, _, _ = verify_delta_engines_full(
            delta_path,
            oracle,
            versions,
            engines=engines,
            predicate=predicate,
            nan_policy=nan_policy,
        )
        outcomes.extend(eng_out)
        if v_full is Verdict.VERIFIED_WITHIN_SCOPE:
            store.put(
                VerifiedSliceEvidence(
                    evidence_key=dep_digest,
                    file_path=str(delta_path),
                    row_count=sum(o.row_count or 0 for o in eng_out[:1]),
                    multiset_digest=dep_digest,
                    engines_verified=engines,
                    verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                )
            )
        tier = 1 if risks else 0
        return (
            v_full,
            det_full,
            {"risk_flags": risk_ids, "tier": tier, "cache_hits": store.hits, "cache_misses": store.misses},
        )

    (verdict, detail, extra), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, outcomes, elapsed_ms, peak_mib, py_kib, extra
