"""Proto B: Stateful table-history verification with an independent Python semantic reference oracle."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable

import pyarrow as pa
from pyiceberg.table import Table as IcebergTable

from .common import (
    EngineOutcome,
    FieldContract,
    NaNPolicy,
    Verdict,
    aggregate_verdicts,
    canonicalize_value,
    compare_arrow_to_reference,
    measure_execution,
    reference_rows_to_multiset,
)
from .engines import FilterPredicate, query_delta_engine, query_iceberg_engine, query_parquet_engine


@dataclass(frozen=True, slots=True)
class ReferenceColumn:
    """Logical column tracked by immutable field_id inside the independent semantic oracle."""

    field_id: int
    name: str
    arrow_type: pa.DataType
    nullable: bool = True
    initial_default: Any = None


@dataclass(slots=True)
class _OracleRow:
    """Internal row storing field_id -> Python scalar/container plus lineage coordinates."""

    values_by_fid: dict[int, Any]
    file_tag: str
    pos: int
    seq_num: int


@dataclass(frozen=True, slots=True)
class ReferenceSnapshot:
    """Immutable materialized reference state captured at a logical commit version/snapshot ID."""

    snapshot_id: int | str
    schema: tuple[ReferenceColumn, ...]
    rows: tuple[_OracleRow, ...]
    partition_spec: tuple[str, ...] = ()


def _eval_scalar_predicate(val: Any, op: str, target: Any, nan_policy: NaNPolicy) -> bool:
    if op == "is_null":
        return val is None
    if op == "is_not_null":
        return val is not None
    if val is None or target is None:
        return False
    val_is_nan = isinstance(val, float) and math.isnan(val)
    tgt_is_nan = isinstance(target, float) and math.isnan(target)
    if val_is_nan or tgt_is_nan:
        if nan_policy is NaNPolicy.IEEE_754:
            return op == "!="
        # TOTAL_ORDER: NaN is the maximum element (NaN == NaN, finite < NaN)
        if val_is_nan and tgt_is_nan:
            return op in ("==", ">=", "<=")
        if val_is_nan:
            return op in (">", ">=", "!=")
        return op in ("<", "<=", "!=")
    if op == ">":
        return bool(val > target)
    if op == ">=":
        return bool(val >= target)
    if op == "<":
        return bool(val < target)
    if op == "<=":
        return bool(val <= target)
    if op == "==":
        return bool(val == target)
    if op == "!=":
        return bool(val != target)
    raise ValueError(f"Unsupported predicate operator: {op}")


class ReferenceTableState:
    """Independent Python semantic state machine for Iceberg/Delta table histories.

    Tracks logical columns by immutable `field_id` rather than column name so renames,
    drops, and same-name column reuse cannot resurrect stale data. Evaluates copy-on-write
    deletes, position deletes (data_seq <= del_seq), equality deletes (data_seq < del_seq),
    type widening, partition evolution, and snapshot rollbacks independently of any SQL/Arrow engine.
    """

    def __init__(self, columns: list[ReferenceColumn]) -> None:
        self._columns_by_fid: dict[int, ReferenceColumn] = {c.field_id: c for c in columns}
        self._active_fids: list[int] = [c.field_id for c in columns]
        self._next_fid: int = max((c.field_id for c in columns), default=0) + 1
        self._rows: list[_OracleRow] = []
        self._seq_counter: int = 0
        self._partition_spec: tuple[str, ...] = ()
        self.snapshots: dict[int | str, ReferenceSnapshot] = {}

    def _fid_for_name(self, name: str) -> int:
        for fid in self._active_fids:
            if self._columns_by_fid[fid].name == name:
                return fid
        raise KeyError(f"Active column {name!r} not found")

    def insert(
        self,
        rows: list[dict[str, Any]],
        *,
        file_tag: str = "mem",
        seq_num: int | None = None,
    ) -> int:
        self._seq_counter += 1
        effective_seq = self._seq_counter if seq_num is None else seq_num
        active_cols = [self._columns_by_fid[fid] for fid in self._active_fids]
        for pos, row in enumerate(rows):
            mapped: dict[int, Any] = {}
            for col in active_cols:
                mapped[col.field_id] = row.get(col.name, col.initial_default)
            self._rows.append(_OracleRow(values_by_fid=mapped, file_tag=file_tag, pos=pos, seq_num=effective_seq))
        return effective_seq

    def rename_column(self, old_name: str, new_name: str) -> None:
        fid = self._fid_for_name(old_name)
        col = self._columns_by_fid[fid]
        self._columns_by_fid[fid] = ReferenceColumn(
            field_id=col.field_id,
            name=new_name,
            arrow_type=col.arrow_type,
            nullable=col.nullable,
            initial_default=col.initial_default,
        )

    def drop_column(self, name: str) -> int:
        fid = self._fid_for_name(name)
        self._active_fids = [f for f in self._active_fids if f != fid]
        return fid

    def add_column(
        self,
        name: str,
        arrow_type: pa.DataType,
        *,
        field_id: int | None = None,
        nullable: bool = True,
        initial_default: Any = None,
    ) -> int:
        if any(self._columns_by_fid[f].name == name for f in self._active_fids):
            raise ValueError(f"Column {name!r} already exists in active schema")
        fid = field_id if field_id is not None else self._next_fid
        self._next_fid = max(self._next_fid, fid + 1)
        self._columns_by_fid[fid] = ReferenceColumn(
            field_id=fid,
            name=name,
            arrow_type=arrow_type,
            nullable=nullable,
            initial_default=initial_default,
        )
        self._active_fids.append(fid)
        return fid

    def widen_type(self, name: str, new_arrow_type: pa.DataType) -> None:
        fid = self._fid_for_name(name)
        col = self._columns_by_fid[fid]
        self._columns_by_fid[fid] = ReferenceColumn(
            field_id=col.field_id,
            name=col.name,
            arrow_type=new_arrow_type,
            nullable=col.nullable,
            initial_default=col.initial_default,
        )

    def evolve_partition(self, partition_fields: tuple[str, ...]) -> None:
        self._partition_spec = partition_fields

    def delete_where(self, predicate_fn: Callable[[dict[str, Any]], bool]) -> int:
        active_cols = [self._columns_by_fid[fid] for fid in self._active_fids]
        kept: list[_OracleRow] = []
        removed = 0
        for row in self._rows:
            view = {col.name: row.values_by_fid.get(col.field_id, col.initial_default) for col in active_cols}
            if predicate_fn(view):
                removed += 1
            else:
                kept.append(row)
        self._rows = kept
        return removed

    def apply_position_delete(self, deleted_positions: set[tuple[str, int]], delete_seq: int | None = None) -> int:
        """Iceberg v2 position deletes apply to rows with data_seq <= delete_seq."""
        self._seq_counter += 1
        eff_seq = self._seq_counter if delete_seq is None else delete_seq
        kept: list[_OracleRow] = []
        removed = 0
        for row in self._rows:
            if row.seq_num <= eff_seq and (row.file_tag, row.pos) in deleted_positions:
                removed += 1
            else:
                kept.append(row)
        self._rows = kept
        return removed

    def apply_equality_delete(
        self,
        equality_field_ids: list[int],
        delete_keys: list[tuple[Any, ...]],
        delete_seq: int | None = None,
    ) -> int:
        """Iceberg v2 equality deletes apply strictly to older rows: data_seq < delete_seq.

        Uses canonicalized typed equality so NULL == NULL and NaN == NaN match deterministically.
        """
        self._seq_counter += 1
        eff_seq = self._seq_counter if delete_seq is None else delete_seq
        canonical_keys = {tuple(canonicalize_value(v) for v in tup) for tup in delete_keys}
        kept: list[_OracleRow] = []
        removed = 0
        for row in self._rows:
            if row.seq_num < eff_seq:
                row_key = tuple(
                    canonicalize_value(
                        row.values_by_fid.get(fid, self._columns_by_fid[fid].initial_default)
                    )
                    for fid in equality_field_ids
                )
                if row_key in canonical_keys:
                    removed += 1
                    continue
            kept.append(row)
        self._rows = kept
        return removed

    def commit_snapshot(self, snapshot_id: int | str) -> ReferenceSnapshot:
        schema = tuple(self._columns_by_fid[fid] for fid in self._active_fids)
        snap = ReferenceSnapshot(
            snapshot_id=snapshot_id,
            schema=schema,
            rows=tuple(deepcopy(self._rows)),
            partition_spec=self._partition_spec,
        )
        self.snapshots[snapshot_id] = snap
        return snap

    def restore_snapshot(self, target_snapshot_id: int | str, new_snapshot_id: int | str) -> ReferenceSnapshot:
        target = self.snapshots[target_snapshot_id]
        self._active_fids = [c.field_id for c in target.schema]
        for col in target.schema:
            self._columns_by_fid[col.field_id] = col
        self._rows = list(deepcopy(target.rows))
        self._partition_spec = target.partition_spec
        return self.commit_snapshot(new_snapshot_id)

    def _project_rows(
        self,
        snapshot_id: int | str,
        *,
        file_tags: set[str] | None = None,
        predicate: FilterPredicate | None = None,
        nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
        columns: list[str] | None = None,
    ) -> tuple[list[FieldContract], Counter[tuple[Any, ...]]]:
        snap = self.snapshots[snapshot_id]
        cols_by_name = {c.name: c for c in snap.schema}
        selected_cols = [cols_by_name[name] for name in columns] if columns is not None else list(snap.schema)
        schema_contracts = [
            FieldContract(c.name, c.arrow_type, nullable=c.nullable, field_id=c.field_id)
            for c in selected_cols
        ]
        projected_rows: list[dict[str, Any]] = []
        for row in snap.rows:
            if file_tags is not None and row.file_tag not in file_tags:
                continue
            full_view = {
                col.name: row.values_by_fid.get(col.field_id, col.initial_default)
                for col in snap.schema
            }
            if predicate is not None and not _eval_scalar_predicate(
                full_view.get(predicate.column), predicate.op, predicate.value, nan_policy
            ):
                continue
            projected_rows.append({col.name: full_view[col.name] for col in selected_cols})
        return schema_contracts, reference_rows_to_multiset(projected_rows, [c.name for c in selected_cols])

    def expected_for_snapshot(
        self,
        snapshot_id: int | str,
        *,
        predicate: FilterPredicate | None = None,
        nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
        columns: list[str] | None = None,
    ) -> tuple[list[FieldContract], Counter[tuple[Any, ...]]]:
        return self._project_rows(snapshot_id, predicate=predicate, nan_policy=nan_policy, columns=columns)

    def expected_for_file_tags(
        self,
        snapshot_id: int | str,
        file_tags: set[str],
        *,
        predicate: FilterPredicate | None = None,
        nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
        columns: list[str] | None = None,
    ) -> tuple[list[FieldContract], Counter[tuple[Any, ...]]]:
        """Compute expected schema and multiset restricted to specific physical file_tags."""
        return self._project_rows(
            snapshot_id, file_tags=file_tags, predicate=predicate, nan_policy=nan_policy, columns=columns
        )


def verify_iceberg_engines_full(
    table: IcebergTable,
    oracle: ReferenceTableState,
    snapshot_ids: list[int],
    *,
    engines: tuple[str, ...] = ("pyiceberg", "polars", "duckdb"),
    predicate: FilterPredicate | None = None,
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
    allow_tz_utc_normalization: bool = True,
) -> tuple[Verdict, str, list[EngineOutcome], float, float, float]:
    """Proto B full re-verification: scans every snapshot from scratch against ReferenceTableState."""
    outcomes: list[EngineOutcome] = []

    def _run() -> tuple[Verdict, str]:
        all_verdicts: list[Verdict] = []
        failure_details: list[str] = []
        for snap_id in snapshot_ids:
            exp_schema, exp_multiset = oracle.expected_for_snapshot(
                snap_id,
                predicate=predicate,
                nan_policy=nan_policy,
            )
            for eng in engines:
                res = query_iceberg_engine(eng, table, snapshot_id=snap_id, predicate=predicate)
                if res.status is not Verdict.VERIFIED_WITHIN_SCOPE or res.table is None:
                    all_verdicts.append(res.status)
                    failure_details.append(f"snap={snap_id} {eng}: {res.status.value} ({res.detail})")
                    outcomes.append(EngineOutcome(engine=f"{eng}@snap={snap_id}", verdict=res.status, detail=res.detail))
                    continue
                verdict, detail = compare_arrow_to_reference(
                    res.table,
                    exp_schema,
                    exp_multiset,
                    allow_tz_utc_normalization=allow_tz_utc_normalization,
                )
                all_verdicts.append(verdict)
                if verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
                    failure_details.append(f"snap={snap_id} {eng}: {detail}")
                outcomes.append(
                    EngineOutcome(
                        engine=f"{eng}@snap={snap_id}",
                        verdict=verdict,
                        detail=detail,
                        row_count=res.table.num_rows,
                    )
                )
        final_v = aggregate_verdicts(all_verdicts)
        summary = "; ".join(failure_details[:3]) if failure_details else f"all {len(outcomes)} snapshot-engine checks verified"
        return final_v, summary

    (verdict, detail), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, outcomes, elapsed_ms, peak_mib, py_kib


def verify_delta_engines_full(
    delta_path: Path,
    oracle: ReferenceTableState,
    versions: list[int],
    *,
    engines: tuple[str, ...] = ("deltalake_datafusion", "deltalake_pyarrow", "duckdb", "polars"),
    predicate: FilterPredicate | None = None,
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
) -> tuple[Verdict, str, list[EngineOutcome], float, float, float]:
    """Proto B full re-verification on Delta Lake history against ReferenceTableState."""
    outcomes: list[EngineOutcome] = []

    def _run() -> tuple[Verdict, str]:
        all_verdicts: list[Verdict] = []
        failure_details: list[str] = []
        for ver in versions:
            exp_schema, exp_multiset = oracle.expected_for_snapshot(
                ver,
                predicate=predicate,
                nan_policy=nan_policy,
            )
            for eng in engines:
                res = query_delta_engine(eng, delta_path, version=ver, predicate=predicate)
                if res.status is not Verdict.VERIFIED_WITHIN_SCOPE or res.table is None:
                    all_verdicts.append(res.status)
                    failure_details.append(f"ver={ver} {eng}: {res.status.value} ({res.detail})")
                    outcomes.append(EngineOutcome(engine=f"{eng}@v{ver}", verdict=res.status, detail=res.detail))
                    continue
                verdict, detail = compare_arrow_to_reference(res.table, exp_schema, exp_multiset)
                all_verdicts.append(verdict)
                if verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
                    failure_details.append(f"ver={ver} {eng}: {detail}")
                outcomes.append(
                    EngineOutcome(
                        engine=f"{eng}@v{ver}",
                        verdict=verdict,
                        detail=detail,
                        row_count=res.table.num_rows,
                    )
                )
        final_v = aggregate_verdicts(all_verdicts)
        summary = "; ".join(failure_details[:3]) if failure_details else f"all {len(outcomes)} version-engine checks verified"
        return final_v, summary

    (verdict, detail), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, outcomes, elapsed_ms, peak_mib, py_kib


def verify_parquet_engines_against_reference(
    parquet_path: Path,
    oracle: ReferenceTableState,
    snapshot_id: int | str,
    *,
    engines: tuple[str, ...] = ("pyarrow", "duckdb", "polars", "datafusion"),
    predicate: FilterPredicate | None = None,
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
    allow_tz_utc_normalization: bool = True,
) -> tuple[Verdict, str, list[EngineOutcome], float, float, float]:
    """Proto B verification of a Parquet dataset/query against ReferenceTableState."""
    outcomes: list[EngineOutcome] = []

    def _run() -> tuple[Verdict, str]:
        exp_schema, exp_multiset = oracle.expected_for_snapshot(
            snapshot_id,
            predicate=predicate,
            nan_policy=nan_policy,
        )
        all_verdicts: list[Verdict] = []
        failure_details: list[str] = []
        for eng in engines:
            res = query_parquet_engine(eng, parquet_path, predicate=predicate)
            if res.status is not Verdict.VERIFIED_WITHIN_SCOPE or res.table is None:
                all_verdicts.append(res.status)
                failure_details.append(f"{eng}: {res.status.value} ({res.detail})")
                outcomes.append(EngineOutcome(engine=eng, verdict=res.status, detail=res.detail))
                continue
            verdict, detail = compare_arrow_to_reference(
                res.table,
                exp_schema,
                exp_multiset,
                allow_tz_utc_normalization=allow_tz_utc_normalization,
            )
            all_verdicts.append(verdict)
            if verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
                failure_details.append(f"{eng}: {detail}")
            outcomes.append(EngineOutcome(engine=eng, verdict=verdict, detail=detail, row_count=res.table.num_rows))
        final_v = aggregate_verdicts(all_verdicts)
        summary = "; ".join(failure_details[:3]) if failure_details else f"all {len(outcomes)} engine checks verified"
        return final_v, summary

    (verdict, detail), elapsed_ms, py_kib, _, peak_mib = measure_execution(_run)
    return verdict, detail, outcomes, elapsed_ms, peak_mib, py_kib
