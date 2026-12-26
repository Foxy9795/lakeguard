"""History-tracked independent semantic reference oracle (ReferenceTableState)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Callable, Iterable, Sequence

from lakeguard.core.canonical import (
    CanonicalMode,
    ExactTimestampNTZ,
    canonical_encode,
)
from lakeguard.core.multiset import TypedMultiset
from lakeguard.core.types import (
    DateType,
    DecimalType,
    FieldSpec,
    FloatType,
    IntType,
    LogicalType,
    SchemaSpec,
    StructType,
    TimestampType,
)
from lakeguard.oracle.parquet_reader import _widen_value


@dataclass(slots=True)
class OracleRow:
    """Internal reference row storing immutable field_id -> value plus physical lineage."""

    values_by_fid: dict[int, Any]
    file_tag: str
    pos: int
    seq_num: int
    spec_id: int = 0
    partition: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class ReferenceSnapshot:
    """Immutable snapshot captured at a logical commit version/snapshot ID."""

    snapshot_id: int | str
    schema: SchemaSpec
    rows: tuple[OracleRow, ...]
    partition_spec: tuple[tuple[str, str], ...] = ()
    spec_id: int = 0
    seq_num: int = 0
    parent_snapshot_id: int | str | None = None


def _build_fid_path_map(schema: SchemaSpec) -> dict[int, tuple[tuple[str, ...], LogicalType]]:
    out: dict[int, tuple[tuple[str, ...], LogicalType]] = {}

    def walk(fields: tuple[FieldSpec, ...], prefix: tuple[str, ...]) -> None:
        for f in fields:
            p = prefix + (f.name,)
            out[f.field_id] = (p, f.logical_type)
            if isinstance(f.logical_type, StructType):
                walk(f.logical_type.fields, p)

    walk(schema.fields, ())
    return out


def _extract_fid_val_from_row(
    row: OracleRow,
    fid: int,
    schema: SchemaSpec,
    fid_paths: dict[int, tuple[tuple[str, ...], LogicalType]],
    columns_by_fid: dict[int, FieldSpec],
) -> Any:
    if fid in row.values_by_fid:
        return row.values_by_fid[fid]
    if fid in fid_paths:
        path, _ = fid_paths[fid]
        top_field = schema.field_by_name(path[0])
        if top_field is not None:
            cur = row.values_by_fid.get(top_field.field_id, top_field.initial_default)
            for seg in path[1:]:
                if cur is None:
                    return None
                cur = cur.get(seg) if isinstance(cur, dict) else None
            return cur
    col = columns_by_fid.get(fid)
    return col.initial_default if col is not None else None


class ReferenceTableState:
    """Stateful table-history oracle tracking field_id, sequence numbers, defaults, and lineage."""

    def __init__(self, columns: Sequence[FieldSpec], *, initial_schema_id: int = 0) -> None:
        self._columns_by_fid: dict[int, FieldSpec] = {c.field_id: c for c in columns}
        self._active_fids: list[int] = [c.field_id for c in columns]
        self._next_fid: int = max((c.field_id for c in columns), default=0) + 1
        self._schema_id: int = initial_schema_id
        self._rows: list[OracleRow] = []
        self._seq_counter: int = 0
        self._spec_id: int = 0
        self._partition_spec: tuple[tuple[str, str], ...] = ()
        self._branches: dict[str, int | str] = {}
        self.snapshots: dict[int | str, ReferenceSnapshot] = {}

    @property
    def current_sequence_number(self) -> int:
        return self._seq_counter

    def current_schema(self) -> SchemaSpec:
        return SchemaSpec(
            fields=tuple(self._columns_by_fid[fid] for fid in self._active_fids),
            schema_id=self._schema_id,
        )

    def _fid_for_name(self, name: str) -> int:
        for fid in self._active_fids:
            if self._columns_by_fid[fid].name == name:
                return fid
        raise KeyError(f"Active column {name!r} not found")

    def insert(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        file_tag: str = "mem",
        seq_num: int | None = None,
        partition: tuple[tuple[str, Any], ...] = (),
        spec_id: int | None = None,
    ) -> int:
        """Insert rows, applying `write_default` to omitted active columns while preserving `initial_default` on historical rows."""
        self._seq_counter = max(self._seq_counter + 1, seq_num) if seq_num is not None else (self._seq_counter + 1)
        eff_seq = self._seq_counter if seq_num is None else seq_num
        eff_spec = self._spec_id if spec_id is None else spec_id
        active_cols = [self._columns_by_fid[fid] for fid in self._active_fids]
        for pos, row in enumerate(rows):
            mapped: dict[int, Any] = {}
            for col in active_cols:
                if col.name in row:
                    mapped[col.field_id] = row[col.name]
                else:
                    # New writes omit column -> apply write_default (NOT initial_default!)
                    mapped[col.field_id] = col.write_default
            self._rows.append(
                OracleRow(
                    values_by_fid=mapped,
                    file_tag=file_tag,
                    pos=pos,
                    seq_num=eff_seq,
                    spec_id=eff_spec,
                    partition=partition,
                )
            )
        return eff_seq

    def update(
        self,
        predicate_fn: Callable[[dict[str, Any]], bool],
        updater_fn: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        file_tag: str = "upd",
        seq_num: int | None = None,
    ) -> int:
        """Copy-on-write update matching rows and assigning new sequence/file_tag coordinates."""
        self._seq_counter = max(self._seq_counter + 1, seq_num) if seq_num is not None else (self._seq_counter + 1)
        eff_seq = self._seq_counter if seq_num is None else seq_num
        active_cols = [self._columns_by_fid[fid] for fid in self._active_fids]
        new_rows: list[OracleRow] = []
        updated_cnt = 0
        next_pos = 0
        for row in self._rows:
            view = {col.name: row.values_by_fid.get(col.field_id, col.initial_default) for col in active_cols}
            if predicate_fn(view):
                new_view = updater_fn(dict(view))
                mapped = {
                    col.field_id: new_view.get(col.name, col.write_default)
                    for col in active_cols
                }
                new_rows.append(
                    OracleRow(
                        values_by_fid=mapped,
                        file_tag=file_tag,
                        pos=next_pos,
                        seq_num=eff_seq,
                        spec_id=row.spec_id,
                        partition=row.partition,
                    )
                )
                next_pos += 1
                updated_cnt += 1
            else:
                new_rows.append(row)
        self._rows = new_rows
        return updated_cnt

    def delete_where(self, predicate_fn: Callable[[dict[str, Any]], bool]) -> int:
        active_cols = [self._columns_by_fid[fid] for fid in self._active_fids]
        kept: list[OracleRow] = []
        removed = 0
        for row in self._rows:
            view = {col.name: row.values_by_fid.get(col.field_id, col.initial_default) for col in active_cols}
            if predicate_fn(view):
                removed += 1
            else:
                kept.append(row)
        self._rows = kept
        return removed

    def position_delete(
        self,
        deleted_positions: set[tuple[str, int]],
        *,
        delete_seq: int | None = None,
    ) -> int:
        """Iceberg v2 position deletes apply when `d.data_seq <= p.data_seq`."""
        self._seq_counter = max(self._seq_counter + 1, delete_seq) if delete_seq is not None else (self._seq_counter + 1)
        eff_seq = self._seq_counter if delete_seq is None else delete_seq
        kept: list[OracleRow] = []
        removed = 0
        for row in self._rows:
            if row.seq_num <= eff_seq and (row.file_tag, row.pos) in deleted_positions:
                removed += 1
            else:
                kept.append(row)
        self._rows = kept
        return removed

    def dv_delete(self, file_tag: str, deleted_positions: set[int]) -> int:
        """File-scoped Roaring64 Deletion Vector delete (Iceberg v3 / Delta)."""
        kept: list[OracleRow] = []
        removed = 0
        for row in self._rows:
            if row.file_tag == file_tag and row.pos in deleted_positions:
                removed += 1
            else:
                kept.append(row)
        self._rows = kept
        return removed

    def equality_delete(
        self,
        equality_field_ids: Sequence[int],
        delete_keys: Sequence[tuple[Any, ...]],
        *,
        delete_seq: int | None = None,
        partition: tuple[tuple[str, Any], ...] | None = None,
        spec_id: int | None = None,
        key_types: Sequence[LogicalType] | None = None,
    ) -> int:
        """Iceberg v2/v3 equality deletes apply strictly to older rows: `d.data_seq < e.data_seq`.

        Null-safe, NaN-safe, null-parent-struct expanded, and type-widening normalized.
        """
        self._seq_counter = max(self._seq_counter + 1, delete_seq) if delete_seq is not None else (self._seq_counter + 1)
        eff_seq = self._seq_counter if delete_seq is None else delete_seq
        schema = self.current_schema()
        fid_paths = _build_fid_path_map(schema)
        evolved_types = [fid_paths[fid][1] for fid in equality_field_ids]

        canon_key_set: set[bytes] = set()
        for tup in delete_keys:
            parts: list[bytes] = []
            for idx, (raw_k, ev_t) in enumerate(zip(tup, evolved_types)):
                k_val = _widen_value(raw_k, key_types[idx], ev_t) if key_types is not None else raw_k
                parts.append(canonical_encode(k_val, ev_t, CanonicalMode.RELATIONAL_SQL))
            canon_key_set.add(b"".join(parts))

        is_unpart = partition is None
        kept: list[OracleRow] = []
        removed = 0
        for row in self._rows:
            part_match = is_unpart or (
                row.partition == partition and (spec_id is None or row.spec_id == spec_id)
            )
            if row.seq_num < eff_seq and part_match:
                parts = []
                for fid, ev_t in zip(equality_field_ids, evolved_types):
                    v = _extract_fid_val_from_row(row, fid, schema, fid_paths, self._columns_by_fid)
                    parts.append(canonical_encode(v, ev_t, CanonicalMode.RELATIONAL_SQL))
                if b"".join(parts) in canon_key_set:
                    removed += 1
                    continue
            kept.append(row)
        self._rows = kept
        return removed

    def compact(self, *, new_file_tag: str = "compact", seq_num: int | None = None) -> int:
        """Compact all live rows into a single new file_tag with contiguous positions."""
        return self.rewrite_data_files(
            source_file_tags=None,
            new_file_tag=new_file_tag,
            seq_num=seq_num,
        )

    def rewrite_data_files(
        self,
        *,
        source_file_tags: set[str] | None,
        new_file_tag: str,
        seq_num: int | None = None,
    ) -> int:
        """Rewrite selected (or all) live data files into a fresh file_tag with sequential positions."""
        self._seq_counter = max(self._seq_counter + 1, seq_num) if seq_num is not None else (self._seq_counter + 1)
        eff_seq = self._seq_counter if seq_num is None else seq_num
        kept: list[OracleRow] = []
        rewritten: list[OracleRow] = []
        for row in self._rows:
            if source_file_tags is None or row.file_tag in source_file_tags:
                rewritten.append(
                    OracleRow(
                        values_by_fid=dict(row.values_by_fid),
                        file_tag=new_file_tag,
                        pos=len(rewritten),
                        seq_num=eff_seq,
                        spec_id=row.spec_id,
                        partition=row.partition,
                    )
                )
            else:
                kept.append(row)
        self._rows = kept + rewritten
        return len(rewritten)

    def rename_column(self, old_name: str, new_name: str) -> None:
        fid = self._fid_for_name(old_name)
        if any(self._columns_by_fid[f].name == new_name and f != fid for f in self._active_fids):
            raise ValueError(f"Column {new_name!r} already exists")
        col = self._columns_by_fid[fid]
        self._schema_id += 1
        self._columns_by_fid[fid] = FieldSpec(
            field_id=col.field_id,
            name=new_name,
            logical_type=col.logical_type,
            nullable=col.nullable,
            initial_default=col.initial_default,
            write_default=col.write_default,
            physical_name=col.physical_name,
        )

    def drop_column(self, name: str) -> int:
        fid = self._fid_for_name(name)
        self._schema_id += 1
        self._active_fids = [f for f in self._active_fids if f != fid]
        return fid

    def add_column(
        self,
        name: str,
        logical_type: LogicalType,
        *,
        field_id: int | None = None,
        nullable: bool = True,
        initial_default: Any = None,
        write_default: Any = None,
        physical_name: str | None = None,
    ) -> int:
        if any(self._columns_by_fid[f].name == name for f in self._active_fids):
            raise ValueError(f"Column {name!r} already exists in active schema")
        fid = field_id if field_id is not None else self._next_fid
        self._next_fid = max(self._next_fid, fid + 1)
        self._schema_id += 1
        eff_write_default = write_default if write_default is not None else initial_default
        self._columns_by_fid[fid] = FieldSpec(
            field_id=fid,
            name=name,
            logical_type=logical_type,
            nullable=nullable,
            initial_default=initial_default,
            write_default=eff_write_default,
            physical_name=physical_name,
        )
        self._active_fids.append(fid)
        return fid

    def widen_type(self, name: str, new_type: LogicalType) -> None:
        fid = self._fid_for_name(name)
        col = self._columns_by_fid[fid]
        old_type = col.logical_type
        self._schema_id += 1
        self._columns_by_fid[fid] = FieldSpec(
            field_id=col.field_id,
            name=col.name,
            logical_type=new_type,
            nullable=col.nullable,
            initial_default=_widen_value(col.initial_default, old_type, new_type),
            write_default=_widen_value(col.write_default, old_type, new_type),
            physical_name=col.physical_name,
        )
        for row in self._rows:
            if fid in row.values_by_fid:
                row.values_by_fid[fid] = _widen_value(row.values_by_fid[fid], old_type, new_type)

    def evolve_partition(self, partition_fields: Sequence[tuple[str, str]]) -> int:
        self._spec_id += 1
        self._partition_spec = tuple((str(n), str(t)) for n, t in partition_fields)
        return self._spec_id

    def commit_snapshot(
        self,
        snapshot_id: int | str,
        *,
        branch: str = "main",
        parent_snapshot_id: int | str | None = None,
    ) -> ReferenceSnapshot:
        parent = parent_snapshot_id if parent_snapshot_id is not None else self._branches.get(branch)
        snap = ReferenceSnapshot(
            snapshot_id=snapshot_id,
            schema=self.current_schema(),
            rows=tuple(deepcopy(self._rows)),
            partition_spec=self._partition_spec,
            spec_id=self._spec_id,
            seq_num=self._seq_counter,
            parent_snapshot_id=parent,
        )
        self.snapshots[snapshot_id] = snap
        self._branches[branch] = snapshot_id
        return snap

    def rollback_branch(self, target_snapshot_id: int | str, *, branch: str = "main") -> ReferenceSnapshot:
        """Roll back branch pointer to an ancestor snapshot while keeping sequence_number monotonic."""
        target = self.snapshots[target_snapshot_id]
        self._active_fids = [f.field_id for f in target.schema.fields]
        for f in target.schema.fields:
            self._columns_by_fid[f.field_id] = f
        self._schema_id = target.schema.schema_id
        self._rows = list(deepcopy(target.rows))
        self._partition_spec = target.partition_spec
        self._spec_id = target.spec_id
        # Sequence counter MUST remain strictly monotonic across rollbacks per Iceberg spec!
        self._seq_counter = max(self._seq_counter, target.seq_num)
        self._branches[branch] = target_snapshot_id
        return target

    def restore_version(self, target_snapshot_id: int | str, new_snapshot_id: int | str) -> ReferenceSnapshot:
        """Delta RESTORE semantics: appends a new commit version reversing state to target_snapshot_id."""
        target = self.snapshots[target_snapshot_id]
        self._active_fids = [f.field_id for f in target.schema.fields]
        for f in target.schema.fields:
            self._columns_by_fid[f.field_id] = f
        self._schema_id = target.schema.schema_id
        self._rows = list(deepcopy(target.rows))
        self._partition_spec = target.partition_spec
        self._spec_id = target.spec_id
        self._seq_counter += 1
        return self.commit_snapshot(new_snapshot_id, parent_snapshot_id=self._branches.get("main"))

    def rows_for_snapshot(
        self,
        snapshot_id: int | str,
        *,
        file_tags: set[str] | None = None,
    ) -> tuple[SchemaSpec, list[dict[str, Any]]]:
        """Materialize logical row dicts for `snapshot_id` using `initial_default` for missing historical fields."""
        snap = self.snapshots[snapshot_id]
        out: list[dict[str, Any]] = []
        for row in snap.rows:
            if file_tags is not None and row.file_tag not in file_tags:
                continue
            out.append(
                {
                    f.name: row.values_by_fid.get(f.field_id, f.initial_default)
                    for f in snap.schema.fields
                }
            )
        return snap.schema, out

    def multiset_for_snapshot(
        self,
        snapshot_id: int | str,
        *,
        file_tags: set[str] | None = None,
        mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
    ) -> tuple[SchemaSpec, TypedMultiset]:
        schema, rows = self.rows_for_snapshot(snapshot_id, file_tags=file_tags)
        return schema, TypedMultiset.from_rows(schema, rows, mode=mode)
