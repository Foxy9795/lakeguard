"""Dual-layer physical (`Ctx^phys`) and engine (`Ctx^eng`) invalidation contexts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from lakeguard.core.canonical import CanonicalMode
from lakeguard.core.types import SchemaSpec
from lakeguard.core.verdict import NaNPolicy
from lakeguard.oracle.delta_reader import DeltaAddFile, DeltaSnapshotState
from lakeguard.oracle.iceberg_reader import IcebergDataFile, IcebergSnapshotState
from lakeguard.oracle.query_ast import QueryNode


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=repr).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def serialize_query_ast(node: QueryNode) -> Any:
    """Recursively convert QueryNode AST into canonical JSON-serializable structure."""
    if hasattr(node, "__dataclass_fields__"):
        out: dict[str, Any] = {"__node__": type(node).__name__}
        for fname in node.__dataclass_fields__:
            val = getattr(node, fname)
            out[fname] = serialize_query_ast(val)
        return out
    if isinstance(node, (list, tuple)):
        return [serialize_query_ast(x) for x in node]
    if isinstance(node, dict):
        return {str(k): serialize_query_ast(v) for k, v in sorted(node.items(), key=lambda kv: str(kv[0]))}
    return node


def physical_schema_signature(schema: SchemaSpec) -> list[tuple[int, str, str, Any]]:
    """Field-ID-keyed physical signature invariant under logical column RENAMEs."""
    return [
        (
            f.field_id,
            repr(f.logical_type),
            f.physical_name or "",
            repr(f.initial_default),
        )
        for f in schema.fields
    ]


def logical_schema_signature(schema: SchemaSpec) -> list[tuple[int, str, str, Any, str]]:
    """Full logical signature sensitive to RENAME, DROP, ADD, and type widening."""
    return [
        (
            f.field_id,
            f.name,
            repr(f.logical_type),
            repr(f.initial_default),
            f.physical_name or "",
        )
        for f in schema.fields
    ]


@dataclass(frozen=True, slots=True)
class PhysicalFileContext:
    """`Ctx^phys_t(d)`: physical file bytes + field-id mapping + bound deletes + defaults."""

    file_path: str
    file_sha256: str
    file_size: int
    format_name: str
    format_version: int
    schema_fid_sig: tuple[tuple[int, str, str, Any], ...]
    name_mapping_sig: str
    column_mapping_mode: str
    partition_sig: str
    bound_deletes_sig: tuple[tuple[str, str, int, str], ...]
    canonical_mode: str

    @property
    def context_key(self) -> str:
        return sha256_json(
            {
                "file_sha256": self.file_sha256,
                "file_size": self.file_size,
                "format_name": self.format_name,
                "format_version": self.format_version,
                "schema_fid_sig": list(self.schema_fid_sig),
                "name_mapping_sig": self.name_mapping_sig,
                "column_mapping_mode": self.column_mapping_mode,
                "partition_sig": self.partition_sig,
                "bound_deletes_sig": list(self.bound_deletes_sig),
                "canonical_mode": self.canonical_mode,
            }
        )


def build_parquet_physical_context(
    file_path: Path,
    target_schema: SchemaSpec | None,
    *,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> PhysicalFileContext:
    resolved = file_path.resolve()
    sig = tuple(physical_schema_signature(target_schema)) if target_schema is not None else ()
    return PhysicalFileContext(
        file_path=str(resolved),
        file_sha256=sha256_file(resolved),
        file_size=resolved.stat().st_size,
        format_name="parquet",
        format_version=1,
        schema_fid_sig=sig,
        name_mapping_sig="",
        column_mapping_mode="none",
        partition_sig="",
        bound_deletes_sig=(),
        canonical_mode=canonical_mode.value,
    )


def build_iceberg_physical_contexts(
    snap: IcebergSnapshotState,
    table_root: Path,
    *,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> dict[str, PhysicalFileContext]:
    """Construct `Ctx^phys_t(d)` for every active Iceberg data file in `snap`."""
    schema_sig = tuple(physical_schema_signature(snap.schema))
    nm_sig = sha256_json(snap.name_mapping) if snap.name_mapping else ""

    # Pre-hash delete & DV files once per snapshot
    del_hash_cache: dict[Path, str] = {}
    for pf in snap.position_delete_files:
        del_hash_cache[pf.file_path] = sha256_file(pf.file_path)
    for ef in snap.equality_delete_files:
        del_hash_cache[ef.file_path] = sha256_file(ef.file_path)
    for dv in snap.dv_files:
        del_hash_cache[dv.file_path] = sha256_file(dv.file_path)

    out: dict[str, PhysicalFileContext] = {}
    root_res = table_root.resolve()
    for df in snap.data_files:
        dpath = df.file_path.resolve()
        bound: list[tuple[str, str, int, str]] = []
        has_dv = False
        for dv in snap.dv_files:
            # Match referenced data file path canonically
            ref_raw = dv.referenced_data_file or ""
            ref_norm = ref_raw.replace("file:///", "").replace("file://", "")
            if Path(ref_norm).name == dpath.name or str(dpath).endswith(ref_norm):
                has_dv = True
                bound.append(("DV", del_hash_cache[dv.file_path], dv.data_seq, f"{dv.content_offset}:{dv.content_size_in_bytes}"))

        for pf in snap.position_delete_files:
            if has_dv and pf.referenced_data_file:
                ref_norm = pf.referenced_data_file.replace("file:///", "").replace("file://", "")
                if Path(ref_norm).name == dpath.name:
                    continue
            if df.data_seq <= pf.data_seq and pf.spec_id == df.spec_id and pf.partition == df.partition:
                if pf.referenced_data_file is None or Path(pf.referenced_data_file.replace("file:///", "").replace("file://", "")).name == dpath.name:
                    bound.append(("POS", del_hash_cache[pf.file_path], pf.data_seq, ""))

        for ef in snap.equality_delete_files:
            if not (df.data_seq < ef.data_seq):
                continue
            pspec = snap.partition_specs.get(ef.spec_id)
            is_unpart = pspec.is_unpartitioned if pspec is not None else (len(ef.partition) == 0)
            if is_unpart or (ef.spec_id == df.spec_id and ef.partition == df.partition):
                bound.append(("EQ", del_hash_cache[ef.file_path], ef.data_seq, repr(ef.equality_ids)))

        bound_sorted = tuple(sorted(bound))
        out[str(dpath)] = PhysicalFileContext(
            file_path=str(dpath),
            file_sha256=sha256_file(dpath),
            file_size=dpath.stat().st_size,
            format_name="iceberg",
            format_version=snap.format_version,
            schema_fid_sig=schema_sig,
            name_mapping_sig=nm_sig,
            column_mapping_mode="field_id",
            partition_sig=repr((df.spec_id, df.partition)),
            bound_deletes_sig=bound_sorted,
            canonical_mode=canonical_mode.value,
        )
    return out


def build_delta_physical_contexts(
    snap: DeltaSnapshotState,
    *,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> dict[str, PhysicalFileContext]:
    """Construct `Ctx^phys_t(d)` for every active Delta file in `snap`."""
    # When columnMapping != none, physical file decoding depends only on fid+physical_name+type;
    # when columnMapping == none, column names ARE the physical identity so include name via physical_name fallback
    if snap.column_mapping_mode != "none":
        schema_sig = tuple(physical_schema_signature(snap.schema))
    else:
        schema_sig = tuple(
            (f.field_id, repr(f.logical_type), f.name, repr(f.initial_default))
            for f in snap.schema.fields
        )

    out: dict[str, PhysicalFileContext] = {}
    for df in snap.active_files:
        dpath = df.file_path.resolve()
        dv_sig: tuple[tuple[str, str, int, str], ...] = ()
        if df.deletion_vector is not None:
            dv = df.deletion_vector
            dv_sig = (("DELTA_DV", dv.storage_type, dv.size_in_bytes, f"{dv.path_or_inline_dv}:{dv.offset}:{dv.cardinality}"),)
        out[str(dpath)] = PhysicalFileContext(
            file_path=str(dpath),
            file_sha256=sha256_file(dpath),
            file_size=dpath.stat().st_size,
            format_name="delta",
            format_version=snap.version,
            schema_fid_sig=schema_sig,
            name_mapping_sig="",
            column_mapping_mode=snap.column_mapping_mode,
            partition_sig=repr(sorted(df.partition_values.items())),
            bound_deletes_sig=dv_sig,
            canonical_mode=canonical_mode.value,
        )
    return out


@dataclass(frozen=True, slots=True)
class EngineContext:
    """`Ctx^eng_t(S, E, Q)`: captures logical schema, query AST, engine & optimizer profile."""

    engine_name: str
    engine_version: str
    format_name: str
    format_version: int
    logical_schema_sig: tuple[tuple[int, str, str, Any, str], ...]
    query_digest: str
    file_phys_keys: tuple[tuple[str, str], ...]
    nan_policy: str
    canonical_mode: str
    optimizer_profile: str = "default"

    @property
    def context_key(self) -> str:
        return sha256_json(
            {
                "engine_name": self.engine_name,
                "engine_version": self.engine_version,
                "format_name": self.format_name,
                "format_version": self.format_version,
                "logical_schema_sig": list(self.logical_schema_sig),
                "query_digest": self.query_digest,
                "file_phys_keys": list(self.file_phys_keys),
                "nan_policy": self.nan_policy,
                "canonical_mode": self.canonical_mode,
                "optimizer_profile": self.optimizer_profile,
            }
        )


def build_engine_context(
    *,
    engine_name: str,
    engine_version: str,
    format_name: str,
    format_version: int,
    logical_schema: SchemaSpec,
    query: QueryNode,
    physical_contexts: dict[str, PhysicalFileContext],
    nan_policy: NaNPolicy,
    canonical_mode: CanonicalMode,
    optimizer_profile: str = "default",
) -> EngineContext:
    return EngineContext(
        engine_name=engine_name,
        engine_version=engine_version,
        format_name=format_name,
        format_version=format_version,
        logical_schema_sig=tuple(logical_schema_signature(logical_schema)),
        query_digest=sha256_json(serialize_query_ast(query)),
        file_phys_keys=tuple(sorted((k, v.context_key) for k, v in physical_contexts.items())),
        nan_policy=nan_policy.value,
        canonical_mode=canonical_mode.value,
        optimizer_profile=optimizer_profile,
    )


@dataclass(frozen=True, slots=True)
class SnapshotDiff:
    reusable_files: tuple[str, ...]
    added_or_modified_files: tuple[str, ...]
    removed_files: tuple[str, ...]
    schema_changed: bool

    @property
    def reuse_ratio(self) -> float:
        total = len(self.reusable_files) + len(self.added_or_modified_files)
        return (len(self.reusable_files) / total) if total > 0 else 1.0


def compute_snapshot_diff(
    prev_phys: dict[str, PhysicalFileContext],
    curr_phys: dict[str, PhysicalFileContext],
    *,
    prev_schema: SchemaSpec | None = None,
    curr_schema: SchemaSpec | None = None,
) -> SnapshotDiff:
    reusable: list[str] = []
    changed: list[str] = []
    removed: list[str] = []
    for path_key, ctx in curr_phys.items():
        old_ctx = prev_phys.get(path_key)
        if old_ctx is not None and old_ctx.context_key == ctx.context_key:
            reusable.append(path_key)
        else:
            changed.append(path_key)
    for path_key in prev_phys:
        if path_key not in curr_phys:
            removed.append(path_key)
    schema_changed = (
        prev_schema is not None
        and curr_schema is not None
        and logical_schema_signature(prev_schema) != logical_schema_signature(curr_schema)
    )
    return SnapshotDiff(
        reusable_files=tuple(sorted(reusable)),
        added_or_modified_files=tuple(sorted(changed)),
        removed_files=tuple(sorted(removed)),
        schema_changed=schema_changed,
    )
