"""Direct specification-faithful Delta Lake transaction-log & Deletion Vector reconstructor."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import re
import struct
from typing import Any
import uuid

import pyarrow.parquet as pq
import pyroaring

from lakeguard.core.canonical import (
    CanonicalMode,
    ExactTimestampNTZ,
    ExactTimestampTZ,
    SpecViolationError,
)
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
    UnsupportedType,
)
from lakeguard.core.verdict import Verdict
from lakeguard.oracle.parquet_reader import ParquetAuditReport, read_parquet_file_pushdown_free

_DECIMAL_RE = re.compile(r"^decimal\(\s*(\d+)\s*,\s*(\d+)\s*\)$")
_JSON_COMMIT_RE = re.compile(r"^(\d{20})\.json$")
_SINGLE_CKPT_RE = re.compile(r"^(\d{20})\.checkpoint\.parquet$")
_MULTI_CKPT_RE = re.compile(r"^(\d{20})\.checkpoint\.(\d{10})\.(\d{10})\.parquet$")
_V2_CKPT_RE = re.compile(r"^(\d{20})\.checkpoint\.[^.]+\.(json|parquet)$")

_DELTA_DV_MAGIC = 1681511377
_Z85_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#"
_Z85_MAP = {ch: idx for idx, ch in enumerate(_Z85_CHARS)}

_SUPPORTED_READER_FEATURES = frozenset(
    {
        "columnMapping",
        "deletionVectors",
        "timestampNtz",
        "typeWidening",
        "typeWidening-preview",
        "allowColumnDefaults",
        "domainMetadata",
        "icebergCompatV1",
        "icebergCompatV2",
        "inCommitTimestamp",
        "vacuumProtocolCheck",
        "rowTracking",
        "checkConstraints",
        "generatedColumns",
        "changeDataFeed",
        "appendOnly",
        "invariants",
    }
)


def _z85_decode(text: str) -> bytes:
    rem = len(text) % 5
    if rem == 1:
        raise SpecViolationError("DELTA_INVALID_Z85", f"Invalid Z85 length {len(text)}")
    pad = (5 - rem) % 5
    padded = text + (_Z85_CHARS[-1] * pad)
    out = bytearray()
    for i in range(0, len(padded), 5):
        val = 0
        for ch in padded[i : i + 5]:
            if ch not in _Z85_MAP:
                raise SpecViolationError("DELTA_INVALID_Z85", f"Invalid Z85 char {ch!r}")
            val = val * 85 + _Z85_MAP[ch]
        out.extend(struct.pack(">I", val))
    if pad:
        del out[-pad:]
    return bytes(out)


def _decode_delta_roaring64(payload: bytes) -> set[int]:
    if len(payload) < 12:
        raise SpecViolationError("DELTA_INVALID_DV", f"DV payload too short ({len(payload)} bytes)")
    magic = struct.unpack("<I", payload[:4])[0]
    if magic != _DELTA_DV_MAGIC:
        raise SpecViolationError(
            "DELTA_INVALID_DV_MAGIC",
            f"Expected Delta DV magic {_DELTA_DV_MAGIC}, got {magic}",
        )
    bm = pyroaring.BitMap64.deserialize(payload[4:])
    return set(bm)


def _decode_delta_uuid_from_dv_path(path_or_inline: str) -> str:
    # Format: optional prefix (e.g. 2 chars) + 20-char Z85 UUID
    z85_part = path_or_inline[-20:]
    raw_16 = _z85_decode(z85_part)
    if len(raw_16) != 16:
        raise SpecViolationError("DELTA_INVALID_DV_UUID", f"Expected 16-byte UUID, got {len(raw_16)}")
    return str(uuid.UUID(bytes=raw_16))


def _resolve_contained(table_root: Path, raw_path: str) -> Path:
    raw = raw_path.strip()
    if raw.startswith("file:///"):
        stripped = raw[len("file:///") :]
        p = Path(stripped) if (len(stripped) >= 2 and stripped[1] == ":") else Path("/" + stripped)
    elif raw.startswith("file://"):
        p = Path(raw[len("file://") :])
    else:
        p = Path(raw)
        if not p.is_absolute():
            p = table_root / p
    resolved = p.resolve()
    root_resolved = table_root.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise SpecViolationError(
            "PATH_TRAVERSAL",
            f"Delta path {raw_path!r} escapes table root {root_resolved}",
            witness={"path": raw_path, "table_root": str(root_resolved)},
        )
    return resolved


def _parse_delta_type(raw_type: Any) -> LogicalType:
    if isinstance(raw_type, str):
        t = raw_type.strip().lower()
        if t == "boolean":
            return BoolType()
        if t == "byte":
            return IntType(bits=8, signed=True)
        if t == "short":
            return IntType(bits=16, signed=True)
        if t == "integer":
            return IntType(bits=32, signed=True)
        if t == "long":
            return IntType(bits=64, signed=True)
        if t == "float":
            return FloatType(bits=32)
        if t == "double":
            return FloatType(bits=64)
        if t == "string":
            return StringType()
        if t == "binary":
            return BinaryType()
        if t == "date":
            return DateType()
        if t == "timestamp":
            return TimestampType(unit="us", tz="UTC")
        if t == "timestamp_ntz":
            return TimestampType(unit="us", tz=None)
        m_dec = _DECIMAL_RE.match(t)
        if m_dec:
            p, s = int(m_dec.group(1)), int(m_dec.group(2))
            if 1 <= p <= 38 and 0 <= s <= p:
                return DecimalType(precision=p, scale=s)
            return UnsupportedType(raw_type)
        return UnsupportedType(raw_type)

    if isinstance(raw_type, dict):
        kind = raw_type.get("type")
        if kind == "struct":
            fields = tuple(
                _parse_delta_field(f, idx + 1)
                for idx, f in enumerate(raw_type.get("fields", []))
            )
            return StructType(fields=fields)
        if kind == "array":
            elem_t = _parse_delta_type(raw_type["elementType"])
            elem = FieldSpec(
                field_id=1,
                name="element",
                logical_type=elem_t,
                nullable=bool(raw_type.get("containsNull", True)),
            )
            return ListType(element=elem)
        if kind == "map":
            k_t = _parse_delta_type(raw_type["keyType"])
            v_t = _parse_delta_type(raw_type["valueType"])
            k_spec = FieldSpec(field_id=1, name="key", logical_type=k_t, nullable=False)
            v_spec = FieldSpec(
                field_id=2,
                name="value",
                logical_type=v_t,
                nullable=bool(raw_type.get("valueContainsNull", True)),
            )
            return MapType(key=k_spec, value=v_spec)
        return UnsupportedType(str(kind))
    return UnsupportedType(str(raw_type))


def _parse_delta_field(raw_field: dict[str, Any], default_id: int) -> FieldSpec:
    meta = raw_field.get("metadata") or {}
    fid = int(meta.get("delta.columnMapping.id", default_id))
    phys = meta.get("delta.columnMapping.physicalName")
    ltype = _parse_delta_type(raw_field["type"])
    return FieldSpec(
        field_id=fid,
        name=str(raw_field["name"]),
        logical_type=ltype,
        nullable=bool(raw_field.get("nullable", True)),
        initial_default=None,
        write_default=meta.get("CURRENT_DEFAULT"),
        physical_name=str(phys) if phys is not None else None,
    )


def _parse_delta_schema(schema_json_str: str) -> SchemaSpec:
    raw = json.loads(schema_json_str)
    fields = tuple(
        _parse_delta_field(f, idx + 1)
        for idx, f in enumerate(raw.get("fields", []))
    )
    return SchemaSpec(fields=fields, schema_id=0)


def _parse_delta_partition_value(raw_str: str | None, logical_type: LogicalType) -> Any:
    """Delta PROTOCOL.md: empty string `""` in partitionValues represents SQL NULL."""
    if raw_str is None or raw_str == "":
        return None
    if isinstance(logical_type, BoolType):
        return raw_str.lower() == "true"
    if isinstance(logical_type, IntType):
        return int(raw_str)
    if isinstance(logical_type, FloatType):
        return float(raw_str)
    if isinstance(logical_type, DecimalType):
        return Decimal(raw_str).quantize(Decimal(10) ** (-logical_type.scale))
    if isinstance(logical_type, DateType):
        return date.fromisoformat(raw_str)
    if isinstance(logical_type, TimestampType):
        dt = datetime.fromisoformat(raw_str.replace("Z", "+00:00"))
        if logical_type.is_tz:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return ExactTimestampTZ.from_datetime(dt, unit=logical_type.unit)
        return ExactTimestampNTZ.from_datetime(dt.replace(tzinfo=None), unit=logical_type.unit)
    if isinstance(logical_type, StringType):
        return raw_str
    return raw_str


@dataclass(frozen=True, slots=True)
class DeltaDeletionVectorRef:
    storage_type: str  # 'i', 'u', 'p'
    path_or_inline_dv: str
    offset: int | None
    size_in_bytes: int
    cardinality: int


@dataclass(frozen=True, slots=True)
class DeltaAddFile:
    file_path: Path
    raw_path: str
    partition_values: dict[str, str | None]
    size: int
    num_records: int | None
    tight_bounds: bool
    stats: dict[str, Any]
    deletion_vector: DeltaDeletionVectorRef | None = None


@dataclass(frozen=True, slots=True)
class DeltaSnapshotState:
    version: int
    min_reader_version: int
    min_writer_version: int
    reader_features: tuple[str, ...]
    writer_features: tuple[str, ...]
    column_mapping_mode: str
    type_widening_enabled: bool
    deletion_vectors_enabled: bool
    schema: SchemaSpec
    partition_columns: tuple[str, ...]
    configuration: dict[str, str]
    active_files: tuple[DeltaAddFile, ...]
    has_non_tight_bounds: bool


@dataclass(frozen=True, slots=True)
class DeltaReadResult:
    verdict: Verdict
    schema: SchemaSpec | None
    rows: list[dict[str, Any]]
    snapshot_state: DeltaSnapshotState | None
    file_audits: dict[str, ParquetAuditReport]
    detail: str
    witness: dict[str, Any] | None = None


def _parse_dv_ref(raw_dv: dict[str, Any] | None) -> DeltaDeletionVectorRef | None:
    if not raw_dv:
        return None
    return DeltaDeletionVectorRef(
        storage_type=str(raw_dv["storageType"]),
        path_or_inline_dv=str(raw_dv["pathOrInlineDv"]),
        offset=int(raw_dv["offset"]) if raw_dv.get("offset") is not None else None,
        size_in_bytes=int(raw_dv["sizeInBytes"]),
        cardinality=int(raw_dv["cardinality"]),
    )


def _read_delta_dv_positions(dv: DeltaDeletionVectorRef, table_root: Path) -> set[int]:
    st = dv.storage_type
    if st == "i":
        payload = _z85_decode(dv.path_or_inline_dv)
        return _decode_delta_roaring64(payload[: dv.size_in_bytes])
    if st == "u":
        dv_uuid = _decode_delta_uuid_from_dv_path(dv.path_or_inline_dv)
        # Check optional prefix before 20-char UUID
        prefix = dv.path_or_inline_dv[:-20]
        rel = f"{prefix}/deletion_vector_{dv_uuid}.bin" if prefix else f"deletion_vector_{dv_uuid}.bin"
        dv_path = _resolve_contained(table_root, rel)
    elif st == "p":
        dv_path = _resolve_contained(table_root, dv.path_or_inline_dv)
    else:
        raise SpecViolationError("DELTA_UNKNOWN_DV_STORAGE", f"Unsupported DV storageType {st!r}")

    raw = dv_path.read_bytes()
    if len(raw) < 1 or raw[0] != 1:
        raise SpecViolationError("DELTA_INVALID_DV_FILE", f"Invalid DV file version byte in {dv_path.name}")
    off = dv.offset if dv.offset is not None else 1
    if off + 4 + dv.size_in_bytes > len(raw):
        raise SpecViolationError("DELTA_TRUNCATED_DV_FILE", f"Truncated DV blob in {dv_path.name}")
    stored_size = struct.unpack(">I", raw[off : off + 4])[0]
    if stored_size != dv.size_in_bytes:
        raise SpecViolationError(
            "DELTA_DV_SIZE_MISMATCH",
            f"DV size mismatch: expected {dv.size_in_bytes}, got {stored_size}",
        )
    payload = raw[off + 4 : off + 4 + dv.size_in_bytes]
    return _decode_delta_roaring64(payload)


def load_delta_snapshot_state(
    table_path: Path,
    *,
    version: int | None = None,
) -> DeltaSnapshotState:
    """Replay Delta _delta_log JSON commits and standard checkpoints up to `version`."""
    root = table_path.resolve()
    log_dir = root / "_delta_log"
    if not log_dir.is_dir():
        raise FileNotFoundError(f"Delta log directory not found: {log_dir}")

    # Check for V2 _sidecars/ directory
    sidecars_dir = log_dir / "_sidecars"

    json_commits: dict[int, Path] = {}
    single_ckpts: dict[int, Path] = {}
    multi_ckpts: dict[int, list[Path]] = {}
    v2_ckpts: set[int] = set()

    for entry in sorted(log_dir.iterdir()):
        if not entry.is_file():
            continue
        m_j = _JSON_COMMIT_RE.match(entry.name)
        if m_j:
            json_commits[int(m_j.group(1))] = entry
            continue
        m_sc = _SINGLE_CKPT_RE.match(entry.name)
        if m_sc:
            single_ckpts[int(m_sc.group(1))] = entry
            continue
        m_mc = _MULTI_CKPT_RE.match(entry.name)
        if m_mc:
            multi_ckpts.setdefault(int(m_mc.group(1)), []).append(entry)
            continue
        m_v2 = _V2_CKPT_RE.match(entry.name)
        if m_v2:
            v2_ckpts.add(int(m_v2.group(1)))

    if not json_commits and not single_ckpts and not multi_ckpts:
        raise FileNotFoundError(f"No Delta log entries found in {log_dir}")

    max_ver = max([*json_commits.keys(), *single_ckpts.keys(), *multi_ckpts.keys()])
    target_ver = max_ver if version is None else version
    if target_ver < 0 or target_ver > max_ver:
        raise KeyError(f"Requested Delta version {target_ver} outside [0, {max_ver}]")

    # Find highest standard checkpoint <= target_ver
    ckpt_ver: int | None = None
    ckpt_files: list[Path] = []
    std_ckpt_versions = sorted(v for v in (*single_ckpts.keys(), *multi_ckpts.keys()) if v <= target_ver)
    if std_ckpt_versions:
        ckpt_ver = std_ckpt_versions[-1]
        if ckpt_ver in single_ckpts:
            ckpt_files = [single_ckpts[ckpt_ver]]
        else:
            ckpt_files = sorted(multi_ckpts[ckpt_ver])

    # If a V2 checkpoint exists <= target_ver and there are missing JSON commits prior to it (requiring V2 sidecars)
    if v2_ckpts:
        relevant_v2 = [v for v in v2_ckpts if v <= target_ver]
        if relevant_v2 and sidecars_dir.exists():
            highest_v2 = max(relevant_v2)
            if ckpt_ver is None or highest_v2 > ckpt_ver:
                raise ValueError("Delta V2 checkpoint with _sidecars/ is outside LakeGuard supported scope")

    protocol: dict[str, Any] = {"minReaderVersion": 1, "minWriterVersion": 1, "readerFeatures": [], "writerFeatures": []}
    metadata: dict[str, Any] = {}
    # Active files keyed by (raw_path, dv_key)
    active_adds: dict[tuple[str, str], dict[str, Any]] = {}

    def _apply_action(act: dict[str, Any]) -> None:
        nonlocal protocol, metadata
        if "protocol" in act and act["protocol"] is not None:
            protocol = act["protocol"]
        elif "metaData" in act and act["metaData"] is not None:
            metadata = act["metaData"]
        elif "add" in act and act["add"] is not None:
            add = act["add"]
            dv = add.get("deletionVector")
            dv_key = json.dumps(dv, sort_keys=True) if dv else ""
            raw_p = str(add["path"])
            # Remove any prior entry with same path (when DV added/replaced)
            for k in [k for k in active_adds if k[0] == raw_p]:
                del active_adds[k]
            active_adds[(raw_p, dv_key)] = add
        elif "remove" in act and act["remove"] is not None:
            rem = act["remove"]
            raw_p = str(rem["path"])
            for k in [k for k in active_adds if k[0] == raw_p]:
                del active_adds[k]

    if ckpt_ver is not None:
        for cf in ckpt_files:
            tbl = pq.read_table(cf)
            for row in tbl.to_pylist():
                if row.get("sidecar") is not None:
                    raise ValueError("Delta V2 checkpoint sidecar actions are outside supported scope")
                _apply_action(row)
        start_ver = ckpt_ver + 1
    else:
        start_ver = 0

    for ver in range(start_ver, target_ver + 1):
        jp = json_commits.get(ver)
        if jp is None:
            raise FileNotFoundError(f"Missing Delta JSON commit {ver:020d}.json")
        for line in jp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            _apply_action(json.loads(line))

    min_r = int(protocol.get("minReaderVersion", 1))
    min_w = int(protocol.get("minWriterVersion", 1))
    r_feats = tuple(str(x) for x in (protocol.get("readerFeatures") or ()))
    w_feats = tuple(str(x) for x in (protocol.get("writerFeatures") or ()))

    if min_r > 3:
        raise ValueError(f"Unsupported Delta minReaderVersion={min_r}")
    for rf in r_feats:
        if rf not in _SUPPORTED_READER_FEATURES:
            raise ValueError(f"Unrecognized Delta readerFeature={rf!r}")

    cfg = {str(k): str(v) for k, v in (metadata.get("configuration") or {}).items()}
    cm_mode = cfg.get("delta.columnMapping.mode", "none").lower()
    if cm_mode not in ("none", "name", "id"):
        raise ValueError(f"Unsupported Delta columnMapping mode: {cm_mode!r}")

    schema = _parse_delta_schema(metadata["schemaString"])
    part_cols = tuple(str(c) for c in (metadata.get("partitionColumns") or ()))
    tw_enabled = cfg.get("delta.enableTypeWidening", "false").lower() == "true" or "typeWidening" in r_feats
    dv_enabled = cfg.get("delta.enableDeletionVectors", "false").lower() == "true" or "deletionVectors" in r_feats

    files_out: list[DeltaAddFile] = []
    has_non_tight = False
    for (_raw_p, _), add in sorted(active_adds.items(), key=lambda kv: kv[0][0]):
        raw_p = str(add["path"])
        resolved_p = _resolve_contained(root, raw_p)
        raw_stats = add.get("stats")
        stats_dict = json.loads(raw_stats) if isinstance(raw_stats, str) else (raw_stats or {})
        tight = bool(stats_dict.get("tightBounds", True))
        if not tight:
            has_non_tight = True
        num_rec = stats_dict.get("numRecords")
        dv_ref = _parse_dv_ref(add.get("deletionVector"))
        part_vals = {str(k): v for k, v in (add.get("partitionValues") or {}).items()}
        files_out.append(
            DeltaAddFile(
                file_path=resolved_p,
                raw_path=raw_p,
                partition_values=part_vals,
                size=int(add.get("size", 0)),
                num_records=int(num_rec) if num_rec is not None else None,
                tight_bounds=tight,
                stats=stats_dict,
                deletion_vector=dv_ref,
            )
        )

    return DeltaSnapshotState(
        version=target_ver,
        min_reader_version=min_r,
        min_writer_version=min_w,
        reader_features=r_feats,
        writer_features=w_feats,
        column_mapping_mode=cm_mode,
        type_widening_enabled=tw_enabled,
        deletion_vectors_enabled=dv_enabled,
        schema=schema,
        partition_columns=part_cols,
        configuration=cfg,
        active_files=tuple(files_out),
        has_non_tight_bounds=has_non_tight,
    )


def read_delta_table(
    table_path: Path,
    *,
    version: int | None = None,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> DeltaReadResult:
    """Reconstruct exact logical rows of a Delta Lake version directly from _delta_log & Parquet."""
    root = table_path.resolve()
    try:
        snap = load_delta_snapshot_state(root, version=version)
    except SpecViolationError as exc:
        return DeltaReadResult(
            verdict=Verdict.INCORRECT,
            schema=None,
            rows=[],
            snapshot_state=None,
            file_audits={},
            detail=f"Delta spec/security violation: {exc}",
            witness={"kind": "spec_violation", "code": exc.code, "witness": exc.witness},
        )
    except ValueError as exc:
        return DeltaReadResult(
            verdict=Verdict.UNSUPPORTED,
            schema=None,
            rows=[],
            snapshot_state=None,
            file_audits={},
            detail=f"Unsupported Delta feature: {exc}",
        )
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        return DeltaReadResult(
            verdict=Verdict.INCONCLUSIVE,
            schema=None,
            rows=[],
            snapshot_state=None,
            file_audits={},
            detail=f"Failed loading Delta log: {exc}",
        )

    schema = snap.schema
    if schema.has_unsupported():
        return DeltaReadResult(
            verdict=Verdict.UNSUPPORTED,
            schema=schema,
            rows=[],
            snapshot_state=snap,
            file_audits={},
            detail=f"Delta schema contains unsupported types: {schema.unsupported_fields()}",
        )

    all_rows: list[dict[str, Any]] = []
    file_audits: dict[str, ParquetAuditReport] = {}

    for df in snap.active_files:
        read_res = read_parquet_file_pushdown_free(
            df.file_path,
            target_schema=schema,
            column_mapping_mode=snap.column_mapping_mode,
            widen_types=True,
            backfill_defaults=False,
            canonical_mode=canonical_mode,
        )
        if read_res.audit is not None:
            file_audits[str(df.file_path)] = read_res.audit
        if read_res.verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
            return DeltaReadResult(
                verdict=read_res.verdict,
                schema=schema,
                rows=[],
                snapshot_state=snap,
                file_audits=file_audits,
                detail=f"Failed reading Delta data file {df.file_path.name}: {read_res.detail}",
                witness=read_res.witness,
            )

        deleted_pos: set[int] = set()
        if df.deletion_vector is not None:
            try:
                deleted_pos = _read_delta_dv_positions(df.deletion_vector, root)
            except SpecViolationError as exc:
                return DeltaReadResult(
                    verdict=Verdict.INCORRECT,
                    schema=schema,
                    rows=[],
                    snapshot_state=snap,
                    file_audits=file_audits,
                    detail=f"Invalid Delta Deletion Vector: {exc}",
                    witness={"kind": "spec_violation", "code": exc.code, "witness": exc.witness},
                )

        # Authoritative partitionValues injection (`""` -> SQL NULL)
        part_overrides: dict[str, Any] = {}
        for pcol in snap.partition_columns:
            fld = schema.field_by_name(pcol)
            if fld is None:
                continue
            key_in_pv = pcol
            if snap.column_mapping_mode != "none" and fld.physical_name and fld.physical_name in df.partition_values:
                key_in_pv = fld.physical_name
            if key_in_pv in df.partition_values:
                part_overrides[pcol] = _parse_delta_partition_value(df.partition_values[key_in_pv], fld.logical_type)

        for idx, row in enumerate(read_res.rows):
            if idx in deleted_pos:
                continue
            if part_overrides:
                row = {**row, **part_overrides}
            all_rows.append(row)

    return DeltaReadResult(
        verdict=Verdict.VERIFIED_WITHIN_SCOPE,
        schema=schema,
        rows=all_rows,
        snapshot_state=snap,
        file_audits=file_audits,
        detail=f"reconstructed {len(all_rows)} live Delta v{snap.version} rows",
    )
