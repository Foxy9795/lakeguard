"""Direct specification-faithful Apache Iceberg (v1/v2/v3) metadata & delete reconstructor.

Parses metadata.json, Avro manifest-lists/manifests, Puffin DVs, position deletes, and
equality deletes completely independently of PyIceberg's query/filter planner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
import io
import json
from pathlib import Path
import re
import struct
from typing import Any
import uuid
import zlib

import pyroaring
import zstandard

from lakeguard.core.canonical import (
    CanonicalMode,
    ExactTime,
    ExactTimestampNTZ,
    ExactTimestampTZ,
    SpecViolationError,
    _civil_from_days,
    canonical_encode,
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
    TimeType,
    UnsupportedType,
    UuidType,
)
from lakeguard.core.verdict import Verdict
from lakeguard.oracle.parquet_reader import (
    ParquetAuditReport,
    _widen_value,
    read_parquet_file_pushdown_free,
)

_AVRO_MAGIC = b"Obj\x01"
_DECIMAL_RE = re.compile(r"^decimal\(\s*(\d+)\s*,\s*(\d+)\s*\)$")
_FIXED_RE = re.compile(r"^fixed\[\s*(\d+)\s*\]$")
_PUFFIN_MAGIC = b"PFA1"
_ICEBERG_DV_MAGIC = 0xD1D33964


def _normalize_uri_to_path(uri_or_path: str, table_root: Path) -> Path:
    raw = uri_or_path.strip()
    if raw.startswith("file:///"):
        # Handle both file:///C:/... (Windows) and file:///tmp/... (POSIX)
        stripped = raw[len("file:///") :]
        if len(stripped) >= 2 and stripped[1] == ":":
            p = Path(stripped)
        elif stripped.startswith("/"):
            p = Path(stripped)
        else:
            p = Path("/" + stripped) if not Path(stripped).is_absolute() and ":" not in stripped else Path(stripped)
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
            f"Path {uri_or_path!r} escapes declared table root {root_resolved}",
            witness={"path": uri_or_path, "table_root": str(root_resolved)},
        )
    return resolved


class _AvroBinaryDecoder:
    """Pure-Python Avro binary datum decoder driven by an Avro JSON schema."""

    def __init__(self, data: bytes, named_schemas: dict[str, Any] | None = None) -> None:
        self._data = data
        self._pos = 0
        self._len = len(data)
        self._named: dict[str, Any] = named_schemas if named_schemas is not None else {}

    def _u8(self) -> int:
        b = self._data[self._pos]
        self._pos += 1
        return b

    def _read_bytes(self, n: int) -> bytes:
        out = self._data[self._pos : self._pos + n]
        if len(out) != n:
            raise ValueError("Unexpected EOF in Avro stream")
        self._pos += n
        return out

    def read_long(self) -> int:
        b = self._u8()
        n = b & 0x7F
        shift = 7
        while b & 0x80:
            b = self._u8()
            n |= (b & 0x7F) << shift
            shift += 7
        return (n >> 1) ^ -(n & 1)

    def read_boolean(self) -> bool:
        return self._u8() != 0

    def read_float(self) -> float:
        return struct.unpack("<f", self._read_bytes(4))[0]

    def read_double(self) -> float:
        return struct.unpack("<d", self._read_bytes(8))[0]

    def read_bytes_val(self) -> bytes:
        n = self.read_long()
        return self._read_bytes(n)

    def read_string(self) -> str:
        return self.read_bytes_val().decode("utf-8")

    def _register_named(self, schema: Any) -> None:
        if isinstance(schema, dict):
            stype = schema.get("type")
            if stype in ("record", "enum", "fixed") and "name" in schema:
                self._named[schema["name"]] = schema
            if stype == "record":
                for fld in schema.get("fields", []):
                    self._register_named(fld["type"])
            elif stype == "array":
                self._register_named(schema["items"])
            elif stype == "map":
                self._register_named(schema["values"])
        elif isinstance(schema, list):
            for branch in schema:
                self._register_named(branch)

    def read_datum(self, schema: Any) -> Any:
        if isinstance(schema, str):
            if schema in self._named:
                return self.read_datum(self._named[schema])
            if schema == "null":
                return None
            if schema == "boolean":
                return self.read_boolean()
            if schema in ("int", "long"):
                return self.read_long()
            if schema == "float":
                return self.read_float()
            if schema == "double":
                return self.read_double()
            if schema == "bytes":
                return self.read_bytes_val()
            if schema == "string":
                return self.read_string()
            raise ValueError(f"Unknown Avro primitive schema: {schema!r}")

        if isinstance(schema, list):
            idx = self.read_long()
            return self.read_datum(schema[idx])

        if isinstance(schema, dict):
            stype = schema["type"]
            if stype == "record":
                rec: dict[str, Any] = {}
                for fld in schema["fields"]:
                    rec[fld["name"]] = self.read_datum(fld["type"])
                return rec
            if stype == "array":
                items: list[Any] = []
                while True:
                    cnt = self.read_long()
                    if cnt == 0:
                        return items
                    if cnt < 0:
                        cnt = -cnt
                        _byte_size = self.read_long()
                    for _ in range(cnt):
                        items.append(self.read_datum(schema["items"]))
            if stype == "map":
                mp: dict[str, Any] = {}
                while True:
                    cnt = self.read_long()
                    if cnt == 0:
                        return mp
                    if cnt < 0:
                        cnt = -cnt
                        _byte_size = self.read_long()
                    for _ in range(cnt):
                        k = self.read_string()
                        v = self.read_datum(schema["values"])
                        mp[k] = v
            if stype == "enum":
                return schema["symbols"][self.read_long()]
            if stype == "fixed":
                return self._read_bytes(schema["size"])
            return self.read_datum(stype)

        raise ValueError(f"Invalid Avro schema node: {schema!r}")


def _read_avro_ocf(path: Path) -> list[dict[str, Any]]:
    """Pure-Python passive Avro Object Container File reader (null/deflate/zstandard)."""
    raw = path.read_bytes()
    if raw[:4] != _AVRO_MAGIC:
        raise SpecViolationError("AVRO_BAD_MAGIC", f"Invalid Avro OCF magic in {path.name}")
    dec = _AvroBinaryDecoder(raw[4:])
    header_meta = dec.read_datum({"type": "map", "values": "bytes"})
    sync_marker = dec._read_bytes(16)

    codec_b = header_meta.get("avro.codec", b"null")
    codec = codec_b.decode("utf-8") if isinstance(codec_b, bytes) else str(codec_b)
    if codec == "snappy":
        # Passive container fallback only (no query/planner calls)
        from pyiceberg.avro.file import AvroFile
        from pyiceberg.io.pyarrow import PyArrowFileIO

        io_impl = PyArrowFileIO()
        with AvroFile(io_impl.new_input(str(path))) as af:
            return [dict(r) for r in af]

    schema_json = json.loads(header_meta["avro.schema"].decode("utf-8"))
    records: list[dict[str, Any]] = []
    while dec._pos < dec._len:
        obj_count = dec.read_long()
        block_bytes = dec.read_bytes_val()
        block_sync = dec._read_bytes(16)
        if block_sync != sync_marker:
            raise SpecViolationError("AVRO_SYNC_MISMATCH", f"Avro sync marker mismatch in {path.name}")
        if codec == "null":
            uncompressed = block_bytes
        elif codec == "deflate":
            uncompressed = zlib.decompress(block_bytes, -zlib.MAX_WBITS)
        elif codec == "zstandard":
            uncompressed = zstandard.ZstdDecompressor().decompress(block_bytes)
        else:
            raise ValueError(f"Unsupported Avro codec {codec!r} in {path.name}")

        bdec = _AvroBinaryDecoder(uncompressed)
        bdec._register_named(schema_json)
        for _ in range(obj_count):
            records.append(bdec.read_datum(schema_json))
    return records


def _parse_iceberg_default(raw_val: Any, logical_type: LogicalType) -> Any:
    if raw_val is None:
        return None
    if isinstance(logical_type, DecimalType):
        return Decimal(str(raw_val)).quantize(Decimal(10) ** (-logical_type.scale))
    if isinstance(logical_type, DateType) and isinstance(raw_val, str):
        return date.fromisoformat(raw_val)
    if isinstance(logical_type, TimestampType) and isinstance(raw_val, str):
        dt = datetime.fromisoformat(raw_val.replace("Z", "+00:00"))
        if logical_type.is_tz:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return ExactTimestampTZ.from_datetime(dt, unit=logical_type.unit)
        return ExactTimestampNTZ.from_datetime(dt.replace(tzinfo=None), unit=logical_type.unit)
    if isinstance(logical_type, BinaryType) and isinstance(raw_val, str):
        return bytes.fromhex(raw_val)
    if isinstance(logical_type, UuidType) and isinstance(raw_val, str):
        return uuid.UUID(raw_val)
    if isinstance(logical_type, StructType) and isinstance(raw_val, dict):
        return {
            f.name: _parse_iceberg_default(raw_val.get(f.name), f.logical_type)
            for f in logical_type.fields
        }
    if isinstance(logical_type, ListType) and isinstance(raw_val, list):
        return [_parse_iceberg_default(v, logical_type.element.logical_type) for v in raw_val]
    return raw_val


def _parse_iceberg_type(raw_type: Any) -> LogicalType:
    if isinstance(raw_type, str):
        t = raw_type.strip().lower()
        if t == "boolean":
            return BoolType()
        if t == "int":
            return IntType(bits=32, signed=True)
        if t == "long":
            return IntType(bits=64, signed=True)
        if t == "float":
            return FloatType(bits=32)
        if t == "double":
            return FloatType(bits=64)
        if t == "date":
            return DateType()
        if t == "time":
            return TimeType(unit="us")
        if t == "timestamp":
            return TimestampType(unit="us", tz=None)
        if t == "timestamp_ns":
            return TimestampType(unit="ns", tz=None)
        if t == "timestamptz":
            return TimestampType(unit="us", tz="UTC")
        if t == "timestamptz_ns":
            return TimestampType(unit="ns", tz="UTC")
        if t == "string":
            return StringType()
        if t == "binary":
            return BinaryType()
        if t == "uuid":
            return UuidType()
        m_dec = _DECIMAL_RE.match(t)
        if m_dec:
            p, s = int(m_dec.group(1)), int(m_dec.group(2))
            if 1 <= p <= 38 and 0 <= s <= p:
                return DecimalType(precision=p, scale=s)
            return UnsupportedType(raw_type)
        m_fix = _FIXED_RE.match(t)
        if m_fix:
            return BinaryType()
        return UnsupportedType(raw_type)

    if isinstance(raw_type, dict):
        kind = raw_type.get("type")
        if kind == "struct":
            fields = tuple(_parse_iceberg_field(f) for f in raw_type.get("fields", []))
            return StructType(fields=fields)
        if kind == "list":
            elem_type = _parse_iceberg_type(raw_type["element"])
            elem = FieldSpec(
                field_id=int(raw_type["element-id"]),
                name="element",
                logical_type=elem_type,
                nullable=not bool(raw_type.get("element-required", False)),
            )
            return ListType(element=elem)
        if kind == "map":
            k_type = _parse_iceberg_type(raw_type["key"])
            v_type = _parse_iceberg_type(raw_type["value"])
            k_spec = FieldSpec(field_id=int(raw_type["key-id"]), name="key", logical_type=k_type, nullable=False)
            v_spec = FieldSpec(
                field_id=int(raw_type["value-id"]),
                name="value",
                logical_type=v_type,
                nullable=not bool(raw_type.get("value-required", False)),
            )
            return MapType(key=k_spec, value=v_spec)
        return UnsupportedType(str(kind))
    return UnsupportedType(str(raw_type))


def _parse_iceberg_field(raw_field: dict[str, Any]) -> FieldSpec:
    ltype = _parse_iceberg_type(raw_field["type"])
    init_def = _parse_iceberg_default(raw_field.get("initial-default"), ltype)
    write_def = _parse_iceberg_default(raw_field.get("write-default"), ltype)
    return FieldSpec(
        field_id=int(raw_field["id"]),
        name=str(raw_field["name"]),
        logical_type=ltype,
        nullable=not bool(raw_field.get("required", False)),
        initial_default=init_def,
        write_default=write_def,
    )


def parse_iceberg_schema(raw_schema: dict[str, Any]) -> SchemaSpec:
    fields = tuple(_parse_iceberg_field(f) for f in raw_schema.get("fields", []))
    return SchemaSpec(fields=fields, schema_id=int(raw_schema.get("schema-id", 0)))


@dataclass(frozen=True, slots=True)
class IcebergPartitionField:
    source_id: int
    field_id: int
    name: str
    transform: str


@dataclass(frozen=True, slots=True)
class IcebergPartitionSpec:
    spec_id: int
    fields: tuple[IcebergPartitionField, ...]

    @property
    def is_unpartitioned(self) -> bool:
        return len(self.fields) == 0 or all(f.transform.lower() == "void" for f in self.fields)


@dataclass(frozen=True, slots=True)
class IcebergDataFile:
    """Iceberg data/delete file metadata extracted directly from manifest Avro."""

    file_path: Path
    raw_file_path: str
    content: str  # DATA, POSITION_DELETES, EQUALITY_DELETES
    file_format: str
    spec_id: int
    partition: tuple[tuple[str, Any], ...]
    record_count: int
    file_size_in_bytes: int
    data_seq: int
    equality_ids: tuple[int, ...] = ()
    null_value_counts: dict[int, int] = field(default_factory=dict)
    nan_value_counts: dict[int, int] = field(default_factory=dict)
    lower_bounds: dict[int, bytes] = field(default_factory=dict)
    upper_bounds: dict[int, bytes] = field(default_factory=dict)
    referenced_data_file: str | None = None
    content_offset: int | None = None
    content_size_in_bytes: int | None = None
    added_snapshot_id: int | None = None


@dataclass(frozen=True, slots=True)
class IcebergSnapshotState:
    format_version: int
    snapshot_id: int | None
    sequence_number: int
    schema: SchemaSpec
    all_schemas: dict[int, SchemaSpec]
    partition_specs: dict[int, IcebergPartitionSpec]
    data_files: tuple[IcebergDataFile, ...]
    position_delete_files: tuple[IcebergDataFile, ...]
    equality_delete_files: tuple[IcebergDataFile, ...]
    dv_files: tuple[IcebergDataFile, ...]
    name_mapping: dict[str, int] | None = None
    snapshot_schemas: dict[int, int] = field(default_factory=dict)
    name_mapping_conflicts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IcebergReadResult:
    verdict: Verdict
    schema: SchemaSpec | None
    rows: list[dict[str, Any]]
    snapshot_state: IcebergSnapshotState | None
    file_audits: dict[str, ParquetAuditReport]
    detail: str
    witness: dict[str, Any] | None = None


def _resolve_metadata_json_path(metadata_or_root: Path, table_root: Path | None) -> tuple[Path, Path]:
    p = metadata_or_root.resolve()
    if p.is_file():
        root = table_root.resolve() if table_root is not None else p.parent.parent
        return p, root
    root = table_root.resolve() if table_root is not None else p
    meta_dir = p / "metadata"
    hint = meta_dir / "version-hint.text"
    if hint.exists():
        ver_str = hint.read_text(encoding="utf-8").strip()
        cand = meta_dir / f"v{ver_str}.metadata.json"
        if cand.exists():
            return cand, root
    cands = sorted(meta_dir.glob("*.metadata.json"), key=lambda x: x.stat().st_mtime)
    if not cands:
        raise FileNotFoundError(f"No Iceberg *.metadata.json found under {meta_dir}")
    return cands[-1], root


def _build_fid_index_paths(schema: SchemaSpec) -> dict[int, tuple[tuple[str, ...], LogicalType]]:
    """Map every field_id (including nested struct leaf fields) to its name path & LogicalType."""
    out: dict[int, tuple[tuple[str, ...], LogicalType]] = {}

    def walk(fields: tuple[FieldSpec, ...], prefix: tuple[str, ...]) -> None:
        for f in fields:
            path = prefix + (f.name,)
            out[f.field_id] = (path, f.logical_type)
            if isinstance(f.logical_type, StructType):
                walk(f.logical_type.fields, path)

    walk(schema.fields, ())
    return out


def _extract_value_by_path_null_expanded(row: dict[str, Any], path: tuple[str, ...]) -> Any:
    """Iceberg null-parent-struct expansion: if parent struct is None, nested leaf expands to None."""
    cur: Any = row
    for seg in path:
        if cur is None:
            return None
        if isinstance(cur, dict):
            cur = cur.get(seg)
        else:
            return None
    return cur


def _read_puffin_dv_positions(dv_file: IcebergDataFile) -> set[int]:
    """Decode Iceberg v3 Puffin deletion-vector-v1 Roaring64 bitmap positions."""
    raw = dv_file.file_path.read_bytes()
    if dv_file.content_offset is not None and dv_file.content_size_in_bytes is not None:
        blob = raw[dv_file.content_offset : dv_file.content_offset + dv_file.content_size_in_bytes]
    else:
        blob = raw

    # Handle Iceberg v3 deletion-vector-v1 envelope: [4B BE len][4B BE 0xD1D33964][Roaring64][4B BE CRC32]
    if len(blob) >= 12 and struct.unpack(">I", blob[4:8])[0] == _ICEBERG_DV_MAGIC:
        inner_len = struct.unpack(">I", blob[:4])[0]
        roaring_bytes = blob[4 + 4 : 4 + inner_len]
        bm = pyroaring.BitMap64.deserialize(roaring_bytes)
        return set(bm)

    # Also support Puffin file footer parsing if content_offset omitted
    if raw[:4] == _PUFFIN_MAGIC and raw[-4:] == _PUFFIN_MAGIC and len(raw) >= 16:
        footer_len = struct.unpack("<I", raw[-12:-8])[0]
        footer_start = len(raw) - 12 - footer_len
        footer = json.loads(raw[footer_start : footer_start + footer_len].decode("utf-8"))
        for bmeta in footer.get("blobs", []):
            if bmeta.get("type") == "deletion-vector-v1":
                ref = (bmeta.get("properties") or {}).get("referenced-data-file")
                if dv_file.referenced_data_file and ref and ref != dv_file.referenced_data_file:
                    continue
                off = int(bmeta["offset"])
                sz = int(bmeta["length"])
                sub = raw[off : off + sz]
                if len(sub) >= 12 and struct.unpack(">I", sub[4:8])[0] == _ICEBERG_DV_MAGIC:
                    inner_len = struct.unpack(">I", sub[:4])[0]
                    bm = pyroaring.BitMap64.deserialize(sub[8 : 4 + inner_len])
                else:
                    bm = pyroaring.BitMap64.deserialize(sub)
                return set(bm)

    # Direct portable Roaring64 bytes
    bm = pyroaring.BitMap64.deserialize(blob)
    return set(bm)


def _decode_partition_tuple(raw_part: Any) -> tuple[tuple[str, Any], ...]:
    if isinstance(raw_part, dict):
        return tuple(sorted(raw_part.items(), key=lambda kv: kv[0]))
    if raw_part is None:
        return ()
    return (("_raw", raw_part),)


def load_iceberg_snapshot_state(
    metadata_or_root: Path,
    *,
    snapshot_id: int | None = None,
    ref: str | None = None,
    table_root: Path | None = None,
) -> IcebergSnapshotState:
    """Parse Iceberg metadata.json + Avro manifest-list & manifests into IcebergSnapshotState."""
    meta_path, root = _resolve_metadata_json_path(metadata_or_root, table_root)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fmt_ver = int(meta.get("format-version", 1))
    if fmt_ver not in (1, 2, 3):
        raise ValueError(f"Unsupported Iceberg format-version: {fmt_ver}")

    all_schemas: dict[int, SchemaSpec] = {}
    if fmt_ver == 1 and "schema" in meta:
        sch = parse_iceberg_schema(meta["schema"])
        all_schemas[sch.schema_id] = sch
    for raw_s in meta.get("schemas", []):
        sch = parse_iceberg_schema(raw_s)
        all_schemas[sch.schema_id] = sch

    cur_schema_id = int(meta.get("current-schema-id", next(iter(all_schemas), 0)))

    part_specs: dict[int, IcebergPartitionSpec] = {}
    for raw_ps in meta.get("partition-specs", []):
        sid = int(raw_ps["spec-id"])
        pfields = tuple(
            IcebergPartitionField(
                source_id=int(pf["source-id"]),
                field_id=int(pf["field-id"]),
                name=str(pf["name"]),
                transform=str(pf["transform"]),
            )
            for pf in raw_ps.get("fields", [])
        )
        part_specs[sid] = IcebergPartitionSpec(spec_id=sid, fields=pfields)
    if not part_specs and "partition-spec" in meta:
        pfields = tuple(
            IcebergPartitionField(
                source_id=int(pf["source-id"]),
                field_id=int(pf["field-id"]),
                name=str(pf["name"]),
                transform=str(pf["transform"]),
            )
            for pf in meta.get("partition-spec", [])
        )
        part_specs[0] = IcebergPartitionSpec(spec_id=0, fields=pfields)

    name_mapping: dict[str, int] | None = None
    props = meta.get("properties") or {}
    if "schema.name-mapping.default" in props:
        raw_nm = json.loads(props["schema.name-mapping.default"])
        name_mapping = {str(name): int(entry["field-id"]) for entry in raw_nm for name in entry.get("names", [])}

    target_snap_id = snapshot_id
    if target_snap_id is None and ref is not None:
        ref_obj = (meta.get("refs") or {}).get(ref)
        if ref_obj is not None:
            target_snap_id = int(ref_obj["snapshot-id"])
    if target_snap_id is None:
        cid = meta.get("current-snapshot-id")
        if cid is not None and int(cid) != -1:
            target_snap_id = int(cid)

    if target_snap_id is None:
        return IcebergSnapshotState(
            format_version=fmt_ver,
            snapshot_id=None,
            sequence_number=int(meta.get("last-sequence-number", 0)),
            schema=all_schemas[cur_schema_id],
            all_schemas=all_schemas,
            partition_specs=part_specs,
            data_files=(),
            position_delete_files=(),
            equality_delete_files=(),
            dv_files=(),
            name_mapping=name_mapping,
        )

    snapshot_schemas = {
        int(s["snapshot-id"]): int(s["schema-id"])
        for s in meta.get("snapshots", [])
        if "snapshot-id" in s and "schema-id" in s
    }
    snap_obj = None
    for s in meta.get("snapshots", []):
        if int(s["snapshot-id"]) == target_snap_id:
            snap_obj = s
            break
    if snap_obj is None:
        raise KeyError(f"Snapshot {target_snap_id} not found in {meta_path}")

    snap_seq = int(snap_obj.get("sequence-number", 0))
    snap_schema_id = int(snap_obj.get("schema-id", cur_schema_id))
    active_schema = (
        all_schemas[cur_schema_id]
        if (snapshot_id is None and ref is None)
        else all_schemas.get(snap_schema_id, all_schemas[cur_schema_id])
    )

    ml_path = _normalize_uri_to_path(snap_obj["manifest-list"], root)
    manifest_records = _read_avro_ocf(ml_path)

    data_files: list[IcebergDataFile] = []
    pos_files: list[IcebergDataFile] = []
    eq_files: list[IcebergDataFile] = []
    dv_files: list[IcebergDataFile] = []

    for mrec in manifest_records:
        m_path = _normalize_uri_to_path(mrec["manifest_path"], root)
        m_seq = int(mrec.get("sequence_number") or snap_seq)
        m_spec_id = int(mrec.get("partition_spec_id", 0))
        entries = _read_avro_ocf(m_path)
        for entry in entries:
            status = int(entry.get("status", 1))
            if status == 2:  # DELETED
                continue
            entry_seq = entry.get("sequence_number")
            eff_seq = int(entry_seq) if entry_seq is not None else m_seq
            entry_snap_raw = entry.get("snapshot_id")
            added_snap = int(entry_snap_raw) if entry_snap_raw is not None else None
            df = entry["data_file"]
            raw_fp = str(df["file_path"])
            contained_fp = _normalize_uri_to_path(raw_fp, root)
            content_code = int(df.get("content", 0))
            fmt = str(df.get("file_format", "PARQUET")).upper()
            part_tup = _decode_partition_tuple(df.get("partition"))
            eq_ids = tuple(int(x) for x in (df.get("equality_ids") or ()))

            def _kv_map(raw_m: Any) -> dict[int, Any]:
                if isinstance(raw_m, dict):
                    return {int(k): v for k, v in raw_m.items()}
                if isinstance(raw_m, list):
                    return {int(item["key"]): item["value"] for item in raw_m if isinstance(item, dict) and "key" in item}
                return {}

            null_counts = {k: int(v) for k, v in _kv_map(df.get("null_value_counts")).items() if v is not None}
            nan_counts = {k: int(v) for k, v in _kv_map(df.get("nan_value_counts")).items() if v is not None}
            lower_b = {k: bytes(v) for k, v in _kv_map(df.get("lower_bounds")).items() if v is not None}
            upper_b = {k: bytes(v) for k, v in _kv_map(df.get("upper_bounds")).items() if v is not None}
            ref_df = df.get("referenced_data_file")
            if ref_df is not None:
                # Validate path containment on referenced_data_file too
                _normalize_uri_to_path(str(ref_df), root)

            content_str = {0: "DATA", 1: "POSITION_DELETES", 2: "EQUALITY_DELETES"}.get(content_code, "UNKNOWN")
            rec = IcebergDataFile(
                file_path=contained_fp,
                raw_file_path=raw_fp,
                content=content_str,
                file_format=fmt,
                spec_id=m_spec_id,
                partition=part_tup,
                record_count=int(df.get("record_count", 0)),
                file_size_in_bytes=int(df.get("file_size_in_bytes", 0)),
                data_seq=eff_seq,
                equality_ids=eq_ids,
                null_value_counts=null_counts,
                nan_value_counts=nan_counts,
                lower_bounds=lower_b,
                upper_bounds=upper_b,
                referenced_data_file=str(ref_df) if ref_df is not None else None,
                content_offset=df.get("content_offset"),
                content_size_in_bytes=df.get("content_size_in_bytes"),
                added_snapshot_id=added_snap,
            )
            if content_code == 0:
                data_files.append(rec)
            elif content_code == 1:
                if fmt == "PUFFIN" or rec.content_offset is not None:
                    dv_files.append(rec)
                else:
                    pos_files.append(rec)
            elif content_code == 2:
                eq_files.append(rec)
            else:
                raise SpecViolationError("ICEBERG_UNKNOWN_CONTENT", f"Unknown manifest content code {content_code}")

    nm_conflicts: list[str] = []
    if name_mapping:
        for rec_df in data_files:
            ws_id = snapshot_schemas.get(rec_df.added_snapshot_id) if rec_df.added_snapshot_id is not None else None
            write_sch = all_schemas.get(ws_id) if ws_id is not None else None
            if write_sch is None:
                continue
            for wf in write_sch.fields:
                mapped_fid = name_mapping.get(wf.name)
                if mapped_fid is not None and mapped_fid != wf.field_id:
                    nm_conflicts.append(
                        f"snapshot={rec_df.added_snapshot_id} wrote column {wf.name!r} as field_id={wf.field_id}, "
                        f"but schema.name-mapping.default maps {wf.name!r} to field_id={mapped_fid}"
                    )

    return IcebergSnapshotState(
        format_version=fmt_ver,
        snapshot_id=target_snap_id,
        sequence_number=snap_seq,
        schema=active_schema,
        all_schemas=all_schemas,
        partition_specs=part_specs,
        data_files=tuple(data_files),
        position_delete_files=tuple(pos_files),
        equality_delete_files=tuple(eq_files),
        dv_files=tuple(dv_files),
        name_mapping=name_mapping,
        snapshot_schemas=snapshot_schemas,
        name_mapping_conflicts=tuple(dict.fromkeys(nm_conflicts)),
    )


def _write_schema_name_mapping(write_schema: SchemaSpec) -> dict[str, int]:
    """Build write-time name -> field_id map for files lacking PARQUET:field_id."""
    out: dict[str, int] = {}

    def walk(fields: tuple[FieldSpec, ...], prefix: str) -> None:
        for f in fields:
            key = f"{prefix}.{f.name}" if prefix else f.name
            out[key] = f.field_id
            if isinstance(f.logical_type, StructType):
                walk(f.logical_type.fields, key)

    walk(write_schema.fields, "")
    return out


def _match_data_file_path(a_raw: str, b_path: Path, table_root: Path) -> bool:
    return _normalize_uri_to_path(a_raw, table_root) == b_path.resolve()


def read_iceberg_table(
    metadata_or_root: Path,
    *,
    snapshot_id: int | None = None,
    ref: str | None = None,
    table_root: Path | None = None,
    file_paths_filter: set[Path] | None = None,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> IcebergReadResult:
    """Reconstruct exact logical rows of an Iceberg v1/v2/v3 snapshot directly from storage."""
    try:
        meta_path, root = _resolve_metadata_json_path(metadata_or_root, table_root)
        snap_state = load_iceberg_snapshot_state(
            meta_path, snapshot_id=snapshot_id, ref=ref, table_root=root
        )
    except SpecViolationError as exc:
        return IcebergReadResult(
            verdict=Verdict.INCORRECT,
            schema=None,
            rows=[],
            snapshot_state=None,
            file_audits={},
            detail=f"Iceberg spec/security violation: {exc}",
            witness={"kind": "spec_violation", "code": exc.code, "witness": exc.witness},
        )
    except ValueError as exc:
        return IcebergReadResult(
            verdict=Verdict.UNSUPPORTED,
            schema=None,
            rows=[],
            snapshot_state=None,
            file_audits={},
            detail=f"Unsupported Iceberg table feature: {exc}",
        )
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        return IcebergReadResult(
            verdict=Verdict.INCONCLUSIVE,
            schema=None,
            rows=[],
            snapshot_state=None,
            file_audits={},
            detail=f"Failed to load Iceberg metadata: {exc}",
        )

    schema = snap_state.schema
    if schema.has_unsupported():
        return IcebergReadResult(
            verdict=Verdict.UNSUPPORTED,
            schema=schema,
            rows=[],
            snapshot_state=snap_state,
            file_audits={},
            detail=f"Iceberg schema contains unsupported types: {schema.unsupported_fields()}",
        )

    fid_paths = _build_fid_index_paths(schema)

    # Index Puffin DVs by normalized data file path (subsuming prior file-scoped position deletes)
    dv_positions_by_file: dict[Path, set[int]] = {}
    for dv in snap_state.dv_files:
        if dv.referenced_data_file is None:
            return IcebergReadResult(
                verdict=Verdict.INCORRECT,
                schema=schema,
                rows=[],
                snapshot_state=snap_state,
                file_audits={},
                detail="Iceberg v3 Puffin DV missing required referenced_data_file",
            )
        ref_path = _normalize_uri_to_path(dv.referenced_data_file, root)
        positions = _read_puffin_dv_positions(dv)
        dv_positions_by_file.setdefault(ref_path, set()).update(positions)

    # Pre-decode position delete files
    pos_deletes_cache: dict[Path, dict[Path, set[int]]] = {}
    for pf in snap_state.position_delete_files:
        if pf.file_format != "PARQUET":
            return IcebergReadResult(
                verdict=Verdict.UNSUPPORTED,
                schema=schema,
                rows=[],
                snapshot_state=snap_state,
                file_audits={},
                detail=f"Unsupported delete file format: {pf.file_format}",
            )
        res_p = read_parquet_file_pushdown_free(pf.file_path, target_schema=None, canonical_mode=canonical_mode)
        if res_p.verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
            return IcebergReadResult(
                verdict=res_p.verdict,
                schema=schema,
                rows=[],
                snapshot_state=snap_state,
                file_audits={},
                detail=f"Failed reading position delete file {pf.file_path.name}: {res_p.detail}",
                witness=res_p.witness,
            )
        by_target: dict[Path, set[int]] = {}
        for r in res_p.rows:
            fp_str = r.get("file_path")
            pos_val = r.get("pos")
            if fp_str is not None and pos_val is not None:
                target_p = _normalize_uri_to_path(str(fp_str), root)
                by_target.setdefault(target_p, set()).add(int(pos_val))
        pos_deletes_cache[pf.file_path] = by_target

    # Pre-decode equality delete files, normalizing keys to evolved schema types
    eq_deletes_cache: dict[Path, tuple[tuple[int, ...], set[bytes]]] = {}
    for ef in snap_state.equality_delete_files:
        if ef.file_format != "PARQUET":
            return IcebergReadResult(
                verdict=Verdict.UNSUPPORTED,
                schema=schema,
                rows=[],
                snapshot_state=snap_state,
                file_audits={},
                detail=f"Unsupported equality delete file format: {ef.file_format}",
            )
        res_e = read_parquet_file_pushdown_free(ef.file_path, target_schema=None, canonical_mode=canonical_mode)
        if res_e.verdict is not Verdict.VERIFIED_WITHIN_SCOPE or res_e.schema is None:
            return IcebergReadResult(
                verdict=res_e.verdict,
                schema=schema,
                rows=[],
                snapshot_state=snap_state,
                file_audits={},
                detail=f"Failed reading equality delete file {ef.file_path.name}: {res_e.detail}",
                witness=res_e.witness,
            )
        eq_fids = ef.equality_ids
        if not eq_fids:
            # Fallback to file schema field_ids if equality_ids omitted
            eq_fids = tuple(f.field_id for f in res_e.schema.fields)
        eq_file_fid_paths = _build_fid_index_paths(res_e.schema)

        key_set: set[bytes] = set()
        for erow in res_e.rows:
            key_parts: list[bytes] = []
            for fid in eq_fids:
                if fid not in fid_paths:
                    return IcebergReadResult(
                        verdict=Verdict.UNSUPPORTED,
                        schema=schema,
                        rows=[],
                        snapshot_state=snap_state,
                        file_audits={},
                        detail=f"Equality delete field_id={fid} not in active schema",
                    )
                _, evolved_type = fid_paths[fid]
                if fid in eq_file_fid_paths:
                    ef_path, ef_src_type = eq_file_fid_paths[fid]
                    raw_val = _extract_value_by_path_null_expanded(erow, ef_path)
                    norm_val = _widen_value(raw_val, ef_src_type, evolved_type)
                else:
                    # Fallback by evolved path name if file omitted field IDs
                    ev_path, _ = fid_paths[fid]
                    norm_val = _extract_value_by_path_null_expanded(erow, ev_path)
                # Use RELATIONAL_SQL so NaN == NaN and -0.0 == +0.0 per Iceberg equality semantics
                key_parts.append(canonical_encode(norm_val, evolved_type, CanonicalMode.RELATIONAL_SQL))
            key_set.add(b"".join(key_parts))
        eq_deletes_cache[ef.file_path] = (eq_fids, key_set)

    all_rows: list[dict[str, Any]] = []
    file_audits: dict[str, ParquetAuditReport] = {}

    for df in snap_state.data_files:
        if file_paths_filter is not None and df.file_path not in file_paths_filter:
            continue
        if df.file_format != "PARQUET":
            return IcebergReadResult(
                verdict=Verdict.UNSUPPORTED,
                schema=schema,
                rows=[],
                snapshot_state=snap_state,
                file_audits=file_audits,
                detail=f"Unsupported Iceberg data file format: {df.file_format}",
            )
        read_res = read_parquet_file_pushdown_free(
            df.file_path,
            target_schema=schema,
            name_mapping=snap_state.name_mapping,
            column_mapping_mode="none",
            widen_types=True,
            backfill_defaults=True,
            canonical_mode=canonical_mode,
        )
        if read_res.audit is not None and not read_res.audit.has_field_ids and df.added_snapshot_id is not None:
            ws_id = snap_state.snapshot_schemas.get(df.added_snapshot_id)
            write_sch = snap_state.all_schemas.get(ws_id) if ws_id is not None else None
            if write_sch is not None:
                # Re-resolve un-ID'd Parquet columns via the historical snapshot write schema
                # so name-reuse cannot hijack old columns even if schema.name-mapping.default drifted.
                write_nm = _write_schema_name_mapping(write_sch)
                eff_nm = {**(snap_state.name_mapping or {}), **write_nm}
                if eff_nm != (snap_state.name_mapping or {}):
                    read_res = read_parquet_file_pushdown_free(
                        df.file_path,
                        target_schema=schema,
                        name_mapping=eff_nm,
                        column_mapping_mode="none",
                        widen_types=True,
                        backfill_defaults=True,
                        canonical_mode=canonical_mode,
                    )
        if read_res.audit is not None:
            file_audits[str(df.file_path)] = read_res.audit
        if read_res.verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
            return IcebergReadResult(
                verdict=read_res.verdict,
                schema=schema,
                rows=[],
                snapshot_state=snap_state,
                file_audits=file_audits,
                detail=f"Failed decoding data file {df.file_path.name}: {read_res.detail}",
                witness=read_res.witness,
            )

        if len(read_res.rows) != df.record_count:
            return IcebergReadResult(
                verdict=Verdict.INCORRECT,
                schema=schema,
                rows=[],
                snapshot_state=snap_state,
                file_audits=file_audits,
                detail=(
                    f"Manifest record_count={df.record_count} != decoded Parquet row count={len(read_res.rows)} "
                    f"in {df.file_path.name}"
                ),
                witness={
                    "kind": "manifest_footer_count_mismatch",
                    "file": str(df.file_path),
                    "manifest_record_count": df.record_count,
                    "parquet_rows": len(read_res.rows),
                },
            )

        # Collect deleted row positions for `df`:
        deleted_positions: set[int] = set()
        has_dv = df.file_path in dv_positions_by_file
        if has_dv:
            deleted_positions.update(dv_positions_by_file[df.file_path])

        for pf in snap_state.position_delete_files:
            # When v3 DV exists for `df`, it subsumes prior file-scoped position deletes
            if has_dv and pf.referenced_data_file is not None and _match_data_file_path(pf.referenced_data_file, df.file_path, root):
                continue
            if df.data_seq <= pf.data_seq and pf.spec_id == df.spec_id and pf.partition == df.partition:
                if pf.referenced_data_file is None or _match_data_file_path(pf.referenced_data_file, df.file_path, root):
                    deleted_positions.update(pos_deletes_cache[pf.file_path].get(df.file_path, ()))

        # Collect applicable equality deletes: d.data_seq < e.data_seq
        bound_eq: list[tuple[tuple[int, ...], set[bytes]]] = []
        for ef in snap_state.equality_delete_files:
            if not (df.data_seq < ef.data_seq):
                continue
            ef_pspec = snap_state.partition_specs.get(ef.spec_id)
            is_unpart = ef_pspec.is_unpartitioned if ef_pspec is not None else (len(ef.partition) == 0)
            if is_unpart or (ef.spec_id == df.spec_id and ef.partition == df.partition):
                bound_eq.append(eq_deletes_cache[ef.file_path])

        for pos_idx, row in enumerate(read_res.rows):
            if pos_idx in deleted_positions:
                continue
            is_eq_deleted = False
            for eq_fids, key_set in bound_eq:
                row_key_parts: list[bytes] = []
                for fid in eq_fids:
                    path_segs, evolved_type = fid_paths[fid]
                    val = _extract_value_by_path_null_expanded(row, path_segs)
                    row_key_parts.append(canonical_encode(val, evolved_type, CanonicalMode.RELATIONAL_SQL))
                if b"".join(row_key_parts) in key_set:
                    is_eq_deleted = True
                    break
            if not is_eq_deleted:
                all_rows.append(row)

    return IcebergReadResult(
        verdict=Verdict.VERIFIED_WITHIN_SCOPE,
        schema=schema,
        rows=all_rows,
        snapshot_state=snap_state,
        file_audits=file_audits,
        detail=f"reconstructed {len(all_rows)} live Iceberg v{snap_state.format_version} rows",
    )
