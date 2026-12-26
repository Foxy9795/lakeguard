"""Materialization of deterministic GeneratedHistory specs into real Iceberg, Delta, and Parquet tables."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
import io
import json
import math
from pathlib import Path
import struct
import time
from typing import Any, Callable
import uuid
import zlib

import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.manifest import (
    DataFile,
    DataFileContent,
    FileFormat,
    ManifestContent,
    ManifestEntry,
    ManifestEntryStatus,
    ManifestWriterV2,
    write_manifest_list,
)
from pyiceberg.partitioning import PartitionField, PartitionSpec as IcePartitionSpec
from pyiceberg.schema import Schema as IceSchema
from pyiceberg.table.refs import MAIN_BRANCH, SnapshotRefType
from pyiceberg.table.snapshots import Operation, Snapshot, Summary
from pyiceberg.table.update import (
    AddPartitionSpecUpdate,
    AddSnapshotUpdate,
    AssertRefSnapshotId,
    SetCurrentSchemaUpdate,
    SetDefaultSpecUpdate,
    SetSnapshotRefUpdate,
)
from pyiceberg.transforms import (
    BucketTransform,
    DayTransform,
    HourTransform,
    IdentityTransform,
    MonthTransform,
    TruncateTransform,
    VoidTransform,
    YearTransform,
)
from pyiceberg.typedef import Record
from pyiceberg.types import (
    BinaryType as IceBinaryType,
    BooleanType as IceBooleanType,
    DateType as IceDateType,
    DecimalType as IceDecimalType,
    DoubleType as IceDoubleType,
    FloatType as IceFloatType,
    IcebergType,
    IntegerType as IceIntegerType,
    ListType as IceListType,
    LongType as IceLongType,
    MapType as IceMapType,
    NestedField,
    StringType as IceStringType,
    StructType as IceStructType,
    TimestampType as IceTimestampType,
    TimestamptzType as IceTimestamptzType,
    TimeType as IceTimeType,
    UUIDType as IceUUIDType,
)
import pyroaring

from lakeguard.core.canonical import ExactTime, ExactTimestampNTZ, ExactTimestampTZ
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
    UuidType,
)
from lakeguard.history.generator import (
    AddColumn,
    CompactFiles,
    CreateTable,
    DeleteDV,
    DeleteEquality,
    DeletePosition,
    DropColumn,
    EvolvePartition,
    GeneratedHistory,
    HistoryConfig,
    InsertBatch,
    RenameColumn,
    Restore,
    RewritePositionDeletes,
    Rollback,
    SplitKind,
    TableFormat,
    UpdateRows,
    WidenType,
    generate_table_history,
)
from lakeguard.oracle.delta_reader import _DELTA_DV_MAGIC
from lakeguard.oracle.partitions import apply_partition_transform
from lakeguard.oracle.table_state import ReferenceTableState

_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
_Z85_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#"
_PUFFIN_MAGIC = b"PFA1"
_ICEBERG_DV_MAGIC = 0xD1D33964


def _uri_to_local_path(uri_or_path: str) -> Path:
    raw = uri_or_path.strip()
    if raw.startswith("file:///"):
        rest = raw[len("file:///") :]
        if len(rest) >= 2 and rest[1] == ":":
            return Path(rest).resolve()
        return Path("/" + rest).resolve()
    if raw.startswith("file://"):
        return Path(raw[len("file://") :]).resolve()
    return Path(raw).resolve()


def _path_to_file_uri(path: Path) -> str:
    p = path.resolve().as_posix()
    return f"file://{p}"


def _z85_encode(raw: bytes) -> str:
    rem = len(raw) % 4
    padded = raw if rem == 0 else (raw + b"\x00" * (4 - rem))
    out: list[str] = []
    for i in range(0, len(padded), 4):
        val = struct.unpack(">I", padded[i : i + 4])[0]
        digits: list[str] = []
        for _ in range(5):
            val, r = divmod(val, 85)
            digits.append(_Z85_CHARS[r])
        out.append("".join(reversed(digits)))
    res = "".join(out)
    if rem:
        drop = 4 - rem
        res = res[:-drop]
    return res


# ---------------------------------------------------------------------------
# Pure-Python Avro OCF Writer (supports Iceberg v2/v3 manifests + Puffin DVs)
# ---------------------------------------------------------------------------


def _avro_encode_long(n: int) -> bytes:
    zz = (n << 1) ^ (n >> 63)
    out = bytearray()
    while (zz & ~0x7F) != 0:
        out.append((zz & 0x7F) | 0x80)
        zz >>= 7
    out.append(zz & 0x7F)
    return bytes(out)


def _avro_encode_bytes(data: bytes) -> bytes:
    return _avro_encode_long(len(data)) + data


def _avro_encode_str(text: str) -> bytes:
    return _avro_encode_bytes(text.encode("utf-8"))


def _avro_encode_datum(datum: Any, schema: Any, named: dict[str, Any]) -> bytes:
    if isinstance(schema, str):
        if schema == "null":
            return b""
        if schema == "boolean":
            return b"\x01" if datum else b"\x00"
        if schema in ("int", "long"):
            return _avro_encode_long(int(datum))
        if schema == "float":
            return struct.pack("<f", float(datum))
        if schema == "double":
            return struct.pack("<d", float(datum))
        if schema == "bytes":
            return _avro_encode_bytes(bytes(datum))
        if schema == "string":
            return _avro_encode_str(str(datum))
        if schema in named:
            return _avro_encode_datum(datum, named[schema], named)
        raise ValueError(f"Unknown Avro named schema {schema!r}")

    if isinstance(schema, list):
        if datum is None:
            for idx, branch in enumerate(schema):
                if branch == "null":
                    return _avro_encode_long(idx)
            raise ValueError(f"Null datum cannot match union {schema}")
        for idx, branch in enumerate(schema):
            if branch != "null":
                return _avro_encode_long(idx) + _avro_encode_datum(datum, branch, named)
        raise ValueError(f"No non-null branch in union {schema}")

    if isinstance(schema, dict):
        if "name" in schema and schema.get("type") in ("record", "fixed"):
            named[schema["name"]] = schema
        t = schema.get("type")
        if t == "record":
            if not isinstance(datum, dict):
                raise TypeError(f"Expected dict for record {schema.get('name')}, got {type(datum)}")
            buf = bytearray()
            for fld in schema["fields"]:
                buf.extend(_avro_encode_datum(datum.get(fld["name"]), fld["type"], named))
            return bytes(buf)
        if t == "array":
            items = list(datum or [])
            if not items:
                return _avro_encode_long(0)
            buf = bytearray(_avro_encode_long(len(items)))
            for it in items:
                buf.extend(_avro_encode_datum(it, schema["items"], named))
            buf.extend(_avro_encode_long(0))
            return bytes(buf)
        if t == "map":
            m = dict(datum or {})
            if not m:
                return _avro_encode_long(0)
            buf = bytearray(_avro_encode_long(len(m)))
            for k, v in m.items():
                buf.extend(_avro_encode_str(str(k)))
                buf.extend(_avro_encode_datum(v, schema["values"], named))
            buf.extend(_avro_encode_long(0))
            return bytes(buf)
        if t == "fixed":
            sz = int(schema["size"])
            b = bytes(datum)
            if len(b) != sz:
                raise ValueError(f"Fixed size mismatch: {len(b)} != {sz}")
            return b
        return _avro_encode_datum(datum, t, named)
    raise TypeError(f"Unsupported Avro schema node: {schema!r}")


def _write_avro_ocf(path: Path, avro_schema: dict[str, Any], records: list[dict[str, Any]], meta: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sync = uuid.uuid4().bytes
    header_meta: dict[str, bytes] = {
        "avro.schema": json.dumps(avro_schema).encode("utf-8"),
        "avro.codec": b"null",
    }
    if meta:
        for k, v in meta.items():
            header_meta[str(k)] = str(v).encode("utf-8")

    named: dict[str, Any] = {}
    block_buf = bytearray()
    for rec in records:
        block_buf.extend(_avro_encode_datum(rec, avro_schema, named))

    out = bytearray(b"Obj\x01")
    out.extend(_avro_encode_long(len(header_meta)))
    for k, v in header_meta.items():
        out.extend(_avro_encode_str(k))
        out.extend(_avro_encode_bytes(v))
    out.extend(_avro_encode_long(0))
    out.extend(sync)
    if records:
        out.extend(_avro_encode_long(len(records)))
        out.extend(_avro_encode_long(len(block_buf)))
        out.extend(block_buf)
        out.extend(sync)
    path.write_bytes(bytes(out))


# ---------------------------------------------------------------------------
# LogicalType <-> PyArrow / PyIceberg / Delta conversions
# ---------------------------------------------------------------------------


def _logical_to_pa_type(
    lt: LogicalType,
    *,
    physical_names: bool = False,
    include_fid_meta: bool = True,
    collection_element_fids: bool = True,
) -> pa.DataType:
    if isinstance(lt, BoolType):
        return pa.bool_()
    if isinstance(lt, IntType):
        if lt.signed:
            return {8: pa.int8(), 16: pa.int16(), 32: pa.int32(), 64: pa.int64()}[lt.bits]
        return {8: pa.uint8(), 16: pa.uint16(), 32: pa.uint32(), 64: pa.uint64()}[lt.bits]
    if isinstance(lt, FloatType):
        return pa.float32() if lt.bits <= 32 else pa.float64()
    if isinstance(lt, DecimalType):
        return pa.decimal128(lt.precision, lt.scale)
    if isinstance(lt, StringType):
        return pa.string()
    if isinstance(lt, BinaryType):
        return pa.binary()
    if isinstance(lt, DateType):
        return pa.date32()
    if isinstance(lt, TimeType):
        return pa.time64(lt.unit if lt.unit in ("us", "ns") else "us")
    if isinstance(lt, TimestampType):
        u = lt.unit if lt.unit in ("us", "ns", "ms", "s") else "us"
        return pa.timestamp(u, tz=lt.tz)
    if isinstance(lt, UuidType):
        return pa.binary(16)
    if isinstance(lt, StructType):
        return pa.struct(
            [
                _field_to_pa_field(
                    f,
                    override_name=((f.physical_name or f"col_{f.field_id}") if physical_names else f.name),
                    physical_names=physical_names,
                    include_fid_meta=include_fid_meta,
                    collection_element_fids=collection_element_fids,
                )
                for f in lt.fields
            ]
        )
    if isinstance(lt, ListType):
        return pa.list_(
            _field_to_pa_field(
                lt.element,
                physical_names=physical_names,
                include_fid_meta=include_fid_meta,
                collection_element_fids=collection_element_fids,
                is_collection_child=True,
            )
        )
    if isinstance(lt, MapType):
        kf = _field_to_pa_field(
            FieldSpec(lt.key.field_id, "key", lt.key.logical_type, nullable=False),
            physical_names=physical_names,
            include_fid_meta=include_fid_meta,
            collection_element_fids=collection_element_fids,
            is_collection_child=True,
        )
        vf = _field_to_pa_field(
            FieldSpec(lt.value.field_id, "value", lt.value.logical_type, nullable=lt.value.nullable),
            physical_names=physical_names,
            include_fid_meta=include_fid_meta,
            collection_element_fids=collection_element_fids,
            is_collection_child=True,
        )
        return pa.map_(kf, vf)
    raise ValueError(f"Unsupported LogicalType for Arrow conversion: {lt}")


def _field_to_pa_field(
    f: FieldSpec,
    *,
    override_name: str | None = None,
    physical_names: bool = False,
    include_fid_meta: bool = True,
    collection_element_fids: bool = True,
    is_collection_child: bool = False,
) -> pa.Field:
    name = override_name if override_name is not None else f.name
    attach_fid = include_fid_meta and (collection_element_fids or not is_collection_child)
    meta = {"PARQUET:field_id": str(f.field_id)} if attach_fid else None
    pa_t = _logical_to_pa_type(
        f.logical_type,
        physical_names=physical_names,
        include_fid_meta=include_fid_meta,
        collection_element_fids=collection_element_fids,
    )
    return pa.field(name, pa_t, nullable=f.nullable, metadata=meta)


def _convert_scalar_for_arrow(val: Any, lt: LogicalType, *, physical_names: bool = False) -> Any:
    if val is None:
        return None
    if isinstance(lt, FloatType):
        return float(val)
    if isinstance(lt, DecimalType):
        d = val if isinstance(val, Decimal) else Decimal(str(val))
        return d.quantize(Decimal(10) ** (-lt.scale))
    if isinstance(lt, DateType):
        if isinstance(val, date):
            return val.toordinal() - _EPOCH_ORDINAL
        return int(val)
    if isinstance(lt, TimestampType):
        unit = lt.unit if lt.unit in ("us", "ns", "ms", "s") else "us"
        if isinstance(val, ExactTimestampTZ):
            total_ns = val.epoch_sec * 1_000_000_000 + val.nano_of_sec
            if unit == "ns":
                return total_ns
            if unit == "us":
                return val.epoch_sec * 1_000_000 + val.nano_of_sec // 1000
            if unit == "ms":
                return val.epoch_sec * 1000 + val.nano_of_sec // 1_000_000
            return val.epoch_sec
        if isinstance(val, ExactTimestampNTZ):
            sec, nano = val.to_epoch_seconds_and_nano()
            if unit == "ns":
                return sec * 1_000_000_000 + nano
            if unit == "us":
                return sec * 1_000_000 + nano // 1000
            if unit == "ms":
                return sec * 1000 + nano // 1_000_000
            return sec
        return val
    if isinstance(lt, TimeType):
        if isinstance(val, ExactTime):
            if lt.unit == "ns":
                return val.total_ns
            if lt.unit == "ms":
                return val.total_ns // 1_000_000
            return val.total_ns // 1000
        return val
    if isinstance(lt, UuidType):
        if isinstance(val, uuid.UUID):
            return val.bytes
        return uuid.UUID(str(val)).bytes if isinstance(val, str) else bytes(val)
    if isinstance(lt, StructType):
        if not isinstance(val, dict):
            return val
        return {
            ((sub.physical_name or f"col_{sub.field_id}") if physical_names else sub.name): _convert_scalar_for_arrow(
                val.get(sub.name), sub.logical_type, physical_names=physical_names
            )
            for sub in lt.fields
        }
    if isinstance(lt, ListType):
        return [_convert_scalar_for_arrow(x, lt.element.logical_type, physical_names=physical_names) for x in val]
    if isinstance(lt, MapType):
        pairs = val.items() if isinstance(val, dict) else val
        return [
            (
                _convert_scalar_for_arrow(k, lt.key.logical_type, physical_names=physical_names),
                _convert_scalar_for_arrow(v, lt.value.logical_type, physical_names=physical_names),
            )
            for k, v in pairs
        ]
    return val


def _rows_to_pa_table(
    rows: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    fields: tuple[FieldSpec, ...],
    *,
    physical_names: bool = False,
    include_fid_meta: bool = True,
    collection_element_fids: bool = True,
) -> pa.Table:
    pa_fields = [
        _field_to_pa_field(
            f,
            override_name=((f.physical_name or f"col_{f.field_id}") if physical_names else f.name),
            physical_names=physical_names,
            include_fid_meta=include_fid_meta,
            collection_element_fids=collection_element_fids,
        )
        for f in fields
    ]
    schema = pa.schema(pa_fields)
    arrays: list[pa.Array] = []
    for f, pf in zip(fields, pa_fields):
        raw_vals = [_convert_scalar_for_arrow(r.get(f.name), f.logical_type, physical_names=physical_names) for r in rows]
        arrays.append(pa.array(raw_vals, type=pf.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def _logical_to_ice_type(lt: LogicalType) -> IcebergType:
    if isinstance(lt, BoolType):
        return IceBooleanType()
    if isinstance(lt, IntType):
        return IceIntegerType() if lt.bits <= 32 else IceLongType()
    if isinstance(lt, FloatType):
        return IceFloatType() if lt.bits <= 32 else IceDoubleType()
    if isinstance(lt, DecimalType):
        return IceDecimalType(lt.precision, lt.scale)
    if isinstance(lt, StringType):
        return IceStringType()
    if isinstance(lt, BinaryType):
        return IceBinaryType()
    if isinstance(lt, DateType):
        return IceDateType()
    if isinstance(lt, TimeType):
        return IceTimeType()
    if isinstance(lt, TimestampType):
        return IceTimestamptzType() if lt.is_tz else IceTimestampType()
    if isinstance(lt, UuidType):
        return IceUUIDType()
    if isinstance(lt, StructType):
        return IceStructType(*[_field_to_ice_field(f) for f in lt.fields])
    if isinstance(lt, ListType):
        return IceListType(
            element_id=lt.element.field_id,
            element_type=_logical_to_ice_type(lt.element.logical_type),
            element_required=not lt.element.nullable,
        )
    if isinstance(lt, MapType):
        return IceMapType(
            key_id=lt.key.field_id,
            key_type=_logical_to_ice_type(lt.key.logical_type),
            value_id=lt.value.field_id,
            value_type=_logical_to_ice_type(lt.value.logical_type),
            value_required=not lt.value.nullable,
        )
    raise ValueError(f"Unsupported LogicalType for Iceberg: {lt}")


def _field_to_ice_field(f: FieldSpec) -> NestedField:
    return NestedField(
        field_id=f.field_id,
        name=f.name,
        field_type=_logical_to_ice_type(f.logical_type),
        required=not f.nullable,
    )


def _logical_to_ice_json(lt: LogicalType) -> Any:
    if isinstance(lt, BoolType):
        return "boolean"
    if isinstance(lt, IntType):
        return "int" if lt.bits <= 32 else "long"
    if isinstance(lt, FloatType):
        return "float" if lt.bits <= 32 else "double"
    if isinstance(lt, DecimalType):
        return f"decimal({lt.precision},{lt.scale})"
    if isinstance(lt, StringType):
        return "string"
    if isinstance(lt, BinaryType):
        return "binary"
    if isinstance(lt, DateType):
        return "date"
    if isinstance(lt, TimeType):
        return "time"
    if isinstance(lt, TimestampType):
        if lt.unit == "ns":
            return "timestamptz_ns" if lt.is_tz else "timestamp_ns"
        return "timestamptz" if lt.is_tz else "timestamp"
    if isinstance(lt, UuidType):
        return "uuid"
    if isinstance(lt, StructType):
        return {
            "type": "struct",
            "fields": [_field_to_ice_json(f) for f in lt.fields],
        }
    if isinstance(lt, ListType):
        return {
            "type": "list",
            "element-id": lt.element.field_id,
            "element": _logical_to_ice_json(lt.element.logical_type),
            "element-required": not lt.element.nullable,
        }
    if isinstance(lt, MapType):
        return {
            "type": "map",
            "key-id": lt.key.field_id,
            "key": _logical_to_ice_json(lt.key.logical_type),
            "value-id": lt.value.field_id,
            "value": _logical_to_ice_json(lt.value.logical_type),
            "value-required": not lt.value.nullable,
        }
    raise ValueError(f"Unsupported type {lt}")


def _field_to_ice_json(f: FieldSpec) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": f.field_id,
        "name": f.name,
        "required": not f.nullable,
        "type": _logical_to_ice_json(f.logical_type),
    }
    if f.initial_default is not None:
        d["initial-default"] = f.initial_default
    if f.write_default is not None:
        d["write-default"] = f.write_default
    return d


def _logical_to_delta_type(lt: LogicalType, *, cm_mode: str = "none") -> Any:
    if isinstance(lt, BoolType):
        return "boolean"
    if isinstance(lt, IntType):
        if not lt.signed:
            return "long"
        return {8: "byte", 16: "short", 32: "integer", 64: "long"}.get(lt.bits, "long")
    if isinstance(lt, FloatType):
        return "float" if lt.bits <= 32 else "double"
    if isinstance(lt, DecimalType):
        return f"decimal({lt.precision},{lt.scale})"
    if isinstance(lt, StringType):
        return "string"
    if isinstance(lt, BinaryType):
        return "binary"
    if isinstance(lt, DateType):
        return "date"
    if isinstance(lt, TimestampType):
        return "timestamp" if lt.is_tz else "timestamp_ntz"
    if isinstance(lt, StructType):
        return {"type": "struct", "fields": [_field_to_delta_json(f, cm_mode=cm_mode) for f in lt.fields]}
    if isinstance(lt, ListType):
        return {
            "type": "array",
            "elementType": _logical_to_delta_type(lt.element.logical_type, cm_mode=cm_mode),
            "containsNull": lt.element.nullable,
        }
    if isinstance(lt, MapType):
        return {
            "type": "map",
            "keyType": _logical_to_delta_type(lt.key.logical_type, cm_mode=cm_mode),
            "valueType": _logical_to_delta_type(lt.value.logical_type, cm_mode=cm_mode),
            "valueContainsNull": lt.value.nullable,
        }
    return "binary"


def _field_to_delta_json(f: FieldSpec, *, cm_mode: str = "id") -> dict[str, Any]:
    meta: dict[str, Any] = {}
    if cm_mode != "none":
        meta["delta.columnMapping.id"] = f.field_id
        meta["delta.columnMapping.physicalName"] = f.physical_name or f"col_{f.field_id}"
    if f.write_default is not None:
        meta["CURRENT_DEFAULT"] = str(f.write_default)
    return {
        "name": f.name,
        "type": _logical_to_delta_type(f.logical_type, cm_mode=cm_mode),
        "nullable": f.nullable,
        "metadata": meta,
    }


def _ice_transform_from_str(name: str) -> Any:
    if name == "identity":
        return IdentityTransform()
    if name == "void":
        return VoidTransform()
    if name == "year":
        return YearTransform()
    if name == "month":
        return MonthTransform()
    if name == "day":
        return DayTransform()
    if name == "hour":
        return HourTransform()
    if name.startswith("bucket[") and name.endswith("]"):
        return BucketTransform(int(name[7:-1]))
    if name.startswith("truncate[") and name.endswith("]"):
        return TruncateTransform(int(name[9:-1]))
    raise ValueError(f"Unknown partition transform {name!r}")


# ---------------------------------------------------------------------------
# Partition & row grouping helpers
# ---------------------------------------------------------------------------


def _partition_rows_for_spec(
    rows: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    schema: SchemaSpec,
    part_spec: tuple[tuple[str, str], ...],
) -> list[tuple[tuple[tuple[str, Any], ...], list[tuple[int, dict[str, Any]]]]]:
    """Group `(orig_pos, row)` deterministically by Iceberg partition spec tuple."""
    if not part_spec:
        return [((), [(idx, r) for idx, r in enumerate(rows)])]
    buckets: dict[tuple[tuple[str, Any], ...], list[tuple[int, dict[str, Any]]]] = {}
    for idx, r in enumerate(rows):
        pt_items: list[tuple[str, Any]] = []
        for col_name, t_str in part_spec:
            fld = schema.field_by_name(col_name)
            if fld is None:
                pt_items.append((col_name, None))
            else:
                val = apply_partition_transform(t_str, r.get(col_name), fld.logical_type)
                pt_items.append((col_name, val))
        pt = tuple(pt_items)
        buckets.setdefault(pt, []).append((idx, r))
    return list(buckets.items())


def _safe_tag(raw: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in raw)


# ---------------------------------------------------------------------------
# Materialization result & core materializer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StepCheckpoint:
    step_index: int
    op_type: str
    snapshot_id: int | str | None
    metadata_path: Path | None = None


@dataclass
class HistoryMaterializationResult:
    history: GeneratedHistory
    table_format: TableFormat
    table_root: Path
    metadata_location: Path | None
    catalog_db_path: Path | None
    oracle: ReferenceTableState
    step_snapshot_ids: dict[int, int | str]
    snapshot_order: tuple[int | str, ...]
    file_path_to_tag: dict[str, str]
    tag_to_file_paths: dict[str, list[Path]]
    supported: bool = True
    detail: str = ""
    head_snapshot_key: int | str | None = None
    _dispose_cb: Callable[[], None] | None = field(default=None, repr=False)

    def close(self) -> None:
        if self._dispose_cb is not None:
            try:
                self._dispose_cb()
            except Exception:
                pass
            self._dispose_cb = None


def materialize_history(
    history: GeneratedHistory,
    base_dir: Path,
) -> HistoryMaterializationResult:
    """Execute every operation in `history` onto `base_dir`, keeping `ReferenceTableState` synchronized."""
    base_dir.mkdir(parents=True, exist_ok=True)
    if not history.operations or not isinstance(history.operations[0], CreateTable):
        raise ValueError("GeneratedHistory must begin with a CreateTable operation")

    create_op = history.operations[0]
    fmt = create_op.table_format
    if fmt == "iceberg_v2":
        return _materialize_iceberg_v2(history, create_op, base_dir)
    if fmt == "iceberg_v3":
        return _materialize_iceberg_v3(history, create_op, base_dir)
    if fmt == "delta":
        return _materialize_delta(history, create_op, base_dir)
    if fmt == "parquet":
        return _materialize_parquet(history, create_op, base_dir)
    raise ValueError(f"Unsupported table_format {fmt!r}")


# ---------------------------------------------------------------------------
# Iceberg v2 materializer (genuine PyIceberg SqlCatalog + ManifestWriterV2)
# ---------------------------------------------------------------------------


class _DelManifestWriterV2(ManifestWriterV2):
    def content(self) -> ManifestContent:
        return ManifestContent.DELETES

    @property
    def _meta(self) -> dict[str, str]:
        return {**super()._meta, "content": "deletes"}


def _strip_physical_names(cols: tuple[FieldSpec, ...]) -> tuple[FieldSpec, ...]:
    out: list[FieldSpec] = []
    for f in cols:
        lt = f.logical_type
        if isinstance(lt, StructType):
            lt = StructType(fields=_strip_physical_names(lt.fields))
        elif isinstance(lt, ListType):
            elem = lt.element
            elt = StructType(fields=_strip_physical_names(elem.logical_type.fields)) if isinstance(elem.logical_type, StructType) else elem.logical_type
            lt = ListType(element=FieldSpec(elem.field_id, elem.name, elt, elem.nullable, elem.initial_default, elem.write_default, None))
        elif isinstance(lt, MapType):
            k = lt.key
            v = lt.value
            lt = MapType(
                key=FieldSpec(k.field_id, k.name, k.logical_type, k.nullable, k.initial_default, k.write_default, None),
                value=FieldSpec(v.field_id, v.name, v.logical_type, v.nullable, v.initial_default, v.write_default, None),
            )
        out.append(FieldSpec(f.field_id, f.name, lt, f.nullable, f.initial_default, f.write_default, None))
    return tuple(out)


def _iceberg_commit_entries(
    tbl: Any,
    oracle: ReferenceTableState,
    *,
    added_data: list[tuple[DataFile, int | None] | tuple[DataFile, int | None, int]],
    added_deletes: list[tuple[DataFile, int | None] | tuple[DataFile, int | None, int]],
    keep_old_manifests: bool,
    keep_old_deletes: bool = True,
    operation: Operation = Operation.APPEND,
    delete_spec: IcePartitionSpec | None = None,
) -> tuple[int, Path]:
    """Commit added data/delete files + manifest retention into PyIceberg SqlCatalog cleanly."""
    meta = tbl.metadata
    next_seq = meta.next_sequence_number()
    snap_id = meta.new_snapshot_id()
    parent_id = meta.current_snapshot_id
    parent_snap = meta.current_snapshot()
    lp = tbl.location_provider()
    cid = uuid.uuid4()

    kept_manifests: list[Any] = []
    if parent_snap is not None and keep_old_manifests:
        for mf in parent_snap.manifests(tbl.io):
            if mf.content == ManifestContent.DELETES and not keep_old_deletes:
                continue
            kept_manifests.append(mf)

    new_manifests: list[Any] = []
    specs_by_id = dict(tbl.metadata.specs())
    if delete_spec is not None:
        specs_by_id.setdefault(delete_spec.spec_id, delete_spec)

    if added_data:
        by_spec_d: dict[int, list[tuple[DataFile, int | None]]] = {}
        for item in added_data:
            df = item[0]
            seq_ovr = item[1]
            sp = item[2] if len(item) >= 3 else getattr(df, "_spec_id", None)
            if sp is None:
                sp = tbl.spec().spec_id
            by_spec_d.setdefault(int(sp), []).append((df, seq_ovr))
        for sp_id, entries_d in by_spec_d.items():
            spec_obj = specs_by_id.get(sp_id, tbl.spec())
            dm_path = lp.new_metadata_location(f"{cid}-data-s{sp_id}.avro")
            with ManifestWriterV2(spec_obj, tbl.schema(), tbl.io.new_output(dm_path), snap_id, avro_compression="null") as dw:
                for df, seq_ovr in entries_d:
                    dw.add(
                        ManifestEntry.from_args(
                            status=ManifestEntryStatus.ADDED,
                            snapshot_id=snap_id,
                            sequence_number=seq_ovr,
                            data_file=df,
                        )
                    )
            new_manifests.append(dw.to_manifest_file())

    if added_deletes:
        by_spec_del: dict[int, list[tuple[DataFile, int | None]]] = {}
        for item in added_deletes:
            df = item[0]
            seq_ovr = item[1]
            sp = item[2] if len(item) >= 3 else getattr(df, "_spec_id", None)
            if sp is None:
                sp = delete_spec.spec_id if delete_spec is not None else tbl.spec().spec_id
            by_spec_del.setdefault(int(sp), []).append((df, seq_ovr))
        for sp_id, entries_del in by_spec_del.items():
            spec_obj = specs_by_id.get(sp_id, delete_spec if delete_spec is not None else tbl.spec())
            em_path = lp.new_metadata_location(f"{cid}-del-s{sp_id}.avro")
            with _DelManifestWriterV2(spec_obj, tbl.schema(), tbl.io.new_output(em_path), snap_id, avro_compression="null") as ew:
                for df, seq_ovr in entries_del:
                    ew.add(
                        ManifestEntry.from_args(
                            status=ManifestEntryStatus.ADDED,
                            snapshot_id=snap_id,
                            sequence_number=seq_ovr,
                            data_file=df,
                        )
                    )
            new_manifests.append(ew.to_manifest_file())

    ml_path = lp.new_metadata_location(f"snap-{snap_id}-0-{cid}.avro")
    with write_manifest_list(
        format_version=2,
        output_file=tbl.io.new_output(ml_path),
        snapshot_id=snap_id,
        parent_snapshot_id=parent_id,
        sequence_number=next_seq,
        avro_compression="null",
    ) as mlw:
        mlw.add_manifests([*kept_manifests, *new_manifests])

    snap = Snapshot(
        snapshot_id=snap_id,
        parent_snapshot_id=parent_id,
        manifest_list=ml_path,
        sequence_number=next_seq,
        summary=Summary(operation=operation),
        schema_id=meta.current_schema_id,
    )
    with tbl.transaction() as tx:
        tx._updates += (
            AddSnapshotUpdate(snapshot=snap),
            SetSnapshotRefUpdate(
                snapshot_id=snap_id,
                parent_snapshot_id=parent_id,
                ref_name=MAIN_BRANCH,
                type=SnapshotRefType.BRANCH,
            ),
        )
        if parent_id is not None:
            tx._requirements += (AssertRefSnapshotId(snapshot_id=parent_id, ref=MAIN_BRANCH),)
        else:
            tx._requirements += (AssertRefSnapshotId(snapshot_id=None, ref=MAIN_BRANCH),)

    return snap_id, _uri_to_local_path(tbl.metadata_location)


def _sync_oracle_cols_from_iceberg(cols: tuple[FieldSpec, ...], ice_sch: IceSchema) -> tuple[FieldSpec, ...]:
    """Synchronize nested FieldSpec field_ids with PyIceberg's assigned schema IDs."""
    def _sync_type(lt: LogicalType, it: IcebergType) -> LogicalType:
        if isinstance(lt, StructType) and isinstance(it, IceStructType):
            by_n = {f.name: f for f in it.fields}
            return StructType(
                fields=tuple(
                    FieldSpec(
                        by_n[sf.name].field_id,
                        sf.name,
                        _sync_type(sf.logical_type, by_n[sf.name].field_type),
                        sf.nullable,
                        sf.initial_default,
                        sf.write_default,
                        None,
                    )
                    for sf in lt.fields
                )
            )
        if isinstance(lt, ListType) and isinstance(it, IceListType):
            el = lt.element
            return ListType(
                element=FieldSpec(
                    it.element_id,
                    el.name,
                    _sync_type(el.logical_type, it.element_type),
                    el.nullable,
                    el.initial_default,
                    el.write_default,
                    None,
                )
            )
        if isinstance(lt, MapType) and isinstance(it, IceMapType):
            k, v = lt.key, lt.value
            return MapType(
                key=FieldSpec(it.key_id, k.name, _sync_type(k.logical_type, it.key_type), k.nullable, k.initial_default, k.write_default, None),
                value=FieldSpec(it.value_id, v.name, _sync_type(v.logical_type, it.value_type), v.nullable, v.initial_default, v.write_default, None),
            )
        return lt

    top_by_name = {f.name: f for f in ice_sch.fields}
    return tuple(
        FieldSpec(
            top_by_name[f.name].field_id,
            f.name,
            _sync_type(f.logical_type, top_by_name[f.name].field_type),
            f.nullable,
            f.initial_default,
            f.write_default,
            None,
        )
        for f in cols
    )


def _materialize_iceberg_v2(
    history: GeneratedHistory,
    create_op: CreateTable,
    base_dir: Path,
) -> HistoryMaterializationResult:
    wh_dir = base_dir / "warehouse"
    wh_dir.mkdir(parents=True, exist_ok=True)
    db_path = base_dir / "catalog.db"
    cat = SqlCatalog(
        f"lg_{history.split}_{history.seed}",
        uri=f"sqlite:///{db_path.as_posix()}",
        warehouse=_path_to_file_uri(wh_dir),
    )
    unpart_spec_id = 999
    unpart_spec = IcePartitionSpec(spec_id=unpart_spec_id)
    try:
        try:
            cat.create_namespace("db")
        except Exception:
            pass
        ice_schema = IceSchema(*[_field_to_ice_field(f) for f in create_op.columns])
        if create_op.partition_spec:
            pfields: list[PartitionField] = []
            for p_idx, (cname, tname) in enumerate(create_op.partition_spec):
                sf = ice_schema.find_field(cname)
                pfields.append(
                    PartitionField(
                        source_id=sf.field_id,
                        field_id=1000 + p_idx,
                        transform=_ice_transform_from_str(tname),
                        name=f"{cname}_{_safe_tag(tname)}",
                    )
                )
            ice_spec = IcePartitionSpec(*pfields)
        else:
            ice_spec = IcePartitionSpec()

        tbl = cat.create_table(
            "db.tbl",
            schema=ice_schema,
            partition_spec=ice_spec,
            properties={"format-version": "2"},
        )
        oracle = ReferenceTableState(
            _sync_oracle_cols_from_iceberg(_strip_physical_names(create_op.columns), tbl.schema()),
            initial_schema_id=tbl.metadata.current_schema_id,
        )
        if not ice_spec.is_unpartitioned():
            with tbl.transaction() as tx:
                tx._updates += (AddPartitionSpecUpdate(spec=unpart_spec),)
            for s in tbl.metadata.partition_specs:
                if s.is_unpartitioned():
                    unpart_spec = s
                    unpart_spec_id = s.spec_id
                    break
        # Apply initial partition spec to oracle if non-empty
        if create_op.partition_spec:
            spec_id = tbl.spec().spec_id
            oracle._partition_spec = tuple(create_op.partition_spec)
            oracle._spec_id = spec_id

        lp = tbl.location_provider()
        data_counter = 0

        # Track coordinate mapping: (orig_tag, orig_pos) -> (subtag, uri_str, subpos, partition_tuple, spec_id)
        row_coords: dict[tuple[str, int], tuple[str, str, int, tuple[tuple[str, Any], ...], int]] = {}
        tag_to_subtags: dict[str, list[str]] = {}
        tag_to_file_paths: dict[str, list[Path]] = {}
        file_path_to_tag: dict[str, str] = {}
        active_part_spec = tuple(create_op.partition_spec)
        step_snapshot_ids: dict[int, int | str] = {}
        snapshot_order: list[int | str] = []
        meta_loc_by_step: dict[int, Path] = {}
        runner_ckpt_by_step: dict[int, tuple[Any, ...]] = {}

        def _snap_key(step_i: int, snap_id: int | str) -> int | str:
            return snap_id

        # Check empty initial state
        init_snap = f"s0_empty"
        oracle.commit_snapshot(init_snap)
        step_snapshot_ids[0] = init_snap
        runner_ckpt_by_step[0] = (
            deepcopy(row_coords),
            deepcopy(tag_to_subtags),
            active_part_spec,
            dict(file_path_to_tag),
        )

        def _write_data_file(
            subtag: str,
            rows_list: list[dict[str, Any]],
            part_tuple: tuple[tuple[str, Any], ...],
        ) -> tuple[DataFile, Path, str]:
            nonlocal data_counter
            data_counter += 1
            cur_sch = oracle.current_schema()
            pa_tbl = _rows_to_pa_table(rows_list, cur_sch.fields)
            uri = lp.new_data_location(f"part-{data_counter:05d}-{_safe_tag(subtag)}.parquet")
            local_p = _uri_to_local_path(uri)
            local_p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa_tbl, local_p)
            part_vals = [v for _, v in part_tuple]
            df = DataFile.from_args(
                content=DataFileContent.DATA,
                file_path=uri,
                file_format=FileFormat.PARQUET,
                partition=Record(*part_vals),
                record_count=len(rows_list),
                file_size_in_bytes=local_p.stat().st_size,
                spec_id=tbl.spec().spec_id,
            )
            file_path_to_tag[str(local_p)] = subtag
            tag_to_file_paths.setdefault(subtag, []).append(local_p)
            return df, local_p, uri

        def _record_step(step_i: int, snap_id: int | str, *, is_new_snapshot: bool = True) -> None:
            step_snapshot_ids[step_i] = snap_id
            oracle.commit_snapshot(f"step_{step_i}")
            if is_new_snapshot:
                if not snapshot_order or snapshot_order[-1] != snap_id:
                    snapshot_order.append(snap_id)
            if tbl.metadata_location:
                meta_loc_by_step[step_i] = _uri_to_local_path(tbl.metadata_location)
            runner_ckpt_by_step[step_i] = (
                deepcopy(row_coords),
                deepcopy(tag_to_subtags),
                active_part_spec,
                dict(file_path_to_tag),
                tbl.metadata.current_schema_id,
                tbl.spec().spec_id,
            )

        # Track per-step checkpoints right after step 0
        oracle.commit_snapshot("step_0")
        runner_ckpt_by_step[0] = (
            deepcopy(row_coords),
            deepcopy(tag_to_subtags),
            active_part_spec,
            dict(file_path_to_tag),
            tbl.metadata.current_schema_id,
            tbl.spec().spec_id,
        )

        for step_idx, op in enumerate(history.operations[1:], start=1):
            if isinstance(op, InsertBatch):
                cur_sch = oracle.current_schema()
                grouped = _partition_rows_for_spec(op.rows, cur_sch, active_part_spec)
                added_dfs: list[tuple[DataFile, int | None]] = []
                next_seq = tbl.metadata.next_sequence_number()
                subtags: list[str] = []
                for g_idx, (pt, idx_rows) in enumerate(grouped):
                    subtag = op.file_tag if len(grouped) == 1 else f"{op.file_tag}__p{g_idx}"
                    subtags.append(subtag)
                    raw_rows = [r for _, r in idx_rows]
                    df, local_p, uri = _write_data_file(subtag, raw_rows, pt)
                    added_dfs.append((df, None))
                    oracle.insert(
                        raw_rows,
                        file_tag=subtag,
                        seq_num=next_seq,
                        partition=pt,
                        spec_id=tbl.spec().spec_id,
                    )
                    for subpos, (orig_idx, _) in enumerate(idx_rows):
                        row_coords[(op.file_tag, orig_idx)] = (subtag, uri, subpos, pt, tbl.spec().spec_id)
                tag_to_subtags[op.file_tag] = subtags
                snap_id, _ = _iceberg_commit_entries(
                    tbl,
                    oracle,
                    added_data=added_dfs,
                    added_deletes=[],
                    keep_old_manifests=True,
                    operation=Operation.APPEND,
                )
                oracle.commit_snapshot(snap_id)
                _record_step(step_idx, snap_id)

            elif isinstance(op, UpdateRows):
                cur_sch = oracle.current_schema()
                next_seq = tbl.metadata.next_sequence_number()
                # Gather matching coordinates before mutating oracle
                matched_del_by_part: dict[tuple[int, tuple[tuple[str, Any], ...]], list[tuple[str, int]]] = {}
                updated_rows: list[dict[str, Any]] = []
                # Snapshot mapping from subtag -> uri via oracle row iteration matching existing row_coords
                subtag_to_uri = {coords[0]: (coords[1], coords[3], coords[4]) for coords in row_coords.values()}
                col_by_name = {f.name: f for f in cur_sch.fields}
                for row in list(oracle._rows):
                    view = {f.name: row.values_by_fid.get(f.field_id, f.initial_default) for f in cur_sch.fields}
                    if view.get(op.where_col) == op.where_val:
                        info = subtag_to_uri.get(row.file_tag)
                        if info is not None:
                            uri, pt, sp_id = info
                            matched_del_by_part.setdefault((sp_id, pt), []).append((uri, row.pos))
                        new_view = dict(view)
                        new_view.update(op.updates)
                        updated_rows.append(new_view)

                # Delete matched old rows via position delete and re-insert updated rows per partition at same seq_num
                oracle._seq_counter = max(oracle._seq_counter + 1, next_seq)
                kept_rows = []
                for row in oracle._rows:
                    view = {f.name: row.values_by_fid.get(f.field_id, f.initial_default) for f in cur_sch.fields}
                    if view.get(op.where_col) != op.where_val:
                        kept_rows.append(row)
                oracle._rows = kept_rows

                added_data_u: list[tuple[DataFile, int | None] | tuple[DataFile, int | None, int]] = []
                added_del_u: list[tuple[DataFile, int | None] | tuple[DataFile, int | None, int]] = []
                grouped_u = _partition_rows_for_spec(updated_rows, cur_sch, active_part_spec)
                for g_idx, (pt, idx_rows) in enumerate(grouped_u):
                    subtag = op.file_tag if len(grouped_u) == 1 else f"{op.file_tag}__p{g_idx}"
                    raw_rows = [r for _, r in idx_rows]
                    df, _, uri = _write_data_file(subtag, raw_rows, pt)
                    added_data_u.append((df, None, tbl.spec().spec_id))
                    oracle.insert(raw_rows, file_tag=subtag, seq_num=next_seq, partition=pt, spec_id=tbl.spec().spec_id)
                    for subpos, (orig_idx, _) in enumerate(idx_rows):
                        row_coords[(op.file_tag, orig_idx)] = (subtag, uri, subpos, pt, tbl.spec().spec_id)
                for p_idx, ((sp_id, pt), entries) in enumerate(matched_del_by_part.items()):
                    data_counter += 1
                    p_uri = lp.new_data_location(f"posdel-{data_counter:05d}-{p_idx}.parquet")
                    p_local = _uri_to_local_path(p_uri)
                    p_local.parent.mkdir(parents=True, exist_ok=True)
                    pos_tbl = pa.table(
                        {
                            "file_path": pa.array([e[0] for e in entries], type=pa.string()),
                            "pos": pa.array([e[1] for e in entries], type=pa.int64()),
                        },
                        schema=pa.schema(
                            [
                                pa.field("file_path", pa.string(), metadata={"PARQUET:field_id": "2147483546"}),
                                pa.field("pos", pa.int64(), metadata={"PARQUET:field_id": "2147483545"}),
                            ]
                        ),
                    )
                    pq.write_table(pos_tbl, p_local)
                    added_del_u.append(
                        (
                            DataFile.from_args(
                                content=DataFileContent.POSITION_DELETES,
                                file_path=p_uri,
                                file_format=FileFormat.PARQUET,
                                partition=Record(*[v for _, v in pt]),
                                record_count=len(entries),
                                file_size_in_bytes=p_local.stat().st_size,
                                spec_id=sp_id,
                            ),
                            None,
                            sp_id,
                        )
                    )
                if added_data_u or added_del_u:
                    snap_id, _ = _iceberg_commit_entries(
                        tbl,
                        oracle,
                        added_data=added_data_u,
                        added_deletes=added_del_u,
                        keep_old_manifests=True,
                        operation=Operation.OVERWRITE,
                    )
                else:
                    snap_id = tbl.metadata.current_snapshot_id or f"s{step_idx}_noop"
                oracle.commit_snapshot(snap_id)
                _record_step(step_idx, snap_id)

            elif isinstance(op, DeletePosition):
                next_seq = tbl.metadata.next_sequence_number()
                del_pairs: set[tuple[str, int]] = set()
                by_part: dict[tuple[int, tuple[tuple[str, Any], ...]], list[tuple[str, int]]] = {}
                for tag, pos in op.targets:
                    coords = row_coords.get((tag, pos))
                    if coords is None:
                        continue
                    subtag, uri, subpos, pt, sp_id = coords
                    del_pairs.add((subtag, subpos))
                    by_part.setdefault((sp_id, pt), []).append((uri, subpos))
                if del_pairs:
                    oracle.position_delete(del_pairs, delete_seq=next_seq)
                added_pos_dels: list[tuple[DataFile, int | None] | tuple[DataFile, int | None, int]] = []
                for p_idx, ((sp_id, pt), entries) in enumerate(by_part.items()):
                    data_counter += 1
                    p_uri = lp.new_data_location(f"posdel-{data_counter:05d}-{p_idx}.parquet")
                    p_local = _uri_to_local_path(p_uri)
                    p_local.parent.mkdir(parents=True, exist_ok=True)
                    pos_tbl = pa.table(
                        {
                            "file_path": pa.array([e[0] for e in entries], type=pa.string()),
                            "pos": pa.array([e[1] for e in entries], type=pa.int64()),
                        },
                        schema=pa.schema(
                            [
                                pa.field("file_path", pa.string(), metadata={"PARQUET:field_id": "2147483546"}),
                                pa.field("pos", pa.int64(), metadata={"PARQUET:field_id": "2147483545"}),
                            ]
                        ),
                    )
                    pq.write_table(pos_tbl, p_local)
                    added_pos_dels.append(
                        (
                            DataFile.from_args(
                                content=DataFileContent.POSITION_DELETES,
                                file_path=p_uri,
                                file_format=FileFormat.PARQUET,
                                partition=Record(*[v for _, v in pt]),
                                record_count=len(entries),
                                file_size_in_bytes=p_local.stat().st_size,
                                spec_id=sp_id,
                            ),
                            None,
                            sp_id,
                        )
                    )
                added_rep: list[tuple[DataFile, int | None]] = []
                if op.same_seq_insert_rows and op.same_seq_file_tag:
                    cur_sch = oracle.current_schema()
                    for g_idx, (pt, idx_rows) in enumerate(_partition_rows_for_spec(op.same_seq_insert_rows, cur_sch, active_part_spec)):
                        subtag = op.same_seq_file_tag if g_idx == 0 else f"{op.same_seq_file_tag}__p{g_idx}"
                        raw_rows = [r for _, r in idx_rows]
                        df, _, uri = _write_data_file(subtag, raw_rows, pt)
                        added_rep.append((df, None))
                        oracle.insert(raw_rows, file_tag=subtag, seq_num=next_seq, partition=pt, spec_id=tbl.spec().spec_id)
                        for subpos, (orig_idx, _) in enumerate(idx_rows):
                            row_coords[(op.same_seq_file_tag, orig_idx)] = (subtag, uri, subpos, pt, tbl.spec().spec_id)
                if added_pos_dels or added_rep:
                    snap_id, _ = _iceberg_commit_entries(
                        tbl,
                        oracle,
                        added_data=added_rep,
                        added_deletes=added_pos_dels,
                        keep_old_manifests=True,
                        operation=Operation.DELETE,
                    )
                else:
                    snap_id = tbl.metadata.current_snapshot_id or f"s{step_idx}_noop"
                oracle.commit_snapshot(snap_id)
                _record_step(step_idx, snap_id)

            elif isinstance(op, DeleteEquality):
                next_seq = tbl.metadata.next_sequence_number()
                cur_sch = oracle.current_schema()
                eq_fields: list[FieldSpec] = []
                for cname in op.equality_col_names:
                    fld = cur_sch.field_by_name(cname)
                    if fld is not None:
                        eq_fields.append(fld)
                eq_fids = [f.field_id for f in eq_fields]
                eq_rows = [
                    {f.name: k_tup[i] for i, f in enumerate(eq_fields)}
                    for k_tup in op.keys
                ]
                oracle.equality_delete(
                    eq_fids,
                    op.keys,
                    delete_seq=next_seq,
                    partition=None if op.unpartitioned else op.partition,
                    spec_id=None if op.unpartitioned else tbl.spec().spec_id,
                )
                added_eq: list[tuple[DataFile, int | None] | tuple[DataFile, int | None, int]] = []
                data_counter += 1
                eq_uri = lp.new_data_location(f"eqdel-{data_counter:05d}.parquet")
                eq_local = _uri_to_local_path(eq_uri)
                eq_local.parent.mkdir(parents=True, exist_ok=True)
                eq_pa = _rows_to_pa_table(eq_rows, tuple(eq_fields))
                pq.write_table(eq_pa, eq_local)
                # Note: unpartitioned delete uses empty `unpart_spec` so global deletes apply across partitions
                use_unpart_spec = op.unpartitioned and (not tbl.spec().is_unpartitioned())
                del_spec_obj = unpart_spec if use_unpart_spec else tbl.spec()
                del_part = Record() if del_spec_obj.is_unpartitioned() else Record(*([None] * len(del_spec_obj.fields)))
                if op.partition and not op.unpartitioned:
                    del_part = Record(*[v for _, v in op.partition])
                added_eq.append(
                    (
                        DataFile.from_args(
                            content=DataFileContent.EQUALITY_DELETES,
                            file_path=eq_uri,
                            file_format=FileFormat.PARQUET,
                            partition=del_part,
                            record_count=len(eq_rows),
                            file_size_in_bytes=eq_local.stat().st_size,
                            spec_id=del_spec_obj.spec_id,
                            equality_ids=eq_fids,
                        ),
                        None,
                        del_spec_obj.spec_id,
                    )
                )
                added_rep_e: list[tuple[DataFile, int | None]] = []
                if op.same_seq_insert_rows and op.same_seq_file_tag:
                    for g_idx, (pt, idx_rows) in enumerate(_partition_rows_for_spec(op.same_seq_insert_rows, cur_sch, active_part_spec)):
                        subtag = op.same_seq_file_tag if g_idx == 0 else f"{op.same_seq_file_tag}__p{g_idx}"
                        raw_rows = [r for _, r in idx_rows]
                        df, _, uri = _write_data_file(subtag, raw_rows, pt)
                        added_rep_e.append((df, None))
                        oracle.insert(raw_rows, file_tag=subtag, seq_num=next_seq, partition=pt, spec_id=tbl.spec().spec_id)
                        for subpos, (orig_idx, _) in enumerate(idx_rows):
                            row_coords[(op.same_seq_file_tag, orig_idx)] = (subtag, uri, subpos, pt, tbl.spec().spec_id)
                snap_id, _ = _iceberg_commit_entries(
                    tbl,
                    oracle,
                    added_data=added_rep_e,
                    added_deletes=added_eq,
                    keep_old_manifests=True,
                    operation=Operation.DELETE,
                    delete_spec=del_spec_obj,
                )
                oracle.commit_snapshot(snap_id)
                _record_step(step_idx, snap_id)

            elif isinstance(op, CompactFiles):
                next_seq = tbl.metadata.next_sequence_number()
                cur_sch = oracle.current_schema()
                live_rows = [
                    {f.name: row.values_by_fid.get(f.field_id, f.initial_default) for f in cur_sch.fields}
                    for row in oracle._rows
                ]
                oracle._seq_counter = max(oracle._seq_counter + 1, next_seq)
                oracle._rows = []
                added_cmp: list[tuple[DataFile, int | None]] = []
                grouped_c = _partition_rows_for_spec(live_rows, cur_sch, active_part_spec)
                for g_idx, (pt, idx_rows) in enumerate(grouped_c):
                    subtag = op.new_file_tag if len(grouped_c) == 1 else f"{op.new_file_tag}__p{g_idx}"
                    raw_rows = [r for _, r in idx_rows]
                    df, _, uri = _write_data_file(subtag, raw_rows, pt)
                    added_cmp.append((df, None))
                    oracle.insert(raw_rows, file_tag=subtag, seq_num=next_seq, partition=pt, spec_id=tbl.spec().spec_id)
                    for subpos, (orig_idx, _) in enumerate(idx_rows):
                        row_coords[(op.new_file_tag, orig_idx)] = (subtag, uri, subpos, pt, tbl.spec().spec_id)
                snap_id, _ = _iceberg_commit_entries(
                    tbl,
                    oracle,
                    added_data=added_cmp,
                    added_deletes=[],
                    keep_old_manifests=False,
                    keep_old_deletes=False,
                    operation=Operation.REPLACE,
                )
                oracle.commit_snapshot(snap_id)
                _record_step(step_idx, snap_id)

            elif isinstance(op, RewritePositionDeletes):
                cur_snap = tbl.metadata.current_snapshot()
                snap_id = cur_snap.snapshot_id if cur_snap is not None else f"s{step_idx}_rwpos"
                _record_step(step_idx, snap_id, is_new_snapshot=False)

            elif isinstance(op, RenameColumn):
                oracle.rename_column(op.old_name, op.new_name)
                tbl.update_schema().rename_column(op.old_name, op.new_name).commit()
                oracle._schema_id = tbl.metadata.current_schema_id
                snap_id = tbl.metadata.current_snapshot_id or f"s{step_idx}_schema"
                _record_step(step_idx, snap_id, is_new_snapshot=False)

            elif isinstance(op, DropColumn):
                oracle.drop_column(op.name)
                tbl.update_schema().delete_column(op.name).commit()
                oracle._schema_id = tbl.metadata.current_schema_id
                snap_id = tbl.metadata.current_snapshot_id or f"s{step_idx}_schema"
                _record_step(step_idx, snap_id, is_new_snapshot=False)

            elif isinstance(op, AddColumn):
                tbl.update_schema().add_column(
                    op.name,
                    _logical_to_ice_type(op.logical_type),
                    required=not op.nullable,
                ).commit()
                new_fid = tbl.schema().find_field(op.name).field_id
                oracle.add_column(
                    op.name,
                    op.logical_type,
                    field_id=new_fid,
                    nullable=op.nullable,
                    initial_default=op.initial_default,
                    write_default=op.write_default,
                )
                oracle._schema_id = tbl.metadata.current_schema_id
                snap_id = tbl.metadata.current_snapshot_id or f"s{step_idx}_schema"
                _record_step(step_idx, snap_id, is_new_snapshot=False)

            elif isinstance(op, WidenType):
                oracle.widen_type(op.name, op.new_type)
                tbl.update_schema().update_column(op.name, field_type=_logical_to_ice_type(op.new_type)).commit()
                oracle._schema_id = tbl.metadata.current_schema_id
                snap_id = tbl.metadata.current_snapshot_id or f"s{step_idx}_schema"
                _record_step(step_idx, snap_id, is_new_snapshot=False)

            elif isinstance(op, EvolvePartition):
                oracle.evolve_partition(op.new_spec)
                us = tbl.update_spec()
                for f in list(tbl.spec().fields):
                    us.remove_field(f.name)
                for col_n, t_str in op.new_spec:
                    us.add_field(col_n, _ice_transform_from_str(t_str), f"{col_n}_{_safe_tag(t_str)}")
                us.commit()
                active_part_spec = tuple(op.new_spec)
                oracle._spec_id = tbl.spec().spec_id
                snap_id = tbl.metadata.current_snapshot_id or f"s{step_idx}_spec"
                _record_step(step_idx, snap_id, is_new_snapshot=False)

            elif isinstance(op, Rollback):
                target_id = step_snapshot_ids.get(op.target_step_index)
                saved = runner_ckpt_by_step.get(op.target_step_index)
                if isinstance(target_id, int) and tbl.metadata.snapshot_by_id(target_id) is not None:
                    cur_id = tbl.metadata.current_snapshot_id
                    updates_rb: list[Any] = []
                    reqs_rb: list[Any] = []
                    if target_id != cur_id:
                        updates_rb.append(
                            SetSnapshotRefUpdate(
                                snapshot_id=target_id,
                                parent_snapshot_id=cur_id,
                                ref_name=MAIN_BRANCH,
                                type=SnapshotRefType.BRANCH,
                            )
                        )
                        if cur_id is not None:
                            reqs_rb.append(AssertRefSnapshotId(snapshot_id=cur_id, ref=MAIN_BRANCH))
                    if saved is not None:
                        _, _, _, _, target_sch_id, target_spec_id = saved
                        if target_sch_id != tbl.metadata.current_schema_id:
                            updates_rb.append(SetCurrentSchemaUpdate(schema_id=target_sch_id))
                        if target_spec_id != tbl.spec().spec_id:
                            updates_rb.append(SetDefaultSpecUpdate(spec_id=target_spec_id))
                    if updates_rb:
                        with tbl.transaction() as tx:
                            tx._updates += tuple(updates_rb)
                            tx._requirements += tuple(reqs_rb)
                    oracle.rollback_branch(f"step_{op.target_step_index}")
                    if saved is not None:
                        row_coords, tag_to_subtags, active_part_spec, file_path_to_tag, _, _ = deepcopy(saved)
                    _record_step(step_idx, target_id, is_new_snapshot=False)

        final_meta = _uri_to_local_path(tbl.metadata_location)
        return HistoryMaterializationResult(
            history=history,
            table_format="iceberg_v2",
            table_root=_uri_to_local_path(tbl.location()),
            metadata_location=final_meta,
            catalog_db_path=db_path,
            oracle=oracle,
            step_snapshot_ids=step_snapshot_ids,
            snapshot_order=tuple(snapshot_order),
            file_path_to_tag=file_path_to_tag,
            tag_to_file_paths=tag_to_file_paths,
            supported=True,
            detail=f"Materialized {len(snapshot_order)} Iceberg v2 snapshots",
            head_snapshot_key=f"step_{len(history.operations) - 1}",
            _dispose_cb=cat.engine.dispose,
        )
    except Exception:
        cat.engine.dispose()
        raise


# ---------------------------------------------------------------------------
# Iceberg v3 materializer (spec JSON + Avro OCF manifests + Puffin DVs)
# ---------------------------------------------------------------------------

_V3_ML_AVRO_SCHEMA: dict[str, Any] = {
    "type": "record",
    "name": "manifest_file",
    "fields": [
        {"name": "manifest_path", "type": "string"},
        {"name": "manifest_length", "type": "long"},
        {"name": "partition_spec_id", "type": "int"},
        {"name": "content", "type": "int"},
        {"name": "sequence_number", "type": "long"},
        {"name": "min_sequence_number", "type": "long"},
        {"name": "added_snapshot_id", "type": "long"},
        {"name": "added_files_count", "type": "int"},
        {"name": "existing_files_count", "type": "int"},
        {"name": "deleted_files_count", "type": "int"},
        {"name": "added_rows_count", "type": "long"},
        {"name": "existing_rows_count", "type": "long"},
        {"name": "deleted_rows_count", "type": "long"},
    ],
}


def _v3_manifest_entry_schema(part_fields: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "type": "record",
        "name": "manifest_entry",
        "fields": [
            {"name": "status", "type": "int"},
            {"name": "snapshot_id", "type": ["null", "long"]},
            {"name": "sequence_number", "type": ["null", "long"]},
            {"name": "file_sequence_number", "type": ["null", "long"]},
            {
                "name": "data_file",
                "type": {
                    "type": "record",
                    "name": "r2",
                    "fields": [
                        {"name": "content", "type": "int"},
                        {"name": "file_path", "type": "string"},
                        {"name": "file_format", "type": "string"},
                        {
                            "name": "partition",
                            "type": {
                                "type": "record",
                                "name": "r102",
                                "fields": part_fields,
                            },
                        },
                        {"name": "record_count", "type": "long"},
                        {"name": "file_size_in_bytes", "type": "long"},
                        {"name": "equality_ids", "type": ["null", {"type": "array", "items": "int"}]},
                        {"name": "referenced_data_file", "type": ["null", "string"]},
                        {"name": "content_offset", "type": ["null", "long"]},
                        {"name": "content_size_in_bytes", "type": ["null", "long"]},
                    ],
                },
            },
        ],
    }


def _write_puffin_dv_blob(path: Path, ref_data_file_uri: str, positions: list[int]) -> tuple[int, int]:
    """Write a spec-compliant Iceberg v3 Puffin file with deletion-vector-v1 blob."""
    bm = pyroaring.BitMap64(positions)
    roaring_bytes = bm.serialize()
    inner = struct.pack(">I", _ICEBERG_DV_MAGIC) + roaring_bytes
    crc = zlib.crc32(inner) & 0xFFFFFFFF
    blob_payload = struct.pack(">I", len(inner)) + inner + struct.pack(">I", crc)
    offset = len(_PUFFIN_MAGIC)
    size = len(blob_payload)
    footer_obj = {
        "blobs": [
            {
                "type": "deletion-vector-v1",
                "fields": [2147483546, 2147483545],
                "snapshot-id": 1,
                "sequence-number": 1,
                "offset": offset,
                "length": size,
                "properties": {"referenced-data-file": ref_data_file_uri},
            }
        ],
        "properties": {"created-by": "lakeguard"},
    }
    footer_bytes = json.dumps(footer_obj).encode("utf-8")
    flags = struct.pack("<I", 0)
    footer_len = struct.pack("<I", len(footer_bytes))
    full = _PUFFIN_MAGIC + blob_payload + footer_bytes + footer_len + flags + _PUFFIN_MAGIC
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(full)
    return offset, size


def _materialize_iceberg_v3(
    history: GeneratedHistory,
    create_op: CreateTable,
    base_dir: Path,
) -> HistoryMaterializationResult:
    tbl_dir = base_dir / "iceberg_v3_tbl"
    meta_dir = tbl_dir / "metadata"
    data_dir = tbl_dir / "data"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    v3_cols = _strip_physical_names(create_op.columns)
    oracle = ReferenceTableState(v3_cols)
    seq_num = 0
    schema_id = 0
    spec_id = 0
    unpart_spec_id = 999
    active_part_spec = tuple(create_op.partition_spec)
    all_schemas: list[dict[str, Any]] = [
        {"type": "struct", "schema-id": 0, "fields": [_field_to_ice_json(f) for f in v3_cols]}
    ]

    def _spec_fields_json(spec: tuple[tuple[str, str], ...], s_id: int) -> dict[str, Any]:
        sch = oracle.current_schema()
        pfs: list[dict[str, Any]] = []
        for idx, (cn, tr) in enumerate(spec):
            f = sch.field_by_name(cn)
            if f is not None:
                pfs.append(
                    {
                        "name": f"{cn}_{_safe_tag(tr)}",
                        "transform": tr,
                        "source-id": f.field_id,
                        "field-id": 1000 + s_id * 10 + idx,
                    }
                )
        return {"spec-id": s_id, "fields": pfs}

    partition_specs: list[dict[str, Any]] = [_spec_fields_json(active_part_spec, spec_id)]
    if active_part_spec:
        partition_specs.append({"spec-id": unpart_spec_id, "fields": []})
    snapshots: list[dict[str, Any]] = []
    snap_manifests: dict[int, list[dict[str, Any]]] = {}
    current_snap_id: int | None = None
    refs: dict[str, Any] = {}
    meta_ver = 1
    data_counter = 0

    row_coords: dict[tuple[str, int], tuple[str, str, int, tuple[tuple[str, Any], ...], int]] = {}
    file_path_to_tag: dict[str, str] = {}
    tag_to_file_paths: dict[str, list[Path]] = {}
    step_snapshot_ids: dict[int, int | str] = {}
    snapshot_order: list[int | str] = []
    runner_ckpt_by_step: dict[int, Any] = {}

    def _flush_metadata() -> Path:
        nonlocal meta_ver
        doc = {
            "format-version": 3,
            "table-uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"lg-v3-{history.seed}")),
            "location": _path_to_file_uri(tbl_dir),
            "last-sequence-number": seq_num,
            "last-updated-ms": int(time.time() * 1000),
            "last-column-id": oracle._next_fid - 1,
            "current-schema-id": schema_id,
            "schemas": all_schemas,
            "default-spec-id": spec_id,
            "partition-specs": partition_specs,
            "last-partition-id": 1000 + spec_id * 10 + 9,
            "current-snapshot-id": current_snap_id if current_snap_id is not None else -1,
            "snapshots": snapshots,
            "refs": refs,
            "properties": {"format-version": "3"},
        }
        p = meta_dir / f"v{meta_ver}.metadata.json"
        p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        (meta_dir / "version-hint.text").write_text(str(meta_ver), encoding="utf-8")
        meta_ver += 1
        return p

    def _part_avro_fields(s_id: int) -> list[dict[str, Any]]:
        sp = next(s for s in partition_specs if s["spec-id"] == s_id)
        out: list[dict[str, Any]] = []
        for pf in sp["fields"]:
            tr = pf["transform"]
            src_name = pf["name"].rsplit("_", 1)[0]
            f_src = oracle.current_schema().field_by_name(src_name) or oracle.current_schema().field_by_id(pf.get("source-id", -1))
            if tr.startswith("bucket") or tr in ("year", "month", "hour"):
                t_avro = "int"
            elif tr.startswith("truncate") and f_src is not None and isinstance(f_src.logical_type, IntType):
                t_avro = "int"
            elif tr == "identity":
                t_avro = "int" if (f_src is not None and isinstance(f_src.logical_type, IntType)) else "string"
            else:
                t_avro = "string"
            out.append({"name": pf["name"], "type": ["null", t_avro]})
        return out

    def _part_dict_for(pt: tuple[tuple[str, Any], ...], s_id: int) -> dict[str, Any]:
        sp = next(s for s in partition_specs if s["spec-id"] == s_id)
        d: dict[str, Any] = {}
        for idx, pf in enumerate(sp["fields"]):
            val = pt[idx][1] if idx < len(pt) else None
            d[pf["name"]] = val
        return d

    def _commit_v3(
        new_data_entries: list[dict[str, Any]],
        new_del_entries: list[dict[str, Any]],
        keep_old: bool,
        *,
        summary_op: str = "append",
        data_seq: int,
        del_spec_id: int | None = None,
    ) -> int:
        nonlocal current_snap_id
        s_id = len(snapshots) + 101
        cid = uuid.uuid4()
        parent_mfs = list(snap_manifests.get(current_snap_id, [])) if (current_snap_id and keep_old) else []
        mfs_for_snap: list[dict[str, Any]] = list(parent_mfs)

        def _write_manifest(entries: list[dict[str, Any]], content_int: int, suffix: str, m_spec_id: int) -> None:
            if not entries:
                return
            mpath = meta_dir / f"{cid}-{suffix}.avro"
            avro_sch = _v3_manifest_entry_schema(_part_avro_fields(m_spec_id))
            _write_avro_ocf(
                mpath,
                avro_sch,
                entries,
                meta={"content": "data" if content_int == 0 else "deletes", "format-version": "3"},
            )
            mfs_for_snap.append(
                {
                    "manifest_path": _path_to_file_uri(mpath),
                    "manifest_length": mpath.stat().st_size,
                    "partition_spec_id": m_spec_id,
                    "content": content_int,
                    "sequence_number": data_seq,
                    "min_sequence_number": data_seq,
                    "added_snapshot_id": s_id,
                    "added_files_count": len(entries),
                    "existing_files_count": 0,
                    "deleted_files_count": 0,
                    "added_rows_count": sum(e["data_file"]["record_count"] for e in entries),
                    "existing_rows_count": 0,
                    "deleted_rows_count": 0,
                }
            )

        _write_manifest(new_data_entries, 0, "data", spec_id)
        _write_manifest(new_del_entries, 1, "del", del_spec_id if del_spec_id is not None else spec_id)
        ml_path = meta_dir / f"snap-{s_id}-0-{cid}.avro"
        _write_avro_ocf(ml_path, _V3_ML_AVRO_SCHEMA, mfs_for_snap, meta={"format-version": "3"})
        snap_entry: dict[str, Any] = {
            "snapshot-id": s_id,
            "sequence-number": data_seq,
            "timestamp-ms": int(time.time() * 1000),
            "summary": {"operation": summary_op},
            "manifest-list": _path_to_file_uri(ml_path),
            "schema-id": schema_id,
        }
        if current_snap_id is not None:
            snap_entry["parent-snapshot-id"] = current_snap_id
        snapshots.append(snap_entry)
        snap_manifests[s_id] = mfs_for_snap
        current_snap_id = s_id
        refs["main"] = {"snapshot-id": s_id, "type": "branch"}
        return s_id

    latest_meta = _flush_metadata()
    oracle.commit_snapshot("s0_empty")
    oracle.commit_snapshot("step_0")
    step_snapshot_ids[0] = "s0_empty"
    runner_ckpt_by_step[0] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

    def _write_v3_parquet(subtag: str, rows_list: list[dict[str, Any]], pt: tuple[tuple[str, Any], ...]) -> tuple[dict[str, Any], str]:
        nonlocal data_counter
        data_counter += 1
        cur_sch = oracle.current_schema()
        pa_tbl = _rows_to_pa_table(rows_list, cur_sch.fields)
        p = data_dir / f"part-{data_counter:05d}-{_safe_tag(subtag)}.parquet"
        pq.write_table(pa_tbl, p)
        uri = _path_to_file_uri(p)
        file_path_to_tag[str(p)] = subtag
        tag_to_file_paths.setdefault(subtag, []).append(p)
        df_rec = {
            "content": 0,
            "file_path": uri,
            "file_format": "PARQUET",
            "partition": _part_dict_for(pt, spec_id),
            "record_count": len(rows_list),
            "file_size_in_bytes": p.stat().st_size,
            "equality_ids": None,
            "referenced_data_file": None,
            "content_offset": None,
            "content_size_in_bytes": None,
        }
        return df_rec, uri

    def _entry_wrap(df_rec: dict[str, Any], dseq: int, s_id: int) -> dict[str, Any]:
        return {
            "status": 1,
            "snapshot_id": s_id,
            "sequence_number": dseq,
            "file_sequence_number": dseq,
            "data_file": df_rec,
        }

    for step_idx, op in enumerate(history.operations[1:], start=1):
        if isinstance(op, InsertBatch):
            seq_num += 1
            cur_sch = oracle.current_schema()
            grouped = _partition_rows_for_spec(op.rows, cur_sch, active_part_spec)
            d_entries: list[dict[str, Any]] = []
            for g_idx, (pt, idx_rows) in enumerate(grouped):
                subtag = op.file_tag if len(grouped) == 1 else f"{op.file_tag}__p{g_idx}"
                raw_rows = [r for _, r in idx_rows]
                df_rec, uri = _write_v3_parquet(subtag, raw_rows, pt)
                d_entries.append(_entry_wrap(df_rec, seq_num, len(snapshots) + 101))
                oracle.insert(raw_rows, file_tag=subtag, seq_num=seq_num, partition=pt, spec_id=spec_id)
                for subpos, (orig_idx, _) in enumerate(idx_rows):
                    row_coords[(op.file_tag, orig_idx)] = (subtag, uri, subpos, pt, spec_id)
            s_id = _commit_v3(d_entries, [], True, data_seq=seq_num)
            latest_meta = _flush_metadata()
            oracle.commit_snapshot(s_id)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = s_id
            if not snapshot_order or snapshot_order[-1] != s_id:
                snapshot_order.append(s_id)
            runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

        elif isinstance(op, DeleteDV):
            seq_num += 1
            by_file: dict[tuple[str, str, int, tuple[tuple[str, Any], ...]], list[int]] = {}
            for pos in op.positions:
                coords = row_coords.get((op.file_tag, pos))
                if coords is not None:
                    subtag, uri, subpos, pt, sp_id = coords
                    by_file.setdefault((subtag, uri, sp_id, pt), []).append(subpos)
            del_entries: list[dict[str, Any]] = []
            for (subtag, uri, sp_id, pt), pos_list in by_file.items():
                oracle.dv_delete(subtag, set(pos_list))
                data_counter += 1
                pf_path = data_dir / f"dv-{data_counter:05d}.puffin"
                off, sz = _write_puffin_dv_blob(pf_path, uri, pos_list)
                del_entries.append(
                    _entry_wrap(
                        {
                            "content": 1,
                            "file_path": _path_to_file_uri(pf_path),
                            "file_format": "PUFFIN",
                            "partition": _part_dict_for(pt, sp_id),
                            "record_count": len(pos_list),
                            "file_size_in_bytes": pf_path.stat().st_size,
                            "equality_ids": None,
                            "referenced_data_file": uri,
                            "content_offset": off,
                            "content_size_in_bytes": sz,
                        },
                        seq_num,
                        len(snapshots) + 101,
                    )
                )
            if del_entries:
                s_id = _commit_v3([], del_entries, True, summary_op="delete", data_seq=seq_num)
                latest_meta = _flush_metadata()
            else:
                s_id = current_snap_id or "s0_empty"
            oracle.commit_snapshot(s_id)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = s_id
            if not snapshot_order or snapshot_order[-1] != s_id:
                snapshot_order.append(s_id)
            runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

        elif isinstance(op, DeletePosition):
            seq_num += 1
            del_pairs: set[tuple[str, int]] = set()
            by_part: dict[tuple[int, tuple[tuple[str, Any], ...]], list[tuple[str, int]]] = {}
            for tag, pos in op.targets:
                coords = row_coords.get((tag, pos))
                if coords is None:
                    continue
                subtag, uri, subpos, pt, sp_id = coords
                del_pairs.add((subtag, subpos))
                by_part.setdefault((sp_id, pt), []).append((uri, subpos))
            if del_pairs:
                oracle.position_delete(del_pairs, delete_seq=next_seq if False else seq_num)
            del_entries = []
            for p_idx, ((sp_id, pt), entries) in enumerate(by_part.items()):
                data_counter += 1
                pf = data_dir / f"posdel-{data_counter:05d}-{p_idx}.parquet"
                pos_tbl = pa.table(
                    {
                        "file_path": pa.array([e[0] for e in entries], type=pa.string()),
                        "pos": pa.array([e[1] for e in entries], type=pa.int64()),
                    },
                    schema=pa.schema(
                        [
                            pa.field("file_path", pa.string(), metadata={"PARQUET:field_id": "2147483546"}),
                            pa.field("pos", pa.int64(), metadata={"PARQUET:field_id": "2147483545"}),
                        ]
                    ),
                )
                pq.write_table(pos_tbl, pf)
                del_entries.append(
                    _entry_wrap(
                        {
                            "content": 1,
                            "file_path": _path_to_file_uri(pf),
                            "file_format": "PARQUET",
                            "partition": _part_dict_for(pt, sp_id),
                            "record_count": len(entries),
                            "file_size_in_bytes": pf.stat().st_size,
                            "equality_ids": None,
                            "referenced_data_file": None,
                            "content_offset": None,
                            "content_size_in_bytes": None,
                        },
                        seq_num,
                        len(snapshots) + 101,
                    )
                )
            d_entries = []
            if op.same_seq_insert_rows and op.same_seq_file_tag:
                cur_sch = oracle.current_schema()
                grouped = _partition_rows_for_spec(op.same_seq_insert_rows, cur_sch, active_part_spec)
                for g_idx, (pt, idx_rows) in enumerate(grouped):
                    subtag = op.same_seq_file_tag if len(grouped) == 1 else f"{op.same_seq_file_tag}__p{g_idx}"
                    raw_rows = [r for _, r in idx_rows]
                    df_rec, uri = _write_v3_parquet(subtag, raw_rows, pt)
                    d_entries.append(_entry_wrap(df_rec, seq_num, len(snapshots) + 101))
                    oracle.insert(raw_rows, file_tag=subtag, seq_num=seq_num, partition=pt, spec_id=spec_id)
                    for subpos, (orig_idx, _) in enumerate(idx_rows):
                        row_coords[(op.same_seq_file_tag, orig_idx)] = (subtag, uri, subpos, pt, spec_id)
            if del_entries or d_entries:
                s_id = _commit_v3(d_entries, del_entries, True, summary_op="delete", data_seq=seq_num)
                latest_meta = _flush_metadata()
            else:
                s_id = current_snap_id or "s0_empty"
            oracle.commit_snapshot(s_id)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = s_id
            if not snapshot_order or snapshot_order[-1] != s_id:
                snapshot_order.append(s_id)
            runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

        elif isinstance(op, DeleteEquality):
            seq_num += 1
            cur_sch = oracle.current_schema()
            eq_fields = [cur_sch.field_by_name(cn) for cn in op.equality_col_names if cur_sch.field_by_name(cn) is not None]
            eq_fids = [f.field_id for f in eq_fields]  # type: ignore[union-attr]
            eq_rows = [{f.name: k_tup[i] for i, f in enumerate(eq_fields)} for k_tup in op.keys]  # type: ignore[union-attr]
            oracle.equality_delete(
                eq_fids,
                op.keys,
                delete_seq=seq_num,
                partition=None if op.unpartitioned else op.partition,
                spec_id=None if op.unpartitioned else spec_id,
            )
            data_counter += 1
            eq_p = data_dir / f"eqdel-{data_counter:05d}.parquet"
            pq.write_table(_rows_to_pa_table(eq_rows, tuple(eq_fields)), eq_p)  # type: ignore[arg-type]
            use_unpart_v3 = op.unpartitioned and bool(active_part_spec)
            del_sp_v3 = unpart_spec_id if use_unpart_v3 else spec_id
            eq_pt = () if del_sp_v3 == unpart_spec_id else (op.partition or tuple((c, None) for c, _ in active_part_spec))
            del_entries = [
                _entry_wrap(
                    {
                        "content": 2,
                        "file_path": _path_to_file_uri(eq_p),
                        "file_format": "PARQUET",
                        "partition": _part_dict_for(eq_pt, del_sp_v3),
                        "record_count": len(eq_rows),
                        "file_size_in_bytes": eq_p.stat().st_size,
                        "equality_ids": eq_fids,
                        "referenced_data_file": None,
                        "content_offset": None,
                        "content_size_in_bytes": None,
                    },
                    seq_num,
                    len(snapshots) + 101,
                )
            ]
            d_entries = []
            if op.same_seq_insert_rows and op.same_seq_file_tag:
                grouped = _partition_rows_for_spec(op.same_seq_insert_rows, cur_sch, active_part_spec)
                for g_idx, (pt, idx_rows) in enumerate(grouped):
                    subtag = op.same_seq_file_tag if len(grouped) == 1 else f"{op.same_seq_file_tag}__p{g_idx}"
                    raw_rows = [r for _, r in idx_rows]
                    df_rec, uri = _write_v3_parquet(subtag, raw_rows, pt)
                    d_entries.append(_entry_wrap(df_rec, seq_num, len(snapshots) + 101))
                    oracle.insert(raw_rows, file_tag=subtag, seq_num=seq_num, partition=pt, spec_id=spec_id)
                    for subpos, (orig_idx, _) in enumerate(idx_rows):
                        row_coords[(op.same_seq_file_tag, orig_idx)] = (subtag, uri, subpos, pt, spec_id)
            s_id = _commit_v3(d_entries, del_entries, True, summary_op="delete", data_seq=seq_num, del_spec_id=del_sp_v3)
            latest_meta = _flush_metadata()
            oracle.commit_snapshot(s_id)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = s_id
            if not snapshot_order or snapshot_order[-1] != s_id:
                snapshot_order.append(s_id)
            runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

        elif isinstance(op, (UpdateRows, CompactFiles)):
            seq_num += 1
            cur_sch = oracle.current_schema()
            if isinstance(op, UpdateRows):
                oracle.update(
                    lambda r, wc=op.where_col, wv=op.where_val: r.get(wc) == wv,
                    lambda r, upd=op.updates: {**r, **upd},
                    file_tag=op.file_tag,
                    seq_num=seq_num,
                )
                out_tag = op.file_tag
            else:
                oracle.compact(new_file_tag=op.new_file_tag, seq_num=seq_num)
                out_tag = op.new_file_tag

            live_rows = [
                {f.name: row.values_by_fid.get(f.field_id, f.initial_default) for f in cur_sch.fields}
                for row in oracle._rows
            ]
            oracle._rows = []
            d_entries = []
            grouped_v3 = _partition_rows_for_spec(live_rows, cur_sch, active_part_spec)
            for g_idx, (pt, idx_rows) in enumerate(grouped_v3):
                subtag = out_tag if len(grouped_v3) == 1 else f"{out_tag}__p{g_idx}"
                raw_rows = [r for _, r in idx_rows]
                df_rec, uri = _write_v3_parquet(subtag, raw_rows, pt)
                d_entries.append(_entry_wrap(df_rec, seq_num, len(snapshots) + 101))
                oracle.insert(raw_rows, file_tag=subtag, seq_num=seq_num, partition=pt, spec_id=spec_id)
                for subpos, (orig_idx, _) in enumerate(idx_rows):
                    row_coords[(out_tag, orig_idx)] = (subtag, uri, subpos, pt, spec_id)
            s_id = _commit_v3(d_entries, [], False, summary_op="overwrite", data_seq=seq_num)
            latest_meta = _flush_metadata()
            oracle.commit_snapshot(s_id)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = s_id
            if not snapshot_order or snapshot_order[-1] != s_id:
                snapshot_order.append(s_id)
            runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

        elif isinstance(op, (RenameColumn, DropColumn, AddColumn, WidenType)):
            if isinstance(op, RenameColumn):
                oracle.rename_column(op.old_name, op.new_name)
            elif isinstance(op, DropColumn):
                oracle.drop_column(op.name)
            elif isinstance(op, AddColumn):
                oracle.add_column(
                    op.name,
                    op.logical_type,
                    nullable=op.nullable,
                    initial_default=op.initial_default,
                    write_default=op.write_default,
                )
            else:
                oracle.widen_type(op.name, op.new_type)
            schema_id += 1
            oracle._schema_id = schema_id
            all_schemas.append(
                {
                    "type": "struct",
                    "schema-id": schema_id,
                    "fields": [_field_to_ice_json(f) for f in oracle.current_schema().fields],
                }
            )
            latest_meta = _flush_metadata()
            s_key = current_snap_id if current_snap_id is not None else "s0_empty"
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = s_key
            runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

        elif isinstance(op, EvolvePartition):
            spec_id += 1
            oracle.evolve_partition(op.new_spec)
            oracle._spec_id = spec_id
            active_part_spec = tuple(op.new_spec)
            partition_specs.append(_spec_fields_json(active_part_spec, spec_id))
            latest_meta = _flush_metadata()
            s_key = current_snap_id if current_snap_id is not None else "s0_empty"
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = s_key
            runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

        elif isinstance(op, RewritePositionDeletes):
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = current_snap_id or "s0_empty"
            runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

        elif isinstance(op, Rollback):
            target_id = step_snapshot_ids.get(op.target_step_index)
            if isinstance(target_id, int):
                current_snap_id = target_id
                refs["main"] = {"snapshot-id": target_id, "type": "branch"}
                step_key = f"step_{op.target_step_index}"
                oracle.rollback_branch(step_key if step_key in oracle.snapshots else target_id)
                schema_id = oracle._schema_id
                spec_id = oracle._spec_id
                saved = runner_ckpt_by_step.get(op.target_step_index)
                if saved is not None:
                    row_coords, active_part_spec, file_path_to_tag = deepcopy(saved)
                latest_meta = _flush_metadata()
                oracle.commit_snapshot(f"step_{step_idx}")
                step_snapshot_ids[step_idx] = target_id
                runner_ckpt_by_step[step_idx] = (deepcopy(row_coords), active_part_spec, dict(file_path_to_tag))

    return HistoryMaterializationResult(
        history=history,
        table_format="iceberg_v3",
        table_root=tbl_dir,
        metadata_location=latest_meta,
        catalog_db_path=None,
        oracle=oracle,
        step_snapshot_ids=step_snapshot_ids,
        snapshot_order=tuple(snapshot_order),
        file_path_to_tag=file_path_to_tag,
        tag_to_file_paths=tag_to_file_paths,
        supported=True,
        detail=f"Materialized {len(snapshot_order)} Iceberg v3 snapshots",
        head_snapshot_key=f"step_{len(history.operations) - 1}",
    )


# ---------------------------------------------------------------------------
# Delta Lake materializer (_delta_log JSON commits + Z85 DVs + columnMapping)
# ---------------------------------------------------------------------------


def _materialize_delta(
    history: GeneratedHistory,
    create_op: CreateTable,
    base_dir: Path,
) -> HistoryMaterializationResult:
    tbl_dir = base_dir / "delta_tbl"
    log_dir = tbl_dir / "_delta_log"
    log_dir.mkdir(parents=True, exist_ok=True)

    cm_mode = create_op.delta_column_mapping
    oracle = ReferenceTableState(create_op.columns)
    part_cols = tuple(c for c, _ in create_op.partition_spec)
    table_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"lg-delta-{history.seed}"))
    version = 0
    file_counter = 0

    reader_features = ["timestampNtz"]
    writer_features = ["timestampNtz", "allowColumnDefaults"]
    if cm_mode != "none":
        reader_features.append("columnMapping")
        writer_features.append("columnMapping")
    if create_op.delta_enable_dv:
        reader_features.append("deletionVectors")
        writer_features.append("deletionVectors")
    if create_op.delta_enable_type_widening:
        reader_features.append("typeWidening")
        writer_features.append("typeWidening")

    def _build_config() -> dict[str, str]:
        cfg: dict[str, str] = {
            "delta.columnMapping.mode": cm_mode,
            "delta.columnMapping.maxColumnId": str(oracle._next_fid - 1),
        }
        if create_op.delta_enable_dv:
            cfg["delta.enableDeletionVectors"] = "true"
        if create_op.delta_enable_type_widening:
            cfg["delta.enableTypeWidening"] = "true"
        return cfg

    def _metadata_action() -> dict[str, Any]:
        sch = oracle.current_schema()
        return {
            "metaData": {
                "id": table_id,
                "format": {"provider": "parquet", "options": {}},
                "schemaString": json.dumps(
                    {
                        "type": "struct",
                        "fields": [_field_to_delta_json(f, cm_mode=cm_mode) for f in sch.fields],
                    }
                ),
                "partitionColumns": list(part_cols),
                "configuration": _build_config(),
                "createdTime": int(time.time() * 1000),
            }
        }

    # Commit version 0 (protocol + metaData)
    v0_actions = [
        {
            "protocol": {
                "minReaderVersion": 3,
                "minWriterVersion": 7,
                "readerFeatures": reader_features,
                "writerFeatures": writer_features,
            }
        },
        _metadata_action(),
    ]
    (log_dir / f"{version:020d}.json").write_text("\n".join(json.dumps(a) for a in v0_actions) + "\n", encoding="utf-8")

    # Track active Add actions by relative path for clean remove+add on DV/compaction/restore
    active_adds: dict[str, dict[str, Any]] = {}
    active_dv_positions: dict[str, set[int]] = {}
    row_coords: dict[tuple[str, int], tuple[str, str, int, tuple[tuple[str, Any], ...]]] = {}
    subtag_to_relpath: dict[str, str] = {}
    file_path_to_tag: dict[str, str] = {}
    tag_to_file_paths: dict[str, list[Path]] = {}
    step_snapshot_ids: dict[int, int | str] = {0: 0}
    snapshot_order: list[int | str] = [0]
    runner_ckpt_by_step: dict[int, Any] = {}

    oracle.commit_snapshot(0)
    oracle.commit_snapshot("step_0")
    runner_ckpt_by_step[0] = (deepcopy(active_adds), deepcopy(active_dv_positions), deepcopy(row_coords), dict(subtag_to_relpath), part_cols)

    def _commit_delta(actions: list[dict[str, Any]]) -> int:
        nonlocal version
        version += 1
        actions_with_info = [
            {"commitInfo": {"timestamp": int(time.time() * 1000), "operation": "WRITE", "isBlindAppend": True}},
            *actions,
        ]
        (log_dir / f"{version:020d}.json").write_text(
            "\n".join(json.dumps(a) for a in actions_with_info) + "\n",
            encoding="utf-8",
        )
        return version

    def _write_delta_data_file(
        subtag: str,
        rows_list: list[dict[str, Any]],
        part_tuple: tuple[tuple[str, Any], ...],
    ) -> tuple[str, dict[str, Any]]:
        nonlocal file_counter
        file_counter += 1
        cur_sch = oracle.current_schema()
        # Omit partition columns from physical Parquet or write them with physical names;
        # writing non-partition cols cleanly delegates partition decoding via partitionValues!
        non_part_fields = tuple(f for f in cur_sch.fields if f.name not in part_cols)
        pa_tbl = _rows_to_pa_table(
            rows_list,
            non_part_fields,
            physical_names=(cm_mode != "none"),
            collection_element_fids=(cm_mode == "none"),
        )
        rel_path = f"part-{file_counter:05d}-{_safe_tag(subtag)}.parquet"
        full_p = tbl_dir / rel_path
        pq.write_table(pa_tbl, full_p)
        file_path_to_tag[str(full_p.resolve())] = subtag
        tag_to_file_paths.setdefault(subtag, []).append(full_p.resolve())

        pv: dict[str, str | None] = {}
        for cn, val in part_tuple:
            fld = cur_sch.field_by_name(cn)
            key = fld.physical_name if (cm_mode != "none" and fld and fld.physical_name) else cn
            pv[key] = None if val is None else str(val)

        add_body = {
            "path": rel_path,
            "partitionValues": pv,
            "size": full_p.stat().st_size,
            "modificationTime": int(time.time() * 1000),
            "dataChange": True,
            "stats": json.dumps({"numRecords": len(rows_list)}),
        }
        active_adds[rel_path] = add_body
        subtag_to_relpath[subtag] = rel_path
        return rel_path, add_body

    def _group_delta_rows(
        rows: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    ) -> list[tuple[tuple[tuple[str, Any], ...], list[tuple[int, dict[str, Any]]]]]:
        if not part_cols:
            return [((), [(idx, r) for idx, r in enumerate(rows)])]
        buckets: dict[tuple[tuple[str, Any], ...], list[tuple[int, dict[str, Any]]]] = {}
        for idx, r in enumerate(rows):
            pt = tuple((cn, r.get(cn)) for cn in part_cols)
            buckets.setdefault(pt, []).append((idx, r))
        return list(buckets.items())

    for step_idx, op in enumerate(history.operations[1:], start=1):
        if isinstance(op, InsertBatch):
            actions: list[dict[str, Any]] = []
            grouped = _group_delta_rows(op.rows)
            for g_idx, (pt, idx_rows) in enumerate(grouped):
                subtag = op.file_tag if len(grouped) == 1 else f"{op.file_tag}__p{g_idx}"
                raw_rows = [r for _, r in idx_rows]
                rel_path, add_body = _write_delta_data_file(subtag, raw_rows, pt)
                actions.append({"add": add_body})
                oracle.insert(raw_rows, file_tag=subtag, partition=pt)
                for subpos, (orig_idx, _) in enumerate(idx_rows):
                    row_coords[(op.file_tag, orig_idx)] = (subtag, rel_path, subpos, pt)
            v = _commit_delta(actions)
            oracle.commit_snapshot(v)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = v
            snapshot_order.append(v)
            runner_ckpt_by_step[step_idx] = (deepcopy(active_adds), deepcopy(active_dv_positions), deepcopy(row_coords), dict(subtag_to_relpath), part_cols)

        elif isinstance(op, DeleteDV):
            by_file: dict[tuple[str, str], set[int]] = {}
            for pos in op.positions:
                coords = row_coords.get((op.file_tag, pos))
                if coords is not None:
                    subtag, rel_path, subpos, _ = coords
                    by_file.setdefault((subtag, rel_path), set()).add(subpos)
            actions = []
            ts_ms = int(time.time() * 1000)
            for (subtag, rel_path), pos_set in by_file.items():
                oracle.dv_delete(subtag, pos_set)
                prev_add = active_adds.get(rel_path)
                if prev_add is None:
                    continue
                existing_pos = active_dv_positions.get(rel_path, set())
                merged_set = existing_pos | pos_set
                active_dv_positions[rel_path] = merged_set
                merged_pos = sorted(merged_set)
                bm = pyroaring.BitMap64(merged_pos)
                payload = struct.pack("<I", _DELTA_DV_MAGIC) + bm.serialize()
                enc = _z85_encode(payload)
                actions.append(
                    {
                        "remove": {
                            "path": rel_path,
                            "deletionTimestamp": ts_ms,
                            "dataChange": True,
                            "extendedFileMetadata": True,
                            "partitionValues": prev_add["partitionValues"],
                            "size": prev_add["size"],
                        }
                    }
                )
                new_add = {
                    **prev_add,
                    "modificationTime": ts_ms,
                    "deletionVector": {
                        "storageType": "i",
                        "pathOrInlineDv": enc,
                        "offset": None,
                        "sizeInBytes": len(payload),
                        "cardinality": len(merged_pos),
                    },
                }
                active_adds[rel_path] = new_add
                actions.append({"add": new_add})
            v = _commit_delta(actions) if actions else version
            oracle.commit_snapshot(v)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = v
            if not snapshot_order or snapshot_order[-1] != v:
                snapshot_order.append(v)
            runner_ckpt_by_step[step_idx] = (deepcopy(active_adds), deepcopy(active_dv_positions), deepcopy(row_coords), dict(subtag_to_relpath), part_cols)

        elif isinstance(op, (UpdateRows, CompactFiles)):
            cur_sch = oracle.current_schema()
            if isinstance(op, UpdateRows):
                oracle.update(
                    lambda r, wc=op.where_col, wv=op.where_val: r.get(wc) == wv,
                    lambda r, upd=op.updates: {**r, **upd},
                    file_tag=op.file_tag,
                )
                out_tag = op.file_tag
            else:
                oracle.compact(new_file_tag=op.new_file_tag)
                out_tag = op.new_file_tag

            live_rows = [
                {f.name: row.values_by_fid.get(f.field_id, f.initial_default) for f in cur_sch.fields}
                for row in oracle._rows
            ]
            oracle._rows = []
            ts_ms = int(time.time() * 1000)
            actions = [
                {
                    "remove": {
                        "path": rp,
                        "deletionTimestamp": ts_ms,
                        "dataChange": isinstance(op, UpdateRows),
                        "extendedFileMetadata": True,
                        "partitionValues": a["partitionValues"],
                        "size": a["size"],
                    }
                }
                for rp, a in active_adds.items()
            ]
            active_adds.clear()
            active_dv_positions.clear()
            grouped_d = _group_delta_rows(live_rows)
            for g_idx, (pt, idx_rows) in enumerate(grouped_d):
                subtag = out_tag if len(grouped_d) == 1 else f"{out_tag}_rw{g_idx}"
                raw_rows = [r for _, r in idx_rows]
                rel_path, add_body = _write_delta_data_file(subtag, raw_rows, pt)
                actions.append({"add": add_body})
                oracle.insert(raw_rows, file_tag=subtag, partition=pt)
                for subpos, (orig_idx, _) in enumerate(idx_rows):
                    row_coords[(out_tag, orig_idx)] = (subtag, rel_path, subpos, pt)
            v = _commit_delta(actions)
            oracle.commit_snapshot(v)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = v
            snapshot_order.append(v)
            runner_ckpt_by_step[step_idx] = (deepcopy(active_adds), deepcopy(active_dv_positions), deepcopy(row_coords), dict(subtag_to_relpath), part_cols)

        elif isinstance(op, (RenameColumn, DropColumn, AddColumn, WidenType)):
            if isinstance(op, RenameColumn):
                oracle.rename_column(op.old_name, op.new_name)
                if op.old_name in part_cols:
                    part_cols = tuple(op.new_name if c == op.old_name else c for c in part_cols)
            elif isinstance(op, DropColumn):
                oracle.drop_column(op.name)
            elif isinstance(op, AddColumn):
                oracle.add_column(
                    op.name,
                    op.logical_type,
                    nullable=op.nullable,
                    initial_default=op.initial_default,
                    write_default=op.write_default,
                    physical_name=f"col_{oracle._next_fid}",
                )
            else:
                oracle.widen_type(op.name, op.new_type)
            v = _commit_delta([_metadata_action()])
            oracle.commit_snapshot(v)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = v
            snapshot_order.append(v)
            runner_ckpt_by_step[step_idx] = (deepcopy(active_adds), deepcopy(active_dv_positions), deepcopy(row_coords), dict(subtag_to_relpath), part_cols)

        elif isinstance(op, Restore):
            target_v = step_snapshot_ids.get(op.target_step_index)
            if isinstance(target_v, int):
                oracle.restore_version(target_v, version + 1)
                saved = runner_ckpt_by_step.get(op.target_step_index)
                ts_ms = int(time.time() * 1000)
                if saved is not None:
                    old_adds, old_dvs, row_coords, subtag_to_relpath, part_cols = deepcopy(saved)
                else:
                    old_adds, old_dvs = {}, {}
                # Emit net Delta log actions (remove discarded/changed files, add restored/changed files)
                # avoiding redundant same-path remove+add on unmodified active files.
                actions = []
                for rp, a in active_adds.items():
                    old_a = old_adds.get(rp)
                    if old_a is None or old_a.get("deletionVector") != a.get("deletionVector"):
                        actions.append(
                            {
                                "remove": {
                                    "path": rp,
                                    "deletionTimestamp": ts_ms,
                                    "dataChange": True,
                                    "extendedFileMetadata": True,
                                    "partitionValues": a["partitionValues"],
                                    "size": a["size"],
                                }
                            }
                        )
                next_active_adds: dict[str, dict[str, Any]] = {}
                for rp, old_a in old_adds.items():
                    cur_a = active_adds.get(rp)
                    if cur_a is not None and cur_a.get("deletionVector") == old_a.get("deletionVector"):
                        next_active_adds[rp] = cur_a
                    else:
                        new_a = {**old_a, "modificationTime": ts_ms}
                        next_active_adds[rp] = new_a
                        actions.append({"add": new_a})
                active_adds.clear()
                active_adds.update(next_active_adds)
                active_dv_positions.clear()
                active_dv_positions.update(old_dvs)
                actions.append(_metadata_action())
                v = _commit_delta(actions)
                oracle.commit_snapshot(f"step_{step_idx}")
                step_snapshot_ids[step_idx] = v
                snapshot_order.append(v)
                runner_ckpt_by_step[step_idx] = (deepcopy(active_adds), deepcopy(active_dv_positions), deepcopy(row_coords), dict(subtag_to_relpath), part_cols)

    return HistoryMaterializationResult(
        history=history,
        table_format="delta",
        table_root=tbl_dir,
        metadata_location=log_dir / f"{version:020d}.json",
        catalog_db_path=None,
        oracle=oracle,
        step_snapshot_ids=step_snapshot_ids,
        snapshot_order=tuple(snapshot_order),
        file_path_to_tag=file_path_to_tag,
        tag_to_file_paths=tag_to_file_paths,
        supported=True,
        detail=f"Materialized {len(snapshot_order)} Delta versions",
        head_snapshot_key=f"step_{len(history.operations) - 1}",
    )


# ---------------------------------------------------------------------------
# Parquet multi-file dataset materializer
# ---------------------------------------------------------------------------


def _materialize_parquet(
    history: GeneratedHistory,
    create_op: CreateTable,
    base_dir: Path,
) -> HistoryMaterializationResult:
    ds_dir = base_dir / "parquet_ds"
    ds_dir.mkdir(parents=True, exist_ok=True)
    oracle = ReferenceTableState(create_op.columns)
    file_counter = 0
    file_path_to_tag: dict[str, str] = {}
    tag_to_file_paths: dict[str, list[Path]] = {}
    step_snapshot_ids: dict[int, int | str] = {0: 0}
    snapshot_order: list[int | str] = []
    oracle.commit_snapshot("step_0")

    for step_idx, op in enumerate(history.operations[1:], start=1):
        if isinstance(op, InsertBatch):
            file_counter += 1
            cur_sch = oracle.current_schema()
            pa_tbl = _rows_to_pa_table(op.rows, cur_sch.fields)
            p = ds_dir / f"part-{file_counter:05d}-{_safe_tag(op.file_tag)}.parquet"
            use_int96 = bool(create_op.use_int96_timestamps or op.use_int96_timestamps)
            pq.write_table(
                pa_tbl,
                p,
                use_deprecated_int96_timestamps=use_int96,
                row_group_size=max(1, len(op.rows) // 2),
            )
            oracle.insert(op.rows, file_tag=op.file_tag)
            file_path_to_tag[str(p.resolve())] = op.file_tag
            tag_to_file_paths.setdefault(op.file_tag, []).append(p.resolve())
            snap_id = file_counter
            oracle.commit_snapshot(snap_id)
            oracle.commit_snapshot(f"step_{step_idx}")
            step_snapshot_ids[step_idx] = snap_id
            snapshot_order.append(snap_id)

    return HistoryMaterializationResult(
        history=history,
        table_format="parquet",
        table_root=ds_dir,
        metadata_location=None,
        catalog_db_path=None,
        oracle=oracle,
        step_snapshot_ids=step_snapshot_ids,
        snapshot_order=tuple(snapshot_order),
        file_path_to_tag=file_path_to_tag,
        tag_to_file_paths=tag_to_file_paths,
        supported=True,
        detail=f"Materialized {len(file_path_to_tag)} Parquet files",
        head_snapshot_key=f"step_{len(history.operations) - 1}",
    )


# ---------------------------------------------------------------------------
# Semantic coverage-guided table history generator
# ---------------------------------------------------------------------------

ALL_SEMANTIC_FEATURES: frozenset[str] = frozenset(
    {
        "pos_delete",
        "eq_delete",
        "same_seq_eq_delete",
        "dv_delete",
        "update_rows",
        "compact",
        "rename",
        "drop_reuse",
        "add_default",
        "widen_int",
        "widen_float",
        "widen_decimal",
        "widen_date",
        "part_evolution",
        "rollback_restore",
        "nested_types",
        "int96",
        "edge_values",
    }
)


def extract_history_features(history: GeneratedHistory) -> set[str]:
    feats: set[str] = set()
    for op in history.operations:
        if isinstance(op, CreateTable):
            if op.use_int96_timestamps:
                feats.add("int96")
            if any(isinstance(c.logical_type, (StructType, ListType, MapType)) for c in op.columns):
                feats.add("nested_types")
        elif isinstance(op, InsertBatch):
            if op.include_edge_values:
                feats.add("edge_values")
            if op.use_int96_timestamps:
                feats.add("int96")
        elif isinstance(op, UpdateRows):
            feats.add("update_rows")
        elif isinstance(op, DeletePosition):
            feats.add("pos_delete")
        elif isinstance(op, DeleteEquality):
            feats.add("eq_delete")
            if op.same_seq_insert_rows:
                feats.add("same_seq_eq_delete")
        elif isinstance(op, DeleteDV):
            feats.add("dv_delete")
        elif isinstance(op, CompactFiles):
            feats.add("compact")
        elif isinstance(op, RenameColumn):
            feats.add("rename")
        elif isinstance(op, AddColumn):
            if op.reuse_dropped_name:
                feats.add("drop_reuse")
            else:
                feats.add("add_default")
        elif isinstance(op, WidenType):
            if isinstance(op.new_type, IntType):
                feats.add("widen_int")
            elif isinstance(op.new_type, FloatType):
                feats.add("widen_float")
            elif isinstance(op.new_type, DecimalType):
                feats.add("widen_decimal")
            elif isinstance(op.new_type, TimestampType):
                feats.add("widen_date")
        elif isinstance(op, EvolvePartition):
            feats.add("part_evolution")
        elif isinstance(op, (Rollback, Restore)):
            feats.add("rollback_restore")
    return feats


class CoverageTracker:
    """Tracks semantic feature coverage across generated table histories."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {f: 0 for f in sorted(ALL_SEMANTIC_FEATURES)}
        self.histories_seen: int = 0

    def record(self, history: GeneratedHistory) -> set[str]:
        feats = extract_history_features(history)
        for f in feats:
            self.counts[f] = self.counts.get(f, 0) + 1
        self.histories_seen += 1
        return feats

    def novelty_score(self, history: GeneratedHistory) -> float:
        feats = extract_history_features(history)
        return sum(1.0 / (1.0 + self.counts.get(f, 0)) for f in feats)

    @property
    def covered_features(self) -> set[str]:
        return {k for k, v in self.counts.items() if v > 0}


def generate_coverage_guided_histories(
    count: int,
    *,
    start_seed: int = 0,
    split: SplitKind = "train",
    formats: tuple[TableFormat, ...] = ("iceberg_v2", "iceberg_v3", "delta", "parquet"),
    num_steps: int = 10,
    candidate_pool_factor: int = 2,
) -> tuple[list[GeneratedHistory], CoverageTracker]:
    """Generate `count` histories prioritizing under-covered semantic features via novelty scoring."""
    tracker = CoverageTracker()
    selected: list[GeneratedHistory] = []
    probe_seed = start_seed

    for i in range(count):
        fmt = formats[i % len(formats)]
        best_hist: GeneratedHistory | None = None
        best_score = -1.0
        for _ in range(max(1, candidate_pool_factor)):
            cfg = HistoryConfig(
                seed=probe_seed,
                split=split,
                table_format=fmt,
                num_steps=num_steps,
                include_edge_values=True,
                include_schema_evolution=(fmt != "parquet"),
                include_deletes=(fmt != "parquet"),
                include_partition_evolution=(fmt in ("iceberg_v2", "iceberg_v3")),
                include_rollback=(fmt != "parquet"),
                include_nested=True,
            )
            cand = generate_table_history(probe_seed, split=split, table_format=fmt, num_steps=num_steps, config=cfg)
            probe_seed += 1
            score = tracker.novelty_score(cand)
            if score > best_score:
                best_score = score
                best_hist = cand
        assert best_hist is not None
        tracker.record(best_hist)
        selected.append(best_hist)
    return selected, tracker
