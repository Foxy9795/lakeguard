"""Raw Parquet Thrift metadata audit and pushdown-free page reader."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
import struct
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.core.canonical import (
    CanonicalMode,
    ExactTimestampNTZ,
    ExactTimestampTZ,
    SpecViolationError,
    _civil_from_days,
    _days_from_civil,
    arrow_column_to_python,
    canonicalize_value,
)
from lakeguard.core.types import (
    DateType,
    DecimalType,
    FieldSpec,
    FloatType,
    IntType,
    ListType,
    LogicalType,
    MapType,
    SchemaSpec,
    StructType,
    TimestampType,
    UnsupportedType,
    arrow_schema_to_schema_spec,
)
from lakeguard.core.verdict import Verdict

_PHYSICAL_TYPES = {
    0: "BOOLEAN",
    1: "INT32",
    2: "INT64",
    3: "INT96",
    4: "FLOAT",
    5: "DOUBLE",
    6: "BYTE_ARRAY",
    7: "FIXED_LEN_BYTE_ARRAY",
}

_REPETITION_TYPES = {0: "REQUIRED", 1: "OPTIONAL", 2: "REPEATED"}

_CONVERTED_TYPES = {
    0: "UTF8",
    1: "MAP",
    2: "MAP_KEY_VALUE",
    3: "LIST",
    4: "ENUM",
    5: "DECIMAL",
    6: "DATE",
    7: "TIME_MILLIS",
    8: "TIME_MICROS",
    9: "TIMESTAMP_MILLIS",
    10: "TIMESTAMP_MICROS",
    11: "UINT_8",
    12: "UINT_16",
    13: "UINT_32",
    14: "UINT_64",
    15: "INT_8",
    16: "INT_16",
    17: "INT_32",
    18: "INT_64",
    19: "JSON",
    20: "BSON",
    21: "INTERVAL",
}


class _ThriftCompactReader:
    """Minimal stdlib-only Thrift Compact Protocol decoder for Parquet FileMetaData."""

    def __init__(self, buf: bytes) -> None:
        self._buf = buf
        self._pos = 0
        self._len = len(buf)

    def _u8(self) -> int:
        if self._pos >= self._len:
            raise ValueError("Unexpected EOF in Parquet Thrift metadata")
        b = self._buf[self._pos]
        self._pos += 1
        return b

    def _bytes(self, n: int) -> bytes:
        if n < 0 or self._pos + n > self._len:
            raise ValueError(f"Invalid byte length {n} in Parquet Thrift metadata")
        out = self._buf[self._pos : self._pos + n]
        self._pos += n
        return out

    def _varint(self) -> int:
        res = 0
        shift = 0
        while True:
            b = self._u8()
            res |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                return res
            shift += 7
            if shift > 70:
                raise ValueError("Varint overflow in Parquet Thrift metadata")

    @staticmethod
    def _zigzag(n: int) -> int:
        return (n >> 1) ^ -(n & 1)

    def read_value(self, wtype: int) -> Any:
        if wtype == 1:
            return True
        if wtype == 2:
            return False
        if wtype == 3:
            b = self._u8()
            return b - 256 if b >= 128 else b
        if wtype in (4, 5, 6):
            return self._zigzag(self._varint())
        if wtype == 7:
            return struct.unpack("<d", self._bytes(8))[0]
        if wtype == 8:
            n = self._varint()
            return self._bytes(n)
        if wtype in (9, 10):  # LIST / SET
            hdr = self._u8()
            size = (hdr >> 4) & 0x0F
            if size == 15:
                size = self._varint()
            elem_type = hdr & 0x0F
            if elem_type in (1, 2):
                return [self._u8() == 1 for _ in range(size)]
            return [self.read_value(elem_type) for _ in range(size)]
        if wtype == 11:  # MAP
            size = self._varint()
            if size == 0:
                return {}
            kv_type = self._u8()
            k_type = (kv_type >> 4) & 0x0F
            v_type = kv_type & 0x0F
            out: dict[Any, Any] = {}
            for _ in range(size):
                k = (self._u8() == 1) if k_type in (1, 2) else self.read_value(k_type)
                v = (self._u8() == 1) if v_type in (1, 2) else self.read_value(v_type)
                out[k] = v
            return out
        if wtype == 12:  # STRUCT
            return self.read_struct()
        raise ValueError(f"Unknown Thrift Compact wire type {wtype}")

    def read_struct(self) -> dict[int, Any]:
        fields: dict[int, Any] = {}
        last_fid = 0
        while True:
            hdr = self._u8()
            if hdr == 0:
                return fields
            delta = (hdr >> 4) & 0x0F
            wtype = hdr & 0x0F
            if delta == 0:
                fid = self._zigzag(self._varint())
            else:
                fid = last_fid + delta
            last_fid = fid
            fields[fid] = self.read_value(wtype)


def _decode_logical_type(raw: dict[int, Any] | None) -> str | None:
    if not raw:
        return None
    if 1 in raw:
        return "STRING"
    if 2 in raw:
        return "MAP"
    if 3 in raw:
        return "LIST"
    if 4 in raw:
        return "ENUM"
    if 5 in raw:
        dec = raw[5]
        return f"DECIMAL({dec.get(2)},{dec.get(1)})"
    if 6 in raw:
        return "DATE"
    if 7 in raw:
        t = raw[7]
        utc = bool(t.get(1, False))
        unit_m = t.get(2, {})
        unit = "MILLIS" if 1 in unit_m else ("MICROS" if 2 in unit_m else "NANOS")
        return f"TIME(isAdjustedToUTC={utc},unit={unit})"
    if 8 in raw:
        ts = raw[8]
        utc = bool(ts.get(1, False))
        unit_m = ts.get(2, {})
        unit = "MILLIS" if 1 in unit_m else ("MICROS" if 2 in unit_m else "NANOS")
        return f"TIMESTAMP(isAdjustedToUTC={utc},unit={unit})"
    if 10 in raw:
        it = raw[10]
        return f"INT({it.get(1)},signed={bool(it.get(2, True))})"
    if 14 in raw:
        return "UUID"
    if 15 in raw:
        return "FLOAT16"
    return "OTHER"


def _parse_parquet_thrift_footer(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    if size < 12:
        raise SpecViolationError("PARQUET_TRUNCATED", f"Parquet file {path.name} too small ({size} bytes)")
    with path.open("rb") as fh:
        fh.seek(0)
        head = fh.read(4)
        fh.seek(size - 8)
        tail = fh.read(8)
        if head != b"PAR1" or tail[4:8] != b"PAR1":
            raise SpecViolationError(
                "PARQUET_BAD_MAGIC",
                f"Invalid Parquet magic bytes in {path.name}",
                witness={"head": head.hex(), "tail": tail[4:8].hex()},
            )
        footer_len = struct.unpack("<I", tail[:4])[0]
        if footer_len <= 0 or footer_len + 12 > size:
            raise SpecViolationError(
                "PARQUET_BAD_FOOTER_LEN",
                f"Invalid footer length {footer_len} in {path.name}",
            )
        fh.seek(size - 8 - footer_len)
        footer_bytes = fh.read(footer_len)
    return _ThriftCompactReader(footer_bytes).read_struct()


@dataclass(frozen=True, slots=True)
class ParquetColumnStatsAudit:
    """Raw Parquet Thrift statistics audit for a single column chunk in a row group."""

    column_path: str
    physical_type: str
    column_order: str
    has_min_max: bool
    min_value_bytes: bytes | None
    max_value_bytes: bytes | None
    is_min_value_exact: bool | None
    is_max_value_exact: bool | None
    null_count: int | None
    nan_count: int | None
    has_deprecated_min_max: bool


@dataclass(frozen=True, slots=True)
class ParquetSchemaIssue:
    """Structural or encoding anomaly detected in raw Parquet schema tree."""

    issue_type: str
    path: str
    detail: str


@dataclass(frozen=True, slots=True)
class ParquetAuditReport:
    """Complete raw Thrift & schema audit for a Parquet data file."""

    file_path: Path
    num_rows: int
    num_row_groups: int
    schema_elements: tuple[dict[str, Any], ...]
    column_orders: tuple[str, ...]
    row_group_stats: tuple[tuple[ParquetColumnStatsAudit, ...], ...]
    schema_issues: tuple[ParquetSchemaIssue, ...]
    has_int96: bool
    has_2level_list: bool
    has_duplicate_col_names: bool
    duplicate_col_names: tuple[str, ...]
    timestamp_encodings: dict[str, str] = field(default_factory=dict)
    list_encoding_levels: dict[str, str] = field(default_factory=dict)
    map_schema_notes: dict[str, str] = field(default_factory=dict)

    @property
    def has_field_ids(self) -> bool:
        """True if any non-root Parquet schema element carries Thrift field_id metadata."""
        return any(el.get("field_id") is not None for el in self.schema_elements[1:])


@dataclass(frozen=True, slots=True)
class ParquetReadResult:
    """Result of pushdown-free Parquet file decoding + column mapping."""

    verdict: Verdict
    schema: SchemaSpec | None
    rows: list[dict[str, Any]]
    audit: ParquetAuditReport | None
    detail: str
    witness: dict[str, Any] | None = None


def _inspect_schema_tree(
    elements: list[dict[str, Any]],
) -> tuple[
    list[ParquetSchemaIssue],
    list[str],
    dict[str, str],
    dict[str, str],
    dict[str, str],
    bool,
    bool,
]:
    issues: list[ParquetSchemaIssue] = []
    dup_names: list[str] = []
    ts_encodings: dict[str, str] = {}
    list_levels: dict[str, str] = {}
    map_notes: dict[str, str] = {}
    has_int96 = False
    has_2level_list = False

    idx = 0

    def walk(node_idx: int, prefix: str, check_siblings: bool = False) -> int:
        nonlocal has_int96, has_2level_list
        el = elements[node_idx]
        name = el["name"]
        num_children = el.get("num_children", 0)
        cur_path = f"{prefix}.{name}" if prefix and node_idx > 0 else name
        if node_idx == 0:
            cur_path = ""

        # Check physical / logical timestamps
        ptype = el.get("type")
        ltype = el.get("logical_type")
        ctype = el.get("converted_type")
        if ptype == "INT96":
            has_int96 = True
            ts_encodings[cur_path] = "INT96"
            issues.append(ParquetSchemaIssue("INT96_TIMESTAMP", cur_path, "Legacy INT96 timestamp lacks TZ flag"))
        elif ltype and ltype.startswith("TIMESTAMP("):
            ts_encodings[cur_path] = ltype
            if "isAdjustedToUTC=False" in ltype:
                issues.append(ParquetSchemaIssue("TIMESTAMP_NTZ", cur_path, f"Timezone-naive {ltype}"))
            if "unit=NANOS" in ltype:
                issues.append(ParquetSchemaIssue("TIMESTAMP_NANOS", cur_path, f"Nanosecond {ltype}"))
        elif ctype in ("TIMESTAMP_MILLIS", "TIMESTAMP_MICROS"):
            ts_encodings[cur_path] = ctype

        # Check LIST 2-level vs 3-level
        if ctype == "LIST" or ltype == "LIST":
            if num_children == 1:
                child = elements[node_idx + 1]
                if child.get("repetition_type") == "REPEATED" and child.get("num_children", 0) == 1:
                    list_levels[cur_path] = "3-level"
                else:
                    has_2level_list = True
                    list_levels[cur_path] = "2-level"
                    issues.append(
                        ParquetSchemaIssue(
                            "2_LEVEL_LIST",
                            cur_path,
                            f"Non-standard 2-level LIST encoding (child={child['name']!r}, rep={child.get('repetition_type')})",
                        )
                    )
            else:
                has_2level_list = True
                list_levels[cur_path] = "malformed"
                issues.append(ParquetSchemaIssue("2_LEVEL_LIST", cur_path, f"LIST with {num_children} children"))

        # Check MAP schema
        if ctype in ("MAP", "MAP_KEY_VALUE") or ltype == "MAP":
            if ctype == "MAP_KEY_VALUE":
                map_notes[cur_path] = "legacy_MAP_KEY_VALUE"
                issues.append(ParquetSchemaIssue("LEGACY_MAP_KEY_VALUE", cur_path, "Legacy MAP_KEY_VALUE annotation"))
            elif num_children == 1:
                kv_group = elements[node_idx + 1]
                if kv_group.get("num_children", 0) == 2:
                    key_el = elements[node_idx + 2]
                    if key_el.get("repetition_type") != "REQUIRED":
                        map_notes[cur_path] = "nullable_key"
                        issues.append(ParquetSchemaIssue("NULLABLE_MAP_KEY", cur_path, "MAP key is not REQUIRED"))
                    else:
                        map_notes[cur_path] = "standard"
                else:
                    map_notes[cur_path] = "non_standard"

        next_idx = node_idx + 1
        seen_children: set[str] = set()
        for _ in range(num_children):
            c_name = elements[next_idx]["name"]
            if c_name in seen_children:
                dup_path = f"{cur_path}.{c_name}" if cur_path else c_name
                dup_names.append(dup_path)
                issues.append(
                    ParquetSchemaIssue("DUPLICATE_COL_NAME", dup_path, f"Duplicate sibling column name {c_name!r}")
                )
            seen_children.add(c_name)
            next_idx = walk(next_idx, cur_path)
        return next_idx

    if elements:
        walk(0, "")

    return issues, dup_names, ts_encodings, list_levels, map_notes, has_int96, has_2level_list


def audit_parquet_metadata(path: Path) -> ParquetAuditReport:
    """Audit raw Parquet Thrift metadata (`ColumnOrder`, exactness flags, `null_count`, `INT96`, nested)."""
    raw = _parse_parquet_thrift_footer(path)
    raw_schema = raw.get(2, [])
    num_rows = int(raw.get(3, 0))
    raw_rgs = raw.get(4, [])
    raw_orders = raw.get(7, [])

    parsed_elements: list[dict[str, Any]] = []
    for el in raw_schema:
        name_raw = el.get(4, b"")
        name = name_raw.decode("utf-8", errors="replace") if isinstance(name_raw, bytes) else str(name_raw)
        ptype_id = el.get(1)
        rep_id = el.get(3)
        ctype_id = el.get(6)
        parsed_elements.append(
            {
                "name": name,
                "type": _PHYSICAL_TYPES.get(ptype_id) if ptype_id is not None else None,
                "type_length": el.get(2),
                "repetition_type": _REPETITION_TYPES.get(rep_id) if rep_id is not None else None,
                "num_children": int(el.get(5, 0)),
                "converted_type": _CONVERTED_TYPES.get(ctype_id) if ctype_id is not None else None,
                "scale": el.get(7),
                "precision": el.get(8),
                "field_id": el.get(9),
                "logical_type": _decode_logical_type(el.get(10)),
            }
        )

    issues, dup_names, ts_enc, list_lvl, map_notes, has_int96, has_2level = _inspect_schema_tree(parsed_elements)

    col_orders: list[str] = []
    for ord_item in raw_orders:
        if isinstance(ord_item, dict) and 1 in ord_item:
            col_orders.append("TYPE_DEFINED_ORDER")
        else:
            col_orders.append("UNDEFINED")

    rg_audits: list[tuple[ParquetColumnStatsAudit, ...]] = []
    for rg in raw_rgs:
        col_audits: list[ParquetColumnStatsAudit] = []
        for c_idx, cc in enumerate(rg.get(1, [])):
            md = cc.get(3, {})
            raw_path = md.get(3, [])
            col_path = ".".join(
                p.decode("utf-8", errors="replace") if isinstance(p, bytes) else str(p) for p in raw_path
            )
            ptype = _PHYSICAL_TYPES.get(md.get(1), "UNKNOWN")
            col_order = col_orders[c_idx] if c_idx < len(col_orders) else "MISSING"
            stats = md.get(12)
            if stats:
                min_v = stats.get(6)
                max_v = stats.get(5)
                has_dep = (1 in stats) or (2 in stats)
                col_audits.append(
                    ParquetColumnStatsAudit(
                        column_path=col_path,
                        physical_type=ptype,
                        column_order=col_order,
                        has_min_max=(min_v is not None and max_v is not None),
                        min_value_bytes=min_v,
                        max_value_bytes=max_v,
                        is_min_value_exact=stats.get(8),
                        is_max_value_exact=stats.get(7),
                        null_count=stats.get(3),
                        nan_count=None,  # Parquet Statistics thrift omits nan_count unless Iceberg manifest provides it
                        has_deprecated_min_max=has_dep,
                    )
                )
            else:
                col_audits.append(
                    ParquetColumnStatsAudit(
                        column_path=col_path,
                        physical_type=ptype,
                        column_order=col_order,
                        has_min_max=False,
                        min_value_bytes=None,
                        max_value_bytes=None,
                        is_min_value_exact=None,
                        is_max_value_exact=None,
                        null_count=None,
                        nan_count=None,
                        has_deprecated_min_max=False,
                    )
                )
        rg_audits.append(tuple(col_audits))

    return ParquetAuditReport(
        file_path=path,
        num_rows=num_rows,
        num_row_groups=len(raw_rgs),
        schema_elements=tuple(parsed_elements),
        column_orders=tuple(col_orders),
        row_group_stats=tuple(rg_audits),
        schema_issues=tuple(issues),
        has_int96=has_int96,
        has_2level_list=has_2level,
        has_duplicate_col_names=len(dup_names) > 0,
        duplicate_col_names=tuple(sorted(set(dup_names))),
        timestamp_encodings=ts_enc,
        list_encoding_levels=list_lvl,
        map_schema_notes=map_notes,
    )


def _widen_value(val: Any, src_type: LogicalType, dst_type: LogicalType) -> Any:
    if val is None or src_type == dst_type:
        return val
    if isinstance(src_type, IntType) and isinstance(dst_type, IntType):
        return int(val)
    if isinstance(src_type, FloatType) and isinstance(dst_type, FloatType):
        return float(val)
    if isinstance(src_type, IntType) and isinstance(dst_type, FloatType):
        return float(val)
    if isinstance(src_type, DecimalType) and isinstance(dst_type, DecimalType):
        dec = val if isinstance(val, Decimal) else Decimal(val)
        return dec.quantize(Decimal(10) ** (-dst_type.scale))
    if isinstance(src_type, IntType) and isinstance(dst_type, DecimalType):
        return Decimal(int(val)).quantize(Decimal(10) ** (-dst_type.scale))
    if isinstance(src_type, DateType) and isinstance(dst_type, TimestampType) and not dst_type.is_tz:
        if isinstance(val, date) and not isinstance(val, datetime):
            return ExactTimestampNTZ(val.year, val.month, val.day, 0, 0, 0, 0, unit=dst_type.unit)
    if isinstance(src_type, TimestampType) and isinstance(dst_type, TimestampType):
        if src_type.is_tz == dst_type.is_tz:
            if isinstance(val, ExactTimestampTZ):
                return ExactTimestampTZ(val.epoch_sec, val.nano_of_sec, unit=dst_type.unit, tz=dst_type.tz or val.tz)
            if isinstance(val, ExactTimestampNTZ):
                return ExactTimestampNTZ(
                    val.year, val.month, val.day, val.hour, val.minute, val.second, val.nanosecond, unit=dst_type.unit
                )
    if isinstance(src_type, StructType) and isinstance(dst_type, StructType):
        if isinstance(val, dict):
            src_by_fid = {sf.field_id: sf for sf in src_type.fields}
            src_by_name = {sf.name: sf for sf in src_type.fields}
            out_d: dict[str, Any] = {}
            for df in dst_type.fields:
                sf = src_by_fid.get(df.field_id) or src_by_name.get(df.name)
                if sf is None:
                    out_d[df.name] = df.initial_default
                else:
                    out_d[df.name] = _widen_value(val.get(sf.name), sf.logical_type, df.logical_type)
            return out_d
    if isinstance(src_type, ListType) and isinstance(dst_type, ListType):
        return [_widen_value(item, src_type.element.logical_type, dst_type.element.logical_type) for item in val]
    if isinstance(src_type, MapType) and isinstance(dst_type, MapType):
        return [
            (
                _widen_value(k, src_type.key.logical_type, dst_type.key.logical_type),
                _widen_value(v, src_type.value.logical_type, dst_type.value.logical_type),
            )
            for k, v in val
        ]
    return val


def _extract_int96_safe(path: Path, rg_idx: int, col_name: str) -> list[Any]:
    """Decode INT96 column without int64 nanosecond wraparound for pre-1677/post-2262 dates."""
    pf_us = pq.ParquetFile(path, coerce_int96_timestamp_unit="us")
    tbl_us = pf_us.read_row_group(rg_idx, columns=[col_name])
    arr_us = tbl_us.column(col_name).cast(pa.int64()).to_pylist()

    # Check if any values fall in [1678, 2261] where sub-microsecond ns can be read safely
    in_ns_range = any(v is not None and -9_200_000_000_000_000 <= v <= 9_200_000_000_000_000 for v in arr_us)
    arr_ns: list[int | None] | None = None
    if in_ns_range:
        try:
            pf_ns = pq.ParquetFile(path, coerce_int96_timestamp_unit="ns")
            arr_ns = pf_ns.read_row_group(rg_idx, columns=[col_name]).column(col_name).cast(pa.int64()).to_pylist()
        except (pa.ArrowInvalid, ValueError):
            arr_ns = None

    out: list[Any] = []
    for idx, us_val in enumerate(arr_us):
        if us_val is None:
            out.append(None)
            continue
        sec, rem_us = divmod(us_val, 1_000_000)
        nano = rem_us * 1000
        if arr_ns is not None and -9_200_000_000 <= sec <= 9_200_000_000:
            ns_val = arr_ns[idx]
            if ns_val is not None:
                sec_ns, rem_ns = divmod(ns_val, 1_000_000_000)
                if sec_ns == sec and rem_ns // 1000 == rem_us:
                    nano = rem_ns
        out.append(ExactTimestampTZ(epoch_sec=sec, nano_of_sec=nano, unit="ns", tz="UTC"))
    return out


def _map_file_columns(
    file_schema: SchemaSpec,
    target_schema: SchemaSpec,
    *,
    audit: ParquetAuditReport,
    name_mapping: dict[str, int] | None,
    column_mapping_mode: str,
) -> dict[int, int]:
    """Return mapping `target_field_id -> file_col_index` strictly honoring field IDs / physical names."""
    top_fids_in_file: dict[int, int] = {}
    top_names_in_file: dict[str, int] = {}

    # Check if file embeds explicit Parquet field IDs on top-level columns
    root_el = audit.schema_elements[0] if audit.schema_elements else {}
    num_top = root_el.get("num_children", 0)
    top_elements: list[dict[str, Any]] = []
    idx = 1
    for _ in range(num_top):
        if idx >= len(audit.schema_elements):
            break
        el = audit.schema_elements[idx]
        top_elements.append(el)
        # Skip subtree
        rem = el.get("num_children", 0)
        idx += 1
        while rem > 0 and idx < len(audit.schema_elements):
            rem += audit.schema_elements[idx].get("num_children", 0) - 1
            idx += 1

    has_any_file_field_id = any(el.get("field_id") is not None for el in top_elements)
    for col_idx, ff in enumerate(file_schema.fields):
        raw_fid = top_elements[col_idx].get("field_id") if col_idx < len(top_elements) else None
        effective_fid = raw_fid if raw_fid is not None else (ff.field_id if ff.field_id > 0 else None)
        if effective_fid is not None:
            top_fids_in_file[effective_fid] = col_idx
        top_names_in_file[ff.name] = col_idx

    mapping: dict[int, int] = {}
    for tf in target_schema.fields:
        if column_mapping_mode == "id":
            if tf.field_id in top_fids_in_file:
                mapping[tf.field_id] = top_fids_in_file[tf.field_id]
            elif tf.physical_name and tf.physical_name in top_names_in_file:
                mapping[tf.field_id] = top_names_in_file[tf.physical_name]
        elif column_mapping_mode == "name":
            phys = tf.physical_name or tf.name
            if phys in top_names_in_file:
                mapping[tf.field_id] = top_names_in_file[phys]
        else:
            if has_any_file_field_id:
                # Strict Iceberg field-ID binding: do NOT resurrect dropped columns by name!
                if tf.field_id in top_fids_in_file:
                    mapping[tf.field_id] = top_fids_in_file[tf.field_id]
            elif name_mapping is not None:
                for phys_name, mapped_fid in name_mapping.items():
                    if mapped_fid == tf.field_id and phys_name in top_names_in_file:
                        mapping[tf.field_id] = top_names_in_file[phys_name]
                        break
            else:
                if tf.name in top_names_in_file:
                    mapping[tf.field_id] = top_names_in_file[tf.name]
    return mapping


def read_parquet_file_pushdown_free(
    path: Path,
    target_schema: SchemaSpec | None = None,
    *,
    name_mapping: dict[str, int] | None = None,
    column_mapping_mode: str = "none",
    widen_types: bool = True,
    backfill_defaults: bool = True,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> ParquetReadResult:
    """Audit and decode a Parquet file strictly without predicate pushdown or ColumnIndex skipping."""
    if not path.exists():
        return ParquetReadResult(
            verdict=Verdict.INCONCLUSIVE,
            schema=target_schema,
            rows=[],
            audit=None,
            detail=f"Parquet file missing: {path}",
        )

    try:
        audit = audit_parquet_metadata(path)
    except SpecViolationError as exc:
        return ParquetReadResult(
            verdict=Verdict.INCORRECT,
            schema=target_schema,
            rows=[],
            audit=None,
            detail=f"Parquet metadata spec violation in {path.name}: {exc}",
            witness={"kind": "spec_violation", "code": exc.code, "witness": exc.witness},
        )
    except OSError as exc:
        return ParquetReadResult(
            verdict=Verdict.INCONCLUSIVE,
            schema=target_schema,
            rows=[],
            audit=None,
            detail=f"I/O failure auditing {path.name}: {exc}",
        )

    if audit.has_duplicate_col_names:
        return ParquetReadResult(
            verdict=Verdict.INCORRECT,
            schema=target_schema,
            rows=[],
            audit=audit,
            detail=f"Duplicate column names in Parquet schema: {audit.duplicate_col_names}",
            witness={"kind": "duplicate_column_names", "columns": list(audit.duplicate_col_names)},
        )

    try:
        pf = pq.ParquetFile(path)
        file_schema = arrow_schema_to_schema_spec(pf.schema_arrow)
    except (pa.ArrowInvalid, pa.ArrowException) as exc:
        return ParquetReadResult(
            verdict=Verdict.INCORRECT,
            schema=target_schema,
            rows=[],
            audit=audit,
            detail=f"Parquet schema decode error in {path.name}: {exc}",
            witness={"kind": "parquet_decode_error", "file": str(path), "error": str(exc)},
        )
    except OSError as exc:
        return ParquetReadResult(
            verdict=Verdict.INCONCLUSIVE,
            schema=target_schema,
            rows=[],
            audit=audit,
            detail=f"I/O error opening {path.name}: {exc}",
        )

    int96_top_names = {
        k.split(".")[0] for k, v in audit.timestamp_encodings.items() if v == "INT96"
    }
    if target_schema is None:
        if int96_top_names:
            from lakeguard.core.types import FieldSpec
            effective_target = SchemaSpec(
                fields=tuple(
                    FieldSpec(
                        field_id=f.field_id,
                        name=f.name,
                        logical_type=TimestampType(unit="ns", tz="UTC")
                        if (f.name in int96_top_names and isinstance(f.logical_type, TimestampType))
                        else f.logical_type,
                        nullable=f.nullable,
                        physical_name=f.physical_name,
                        initial_default=f.initial_default,
                    )
                    for f in file_schema.fields
                ),
                schema_id=file_schema.schema_id,
            )
        else:
            effective_target = file_schema
    else:
        effective_target = target_schema

    if effective_target.has_unsupported():
        return ParquetReadResult(
            verdict=Verdict.UNSUPPORTED,
            schema=effective_target,
            rows=[],
            audit=audit,
            detail=f"Target schema contains unsupported types: {effective_target.unsupported_fields()}",
        )

    col_map = _map_file_columns(
        file_schema,
        effective_target,
        audit=audit,
        name_mapping=name_mapping,
        column_mapping_mode=column_mapping_mode,
    )

    rows: list[dict[str, Any]] = []
    try:
        for rg_idx in range(pf.num_row_groups):
            # Read full row group with ZERO filters / pushdown
            rg_table = pf.read_row_group(rg_idx)
            rg_rows_n = rg_table.num_rows

            extracted_cols: dict[int, list[Any]] = {}
            for tf in effective_target.fields:
                if tf.field_id not in col_map:
                    default_val = tf.initial_default if backfill_defaults else None
                    extracted_cols[tf.field_id] = [default_val] * rg_rows_n
                    continue

                f_idx = col_map[tf.field_id]
                f_spec = file_schema.fields[f_idx]
                if f_spec.name in int96_top_names and isinstance(tf.logical_type, TimestampType):
                    raw_tz = _extract_int96_safe(path, rg_idx, f_spec.name)
                    if target_schema is not None and not tf.logical_type.is_tz:
                        raw_vals = []
                        for v in raw_tz:
                            if v is None:
                                raw_vals.append(None)
                            else:
                                days, sec_of_day = divmod(v.epoch_sec, 86400)
                                y, m, d = _civil_from_days(days)
                                hh, rem_s = divmod(sec_of_day, 3600)
                                mm, ss = divmod(rem_s, 60)
                                ns_val = v.nano_of_sec if tf.logical_type.unit == "ns" else (
                                    (v.nano_of_sec // 1000) * 1000 if tf.logical_type.unit == "us" else (v.nano_of_sec // 1_000_000) * 1_000_000
                                )
                                raw_vals.append(ExactTimestampNTZ(y, m, d, hh, mm, ss, ns_val, unit=tf.logical_type.unit))
                    elif target_schema is not None:
                        raw_vals = [
                            None
                            if v is None
                            else ExactTimestampTZ(
                                v.epoch_sec,
                                v.nano_of_sec if tf.logical_type.unit == "ns" else (
                                    (v.nano_of_sec // 1000) * 1000 if tf.logical_type.unit == "us" else (v.nano_of_sec // 1_000_000) * 1_000_000
                                ),
                                unit=tf.logical_type.unit,
                                tz=tf.logical_type.tz or "UTC",
                            )
                            for v in raw_tz
                        ]
                    else:
                        raw_vals = raw_tz
                else:
                    if f_spec.logical_type.contains_unsupported():
                        return ParquetReadResult(
                            verdict=Verdict.UNSUPPORTED,
                            schema=effective_target,
                            rows=[],
                            audit=audit,
                            detail=f"File column {f_spec.name!r} has unsupported physical/Arrow type {f_spec.logical_type}",
                        )
                    raw_vals = arrow_column_to_python(rg_table.column(f_idx), f_spec.logical_type)

                # Validate MAP invariants & widen types if needed
                if isinstance(f_spec.logical_type, (MapType, StructType, ListType)) or isinstance(
                    tf.logical_type, (MapType, StructType, ListType)
                ):
                    for v in raw_vals:
                        if v is not None:
                            canonicalize_value(v, f_spec.logical_type, canonical_mode)

                if widen_types and f_spec.logical_type != tf.logical_type:
                    raw_vals = [_widen_value(v, f_spec.logical_type, tf.logical_type) for v in raw_vals]
                extracted_cols[tf.field_id] = raw_vals

            for i in range(rg_rows_n):
                rows.append({tf.name: extracted_cols[tf.field_id][i] for tf in effective_target.fields})
    except SpecViolationError as exc:
        return ParquetReadResult(
            verdict=Verdict.INCORRECT,
            schema=effective_target,
            rows=[],
            audit=audit,
            detail=f"Spec violation decoding {path.name}: {exc}",
            witness={"kind": "spec_violation", "code": exc.code, "witness": exc.witness},
        )
    except (pa.ArrowInvalid, pa.ArrowException, ValueError) as exc:
        return ParquetReadResult(
            verdict=Verdict.INCORRECT,
            schema=effective_target,
            rows=[],
            audit=audit,
            detail=f"Parquet page decode/spec error in {path.name}: {exc}",
            witness={"kind": "parquet_decode_error", "file": str(path), "error": str(exc)},
        )
    except OSError as exc:
        msg_l = str(exc).lower()
        is_fs_io = isinstance(exc, (FileNotFoundError, PermissionError, IsADirectoryError, TimeoutError))
        if (not is_fs_io) and any(
            tok in msg_l
            for tok in ("delta bit width", "parquet", "thrift", "corrupt", "bit width", "magic", "codec", "dictionary", "page", "repetition", "definition")
        ):
            return ParquetReadResult(
                verdict=Verdict.INCORRECT,
                schema=effective_target,
                rows=[],
                audit=audit,
                detail=f"Parquet page/encoding violation in {path.name}: {exc}",
                witness={"kind": "parquet_decode_error", "file": str(path), "error": str(exc)},
            )
        return ParquetReadResult(
            verdict=Verdict.INCONCLUSIVE,
            schema=effective_target,
            rows=[],
            audit=audit,
            detail=f"I/O failure reading {path.name}: {exc}",
        )

    return ParquetReadResult(
        verdict=Verdict.VERIFIED_WITHIN_SCOPE,
        schema=effective_target,
        rows=rows,
        audit=audit,
        detail=f"decoded {len(rows)} rows across {pf.num_row_groups} row groups without pushdown",
    )
