"""Exact Iceberg v1/v2/v3 partition transforms (identity, bucket, truncate, year/month/day/hour, void)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
import re
import struct
from typing import Any
import uuid

import mmh3

from lakeguard.core.canonical import ExactTime, ExactTimestampNTZ, ExactTimestampTZ, _civil_from_days, _days_from_civil
from lakeguard.core.types import (
    BinaryType,
    DateType,
    DecimalType,
    IntType,
    LogicalType,
    StringType,
    TimestampType,
    TimeType,
    UuidType,
)

_BUCKET_RE = re.compile(r"^bucket\[(\d+)\]$")
_TRUNCATE_RE = re.compile(r"^truncate\[(\d+)\]$")


def _murmur3_x86_32_positive(data: bytes) -> int:
    """Iceberg spec Murmur3_x86_32 (seed=0) masked with 0x7FFFFFFF."""
    return mmh3.hash(data, seed=0, signed=False) & 0x7FFFFFFF


def _bucket_hash_bytes(value: Any, logical_type: LogicalType) -> bytes:
    """Encode value into canonical Iceberg Murmur3 hash input bytes."""
    if isinstance(logical_type, IntType):
        return struct.pack("<q", int(value))
    if isinstance(logical_type, DateType):
        if isinstance(value, date) and not isinstance(value, datetime):
            days = _days_from_civil(value.year, value.month, value.day)
        else:
            days = int(value)
        return struct.pack("<q", days)
    if isinstance(logical_type, TimeType):
        if isinstance(value, ExactTime):
            us = value.total_ns // 1000
        elif isinstance(value, int):
            mul = {"ms": 1000, "us": 1, "ns": 0}[logical_type.unit]
            us = value * mul if logical_type.unit != "ns" else value // 1000
        else:
            us = ((value.hour * 3600 + value.minute * 60 + value.second) * 1_000_000) + value.microsecond
        return struct.pack("<q", us)
    if isinstance(logical_type, TimestampType):
        if isinstance(value, ExactTimestampTZ):
            us = value.epoch_sec * 1_000_000 + value.nano_of_sec // 1000
        elif isinstance(value, ExactTimestampNTZ):
            sec, ns = value.to_epoch_seconds_and_nano()
            us = sec * 1_000_000 + ns // 1000
        elif isinstance(value, datetime):
            if value.tzinfo is not None:
                ex = ExactTimestampTZ.from_datetime(value, unit="us")
                us = ex.epoch_sec * 1_000_000 + ex.nano_of_sec // 1000
            else:
                ex_n = ExactTimestampNTZ.from_datetime(value, unit="us")
                sec, ns = ex_n.to_epoch_seconds_and_nano()
                us = sec * 1_000_000 + ns // 1000
        else:
            v = int(value)
            if logical_type.unit == "ms":
                us = v * 1000
            elif logical_type.unit == "us":
                us = v
            else:
                us = v // 1000
        return struct.pack("<q", us)
    if isinstance(logical_type, StringType):
        return str(value).encode("utf-8")
    if isinstance(logical_type, BinaryType):
        return bytes(value)
    if isinstance(logical_type, UuidType):
        if isinstance(value, uuid.UUID):
            return value.bytes
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
        return uuid.UUID(str(value)).bytes
    if isinstance(logical_type, DecimalType):
        dec = value if isinstance(value, Decimal) else Decimal(value)
        quantum = Decimal(10) ** (-logical_type.scale)
        q = dec.quantize(quantum)
        tup = q.as_tuple()
        mag = 0
        for d in tup.digits:
            mag = mag * 10 + d
        unscaled = -mag if tup.sign and mag != 0 else mag
        if unscaled == 0:
            return b"\x00"
        byte_len = (unscaled.bit_length() + 8) // 8
        # Minimal two's complement big-endian bytes
        raw = unscaled.to_bytes(byte_len, "big", signed=True)
        while len(raw) > 1 and (
            (raw[0] == 0x00 and (raw[1] & 0x80) == 0) or (raw[0] == 0xFF and (raw[1] & 0x80) != 0)
        ):
            raw = raw[1:]
        return raw
    raise ValueError(f"Unsupported type for Iceberg bucket transform: {logical_type}")


def transform_identity(value: Any, logical_type: LogicalType) -> Any:
    return value


def transform_void(value: Any, logical_type: LogicalType) -> None:
    return None


def transform_bucket(value: Any, logical_type: LogicalType, num_buckets: int) -> int | None:
    if num_buckets <= 0:
        raise ValueError(f"bucket[N] requires N > 0; got {num_buckets}")
    if value is None:
        return None
    raw = _bucket_hash_bytes(value, logical_type)
    return _murmur3_x86_32_positive(raw) % num_buckets


def transform_truncate(value: Any, logical_type: LogicalType, width: int) -> Any:
    """Iceberg spec truncate[W] transform — safe on INT32_MIN / INT64_MIN without C overflow."""
    if width <= 0:
        raise ValueError(f"truncate[W] requires W > 0; got {width}")
    if value is None:
        return None
    if isinstance(logical_type, IntType):
        v = int(value)
        # Python modulo always yields remainder in [0, width - 1], so v - (v % width)
        # implements v - (((v % W) + W) % W) in arbitrary precision without INT32_MIN overflow.
        return v - (v % width)
    if isinstance(logical_type, StringType):
        return str(value)[:width]
    if isinstance(logical_type, BinaryType):
        return bytes(value)[:width]
    if isinstance(logical_type, DecimalType):
        dec = value if isinstance(value, Decimal) else Decimal(value)
        quantum = Decimal(10) ** (-logical_type.scale)
        q = dec.quantize(quantum)
        tup = q.as_tuple()
        mag = 0
        for d in tup.digits:
            mag = mag * 10 + d
        unscaled = -mag if tup.sign and mag != 0 else mag
        trunc_unscaled = unscaled - (unscaled % width)
        return Decimal(trunc_unscaled).scaleb(-logical_type.scale)
    raise ValueError(f"Unsupported type for Iceberg truncate transform: {logical_type}")


def _extract_epoch_days_and_seconds(value: Any, logical_type: LogicalType) -> tuple[int, int]:
    if isinstance(logical_type, DateType):
        if isinstance(value, date) and not isinstance(value, datetime):
            days = _days_from_civil(value.year, value.month, value.day)
        else:
            days = int(value)
        return days, days * 86400
    if isinstance(logical_type, TimestampType):
        if isinstance(value, ExactTimestampTZ):
            sec = value.epoch_sec
        elif isinstance(value, ExactTimestampNTZ):
            sec, _ = value.to_epoch_seconds_and_nano()
        elif isinstance(value, datetime):
            if value.tzinfo is not None:
                sec = ExactTimestampTZ.from_datetime(value, unit="us").epoch_sec
            else:
                sec, _ = ExactTimestampNTZ.from_datetime(value, unit="us").to_epoch_seconds_and_nano()
        else:
            v = int(value)
            div = {"ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}[logical_type.unit]
            sec = v // div
        days = sec // 86400
        return days, sec
    raise ValueError(f"Temporal transform requires DateType or TimestampType; got {logical_type}")


def transform_year(value: Any, logical_type: LogicalType) -> int | None:
    if value is None:
        return None
    days, _ = _extract_epoch_days_and_seconds(value, logical_type)
    y, _, _ = _civil_from_days(days)
    return y - 1970


def transform_month(value: Any, logical_type: LogicalType) -> int | None:
    if value is None:
        return None
    days, _ = _extract_epoch_days_and_seconds(value, logical_type)
    y, m, _ = _civil_from_days(days)
    return (y - 1970) * 12 + (m - 1)


def transform_day(value: Any, logical_type: LogicalType) -> int | None:
    if value is None:
        return None
    days, _ = _extract_epoch_days_and_seconds(value, logical_type)
    return days


def transform_hour(value: Any, logical_type: LogicalType) -> int | None:
    if value is None:
        return None
    if not isinstance(logical_type, TimestampType):
        raise ValueError(f"hour transform requires TimestampType; got {logical_type}")
    _, sec = _extract_epoch_days_and_seconds(value, logical_type)
    return sec // 3600


def apply_partition_transform(transform_str: str, value: Any, logical_type: LogicalType) -> Any:
    """Apply an Iceberg v1/v2/v3 partition transform string to a value."""
    t = transform_str.strip().lower()
    if t == "identity":
        return transform_identity(value, logical_type)
    if t == "void":
        return transform_void(value, logical_type)
    if t == "year":
        return transform_year(value, logical_type)
    if t == "month":
        return transform_month(value, logical_type)
    if t == "day":
        return transform_day(value, logical_type)
    if t == "hour":
        return transform_hour(value, logical_type)
    m_b = _BUCKET_RE.match(t)
    if m_b:
        return transform_bucket(value, logical_type, int(m_b.group(1)))
    m_t = _TRUNCATE_RE.match(t)
    if m_t:
        return transform_truncate(value, logical_type, int(m_t.group(1)))
    raise ValueError(f"Unsupported Iceberg partition transform: {transform_str!r}")


def partition_transform_result_type(transform_str: str, source_type: LogicalType) -> LogicalType:
    """Return the output LogicalType of an Iceberg partition transform."""
    t = transform_str.strip().lower()
    if t == "identity":
        return source_type
    if t in ("void",):
        return source_type
    if t in ("year", "month", "day", "hour") or _BUCKET_RE.match(t):
        return IntType(bits=32, signed=True)
    if _TRUNCATE_RE.match(t):
        return source_type
    raise ValueError(f"Unsupported Iceberg partition transform: {transform_str!r}")
