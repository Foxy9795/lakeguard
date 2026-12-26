"""Canonical typed value domain, exact temporal/decimal representations, and injective CANON."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from decimal import Decimal, InvalidOperation
from enum import StrEnum
import math
import struct
from typing import Any
import uuid
from zoneinfo import ZoneInfo

from lakeguard.core.types import (
    BinaryType,
    BoolType,
    DateType,
    DecimalType,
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
    TimeUnit,
    UnsupportedType,
    UuidType,
)

_JULIAN_DAY_OF_EPOCH = 2440588
_NANOS_PER_SEC = 1_000_000_000
_UNIT_DIVISORS: dict[TimeUnit, int] = {"ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}
_UNIT_TO_NANOS: dict[TimeUnit, int] = {"ms": 1_000_000, "us": 1_000, "ns": 1}
_UNIT_CODE: dict[TimeUnit, int] = {"ms": 0, "us": 1, "ns": 2}


class CanonicalMode(StrEnum):
    """Canonicalization mode controlling signed-zero equivalence."""

    RELATIONAL_SQL = "RELATIONAL_SQL"
    BIT_STRICT = "BIT_STRICT"


class SpecViolationError(ValueError):
    """Raised when a value or container breaches the table/file format specification."""

    def __init__(self, code: str, message: str, witness: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.witness = witness or {}


def _days_from_civil(year: int, month: int, day: int) -> int:
    """Howard Hinnant's proleptic Gregorian civil-to-days algorithm (1970-01-01 -> 0).

    Works for arbitrary positive/negative years with zero overflow.
    """
    y = year - (1 if month <= 2 else 0)
    era = y // 400 if y >= 0 else -((-y + 399) // 400)
    yoe = y - era * 400
    doy = (153 * (month + (9 if month <= 2 else -3)) + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _civil_from_days(z: int) -> tuple[int, int, int]:
    """Howard Hinnant's proleptic Gregorian days-to-civil algorithm (0 -> 1970-01-01)."""
    z += 719468
    era = z // 146097 if z >= 0 else -((-z + 146096) // 146097)
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    y += 1 if m <= 2 else 0
    return y, m, d


@dataclass(frozen=True, slots=True)
class ExactTimestampTZ:
    """Arbitrary-range UTC instant `(epoch_sec, nano_of_sec)` with zero int64 overflow or ns->us loss."""

    epoch_sec: int
    nano_of_sec: int
    unit: TimeUnit = "ns"
    tz: str = "UTC"

    def __post_init__(self) -> None:
        sec = self.epoch_sec
        ns = self.nano_of_sec
        if ns < 0 or ns >= _NANOS_PER_SEC:
            carry, rem = divmod(ns, _NANOS_PER_SEC)
            object.__setattr__(self, "epoch_sec", sec + carry)
            object.__setattr__(self, "nano_of_sec", rem)

    @classmethod
    def from_ticks(cls, ticks: int, unit: TimeUnit, tz: str = "UTC") -> ExactTimestampTZ:
        div = _UNIT_DIVISORS[unit]
        mul = _UNIT_TO_NANOS[unit]
        sec, rem = divmod(ticks, div)
        return cls(epoch_sec=sec, nano_of_sec=rem * mul, unit=unit, tz=tz)

    @classmethod
    def from_datetime(cls, dt: datetime, unit: TimeUnit = "us") -> ExactTimestampTZ:
        if dt.tzinfo is None:
            raise ValueError("ExactTimestampTZ requires timezone-aware datetime")
        utc_dt = dt.astimezone(timezone.utc)
        days = _days_from_civil(utc_dt.year, utc_dt.month, utc_dt.day)
        sec = days * 86400 + utc_dt.hour * 3600 + utc_dt.minute * 60 + utc_dt.second
        return cls(epoch_sec=sec, nano_of_sec=utc_dt.microsecond * 1000, unit=unit, tz=str(dt.tzinfo))

    @classmethod
    def from_int96(cls, julian_day: int, nanos_of_day: int, tz: str = "UTC") -> ExactTimestampTZ:
        days = julian_day - _JULIAN_DAY_OF_EPOCH
        sec_of_day, nano = divmod(nanos_of_day, _NANOS_PER_SEC)
        return cls(epoch_sec=days * 86400 + sec_of_day, nano_of_sec=nano, unit="ns", tz=tz)

    def to_total_nanos(self) -> int:
        return self.epoch_sec * _NANOS_PER_SEC + self.nano_of_sec


@dataclass(frozen=True, slots=True)
class ExactTimestampNTZ:
    """Timezone-naive calendar timestamp `(Y, M, D, h, m, s, ns)` with zero tz offset."""

    year: int
    month: int
    day: int
    hour: int
    minute: int
    second: int
    nanosecond: int
    unit: TimeUnit = "ns"

    @classmethod
    def from_ticks(cls, ticks: int, unit: TimeUnit) -> ExactTimestampNTZ:
        div = _UNIT_DIVISORS[unit]
        mul = _UNIT_TO_NANOS[unit]
        total_sec, rem_ticks = divmod(ticks, div)
        nano = rem_ticks * mul
        days, sec_of_day = divmod(total_sec, 86400)
        year, month, day = _civil_from_days(days)
        hour, rem_s = divmod(sec_of_day, 3600)
        minute, second = divmod(rem_s, 60)
        return cls(year, month, day, hour, minute, second, nano, unit=unit)

    @classmethod
    def from_datetime(cls, dt: datetime, unit: TimeUnit = "us") -> ExactTimestampNTZ:
        if dt.tzinfo is not None:
            raise ValueError("ExactTimestampNTZ requires timezone-naive datetime")
        return cls(
            dt.year,
            dt.month,
            dt.day,
            dt.hour,
            dt.minute,
            dt.second,
            dt.microsecond * 1000,
            unit=unit,
        )

    def to_epoch_seconds_and_nano(self) -> tuple[int, int]:
        days = _days_from_civil(self.year, self.month, self.day)
        sec = days * 86400 + self.hour * 3600 + self.minute * 60 + self.second
        return sec, self.nanosecond


@dataclass(frozen=True, slots=True)
class ExactTime:
    """Time of day with exact nanosecond precision."""

    total_ns: int
    unit: TimeUnit = "ns"

    @classmethod
    def from_ticks(cls, ticks: int, unit: TimeUnit) -> ExactTime:
        return cls(total_ns=ticks * _UNIT_TO_NANOS[unit], unit=unit)

    @classmethod
    def from_time(cls, t: time, unit: TimeUnit = "us") -> ExactTime:
        total_us = ((t.hour * 3600 + t.minute * 60 + t.second) * 1_000_000) + t.microsecond
        return cls(total_ns=total_us * 1000, unit=unit)


def _infer_logical_type(value: Any) -> LogicalType:
    if isinstance(value, bool):
        return BoolType()
    if isinstance(value, int):
        return IntType(bits=64, signed=True)
    if isinstance(value, float):
        return FloatType(bits=64)
    if isinstance(value, Decimal):
        tup = value.as_tuple()
        exp = int(tup.exponent) if isinstance(tup.exponent, int) else 0
        scale = max(0, -exp)
        digits = max(len(tup.digits), scale + 1)
        return DecimalType(precision=min(38, max(1, digits)), scale=scale)
    if isinstance(value, ExactTimestampTZ):
        return TimestampType(unit=value.unit, tz=value.tz)
    if isinstance(value, ExactTimestampNTZ):
        return TimestampType(unit=value.unit, tz=None)
    if isinstance(value, datetime):
        return TimestampType(unit="us", tz=str(value.tzinfo) if value.tzinfo is not None else None)
    if isinstance(value, date):
        return DateType()
    if isinstance(value, (ExactTime, time)):
        return TimeType(unit=value.unit if isinstance(value, ExactTime) else "us")
    if isinstance(value, uuid.UUID):
        return UuidType()
    if isinstance(value, (bytes, bytearray)):
        return BinaryType()
    if isinstance(value, str):
        return StringType()
    raise TypeError(f"Cannot infer LogicalType for untyped value {value!r}")


def _canonicalize_decimal(value: Any, dec_type: DecimalType) -> tuple[str, int, int, int]:
    if isinstance(value, bool):
        raise SpecViolationError("DECIMAL_INVALID_VALUE", f"bool cannot represent {dec_type}")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(value)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise SpecViolationError("DECIMAL_INVALID_VALUE", f"Invalid decimal value {value!r}: {exc}") from exc

    if not dec.is_finite():
        raise SpecViolationError(
            "DECIMAL_NON_FINITE",
            f"Decimal value {value!r} is non-finite (NaN/Inf forbidden in SQL decimal domain)",
            witness={"value": repr(value)},
        )

    quantum = Decimal(10) ** (-dec_type.scale)
    tup = dec.as_tuple()
    exp = int(tup.exponent)
    if exp < -dec_type.scale:
        # Check if excess fractional digits are non-zero
        try:
            q = dec.quantize(quantum)
            if q != dec:
                raise SpecViolationError(
                    "DECIMAL_SCALE_EXCEEDED",
                    f"Decimal {dec} exceeds scale {dec_type.scale}",
                    witness={"value": str(dec), "scale": dec_type.scale},
                )
            dec = q
        except InvalidOperation as exc:
            raise SpecViolationError("DECIMAL_SCALE_EXCEEDED", str(exc)) from exc
    else:
        dec = dec.quantize(quantum)

    q_tup = dec.as_tuple()
    unscaled_mag = 0
    for d in q_tup.digits:
        unscaled_mag = unscaled_mag * 10 + d
    unscaled = -unscaled_mag if q_tup.sign and unscaled_mag != 0 else unscaled_mag
    limit = 10 ** dec_type.precision
    if abs(unscaled) >= limit:
        raise SpecViolationError(
            "DECIMAL_PRECISION_OVERFLOW",
            f"Decimal {dec} exceeds precision {dec_type.precision}",
            witness={"value": str(dec), "precision": dec_type.precision, "scale": dec_type.scale},
        )
    return ("decimal", dec_type.precision, dec_type.scale, unscaled)


def _canonicalize_float(value: Any, bits: int, mode: CanonicalMode) -> tuple[str, int, Any]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecViolationError("FLOAT_INVALID_VALUE", f"Expected float/int for float{bits}, got {type(value).__name__}")
    f = float(value)
    if bits == 32 and math.isfinite(f):
        try:
            packed = struct.pack(">f", f)
            f = struct.unpack(">f", packed)[0]
        except OverflowError:
            f = math.copysign(math.inf, f)
    if math.isnan(f):
        return ("float", bits, "nan")
    if math.isinf(f):
        return ("float", bits, "+inf" if f > 0 else "-inf")
    if f == 0.0:
        if mode is CanonicalMode.BIT_STRICT and math.copysign(1.0, f) < 0:
            return ("float", bits, "-0.0")
        return ("float", bits, 0.0)
    return ("float", bits, f)


def _canonicalize_ts_tz(value: Any, ts_type: TimestampType) -> tuple[str, int, int, str]:
    if isinstance(value, ExactTimestampTZ):
        return ("ts_tz", value.epoch_sec, value.nano_of_sec, ts_type.unit)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise SpecViolationError(
                "TIMESTAMP_TZ_NAIVE_VALUE",
                f"Timezone-naive datetime passed for {ts_type}",
                witness={"value": repr(value)},
            )
        ex = ExactTimestampTZ.from_datetime(value, unit=ts_type.unit)
        return ("ts_tz", ex.epoch_sec, ex.nano_of_sec, ts_type.unit)
    if isinstance(value, int) and not isinstance(value, bool):
        ex = ExactTimestampTZ.from_ticks(value, ts_type.unit, tz=ts_type.tz or "UTC")
        return ("ts_tz", ex.epoch_sec, ex.nano_of_sec, ts_type.unit)
    raise SpecViolationError("TIMESTAMP_INVALID", f"Cannot interpret {value!r} as {ts_type}")


def _canonicalize_ts_ntz(value: Any, ts_type: TimestampType) -> tuple[str, int, int, int, int, int, int, int, str]:
    if isinstance(value, ExactTimestampNTZ):
        return (
            "ts_ntz",
            value.year,
            value.month,
            value.day,
            value.hour,
            value.minute,
            value.second,
            value.nanosecond,
            ts_type.unit,
        )
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            raise SpecViolationError(
                "TIMESTAMP_NTZ_AWARE_VALUE",
                f"Timezone-aware datetime passed for {ts_type}",
                witness={"value": repr(value)},
            )
        ex = ExactTimestampNTZ.from_datetime(value, unit=ts_type.unit)
        return (
            "ts_ntz",
            ex.year,
            ex.month,
            ex.day,
            ex.hour,
            ex.minute,
            ex.second,
            ex.nanosecond,
            ts_type.unit,
        )
    if isinstance(value, int) and not isinstance(value, bool):
        ex = ExactTimestampNTZ.from_ticks(value, ts_type.unit)
        return (
            "ts_ntz",
            ex.year,
            ex.month,
            ex.day,
            ex.hour,
            ex.minute,
            ex.second,
            ex.nanosecond,
            ts_type.unit,
        )
    raise SpecViolationError("TIMESTAMP_INVALID", f"Cannot interpret {value!r} as {ts_type}")


def canonicalize_value(
    value: Any,
    logical_type: LogicalType | None = None,
    mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> Any:
    """Convert a Python/Arrow-extracted value into a deterministic hashable canonical representation."""
    if value is None:
        return ("null",)

    if logical_type is None:
        if isinstance(value, (list, tuple)):
            return ("list", tuple(canonicalize_value(v, None, mode) for v in value))
        if isinstance(value, dict):
            items = tuple(
                (str(k), canonicalize_value(v, None, mode))
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            )
            return ("struct", items)
        logical_type = _infer_logical_type(value)

    if isinstance(logical_type, UnsupportedType):
        raise SpecViolationError("UNSUPPORTED_TYPE", f"Unsupported logical type: {logical_type.raw_name}")

    if isinstance(logical_type, BoolType):
        if not isinstance(value, bool):
            raise SpecViolationError("BOOL_INVALID", f"Expected bool, got {type(value).__name__}")
        return ("bool", value)

    if isinstance(logical_type, IntType):
        if isinstance(value, bool) or not isinstance(value, int):
            raise SpecViolationError("INT_INVALID", f"Expected int, got {type(value).__name__}")
        lo = -(1 << (logical_type.bits - 1))
        hi = (1 << (logical_type.bits - 1)) - 1
        if not (lo <= value <= hi):
            raise SpecViolationError(
                "INT_OVERFLOW",
                f"Integer {value} out of range for int{logical_type.bits}",
                witness={"value": value, "bits": logical_type.bits},
            )
        return ("int", logical_type.bits, value)

    if isinstance(logical_type, FloatType):
        return _canonicalize_float(value, logical_type.bits, mode)

    if isinstance(logical_type, DecimalType):
        return _canonicalize_decimal(value, logical_type)

    if isinstance(logical_type, DateType):
        if isinstance(value, datetime):
            raise SpecViolationError("DATE_INVALID", f"datetime is not DateType: {value!r}")
        if isinstance(value, date):
            days = _days_from_civil(value.year, value.month, value.day)
        elif isinstance(value, int) and not isinstance(value, bool):
            days = value
        else:
            raise SpecViolationError("DATE_INVALID", f"Expected date or epoch days int, got {value!r}")
        return ("date", days)

    if isinstance(logical_type, TimeType):
        if isinstance(value, ExactTime):
            total_ns = value.total_ns
        elif isinstance(value, time):
            total_ns = ExactTime.from_time(value, unit=logical_type.unit).total_ns
        elif isinstance(value, int) and not isinstance(value, bool):
            total_ns = value * _UNIT_TO_NANOS[logical_type.unit]
        else:
            raise SpecViolationError("TIME_INVALID", f"Expected time or int ticks, got {value!r}")
        return ("time", logical_type.unit, total_ns)

    if isinstance(logical_type, TimestampType):
        if logical_type.is_tz:
            return _canonicalize_ts_tz(value, logical_type)
        return _canonicalize_ts_ntz(value, logical_type)

    if isinstance(logical_type, StringType):
        if not isinstance(value, str):
            raise SpecViolationError("STRING_INVALID", f"Expected str, got {type(value).__name__}")
        return ("str", value)

    if isinstance(logical_type, BinaryType):
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise SpecViolationError("BINARY_INVALID", f"Expected bytes, got {type(value).__name__}")
        return ("bytes", bytes(value))

    if isinstance(logical_type, UuidType):
        if isinstance(value, uuid.UUID):
            b = value.bytes
        elif isinstance(value, (bytes, bytearray)) and len(value) == 16:
            b = bytes(value)
        elif isinstance(value, str):
            b = uuid.UUID(value).bytes
        else:
            raise SpecViolationError("UUID_INVALID", f"Expected UUID or 16-byte bytes, got {value!r}")
        return ("uuid", b)

    if isinstance(logical_type, StructType):
        if isinstance(value, dict):
            fields_canon = tuple(
                (f.name, canonicalize_value(value.get(f.name), f.logical_type, mode))
                for f in logical_type.fields
            )
            return ("struct", fields_canon)
        if isinstance(value, (tuple, list)) and len(value) == len(logical_type.fields):
            fields_canon = tuple(
                (f.name, canonicalize_value(v, f.logical_type, mode))
                for f, v in zip(logical_type.fields, value)
            )
            return ("struct", fields_canon)
        raise SpecViolationError("STRUCT_INVALID", f"Expected dict/tuple matching {logical_type}, got {value!r}")

    if isinstance(logical_type, ListType):
        if not isinstance(value, (list, tuple)):
            raise SpecViolationError("LIST_INVALID", f"Expected list/tuple, got {type(value).__name__}")
        return ("list", tuple(canonicalize_value(item, logical_type.element.logical_type, mode) for item in value))

    if isinstance(logical_type, MapType):
        if isinstance(value, dict):
            raw_pairs = list(value.items())
        elif isinstance(value, (list, tuple)):
            raw_pairs = list(value)
        else:
            raise SpecViolationError("MAP_INVALID", f"Expected dict or list of pairs for MapType, got {type(value).__name__}")

        seen_keys: dict[bytes, Any] = {}
        encoded_pairs: list[tuple[bytes, Any, Any]] = []
        for entry in raw_pairs:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise SpecViolationError("MAP_INVALID_ENTRY", f"Invalid map entry: {entry!r}")
            k, v = entry
            if k is None:
                raise SpecViolationError(
                    "MAP_NULL_KEY",
                    "Parquet/Iceberg/Delta MAP keys MUST NOT be NULL",
                    witness={"entry": repr(entry)},
                )
            k_bytes = canonical_encode(k, logical_type.key.logical_type, mode)
            if k_bytes in seen_keys:
                raise SpecViolationError(
                    "MAP_DUPLICATE_KEY",
                    f"Duplicate canonical key in MAP: {k!r}",
                    witness={"duplicate_key": repr(k), "first_val": repr(seen_keys[k_bytes]), "second_val": repr(v)},
                )
            seen_keys[k_bytes] = v
            k_canon = canonicalize_value(k, logical_type.key.logical_type, mode)
            v_canon = canonicalize_value(v, logical_type.value.logical_type, mode)
            encoded_pairs.append((k_bytes, k_canon, v_canon))
        encoded_pairs.sort(key=lambda item: item[0])
        return ("map", tuple((kc, vc) for _, kc, vc in encoded_pairs))

    raise TypeError(f"Unknown LogicalType: {logical_type!r}")


# Binary tags for injective CANON serialization
_TAG_NULL = b"\x00"
_TAG_PRESENT = b"\x01"
_TYPE_TAGS: dict[type, bytes] = {
    BoolType: b"\x01",
    IntType: b"\x02",
    FloatType: b"\x03",
    DecimalType: b"\x04",
    DateType: b"\x05",
    TimeType: b"\x06",
    TimestampType: b"\x07",
    StringType: b"\x08",
    BinaryType: b"\x09",
    UuidType: b"\x0a",
    StructType: b"\x0b",
    ListType: b"\x0c",
    MapType: b"\x0d",
}


def _encode_signed_big_int(n: int) -> bytes:
    if n == 0:
        return b"\x00\x00\x00\x00\x00"
    sign = b"\x01" if n > 0 else b"\x02"
    mag = abs(n)
    length = (mag.bit_length() + 7) // 8
    return sign + struct.pack(">I", length) + mag.to_bytes(length, "big", signed=False)


def canonical_encode(
    value: Any,
    logical_type: LogicalType | None = None,
    mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> bytes:
    """Injective length-prefixed binary serialization CANON(v) per architecture_gate_theory.md §4.5."""
    if value is None:
        return _TAG_NULL

    if logical_type is None:
        if isinstance(value, (list, tuple)):
            raise TypeError("canonical_encode requires explicit ListType for list/tuple values")
        if isinstance(value, dict):
            raise TypeError("canonical_encode requires explicit StructType or MapType for dict values")
        logical_type = _infer_logical_type(value)

    canon = canonicalize_value(value, logical_type, mode)
    if canon[0] == "null":
        return _TAG_NULL

    if isinstance(logical_type, BoolType):
        return _TAG_PRESENT + _TYPE_TAGS[BoolType] + (b"\x01" if canon[1] else b"\x00")

    if isinstance(logical_type, IntType):
        return _TAG_PRESENT + _TYPE_TAGS[IntType] + struct.pack(">Bq", logical_type.bits, canon[2])

    if isinstance(logical_type, FloatType):
        bits = logical_type.bits
        tag = _TAG_PRESENT + _TYPE_TAGS[FloatType] + struct.pack(">B", bits)
        payload = canon[2]
        if bits == 32:
            if payload == "nan":
                return tag + b"\x7f\xc0\x00\x00"
            if payload == "+inf":
                return tag + b"\x7f\x80\x00\x00"
            if payload == "-inf":
                return tag + b"\xff\x80\x00\x00"
            if payload == "-0.0":
                return tag + b"\x80\x00\x00\x00"
            return tag + struct.pack(">f", float(payload))
        if payload == "nan":
            return tag + b"\x7f\xf8\x00\x00\x00\x00\x00\x00"
        if payload == "+inf":
            return tag + b"\x7f\xf0\x00\x00\x00\x00\x00\x00"
        if payload == "-inf":
            return tag + b"\xff\xf0\x00\x00\x00\x00\x00\x00"
        if payload == "-0.0":
            return tag + b"\x80\x00\x00\x00\x00\x00\x00\x00"
        return tag + struct.pack(">d", float(payload))

    if isinstance(logical_type, DecimalType):
        _, p, s, unscaled = canon
        return _TAG_PRESENT + _TYPE_TAGS[DecimalType] + struct.pack(">BB", p, s) + _encode_signed_big_int(unscaled)

    if isinstance(logical_type, DateType):
        return _TAG_PRESENT + _TYPE_TAGS[DateType] + _encode_signed_big_int(canon[1])

    if isinstance(logical_type, TimeType):
        return _TAG_PRESENT + _TYPE_TAGS[TimeType] + struct.pack(">Bq", _UNIT_CODE[logical_type.unit], canon[2])

    if isinstance(logical_type, TimestampType):
        if logical_type.is_tz:
            _, epoch_sec, nano_of_sec, unit = canon
            return (
                _TAG_PRESENT
                + _TYPE_TAGS[TimestampType]
                + b"\x01"
                + struct.pack(">B", _UNIT_CODE[unit])
                + _encode_signed_big_int(epoch_sec)
                + struct.pack(">I", nano_of_sec)
            )
        _, y, m, d, hh, mm, ss, ns, unit = canon
        return (
            _TAG_PRESENT
            + _TYPE_TAGS[TimestampType]
            + b"\x00"
            + struct.pack(">B", _UNIT_CODE[unit])
            + _encode_signed_big_int(y)
            + struct.pack(">BBBBBI", m, d, hh, mm, ss, ns)
        )

    if isinstance(logical_type, StringType):
        raw = canon[1].encode("utf-8")
        return _TAG_PRESENT + _TYPE_TAGS[StringType] + struct.pack(">Q", len(raw)) + raw

    if isinstance(logical_type, BinaryType):
        raw = canon[1]
        return _TAG_PRESENT + _TYPE_TAGS[BinaryType] + struct.pack(">Q", len(raw)) + raw

    if isinstance(logical_type, UuidType):
        return _TAG_PRESENT + _TYPE_TAGS[UuidType] + canon[1]

    if isinstance(logical_type, StructType):
        parts = [_TAG_PRESENT, _TYPE_TAGS[StructType], struct.pack(">I", len(logical_type.fields))]
        if isinstance(value, dict):
            for f in logical_type.fields:
                parts.append(canonical_encode(value.get(f.name), f.logical_type, mode))
        else:
            for f, v in zip(logical_type.fields, value):
                parts.append(canonical_encode(v, f.logical_type, mode))
        return b"".join(parts)

    if isinstance(logical_type, ListType):
        parts = [_TAG_PRESENT, _TYPE_TAGS[ListType], struct.pack(">I", len(value))]
        elem_type = logical_type.element.logical_type
        for item in value:
            parts.append(canonical_encode(item, elem_type, mode))
        return b"".join(parts)

    if isinstance(logical_type, MapType):
        raw_pairs = list(value.items()) if isinstance(value, dict) else list(value)
        key_t = logical_type.key.logical_type
        val_t = logical_type.value.logical_type
        encoded_entries: list[tuple[bytes, bytes]] = []
        seen: set[bytes] = set()
        for entry in raw_pairs:
            k, v = entry
            if k is None:
                raise SpecViolationError("MAP_NULL_KEY", "MAP keys MUST NOT be NULL")
            kb = canonical_encode(k, key_t, mode)
            if kb in seen:
                raise SpecViolationError("MAP_DUPLICATE_KEY", f"Duplicate canonical key in MAP: {k!r}")
            seen.add(kb)
            vb = canonical_encode(v, val_t, mode)
            encoded_entries.append((kb, vb))
        encoded_entries.sort(key=lambda kv: kv[0])
        parts = [_TAG_PRESENT, _TYPE_TAGS[MapType], struct.pack(">I", len(encoded_entries))]
        for kb, vb in encoded_entries:
            parts.append(kb)
            parts.append(vb)
        return b"".join(parts)

    raise TypeError(f"Unknown LogicalType: {logical_type!r}")


def canonicalize_row(
    row: dict[str, Any] | tuple[Any, ...] | list[Any],
    schema: SchemaSpec,
    mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
) -> bytes:
    """Encode an entire typed row under `schema` into an injective canonical byte string."""
    parts = [struct.pack(">I", len(schema.fields))]
    if isinstance(row, dict):
        for f in schema.fields:
            parts.append(canonical_encode(row.get(f.name), f.logical_type, mode))
    else:
        if len(row) != len(schema.fields):
            raise SpecViolationError(
                "ROW_WIDTH_MISMATCH",
                f"Expected {len(schema.fields)} columns, got {len(row)}",
            )
        for f, v in zip(schema.fields, row):
            parts.append(canonical_encode(v, f.logical_type, mode))
    return b"".join(parts)


def extract_arrow_value(scalar_or_val: Any, logical_type: LogicalType) -> Any:
    """Normalize a value extracted from PyArrow (including ExactTimestamp / Decimal / Map)."""
    if scalar_or_val is None:
        return None
    if isinstance(logical_type, TimestampType):
        if isinstance(scalar_or_val, (ExactTimestampTZ, ExactTimestampNTZ)):
            return scalar_or_val
        if isinstance(scalar_or_val, int) and not isinstance(scalar_or_val, bool):
            if logical_type.is_tz:
                return ExactTimestampTZ.from_ticks(scalar_or_val, logical_type.unit, tz=logical_type.tz or "UTC")
            return ExactTimestampNTZ.from_ticks(scalar_or_val, logical_type.unit)
    if isinstance(logical_type, TimeType) and isinstance(scalar_or_val, int) and not isinstance(scalar_or_val, bool):
        return ExactTime.from_ticks(scalar_or_val, logical_type.unit)
    return scalar_or_val


def arrow_column_to_python(arr: Any, logical_type: LogicalType) -> list[Any]:
    """Extract an Arrow Array/ChunkedArray cleanly to Python values without ns->us truncation or crashes."""
    import pyarrow as pa

    if isinstance(arr, pa.ChunkedArray):
        out: list[Any] = []
        for chunk in arr.chunks:
            out.extend(arrow_column_to_python(chunk, logical_type))
        return out

    if isinstance(logical_type, TimestampType):
        raw_ints = arr.cast(pa.int64()).to_pylist()
        if logical_type.is_tz:
            tz = logical_type.tz or "UTC"
            return [
                None if v is None else ExactTimestampTZ.from_ticks(v, logical_type.unit, tz=tz)
                for v in raw_ints
            ]
        return [
            None if v is None else ExactTimestampNTZ.from_ticks(v, logical_type.unit)
            for v in raw_ints
        ]

    if isinstance(logical_type, TimeType):
        raw_ints = arr.cast(pa.int64()).to_pylist()
        return [
            None if v is None else ExactTime.from_ticks(v, logical_type.unit)
            for v in raw_ints
        ]

    if isinstance(logical_type, DateType):
        raw_ints = arr.cast(pa.int32()).to_pylist() if pa.types.is_date32(arr.type) else [
            None if v is None else v // 86_400_000 for v in arr.cast(pa.int64()).to_pylist()
        ]
        return [None if v is None else date(*_civil_from_days(v)) for v in raw_ints]

    if isinstance(logical_type, StructType):
        n = len(arr)
        child_lists = [
            arrow_column_to_python(arr.field(i), f.logical_type)
            for i, f in enumerate(logical_type.fields)
        ]
        nulls = arr.is_null().to_pylist()
        res: list[Any] = []
        for i in range(n):
            if nulls[i]:
                res.append(None)
            else:
                res.append({f.name: child_lists[j][i] for j, f in enumerate(logical_type.fields)})
        return res

    if isinstance(logical_type, ListType):
        n = len(arr)
        offsets = arr.offsets.to_pylist()
        flat_vals = arrow_column_to_python(arr.values, logical_type.element.logical_type)
        nulls = arr.is_null().to_pylist()
        res = []
        for i in range(n):
            if nulls[i]:
                res.append(None)
            else:
                res.append(flat_vals[offsets[i] : offsets[i + 1]])
        return res

    if isinstance(logical_type, MapType):
        n = len(arr)
        offsets = arr.offsets.to_pylist()
        keys = arrow_column_to_python(arr.keys, logical_type.key.logical_type)
        items = arrow_column_to_python(arr.items, logical_type.value.logical_type)
        nulls = arr.is_null().to_pylist()
        res = []
        for i in range(n):
            if nulls[i]:
                res.append(None)
            else:
                res.append([(keys[j], items[j]) for j in range(offsets[i], offsets[i + 1])])
        return res

    if isinstance(logical_type, UuidType):
        raw = arr.to_pylist()
        out_u: list[Any] = []
        for v in raw:
            if v is None:
                out_u.append(None)
            elif isinstance(v, uuid.UUID):
                out_u.append(v)
            elif isinstance(v, (bytes, bytearray)) and len(v) == 16:
                out_u.append(uuid.UUID(bytes=bytes(v)))
            else:
                out_u.append(uuid.UUID(str(v)))
        return out_u

    return arr.to_pylist()
