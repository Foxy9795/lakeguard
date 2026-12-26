"""Unit tests for lakeguard.core.types and lakeguard.core.canonical."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from decimal import Decimal
import uuid

import pyarrow as pa
import pytest

from lakeguard.core.canonical import (
    CanonicalMode,
    ExactTime,
    ExactTimestampNTZ,
    ExactTimestampTZ,
    SpecViolationError,
    arrow_column_to_python,
    canonical_encode,
    canonicalize_value,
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
    MapType,
    SchemaSpec,
    StringType,
    StructType,
    TimestampType,
    TimeType,
    UnsupportedType,
    UuidType,
    arrow_type_to_logical,
)


def test_type_family_validation_and_unsupported_mapping() -> None:
    assert IntType(bits=8).bits == 8
    assert IntType(bits=16).bits == 16
    assert IntType(bits=32).bits == 32
    assert IntType(bits=64).bits == 64
    with pytest.raises(ValueError):
        IntType(bits=32, signed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DecimalType(precision=39, scale=2)
    with pytest.raises(ValueError):
        DecimalType(precision=5, scale=6)

    assert isinstance(arrow_type_to_logical(pa.uint64()), UnsupportedType)
    assert isinstance(arrow_type_to_logical(pa.float16()), UnsupportedType)
    assert isinstance(arrow_type_to_logical(pa.decimal256(45, 4)), UnsupportedType)
    assert arrow_type_to_logical(pa.decimal256(38, 4)) == DecimalType(38, 4)
    assert TimestampType("ns", tz=None) != TimestampType("ns", tz="UTC")


def test_exact_timestamps_no_overflow_or_ns_truncation() -> None:
    # Pre-1677 and post-2262 dates with nanosecond remainder
    ts_old = ExactTimestampTZ(epoch_sec=-14_821_356_555, nano_of_sec=123_456_789, unit="ns", tz="UTC")
    ts_old_plus1 = ExactTimestampTZ(epoch_sec=-14_821_356_555, nano_of_sec=123_456_790, unit="ns", tz="UTC")
    t_tz = TimestampType(unit="ns", tz="UTC")
    assert canonical_encode(ts_old, t_tz) != canonical_encode(ts_old_plus1, t_tz)

    # NTZ calendar tuple strictly distinct from TZ
    ntz = ExactTimestampNTZ(2026, 6, 1, 12, 0, 0, 987_654_321, unit="ns")
    tz = ExactTimestampTZ.from_datetime(datetime(2026, 6, 1, 12, 0, 0, 987_654, tzinfo=timezone.utc), unit="ns")
    assert canonical_encode(ntz, TimestampType("ns", tz=None)) != canonical_encode(tz, TimestampType("ns", tz="UTC"))

    # Arrow timestamp('ns') extraction must not crash or lose sub-microsecond ns
    arr = pa.array([1_700_000_000_123_456_789, 1_700_000_000_123_456_790], type=pa.timestamp("ns", tz="UTC"))
    vals = arrow_column_to_python(arr, TimestampType("ns", tz="UTC"))
    assert vals[0] != vals[1]
    assert vals[0].nano_of_sec == 123_456_789
    assert vals[1].nano_of_sec == 123_456_790


def test_canonical_decimal_float_list_and_map_invariants() -> None:
    d_t = DecimalType(10, 2)
    assert canonical_encode(Decimal("1.2"), d_t) == canonical_encode(Decimal("1.20"), d_t)
    assert canonical_encode(Decimal("-0.00"), d_t) == canonical_encode(Decimal("0.00"), d_t)
    with pytest.raises(SpecViolationError, match="DECIMAL_NON_FINITE"):
        canonicalize_value(Decimal("NaN"), d_t)
    with pytest.raises(SpecViolationError, match="DECIMAL_SCALE_EXCEEDED"):
        canonicalize_value(Decimal("1.234"), d_t)
    with pytest.raises(SpecViolationError, match="DECIMAL_PRECISION_OVERFLOW"):
        canonicalize_value(Decimal("123456789.01"), DecimalType(10, 2))

    # Signed zeros & NaNs
    f64 = FloatType(64)
    assert canonical_encode(-0.0, f64, CanonicalMode.RELATIONAL_SQL) == canonical_encode(
        +0.0, f64, CanonicalMode.RELATIONAL_SQL
    )
    assert canonical_encode(-0.0, f64, CanonicalMode.BIT_STRICT) != canonical_encode(
        +0.0, f64, CanonicalMode.BIT_STRICT
    )
    assert canonical_encode(float("nan"), f64) == canonical_encode(-float("nan"), f64)

    # List NULL vs [] vs [NULL]
    l_t = ListType(FieldSpec(1, "element", IntType(32)))
    b_null = canonical_encode(None, l_t)
    b_empty = canonical_encode([], l_t)
    b_sing_null = canonical_encode([None], l_t)
    assert len({b_null, b_empty, b_sing_null}) == 3

    # Map null key & duplicate key violations
    m_t = MapType(FieldSpec(1, "key", StringType(), nullable=False), FieldSpec(2, "value", IntType(64)))
    with pytest.raises(SpecViolationError, match="MAP_NULL_KEY"):
        canonical_encode([(None, 1)], m_t)
    with pytest.raises(SpecViolationError, match="MAP_DUPLICATE_KEY"):
        canonical_encode([("k", 1), ("k", 2)], m_t)
    assert canonical_encode([("b", 2), ("a", 1)], m_t) == canonical_encode([("a", 1), ("b", 2)], m_t)


def test_canonical_encode_injective_bool_int_date_time_uuid() -> None:
    assert canonical_encode(True, BoolType()) != canonical_encode(1, IntType(64))
    assert canonical_encode(1, IntType(32)) != canonical_encode(1, IntType(64))
    u = uuid.uuid4()
    assert canonical_encode(u, UuidType()) == canonical_encode(u.bytes, UuidType())
    assert canonical_encode(date(2026, 1, 1), DateType()) != canonical_encode(b"2026-01-01", BinaryType())
    assert canonical_encode(ExactTime.from_time(time(12, 0, 0), "us"), TimeType("us")) != canonical_encode(
        ExactTime.from_time(time(12, 0, 1), "us"), TimeType("us")
    )
