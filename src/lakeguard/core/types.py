"""Exact declared logical type family T, FieldSpec, SchemaSpec, and Arrow mappings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pyarrow as pa

TimeUnit = Literal["ms", "us", "ns"]

_UTC_TZ_ALIASES = frozenset({"UTC", "Etc/UTC", "+00:00", "Z", "UTC+0", "GMT"})


def is_utc_timezone_alias(tz: str | None) -> bool:
    """Return True if `tz` is a canonical UTC alias (used for Iceberg timestamptz)."""
    if tz is None:
        return False
    return tz in _UTC_TZ_ALIASES


class LogicalType:
    """Base class for all types in LakeGuard's declared type system T."""

    def is_supported(self) -> bool:
        return True

    def contains_unsupported(self) -> bool:
        return not self.is_supported()


@dataclass(frozen=True, slots=True)
class BoolType(LogicalType):
    pass


@dataclass(frozen=True, slots=True)
class IntType(LogicalType):
    bits: Literal[8, 16, 32, 64] = 64
    signed: bool = True

    def __post_init__(self) -> None:
        if self.bits not in (8, 16, 32, 64):
            raise ValueError(f"IntType bits must be 8, 16, 32, or 64; got {self.bits}")
        if not self.signed:
            raise ValueError("Unsigned integers are outside declared type family T; use UnsupportedType")


@dataclass(frozen=True, slots=True)
class FloatType(LogicalType):
    bits: Literal[32, 64] = 64

    def __post_init__(self) -> None:
        if self.bits not in (32, 64):
            raise ValueError(f"FloatType bits must be 32 or 64; got {self.bits}")


@dataclass(frozen=True, slots=True)
class DecimalType(LogicalType):
    precision: int
    scale: int

    def __post_init__(self) -> None:
        if not (1 <= self.precision <= 38):
            raise ValueError(f"DecimalType precision must satisfy 1 <= P <= 38; got {self.precision}")
        if not (0 <= self.scale <= self.precision):
            raise ValueError(f"DecimalType scale must satisfy 0 <= S <= P ({self.precision}); got {self.scale}")


@dataclass(frozen=True, slots=True)
class DateType(LogicalType):
    pass


@dataclass(frozen=True, slots=True)
class TimeType(LogicalType):
    unit: TimeUnit = "us"

    def __post_init__(self) -> None:
        if self.unit not in ("ms", "us", "ns"):
            raise ValueError(f"TimeType unit must be ms, us, or ns; got {self.unit!r}")


@dataclass(frozen=True, slots=True)
class TimestampType(LogicalType):
    """Timestamp type: `tz=None` (ts_ntz) and `tz!=None` (ts_tz) are strictly disjoint."""

    unit: TimeUnit = "us"
    tz: str | None = None

    def __post_init__(self) -> None:
        if self.unit not in ("ms", "us", "ns"):
            raise ValueError(f"TimestampType unit must be ms, us, or ns; got {self.unit!r}")

    @property
    def is_tz(self) -> bool:
        return self.tz is not None


@dataclass(frozen=True, slots=True)
class StringType(LogicalType):
    pass


@dataclass(frozen=True, slots=True)
class BinaryType(LogicalType):
    pass


@dataclass(frozen=True, slots=True)
class UuidType(LogicalType):
    pass


@dataclass(frozen=True, slots=True)
class UnsupportedType(LogicalType):
    """Represents Arrow/Parquet/Iceberg/Delta types outside the declared family T."""

    raw_name: str

    def is_supported(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Authoritative logical field specification with immutable field_id and default lineage."""

    field_id: int
    name: str
    logical_type: LogicalType
    nullable: bool = True
    initial_default: Any = field(default=None, hash=False)
    write_default: Any = field(default=None, hash=False)
    physical_name: str | None = None


@dataclass(frozen=True, slots=True)
class StructType(LogicalType):
    fields: tuple[FieldSpec, ...]

    def contains_unsupported(self) -> bool:
        return any(f.logical_type.contains_unsupported() for f in self.fields)

    def field_by_name(self, name: str) -> FieldSpec | None:
        for f in self.fields:
            if f.name == name:
                return f
        return None

    def field_by_id(self, field_id: int) -> FieldSpec | None:
        for f in self.fields:
            if f.field_id == field_id:
                return f
        return None


@dataclass(frozen=True, slots=True)
class ListType(LogicalType):
    element: FieldSpec

    def contains_unsupported(self) -> bool:
        return self.element.logical_type.contains_unsupported()


@dataclass(frozen=True, slots=True)
class MapType(LogicalType):
    key: FieldSpec
    value: FieldSpec

    def contains_unsupported(self) -> bool:
        return self.key.logical_type.contains_unsupported() or self.value.logical_type.contains_unsupported()


@dataclass(frozen=True, slots=True)
class SchemaSpec:
    """Authoritative ordered logical schema for a table snapshot or query projection."""

    fields: tuple[FieldSpec, ...]
    schema_id: int = 0

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    def field_by_name(self, name: str) -> FieldSpec | None:
        for f in self.fields:
            if f.name == name:
                return f
        return None

    def field_by_id(self, field_id: int) -> FieldSpec | None:
        for f in self.fields:
            if f.field_id == field_id:
                return f
        return None

    def project(self, names: list[str] | tuple[str, ...]) -> SchemaSpec:
        selected: list[FieldSpec] = []
        for name in names:
            f = self.field_by_name(name)
            if f is None:
                raise KeyError(f"Column {name!r} not in schema")
            selected.append(f)
        return SchemaSpec(fields=tuple(selected), schema_id=self.schema_id)

    def unsupported_fields(self) -> list[str]:
        return [f.name for f in self.fields if f.logical_type.contains_unsupported()]

    def has_unsupported(self) -> bool:
        return any(f.logical_type.contains_unsupported() for f in self.fields)

    def to_arrow_schema(self) -> pa.Schema:
        return schema_spec_to_arrow(self)


def _extract_field_id(field_obj: pa.Field, fallback: int) -> int:
    if field_obj.metadata:
        raw = field_obj.metadata.get(b"PARQUET:field_id")
        if raw is not None:
            try:
                return int(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                pass
    return fallback


def arrow_type_to_logical(dtype: pa.DataType) -> LogicalType:
    """Map an Arrow DataType to LakeGuard's declared LogicalType, returning UnsupportedType if outside T."""
    if pa.types.is_boolean(dtype):
        return BoolType()
    if pa.types.is_int8(dtype):
        return IntType(bits=8, signed=True)
    if pa.types.is_int16(dtype):
        return IntType(bits=16, signed=True)
    if pa.types.is_int32(dtype):
        return IntType(bits=32, signed=True)
    if pa.types.is_int64(dtype):
        return IntType(bits=64, signed=True)
    if pa.types.is_uint8(dtype) or pa.types.is_uint16(dtype) or pa.types.is_uint32(dtype) or pa.types.is_uint64(dtype):
        return UnsupportedType(str(dtype))
    if pa.types.is_float16(dtype):
        return UnsupportedType(str(dtype))
    if pa.types.is_float32(dtype):
        return FloatType(bits=32)
    if pa.types.is_float64(dtype):
        return FloatType(bits=64)
    if pa.types.is_decimal128(dtype) or pa.types.is_decimal256(dtype):
        p = dtype.precision
        s = dtype.scale
        if 1 <= p <= 38 and 0 <= s <= p:
            return DecimalType(precision=p, scale=s)
        return UnsupportedType(str(dtype))
    if pa.types.is_date32(dtype) or pa.types.is_date64(dtype):
        return DateType()
    if pa.types.is_time32(dtype) or pa.types.is_time64(dtype):
        unit = dtype.unit
        if unit in ("ms", "us", "ns"):
            return TimeType(unit=unit)
        return UnsupportedType(str(dtype))
    if pa.types.is_timestamp(dtype):
        unit = dtype.unit
        if unit in ("ms", "us", "ns"):
            return TimestampType(unit=unit, tz=dtype.tz)
        return UnsupportedType(str(dtype))
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_string_view(dtype):
        return StringType()
    if pa.types.is_binary(dtype) or pa.types.is_large_binary(dtype) or pa.types.is_binary_view(dtype):
        return BinaryType()
    if hasattr(pa.types, "is_uuid") and pa.types.is_uuid(dtype):
        return UuidType()
    if isinstance(dtype, pa.ExtensionType) and getattr(dtype, "extension_name", "") == "arrow.uuid":
        return UuidType()
    if pa.types.is_fixed_size_binary(dtype):
        return BinaryType()
    if pa.types.is_struct(dtype):
        children = tuple(
            arrow_field_to_field_spec(dtype.field(i), default_field_id=i + 1)
            for i in range(dtype.num_fields)
        )
        return StructType(fields=children)
    if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
        elem = arrow_field_to_field_spec(dtype.value_field, default_field_id=1)
        return ListType(element=elem)
    if pa.types.is_map(dtype):
        key_spec = arrow_field_to_field_spec(dtype.key_field, default_field_id=1)
        val_spec = arrow_field_to_field_spec(dtype.item_field, default_field_id=2)
        return MapType(key=key_spec, value=val_spec)
    return UnsupportedType(str(dtype))


def arrow_field_to_field_spec(field_obj: pa.Field, default_field_id: int = -1) -> FieldSpec:
    """Convert a PyArrow Field to FieldSpec."""
    fid = _extract_field_id(field_obj, default_field_id)
    return FieldSpec(
        field_id=fid,
        name=field_obj.name,
        logical_type=arrow_type_to_logical(field_obj.type),
        nullable=field_obj.nullable,
    )


def arrow_schema_to_schema_spec(schema: pa.Schema, schema_id: int = 0) -> SchemaSpec:
    """Convert a PyArrow Schema to SchemaSpec."""
    fields = tuple(
        arrow_field_to_field_spec(schema.field(i), default_field_id=i + 1)
        for i in range(len(schema))
    )
    return SchemaSpec(fields=fields, schema_id=schema_id)


def logical_type_to_arrow(logical_type: LogicalType) -> pa.DataType:
    """Convert a supported LogicalType back to its canonical PyArrow DataType."""
    if isinstance(logical_type, BoolType):
        return pa.bool_()
    if isinstance(logical_type, IntType):
        return {8: pa.int8(), 16: pa.int16(), 32: pa.int32(), 64: pa.int64()}[logical_type.bits]
    if isinstance(logical_type, FloatType):
        return pa.float32() if logical_type.bits == 32 else pa.float64()
    if isinstance(logical_type, DecimalType):
        return pa.decimal128(logical_type.precision, logical_type.scale)
    if isinstance(logical_type, DateType):
        return pa.date32()
    if isinstance(logical_type, TimeType):
        if logical_type.unit == "ms":
            return pa.time32("ms")
        return pa.time64(logical_type.unit)
    if isinstance(logical_type, TimestampType):
        return pa.timestamp(logical_type.unit, tz=logical_type.tz)
    if isinstance(logical_type, StringType):
        return pa.string()
    if isinstance(logical_type, BinaryType):
        return pa.binary()
    if isinstance(logical_type, UuidType):
        if hasattr(pa, "uuid"):
            return pa.uuid()
        return pa.binary(16)
    if isinstance(logical_type, StructType):
        return pa.struct([_field_spec_to_arrow_field(f) for f in logical_type.fields])
    if isinstance(logical_type, ListType):
        return pa.list_(_field_spec_to_arrow_field(logical_type.element))
    if isinstance(logical_type, MapType):
        return pa.map_(
            _field_spec_to_arrow_field(logical_type.key),
            _field_spec_to_arrow_field(logical_type.value),
        )
    if isinstance(logical_type, UnsupportedType):
        raise TypeError(f"Cannot convert UnsupportedType({logical_type.raw_name!r}) to Arrow type")
    raise TypeError(f"Unknown LogicalType: {logical_type!r}")


def _field_spec_to_arrow_field(spec: FieldSpec) -> pa.Field:
    meta = {"PARQUET:field_id": str(spec.field_id)} if spec.field_id > 0 else None
    return pa.field(spec.name, logical_type_to_arrow(spec.logical_type), nullable=spec.nullable, metadata=meta)


def schema_spec_to_arrow(schema: SchemaSpec) -> pa.Schema:
    return pa.schema([_field_spec_to_arrow_field(f) for f in schema.fields])


def types_compatible(
    expected: LogicalType,
    actual: LogicalType,
    *,
    allow_iceberg_timestamptz_utc_alias: bool = True,
    allow_int_widening: bool = False,
    allow_decimal_widening: bool = False,
    allow_float_widening: bool = False,
) -> tuple[bool, str]:
    """Check strict logical type compatibility between expected and actual types."""
    if isinstance(expected, UnsupportedType) or isinstance(actual, UnsupportedType):
        return False, f"unsupported type encountered: expected={expected}, actual={actual}"

    if expected == actual:
        return True, ""

    if isinstance(expected, IntType) and isinstance(actual, IntType):
        if expected.signed != actual.signed:
            return False, f"integer signedness mismatch: expected {expected}, got {actual}"
        if expected.bits == actual.bits:
            return True, ""
        if allow_int_widening and actual.bits >= expected.bits:
            return True, ""
        return False, f"int width mismatch: expected {expected}, got {actual}"

    if isinstance(expected, FloatType) and isinstance(actual, FloatType):
        if expected.bits == actual.bits:
            return True, ""
        if allow_float_widening and actual.bits >= expected.bits:
            return True, ""
        return False, f"float width mismatch: expected {expected}, got {actual}"

    if isinstance(expected, DecimalType) and isinstance(actual, DecimalType):
        if expected.precision == actual.precision and expected.scale == actual.scale:
            return True, ""
        if (
            allow_decimal_widening
            and actual.precision >= expected.precision
            and actual.scale >= expected.scale
            and (actual.precision - actual.scale) >= (expected.precision - expected.scale)
        ):
            return True, ""
        return False, f"decimal mismatch: expected {expected}, got {actual}"

    if isinstance(expected, TimestampType) and isinstance(actual, TimestampType):
        if expected.is_tz != actual.is_tz:
            return False, f"timestamp tz vs ntz mismatch: expected {expected}, got {actual}"
        if expected.unit != actual.unit:
            return False, f"timestamp unit mismatch: expected {expected}, got {actual}"
        if expected.tz == actual.tz:
            return True, ""
        if allow_iceberg_timestamptz_utc_alias and is_utc_timezone_alias(expected.tz) and is_utc_timezone_alias(actual.tz):
            return True, ""
        return False, f"timestamp timezone name mismatch: expected {expected.tz!r}, got {actual.tz!r}"

    if isinstance(expected, TimeType) and isinstance(actual, TimeType):
        if expected.unit == actual.unit:
            return True, ""
        return False, f"time unit mismatch: expected {expected}, got {actual}"

    if isinstance(expected, ListType) and isinstance(actual, ListType):
        return types_compatible(
            expected.element.logical_type,
            actual.element.logical_type,
            allow_iceberg_timestamptz_utc_alias=allow_iceberg_timestamptz_utc_alias,
            allow_int_widening=allow_int_widening,
            allow_decimal_widening=allow_decimal_widening,
            allow_float_widening=allow_float_widening,
        )

    if isinstance(expected, MapType) and isinstance(actual, MapType):
        k_ok, k_reason = types_compatible(
            expected.key.logical_type,
            actual.key.logical_type,
            allow_iceberg_timestamptz_utc_alias=allow_iceberg_timestamptz_utc_alias,
            allow_int_widening=allow_int_widening,
            allow_decimal_widening=allow_decimal_widening,
            allow_float_widening=allow_float_widening,
        )
        if not k_ok:
            return False, f"map key {k_reason}"
        v_ok, v_reason = types_compatible(
            expected.value.logical_type,
            actual.value.logical_type,
            allow_iceberg_timestamptz_utc_alias=allow_iceberg_timestamptz_utc_alias,
            allow_int_widening=allow_int_widening,
            allow_decimal_widening=allow_decimal_widening,
            allow_float_widening=allow_float_widening,
        )
        if not v_ok:
            return False, f"map value {v_reason}"
        return True, ""

    if isinstance(expected, StructType) and isinstance(actual, StructType):
        if len(expected.fields) != len(actual.fields):
            return False, f"struct field count mismatch: expected {len(expected.fields)}, got {len(actual.fields)}"
        for ef, af in zip(expected.fields, actual.fields):
            if ef.name != af.name:
                return False, f"struct field name mismatch: expected {ef.name!r}, got {af.name!r}"
            ok, reason = types_compatible(
                ef.logical_type,
                af.logical_type,
                allow_iceberg_timestamptz_utc_alias=allow_iceberg_timestamptz_utc_alias,
                allow_int_widening=allow_int_widening,
                allow_decimal_widening=allow_decimal_widening,
                allow_float_widening=allow_float_widening,
            )
            if not ok:
                return False, f"struct field {ef.name!r} {reason}"
        return True, ""

    return False, f"type mismatch: expected {expected}, got {actual}"
