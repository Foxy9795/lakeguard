"""Shared canonical typed multiset oracle, schema checks, and resource telemetry."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import StrEnum
import math
import os
import time
import tracemalloc
from typing import Any, Callable, TypeVar

import psutil
import pyarrow as pa

T = TypeVar("T")

_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_EPOCH_NTZ = datetime(1970, 1, 1)


class Verdict(StrEnum):
    """Formal 4-valued epistemic verification verdict taxonomy."""

    VERIFIED_WITHIN_SCOPE = "VERIFIED WITHIN DECLARED SCOPE"
    INCORRECT = "INCORRECT"
    UNSUPPORTED = "UNSUPPORTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class NaNPolicy(StrEnum):
    """Declared floating-point comparison policy for predicate evaluation."""

    IEEE_754 = "IEEE_754"
    TOTAL_ORDER = "TOTAL_ORDER"


_VERDICT_PRECEDENCE: dict[Verdict, int] = {
    Verdict.INCORRECT: 3,
    Verdict.UNSUPPORTED: 2,
    Verdict.INCONCLUSIVE: 1,
    Verdict.VERIFIED_WITHIN_SCOPE: 0,
}


def aggregate_verdicts(verdicts: list[Verdict]) -> Verdict:
    """Combine verdicts conservatively under INCORRECT > UNSUPPORTED > INCONCLUSIVE > VERIFIED."""
    if not verdicts:
        return Verdict.INCONCLUSIVE
    return max(verdicts, key=lambda v: _VERDICT_PRECEDENCE[v])


@dataclass(frozen=True, slots=True)
class FieldContract:
    """Declared logical column contract for schema comparison."""

    name: str
    arrow_type: pa.DataType
    nullable: bool = True
    field_id: int | None = None


@dataclass(frozen=True, slots=True)
class EngineOutcome:
    """Outcome of executing a single engine against a scenario or reference oracle."""

    engine: str
    verdict: Verdict
    detail: str
    row_count: int | None = None
    elapsed_ms: float = 0.0
    python_peak_kib: float = 0.0
    rss_delta_kib: float = 0.0
    schema_str: str | None = None


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    """Aggregated verdict of a prototype on a concrete failure case or valid control."""

    scenario_id: str
    category: str
    expected_anomaly: bool
    prototype: str
    detected: bool
    verdict: Verdict
    detail: str
    elapsed_ms: float
    peak_rss_mib: float
    python_peak_kib: float
    engine_outcomes: tuple[EngineOutcome, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def false_positive(self) -> bool:
        return (not self.expected_anomaly) and self.detected

    @property
    def false_negative(self) -> bool:
        return self.expected_anomaly and (not self.detected)


def _canonicalize_timestamp(dt: datetime) -> tuple[str, int]:
    if dt.tzinfo is not None:
        delta = dt.astimezone(timezone.utc) - _EPOCH_UTC
        us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
        return ("ts_tz", us)
    delta = dt - _EPOCH_NTZ
    us = (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds
    return ("ts_ntz", us)


def canonicalize_value(value: Any) -> Any:
    """Convert a scalar or nested container into an exact, hashable, typed canonical value.

    Distinct tags prevent silent cross-type aliasing (e.g., True vs 1, ts_tz vs ts_ntz).
    """
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        if math.isnan(value):
            return ("float", "nan")
        if math.isinf(value):
            return ("float", "+inf" if value > 0 else "-inf")
        if value == 0.0:
            return ("float", 0.0)
        return ("float", value)
    if isinstance(value, Decimal):
        return ("decimal", value.normalize())
    if isinstance(value, datetime):
        return _canonicalize_timestamp(value)
    if isinstance(value, date):
        return ("date", value.isoformat())
    if isinstance(value, (bytes, bytearray)):
        return ("bytes", bytes(value).hex())
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, dict):
        items = tuple((str(k), canonicalize_value(v)) for k, v in sorted(value.items(), key=lambda kv: str(kv[0])))
        return ("struct", items)
    if isinstance(value, (list, tuple)):
        return ("list", tuple(canonicalize_value(item) for item in value))
    return ("repr", type(value).__name__, repr(value))


def arrow_table_to_multiset(table: pa.Table, column_order: list[str] | None = None) -> Counter[tuple[Any, ...]]:
    """Project an Arrow table to a canonical typed row multiset independent of physical row order."""
    cols = column_order if column_order is not None else list(table.column_names)
    projected = table.select(cols) if cols != list(table.column_names) else table
    rows = projected.to_pylist()
    counts: Counter[tuple[Any, ...]] = Counter()
    for row in rows:
        key = tuple((col, canonicalize_value(row[col])) for col in cols)
        counts[key] += 1
    return counts


def reference_rows_to_multiset(rows: list[dict[str, Any]], columns: list[str]) -> Counter[tuple[Any, ...]]:
    """Convert Python reference rows into the same canonical typed row multiset representation."""
    counts: Counter[tuple[Any, ...]] = Counter()
    for row in rows:
        key = tuple((col, canonicalize_value(row.get(col))) for col in columns)
        counts[key] += 1
    return counts


def _types_compatible(
    expected: pa.DataType,
    actual: pa.DataType,
    *,
    allow_tz_utc_normalization: bool = True,
    allow_int_widening: bool = False,
    allow_decimal_widening: bool = False,
) -> tuple[bool, str]:
    if expected == actual:
        return True, ""
    if (
        (pa.types.is_string(expected) or pa.types.is_large_string(expected) or pa.types.is_string_view(expected))
        and (pa.types.is_string(actual) or pa.types.is_large_string(actual) or pa.types.is_string_view(actual))
    ):
        return True, ""
    if (
        (pa.types.is_binary(expected) or pa.types.is_large_binary(expected) or pa.types.is_binary_view(expected))
        and (pa.types.is_binary(actual) or pa.types.is_large_binary(actual) or pa.types.is_binary_view(actual))
    ):
        return True, ""
    if pa.types.is_timestamp(expected) and pa.types.is_timestamp(actual):
        exp_tz = expected.tz is not None
        act_tz = actual.tz is not None
        if exp_tz != act_tz:
            return False, f"timestamp tz mismatch: expected {expected}, got {actual}"
        if not allow_tz_utc_normalization and expected.tz != actual.tz:
            return False, f"timestamp zone name mismatch: expected {expected.tz!r}, got {actual.tz!r}"
        if expected.unit != actual.unit:
            return False, f"timestamp unit mismatch: expected {expected}, got {actual}"
        return True, ""
    if pa.types.is_decimal(expected) and pa.types.is_decimal(actual):
        if expected.precision == actual.precision and expected.scale == actual.scale:
            return True, ""
        if allow_decimal_widening and actual.precision >= expected.precision and actual.scale >= expected.scale:
            return True, ""
        return False, f"decimal mismatch: expected {expected}, got {actual}"
    if allow_int_widening and pa.types.is_integer(expected) and pa.types.is_integer(actual):
        if expected.bit_width <= actual.bit_width and pa.types.is_signed_integer(expected) == pa.types.is_signed_integer(actual):
            return True, ""
    if pa.types.is_list(expected) and (pa.types.is_list(actual) or pa.types.is_large_list(actual)):
        return _types_compatible(
            expected.value_type,
            actual.value_type,
            allow_tz_utc_normalization=allow_tz_utc_normalization,
            allow_int_widening=allow_int_widening,
            allow_decimal_widening=allow_decimal_widening,
        )
    if pa.types.is_struct(expected) and pa.types.is_struct(actual):
        if expected.num_fields != actual.num_fields:
            return False, f"struct field count mismatch: expected {expected}, got {actual}"
        for idx in range(expected.num_fields):
            ef = expected.field(idx)
            af = actual.field(idx)
            if ef.name != af.name:
                return False, f"struct field name mismatch: expected {ef.name}, got {af.name}"
            ok, reason = _types_compatible(
                ef.type,
                af.type,
                allow_tz_utc_normalization=allow_tz_utc_normalization,
                allow_int_widening=allow_int_widening,
                allow_decimal_widening=allow_decimal_widening,
            )
            if not ok:
                return False, reason
        return True, ""
    return False, f"type mismatch: expected {expected}, got {actual}"


def compare_arrow_to_reference(
    actual_table: pa.Table,
    expected_schema: list[FieldContract],
    expected_multiset: Counter[tuple[Any, ...]],
    *,
    allow_tz_utc_normalization: bool = True,
    allow_int_widening: bool = False,
    allow_decimal_widening: bool = False,
) -> tuple[Verdict, str]:
    """Compare an observed Arrow table against a reference schema and canonical multiset."""
    expected_names = [f.name for f in expected_schema]
    actual_names = list(actual_table.column_names)
    if actual_names != expected_names:
        return (
            Verdict.INCORRECT,
            f"schema column names mismatch: expected {expected_names}, got {actual_names}",
        )
    for field_contract in expected_schema:
        actual_field = actual_table.schema.field(field_contract.name)
        ok, reason = _types_compatible(
            field_contract.arrow_type,
            actual_field.type,
            allow_tz_utc_normalization=allow_tz_utc_normalization,
            allow_int_widening=allow_int_widening,
            allow_decimal_widening=allow_decimal_widening,
        )
        if not ok:
            return Verdict.INCORRECT, f"column '{field_contract.name}' {reason}"

    actual_multiset = arrow_table_to_multiset(actual_table, expected_names)
    if actual_multiset != expected_multiset:
        missing = expected_multiset - actual_multiset
        extra = actual_multiset - expected_multiset
        exp_n = sum(expected_multiset.values())
        act_n = sum(actual_multiset.values())
        sample_missing = dict(next(iter(missing.keys()))) if missing else None
        sample_extra = dict(next(iter(extra.keys()))) if extra else None
        return (
            Verdict.INCORRECT,
            f"multiset mismatch (expected_rows={exp_n}, actual_rows={act_n}, "
            f"missing_sample={sample_missing!r}, extra_sample={sample_extra!r})",
        )
    return Verdict.VERIFIED_WITHIN_SCOPE, f"exact schema & multiset match ({sum(actual_multiset.values())} rows)"


def measure_execution(fn: Callable[[], T]) -> tuple[T, float, float, float, float]:
    """Run callable while capturing wall time, tracemalloc Python peak, and process RSS telemetry."""
    proc = psutil.Process(os.getpid())
    mem_before = proc.memory_info()
    rss_before = mem_before.rss
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    t0 = time.perf_counter()
    try:
        result = fn()
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, py_peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        mem_after = proc.memory_info()
    rss_delta_kib = max(0.0, (mem_after.rss - rss_before) / 1024.0)
    peak_wset_bytes = getattr(mem_after, "peak_wset", mem_after.rss)
    return (
        result,
        elapsed_ms,
        py_peak_bytes / 1024.0,
        rss_delta_kib,
        peak_wset_bytes / (1024.0 * 1024.0),
    )
