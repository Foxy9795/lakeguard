"""Exact typed multiset representation, external merge-sort fallback, and ordered/unordered comparators."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import heapq
import math
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Any, Iterator, Sequence

import pyarrow as pa

from lakeguard.core.canonical import (
    CanonicalMode,
    ExactTime,
    ExactTimestampNTZ,
    ExactTimestampTZ,
    SpecViolationError,
    arrow_column_to_python,
    canonical_encode,
    canonicalize_row,
    canonicalize_value,
)
from lakeguard.core.types import (
    BinaryType,
    BoolType,
    DateType,
    DecimalType,
    FloatType,
    IntType,
    LogicalType,
    SchemaSpec,
    StringType,
    TimestampType,
    TimeType,
    UuidType,
    arrow_schema_to_schema_spec,
    types_compatible,
)
from lakeguard.core.verdict import NaNPolicy, Verdict

_DEFAULT_SORT_LIMIT_BYTES = 32 * 1024 * 1024  # 32 MiB bounded in-memory threshold
_RUN_MAGIC = b"LGMS1"


def _write_run_file(path: Path, counts: Counter[bytes]) -> None:
    items = sorted(counts.items(), key=lambda kv: kv[0])
    with path.open("wb") as fh:
        fh.write(_RUN_MAGIC)
        for key, cnt in items:
            fh.write(struct.pack(">IQ", len(key), cnt))
            fh.write(key)


def _iter_run_file(path: Path) -> Iterator[tuple[bytes, int]]:
    with path.open("rb") as fh:
        magic = fh.read(len(_RUN_MAGIC))
        if magic != _RUN_MAGIC:
            raise ValueError(f"Invalid multiset run file header in {path}")
        while True:
            hdr = fh.read(12)
            if not hdr:
                break
            if len(hdr) != 12:
                raise ValueError(f"Truncated run entry header in {path}")
            key_len, cnt = struct.unpack(">IQ", hdr)
            key = fh.read(key_len)
            if len(key) != key_len:
                raise ValueError(f"Truncated run entry key in {path}")
            yield key, cnt


class TypedMultiset:
    """Exact typed multiset supporting both in-memory Counter and disk-backed external merge-sort."""

    def __init__(
        self,
        schema: SchemaSpec,
        *,
        mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
        in_memory_sort_limit_bytes: int = _DEFAULT_SORT_LIMIT_BYTES,
    ) -> None:
        self.schema = schema
        self.mode = mode
        self.in_memory_sort_limit_bytes = max(256, int(in_memory_sort_limit_bytes))
        self._counts: Counter[bytes] = Counter()
        self._in_mem_bytes: int = 0
        self._total_rows: int = 0
        self._run_files: list[Path] = []
        self._spill_dir: Path | None = None
        self._used_external_sort: bool = False

    @property
    def total_rows(self) -> int:
        return self._total_rows

    @property
    def used_external_sort(self) -> bool:
        return self._used_external_sort

    def _spill_current_buffer(self) -> None:
        if not self._counts:
            return
        if self._spill_dir is None:
            self._spill_dir = Path(tempfile.mkdtemp(prefix="lakeguard_ms_"))
        run_path = self._spill_dir / f"run_{len(self._run_files):05d}.bin"
        _write_run_file(run_path, self._counts)
        self._run_files.append(run_path)
        self._counts.clear()
        self._in_mem_bytes = 0
        self._used_external_sort = True

    def add_encoded(self, key: bytes, count: int = 1) -> None:
        if count <= 0:
            return
        is_new = key not in self._counts
        self._counts[key] += count
        self._total_rows += count
        if is_new:
            self._in_mem_bytes += len(key) + 64
        if self._in_mem_bytes > self.in_memory_sort_limit_bytes:
            self._spill_current_buffer()

    def add_row(self, row: dict[str, Any] | tuple[Any, ...] | list[Any], count: int = 1) -> None:
        encoded = canonicalize_row(row, self.schema, self.mode)
        self.add_encoded(encoded, count=count)

    @classmethod
    def from_rows(
        cls,
        schema: SchemaSpec,
        rows: Sequence[dict[str, Any] | tuple[Any, ...] | list[Any]],
        *,
        mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
        in_memory_sort_limit_bytes: int = _DEFAULT_SORT_LIMIT_BYTES,
    ) -> TypedMultiset:
        ms = cls(schema, mode=mode, in_memory_sort_limit_bytes=in_memory_sort_limit_bytes)
        for row in rows:
            ms.add_row(row)
        return ms

    @classmethod
    def from_arrow_table(
        cls,
        table: pa.Table,
        schema: SchemaSpec | None = None,
        *,
        mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
        in_memory_sort_limit_bytes: int = _DEFAULT_SORT_LIMIT_BYTES,
    ) -> TypedMultiset:
        target_schema = schema if schema is not None else arrow_schema_to_schema_spec(table.schema)
        ms = cls(target_schema, mode=mode, in_memory_sort_limit_bytes=in_memory_sort_limit_bytes)
        if table.num_rows == 0:
            return ms
        col_lists = [
            arrow_column_to_python(table.column(f.name), f.logical_type)
            for f in target_schema.fields
        ]
        n = table.num_rows
        for i in range(n):
            row_tuple = tuple(col_lists[c][i] for c in range(len(target_schema.fields)))
            ms.add_row(row_tuple)
        return ms

    def iter_sorted_counts(self) -> Iterator[tuple[bytes, int]]:
        if not self._run_files:
            yield from sorted(self._counts.items(), key=lambda kv: kv[0])
            return
        if self._counts:
            self._spill_current_buffer()
        iterators = [_iter_run_file(p) for p in self._run_files]
        merged = heapq.merge(*iterators, key=lambda kv: kv[0])
        current_key: bytes | None = None
        current_cnt = 0
        for key, cnt in merged:
            if current_key is None:
                current_key = key
                current_cnt = cnt
            elif key == current_key:
                current_cnt += cnt
            else:
                yield current_key, current_cnt
                current_key = key
                current_cnt = cnt
        if current_key is not None:
            yield current_key, current_cnt

    def additive_bag_hash(self) -> int:
        """256-bit modular additive bag hash (fast mismatch pre-filter per §4.5)."""
        import hashlib

        mod = 1 << 256
        acc = 0
        for key, cnt in self.iter_sorted_counts():
            h = int.from_bytes(hashlib.sha256(key).digest(), "big")
            acc = (acc + cnt * h) % mod
        return acc

    def sorted_stream_digest(self) -> str:
        """Collision-resistant streaming SHA-256 over canonical sorted (row, multiplicity) pairs."""
        import hashlib

        h = hashlib.sha256()
        h.update(struct.pack(">I", len(self.schema.fields)))
        for f in self.schema.fields:
            nb = f.name.encode("utf-8")
            h.update(struct.pack(">I", len(nb)) + nb)
        for key, cnt in self.iter_sorted_counts():
            h.update(struct.pack(">IQ", len(key), cnt))
            h.update(key)
        return h.hexdigest()

    def diff(self, other: TypedMultiset) -> tuple[bool, bytes | None, bytes | None, int, int]:
        """Exact lockstep merge comparison (zero cryptographic hash assumption).

        Returns `(equal, first_only_self, first_only_other, excess_self_rows, excess_other_rows)`.
        """
        it_a = self.iter_sorted_counts()
        it_b = other.iter_sorted_counts()
        sentinel = object()
        item_a = next(it_a, sentinel)
        item_b = next(it_b, sentinel)

        first_only_a: bytes | None = None
        first_only_b: bytes | None = None
        excess_a = 0
        excess_b = 0

        while item_a is not sentinel and item_b is not sentinel:
            ka, ca = item_a  # type: ignore[misc]
            kb, cb = item_b  # type: ignore[misc]
            if ka == kb:
                if ca > cb:
                    excess_a += ca - cb
                    if first_only_a is None:
                        first_only_a = ka
                elif cb > ca:
                    excess_b += cb - ca
                    if first_only_b is None:
                        first_only_b = kb
                item_a = next(it_a, sentinel)
                item_b = next(it_b, sentinel)
            elif ka < kb:
                excess_a += ca
                if first_only_a is None:
                    first_only_a = ka
                item_a = next(it_a, sentinel)
            else:
                excess_b += cb
                if first_only_b is None:
                    first_only_b = kb
                item_b = next(it_b, sentinel)

        while item_a is not sentinel:
            ka, ca = item_a  # type: ignore[misc]
            excess_a += ca
            if first_only_a is None:
                first_only_a = ka
            item_a = next(it_a, sentinel)

        while item_b is not sentinel:
            kb, cb = item_b  # type: ignore[misc]
            excess_b += cb
            if first_only_b is None:
                first_only_b = kb
            item_b = next(it_b, sentinel)

        return (excess_a == 0 and excess_b == 0), first_only_a, first_only_b, excess_a, excess_b

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TypedMultiset):
            return False
        if self.schema != other.schema or self.mode != other.mode:
            return False
        eq, _, _, _, _ = self.diff(other)
        return eq

    def close(self) -> None:
        spill_dir = getattr(self, "_spill_dir", None)
        if spill_dir is not None and spill_dir.exists():
            shutil.rmtree(spill_dir, ignore_errors=True)
            self._spill_dir = None
        run_files = getattr(self, "_run_files", None)
        if run_files is not None:
            run_files.clear()

    def __del__(self) -> None:
        self.close()


def arrow_table_to_multiset(
    table: pa.Table,
    schema: SchemaSpec | None = None,
    *,
    mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
    in_memory_sort_limit_bytes: int = _DEFAULT_SORT_LIMIT_BYTES,
) -> TypedMultiset:
    """Convert a PyArrow Table into a TypedMultiset."""
    return TypedMultiset.from_arrow_table(
        table,
        schema=schema,
        mode=mode,
        in_memory_sort_limit_bytes=in_memory_sort_limit_bytes,
    )


@dataclass(frozen=True, slots=True)
class ComparisonPolicy:
    """Explicit comparison & tolerance policy governing typed multiset checks."""

    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754
    allow_iceberg_timestamptz_utc_alias: bool = True
    allow_int_widening: bool = False
    allow_decimal_widening: bool = False
    allow_float_widening: bool = False
    in_memory_sort_limit_bytes: int = _DEFAULT_SORT_LIMIT_BYTES
    max_rows_budget: int | None = None


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Structured outcome of comparing actual engine output against expected reference output."""

    verdict: Verdict
    detail: str
    witness: dict[str, Any] | None = None
    expected_rows: int = 0
    actual_rows: int = 0
    used_external_sort: bool = False


@dataclass(frozen=True, slots=True)
class SortKey:
    """Explicit ORDER BY specification per sort column."""

    column: str
    ascending: bool = True
    nulls_first: bool | None = None

    def effective_nulls_first(self) -> bool:
        if self.nulls_first is not None:
            return self.nulls_first
        # SQL standard default: ASC -> NULLS LAST, DESC -> NULLS FIRST
        return not self.ascending


def _check_schema_compatibility(
    actual_table: pa.Table,
    expected_schema: SchemaSpec,
    policy: ComparisonPolicy,
) -> tuple[Verdict, str, SchemaSpec | None]:
    if expected_schema.has_unsupported():
        return (
            Verdict.UNSUPPORTED,
            f"expected schema contains unsupported types: {expected_schema.unsupported_fields()}",
            None,
        )

    actual_spec = arrow_schema_to_schema_spec(actual_table.schema, schema_id=expected_schema.schema_id)
    if actual_spec.has_unsupported():
        return (
            Verdict.UNSUPPORTED,
            f"actual output contains unsupported types: {actual_spec.unsupported_fields()}",
            None,
        )

    exp_names = list(expected_schema.names)
    act_names = list(actual_table.column_names)
    if act_names != exp_names:
        return (
            Verdict.INCORRECT,
            f"schema column names mismatch: expected {exp_names}, got {act_names}",
            None,
        )

    for ef, af in zip(expected_schema.fields, actual_spec.fields):
        ok, reason = types_compatible(
            ef.logical_type,
            af.logical_type,
            allow_iceberg_timestamptz_utc_alias=policy.allow_iceberg_timestamptz_utc_alias,
            allow_int_widening=policy.allow_int_widening,
            allow_decimal_widening=policy.allow_decimal_widening,
            allow_float_widening=policy.allow_float_widening,
        )
        if not ok:
            return (
                Verdict.INCORRECT,
                f"column {ef.name!r} {reason}",
                None,
            )
    return Verdict.VERIFIED_WITHIN_SCOPE, "", actual_spec


def _normalize_row_to_actual_schema(
    row: dict[str, Any] | tuple[Any, ...] | list[Any],
    expected_schema: SchemaSpec,
    actual_schema: SchemaSpec,
) -> tuple[Any, ...]:
    vals = [row.get(f.name) for f in expected_schema.fields] if isinstance(row, dict) else list(row)
    out: list[Any] = []
    for v, ef, af in zip(vals, expected_schema.fields, actual_schema.fields):
        if v is None or ef.logical_type == af.logical_type:
            out.append(v)
        elif isinstance(ef.logical_type, FloatType) and isinstance(af.logical_type, FloatType):
            out.append(float(v))
        elif isinstance(ef.logical_type, DecimalType) and isinstance(af.logical_type, DecimalType):
            out.append(v if isinstance(v, Decimal) else Decimal(v))
        else:
            out.append(v)
    return tuple(out)


def compare_outputs(
    actual_table: pa.Table,
    expected_schema: SchemaSpec,
    expected_rows: TypedMultiset | Sequence[dict[str, Any] | tuple[Any, ...] | list[Any]],
    *,
    policy: ComparisonPolicy | None = None,
) -> ComparisonResult:
    """Compare an actual Arrow table against expected schema and exact typed multiset."""
    pol = policy or ComparisonPolicy()
    if pol.max_rows_budget is not None and actual_table.num_rows > pol.max_rows_budget:
        return ComparisonResult(
            verdict=Verdict.INCONCLUSIVE,
            detail=f"actual row count {actual_table.num_rows} exceeds max_rows_budget {pol.max_rows_budget}",
            actual_rows=actual_table.num_rows,
        )

    v_sch, sch_detail, actual_spec = _check_schema_compatibility(actual_table, expected_schema, pol)
    if v_sch is not Verdict.VERIFIED_WITHIN_SCOPE or actual_spec is None:
        return ComparisonResult(
            verdict=v_sch,
            detail=sch_detail,
            witness={"kind": "schema_mismatch", "detail": sch_detail} if v_sch is Verdict.INCORRECT else None,
            actual_rows=actual_table.num_rows,
        )

    needs_widening_reencode = actual_spec != expected_schema
    try:
        if isinstance(expected_rows, TypedMultiset):
            exp_ms = expected_rows
            owns_exp = False
            if pol.max_rows_budget is not None and exp_ms.total_rows > pol.max_rows_budget:
                return ComparisonResult(
                    verdict=Verdict.INCONCLUSIVE,
                    detail=f"expected row count {exp_ms.total_rows} exceeds max_rows_budget {pol.max_rows_budget}",
                    expected_rows=exp_ms.total_rows,
                    actual_rows=actual_table.num_rows,
                )
        else:
            if pol.max_rows_budget is not None and len(expected_rows) > pol.max_rows_budget:
                return ComparisonResult(
                    verdict=Verdict.INCONCLUSIVE,
                    detail=f"expected row count {len(expected_rows)} exceeds max_rows_budget {pol.max_rows_budget}",
                    expected_rows=len(expected_rows),
                    actual_rows=actual_table.num_rows,
                )
            owns_exp = True
            target_exp_schema = actual_spec if needs_widening_reencode else expected_schema
            norm_rows = (
                [_normalize_row_to_actual_schema(r, expected_schema, actual_spec) for r in expected_rows]
                if needs_widening_reencode
                else expected_rows
            )
            exp_ms = TypedMultiset.from_rows(
                target_exp_schema,
                norm_rows,
                mode=pol.canonical_mode,
                in_memory_sort_limit_bytes=pol.in_memory_sort_limit_bytes,
            )

        parse_schema = expected_schema if not needs_widening_reencode else actual_spec
        act_ms = TypedMultiset.from_arrow_table(
            actual_table,
            schema=parse_schema,
            mode=pol.canonical_mode,
            in_memory_sort_limit_bytes=pol.in_memory_sort_limit_bytes,
        )
    except SpecViolationError as exc:
        return ComparisonResult(
            verdict=Verdict.INCORRECT,
            detail=f"specification violation in output: {exc}",
            witness={"kind": "spec_violation", "code": exc.code, "witness": exc.witness},
            actual_rows=actual_table.num_rows,
        )

    try:
        # Note: if `expected_rows` was already a TypedMultiset built on `expected_schema`, and
        # `actual_spec` only differed by UTC alias (`UTC` vs `Etc/UTC`), canonical_encode is identical!
        # Only widened int/decimal bit-widths change canonical_encode tags; handle that explicitly.
        if isinstance(expected_rows, TypedMultiset) and needs_widening_reencode and (
            pol.allow_int_widening or pol.allow_decimal_widening or pol.allow_float_widening
        ):
            # Re-check compatibility on exact schema if caller passed pre-built TypedMultiset under widening
            for ef, af in zip(expected_schema.fields, actual_spec.fields):
                if ef.logical_type != af.logical_type and not (
                    isinstance(ef.logical_type, TimestampType) and isinstance(af.logical_type, TimestampType)
                ):
                    return ComparisonResult(
                        verdict=Verdict.INCONCLUSIVE,
                        detail="cannot compare pre-built TypedMultiset across widened types without row re-encoding",
                        expected_rows=exp_ms.total_rows,
                        actual_rows=act_ms.total_rows,
                    )

        eq, missing_b, extra_b, excess_exp, excess_act = exp_ms.diff(act_ms)
        used_ext = exp_ms.used_external_sort or act_ms.used_external_sort
        if eq:
            return ComparisonResult(
                verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                detail=f"exact schema & multiset match ({act_ms.total_rows} rows)",
                expected_rows=exp_ms.total_rows,
                actual_rows=act_ms.total_rows,
                used_external_sort=used_ext,
            )
        return ComparisonResult(
            verdict=Verdict.INCORRECT,
            detail=(
                f"multiset mismatch (expected_rows={exp_ms.total_rows}, actual_rows={act_ms.total_rows}, "
                f"missing_rows={excess_exp}, extra_rows={excess_act})"
            ),
            witness={
                "kind": "multiset_mismatch",
                "expected_rows": exp_ms.total_rows,
                "actual_rows": act_ms.total_rows,
                "missing_rows": excess_exp,
                "extra_rows": excess_act,
                "missing_sample_hex": missing_b.hex()[:128] if missing_b is not None else None,
                "extra_sample_hex": extra_b.hex()[:128] if extra_b is not None else None,
            },
            expected_rows=exp_ms.total_rows,
            actual_rows=act_ms.total_rows,
            used_external_sort=used_ext,
        )
    finally:
        act_ms.close()
        if owns_exp:
            exp_ms.close()


def _sort_component_key(
    val: Any,
    logical_type: LogicalType,
    key_spec: SortKey,
    nan_policy: NaNPolicy,
    canonical_mode: CanonicalMode,
) -> tuple[Any, ...]:
    """Build a total Python comparison tuple respecting ASC/DESC, NULLS FIRST/LAST, NaN, and -0.0."""
    nulls_first = key_spec.effective_nulls_first()
    if val is None:
        return (0 if nulls_first else 2, 0)

    # Non-null bucket is 1; flip value order inside bucket if DESC
    sign = 1 if key_spec.ascending else -1

    if isinstance(logical_type, FloatType):
        f = float(val)
        if math.isnan(f):
            # In TOTAL_ORDER (and Postgres/DuckDB SQL ORDER BY), NaN is the maximum non-null value.
            # Under IEEE_754 SQL semantics, NaN also typically sorts after +Inf; if negative NaN
            # is distinguished under BIT_STRICT, preserve sign bit.
            is_neg_nan = math.copysign(1.0, f) < 0 and canonical_mode is CanonicalMode.BIT_STRICT and nan_policy is NaNPolicy.TOTAL_ORDER
            rank = -4 if is_neg_nan else 4
            return (1, rank * sign, 0.0)
        if math.isinf(f):
            rank = -3 if f < 0 else 3
            return (1, rank * sign, 0.0)
        if f == 0.0:
            if canonical_mode is CanonicalMode.BIT_STRICT:
                is_neg_zero = math.copysign(1.0, f) < 0
                rank = -1 if is_neg_zero else 1
                return (1, 0, rank * sign)
            return (1, 0, 0)
        return (1, 0, f * sign)

    if isinstance(logical_type, IntType) or isinstance(logical_type, BoolType):
        return (1, int(val) * sign)

    if isinstance(logical_type, DecimalType):
        _, _, _, unscaled = canonicalize_value(val, logical_type, canonical_mode)
        return (1, unscaled * sign)

    if isinstance(logical_type, DateType):
        _, days = canonicalize_value(val, logical_type, canonical_mode)
        return (1, days * sign)

    if isinstance(logical_type, TimeType):
        _, _, total_ns = canonicalize_value(val, logical_type, canonical_mode)
        return (1, total_ns * sign)

    if isinstance(logical_type, TimestampType):
        if logical_type.is_tz:
            _, sec, ns, _ = canonicalize_value(val, logical_type, canonical_mode)
            return (1, sec * sign, ns * sign)
        _, y, m, d, hh, mm, ss, ns, _ = canonicalize_value(val, logical_type, canonical_mode)
        return (1, y * sign, m * sign, d * sign, hh * sign, mm * sign, ss * sign, ns * sign)

    if isinstance(logical_type, (StringType, BinaryType, UuidType)):
        canon_b = canonical_encode(val, logical_type, canonical_mode)
        if key_spec.ascending:
            return (1, canon_b)
        # Invert byte ordering cleanly for DESC string/binary comparisons
        inv = bytes(255 - b for b in canon_b) + b"\xff"
        return (1, inv)

    raise SpecViolationError("UNSUPPORTED_SORT_KEY_TYPE", f"Cannot sort on {logical_type}")


def _extract_row_sort_tuple(
    row: tuple[Any, ...],
    schema: SchemaSpec,
    sort_keys: Sequence[SortKey],
    col_indices: dict[str, int],
    nan_policy: NaNPolicy,
    canonical_mode: CanonicalMode,
) -> tuple[tuple[Any, ...], ...]:
    parts: list[tuple[Any, ...]] = []
    for sk in sort_keys:
        idx = col_indices[sk.column]
        ftype = schema.fields[idx].logical_type
        parts.append(_sort_component_key(row[idx], ftype, sk, nan_policy, canonical_mode))
    return tuple(parts)


def compare_ordered_outputs(
    actual_table: pa.Table,
    expected_schema: SchemaSpec,
    expected_ordered_rows: Sequence[dict[str, Any] | tuple[Any, ...] | list[Any]],
    sort_keys: Sequence[SortKey],
    *,
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
    limit: int | None = None,
    offset: int = 0,
    policy: ComparisonPolicy | None = None,
) -> ComparisonResult:
    """Compare ordered engine output against expected rows under Definition 2 (tie blocks + LIMIT rule)."""
    pol = policy or ComparisonPolicy(canonical_mode=canonical_mode, nan_policy=nan_policy)

    if not sort_keys:
        return ComparisonResult(
            verdict=Verdict.UNSUPPORTED,
            detail="compare_ordered_outputs requires at least one SortKey",
        )

    v_sch, sch_detail, actual_spec = _check_schema_compatibility(actual_table, expected_schema, pol)
    if v_sch is not Verdict.VERIFIED_WITHIN_SCOPE or actual_spec is None:
        return ComparisonResult(
            verdict=v_sch,
            detail=sch_detail,
            witness={"kind": "schema_mismatch", "detail": sch_detail} if v_sch is Verdict.INCORRECT else None,
            actual_rows=actual_table.num_rows,
        )

    col_indices = {f.name: i for i, f in enumerate(expected_schema.fields)}
    for sk in sort_keys:
        if sk.column not in col_indices:
            return ComparisonResult(
                verdict=Verdict.UNSUPPORTED,
                detail=f"sort key column {sk.column!r} not present in projected output schema",
            )

    try:
        exp_tuples: list[tuple[Any, ...]] = []
        for row in expected_ordered_rows:
            if isinstance(row, dict):
                exp_tuples.append(tuple(row.get(f.name) for f in expected_schema.fields))
            else:
                exp_tuples.append(tuple(row))

        exp_keys = [
            _extract_row_sort_tuple(r, expected_schema, sort_keys, col_indices, nan_policy, canonical_mode)
            for r in exp_tuples
        ]

        # Enforce LIMIT / OFFSET tie-free / boundary rule
        if limit is not None or offset > 0:
            has_ties = len(set(exp_keys)) < len(exp_keys)
            end = (offset + limit) if limit is not None else len(exp_keys)
            boundary_tie = False
            if offset > 0 and offset < len(exp_keys) and exp_keys[offset - 1] == exp_keys[offset]:
                boundary_tie = True
            if limit is not None and end > 0 and end < len(exp_keys) and exp_keys[end - 1] == exp_keys[end]:
                boundary_tie = True
            if boundary_tie or has_ties:
                return ComparisonResult(
                    verdict=Verdict.UNSUPPORTED,
                    detail="LIMIT/OFFSET without a unique tie-free sort key (or tie spanning boundary) is non-deterministic",
                    witness={"kind": "non_deterministic_limit", "boundary_tie": boundary_tie, "has_ties": has_ties},
                    expected_rows=len(exp_tuples),
                    actual_rows=actual_table.num_rows,
                )
            if len(exp_tuples) > end or offset > 0:
                exp_tuples = exp_tuples[offset:end]
                exp_keys = exp_keys[offset:end]

        act_cols = [
            arrow_column_to_python(actual_table.column(f.name), f.logical_type)
            for f in expected_schema.fields
        ]
        act_tuples = [
            tuple(act_cols[c][i] for c in range(len(expected_schema.fields)))
            for i in range(actual_table.num_rows)
        ]
        act_keys = [
            _extract_row_sort_tuple(r, expected_schema, sort_keys, col_indices, nan_policy, canonical_mode)
            for r in act_tuples
        ]

        # Canonicalize rows up front to validate SpecViolationError (e.g. MAP duplicate keys)
        exp_canon = [canonicalize_row(r, expected_schema, canonical_mode) for r in exp_tuples]
        act_canon = [canonicalize_row(r, expected_schema, canonical_mode) for r in act_tuples]
    except SpecViolationError as exc:
        return ComparisonResult(
            verdict=Verdict.INCORRECT,
            detail=f"specification violation in ordered comparison: {exc}",
            witness={"kind": "spec_violation", "code": exc.code, "witness": exc.witness},
            actual_rows=actual_table.num_rows,
        )

    if len(act_tuples) != len(exp_tuples):
        return ComparisonResult(
            verdict=Verdict.INCORRECT,
            detail=f"ordered row count mismatch: expected {len(exp_tuples)}, got {len(act_tuples)}",
            witness={"kind": "row_count_mismatch", "expected": len(exp_tuples), "actual": len(act_tuples)},
            expected_rows=len(exp_tuples),
            actual_rows=len(act_tuples),
        )

    # Check sort-key monotonicity on actual output
    for i in range(1, len(act_keys)):
        if act_keys[i - 1] > act_keys[i]:
            return ComparisonResult(
                verdict=Verdict.INCORRECT,
                detail=f"actual output is not monotonically sorted at row {i}",
                witness={"kind": "sort_order_violation", "row_index": i},
                expected_rows=len(exp_tuples),
                actual_rows=len(act_tuples),
            )

    # Sort expected rows canonically by exp_keys so tie blocks align even if input wasn't pre-sorted
    paired_exp = sorted(zip(exp_keys, exp_canon), key=lambda item: item[0])
    sorted_exp_keys = [p[0] for p in paired_exp]
    sorted_exp_canon = [p[1] for p in paired_exp]

    if act_keys != sorted_exp_keys:
        for idx, (ak, ek) in enumerate(zip(act_keys, sorted_exp_keys)):
            if ak != ek:
                return ComparisonResult(
                    verdict=Verdict.INCORRECT,
                    detail=f"sort key sequence mismatch at position {idx}",
                    witness={"kind": "sort_key_mismatch", "position": idx, "actual_key": repr(ak), "expected_key": repr(ek)},
                    expected_rows=len(exp_tuples),
                    actual_rows=len(act_tuples),
                )

    # Check exact multiset equality within each maximal contiguous tie-equivalence block
    n = len(act_keys)
    start = 0
    while start < n:
        end_blk = start + 1
        while end_blk < n and act_keys[end_blk] == act_keys[start]:
            end_blk += 1
        blk_act = Counter(act_canon[start:end_blk])
        blk_exp = Counter(sorted_exp_canon[start:end_blk])
        if blk_act != blk_exp:
            return ComparisonResult(
                verdict=Verdict.INCORRECT,
                detail=f"tie-block multiset mismatch in rows [{start}, {end_blk})",
                witness={"kind": "tie_block_mismatch", "start": start, "end": end_blk},
                expected_rows=len(exp_tuples),
                actual_rows=len(act_tuples),
            )
        start = end_blk

    return ComparisonResult(
        verdict=Verdict.VERIFIED_WITHIN_SCOPE,
        detail=f"exact ordered schema & tie-block multiset match ({n} rows)",
        expected_rows=n,
        actual_rows=n,
    )
