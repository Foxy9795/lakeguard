"""Unit tests for lakeguard.core.verdict and lakeguard.core.multiset."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal

import pyarrow as pa

from lakeguard.core.canonical import CanonicalMode
from lakeguard.core.multiset import (
    ComparisonPolicy,
    SortKey,
    TypedMultiset,
    compare_ordered_outputs,
    compare_outputs,
)
from lakeguard.core.types import (
    DecimalType,
    FieldSpec,
    FloatType,
    IntType,
    MapType,
    SchemaSpec,
    StringType,
    TimestampType,
)
from lakeguard.core.verdict import (
    EpistemicReport,
    ExecutionMetrics,
    NaNPolicy,
    ScopeDescriptor,
    Verdict,
    aggregate_verdicts,
)


def test_verdict_lattice_and_epistemic_report() -> None:
    assert aggregate_verdicts([]) is Verdict.INCONCLUSIVE
    assert aggregate_verdicts([Verdict.VERIFIED_WITHIN_SCOPE]) is Verdict.VERIFIED_WITHIN_SCOPE
    assert aggregate_verdicts([Verdict.VERIFIED_WITHIN_SCOPE, Verdict.INCONCLUSIVE]) is Verdict.INCONCLUSIVE
    assert aggregate_verdicts([Verdict.INCONCLUSIVE, Verdict.UNSUPPORTED]) is Verdict.UNSUPPORTED
    assert aggregate_verdicts([Verdict.UNSUPPORTED, Verdict.INCORRECT]) is Verdict.INCORRECT

    rep = EpistemicReport(
        verdict=Verdict.VERIFIED_WITHIN_SCOPE,
        scope=ScopeDescriptor(format_name="iceberg", format_version=2, snapshot_id=1),
        assumptions=("SHA-256 collision resistance",),
        detail="ok",
        metrics=ExecutionMetrics(elapsed_ms=1.5, rows_compared=10),
    )
    assert rep.is_verified()


def test_typed_multiset_external_sort_spilling() -> None:
    schema = SchemaSpec(fields=(FieldSpec(1, "id", IntType(64)), FieldSpec(2, "txt", StringType())))
    rows = [{"id": i % 20, "txt": f"payload-{i % 20:04d}"} for i in range(120)]
    ms1 = TypedMultiset.from_rows(schema, rows, in_memory_sort_limit_bytes=256)
    ms2 = TypedMultiset.from_rows(schema, list(reversed(rows)), in_memory_sort_limit_bytes=256)
    assert ms1.used_external_sort
    assert ms2.used_external_sort
    assert ms1.total_rows == 120
    assert ms1 == ms2
    assert ms1.sorted_stream_digest() == ms2.sorted_stream_digest()
    assert ms1.additive_bag_hash() == ms2.additive_bag_hash()

    ms3 = TypedMultiset.from_rows(schema, rows[:-1], in_memory_sort_limit_bytes=256)
    eq, m_b, e_b, ex_1, ex_3 = ms1.diff(ms3)
    assert not eq
    assert ex_1 == 1 and ex_3 == 0 and m_b is not None and e_b is None
    ms1.close()
    ms2.close()
    ms3.close()


def test_compare_outputs_strict_types_and_policies() -> None:
    # Default policy rejects int32 vs int64 and decimal(10,2) vs decimal(12,2)
    exp_sch = SchemaSpec(
        fields=(
            FieldSpec(1, "id", IntType(32)),
            FieldSpec(2, "amt", DecimalType(10, 2)),
            FieldSpec(3, "ts", TimestampType("us", tz="UTC")),
        )
    )
    dt = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    exp_rows = [{"id": 1, "amt": Decimal("12.34"), "ts": dt}]

    act_widened = pa.table(
        {
            "id": pa.array([1], type=pa.int64()),
            "amt": pa.array([Decimal("12.34")], type=pa.decimal128(12, 2)),
            "ts": pa.array([dt], type=pa.timestamp("us", tz="Etc/UTC")),
        }
    )
    res_strict = compare_outputs(act_widened, exp_sch, exp_rows)
    assert res_strict.verdict is Verdict.INCORRECT

    res_widen = compare_outputs(
        act_widened,
        exp_sch,
        exp_rows,
        policy=ComparisonPolicy(allow_int_widening=True, allow_decimal_widening=True),
    )
    assert res_widen.verdict is Verdict.VERIFIED_WITHIN_SCOPE

    # Named non-UTC timezone must remain strict even when utc alias is allowed
    act_ny = pa.table(
        {
            "id": pa.array([1], type=pa.int32()),
            "amt": pa.array([Decimal("12.34")], type=pa.decimal128(10, 2)),
            "ts": pa.array([dt], type=pa.timestamp("us", tz="America/New_York")),
        }
    )
    assert compare_outputs(act_ny, exp_sch, exp_rows).verdict is Verdict.INCORRECT

    # Duplicate map keys in actual output -> INCORRECT spec violation
    m_sch = SchemaSpec(fields=(FieldSpec(1, "m", MapType(FieldSpec(2, "k", StringType(), False), FieldSpec(3, "v", IntType(64)))),))
    bad_map_tbl = pa.table({"m": pa.array([[("a", 1), ("a", 2)]], type=pa.map_(pa.string(), pa.int64()))})
    res_map = compare_outputs(bad_map_tbl, m_sch, [{"m": [("a", 1)]}])
    assert res_map.verdict is Verdict.INCORRECT
    assert res_map.witness is not None and res_map.witness["kind"] == "spec_violation"


def test_compare_ordered_outputs_ties_signed_zero_and_limit() -> None:
    schema = SchemaSpec(fields=(FieldSpec(1, "k", FloatType(64)), FieldSpec(2, "tag", StringType())))
    rows_exp = [
        {"k": -0.0, "tag": "neg_z"},
        {"k": +0.0, "tag": "pos_z"},
        {"k": 1.5, "tag": "one"},
        {"k": float("nan"), "tag": "nan_v"},
        {"k": None, "tag": "null_v"},
    ]

    # In RELATIONAL_SQL, -0.0 and +0.0 are in the same tie block so swapped tags verify
    act_swapped_zeros = pa.table(
        {
            "k": pa.array([0.0, -0.0, 1.5, float("nan"), None], type=pa.float64()),
            "tag": pa.array(["pos_z", "neg_z", "one", "nan_v", "null_v"], type=pa.string()),
        }
    )
    res_rel = compare_ordered_outputs(
        act_swapped_zeros,
        schema,
        rows_exp,
        [SortKey("k", ascending=True, nulls_first=False)],
        nan_policy=NaNPolicy.TOTAL_ORDER,
        canonical_mode=CanonicalMode.RELATIONAL_SQL,
    )
    assert res_rel.verdict is Verdict.VERIFIED_WITHIN_SCOPE

    # In BIT_STRICT, -0.0 < +0.0 so putting +0.0 before -0.0 is INCORRECT!
    res_bit = compare_ordered_outputs(
        act_swapped_zeros,
        schema,
        rows_exp,
        [SortKey("k", ascending=True, nulls_first=False)],
        nan_policy=NaNPolicy.TOTAL_ORDER,
        canonical_mode=CanonicalMode.BIT_STRICT,
    )
    assert res_bit.verdict is Verdict.INCORRECT

    # LIMIT with ties -> UNSUPPORTED; LIMIT with unique sort key -> VERIFIED
    res_limit_tie = compare_ordered_outputs(
        pa.table({"k": [0.0, 0.0], "tag": ["a", "b"]}),
        schema,
        [{"k": 0.0, "tag": "a"}, {"k": 0.0, "tag": "b"}, {"k": 1.0, "tag": "c"}],
        [SortKey("k", ascending=True)],
        limit=2,
    )
    assert res_limit_tie.verdict is Verdict.UNSUPPORTED

    res_limit_uniq = compare_ordered_outputs(
        pa.table({"k": [1.0, 2.0], "tag": ["a", "b"]}),
        schema,
        [{"k": 1.0, "tag": "a"}, {"k": 2.0, "tag": "b"}, {"k": 3.0, "tag": "c"}],
        [SortKey("k", ascending=True)],
        limit=2,
    )
    assert res_limit_uniq.verdict is Verdict.VERIFIED_WITHIN_SCOPE
