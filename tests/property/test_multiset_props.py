"""Property-based tests for canonical encoding, multiset invariance, and verdict lattice."""

from __future__ import annotations

import random

from hypothesis import given, settings
import hypothesis.strategies as st
import pyarrow as pa

from lakeguard.core.canonical import CanonicalMode, canonical_encode
from lakeguard.core.multiset import TypedMultiset, compare_outputs
from lakeguard.core.types import BoolType, FieldSpec, FloatType, IntType, SchemaSpec, StringType, TimestampType
from lakeguard.core.verdict import Verdict, aggregate_verdicts


@given(
    rows=st.lists(
        st.tuples(
            st.integers(min_value=-100_000, max_value=100_000),
            st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True, width=64)),
            st.one_of(st.none(), st.text(max_size=16)),
        ),
        min_size=0,
        max_size=40,
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=40, deadline=None)
def test_prop_multiset_permutation_and_external_sort_equivalence(
    rows: list[tuple[int, float | None, str | None]],
    seed: int,
) -> None:
    schema = SchemaSpec(
        fields=(
            FieldSpec(1, "a", IntType(64)),
            FieldSpec(2, "b", FloatType(64)),
            FieldSpec(3, "c", StringType()),
        )
    )
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)

    tbl = pa.table(
        {
            "a": pa.array([r[0] for r in shuffled], type=pa.int64()),
            "b": pa.array([r[1] for r in shuffled], type=pa.float64()),
            "c": pa.array([r[2] for r in shuffled], type=pa.string()),
        }
    )
    ms_mem = TypedMultiset.from_rows(schema, rows, in_memory_sort_limit_bytes=1024 * 1024)
    ms_ext = TypedMultiset.from_rows(schema, shuffled, in_memory_sort_limit_bytes=256)
    try:
        assert ms_mem == ms_ext
        res = compare_outputs(tbl, schema, ms_ext)
        assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    finally:
        ms_mem.close()
        ms_ext.close()


@given(
    a=st.integers(min_value=-10_000, max_value=10_000),
    b=st.integers(min_value=-10_000, max_value=10_000),
)
@settings(max_examples=30, deadline=None)
def test_prop_canonical_encode_injective_and_cross_type_disjoint(a: int, b: int) -> None:
    ea = canonical_encode(a, IntType(64))
    eb = canonical_encode(b, IntType(64))
    assert (ea == eb) == (a == b)
    if a in (0, 1):
        assert canonical_encode(bool(a), BoolType()) != ea
    assert canonical_encode(a, TimestampType("ns", tz=None)) != canonical_encode(a, TimestampType("ns", tz="UTC"))
    assert canonical_encode(a, TimestampType("ns", tz=None)) != canonical_encode(a, TimestampType("us", tz=None))


@given(
    verdicts=st.lists(
        st.sampled_from(
            [
                Verdict.VERIFIED_WITHIN_SCOPE,
                Verdict.INCONCLUSIVE,
                Verdict.UNSUPPORTED,
                Verdict.INCORRECT,
            ]
        ),
        min_size=1,
        max_size=10,
    )
)
@settings(max_examples=40, deadline=None)
def test_prop_verdict_lattice_monotonicity(verdicts: list[Verdict]) -> None:
    agg = aggregate_verdicts(verdicts)
    if Verdict.INCORRECT in verdicts:
        assert agg is Verdict.INCORRECT
    elif Verdict.UNSUPPORTED in verdicts:
        assert agg is Verdict.UNSUPPORTED
    elif Verdict.INCONCLUSIVE in verdicts:
        assert agg is Verdict.INCONCLUSIVE
    else:
        assert agg is Verdict.VERIFIED_WITHIN_SCOPE
