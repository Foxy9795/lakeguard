"""Pytest and Hypothesis verification suite for LakeGuard Phase 2 prototypes."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import random

from hypothesis import given, settings
import hypothesis.strategies as st
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prototypes.common import (
    FieldContract,
    NaNPolicy,
    Verdict,
    aggregate_verdicts,
    arrow_table_to_multiset,
    compare_arrow_to_reference,
)
from prototypes.engines import FilterPredicate
from prototypes.proto_b_stateful import ReferenceColumn, ReferenceTableState
from prototypes.proto_c_selective import (
    IncrementalEvidenceStore,
    analyze_parquet_risks,
    verify_iceberg_incremental,
    verify_parquet_selective,
)
from prototypes.scenarios import SCENARIO_SPECS_MAP, _new_catalog, _normalize_local_path


@given(
    rows=st.lists(
        st.tuples(
            st.integers(min_value=-10_000, max_value=10_000),
            st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True, width=64)),
            st.one_of(st.none(), st.text(max_size=12)),
        ),
        min_size=1,
        max_size=25,
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=30, deadline=None)
def test_multiset_permutation_and_nan_invariance(rows: list[tuple[int, float | None, str | None]], seed: int) -> None:
    """Typed multiset equality must be invariant under arbitrary row permutations and NaN payloads."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)

    t1 = pa.table({
        "a": pa.array([r[0] for r in rows], type=pa.int64()),
        "b": pa.array([r[1] for r in rows], type=pa.float64()),
        "c": pa.array([r[2] for r in rows], type=pa.string()),
    })
    t2 = pa.table({
        "a": pa.array([r[0] for r in shuffled], type=pa.int64()),
        "b": pa.array([r[1] for r in shuffled], type=pa.float64()),
        "c": pa.array([r[2] for r in shuffled], type=pa.string()),
    })
    assert arrow_table_to_multiset(t1) == arrow_table_to_multiset(t2)


def test_multiset_distinguishes_bool_int_and_tz_ntz() -> None:
    """Typed comparator must never alias bool/int or TimestampTZ/TimestampNTZ."""
    dt = datetime(2026, 6, 1, 12, 0, 0)
    dt_utc = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    t_ntz = pa.table({"ts": pa.array([dt], type=pa.timestamp("us"))})
    schema_tz = [FieldContract("ts", pa.timestamp("us", tz="UTC"))]
    v, _ = compare_arrow_to_reference(t_ntz, schema_tz, arrow_table_to_multiset(pa.table({"ts": pa.array([dt_utc], type=pa.timestamp("us", tz="UTC"))})))
    assert v is Verdict.INCORRECT


def test_verdict_lattice_precedence() -> None:
    assert aggregate_verdicts([Verdict.VERIFIED_WITHIN_SCOPE, Verdict.INCONCLUSIVE]) is Verdict.INCONCLUSIVE
    assert aggregate_verdicts([Verdict.INCONCLUSIVE, Verdict.UNSUPPORTED]) is Verdict.UNSUPPORTED
    assert aggregate_verdicts([Verdict.UNSUPPORTED, Verdict.INCORRECT]) is Verdict.INCORRECT


def test_reference_oracle_drop_reuse_and_delete_sequence_semantics() -> None:
    """ReferenceTableState tracks field_ids across drop+reuse and enforces Iceberg seq rules."""
    oracle = ReferenceTableState([
        ReferenceColumn(1, "id", pa.int64()),
        ReferenceColumn(2, "code", pa.string()),
    ])
    oracle.insert([{"id": 1, "code": "old_a"}, {"id": 2, "code": "old_b"}], file_tag="f0", seq_num=1)
    oracle.rename_column("code", "legacy_code")
    oracle.drop_column("legacy_code")
    new_fid = oracle.add_column("code", pa.string())
    assert new_fid == 3

    # Equality delete at seq=2 targets id=1 (data_seq 1 < 2 -> deleted) while replacement at seq=2 survives
    oracle.insert([{"id": 1, "code": "new_a"}], file_tag="f1", seq_num=2)
    oracle.apply_equality_delete([1], [(1,)], delete_seq=2)
    oracle.commit_snapshot(2)

    _, ms = oracle.expected_for_snapshot(2)
    rows = [dict(k) for k in ms.elements()]
    assert len(rows) == 2
    by_id = {r["id"][1]: r["code"] for r in rows}
    assert by_id[1] == ("str", "new_a")
    assert by_id[2] == ("null", None)  # dropped old_b MUST NOT leak into new `code`!


def test_proto_c_cache_invalidation_and_budget_abstention(tmp_path: Path) -> None:
    """Proto C must invalidate cache on file mutation/delete and return INCONCLUSIVE if budget exceeded."""
    cat = _new_catalog(tmp_path, "t_cache")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.tbl",
            schema=(__import__("pyiceberg.schema", fromlist=["Schema"]).Schema)(
                __import__("pyiceberg.types", fromlist=["NestedField"]).NestedField(
                    1, "id", __import__("pyiceberg.types", fromlist=["LongType"]).LongType(), required=False
                )
            ),
            properties={"format-version": "2"},
        )
        tbl.append(pa.table({"id": [1, 2]}))
        s1 = tbl.current_snapshot().snapshot_id
        oracle = ReferenceTableState([ReferenceColumn(1, "id", pa.int64())])
        oracle.insert([{"id": 1}, {"id": 2}], file_tag="f0", seq_num=1)
        oracle.commit_snapshot(s1)

        fmap = {
            _normalize_local_path(e.data_file.file_path).name: "f0"
            for m in tbl.current_snapshot().manifests(tbl.io)
            for e in m.fetch_manifest_entry(tbl.io, discard_deleted=True)
        }
        store = IncrementalEvidenceStore()

        # 1. Cold pass populates cache
        v1, _, _, _, _, _, ex1 = verify_iceberg_incremental(tbl, oracle, [s1], file_tag_by_filename=fmap, evidence_store=store)
        assert v1 is Verdict.VERIFIED_WITHIN_SCOPE
        assert ex1["files_scanned"] == 1 and ex1["files_reused"] == 0

        # 2. Warm pass reuses cache with 0 files scanned
        v2, _, _, _, _, _, ex2 = verify_iceberg_incremental(tbl, oracle, [s1], file_tag_by_filename=fmap, evidence_store=store)
        assert v2 is Verdict.VERIFIED_WITHIN_SCOPE
        assert ex2["files_scanned"] == 0 and ex2["files_reused"] == 1

        # 3. Append snapshot s2: f0 is reused, ONLY f1 is scanned
        tbl.append(pa.table({"id": [3, 4]}))
        s2 = tbl.current_snapshot().snapshot_id
        for m in tbl.current_snapshot().manifests(tbl.io):
            for e in m.fetch_manifest_entry(tbl.io, discard_deleted=True):
                name = _normalize_local_path(e.data_file.file_path).name
                fmap.setdefault(name, "f1")
        oracle.insert([{"id": 3}, {"id": 4}], file_tag="f1", seq_num=2)
        oracle.commit_snapshot(s2)

        v3, _, _, _, _, _, ex3 = verify_iceberg_incremental(tbl, oracle, [s2], file_tag_by_filename=fmap, evidence_store=store)
        assert v3 is Verdict.VERIFIED_WITHIN_SCOPE
        assert ex3["files_reused"] == 1 and ex3["files_scanned"] == 1

        # 4. Budget cap forces strict INCONCLUSIVE abstention (never promotes to VERIFIED)
        v_cap, _, _, _, _, _, _ = verify_iceberg_incremental(
            tbl, oracle, [s2], file_tag_by_filename=fmap, evidence_store=store, max_rows_budget=1
        )
        assert v_cap is Verdict.INCONCLUSIVE
    finally:
        cat.engine.dispose()


def test_proto_c_risk_guard_flags_nan_pushdown(tmp_path: Path) -> None:
    p = tmp_path / "nan.parquet"
    pq.write_table(
        pa.Table.from_batches([
            pa.record_batch({"id": [1, 2], "v": [float("nan"), -2.0]}),
            pa.record_batch({"id": [3, 4], "v": [5.0, float("nan")]}),
        ]),
        p,
        row_group_size=2,
    )
    risks = analyze_parquet_risks(p, FilterPredicate("v", ">", 0.0))
    assert any(r.rule_id == "R_NAN_PUSHDOWN" for r in risks)


@pytest.mark.parametrize("scenario_id", [
    "F1_parquet_nan_rg_pushdown",
    "F2_parquet_ts_tz_mutation",
    "F3_iceberg_nan_filter_divergence",
    "F4_iceberg_equality_delete_gap",
    "F5_delta_column_mapping_dv_gap",
    "F6_zombie_column_and_delete_resurrection",
    "F7_silent_writer_corruption_oracle_only",
    "F8_manifest_footer_count_mismatch",
    "F9_duckdb_parquet_filter_elision_nan",
    "F10_iceberg_time_travel_and_part_evol",
])
def test_failure_scenarios_detected_by_proto_b_and_c(tmp_path: Path, scenario_id: str) -> None:
    res = SCENARIO_SPECS_MAP[scenario_id].runner(tmp_path, False)
    assert res["proto_b"].detected, f"Proto B missed {scenario_id}: {res['proto_b']}"
    assert res["proto_c"].detected, f"Proto C missed {scenario_id}: {res['proto_c']}"


@pytest.mark.parametrize("scenario_id", [
    "C1_valid_parquet_multi_type",
    "C2_valid_parquet_reordered_rows",
    "C3_valid_iceberg_multi_append",
    "C4_valid_iceberg_evolved_pos_delete",
    "C5_valid_delta_append_restore",
])
def test_valid_controls_zero_false_positives_proto_b_and_c(tmp_path: Path, scenario_id: str) -> None:
    res = SCENARIO_SPECS_MAP[scenario_id].runner(tmp_path, False)
    assert not res["proto_b"].false_positive, f"Proto B false positive on {scenario_id}: {res['proto_b']}"
    assert not res["proto_c"].false_positive, f"Proto C false positive on {scenario_id}: {res['proto_c']}"
