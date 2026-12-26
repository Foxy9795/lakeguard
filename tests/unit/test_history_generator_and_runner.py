"""Unit & integration tests for stateful table-history generation and real storage materialization."""

from __future__ import annotations

from pathlib import Path

from lakeguard.core.canonical import CanonicalMode
from lakeguard.core.multiset import TypedMultiset
from lakeguard.core.verdict import Verdict
from lakeguard.history import (
    HistoryConfig,
    generate_coverage_guided_histories,
    generate_table_history,
    materialize_history,
)
from lakeguard.oracle.delta_reader import read_delta_table
from lakeguard.oracle.iceberg_reader import read_iceberg_table
from lakeguard.oracle.parquet_reader import read_parquet_file_pushdown_free


def _assert_multiset_equal(schema, expected_rows, actual_rows, mode=CanonicalMode.RELATIONAL_SQL) -> None:
    exp_ms = TypedMultiset.from_rows(schema, expected_rows, mode=mode)
    act_ms = TypedMultiset.from_rows(schema, actual_rows, mode=mode)
    try:
        eq, miss_b, ext_b, n_miss, n_ext = exp_ms.diff(act_ms)
        assert eq, (
            f"Oracle/storage mismatch: expected={exp_ms.total_rows} actual={act_ms.total_rows} "
            f"missing={n_miss} extra={n_ext} miss_hex={miss_b.hex()[:64] if miss_b else None} "
            f"ext_hex={ext_b.hex()[:64] if ext_b else None}"
        )
    finally:
        exp_ms.close()
        act_ms.close()


def test_train_holdout_cryptographic_isolation_and_coverage() -> None:
    h_tr = generate_table_history(seed=42, split="train", table_format="iceberg_v2", num_steps=12)
    h_tr2 = generate_table_history(seed=42, split="train", table_format="iceberg_v2", num_steps=12)
    h_ho = generate_table_history(seed=42, split="holdout", table_format="iceberg_v2", num_steps=12)
    assert repr(h_tr) == repr(h_tr2)
    assert repr(h_tr.operations) != repr(h_ho.operations)

    histories, tracker = generate_coverage_guided_histories(16, start_seed=100, split="train", num_steps=10)
    assert len(histories) == 16
    assert tracker.histories_seen == 16
    assert len(tracker.covered_features) >= 12


def test_materialize_iceberg_v2_matches_oracle_across_history(tmp_path: Path) -> None:
    for seed in (1, 5, 11):
        cfg = HistoryConfig(seed=seed, split="train", table_format="iceberg_v2", num_steps=12)
        hist = generate_table_history(seed, split="train", table_format="iceberg_v2", num_steps=12, config=cfg)
        mat = materialize_history(hist, tmp_path / f"ice2_{seed}")
        try:
            assert mat.supported
            assert mat.metadata_location is not None and mat.metadata_location.exists()
            assert len(mat.snapshot_order) >= 2
            for snap_id in mat.snapshot_order:
                if not isinstance(snap_id, int):
                    continue
                exp_schema, exp_rows = mat.oracle.rows_for_snapshot(snap_id)
                res = read_iceberg_table(mat.metadata_location, snapshot_id=snap_id, table_root=mat.table_root)
                assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE, f"seed={seed} snap={snap_id}: {res.detail}"
                assert res.schema is not None
                assert res.schema == exp_schema
                _assert_multiset_equal(exp_schema, exp_rows, res.rows)
            # Also check current evolved table head (snapshot_id=None uses current-schema-id!)
            head_key = f"step_{len(hist.operations) - 1}"
            head_schema, head_rows = mat.oracle.rows_for_snapshot(head_key)
            res_head = read_iceberg_table(mat.metadata_location, table_root=mat.table_root)
            assert res_head.verdict is Verdict.VERIFIED_WITHIN_SCOPE, f"seed={seed} head: {res_head.detail}"
            assert res_head.schema == head_schema
            _assert_multiset_equal(head_schema, head_rows, res_head.rows)
        finally:
            mat.close()


def test_materialize_iceberg_v3_with_puffin_dv_and_defaults(tmp_path: Path) -> None:
    for seed in (2, 7):
        cfg = HistoryConfig(seed=seed, split="train", table_format="iceberg_v3", num_steps=12)
        hist = generate_table_history(seed, split="train", table_format="iceberg_v3", num_steps=12, config=cfg)
        mat = materialize_history(hist, tmp_path / f"ice3_{seed}")
        try:
            assert mat.metadata_location is not None and mat.metadata_location.exists()
            for snap_id in mat.snapshot_order:
                if not isinstance(snap_id, int):
                    continue
                exp_schema, exp_rows = mat.oracle.rows_for_snapshot(snap_id)
                res = read_iceberg_table(mat.metadata_location, snapshot_id=snap_id, table_root=mat.table_root)
                assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE, f"seed={seed} snap={snap_id}: {res.detail}"
                _assert_multiset_equal(exp_schema, exp_rows, res.rows)
            head_key = f"step_{len(hist.operations) - 1}"
            if head_key in mat.oracle.snapshots:
                head_schema, head_rows = mat.oracle.rows_for_snapshot(head_key)
                res_head = read_iceberg_table(mat.metadata_location, table_root=mat.table_root)
                assert res_head.verdict is Verdict.VERIFIED_WITHIN_SCOPE, f"seed={seed} head: {res_head.detail}"
                _assert_multiset_equal(head_schema, head_rows, res_head.rows)
        finally:
            mat.close()


def test_materialize_delta_and_parquet_match_oracle(tmp_path: Path) -> None:
    for seed in (3, 9):
        cfg = HistoryConfig(seed=seed, split="train", table_format="delta", num_steps=12)
        hist = generate_table_history(seed, split="train", table_format="delta", num_steps=12, config=cfg)
        mat = materialize_history(hist, tmp_path / f"delta_{seed}")
        try:
            for ver in mat.snapshot_order:
                if not isinstance(ver, int):
                    continue
                exp_schema, exp_rows = mat.oracle.rows_for_snapshot(ver)
                res = read_delta_table(mat.table_root, version=ver)
                assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE, f"seed={seed} v={ver}: {res.detail}"
                assert res.schema is not None
                _assert_multiset_equal(exp_schema, exp_rows, res.rows)
        finally:
            mat.close()

    # Parquet with INT96 pre-1677 timestamps (seed=1 -> odd -> INT96 enabled)
    p_hist = generate_table_history(1, split="train", table_format="parquet", num_steps=4)
    p_mat = materialize_history(p_hist, tmp_path / "pq_1")
    try:
        latest_snap = p_mat.snapshot_order[-1]
        exp_schema, exp_rows = p_mat.oracle.rows_for_snapshot(latest_snap)
        all_pq_rows = []
        for fp in sorted(p_mat.table_root.glob("*.parquet")):
            r = read_parquet_file_pushdown_free(fp, target_schema=exp_schema)
            assert r.verdict is Verdict.VERIFIED_WITHIN_SCOPE, r.detail
            all_pq_rows.extend(r.rows)
        _assert_multiset_equal(exp_schema, exp_rows, all_pq_rows)
    finally:
        p_mat.close()
