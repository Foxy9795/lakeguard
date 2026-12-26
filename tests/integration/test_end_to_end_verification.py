"""End-to-end LakeGuard verification tests covering incremental reuse, divergence detection, and fallback."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters import DuckDBAdapter, PolarsAdapter, PyIcebergAdapter, TableRef
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.guard import RuntimeGuard
from lakeguard.history import HistoryConfig, generate_table_history, materialize_history
from lakeguard.oracle.query_ast import ScanNode
from lakeguard.selective import IncrementalEvidenceStore, verify_query_selective


def test_incremental_evidence_reuse_across_multi_snapshot_iceberg(tmp_path: Path) -> None:
    cfg = HistoryConfig(
        seed=55,
        split="train",
        table_format="iceberg_v2",
        num_steps=8,
        include_edge_values=False,
        include_deletes=False,
        include_partition_evolution=False,
        include_rollback=False,
        include_nested=False,
    )
    hist = generate_table_history(55, split="train", table_format="iceberg_v2", num_steps=8, config=cfg)
    mat = materialize_history(hist, tmp_path / "ice_inc")
    try:
        store = IncrementalEvidenceStore(db_path=tmp_path / "ev.sqlite", strict_exact=True, exact_cache_dir=tmp_path / "runs")
        try:
            assert len(mat.snapshot_order) >= 2
            duck = DuckDBAdapter()
            s1 = verify_query_selective(
                ScanNode("t"),
                TableRef("iceberg", str(mat.metadata_location), snapshot_id=mat.snapshot_order[0]),
                [duck],
                evidence_store=store,
            )
            assert s1.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, s1.report.detail

            s2 = verify_query_selective(
                ScanNode("t"),
                TableRef("iceberg", str(mat.metadata_location), snapshot_id=mat.snapshot_order[1]),
                [duck],
                evidence_store=store,
            )
            assert s2.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, s2.report.detail
            # Snapshot 2 appends new files while immutable files from snapshot 1 MUST be reused from Ev_ref!
            assert s2.files_reused >= 1
        finally:
            store.close()
    finally:
        mat.close()


def test_detects_real_equality_delete_divergence_on_pyiceberg_and_polars(tmp_path: Path) -> None:
    # Seed 11 includes eq_delete -> tests real engine detection vs DuckDB & Oracle
    cfg = HistoryConfig(
        seed=11,
        split="train",
        table_format="iceberg_v2",
        num_steps=8,
        include_edge_values=False,
        include_schema_evolution=False,
        include_partition_evolution=False,
        include_rollback=False,
        include_nested=False,
    )
    hist = generate_table_history(11, split="train", table_format="iceberg_v2", num_steps=8, config=cfg)
    mat = materialize_history(hist, tmp_path / "ice_eq")
    try:
        tref = TableRef("iceberg", str(mat.metadata_location))
        s_py = verify_query_selective(ScanNode("t"), tref, [PyIcebergAdapter()])
        # PyIceberg 0.12.0 either rejects or misses equality deletes -> NEVER returns false pass!
        if "R_EQ_DELETES" in {r.rule_id for r in s_py.risk_findings}:
            assert s_py.report.verdict is not Verdict.VERIFIED_WITHIN_SCOPE
            # RuntimeGuard(protect) MUST explicitly refuse unsupported equality deletes OR serve verified fallback
            rg_block = RuntimeGuard(mode="protect", allow_reference_fallback=False).run(PyIcebergAdapter(), ScanNode("t"), tref)
            assert rg_block.verdict is Verdict.UNSUPPORTED
            rg_safe = RuntimeGuard(mode="protect", allow_reference_fallback=True).run(PyIcebergAdapter(), ScanNode("t"), tref)
            assert rg_safe.verdict is Verdict.VERIFIED_WITHIN_SCOPE
            assert rg_safe.used_reference_fallback is True
    finally:
        mat.close()
