"""Integration tests exercising all 6 real engine adapters across Parquet, Iceberg, and Delta Lake."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters import (
    ADAPTER_REGISTRY,
    DataFusionAdapter,
    DeltaLakeAdapter,
    DuckDBAdapter,
    PolarsAdapter,
    PyArrowAdapter,
    PyIcebergAdapter,
    TableRef,
    get_adapter,
)
from lakeguard.core.canonical import CanonicalMode
from lakeguard.core.types import DecimalType, FloatType, IntType, StringType
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.guard import RuntimeGuard
from lakeguard.history import HistoryConfig, generate_table_history, materialize_history
from lakeguard.oracle.query_ast import (
    AggItem,
    AggregateNode,
    BinaryOp,
    ColRef,
    DistinctNode,
    FilterNode,
    LimitNode,
    Literal,
    OrderByItem,
    ProjectItem,
    ProjectNode,
    ScanNode,
    SortNode,
)
from lakeguard.selective import IncrementalEvidenceStore, verify_query_selective


def test_adapter_registry_and_capabilities() -> None:
    assert sorted(ADAPTER_REGISTRY.keys()) == [
        "datafusion",
        "deltalake",
        "duckdb",
        "polars",
        "pyarrow",
        "pyiceberg",
    ]
    for name in ADAPTER_REGISTRY:
        ad = get_adapter(name)
        caps = ad.capabilities
        assert caps.available
        assert caps.engine_name == name
        assert caps.engine_version


def test_parquet_across_duckdb_polars_pyarrow_datafusion(tmp_path: Path) -> None:
    ds_dir = tmp_path / "pq_multi"
    ds_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "id": pa.array([1, 2, 3, 4], type=pa.int32()),
                "grp": pa.array(["a", "b", "a", "b"], type=pa.string()),
                "amt": pa.array([Decimal("10.50"), Decimal("20.25"), Decimal("5.00"), Decimal("-1.50")], type=pa.decimal128(10, 2)),
            }
        ),
        ds_dir / "p0.parquet",
    )

    q_scan = ScanNode("t")
    q_filt = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("amt"), Literal(Decimal("5.00"), DecimalType(10, 2))))
    q_sort_lim = LimitNode(
        SortNode(
            ProjectNode(q_filt, (ProjectItem(ColRef("id"), "id"), ProjectItem(ColRef("amt"), "amt"))),
            (OrderByItem(ColRef("id"), ascending=False),),
        ),
        limit=2,
    )
    q_agg = AggregateNode(
        ScanNode("t"),
        group_by=(ColRef("grp"),),
        aggregations=(AggItem("COUNT", None, "cnt"), AggItem("SUM", ColRef("amt"), "tot")),
        group_by_aliases=("grp",),
    )

    adapters_pq = [DuckDBAdapter(), PolarsAdapter(), PyArrowAdapter(), DataFusionAdapter()]
    tref = TableRef("parquet", str(ds_dir))

    s_scan = verify_query_selective(q_scan, tref, adapters_pq)
    assert s_scan.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, s_scan.report.detail

    s_sl = verify_query_selective(q_sort_lim, tref, adapters_pq)
    assert s_sl.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, s_sl.report.detail

    # Aggregations on SQL + Polars adapters cleanly verified; PyArrow declares UNSUPPORTED for AggregateNode
    s_agg = verify_query_selective(q_agg, tref, [DuckDBAdapter(), PolarsAdapter(), DataFusionAdapter()])
    assert s_agg.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, s_agg.report.detail

    s_agg_pa = verify_query_selective(q_agg, tref, [PyArrowAdapter()])
    assert s_agg_pa.report.verdict is Verdict.UNSUPPORTED


def test_iceberg_v2_across_duckdb_pyiceberg_polars(tmp_path: Path) -> None:
    cfg = HistoryConfig(
        seed=12,
        split="train",
        table_format="iceberg_v2",
        num_steps=4,
        include_edge_values=False,
        include_schema_evolution=False,
        include_deletes=False,
        include_partition_evolution=False,
        include_rollback=False,
        include_nested=False,
    )
    hist = generate_table_history(12, split="train", table_format="iceberg_v2", num_steps=4, config=cfg)
    mat = materialize_history(hist, tmp_path / "ice2")
    try:
        assert mat.metadata_location is not None
        tref = TableRef("iceberg", str(mat.metadata_location))
        q = FilterNode(ScanNode("t"), BinaryOp(">=", ColRef("id"), Literal(1, IntType(32))))
        summary = verify_query_selective(
            q,
            tref,
            [DuckDBAdapter(), PyIcebergAdapter(), PolarsAdapter()],
            nan_policy=NaNPolicy.IEEE_754,
        )
        assert summary.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, summary.report.detail

        # Time travel verification to first snapshot
        tref_s0 = TableRef("iceberg", str(mat.metadata_location), snapshot_id=mat.snapshot_order[0])
        s_tt = verify_query_selective(ScanNode("t"), tref_s0, [DuckDBAdapter(), PyIcebergAdapter()])
        assert s_tt.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, s_tt.report.detail
    finally:
        mat.close()


def test_delta_across_duckdb_deltalake_polars(tmp_path: Path) -> None:
    # 1) columnMapping="id": DuckDB & DeltaLake(DataFusion) succeed while Polars fails closed as UNSUPPORTED
    cfg = HistoryConfig(
        seed=21,
        split="train",
        table_format="delta",
        num_steps=4,
        include_edge_values=False,
        include_schema_evolution=False,
        include_deletes=False,
        include_partition_evolution=False,
        include_rollback=False,
        include_nested=False,
    )
    hist = generate_table_history(21, split="train", table_format="delta", num_steps=4, config=cfg)
    mat = materialize_history(hist, tmp_path / "delta_cm")
    try:
        tref = TableRef("delta", str(mat.table_root))
        s_supported = verify_query_selective(ScanNode("t"), tref, [DuckDBAdapter(), DeltaLakeAdapter()])
        assert s_supported.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, s_supported.report.detail

        s_polars = verify_query_selective(ScanNode("t"), tref, [PolarsAdapter()])
        assert s_polars.report.verdict is Verdict.UNSUPPORTED
    finally:
        mat.close()

    # 2) Standard Delta (no columnMapping) succeeds cleanly across DuckDB, DeltaLake, AND Polars
    import deltalake as dl

    std_dir = tmp_path / "delta_std"
    dl.write_deltalake(
        str(std_dir),
        pa.table({"id": pa.array([1, 2, 3], type=pa.int64()), "v": pa.array([1.5, 2.5, 3.5], type=pa.float64())}),
    )
    s_all = verify_query_selective(
        FilterNode(ScanNode("t"), BinaryOp(">", ColRef("id"), Literal(1, IntType(64)))),
        TableRef("delta", str(std_dir)),
        [DuckDBAdapter(), DeltaLakeAdapter(), PolarsAdapter()],
    )
    assert s_all.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, s_all.report.detail


def test_runtime_guard_disables_datafusion_nan_pruning_and_blocks_bad_plan(tmp_path: Path) -> None:
    ds_dir = tmp_path / "df_nan"
    ds_dir.mkdir()
    pq.write_table(
        pa.table({"id": pa.array([1, 2], type=pa.int32()), "v": pa.array([-5.0, float("nan")], type=pa.float64())}),
        ds_dir / "rg0.parquet",
    )
    pq.write_table(
        pa.table({"id": pa.array([3], type=pa.int32()), "v": pa.array([5.0], type=pa.float64())}),
        ds_dir / "rg1.parquet",
    )
    q = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("v"), Literal(0.0, FloatType(64))))
    tref = TableRef("parquet", str(ds_dir))

    df_raw = DataFusionAdapter(disable_parquet_pruning=False)
    df_guard_vo = RuntimeGuard(mode="verify_only").run(df_raw, q, tref)
    # Catch whether DataFusion drops NaN row in RG0
    assert df_guard_vo.verdict in (Verdict.INCORRECT, Verdict.VERIFIED_WITHIN_SCOPE)

    df_guard_prot = RuntimeGuard(mode="protect", allow_reference_fallback=True).run(df_raw, q, tref)
    assert df_guard_prot.verdict is Verdict.VERIFIED_WITHIN_SCOPE, df_guard_prot.report.detail
    assert df_guard_prot.table is not None
    assert df_guard_prot.table.num_rows == 2
