"""Unit tests for lakeguard.selective (Ev_ref/Ev_eng/Localization) and lakeguard.guard."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters.base import EngineAdapter, EngineCapabilities, TableRef
from lakeguard.core.canonical import CanonicalMode
from lakeguard.core.types import FieldSpec, FloatType, IntType, SchemaSpec
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.guard import (
    RuntimeGuard,
    export_failure_capsule,
    inspect_protection_plan,
    minimize_parquet_failure,
    replay_failure_capsule,
)
from lakeguard.history import HistoryConfig, generate_table_history, materialize_history
from lakeguard.oracle.iceberg_reader import load_iceberg_snapshot_state
from lakeguard.oracle.query_ast import AggItem, AggregateNode, BinaryOp, ColRef, FilterNode, IsNan, Literal, ScanNode
from lakeguard.selective import (
    IncrementalEvidenceStore,
    analyze_risks,
    build_engine_context,
    build_iceberg_physical_contexts,
    compute_snapshot_diff,
    localize_candidate_files,
    verify_query_selective,
)


class _ParquetDuckTestAdapter(EngineAdapter):
    """Minimal real DuckDB Parquet adapter for testing RuntimeGuard, minimizer & capsules."""

    def __init__(self, *, nan_policy: NaNPolicy = NaNPolicy.TOTAL_ORDER) -> None:
        self._nan_policy = nan_policy

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_name="duckdb_test",
            engine_version=duckdb.__version__,
            supported_formats=frozenset({"parquet"}),
            supported_nodes=frozenset({"ScanNode", "FilterNode"}),
            supported_exprs=frozenset({"ColRef", "Literal", "BinaryOp", "IsNan", "IsNotNan"}),
            nan_policy=self._nan_policy,
        )

    def _to_sql(self, node, glob_path: str) -> str:
        if isinstance(node, ScanNode):
            return f"SELECT * FROM read_parquet('{glob_path}')"
        if isinstance(node, FilterNode):
            return f"SELECT * FROM ({self._to_sql(node.child, glob_path)}) AS _sub WHERE {self._expr_sql(node.predicate)}"
        raise ValueError(type(node).__name__)

    def _expr_sql(self, e) -> str:
        if isinstance(e, ColRef):
            return f'"{e.name}"'
        if isinstance(e, Literal):
            return "NULL" if e.value is None else str(e.value)
        if isinstance(e, IsNan):
            return f"isnan({self._expr_sql(e.expr)})"
        if isinstance(e, BinaryOp):
            op = {"and": "AND", "or": "OR"}.get(e.op, e.op)
            return f"({self._expr_sql(e.left)} {op} {self._expr_sql(e.right)})"
        raise ValueError(type(e).__name__)

    def _execute_impl(self, query, tables: Mapping[str, TableRef], *, timeout_s, max_memory_mib, capture_plan):
        tref = next(iter(tables.values()))
        lp = tref.local_path()
        glob = (lp / "*.parquet").as_posix() if lp.is_dir() else lp.as_posix()
        sql = self._to_sql(query, glob)
        con = duckdb.connect(":memory:")
        try:
            tbl = con.sql(sql).to_arrow_table()
            plan = str(con.sql(f"EXPLAIN {sql}").fetchall()) if capture_plan else None
            return tbl, plan, sql
        finally:
            con.close()


def test_ctx_phys_invariant_to_rename_while_ctx_eng_invalidates(tmp_path: Path) -> None:
    # Build two Iceberg commits separated by a pure RENAME COLUMN on `score` -> `score_renamed`
    cfg = HistoryConfig(seed=99, split="train", table_format="iceberg_v2", num_steps=4, include_schema_evolution=False, include_deletes=False, include_partition_evolution=False, include_rollback=False)
    hist = generate_table_history(99, split="train", table_format="iceberg_v2", num_steps=4, config=cfg)
    mat = materialize_history(hist, tmp_path / "ice_ren")
    try:
        assert len(mat.snapshot_order) >= 1
        snap_before = load_iceberg_snapshot_state(mat.metadata_location)
        phys_before = build_iceberg_physical_contexts(snap_before, mat.table_root)
        # Simulate pure rename on schema while keeping physical data files identical:
        renamed_fields = tuple(
            FieldSpec(f.field_id, "score_renamed" if f.name == "score" else f.name, f.logical_type, f.nullable, f.initial_default, f.write_default, f.physical_name)
            for f in snap_before.schema.fields
        )
        renamed_schema = SchemaSpec(fields=renamed_fields, schema_id=snap_before.schema.schema_id + 1)
        from dataclasses import replace

        snap_after = replace(snap_before, schema=renamed_schema)
        phys_after = build_iceberg_physical_contexts(snap_after, mat.table_root)

        diff = compute_snapshot_diff(phys_before, phys_after, prev_schema=snap_before.schema, curr_schema=snap_after.schema)
        assert diff.schema_changed is True
        assert diff.reuse_ratio == 1.0
        assert len(diff.added_or_modified_files) == 0

        q = ScanNode("t")
        eng1 = build_engine_context(
            engine_name="duckdb",
            engine_version="2.0.1",
            format_name="iceberg",
            format_version=2,
            logical_schema=snap_before.schema,
            query=q,
            physical_contexts=phys_before,
            nan_policy=NaNPolicy.TOTAL_ORDER,
            canonical_mode=CanonicalMode.RELATIONAL_SQL,
        )
        eng2 = build_engine_context(
            engine_name="duckdb",
            engine_version="2.0.1",
            format_name="iceberg",
            format_version=2,
            logical_schema=snap_after.schema,
            query=q,
            physical_contexts=phys_after,
            nan_policy=NaNPolicy.TOTAL_ORDER,
            canonical_mode=CanonicalMode.RELATIONAL_SQL,
        )
        assert eng1.context_key != eng2.context_key
    finally:
        mat.close()


def test_sqlite_evidence_store_strict_exact_and_tamper_detection(tmp_path: Path) -> None:
    ds_dir = tmp_path / "pq_ev"
    ds_dir.mkdir()
    f0 = ds_dir / "part_0.parquet"
    f1 = ds_dir / "part_1.parquet"
    pq.write_table(pa.table({"id": [1, 2], "v": [1.0, 2.0]}), f0)
    pq.write_table(pa.table({"id": [3, 4], "v": [3.0, 4.0]}), f1)

    adapter = _ParquetDuckTestAdapter()
    q = ScanNode("t")
    db_path = tmp_path / "ev.sqlite"
    run_dir = tmp_path / "runs"

    store = IncrementalEvidenceStore(db_path=db_path, strict_exact=True, exact_cache_dir=run_dir)
    try:
        s1 = verify_query_selective(q, TableRef("parquet", str(ds_dir)), [adapter], evidence_store=store)
        assert s1.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE
        assert s1.files_scanned == 2
        assert s1.files_reused == 0
    finally:
        store.close()

    # Re-open SQLite store cleanly on another invocation -> both slices reused via strict_exact LGMS1 runs + Ev_eng hit
    store2 = IncrementalEvidenceStore(db_path=db_path, strict_exact=True, exact_cache_dir=run_dir)
    try:
        s2 = verify_query_selective(q, TableRef("parquet", str(ds_dir)), [adapter], evidence_store=store2)
        assert s2.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE
        assert s2.files_reused == 2
        assert s2.tier_used == 0

        # Tamper with part_1 bytes cleanly -> cache MUST reject stale/tampered entry & detect or re-scan
        pq.write_table(pa.table({"id": [3, 999], "v": [3.0, 4.0]}), f1)
        s3 = verify_query_selective(q, TableRef("parquet", str(ds_dir)), [adapter], evidence_store=store2)
        assert s3.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE
        assert s3.files_scanned >= 1
    finally:
        store2.close()


def test_localization_boundary_retention_and_empty_agg_guard(tmp_path: Path) -> None:
    ds_dir = tmp_path / "pq_loc"
    ds_dir.mkdir()
    # f0 has RG max=-2.0 AND NaN (must be retained due to R_NAN_PUSHDOWN / missing nan_count!)
    f0 = ds_dir / "rg_nan.parquet"
    f1 = ds_dir / "rg_clean_neg.parquet"
    pq.write_table(pa.table({"id": pa.array([1, 2], type=pa.int32()), "v": pa.array([-5.0, float("nan")], type=pa.float64())}), f0)
    pq.write_table(pa.table({"id": pa.array([3, 4], type=pa.int32()), "v": pa.array([-10.0, -3.0], type=pa.float64())}), f1)

    schema = SchemaSpec((FieldSpec(1, "id", IntType(32)), FieldSpec(2, "v", FloatType(64))))
    from lakeguard.oracle.parquet_reader import audit_parquet_metadata

    audits = {p: audit_parquet_metadata(p) for p in (f0, f1)}
    q_filter = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("v"), Literal(0.0, FloatType(64))))
    loc = localize_candidate_files(q_filter, schema=schema, format_name="parquet", parquet_files=[f0, f1], parquet_audits=audits)
    assert not loc.requires_full_table
    assert f0.resolve() in loc.selected_files
    assert f0.resolve() in loc.boundary_retained_files

    # Global aggregate with filter must conservatively require full-table verification when all files could be pruned
    q_agg = AggregateNode(
        FilterNode(ScanNode("t"), BinaryOp(">", ColRef("id"), Literal(100, IntType(32)))),
        group_by=(),
        aggregations=(AggItem("COUNT", None, "cnt"),),
    )
    loc_agg = localize_candidate_files(q_agg, schema=schema, format_name="parquet", parquet_files=[f0, f1], parquet_audits=audits)
    assert loc_agg.requires_full_table


def test_runtime_guard_minimizer_and_portable_capsule_catch_duckdb_nan_bug(tmp_path: Path) -> None:
    # Real DuckDB 2.0.1 Parquet pruning bug: row group 0 with max=-2.0 and NaN is pruned on WHERE v > 0!
    ds_dir = tmp_path / "pq_nan"
    ds_dir.mkdir()
    pq.write_table(
        pa.table(
            {
                "id": pa.array(list(range(1, 21)), type=pa.int32()),
                "v": pa.array([-5.0, float("nan")] + [-3.0] * 18, type=pa.float64()),
                "pad": pa.array([f"extra_{i}" for i in range(20)], type=pa.string()),
            }
        ),
        ds_dir / "rg0_nan.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "id": pa.array([21, 22], type=pa.int32()),
                "v": pa.array([-10.0, 5.0], type=pa.float64()),
                "pad": pa.array(["x", "y"], type=pa.string()),
            }
        ),
        ds_dir / "rg1_pos.parquet",
    )

    adapter = _ParquetDuckTestAdapter(nan_policy=NaNPolicy.TOTAL_ORDER)
    q = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("v"), Literal(0.0, FloatType(64))))

    # 1) verify_only catches DuckDB's missing NaN row under TOTAL_ORDER and withholds untrusted output
    guard_verify = RuntimeGuard(mode="verify_only")
    res_vo = guard_verify.run(adapter, q, TableRef("parquet", str(ds_dir)))
    assert res_vo.verdict is Verdict.INCORRECT
    assert res_vo.table is None
    assert "R_NAN_PUSHDOWN" in {r.rule_id for r in res_vo.plan.risk_findings}

    # 2) protect mode rewrites `v > 0` -> `(isnan(v) OR v > 0)` defeating bad stats pruning and passes verification!
    guard_protect = RuntimeGuard(mode="protect", allow_reference_fallback=True)
    plan = inspect_protection_plan(q, TableRef("parquet", str(ds_dir)), adapter, mode="protect")
    assert plan.rewritten_query is not None
    res_prot = guard_protect.run(adapter, q, TableRef("parquet", str(ds_dir)))
    assert res_prot.verdict is Verdict.VERIFIED_WITHIN_SCOPE, res_prot.report.detail
    assert res_prot.table is not None
    assert res_prot.table.num_rows == 2  # id=2 (NaN) AND id=22 (5.0)!

    # 3) Minimization shrinks 2 files + 22 rows + 3 cols down cleanly!
    min_res = minimize_parquet_failure(ds_dir, q, adapter, tmp_path / "minimized")
    assert min_res.reproduced
    assert min_res.stats.after_files == 1
    assert min_res.stats.after_rows < min_res.stats.before_rows
    assert min_res.stats.after_cols <= 2  # `v` (+ optional id) vs 3 originally

    # 4) Failure capsule export + checksum-verified replay + tamper rejection
    summary = verify_query_selective(min_res.minimized_query, TableRef("parquet", str(min_res.minimized_table_path)), [adapter])
    cap_dir = export_failure_capsule(
        tmp_path / "capsule",
        defect_id="SYNTH_NAN_PRUNE",
        table_ref=TableRef("parquet", str(min_res.minimized_table_path)),
        query=min_res.minimized_query,
        summary=summary,
        sql_text="SELECT v FROM t WHERE v > 0",
    )
    rep = replay_failure_capsule(cap_dir, [adapter])
    assert rep.checksums_valid
    assert rep.reproduced
    assert rep.actual_verdict is Verdict.INCORRECT

    # Tamper with file inside capsule -> integrity check catches corruption immediately
    pq_in_cap = next((cap_dir / "table").rglob("*.parquet"))
    pq_in_cap.write_bytes(b"TAMPERED")
    rep_bad = replay_failure_capsule(cap_dir, [adapter])
    assert not rep_bad.checksums_valid
    assert rep_bad.actual_verdict is Verdict.INCORRECT
