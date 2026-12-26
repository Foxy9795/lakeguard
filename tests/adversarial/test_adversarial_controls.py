from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lakeguard.adapters import TableRef, get_adapter
from lakeguard.adapters.base import AdapterExecutionResult, EngineAdapter, EngineCapabilities
from lakeguard.core.canonical import CanonicalMode, SpecViolationError
from lakeguard.core.multiset import ComparisonPolicy, TypedMultiset, compare_outputs
from lakeguard.core.types import DecimalType, FieldSpec, FloatType, IntType, SchemaSpec, StringType, StructType, UnsupportedType
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.guard import RuntimeGuard, export_failure_capsule, minimize_parquet_failure, replay_failure_capsule
from lakeguard.history import generate_table_history
from lakeguard.oracle.iceberg_reader import read_iceberg_table
from lakeguard.oracle.query_ast import BinaryOp, ColRef, FilterNode, Literal, ScanNode
from lakeguard.oracle.table_state import ReferenceTableState
from lakeguard.selective import IncrementalEvidenceStore, verify_query_selective
from lakeguard.sql_parser import UnsupportedSQLSyntaxError, parse_sql_to_ast


def test_adv01_spec_null_parent_struct_and_same_seq_eq_delete() -> None:
    sch = (
        FieldSpec(1, "id", IntType(32)),
        FieldSpec(2, "st", StructType(fields=(FieldSpec(3, "k", IntType(32)), FieldSpec(4, "s", StringType())))),
    )
    st = ReferenceTableState(sch)
    st.insert(
        [
            {"id": 1, "st": None},
            {"id": 2, "st": {"k": None, "s": "a"}},
            {"id": 3, "st": {"k": 7, "s": "b"}},
        ],
        file_tag="f1",
        seq_num=2,
    )
    # Eq-delete at seq=2 must NOT delete same-seq data at seq=2 (Iceberg v2 spec)!
    st.equality_delete([3], [(None,)], delete_seq=2)
    st.commit_snapshot("s_same_seq")
    _, rows_same = st.rows_for_snapshot("s_same_seq")
    assert [r["id"] for r in rows_same] == [1, 2, 3]

    # Eq-delete at seq=3 > data seq=2 MUST delete both null-parent (id=1) and null-leaf (id=2)!
    st.equality_delete([3], [(None,)], delete_seq=3)
    st.commit_snapshot("s_higher_seq")
    _, rows_higher = st.rows_for_snapshot("s_higher_seq")
    assert [r["id"] for r in rows_higher] == [3]


def test_adv02_decimal_precision_not_float_truncated(tmp_path: Path) -> None:
    d_exact = Decimal("12345678901234567890.123456")
    d_diff = Decimal("12345678901234567890.123457")
    assert float(d_exact) == float(d_diff)  # float64 collapses these completely!

    sch = SchemaSpec((FieldSpec(1, "d", DecimalType(38, 6)),))
    tbl_actual = pa.table({"d": pa.array([d_diff], type=pa.decimal128(38, 6))})
    cmp_res = compare_outputs(tbl_actual, sch, [{"d": d_exact}])
    assert cmp_res.verdict is Verdict.INCORRECT
    assert cmp_res.witness is not None


def test_adv03_duplicate_multiset_and_agg_collision_caught() -> None:
    sch = SchemaSpec((FieldSpec(1, "v", IntType(64)),))
    # Same aggregates: SUM=4, COUNT=2, AVG=2.0
    tbl_a = pa.table({"v": pa.array([1, 3], type=pa.int64())})
    assert compare_outputs(tbl_a, sch, [{"v": 2}, {"v": 2}]).verdict is Verdict.INCORRECT

    # Same DISTINCT set {1, 2}, different multiplicity: {1, 1, 2} vs {1, 2, 2}
    tbl_dup = pa.table({"v": pa.array([1, 1, 2], type=pa.int64())})
    assert compare_outputs(tbl_dup, sch, [{"v": 1}, {"v": 2}, {"v": 2}]).verdict is Verdict.INCORRECT


def test_adv04_correlated_wrong_engines_cannot_escape_reference(tmp_path: Path) -> None:
    class _ColludingBuggyEngine(EngineAdapter):
        def __init__(self, name: str) -> None:
            self._name = name

        @property
        def capabilities(self) -> EngineCapabilities:
            return EngineCapabilities(
                engine_name=self._name,
                engine_version="bug-1.0",
                supported_formats=frozenset({"parquet"}),
                supported_nodes=frozenset({"ScanNode"}),
                supported_exprs=frozenset({"ColRef"}),
                nan_policy=NaNPolicy.IEEE_754,
            )

        def _execute_impl(self, query, tables, **kwargs):
            # Both engines drop row id=2! Ordinary differential testing thinks PASS!
            return pa.table({"id": pa.array([1], type=pa.int64()), "v": pa.array([10], type=pa.int64())}), None, None

        def execute(self, query, tables, **kwargs):
            tbl, _, _ = self._execute_impl(query, tables)
            return AdapterExecutionResult(
                verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                table=tbl,
                plan_text=None,
                elapsed_ms=0.1,
                peak_rss_kib=0.0,
                nan_policy=NaNPolicy.IEEE_754,
                engine_name=self._name,
                engine_version="bug-1.0",
            )

    p = tmp_path / "truth.parquet"
    pq.write_table(pa.table({"id": [1, 2], "v": [10, 20]}), p)
    # Even though BOTH buggy engines agree on [1, 10], LakeGuard detects INCORRECT!
    summ = verify_query_selective(
        ScanNode("t"),
        TableRef("parquet", str(p)),
        [_ColludingBuggyEngine("bugA"), _ColludingBuggyEngine("bugB")],
    )
    assert summ.report.verdict is Verdict.INCORRECT


def test_adv05_unsupported_never_collapses_to_pass(tmp_path: Path) -> None:
    p = tmp_path / "dur.parquet"
    pq.write_table(pa.table({"id": [1], "dur": pa.array([1000], type=pa.duration("us"))}), p)
    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [get_adapter("duckdb")])
    assert summ.report.verdict is Verdict.UNSUPPORTED

    with pytest.raises(UnsupportedSQLSyntaxError):
        parse_sql_to_ast("SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM t")


def test_adv06_tampered_sqlite_cache_and_file_modification_invalidated(tmp_path: Path) -> None:
    p = tmp_path / "t.parquet"
    pq.write_table(pa.table({"id": [1, 2], "v": [10, 20]}), p)
    db = tmp_path / "ev.sqlite"
    store = IncrementalEvidenceStore(db_path=db, strict_exact=True, exact_cache_dir=tmp_path / "runs")
    try:
        ad = get_adapter("duckdb")
        s1 = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [ad], evidence_store=store)
        assert s1.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE

        # Overwrite Parquet file cleanly with different row count / content -> must invalidate!
        pq.write_table(pa.table({"id": [1, 2, 3], "v": [10, 20, 30]}), p)
        s2 = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [ad], evidence_store=store)
        assert s2.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE
        assert s2.report.metrics.rows_compared == 3
    finally:
        store.close()


def test_adv07_runtime_guard_preserves_total_order_vs_ieee754(tmp_path: Path) -> None:
    p = tmp_path / "nan.parquet"
    pq.write_table(pa.table({"id": [1, 2], "x": pa.array([float("nan"), 2.0], type=pa.float64())}), p)
    q = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("x"), Literal(0.0, FloatType(64))))
    tref = TableRef("parquet", str(p))
    ad = get_adapter("duckdb")

    # Under TOTAL_ORDER (DuckDB native semantics): NaN > 0 MUST still include row 1 (`[1, 2]`), guard must NOT strip NaN!
    rg_tot = RuntimeGuard(mode="protect").run(ad, q, tref, nan_policy=NaNPolicy.TOTAL_ORDER)
    assert rg_tot.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert sorted(rg_tot.table.column("id").to_pylist()) == [1, 2]

    # Under IEEE_754: guard rewrites safely to exclude NaN (`[2]`)!
    rg_ieee = RuntimeGuard(mode="protect").run(ad, q, tref, nan_policy=NaNPolicy.IEEE_754)
    assert rg_ieee.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert rg_ieee.table.column("id").to_pylist() == [2]


def test_adv08_minimizer_preserves_failure_kind(tmp_path: Path) -> None:
    p = tmp_path / "multi.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [1, 2, 3, 4, 5, 6],
                "x": pa.array([-1.0, 2.0, float("nan"), 3.0, -4.0, 5.0], type=pa.float64()),
                "noise1": ["a", "b", "c", "d", "e", "f"],
                "noise2": [10, 20, 30, 40, 50, 60],
            }
        ),
        p,
    )
    q = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("x"), Literal(0.0, FloatType(64))))
    mres = minimize_parquet_failure(p, q, get_adapter("duckdb"), tmp_path / "min_out", nan_policy=NaNPolicy.IEEE_754)
    assert mres.reproduced is True
    assert mres.stats.after_rows < mres.stats.before_rows
    assert mres.stats.after_cols < mres.stats.before_cols
    assert mres.witness is not None and mres.witness.get("kind") == "multiset_mismatch"


def test_adv09_capsule_tamper_and_path_traversal_rejected(tmp_path: Path) -> None:
    p = tmp_path / "nan.parquet"
    pq.write_table(pa.table({"id": [1, 2], "x": pa.array([1.0, float("nan")], type=pa.float64())}), p)
    q = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("x"), Literal(0.0, FloatType(64))))
    ad = get_adapter("duckdb")
    summ = verify_query_selective(q, TableRef("parquet", str(p)), [ad], nan_policy=NaNPolicy.IEEE_754)
    assert summ.report.verdict is Verdict.INCORRECT

    cap_dir = tmp_path / "cap"
    export_failure_capsule(cap_dir, defect_id="ADV-09", table_ref=TableRef("parquet", str(p)), query=q, summary=summ)

    # 1. Corrupt 1 byte in table parquet -> must fail checksum validation!
    tbl_pq = cap_dir / "table" / "nan.parquet"
    raw = bytearray(tbl_pq.read_bytes())
    raw[-12] ^= 0xFF
    tbl_pq.write_bytes(bytes(raw))
    r_bad_hash = replay_failure_capsule(cap_dir, [ad], verify_checksums=True)
    assert r_bad_hash.checksums_valid is False

    # 2. Repair file or disable checksum and inject traversal in table_entry_relative -> must reject!
    man_p = cap_dir / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    man["table_entry_relative"] = "../../escape.parquet"
    man_p.write_text(json.dumps(man), encoding="utf-8")
    r_trav = replay_failure_capsule(cap_dir, [ad], verify_checksums=False)
    assert r_trav.reproduced is False
    assert "traversal" in r_trav.detail.lower()


def test_adv10_train_holdout_disjoint_seed_isolation() -> None:
    h_train = generate_table_history(seed=42, split="train", table_format="iceberg_v3", num_steps=8)
    h_hold = generate_table_history(seed=42, split="holdout", table_format="iceberg_v3", num_steps=8)
    assert h_train.operations != h_hold.operations


def test_adv11_no_safe_by_negative_signature_even_when_zero_risk_rules(tmp_path: Path) -> None:
    # File has NO INT96, NO NaN, NO missing null counts (0 risk rules trigger!), yet engine corrupts rows!
    class _CleanLookingCorruptEngine(EngineAdapter):
        @property
        def capabilities(self) -> EngineCapabilities:
            return EngineCapabilities("corrupt", "1.0", frozenset({"parquet"}), frozenset({"ScanNode"}), frozenset())

        def _execute_impl(self, query, tables, **kwargs):
            return pa.table({"id": pa.array([999], type=pa.int64())}), None, None

        def execute(self, query, tables, **kwargs):
            tbl, _, _ = self._execute_impl(query, tables)
            return AdapterExecutionResult(Verdict.VERIFIED_WITHIN_SCOPE, tbl, None, 0.1, 0.0, NaNPolicy.TOTAL_ORDER, engine_name="corrupt", engine_version="1.0")

    p = tmp_path / "clean.parquet"
    pq.write_table(pa.table({"id": [1]}), p)
    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [_CleanLookingCorruptEngine()])
    assert summ.risk_findings == ()
    assert summ.report.verdict is Verdict.INCORRECT


def test_adv12_strict_exact_external_sort_zero_hash_comparison(tmp_path: Path) -> None:
    from lakeguard.selective.evidence_store import build_reference_slice_evidence, compose_evidence_into_multiset

    sch = SchemaSpec((FieldSpec(1, "k", IntType(64)), FieldSpec(2, "v", StringType())))
    run_dir = tmp_path / "lgms_runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Build two zero-hash LGMS1 external run files differing by 1 character ("alpha" vs "alphb")
    ent1 = build_reference_slice_evidence(
        ctx_phys_key="k1",
        file_path=tmp_path / "f1.parquet",
        file_sha256="a" * 64,
        file_size=10,
        schema=sch,
        schema_fid_sig="sig",
        rows=[{"k": 1, "v": "alpha"}, {"k": 2, "v": "beta"}],
        mode=CanonicalMode.RELATIONAL_SQL,
        run_file_path=run_dir / "f1.lgms",
    )
    ent2 = build_reference_slice_evidence(
        ctx_phys_key="k2",
        file_path=tmp_path / "f2.parquet",
        file_sha256="b" * 64,
        file_size=10,
        schema=sch,
        schema_fid_sig="sig",
        rows=[{"k": 1, "v": "alphb"}, {"k": 2, "v": "beta"}],
        mode=CanonicalMode.RELATIONAL_SQL,
        run_file_path=run_dir / "f2.lgms",
    )
    assert (run_dir / "f1.lgms").is_file()
    ms1 = compose_evidence_into_multiset(sch, [ent1], CanonicalMode.RELATIONAL_SQL)
    ms2 = compose_evidence_into_multiset(sch, [ent2], CanonicalMode.RELATIONAL_SQL)
    assert ms1 is not None and ms2 is not None
    try:
        assert list(ms1.iter_sorted_counts()) != list(ms2.iter_sorted_counts())
    finally:
        ms1.close()
        ms2.close()
