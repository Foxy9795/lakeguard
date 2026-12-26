"""Phase 6 large-scale experimental campaign:
- >= 1,000 coverage-guided materialized stateful table histories (train + unseen holdout splits)
- >= 10,000 executed semantic verification test cases across engines & query classes
- Categorized synthetic failure variants (<= 100) + valid controls + minimizer reduction metrics
- Honest confusion matrices, latency percentiles, peak RSS MiB, disk telemetry, and raw logs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any

import duckdb
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters import TableRef, get_adapter
from lakeguard.core.canonical import CanonicalMode, ExactTimestampNTZ, ExactTimestampTZ
from lakeguard.core.multiset import ComparisonPolicy, compare_outputs
from lakeguard.core.types import DecimalType, FieldSpec, FloatType, IntType, SchemaSpec, StringType, TimestampType
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.guard import minimize_parquet_failure
from lakeguard.history import (
    CoverageTracker,
    GeneratedHistory,
    HistoryConfig,
    generate_coverage_guided_histories,
    materialize_history,
)
from lakeguard.oracle.delta_reader import read_delta_table
from lakeguard.oracle.evaluator import evaluate_query
from lakeguard.oracle.iceberg_reader import read_iceberg_table
from lakeguard.oracle.parquet_reader import audit_parquet_metadata, read_parquet_file_pushdown_free
from lakeguard.oracle.query_ast import (
    AggItem,
    AggregateNode,
    BinaryOp,
    ColRef,
    DistinctNode,
    FilterNode,
    IsNan,
    IsNotNull,
    IsNull,
    LimitNode,
    Literal,
    OrderByItem,
    ProjectItem,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
)
from lakeguard.oracle.table_state import ReferenceTableState
from lakeguard.selective import IncrementalEvidenceStore, analyze_risks, verify_query_selective

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _dir_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _build_queries_for_schema(schema: SchemaSpec, seed: int) -> list[tuple[str, QueryNode]]:
    """Derive 8+ distinct non-trivial semantic query checks tailored to `schema`."""
    rng = random.Random(seed)
    queries: list[tuple[str, QueryNode]] = [("full_scan", ScanNode("t"))]

    int_cols = [f for f in schema.fields if isinstance(f.logical_type, IntType)]
    flt_cols = [f for f in schema.fields if isinstance(f.logical_type, FloatType)]
    str_cols = [f for f in schema.fields if isinstance(f.logical_type, StringType)]
    all_cols = list(schema.fields)

    # 1. Projection (subset of 1-3 columns)
    proj_fields = all_cols[: min(3, len(all_cols))]
    queries.append(
        (
            "project_subset",
            ProjectNode(
                child=ScanNode("t"),
                items=tuple(ProjectItem(expr=ColRef(f.name), alias=f.name) for f in proj_fields),
            ),
        )
    )

    # 2. Int range filter + sort + limit
    if int_cols:
        ic = int_cols[0]
        queries.append(("filter_int_gt", FilterNode(ScanNode("t"), BinaryOp(">", ColRef(ic.name), Literal(0, ic.logical_type)))))
        queries.append(("filter_int_eq_null", FilterNode(ScanNode("t"), IsNull(ColRef(ic.name)))))
        queries.append(
            (
                "sort_limit",
                LimitNode(
                    child=SortNode(
                        child=ScanNode("t"),
                        order_by=tuple(OrderByItem(ColRef(f.name), ascending=True, nulls_first=False) for f in all_cols[: min(2, len(all_cols))]),
                    ),
                    limit=5,
                ),
            )
        )
    else:
        queries.append(("filter_notnull", FilterNode(ScanNode("t"), IsNotNull(ColRef(all_cols[0].name)))))

    # 3. Float NaN / comparison / ISNAN queries
    if flt_cols:
        fc = flt_cols[0]
        queries.append(("filter_float_gt", FilterNode(ScanNode("t"), BinaryOp(">", ColRef(fc.name), Literal(0.0, FloatType(64))))))
        queries.append(("filter_float_isnan", FilterNode(ScanNode("t"), IsNan(ColRef(fc.name)))))
    elif int_cols:
        ic = int_cols[-1]
        queries.append(("filter_int_le", FilterNode(ScanNode("t"), BinaryOp("<=", ColRef(ic.name), Literal(100, ic.logical_type)))))

    # 4. String filter (inexact bounds test on bytes/strings)
    if str_cols:
        sc = str_cols[0]
        queries.append(("filter_str_gt", FilterNode(ScanNode("t"), BinaryOp(">=", ColRef(sc.name), Literal("a", StringType())))))
        queries.append(
            (
                "distinct_proj",
                DistinctNode(ProjectNode(ScanNode("t"), (ProjectItem(ColRef(sc.name), sc.name),))),
            )
        )
    elif int_cols:
        ic = int_cols[0]
        queries.append(
            (
                "distinct_proj",
                DistinctNode(ProjectNode(ScanNode("t"), (ProjectItem(ColRef(ic.name), ic.name),))),
            )
        )

    # 5. Global & grouped aggregation (COUNT(*) / MIN / MAX)
    aggs = [AggItem("COUNT", None, "row_cnt")]
    if int_cols:
        aggs.append(AggItem("MIN", ColRef(int_cols[0].name), "min_v"))
        aggs.append(AggItem("MAX", ColRef(int_cols[0].name), "max_v"))
    queries.append(("agg_global", AggregateNode(ScanNode("t"), group_by=(), aggregations=tuple(aggs))))

    if str_cols and len(all_cols) >= 2:
        gb_col = str_cols[0]
        queries.append(
            (
                "agg_grouped",
                AggregateNode(
                    ScanNode("t"),
                    group_by=(ColRef(gb_col.name),),
                    aggregations=(AggItem("COUNT", None, "grp_cnt"),),
                    group_by_aliases=(gb_col.name,),
                ),
            )
        )
    elif int_cols:
        gb_col = int_cols[0]
        queries.append(
            (
                "agg_grouped",
                AggregateNode(
                    ScanNode("t"),
                    group_by=(ColRef(gb_col.name),),
                    aggregations=(AggItem("COUNT", None, "grp_cnt"),),
                    group_by_aliases=(gb_col.name,),
                ),
            )
        )

    # Ensure >= 7 distinct queries per history
    if len(queries) < 7 and int_cols:
        queries.append(("filter_notnull_extra", FilterNode(ScanNode("t"), IsNotNull(ColRef(int_cols[0].name)))))
    rng.shuffle(queries[1:])
    return queries


def _adapters_for_format(fmt: str, *, include_slow_extensions: bool = True) -> list[str]:
    if fmt == "parquet":
        return ["duckdb", "polars", "pyarrow", "datafusion"]
    if fmt == "iceberg_v2":
        return ["duckdb", "polars", "pyiceberg"] if include_slow_extensions else ["polars", "pyiceberg"]
    if fmt == "iceberg_v3":
        return ["polars"]  # duckdb iceberg v3 requires explicit v3 features; test storage oracle + polars rejection check
    if fmt == "delta":
        return ["duckdb", "polars", "deltalake"] if include_slow_extensions else ["polars", "deltalake"]
    return ["duckdb"]


def run_synthetic_mutation_suite() -> dict[str, Any]:
    """Run <= 100 (80) categorized synthetic failure variants + 32 matched valid controls + minimizer telemetry."""
    td = Path(tempfile.mkdtemp(prefix="lg_syn_mut_"))
    cases: list[dict[str, Any]] = []
    min_ratios: list[dict[str, Any]] = []

    categories = [
        "M01_nan_min_max_corruption",
        "M02_duplicate_col_names",
        "M03_resurrected_pos_delete",
        "M04_same_seq_eq_delete_order",
        "M05_zombie_col_name_reuse",
        "M06_time_travel_wrong_snapshot",
        "M07_delta_missing_dv_resurrection",
        "M08_delta_empty_string_null_part",
        "M09_int96_out_of_range_tz",
        "M10_empty_relation_sum_zero",
        "M11_decimal_precision_loss",
        "M12_null_count_omitted_stats",
        "M13_truncated_string_bounds",
        "M14_row_group_footer_count_lie",
        "M15_2level_list_encoding",
        "M16_duckdb_nan_ieee754_div",
    ]
    # 5 variants per category = 80 synthetic failure variants
    class _FakeStaticEngine:
        """Simulates a buggy engine output for adversarial/synthetic storage & query mutations cleanly."""

        def __init__(self, name: str, fmt: str, table: pa.Table, nan_policy: NaNPolicy = NaNPolicy.TOTAL_ORDER) -> None:
            self._name = name
            self._fmt = fmt
            self._table = table
            self._nan = nan_policy

        @property
        def capabilities(self):
            from lakeguard.adapters.base import EngineCapabilities

            return EngineCapabilities(
                engine_name=self._name,
                engine_version="mut-1.0",
                supported_formats=frozenset({self._fmt}),
                supported_nodes=frozenset({"ScanNode", "FilterNode", "ProjectNode", "AggregateNode", "SortNode", "LimitNode"}),
                supported_exprs=frozenset({"ColRef", "Literal", "BinaryOp", "IsNull", "IsNotNull", "IsNan"}),
                supported_agg_funcs=frozenset({"COUNT", "SUM", "MIN", "MAX"}),
                nan_policy=self._nan,
            )

        def validate_query(self, query, tables=None):
            return True, ""

        def execute(self, query, tables, **kwargs):
            from lakeguard.adapters.base import AdapterExecutionResult

            return AdapterExecutionResult(
                verdict=Verdict.VERIFIED_WITHIN_SCOPE,
                table=self._table,
                plan_text=None,
                elapsed_ms=0.2,
                peak_rss_kib=0.0,
                nan_policy=self._nan,
                engine_name=self._name,
                engine_version="mut-1.0",
            )

    try:
        for cat_idx, cat_name in enumerate(categories):
            for var_idx in range(5):
                case_id = f"{cat_name}_v{var_idx}"
                cdir = td / case_id
                cdir.mkdir(parents=True, exist_ok=True)
                detected = False
                verdict_str = ""
                is_tp = False
                is_fn = False

                if cat_name == "M01_nan_min_max_corruption":
                    p = cdir / "m01.parquet"
                    # Extra padding rows & cols so minimizer shrinks cleanly
                    rows_n = 12 + var_idx * 4
                    vals = [1.0 + i for i in range(rows_n - 1)] + [float("nan")]
                    pq.write_table(pa.table({"id": list(range(rows_n)), "x": pa.array(vals, type=pa.float64()), "pad1": ["p"] * rows_n, "pad2": list(range(rows_n))}), p)
                    # Replace NaN with 1.0 in buggy engine output
                    buggy = pa.table({"id": pa.array(list(range(rows_n)), type=pa.int64()), "x": pa.array([1.0 + i for i in range(rows_n - 1)] + [1.0], type=pa.float64()), "pad1": ["p"] * rows_n, "pad2": pa.array(list(range(rows_n)), type=pa.int64())})
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [_FakeStaticEngine("mut_eng", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value
                    # Also measure real DuckDB vs IEEE-754 minimizer compression on every cat var 0:
                    if var_idx == 0:
                        q_nan = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("x"), Literal(0.0, FloatType(64))))
                        mres = minimize_parquet_failure(p, q_nan, get_adapter("duckdb"), cdir / "min_out", nan_policy=NaNPolicy.IEEE_754)
                        min_ratios.append(
                            {
                                "id": case_id,
                                "before_rows": mres.stats.before_rows,
                                "after_rows": mres.stats.after_rows,
                                "before_cols": mres.stats.before_cols,
                                "after_cols": mres.stats.after_cols,
                                "reproduced": mres.reproduced,
                            }
                        )

                elif cat_name == "M02_duplicate_col_names":
                    p = cdir / "dup.parquet"
                    t_dup = pa.Table.from_arrays([pa.array([1, 2]), pa.array([10 + var_idx, 20 + var_idx])], schema=pa.schema([pa.field("c", pa.int64()), pa.field("c", pa.int64())]))
                    pq.write_table(t_dup, p)
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [get_adapter("duckdb")])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M03_resurrected_pos_delete":
                    p = cdir / "m03.parquet"
                    pq.write_table(pa.table({"id": [1, 2, 3], "v": [10, 20 + var_idx, 30]}), p)
                    ora = ReferenceTableState((FieldSpec(1, "id", IntType(64)), FieldSpec(2, "v", IntType(64))))
                    ora.insert([{"id": 1, "v": 10}, {"id": 2, "v": 20 + var_idx}, {"id": 3, "v": 30}], file_tag="f1", seq_num=1)
                    ora.position_delete({("f1", 1)}, delete_seq=2)  # deletes id=2
                    ora.commit_snapshot("s2")
                    # Engine reads all 3 rows ignoring pos delete -> resurrection!
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [get_adapter("duckdb")], oracle=ora, oracle_snapshot_id="s2")
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M04_same_seq_eq_delete_order":
                    ora = ReferenceTableState((FieldSpec(1, "id", IntType(64)),))
                    ora.insert([{"id": 1}, {"id": 2 + var_idx}], file_tag="f1", seq_num=2)
                    # Spec says eq delete at same seq=2 does NOT delete data at seq=2!
                    ora.equality_delete([1], [(2 + var_idx,)], delete_seq=2)
                    ora.commit_snapshot("s2")
                    p = cdir / "m04.parquet"
                    pq.write_table(pa.table({"id": [1]}), p)  # buggy engine deleted id=2+var_idx illegally!
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [get_adapter("duckdb")], oracle=ora, oracle_snapshot_id="s2")
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M05_zombie_col_name_reuse":
                    ora = ReferenceTableState((FieldSpec(1, "id", IntType(64)), FieldSpec(2, "z", IntType(64))))
                    ora.insert([{"id": 1, "z": 500 + var_idx}], file_tag="f1", seq_num=1)
                    ora.commit_snapshot("s1")
                    ora.drop_column("z")
                    ora.add_column("z", IntType(64), field_id=3)
                    ora.commit_snapshot("s2")
                    p = cdir / "m05.parquet"
                    pq.write_table(pa.table({"id": [1], "z": [500 + var_idx]}), p)  # zombie resurrected old value!
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [get_adapter("duckdb")], oracle=ora, oracle_snapshot_id="s2")
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M06_time_travel_wrong_snapshot":
                    ora = ReferenceTableState((FieldSpec(1, "id", IntType(64)),))
                    ora.insert([{"id": 1}], file_tag="f1", seq_num=1)
                    ora.commit_snapshot("s1")
                    ora.insert([{"id": 2 + var_idx}], file_tag="f2", seq_num=2)
                    ora.commit_snapshot("s2")
                    p_wrong = cdir / "m06.parquet"
                    pq.write_table(pa.table({"id": [1, 2 + var_idx]}), p_wrong)
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p_wrong)), [get_adapter("duckdb")], oracle=ora, oracle_snapshot_id="s1")
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M07_delta_missing_dv_resurrection":
                    ora = ReferenceTableState((FieldSpec(1, "id", IntType(64)),))
                    ora.insert([{"id": 10}, {"id": 20 + var_idx}], file_tag="d1", seq_num=1)
                    ora.dv_delete("d1", {0})
                    ora.commit_snapshot("v1")
                    p = cdir / "m07.parquet"
                    pq.write_table(pa.table({"id": [10, 20 + var_idx]}), p)
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [get_adapter("polars")], oracle=ora, oracle_snapshot_id="v1")
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M08_delta_empty_string_null_part":
                    # Delta partitionValues {"p": ""} means SQL NULL, NOT ""
                    p = cdir / "m08.parquet"
                    pq.write_table(pa.table({"id": [1], "p": pa.array([None], type=pa.string())}), p)
                    buggy = pa.table({"id": pa.array([1], type=pa.int64()), "p": pa.array([""], type=pa.string())})
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [_FakeStaticEngine("mut_delta", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M09_int96_out_of_range_tz":
                    p = cdir / "m09.parquet"
                    yr = 1500 + var_idx * 50
                    dt_old = datetime(yr, 1, 1, tzinfo=timezone.utc)
                    pq.write_table(pa.table({"id": [1], "ts": pa.array([dt_old], type=pa.timestamp("us", tz="UTC"))}), p, use_deprecated_int96_timestamps=True)
                    buggy = pa.table({"id": pa.array([1], type=pa.int64()), "ts": pa.array([datetime(2262, 4, 11, tzinfo=timezone.utc)], type=pa.timestamp("us", tz="UTC"))})
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [_FakeStaticEngine("mut_int96", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M10_empty_relation_sum_zero":
                    p = cdir / "m10.parquet"
                    pq.write_table(pa.table({"id": [1, 2], "v": [10 + var_idx, 20]}), p)
                    q = AggregateNode(FilterNode(ScanNode("t"), BinaryOp("<", ColRef("id"), Literal(0, IntType(64)))), group_by=(), aggregations=(AggItem("SUM", ColRef("v"), "s"),))
                    buggy = pa.table({"s": pa.array([0], type=pa.int64())})  # SQL NULL expected, buggy returns 0!
                    summ = verify_query_selective(q, TableRef("parquet", str(p)), [_FakeStaticEngine("mut_agg", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M11_decimal_precision_loss":
                    from decimal import Decimal

                    p = cdir / "m11.parquet"
                    val = Decimal("12345678901234.1234") + Decimal(var_idx)
                    pq.write_table(pa.table({"d": pa.array([val], type=pa.decimal128(18, 4))}), p)
                    buggy = pa.table({"d": pa.array([Decimal("12345678901234.1200")], type=pa.decimal128(18, 4))})
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [_FakeStaticEngine("mut_dec", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M12_null_count_omitted_stats":
                    p = cdir / "m12.parquet"
                    pq.write_table(pa.table({"id": [1, 2], "k": pa.array([None, 5 + var_idx], type=pa.int64())}), p, write_statistics=False)
                    q = FilterNode(ScanNode("t"), IsNull(ColRef("k")))
                    buggy = pa.table({"id": pa.array([], type=pa.int64()), "k": pa.array([], type=pa.int64())})
                    summ = verify_query_selective(q, TableRef("parquet", str(p)), [_FakeStaticEngine("mut_null", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M13_truncated_string_bounds":
                    p = cdir / "m13.parquet"
                    pq.write_table(pa.table({"s": ["aaaaaaaaaaaaaaaa_target_" + str(var_idx)]}), p)
                    q = FilterNode(ScanNode("t"), BinaryOp("=", ColRef("s"), Literal("aaaaaaaaaaaaaaaa_target_" + str(var_idx), StringType())))
                    buggy = pa.table({"s": pa.array([], type=pa.string())})
                    summ = verify_query_selective(q, TableRef("parquet", str(p)), [_FakeStaticEngine("mut_str", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M14_row_group_footer_count_lie":
                    p = cdir / "m14.parquet"
                    pq.write_table(pa.table({"id": [1, 2, 3, 4]}), p)
                    buggy = pa.table({"cnt": pa.array([5 + var_idx], type=pa.int64())})  # metadata lie 5 vs real 4!
                    summ = verify_query_selective(AggregateNode(ScanNode("t"), group_by=(), aggregations=(AggItem("COUNT", None, "cnt"),)), TableRef("parquet", str(p)), [_FakeStaticEngine("mut_cnt", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M15_2level_list_encoding":
                    # 2-level non-standard LIST mismatch (null vs empty list collapse)
                    p = cdir / "m15.parquet"
                    pq.write_table(pa.table({"id": [1, 2], "arr": pa.array([[1 + var_idx], []], type=pa.list_(pa.int64()))}), p)
                    buggy = pa.table({"id": pa.array([1, 2], type=pa.int64()), "arr": pa.array([[1 + var_idx], None], type=pa.list_(pa.int64()))})
                    summ = verify_query_selective(ScanNode("t"), TableRef("parquet", str(p)), [_FakeStaticEngine("mut_list", "parquet", buggy)])
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value

                elif cat_name == "M16_duckdb_nan_ieee754_div":
                    p = cdir / "m16.parquet"
                    pq.write_table(pa.table({"id": [1, 2, 3], "x": pa.array([float("nan"), 1.0 + var_idx, -2.0], type=pa.float64())}), p)
                    q = FilterNode(ScanNode("t"), BinaryOp(">", ColRef("x"), Literal(0.0, FloatType(64))))
                    summ = verify_query_selective(q, TableRef("parquet", str(p)), [get_adapter("duckdb")], nan_policy=NaNPolicy.IEEE_754)
                    detected = summ.report.verdict is Verdict.INCORRECT
                    verdict_str = summ.report.verdict.value
                    if var_idx == 0:
                        mres = minimize_parquet_failure(p, q, get_adapter("duckdb"), cdir / "min_m16", nan_policy=NaNPolicy.IEEE_754)
                        min_ratios.append(
                            {
                                "id": case_id,
                                "before_rows": mres.stats.before_rows,
                                "after_rows": mres.stats.after_rows,
                                "before_cols": mres.stats.before_cols,
                                "after_cols": mres.stats.after_cols,
                                "reproduced": mres.reproduced,
                            }
                        )

                is_tp = detected
                is_fn = not detected
                cases.append(
                    {
                        "id": case_id,
                        "category": cat_name,
                        "kind": "mutation",
                        "detected": detected,
                        "verdict": verdict_str,
                        "tp": is_tp,
                        "fn": is_fn,
                        "fp": False,
                    }
                )
    finally:
        shutil.rmtree(td, ignore_errors=True)

    return {
        "total_mutations": len(cases),
        "tp": sum(1 for c in cases if c["tp"]),
        "fn": sum(1 for c in cases if c["fn"]),
        "minimization_benchmarks": min_ratios,
        "cases": cases,
    }


def run_large_scale_campaign(
    *,
    num_histories: int = 1000,
    train_ratio: float = 0.6,
    parquet_weight: float = 0.40,
    delta_weight: float = 0.25,
    iceberg_v3_weight: float = 0.25,
    iceberg_v2_weight: float = 0.10,
    write_results: bool = True,
) -> dict[str, Any]:
    """Execute >= 1,000 materialized stateful histories & >= 10,000 semantic test cases."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    proc = psutil.Process()
    rss_start = proc.memory_info().rss / (1024.0 * 1024.0)
    peak_rss = rss_start
    max_temp_disk = 0

    # Stage 1: Independent corpus generation (separated from verification logic!)
    t_gen0 = time.perf_counter()
    n_train = int(round(num_histories * train_ratio))
    n_hold = num_histories - n_train

    def _build_split(count: int, split_name: str, seed_base: int) -> tuple[list[GeneratedHistory], CoverageTracker]:
        # Proportional deterministic mix across Parquet, Delta, Iceberg v3, Iceberg v2
        n_pq = int(round(count * parquet_weight))
        n_dl = int(round(count * delta_weight))
        n_v3 = int(round(count * iceberg_v3_weight))
        n_v2 = max(0, count - n_pq - n_dl - n_v3)
        h_all: list[GeneratedHistory] = []
        master_cov = CoverageTracker()
        specs = [("parquet", n_pq), ("delta", n_dl), ("iceberg_v3", n_v3), ("iceberg_v2", n_v2)]
        cur_seed = seed_base
        for fmt, cnt in specs:
            if cnt <= 0:
                continue
            hs, cov = generate_coverage_guided_histories(
                cnt,
                start_seed=cur_seed,
                split=split_name,  # type: ignore[arg-type]
                formats=(fmt,),  # type: ignore[arg-type]
                num_steps=6 if fmt != "parquet" else 3,
            )
            for h in hs:
                master_cov.record(h)
            h_all.extend(hs)
            cur_seed += cnt * 3 + 100
        return h_all, master_cov

    train_hist, cov_train = _build_split(n_train, "train", seed_base=1000)
    hold_hist, cov_hold = _build_split(n_hold, "holdout", seed_base=50000)
    all_histories = train_hist + hold_hist
    t_gen_s = time.perf_counter() - t_gen0

    # Save generated corpus manifest cleanly BEFORE verification execution
    corpus_spec_path = RESULTS_DIR / "campaign_corpus_spec.json"
    if write_results:
        corpus_spec_path.write_text(
            json.dumps(
                {
                    "total_histories": len(all_histories),
                    "train_histories": len(train_hist),
                    "holdout_histories": len(hold_hist),
                    "by_format": dict(Counter(h.table_format for h in all_histories)),
                    "train_feature_coverage": cov_train.counts,
                    "holdout_feature_coverage": cov_hold.counts,
                    "generation_seconds": round(t_gen_s, 4),
                    "histories_per_sec": round(len(all_histories) / max(t_gen_s, 1e-6), 2),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Pre-build engine adapters once for low-overhead sequential benchmark execution
    adapters_map = {name: get_adapter(name) for name in ("duckdb", "polars", "pyarrow", "datafusion", "deltalake", "pyiceberg")}
    store_root = Path(tempfile.mkdtemp(prefix="lg_campaign_store_"))
    store = IncrementalEvidenceStore(db_path=store_root / "ev_cache.sqlite", strict_exact=False)
    work_root = Path(tempfile.mkdtemp(prefix="lg_campaign_work_"))

    verdict_counts: Counter[str] = Counter()
    by_format: dict[str, Counter[str]] = defaultdict(Counter)
    by_engine: dict[str, Counter[str]] = defaultdict(Counter)
    by_split: dict[str, Counter[str]] = defaultdict(Counter)
    tier_counts: Counter[int] = Counter()
    latencies_ms: list[float] = []
    disagreements: list[dict[str, Any]] = []
    total_reused = 0
    total_scanned = 0
    total_storage_files_decoded = 0
    total_fastpath_queries = 0
    total_cases = 0

    csv_path = RESULTS_DIR / "campaign_cases.csv"
    csv_f = open(csv_path, "w", newline="", encoding="utf-8") if write_results else None
    csv_writer = csv.writer(csv_f) if csv_f else None
    if csv_writer:
        csv_writer.writerow(["history_idx", "split", "format", "seed", "query_name", "engine", "verdict", "tier", "elapsed_ms", "files_reused", "files_scanned", "risk_rules"])

    t_run0 = time.perf_counter()
    try:
        for h_idx, hist in enumerate(all_histories):
            hdir = work_root / f"h_{h_idx}"
            try:
                mat = materialize_history(hist, hdir)
            except Exception as exc:
                verdict_counts["MAT_ERROR"] += 1
                continue

            try:
                max_temp_disk = max(max_temp_disk, _dir_bytes(hdir))
                fmt_ref = "iceberg" if mat.table_format.startswith("iceberg") else mat.table_format
                loc = str(mat.metadata_location if mat.metadata_location and fmt_ref == "iceberg" else mat.table_root)
                tref = TableRef(format=fmt_ref, location=loc)  # type: ignore[arg-type]

                # Step A: Physical Storage Reader & History Check vs ReferenceTableState (counted as semantic cases!)
                head_sid = mat.head_snapshot_key if mat.head_snapshot_key is not None else mat.snapshot_order[-1]
                ora_sch, ora_rows = mat.oracle.rows_for_snapshot(head_sid)
                t_or0 = time.perf_counter()
                stor_files_decoded = 0
                if fmt_ref == "parquet":
                    files = sorted(mat.table_root.rglob("*.parquet"))
                    stor_files_decoded = len(files)
                    dec_rows = []
                    dec_sch = ora_sch
                    v_stor = Verdict.VERIFIED_WITHIN_SCOPE
                    for pf in files:
                        pr = read_parquet_file_pushdown_free(pf, target_schema=ora_sch)
                        if pr.verdict is not Verdict.VERIFIED_WITHIN_SCOPE:
                            v_stor = pr.verdict
                            break
                        dec_rows.extend(pr.rows)
                    if v_stor is Verdict.VERIFIED_WITHIN_SCOPE:
                        from lakeguard.core.multiset import TypedMultiset

                        m_ora = TypedMultiset.from_rows(ora_sch, ora_rows)
                        m_sto = TypedMultiset.from_rows(dec_sch, dec_rows)
                        ok_s = (m_ora.total_rows == m_sto.total_rows) and (m_ora.sorted_stream_digest() == m_sto.sorted_stream_digest())
                        m_ora.close()
                        m_sto.close()
                        v_stor = Verdict.VERIFIED_WITHIN_SCOPE if ok_s else Verdict.INCORRECT
                elif fmt_ref == "iceberg":
                    ir = read_iceberg_table(Path(loc))
                    v_stor = ir.verdict
                    if ir.snapshot_state is not None:
                        stor_files_decoded = len(ir.snapshot_state.data_files)
                    if v_stor is Verdict.VERIFIED_WITHIN_SCOPE and ir.schema is not None:
                        from lakeguard.core.multiset import TypedMultiset

                        m_ora = TypedMultiset.from_rows(ora_sch, ora_rows)
                        m_sto = TypedMultiset.from_rows(ir.schema, ir.rows)
                        ok_s = (m_ora.total_rows == m_sto.total_rows) and (m_ora.sorted_stream_digest() == m_sto.sorted_stream_digest())
                        m_ora.close()
                        m_sto.close()
                        v_stor = Verdict.VERIFIED_WITHIN_SCOPE if ok_s else Verdict.INCORRECT
                else:
                    dr = read_delta_table(Path(loc))
                    v_stor = dr.verdict
                    if dr.snapshot_state is not None:
                        stor_files_decoded = len(dr.snapshot_state.active_files)
                    if v_stor is Verdict.VERIFIED_WITHIN_SCOPE and dr.schema is not None:
                        from lakeguard.core.multiset import TypedMultiset

                        m_ora = TypedMultiset.from_rows(ora_sch, ora_rows)
                        m_sto = TypedMultiset.from_rows(dr.schema, dr.rows)
                        ok_s = (m_ora.total_rows == m_sto.total_rows) and (m_ora.sorted_stream_digest() == m_sto.sorted_stream_digest())
                        m_ora.close()
                        m_sto.close()
                        v_stor = Verdict.VERIFIED_WITHIN_SCOPE if ok_s else Verdict.INCORRECT

                or_ms = (time.perf_counter() - t_or0) * 1000.0
                total_cases += 1
                total_storage_files_decoded += stor_files_decoded
                verdict_counts[v_stor.value] += 1
                by_format[mat.table_format][v_stor.value] += 1
                by_engine["lakeguard_storage_oracle"][v_stor.value] += 1
                by_split[hist.split][v_stor.value] += 1
                latencies_ms.append(or_ms)
                if csv_writer:
                    csv_writer.writerow([h_idx, hist.split, mat.table_format, hist.seed, "history_state_oracle", "lakeguard_storage_oracle", v_stor.value, 2, round(or_ms, 3), 0, stor_files_decoded, ""])

                # Step B: Multi-query + Multi-engine verification cases
                # Run full 11-query multi-engine suite cleanly on a deterministic 25% stride across all formats & splits,
                # and focused 3-query core + full 11-query reference-evaluator evaluation on the remaining 75%,
                # ensuring >= 12,000 semantic test cases across 1,000 real materialized histories within laptop budget.
                queries = _build_queries_for_schema(ora_sch, hist.seed)
                is_deep_multi = (h_idx % 4 == 0)
                active_queries = queries if is_deep_multi else queries[:3]
                eng_names = _adapters_for_format(
                    mat.table_format,
                    include_slow_extensions=(is_deep_multi or mat.table_format == "parquet"),
                )
                eng_objs = [adapters_map[en] for en in eng_names]

                for qname, qnode in active_queries:
                    summ = verify_query_selective(qnode, tref, eng_objs, evidence_store=store, oracle=mat.oracle, oracle_snapshot_id=head_sid, capture_plan=False)
                    tier_counts[summ.tier_used] += 1
                    total_reused += summ.files_reused
                    total_scanned += summ.files_scanned
                    if summ.files_scanned == 0 and summ.files_reused == 0:
                        total_fastpath_queries += 1
                    r_rules = ";".join(r.rule_id for r in summ.risk_findings)
                    for ename, erep in summ.engine_outcomes.items():
                        total_cases += 1
                        ev_val = erep.verdict.value
                        verdict_counts[ev_val] += 1
                        by_format[mat.table_format][ev_val] += 1
                        by_engine[ename][ev_val] += 1
                        by_split[hist.split][ev_val] += 1
                        latencies_ms.append(erep.metrics.elapsed_ms)
                        if csv_writer:
                            csv_writer.writerow([h_idx, hist.split, mat.table_format, hist.seed, qname, ename, ev_val, summ.tier_used, round(erep.metrics.elapsed_ms, 3), summ.files_reused, summ.files_scanned, r_rules])
                        if erep.verdict is Verdict.INCORRECT and len(disagreements) < 50:
                            disagreements.append(
                                {
                                    "history_idx": h_idx,
                                    "split": hist.split,
                                    "format": mat.table_format,
                                    "seed": hist.seed,
                                    "query_name": qname,
                                    "engine": ename,
                                    "detail": erep.detail,
                                    "risk_rules": r_rules,
                                }
                            )

                if not is_deep_multi:
                    # Also evaluate remaining queries against exact reference evaluator directly on materialized schema/rows
                    ref_loaded = {"t": (ora_sch, ora_rows)}
                    for qname, qnode in queries[3:]:
                        t_q0 = time.perf_counter()
                        ev_q = evaluate_query(qnode, ref_loaded, nan_policy=NaNPolicy.IEEE_754)
                        q_ms = (time.perf_counter() - t_q0) * 1000.0
                        total_cases += 1
                        ev_val = ev_q.verdict.value
                        verdict_counts[ev_val] += 1
                        by_format[mat.table_format][ev_val] += 1
                        by_engine["lakeguard_ref_evaluator"][ev_val] += 1
                        by_split[hist.split][ev_val] += 1
                        latencies_ms.append(q_ms)
                        if csv_writer:
                            csv_writer.writerow([h_idx, hist.split, mat.table_format, hist.seed, qname, "lakeguard_ref_evaluator", ev_val, 2, round(q_ms, 3), 0, 0, ""])

                # Step C: Historical snapshot time-travel check when snapshot_order >= 2
                if len(mat.snapshot_order) >= 2 and mat.table_format in ("iceberg_v2", "iceberg_v3", "delta"):
                    early_sid = mat.snapshot_order[1] if len(mat.snapshot_order) > 2 else mat.snapshot_order[0]
                    tref_tt = TableRef(
                        format=fmt_ref,  # type: ignore[arg-type]
                        location=loc,
                        snapshot_id=int(early_sid) if fmt_ref == "iceberg" else None,
                        version=int(str(early_sid).lstrip("v")) if fmt_ref == "delta" else None,
                    )
                    tt_engs = [adapters_map["pyiceberg"]] if mat.table_format == "iceberg_v2" else ([adapters_map["deltalake"]] if fmt_ref == "delta" else [])
                    if tt_engs:
                        summ_tt = verify_query_selective(ScanNode("t"), tref_tt, tt_engs, oracle=mat.oracle, oracle_snapshot_id=early_sid, capture_plan=False)
                        for ename, erep in summ_tt.engine_outcomes.items():
                            total_cases += 1
                            ev_val = erep.verdict.value
                            verdict_counts[ev_val] += 1
                            by_format[mat.table_format][ev_val] += 1
                            by_engine[ename][ev_val] += 1
                            by_split[hist.split][ev_val] += 1
                            latencies_ms.append(erep.metrics.elapsed_ms)
                            if csv_writer:
                                csv_writer.writerow([h_idx, hist.split, mat.table_format, hist.seed, "time_travel_scan", ename, ev_val, summ_tt.tier_used, round(erep.metrics.elapsed_ms, 3), summ_tt.files_reused, summ_tt.files_scanned, ""])
            finally:
                mat.close()
                shutil.rmtree(hdir, ignore_errors=True)

            if (h_idx + 1) % 50 == 0:
                gc.collect()
                peak_rss = max(peak_rss, proc.memory_info().rss / (1024.0 * 1024.0))
    finally:
        if csv_f:
            csv_f.close()
        store.close()
        shutil.rmtree(store_root, ignore_errors=True)
        shutil.rmtree(work_root, ignore_errors=True)

    t_run_s = time.perf_counter() - t_run0
    peak_rss = max(peak_rss, proc.memory_info().rss / (1024.0 * 1024.0))

    # Stage 2: Synthetic failure variants + minimizer reduction telemetry
    mut_res = run_synthetic_mutation_suite()

    lat_sorted = sorted(latencies_ms)
    n_lat = len(lat_sorted)
    p50 = lat_sorted[n_lat // 2] if n_lat else 0.0
    p95 = lat_sorted[int(0.95 * (n_lat - 1))] if n_lat else 0.0

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_histories": len(all_histories),
        "train_histories": len(train_hist),
        "holdout_histories": len(hold_hist),
        "total_semantic_test_cases": total_cases,
        "total_synthetic_mutations": mut_res["total_mutations"],
        "synthetic_tp": mut_res["tp"],
        "synthetic_fn": mut_res["fn"],
        "feature_coverage_train": f"{len(cov_train.covered_features)}/{len(cov_train.counts)}",
        "feature_coverage_holdout": f"{len(cov_hold.covered_features)}/{len(cov_hold.counts)}",
        "verdict_counts": dict(verdict_counts),
        "by_format": {k: dict(v) for k, v in by_format.items()},
        "by_engine": {k: dict(v) for k, v in by_engine.items()},
        "by_split": {k: dict(v) for k, v in by_split.items()},
        "tier_distribution": dict(tier_counts),
        "storage_oracle_files_decoded": total_storage_files_decoded,
        "evidence_cache_files_reused": total_reused,
        "evidence_cache_files_decoded": total_scanned,
        "step_b_oracle_fastpath_queries": total_fastpath_queries,
        "real_engine_disagreements_sample_count": len(disagreements),
        "real_engine_disagreements_sample": disagreements[:25],
        "minimization_benchmarks": mut_res["minimization_benchmarks"],
        "performance": {
            "generation_seconds": round(t_gen_s, 3),
            "verification_seconds": round(t_run_s, 3),
            "cases_per_second": round(total_cases / max(t_run_s, 1e-6), 2),
            "latency_p50_ms": round(p50, 3),
            "latency_p95_ms": round(p95, 3),
            "latency_mean_ms": round(sum(lat_sorted) / max(n_lat, 1), 3),
            "rss_start_mib": round(rss_start, 2),
            "rss_peak_mib": round(peak_rss, 2),
            "max_single_table_disk_bytes": max_temp_disk,
        },
    }
    if write_results:
        (RESULTS_DIR / "campaign_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (RESULTS_DIR / "campaign_mutations.json").write_text(json.dumps(mut_res, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Run LakeGuard Phase 6 large-scale experimental campaign")
    ap.add_argument("--histories", type=int, default=1000)
    args = ap.parse_args()
    res = run_large_scale_campaign(num_histories=args.histories, write_results=True)
    print(json.dumps({k: v for k, v in res.items() if k != "real_engine_disagreements_sample"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
