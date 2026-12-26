"""Concrete failure cases, valid controls, and multi-snapshot builders for Phase 2 gate evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable
import uuid

import deltalake as dl
import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.manifest import (
    DataFile,
    DataFileContent,
    FileFormat,
    ManifestContent,
    ManifestEntry,
    ManifestEntryStatus,
    ManifestWriterV2,
    write_manifest_list,
)
from pyiceberg.partitioning import PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import Table as IcebergTable
from pyiceberg.table.snapshots import Operation, Snapshot, Summary
from pyiceberg.table.update import AddSnapshotUpdate, AssertRefSnapshotId, SetSnapshotRefUpdate
from pyiceberg.table.refs import MAIN_BRANCH, SnapshotRefType
from pyiceberg.typedef import Record
from pyiceberg.types import DecimalType, DoubleType, IntegerType, LongType, NestedField, StringType

from .common import NaNPolicy, ScenarioResult, Verdict, aggregate_verdicts
from .engines import FilterPredicate, query_parquet_engine
from .proto_a_stateless import (
    ProtoAConfig,
    run_parquity_matrix_baseline,
    run_parquity_scan_baseline,
    run_proto_a_matrix,
    run_proto_a_scan_directory,
)
from .proto_b_stateful import (
    ReferenceColumn,
    ReferenceTableState,
    verify_delta_engines_full,
    verify_iceberg_engines_full,
    verify_parquet_engines_against_reference,
)
from .proto_c_selective import (
    IncrementalEvidenceStore,
    verify_delta_selective,
    verify_iceberg_incremental,
    verify_parquet_selective,
)


class DeleteManifestWriterV2(ManifestWriterV2):
    """ManifestWriterV2 configured for Iceberg v2 delete manifests."""

    def content(self) -> ManifestContent:
        return ManifestContent.DELETES

    @property
    def _meta(self) -> dict[str, str]:
        return {**super()._meta, "content": "deletes"}


def commit_iceberg_delete_file(
    tbl: IcebergTable,
    delete_data_file: DataFile,
    *,
    summary_key: str,
    delete_count: int,
    extra_data_files: list[DataFile] | None = None,
) -> int:
    """Commit a valid Iceberg v2 delete manifest (and optional data manifest) onto `tbl`."""
    meta = tbl.metadata
    next_seq = meta.next_sequence_number()
    snap_id = meta.new_snapshot_id()
    parent_id = meta.current_snapshot_id
    parent_snap = meta.current_snapshot()
    existing_manifests = parent_snap.manifests(tbl.io) if parent_snap else []
    commit_uuid = uuid.uuid4()
    lp = tbl.location_provider()

    new_manifests = []
    if extra_data_files:
        data_manifest_path = lp.new_metadata_location(f"{commit_uuid}-d0.avro")
        with ManifestWriterV2(
            spec=tbl.spec(),
            schema=tbl.schema(),
            output_file=tbl.io.new_output(data_manifest_path),
            snapshot_id=snap_id,
            avro_compression="null",
        ) as dw:
            for dfile in extra_data_files:
                dw.add(
                    ManifestEntry.from_args(
                        status=ManifestEntryStatus.ADDED,
                        snapshot_id=snap_id,
                        sequence_number=None,
                        data_file=dfile,
                    )
                )
        new_manifests.append(dw.to_manifest_file())

    del_manifest_path = lp.new_metadata_location(f"{commit_uuid}-m0.avro")
    with DeleteManifestWriterV2(
        spec=tbl.spec(),
        schema=tbl.schema(),
        output_file=tbl.io.new_output(del_manifest_path),
        snapshot_id=snap_id,
        avro_compression="null",
    ) as wd:
        wd.add(
            ManifestEntry.from_args(
                status=ManifestEntryStatus.ADDED,
                snapshot_id=snap_id,
                sequence_number=None,
                data_file=delete_data_file,
            )
        )
    new_manifests.append(wd.to_manifest_file())

    ml_path = lp.new_metadata_location(f"snap-{snap_id}-0-{commit_uuid}.avro")
    with write_manifest_list(
        format_version=2,
        output_file=tbl.io.new_output(ml_path),
        snapshot_id=snap_id,
        parent_snapshot_id=parent_id,
        sequence_number=next_seq,
        avro_compression="null",
    ) as mlw:
        mlw.add_manifests([*new_manifests, *existing_manifests])

    snap = Snapshot(
        snapshot_id=snap_id,
        parent_snapshot_id=parent_id,
        manifest_list=ml_path,
        sequence_number=next_seq,
        summary=Summary(operation=Operation.DELETE, **{summary_key: str(delete_count)}),
        schema_id=meta.current_schema_id,
    )
    with tbl.transaction() as tx:
        tx._updates += (
            AddSnapshotUpdate(snapshot=snap),
            SetSnapshotRefUpdate(
                snapshot_id=snap_id,
                parent_snapshot_id=parent_id,
                ref_name=MAIN_BRANCH,
                type=SnapshotRefType.BRANCH,
            ),
        )
        tx._requirements += (AssertRefSnapshotId(snapshot_id=parent_id, ref=MAIN_BRANCH),)
    return snap_id


def _normalize_local_path(uri_or_path: str) -> Path:
    if uri_or_path.startswith("file:///"):
        return Path(uri_or_path[len("file:///") :])
    if uri_or_path.startswith("file://"):
        return Path(uri_or_path[len("file://") :])
    return Path(uri_or_path)


def _new_catalog(root: Path, name: str) -> SqlCatalog:
    wh = root / f"{name}_wh"
    wh.mkdir(parents=True, exist_ok=True)
    return SqlCatalog(name, **{"uri": f"sqlite:///{(root / f'{name}.db').as_posix()}", "warehouse": str(wh)})


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    """Definition of one failure case or valid control benchmark scenario."""

    scenario_id: str
    category: str
    expected_anomaly: bool
    description: str
    runner: Callable[[Path, bool], dict[str, ScenarioResult]]


def _is_detected(verdict: Verdict, *, allow_unsupported_as_detected: bool = False) -> bool:
    if verdict is Verdict.INCORRECT:
        return True
    if allow_unsupported_as_detected and verdict is Verdict.UNSUPPORTED:
        return True
    return False


def _make_result(
    spec: ScenarioSpec,
    prototype: str,
    verdict: Verdict,
    detail: str,
    elapsed_ms: float,
    peak_rss_mib: float,
    python_peak_kib: float,
    *,
    detected: bool,
    engine_outcomes: tuple[Any, ...] = (),
    extra: dict[str, Any] | None = None,
) -> ScenarioResult:
    return ScenarioResult(
        scenario_id=spec.scenario_id,
        category=spec.category,
        expected_anomaly=spec.expected_anomaly,
        prototype=prototype,
        detected=detected,
        verdict=verdict,
        detail=detail,
        elapsed_ms=elapsed_ms,
        peak_rss_mib=peak_rss_mib,
        python_peak_kib=python_peak_kib,
        engine_outcomes=tuple(engine_outcomes),
        extra=extra or {},
    )


def _run_f1_parquet_nan_rg_pushdown(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["F1_parquet_nan_rg_pushdown"]
    f1_dir = root / "f1_dir"
    f1_dir.mkdir(exist_ok=True)
    pq_path = f1_dir / "f1_nan_rg.parquet"
    tbl = pa.Table.from_batches([
        pa.record_batch({"id": [1, 2], "v": [float("nan"), -2.0]}),
        pa.record_batch({"id": [3, 4], "v": [5.0, float("nan")]}),
    ])
    pq.write_table(tbl, pq_path, row_group_size=2)

    oracle = ReferenceTableState([
        ReferenceColumn(1, "id", pa.int64()),
        ReferenceColumn(2, "v", pa.float64()),
    ])
    oracle.insert([
        {"id": 1, "v": float("nan")},
        {"id": 2, "v": -2.0},
        {"id": 3, "v": 5.0},
        {"id": 4, "v": float("nan")},
    ], file_tag="f1")
    oracle.commit_snapshot(1)
    pred = FilterPredicate("v", ">", 0.0)

    out: dict[str, ScenarioResult] = {}
    if include_parquity:
        pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(pq_path)
        out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=_is_detected(pv), extra=px)

    av, ad, ao, at, ar, ap = run_proto_a_scan_directory(f1_dir)
    out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=_is_detected(av), engine_outcomes=tuple(ao))

    bv, bd, bo, bt, br, bp = verify_parquet_engines_against_reference(
        pq_path, oracle, 1, predicate=pred, nan_policy=NaNPolicy.IEEE_754
    )
    out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=_is_detected(bv), engine_outcomes=tuple(bo))

    cv, cd, co, ct, cr, cp, cx = verify_parquet_selective(
        pq_path, oracle, 1, predicate=pred, nan_policy=NaNPolicy.IEEE_754
    )
    out["proto_c"] = _make_result(
        spec, "proto_c", cv, cd, ct, cr, cp,
        detected=_is_detected(cv) and ("R_NAN_PUSHDOWN" in cx.get("risk_flags", [])),
        engine_outcomes=tuple(co), extra=cx,
    )
    return out


def _run_f2_parquet_ts_tz_mutation(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["F2_parquet_ts_tz_mutation"]
    f2_dir = root / "f2_dir"
    f2_dir.mkdir(exist_ok=True)
    pq_path = f2_dir / "ts_tz.parquet"
    dt_utc = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    tbl = pa.table({
        "id": pa.array([1], type=pa.int64()),
        "ts_ny": pa.array([dt_utc], type=pa.timestamp("us", tz="America/New_York")),
    })
    pq.write_table(tbl, pq_path)

    oracle = ReferenceTableState([
        ReferenceColumn(1, "id", pa.int64()),
        ReferenceColumn(2, "ts_ny", pa.timestamp("us", tz="America/New_York")),
    ])
    oracle.insert([{"id": 1, "ts_ny": dt_utc}], file_tag="f2")
    oracle.commit_snapshot(1)

    out: dict[str, ScenarioResult] = {}
    if include_parquity:
        pv, pd, pt, pr, pp, px = run_parquity_matrix_baseline(tbl)
        out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=_is_detected(pv), extra=px)

    av, ad, ao, at, ar, ap = run_proto_a_matrix(tbl)
    out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=_is_detected(av), engine_outcomes=tuple(ao))

    bv, bd, bo, bt, br, bp = verify_parquet_engines_against_reference(
        pq_path, oracle, 1, allow_tz_utc_normalization=False
    )
    out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=_is_detected(bv), engine_outcomes=tuple(bo))

    cv, cd, co, ct, cr, cp, cx = verify_parquet_selective(
        pq_path, oracle, 1, allow_tz_utc_normalization=False, strict_tz_names=True
    )
    out["proto_c"] = _make_result(
        spec, "proto_c", cv, cd, ct, cr, cp,
        detected=_is_detected(cv) and ("R_TIMESTAMP_TZ" in cx.get("risk_flags", [])),
        engine_outcomes=tuple(co), extra=cx,
    )
    return out


def _run_f3_iceberg_nan_filter(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["F3_iceberg_nan_filter_divergence"]
    cat = _new_catalog(root, "f3")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.t",
            schema=Schema(
                NestedField(1, "id", LongType(), required=False),
                NestedField(2, "val", DoubleType(), required=False),
            ),
            properties={"format-version": "2"},
        )
        tbl.append(pa.table({"id": [1, 2, 3], "val": [1.0, float("nan"), -5.0]}))
        snap_id = tbl.current_snapshot().snapshot_id

        oracle = ReferenceTableState([
            ReferenceColumn(1, "id", pa.int64()),
            ReferenceColumn(2, "val", pa.float64()),
        ])
        oracle.insert([{"id": 1, "val": 1.0}, {"id": 2, "val": float("nan")}, {"id": 3, "val": -5.0}], file_tag="d1")
        oracle.commit_snapshot(snap_id)
        pred = FilterPredicate("val", ">", 0.0)

        out: dict[str, ScenarioResult] = {}
        data_dir = _normalize_local_path(tbl.location()) / "data"
        if include_parquity:
            pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(data_dir)
            out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=_is_detected(pv), extra=px)

        av, ad, ao, at, ar, ap = run_proto_a_scan_directory(data_dir)
        out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=_is_detected(av), engine_outcomes=tuple(ao))

        bv, bd, bo, bt, br, bp = verify_iceberg_engines_full(
            tbl, oracle, [snap_id], predicate=pred, nan_policy=NaNPolicy.IEEE_754
        )
        out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=_is_detected(bv), engine_outcomes=tuple(bo))

        cv, cd, co, ct, cr, cp, cx = verify_iceberg_incremental(
            tbl, oracle, [snap_id], predicate=pred, nan_policy=NaNPolicy.IEEE_754
        )
        out["proto_c"] = _make_result(
            spec, "proto_c", cv, cd, ct, cr, cp,
            detected=_is_detected(cv) and ("R_NAN_PUSHDOWN" in cx.get("risk_flags", [])),
            engine_outcomes=tuple(co), extra=cx,
        )
        return out
    finally:
        cat.engine.dispose()


def _run_f4_iceberg_equality_delete(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["F4_iceberg_equality_delete_gap"]
    cat = _new_catalog(root, "f4")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.t",
            schema=Schema(
                NestedField(1, "id", LongType(), required=False),
                NestedField(2, "code", StringType(), required=False),
            ),
            properties={"format-version": "2"},
        )
        tbl.append(pa.table({"id": [1, 2, 3], "code": ["a", "b", "c"]}))

        eq_path = tbl.location_provider().new_data_location("eq_del.parquet")
        pq.write_table(
            pa.table({"id": pa.array([2], type=pa.int64())}, schema=pa.schema([pa.field("id", pa.int64(), metadata={"PARQUET:field_id": "1"})])),
            eq_path,
        )
        eq_df = DataFile.from_args(
            content=DataFileContent.EQUALITY_DELETES,
            file_path=eq_path,
            file_format=FileFormat.PARQUET,
            partition=Record(),
            record_count=1,
            file_size_in_bytes=_normalize_local_path(eq_path).stat().st_size,
            equality_ids=[1],
            spec_id=0,
        )
        snap2 = commit_iceberg_delete_file(tbl, eq_df, summary_key="added-equality-deletes", delete_count=1)

        oracle = ReferenceTableState([
            ReferenceColumn(1, "id", pa.int64()),
            ReferenceColumn(2, "code", pa.string()),
        ])
        oracle.insert([{"id": 1, "code": "a"}, {"id": 2, "code": "b"}, {"id": 3, "code": "c"}], file_tag="d1", seq_num=1)
        oracle.apply_equality_delete([1], [(2,)], delete_seq=2)
        oracle.commit_snapshot(snap2)

        out: dict[str, ScenarioResult] = {}
        data_dir = _normalize_local_path(tbl.location()) / "data"
        if include_parquity:
            pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(data_dir)
            out["parquity"] = _make_result(
                spec, "parquity", pv, pd, pt, pr, pp,
                detected=_is_detected(pv, allow_unsupported_as_detected=True), extra=px,
            )

        av, ad, ao, at, ar, ap = run_proto_a_scan_directory(data_dir)
        out["proto_a"] = _make_result(
            spec, "proto_a", av, ad, at, ar, ap,
            detected=_is_detected(av, allow_unsupported_as_detected=True), engine_outcomes=tuple(ao),
        )

        bv, bd, bo, bt, br, bp = verify_iceberg_engines_full(tbl, oracle, [snap2])
        out["proto_b"] = _make_result(
            spec, "proto_b", bv, bd, bt, br, bp,
            detected=_is_detected(bv, allow_unsupported_as_detected=True), engine_outcomes=tuple(bo),
        )

        cv, cd, co, ct, cr, cp, cx = verify_iceberg_incremental(tbl, oracle, [snap2])
        out["proto_c"] = _make_result(
            spec, "proto_c", cv, cd, ct, cr, cp,
            detected=_is_detected(cv, allow_unsupported_as_detected=True) and ("R_DELETE_BINDING" in cx.get("risk_flags", [])),
            engine_outcomes=tuple(co), extra=cx,
        )
        return out
    finally:
        cat.engine.dispose()


def _run_f5_delta_cm_dv(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["F5_delta_column_mapping_dv_gap"]
    dpath = root / "f5_delta"
    dl.write_deltalake(
        str(dpath),
        pa.table({"id": [1, 2, 3], "name": ["a", "b", "c"]}),
        configuration={"delta.columnMapping.mode": "name", "delta.enableDeletionVectors": "true"},
    )
    dt = dl.DeltaTable(str(dpath))
    dt.delete("id = 2")
    ver = dt.version()

    oracle = ReferenceTableState([
        ReferenceColumn(1, "id", pa.int64()),
        ReferenceColumn(2, "name", pa.string()),
    ])
    oracle.insert([{"id": 1, "name": "a"}, {"id": 2, "name": "b"}, {"id": 3, "name": "c"}], file_tag="p0")
    oracle.delete_where(lambda r: r["id"] == 2)
    oracle.commit_snapshot(ver)

    out: dict[str, ScenarioResult] = {}
    if include_parquity:
        pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(dpath)
        out["parquity"] = _make_result(
            spec, "parquity", pv, pd, pt, pr, pp,
            detected=_is_detected(pv, allow_unsupported_as_detected=True), extra=px,
        )

    av, ad, ao, at, ar, ap = run_proto_a_scan_directory(dpath)
    out["proto_a"] = _make_result(
        spec, "proto_a", av, ad, at, ar, ap,
        detected=_is_detected(av, allow_unsupported_as_detected=True), engine_outcomes=tuple(ao),
    )

    bv, bd, bo, bt, br, bp = verify_delta_engines_full(dpath, oracle, [ver])
    out["proto_b"] = _make_result(
        spec, "proto_b", bv, bd, bt, br, bp,
        detected=_is_detected(bv, allow_unsupported_as_detected=True), engine_outcomes=tuple(bo),
    )

    cv, cd, co, ct, cr, cp, cx = verify_delta_selective(dpath, oracle, [ver])
    out["proto_c"] = _make_result(
        spec, "proto_c", cv, cd, ct, cr, cp,
        detected=_is_detected(cv, allow_unsupported_as_detected=True)
        and ("R_SCHEMA_EVOL" in cx.get("risk_flags", []) or "R_DELETE_BINDING" in cx.get("risk_flags", [])),
        engine_outcomes=tuple(co), extra=cx,
    )
    return out


def _run_f6_zombie_col_and_pos_delete_raw_reader(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    """Tests whether verification catches a name-based/stateless directory scan resurrecting dropped+reused column & deleted rows."""
    spec = SCENARIO_SPECS_MAP["F6_zombie_column_and_delete_resurrection"]
    cat = _new_catalog(root, "f6")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.t",
            schema=Schema(
                NestedField(1, "id", LongType(), required=False),
                NestedField(2, "label", StringType(), required=False),
            ),
            properties={"format-version": "2"},
        )
        tbl.append(pa.table({"id": [1, 2], "label": ["zombie_a", "zombie_b"]}))
        with tbl.update_schema() as u:
            u.rename_column("label", "old_label")
        with tbl.update_schema() as u:
            u.delete_column("old_label")
        with tbl.update_schema() as u:
            u.add_column("label", StringType())
        tbl.append(pa.table({"id": [3], "label": ["fresh_c"]}))

        # Attach position delete on row pos=0 (id=1) of file 0
        data_files = [
            e.data_file
            for m in tbl.current_snapshot().manifests(tbl.io)
            for e in m.fetch_manifest_entry(tbl.io, discard_deleted=True)
        ]
        target_file = sorted(data_files, key=lambda d: d.record_count, reverse=True)[0]
        pos_path = tbl.location_provider().new_data_location("pos_del.parquet")
        pq.write_table(
            pa.table(
                {"file_path": [target_file.file_path], "pos": [0]},
                schema=pa.schema([
                    pa.field("file_path", pa.string(), nullable=False, metadata={"PARQUET:field_id": "2147483546"}),
                    pa.field("pos", pa.int64(), nullable=False, metadata={"PARQUET:field_id": "2147483545"}),
                ]),
            ),
            pos_path,
        )
        pos_df = DataFile.from_args(
            content=DataFileContent.POSITION_DELETES,
            file_path=pos_path,
            file_format=FileFormat.PARQUET,
            partition=Record(),
            record_count=1,
            file_size_in_bytes=_normalize_local_path(pos_path).stat().st_size,
            spec_id=0,
        )
        snap_final = commit_iceberg_delete_file(tbl, pos_df, summary_key="added-position-deletes", delete_count=1)

        oracle = ReferenceTableState([
            ReferenceColumn(1, "id", pa.int64()),
            ReferenceColumn(2, "label", pa.string()),
        ])
        oracle.insert([{"id": 1, "label": "zombie_a"}, {"id": 2, "label": "zombie_b"}], file_tag="f0", seq_num=1)
        oracle.rename_column("label", "old_label")
        oracle.drop_column("old_label")
        oracle.add_column("label", pa.string(), field_id=3)
        oracle.insert([{"id": 3, "label": "fresh_c"}], file_tag="f1", seq_num=2)
        oracle.apply_position_delete({("f0", 0)}, delete_seq=3)
        oracle.commit_snapshot(snap_final)

        data_dir = _normalize_local_path(tbl.location()) / "data"
        out: dict[str, ScenarioResult] = {}
        if include_parquity:
            pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(data_dir)
            out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=_is_detected(pv), extra=px)

        av, ad, ao, at, ar, ap = run_proto_a_scan_directory(data_dir)
        out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=_is_detected(av), engine_outcomes=tuple(ao))

        # Check a name-based raw Parquet directory reader (like DataFusion raw parquet scan) alongside Iceberg engines vs oracle
        exp_schema, exp_multiset = oracle.expected_for_snapshot(snap_final)
        raw_res = query_parquet_engine("datafusion", sorted(p for p in data_dir.glob("*.parquet") if "pos_del" not in p.name))
        from .common import compare_arrow_to_reference

        raw_v, raw_det = (
            compare_arrow_to_reference(raw_res.table, exp_schema, exp_multiset)
            if raw_res.table is not None
            else (raw_res.status, raw_res.detail)
        )
        bv, bd, bo, bt, br, bp = verify_iceberg_engines_full(tbl, oracle, [snap_final])
        b_combined = aggregate_verdicts([bv, raw_v])
        out["proto_b"] = _make_result(
            spec, "proto_b", b_combined, f"raw_parquet_reader={raw_v.value}: {raw_det}",
            bt, br, bp, detected=_is_detected(b_combined), engine_outcomes=tuple(bo),
        )

        cv, cd, co, ct, cr, cp, cx = verify_iceberg_incremental(tbl, oracle, [snap_final])
        c_combined = aggregate_verdicts([cv, raw_v])
        out["proto_c"] = _make_result(
            spec, "proto_c", c_combined,
            f"flags={cx.get('risk_flags')}; raw_parquet_reader={raw_v.value}: {raw_det}",
            ct, cr, cp,
            detected=_is_detected(c_combined)
            and {"R_SCHEMA_EVOL", "R_DELETE_BINDING"}.issubset(set(cx.get("risk_flags", []))),
            engine_outcomes=tuple(co), extra=cx,
        )
        return out
    finally:
        cat.engine.dispose()


def _run_f7_silent_writer_corruption(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    """All readers agree on corrupt persisted file (differential testing blind spot), caught ONLY by independent reference oracle."""
    spec = SCENARIO_SPECS_MAP["F7_silent_writer_corruption_oracle_only"]
    cat = _new_catalog(root, "f7")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.t",
            schema=Schema(NestedField(1, "id", LongType(), required=False), NestedField(2, "amt", DecimalType(10, 2), required=False)),
            properties={"format-version": "2"},
        )
        # Writer silently wrote wrong decimal/dropped row relative to logical ReferenceTableState
        tbl.append(pa.table({"id": [1, 2], "amt": pa.array([Decimal("10.00"), Decimal("99.99")], type=pa.decimal128(10, 2))}))
        snap_id = tbl.current_snapshot().snapshot_id

        oracle = ReferenceTableState([
            ReferenceColumn(1, "id", pa.int64()),
            ReferenceColumn(2, "amt", pa.decimal128(10, 2)),
        ])
        oracle.insert([{"id": 1, "amt": Decimal("10.00")}, {"id": 2, "amt": Decimal("20.00")}], file_tag="f0")
        oracle.commit_snapshot(snap_id)

        data_dir = _normalize_local_path(tbl.location()) / "data"
        out: dict[str, ScenarioResult] = {}
        if include_parquity:
            pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(data_dir)
            out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=_is_detected(pv), extra=px)

        av, ad, ao, at, ar, ap = run_proto_a_scan_directory(data_dir)
        out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=_is_detected(av), engine_outcomes=tuple(ao))

        bv, bd, bo, bt, br, bp = verify_iceberg_engines_full(tbl, oracle, [snap_id])
        out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=_is_detected(bv), engine_outcomes=tuple(bo))

        cv, cd, co, ct, cr, cp, cx = verify_iceberg_incremental(tbl, oracle, [snap_id])
        out["proto_c"] = _make_result(spec, "proto_c", cv, cd, ct, cr, cp, detected=_is_detected(cv), engine_outcomes=tuple(co), extra=cx)
        return out
    finally:
        cat.engine.dispose()


def _run_f8_manifest_footer_corruption(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    """Corrupt physical Parquet file replaced in-place with mismatched row count vs Iceberg manifest."""
    spec = SCENARIO_SPECS_MAP["F8_manifest_footer_count_mismatch"]
    cat = _new_catalog(root, "f8")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.t",
            schema=Schema(NestedField(1, "id", LongType(), required=False)),
            properties={"format-version": "2"},
        )
        tbl.append(pa.table({"id": [1, 2, 3]}))
        snap_id = tbl.current_snapshot().snapshot_id
        # Overwrite data parquet file with truncated 2 rows (simulating silent storage/manifest divergence)
        dfile = tbl.current_snapshot().manifests(tbl.io)[0].fetch_manifest_entry(tbl.io)[0].data_file
        local_pq = _normalize_local_path(dfile.file_path)
        pq.write_table(
            pa.table({"id": [1, 2]}, schema=pa.schema([pa.field("id", pa.int64(), metadata={"PARQUET:field_id": "1"})])),
            local_pq,
        )

        oracle = ReferenceTableState([ReferenceColumn(1, "id", pa.int64())])
        oracle.insert([{"id": 1}, {"id": 2}, {"id": 3}], file_tag="f0")
        oracle.commit_snapshot(snap_id)

        data_dir = _normalize_local_path(tbl.location()) / "data"
        out: dict[str, ScenarioResult] = {}
        if include_parquity:
            pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(data_dir)
            out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=_is_detected(pv), extra=px)

        av, ad, ao, at, ar, ap = run_proto_a_scan_directory(data_dir)
        out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=_is_detected(av), engine_outcomes=tuple(ao))

        bv, bd, bo, bt, br, bp = verify_iceberg_engines_full(tbl, oracle, [snap_id])
        out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=_is_detected(bv), engine_outcomes=tuple(bo))

        cv, cd, co, ct, cr, cp, cx = verify_iceberg_incremental(tbl, oracle, [snap_id])
        out["proto_c"] = _make_result(spec, "proto_c", cv, cd, ct, cr, cp, detected=_is_detected(cv), engine_outcomes=tuple(co), extra=cx)
        return out
    finally:
        cat.engine.dispose()


def _run_f9_duckdb_parquet_filter_elision_nan(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    """Real DuckDB 2.0.1 bug: Parquet stats `max=1.0 < 10.0` causes filter elision on `v < 10.0`, returning NaN."""
    spec = SCENARIO_SPECS_MAP["F9_duckdb_parquet_filter_elision_nan"]
    f9_dir = root / "f9_dir"
    f9_dir.mkdir(exist_ok=True)
    pq_path = f9_dir / "nan_lt.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "v": [1.0, float("nan"), -2.0]}), pq_path)

    oracle = ReferenceTableState([ReferenceColumn(1, "id", pa.int64()), ReferenceColumn(2, "v", pa.float64())])
    oracle.insert([
        {"id": 1, "v": 1.0},
        {"id": 2, "v": float("nan")},
        {"id": 3, "v": -2.0},
    ], file_tag="f9")
    oracle.commit_snapshot(1)
    pred_lt = FilterPredicate("v", "<", 10.0)

    out: dict[str, ScenarioResult] = {}
    if include_parquity:
        pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(f9_dir)
        out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=_is_detected(pv), extra=px)

    av, ad, ao, at, ar, ap = run_proto_a_scan_directory(f9_dir)
    out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=_is_detected(av), engine_outcomes=tuple(ao))

    bv, bd, bo, bt, br, bp = verify_parquet_engines_against_reference(
        pq_path, oracle, 1, predicate=pred_lt, nan_policy=NaNPolicy.IEEE_754
    )
    out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=_is_detected(bv), engine_outcomes=tuple(bo))

    cv, cd, co, ct, cr, cp, cx = verify_parquet_selective(
        pq_path, oracle, 1, predicate=pred_lt, nan_policy=NaNPolicy.IEEE_754
    )
    out["proto_c"] = _make_result(
        spec, "proto_c", cv, cd, ct, cr, cp,
        detected=_is_detected(cv) and ("R_NAN_PUSHDOWN" in cx.get("risk_flags", [])),
        engine_outcomes=tuple(co), extra=cx,
    )
    return out


def _run_f10_iceberg_time_travel_divergence_injection(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    """Tests snapshot time travel across partition evolution + rename when verifying against historical reference state (and catching stale read)."""
    spec = SCENARIO_SPECS_MAP["F10_iceberg_time_travel_and_part_evol"]
    cat = _new_catalog(root, "f10")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.t",
            schema=Schema(
                NestedField(1, "id", LongType(), required=False),
                NestedField(2, "region", StringType(), required=False),
            ),
            properties={"format-version": "2"},
        )
        tbl.append(pa.table({"id": [1, 2], "region": ["us", "eu"]}))
        snap1 = tbl.current_snapshot().snapshot_id
        with tbl.update_spec() as sp:
            sp.add_identity("region")
        with tbl.update_schema() as u:
            u.rename_column("region", "geo")
        tbl.append(pa.table({"id": [3], "geo": ["apac"]}))
        snap2 = tbl.current_snapshot().snapshot_id

        oracle = ReferenceTableState([ReferenceColumn(1, "id", pa.int64()), ReferenceColumn(2, "region", pa.string())])
        oracle.insert([{"id": 1, "region": "us"}, {"id": 2, "region": "eu"}], file_tag="f0")
        oracle.commit_snapshot(snap1)
        oracle.evolve_partition(("geo",))
        oracle.rename_column("region", "geo")
        oracle.insert([{"id": 3, "geo": "apac"}], file_tag="f1")
        # Inject an expected rollback/state divergence vs snap2 (simulating querying wrong snapshot vs expected!)
        oracle_bad = ReferenceTableState([ReferenceColumn(1, "id", pa.int64()), ReferenceColumn(2, "region", pa.string())])
        oracle_bad.insert([{"id": 1, "region": "us"}, {"id": 2, "region": "eu"}], file_tag="f0")
        oracle_bad.commit_snapshot(snap1)
        oracle_bad.rename_column("region", "geo")
        oracle_bad.insert([{"id": 3, "geo": "apac"}, {"id": 4, "geo": "missing_commit"}], file_tag="f1")
        oracle_bad.commit_snapshot(snap2)

        data_dir = _normalize_local_path(tbl.location()) / "data"
        out: dict[str, ScenarioResult] = {}
        if include_parquity:
            pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(data_dir)
            out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=_is_detected(pv), extra=px)

        av, ad, ao, at, ar, ap = run_proto_a_scan_directory(data_dir)
        out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=_is_detected(av), engine_outcomes=tuple(ao))

        bv, bd, bo, bt, br, bp = verify_iceberg_engines_full(tbl, oracle_bad, [snap1, snap2])
        out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=_is_detected(bv), engine_outcomes=tuple(bo))

        cv, cd, co, ct, cr, cp, cx = verify_iceberg_incremental(tbl, oracle_bad, [snap1, snap2])
        out["proto_c"] = _make_result(
            spec, "proto_c", cv, cd, ct, cr, cp,
            detected=_is_detected(cv) and ("R_SCHEMA_EVOL" in cx.get("risk_flags", [])),
            engine_outcomes=tuple(co), extra=cx,
        )
        return out
    finally:
        cat.engine.dispose()


# --- VALID CONTROLS (expected_anomaly = False; any non-VERIFIED verdict is a FALSE POSITIVE!) ---

def _run_c1_valid_parquet_multi_type(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["C1_valid_parquet_multi_type"]
    c1_dir = root / "c1_dir"
    c1_dir.mkdir(exist_ok=True)
    pq_path = c1_dir / "clean.parquet"
    tbl = pa.table({
        "id": pa.array([1, 2, 3], type=pa.int64()),
        "name": pa.array(["alpha", "beta", None], type=pa.string()),
        "amt": pa.array([Decimal("12.34"), Decimal("56.78"), Decimal("0.00")], type=pa.decimal128(10, 2)),
        "dt": pa.array([date(2026, 1, 1), date(2026, 6, 15), date(2026, 12, 31)], type=pa.date32()),
    })
    pq.write_table(tbl, pq_path)

    oracle = ReferenceTableState([
        ReferenceColumn(1, "id", pa.int64()),
        ReferenceColumn(2, "name", pa.string()),
        ReferenceColumn(3, "amt", pa.decimal128(10, 2)),
        ReferenceColumn(4, "dt", pa.date32()),
    ])
    oracle.insert([
        {"id": 1, "name": "alpha", "amt": Decimal("12.34"), "dt": date(2026, 1, 1)},
        {"id": 2, "name": "beta", "amt": Decimal("56.78"), "dt": date(2026, 6, 15)},
        {"id": 3, "name": None, "amt": Decimal("0.00"), "dt": date(2026, 12, 31)},
    ], file_tag="c1")
    oracle.commit_snapshot(1)

    out: dict[str, ScenarioResult] = {}
    if include_parquity:
        pv, pd, pt, pr, pp, px = run_parquity_matrix_baseline(tbl)
        out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=(pv is not Verdict.VERIFIED_WITHIN_SCOPE), extra=px)

    av, ad, ao, at, ar, ap = run_proto_a_matrix(tbl)
    out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=(av is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(ao))

    bv, bd, bo, bt, br, bp = verify_parquet_engines_against_reference(pq_path, oracle, 1)
    out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=(bv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(bo))

    cv, cd, co, ct, cr, cp, cx = verify_parquet_selective(pq_path, oracle, 1)
    out["proto_c"] = _make_result(spec, "proto_c", cv, cd, ct, cr, cp, detected=(cv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(co), extra=cx)
    return out


def _run_c2_valid_parquet_reordered_rows(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    """Rows returned in different physical order vs logical multiset: positional Parquity/Proto A trigger FP, multiset Proto B/C pass."""
    spec = SCENARIO_SPECS_MAP["C2_valid_parquet_reordered_rows"]
    c2_dir = root / "c2_dir"
    c2_dir.mkdir(exist_ok=True)
    pq_path = c2_dir / "reordered.parquet"
    # Physically written in reverse order [3, 1, 2] of logical insertion [1, 2, 3]
    physical_tbl = pa.table({"id": pa.array([3, 1, 2], type=pa.int64()), "tag": ["c", "a", "b"]})
    logical_tbl = pa.table({"id": pa.array([1, 2, 3], type=pa.int64()), "tag": ["a", "b", "c"]})
    pq.write_table(physical_tbl, pq_path)

    oracle = ReferenceTableState([ReferenceColumn(1, "id", pa.int64()), ReferenceColumn(2, "tag", pa.string())])
    oracle.insert([{"id": 1, "tag": "a"}, {"id": 2, "tag": "b"}, {"id": 3, "tag": "c"}], file_tag="c2")
    oracle.commit_snapshot(1)

    out: dict[str, ScenarioResult] = {}
    if include_parquity:
        # Comparing logical_tbl expected vs physical Parquet via Parquity compare_case
        from parquity.comparison.table import compare_case
        from .proto_a_stateless import arrow_to_parquity_case

        case = arrow_to_parquity_case(logical_tbl)
        comp = compare_case(case, pq.read_table(pq_path))
        pv = Verdict.VERIFIED_WITHIN_SCOPE if comp.passed else Verdict.INCORRECT
        out["parquity"] = _make_result(
            spec, "parquity", pv, comp.detail, 0.5, 0.0, 0.0,
            detected=(pv is not Verdict.VERIFIED_WITHIN_SCOPE),
        )

    # Proto A positional check vs physical table read
    from .proto_a_stateless import _tables_equal_positional
    ok_pos, det_pos = _tables_equal_positional(logical_tbl, pq.read_table(pq_path))
    av = Verdict.VERIFIED_WITHIN_SCOPE if ok_pos else Verdict.INCORRECT
    out["proto_a"] = _make_result(spec, "proto_a", av, det_pos, 0.2, 0.0, 0.0, detected=(av is not Verdict.VERIFIED_WITHIN_SCOPE))

    bv, bd, bo, bt, br, bp = verify_parquet_engines_against_reference(pq_path, oracle, 1)
    out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=(bv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(bo))

    cv, cd, co, ct, cr, cp, cx = verify_parquet_selective(pq_path, oracle, 1)
    out["proto_c"] = _make_result(spec, "proto_c", cv, cd, ct, cr, cp, detected=(cv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(co), extra=cx)
    return out


def _run_c3_valid_iceberg_multi_append(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["C3_valid_iceberg_multi_append"]
    cat = _new_catalog(root, "c3")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.t",
            schema=Schema(NestedField(1, "id", LongType(), required=False), NestedField(2, "part", StringType(), required=False)),
            partition_spec=PartitionSpec(),
            properties={"format-version": "2"},
        )
        with tbl.update_spec() as sp:
            sp.add_identity("part")
        oracle = ReferenceTableState([ReferenceColumn(1, "id", pa.int64()), ReferenceColumn(2, "part", pa.string())])
        oracle.evolve_partition(("part",))
        snap_ids: list[int] = []
        for idx in range(3):
            rows = [{"id": idx * 10 + j, "part": f"p{idx}"} for j in range(5)]
            tbl.append(pa.table({"id": [r["id"] for r in rows], "part": [r["part"] for r in rows]}))
            sid = tbl.current_snapshot().snapshot_id
            snap_ids.append(sid)
            oracle.insert(rows, file_tag=f"f{idx}")
            oracle.commit_snapshot(sid)

        data_dir = _normalize_local_path(tbl.location()) / "data"
        out: dict[str, ScenarioResult] = {}
        if include_parquity:
            pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(data_dir)
            out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=(pv is not Verdict.VERIFIED_WITHIN_SCOPE), extra=px)

        av, ad, ao, at, ar, ap = run_proto_a_scan_directory(data_dir)
        out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=(av is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(ao))

        bv, bd, bo, bt, br, bp = verify_iceberg_engines_full(tbl, oracle, snap_ids)
        out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=(bv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(bo))

        cv, cd, co, ct, cr, cp, cx = verify_iceberg_incremental(tbl, oracle, snap_ids)
        out["proto_c"] = _make_result(spec, "proto_c", cv, cd, ct, cr, cp, detected=(cv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(co), extra=cx)
        return out
    finally:
        cat.engine.dispose()


def _run_c4_valid_iceberg_evolved_pos_delete(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["C4_valid_iceberg_evolved_pos_delete"]
    cat = _new_catalog(root, "c4")
    try:
        cat.create_namespace("db")
        tbl = cat.create_table(
            "db.t",
            schema=Schema(
                NestedField(1, "id", LongType(), required=False),
                NestedField(2, "amt", DecimalType(10, 2), required=False),
                NestedField(3, "label", StringType(), required=False),
            ),
            properties={"format-version": "2"},
        )
        tbl.append(pa.table({
            "id": [1, 2],
            "amt": pa.array([Decimal("10.00"), Decimal("20.00")], type=pa.decimal128(10, 2)),
            "label": ["a", "b"],
        }))
        snap1 = tbl.current_snapshot().snapshot_id
        with tbl.update_schema() as u:
            u.update_column("amt", DecimalType(18, 2))
            u.rename_column("label", "tag")
        with tbl.update_schema() as u:
            u.delete_column("tag")
        with tbl.update_schema() as u:
            u.add_column("label", StringType())
        tbl.append(pa.table({
            "id": [3],
            "amt": pa.array([Decimal("1234567890.12")], type=pa.decimal128(18, 2)),
            "label": ["c"],
        }))

        data_files = [
            e.data_file
            for m in tbl.current_snapshot().manifests(tbl.io)
            for e in m.fetch_manifest_entry(tbl.io, discard_deleted=True)
        ]
        target_file = sorted(data_files, key=lambda d: d.record_count, reverse=True)[0]
        pos_path = tbl.location_provider().new_data_location("c4_pos_del.parquet")
        pq.write_table(
            pa.table(
                {"file_path": [target_file.file_path], "pos": [1]},
                schema=pa.schema([
                    pa.field("file_path", pa.string(), nullable=False, metadata={"PARQUET:field_id": "2147483546"}),
                    pa.field("pos", pa.int64(), nullable=False, metadata={"PARQUET:field_id": "2147483545"}),
                ]),
            ),
            pos_path,
        )
        pos_df = DataFile.from_args(
            content=DataFileContent.POSITION_DELETES,
            file_path=pos_path,
            file_format=FileFormat.PARQUET,
            partition=Record(),
            record_count=1,
            file_size_in_bytes=_normalize_local_path(pos_path).stat().st_size,
            spec_id=0,
        )
        snap_final = commit_iceberg_delete_file(tbl, pos_df, summary_key="added-position-deletes", delete_count=1)

        oracle = ReferenceTableState([
            ReferenceColumn(1, "id", pa.int64()),
            ReferenceColumn(2, "amt", pa.decimal128(10, 2)),
            ReferenceColumn(3, "label", pa.string()),
        ])
        oracle.insert([
            {"id": 1, "amt": Decimal("10.00"), "label": "a"},
            {"id": 2, "amt": Decimal("20.00"), "label": "b"},
        ], file_tag="f0", seq_num=1)
        oracle.commit_snapshot(snap1)
        oracle.widen_type("amt", pa.decimal128(18, 2))
        oracle.rename_column("label", "tag")
        oracle.drop_column("tag")
        oracle.add_column("label", pa.string(), field_id=4)
        oracle.insert([{"id": 3, "amt": Decimal("1234567890.12"), "label": "c"}], file_tag="f1", seq_num=2)
        oracle.apply_position_delete({("f0", 1)}, delete_seq=3)
        oracle.commit_snapshot(snap_final)

        data_dir = _normalize_local_path(tbl.location()) / "data"
        out: dict[str, ScenarioResult] = {}
        if include_parquity:
            pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(data_dir)
            out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=(pv is not Verdict.VERIFIED_WITHIN_SCOPE), extra=px)

        av, ad, ao, at, ar, ap = run_proto_a_scan_directory(data_dir)
        out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=(av is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(ao))

        bv, bd, bo, bt, br, bp = verify_iceberg_engines_full(tbl, oracle, [snap1, snap_final])
        out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=(bv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(bo))

        cv, cd, co, ct, cr, cp, cx = verify_iceberg_incremental(tbl, oracle, [snap1, snap_final])
        out["proto_c"] = _make_result(spec, "proto_c", cv, cd, ct, cr, cp, detected=(cv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(co), extra=cx)
        return out
    finally:
        cat.engine.dispose()


def _run_c5_valid_delta_append_restore(root: Path, include_parquity: bool) -> dict[str, ScenarioResult]:
    spec = SCENARIO_SPECS_MAP["C5_valid_delta_append_restore"]
    dpath = root / "c5_delta"
    dl.write_deltalake(
        str(dpath),
        pa.table({"id": [1, 2, 3], "amt": pa.array([Decimal("1.25"), Decimal("2.50"), Decimal("3.75")], type=pa.decimal128(10, 2))}),
    )
    dt = dl.DeltaTable(str(dpath))
    dt.delete("id = 2")
    dt.restore(0)

    oracle = ReferenceTableState([
        ReferenceColumn(1, "id", pa.int64()),
        ReferenceColumn(2, "amt", pa.decimal128(10, 2)),
    ])
    oracle.insert([
        {"id": 1, "amt": Decimal("1.25")},
        {"id": 2, "amt": Decimal("2.50")},
        {"id": 3, "amt": Decimal("3.75")},
    ], file_tag="v0")
    oracle.commit_snapshot(0)
    oracle.delete_where(lambda r: r["id"] == 2)
    oracle.commit_snapshot(1)
    oracle.restore_snapshot(0, 2)

    out: dict[str, ScenarioResult] = {}
    if include_parquity:
        pv, pd, pt, pr, pp, px = run_parquity_scan_baseline(dpath)
        out["parquity"] = _make_result(spec, "parquity", pv, pd, pt, pr, pp, detected=(pv is not Verdict.VERIFIED_WITHIN_SCOPE), extra=px)

    av, ad, ao, at, ar, ap = run_proto_a_scan_directory(dpath)
    out["proto_a"] = _make_result(spec, "proto_a", av, ad, at, ar, ap, detected=(av is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(ao))

    bv, bd, bo, bt, br, bp = verify_delta_engines_full(dpath, oracle, [0, 1, 2])
    out["proto_b"] = _make_result(spec, "proto_b", bv, bd, bt, br, bp, detected=(bv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(bo))

    cv, cd, co, ct, cr, cp, cx = verify_delta_selective(dpath, oracle, [0, 1, 2])
    out["proto_c"] = _make_result(spec, "proto_c", cv, cd, ct, cr, cp, detected=(cv is not Verdict.VERIFIED_WITHIN_SCOPE), engine_outcomes=tuple(co), extra=cx)
    return out


SCENARIO_SPECS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        "F1_parquet_nan_rg_pushdown",
        "parquet_pushdown",
        True,
        "Real DuckDB 2.0.1 & DataFusion 55.0.0 silently prune RG0 NaN on `WHERE v > 0` while keeping RG1 NaN, and diverge from PyArrow IEEE-754.",
        _run_f1_parquet_nan_rg_pushdown,
    ),
    ScenarioSpec(
        "F2_parquet_ts_tz_mutation",
        "parquet_schema_tz",
        True,
        "DuckDB 2.0.1 overwrites `timestamp[us, tz=America/New_York]` with host local timezone.",
        _run_f2_parquet_ts_tz_mutation,
    ),
    ScenarioSpec(
        "F3_iceberg_nan_filter_divergence",
        "iceberg_pushdown",
        True,
        "PyIceberg 0.12.0 excludes NaN on `val > 0.0` while Polars 2.2.0 & DuckDB 2.0.1 include NaN.",
        _run_f3_iceberg_nan_filter,
    ),
    ScenarioSpec(
        "F4_iceberg_equality_delete_gap",
        "delete_files",
        True,
        "Iceberg v2 equality deletes: PyIceberg 0.12.0 & Polars 2.2.0 raise UNSUPPORTED while DuckDB 2.0.1 succeeds; stateless scan misses delete semantics.",
        _run_f4_iceberg_equality_delete,
    ),
    ScenarioSpec(
        "F5_delta_column_mapping_dv_gap",
        "delta_protocol",
        True,
        "Delta columnMapping + deletionVectors + delete: Polars 2.2.0 & deltalake(pyarrow) fail DeltaProtocolError while DuckDB & deltalake(datafusion) succeed.",
        _run_f5_delta_cm_dv,
    ),
    ScenarioSpec(
        "F6_zombie_column_and_delete_resurrection",
        "table_history_lineage",
        True,
        "Drop + reuse column name + position delete: stateless/name-based Parquet directory reader resurrects dropped column and deleted row.",
        _run_f6_zombie_col_and_pos_delete_raw_reader,
    ),
    ScenarioSpec(
        "F7_silent_writer_corruption_oracle_only",
        "silent_data_corruption",
        True,
        "All readers agree on wrong persisted value (differential testing blind spot), caught only by independent semantic reference oracle.",
        _run_f7_silent_writer_corruption,
    ),
    ScenarioSpec(
        "F8_manifest_footer_count_mismatch",
        "metadata_integrity",
        True,
        "Iceberg manifest record_count disagrees with Parquet footer num_rows after file truncation.",
        _run_f8_manifest_footer_corruption,
    ),
    ScenarioSpec(
        "F9_duckdb_parquet_filter_elision_nan",
        "parquet_pushdown",
        True,
        "Real DuckDB 2.0.1 bug: Parquet max=1.0 < 10.0 causes filter elision on `WHERE v < 10.0`, returning NaN (violates both IEEE-754 and SQL total order).",
        _run_f9_duckdb_parquet_filter_elision_nan,
    ),
    ScenarioSpec(
        "F10_iceberg_time_travel_and_part_evol",
        "time_travel_history",
        True,
        "Multi-snapshot partition evolution + rename time-travel check detects committed vs expected snapshot mismatch.",
        _run_f10_iceberg_time_travel_divergence_injection,
    ),
    ScenarioSpec(
        "C1_valid_parquet_multi_type",
        "valid_control",
        False,
        "Clean multi-type Parquet file across all writers and readers (expected 0 false positives).",
        _run_c1_valid_parquet_multi_type,
    ),
    ScenarioSpec(
        "C2_valid_parquet_reordered_rows",
        "valid_control",
        False,
        "Valid Parquet table whose physical row order differs from logical insertion order (positional comparators false-positive; multiset passes).",
        _run_c2_valid_parquet_reordered_rows,
    ),
    ScenarioSpec(
        "C3_valid_iceberg_multi_append",
        "valid_control",
        False,
        "Clean 3-snapshot partitioned Iceberg v2 append history (expected 0 false positives).",
        _run_c3_valid_iceberg_multi_append,
    ),
    ScenarioSpec(
        "C4_valid_iceberg_evolved_pos_delete",
        "valid_control",
        False,
        "Clean Iceberg v2 history with decimal widening, column rename, drop+reuse, and position delete (expected 0 false positives).",
        _run_c4_valid_iceberg_evolved_pos_delete,
    ),
    ScenarioSpec(
        "C5_valid_delta_append_restore",
        "valid_control",
        False,
        "Clean Delta Lake write -> delete -> restore(0) verified across v0, v1, v2 (expected 0 false positives).",
        _run_c5_valid_delta_append_restore,
    ),
)

SCENARIO_SPECS_MAP: dict[str, ScenarioSpec] = {s.scenario_id: s for s in SCENARIO_SPECS}
