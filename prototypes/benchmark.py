"""Isolated subprocess benchmark runner for Parquity 0.2.2, Proto A, Proto B, and Proto C."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

import deltalake as dl
import duckdb
import parquity
import polars as pl
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import pyiceberg
from pyiceberg.manifest import DataFile, DataFileContent, FileFormat
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.typedef import Record
from pyiceberg.types import LongType, NestedField, StringType
import datafusion as df_mod

from .common import ScenarioResult, Verdict, measure_execution
from .proto_a_stateless import run_parquity_scan_baseline, run_proto_a_scan_directory
from .proto_b_stateful import ReferenceColumn, ReferenceTableState, verify_iceberg_engines_full
from .proto_c_selective import IncrementalEvidenceStore, verify_iceberg_incremental
from .scenarios import (
    SCENARIO_SPECS,
    _new_catalog,
    _normalize_local_path,
    commit_iceberg_delete_file,
)


def _process_peak_rss_mib() -> float:
    info = psutil.Process(os.getpid()).memory_info()
    peak = getattr(info, "peak_wset", info.rss)
    return round(peak / (1024.0 * 1024.0), 3)


def _run_suite_for_prototype(proto: str) -> dict[str, Any]:
    """Run all 15 scenarios extracting results strictly for `proto` inside an isolated process."""
    rows: list[dict[str, Any]] = []
    include_parquity = proto == "parquity"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        for spec in SCENARIO_SPECS:
            sub = root / spec.scenario_id
            sub.mkdir(parents=True, exist_ok=True)
            res_map = spec.runner(sub, include_parquity)
            if proto not in res_map:
                continue
            r: ScenarioResult = res_map[proto]
            rows.append(
                {
                    "scenario_id": r.scenario_id,
                    "category": r.category,
                    "expected_anomaly": r.expected_anomaly,
                    "prototype": r.prototype,
                    "detected": r.detected,
                    "false_positive": r.false_positive,
                    "false_negative": r.false_negative,
                    "verdict": r.verdict.value,
                    "detail": r.detail,
                    "elapsed_ms": round(r.elapsed_ms, 3),
                    "python_peak_kib": round(r.python_peak_kib, 2),
                    "engine_outcomes": [asdict(e) for e in r.engine_outcomes],
                    "extra": r.extra,
                }
            )
    return {
        "prototype": proto,
        "process_peak_rss_mib": _process_peak_rss_mib(),
        "results": rows,
    }


def _build_scaling_table(root: Path, num_snapshots: int = 20, rows_per_snap: int = 500) -> tuple[Any, Any, ReferenceTableState, list[int], dict[str, str]]:
    """Build a 20-snapshot partitioned Iceberg v2 table (19 appends + 1 localized position delete at S_20)."""
    cat = _new_catalog(root, "scale")
    cat.create_namespace("db")
    schema = Schema(
        NestedField(1, "id", LongType(), required=False),
        NestedField(2, "part", StringType(), required=False),
        NestedField(3, "payload", StringType(), required=False),
    )
    pspec = PartitionSpec(PartitionField(source_id=2, field_id=1000, transform=IdentityTransform(), name="part"))
    tbl = cat.create_table("db.scale_tbl", schema=schema, partition_spec=pspec, properties={"format-version": "2"})

    oracle = ReferenceTableState([
        ReferenceColumn(1, "id", pa.int64()),
        ReferenceColumn(2, "part", pa.string()),
        ReferenceColumn(3, "payload", pa.string()),
    ])
    oracle.evolve_partition(("part",))

    snap_ids: list[int] = []
    file_tag_by_filename: dict[str, str] = {}
    known_files: set[str] = set()

    append_count = num_snapshots - 1
    for i in range(append_count):
        part_val = f"p{i:02d}"
        base_id = i * rows_per_snap
        ids = [base_id + j for j in range(rows_per_snap)]
        parts = [part_val] * rows_per_snap
        payloads = [f"row-{base_id + j}" for j in range(rows_per_snap)]
        tbl.append(pa.table({"id": ids, "part": parts, "payload": payloads}))
        sid = tbl.current_snapshot().snapshot_id
        snap_ids.append(sid)

        # Map newly created Parquet filename to oracle file_tag
        cur_files = {
            _normalize_local_path(e.data_file.file_path).name
            for m in tbl.current_snapshot().manifests(tbl.io)
            for e in m.fetch_manifest_entry(tbl.io, discard_deleted=True)
        }
        new_files = cur_files - known_files
        tag = f"f{i:02d}"
        for nf in new_files:
            file_tag_by_filename[nf] = tag
        known_files = cur_files

        oracle.insert(
            [{"id": ids[j], "part": parts[j], "payload": payloads[j]} for j in range(rows_per_snap)],
            file_tag=tag,
            seq_num=i + 1,
        )
        oracle.commit_snapshot(sid)

    # Final snapshot: attach a position delete targeting row pos=0 of partition p18 (last append)
    last_tag = f"f{append_count - 1:02d}"
    target_part = f"p{append_count - 1:02d}"
    target_df = None
    for m in tbl.current_snapshot().manifests(tbl.io):
        for e in m.fetch_manifest_entry(tbl.io, discard_deleted=True):
            if _normalize_local_path(e.data_file.file_path).name in {
                k for k, v in file_tag_by_filename.items() if v == last_tag
            }:
                target_df = e.data_file
                break
    assert target_df is not None
    pos_path = tbl.location_provider().new_data_location("scale_pos_del.parquet")
    pq.write_table(
        pa.table(
            {"file_path": [target_df.file_path], "pos": [0]},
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
        partition=Record(target_part),
        record_count=1,
        file_size_in_bytes=_normalize_local_path(pos_path).stat().st_size,
        spec_id=tbl.spec().spec_id,
    )
    snap_del = commit_iceberg_delete_file(tbl, pos_df, summary_key="added-position-deletes", delete_count=1)
    snap_ids.append(snap_del)
    oracle.apply_position_delete({(last_tag, 0)}, delete_seq=num_snapshots)
    oracle.commit_snapshot(snap_del)
    return cat, tbl, oracle, snap_ids, file_tag_by_filename


def _run_scaling_for_prototype(proto: str, num_snapshots: int = 20, rows_per_snap: int = 500) -> dict[str, Any]:
    """Measure incremental per-snapshot verification latency, files scanned, and peak RAM across K snapshots."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        cat, tbl, oracle, snap_ids, file_tag_by_filename = _build_scaling_table(root, num_snapshots, rows_per_snap)
        try:
            per_step: list[dict[str, Any]] = []
            store = IncrementalEvidenceStore()
            t_total_start = time.perf_counter()

            if proto in ("proto_a", "parquity"):
                # Stateless snapshot-unaware baseline run over the table's data directory after K commits
                data_dir = _normalize_local_path(tbl.location()) / "data"
                if proto == "proto_a":
                    v, det, _, ms, _, py_kib = run_proto_a_scan_directory(data_dir)
                else:
                    v, det, ms, _, py_kib, _ = run_parquity_scan_baseline(data_dir)
                return {
                    "prototype": proto,
                    "num_snapshots": num_snapshots,
                    "rows_per_snapshot": rows_per_snap,
                    "total_elapsed_ms": round(ms, 3),
                    "process_peak_rss_mib": _process_peak_rss_mib(),
                    "final_verdict": v.value,
                    "detail": det,
                    "per_step": [],
                }

            for step_idx, sid in enumerate(snap_ids, start=1):
                if proto == "proto_b":
                    v, det, _, ms, _, py_kib = verify_iceberg_engines_full(tbl, oracle, [sid])
                    per_step.append(
                        {
                            "step": step_idx,
                            "snapshot_id": sid,
                            "verdict": v.value,
                            "elapsed_ms": round(ms, 3),
                            "python_peak_kib": round(py_kib, 2),
                            "files_scanned": step_idx if step_idx < num_snapshots else num_snapshots - 1,
                            "files_reused": 0,
                        }
                    )
                elif proto == "proto_c":
                    v, det, _, ms, _, py_kib, extra = verify_iceberg_incremental(
                        tbl,
                        oracle,
                        [sid],
                        file_tag_by_filename=file_tag_by_filename,
                        evidence_store=store,
                    )
                    per_step.append(
                        {
                            "step": step_idx,
                            "snapshot_id": sid,
                            "verdict": v.value,
                            "elapsed_ms": round(ms, 3),
                            "python_peak_kib": round(py_kib, 2),
                            "files_scanned": extra.get("files_scanned", 0),
                            "files_reused": extra.get("files_reused", 0),
                            "tier": extra.get("tier", 0),
                            "risk_flags": extra.get("risk_flags", []),
                        }
                    )
                else:
                    raise ValueError(f"Unknown prototype: {proto}")

            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            sum_step_ms = sum(s["elapsed_ms"] for s in per_step)
            total_scanned = sum(s["files_scanned"] for s in per_step)
            total_reused = sum(s["files_reused"] for s in per_step)
            return {
                "prototype": proto,
                "num_snapshots": num_snapshots,
                "rows_per_snapshot": rows_per_snap,
                "total_rows_final": (num_snapshots - 1) * rows_per_snap - 1,
                "total_elapsed_ms": round(sum_step_ms, 3),
                "wall_elapsed_ms": round(total_ms, 3),
                "process_peak_rss_mib": _process_peak_rss_mib(),
                "total_files_scanned": total_scanned,
                "total_files_reused": total_reused,
                "all_verified": all(s["verdict"] == Verdict.VERIFIED_WITHIN_SCOPE.value for s in per_step),
                "per_step": per_step,
            }
        finally:
            cat.engine.dispose()


def _invoke_worker(args: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "prototypes.benchmark", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {args} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout)


def _summarize_accuracy(proto_data: dict[str, Any]) -> dict[str, Any]:
    results = proto_data["results"]
    failures = [r for r in results if r["expected_anomaly"]]
    controls = [r for r in results if not r["expected_anomaly"]]
    tp = sum(1 for r in failures if r["detected"])
    fn = len(failures) - tp
    fp = sum(1 for r in controls if r["detected"])
    tn = len(controls) - fp
    total_ms = sum(r["elapsed_ms"] for r in results)
    return {
        "prototype": proto_data["prototype"],
        "failure_cases_total": len(failures),
        "true_positives": tp,
        "false_negatives": fn,
        "detection_rate": round(tp / len(failures), 4) if failures else 0.0,
        "valid_controls_total": len(controls),
        "true_negatives": tn,
        "false_positives": fp,
        "false_positive_rate": round(fp / len(controls), 4) if controls else 0.0,
        "total_suite_elapsed_ms": round(total_ms, 3),
        "process_peak_rss_mib": proto_data["process_peak_rss_mib"],
    }


def run_full_benchmark(output_json: Path, *, include_parquity: bool = True, num_snapshots: int = 20) -> dict[str, Any]:
    """Run isolated accuracy & scaling benchmarks and write structured JSON report."""
    protos = ["parquity", "proto_a", "proto_b", "proto_c"] if include_parquity else ["proto_a", "proto_b", "proto_c"]

    accuracy_raw: dict[str, Any] = {}
    accuracy_summary: dict[str, Any] = {}
    for proto in protos:
        data = _invoke_worker(["--worker-suite", proto])
        accuracy_raw[proto] = data
        accuracy_summary[proto] = _summarize_accuracy(data)

    scaling_protos = ["proto_b", "proto_c", "proto_a"]
    if include_parquity:
        scaling_protos.append("parquity")
    scaling_results: dict[str, Any] = {}
    for proto in scaling_protos:
        scaling_results[proto] = _invoke_worker(
            ["--worker-scaling", proto, "--snapshots", str(num_snapshots), "--rows-per-snap", "500"]
        )

    payload = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "duckdb": duckdb.__version__,
            "polars": pl.__version__,
            "pyarrow": pa.__version__,
            "pyiceberg": pyiceberg.__version__,
            "deltalake": dl.__version__,
            "datafusion": df_mod.__version__,
            "parquity": parquity.__version__,
        },
        "accuracy_summary": accuracy_summary,
        "accuracy_details": accuracy_raw,
        "scaling_benchmark": scaling_results,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="LakeGuard Phase 2 Architecture Gate Benchmark")
    parser.add_argument("--worker-suite", type=str, default=None)
    parser.add_argument("--worker-scaling", type=str, default=None)
    parser.add_argument("--snapshots", type=int, default=20)
    parser.add_argument("--rows-per-snap", type=int, default=500)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("research/prototype_gate_results.json"),
    )
    parser.add_argument("--skip-parquity", action="store_true")
    args = parser.parse_args()

    if args.worker_suite is not None:
        print(json.dumps(_run_suite_for_prototype(args.worker_suite)))
        return
    if args.worker_scaling is not None:
        print(json.dumps(_run_scaling_for_prototype(args.worker_scaling, args.snapshots, args.rows_per_snap)))
        return

    payload = run_full_benchmark(
        args.output_json,
        include_parquity=not args.skip_parquity,
        num_snapshots=args.snapshots,
    )
    print(json.dumps(payload["accuracy_summary"], indent=2))
    print("\n--- Scaling Summary ---")
    for k, v in payload["scaling_benchmark"].items():
        print(
            f"{k}: total_ms={v['total_elapsed_ms']}, peak_rss_mib={v['process_peak_rss_mib']}, "
            f"scanned={v.get('total_files_scanned')}, reused={v.get('total_files_reused')}"
        )


if __name__ == "__main__":
    main()
