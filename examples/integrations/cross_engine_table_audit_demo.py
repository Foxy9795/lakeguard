"""Integration Demo 3: Cross-engine Iceberg schema-evolution & interoperability audit."""

from __future__ import annotations

import tempfile
from pathlib import Path

from lakeguard.adapters import TableRef, get_adapter
from lakeguard.core.types import FieldSpec, IntType, StringType
from lakeguard.core.verdict import Verdict
from lakeguard.history.generator import AddColumn, CreateTable, GeneratedHistory, InsertBatch, RenameColumn
from lakeguard.history.runner import materialize_history
from lakeguard.oracle.query_ast import ScanNode
from lakeguard.selective import verify_query_selective


def run_cross_engine_audit_demo() -> None:
    hist = GeneratedHistory(
        seed=901,
        split="train",
        table_format="iceberg_v2",
        operations=(
            CreateTable((FieldSpec(1, "id", IntType(64)), FieldSpec(2, "status", StringType())), table_format="iceberg_v2"),
            InsertBatch(({"id": 1, "status": "ok"}, {"id": 2, "status": "pending"}), file_tag="f1"),
            RenameColumn("status", "state"),
            AddColumn("status", StringType(), initial_default="default_new"),
        ),
    )
    with tempfile.TemporaryDirectory() as td:
        mat = materialize_history(hist, Path(td) / "ice_audit")
        try:
            tref = TableRef("iceberg", str(mat.metadata_location))
            summ = verify_query_selective(
                ScanNode("t"),
                tref,
                [get_adapter("duckdb"), get_adapter("pyiceberg"), get_adapter("polars")],
                oracle=mat.oracle,
                oracle_snapshot_id=mat.snapshot_order[-1],
            )
            print(f"[Cross-Engine Audit Demo] Verdict={summ.report.verdict.value}, risks={[r.rule_id for r in summ.risk_findings]}, engines={ {k: v.verdict.value for k, v in summ.engine_outcomes.items()} }")
        finally:
            mat.close()


if __name__ == "__main__":
    run_cross_engine_audit_demo()
