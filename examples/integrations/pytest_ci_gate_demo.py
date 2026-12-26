"""Integration Demo 1: Drop-in pytest / CI lakehouse data correctness gate."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters import TableRef, get_adapter
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.sql_parser import parse_sql_to_ast
from lakeguard.selective import IncrementalEvidenceStore, verify_query_selective


def run_ci_gate_demo() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tbl = root / "orders.parquet"
        pq.write_table(
            pa.table(
                {
                    "order_id": [1, 2, 3, 4],
                    "amount": [10.0, 25.5, 40.0, 5.0],
                    "region": ["us", "eu", "us", "ap"],
                }
            ),
            tbl,
        )
        store = IncrementalEvidenceStore(db_path=root / "ci_cache.sqlite", strict_exact=True, exact_cache_dir=root / "runs")
        try:
            q = parse_sql_to_ast("SELECT order_id, amount FROM t WHERE amount > 15.0 ORDER BY order_id")
            summary = verify_query_selective(
                q,
                TableRef("parquet", str(tbl)),
                [get_adapter("duckdb"), get_adapter("polars"), get_adapter("datafusion")],
                evidence_store=store,
                nan_policy=NaNPolicy.IEEE_754,
            )
            assert summary.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE, summary.report.detail
            print(f"[CI Gate Demo] PASS across 3 engines: verdict={summary.report.verdict.value}, rows={summary.report.metrics.rows_compared}")
        finally:
            store.close()


if __name__ == "__main__":
    run_ci_gate_demo()
