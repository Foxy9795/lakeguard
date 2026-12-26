"""Integration Demo 4: Persistent SQLite incremental evidence CI verification across table commits."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters import TableRef, get_adapter
from lakeguard.core.verdict import Verdict
from lakeguard.oracle.query_ast import ScanNode
from lakeguard.selective import IncrementalEvidenceStore, verify_query_selective


def run_incremental_ci_demo() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tbl_dir = root / "lake"
        tbl_dir.mkdir()
        pq.write_table(pa.table({"id": [1, 2], "val": [100, 200]}), tbl_dir / "part_000.parquet")
        pq.write_table(pa.table({"id": [3, 4], "val": [300, 400]}), tbl_dir / "part_001.parquet")

        store = IncrementalEvidenceStore(db_path=root / "ci_ev.sqlite", strict_exact=True, exact_cache_dir=root / "runs")
        ad = get_adapter("duckdb")
        try:
            s1 = verify_query_selective(ScanNode("t"), TableRef("parquet", str(tbl_dir)), [ad], evidence_store=store)
            assert s1.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE
            # Append 1 new slice -> immutable part_000 & part_001 reused from SHA-256 .lgms runs!
            pq.write_table(pa.table({"id": [5], "val": [500]}), tbl_dir / "part_002.parquet")
            s2 = verify_query_selective(ScanNode("t"), TableRef("parquet", str(tbl_dir)), [ad], evidence_store=store)
            assert s2.report.verdict is Verdict.VERIFIED_WITHIN_SCOPE
            print(f"[Incremental CI Demo] Commit 1 scanned={s1.files_scanned}; Commit 2 reused={s2.files_reused}, scanned={s2.files_scanned} (strict_exact=True)")
        finally:
            store.close()


if __name__ == "__main__":
    run_incremental_ci_demo()
