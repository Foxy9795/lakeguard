"""Integration Demo 2: Embeddable RuntimeGuard protecting DuckDB analytical applications."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters import TableRef, get_adapter
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.guard import RuntimeGuard
from lakeguard.sql_parser import parse_sql_to_ast


def run_runtime_guard_demo() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "metrics.parquet"
        pq.write_table(
            pa.table({"sensor_id": [1, 2, 3], "reading": pa.array([1.5, float("nan"), -0.5], type=pa.float64())}),
            p,
        )
        ad = get_adapter("duckdb")
        q = parse_sql_to_ast("SELECT sensor_id, reading FROM t WHERE reading > 0.0")
        guard = RuntimeGuard(mode="protect", allow_reference_fallback=True)
        res = guard.run(ad, q, TableRef("parquet", str(p)), nan_policy=NaNPolicy.IEEE_754)
        assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE
        assert res.plan.decision == "MITIGATE"
        assert res.table is not None and res.table.column("sensor_id").to_pylist() == [1]
        print(f"[RuntimeGuard Demo] Protected IEEE-754 query via decision={res.plan.decision}, mitigations={res.plan.mitigations}, output_ids={res.table.column('sensor_id').to_pylist()}")


if __name__ == "__main__":
    run_runtime_guard_demo()
