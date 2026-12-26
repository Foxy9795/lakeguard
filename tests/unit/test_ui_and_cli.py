from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.ui.server import create_ui_server


def test_ui_server_real_endpoints(tmp_path: Path) -> None:
    p_pq = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"id": [1, 2], "s": ["a", "b"]}), p_pq)

    srv = create_ui_server(
        host="127.0.0.1",
        port=0,
        capsules_dir=Path("capsules").resolve(),
        results_dir=Path("experiments/results").resolve(),
        repro_json=Path("reproductions/reproduction_results.json").resolve(),
    )
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/") as resp:
            html = resp.read().decode("utf-8")
            assert "LakeGuard Semantic Verification Inspector" in html

        with opener.open(f"http://127.0.0.1:{port}/api/overview") as resp:
            ov = json.loads(resp.read().decode("utf-8"))
            assert "duckdb" in ov["engines"]
            assert len(ov["capsules"]) >= 1

        with opener.open(f"http://127.0.0.1:{port}/api/inspect?path={p_pq}") as resp:
            ins = json.loads(resp.read().decode("utf-8"))
            assert ins["format"] == "parquet"
            assert ins["files_count"] == 1
            assert ins["sample_rows"] == [{"id": 1, "s": "a"}, {"id": 2, "s": "b"}]

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/replay",
            data=json.dumps({"id": "LG-077"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req) as resp:
            rep = json.loads(resp.read().decode("utf-8"))
            assert rep["checksums_valid"] is True
            assert rep["reproduced"] is True

        req_ver = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/verify",
            data=json.dumps({"path": str(p_pq), "sql": "SELECT id, s FROM t WHERE id >= 2", "engines": ["duckdb", "polars"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_ver) as resp:
            ver = json.loads(resp.read().decode("utf-8"))
            assert ver["verdict"] == "VERIFIED WITHIN DECLARED SCOPE"
            assert ver["engine_outcomes"]["duckdb"]["verdict"] == "VERIFIED WITHIN DECLARED SCOPE"
    finally:
        srv.shutdown()
        srv.server_close()


def test_local_integration_demos_run_cleanly() -> None:
    from examples.integrations.cross_engine_table_audit_demo import run_cross_engine_audit_demo
    from examples.integrations.duckdb_runtime_guard_demo import run_runtime_guard_demo
    from examples.integrations.pytest_ci_gate_demo import run_ci_gate_demo
    from examples.integrations.sqlite_incremental_ci_hook_demo import run_incremental_ci_demo

    run_ci_gate_demo()
    run_runtime_guard_demo()
    run_cross_engine_audit_demo()
    run_incremental_ci_demo()
