from __future__ import annotations

import json
from pathlib import Path

from lakeguard.adapters import get_adapter
from lakeguard.core.verdict import Verdict
from lakeguard.guard import replay_failure_capsule
from reproductions.run_reproductions import CAPSULES_DIR, run_all_reproductions


def test_phase5_real_upstream_reproductions_and_capsules() -> None:
    # Run the entire upstream defect reproduction suite (16 open upstream + 1 historical + 1 control)
    # skipping duplicate parquity CLI subprocesses already logged in reproduction_results.json
    res = run_all_reproductions(export_capsules=False, check_parquity=False)
    assert res["total_tested"] == 18
    assert res["reproduced_open_upstream"] == 16
    assert res["reproduced_historical_bug"] == 1
    assert res["control_spec_checks"] == 1
    assert res["lakeguard_detected_count"] == 18
    assert res["runtime_guard_mitigated_count"] >= 8
    for item in res["defects"]:
        assert item["reproduced_defect"] is True, item["id"]
        assert item["lakeguard_detected"] is True, item["id"]


def test_exported_upstream_capsules_replay_deterministically() -> None:
    expected_caps = {
        "LG-019": "pyiceberg",
        "LG-022": "pyiceberg",
        "LG-031": "pyarrow",
        "LG-039": "deltalake",
        "LG-042": "deltalake",
        "LG-053": "duckdb",
        "LG-055": "duckdb",
        "LG-058": "polars",
        "LG-059": "polars",
        "LG-077": "datafusion",
    }
    for cap_id, engine_name in expected_caps.items():
        cap_dir = CAPSULES_DIR / cap_id
        assert (cap_dir / "manifest.json").is_file(), f"Missing exported capsule {cap_dir}"
        man = json.loads((cap_dir / "manifest.json").read_text(encoding="utf-8"))
        assert man["defect_id"] == cap_id
        rep = replay_failure_capsule(cap_dir, [get_adapter(engine_name)], verify_checksums=True)
        assert rep.checksums_valid is True, f"{cap_id}: checksum failure"
        assert rep.reproduced is True, f"{cap_id}: failed replay ({rep.detail})"
        assert rep.actual_verdict is Verdict.INCORRECT
