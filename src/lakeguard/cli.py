"""LakeGuard command-line interface (`verify`, `audit-file`, `minimize`, `replay`, `fuzz-history`, `capabilities`, `ui`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from lakeguard.adapters import ADAPTER_REGISTRY, TableRef, get_adapter, resolve_table_ref
from lakeguard.core.canonical import CanonicalMode
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.guard import (
    RuntimeGuard,
    export_failure_capsule,
    minimize_parquet_failure,
    replay_failure_capsule,
)
from lakeguard.history import generate_table_history, materialize_history
from lakeguard.oracle.parquet_reader import audit_parquet_metadata
from lakeguard.oracle.query_ast import QueryNode, ScanNode
from lakeguard.selective import IncrementalEvidenceStore, analyze_risks, verify_query_selective
from lakeguard.sql_parser import UnsupportedSQLSyntaxError, parse_sql_to_ast


def _load_sql_arg(query_or_path: str | None) -> tuple[QueryNode, str]:
    if not query_or_path or query_or_path.strip() == "":
        return ScanNode("t"), "SELECT * FROM t"
    p = Path(query_or_path)
    sql = p.read_text(encoding="utf-8") if p.is_file() else query_or_path
    return parse_sql_to_ast(sql), sql


def _format_report_json(summary) -> dict[str, Any]:
    rep = summary.report
    return {
        "verdict": rep.verdict.value,
        "detail": rep.detail,
        "tier_used": summary.tier_used,
        "files_scanned": summary.files_scanned,
        "files_reused": summary.files_reused,
        "risk_rules": [
            {"rule_id": r.rule_id, "severity": r.severity, "reason": r.reason}
            for r in summary.risk_findings
        ],
        "assumptions": list(rep.assumptions),
        "witness": rep.witness,
        "metrics": {
            "elapsed_ms": round(rep.metrics.elapsed_ms, 3),
            "rows_compared": rep.metrics.rows_compared,
            "process_peak_rss_mib": round(rep.metrics.process_peak_rss_mib, 3),
        },
        "engines": {
            k: {
                "verdict": v.verdict.value,
                "detail": v.detail,
                "elapsed_ms": round(v.metrics.elapsed_ms, 3),
                "rows_compared": v.metrics.rows_compared,
            }
            for k, v in summary.engine_outcomes.items()
        },
    }


def _exit_code_for(verdict: Verdict) -> int:
    if verdict is Verdict.VERIFIED_WITHIN_SCOPE:
        return 0
    if verdict is Verdict.INCORRECT:
        return 2
    return 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lakeguard",
        description="LakeGuard semantic verification & runtime protection engine",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # verify
    p_ver = sub.add_parser("verify", help="Verify query results across engine(s) against physical storage semantics")
    p_ver.add_argument("--engine", required=True, help="Comma-separated engine names (e.g. duckdb,polars)")
    p_ver.add_argument("--table", required=True, help="Path to Parquet, Iceberg, or Delta table")
    p_ver.add_argument("--format", default="auto", choices=["auto", "parquet", "iceberg", "delta"])
    p_ver.add_argument("--query", default=None, help="SQL query string or path to .sql file (default: SELECT * FROM t)")
    p_ver.add_argument("--snapshot-id", type=int, default=None)
    p_ver.add_argument("--version", type=int, default=None)
    p_ver.add_argument("--guard", default="off", choices=["off", "protect", "verify_only"])
    p_ver.add_argument("--nan-policy", default="auto", choices=["auto", "ieee754", "total_order"])
    p_ver.add_argument("--fallback", action="store_true", help="Serve pushdown-free reference fallback in protect mode")
    p_ver.add_argument("--strict-exact", action="store_true", help="Use collision-free external-sort cache only")
    p_ver.add_argument("--cache-db", default=None, help="SQLite Ev_ref/Ev_eng persistent cache file")
    p_ver.add_argument("--capsule-out", default=None, help="Export portable failure capsule if INCORRECT")
    p_ver.add_argument("--minimize", action="store_true", help="Minimize Parquet failure before writing capsule")
    p_ver.add_argument("--json", action="store_true", help="Emit structured JSON output")

    # audit-file
    p_aud = sub.add_parser("audit-file", help="Inspect raw Parquet metadata/Thrift stats and risk triggers")
    p_aud.add_argument("path", help="Parquet file or directory")
    p_aud.add_argument("--query", default=None)
    p_aud.add_argument("--json", action="store_true")

    # minimize
    p_min = sub.add_parser("minimize", help="Minimize a failing Parquet dataset + query capsule")
    p_min.add_argument("--engine", required=True)
    p_min.add_argument("--table", required=True)
    p_min.add_argument("--query", required=True)
    p_min.add_argument("--out", required=True)
    p_min.add_argument("--nan-policy", default="auto", choices=["auto", "ieee754", "total_order"])
    p_min.add_argument("--json", action="store_true")

    # replay
    p_rep = sub.add_parser("replay", help="Verify checksums and replay a saved failure capsule")
    p_rep.add_argument("capsule_dir")
    p_rep.add_argument("--engine", required=True)
    p_rep.add_argument("--no-verify-checksums", action="store_true")
    p_rep.add_argument("--json", action="store_true")

    # fuzz-history
    p_fuz = sub.add_parser("fuzz-history", help="Run stateful multi-step table-history fuzzing")
    p_fuz.add_argument("--format", default="iceberg_v2", choices=["iceberg_v2", "iceberg_v3", "delta", "parquet"])
    p_fuz.add_argument("--engine", default="duckdb")
    p_fuz.add_argument("--seeds", type=int, default=5)
    p_fuz.add_argument("--steps", type=int, default=10)
    p_fuz.add_argument("--split", default="train", choices=["train", "holdout"])
    p_fuz.add_argument("--out-dir", default="capsules/fuzz_runs")
    p_fuz.add_argument("--json", action="store_true")

    # capabilities
    p_cap = sub.add_parser("capabilities", help="Print engine adapter capability matrix")
    p_cap.add_argument("--json", action="store_true")

    # ui
    p_ui = sub.add_parser("ui", help="Launch local developer inspection web dashboard")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--capsules-dir", default="capsules")
    p_ui.add_argument("--results-dir", default="experiments/results")

    args = parser.parse_args(argv)

    if args.cmd == "capabilities":
        caps = {name: get_adapter(name).capabilities.to_dict() for name in sorted(ADAPTER_REGISTRY)}
        if args.json:
            print(json.dumps(caps, indent=2))
        else:
            for name, c in caps.items():
                print(f"{name:12s} v{c['engine_version']:8s} formats={','.join(c['supported_formats']):24s} nan={c['nan_policy']}")
        return 0

    if args.cmd == "audit-file":
        p = Path(args.path).resolve()
        files = sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
        audits = {str(f): audit_parquet_metadata(f) for f in files}
        try:
            q, _ = _load_sql_arg(args.query)
        except UnsupportedSQLSyntaxError as exc:
            out = {"verdict": Verdict.UNSUPPORTED.value, "detail": str(exc)}
            print(json.dumps(out, indent=2) if args.json else out["detail"])
            return 3
        findings = analyze_risks(q, schema=None, format_name="parquet", file_audits=audits)
        payload = {
            "files_audited": len(files),
            "has_int96": any(a.has_int96 for a in audits.values()),
            "has_duplicate_col_names": any(a.has_duplicate_col_names for a in audits.values()),
            "has_2level_list": any(a.has_2level_list for a in audits.values()),
            "risk_rules": [{"rule_id": r.rule_id, "severity": r.severity, "reason": r.reason} for r in findings],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Audited {len(files)} Parquet file(s); risk rules: {[r['rule_id'] for r in payload['risk_rules']]}")
        return 0

    if args.cmd == "verify":
        try:
            q, sql_text = _load_sql_arg(args.query)
        except UnsupportedSQLSyntaxError as exc:
            out = {"verdict": Verdict.UNSUPPORTED.value, "detail": f"Unsupported SQL: {exc}"}
            print(json.dumps(out, indent=2) if args.json else f"[UNSUPPORTED] {exc}")
            return 3

        base_ref = resolve_table_ref(args.table)
        fmt = base_ref.format if args.format == "auto" else args.format
        tref = TableRef(
            format=fmt,  # type: ignore[arg-type]
            location=base_ref.location,
            snapshot_id=args.snapshot_id,
            version=args.version,
        )
        adapters = [get_adapter(e.strip()) for e in args.engine.split(",") if e.strip()]
        cache_p = Path(args.cache_db) if args.cache_db else None
        run_dir = (cache_p.parent / "lgms_runs") if (cache_p and args.strict_exact) else None
        store = IncrementalEvidenceStore(db_path=cache_p, strict_exact=args.strict_exact, exact_cache_dir=run_dir)
        np_pol = (
            NaNPolicy.IEEE_754
            if args.nan_policy == "ieee754"
            else (NaNPolicy.TOTAL_ORDER if args.nan_policy == "total_order" else None)
        )
        try:
            if args.guard != "off" and len(adapters) == 1:
                rg = RuntimeGuard(mode=args.guard, evidence_store=store, allow_reference_fallback=args.fallback)
                pres = rg.run(adapters[0], q, tref, nan_policy=np_pol)
                payload = {
                    "verdict": pres.verdict.value,
                    "detail": pres.report.detail,
                    "guard_mode": args.guard,
                    "decision": pres.plan.decision,
                    "mitigations": list(pres.plan.mitigations),
                    "used_reference_fallback": pres.used_reference_fallback,
                    "witness": pres.report.witness,
                }
                if args.json:
                    print(json.dumps(payload, indent=2, default=repr))
                else:
                    print(f"[{pres.verdict.value}] ({pres.plan.decision}) {pres.report.detail}")
                return _exit_code_for(pres.verdict)

            summary = verify_query_selective(q, tref, adapters, evidence_store=store, nan_policy=np_pol)
            payload = _format_report_json(summary)
            if summary.report.verdict is Verdict.INCORRECT and args.capsule_out:
                cap_target = Path(args.capsule_out)
                if args.minimize and tref.format == "parquet":
                    mres = minimize_parquet_failure(tref.local_path(), q, adapters[0], cap_target, nan_policy=np_pol)
                    tref_cap = TableRef("parquet", str(mres.minimized_table_path))
                    q_cap = mres.minimized_query
                    min_st = {
                        "before_rows": mres.stats.before_rows,
                        "after_rows": mres.stats.after_rows,
                        "before_files": mres.stats.before_files,
                        "after_files": mres.stats.after_files,
                        "before_cols": mres.stats.before_cols,
                        "after_cols": mres.stats.after_cols,
                    }
                    summary_cap = verify_query_selective(q_cap, tref_cap, [adapters[0]], nan_policy=np_pol) if mres.reproduced else summary
                    use_summary = summary_cap if summary_cap.report.verdict is Verdict.INCORRECT else summary
                    export_failure_capsule(cap_target, defect_id=cap_target.name, table_ref=tref_cap, query=q_cap, summary=use_summary, sql_text=sql_text, minimization_stats=min_st)
                else:
                    export_failure_capsule(cap_target, defect_id=cap_target.name, table_ref=tref, query=q, summary=summary, sql_text=sql_text)
                payload["capsule_dir"] = str(cap_target)

            if args.json:
                print(json.dumps(payload, indent=2, default=repr))
            else:
                print(f"[{summary.report.verdict.value}] Tier {summary.tier_used}: {summary.report.detail}")
            return _exit_code_for(summary.report.verdict)
        finally:
            store.close()

    if args.cmd == "minimize":
        try:
            q, _ = _load_sql_arg(args.query)
        except UnsupportedSQLSyntaxError as exc:
            print(json.dumps({"reproduced": False, "detail": str(exc)}))
            return 3
        adapter = get_adapter(args.engine)
        np_min = (
            NaNPolicy.IEEE_754
            if args.nan_policy == "ieee754"
            else (NaNPolicy.TOTAL_ORDER if args.nan_policy == "total_order" else None)
        )
        mres = minimize_parquet_failure(Path(args.table), q, adapter, Path(args.out), nan_policy=np_min)
        payload = {
            "reproduced": mres.reproduced,
            "minimized_table_path": str(mres.minimized_table_path),
            "before_rows": mres.stats.before_rows,
            "after_rows": mres.stats.after_rows,
            "before_files": mres.stats.before_files,
            "after_files": mres.stats.after_files,
            "before_cols": mres.stats.before_cols,
            "after_cols": mres.stats.after_cols,
            "tests_executed": mres.stats.tests_executed,
            "detail": mres.detail,
        }
        print(json.dumps(payload, indent=2) if args.json else f"Minimized={mres.reproduced}: rows {mres.stats.before_rows}->{mres.stats.after_rows}, files {mres.stats.before_files}->{mres.stats.after_files}")
        return 0 if mres.reproduced else 1

    if args.cmd == "replay":
        adapters = [get_adapter(e.strip()) for e in args.engine.split(",") if e.strip()]
        r = replay_failure_capsule(Path(args.capsule_dir), adapters, verify_checksums=not args.no_verify_checksums)
        payload = {
            "defect_id": r.defect_id,
            "reproduced": r.reproduced,
            "checksums_valid": r.checksums_valid,
            "expected_verdict": r.expected_verdict.value,
            "actual_verdict": r.actual_verdict.value,
            "detail": r.detail,
        }
        print(json.dumps(payload, indent=2) if args.json else f"Replay {r.defect_id}: reproduced={r.reproduced} checksums_valid={r.checksums_valid} ({r.actual_verdict.value})")
        return 0 if (r.checksums_valid and r.reproduced) else 2

    if args.cmd == "fuzz-history":
        import shutil
        out_root = Path(args.out_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        adapters = [get_adapter(e.strip()) for e in args.engine.split(",") if e.strip()]
        findings_out: list[dict[str, Any]] = []
        for s in range(args.seeds):
            hist = generate_table_history(s, split=args.split, table_format=args.format, num_steps=args.steps)
            run_dir = out_root / f"{args.format}_{args.split}_seed{s}"
            if run_dir.exists():
                shutil.rmtree(run_dir)
            mat = materialize_history(hist, run_dir)
            try:
                fmt = "iceberg" if args.format.startswith("iceberg") else args.format
                loc = str(mat.metadata_location if mat.metadata_location and fmt == "iceberg" else mat.table_root)
                summ = verify_query_selective(
                    ScanNode("t"),
                    TableRef(format=fmt, location=loc),  # type: ignore[arg-type]
                    adapters,
                )
                findings_out.append({"seed": s, "verdict": summ.report.verdict.value, "detail": summ.report.detail})
            finally:
                mat.close()
        if args.json:
            print(json.dumps({"runs": findings_out}, indent=2))
        else:
            for item in findings_out:
                print(f"seed={item['seed']} -> {item['verdict']}: {item['detail']}")
        return 0

    if args.cmd == "ui":
        from lakeguard.ui.server import serve_ui
        serve_ui(
            host=args.host,
            port=args.port,
            capsules_dir=Path(args.capsules_dir),
            results_dir=Path(args.results_dir),
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
