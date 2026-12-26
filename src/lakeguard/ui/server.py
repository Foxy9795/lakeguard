"""Zero-dependency local inspection web dashboard consuming genuine LakeGuard artifacts & engines."""

from __future__ import annotations

from functools import partial
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from lakeguard.adapters import ADAPTER_REGISTRY, TableRef, get_adapter, resolve_table_ref
from lakeguard.core.verdict import NaNPolicy
from lakeguard.guard import replay_failure_capsule
from lakeguard.oracle.delta_reader import load_delta_snapshot_state, read_delta_table
from lakeguard.oracle.iceberg_reader import load_iceberg_snapshot_state, read_iceberg_table
from lakeguard.oracle.parquet_reader import audit_parquet_metadata, read_parquet_file_pushdown_free
from lakeguard.selective import verify_query_selective
from lakeguard.sql_parser import UnsupportedSQLSyntaxError, parse_sql_to_ast

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>LakeGuard — Semantic Verification Inspector</title>
<style>
  :root {
    --bg: #0f1419; --card: #161d26; --border: #263140; --fg: #e6edf3;
    --muted: #8b949e; --accent: #3b82f6; --ok: #22c55e; --bad: #ef4444; --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.45; }
  header { padding: 14px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #0c1015; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: .3px; }
  .pill { font-size: 12px; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); }
  .pill.ok { color: var(--ok); border-color: rgba(34,197,94,.4); }
  .pill.bad { color: var(--bad); border-color: rgba(239,68,68,.4); }
  .pill.warn { color: var(--warn); border-color: rgba(245,158,11,.4); }
  nav { display: flex; gap: 8px; padding: 12px 24px; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  nav button { background: var(--card); color: var(--fg); border: 1px solid var(--border); padding: 7px 14px; border-radius: 6px; cursor: pointer; font-size: 13px; }
  nav button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  main { max-width: 1280px; margin: 20px auto; padding: 0 24px 40px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 20px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; }
  .card h3 { margin: 0 0 8px; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: .5px; }
  .metric { font-size: 26px; font-weight: 700; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  pre { background: #0a0e13; border: 1px solid var(--border); padding: 12px; border-radius: 6px; overflow: auto; font-size: 12px; max-height: 340px; }
  .panel { display: none; }
  .panel.active { display: block; }
  .btn { background: var(--accent); color: #fff; border: none; padding: 6px 12px; border-radius: 5px; cursor: pointer; font-size: 12px; }
  input, select { background: #0a0e13; color: var(--fg); border: 1px solid var(--border); padding: 6px 10px; border-radius: 5px; font-size: 13px; }
</style>
</head>
<body>
<header>
  <h1>LakeGuard Semantic Verification Inspector</h1>
  <span class="pill ok" id="hdrStatus">Loading real workspace artifacts...</span>
</header>
<nav>
  <button class="active" onclick="showTab('overview', this)">Overview &amp; Benchmarks</button>
  <button onclick="showTab('repros', this)">Upstream Defects (Phase 5)</button>
  <button onclick="showTab('capsules', this)">Failure Capsules &amp; Replay</button>
  <button onclick="showTab('inspect', this)">Table / History Inspector</button>
  <button onclick="showTab('engines', this)">Engine Capabilities</button>
</nav>
<main>
  <section id="tab-overview" class="panel active">
    <div class="grid" id="overviewCards"></div>
    <div class="card"><h3>Competitive Benchmarks &amp; Campaign Telemetry</h3><pre id="benchJson">Loading...</pre></div>
  </section>
  <section id="tab-repros" class="panel">
    <div class="card">
      <h3>Real Upstream Defect Reproductions</h3>
      <table><thead><tr><th>ID</th><th>Class</th><th>Engine</th><th>Repro</th><th>LakeGuard</th><th>Guard</th><th>Summary</th></tr></thead><tbody id="reproBody"></tbody></table>
    </div>
  </section>
  <section id="tab-capsules" class="panel">
    <div class="card">
      <h3>Saved Portable Failure Capsules</h3>
      <table><thead><tr><th>Capsule</th><th>Format</th><th>Verdict</th><th>Risk Rules</th><th>Action</th></tr></thead><tbody id="capsBody"></tbody></table>
    </div>
    <div class="card" style="margin-top:14px"><h3>Capsule Manifest / Replay Output</h3><pre id="capDetail">Select a capsule or click Replay.</pre></div>
  </section>
  <section id="tab-inspect" class="panel">
    <div class="card">
      <h3>Inspect Local Table Path (Parquet / Iceberg / Delta)</h3>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">
        <input id="tblPath" style="flex:1;min-width:260px" placeholder="Path to local Parquet file/dir, Iceberg metadata.json/dir, or Delta dir"/>
        <button class="btn" onclick="inspectTable()">Inspect Physical Storage &amp; History</button>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">
        <input id="sqlQuery" style="flex:2;min-width:260px" value="SELECT * FROM t" placeholder="Scoped SQL query (e.g., SELECT id, x FROM t WHERE x &gt; 0)"/>
        <input id="sqlEngines" style="width:180px" value="duckdb,polars" placeholder="Engines csv"/>
        <button class="btn" onclick="verifyTableSQL()">Verify SQL Query</button>
      </div>
      <pre id="tblInspectOut">Enter a local table path above to inspect schema evolution, snapshots, stats audits, and decoded rows.</pre>
    </div>
  </section>
  <section id="tab-engines" class="panel">
    <div class="card">
      <h3>Registered Local Engine Adapters</h3>
      <table><thead><tr><th>Engine</th><th>Version</th><th>Formats</th><th>NaN Policy</th><th>Time Travel</th><th>Notes</th></tr></thead><tbody id="engBody"></tbody></table>
    </div>
  </section>
</main>
<script>
function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (btn) btn.classList.add('active');
}
async function loadAll() {
  const res = await fetch('/api/overview');
  const data = await res.json();
  document.getElementById('hdrStatus').textContent = `Capsules: ${data.capsules.length} | Engines: ${Object.keys(data.engines).length}`;
  const cards = [];
  if (data.reproductions && !data.reproductions.missing) {
    const r = data.reproductions;
    cards.push(['Upstream Defects Reproduced', `${r.reproduced_open_upstream + r.reproduced_historical_bug}/${r.total_tested}`]);
    cards.push(['LakeGuard Detected', `${r.lakeguard_detected_count}/${r.total_tested}`]);
    cards.push(['Runtime Guard Mitigated', `${r.runtime_guard_mitigated_count}`]);
  }
  if (data.campaign && !data.campaign.missing) {
    cards.push(['Stateful Histories Tested', `${data.campaign.total_histories}`]);
    cards.push(['Semantic Cases Verified', `${data.campaign.total_semantic_test_cases}`]);
    cards.push(['Synthetic Mutations Caught', `${data.campaign.synthetic_tp}/${data.campaign.total_synthetic_mutations}`]);
  }
  if (!cards.length) {
    cards.push(['Registered Engines', `${Object.keys(data.engines).length}`]);
    cards.push(['Exported Capsules', `${data.capsules.length}`]);
  }
  document.getElementById('overviewCards').innerHTML = cards.map(c => `<div class="card"><h3>${c[0]}</h3><div class="metric">${c[1]}</div></div>`).join('');
  document.getElementById('benchJson').textContent = JSON.stringify({campaign: data.campaign, competitive: data.competitive}, null, 2);

  const rBody = document.getElementById('reproBody');
  const defects = (data.reproductions && data.reproductions.defects) ? data.reproductions.defects : [];
  rBody.innerHTML = defects.map(d => `<tr>
    <td><a href="${d.source_url}" target="_blank" style="color:var(--accent)">${d.id}</a></td>
    <td>${d.classification}</td><td>${d.engine_under_test}</td>
    <td><span class="pill ${d.reproduced_defect ? 'ok' : 'bad'}">${d.reproduced_defect}</span></td>
    <td><span class="pill ${d.lakeguard_detected ? 'ok' : 'bad'}">${d.lakeguard_detected}</span></td>
    <td>${d.runtime_guard_mitigated === null ? '-' : d.runtime_guard_mitigated}</td>
    <td>${d.lakeguard_mechanism}</td>
  </tr>`).join('') || '<tr><td colspan="7">No reproduction_results.json generated yet.</td></tr>';

  const cBody = document.getElementById('capsBody');
  cBody.innerHTML = data.capsules.map(c => `<tr>
    <td>${c.defect_id}</td><td>${c.table_format}</td><td><span class="pill bad">${c.verdict}</span></td>
    <td>${(c.risk_rules || []).join(', ') || '-'}</td>
    <td><button class="btn" onclick='showCapsule("${c.defect_id}")'>Manifest</button> <button class="btn" onclick='replayCap("${c.defect_id}")'>Replay</button></td>
  </tr>`).join('') || '<tr><td colspan="5">No exported failure capsules found.</td></tr>';

  document.getElementById('engBody').innerHTML = Object.values(data.engines).map(e => `<tr>
    <td><b>${e.engine_name}</b></td><td>${e.engine_version}</td><td>${e.supported_formats.join(', ')}</td>
    <td>${e.nan_policy}</td><td>${e.supports_time_travel}</td><td>${e.notes}</td>
  </tr>`).join('');
}
async function showCapsule(id) {
  const r = await fetch('/api/capsule?id=' + encodeURIComponent(id));
  document.getElementById('capDetail').textContent = JSON.stringify(await r.json(), null, 2);
}
async function replayCap(id) {
  document.getElementById('capDetail').textContent = 'Replaying capsule ' + id + '...';
  const r = await fetch('/api/replay', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({id})});
  document.getElementById('capDetail').textContent = JSON.stringify(await r.json(), null, 2);
}
async function inspectTable() {
  const p = document.getElementById('tblPath').value.trim();
  const r = await fetch('/api/inspect?path=' + encodeURIComponent(p));
  document.getElementById('tblInspectOut').textContent = JSON.stringify(await r.json(), null, 2);
}
async function verifyTableSQL() {
  const path = document.getElementById('tblPath').value.trim();
  const sql = document.getElementById('sqlQuery').value.trim();
  const engines = document.getElementById('sqlEngines').value.split(',').map(s => s.trim()).filter(Boolean);
  document.getElementById('tblInspectOut').textContent = 'Running verification...';
  const r = await fetch('/api/verify', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({path, sql, engines})});
  document.getElementById('tblInspectOut').textContent = JSON.stringify(await r.json(), null, 2);
}
loadAll();
</script>
</body>
</html>
"""


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"missing": True, "path": str(path)}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": str(exc), "path": str(path)}


class _LakeGuardUIHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        *args: Any,
        capsules_dir: Path,
        results_dir: Path,
        repro_json: Path,
        **kwargs: Any,
    ) -> None:
        self.capsules_dir = capsules_dir
        self.results_dir = results_dir
        self.repro_json = repro_json
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, indent=2, default=repr).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html: str, status: int = 200) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _list_capsules(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.capsules_dir.is_dir():
            return out
        for man_p in sorted(self.capsules_dir.glob("*/manifest.json")):
            try:
                man = json.loads(man_p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "defect_id": man.get("defect_id", man_p.parent.name),
                        "table_format": man.get("table_format"),
                        "verdict": man.get("verdict"),
                        "risk_rules": man.get("risk_rules", []),
                        "detail": man.get("detail"),
                    }
                )
            except Exception:
                continue
        return out

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(_DASHBOARD_HTML)
            return

        if parsed.path == "/api/overview":
            engines = {k: get_adapter(k).capabilities.to_dict() for k in sorted(ADAPTER_REGISTRY)}
            self._send_json(
                {
                    "engines": engines,
                    "capsules": self._list_capsules(),
                    "reproductions": _read_json_if_exists(self.repro_json),
                    "campaign": _read_json_if_exists(self.results_dir / "campaign_summary.json"),
                    "competitive": _read_json_if_exists(self.results_dir / "competitive_benchmarks.json"),
                }
            )
            return

        if parsed.path == "/api/capsule":
            qs = parse_qs(parsed.query)
            cid = (qs.get("id") or [""])[0]
            cand = (self.capsules_dir / cid / "manifest.json").resolve()
            if not cid or not cand.is_relative_to(self.capsules_dir.resolve()) or not cand.is_file():
                self._send_json({"error": f"Unknown capsule {cid!r}"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(json.loads(cand.read_text(encoding="utf-8")))
            return

        if parsed.path == "/api/inspect":
            qs = parse_qs(parsed.query)
            raw_p = (qs.get("path") or [""])[0].strip()
            if not raw_p:
                self._send_json({"error": "Missing path query parameter"}, status=HTTPStatus.BAD_REQUEST)
                return
            p = Path(raw_p).resolve()
            if not p.exists():
                self._send_json({"error": f"Path not found: {p}"}, status=HTTPStatus.NOT_FOUND)
                return
            tref = resolve_table_ref(str(p))
            if tref.format == "iceberg":
                st = load_iceberg_snapshot_state(p)
                rd = read_iceberg_table(p)
                self._send_json(
                    {
                        "format": "iceberg",
                        "format_version": st.format_version,
                        "current_snapshot_id": st.snapshot_id,
                        "schema_fields": [{"id": f.field_id, "name": f.name, "type": repr(f.logical_type)} for f in st.schema.fields],
                        "data_files_count": len(st.data_files),
                        "delete_files_count": len(st.pos_delete_files) + len(st.eq_delete_files) + len(st.dv_files),
                        "verdict": rd.verdict.value,
                        "detail": rd.detail,
                        "sample_rows": rd.rows[:25],
                    }
                )
                return
            if tref.format == "delta":
                st_d = load_delta_snapshot_state(p)
                rd_d = read_delta_table(p)
                self._send_json(
                    {
                        "format": "delta",
                        "version": st_d.version,
                        "column_mapping_mode": st_d.column_mapping_mode,
                        "partition_columns": list(st_d.partition_columns),
                        "schema_fields": [{"id": f.field_id, "name": f.name, "type": repr(f.logical_type)} for f in st_d.schema.fields],
                        "active_files_count": len(st_d.active_files),
                        "verdict": rd_d.verdict.value,
                        "detail": rd_d.detail,
                        "sample_rows": rd_d.rows[:25],
                    }
                )
                return
            # Parquet
            pfiles = sorted(p.rglob("*.parquet")) if p.is_dir() else [p]
            aud = {pf.name: audit_parquet_metadata(pf) for pf in pfiles[:10]}
            dec = read_parquet_file_pushdown_free(pfiles[0]) if pfiles else None
            self._send_json(
                {
                    "format": "parquet",
                    "files_count": len(pfiles),
                    "has_int96": any(a.has_int96 for a in aud.values()),
                    "has_duplicate_col_names": any(a.has_duplicate_col_names for a in aud.values()),
                    "has_2level_list": any(a.has_2level_list for a in aud.values()),
                    "verdict": dec.verdict.value if dec else "INCONCLUSIVE",
                    "sample_rows": dec.rows[:25] if dec else [],
                }
            )
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/replay", "/api/verify"):
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        if parsed.path == "/api/verify":
            raw_p = str(body.get("path", "")).strip()
            sql_text = str(body.get("sql", "SELECT * FROM t")).strip()
            if not raw_p:
                self._send_json({"error": "Missing table path"}, status=HTTPStatus.BAD_REQUEST)
                return
            p = Path(raw_p).resolve()
            if not p.exists():
                self._send_json({"error": f"Path not found: {p}"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                q_ast = parse_sql_to_ast(sql_text)
            except UnsupportedSQLSyntaxError as exc:
                self._send_json({"verdict": "UNSUPPORTED", "detail": f"Unsupported SQL: {exc}"}, status=HTTPStatus.OK)
                return
            eng_raw = body.get("engines") or ["duckdb", "polars"]
            if isinstance(eng_raw, str):
                eng_names = [x.strip() for x in eng_raw.split(",") if x.strip()]
            else:
                eng_names = [str(x).strip() for x in eng_raw if str(x).strip()]
            try:
                adapters = [get_adapter(e) for e in eng_names]
            except KeyError as exc:
                self._send_json({"error": f"Unknown engine: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return
            np_str = str(body.get("nan_policy", "total_order")).lower()
            np_pol = NaNPolicy.IEEE_754 if np_str == "ieee754" else NaNPolicy.TOTAL_ORDER
            tref = resolve_table_ref(str(p))
            summ = verify_query_selective(q_ast, tref, adapters, nan_policy=np_pol)
            self._send_json(
                {
                    "verdict": summ.report.verdict.value,
                    "tier_used": summ.tier_used,
                    "detail": summ.report.detail,
                    "risk_rules": [r.rule_id for r in summ.risk_findings],
                    "files_scanned": summ.files_scanned,
                    "files_reused": summ.files_reused,
                    "witness": summ.report.witness,
                    "engine_outcomes": {
                        en: {"verdict": rep.verdict.value, "detail": rep.detail, "witness": rep.witness}
                        for en, rep in summ.engine_outcomes.items()
                    },
                }
            )
            return
        cid = str(body.get("id", ""))
        cdir = (self.capsules_dir / cid).resolve()
        if not cid or not cdir.is_relative_to(self.capsules_dir.resolve()) or not (cdir / "manifest.json").is_file():
            self._send_json({"error": f"Unknown capsule {cid!r}"}, status=HTTPStatus.NOT_FOUND)
            return
        man = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
        default_eng = {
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
        }.get(cid, "duckdb" if man.get("table_format") != "delta" else "deltalake")
        req_eng = str(body.get("engine") or default_eng)
        rep = replay_failure_capsule(cdir, [get_adapter(req_eng)], verify_checksums=True)
        self._send_json(
            {
                "defect_id": rep.defect_id,
                "engine": req_eng,
                "checksums_valid": rep.checksums_valid,
                "reproduced": rep.reproduced,
                "expected_verdict": rep.expected_verdict.value,
                "actual_verdict": rep.actual_verdict.value,
                "detail": rep.detail,
            }
        )


def create_ui_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    capsules_dir: Path | None = None,
    results_dir: Path | None = None,
    repro_json: Path | None = None,
) -> ThreadingHTTPServer:
    root = Path.cwd()
    caps = (capsules_dir or (root / "capsules")).resolve()
    res = (results_dir or (root / "experiments" / "results")).resolve()
    rep = (repro_json or (root / "reproductions" / "reproduction_results.json")).resolve()
    handler_cls = partial(_LakeGuardUIHandler, capsules_dir=caps, results_dir=res, repro_json=rep)
    return ThreadingHTTPServer((host, port), handler_cls)


def serve_ui(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    capsules_dir: Path | None = None,
    results_dir: Path | None = None,
) -> None:
    srv = create_ui_server(host=host, port=port, capsules_dir=capsules_dir, results_dir=results_dir)
    print(f"LakeGuard UI listening on http://{host}:{srv.server_address[1]}/", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
