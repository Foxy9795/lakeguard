# Independent Audit Guide (`AUDIT_GUIDE.md`)

This guide enables an independent reviewer (e.g., ChatGPT Dot) to reproduce every claim, unit/integration/adversarial test, real upstream defect capsule, Phase 6 scale experiment, and Phase 7 competitive benchmark from a clean offline Python/uv shell.

## 1. Environment & Quick Verification

```powershell
cd lakeguard
uv sync --locked
uv run pytest -v
```

**Fast 1-Command CLI Smoke Verification:**

```powershell
uv run lakeguard capabilities --json
uv run lakeguard replay capsules/LG-053 --engine duckdb --json
uv run lakeguard replay capsules/LG-077 --engine datafusion --json
```

Expected exit codes: `0` = verified / capsule reproduced faithfully, `2` = `INCORRECT` semantic violation detected, `3` = `UNSUPPORTED` or `INCONCLUSIVE` (fail-closed).

## 2. Reproducing All 18 Phase 5 Upstream Defects & Capsules

```powershell
uv run python reproductions/run_reproductions.py
```

Outputs are written directly to `reproductions/reproduction_results.json` and portable SHA-256 capsules are generated under `capsules/LG-*/` (every capsule contains `manifest.json`, SHA-256 checksums, exact dependency versions, and staged input tables).

To verify tampering detection manually: modify 1 byte inside `capsules/LG-077/table/*.parquet` and run `uv run lakeguard replay capsules/LG-077 --engine datafusion` (fails checksum integrity cleanly).

## 3. Reproducing Phase 6 Large-Scale Campaign (`1,000` Histories / `20,000+` Cases)

```powershell
uv run python experiments/run_campaign.py --histories 1000
```

- Quick pilot (`~45s`): `uv run python experiments/run_campaign.py --histories 20`
- Generates raw outputs under `experiments/results/`:
  - `campaign_corpus_spec.json` (generated upfront independently of verification)
  - `campaign_summary.json` (confusion metrics, format/engine/split breakdowns, RSS, timings)
  - `campaign_mutations.json` (80 categorized synthetic variants across 16 bug classes + `ddmin` minimization stats)
  - `campaign_cases.csv` (row-level telemetry for every executed case)

## 4. Reproducing Phase 7 Matched Competitive Benchmarks

```powershell
uv run python experiments/run_competitive_bench.py
```

Writes `experiments/results/competitive_benchmarks.json` benchmarking `parquity 0.2.2`, `SQLancer`-style `TLP` + `NoREC` over DuckDB, PK/row-count/sum diff, uncached full reference re-execution, `LakeGuard` incremental `Ev_ref`/`Ev_eng` (`strict_exact=False` and `True`), 32-partition selective localization, and `RuntimeGuard` overhead on identical hardware.

## 5. Local Developer Inspection UI & Integration Demos

```powershell
uv run pytest tests/unit/test_ui_and_cli.py -v
uv run lakeguard ui --port 8765
```

Or run each downstream integration prototype directly:
- `uv run python examples/integrations/pytest_ci_gate_demo.py`
- `uv run python examples/integrations/duckdb_runtime_guard_demo.py`
- `uv run python examples/integrations/cross_engine_table_audit_demo.py`
- `uv run python examples/integrations/sqlite_incremental_ci_hook_demo.py`
