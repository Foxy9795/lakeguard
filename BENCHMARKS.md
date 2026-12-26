# LakeGuard Empirical Benchmarks & Experimental Results

All measurements below were executed locally on Windows 11 (`Python 3.12.9`, `duckdb 2.0.1`, `polars 2.2.0`, `pyarrow 26.0.1`, `pyiceberg 0.12.0`, `deltalake 1.7.0`, `datafusion 55.0.0`, `parquity 0.2.2`). Raw outputs live in [`reproductions/reproduction_results.json`](./reproductions/reproduction_results.json), [`experiments/results/campaign_summary.json`](./experiments/results/campaign_summary.json), [`experiments/results/campaign_mutations.json`](./experiments/results/campaign_mutations.json), and [`experiments/results/competitive_benchmarks.json`](./experiments/results/competitive_benchmarks.json).

## 1. Phase 5 Documented Upstream Defect Reproductions (`18` Cases)

| Category | Count | Reproduced | LakeGuard Detected | RuntimeGuard Mitigated |
|---|---:|---:|---:|---:|
| Open Upstream Bugs (`REPRODUCED_OPEN_UPSTREAM`) | 16 | 16 | 16 | 7 |
| Historical / Regression (`REPRODUCED_HISTORICAL_BUG`: `LG-023` eq-del partial delete) | 1 | 1 | 1 | 1 |
| Cross-Engine Spec Control (`CONTROL_CROSS_ENGINE_DIVERGENCE`: `LG-001` null-parent eq-delete) | 1 | 1 | 1 | - |
| **Total** | **18** | **18** | **18 (100%)** | **8** |

- **Baselines on the same 18 issues:** Simple row-count checks detected only **9 / 18** (`50%`, missing silent corruptions like `datafusion#26490`, `polars#30851`, `polars#30689`, `delta-rs#5007`, `pyiceberg#4645`, and `duckdb#27454`). `parquity 0.2.2 scan` hit `PARQUITY_CONFIG_ERR` (`SCAN_UNAVAILABLE: scan input admission requires no-follow file access`) on all 7 Parquet inputs under Windows (`0 / 7` detected).
- **Capsule Integrity & Replay:** All 10 exported capsules (`LG-019`, `LG-022`, `LG-031`, `LG-039`, `LG-042`, `LG-053`, `LG-055`, `LG-058`, `LG-059`, `LG-077`) passed `checksums_valid=true` and `reproduced=true` (`INCORRECT`) under `replay_failure_capsule`.

## 2. Phase 6 Large-Scale Stateful Campaign (`1,000` Histories / `20,346` Semantic Checks)

Executed via `uv run python experiments/run_campaign.py --histories 1000`:

- **Stateful Histories Materialized:** **1,000 / 1,000 (`0` materialization errors)** (`600 train`, `400 unseen holdout` isolated via `SHA-256(split, seed)`):
  - Feature coverage: **`18/18`** semantic features in both `train` and `holdout`
  - Generation throughput: **`0.935 s`** (`1,069.5 histories/sec`)
  - `lakeguard_storage_oracle` vs `ReferenceTableState`: **`1,000 / 1,000` (`100.0%`) `VERIFIED WITHIN DECLARED SCOPE`** (`0` false mismatches across Parquet, Delta Lake, Iceberg v2, and Iceberg v3 including `Rollback`, `Restore`, schema evolution, and equality/DV deletes).
- **Executed Semantic Test Cases:** **20,346** across Parquet, Delta Lake, Iceberg v2, and Iceberg v3:
  - `VERIFIED WITHIN DECLARED SCOPE`: **12,895** (`7,715 train` / `5,180 holdout`)
  - `INCORRECT`: **2,400** (`1,440 train` / `960 holdout`) — genuine DuckDB (`1,200`) and PyArrow (`1,200`) Parquet `INT96` timezone stripping (`UTC` vs `tz=None`) across the 400 Parquet histories; `0` false `INCORRECT` verdicts in Iceberg v2, Iceberg v3, Delta Lake, Polars, DataFusion, PyIceberg, or LakeGuard's storage/query oracles.
  - `UNSUPPORTED` (fail-closed): **4,941** (`2,966 train` / `1,975 holdout`)
  - `INCONCLUSIVE` (fail-closed): **110** (`90 train` / `20 holdout`) — all `110` occurred on DuckDB `delta_scan` reporting `DeltaKernel DeletionVectorError (16): Failed to decode DV` after synthetic `DeleteDV + Restore` histories (never falsely marked `VERIFIED`).
- **Latency & Resource Footprint:**
  - Total verification wall time: **`1,648.59 s`** (`12.34 cases/sec`)
  - Query verification latency: **p50 = `8.202 ms`**, **mean = `47.518 ms`**, **p95 = `216.643 ms`**
  - Process memory: start **`119.16 MiB`**, **peak RSS = `281.21 MiB`**
  - Max single staged table disk usage: **`222,758` bytes (`217.5 KiB`)**
  - Evidence reuse telemetry: Step A decoded **`7,381`** physical Parquet data files across all 1,000 tables against `ReferenceTableState`; Step B multi-engine selective checks reused **`36,855`** cached immutable file-slice entries across `5,000` selective verification calls (`0` redundant Step B storage file re-decodes).
- **Categorized Synthetic Failure Suite (`80` variants across 16 mutation classes):** **`80 / 80` (`100%`) TP, `0` FN**, with `ddmin` minimization reducing `M01` from **12 rows / 4 cols -> 1 row / 1 col** and `M16` from **3 rows / 2 cols -> 1 row / 1 col**.

## 3. Phase 7 Matched Competitive Benchmarks (`experiments/run_competitive_bench.py`)

### 3.1 Multi-Snapshot Append Scaling (`5`, `10`, `20`, `50` Sequential Commits)

| Snapshots ($N$) | Naive Uncached (`ms`) | Naive File Decodes | LakeGuard Incremental (`ms`) | LG Strict-Exact `.lgms` (`ms`) | LG File Decodes / Reused | Speedup (Inc / Strict vs Naive) | SQLancer-TLP DuckDB (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 516.25 | 15 | 405.91 | 572.33 | 5 / 10 | 1.27x / 0.90x | 175.99 |
| 10 | 1,562.00 | 55 | 1,610.02 | 2,114.38 | 10 / 45 | 0.97x / 0.74x | 718.82 |
| 20 | 5,220.68 | 210 | 2,960.17 | 3,117.82 | 20 / 190 | **1.76x / 1.67x** | 828.69 |
| 50 | 27,320.86 | 1,275 | 12,664.24 | 14,273.27 | **50 / 1,225** | **2.16x / 1.91x** | 4,281.52 |

*Analysis:* LakeGuard reduces storage reference decodes quadratically from **$N(N+1)/2 = 1,275$** down to **$N = 50$ (`25.5x` decode reduction)** in both SHA-256 and collision-free external-sort `.lgms` modes (`strict_exact=True` incurs minor I/O overhead on small $N \le 10$ before scaling cleanly to `1.91x` at $N=50$). SQLancer-style TLP runs faster in SQL by reusing one open DuckDB connection and performing **zero** independent storage verification (missing 5/5 capability matrix defects where DuckDB/DataFusion/storage disagree).

### 3.2 Partition/Bounds Selective Localization (`32` Files -> `1` Target) & `RuntimeGuard` Overhead

- **32-Partition Point Query:** Full-table verification decoded `32` files in **`1,113.81 ms`**; localized selective verification pruned `31` files (`1` kept, **`96.9%` file I/O reduction**) and finished in **`599.57 ms`** (`1.86x` faster).
- **`RuntimeGuard` Overhead (`100`-row Parquet):** Unprotected DuckDB = `56.156 ms`; `guard verify-only` (clean) = `64.443 ms`; `guard protect` (`ALLOW` clean query) = **`68.995 ms`**; `guard protect` (`MITIGATE` IEEE-754 `NaN` rewrite + verify) = `125.945 ms` (`rss_mib = 185.84`).
- **`Parquity 0.2.2` Benchmark:** `parquity smoke --json` completed in **`2,420.67 ms`** (`rc=0`); `parquity fuzz --examples 12 --seed 7` completed in **`14,033.74 ms`** (`rc=1`); LakeGuard's 12-query multi-engine Parquet verification (`DuckDB`, `Polars`, `PyArrow`) completed in **`1,152.54 ms`**.
