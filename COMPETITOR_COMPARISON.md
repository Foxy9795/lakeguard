# Competitor Comparison & Honest Trade-Offs

Based on primary source/repo verification of 39 systems and papers (`research/competitors.json`, `research/competitors_report.md`) plus matched local execution benchmarks (`experiments/run_competitive_bench.py`, `experiments/results/competitive_benchmarks.json`).

## 1. Capability Comparison Matrix

| Capability | LakeGuard | Parquity (`0.2.2`) | SQLancer (`v2/main`) | Veridelta / Difflake / `duck_diff` | GX / Pandera / Deequ | PVDM (`2026`) |
|---|---|---|---|---|---|---|
| **Formats** | Parquet, Iceberg v1/v2/v3, Delta Lake | Single `.parquet` files only | Internal SQL tables (minimal CREATE/INSERT on DF/Spark) | Parquet, Iceberg, Delta, CSV, SQL | DataFrames / SQL DBs | Iceberg, Delta write commits |
| **Independent Semantic Oracle** | Pushdown-free physical readers + relational $\mathcal{F}_{\text{ref}}$ | `check`/`fuzz` only (full-file `SELECT *`); none in `scan` | Self-referential (`TLP`, `NoREC`, `EET`, `CODDTest`) | None (relies on DuckDB/Polars itself) | Engine-self assertions | Keyed write notary hash |
| **Stateful Table History** | `ReferenceTableState` + rename/drop/reuse/deletes/rollback | Stateless (`Parquity` single file) | Stateless | Snapshot-pair diff | Metric states only | Single write commit |
| **Query Semantics & Pushdown** | Filter, Project, Join, Agg, Distinct, Sort, Limit + NaN policy | Full-file read only | Filters/joins/aggs (no file stats guard) | PK join / schema diff | Single-engine checks | None |
| **Runtime Guard / Fallback** | Selective stats disable, IEEE-754 rewrite, ref fallback | Offline CLI | Offline fuzzer | CI diff | Pipeline quarantine | Pre-commit write gate |
| **Windows Native `scan`** | Full support (`verify`, `audit-file`, `replay`, UI) | `scan` blocked (`O_NOFOLLOW` config error) | Java/Maven JVM | Native Python/C++ | Native Python | JVM/Spark |

## 2. Where Competitors Outperform LakeGuard (Honest Assessment)

1. **SQLancer / SQLsmith (Expression & Crash Fuzzing Breadth):** SQLancer supports 22 DBMSs with arbitrarily nested correlated subqueries, window functions, CTEs, and vendor-specific SQL extensions that lie outside LakeGuard's scoped $\mathcal{F}_{\text{ref}}$ fragment (`UNSUPPORTED`). For internal single-DBMS parser/optimizer crash hunting, SQLancer has vastly larger SQL grammar coverage.
2. **Parquity (Writer $\times$ Reader Physical Compatibility Matrix & Fast Parquet Byte Fuzzing):** On POSIX systems, Parquity's `check` / `fuzz` matrix tests 14 Parquet types systematically across `pyarrow` $\times$ `duckdb` $\times$ `polars` $\times$ `fastparquet` writers and readers with built-in writer profiles (`compression-gzip`, `row-group-2`, etc.) and clean single-file startup overhead (~0.9s `smoke`). LakeGuard focuses on reading existing Parquet/Iceberg/Delta tables and query correctness rather than fuzzing writer library encoders.
3. **Datafold Cloud / Monte Carlo / Soda Cloud / DQX (Production Warehouse & Lineage SaaS):** Managed scheduling, Slack/PagerDuty alerting, petabyte-scale distributed Spark/Snowflake connectors, and cross-warehouse SQL diffing over non-lakehouse proprietary systems (Snowflake, Redshift, BigQuery, Oracle) are outside LakeGuard's local/CI lakehouse scope.
4. **Apache XTable (`0.5.0-incubating`):** Provides actual bi-directional catalog metadata conversion across Hudi/Iceberg/Delta logs; LakeGuard audits tables rather than converting metadata formats.

## 3. Where LakeGuard Demonstrates Clear Technical Advantage

- **Detects Silent Bugs Invisible to All Tested Competitors:** Upstream open bugs such as `datafusion#26490` (NaN silently replaced by constant in `SELECT`), `pola-rs#30851` (`scan_delta` INT96 saturation to `2262-04-11`), `pola-rs#30689`/`pyiceberg#4318` (renamed+reused col hijack), `duckdb-delta#443` (widened float->double pruning), `duckdb-iceberg#1837` (`truncate(W, INT32_MIN)`), and `arrow#55948` (`(-0.0, +0.0)` skip) require both pushdown-free metadata inspection and stateful/independent reference evaluation.
- **Avoids Self-Referential & Shared-Engine Blind Spots:** `Veridelta`/`Difflake`/`duck_diff` trust DuckDB or Polars on both sides; SQLancer `TLP`/`NoREC` cannot detect bugs shared uniformly across rewritten queries (like physical INT96 corruption or DataFusion constant-column substitution).
- **Sub-linear Commit Scaling:** `Ev_ref` immutable slice composition + `Ev_eng` caching avoid $O(N^2)$ re-verification across append histories while offering a zero-hash external-sort `.lgms` verification mode (`strict_exact=True`).
