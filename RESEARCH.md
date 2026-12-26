# LakeGuard Phase 1 & Phase 2 Research Findings

## 1. Documented Upstream Defect Investigation (96 Verified Issues)

LakeGuard began by auditing 8 initial GitHub leads and discovering 88 additional real-world correctness and interoperability issues across 12 ecosystems (`research/defects_catalog.json`, `research/defects_report.md`):

- **Total Cataloged:** 96 defects (`60 Open`, `36 Closed/Resolved`; `52 CRITICAL`, `39 HIGH`, `5 MEDIUM`).
- **Initial Leads Verified:** `apache/iceberg#19333` (OPEN — null parent struct vs nested equality deletes), `#19318` (OPEN — `TIMESTAMP_MILLIS` Bloom/parquet-mr literal unit mismatch), `#19304` (OPEN — `cherrypick_snapshot` bypassing MOR deletes), `#19286` (OPEN — `rewrite_position_delete_files` dropping deletes after partition name reuse), `#19271` (OPEN — time-travel pushed filter dropped), `ClickHouse#128578` (CLOSED/MERGED `#128679` — reused column name binding old stats), `datafusion-comet#7040` (OPEN EPIC — nested Parquet/Iceberg scan divergences), `trinodb/trino#30544` (OPEN — type-widened stats/Bloom silent row drop).
- **Local Phase 5 Reproduction Outcome:** All 17 local Python candidates plus `LG-001` control (`18/18`) were tested against installed software (`pyiceberg 0.12.0`, `pyarrow 26.0.1`, `deltalake 1.7.0`, `duckdb 2.0.1`, `polars 2.2.0`, `datafusion 55.0.0`) in `reproductions/run_reproductions.py`, yielding **16 reproduced open upstream bugs**, **1 closed historical partial-eq-delete check (`LG-023`)**, and **1 cross-engine null-parent eq-delete control (`LG-001`)**. Full evidence and replay capsules live under `reproductions/reproduction_results.json` and `capsules/`.

## 2. Phase 2 Architectural Gate & Paradigm Pivot

Three candidate architectures were prototyped and stress-tested (`research/architecture_gate_theory.md`, `prototypes/`):
1. **Proto A — Stateful History + Differential Interop Only:** Caught history evolution bugs when engines disagreed, **failed (`0/1` on correlated bugs)** when engines shared the same fault (e.g., naive Parquet pushdown or writer corruption).
2. **Proto B — Independent Semantic Reference Oracle Only:** Caught 10/10 real/synthetic bugs including silent writer corruption and correlated engine errors, **failed scalability** due to $O(N \cdot |S|)$ full re-execution across multi-snapshot histories.
3. **Proto C -> Architecture F — Proof-Guided Selective Verification & Protection:** Combines independent storage/history oracles with content-addressed immutable slice reuse (`Ev_ref` / `Ev_eng`), conservative bounds localization, external-sort `.lgms` zero-hash verification, and `RuntimeGuard` safe mitigation / fallback. Architecture F was selected and implemented in full.

## 3. Broader Foundational Opportunities Discovered

During implementation and upstream testing, several ecosystem-wide opportunities emerged:
- **`parquity 0.2.2` Windows Gap & File-Scope Gap:** Direct testing revealed `parquity scan` fails on Windows with `SCAN_UNAVAILABLE: scan input admission requires no-follow file access`, and Parquity lacks SQL predicate pushdown, table-format logs, and stateful histories.
- **DataFusion Constant-Column NaN Bug (`#26490`) & DuckDB/Delta Widening Precision Loss (`#443`):** Demonstrated that ordinary row counts, schemas, and `SELECT *` round-trips cannot detect value substitution (`NaN -> -8.6e-27`) or decimal-in-JSON pruning (`0.1f > 0.1d`) without an independent pushdown-free reader.
- **Portable Failure Capsules with Embedded Rebased URIs:** Reproducible bug reports across Iceberg/Delta histories require rebasing embedded file URIs (both `file://` and bare POSIX/Windows paths inside Avro manifests) and optional embedded stateful expectations (`LG-022`, `LG-039`, `LG-042`, `LG-059`) so one command (`lakeguard replay`) deterministically reproduces failures anywhere.
