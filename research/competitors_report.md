# LakeGuard Phase 1 Competitor & Literature Audit (Spec Section 6)

**Date:** 2026-12-08  
**Scope:** 39 verified tools, frameworks, commercial platforms, and peer-reviewed/preprint papers spanning DBMS fuzzing, columnar/Parquet interoperability, lakehouse benchmarks & converters, data diffing, declarative data quality, commercial observability, and academic database/lakehouse testing.  
**Machine-Readable Companion:** [`competitors.json`](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/competitors.json) (all 39 entries with the 11 mandatory evaluation attributes and primary source citations).

> [!NOTE]
> **Prior-Art Discipline:** Ordinary differential testing, fuzzing, property-based testing (PBT), primary-key data comparison, and static metadata checks are well-established prior art across the systems audited below. This report isolates the specific, unaddressed architectural intersection rather than over-claiming novelty on individual building blocks.

---

## 1. Executive Summary & Capability Matrix

Across 39 audited systems and papers, existing tooling clusters into six disconnected silos, none of which solves **stateful, cross-engine lakehouse table-history and query-plan semantic correctness with an independent reference oracle and runtime risk gating**:

| System / Category | Formats & Engines | Stateful Table History | Runtime Query-Plan Guard | Independent Reference Oracle | Key Failures Missed |
|---|---|---|---|---|---|
| **SQLancer** (`v2.0.0` / active `main`) | Internal DBMS SQL (DuckDB, Spark, DataFusion, ClickHouse, Postgres, etc.) | No (random SQL DDL/DML; Spark/DataFusion CREATE+INSERT only) | No (offline infinite fuzzing) | Partial (PQS only, unmaintained; TLP/NoREC/DQE/DQP/EET/CODDTest self-referential) | Cross-engine Parquet/Iceberg/Delta interop, field-ID reuse, deletes, Parquet stats pushdown |
| **SQLsmith** (`v1.5`) | PostgreSQL, SQLite 3, MonetDB | No | No (offline crash fuzzer) | No (crash/timeout/SQLSTATE only) | All silent logic bugs, all lakehouse/columnar formats |
| **Parquity** (`v0.2.2`) | Single `.parquet` files (PyArrow, DuckDB, Polars, DataFusion R-only, fastparquet, IPC bridges) | No (explicitly stateless single file) | No (full-file `read_parquet` round-trip/scan) | Yes in `check`/`fuzz` (`parquity.case.v1`); No in `scan` | Iceberg/Delta/Hudi logs, schema evolution, drop+name-reuse, deletes, SQL filter/stats pushdown, multiset order-free checks |
| **Apache Arrow Archery** | Arrow IPC, Flight, C Data (C++, Java, JS, .NET, Go, Rust, Ruby, nanoarrow) | No | No (CI harness) | Yes (canonical Arrow JSON / golden archives) | Parquet encodings/stats, lakehouse table formats, SQL planners |
| **Apache Parquet Testing** | Static `.parquet` & Variant binary test fixtures | No | No (passive corpus) | Partial (`*_expect.csv`, in-file PLAIN cols) | Dynamic query-plan bugs, table-format histories, non-fixture edge cases |
| **Apache Iceberg Tests** (`1.12.0`) | Iceberg v1/v2/v3 over Parquet/ORC/Avro (Spark 3.5/4.0/4.1, Flink, Hive) | Yes (JVM unit/integration suites) | No (build-time JUnit) | Handwritten JUnit assertions | Non-JVM engine divergences (DuckDB, Polars, PyIceberg, DataFusion) |
| **IcebergMatrix** (`icebergmatrix.org`) | Iceberg V2/V3 across Spark, DuckDB 2.0, PyIceberg, Polars, Daft, Trino, Cloud | Partial (per-feature probes) | No (offline capability matrix) | Partial (relies on Spark as "authoritative inspector") | Data-value bugs (NaN pushdown, decimal rounding), complex multi-step history interactions, Delta/Hudi |
| **Microsoft LST-Bench** | Delta Lake, Hudi, Iceberg (Spark, Trino, Databricks, Snowflake, Fabric) | Workload-level perf only | No (benchmark) | No (timing/telemetry only) | All silent data-correctness bugs |
| **Microsoft LakeBench** (`v2.2.0`) | Delta Lake only (Spark, DuckDB, Polars, Daft, Sail, Fabric/DBSQL) | Fixed ELT phases (perf only) | No (benchmark) | No (SQLGlot rendering fingerprints only) | Iceberg/Hudi, silent result-set mismatches |
| **Apache XTable** (`0.5.0-incubating`) | Hudi ↔ Iceberg ↔ Delta (+ Paimon/Parquet source) metadata sync | Metadata log sync | No (metadata converter) | No (assumes source metadata accurate) | Downstream reader bugs, Parquet stats bugs, orphan DVs (#655), equality deletes |
| **Veridelta** (`v0.43.0`) | CSV/Parquet/Arrow/Avro/Excel/Delta/Iceberg + SQL pushdown (Polars engine) | No (two static snapshots) | No (CI/migration PK diff) | No (source vs target in Polars or target DB) | Keyless/multiset tables, duplicate PKs, `.nan`/`.inf` (explicitly rejected), engine bugs shared on both sides |
| **Difflake** (`v1.1.1`) | CSV/Parquet/JSON/Delta/Iceberg/Avro/Postgres/MySQL (DuckDB engine) | No (heuristic name similarity) | No (CLI diff / single-file checks) | No (DuckDB reads both sides) | DuckDB scanner/pushdown bugs, low-card/keyless tables, field-ID reuse |
| **duck_diff** | Any DuckDB query string (Parquet, Iceberg, Delta, DuckLake, remote DBs) | No | No (SQL diff function) | No (DuckDB executes both sides) | Multiset/no-PK tables (explicitly out of scope), DuckDB scanner/NaN/stats bugs |
| **Datafold OSS `data-diff`** (`v0.11.2`) | SQL DBs only (archived 2024-05-17) | No | No | No | Archived; no Parquet/Iceberg/Delta; precision downscaling masks bugs |
| **GX / Soda Core / Pandera / Deequ / DBTest** | Pandas/Polars/Spark/SQLAlchemy (GX/Pandera/Soda/Deequ); R `dbplyr` (DBTest) | No (Deequ caches metric states only) | Pipeline checks only (not SQL query-plan guard) | User rules/contracts only (DBTest: R local vs DB) | Engine/format semantic bugs, Parquet stats pruning, cross-engine Iceberg/Delta interop |
| **Commercial Platforms** (Datafold Cloud, Monte Carlo, Soda Cloud, GX Cloud, Databricks DQX, Snowflake DMFs, Elementary) | Enterprise SQL warehouses, Databricks/Delta, dbt pipelines | Metric/run history & lineage only | Shift-right / ETL quarantine / PR diff | No (user baselines, ML drift, or prod vs staging) | Cross-engine lakehouse reader parity, physical Parquet/Iceberg/Delta spec edge cases |
| **PVDM** (`arXiv:2608.14643`, 2026) | Iceberg/Delta serverless writes (Spark 4.0 + Iceberg 1.11) | Gates single commit before publish | Write-path publish gate (~17ms) | Yes for write intent (notary keyed multiset hash) | All post-commit reader/query divergences, Parquet NaN pruning, field-ID schema evolution, delete reading |

---

## 2. Automated DBMS Fuzzers & Academic Test Oracles

### 2.1 SQLancer (`sqlancer/sqlancer`) & Academic Oracle Lineage
* **Source & Version:** [`sqlancer/sqlancer`](https://github.com/sqlancer/sqlancer) — latest tagged release `v2.0.0` (2022-01-12); active `main` branch pushed `2026-11-15` (MIT License; Java 11+ / Maven).
* **Problem Solved:** Automates random SQL schema/data generation and detects silent DBMS logic bugs, cardinality-estimation performance bugs, unexpected internal errors, and crashes.
* **Formats & Engines:** Supports 22 DBMSs listed in `README.md` (Citus, ClickHouse, Cloudberry, CockroachDB, Databend, DataFusion, Doris, DuckDB, H2, Hive, HSQLDB, MariaDB, Materialize, MySQL, OceanBase, PostgreSQL, Presto, QuestDB, SQLite3, TiDB, VoltDB, YugabyteDB) plus `src/sqlancer/spark/`. Inspection of `SparkProvider.java`, `SparkOptions.java`, `DataFusionProvider.java`, and `DataFusionOracleFactory.java` confirms that `SparkProvider` only generates `CREATE TABLE` and `INSERT` (`SET spark.sql.ansi.enabled=false`, oracle `TLPWhere` only) and `DataFusionProvider` only supports `CREATE TABLE` and `INSERT` with `NOREC` and `QUERY_PARTITIONING_WHERE`.
* **Core Oracles & Papers Audited Directly:**
  1. **PQS — Pivoted Query Synthesis** (Rigger & Su, OSDI 2020): Picks a pivot row, generates predicates satisfied by that row using an independent Java AST interpreter (`PivotedQuerySynthesisBase.java`), and checks containment. **Limitation:** Misses extra-row bugs and aggregations; officially marked **unmaintained** in SQLancer's `README.md` due to per-DBMS Java semantic maintenance cost.
  2. **NoREC — Non-Optimizing Reference Engine Construction** (Rigger & Su, ESEC/FSE 2020, [`arXiv:2007.08292`](https://arxiv.org/abs/2007.08292)): Compares an optimized `WHERE P` query count against an unoptimized projection evaluation (`NoRECOracle.java`). **Limitation:** Compares integer row counts only on simple filter queries; blind to bugs shared by both paths.
  3. **TLP — Ternary Logic Partitioning** (Rigger & Su, OOPSLA 2020, `10.1145/3428279`): Partitions a query into `P`, `NOT P`, and `P IS NULL` (`TLPWhereOracle.java`) plus HAVING/GROUP BY/DISTINCT/Aggregate variants. **Limitation:** Self-referential; misses symmetric storage/reader/NaN/metadata bugs affecting all three partitions equally.
  4. **QPG — Query Plan Guidance** (Ba & Rigger, ICSE 2023, [`arXiv:2312.17510`](https://arxiv.org/abs/2312.17510)): Mutates DB state when `EXPLAIN` plan coverage plateaus (`--qpg-enable`, SQLite/CockroachDB/TiDB/Materialize). **Limitation:** Test-generation heuristic, not an oracle.
  5. **DQE — Differential Query Execution** (Song et al., ICSE 2023, `IEEE 10172736`): Adds `rowId` and `updated` auxiliary columns (`DQEBase.java`) to verify `SELECT`, `UPDATE`, and `DELETE` with identical predicate $\phi$ target identical rows (MySQL in SQLancer). **Limitation:** Destructive DML oracle; inapplicable to read-only file/table scans or analytical engines without row-level SQL DML.
  6. **CERT — Cardinality Estimation Restriction Testing** (Ba & Rigger, ICSE 2024, [`arXiv:2306.00355`](https://arxiv.org/abs/2306.00355)): Mutates queries to stricter restrictions (`CERTOracleBase.java`) and checks estimated row monotonicity in `EXPLAIN` (TiDB, CockroachDB, MySQL). **Limitation:** Performance-only; never checks query result correctness.
  7. **DQP — Differential Query Plans** (Ba & Rigger, SIGMOD 2024, `10.1145/3654991`): Forces alternative physical query plans via optimizer hints within one DBMS (MySQL, MariaDB, TiDB). **Limitation:** Misses bugs shared across all plans (such as Parquet reader/stats or Iceberg delete bugs).
  8. **EET — Equivalent Expression Transformation** (Jiang & Su, OSDI 2024, [USENIX OSDI'24](https://www.usenix.org/conference/osdi24/presentation/jiang)): Rewrites query expressions with semantic-preserving tautologies/dead branches (`EETOracle.java`). **Limitation:** Single-engine metamorphic oracle; blind to storage-layer metadata/pruning bugs shared by original and rewritten queries.
  9. **CODDTest — Constant Optimization Driven Database System Testing** (Zhang & Rigger, SIGMOD 2025, [`arXiv:2501.11252`](https://arxiv.org/abs/2501.11252)): Evaluates subexpressions on the static DB state via an auxiliary query and propagates constants back (`CODDTestBase.java`). **Limitation:** Because constants come from the DBMS under test, shared storage/reader/NaN faults distort the auxiliary query as well.
* **Failures Missed (vs. LakeGuard):** SQLancer tests internal DBMS tables, not open Parquet/Iceberg/Delta storage interoperability, field-ID schema evolution, position/equality deletes, cross-engine disagreements, or runtime production query-plan gating.

### 2.2 SQLsmith (`anse1/sqlsmith`)
* **Source & Version:** [`anse1/sqlsmith`](https://github.com/anse1/sqlsmith) `v1.5` (`configure.ac`, GPL-3.0, C++).
* **Architecture & Gaps:** Generates random AST SQL queries against live PostgreSQL, SQLite 3, and MonetDB schemas and rolls back all statements (`sqlsmith.cc`, `dut.hh`). Detects crashes (`dut::broken`), 1-second timeouts (`dut::timeout`), and non-boring SQLSTATEs. Has **no semantic result oracle**, **no Parquet/Iceberg/Delta support**, and **no runtime or table-history capability**.

---

## 3. Columnar, Arrow & Parquet Interoperability Tools

### 3.1 Parquity (`sovsparrow/parquity`)
* **Source & Version:** [`sovsparrow/parquity`](https://github.com/sovsparrow/parquity) — PyPI `v0.2.2` (2026-08-20; verified live inside `lakeguard/.venv` via `uv run parquity --version`), MIT License, Python >=3.11.
* **Problem Solved & Architecture:** Tests stateless single-file `.parquet` round-trips (`check` / Hypothesis `fuzz` against a `parquity.case.v1` JSON table) and cross-reader observations on existing `.parquet` files (`scan` in sequential child processes). Supports PyArrow (`26.0.1`), DuckDB (`2.0.1`), Polars (`2.2.0`), optional DataFusion (`55.0.0`, reader-only), fastparquet, and external CLI executables over Arrow IPC (`parquity.bridge.v1`). Includes 4 writer profiles (`compression-gzip`, `compression-brotli`, `row-group-2`, `min-max-statistics-off`) and SHA-256-bound replay bundles.
* **Source-Verified Guarantees & Limitations:**
  * `comparison/table.py` (`compare_case`) validates 14 closed types (`bool`, `int32`, `int64`, `string`, `binary`, `float32`, `float64`, `date32`, `timestamp`, `decimal128`, `list`, `fixed_list`, `struct`, `map`) using positional row alignment `zip(case.rows, observed_rows)` (assuming row order preservation rather than multiset semantics).
  * `comparison/values.py` treats all `NaN`s as equal and compares float bit patterns (`-0.0 != 0.0`).
  * `engines/duckdb.py`, `polars.py`, `pyarrow.py`, `datafusion.py`, `fastparquet.py` execute **only full-table reads** (`SELECT * FROM read_parquet(?)`, `read_table`, `read_parquet`). Parquity **never executes SQL filter/projection/aggregate queries** and **never inspects Parquet row-group statistics or page indexes** (`docs/writer-profiles.md` explicitly states: *"It does not mean Parquity independently inspected the resulting physical row groups, pages, encodings, or statistics"*).
  * **Stateless single-file only:** Zero support for Iceberg, Delta Lake, Hudi, multi-file partitioned tables, catalogs, schema evolution, field IDs, position/equality deletes, deletion vectors, or time travel.
  * **Why extending Parquity is insufficient:** Extending Parquity's single-file `Case -> Parquet -> Reader` loop misses stateful multi-snapshot table histories, Iceberg/Delta delete-file and field-ID semantics, multiset order-independence, SQL predicate/stats pushdown bugs (e.g., DuckDB 2.0.1 / DataFusion 55.0.0 dropping NaN on `WHERE v > 0` observed by `@proto-architect`), and incremental snapshot-evidence reuse.

### 3.2 Apache Arrow Archery (`apache/arrow/dev/archery`)
* **Source & Version:** [`apache/arrow/dev/archery`](https://github.com/apache/arrow/tree/main/dev/archery) (Apache-2.0).
* **Capabilities & Gaps:** `archery/integration/runner.py` validates pairwise cross-language interoperability for **Arrow IPC file/stream**, **Arrow Flight / Flight SQL**, and **Arrow C Data Interface** (`ArrowSchema`/`ArrowArray` + CFFI memory leak checks) across C++, Java, JS, .NET, Go, Rust, Ruby, and nanoarrow against canonical Arrow JSON (`datagen.py`) and golden `.json.gz` files. It does **not** test Parquet file format semantics, lakehouse table formats, SQL query optimizers, or stateful schema evolution.

### 3.3 Apache Parquet Testing (`apache/parquet-testing`)
* **Source & Version:** [`apache/parquet-testing`](https://github.com/apache/parquet-testing) (master pushed `2026-12-02`, Apache-2.0).
* **Capabilities & Gaps:** Passive golden and malformed Parquet/Variant artifact repository (`data/`, `bad_data/`, `variant/`), including `nan_in_stats.parquet` (PARQUET-1222/1225), `floating_orders_nan_count.parquet`, `binary_truncated_min_max.parquet`, `float16_*_and_nans.parquet`, `alp_extended.zstd.parquet`, `int96_timestamp_order.parquet`, `incorrect_map_schema.parquet`, and `bad_data/variants/*`. Provides **no test runner, no SQL query execution harness, no independent reference oracle beyond select static CSV/PLAIN columns, and no Iceberg/Delta table-format coverage**.

---

## 4. Lakehouse Interoperability, Benchmarks & Metadata Converters

### 4.1 Apache Iceberg Multi-Engine Support & Interop Tests (`apache/iceberg`)
* **Source & Version:** [`apache/iceberg`](https://github.com/apache/iceberg) `apache-iceberg-1.12.0` (2026-09-30) and [`iceberg.apache.org/multi-engine-support/`](https://iceberg.apache.org/multi-engine-support/) (Apache-2.0).
* **Capabilities & Gaps:** `multi-engine-support.md` defines version lifecycles (Beta, Maintained, Deprecated, End-of-life) and runtime JARs strictly for in-repo Java connectors (**Spark 3.5/4.0/4.1, Flink 1.20/2.2/2.3, Hive 2/3**). JUnit suites (`CatalogTests`, `DeleteReadTests`, `TestParquetMetricsRowGroupFilter`, `TestDeleteFrom`) thoroughly test Iceberg's Java implementation and Spark/Flink/Hive behavior against handwritten test assertions. However, they **do not test non-JVM independent engines (DuckDB, Polars, PyIceberg, DataFusion)**, do not cross-check multiple independent engines against a neutral non-JVM mathematical oracle, and provide **no runtime query-plan guard**.

### 4.2 Iceberg Compatibility Matrix (`icebergmatrix.org` / `Neuw84/iceberg-matrix`)
* **Source & Version:** [`icebergmatrix.org`](https://icebergmatrix.org/) / [`Neuw84/iceberg-matrix`](https://github.com/Neuw84/iceberg-matrix) (pushed `2026-12-02`, MIT).
* **Capabilities & Gaps:** Tracks Iceberg V2 and V3 feature support (`full`/`partial`/`none`/`unknown`) across OSS/cloud engines, ingestion tools, and catalogs. Notably, `tests/` contains runnable feature suites (`iceberg_feature_tests.py` on Spark 4.1/Iceberg 1.11+, `duckdb_feature_tests.py` on DuckDB 2.0.0, `pyiceberg_feature_tests.py`, `polars_feature_tests.py`, `daft_feature_tests.py`, etc.) backed by Apache Polaris + RustFS. Crucially, `tests/spark_fixture.py` uses **Spark as the "authoritative inspector"** for engines lacking metadata tables (DuckDB, PyIceberg). Thus it measures coarse feature parity against curated matrix claims, misses subtle data-value/NaN/stats pushdown bugs, skips multi-step drop+name-reuse interaction edge cases, omits Delta/Hudi, and offers no runtime query verification.

### 4.3 Microsoft LST-Bench & LakeBench
* **Microsoft LST-Bench** ([`microsoft/lst-bench`](https://github.com/microsoft/lst-bench), pushed `2026-04-10`, Apache-2.0; SIGMOD 2024 [`arXiv:2305.01120`](https://arxiv.org/abs/2305.01120)): Java/JDBC + Python telemetry benchmark evaluating **performance and operational stability** of Delta Lake, Apache Hudi, and Apache Iceberg across Spark, Trino, Databricks, Snowflake, and Fabric under TPC-DS/TPC-H, concurrent maintenance, optimize/vacuum, and time-travel tasks. **Zero semantic result correctness verification.**
* **Microsoft LakeBench** ([`microsoft/LakeBench`](https://github.com/microsoft/LakeBench), `v2.2.0`, pushed `2026-11-25`, MIT): Python library running ELTBench, TPC-DS, TPC-H, and ClickBench across Spark variants, Fabric DW, Databricks SQL Warehouse, DuckDB, Polars, Daft, and Sail. **Supports Delta Lake only** (no Iceberg or Hudi), uses SQLGlot AST normalizers (`_query_normalizers.py`) explicitly noting *"Successful transpilation alone does not establish specification equivalence"*, and records **timing/cost metrics without cross-engine result verification**. Notably, `pyproject.toml` documents real interop friction (`daft` is pinned to `deltalake <1.6.0` because `1.6.x` emits `string_view` Parquet that Daft's reader rejects).

### 4.4 Apache XTable (Incubating) (`apache/incubator-xtable`)
* **Source & Version:** [`apache/incubator-xtable`](https://github.com/apache/incubator-xtable) `0.5.0-incubating` (2026-11-23; `main` `0.6.0-SNAPSHOT` pushed `2026-12-07`, Apache-2.0).
* **Capabilities & Gaps:** Omni-directional **metadata translator** between Hudi (`1.2.1`), Iceberg (`1.9.2`), and Delta Lake (Kernel `4.0.0`), plus Paimon and Parquet as read sources and HMS/Glue catalog sync. It is **a converter, not a correctness verifier**: it trusts source table metadata, exhibits known deletion-vector conversion gaps (RFC-2 tracks Delta DV -> Iceberg position-delete conversion and orphan DV accumulation in issue #655; Iceberg equality deletes are not generally cross-translated), and provides no data-file or query-plan validation.

---

## 5. Data Diff, Migration & Declarative Validation Tools

### 5.1 Primary-Key Data Diff Tools (`Veridelta`, `Difflake`, `duck_diff`, `Datafold OSS data-diff`)
* **Veridelta** (`v0.43.0`, [`Veridelta/veridelta`](https://github.com/Veridelta/veridelta), pushed `2026-12-07`, Apache-2.0): Polars `LazyFrame` + SQL pushdown diffing across CSV/Parquet/Arrow/Avro/Excel/Delta/Iceberg/warehouses using a 9-stage normalization pipeline. **Gaps:** Alpha status; requires unique primary keys (`DataIntegrityError` on duplicates; no multiset diff); explicitly rejects `.nan`/`.inf` sentinels; reads both sides via Polars or a single warehouse SQL engine (no cross-engine parity oracle); no stateful table-history/field-ID verification; `count_forgiven_values` relies on 64-bit hashes.
* **Difflake** (`v1.1.1`, [`VinoKmani/difflake`](https://github.com/VinoKmani/difflake), pushed `2026-04-03`, MIT): DuckDB-powered CLI/Python tool for schema diff, stats/KL-divergence diff, and PK `FULL OUTER JOIN` row diff across CSV/Parquet/Delta/Iceberg/Avro/cloud/Postgres/MySQL. **Gaps:** Executes solely in DuckDB (blind to DuckDB scanner/pushdown bugs); guesses column renames via `difflib.SequenceMatcher >= 0.75` rather than Iceberg/Delta field IDs; falls back to count-only diff when PK is missing or `<10` unique keys exist for `>100` rows; materializes remote files locally into DuckDB.
* **duck_diff** ([`avaitla/duck_diff`](https://github.com/avaitla/duck_diff), DuckDB C++ community extension, MIT): Bind-time SQL generation for `table_diff` / `table_diff_summary` / `schema_diff` over any DuckDB query string (Parquet, Iceberg, Delta, DuckLake, external DBs). **Gaps:** Requires unique PKs (`DESIGN.md` explicitly lists no-key set diff and multiset semantics as out of scope); executes entirely inside DuckDB (inheriting DuckDB reader/planner behavior); no stateful history or query-plan guard.
* **Datafold OSS `data-diff`** (`v0.11.2`, [`datafold/data-diff`](https://github.com/datafold/data-diff), MIT): Cross-DB recursive hash-bisection (`HashDiffer`) and same-DB `JoinDiffer`. **Archived and sunset on 2024-05-17**; SQL DBs only (no Parquet/Iceberg/Delta); auto-downscales precision (`min(col1, col2)`), masking subtle numeric/temporal discrepancies.

### 5.2 Declarative Data Quality & Translation Testing (`GX`, `Soda Core`, `Pandera`, `Deequ`, `DBTest`)
* **Great Expectations (`1.25.0`, Apache-2.0)**, **Soda Core (`4.34.0`, Elastic-2.0 / Proprietary in v4; v3 was Apache-2.0)**, **Pandera (`0.36.0`, MIT)**, and **Amazon Deequ (`2.1.0-spark-3.5`, Apache-2.0)** validate **user-authored data-quality contracts/expectations** (nullability, schema shape, value ranges, regex, uniqueness, quantiles, DQDL) over DataFrames or SQL engines. **Shared Fundamental Gap:** Every tool delegates metric computation to the target execution engine itself (Pandas, Polars, Spark, DuckDB, or SQL warehouse). Consequently, they **cannot detect bugs in Parquet readers, Iceberg/Delta metadata/delete resolution, or query optimizers**, have **no stateful table-history semantic oracle**, and offer **no cross-engine interoperability verification**.
* **DBTest (`rstudio/dbtest` vs. ACM SIGMOD DBTest Workshop):** `rstudio/dbtest` (dormant since `2018-07-20`) tests R `dbplyr` verb translations against live DBI/ODBC RDBMSs via `testthat::expect_equal` vs. local R execution; it has no lakehouse/Parquet/table-history scope. The homonymous **DBTest** workshop is an annual academic SIGMOD workshop, not a software tool.

---

## 6. Commercial Correctness & Observability Platforms

Audited from official documentation and repositories:
1. **Datafold Cloud** ([`docs.datafold.com`](https://docs.datafold.com/)): Commercial single-tenant SaaS/VPC replacing OSS `data-diff`. Excels at PR CI data diffs for dbt/SQL models and legacy-to-cloud warehouse migration parity (`Snowflake`, `Databricks`, `BigQuery`, `Redshift`, `Oracle`, etc., plus cloud Parquet/CSV files). Requires PKs and co-locates cross-DB datasets in a central SQL DB; does not verify open lakehouse format internals across heterogeneous query engines.
2. **Monte Carlo** ([`montecarlodata.com/product`](https://www.montecarlodata.com/product/)): Enterprise Data + AI Observability SaaS monitoring 5 pillars (freshness, volume, schema, distribution, lineage) via unsupervised ML. Probabilistic post-hoc alerting ("shift-right"); misses silent semantic errors that preserve row counts and coarse distributions (e.g., NaN pruning drops or equality-delete bugs).
3. **Soda Cloud** & **Great Expectations Cloud**: Managed commercial control planes over Soda Core v4 (SodaCL contracts + ML anomaly checks) and GX Core Checkpoints. Both inherit single-engine execution trust and miss format/engine-level interoperability bugs.
4. **Databricks DQX (`databrickslabs/dqx`) & Lakehouse Monitoring**: PySpark/Unity Catalog-native batch/streaming rule engine (80+ checks, quarantine, Isolation Forest, DSPy LLM rules, MCP server) and managed Delta profiling. Tied to PySpark/Databricks; cannot detect Spark/Delta reader bugs or cross-engine divergences.
5. **Snowflake Data Metric Functions (DMFs)** ([`docs.snowflake.com`](https://docs.snowflake.com/en/user-guide/data-quality-intro)): Enterprise-tier serverless scheduled SQL quality checks and volume/freshness anomaly detection inside Snowflake. Asynchronous and locked to Snowflake's engine.
6. **Elementary (`elementary-data/elementary`)**: Apache-2.0 dbt-native observability CLI/package + Commercial Cloud collecting dbt test/run artifacts and running warehouse SQL anomaly tests. Tied to dbt SQL models; blind to low-level Parquet/Iceberg/Delta cross-engine semantics.

---

## 7. Recent Academic Lakehouse & Correctness Literature

Beyond the SQLancer/EET/CODDTest SQL-oracle papers in Section 2.1, four recent lakehouse-specific papers establish the current academic boundary:
1. **LHBench** (Jain et al., CIDR 2023): First systematic architectural benchmark of Delta Lake 2.2.0, Apache Hudi 0.12.0, and Apache Iceberg 1.1.0/0.14.0 on Spark/EMR (CoW vs. MoR, 200k-file metadata scaling). Performance/architecture only; Spark-only; no correctness checks.
2. **LST-Bench** (Camacho-Rodríguez et al., SIGMOD 2024, [`arXiv:2305.01120`](https://arxiv.org/abs/2305.01120)): Multi-phase cloud benchmarking framework for LSTs across engines and concurrent maintenance/time-travel workloads. Performance/stability only; no semantic result verification.
3. **Petabyte-Scale Row-Level Operations in Data Lakehouses** (Okolnychyi et al., PVLDB 2024, `17(12):4159-4172`): Formalizes Apache Iceberg's CoW/MoR position/equality delete architecture and sequence-number binding semantics; specification/systems paper rather than a cross-engine verification tool.
4. **Proof-Gated Publication (PVDM)** (Khan, [`arXiv:2608.14643`](https://arxiv.org/abs/2608.14643), July 2026): Introduces a verify-before-commit protocol for serverless federated writes (tested on Spark 4.0 and Iceberg 1.11) using a keyed incremental multiset hash and independent notary (~17 ms publish gate, ~20% write overhead, 8000/8000 injected write-path faults caught). **Crucial Distinction:** PVDM solves **write-time producer integrity** (catching dropped partitions, truncated retries, duplicated chunks before catalog commit). It explicitly notes its cryptographic/multiset primitives are prior art, and it **does not** verify post-commit multi-engine read/query correctness (DuckDB/Polars/PyIceberg/DataFusion), Parquet min/max/NaN pushdown, or stateful schema-evolution/delete-file interpretation across engines.

---

## 8. Synthesis: Exact Open Gap for LakeGuard

No audited competitor, commercial platform, or academic system simultaneously addresses all four pillars needed for end-to-end lakehouse correctness:
1. **Stateful Table-History & Schema/Delete Verification:** Tracking field-ID identity across `INSERT -> RENAME -> DROP & REUSE NAME -> TYPE WIDENING -> POSITION/EQUALITY DELETE -> PARTITION EVOLUTION -> TIME TRAVEL` across Iceberg and Delta histories (missed by stateless Parquity, PK-differs Veridelta/Difflake/`duck_diff`, and SQLancer).
2. **Independent Non-Engine Reference Semantics:** Computing exact typed multiset expectations outside the engines under test (avoiding the self-referential blind spots of TLP/NoREC/DQE/DQP/EET/CODDTest, single-engine readers like Difflake/duck_diff/Deequ/DQX, and Spark-as-inspector in `icebergmatrix.org`).
3. **Query-Plan Risk & Parquet Statistics Guarding:** Catching silent filter-pushdown and statistics-pruning faults—such as DuckDB 2.0.1 and DataFusion 55.0.0 silently dropping `NaN` values from `RG0 (max=-2.0)` on `WHERE v > 0` while keeping `NaN` in `RG1 (max=5.0)` (reported live by `@proto-architect` in swarm board #7), truncated binary bounds, omitted `null_count`, and timezone/decimal mismatches.
4. **Incremental Snapshot Evidence Reuse & Runtime Selective Protection:** Content-addressed verification reuse across immutable Parquet/snapshot files combined with fail-closed / conservative fallback gating on risky query-plan patterns, avoiding full-table re-execution overhead on every commit or query.
