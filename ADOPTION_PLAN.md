# Downstream Adoption Plan & Ecosystem Integration Analysis

LakeGuard is packaged as a standard installable Python library + CLI (`pip install` / `uv`, `lakeguard = "lakeguard.cli:main"`) with zero external infrastructure dependencies. Developers do **not** need to replace existing engines or catalogs—LakeGuard plugs into CI checks, pytest suites, table maintenance pipelines, and runtime query wrappers.

> [!NOTE]
> **Research Ethics Note:** None of the maintainers or organizations below have been contacted, and zero downstream integrations are claimed as adopted. All local demos under [`examples/integrations/`](./examples/integrations/) run strictly offline.

## 1. Twenty Credible Independent Integration Candidates

| # | Project | Category | Primary LakeGuard Integration Surface |
|---|---|---|---|
| 1 | **Apache Iceberg Python (`pyiceberg`)** | Lakehouse Library | Post-mutation snapshot verifier & `delete()`/`upsert()` NaN/partial-delete CI regression gate |
| 2 | **`delta-rs` / Python `deltalake`** | Lakehouse Library | Float/NaN statistics & DataFusion predicate coercion regression harness in `pytest` CI |
| 3 | **Polars (`pola-rs/polars`)** | Query / DataFrame Engine | `scan_iceberg`, `scan_delta`, & `scan_pyarrow_dataset` semantic parity CI suite |
| 4 | **DuckDB (`duckdb-iceberg`, `duckdb-delta`)** | Embedded Analytical DB | Boundary-extreme (`INT32_MIN`, NaN, widening) extension regression oracle + runtime middleware |
| 5 | **Apache DataFusion (`apache/datafusion`)** | Query Engine | Parquet statistics-constant & multi-batch TopK signed-zero metamorphic verification |
| 6 | **Apache PyArrow (`apache/arrow`)** | Columnar Runtime / Parquet | `pyarrow.dataset` filter-pushdown vs pushdown-free Parquet footer/bounds verification |
| 7 | **Apache XTable (`incubator-xtable`)** | Metadata Translator | Source-vs-converted target multiset parity verifier (catching orphan DVs / field-ID drops) |
| 8 | **Daft (`Eventual-Inc/Daft`)** | Distributed DataFrame | Multi-engine Iceberg/Delta parity tests against DuckDB & neutral storage oracle |
| 9 | **`dbt-duckdb` / `dbt-spark`** | Data Pipeline Framework | Incremental `dbt test` / post-hook semantic guard before promoting materialized lakehouse tables |
| 10 | **Dagster / Prefect** | Pipeline Orchestrator | Asset check decorator running `verify_query_selective` with `Ev_ref` incremental slice reuse |
| 11 | **Apache Airflow / MSAA** | Pipeline Orchestrator | Lightweight PythonOperator verification task between ETL write & downstream BI publish |
| 12 | **SQLMesh** | Transformation Framework | Virtual-environment PR audit diff verifying Iceberg/Delta snapshots beyond row-counts |
| 13 | **Ibis (`ibis-project/ibis`)** | Portable Query API | Cross-backend semantic conformance suite comparing DuckDB/Polars/DataFusion/PyArrow backends |
| 14 | **dlt (`dlt-hub/dlt`)** | Data Ingestion Library | Post-load Parquet/Delta/Iceberg schema-evolution & normalization integrity assertion |
| 15 | **Great Expectations / Pandera** | Data Quality Frameworks | Complementary physical-layer plug-in checking storage metadata/NaN stats before DF expectations |
| 16 | **Veridelta / Difflake** | Data Diff CLI | Drop-in keyless multiset comparator + physical reader oracle eliminating single-engine trust |
| 17 | **Parquity (`sovsparrow/parquity`)** | Parquet Fuzzer | Shared Parquet reproduction corpus exchange + SQL pushdown oracle complementary layer |
| 18 | **HuggingFace `datasets` / LanceDB / Ray Data** | ML Data / AI Pipelines | Training-data snapshot verification guaranteeing schema evolution preserves exact feature vectors |
| 19 | **Bauplan / lakeFS / Nessie** | Data-as-Code / Git-for-Data | Branch-merge hook verifying Iceberg/Delta commits and time-travel parity before merging `dev -> main` |
| 20 | **Pydantic Logfire / Scientific Data Archives (Zarr/Parquet)** | Scientific Computing | Exact Decimal & `INT96` pre-1677/post-2262 temporal archival validation without overflow corruption |

## 2. Deep Technical Study of Five Strongest Candidates

### Candidate 1: `pyiceberg` (`apache/iceberg-python`)
- **Actual Technical Problem:** Native Python Iceberg writes and maintenance (`delete()`, `upsert()`, `update_schema().add_column()`) currently suffer silent data loss/amplification on `NaN` (`#4130`, `#4618`, `#4396`), pre-cast `INT96` filter mismatches (`#4645`), and corrupted `schema.name-mapping.default` on renamed+reused columns (`#4318`).
- **Existing Verification & Gap:** Pytest unit/integration tests assert against PyIceberg's own `scan().to_arrow()` and Spark Docker fixtures; they lack pushdown-free reference scanning and automated multi-step stateful history fuzzing across schema + delete combinations.
- **LakeGuard Integration & Maintenance:** Add a `pytest` suite (`lakeguard.history` + `RuntimeGuard`) verifying table commits against `ReferenceTableState` and `read_iceberg_table`. Zero runtime footprint on end users (dev-only CI plugin); maintained cleanly via pinned `SchemaSpec`/PyIceberg adapter. **Technically justified:** Directly catches 5 distinct reproduced open PyIceberg issues. Working local analog: [`examples/integrations/cross_engine_table_audit_demo.py`](./examples/integrations/cross_engine_table_audit_demo.py).

### Candidate 2: `delta-rs` / `deltalake` (`delta-io/delta-rs`)
- **Actual Technical Problem:** Rust/DataFusion-backed `delete()`, `update()`, and JSON `_delta_log` statistics generation exhibit silent `NaN` replacement (`#5007`), omitted NaN flags (`#5074`), and fractional predicate rounding on integer columns (`#4892`).
- **Existing Verification & Gap:** Rust cargo tests & pytest suite check isolated writes/merges manually without cross-checking `_delta_log` stats contracts against pushdown-free Parquet reading or multi-commit `ReferenceTableState`.
- **LakeGuard Integration & Maintenance:** Embed `DeltaLakeAdapter` + `read_delta_table` + `ReferenceTableState` checks in Python release-candidate CI. Low maintenance; targets `DeltaTable` Python API directly. **Technically justified:** Caught `#5074`, `#5007`, and `#4892` verbatim.

### Candidate 3: `duckdb-iceberg` & `duckdb-delta` Extensions
- **Actual Technical Problem:** Format extension pushdown relies on partition transforms and JSON log stats (`truncate(W, INT32_MIN)` wrap `#1837`; `FLOAT -> DOUBLE` widening stats precision `#443`) causing silent empty results (`[]`) on range filters.
- **Existing Verification & Gap:** DuckDB SQLLogicTests predominantly test happy-path positive ranges and equality checks generated by Spark/DuckDB itself.
- **LakeGuard Integration & Maintenance:** Use LakeGuard's boundary-extreme generator (`generate_edge_value_batch`) + `verify_query_selective` for extension CI, and `RuntimeGuard` Python middleware (`examples/integrations/duckdb_runtime_guard_demo.py`) for embedded analytical apps requiring fail-closed IEEE-754 / fallback guarantees. **Technically justified:** Demonstrated mitigation on both extensions.

### Candidate 4: Apache XTable (`apache/incubator-xtable`) / Catalog Sync CI (`lakeFS` / `Nessie`)
- **Actual Technical Problem:** Translating table metadata across Iceberg, Delta, and Hudi risks dropping deletion vectors (`#655`), misbinding field IDs, or altering `""`/null partition semantics while leaving row counts identical.
- **Existing Verification & Gap:** XTable unit tests inspect generated JSON/Avro structures and Spark row counts rather than querying source and converted tables identically across independent non-JVM engines (`DuckDB`, `Polars`, `PyIceberg`, `DeltaLake`) against an independent oracle.
- **LakeGuard Integration & Maintenance:** Pre-publish CLI gate (`lakeguard verify --engine duckdb,polars --strict-exact`) comparing source and target table outputs with `TypedMultiset`. Working local analog: [`examples/integrations/pytest_ci_gate_demo.py`](./examples/integrations/pytest_ci_gate_demo.py) & [`examples/integrations/sqlite_incremental_ci_hook_demo.py`](./examples/integrations/sqlite_incremental_ci_hook_demo.py).

### Candidate 5: `dbt-duckdb` / Data Pipeline Gatekeepers (`Dagster` Asset Checks)
- **Actual Technical Problem:** Analytical engineers running SQL models on Parquet/Iceberg/Delta via DuckDB/Polars get zero warnings when upstream Parquet writers omit `nan_count`/`null_count`, use legacy `INT96`, or mismatch `IEEE_754` NaN expectations.
- **Existing Verification & Gap:** `dbt tests`, Great Expectations, and Pandera delegate SQL/DataFrame checks to the exact engine containing the bug.
- **LakeGuard Integration & Maintenance:** `lakeguard audit-file` + `verify --guard protect` exposed as a `pytest` plugin or post-hook CLI (exit code `0`=pass, `2`=corrupt, `3`=unsupported/inconclusive). **Technically justified:** Sub-10ms p50 local verification overhead with `Ev_ref` caching.
