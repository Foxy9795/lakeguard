# Known Limitations & Declared Non-Guarantees

LakeGuard is explicitly designed to **fail closed** and state every boundary honestly rather than claiming universal bug absence.

1. **Scoped Language Fragment ($\mathcal{F}_{\text{ref}}$) & Type Domain ($\mathcal{T}$):**
   - Window functions (`OVER`), CTEs (`WITH`), `HAVING`, subqueries (`IN`, `EXISTS`), `CASE WHEN`, `LIKE`, and non-`ALL` `UNION` are outside $\mathcal{F}_{\text{ref}}$ (`UnsupportedSQLSyntaxError` -> `Verdict.UNSUPPORTED`, exit code 3).
   - Interval/Duration types, unsigned 64-bit integers beyond declared bounds, and multi-way joins across Polars/PyIceberg/DeltaLake return explicit `UNSUPPORTED`.
2. **Runtime Execution Constraints & Single-Machine Laptop Scope:**
   - Integrated local engines are Python-embeddable runtimes (`duckdb 2.0.1`, `polars 2.2.0`, `pyarrow 26.0.1`, `pyiceberg 0.12.0`, `deltalake 1.7.0`, `datafusion 55.0.0`). Multi-node distributed JVM runtimes (Apache Spark cluster, Trino cluster, ClickHouse server, Apache Flink, Apache Hudi) are documented in `research/defects_catalog.json` (`96` issues) and left for future adapters; `LG-001` Java runtime reproduction was modeled via LakeGuard's Iceberg oracle vs local engines rather than a live Spark JVM.
   - `PyIceberg 0.12.0` cannot serialize Iceberg v3 metadata (`NotImplementedError` `#1551`); LakeGuard's pure-Python Iceberg v3 writer (`history/runner.py`) constructs spec-compliant JSON/Avro/Puffin fixtures directly, and `Polars 2.2.0` rejects Delta `columnMapping` with `DeltaProtocolError` (mapped cleanly to `Verdict.UNSUPPORTED`).
3. **Cache & Hash Assumptions:**
   - Default incremental slice reuse (`strict_exact=False`) relies on SHA-256 second-preimage resistance for physical file bytes (`Ev_ref`) and assumes no external non-catalog mutation inside the same immutable file path. Setting `strict_exact=True` switches to collision-free external-sort `.lgms` merging (`TypedMultiset`), trading higher storage/CPU for zero hash dependence.
   - **Historical Snapshot Expiration Limit (`LG-059` / `pyiceberg#4318`):** LakeGuard's `read_iceberg_table` and `analyze_risks` now resolve Parquet files lacking `PARQUET:field_id` against their writing snapshot's historical schema (`added_snapshot_id -> schema-id`) and flag `R_NAME_MAPPING_REUSE_CONFLICT` statically without needing an external history oracle whenever the originating snapshot metadata is still retained in `metadata.json`. Only if the writing snapshot itself has been expired from `metadata.json` must single-snapshot verification fall back to trusting `schema.name-mapping.default` (or require a stateful `ReferenceTableState`).
4. **Non-Deterministic Multi-Batch TopK (`LG-078` / `datafusion#26618`):**
   - DataFusion `55.0.0` reliably reproduces the `ORDER BY x, y LIMIT 2` signed `-0.0` TopK dynamic-filter drop on multi-batch `record_batch` inputs (`in-memory`); on multi-file local Parquet scans, OS thread batch ordering can make batch-1 vs batch-2 arrival non-deterministic across runs.
5. **Windows Parquity CLI Restriction & OS Memory Limits:**
   - `parquity 0.2.2 scan` fails natively on Windows (`SCAN_UNAVAILABLE: scan input admission requires no-follow file access`), whereas `parquity smoke` and `parquity fuzz` run on Windows. All Windows benchmark figures clearly note this OS constraint.
   - Reference evaluation materializes slices into bounded Python/Arrow structures (`max_memory_mib` / `max_rows_budget`); extremely large analytical datasets without partition localization fall back to `INCONCLUSIVE` on budget breach rather than risking host OOM.
6. **Downstream Integrations Disclaimer:**
   - All examples in `examples/integrations/` and `ADOPTION_PLAN.md` represent local technical prototypes and engineering assessments. **No maintainers have been contacted and zero prospective integrations are claimed as external adoption.**
