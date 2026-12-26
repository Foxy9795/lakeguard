# LakeGuard Architecture

LakeGuard implements **Architecture F: Proof-Guided Selective Verification**, combining an independent pushdown-free physical storage & relational reference oracle, a stateful table-history generator and verifier, a SHA-256 / external-sort incremental evidence cache (`Ev_ref` / `Ev_eng`), metadata- and plan-directed partition localization, and a fail-closed runtime guard (`RuntimeGuard`).

## 1. Repository & Package Layout

- `src/lakeguard/core/` — Canonical values, exact temporal (`ExactTimestampTZ`, `ExactTimestampNTZ`, `ExactTime`) and arbitrary-precision `Decimal` canonicalization, strict external-sort `LGMS1` run files & `TypedMultiset` bag/sequence comparisons, and four-valued epistemic verdicts (`Verdict`, `EpistemicReport`, `NaNPolicy`).
- `src/lakeguard/oracle/` — Independent executable reference engine:
  - `parquet_reader.py`: Zero-dependency stdlib Thrift Compact Protocol Parquet footer parser, `ColumnOrder` / `min_value_exact` / `max_value_exact` / `nan_count` / `null_count` / `INT96` / 2-level LIST auditor, safe out-of-int64-ns `INT96` decoder, and pushdown-free row-group reader.
  - `iceberg_reader.py`: Pure-Python Iceberg v1/v2/v3 metadata, JSON snapshot/schema/partition-spec loader, Avro OCF manifest reader, `PFA1` Puffin `deletion-vector-v1` Roaring64 decoder, sequence-number ordering & equality-delete null-ancestor expander (`CONTAINMENT` path guard blocking traversal).
  - `delta_reader.py`: `_delta_log/*.json` commit replay, column-mapping (`id` / `name` / `none`) translation, Delta type widening (`delta.typeChanges`), inline Z85 Roaring64 & UUID relative deletion vectors, and empty-string `""` -> `NULL` partition parsing.
  - `table_state.py`: Authoritative `ReferenceTableState` maintaining immutable checkpoints, stable field IDs, column rename/drop/reuse history, deletes, compaction, and rollback/restore ground truth.
  - `evaluator.py`: Pushdown-free relational evaluator over scoped fragment $\mathcal{F}_{\text{ref}}$ with exact `Decimal` arithmetic, IEEE-754 signed zero / NaN division/comparison semantics, and explicit fail-closed `UNSUPPORTED` bounds.
- `src/lakeguard/history/` — Coverage-guided stateful table-history generator (`SHA-256(split, seed)` domain isolation between `train` and `holdout`) and real disk materializer for Parquet, Delta Lake, Iceberg v2 (PyIceberg `SqlCatalog`), and Iceberg v3 (Avro + Puffin DVs).
- `src/lakeguard/selective/` — Incremental slice/engine evidence invalidation (`invalidation.py`), SQLite + external-sort `.lgms` persistence (`evidence_store.py`), conservative bounds/partition localization (`localization.py`), and risk-rule triage (`risk_guard.py`).
- `src/lakeguard/guard/` — Runtime query firewall & selective protection (`runtime_guard.py`), 1-minimal delta-debugging reproducer minimizer (`minimizer.py`), and SHA-256 failure capsule exporter & Iceberg URI-rebasing replayer (`capsule.py`).
- `src/lakeguard/adapters/` — Unified capability-checked adapters (`DuckDBAdapter`, `PolarsAdapter`, `PyArrowAdapter`, `PyIcebergAdapter`, `DeltaLakeAdapter`, `DataFusionAdapter`) + SQL compiler (`sql_compiler.py`).
- `src/lakeguard/sql_parser.py`, `cli.py`, `ui/server.py` — Fail-closed SQL parser, CLI (`verify`, `audit-file`, `minimize`, `replay`, `fuzz-history`, `capabilities`, `ui`), and zero-dependency local inspection web server.

## 2. End-to-End Verification Flow

```
   SQL / QueryNode AST ──▶ [sql_parser] ──(outside F_ref)──▶ Exit 3 (UNSUPPORTED)
                                │
                                ▼
                    [Metadata & Thrift Audit]
   Parquet / Iceberg / Delta files ──▶ inspect footers, field IDs, DVs, stats exactness
                                │
             ┌──────────────────┴──────────────────┐
             ▼                                     ▼
   [Risk Analyzer (R_* rules)]          [Slice Cache Lookup (Ev_ref / Ev_eng)]
   Detects NaN/INT96/EQ_DEL/WIDEN/      Reuses unchanged immutable file slices
   TRUNCATE/DUPLICATE_COL risks         unless SHA-256 or critical risk invalidates
             │                                     │
             └──────────────────┬──────────────────┘
                                ▼
             [Independent Reference Oracle + Engine Execution]
             Decodes localized non-prunable files pushdown-free;
             compares exact TypedMultiset / sorted sequences
                                │
             ┌──────────────────┼──────────────────┬─────────────────┐
             ▼                  ▼                  ▼                 ▼
          VERIFIED          INCORRECT         UNSUPPORTED      INCONCLUSIVE
         (Exit 0)     (Witness + Capsule)      (Exit 3)          (Exit 3)
```

## 3. Trust Boundaries & Security Invariants

- All storage inputs are parsed passively as data (Parquet Thrift bytes, JSON logs, Avro OCF data, Puffin blobs); arbitrary code in files is never executed.
- Every physical file path referenced inside Iceberg/Delta metadata or exported capsules undergoes `Path.resolve().is_relative_to(table_root)` containment checks before opening, blocking path traversal (`PATH_TRAVERSAL`).
- capsule symlinks are explicitly refused on export and replay.
- `Verdict` strictly avoids collapsing errors, missing dependencies, timeouts, or unsupported SQL/types into `VERIFIED WITHIN DECLARED SCOPE`.
