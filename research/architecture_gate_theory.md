# LakeGuard Gate Theory: Formal Specifications, Architecture Evaluation, and Selective-Verification Foundations

**Author:** `@spec-mathematician`  
**Phase:** Phase 2 — Architecture Gate & Mathematical Foundations (Spec Sections 7, 8, 11, 20)  
**Scope:** Apache Iceberg (v1, v2, v3), Apache Parquet, Delta Lake Transaction Protocol, Cross-Engine Lakehouse Query Verification  
**Status:** Revised v1.2 (addresses `@research-verifier` `#15` audit points; grounded in official Iceberg/Parquet/Delta specs, verified `competitors_report.md`, `defects_report.md`, and `#7` probes)

---

## Executive Summary

Lakehouse data corruption and silent query-correctness bugs rarely arise from single-file Parquet serialization errors alone. They emerge from **multi-snapshot stateful semantics** (field-ID column mapping across renames and drop/name-reuse, merge-on-read delete binding by sequence number and partition spec, schema type widening, default backfilling, partition evolution, rollbacks) interacting with **engine-specific query optimizations** (Parquet `min_value`/`max_value` pushdown in the presence of `NaN`, omitted `null_count`, truncated bounds, `tightBounds=false`, legacy `INT96` timestamps, and 2-level vs. 3-level nested encodings).

This document establishes:
1. A unified **specification error-surface model** grounded directly in the Apache Iceberg (v1/v2/v3), Apache Parquet (`parquet.thrift`, `LogicalTypes.md`), and Delta Lake (`PROTOCOL.md`) specifications.
2. A rigorous evaluation of the **six candidate verification architectures (A–F)**, including an explicit sufficiency proof showing why extending a stateless Parquet differential fuzzer like **Parquity** (`sovsparrow/parquity`) is **architecturally insufficient** for stateful lakehouse correctness.
3. The **mathematical foundations** of LakeGuard's selected **Architecture F (Hybrid Stateful-Incremental + Scoped Semantic Reference Oracle + Metadata/Plan Risk Guard)**:
   - Exact canonical typed value domain and exact typed multiset comparison.
   - Independent semantic reference oracle $\mathcal{O}_{\text{ref}}$ and 4-valued epistemic verdict lattice ($\texttt{VERIFIED WITHIN DECLARED SCOPE}$, $\texttt{INCORRECT}$, $\texttt{UNSUPPORTED}$, $\texttt{INCONCLUSIVE}$).
   - Selective-verification algorithm: incremental snapshot reuse, sound dependency-aware invalidation, content-addressed verification evidence, conservative file/partition localization, query-plan risk localization, deterministic fingerprints, and fail-safe fallback rules.
4. A strict **5-category epistemic separation** distinguishing formally justified theorems, conditional cryptographic/scope guarantees, empirical observations, probabilistic sampling confidence, and explicitly excluded anti-claims.

---

## 1. Official Specification Semantics and Error Surface (Spec Section 8)

All LakeGuard semantics are grounded in three primary open specifications:
- **Apache Iceberg Table Format Specification** (`apache/iceberg`, `format/spec.md`, `format/expressions-spec.md`, format versions v1, v2, v3).
- **Apache Parquet Format Specification** (`apache/parquet-format`, `src/main/thrift/parquet.thrift`, `LogicalTypes.md`).
- **Delta Lake Transaction Log Protocol** (`delta-io/delta`, `PROTOCOL.md`).

### 1.1 Column Identity, Name Mapping, and Schema Evolution

| Mechanism / Operation | Apache Iceberg (v1 / v2 / v3) | Delta Lake (`PROTOCOL.md`) | Apache Parquet (`parquet-format`) | Silent Correctness Failure Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Column Identity** | Globally unique monotonic positive integer `field-id` per column and nested subfield (`struct` field, `list.element`, `map.key`, `map.value`), bounded by `last-column-id` in table metadata. Fallback `schema.name-mapping.default` when legacy files lack embedded IDs. | Controlled by `delta.columnMapping.mode` $\in \{\texttt{none}, \texttt{name}, \texttt{id}\}$. `none`: logical name = physical Parquet name. `name`: maps via `delta.columnMapping.physicalName` (`col-<uuid>`). `id`: maps via integer `delta.columnMapping.id` (Parquet `field_id`) plus `physicalName`; bounded by `delta.columnMapping.maxColumnId`. | Hierarchical `SchemaElement.name` path plus optional integer `SchemaElement.field_id`. | Engine binds columns by logical name instead of `field-id` / `physicalName`; duplicate field names silently dropped or aliased inconsistently across engines. |
| **Rename** | Updates logical name only; `field-id` invariant. | Updates logical name only (`name`/`id` modes); `stats` (`minValues`/`maxValues`) and `partitionValues` in `add` actions remain keyed by `physicalName`. | Physical file headers retain historical column name at write time. | Reader reads old files with new logical name $\to$ silently returns `NULL` or mis-projects; metadata stats pruner looks up logical key in physical `stats` map. |
| **Drop & Name Reuse** | Dropped column's `field-id` is retired; re-adding a column with the same logical name allocates a strictly new `field-id` $> \texttt{last-column-id}$. | Dropped column's `id` / `physicalName` is retired; re-added column of same logical name gets fresh `id` and `physicalName`. | Old Parquet files still contain the old physical name/column bytes for the dropped field. | **Zombie / Column Resurrection Bug:** Reader matching by logical name reads stale historical values from the dropped column into the newly added column. |
| **Type Widening / Promotion** | `int -> long`; `float -> double`; `decimal(P,S) -> decimal(P',S)` with $P' > P$ and invariant scale $S$; v3 adds `date -> timestamp | timestamp_ns` (never `timestamptz*`), `timestamp -> timestamp_ns`, and `timestamptz -> timestamptz_ns`. | `typeWidening` feature: `byte -> short -> int -> long`; `float -> double`; `{byte,short,int} -> double`; `date -> timestampNtz`; `decimal(p,s) -> decimal(p+k_1, s+k_2)` ($k_1 \ge k_2 \ge 0$); `{byte,short,int} -> decimal(10+k_1, k_2)$ ($k_1 \ge k_2 \ge 0$); `long -> decimal(20+k_1, k_2)$ ($k_1 \ge k_2 \ge 0$). | Physical types differ across files (`INT32` vs `INT64`, `FLOAT` vs `DOUBLE`, `FIXED_LEN_BYTE_ARRAY(n1)` vs `(n2)`). | Schema-merge failure across files, precision/scale corruption on decimals, or invalid pushdown comparing narrow physical bounds against widened predicates. |
| **Default Values** | v1/v2: implicit `NULL` only for omitted fields in historical files. v3: separates literal `initial-default` (used when reading legacy files written before field creation) from mutable expression/literal `write-default` (used by writers omitting the field). | `allowColumnDefaults` feature: `CURRENT_DEFAULT` expression evaluated at write time (`INSERT`/`DEFAULT`), not retroactively backfilled on historical files unless explicitly present. | Missing column in file schema $\to$ reader fills `NULL` (or Iceberg `initial-default` at table layer). | Reader mistakenly applies `write-default` (e.g., `current_timestamp()`) when scanning historical files instead of `initial-default` or `NULL`. |

### 1.2 Row-Level Deletes (Merge-on-Read) and Sequence-Number Semantics

Row-level deletes create the sharpest semantic invariants across snapshots:

1. **Iceberg v2 Position Delete Files**:
   Contain `(file_path, pos[, row])`. Per `format/spec.md`, a position delete file $p$ MUST apply to a live data file $d$ if and only if **all** hold:
   $$(p.\texttt{referenced\_data\_file} = \bot \;\lor\; p.\texttt{referenced\_data\_file} = d.\texttt{file\_path}) \;\land\; (d.\texttt{data\_seq} \le p.\texttt{data\_seq}) \;\land\; (d.\texttt{spec\_id} = p.\texttt{spec\_id} \land d.\texttt{part} = p.\texttt{part}) \;\land\; \neg \exists v \in \mathcal{V}_t : v \text{ covers } d.$$
   Notice the **non-strict inequality** $d.\texttt{data\_seq} \le p.\texttt{data\_seq}$: a position delete committed in the same snapshot as a data file (or a later snapshot) deletes positions in $d$.

2. **Iceberg v2/v3 Equality Delete Files** *(deprecated for new writes in v4)*:
   Contain deleted key tuples over field IDs `equality_ids`. Per `format/spec.md`, an equality delete file $e$ MUST apply to data file $d$ if and only if **all** hold:
   $$(d.\texttt{data\_seq} < e.\texttt{data\_seq}) \;\land\; \big((d.\texttt{spec\_id} = e.\texttt{spec\_id} \land d.\texttt{part} = e.\texttt{part}) \;\lor\; \text{isUnpartitioned}(e)\big).$$
   Critical semantic traps:
   - **Strict inequality** ($d.\texttt{data\_seq} < e.\texttt{data\_seq}$): If a writer emits an equality delete and a replacement insert in the same snapshot (`seq` equal), using $\le$ instead of $<$ causes **phantom deletion** of newly inserted rows!
   - **Null-safe & NaN-safe equality** (`format/expressions-spec.md`): Equality delete matching uses Iceberg equality semantics where `NULL` matches `NULL` (`IS NOT DISTINCT FROM`) and `NaN` matches `NaN`, unlike standard SQL `=` where `NULL = NULL` and `NaN = NaN` evaluate to `UNKNOWN`/`FALSE`!

3. **Iceberg v3 Deletion Vectors (DVs) & Delta Lake Deletion Vectors**:
   - **Iceberg v3 (`deletion-vector-v1`)**: Stored as Roaring bitmaps inside Puffin blobs with required `referenced_data_file`; at most one DV applies per data file per snapshot, and when present, it subsumes prior file-scoped position delete files for that data file.
   - **Delta `deletionVectors`**: Uses 64-bit `RoaringBitmapArray` stored via `storageType` $\in \{\texttt{'i'}\text{ (Z85/base85 inline)},\; \texttt{'u'}\text{ (relative UUID)},\; \texttt{'p'}\text{ (absolute path)}\}$ in `pathOrInlineDv`. Crucially, `add.stats.numRecords` MUST remain the **physical** row count (including deleted rows), and `add.stats.tightBounds = false` indicates `minValues`/`maxValues` may reflect deleted rows rather than tight bounds of surviving rows.

### 1.3 Partition Evolution, Snapshots, Rollbacks, and Lineage

- **Iceberg Partition Evolution**: Table metadata stores `partition-specs` (indexed by `spec-id`), `default-spec-id`, and monotonic `last-partition-id` (partition field IDs starting at 1000). Transforms include `identity`, `bucket[N]` (`(murmur3_x86_32(v) & 0x7FFFFFFF) % N`), `truncate[W]`, `year`, `month`, `day`, `hour`, and `void` (retired partition field). A single snapshot routinely mixes data files written under *multiple* historical `spec-id`s.
  - *Failure mode*: Engines assuming a single `default-spec-id`, mis-implementing Murmur3/negative integer truncation, or failing to match unpartitioned equality deletes across evolved partition specs.
- **Delta Partitioning**: `partitionValues` in `add` log actions is authoritative over filesystem folder paths, and empty string `""` in `partitionValues` denotes SQL `NULL`.
- **Snapshots, Branches/Tags, Rollbacks, and Iceberg v1/v2/v3 Differences**:
  - **Iceberg v1 $\to$ v2 $\to$ v3**:
    - *v1*: Single `partition-spec`, no `sequence-number`, no row-level delete files (`v1` analytic append/overwrite tables).
    - *v2*: Adds monotonic `sequence-number`, multi-spec `partition-specs` with `last-partition-id`, position & equality delete files, and strict `required` field nullability enforcement.
    - *v3*: Adds Puffin Deletion Vectors (`deletion-vector-v1`), `initial-default` / `write-default`, `timestamp_ns`/`timestamptz_ns`, `variant`, `unknown`, `geometry`/`geography`, multi-argument transforms, and native row lineage reserved metadata columns (`_row_id` = field ID `2147483540`, `_last_updated_sequence_number` = field ID `2147483539`, reserved range $> 2147483447$).
  - **Iceberg Lineage**: Snapshots form an immutable lineage DAG (`snapshot-id`, `parent-snapshot-id`, `sequence-number`, `manifest-list`) referenced by `refs` (mutable `branch` and immutable `tag` pointers with retention bounds `min-snapshots-to-keep`, `max-snapshot-age-ms`, `max-ref-age-ms`). Rollback moves a branch pointer back to an ancestor snapshot while `last-sequence-number` remains strictly monotonic for subsequent commits.
  - **Delta**: Linear commit log `000...N.json` + `.checkpoint.parquet` / V2 checkpoints. `RESTORE` appends a new commit version $N+1$ reversing prior file actions rather than rewinding version numbers.
  - *Failure mode*: Stale metadata caches, non-monotonic sequence-number reuse on rollback (corrupting delete scoping), or time-travel reading uncommitted orphan files.

### 1.4 Parquet Statistics, `NaN`, `null_count`, Timestamps, and Nested Structures

Per `apache/parquet-format` (`parquet.thrift` and `LogicalTypes.md`):
1. **Ordering & Exactness of Bounds**:
   - Deprecated `Statistics.min` / `max` suffered signed/unsigned byte comparison bugs (`PARQUET-686`); modern `min_value` / `max_value` are governed by the `ColumnOrder` Thrift union (`TypeDefinedOrder` / `TYPE_ORDER`, `IEEE754TotalOrder`, `Int96TimestampOrder`), and are **invalid** if `ColumnOrder` is unrecognized or omitted!
   - `is_min_value_exact` / `is_max_value_exact`: When `false` or omitted (e.g., truncated string/binary bounds), bounds are conservative envelopes only—treating `min_value == max_value` as a constant column or pruning strict boundary matches is unsound.
2. **Floating-Point `NaN` and Signed Zeros (`-0.0`, `+0.0`)**:
   - Under `TypeDefinedOrder` (`TYPE_ORDER`), `min_value` / `max_value` MUST NOT contain `NaN` and MUST be omitted if all non-null values are `NaN`; minimum zero MUST be written as `-0.0` and maximum zero as `+0.0`. If `nan_count` is **omitted**, readers MUST assume `NaN` values may be present!
   - Under `IEEE754TotalOrder`, `NaN` and signed zeros *are* ordered directly inside `min_value`/`max_value` ($-\texttt{NaN} < -\infty < \dots < -0.0 < +0.0 < \dots < +\infty < +\texttt{NaN}$). Even then, SQL engines disagree on `NaN` predicate semantics (e.g., PostgreSQL/DuckDB treat `NaN = NaN` and `NaN > +Inf` in total order, whereas Spark/IEEE-754 treat `NaN < c` as `false` and `NaN != c` as `true`), so skipping row groups via `[min_value, max_value]` when `nan_count` is omitted or $>0$ (or when total-order bounds aren't aligned with SQL dialect semantics) causes silent pushdown bugs (e.g., `x != 5.0`, `isnan(x)`, `NOT (x <= 5.0)`).
3. **`null_count`**:
   - Omitted `null_count` MUST NOT be interpreted as `0`. Furthermore, under merge-on-read deletes (`tightBounds=false` or active Iceberg delete files), physical `null_count` and `numRecords` count deleted rows too.
4. **Timestamps**:
   - Legacy `INT96` (Julian day + ns-of-day) carries **no timezone flag** in schema metadata, causing divergent UTC vs. session-local interpretation across Spark, Hive, DuckDB, and Polars.
   - `INT64` `TIMESTAMP(isAdjustedToUTC, unit=MILLIS|MICROS|NANOS)` separates UTC instants (`true`) from wall-clock local `TIMESTAMP_NTZ` (`false`). Engines frequently coerce `NTZ` to UTC or silently truncate `NANOS` to `MICROS`.
5. **Nested `STRUCT`, `LIST`, `MAP` and Dremel `(r, d)` Levels**:
   - `LIST` requires 3-level standard encoding (`<name> (LIST) -> repeated group list -> element`), yet legacy writers emit 2-level (`<name> (LIST) -> repeated element`) or unannotated `repeated` fields. Bugs collapse empty lists `[]` into `NULL` or mis-decode `[NULL]` vs `NULL`.
   - `MAP` requires `required` (non-null) `key` as field 0 and optional/required `value` as field 1 inside `key_value` (or legacy `MAP_KEY_VALUE`). Duplicate keys or naming deviations cause cross-engine nullification or silent field drops.

---

## 2. Evaluation of the Six Candidate Architectures (Spec Section 7)

### 2.1 Comparative Evaluation Matrix

| Candidate Architecture | Core Mechanism | Failure Classes Caught | Fundamental Blind Spots & Limitations | Computational & Operational Profile |
| :--- | :--- | :--- | :--- | :--- |
| **A. Stateful Table-History Verification** | Executes/tracks multi-step table mutation DAGs (DDL/DML/compaction/rollback) and verifies state-transition & metadata invariants across snapshots. | Schema drop+name reuse, `field-id` violations, sequence-number regressions, rollback hazards, partition-spec drift, delete-scoping invariants. | Without an independent row-level semantic oracle (B), checks structural/metadata invariants only; blind to silent query/pushdown/decoder bugs inside valid metadata. | Low metadata cost ($O(|\text{manifests}|)$) if metadata-only; $O(H \cdot |T|)$ if naively re-scanning history on every commit. |
| **B. Independent Semantic Reference Execution** | Executes a spec-faithful, pushdown-free reference interpreter over canonical typed values + authoritative table state to produce exact ground-truth multisets. | Solves the **oracle problem**: catches single-engine and correlated multi-engine logic bugs, pushdown errors, delete misapplications, type-widening/default bugs. | Un-localized full-table execution scales at $O(|T|)$ per query (prohibitive at lakehouse scale); limited to a formally declared relational/type fragment $\mathcal{F}_{\text{ref}}$. | High per-query cost without incremental snapshot reuse (E) and file/plan localization (C). |
| **C. Metadata-Aware Query Verification & Selective Protection** | Inspects query plans/ASTs, Parquet `Statistics`/`ColumnIndex`, and Iceberg/Delta logs to localize risk and gate unsafe optimizations (e.g., `NaN`/null/inexact pushdown, `INT96`). | Prevents known unsafe optimizer/pushdown bugs at low latency; identifies minimal suspect file/operator subsets. | Cannot compute exact row-level ground truth on its own; blind to data-page corruption or unflagged execution bugs not matching static risk rules. | Very fast ($O(\text{plan} + \text{footers})$), runtime/CI-gate viable; requires an oracle (B) to adjudicate flagged plans. |
| **D. Cross-Engine Semantic Interoperability Checking** | Runs identical queries or writer$\times$reader matrices across multiple engines (DuckDB, Polars, PyArrow, DataFusion, Spark, Trino) and compares outputs. | Exposes cross-engine divergences (`INT96` TZ, duplicate names, 2-level lists, `NaN` ordering, reader dialect mismatches) without ground truth. | **Symmetric blame ambiguity** (cannot tell which disagreeing engine obeys the spec); **correlated failure blind spot** (engines sharing `parquet-cpp`/Arrow or ignoring the same spec rule agree on wrong answers); limited to shared SQL intersection. | Cost grows linearly with engine count $K$: $O(K \cdot |T|)$ without selective localization. |
| **E. Incremental Verification Using Immutable Snapshots** | Caches content-addressed verification evidence for immutable files/partitions across snapshots, re-verifying only snapshot deltas $\Delta S_t$. | Reduces amortized verification cost across long commit histories from $O(H \cdot |T|)$ to $O(|\Delta S_t|)$. | **Invalidation hazard:** snapshot diffs are non-monotonic—a new equality delete, schema evolution, or rollback retroactively invalidates older immutable files! File-level evidence alone cannot verify arbitrary query predicates. | Sub-linear incremental cost *iff* paired with sound dependency-graph invalidation and query localization. |
| **F. LakeGuard Hybrid Architecture (Selected)** | **A + B + C + E (+ D auxiliary):** Stateful snapshot lineage & dependency graph + content-addressed incremental cache + metadata/plan risk localizer + scoped independent semantic reference oracle (+ cross-engine interop matrix adjudicated by $\mathcal{O}_{\text{ref}}$). | Unifies stateful table-history coverage, exact row-level ground truth, zero blame ambiguity, pushdown/metadata risk gating, and sub-linear incremental scaling. | Higher implementation complexity than stateless fuzzers; exact guarantees strictly bounded by declared fragment $\mathcal{F}_{\text{ref}}$ and explicit cryptographic/storage assumptions. | Low cost on clean incremental snapshots (Tier 0); localized exact verification on risky files/plans (Tier 1/2); explicit `INCONCLUSIVE` fallback on budget overflow. |

### 2.2 Sufficiency Analysis: Why Extending Parquity (`sovsparrow/parquity`) or Other Existing Tools Is Fundamentally Insufficient

**Parquity** (`sovsparrow/parquity`, `v0.2.2`, audited in [competitors_report.md](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/competitors_report.md)) is an open-source Python CLI tool (`check`, `scan`, `fuzz`, `replay`) using `Hypothesis` and local Python bindings (`pyarrow`, `duckdb`, `polars`, `datafusion`, `fastparquet`) to discover single-file Parquet serialization/deserialization interoperability discrepancies and shrink minimal reproducers. While Parquity is effective for stateless single-file Parquet fuzzing, **extending Parquity with extra generators or Iceberg/Delta adapters cannot achieve LakeGuard's guarantees**, due to four fundamental architectural mismatches verified against its source (`comparison/table.py`, `comparison/values.py`, `engines/*.py`, `docs/writer-profiles.md`):

1. **Stateless Single-File Model vs. Stateful Multi-Snapshot Lineage (Architectural Gap)**:  
   Parquity `0.2.2` tests $W(\text{Table}) \to \text{ParquetBytes} \to \{R_i(\text{ParquetBytes})\}$ strictly via full-table reads (`SELECT * FROM read_parquet(?)`) and positional row alignment `zip(case.rows, observed_rows)` across 14 closed types. Lakehouse correctness depends on multi-step table state transitions across commits: `field-id` assignment and name reuse across snapshots, sequence-number scoping ($<$ vs $\le$) for equality vs. position deletes, v3 `initial-default` vs. `write-default`, multi-spec partition evolution, and rollbacks. Bolting an Iceberg/Delta reader onto Parquity only tests *one snapshot through reader implementations*, without tracking table-history ground truth across mutations (and row-positional `zip` breaks under unordered relational scans or delete-reordered rows).
2. **Differential Consensus Without an Independent Spec Oracle (Oracle Gap)**:  
   In `scan` mode, Parquity detects inter-reader disagreements, but has **no independent semantic reference oracle** to determine *which* engine conforms to the specification. Worse, if all installed Python engines share an underlying behavior (e.g., Arrow-based readers ignoring `tightBounds=false` or applying unsafe Parquet pushdown), Parquity reports false agreement.
3. **Absence of Incremental Snapshot Reuse & Query-Plan Risk Localization (Scaling & Gating Gap)**:  
   Parquity materializes full tables for every check/fuzz run, **never executes SQL filter/projection/aggregate queries**, and **never inspects Parquet row-group statistics or page indexes** (`docs/writer-profiles.md` explicitly states Parquity does not inspect physical row groups, pages, encodings, or statistics). It has no content-addressed evidence store, no delete/schema invalidation graph, and no query-plan risk detector (`nan_count` omission, `ColumnOrder=UNDEFINED`, `is_min_value_exact=false`).
4. **No Epistemic Verdict Algebra (Soundness Boundary Gap)**:  
   Parquity lacks a formally typed multiset comparator and 4-valued scope-bounded verdict calculus ($\texttt{VERIFIED WITHIN DECLARED SCOPE}$, $\texttt{INCORRECT}$, $\texttt{UNSUPPORTED}$, $\texttt{INCONCLUSIVE}$) capable of distinguishing an unverified sample or unsupported SQL operator from a verified result.

**Why Other Audited Tool Families Also Fall Short (per [competitors_report.md](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/competitors_report.md)):**
- **PK-Based Row Differs** (`Veridelta v0.43.0`, `Difflake v1.1.1`, `duck_diff`, `Datafold OSS data-diff`): Require unique primary keys (rejecting or degrading on keyless/duplicate multisets), execute inside a single engine (`Polars` or `DuckDB`, inheriting engine pushdown/NaN bugs), and lack `field-id` lineage (`Difflake` relies on heuristic string-similarity rename matching).
- **DBMS Fuzzers & Academic Oracles** (`SQLancer`: `TLP`, `NoREC`, `DQE`, `DQP`, `EET`, `CODDTest`; `SQLsmith`): Single-engine self-referential metamorphic/crash testing over internal DBMS tables (only unmaintained `PQS` used an independent AST interpreter, without aggregations or extra-row detection), blind to cross-engine Iceberg/Delta/Parquet shared storage bugs.
- **Interoperability Matrices, Converters & Write Gates** (`IcebergMatrix`, `Apache XTable 0.5.0`, `PVDM arXiv:2608.14643`): `IcebergMatrix` relies on Spark as "authoritative inspector" rather than a neutral mathematical oracle; `XTable` is a metadata translator with open DV issues (`#655`); `PVDM` solves write-time producer integrity before publish (~17ms gate) rather than post-commit multi-engine query/pushdown/schema-evolution correctness.

**Role in LakeGuard:** Parquity's `Hypothesis`-driven schema generators and minimal reproducer replay pattern remain valuable as a **baseline single-file Parquet fuzzing module** (contributing to Proto A and cross-engine interop regression tests), while Architecture F supplies the stateful oracle, multiset comparator, lineage invalidation, and plan-risk gate that Parquity and audited competitors lack.

---

## 3. Mathematical Foundations of the Independent Semantic Reference Oracle (Spec Section 8)

### 3.1 Canonical Typed Value Domain and Equivalence Semantics

Let $\mathcal{T}$ be the supported logical type system covering Iceberg (v1–v3 subset), Delta, and Parquet logical types:
$$\tau \in \mathcal{T} ::= \texttt{bool} \mid \texttt{int32} \mid \texttt{int64} \mid \texttt{float32} \mid \texttt{float64} \mid \texttt{decimal}(P,S) \mid \texttt{date} \mid \texttt{time}(u) \mid \texttt{ts\_tz}(u) \mid \texttt{ts\_ntz}(u) \mid \texttt{string} \mid \texttt{binary} \mid \texttt{uuid} \mid \texttt{struct}(\overline{f_i:\tau_i}) \mid \texttt{list}(\tau') \mid \texttt{map}(\tau_K, \tau_V)$$
with time unit $u \in \{\texttt{ms}, \texttt{us}, \texttt{ns}\}$. Types outside $\mathcal{T}$ (e.g., unimplemented Iceberg v3 `variant`, `geometry`, `geography`) trigger $\texttt{UNSUPPORTED}$ whenever touched by a query or active projection.

For each $\tau \in \mathcal{T}$, define the **canonical value domain** $\mathcal{V}_\tau^\bot = \mathcal{V}_\tau \cup \{\bot_\tau\}$, where $\bot_\tau$ denotes SQL `NULL` of type $\tau$:
- **Integers / Dates / Times / Strings / Binary / UUID**: Exact mathematical integers, epoch days, unit-normalized counts (strictly preserving `ns` without silent `us` truncation), UTF-8 scalar sequences, raw byte strings.
- **Decimals** ($\texttt{decimal}(P, S)$): Exact pair $(m, P, S)$ with $m \in \mathbb{Z}$, $|m| < 10^P$, representing $m \cdot 10^{-S}$. Schema equality requires identical $(P, S)$ (after declared type widening, promoted values preserve exact numerical equality $m \cdot 10^{-S} = m' \cdot 10^{-S'}$ while verifying declared output precision/scale matches the evolved logical schema).
- **Timestamps**: Strict separation between **UTC-adjusted instants** $\texttt{ts\_tz}(u)$ (nanoseconds since `1970-01-01T00:00:00Z`) and **timezone-naive wall-clock timestamps** $\texttt{ts\_ntz}(u)$ (calendar tuple `(Y, M, D, h, m, s, ns)`). Cross-coercion without explicit SQL `AT TIME ZONE` / `CAST` is a type error!
- **Floating-Point ($\texttt{float32}$, $\texttt{float64}$)**: Define canonical equivalence $\equiv_{\text{fp}}$ parameterized by declared comparison policy $\pi_{\text{fp}}$:
  - **Canonical Relational Data Equality** (default for table/result comparison): All quiet/signaling `NaN` bit patterns map to a single canonical $\texttt{NaN}_\tau$ symbol ($\texttt{NaN}_\tau \equiv_{\text{fp}} \texttt{NaN}_\tau$, and $\texttt{NaN}_\tau \not\equiv_{\text{fp}} \bot_\tau$); signed zeros satisfy $-0.0 \equiv_{\text{fp}} +0.0$ in SQL value mode, while **Bit-Strict Storage Audit Mode** additionally distinguishes $-0.0 \not\equiv_{\text{bit}} +0.0$ (matching Iceberg `totalOrder`: $-\texttt{NaN} < -\infty < \dots < -0.0 < +0.0 < \dots < +\infty < +\texttt{NaN}$).
  - **Predicate Evaluation Semantics**: Reference query evaluation explicitly declares whether SQL predicates follow IEEE-754 comparison (`NaN = c` is `FALSE`, `NaN < c` is `FALSE`, `NaN != c` is `TRUE`) or total-order SQL dialects (e.g., DuckDB/PostgreSQL `NaN = NaN` is `TRUE`, `NaN > +Inf`). Engine divergence from the declared policy $\pi_{\text{fp}}$ is explicitly reported rather than masked.
- **Nested Types**:
  - `struct`: Field-ID/name-aligned fixed tuple $(v_1, \dots, v_k) \in \prod_i \mathcal{V}_{\tau_i}^\bot$.
  - `list`: Finite ordered sequence $[v_1, \dots, v_n] \in (\mathcal{V}_{\tau'}^\bot)^*$, strictly distinguishing empty list $[]$, singleton null $[\bot_{\tau'}]$, and null list $\bot_{\texttt{list}(\tau')}$.
  - `map`: Finite relation $\{(k_1, v_1), \dots, (k_n, v_n)\}$ with canonical non-null keys $k_i \in \mathcal{V}_{\tau_K}$ ($\bot_{\tau_K}$ forbidden by Parquet `MAP` spec) and pairwise distinct keys ($k_i \not\equiv_{\tau_K} k_j$ for $i \neq j$). Duplicate keys in a physical Parquet `MAP` trigger an explicit spec-violation witness!

### 3.2 Exact Typed Multiset Comparison

Let a target logical schema be $\Sigma = ((c_1, \tau_1, \text{id}_1), \dots, (c_m, \tau_m, \text{id}_m))$. Let $\mathcal{R}_\Sigma = \prod_{i=1}^m \mathcal{V}_{\tau_i}^\bot$ be the set of canonical typed rows under $\Sigma$.

**Definition 1 (Typed Multiset / Bag Semantics).**  
For an unordered query $Q$, a query output is modeled as a finite-support multiset $M : \mathcal{R}_\Sigma \to \mathbb{N}_{\ge 0}$, where $\text{supp}(M) = \{r \in \mathcal{R}_\Sigma \mid M(r) > 0\}$ is finite. Two outputs $M_E$ (from engine $E$) and $M_{\text{ref}}$ (from $\mathcal{O}_{\text{ref}}$) are **exact typed-multiset equivalent** ($M_E =_\Sigma M_{\text{ref}}$) iff:
1. **Schema Equivalence**: $\text{schema}(M_E) =_{\text{type}} \Sigma$ (matching column count, logical names in declared projection order, and exact canonical logical types $\tau_i$ including `DECIMAL(P, S)` and `TS_TZ` vs `TS_NTZ`).
2. **Multiplicity Equivalence**: $\forall r \in \text{supp}(M_E) \cup \text{supp}(M_{\text{ref}}),\; M_E(r) = M_{\text{ref}}(r)$.

**Definition 2 (Ordered Output Equivalence Under Ties).**  
When $Q$ specifies a deterministic `ORDER BY` key sequence $\kappa : \mathcal{R}_\Sigma \to \mathcal{K}$ with total sort order $(\le_\kappa, \text{NULLS FIRST/LAST}, \pi_{\text{fp}})$, let $L_E = [r_1, \dots, r_n]$ and $L_{\text{ref}} = [r'_1, \dots, r'_{n'}]$. Then $L_E =_{\Sigma, \kappa} L_{\text{ref}}$ iff:
1. $n = n'$ and $\text{schema}(L_E) =_{\text{type}} \Sigma$;
2. $\forall i \in \{1, \dots, n\},\; \kappa(r_i) = \kappa(r'_i)$ and $i < j \implies \kappa(r_i) \le_\kappa \kappa(r_j)$;
3. For every maximal contiguous tie-equivalence block $B = \{i \mid \kappa(r_i) = k\}$, the induced multisets agree: $\lbag r_i \mid i \in B \rbag =_\Sigma \lbag r'_i \mid i \in B \rbag$.

*(Queries containing `LIMIT`/`OFFSET` without a tie-free unique sort key or explicit deterministic tie-breaker are classified as non-deterministic and assigned `UNSUPPORTED` unless an explicit set-membership-within-tie-class contract is declared.)*

### 3.3 Independent Semantic Reference Oracle $\mathcal{O}_{\text{ref}}$

Given a table state $S_t$ and a query $Q$, the reference oracle evaluates $\mathcal{O}_{\text{ref}}(Q, S_t)$ in two strict phases, completely isolated from any target engine's planner, statistics pruner, or vectorized execution kernel:

1. **Authoritative Table State Reconstruction $\llbracket S_t \rrbracket_{\text{ref}}$**:
   - Parse raw Iceberg `metadata.json` + `manifest-list` + manifests (`ADDED`/`EXISTING`), OR replay Delta `_delta_log` checkpoints and JSON commits up to version $t$. Verify structural spec invariants (monotonic sequence numbers, unique `field-id`s, valid `columnMapping`, no illegal type promotion, valid `partitionValues`).
   - Resolve bound deletes for every active data file $d \in \mathcal{D}_t$ using the exact spec formulas in Section 1.2 ($d.\texttt{data\_seq} \le p.\texttt{data\_seq}$ for Iceberg position deletes; $d.\texttt{data\_seq} < e.\texttt{data\_seq}$ for equality deletes; 1:1 `referenced_data_file` for Iceberg v3 DVs; `deletionVector` Roaring64Bitmap for Delta).
   - Decode each $d \in \mathcal{D}_t$ from raw Parquet column pages **with row-group/page predicate pushdown, `min_value`/`max_value` skipping, and `ColumnIndex` filtering disabled**. Project strictly by `field-id` (or `physicalName` / `name-mapping`), apply spec-exact type widening, backfill missing columns using `initial-default` (Iceberg v3) or `NULL` (Iceberg v1/v2, Delta), and filter deleted row positions / equality-delete tuples (with null-safe, NaN-safe matching).

2. **Scoped Relational Evaluation $\llbracket Q \rrbracket_{\text{ref}}$**:
   - **Declared Supported Fragment $\mathcal{F}_{\text{ref}}$**: Positive/negative relational algebra with SQL three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`), `IS [NOT] NULL`, `IS [NOT] NAN`, `IS [NOT] DISTINCT FROM`, projection $\pi$, selection $\sigma$, inner/left/right/full/cross/semi/anti joins $\bowtie$, exact `GROUP BY` and exact integer/decimal/count/min/max/boolean aggregations $\gamma$, `DISTINCT` $\delta$, `UNION ALL` $\uplus$, deterministic `ORDER BY` $\tau$, and `LIMIT` with unique deterministic key.
   - **Floating-Point Aggregation Caveat**: Because IEEE-754 floating-point addition is non-associative ($(a + b) + c \neq a + (b + c)$), `SUM(float/double)` and `AVG(float/double)` do not possess a unique order-independent value across parallel execution trees! Therefore, floating-point `SUM`/`AVG`/`STDDEV` are either:
     - Marked **`UNSUPPORTED`** for exact bit equality, OR
     - Checked only under an explicitly declared **interval/condition-number tolerance** (where mismatches inside the condition-number interval return **`INCONCLUSIVE`**, and mismatches exceeding the worst-case rounding envelope return **`INCORRECT`**). Exact integer and exact `DECIMAL` aggregations remain strictly deterministic inside $\mathcal{F}_{\text{ref}}$.

### 3.4 The 4-Valued Epistemic Verdict Algebra

Every verification check returns a tuple $(v, \mathcal{S}, \mathcal{A}, w)$ where $v \in \mathbb{V}$, $\mathcal{S}$ is the declared scope, $\mathcal{A}$ is the explicit assumption set, and $w$ is a witness (or proof certificate):
$$\mathbb{V} = \{\texttt{VERIFIED WITHIN DECLARED SCOPE},\; \texttt{INCORRECT},\; \texttt{UNSUPPORTED},\; \texttt{INCONCLUSIVE}\}.$$

| Verdict | Exact Necessary & Sufficient Trigger Condition | Witness / Output Requirement |
| :--- | :--- | :--- |
| **`INCORRECT`** | $Q \in \mathcal{F}_{\text{ref}}$, table metadata & files satisfy spec well-formedness (or spec-violation witness detected), $E$ returns $R_E$ without declared unsupported error, $\mathcal{O}_{\text{ref}}$ completes exact $R_{\text{ref}}$, and $R_E \neq_\Sigma R_{\text{ref}}$ (or schema/spec invariant violated). | Concrete minimal witness: differing row tuple + multiplicity $(M_E(r), M_{\text{ref}}(r))$, schema mismatch, or violated snapshot/file/row lineage. |
| **`VERIFIED WITHIN DECLARED SCOPE`** | $Q \in \mathcal{F}_{\text{ref}}$, all active metadata/files/deletes in scope $\mathcal{S}$ are fully evaluated (directly or via sound dependency-valid cached exact evidence under stated $\mathcal{A}$), $E$ returns $R_E$, and $R_E =_\Sigma R_{\text{ref}}$. | Scope descriptor $\mathcal{S}$ (snapshot ID, format version, $\mathcal{F}_{\text{ref}}$, $\pi_{\text{fp}}$), exact evidence/cache assumptions $\mathcal{A}$, exact canonical digest or direct comparison certificate. |
| **`UNSUPPORTED`** | $Q \notin \mathcal{F}_{\text{ref}}$ (unsupported SQL feature, UDF, volatile function, non-deterministic `LIMIT` without unique sort key) OR table/file uses format features outside oracle scope (e.g., unimplemented v3 `variant`/`geometry`, unrecognized Delta protocol `readerFeature`). | Exact AST operator, table feature name, or format version causing abstention. |
| **`INCONCLUSIVE`** | $Q \in \mathcal{F}_{\text{ref}}$ and table format supported, **yet** exact verification did not finish: e.g., memory/time budget exceeded, only probabilistic/sampled verification executed without counterexample, floating-point `SUM`/`AVG` falls within non-associativity rounding margin, or storage I/O error / corrupt unreadable file. | Exact abstention reason, resource/sampling coverage bounds achieved, and unverified residual set $\mathcal{L}_{\text{residual}}$. |

**Verdict Aggregation Semilattice ($\sqcup$):**  
When decomposing a query or table across partitions/checks $\{v_1, \dots, v_k\}$, combined verdict follows the strict total precedence order:
$$\texttt{INCORRECT} \;\succ\; \texttt{UNSUPPORTED} \;\succ\; \texttt{INCONCLUSIVE} \;\succ\; \texttt{VERIFIED WITHIN DECLARED SCOPE}.$$
Any single $\texttt{INCORRECT}$ slice falsifies the whole check; no combination of $\texttt{INCONCLUSIVE}$ or $\texttt{UNSUPPORTED}$ slices can ever promote to $\texttt{VERIFIED WITHIN DECLARED SCOPE}$.

---

## 4. Selective-Verification Algorithm (Spec Section 11)

Full reference execution $\mathcal{O}_{\text{ref}}(Q, S_t)$ over an entire multi-terabyte lakehouse table on every commit or query is intractable. Architecture F achieves sub-linear amortized cost without sacrificing soundness through six tightly coupled mathematical mechanisms.

### 4.1 Stateful Snapshot Model & Sound Dependency-Aware Invalidation

Represent snapshot $S_t$ as:
$$S_t = (\Sigma_t,\; \Pi_t,\; \mathcal{D}_t,\; \mathcal{P}_t,\; \mathcal{E}_t,\; \mathcal{V}_t,\; \text{seq}_t)$$
where $\Sigma_t$ is the logical schema with field IDs, $\Pi_t$ is the map of partition specs, $\mathcal{D}_t$ is the active data-file set, $\mathcal{P}_t$ position delete files, $\mathcal{E}_t$ equality delete files, and $\mathcal{V}_t$ deletion vectors.

To avoid invalidating unchanged physical file caches on metadata-only `RENAME` or `ADD COLUMN` operations while remaining strictly sound against engine-side name-binding bugs, LakeGuard decouples **Physical Field-ID File Context** from **Logical Engine Scan Context**:

1. **Physical Field-ID File Context $\text{Ctx}^{\text{phys}}_t(d)$** (for $\mathcal{O}_{\text{ref}}$ file-level decoding cache):
   $$\text{Ctx}^{\text{phys}}_t(d) = \Big(\text{cid}(d),\; \big(\tau^{\text{widened}}_t(f)\big)_{f \in \text{fids}(d)},\; \Pi_t[d.\texttt{spec\_id}],\; \text{BoundDeletes}_t(d)\Big)$$
   where $\text{cid}(d) = (\texttt{file\_path}(d), \texttt{file\_size}(d), \text{digest}(d))$ identifies immutable file content, $(\tau^{\text{widened}}_t(f))_{f \in \text{fids}(d)}$ records the active logical types strictly for field IDs actually present in $d$, $\Pi_t[d.\texttt{spec\_id}]$ is $d$'s partition spec, and $\text{BoundDeletes}_t(d)$ is the canonical sorted tuple of all position deletes, DVs, and equality deletes bound to $d$ per Section 1.2. Crucially, $\text{Ctx}^{\text{phys}}_t(d)$ is **invariant under logical `RENAME` and `ADD COLUMN`**!

2. **Logical Projection Operator $\rho_{\Sigma_t, d}$**:
   Maps each decoded physical `field-id` multiset $\llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t}$ to the snapshot's logical schema $\Sigma_t$ in $O(|\Sigma_t|)$ metadata work: relabeling each $f \in \text{fids}(d)$ to its current logical name in $\Sigma_t$ and appending missing columns $f' \in \text{fids}(\Sigma_t) \setminus \text{fids}(d)$ with constant `initial-default` (Iceberg v3) or $\bot_{\tau_{f'}}$ (Iceberg v1/v2, Delta).

3. **Engine Scan Context $\text{Ctx}^{\text{eng}}_t(d, E)$** (strictly for full-table snapshot scan parity `SELECT *` on engine $E$):
   $$\text{Ctx}^{\text{eng}}_t(d, E) = \Big(\text{Ctx}^{\text{phys}}_t(d),\; \Sigma_t|_{\text{names}(d) \cup \text{fids}_{\text{new}}(d)},\; \text{engine\_id}(E),\; \text{engine\_ver}(E),\; \text{scan\_cfg}(E)\Big)$$
   which **intentionally includes** logical names, newly added fields/defaults, and engine version so that any `RENAME`, `DROP+REUSE`, or `ADD COLUMN` invalidates cached *engine* scan verdicts on affected files and verifies $E$ does not resurrect retired names or mis-apply defaults.

**Theorem 1 (Soundness of Incremental Snapshot Reuse).**  
Let $d \in \mathcal{D}_t \cap \mathcal{D}_{t-1}$. Under object-storage immutability of $\text{cid}(d)$:
1. If $\text{Ctx}^{\text{phys}}_t(d) = \text{Ctx}^{\text{phys}}_{t-1}(d)$, then the physical field-ID-keyed multiset is identically preserved: $\llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t} = \llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t-1}$, and the full snapshot row multiset for $d$ is $\llbracket d \rrbracket_{\text{ref}, t} =_{\Sigma_t} \rho_{\Sigma_t, d}(\llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t-1})$.
2. In particular, if additionally $\Sigma_t$ introduces no column renames/adds/drops touching $d$ (so $\rho_{\Sigma_t, d} = \rho_{\Sigma_{t-1}, d}$), then $\llbracket d \rrbracket_{\text{ref}, t} =_{\Sigma_t} \llbracket d \rrbracket_{\text{ref}, t-1}$; and if $\text{Ctx}^{\text{eng}}_t(d, E) = \text{Ctx}^{\text{eng}}_{t-1}(d, E)$, then a prior full-table scan parity certificate ($Q = \texttt{SELECT *}$) for engine $E$ on $d$ remains sound at snapshot $t$.

*Proof sketch.* The decoded field-ID multiset $\llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t}$ is a deterministic pure function of (i) the physical bytes of $d$, (ii) the widened types for `fids(d)`, (iii) the partition tuple decoded under $\Pi_t[d.\texttt{spec\_id}]$, and (iv) the exact set of delete positions and equality-delete tuples bound to $d$. Logical column names and newly added missing columns only enter via the pure row-wise map $\rho_{\Sigma_t, d}$, which composes cleanly without re-reading $d$. For engine $E$, equality of $\text{Ctx}^{\text{eng}}_t(d, E)$ additionally fixes logical names, `initial-default` backfill definitions, and engine version/config, preserving `SELECT *` scan behavior on $d$. $\square$

**Dependency-Aware Invalidation Operator $\text{Inv}(S_{t-1} \to S_t)$:**  
When advancing from $S_{t-1}$ to $S_t$, compute invalidated physical file sets $\mathcal{I}^{\text{phys}}_t \subseteq \mathcal{D}_t$ (for $\mathcal{O}_{\text{ref}}$) and engine-scan invalidated sets $\mathcal{I}^{\text{eng}}_t(E) \subseteq \mathcal{D}_t$:
1. **New/Replaced Data Files**: Every $d \in \mathcal{D}_t \setminus \mathcal{D}_{t-1}$ enters both $\mathcal{I}^{\text{phys}}_t$ and $\mathcal{I}^{\text{eng}}_t(E)$.
2. **New Position Deletes / DVs**: Each $p \in \mathcal{P}_t \setminus \mathcal{P}_{t-1}$ or $v \in \mathcal{V}_t \setminus \mathcal{V}_{t-1}$ invalidates every $d \in \mathcal{D}_t$ matching `referenced_data_file` (or matching partition and $d.\texttt{data\_seq} \le p.\texttt{data\_seq}$ if unscoped) in both $\mathcal{I}^{\text{phys}}_t$ and $\mathcal{I}^{\text{eng}}_t(E)$.
3. **New Equality Deletes**: Each $e \in \mathcal{E}_t \setminus \mathcal{E}_{t-1}$ invalidates **every** $d \in \mathcal{D}_t$ satisfying $d.\texttt{data\_seq} < e.\texttt{data\_seq}$ and $(d.\texttt{part} = e.\texttt{part} \lor \text{isUnpartitioned}(e))$ in both $\mathcal{I}^{\text{phys}}_t$ and $\mathcal{I}^{\text{eng}}_t(E)$. *(An unpartitioned equality delete triggers a table-wide invalidation of older data files!)*
4. **Schema Evolution**:
   - `RENAME` of field ID $k$: leaves $\mathcal{I}^{\text{phys}}_t$ **empty** (relabeled via $\rho_{\Sigma_t, d}$), while placing files containing $k$ (or colliding names) into $\mathcal{I}^{\text{eng}}_t(E)$ to verify $E$ respects `field-id` / `physicalName`.
   - `ADD COLUMN` ($k_{\text{new}}$) / `initial-default` update: leaves $\mathcal{I}^{\text{phys}}_t$ **empty** (appended via $\rho_{\Sigma_t, d}$), while placing files omitting $k_{\text{new}}$ into $\mathcal{I}^{\text{eng}}_t(E)$—and if $k_{\text{new}}$ reuses a previously dropped logical name $c$, explicitly flags `R_SCHEMA_EVOL` across historical files that still physically store retired $c$!
   - Type widening on field $k$: invalidates every $d$ with $k \in \text{fids}(d)$ in both $\mathcal{I}^{\text{phys}}_t$ and $\mathcal{I}^{\text{eng}}_t(E)$.
5. **Partition Spec Evolution & Rollback**: Any file whose `spec_id` definition changed or whose snapshot lineage jumped via rollback is validated against its active $\text{Ctx}^{\text{phys}}_t(d)$ and $\text{Ctx}^{\text{eng}}_t(d, E)$.

### 4.2 Dual-Layer Content-Addressed Verification Evidence Store

To maintain strict soundness between **table-state reconstruction** and **engine query verification**, LakeGuard maintains two distinct content-addressed caches:

1. **Reference Physical Evidence (`Ev_ref[K^phys_ev(d, t)]`)** — speeds up $\mathcal{O}_{\text{ref}}$ without skipping engine checks:
   $$K^{\text{phys}}_{\text{ev}}(d, t) = \text{SHA-256}\Big(\text{CANON}\big(\text{cid}(d) \;\|\; (\tau^{\text{widened}}_t(f))_{f \in \text{fids}(d)} \;\|\; \Pi_t[d.\texttt{spec\_id}] \;\|\; \text{BoundDeletes}_t(d) \;\|\; \text{spec\_ver} \;\|\; \text{oracle\_ver}\big)\Big).$$
   Stores `live_row_count`, `deleted_row_count`, `parquet_audit_flags` (`column_order_ok`, `exact_bounds_flags`, `nan_counts_present`, `null_counts_present`, `list_encoding_level`, `timestamp_encodings`), `verified_exact_bounds` per `field-id` over non-deleted rows (solving Delta `tightBounds=false`), and `canonical_multiset_digest` $H_{\text{MS}}(\llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t})$.

2. **Engine Snapshot-Scan Evidence (`Ev_eng[K^eng_ev(d, t, E)]`)** — valid **strictly** for full-table snapshot scan parity ($Q = \texttt{SELECT * FROM } S_t$, no predicates/joins/aggregates):
   $$K^{\text{eng}}_{\text{ev}}(d, t, E) = \text{SHA-256}\Big(\text{CANON}\big(K^{\text{phys}}_{\text{ev}}(d, t) \;\|\; \Sigma_t|_{\text{names}(d) \cup \text{fids}_{\text{new}}(d)} \;\|\; \text{engine\_id}(E) \;\|\; \text{engine\_ver}(E) \;\|\; \text{scan\_cfg}(E)\big)\Big).$$
   Crucially, `Ev_eng` NEVER short-circuits relational queries $Q \neq \texttt{SELECT *}$ (`WHERE`, `JOIN`, `GROUP BY`, `ORDER BY`, `LIMIT`), because optimizer/pushdown/execution defects in $E$ depend on the query AST $Q$ itself! For any non-trivial query $Q$, $E(Q, S_t)$ MUST be executed and compared against $\mathcal{O}_{\text{ref}}(Q, S_t)$ (which uses `Ev_ref` internally to accelerate table reconstruction) or explicitly emit **`INCONCLUSIVE`** if full $\mathcal{O}_{\text{ref}}(Q, S_t)$ evaluation is skipped.

**Explicit Cryptographic Disclosure:**  
Hashes are **NOT mathematically collision-free** over unbounded byte strings. Reusing cached evidence via $K^{\text{phys}}_{\text{ev}}$ or $K^{\text{eng}}_{\text{ev}}$ is **conditional on**: (1) collision-resistance of SHA-256, and (2) verification that underlying file bytes/size/digest have not been silently mutated in-place. In **Strict Non-Cryptographic Proof Mode**, LakeGuard re-materializes canonical sorted comparisons directly for impacted scopes.

### 4.3 Dependency-Aware Partition & File Localization

Given query $Q$ with filter predicate $\psi$ and referenced column set $C_Q$ (resolved by `field-id`), LakeGuard computes a **sound over-approximation** $\mathcal{L}_{\text{files}}(Q, S_t) \subseteq \mathcal{D}_t$ of data files that can contribute rows to $Q$:

File $d \in \mathcal{D}_t$ may be safely pruned (excluded from $\mathcal{L}_{\text{files}}$) **only if** at least one sound exclusion proof holds:
1. **Sound Partition Pruning**: Predicate $\psi$ entails $\bot$ on $d.\texttt{part}$ under $d$'s own partition spec $\Pi_t[d.\texttt{spec\_id}]$ (evaluated per-`spec_id`, using exact Iceberg/Delta transform monotonicity—disabling pruning on `void`, unknown custom transforms, or unsafe `truncate`/`bucket` casts).
2. **Sound Bounds Pruning**: Predicate $\psi$ is proven unsatisfiable over $d$ using **verified exact or conservatively sound** bounds $(l_c, u_c, \text{null}_c, \text{nan}_c)$ for every column $c \in \text{cols}(\psi)$, **subject to ALL safety preconditions**:
   - `ColumnOrder(c)` is `TypeDefinedOrder` (`TYPE_ORDER`) or `Int96TimestampOrder` (for `INT96` with explicit TZ alignment), OR `IEEE754TotalOrder` *strictly* when predicate evaluation uses matching total-order `NaN`/`-0.0` endpoints (never `UNDEFINED` or legacy `min`/`max`);
   - If $\psi$ tests `IS NULL`, `IS NOT NULL`, or `IS DISTINCT FROM`: `null_count(c)` MUST be explicitly known (or verified via `Ev_ref`);
   - If $\tau_c \in \{\texttt{float32}, \texttt{float64}\}$ and $\psi$ involves comparison, `!=`, `NOT`, `IS NULL`, or `isnan`: under `TypeDefinedOrder`, `nan_count(c)` MUST be explicitly verified (if omitted or $> 0$, pruning on inequalities/not-equal/nan is **disabled**!); under `IEEE754TotalOrder`, pruning MUST explicitly account for `NaN` endpoints (`+NaN` / `-NaN`) matching the declared $\pi_{\text{fp}}$ policy;
   - If $\psi$ checks exact boundary equality `c = u_c` or `c = l_c`, or if constant folding checks `l_c == u_c`: `is_min_value_exact` and `is_max_value_exact` MUST be `true` (and no deletes/nulls/NaNs unverified);
   - Column $c$ has no unverified physical-vs-widened bounds mismatch (e.g., `date` bounds pushed against `timestamp` or decimal scale widening).

**Theorem 2 (Conservative Over-Approximation Soundness).**  
If every pruning step satisfies the preconditions above and falls back to **retaining $d$** whenever any metadata precondition is missing or ambiguous, then:
$$\forall r \in \llbracket Q \rrbracket_{\text{ref}}(S_t),\quad \text{source\_file}(r) \in \mathcal{L}_{\text{files}}(Q, S_t).$$
*(Empty-Relation Global Aggregate Caveat: For ungrouped global scalar aggregates such as `SELECT COUNT(*), MIN(x) FROM T WHERE ...` without `GROUP BY`, SQL semantics return 1 aggregate row even when no input row matches $\psi$. Therefore, even when $\mathcal{L}_{\text{files}}(Q, S_t) = \emptyset$, $\mathcal{O}_{\text{ref}}$ MUST evaluate the relational algebra AST over the empty input relation $\emptyset$ rather than short-circuiting to 0 output rows.)*

*Proof sketch.* Suppose an input row $r$ from data file $d \in \mathcal{D}_t$ contributes to $\llbracket Q \rrbracket_{\text{ref}}(S_t)$ (satisfying $d$'s partition predicate and $\psi(r) = \texttt{TRUE}$ under $\mathcal{O}_{\text{ref}}$ semantics). Partition pruning excludes $d$ only when $\psi$ entails $\bot$ on $d.\texttt{part}$ under $\Pi_t[d.\texttt{spec\_id}]$ (impossible since $r$ matches $d$'s partition and $\psi(r) = \texttt{TRUE}$). Bounds pruning excludes $d$ only when every column in $\psi$ satisfies valid `ColumnOrder`, explicit `null_count`/`nan_count` availability when nulls/NaNs can affect $\psi$, exactness checks where strict boundary equality is pruned, and compatible physical/widened types—meaning $[l_c, u_c]$ (plus explicit null/NaN indicators) forms a mathematically sound enclosure of all live values in $d$. Hence $\psi$ cannot be proven unsatisfiable on $d$, so $d \in \mathcal{L}_{\text{files}}(Q, S_t)$. $\square$

*Counterexample When Preconditions Are Violated (`R_NAN_PUSHDOWN`):* If a writer stores `NaN` in Row Group 0 alongside finite `max_value = -2.0` (as mandated by `parquet.thrift` `TypeDefinedOrder` excluding `NaN` from `min_value`/`max_value`) and omits or fails to check `nan_count`, an engine evaluating `WHERE v > 0` under total-order semantics (`NaN > 0`) unsafely prunes RG0 while scanning RG1 (`max_value = 5.0`), producing row-group-dependent silent data loss. *(Note: For queries with `LEFT`/`FULL OUTER JOIN`, `NOT IN`, or `GROUP BY` over empty/nullable inputs, localization operates across all join inputs and preserves empty-table edge cases without unsound empty-file dropping.)*

### 4.4 Query-Plan Risk Localization

Before executing or trusting target engine $E$ on query $Q$, LakeGuard inspects $E$'s query plan (`EXPLAIN` / logical-physical plan) alongside table metadata and Parquet footers to compute a structured **Risk Trigger Vector** $\mathcal{R}(Q, S_t, E)$:

| Risk ID | Trigger Condition (Plan $\times$ Metadata $\times$ Spec) | Targeted Verification Action |
| :--- | :--- | :--- |
| **`R_NAN_PUSHDOWN`** | Float/double predicate (`<, <=, >, >=, =, !=, NOT, isnan`) + engine enables Parquet/manifest pushdown + (`nan_count` omitted OR `nan_count > 0`). | Flag affected row groups/files into $\mathcal{L}_{\text{risk}}$; verify $E$ vs $\mathcal{O}_{\text{ref}}$ under declared $\pi_{\text{fp}}$. |
| **`R_NULL_COUNT_OMIT`** | Plan pushes `IS NULL` / `IS NOT NULL` / `COUNT(col)` to metadata stats where `null_count` is omitted or `tightBounds=false` / deletes exist. | Disable metadata shortcut; verify exact row counts/nulls on $\mathcal{L}_{\text{risk}}$. |
| **`R_INEXACT_BOUNDS`** | Plan performs boundary pruning or constant-folding (`min == max`) where `is_min_value_exact = false` or `is_max_value_exact = false`. | Include affected files in $\mathcal{L}_{\text{risk}}$ for exact scan check. |
| **`R_DELETE_BINDING`** | Active Iceberg position deletes, equality deletes, v3 DVs, or Delta DVs exist, especially with equal `sequence_number` or partition evolution. | Verify exact delete-binding graph & row-level elimination via $\mathcal{O}_{\text{ref}}$ on affected data+delete slices. |
| **`R_SCHEMA_EVOL`** | Multi-schema history with rename, drop+name reuse, type widening (`decimal`, `int->long`, `float->double`, `date->ts`), or v3 `initial-default` / `write-default`. | Force `field-id` lineage validation; mark all files touching evolved fields in $\mathcal{L}_{\text{risk}}$ (or run a fast falsification slice per `schema_id` before full $\mathcal{L}_{\text{files}}$ escalation). |
| **`R_PART_EVOL`** | Active files span $>1$ `partition-spec`, contain `void` transforms, or filter on `bucket`/`truncate`/`year..hour` transforms. | Verify partition-spec-aware localization across every active `spec_id` (marking mismatched/evolved-spec files in $\mathcal{L}_{\text{risk}}$). |
| **`R_TIMESTAMP_TZ`** | Schema uses legacy `INT96`, `TIMESTAMP(isAdjustedToUTC=false)` (`NTZ`), or `NANOS` unit across engine boundaries. | Verify exact nanosecond/TZ semantics via $\mathcal{O}_{\text{ref}}$ and cross-engine matrix if configured. |
| **`R_NESTED_PARQUET`** | Query projects `LIST`, `MAP`, or nested `STRUCT` where 2-level list / `MAP_KEY_VALUE` / duplicate names / empty-vs-null lists exist. | Audit Parquet Dremel schema tree + run $\mathcal{O}_{\text{ref}}$ row-level check on nested columns. |
| **`R_DUP_COL_NAMES`** | Duplicate column names exist at any nesting depth in Parquet schema or query output. | Reject or flag ambiguous binding (`INCORRECT` if engine silently drops/merges distinct `field-id`s). |

**Selective Execution Tiers & Epistemic Scope Rules:**
- **Tier 0A (Incremental Snapshot Full-Scan Gate, $Q = \texttt{SELECT *}$)**: $\mathcal{R}(\texttt{SELECT *}, S_t, E) = \emptyset$, all files in $\mathcal{D}_t \setminus \mathcal{I}^{\text{eng}}_t(E)$ have valid `Ev_eng[K^eng_ev(d, t, E)]` certificates, and LakeGuard verifies only $\mathcal{I}^{\text{eng}}_t(E)$ against $\mathcal{O}_{\text{ref}}$. Emits `VERIFIED WITHIN DECLARED SCOPE` for snapshot scan parity (under Tier 2 hash/immutability assumptions).
- **Tier 0B (Incremental-Accelerated Query Verification, $Q \neq \texttt{SELECT *}$)**: $\mathcal{R}(Q, S_t, E) = \emptyset$ and $Q \in \mathcal{F}_{\text{ref}}$. Note carefully: **`Ev_eng` cannot skip executing $E(Q, S_t)$ for arbitrary queries!** Instead, LakeGuard runs $E(Q, S_t)$ and evaluates $\mathcal{O}_{\text{ref}}(Q, S_t)$ over $\mathcal{L}_{\text{files}}(Q, S_t)$ using cached `Ev_ref` file data (avoiding re-decoding unchanged Parquet bytes when no column projection/predicate pushes risk, or fast localized verification). If budget skips $\mathcal{O}_{\text{ref}}(Q, S_t)$ evaluation and runs only metadata/plan rules, the verdict MUST be **`INCONCLUSIVE`** (never `VERIFIED WITHIN DECLARED SCOPE`).
- **Tier 1 (Localized Risk Verification)**: $\mathcal{R} \neq \emptyset$ on localized files/partitions $\mathcal{L}_{\text{risk}} \subseteq \mathcal{L}_{\text{files}}(Q, S_t)$. Run $\mathcal{O}_{\text{ref}}$ directly on $\mathcal{L}_{\text{risk}}$ against $E$ restricted to the same file scope, while keeping $E$'s optimizer/pushdown **enabled** so optimizer bugs are exposed!
  - *Strict Soundness Rule for Strict Subsets ($\mathcal{L}_{\text{risk}} \subsetneq \mathcal{L}_{\text{files}}(Q, S_t)$, e.g. 1 representative slice per schema generation):*
    - Discrepancy on $\mathcal{L}_{\text{risk}} \implies$ **`INCORRECT`** immediately (valid falsification witness).
    - Agreement on $\mathcal{L}_{\text{risk}} = \mathcal{L}_{\text{files}}(Q, S_t) \implies$ **`VERIFIED WITHIN DECLARED SCOPE`** for $(Q, S_t)$.
    - Agreement on a **strict subset** $\mathcal{L}_{\text{risk}} \subsetneq \mathcal{L}_{\text{files}}(Q, S_t)$ is **falsification/sampling only** (Tier 4)! It MUST either escalate to Tier 2 over all residual files $\mathcal{L}_{\text{files}} \setminus \mathcal{L}_{\text{risk}}$ before emitting full-query `VERIFIED WITHIN DECLARED SCOPE`, OR mark the residual $\mathcal{L}_{\text{files}} \setminus \mathcal{L}_{\text{risk}}$ as `INCONCLUSIVE` (so under $\sqcup$, the overall verdict for $(Q, S_t)$ is **`INCONCLUSIVE`**, while reporting `VERIFIED WITHIN DECLARED SCOPE` *strictly* for narrowed scope $\mathcal{S} = \mathcal{L}_{\text{risk}}$).
- **Tier 2 (Full Scoped Reference Verification)**: Global structural risk (e.g., table-wide unpartitioned equality deletes, multi-table joins over evolved schemas, non-local aggregations, or residual verification after Tier 1). Execute $\mathcal{O}_{\text{ref}}(Q, S_t)$ over all $\mathcal{L}_{\text{files}}(Q, S_t)$ within budget $(M_{\max}, T_{\max})$; if exceeded, abstain strictly with **`INCONCLUSIVE`**.

### 4.5 Exact Deterministic Fingerprints

To prevent format-encoding drift (e.g., Parquet `PLAIN` vs `DICTIONARY`, row-group boundaries, column order, compression codec) from altering canonical digests, define injective canonical byte serialization $\text{CANON} : \mathcal{V}_\tau^\bot \to \{0,1\}^*$:

1. **Tag + Length-Prefixed Value Serialization**:
   - `NULL` ($\bot_\tau$): `0x00`
   - Non-null primitive: `0x01 || type_tag || canonical_payload`:
     - `bool`: `0x00` / `0x01`
     - `int32` / `int64` / `date`: fixed big-endian two's complement (4 / 8 / 4 bytes)
     - `float32` / `float64`: canonical IEEE-754 big-endian bits, normalizing all `NaN` bit patterns to canonical quiet `NaN` (`0x7fc00000` / `0x7ff8000000000000`), and in SQL value mode normalizing `-0.0` to `+0.0` (preserved distinctly in Bit-Strict mode)
     - `decimal(P,S)`: `(P, S)` header + sign byte + minimal big-endian unscaled integer bytes (with `0` normalized so `0.00` has unique encoding)
     - `ts_tz(u)`: 8-byte signed UTC nanoseconds since epoch (or `(sec, ns)` pair for arbitrary range)
     - `ts_ntz(u)`: exact `(Y, M, D, h, m, s, ns)` tuple (no TZ offset!)
     - `string` / `binary`: `uint64_be(len) || utf8_or_raw_bytes`
   - `struct`: `0x01 || STRUCT || uint32_be(k) || CANON(v_1) || ... || CANON(v_k)`
   - `list`: `0x01 || LIST || uint32_be(n) || CANON(v_1) || ... || CANON(v_n)`
   - `map`: `0x01 || MAP || uint32_be(n) || sort_{k}([CANON(k_i) || CANON(v_i)])` (keys sorted lexicographically by `CANON(k_i)`)

2. **Exact vs. Cryptographic Multiset Comparison**:
   - **Exact Materialized / External-Sort Comparison (Zero Hash Assumption)**: External merge-sort pairs `(CANON(r), multiplicity)` on disk/memory and compare run-by-run. Gives a **100% mathematically exact** proof of $M_E =_\Sigma M_{\text{ref}}$ without any cryptographic collision assumption.
   - **Sorted-Stream Digest (Standard Collision-Resistance Assumption)**: Sort canonical row-multiplicity pairs and compute streaming $\text{SHA-256}(\text{CANON}(\Sigma) \,\|\, \text{sorted pairs})$.
   - **Why Naive XOR or Unsorted Modular Sums Alone Are Unsound**:
     - Bitwise XOR ($\bigoplus_{r \in M} H(r)$) fails catastrophically on multisets because $H(r) \oplus H(r) = 0$ (even-multiplicity duplicates vanish!).
     - Pure modular additive bag sum $\Phi_{\text{sum}}(M) = \sum_{r} M(r) \cdot \text{int}_{256}(H(r)) \bmod 2^{256}$ permits incremental $O(1)$ union across files without re-sorting, **but** under adversarial chosen inputs admits generalized birthday / subset-sum attacks faster than $2^{128}$. Therefore, LakeGuard uses additive bag sums **only as a fast mismatch pre-filter** (where $\Phi_{\text{sum}}(A) \neq \Phi_{\text{sum}}(B) \implies A \neq B$ holds unconditionally!) and verifies exact equality via canonical sorted-stream digest or direct external-sort comparison.

### 4.6 Conservative Fallback Rules

Whenever a precondition for optimization, localization, or caching is absent or ambiguous, LakeGuard enforces monotonic fail-safe fallbacks:

| Missing / Ambiguous Signal | Forbidden Unsafe Action | Mandatory Conservative Fallback |
| :--- | :--- | :--- |
| `ColumnOrder` missing, unrecognized, or `UNDEFINED` | Skipping row groups via `min_value`/`max_value` | Disable stats pruning; retain file in $\mathcal{L}_{\text{files}}$. |
| `nan_count` omitted on float/double (under `TypeDefinedOrder`) | Pruning `!=`, `NOT`, `<`, `>`, `IS NULL`, `isnan` | Assume `NaN` may exist; disable float pushdown pruning. |
| `null_count` omitted (or deletes active / `tightBounds=false`) | Skipping `IS NULL` / `IS NOT NULL` or answering `COUNT`/`MIN`/`MAX` from stats | Assume nulls/deleted values invalidate bounds; scan/verify live rows. |
| `is_min_value_exact = false` or `is_max_value_exact = false` | Constant folding on `min == max` or exact boundary pruning | Treat bounds as loose outer envelope only; include boundary files in $\mathcal{L}_{\text{files}}$. |
| File digest / storage immutability unverified | Reusing cached `Ev_ref` / `Ev_eng` blindly | Recompute file digest or re-verify file directly; never emit `VERIFIED` from stale cache. |
| Query uses constructs $\notin \mathcal{F}_{\text{ref}}$ or unsupported format v3/v4 feature | Returning `VERIFIED` or silently coercing | Return **`UNSUPPORTED`** immediately. |
| Memory/time cap hit OR only probabilistic sample ran without finding a bug | Promoting 0-error sample to `VERIFIED` | Return **`INCONCLUSIVE`** with coverage statistics and unverified residual scope. |

---

## 5. Strict Epistemic Classification (Spec Section 20)

To prevent conflating mathematical proofs, cryptographic assumptions, empirical bug reports, and statistical heuristics, every claim in LakeGuard is strictly partitioned into five epistemic tiers:

### Tier 1 — Formally Justified Guarantees (Zero Probabilistic / Hardware Assumptions)
1. **Unconditional Falsification Soundness**: For any deterministic fingerprint or canonical comparison $F$, $F(M_E) \neq F(M_{\text{ref}}) \implies M_E \neq_\Sigma M_{\text{ref}}$. Any `INCORRECT` verdict backed by an exact canonical witness from $\mathcal{O}_{\text{ref}}$ within $\mathcal{F}_{\text{ref}}$ is unconditionally valid relative to the formalized spec semantics.
2. **Exact Materialized / External-Sort Equivalence**: When $\mathcal{O}_{\text{ref}}$ executes directly over all rows in $\mathcal{L}_{\text{files}}(Q, S_t)$ and compares sorted canonical `(CANON(r), count)` streams without hashing, $M_E =_\Sigma M_{\text{ref}}$ holds with **zero** collision probability.
3. **Conservative Localization Over-Approximation (Theorem 2)**: Under exact metadata parsing, disabling stats pruning whenever preconditions fail guarantees $\mathcal{L}_{\text{files}}(Q, S_t)$ contains every file capable of contributing a row to $\llbracket Q \rrbracket_{\text{ref}}(S_t)$ (with $\mathcal{O}_{\text{ref}}$ evaluating ungrouped scalar aggregates over $\emptyset$ if $\mathcal{L}_{\text{files}} = \emptyset$).
4. **Pure Functional Reuse (Theorem 1)**: If $\text{Ctx}^{\text{phys}}_t(d) = \text{Ctx}^{\text{phys}}_{t-1}(d)$ and the underlying bytes/metadata of $d$ and its bound deletes are unchanged, $\llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t} = \llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t-1}$ holds mathematically (and $\llbracket d \rrbracket_{\text{ref}, t} =_{\Sigma_t} \rho_{\Sigma_t, d}(\llbracket d \rrbracket^{\text{phys}}_{\text{ref}, t-1})$).
5. **Lattice Conservatism**: Under the precedence rule $\texttt{INCORRECT} \succ \texttt{UNSUPPORTED} \succ \texttt{INCONCLUSIVE} \succ \texttt{VERIFIED WITHIN DECLARED SCOPE}$, partial or unverified checks (including Tier 1 strict-subset checks) can never escalate into `VERIFIED`.

### Tier 2 — Guarantees Conditional on Stated Assumptions
1. **Content-Addressed Snapshot Reuse**: Skipping re-reads of untouched files via $K^{\text{phys}}_{\text{ev}}$ (for $\mathcal{O}_{\text{ref}}$) and $K^{\text{eng}}_{\text{ev}}$ (strictly for `SELECT *` snapshot scan parity) guarantees equivalence **conditional on**: (a) SHA-256 collision resistance, (b) object-store byte immutability once committed, and (c) atomic linearizable catalog metadata reads (`metadata.json` / `_delta_log`).
2. **Scope-Bounded Verification (`VERIFIED WITHIN DECLARED SCOPE`)**: Equivalence holds strictly within the declared SQL fragment $\mathcal{F}_{\text{ref}}$, declared floating-point/NaN policy $\pi_{\text{fp}}$, and declared table format subset (e.g., Iceberg v1–v3 core types excluding `variant`/`geometry`). It says nothing about features outside $\mathcal{S}$.
3. **Target Engine Plan Faithfulness**: Query-plan risk localization assumes the engine's reported plan (`EXPLAIN`) reflects the optimizations actually executed at runtime; where engines apply un-logged late optimizations (e.g., internal Parquet dictionary pushdown), Tier 1/Tier 2 verification relies on comparing actual engine outputs against pushdown-free $\mathcal{O}_{\text{ref}}$.

### Tier 3 — Empirically Observed Behavior
*(Cross-linked against verified specification sources, `@competitor-analyst` [competitors_report.md](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/competitors_report.md) / [competitors.json](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/competitors.json), `@issue-investigator` [defects_report.md](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/defects_report.md) / [defects_catalog.json](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/defects_catalog.json), and `@proto-architect` board `#7` probes—pending final `prototype_gate_results.json` and `@research-verifier` audit.)*
- **Verified Specification Baselines**: Apache Iceberg (`format/spec.md`, `format/expressions-spec.md`), Apache Parquet (`parquet.thrift`, `LogicalTypes.md`), Delta Lake (`PROTOCOL.md`), and `apache/parquet-testing` (`nan_in_stats.parquet`, `floating_orders_nan_count.parquet`, `binary_truncated_min_max.parquet`, `int96_timestamp_order.parquet`).
- **Upstream Defect Catalog ([defects_report.md](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/defects_report.md), `96` verified GitHub/Jira reports across 12 ecosystems; `60` Open / `36` Closed; `52` CRITICAL / `39` HIGH; `83` established root causes + `13` `unestablished`; note none executed locally yet by `issue-investigator`)**:
  - Directly corroborates all 9 risk classes in Section 4.4: `LG-001` (`apache/iceberg#19333` null parent struct equality deletes), `LG-002` (`apache/iceberg#19318` `TIMESTAMP_MILLIS` filter mismatch), `LG-003` (`apache/iceberg#19304` `cherrypick_snapshot` MOR delete resurrection), `LG-004` (`apache/iceberg#19286` `rewrite_position_delete_files` partition rename+reuse), `LG-005` (`apache/iceberg#19271` time-travel filter drop), `LG-006` (`ClickHouse#128578` reused column name filter pruning), `LG-007` (`apache/datafusion-comet#7040` nested/INT96/name-mapping EPIC), `LG-008` (`trinodb/trino#30544` type-widening Parquet stats/Bloom failure), plus Phase 5 Python repro candidates (`LG-021`/`LG-022` `pyiceberg` missing `nan_value_counts`, `LG-031` `apache/arrow#55948` `(-0.0, +0.0)` collapse, `LG-038`/`LG-039` `delta-rs` NaN stats skipping, `LG-053` `duckdb-iceberg#1837` `truncate(W, INT32_MIN)`, `LG-055` `duckdb-delta#443` `FLOAT->DOUBLE` widening, `LG-058`/`LG-059` `polars#30851`/`#30689`, `LG-077`/`LG-078` `datafusion#26490`/`#26618`).
- **Competitor Source Audits ([competitors_report.md](file:///C:/Users/siddh/Desktop/Sid%20Project/Python/Antigravity/lakeguard/research/competitors_report.md))**:
  - `parquity 0.2.2`: verified full-table `read_parquet` only, row-positional `zip` alignment (`comparison/table.py`), no SQL filter/stats inspection (`docs/writer-profiles.md`), no Iceberg/Delta support.
  - `veridelta 0.43.0`, `difflake 1.1.1`, `duck_diff`: require primary keys, single-engine execution (Polars or DuckDB), no `field-id` history oracle.
  - `SQLancer` (`PQS` unmaintained; `TLP`/`NoREC`/`DQE`/`DQP`/`EET`/`CODDTest` single-engine self-referential) and `PVDM` (`arXiv:2608.14643` write-time publish gate only) leave post-commit multi-engine query/metadata/history semantics open.
- **Preliminary Local Engine Probes (`#7`, `@proto-architect`, pinned uv Python 3.12 env)**:
  1. `DataFusion 55.0.0` & `DuckDB 2.0.1` silently drop `NaN` from Row Group 0 (`max_value = -2.0`) on `WHERE v > 0` while retaining `NaN` in Row Group 1 (`max_value = 5.0`), and diverge from `PyArrow 26.0.1` IEEE-754 semantics—directly exhibiting the `R_NAN_PUSHDOWN` non-monotone pruning hazard formalized in Section 4.3/4.4.
  2. `PyIceberg 0.12.0` & `Polars 2.2.0` fail on Iceberg equality deletes while `DuckDB 2.0.1` evaluates them (`R_DELETE_BINDING`).
  3. `Polars 2.2.0` fails on Delta `columnMapping` / `deletionVectors` (`R_SCHEMA_EVOL`, `R_DELETE_BINDING`).

---

### Tier 4 — Probabilistic Confidence (Falsification Only)
1. **Property-Based Fuzzing (`Hypothesis`) & Stratified Sampling**: When full execution exceeds time/RAM bounds or when searching large schema/query spaces, sampling partitions/row-groups or generating random mutation histories provides **falsification power** (detecting bugs with probability $1 - (1 - p)^k$ under defect rate $p$ and $k$ independent samples).
2. **Strict Abstention Rule**: Sampling **never** proves absence of bugs (e.g., a single corrupted row or boundary delete off-by-one missed by $k$ samples). When sampling finishes with zero detected counterexamples, LakeGuard MUST report **`INCONCLUSIVE`** with the exact sample fraction/confidence bound—never `VERIFIED WITHIN DECLARED SCOPE`.

### Tier 5 — Unsupported Claims (Explicitly Rejected Anti-Claims)
1. *"Probabilistic sampling proves table or query correctness"* — **FALSE.** Sampling establishes empirical confidence / falsification bounds only.
2. *"Cryptographic hashes (SHA-256 / BLAKE3) are mathematically collision-free"* — **FALSE.** By the pigeonhole principle over unbounded domains, collisions exist mathematically; safety is conditional on cryptographic collision resistance.
3. *"Cross-engine differential agreement proves spec compliance"* — **FALSE.** Engines sharing libraries (e.g., PyArrow / `parquet-cpp`) or omitting the same spec clause exhibit correlated silent failures.
4. *"Stateless Parquet file comparison (e.g., extending Parquity) suffices for lakehouse verification"* — **FALSE.** It misses stateful multi-snapshot evolution (`field-id` drop+reuse, delete sequence boundaries, `initial-default`, partition evolution, rollbacks) and lacks an independent semantic reference oracle.
5. *"Metadata-only checks prove file data integrity"* — **FALSE.** Parquet footers or table manifests can satisfy every structural invariant while physical data-page bytes contain silent corruption, wrong Dremel levels, or unflagged `NaN`s.

---

## 6. Integration Contract for Prototype Verification (Phase 2 Handoff)

To connect Theory (this document) directly to Executable Prototypes (`@proto-architect`) and Independent Audit (`@research-verifier`):
1. **Proto A (Stateless Interop Baseline)** implements cross-engine Parquet matrix tests (Parquity-style) and demonstrates concrete blind spots on stateful evolution and oracle ambiguity.
2. **Proto B (Stateful Table-History + $\mathcal{O}_{\text{ref}}$)** implements the canonical typed multiset comparator (Section 3.2) and independent reference reconstruction (Section 3.3) across multi-step Iceberg/Delta mutations (`insert -> rename -> drop & reuse -> position/equality delete -> partition evolution -> time travel`), outputting 4-valued verdicts (Section 3.4).
3. **Proto C (Metadata-Aware Selective Gate)** implements `Ctx_t(d)` invalidation (Section 4.1), $K_{\text{ev}}$ caching (Section 4.2), conservative file localization (Section 4.3), and the query-plan risk trigger vector $\mathcal{R}(Q, S_t, E)$ (Section 4.4), demonstrating speedups on safe incremental snapshots while catching injected pushdown/NaN/delete/widening defects via Tier 1 escalation.

---

## Appendix A: Formal State-Transition Lemmas & Amortized Complexity

### A.1 Column Drop + Name Reuse Collision (Zombie Data Theorem)

Let snapshot $S_0$ define column $(c, \tau_0, \text{id}_1)$ written into data file $d_0$. Let $S_1$ drop $\text{id}_1$, and $S_2$ add column $(c, \tau_1, \text{id}_2)$ with identical logical name $c$ and $\text{id}_2 > \texttt{last-column-id}(S_1) \ge \text{id}_1$, followed by writing $d_1$.
- **Spec-faithful projection** ($\mathcal{O}_{\text{ref}}$): Projects by field ID: for rows from $d_0$, field $\text{id}_2 \notin \text{fids}(d_0)$, yielding $\texttt{initial-default}(\text{id}_2)$ (Iceberg v3) or $\bot_{\tau_1}$ (Iceberg v1/v2, Delta); column $\text{id}_1$ in $d_0$ is unreachable.
- **Name-based projection** (buggy reader): Resolves logical name $c$ to physical column $c$ inside $d_0$, emitting historical values of $\text{id}_1$ under schema field $\text{id}_2$ (and silently coercing $\tau_0 \to \tau_1$ or failing).
- **Result**: Whenever $d_0$ contains non-null values in $\text{id}_1$ different from $\texttt{initial-default}(\text{id}_2)$, name-based projection violates $M_E =_{\Sigma_{S_2}} M_{\text{ref}}$ **without any single-file corruption**—making any stateless single-file comparator structurally blind to the defect.

### A.2 Exact Delete-Binding Boundary ($<$ vs. $\le$ in Iceberg v2/v3)

Consider snapshot sequence $t-1 \to t$:
- At sequence $s$, writer commits equality delete $e$ (`id = 42`, `data_seq = s`) **and** replacement data file $d_{\text{new}}$ (`id = 42, val = 'updated'`, `data_seq = s`) in the same snapshot, while legacy data file $d_{\text{old}}$ (`id = 42, val = 'stale'`, `data_seq = s - 1`) exists from $t-1$.
- Because `d_old.data_seq = s - 1 < s`, $e$ deletes `(42, 'stale')` from $d_{\text{old}}$. Because `d_new.data_seq = s` is **not** strictly less than $s$, $e$ MUST NOT apply to $d_{\text{new}}$, preserving `(42, 'updated')`.
- Any engine evaluating `<=` instead of `<` for equality deletes suffers **phantom deletion** of `(42, 'updated')` (multiplicity $0$ vs $1$); conversely, any engine evaluating `<` instead of `<=` for same-snapshot position deletes misses same-commit positional deletions.

### A.3 Amortized Computational Complexity Comparison

Let $|T| = \sum_{d \in \mathcal{D}_t} |d|$ be total live rows across $|\mathcal{D}_t|$ data files, $|\Delta_t|$ be rows in newly added or invalidated files $\mathcal{I}_t$, and $|\mathcal{L}_{\text{risk}}|$ be rows in localized risk slices:
- **Un-localized Reference Execution (Arch B)**: $\Theta(|T|)$ per query / snapshot.
- **Cross-Engine Differential Matrix (Arch D, $K$ engines)**: $\Theta(K \cdot |T|)$ per query; zero ground truth on consensus bugs.
- **LakeGuard Hybrid Gate (Arch F)**:
  - **Snapshot Scan Gate (Tier 0A, valid `Ev_eng`)**: $O(|\text{manifests}| + \sum_{d \in \mathcal{I}^{\text{eng}}_t(E)} |d|)$ — sub-linear in unchanged history ($|\mathcal{I}^{\text{eng}}_t| \ll |\mathcal{D}_t|$ except on unpartitioned equality deletes or full-table schema rewrites); Tier 0B query verification accelerates $\mathcal{O}_{\text{ref}}$ via `Ev_ref` ($O(\sum_{d \in \mathcal{I}^{\text{phys}}_t} |d|)$ decoding) while still executing $E(Q, S_t)$.
  - **Localized Plan-Risk Verification (Tier 1)**: $O(|\text{plan}| + |\text{footers}| + \sum_{d \in \mathcal{L}_{\text{risk}}} |d|)$ — verifies exact $\mathcal{O}_{\text{ref}}$ output on $\mathcal{L}_{\text{risk}}$ (escalating to Tier 2 or emitting `INCONCLUSIVE` for any unverified residual $\mathcal{L}_{\text{files}} \setminus \mathcal{L}_{\text{risk}}$).
  - **Full Scoped Verification (Tier 2)**: $O(\sum_{d \in \mathcal{L}_{\text{files}}(Q, S_t)} |d| \log |\mathcal{L}_{\text{files}}|)$ via external canonical merge-sort, bounded strictly by $(M_{\max}, T_{\max})$ with fail-safe `INCONCLUSIVE` abstention.

---

## Appendix B: Empirical Architecture Gate Decision

Executed via isolated subprocesses (`python -m prototypes.benchmark --output-json research/prototype_gate_results.json`) on the pinned local Python `3.12.9` environment (`duckdb 2.0.1`, `polars 2.2.0`, `pyarrow 26.0.1`, `pyiceberg 0.12.0`, `deltalake 1.7.0`, `datafusion 55.0.0`, `parquity 0.2.2`), raw results recorded in `research/prototype_gate_results.json`.

### B.1 Quantitative Benchmark Summary

1. **Accuracy Suite (`F1..F10` failure cases, `C1..C5` valid controls):**

   | Prototype | Failure Detection (`TP/10`) | Detection Rate | Valid Controls (`FP/5`) | False Positive Rate | Suite Elapsed (ms) | Worker Peak RSS (MiB) |
   | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
   | **Parquity (`0.2.2` scan)** | `3/10` | `0.30` | `4/5` | `0.80` | `729.788` | `256.992` |
   | **Proto A (Stateless Matrix)** | `5/10` | `0.50` | `4/5` | `0.80` | `1369.527` | `253.312` |
   | **Proto B (Stateful $\mathcal{O}_{\text{ref}}$)** | `10/10` | `1.00` | `0/5` | `0.00` | `3490.924` | `257.312` |
   | **Proto C (Arch F Selective)** | `10/10` | `1.00` | `0/5` | `0.00` | `3279.334` | `251.402` |

   - `Parquity` missed 7 of 10 anomalies (`F1`, `F3`, `F6`, `F7`, `F8`, `F9`, `F10`) and raised 4 false positives on valid controls (`C2` row reordering, `C3`/`C4` Iceberg multi-append/delete, `C5` Delta restore) due to stateless single-file directory scans and lack of a stateful oracle.
   - `Proto A` missed 5 of 10 anomalies (`F1`, `F3`, `F7`, `F8`, `F9` — correlated engine agreement / oracle-only corruption) and raised 4 false positives (`C1..C4`).
   - `Proto B` and `Proto C` achieved `1.00` detection (`0` FN) and `0.00` false positive rate (`0` FP).

2. **20-Snapshot Partitioned Iceberg Scaling Benchmark (`19` appends of `500` rows + `1` localized position delete at `S_20`):**

   | Prototype | Total Elapsed (ms) | Files Scanned | Files Reused | Worker Peak RSS (MiB) |
   | :--- | :---: | :---: | :---: | :---: |
   | **Proto B (Full Re-Scan)** | `14482.964` | `209` | `0` | `273.801` |
   | **Proto C (Arch F Incremental)** | `3396.547` | `20` | `189` | `222.812` |
   | **Proto A (Stateless Final Dir)** | `1797.093` | N/A | N/A | `223.176` |
   | **Parquity (Stateless Final Dir)** | `97.746` | N/A | N/A | `171.637` |

   - After cold start (step 1: `115.70 ms`, `1` scanned, `0` reused vs Proto B `254.46 ms`, `1` scanned), `Proto C` maintained strictly lower per-step scan counts (`1` file/step vs `2..19`) and strictly lower per-step latency (`102.81..211.91 ms` on steps `2..19` vs `259.59..1195.94 ms` for Proto B; and `457.48 ms` with `1` scanned / `18` reused at localized position-delete step `20` vs `1302.25 ms` / `19` scanned for Proto B), yielding a **`4.26x` end-to-end speedup** and **`10.45x` scan reduction**.

### B.2 Gate Decision & Production Remediation Scope

Evaluating against all four M1 Gate acceptance conditions (`SPEC.md` §2.1(3)):
1. `detection_rate(Proto C) = 1.0 >= detection_rate(Proto B) = 1.0` — **PASS**
2. `false_positive_rate(Proto C) = 0.0` on valid controls `C1..C5` — **PASS**
3. 20-snapshot scaling achieves `total_files_reused = 189 > 0` and strictly lower per-step scan count and latency than `Proto B` on every step after cold start — **PASS**
4. Worker `process_peak_rss_mib` (`251.402 MiB` accuracy, `222.812 MiB` scaling) `< 512 MiB` — **PASS**

**GATE DECISION: ACCEPT ARCHITECTURE F.** Production implementation in `src/lakeguard/` proceeds under Architecture F while explicitly closing the three prototype shortcuts identified in `SPEC.md` §2.1(3):
1. Replace microsecond timestamp truncation and `Decimal.normalize()` in `prototypes/common.py` with exact arbitrary-range `(epoch_sec, nano_of_sec)` `ts_tz`, calendar `ts_ntz`, exact `(P, S, unscaled_int)` decimals, `BIT_STRICT` `-0.0` mode, and `MAP` null/duplicate-key validation (`lakeguard.core`).
2. Replace in-memory-only `ReferenceTableState` and single-predicate evaluation with storage-reconstructed Iceberg/Delta/Parquet decoding (pushdown disabled, raw Thrift metadata audit, Roaring64 DVs, equality/position delete binding) and a scoped relational AST evaluator (`lakeguard.oracle`).
3. Decouple `Ctx^phys_t(d)` (invariant under `RENAME`/`ADD COLUMN`), `Ev_ref`, `Ev_eng` (`SELECT *` only), and `Tier 0A/0B/1/2` soundness (`lakeguard.selective` & `lakeguard.guard`).
