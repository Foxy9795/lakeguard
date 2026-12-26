# LakeGuard Correctness Model & Semantic Specification

Every LakeGuard verification outputs an explicit four-valued verdict (`src/lakeguard/core/verdict.py`) accompanied by a `ScopeDescriptor` listing exact assumptions, format versions, and `NaNPolicy`.

## 1. Epistemic Verdicts (Fail-Closed Design)

| Verdict | Meaning | CLI Exit Code |
|---|---|---:|
| `VERIFIED WITHIN DECLARED SCOPE` | Exact typed multiset / ordered match against independent oracle under explicit scope | `0` |
| `INCORRECT` | Engine or metadata violated declared format/relational semantics (concrete witness returned) | `2` |
| `UNSUPPORTED` | SQL syntax, physical/logical type, delete kind, or table feature lies outside $\mathcal{F}_{\text{ref}}$ or engine support | `3` |
| `INCONCLUSIVE` | Engine timeout, memory cap, missing optional binary/extension, or transient I/O blocked exact proof | `3` |

Timeouts, exceptions, missing adapters, and unsupported types **never** collapse into `VERIFIED WITHIN DECLARED SCOPE`.

## 2. Declared Language Fragment $\mathcal{F}_{\text{ref}}$ & Type Domain $\mathcal{T}$

- **Relational operators** (`src/lakeguard/oracle/query_ast.py`): `ScanNode` (with projection), `FilterNode`, `ProjectNode`, `JoinNode` (`inner`, `left`, `right`, `full`, `semi`, `anti`, `cross`), `AggregateNode` (`COUNT`, `COUNT_COL`, `SUM`, `AVG`, `MIN`, `MAX`, `BOOL_AND`, `BOOL_OR` with `DISTINCT`), `DistinctNode`, `UnionAllNode`, `SortNode` (explicit `ASC`/`DESC` and `NULLS FIRST`/`LAST`), `LimitNode` (`LIMIT`/`OFFSET`).
- **Expressions**: `ColRef`, `Literal`, `BinaryOp` (`=`, `!=`, `<`, `<=`, `>`, `>=`, `AND`, `OR`, `+`, `-`, `*`, `/`), `UnaryOp` (`NOT`, `-`, `+`), `IsNull`, `IsNotNull`, `IsNan`, `IsNotNan`, `IsDistinctFrom`, `IsNotDistinctFrom`, `Coalesce`, `Cast`, `GetField`, `DateTrunc` (`year`, `month`, `day`, `hour`), `BucketExpr`.
- **Fail-closed exclusions** (`sql_parser.py` & adapters): `WITH` CTEs, `HAVING`, `WINDOW`/`OVER`, non-`ALL` `UNION`, `CASE WHEN`, `IN`, `BETWEEN`, `LIKE`/`ILIKE`, unknown SQL functions, unsigned 64-bit / interval / duration types raise `UnsupportedSQLSyntaxError` / `UnsupportedType` -> `UNSUPPORTED`.

## 3. Canonical Value Semantics

- **Floating Point (`NaNPolicy`)**:
  - `NaNPolicy.IEEE_754`: comparisons (`<, <=, =, >, >=`) against `NaN` yield `False`; `NaN != y` yields `True`. Canonical bag grouping unifies NaN bit patterns and treats `-0.0 == +0.0` in `RELATIONAL_SQL` mode. Division by `±0.0` yields signed `±inf` (or `NaN` for `0/0`).
  - `NaNPolicy.TOTAL_ORDER`: matches engines (DuckDB, Polars, DataFusion) where `finite < NaN` and `NaN == NaN` (`=`, `<=`, `>=` true). Ordering in `SortNode` preserves declared `NaNPolicy`.
- **Decimals**: Exact Python `Decimal` arithmetic preserving scale without IEEE float intermediate rounding.
- **Temporal & INT96**: Exact `ExactTimestampTZ` (`epoch_sec`, `nano_of_sec`, unit, tz), `ExactTimestampNTZ` (`year..nanosecond`, unit), and `ExactTime`. Parquet legacy `INT96` is decoded safely via combined microsecond + bounded-nanosecond fallback to avoid signed 64-bit wraparound outside `[1677-09-21, 2262-04-11]`.
- **Lakehouse Specifications**:
  - **Iceberg v1/v2/v3**: Field-ID resolution (never naive position/name fallback resurrecting dropped columns), per-snapshot `schema-id` lookup on explicit time travel vs `current-schema-id` on branch head reads, sequence-number delete filtering (`eq_seq > data_seq`; `pos_seq >= data_seq`), null-parent struct expansion on equality delete keys, and Puffin `deletion-vector-v1` Roaring64 position deletes.
  - **Delta Lake**: `_delta_log` action log replay, `columnMapping` (`id`/`name`/`none`), `delta.typeChanges` widening (`FLOAT->DOUBLE`, `INT->LONG`, `DATE->TIMESTAMP_NTZ`), inline Z85 Roaring64 & UUID deletion vectors, and Delta partition `""` -> SQL `NULL` normalization.
