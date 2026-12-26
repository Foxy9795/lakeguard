# LakeGuard Algorithms & Mathematical Guarantees

LakeGuard replaces brute-force $O(N \cdot |S|)$ full re-execution across table snapshots with **Proof-Guided Selective Verification** and **Incremental Evidence Reuse**. Each claim below explicitly separates formally established invariants, guarantees conditional on stated cryptographic/engine assumptions, and empirical heuristics.

## 1. Content-Addressed Context Keys (`Ev_ref` & `Ev_eng`)

For an immutable physical data file $d$ read under table logical schema $S$, metadata bindings $B$, and active deletion files $\Delta_d$, the physical reference context is defined in `src/lakeguard/selective/invalidation.py` as:
$$
\text{Ctx}^{\text{phys}}_t(d) = \text{SHA-256}\big(\text{path\_hash}(d),\; \text{bytes}(d),\; \text{sha256}(d),\; \text{fid\_sig}(S),\; \text{bindings}(B),\; \text{deletes}(\Delta_d),\; \text{canon\_mode}\big)
$$
When `strict_exact=False`, each slice stores its canonical multiset digest (`additive_bag_hash`), total row count, and SHA-256 integrity metadata. Under `strict_exact=True`, LakeGuard writes zero-hash binary external-sort run streams (`LGMS1` format, `src/lakeguard/core/multiset.py`) merged cleanly via $k$-way merge during composition without hashing row values in the equivalence check.

**Engine Execution Context (`Ev_eng`)**:
$$
\text{Ctx}^{\text{eng}}_t(S, E, Q) = \text{SHA-256}\big(E_{\text{name}},\; E_{\text{version}},\; \text{fmt}_{\text{version}},\; S,\; \text{AST}(Q),\; \text{nan\_policy},\; \{\text{Ctx}^{\text{phys}}_t(d)\}_{d}\big)
$$
Tier 0A (`Ev_eng`) cache hits are **prohibited** whenever:
1. Any HIGH/CRITICAL metadata or plan risk rule ($R_*$) fires (`max_risk_tier > 0`).
2. `strict_exact=True` is requested (`allow_tier0_eng_cache` is overridden).
3. Any underlying file SHA-256 or byte size changed (fail-closed cache invalidation).

## 2. Additive Multiset Slice Composition (`Tier 0B`)

For full-table queries (`is_full_table_scan(query)` and single table input, where row order is unconstrained unless `SortNode` is present), physical multiset equivalence decomposes additively over disjoint immutable file slices $d_1, \dots, d_m$ when deletion files $\Delta_{d_i}$ are bound per slice:
$$
\mathcal{M}(T) = \biguplus_{i=1}^m \mathcal{M}\big(\text{decode}(d_i, \Delta_{d_i}, S)\big)
$$
Across $N$ sequential append commits each adding one slice of size $c$, verifying all $N$ commits drops from $O(N^2)$ file decodes in naive re-verification to $O(N)$ decodes ($1$ new decode + $k-1$ slice reuses per commit). **Important assumption/limitation**: File-level reuse caches physical file bytes/hashes (`Ctx^phys_t`), assuming SHA-256 second-preimage resistance on file contents unless `strict_exact=True` runs exact run merging.

## 3. Metadata-Directed Conservative Localization (Theorem 2)

For `FilterNode(ScanNode(...), pred)`, `localize_candidate_files` (`src/lakeguard/selective/localization.py`) computes per-file provable non-satisfaction using Parquet row-group bounds and Iceberg partition values ONLY when safety side-conditions hold:
1. For every float column touched by `pred`: statistics MUST guarantee zero NaNs (`nan_count == 0` in all row groups or Iceberg `nan_value_counts[fid] == 0`), OR all files are conservatively retained (`R_NAN_PUSHDOWN`).
2. For every binary/string column touched by `pred`: Parquet Thrift `ColumnOrder` and `is_min_value_exact` / `is_max_value_exact` MUST confirm exact bounds (`R_INEXACT_BOUNDS` otherwise retains files).
3. For null-sensitive predicates (`IS NULL`, `IS NOT NULL`, `!=`, `IS DISTINCT FROM`): `null_count` must be explicitly recorded (`R_NULL_COUNT_OMIT` otherwise retains files).
4. Aggregate queries (`SUM`, `AVG`, `MIN`, `MAX`, `COUNT`) over empty pruned sets keep an empty-schema boundary guard so empty-table behavior (`COUNT=0`, `SUM=NULL`) is verified directly against engines (`R_EMPTY_RELATION_AGG`).

## 4. Risk-Rule Directed Protection (`RuntimeGuard`)

Static & dynamic risk triggers (`analyze_risks`):
- `R_NAN_PUSHDOWN`, `R_NULL_COUNT_OMIT`, `R_INEXACT_BOUNDS`, `R_NON_TIGHT_BOUNDS`: in `protect` mode, disables unsafe stats pruning on supported adapters (`disable_stats_pruning=True` in DuckDB, `parquet_pruning=False` in DataFusion) AND applies a provably semantics-preserving AST rewrite ONLY when `nan_policy == IEEE_754` (`p(x)` on Float becomes `p(x) AND NOT ISNAN(x)`). Never applied under `TOTAL_ORDER`.
- `R_INT96_TIMESTAMP`, `R_DELTA_TYPE_WIDENING`, `R_DUPLICATE_COL_NAMES`, `R_EQ_DELETES`, `R_DELETE_BINDING`, `R_SCHEMA_EVOL`: requires independent verification (`VERIFY_FULL`) and rejects engines missing required delete semantics (`REJECT_UNSUPPORTED`) or serves pushdown-free reference results when `allow_reference_fallback=True`.

## 5. 1-Minimal Reproducer Minimization (`ddmin`)

`minimize_parquet_failure` shrinks failing Parquet captures greedily across four ordered dimensions while verifying BOTH `Verdict.INCORRECT` and invariant failure witness kind (`witness['kind'] == target_kind`):
$$\text{Files} \;\longrightarrow\; \text{Rows} \;\longrightarrow\; \text{Columns} \;\longrightarrow\; \text{Query AST conjuncts/wrappers}$$
Standard delta debugging (`ddmin`) guarantees 1-minimality relative to the invariant predicate in $O(k \log n)$ test evaluations per stage (`caps` bounded on Windows).
