# Project LakeGuard

**Semantic correctness verification, stateful table-history checking, and proof-guided runtime protection across modern lakehouse and SQL engines.**

LakeGuard detects, prevents, and produces minimal portable failure capsules for silently incorrect query and metadata results across **Parquet**, **Apache Iceberg (v1/v2/v3)**, and **Delta Lake** executed over **DuckDB**, **Polars**, **PyArrow**, **PyIceberg**, **DeltaLake (`delta-rs`)**, and **Apache DataFusion**.

## Key Capabilities

1. **Independent Pushdown-Free Reference Engine (`lakeguard.oracle`):** Decodes raw Parquet Thrift metadata & row groups without stats pruning or ColumnIndex skipping (including safe out-of-int64-ns `INT96` decoding), replays Iceberg v1/v2/v3 manifests/sequence-numbers/null-parent equality deletes/Puffin DVs, replays Delta `_delta_log` column-mapping/type-widening/DVs, and executes scoped $\mathcal{F}_{\text{ref}}$ queries using exact `Decimal`, `ExactTimestamp*`, and `NaNPolicy` (`IEEE_754` vs `TOTAL_ORDER`) semantics.
2. **Stateful Table-History Generator & Verifier (`lakeguard.history`):** Coverage-guided multi-step histories (`CREATE -> INSERT -> UPDATE -> DELETE -> COMPACT -> RENAME -> DROP & REUSE COLUMN NAME -> TYPE WIDENING -> PARTITION EVOLUTION -> ROLLBACK/RESTORE`) maintaining independent ground truth in `ReferenceTableState` with strict `SHA-256` `train`/`holdout` split isolation.
3. **Proof-Guided Selective Verification (`lakeguard.selective`):** Content-addressed immutable slice reuse (`Ev_ref` / `Ev_eng`) with SQLite persistence and collision-free external-sort `.lgms` verification (`strict_exact=True`), metadata/bounds partition localization, and query-plan risk triggers (`R_NAN_PUSHDOWN`, `R_INT96_TIMESTAMP`, `R_DELTA_TYPE_WIDENING`, `R_EQ_DELETES`, `R_DUPLICATE_COL_NAMES`, etc.).
4. **Runtime Guard & Minimized Failure Capsules (`lakeguard.guard`):** Protects analytical pipelines via selective pruning overrides, provably semantics-preserving IEEE-754 query rewrites, or pushdown-free fallback; shrinks failures via 1-minimal `ddmin` and exports self-contained SHA-256 capsules (`lakeguard replay`).

## Verified Results Summary

- **Real Documented Defects Reproduced:** **`18 / 18`** local upstream & control targets evaluated (`16` open upstream issues in `pyiceberg`, `pyarrow`, `deltalake`, `duckdb`, `duckdb-iceberg`, `duckdb-delta`, `polars`, `datafusion`, `1` closed historical eq-delete partial-delete check, `1` Iceberg null-parent eq-delete control), **`18 / 18` detected by LakeGuard**, with `10 / 10` portable capsules replaying with valid SHA-256 hashes. See [`BENCHMARKS.md`](./BENCHMARKS.md) and [`RESEARCH.md`](./RESEARCH.md).
- **Large-Scale Experimental Campaign:** **`1,000 / 1,000` coverage-guided materialized histories** (`600 train` / `400 holdout`, `0` materialization errors, `1,000 / 1,000` storage-oracle `VERIFIED WITHIN DECLARED SCOPE`), **`20,346` executed semantic verification cases** (`12,895` verified, `2,400` real Parquet `INT96` TZ divergences caught, `4,941` fail-closed unsupported, `110` DuckDB Delta DV fail-closed inconclusive), **`80 / 80` synthetic mutation variants caught** (`0` FN), peak RSS **`281.21 MiB`**, median verification latency **`8.20 ms`**.
- **Scaling Efficiency:** Cuts file-slice decodes on `50` sequential appends by **`25.5x`** (`1,275 -> 50`, `2.16x` wall-time speedup) and prunes `31/32` non-matching Parquet partitions (`96.9%` file reduction, `1.86x` faster).

## Quick Verification & Usage

```powershell
cd lakeguard
uv sync --locked

# Run all unit, integration, adversarial, UI, and prototype tests
uv run pytest -v

# CLI engine capability matrix & fail-closed query verification
uv run lakeguard capabilities --json
uv run lakeguard replay capsules/LG-053 --engine duckdb --json
uv run lakeguard replay capsules/LG-077 --engine datafusion --json

# Launch local inspection web UI
uv run lakeguard ui --port 8765
```

## Documentation Index

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Module layout, Architecture F flow, trust & security invariants
- [`RESEARCH.md`](./RESEARCH.md) — Phase 1–2 defect survey (`96` issues), architectural gate pivot, discoveries
- [`ALGORITHMS.md`](./ALGORITHMS.md) — Incremental context keys (`Ev_ref`/`Ev_eng`), Theorem 2 localization, `.lgms` runs, `ddmin`
- [`CORRECTNESS_MODEL.md`](./CORRECTNESS_MODEL.md) — $\mathcal{F}_{\text{ref}}$ scope, canonical semantics, `Verdict` rules
- [`COMPETITOR_COMPARISON.md`](./COMPETITOR_COMPARISON.md) — Comparison against 39 tools/papers & honest trade-offs
- [`BENCHMARKS.md`](./BENCHMARKS.md) — Full Phase 5, Phase 6, and Phase 7 experimental results
- [`KNOWN_LIMITATIONS.md`](./KNOWN_LIMITATIONS.md) — Explicit scope limits and non-guarantees
- [`ADOPTION_PLAN.md`](./ADOPTION_PLAN.md) — 20 ecosystem candidates, 5 deep integration studies, local demos
- [`AUDIT_GUIDE.md`](./AUDIT_GUIDE.md) — Step-by-step independent reproducibility guide
- [`REPRODUCIBILITY_MANIFEST.json`](./REPRODUCIBILITY_MANIFEST.json) — Machine-readable inventory of verified claims & commands
- [`LICENSE`](./LICENSE) — MIT License + upstream dependency attributions
