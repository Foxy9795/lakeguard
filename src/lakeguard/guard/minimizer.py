"""Property-preserving hierarchical failure minimizer (`ddmin` + causal slicing)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Any, Callable, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters.base import EngineAdapter, TableRef
from lakeguard.core.canonical import CanonicalMode
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.history.generator import (
    AddColumn,
    CompactFiles,
    CreateTable,
    DeleteDV,
    DeleteEquality,
    DeletePosition,
    DropColumn,
    GeneratedHistory,
    InsertBatch,
    RenameColumn,
    TableOp,
    UpdateRows,
    WidenType,
)
from lakeguard.history.runner import materialize_history
from lakeguard.oracle.query_ast import (
    AggregateNode,
    BinaryOp,
    ColRef,
    Expr,
    FilterNode,
    JoinNode,
    LimitNode,
    ProjectItem,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
    UnionAllNode,
    expr_referenced_columns,
    query_referenced_columns,
)
from lakeguard.selective.risk_guard import SelectiveVerificationSummary, verify_query_selective


@dataclass(frozen=True, slots=True)
class MinimizationStats:
    before_files: int
    after_files: int
    before_rows: int
    after_rows: int
    before_cols: int
    after_cols: int
    before_ops: int
    after_ops: int
    tests_executed: int

    @property
    def row_reduction_ratio(self) -> float:
        return 1.0 - (self.after_rows / self.before_rows) if self.before_rows > 0 else 0.0


@dataclass(frozen=True, slots=True)
class MinimizationResult:
    reproduced: bool
    minimized_table_path: Path
    minimized_query: QueryNode
    minimized_history: GeneratedHistory | None
    witness: dict[str, Any] | None
    detail: str
    stats: MinimizationStats


def _ddmin(items: list[Any], predicate: Callable[[list[Any]], bool]) -> list[Any]:
    """Zeller & Hildebrandt 1-minimal delta debugging over sequence `items`."""
    if len(items) <= 1:
        return items
    n = 2
    cur = list(items)
    while len(cur) >= 2:
        chunk_size = max(1, len(cur) // n)
        reduced = False
        for start in range(0, len(cur), chunk_size):
            comp = cur[:start] + cur[start + chunk_size :]
            if comp and predicate(comp):
                cur = comp
                n = max(2, n - 1)
                reduced = True
                break
        if not reduced:
            if n >= len(cur):
                break
            n = min(len(cur), n * 2)
    return cur


def _split_conjuncts(expr: Expr) -> list[Expr]:
    if isinstance(expr, BinaryOp) and expr.op == "AND":
        return _split_conjuncts(expr.left) + _split_conjuncts(expr.right)
    return [expr]


def _join_conjuncts(exprs: list[Expr]) -> Expr:
    cur = exprs[0]
    for e in exprs[1:]:
        cur = BinaryOp("AND", cur, e)
    return cur


def _simplify_query_ast(
    query: QueryNode,
    fails_fn: Callable[[QueryNode], bool],
) -> QueryNode:
    """Greedily drop outer wrappers and Filter conjuncts while preserving the failure."""
    cur = query
    # Unwrap outer SortNode / ProjectNode / LimitNode if failure persists without them
    if isinstance(cur, LimitNode) and fails_fn(cur.child):
        cur = cur.child
    if isinstance(cur, SortNode) and fails_fn(cur.child):
        cur = cur.child
    if isinstance(cur, ProjectNode):
        if fails_fn(cur.child):
            cur = cur.child
        elif len(cur.items) > 1:
            kept_items = _ddmin(list(cur.items), lambda its: fails_fn(ProjectNode(child=cur.child, items=tuple(its))))
            cur = ProjectNode(child=cur.child, items=tuple(kept_items))

    if isinstance(cur, FilterNode):
        if fails_fn(cur.child):
            cur = cur.child
        else:
            conjs = _split_conjuncts(cur.predicate)
            if len(conjs) > 1:
                min_conjs = _ddmin(conjs, lambda cs: fails_fn(FilterNode(child=cur.child, predicate=_join_conjuncts(cs))))
                cur = FilterNode(child=cur.child, predicate=_join_conjuncts(min_conjs))
    return cur


def _is_same_failure(
    summary: SelectiveVerificationSummary,
    target_witness_kind: str | None,
) -> bool:
    if summary.report.verdict is not Verdict.INCORRECT:
        return False
    if target_witness_kind is None:
        return True
    w = summary.report.witness or {}
    return w.get("kind") == target_witness_kind


def minimize_parquet_failure(
    table_path: Path,
    query: QueryNode,
    adapter: EngineAdapter,
    out_dir: Path,
    *,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
    nan_policy: NaNPolicy | None = None,
) -> MinimizationResult:
    """Shrink a Parquet failure cleanly over files -> rows -> columns -> query AST."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_min_work"
    final_dir = out_dir / "table"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)

    src_p = table_path.resolve()
    orig_files = sorted(src_p.rglob("*.parquet")) if src_p.is_dir() else [src_p]
    before_rows = sum(pq.read_metadata(f).num_rows for f in orig_files)
    before_cols = len(pq.read_schema(orig_files[0])) if orig_files else 0
    tests_run = 0

    def _run_check(cand_path: Path, cand_q: QueryNode, target_kind: str | None) -> tuple[bool, SelectiveVerificationSummary]:
        nonlocal tests_run
        tests_run += 1
        res = verify_query_selective(
            cand_q,
            TableRef(format="parquet", location=str(cand_path)),
            [adapter],
            nan_policy=nan_policy,
            canonical_mode=canonical_mode,
        )
        return _is_same_failure(res, target_kind), res

    ok0, res0 = _run_check(src_p, query, None)
    if not ok0:
        return MinimizationResult(
            reproduced=False,
            minimized_table_path=src_p,
            minimized_query=query,
            minimized_history=None,
            witness=res0.report.witness,
            detail=f"Failure did not reproduce on baseline ({res0.report.verdict.value}: {res0.report.detail})",
            stats=MinimizationStats(len(orig_files), len(orig_files), before_rows, before_rows, before_cols, before_cols, 1, 1, tests_run),
        )

    target_kind = (res0.report.witness or {}).get("kind")
    best_witness = res0.report.witness
    best_detail = res0.report.detail

    # Stage 1: ddmin over files
    if len(orig_files) > 1:
        def _files_fail(sub_files: list[Path]) -> bool:
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir(parents=True, exist_ok=True)
            for idx, f in enumerate(sub_files):
                shutil.copy2(f, work_dir / f"part_{idx:04d}.parquet")
            ok, r = _run_check(work_dir, query, target_kind)
            return ok

        kept_files = _ddmin(orig_files, _files_fail)
    else:
        kept_files = list(orig_files)

    # Copy kept_files cleanly to final_dir before shrinking rows/columns
    staged_files: list[Path] = []
    for idx, f in enumerate(kept_files):
        dst = final_dir / f.name
        shutil.copy2(f, dst)
        staged_files.append(dst)

    # Stage 2: shrink query AST
    cur_query = _simplify_query_ast(query, lambda cq: _run_check(final_dir, cq, target_kind)[0])

    # Stage 3: shrink columns (project down to expression-essential columns when wildcard ScanNode allows it)
    def _collect_all_expr_cols(qn: QueryNode) -> set[str]:
        cols: set[str] = set()
        if isinstance(qn, ScanNode) and qn.columns:
            cols.update(qn.columns)
        elif isinstance(qn, FilterNode):
            cols |= _collect_all_expr_cols(qn.child) | expr_referenced_columns(qn.predicate)
        elif isinstance(qn, ProjectNode):
            cols |= _collect_all_expr_cols(qn.child)
            for it in qn.items:
                cols |= expr_referenced_columns(it.expr)
        elif isinstance(qn, AggregateNode):
            cols |= _collect_all_expr_cols(qn.child)
            for g in qn.group_by:
                cols |= expr_referenced_columns(g)
            for a in qn.aggregations:
                if a.expr is not None:
                    cols |= expr_referenced_columns(a.expr)
        elif isinstance(qn, SortNode):
            cols |= _collect_all_expr_cols(qn.child)
            for ob in qn.order_by:
                cols |= expr_referenced_columns(ob.expr)
        elif isinstance(qn, (LimitNode,)):
            cols |= _collect_all_expr_cols(qn.child)
        elif isinstance(qn, (JoinNode, UnionAllNode)):
            cols |= _collect_all_expr_cols(qn.left) | _collect_all_expr_cols(qn.right)
        return cols

    first_sch = pq.read_schema(staged_files[0])
    if len(first_sch.names) > 1:
        essential = _collect_all_expr_cols(cur_query)
        cand_col_sets: list[list[str]] = []
        if essential and all(c in first_sch.names for c in essential) and len(essential) < len(first_sch.names):
            cand_col_sets.append([n for n in first_sch.names if n in essential])
        # Also try ddmin across individual columns if essential subset didn't work
        def _cols_work(keep_names: list[str]) -> bool:
            if not essential.issubset(set(keep_names)):
                return False
            cand_dir = work_dir / "col_prune"
            if cand_dir.exists():
                shutil.rmtree(cand_dir)
            cand_dir.mkdir(parents=True, exist_ok=True)
            for sf in staged_files:
                tbl = pq.read_table(sf)
                pq.write_table(tbl.select(keep_names), cand_dir / sf.name)
            return _run_check(cand_dir, cur_query, target_kind)[0]

        kept_cols = None
        for cs in cand_col_sets:
            if _cols_work(cs):
                kept_cols = cs
                break
        if kept_cols is None:
            min_cs = _ddmin(list(first_sch.names), _cols_work)
            if len(min_cs) < len(first_sch.names):
                kept_cols = min_cs
        if kept_cols is not None:
            for sf in staged_files:
                tbl = pq.read_table(sf)
                pq.write_table(tbl.select(kept_cols), sf)

    # Stage 4: shrink rows in each remaining staged file via ddmin over row indices
    for sf in staged_files:
        orig_tbl = pq.read_table(sf)
        n = orig_tbl.num_rows
        if n <= 1:
            continue

        def _rows_fail(kept_indices: list[int], target_file: Path = sf, full_t: pa.Table = orig_tbl) -> bool:
            cand_tbl = full_t.take(kept_indices)
            # Write cleanly back to temp backup/replace
            tmp_bak = work_dir / f"{target_file.name}.bak"
            work_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target_file, tmp_bak)
            try:
                pq.write_table(cand_tbl, target_file)
                ok, r = _run_check(final_dir, cur_query, target_kind)
                return ok
            finally:
                if not ok:
                    pass

        # Safe ddmin using staging backup outside final_dir
        orig_bytes = sf.read_bytes()

        def _safe_rows_fail(kept_indices: list[int]) -> bool:
            cand_tbl = orig_tbl.take(kept_indices)
            pq.write_table(cand_tbl, sf)
            ok, r = _run_check(final_dir, cur_query, target_kind)
            if ok:
                nonlocal best_witness, best_detail
                best_witness = r.report.witness
                best_detail = r.report.detail
            return ok

        min_indices = _ddmin(list(range(n)), _safe_rows_fail)
        # Re-materialize exact minimized table onto `sf`
        if len(min_indices) < n:
            pq.write_table(orig_tbl.take(min_indices), sf)
        else:
            sf.write_bytes(orig_bytes)

    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    after_rows = sum(pq.read_metadata(f).num_rows for f in staged_files)
    after_cols = len(pq.read_schema(staged_files[0])) if staged_files else 0
    return MinimizationResult(
        reproduced=True,
        minimized_table_path=final_dir,
        minimized_query=cur_query,
        minimized_history=None,
        witness=best_witness,
        detail=best_detail,
        stats=MinimizationStats(
            before_files=len(orig_files),
            after_files=len(staged_files),
            before_rows=before_rows,
            after_rows=after_rows,
            before_cols=before_cols,
            after_cols=after_cols,
            before_ops=1,
            after_ops=1,
            tests_executed=tests_run,
        ),
    )


def _ops_are_causally_valid(ops: list[TableOp]) -> bool:
    """Fast local schema/tag sanity validator ensuring minimized op subsets can materialize cleanly."""
    if not ops or not isinstance(ops[0], CreateTable):
        return False
    col_names = {c.name for c in ops[0].columns}
    tags: set[str] = set()
    for op in ops[1:]:
        if isinstance(op, InsertBatch):
            tags.add(op.file_tag)
        elif isinstance(op, RenameColumn):
            if op.old_name not in col_names or op.new_name in col_names:
                return False
            col_names.remove(op.old_name)
            col_names.add(op.new_name)
        elif isinstance(op, DropColumn):
            if op.name not in col_names:
                return False
            col_names.remove(op.name)
        elif isinstance(op, AddColumn):
            if op.name in col_names:
                return False
            col_names.add(op.name)
        elif isinstance(op, WidenType):
            if op.name not in col_names:
                return False
        elif isinstance(op, DeletePosition):
            if any(t not in tags for t, _ in op.targets):
                return False
            if op.same_seq_file_tag:
                tags.add(op.same_seq_file_tag)
        elif isinstance(op, DeleteEquality):
            if any(c not in col_names for c in op.equality_col_names):
                return False
            if op.same_seq_file_tag:
                tags.add(op.same_seq_file_tag)
        elif isinstance(op, DeleteDV):
            if op.file_tag not in tags:
                return False
    return True


def minimize_history_failure(
    history: GeneratedHistory,
    query: QueryNode,
    adapter: EngineAdapter,
    out_dir: Path,
    *,
    canonical_mode: CanonicalMode = CanonicalMode.RELATIONAL_SQL,
    nan_policy: NaNPolicy | None = None,
) -> MinimizationResult:
    """Shrink a stateful `GeneratedHistory` over operation steps, rows, and query AST."""
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_hist_work"
    final_dir = out_dir / "table"
    tests_run = 0

    def _eval_hist(ops: list[TableOp], cand_q: QueryNode, target_kind: str | None, dst: Path) -> tuple[bool, SelectiveVerificationSummary | None]:
        nonlocal tests_run
        if not _ops_are_valid(ops):
            return False, None
        tests_run += 1
        cand_h = GeneratedHistory(
            seed=history.seed,
            split=history.split,
            table_format=history.table_format,
            operations=tuple(ops),
            time_travel_queries=(),
        )
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        try:
            mat = materialize_history(cand_h, dst)
        except Exception:
            return False, None
        try:
            fmt = "iceberg" if history.table_format.startswith("iceberg") else history.table_format
            loc = str(mat.metadata_location if mat.metadata_location and fmt == "iceberg" else mat.table_root)
            res = verify_query_selective(
                cand_q,
                TableRef(format=fmt, location=loc),  # type: ignore[arg-type]
                [adapter],
                nan_policy=nan_policy,
                canonical_mode=canonical_mode,
            )
            return _is_same_failure(res, target_kind), res
        finally:
            mat.close()

    def _ops_are_valid(ops: list[TableOp]) -> bool:
        return _ops_are_causally_valid(ops)

    orig_ops = list(history.operations)
    ok0, res0 = _eval_hist(orig_ops, query, None, work_dir / "base")
    before_rows = sum(len(op.rows) for op in orig_ops if isinstance(op, InsertBatch))
    before_cols = len(orig_ops[0].columns) if isinstance(orig_ops[0], CreateTable) else 0
    if not ok0 or res0 is None:
        return MinimizationResult(
            reproduced=False,
            minimized_table_path=work_dir / "base",
            minimized_query=query,
            minimized_history=history,
            witness=res0.report.witness if res0 else None,
            detail="Baseline history failure did not reproduce",
            stats=MinimizationStats(0, 0, before_rows, before_rows, before_cols, before_cols, len(orig_ops), len(orig_ops), tests_run),
        )

    target_kind = (res0.report.witness or {}).get("kind")
    best_witness = res0.report.witness
    best_detail = res0.report.detail

    tail_ops = orig_ops[1:]
    min_tail = _ddmin(
        tail_ops,
        lambda sub: _eval_hist([orig_ops[0], *sub], query, target_kind, work_dir / "step")[0],
    )
    min_ops: list[TableOp] = [orig_ops[0], *min_tail]

    # Simplify query AST against minimized op sequence
    cur_query = _simplify_query_ast(
        query,
        lambda cq: _eval_hist(min_ops, cq, target_kind, work_dir / "qtest")[0],
    )

    # Shrink rows inside remaining InsertBatch steps
    for idx, op in enumerate(list(min_ops)):
        if isinstance(op, InsertBatch) and len(op.rows) > 1:
            def _try_batch_rows(row_idxs: list[int], op_i: int = idx, orig_b: InsertBatch = op) -> bool:
                cand_rows = tuple(orig_b.rows[i] for i in row_idxs)
                cand_op = InsertBatch(
                    rows=cand_rows,
                    file_tag=orig_b.file_tag,
                    include_edge_values=orig_b.include_edge_values,
                    use_int96_timestamps=orig_b.use_int96_timestamps,
                    partition=orig_b.partition,
                )
                trial = [*min_ops[:op_i], cand_op, *min_ops[op_i + 1 :]]
                ok, r = _eval_hist(trial, cur_query, target_kind, work_dir / "rowtest")
                if ok and r is not None:
                    nonlocal best_witness, best_detail
                    best_witness = r.report.witness
                    best_detail = r.report.detail
                return ok

            kept_idxs = _ddmin(list(range(len(op.rows))), _try_batch_rows)
            if len(kept_idxs) < len(op.rows):
                min_ops[idx] = InsertBatch(
                    rows=tuple(op.rows[i] for i in kept_idxs),
                    file_tag=op.file_tag,
                    include_edge_values=op.include_edge_values,
                    use_int96_timestamps=op.use_int96_timestamps,
                    partition=op.partition,
                )

    # Materialize clean final artifact into final_dir
    ok_final, r_final = _eval_hist(min_ops, cur_query, target_kind, final_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)

    final_hist = GeneratedHistory(
        seed=history.seed,
        split=history.split,
        table_format=history.table_format,
        operations=tuple(min_ops),
        time_travel_queries=(),
    )
    after_rows = sum(len(op.rows) for op in min_ops if isinstance(op, InsertBatch))
    return MinimizationResult(
        reproduced=ok_final,
        minimized_table_path=final_dir,
        minimized_query=cur_query,
        minimized_history=final_hist,
        witness=(r_final.report.witness if r_final else best_witness),
        detail=(r_final.report.detail if r_final else best_detail),
        stats=MinimizationStats(
            before_files=0,
            after_files=0,
            before_rows=before_rows,
            after_rows=after_rows,
            before_cols=before_cols,
            after_cols=before_cols,
            before_ops=len(orig_ops),
            after_ops=len(min_ops),
            tests_executed=tests_run,
        ),
    )
