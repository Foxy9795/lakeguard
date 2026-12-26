"""Real Delta Lake (`deltalake` / delta-rs) adapter supporting Delta transaction logs and time travel."""

from __future__ import annotations

from typing import Any, Mapping

import deltalake
from deltalake import DeltaTable
import pyarrow as pa
import pyarrow.dataset as pds

from lakeguard.adapters.base import EngineAdapter, EngineCapabilities, TableRef, UnsupportedFeatureError
from lakeguard.adapters.pyarrow_adapter import _compile_pa_expr, _eval_pa_project_expr
from lakeguard.core.verdict import NaNPolicy
from lakeguard.oracle.query_ast import (
    ColRef,
    FilterNode,
    LimitNode,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
)


class DeltaLakeAdapter(EngineAdapter):
    """Executes relational ASTs against Delta tables via native `deltalake` (`delta-rs`)."""

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_name="deltalake",
            engine_version=deltalake.__version__,
            supported_formats=frozenset({"delta"}),
            supported_nodes=frozenset({"ScanNode", "FilterNode", "ProjectNode", "SortNode", "LimitNode"}),
            supported_exprs=frozenset({"ColRef", "Literal", "BinaryOp", "UnaryOp", "IsNull", "IsNotNull", "IsNan", "IsNotNan"}),
            supports_explain=False,
            supports_time_travel=True,
            nan_policy=NaNPolicy.IEEE_754,
            notes="delta-rs native DeltaTable reader + PyArrow dataset filtering/sorting",
        )

    def _run_node(self, node: QueryNode, tables: Mapping[str, TableRef]) -> tuple[pa.Table, str]:
        if isinstance(node, ScanNode):
            tref = tables[node.table_name]
            lp = tref.local_path().resolve()
            dt = DeltaTable(str(lp), version=tref.version) if tref.version is not None else DeltaTable(str(lp))
            cols = list(node.columns) if node.columns is not None else None
            return (
                dt.to_pyarrow_table(columns=cols, engine="datafusion"),
                f"DeltaTable({lp.name}, version={tref.version}).to_pyarrow_table(columns={cols}, engine='datafusion')",
            )

        if isinstance(node, FilterNode) and isinstance(node.child, ScanNode):
            tref = tables[node.child.table_name]
            lp = tref.local_path().resolve()
            dt = DeltaTable(str(lp), version=tref.version) if tref.version is not None else DeltaTable(str(lp))
            cols = list(node.child.columns) if node.child.columns is not None else None
            tbl_full = dt.to_pyarrow_table(columns=cols, engine="datafusion")
            filt = _compile_pa_expr(node.predicate)
            return pds.dataset(tbl_full).to_table(filter=filt), f"DeltaTable({lp.name}, version={tref.version}, engine='datafusion') -> filter({filt})"

        if isinstance(node, FilterNode):
            tbl, desc = self._run_node(node.child, tables)
            filt = _compile_pa_expr(node.predicate)
            return pds.dataset(tbl).to_table(filter=filt), f"{desc} -> filter({filt})"

        if isinstance(node, ProjectNode):
            tbl, desc = self._run_node(node.child, tables)
            arrays = [_eval_pa_project_expr(it.expr, tbl) for it in node.items]
            names = [it.alias for it in node.items]
            return pa.Table.from_arrays(arrays, names=names), f"{desc} -> project({names})"

        if isinstance(node, SortNode):
            tbl, desc = self._run_node(node.child, tables)
            sort_keys = []
            for ob in node.order_by:
                if not isinstance(ob.expr, ColRef):
                    raise UnsupportedFeatureError("DeltaLake SortNode supports ColRef sort keys only")
                nf = ob.nulls_first if ob.nulls_first is not None else (not ob.ascending)
                sort_keys.append(
                    (ob.expr.name, "ascending" if ob.ascending else "descending", "at_start" if nf else "at_end")
                )
            return tbl.sort_by(sort_keys), f"{desc} -> sort_by({sort_keys})"

        if isinstance(node, LimitNode):
            tbl, desc = self._run_node(node.child, tables)
            return tbl.slice(node.offset, node.limit), f"{desc} -> slice({node.offset}, {node.limit})"

        raise UnsupportedFeatureError(f"Unsupported DeltaLake AST node: {type(node).__name__}")

    def _execute_impl(
        self,
        query: QueryNode,
        tables: Mapping[str, TableRef],
        *,
        timeout_s: float | None,
        max_memory_mib: float | None,
        capture_plan: bool,
    ) -> tuple[pa.Table, str | None, str | None]:
        tbl, desc = self._run_node(query, tables)
        return tbl, desc, desc
