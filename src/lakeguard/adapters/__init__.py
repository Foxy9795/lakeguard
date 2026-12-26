"""Real local engine adapters and capability registry."""

from lakeguard.adapters.base import (
    AdapterExecutionResult,
    EngineAdapter,
    EngineCapabilities,
    TableFormat,
    TableRef,
    UnsupportedASTError,
    UnsupportedFeatureError,
    classify_exception,
    normalize_tables_arg,
    resolve_table_ref,
    validate_ast_support,
)
from lakeguard.adapters.datafusion_adapter import DataFusionAdapter
from lakeguard.adapters.deltalake_adapter import DeltaLakeAdapter
from lakeguard.adapters.duckdb_adapter import DuckDBAdapter
from lakeguard.adapters.polars_adapter import PolarsAdapter
from lakeguard.adapters.pyarrow_adapter import PyArrowAdapter
from lakeguard.adapters.pyiceberg_adapter import PyIcebergAdapter
from lakeguard.adapters.sql_compiler import compile_expr_sql, compile_query_to_sql

ADAPTER_REGISTRY: dict[str, type[EngineAdapter]] = {
    "duckdb": DuckDBAdapter,
    "polars": PolarsAdapter,
    "pyarrow": PyArrowAdapter,
    "pyiceberg": PyIcebergAdapter,
    "deltalake": DeltaLakeAdapter,
    "datafusion": DataFusionAdapter,
}


def get_adapter(name: str, **kwargs) -> EngineAdapter:
    key = name.strip().lower()
    if key not in ADAPTER_REGISTRY:
        raise ValueError(f"Unknown engine adapter {name!r}; available: {sorted(ADAPTER_REGISTRY)}")
    return ADAPTER_REGISTRY[key](**kwargs)


__all__ = [
    "ADAPTER_REGISTRY",
    "AdapterExecutionResult",
    "DataFusionAdapter",
    "DeltaLakeAdapter",
    "DuckDBAdapter",
    "EngineAdapter",
    "EngineCapabilities",
    "PolarsAdapter",
    "PyArrowAdapter",
    "PyIcebergAdapter",
    "TableFormat",
    "TableRef",
    "UnsupportedASTError",
    "UnsupportedFeatureError",
    "classify_exception",
    "compile_expr_sql",
    "compile_query_to_sql",
    "get_adapter",
    "normalize_tables_arg",
    "resolve_table_ref",
    "validate_ast_support",
]
