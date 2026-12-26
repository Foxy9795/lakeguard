"""Runtime semantic protection, hierarchical failure minimization, and failure capsules."""

from lakeguard.guard.capsule import (
    CapsuleReplayResult,
    deserialize_query_ast,
    export_failure_capsule,
    replay_failure_capsule,
)
from lakeguard.guard.minimizer import (
    MinimizationResult,
    MinimizationStats,
    minimize_history_failure,
    minimize_parquet_failure,
)
from lakeguard.guard.runtime_guard import (
    GuardMode,
    ProtectedExecutionResult,
    ProtectionPlan,
    RuntimeGuard,
    inspect_protection_plan,
    rewrite_query_safely,
)

__all__ = [
    "CapsuleReplayResult",
    "GuardMode",
    "MinimizationResult",
    "MinimizationStats",
    "ProtectedExecutionResult",
    "ProtectionPlan",
    "RuntimeGuard",
    "deserialize_query_ast",
    "export_failure_capsule",
    "inspect_protection_plan",
    "minimize_history_failure",
    "minimize_parquet_failure",
    "replay_failure_capsule",
    "rewrite_query_safely",
]
