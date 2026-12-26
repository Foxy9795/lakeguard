"""4-valued epistemic verdict lattice, scope descriptors, and execution reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Sequence


class Verdict(StrEnum):
    """Formal 4-valued epistemic verification verdict taxonomy."""

    VERIFIED_WITHIN_SCOPE = "VERIFIED WITHIN DECLARED SCOPE"
    INCORRECT = "INCORRECT"
    UNSUPPORTED = "UNSUPPORTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class NaNPolicy(StrEnum):
    """Declared floating-point NaN comparison policy."""

    IEEE_754 = "IEEE_754"
    TOTAL_ORDER = "TOTAL_ORDER"


_VERDICT_PRECEDENCE: dict[Verdict, int] = {
    Verdict.INCORRECT: 3,
    Verdict.UNSUPPORTED: 2,
    Verdict.INCONCLUSIVE: 1,
    Verdict.VERIFIED_WITHIN_SCOPE: 0,
}


def aggregate_verdicts(verdicts: Sequence[Verdict]) -> Verdict:
    """Combine verdicts conservatively under INCORRECT > UNSUPPORTED > INCONCLUSIVE > VERIFIED.

    An empty sequence returns INCONCLUSIVE (zero false-pass invariant).
    """
    if not verdicts:
        return Verdict.INCONCLUSIVE
    return max(verdicts, key=lambda v: _VERDICT_PRECEDENCE[v])


@dataclass(frozen=True, slots=True)
class ScopeDescriptor:
    """Declared verification scope S for an epistemic report."""

    format_name: str = "unknown"
    format_version: str | int = "unknown"
    snapshot_id: int | str | None = None
    sql_fragment: str = "F_ref"
    nan_policy: NaNPolicy = NaNPolicy.IEEE_754
    canonical_mode: str = "RELATIONAL_SQL"
    evaluated_files: tuple[str, ...] = ()
    total_files: int = 0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExecutionMetrics:
    """Resource and execution telemetry captured during verification."""

    elapsed_ms: float = 0.0
    python_peak_kib: float = 0.0
    process_peak_rss_mib: float = 0.0
    rows_compared: int = 0
    files_scanned: int = 0
    files_reused: int = 0


@dataclass(frozen=True, slots=True)
class EpistemicReport:
    """Complete epistemic verification report (verdict, scope, assumptions, witness, metrics)."""

    verdict: Verdict
    scope: ScopeDescriptor
    assumptions: tuple[str, ...] = ()
    witness: dict[str, Any] | None = None
    detail: str = ""
    metrics: ExecutionMetrics = field(default_factory=ExecutionMetrics)

    def is_verified(self) -> bool:
        return self.verdict is Verdict.VERIFIED_WITHIN_SCOPE
