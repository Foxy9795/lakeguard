"""LakeGuard selective incremental verification and metadata/plan risk guard."""

from lakeguard.selective.evidence_store import (
    EngineSliceEvidence,
    IncrementalEvidenceStore,
    ReferenceSliceEvidence,
    build_reference_slice_evidence,
    compose_evidence_into_multiset,
    compute_additive_expected_hash,
)
from lakeguard.selective.invalidation import (
    EngineContext,
    PhysicalFileContext,
    SnapshotDiff,
    build_delta_physical_contexts,
    build_engine_context,
    build_iceberg_physical_contexts,
    build_parquet_physical_context,
    compute_snapshot_diff,
    serialize_query_ast,
    sha256_file,
    sha256_json,
)
from lakeguard.selective.localization import LocalizationDecision, localize_candidate_files
from lakeguard.selective.risk_guard import (
    RiskFinding,
    SelectiveVerificationSummary,
    analyze_risks,
    verify_query_selective,
)

__all__ = [
    "EngineContext",
    "EngineSliceEvidence",
    "IncrementalEvidenceStore",
    "LocalizationDecision",
    "PhysicalFileContext",
    "ReferenceSliceEvidence",
    "RiskFinding",
    "SelectiveVerificationSummary",
    "SnapshotDiff",
    "analyze_risks",
    "build_delta_physical_contexts",
    "build_engine_context",
    "build_iceberg_physical_contexts",
    "build_parquet_physical_context",
    "build_reference_slice_evidence",
    "compose_evidence_into_multiset",
    "compute_additive_expected_hash",
    "compute_snapshot_diff",
    "localize_candidate_files",
    "serialize_query_ast",
    "sha256_file",
    "sha256_json",
    "verify_query_selective",
]
