"""Dual-layer incremental verification evidence store (Ev_ref + Ev_eng + strict_exact)."""

from __future__ import annotations

from collections import Counter
import hashlib
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import struct
import time
from typing import Any

from lakeguard.core.canonical import CanonicalMode, canonicalize_row
from lakeguard.core.multiset import TypedMultiset, _iter_run_file, _write_run_file
from lakeguard.core.types import SchemaSpec
from lakeguard.core.verdict import Verdict


@dataclass(frozen=True, slots=True)
class ReferenceSliceEvidence:
    """Cached canonical reference evidence for a single physical file slice (`Ctx^phys_t(d)`)."""

    ctx_phys_key: str
    file_path: str
    file_sha256: str
    file_size: int
    row_count: int
    schema_fid_sig: str
    canonical_mode: str
    additive_bag_hash: int
    multiset_digest: str
    strict_exact_path: str | None = None
    in_mem_counts: Counter[bytes] | None = None
    created_ts_ns: int = 0


@dataclass(frozen=True, slots=True)
class EngineSliceEvidence:
    """Cached engine verification outcome keyed by full `Ctx^eng_t(S, E, Q)`."""

    ctx_eng_key: str
    engine_name: str
    engine_version: str
    query_digest: str
    verdict: Verdict
    row_count: int
    output_digest: str
    plan_digest: str | None = None
    created_ts_ns: int = 0


def build_reference_slice_evidence(
    *,
    ctx_phys_key: str,
    file_path: Path,
    file_sha256: str,
    file_size: int,
    schema: SchemaSpec,
    schema_fid_sig: str,
    rows: list[dict[str, Any]],
    mode: CanonicalMode,
    run_file_path: Path | None = None,
    keep_in_mem_limit_rows: int = 20_000,
) -> ReferenceSliceEvidence:
    """Compute exact canonical `ReferenceSliceEvidence` for one physical slice."""
    ms = TypedMultiset.from_rows(schema, rows, mode=mode)
    try:
        bag_hash = ms.additive_bag_hash()
        digest = ms.sorted_stream_digest()
        saved_run: str | None = None
        if run_file_path is not None:
            run_file_path.parent.mkdir(parents=True, exist_ok=True)
            _write_run_file(run_file_path, Counter(dict(ms.iter_sorted_counts())))
            saved_run = str(run_file_path)

        mem_counts: Counter[bytes] | None = None
        if ms.total_rows <= keep_in_mem_limit_rows and not ms.used_external_sort:
            mem_counts = Counter(dict(ms.iter_sorted_counts()))

        return ReferenceSliceEvidence(
            ctx_phys_key=ctx_phys_key,
            file_path=str(file_path.resolve()),
            file_sha256=file_sha256,
            file_size=file_size,
            row_count=ms.total_rows,
            schema_fid_sig=schema_fid_sig,
            canonical_mode=mode.value,
            additive_bag_hash=bag_hash,
            multiset_digest=digest,
            strict_exact_path=saved_run,
            in_mem_counts=mem_counts,
            created_ts_ns=time.time_ns(),
        )
    finally:
        ms.close()


def compose_evidence_into_multiset(
    target_schema: SchemaSpec,
    entries: list[ReferenceSliceEvidence],
    mode: CanonicalMode,
) -> TypedMultiset | None:
    """Reassemble a combined `TypedMultiset` directly from cached slice evidence without Parquet re-reads.

    Returns None if any slice lacks both in-memory counts and an on-disk `LGMS1` run file.
    """
    ms = TypedMultiset(target_schema, mode=mode)
    try:
        for ent in entries:
            if ent.in_mem_counts is not None:
                for key_b, cnt in ent.in_mem_counts.items():
                    ms.add_encoded(key_b, cnt)
            elif ent.strict_exact_path and Path(ent.strict_exact_path).is_file():
                for key_b, cnt in _iter_run_file(Path(ent.strict_exact_path)):
                    ms.add_encoded(key_b, cnt)
            else:
                ms.close()
                return None
        return ms
    except Exception:
        ms.close()
        raise


def compute_additive_expected_hash(entries: list[ReferenceSliceEvidence]) -> tuple[int, int]:
    """Return `(total_rows, sum(additive_bag_hash) mod 2^256)` over immutable slice evidence."""
    mod = 1 << 256
    tot_rows = 0
    acc = 0
    for ent in entries:
        tot_rows += ent.row_count
        acc = (acc + ent.additive_bag_hash) % mod
    return tot_rows, acc


class IncrementalEvidenceStore:
    """Persistent or in-memory store decoupling `Ev_ref` (file-level) and `Ev_eng` (engine-level)."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        strict_exact: bool = False,
        exact_cache_dir: Path | None = None,
    ) -> None:
        self.strict_exact = strict_exact
        self.exact_cache_dir = exact_cache_dir
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path))
            self._init_schema()

        self._ref: dict[str, ReferenceSliceEvidence] = {}
        self._eng: dict[str, EngineSliceEvidence] = {}

        self.ref_hits: int = 0
        self.ref_misses: int = 0
        self.eng_hits: int = 0
        self.eng_misses: int = 0
        self.tamper_rejections: int = 0

    def _init_schema(self) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ref_evidence (
                ctx_phys_key TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                row_count INTEGER NOT NULL,
                schema_fid_sig TEXT NOT NULL,
                canonical_mode TEXT NOT NULL,
                additive_bag_hash TEXT NOT NULL,
                multiset_digest TEXT NOT NULL,
                strict_exact_path TEXT,
                created_ts_ns INTEGER NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eng_evidence (
                ctx_eng_key TEXT PRIMARY KEY,
                engine_name TEXT NOT NULL,
                engine_version TEXT NOT NULL,
                query_digest TEXT NOT NULL,
                verdict TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                output_digest TEXT NOT NULL,
                plan_digest TEXT,
                created_ts_ns INTEGER NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def get_ref(
        self,
        ctx_phys_key: str,
        *,
        expected_file_path: Path | None = None,
        expected_file_size: int | None = None,
        expected_file_sha256: str | None = None,
    ) -> ReferenceSliceEvidence | None:
        entry = self._ref.get(ctx_phys_key)
        if entry is None and self._conn is not None:
            row = self._conn.execute(
                "SELECT ctx_phys_key, file_path, file_sha256, file_size, row_count, schema_fid_sig, "
                "canonical_mode, additive_bag_hash, multiset_digest, strict_exact_path, created_ts_ns "
                "FROM ref_evidence WHERE ctx_phys_key = ?",
                (ctx_phys_key,),
            ).fetchone()
            if row is not None:
                entry = ReferenceSliceEvidence(
                    ctx_phys_key=row[0],
                    file_path=row[1],
                    file_sha256=row[2],
                    file_size=int(row[3]),
                    row_count=int(row[4]),
                    schema_fid_sig=row[5],
                    canonical_mode=row[6],
                    additive_bag_hash=int(row[7]),
                    multiset_digest=row[8],
                    strict_exact_path=row[9],
                    in_mem_counts=None,
                    created_ts_ns=int(row[10]),
                )
                self._ref[ctx_phys_key] = entry

        if entry is None:
            self.ref_misses += 1
            return None

        if expected_file_size is not None and entry.file_size != expected_file_size:
            self.tamper_rejections += 1
            self.ref_misses += 1
            return None

        if expected_file_sha256 is not None and entry.file_sha256 != expected_file_sha256:
            self.tamper_rejections += 1
            self.ref_misses += 1
            return None

        if expected_file_path is not None and not expected_file_path.exists():
            self.tamper_rejections += 1
            self.ref_misses += 1
            return None

        if self.strict_exact:
            has_exact = (entry.in_mem_counts is not None) or (
                entry.strict_exact_path is not None and Path(entry.strict_exact_path).is_file()
            )
            if not has_exact:
                self.ref_misses += 1
                return None

        self.ref_hits += 1
        return entry

    def put_ref(self, entry: ReferenceSliceEvidence) -> None:
        self._ref[entry.ctx_phys_key] = entry
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO ref_evidence (
                    ctx_phys_key, file_path, file_sha256, file_size, row_count,
                    schema_fid_sig, canonical_mode, additive_bag_hash, multiset_digest,
                    strict_exact_path, created_ts_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.ctx_phys_key,
                    entry.file_path,
                    entry.file_sha256,
                    entry.file_size,
                    entry.row_count,
                    entry.schema_fid_sig,
                    entry.canonical_mode,
                    str(entry.additive_bag_hash),
                    entry.multiset_digest,
                    entry.strict_exact_path,
                    entry.created_ts_ns or time.time_ns(),
                ),
            )
            self._conn.commit()

    def get_eng(self, ctx_eng_key: str) -> EngineSliceEvidence | None:
        entry = self._eng.get(ctx_eng_key)
        if entry is None and self._conn is not None:
            row = self._conn.execute(
                "SELECT ctx_eng_key, engine_name, engine_version, query_digest, verdict, "
                "row_count, output_digest, plan_digest, created_ts_ns "
                "FROM eng_evidence WHERE ctx_eng_key = ?",
                (ctx_eng_key,),
            ).fetchone()
            if row is not None:
                entry = EngineSliceEvidence(
                    ctx_eng_key=row[0],
                    engine_name=row[1],
                    engine_version=row[2],
                    query_digest=row[3],
                    verdict=Verdict(row[4]),
                    row_count=int(row[5]),
                    output_digest=row[6],
                    plan_digest=row[7],
                    created_ts_ns=int(row[8]),
                )
                self._eng[ctx_eng_key] = entry
        if entry is None:
            self.eng_misses += 1
            return None
        self.eng_hits += 1
        return entry

    def put_eng(self, entry: EngineSliceEvidence) -> None:
        self._eng[entry.ctx_eng_key] = entry
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO eng_evidence (
                    ctx_eng_key, engine_name, engine_version, query_digest, verdict,
                    row_count, output_digest, plan_digest, created_ts_ns
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.ctx_eng_key,
                    entry.engine_name,
                    entry.engine_version,
                    entry.query_digest,
                    entry.verdict.value,
                    entry.row_count,
                    entry.output_digest,
                    entry.plan_digest,
                    entry.created_ts_ns or time.time_ns(),
                ),
            )
            self._conn.commit()
