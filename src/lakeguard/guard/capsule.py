"""Portable SHA-256-verified failure capsule export & deterministic 1-command replay."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import tempfile
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from lakeguard.adapters.base import EngineAdapter, TableRef
from lakeguard.core.canonical import CanonicalMode, ExactTime, ExactTimestampNTZ, ExactTimestampTZ
from lakeguard.core.types import (
    BinaryType,
    BoolType,
    DateType,
    DecimalType,
    FieldSpec,
    FloatType,
    IntType,
    ListType,
    LogicalType,
    MapType,
    SchemaSpec,
    StringType,
    StructType,
    TimestampType,
    TimeType,
    UuidType,
)
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.oracle.query_ast import (
    AggItem,
    AggregateNode,
    BinaryOp,
    BucketExpr,
    Cast,
    Coalesce,
    ColRef,
    DateTrunc,
    DistinctNode,
    Expr,
    FilterNode,
    GetField,
    IsDistinctFrom,
    IsNan,
    IsNotDistinctFrom,
    IsNotNan,
    IsNotNull,
    IsNull,
    JoinNode,
    LimitNode,
    Literal,
    OrderByItem,
    ProjectItem,
    ProjectNode,
    QueryNode,
    ScanNode,
    SortNode,
    UnaryOp,
    UnionAllNode,
)
from lakeguard.selective.invalidation import serialize_query_ast, sha256_file
from lakeguard.selective.risk_guard import SelectiveVerificationSummary, verify_query_selective

_CAPSULE_PACKAGES = (
    "duckdb",
    "polars",
    "pyarrow",
    "pyiceberg",
    "deltalake",
    "datafusion",
    "parquity",
    "lakeguard",
)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__float_special__": "nan"}
        if math.isinf(obj):
            return {"__float_special__": "inf" if obj > 0 else "-inf"}
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, Decimal):
        return {"__decimal__": str(obj)}
    if isinstance(obj, date) and not isinstance(obj, datetime):
        return {"__date__": obj.isoformat()}
    if isinstance(obj, ExactTimestampTZ):
        return {"__ts_tz__": [obj.epoch_sec, obj.nano_of_sec, obj.unit, obj.tz]}
    if isinstance(obj, ExactTimestampNTZ):
        return {"__ts_ntz__": [obj.year, obj.month, obj.day, obj.hour, obj.minute, obj.second, obj.nanosecond, obj.unit]}
    if isinstance(obj, ExactTime):
        return {"__time__": [obj.total_ns, obj.unit]}
    if isinstance(obj, bytes):
        return {"__bytes_hex__": obj.hex()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return repr(obj)


def _json_unsafe(obj: Any) -> Any:
    if isinstance(obj, dict):
        if "__float_special__" in obj:
            s = obj["__float_special__"]
            return float("nan") if s == "nan" else (float("inf") if s == "inf" else float("-inf"))
        if "__decimal__" in obj:
            return Decimal(obj["__decimal__"])
        if "__date__" in obj:
            return date.fromisoformat(obj["__date__"])
        if "__ts_tz__" in obj:
            sec, ns, u, tz = obj["__ts_tz__"]
            return ExactTimestampTZ(int(sec), int(ns), unit=str(u), tz=str(tz))
        if "__ts_ntz__" in obj:
            y, m, d, hh, mm, ss, ns, u = obj["__ts_ntz__"]
            return ExactTimestampNTZ(int(y), int(m), int(d), int(hh), int(mm), int(ss), int(ns), unit=str(u))
        if "__time__" in obj:
            ns, u = obj["__time__"]
            return ExactTime(int(ns), unit=str(u))
        if "__bytes_hex__" in obj:
            return bytes.fromhex(obj["__bytes_hex__"])
        return {k: _json_unsafe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_unsafe(x) for x in obj]
    return obj


def _serialize_schema(sch: SchemaSpec) -> dict[str, Any]:
    return {
        "schema_id": sch.schema_id,
        "fields": [
            {
                "field_id": f.field_id,
                "name": f.name,
                "logical_type": _serialize_expr_or_node(f.logical_type),
                "nullable": f.nullable,
                "physical_name": f.physical_name,
                "initial_default": _json_safe(f.initial_default),
                "write_default": _json_safe(f.write_default),
            }
            for f in sch.fields
        ],
    }


def _deserialize_schema(raw: dict[str, Any]) -> SchemaSpec:
    from lakeguard.core.types import FieldSpec
    fields = tuple(
        FieldSpec(
            field_id=int(f["field_id"]),
            name=str(f["name"]),
            logical_type=_deserialize_logical_type(f["logical_type"]),
            nullable=bool(f.get("nullable", True)),
            physical_name=f.get("physical_name"),
            initial_default=_json_unsafe(f.get("initial_default")),
            write_default=_json_unsafe(f.get("write_default")),
        )
        for f in raw["fields"]
    )
    return SchemaSpec(fields=fields, schema_id=int(raw.get("schema_id", 0)))


def _deserialize_logical_type(raw: Any) -> LogicalType:
    cls_name = raw.get("__type__", "") if isinstance(raw, dict) else str(raw)
    if cls_name == "BoolType":
        return BoolType()
    if cls_name == "IntType":
        return IntType(bits=int(raw["bits"]), signed=bool(raw["signed"]))
    if cls_name == "FloatType":
        return FloatType(bits=int(raw["bits"]))
    if cls_name == "DecimalType":
        return DecimalType(precision=int(raw["precision"]), scale=int(raw["scale"]))
    if cls_name == "StringType":
        return StringType()
    if cls_name == "BinaryType":
        return BinaryType()
    if cls_name == "DateType":
        return DateType()
    if cls_name == "TimeType":
        return TimeType(unit=raw.get("unit", "us"))
    if cls_name == "TimestampType":
        return TimestampType(unit=raw.get("unit", "us"), tz=raw.get("tz"))
    if cls_name == "UuidType":
        return UuidType()
    raise ValueError(f"Cannot deserialize LogicalType {raw!r}")


def _serialize_expr_or_node(obj: Any) -> Any:
    if isinstance(obj, (ExactTimestampTZ, ExactTimestampNTZ, ExactTime)):
        return _json_safe(obj)
    if hasattr(obj, "__dataclass_fields__"):
        name = type(obj).__name__
        out: dict[str, Any] = {"__ast__": name}
        if isinstance(obj, LogicalType):
            out = {"__type__": name}
        for fn in obj.__dataclass_fields__:
            out[fn] = _serialize_expr_or_node(getattr(obj, fn))
        return out
    if isinstance(obj, (list, tuple)):
        return [_serialize_expr_or_node(x) for x in obj]
    return _json_safe(obj)


def _deserialize_lit_val(v: Any) -> Any:
    return _json_unsafe(v)


def deserialize_expr(raw: dict[str, Any]) -> Expr:
    t = raw["__ast__"]
    if t == "ColRef":
        return ColRef(name=raw["name"], qualifier=raw.get("qualifier"))
    if t == "Literal":
        lt = _deserialize_logical_type(raw["logical_type"]) if raw.get("logical_type") is not None else None
        return Literal(value=_deserialize_lit_val(raw["value"]), logical_type=lt)
    if t == "BinaryOp":
        return BinaryOp(op=raw["op"], left=deserialize_expr(raw["left"]), right=deserialize_expr(raw["right"]))
    if t == "UnaryOp":
        return UnaryOp(op=raw["op"], expr=deserialize_expr(raw["expr"]))
    if t == "IsNull":
        return IsNull(expr=deserialize_expr(raw["expr"]))
    if t == "IsNotNull":
        return IsNotNull(expr=deserialize_expr(raw["expr"]))
    if t == "IsNan":
        return IsNan(expr=deserialize_expr(raw["expr"]))
    if t == "IsNotNan":
        return IsNotNan(expr=deserialize_expr(raw["expr"]))
    if t == "IsDistinctFrom":
        return IsDistinctFrom(left=deserialize_expr(raw["left"]), right=deserialize_expr(raw["right"]))
    if t == "IsNotDistinctFrom":
        return IsNotDistinctFrom(left=deserialize_expr(raw["left"]), right=deserialize_expr(raw["right"]))
    if t == "Coalesce":
        return Coalesce(exprs=tuple(deserialize_expr(e) for e in raw["exprs"]))
    if t == "Cast":
        return Cast(expr=deserialize_expr(raw["expr"]), target_type=_deserialize_logical_type(raw["target_type"]))
    if t == "GetField":
        return GetField(expr=deserialize_expr(raw["expr"]), field_name=raw["field_name"])
    if t == "DateTrunc":
        return DateTrunc(unit=raw["unit"], expr=deserialize_expr(raw["expr"]))
    if t == "BucketExpr":
        return BucketExpr(num_buckets=int(raw["num_buckets"]), expr=deserialize_expr(raw["expr"]))
    raise ValueError(f"Unsupported serialized AST expr: {t!r}")


def deserialize_query_ast(raw: dict[str, Any]) -> QueryNode:
    t = raw["__ast__"]
    if t == "ScanNode":
        cols = tuple(raw["columns"]) if raw.get("columns") is not None else None
        return ScanNode(table_name=raw["table_name"], alias=raw.get("alias"), columns=cols)
    if t == "FilterNode":
        return FilterNode(child=deserialize_query_ast(raw["child"]), predicate=deserialize_expr(raw["predicate"]))
    if t == "ProjectNode":
        items = tuple(ProjectItem(alias=it["alias"], expr=deserialize_expr(it["expr"])) for it in raw["items"])
        return ProjectNode(child=deserialize_query_ast(raw["child"]), items=items)
    if t == "AggregateNode":
        gb = tuple(deserialize_expr(e) for e in raw["group_by"])
        aggs = tuple(
            AggItem(
                func=a["func"],
                expr=deserialize_expr(a["expr"]) if a.get("expr") is not None else None,
                alias=a["alias"],
                distinct=bool(a.get("distinct", False)),
            )
            for a in raw["aggregations"]
        )
        gba = tuple(raw["group_by_aliases"]) if raw.get("group_by_aliases") is not None else None
        return AggregateNode(child=deserialize_query_ast(raw["child"]), group_by=gb, aggregations=aggs, group_by_aliases=gba)
    if t == "DistinctNode":
        return DistinctNode(child=deserialize_query_ast(raw["child"]))
    if t == "JoinNode":
        cond = deserialize_expr(raw["condition"]) if raw.get("condition") is not None else None
        return JoinNode(
            left=deserialize_query_ast(raw["left"]),
            right=deserialize_query_ast(raw["right"]),
            join_type=raw["join_type"],
            condition=cond,
        )
    if t == "UnionAllNode":
        return UnionAllNode(left=deserialize_query_ast(raw["left"]), right=deserialize_query_ast(raw["right"]))
    if t == "SortNode":
        ob = tuple(
            OrderByItem(expr=deserialize_expr(k["expr"]), ascending=bool(k["ascending"]), nulls_first=k.get("nulls_first"))
            for k in raw["order_by"]
        )
        return SortNode(child=deserialize_query_ast(raw["child"]), order_by=ob)
    if t == "LimitNode":
        return LimitNode(child=deserialize_query_ast(raw["child"]), limit=int(raw["limit"]), offset=int(raw.get("offset", 0)))
    raise ValueError(f"Unsupported serialized QueryNode: {t!r}")


def _collect_pkg_versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in _CAPSULE_PACKAGES:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def _copy_contained_table(src: Path, dst_table_dir: Path, table_format: str) -> tuple[str, dict[str, str]]:
    """Copy `src` cleanly inside `dst_table_dir` and return `(relative_entry_path, file_sha256s)`."""
    src_res = src.resolve()
    dst_res = dst_table_dir.resolve()
    if src_res == dst_res:
        rel_entry = "."
    elif src_res.is_relative_to(dst_res):
        # Source sits inside destination directory; move cleanly via temporary directory
        tmp_stage = Path(tempfile.mkdtemp(prefix="lg_cap_stage_"))
        try:
            shutil.copy2(src_res, tmp_stage / src_res.name)
            shutil.rmtree(dst_res)
            dst_res.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tmp_stage / src_res.name, dst_res / src_res.name)
            rel_entry = src_res.name
        finally:
            shutil.rmtree(tmp_stage, ignore_errors=True)
    else:
        if dst_res.exists():
            shutil.rmtree(dst_res)
        dst_res.mkdir(parents=True, exist_ok=True)

        if table_format == "iceberg" and src_res.is_file() and src_res.name.endswith(".metadata.json"):
            # Copy the whole Iceberg table directory containing metadata/ and data/
            root_dir = src_res.parent.parent if src_res.parent.name == "metadata" else src_res.parent
            rel_entry = src_res.relative_to(root_dir).as_posix()
            shutil.copytree(root_dir, dst_res, dirs_exist_ok=True)
        elif src_res.is_dir():
            rel_entry = "."
            shutil.copytree(src_res, dst_res, dirs_exist_ok=True)
        else:
            rel_entry = src_res.name
            shutil.copy2(src_res, dst_res / src_res.name)

    # Record SHA-256 hashes of every file inside `dst_res`.
    hashes: dict[str, str] = {}
    for fp in sorted(dst_res.rglob("*")):
        if fp.is_symlink():
            raise ValueError(f"Refusing symlink inside failure capsule: {fp}")
        if fp.is_file():
            rel = fp.relative_to(dst_res).as_posix()
            hashes[rel] = sha256_file(fp)
    return rel_entry, hashes


def export_failure_capsule(
    out_dir: Path,
    *,
    defect_id: str,
    table_ref: TableRef,
    query: QueryNode,
    summary: SelectiveVerificationSummary,
    sql_text: str | None = None,
    minimization_stats: dict[str, Any] | None = None,
    notes: str = "",
    oracle_expected_rows: list[dict[str, Any]] | None = None,
    oracle_expected_schema: SchemaSpec | None = None,
) -> Path:
    """Export a portable self-contained failure capsule with SHA-256 integrity manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir = out_dir / "table"
    rel_entry, file_hashes = _copy_contained_table(table_ref.local_path(), tbl_dir, table_ref.format)

    manifest = {
        "capsule_version": "1.0",
        "defect_id": defect_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": _collect_pkg_versions(),
        "table_format": table_ref.format,
        "table_entry_relative": rel_entry,
        "snapshot_id": table_ref.snapshot_id,
        "version": table_ref.version,
        "verdict": summary.report.verdict.value,
        "detail": summary.report.detail,
        "witness": _json_safe(summary.report.witness),
        "risk_rules": [r.rule_id for r in summary.risk_findings],
        "nan_policy": summary.report.scope.nan_policy.value,
        "canonical_mode": summary.report.scope.canonical_mode,
        "query_sql": sql_text,
        "query_ast": _serialize_expr_or_node(query),
        "minimization": _json_safe(minimization_stats) if minimization_stats else None,
        "notes": notes,
        "oracle_expected_schema": _serialize_schema(oracle_expected_schema) if oracle_expected_schema is not None else None,
        "oracle_expected_rows": _json_safe(oracle_expected_rows) if oracle_expected_rows is not None else None,
        "file_sha256s": file_hashes,
        "replay_command": f'lakeguard replay "{out_dir.as_posix()}"',
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


@dataclass(frozen=True, slots=True)
class CapsuleReplayResult:
    defect_id: str
    reproduced: bool
    checksums_valid: bool
    expected_verdict: Verdict
    actual_verdict: Verdict
    summary: SelectiveVerificationSummary | None
    detail: str


def _rebase_iceberg_table(src_tbl_dir: Path, staged_dir: Path) -> Path:
    """Rebase copied Iceberg metadata/manifest/posdel URIs onto `staged_dir` for portable replay."""
    import json as _json
    from lakeguard.history.runner import _path_to_file_uri, _uri_to_local_path, _write_avro_ocf
    from lakeguard.oracle.iceberg_reader import _AVRO_MAGIC, _AvroBinaryDecoder
    import zlib
    import zstandard

    shutil.copytree(src_tbl_dir, staged_dir, dirs_exist_ok=True)
    meta_files = sorted((staged_dir / "metadata").glob("*.metadata.json"), key=lambda p: p.stat().st_mtime)
    if not meta_files:
        return staged_dir

    latest_meta = meta_files[-1]
    meta = _json.loads(latest_meta.read_text(encoding="utf-8"))
    old_loc = str(meta.get("location", "")).rstrip("/")
    new_loc = _path_to_file_uri(staged_dir).rstrip("/")
    old_bare = old_loc
    for pref in ("file:///", "file://"):
        if old_bare.startswith(pref):
            old_bare = old_bare[len(pref) :]
            break
    old_variants: list[str] = [old_loc]
    if old_loc.startswith("file:///") and len(old_loc) > 9 and old_loc[9] == ":":
        old_variants.append("file://" + old_loc[8:])
    elif old_loc.startswith("file://") and not old_loc.startswith("file:///"):
        old_variants.append("file:///" + old_loc[7:])
    if old_bare and old_bare not in old_variants:
        old_variants.append(old_bare)
    # Longest prefixes first so `file://C:/...` matches before bare `C:/...`
    old_variants = sorted(set(v for v in old_variants if v), key=len, reverse=True)

    def _rewrite_uri(s: str) -> str:
        for ov in old_variants:
            if s.startswith(ov):
                return new_loc + s[len(ov) :]
        return s

    def _rewrite_obj(obj: Any) -> Any:
        if isinstance(obj, str):
            return _rewrite_uri(obj)
        if isinstance(obj, list):
            return [_rewrite_obj(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _rewrite_obj(v) for k, v in obj.items()}
        return obj

    for mf_json in meta_files:
        m = _json.loads(mf_json.read_text(encoding="utf-8"))
        mf_json.write_text(_json.dumps(_rewrite_obj(m), indent=2), encoding="utf-8")

    # Rebase Avro manifest-lists & manifests safely
    for avro_p in (staged_dir / "metadata").glob("*.avro"):
        raw = avro_p.read_bytes()
        if not raw.startswith(_AVRO_MAGIC):
            continue
        dec = _AvroBinaryDecoder(raw[len(_AVRO_MAGIC) :])
        header_meta = dec.read_datum({"type": "map", "values": "bytes"})
        sync_marker = dec._read_bytes(16)
        codec_b = header_meta.get("avro.codec", b"null")
        codec = codec_b.decode("utf-8") if isinstance(codec_b, bytes) else str(codec_b)
        if codec == "snappy":
            continue
        sch = _json.loads(header_meta["avro.schema"].decode("utf-8"))
        records = []
        while dec._pos < dec._len:
            cnt = dec.read_long()
            if cnt == 0:
                break
            blk = dec.read_bytes_val()
            dec._read_bytes(16)
            if codec == "deflate":
                blk = zlib.decompress(blk, -zlib.MAX_WBITS)
            elif codec == "zstandard":
                blk = zstandard.ZstdDecompressor().decompress(blk)
            bdec = _AvroBinaryDecoder(blk)
            bdec._register_named(sch)
            for _ in range(cnt):
                records.append(_rewrite_obj(bdec.read_datum(sch)))
        str_meta = {k: (v.decode("utf-8") if isinstance(v, bytes) else str(v)) for k, v in header_meta.items() if k not in ("avro.schema", "avro.codec")}
        _write_avro_ocf(avro_p, sch, records, meta=str_meta)

    # Rebase position-delete file_path references if present
    for pq_p in staged_dir.rglob("*.parquet"):
        t = pq.read_table(pq_p)
        if "file_path" in t.column_names:
            idx = t.column_names.index("file_path")
            new_paths = [_rewrite_uri(v) if v is not None else None for v in t.column(idx).to_pylist()]
            new_col = pa.array(new_paths, type=t.schema.field(idx).type)
            pq.write_table(t.set_column(idx, t.schema.field(idx), new_col), pq_p)

    return staged_dir / "metadata" / latest_meta.name


def replay_failure_capsule(
    capsule_dir: Path,
    adapters: Sequence[EngineAdapter],
    *,
    verify_checksums: bool = True,
) -> CapsuleReplayResult:
    """Load, integrity-verify, and replay a portable failure capsule deterministically."""
    root = capsule_dir.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    defect_id = str(manifest.get("defect_id", root.name))
    expected_v = Verdict(manifest["verdict"])

    tbl_dir = (root / "table").resolve()
    if not tbl_dir.is_dir():
        return CapsuleReplayResult(defect_id, False, False, expected_v, Verdict.INCONCLUSIVE, None, "Missing capsule table/ directory")

    # Verify SHA-256 checksums & block path traversal
    if verify_checksums:
        recorded: dict[str, str] = manifest.get("file_sha256s", {})
        for rel, exp_hash in recorded.items():
            cand = (tbl_dir / rel).resolve()
            if not cand.is_relative_to(tbl_dir) or not cand.is_file():
                return CapsuleReplayResult(defect_id, False, False, expected_v, Verdict.INCORRECT, None, f"Capsule integrity path error: {rel}")
            if sha256_file(cand) != exp_hash:
                return CapsuleReplayResult(defect_id, False, False, expected_v, Verdict.INCORRECT, None, f"SHA-256 mismatch on capsule file {rel}")

    rel_entry = manifest.get("table_entry_relative", ".")
    entry_path = (tbl_dir / rel_entry).resolve()
    if not entry_path.is_relative_to(tbl_dir):
        return CapsuleReplayResult(defect_id, False, False, expected_v, Verdict.INCORRECT, None, "Path traversal detected in table_entry_relative")

    tmp_stage: Path | None = None
    try:
        eff_location = entry_path.as_posix()
        if manifest["table_format"] == "iceberg":
            tmp_stage = Path(tempfile.mkdtemp(prefix="lg_cap_replay_"))
            rebased_meta = _rebase_iceberg_table(tbl_dir, tmp_stage)
            eff_location = rebased_meta.as_posix()

        # Reconstruct TableRef & QueryNode
        tref = TableRef(
            format=manifest["table_format"],
            location=eff_location,
            snapshot_id=manifest.get("snapshot_id"),
            version=manifest.get("version"),
        )
        query = deserialize_query_ast(manifest["query_ast"])
        nan_pol = NaNPolicy(manifest.get("nan_policy", NaNPolicy.TOTAL_ORDER.value))
        canon = CanonicalMode(manifest.get("canonical_mode", CanonicalMode.RELATIONAL_SQL.value))

        oracle_obj = None
        oracle_sid = None
        if manifest.get("oracle_expected_schema") is not None and manifest.get("oracle_expected_rows") is not None:
            o_sch = _deserialize_schema(manifest["oracle_expected_schema"])
            o_rows = _json_unsafe(manifest["oracle_expected_rows"])

            class _StaticCapsuleOracle:
                def rows_for_snapshot(self, sid: Any) -> tuple[SchemaSpec, list[dict[str, Any]]]:
                    return o_sch, list(o_rows)

            oracle_obj = _StaticCapsuleOracle()
            oracle_sid = "__capsule__"

        summary = verify_query_selective(
            query,
            tref,
            adapters,
            oracle=oracle_obj,
            oracle_snapshot_id=oracle_sid,
            nan_policy=nan_pol,
            canonical_mode=canon,
        )
        reproduced = summary.report.verdict is expected_v
        return CapsuleReplayResult(
            defect_id=defect_id,
            reproduced=reproduced,
            checksums_valid=True,
            expected_verdict=expected_v,
            actual_verdict=summary.report.verdict,
            summary=summary,
            detail=summary.report.detail,
        )
    finally:
        if tmp_stage is not None and tmp_stage.exists():
            shutil.rmtree(tmp_stage, ignore_errors=True)
