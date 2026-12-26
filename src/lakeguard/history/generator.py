"""Deterministic seed-driven stateful table-history generator (train/holdout isolated)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
import hashlib
import math
import random
import struct
from typing import Any, Literal

from lakeguard.core.canonical import ExactTimestampNTZ, ExactTimestampTZ
from lakeguard.core.types import (
    DateType,
    DecimalType,
    FieldSpec,
    FloatType,
    IntType,
    ListType,
    LogicalType,
    MapType,
    StringType,
    StructType,
    TimestampType,
)

TableFormat = Literal["iceberg_v2", "iceberg_v3", "delta", "parquet"]
SplitKind = Literal["train", "holdout"]


class TableOp:
    """Base class for deterministic stateful table-history operations."""


@dataclass(frozen=True, slots=True)
class CreateTable(TableOp):
    columns: tuple[FieldSpec, ...]
    table_format: TableFormat = "iceberg_v2"
    partition_spec: tuple[tuple[str, str], ...] = ()
    delta_column_mapping: Literal["none", "name", "id"] = "id"
    delta_enable_dv: bool = False
    delta_enable_type_widening: bool = False
    use_int96_timestamps: bool = False


@dataclass(frozen=True, slots=True)
class InsertBatch(TableOp):
    rows: tuple[dict[str, Any], ...]
    file_tag: str
    include_edge_values: bool = False
    use_int96_timestamps: bool = False
    partition: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class UpdateRows(TableOp):
    where_col: str
    where_val: Any
    updates: dict[str, Any]
    file_tag: str


@dataclass(frozen=True, slots=True)
class DeletePosition(TableOp):
    """Delete rows by `(file_tag, pos)`, optionally committing a same-seq replacement batch."""

    targets: tuple[tuple[str, int], ...]
    same_seq_insert_rows: tuple[dict[str, Any], ...] = ()
    same_seq_file_tag: str | None = None


@dataclass(frozen=True, slots=True)
class DeleteEquality(TableOp):
    """Equality delete over `equality_col_names` (supports same-seq, unpartitioned/partitioned, null struct)."""

    equality_col_names: tuple[str, ...]
    keys: tuple[tuple[Any, ...], ...]
    same_seq_insert_rows: tuple[dict[str, Any], ...] = ()
    same_seq_file_tag: str | None = None
    unpartitioned: bool = False
    partition: tuple[tuple[str, Any], ...] | None = None


@dataclass(frozen=True, slots=True)
class DeleteDV(TableOp):
    """File-scoped Roaring64 Deletion Vector delete (Iceberg v3 Puffin or Delta DV)."""

    file_tag: str
    positions: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CompactFiles(TableOp):
    new_file_tag: str = "compact"


@dataclass(frozen=True, slots=True)
class RewritePositionDeletes(TableOp):
    new_file_tag: str = "rewritten_pos"


@dataclass(frozen=True, slots=True)
class RenameColumn(TableOp):
    old_name: str
    new_name: str


@dataclass(frozen=True, slots=True)
class DropColumn(TableOp):
    name: str


@dataclass(frozen=True, slots=True)
class AddColumn(TableOp):
    name: str
    logical_type: LogicalType
    nullable: bool = True
    initial_default: Any = None
    write_default: Any = None
    reuse_dropped_name: bool = False


@dataclass(frozen=True, slots=True)
class WidenType(TableOp):
    name: str
    new_type: LogicalType


@dataclass(frozen=True, slots=True)
class EvolvePartition(TableOp):
    new_spec: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class Rollback(TableOp):
    target_step_index: int


@dataclass(frozen=True, slots=True)
class Restore(TableOp):
    target_step_index: int


@dataclass(frozen=True, slots=True)
class TimeTravelQuery(TableOp):
    target_step_index: int
    query_name: str = "select_star"


@dataclass(frozen=True, slots=True)
class HistoryConfig:
    seed: int = 0
    split: SplitKind = "train"
    table_format: TableFormat = "iceberg_v2"
    num_steps: int = 10
    rows_per_insert: int = 8
    include_edge_values: bool = True
    include_schema_evolution: bool = True
    include_deletes: bool = True
    include_partition_evolution: bool = True
    include_rollback: bool = True
    include_nested: bool = True


@dataclass(frozen=True, slots=True)
class GeneratedHistory:
    seed: int
    split: SplitKind
    table_format: TableFormat
    operations: tuple[TableOp, ...]
    time_travel_queries: tuple[TimeTravelQuery, ...] = ()


def _derived_rng(seed: int, split: SplitKind) -> random.Random:
    """Domain-separate train and holdout seeds cryptographically so splits never collide."""
    digest = hashlib.sha256(f"lakeguard-history-v1:{split}:{seed}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def _make_base_columns(rng: random.Random, *, include_nested: bool, table_format: TableFormat) -> tuple[FieldSpec, ...]:
    cols: list[FieldSpec] = [
        FieldSpec(1, "id", IntType(32, signed=True), nullable=False, physical_name="col_1"),
        FieldSpec(2, "k_part", IntType(32, signed=True), nullable=True, physical_name="col_2"),
        FieldSpec(3, "score", FloatType(32), nullable=True, physical_name="col_3"),
        FieldSpec(4, "amount", DecimalType(10, 2), nullable=True, physical_name="col_4"),
        FieldSpec(5, "event_date", DateType(), nullable=True, physical_name="col_5"),
        FieldSpec(6, "ts_utc", TimestampType(unit="us", tz="UTC"), nullable=True, physical_name="col_6"),
        FieldSpec(7, "ts_local", TimestampType(unit="us", tz=None), nullable=True, physical_name="col_7"),
        FieldSpec(8, "tag", StringType(), nullable=True, physical_name="col_8"),
    ]
    if table_format in ("iceberg_v3", "parquet"):
        cols.append(
            FieldSpec(17, "ts_ns", TimestampType(unit="ns", tz="UTC"), nullable=True, physical_name="col_17")
        )
    if table_format == "parquet":
        cols.append(
            FieldSpec(18, "ts_ny", TimestampType(unit="us", tz="America/New_York"), nullable=True, physical_name="col_18")
        )
    if include_nested:
        cols.extend(
            [
                FieldSpec(
                    9,
                    "st",
                    StructType(
                        fields=(
                            FieldSpec(10, "k", IntType(32, signed=True), nullable=True),
                            FieldSpec(11, "s", StringType(), nullable=True),
                        )
                    ),
                    nullable=True,
                    physical_name="col_9",
                ),
                FieldSpec(
                    12,
                    "items",
                    ListType(element=FieldSpec(13, "element", IntType(32, signed=True), nullable=True)),
                    nullable=True,
                    physical_name="col_12",
                ),
                FieldSpec(
                    14,
                    "attrs",
                    MapType(
                        key=FieldSpec(15, "key", StringType(), nullable=False),
                        value=FieldSpec(16, "value", IntType(32, signed=True), nullable=True),
                    ),
                    nullable=True,
                    physical_name="col_14",
                ),
            ]
        )
    return tuple(cols)


def generate_edge_value_batch(
    rng: random.Random,
    schema_cols: tuple[FieldSpec, ...],
    *,
    start_id: int,
    count: int = 8,
    include_edge_values: bool = True,
    table_format: TableFormat = "iceberg_v2",
) -> tuple[dict[str, Any], ...]:
    """Generate deterministic rows with edge floating-point, int, decimal, temporal, and nested values."""
    edge_floats = [float("nan"), -0.0, 0.0, float("inf"), float("-inf"), -1.5, 3.25, 0.0]
    edge_ints = [-2147483648, 2147483647, -10, 0, 1, 42, -1, 7]
    edge_decimals = [
        Decimal("99999999.99"),
        Decimal("-99999999.99"),
        Decimal("0.00"),
        Decimal("0.01"),
        Decimal("-0.05"),
        None,
        Decimal("12.34"),
        Decimal("12.34"),
    ]
    edge_dates = [
        date(1970, 1, 1),
        date(2024, 2, 29),
        date(1600, 1, 1),
        date(2300, 12, 31),
        None,
        date(2025, 6, 15),
        date(1969, 12, 31),
        date(2024, 2, 29),
    ]
    # Pre-1677 and post-2262 + nanosecond instants + non-UTC TZ
    edge_ts_utc: list[Any] = [
        ExactTimestampTZ.from_datetime(datetime(1500, 5, 1, 12, 0, 0, 123456, tzinfo=timezone.utc), unit="ns"),
        ExactTimestampTZ.from_datetime(datetime(2400, 11, 2, 8, 30, 0, 654321, tzinfo=timezone.utc), unit="ns"),
        ExactTimestampTZ(epoch_sec=1700000000, nano_of_sec=123456789, unit="ns", tz="UTC"),
        ExactTimestampTZ(epoch_sec=1700000000, nano_of_sec=500000, unit="us", tz="America/New_York"),
        None,
        ExactTimestampTZ(epoch_sec=0, nano_of_sec=0, unit="us", tz="UTC"),
        ExactTimestampTZ(epoch_sec=-1, nano_of_sec=999000000, unit="us", tz="UTC"),
        ExactTimestampTZ(epoch_sec=1700000000, nano_of_sec=123456789, unit="ns", tz="UTC"),
    ]
    edge_ts_ntz: list[Any] = [
        ExactTimestampNTZ(1500, 5, 1, 12, 0, 0, 123456000, unit="us"),
        ExactTimestampNTZ(2400, 11, 2, 8, 30, 0, 654321000, unit="us"),
        ExactTimestampNTZ(2024, 3, 15, 0, 0, 0, 0, unit="us"),
        None,
        ExactTimestampNTZ(1970, 1, 1, 0, 0, 0, 0, unit="us"),
        ExactTimestampNTZ(2024, 3, 15, 0, 0, 0, 0, unit="us"),
        ExactTimestampNTZ(2020, 12, 31, 23, 59, 59, 999999000, unit="us"),
        ExactTimestampNTZ(2024, 3, 15, 0, 0, 0, 0, unit="us"),
    ]
    edge_lists: list[Any] = [[], [None], None, [1, 2], [None, 3], [], [1, 2], [4]]
    edge_structs: list[Any] = [
        None,
        {"k": None, "s": "null_k"},
        {"k": 7, "s": "val"},
        {"k": -2147483648, "s": None},
        {"k": 7, "s": "val"},
        None,
        {"k": 0, "s": ""},
        {"k": 9, "s": "ok"},
    ]
    edge_maps: list[Any] = [
        [("a", 1), ("b", None)],
        [],
        None,
        [("x", -5)],
        [("a", 1), ("b", None)],
        [("k", 0)],
        [],
        [("m", 99)],
    ]

    rows: list[dict[str, Any]] = []
    for i in range(count):
        # Intentionally include duplicate rows at index 4 matching index 2 (except id if unique needed, or exact dup!)
        is_dup = include_edge_values and i == count - 1 and count >= 4
        if is_dup:
            rows.append(dict(rows[min(2, len(rows) - 1)]))
            continue

        row: dict[str, Any] = {}
        row_id = start_id + i
        for col in schema_cols:
            cname = col.name
            lt = col.logical_type
            if cname == "id":
                row[cname] = row_id
            elif cname == "k_part":
                if include_edge_values and i < len(edge_ints):
                    row[cname] = edge_ints[i]
                else:
                    row[cname] = rng.choice([-100, -1, 0, 1, 2, 7, 42, None])
            elif isinstance(lt, IntType):
                if lt.bits == 64:
                    row[cname] = (2**63 - 1) if (include_edge_values and i == 0) else rng.randint(-1000, 1000)
                else:
                    row[cname] = edge_ints[i % len(edge_ints)] if include_edge_values else rng.randint(-100, 100)
            elif isinstance(lt, FloatType):
                if include_edge_values:
                    val = edge_floats[i % len(edge_floats)]
                else:
                    val = round(rng.uniform(-100.0, 100.0), 3)
                if lt.bits <= 32 and math.isfinite(val):
                    val = struct.unpack("<f", struct.pack("<f", float(val)))[0]
                row[cname] = val
            elif isinstance(lt, DecimalType):
                if include_edge_values:
                    d_raw = edge_decimals[i % len(edge_decimals)]
                    if d_raw is None:
                        row[cname] = None
                    else:
                        max_int = (10 ** (lt.precision - lt.scale)) - 1
                        if abs(d_raw) > max_int:
                            d_raw = Decimal("1.25")
                        row[cname] = d_raw.quantize(Decimal(10) ** (-lt.scale))
                else:
                    row[cname] = Decimal(rng.randint(-500, 500)).scaleb(-lt.scale)
            elif isinstance(lt, DateType):
                row[cname] = edge_dates[i % len(edge_dates)] if include_edge_values else date(2024, 1, 1 + (i % 28))
            elif isinstance(lt, TimestampType):
                if lt.is_tz:
                    if lt.unit == "ns":
                        # Stay in int64 ns safe range [1678, 2261] while preserving sub-us nanosecond precision
                        ns_vals = [
                            ExactTimestampTZ(epoch_sec=1700000000, nano_of_sec=123456789, unit="ns", tz="UTC"),
                            ExactTimestampTZ(epoch_sec=1700000001, nano_of_sec=987654321, unit="ns", tz="UTC"),
                            None,
                            ExactTimestampTZ(epoch_sec=0, nano_of_sec=42, unit="ns", tz="UTC"),
                        ]
                        row[cname] = (
                            ns_vals[i % len(ns_vals)]
                            if include_edge_values
                            else ExactTimestampTZ(1700000000 + i, (i * 1234567) % 1_000_000_000, unit="ns", tz="UTC")
                        )
                    elif include_edge_values:
                        tval = edge_ts_utc[i % len(edge_ts_utc)]
                        if tval is not None and isinstance(tval, ExactTimestampTZ):
                            tval = ExactTimestampTZ(
                                epoch_sec=tval.epoch_sec,
                                nano_of_sec=(tval.nano_of_sec // 1000) * 1000,
                                unit=lt.unit,
                                tz=lt.tz or "UTC",
                            )
                        row[cname] = tval
                    else:
                        row[cname] = ExactTimestampTZ(1700000000 + i * 3600, 0, unit=lt.unit, tz=lt.tz or "UTC")
                else:
                    row[cname] = (
                        edge_ts_ntz[i % len(edge_ts_ntz)]
                        if include_edge_values
                        else ExactTimestampNTZ(2024, 1, 1 + (i % 28), i % 24, 0, 0, 0, unit=lt.unit)
                    )
            elif isinstance(lt, StringType):
                row[cname] = rng.choice(["alpha", "beta", "", "edge_str", None]) if not include_edge_values else (
                    ["alpha", "beta", "", "gamma", None, "delta", "epsilon", "zeta"][i % 8]
                )
            elif isinstance(lt, StructType):
                row[cname] = edge_structs[i % len(edge_structs)] if include_edge_values else {"k": i, "s": f"v{i}"}
            elif isinstance(lt, ListType):
                row[cname] = edge_lists[i % len(edge_lists)] if include_edge_values else [i, i + 1]
            elif isinstance(lt, MapType):
                row[cname] = edge_maps[i % len(edge_maps)] if include_edge_values else [(f"k{i}", i)]
            else:
                row[cname] = None
        rows.append(row)
    return tuple(rows)


def generate_table_history(
    seed: int,
    *,
    split: SplitKind = "train",
    table_format: TableFormat = "iceberg_v2",
    num_steps: int = 10,
    config: HistoryConfig | None = None,
) -> GeneratedHistory:
    """Deterministically generate a rich stateful multi-step table history for `(seed, split)`."""
    cfg = config or HistoryConfig(
        seed=seed,
        split=split,
        table_format=table_format,
        num_steps=num_steps,
    )
    rng = _derived_rng(cfg.seed, cfg.split)
    cols = _make_base_columns(rng, include_nested=cfg.include_nested, table_format=cfg.table_format)
    init_part: tuple[tuple[str, str], ...] = (("k_part", "identity"),) if cfg.table_format != "parquet" else ()
    enable_dv = cfg.table_format == "delta" and cfg.include_deletes
    enable_tw = cfg.table_format == "delta" and cfg.include_schema_evolution

    ops: list[TableOp] = [
        CreateTable(
            columns=cols,
            table_format=cfg.table_format,
            partition_spec=init_part,
            delta_column_mapping="id" if cfg.table_format == "delta" else "none",
            delta_enable_dv=enable_dv,
            delta_enable_type_widening=enable_tw,
            use_int96_timestamps=(cfg.table_format == "parquet" and cfg.include_edge_values and (cfg.seed % 2 == 1)),
        )
    ]

    active_cols: list[FieldSpec] = list(cols)
    dropped_names: list[str] = []
    next_id = 1
    file_counter = 0
    written_file_tags: list[str] = []

    def _next_tag(prefix: str = "f") -> str:
        nonlocal file_counter
        tag = f"{prefix}_{file_counter}"
        file_counter += 1
        return tag

    # Step 1: initial edge-value batch
    tag0 = _next_tag("init")
    batch0 = generate_edge_value_batch(
        rng,
        tuple(active_cols),
        start_id=next_id,
        count=cfg.rows_per_insert,
        include_edge_values=cfg.include_edge_values,
        table_format=cfg.table_format,
    )
    next_id += cfg.rows_per_insert
    written_file_tags.append(tag0)
    ops.append(
        InsertBatch(
            rows=batch0,
            file_tag=tag0,
            include_edge_values=cfg.include_edge_values,
            use_int96_timestamps=(cfg.table_format == "parquet" and cfg.include_edge_values and (cfg.seed % 2 == 1)),
        )
    )

    # Build remaining steps deterministically covering all required operation categories
    step_budget = max(2, cfg.num_steps)
    scripted_pool: list[str] = ["insert"]
    if cfg.include_schema_evolution:
        scripted_pool.extend(["rename", "drop", "add_reuse", "add_default", "widen_int", "widen_float", "widen_decimal"])
        if cfg.table_format == "delta":
            scripted_pool.append("widen_date")
    if cfg.include_deletes:
        if cfg.table_format in ("iceberg_v2", "iceberg_v3"):
            scripted_pool.extend(["pos_delete", "eq_delete_unpart", "eq_delete_same_seq", "rewrite_pos_del"])
        if cfg.table_format in ("iceberg_v3", "delta"):
            scripted_pool.append("dv_delete")
        scripted_pool.extend(["update_rows", "compact"])
    if cfg.include_partition_evolution and cfg.table_format in ("iceberg_v2", "iceberg_v3"):
        scripted_pool.extend(["part_bucket", "part_truncate", "part_void"])
    if cfg.include_rollback:
        scripted_pool.append("rollback" if cfg.table_format != "delta" else "restore")

    # Deterministic shuffle of auxiliary steps after initial batch while keeping dependencies valid
    # (e.g., drop before add_reuse, widen only if target type still narrow)
    widened_fields: set[str] = set()
    time_travel_targets: list[int] = [1]
    # Snapshot causal schema/tag state at each op index so Rollback/Restore stay valid for subsequent ops
    state_at_op: list[tuple[list[FieldSpec], list[str], set[str], list[str]]] = [
        (list(active_cols), list(dropped_names), set(widened_fields), list(written_file_tags)),
        (list(active_cols), list(dropped_names), set(widened_fields), list(written_file_tags)),
    ]

    for step_idx in range(2, step_budget + 1):
        # Choose an operation from pool respecting preconditions
        if step_idx == 2:
            choice = "insert"
        elif cfg.include_rollback and step_idx == step_budget:
            choice = "rollback" if cfg.table_format != "delta" else "restore"
        else:
            candidates = []
            for kind in scripted_pool:
                if kind == "add_reuse" and not dropped_names:
                    continue
                if kind == "drop" and not any(c.name == "tag" for c in active_cols):
                    continue
                if kind == "rename" and not any(c.name == "score" for c in active_cols):
                    continue
                if kind == "widen_int" and ("k_part" in widened_fields or not any(c.name == "k_part" and isinstance(c.logical_type, IntType) and c.logical_type.bits == 32 for c in active_cols)):
                    continue
                if kind == "widen_float" and ("score_renamed" in widened_fields or "score" in widened_fields):
                    continue
                if kind == "widen_decimal" and ("amount" in widened_fields or not any(c.name == "amount" for c in active_cols)):
                    continue
                if kind == "widen_date" and ("event_date" in widened_fields or not any(c.name == "event_date" for c in active_cols)):
                    continue
                if kind in ("pos_delete", "dv_delete") and not written_file_tags:
                    continue
                candidates.append(kind)
            choice = rng.choice(candidates) if candidates else "insert"

        if choice == "insert":
            tag = _next_tag("ins")
            b = generate_edge_value_batch(
                rng,
                tuple(active_cols),
                start_id=next_id,
                count=max(4, cfg.rows_per_insert // 2),
                include_edge_values=False,
                table_format=cfg.table_format,
            )
            next_id += len(b)
            written_file_tags.append(tag)
            ops.append(InsertBatch(rows=b, file_tag=tag))

        elif choice == "update_rows":
            tag = _next_tag("upd")
            written_file_tags.append(tag)
            ops.append(UpdateRows(where_col="id", where_val=1, updates={"k_part": 999}, file_tag=tag))

        elif choice == "pos_delete":
            target_tag = written_file_tags[0]
            ops.append(DeletePosition(targets=((target_tag, 0),)))

        elif choice == "dv_delete":
            target_tag = written_file_tags[0]
            ops.append(DeleteDV(file_tag=target_tag, positions=(0, 1)))

        elif choice == "eq_delete_unpart":
            eq_cols = ("st",) if cfg.include_nested and any(c.name == "st" for c in active_cols) else ("id",)
            # Use None for null parent struct expansion test if nested!
            keys = ((None,),) if eq_cols == ("st",) else ((2,),)
            ops.append(DeleteEquality(equality_col_names=eq_cols, keys=keys, unpartitioned=True))

        elif choice == "eq_delete_same_seq":
            rep_tag = _next_tag("rep")
            rep_rows = generate_edge_value_batch(
                rng,
                tuple(active_cols),
                start_id=next_id,
                count=2,
                include_edge_values=False,
                table_format=cfg.table_format,
            )
            # Force first replacement row id=2 so same-seq equality delete on id=2 tests `<` vs `<=`!
            r0 = dict(rep_rows[0])
            r0["id"] = 2
            rep_rows = (r0, *rep_rows[1:])
            next_id += 2
            written_file_tags.append(rep_tag)
            ops.append(
                DeleteEquality(
                    equality_col_names=("id",),
                    keys=((2,),),
                    same_seq_insert_rows=rep_rows,
                    same_seq_file_tag=rep_tag,
                    unpartitioned=True,
                )
            )

        elif choice == "compact":
            ctag = _next_tag("cmp")
            written_file_tags = [ctag]
            ops.append(CompactFiles(new_file_tag=ctag))

        elif choice == "rewrite_pos_del":
            rtag = _next_tag("rwpos")
            ops.append(RewritePositionDeletes(new_file_tag=rtag))

        elif choice == "rename":
            ops.append(RenameColumn(old_name="score", new_name="score_renamed"))
            active_cols = [
                FieldSpec(c.field_id, "score_renamed", c.logical_type, c.nullable, c.initial_default, c.write_default, c.physical_name)
                if c.name == "score"
                else c
                for c in active_cols
            ]

        elif choice == "drop":
            ops.append(DropColumn(name="tag"))
            dropped_names.append("tag")
            active_cols = [c for c in active_cols if c.name != "tag"]

        elif choice == "add_reuse":
            reused = dropped_names.pop(0)
            init_def = 0 if cfg.table_format == "iceberg_v3" else None
            write_def = 1 if cfg.table_format in ("iceberg_v3", "delta") else None
            new_col = FieldSpec(999, reused, IntType(64, signed=True), nullable=True, initial_default=init_def, write_default=write_def)
            active_cols.append(new_col)
            ops.append(
                AddColumn(
                    name=reused,
                    logical_type=IntType(64, signed=True),
                    nullable=True,
                    initial_default=init_def,
                    write_default=write_def,
                    reuse_dropped_name=True,
                )
            )

        elif choice == "add_default":
            cname = f"extra_{step_idx}"
            if not any(c.name == cname for c in active_cols):
                init_def = "hist_def" if cfg.table_format == "iceberg_v3" else None
                write_def = "write_def" if cfg.table_format in ("iceberg_v3", "delta") else None
                new_col = FieldSpec(900 + step_idx, cname, StringType(), nullable=True, initial_default=init_def, write_default=write_def)
                active_cols.append(new_col)
                ops.append(
                    AddColumn(
                        name=cname,
                        logical_type=StringType(),
                        nullable=True,
                        initial_default=init_def,
                        write_default=write_def,
                        reuse_dropped_name=False,
                    )
                )

        elif choice == "widen_int":
            widened_fields.add("k_part")
            ops.append(WidenType(name="k_part", new_type=IntType(64, signed=True)))
            active_cols = [
                FieldSpec(c.field_id, c.name, IntType(64, signed=True), c.nullable, c.initial_default, c.write_default, c.physical_name)
                if c.name == "k_part"
                else c
                for c in active_cols
            ]

        elif choice == "widen_float":
            target_n = "score_renamed" if any(c.name == "score_renamed" for c in active_cols) else "score"
            if any(c.name == target_n and isinstance(c.logical_type, FloatType) and c.logical_type.bits == 32 for c in active_cols):
                widened_fields.add(target_n)
                ops.append(WidenType(name=target_n, new_type=FloatType(64)))
                active_cols = [
                    FieldSpec(c.field_id, c.name, FloatType(64), c.nullable, c.initial_default, c.write_default, c.physical_name)
                    if c.name == target_n
                    else c
                    for c in active_cols
                ]
            else:
                tag = _next_tag("ins")
                b = generate_edge_value_batch(rng, tuple(active_cols), start_id=next_id, count=2, include_edge_values=False, table_format=cfg.table_format)
                next_id += len(b)
                written_file_tags.append(tag)
                ops.append(InsertBatch(rows=b, file_tag=tag))

        elif choice == "widen_decimal":
            widened_fields.add("amount")
            new_dec = DecimalType(14, 2) if cfg.table_format != "delta" else DecimalType(14, 4)
            ops.append(WidenType(name="amount", new_type=new_dec))
            active_cols = [
                FieldSpec(c.field_id, c.name, new_dec, c.nullable, c.initial_default, c.write_default, c.physical_name)
                if c.name == "amount"
                else c
                for c in active_cols
            ]

        elif choice == "widen_date":
            widened_fields.add("event_date")
            ops.append(WidenType(name="event_date", new_type=TimestampType(unit="us", tz=None)))
            active_cols = [
                FieldSpec(c.field_id, c.name, TimestampType(unit="us", tz=None), c.nullable, c.initial_default, c.write_default, c.physical_name)
                if c.name == "event_date"
                else c
                for c in active_cols
            ]

        elif choice == "part_bucket":
            ops.append(EvolvePartition(new_spec=(("id", "bucket[4]"),)))

        elif choice == "part_truncate":
            k_col = next((c for c in active_cols if c.name == "k_part"), None)
            if k_col is not None and isinstance(k_col.logical_type, IntType) and k_col.logical_type.bits > 32:
                ops.append(EvolvePartition(new_spec=(("k_part", "truncate[10]"),)))
            elif any(c.name == "tag" for c in active_cols):
                ops.append(EvolvePartition(new_spec=(("tag", "truncate[2]"),)))
            else:
                ops.append(EvolvePartition(new_spec=(("id", "bucket[4]"),)))

        elif choice == "part_void":
            ops.append(EvolvePartition(new_spec=(("k_part", "void"),)))

        elif choice == "rollback":
            target = max(1, min(len(ops) - 1, 2))
            ops.append(Rollback(target_step_index=target))
            time_travel_targets.append(target)
            ac, dn, wf, wft = state_at_op[target]
            active_cols = list(ac)
            dropped_names = list(dn)
            widened_fields = set(wf)
            written_file_tags = list(wft)

        elif choice == "restore":
            target = max(1, min(len(ops) - 1, 2))
            ops.append(Restore(target_step_index=target))
            time_travel_targets.append(target)
            ac, dn, wf, wft = state_at_op[target]
            active_cols = list(ac)
            dropped_names = list(dn)
            widened_fields = set(wf)
            written_file_tags = list(wft)

        state_at_op.append((list(active_cols), list(dropped_names), set(widened_fields), list(written_file_tags)))

    tt_queries = tuple(TimeTravelQuery(target_step_index=idx) for idx in sorted(set(time_travel_targets)))
    return GeneratedHistory(
        seed=cfg.seed,
        split=cfg.split,
        table_format=cfg.table_format,
        operations=tuple(ops),
        time_travel_queries=tt_queries,
    )
