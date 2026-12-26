"""Unit tests for lakeguard.oracle storage readers, partitions, and ReferenceTableState."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import struct

import deltalake as dl
import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.manifest import (
    DataFile,
    DataFileContent,
    FileFormat,
    ManifestContent,
    ManifestEntry,
    ManifestEntryStatus,
    ManifestWriterV2,
    write_manifest_list,
)
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table.refs import MAIN_BRANCH, SnapshotRefType
from pyiceberg.table.snapshots import Operation, Snapshot, Summary
from pyiceberg.table.update import AddSnapshotUpdate, AssertRefSnapshotId, SetSnapshotRefUpdate
from pyiceberg.typedef import Record
from pyiceberg.types import IntegerType, LongType, NestedField, StringType, StructType as IceStructType
import pyroaring
import uuid

from lakeguard.core.canonical import ExactTimestampTZ
from lakeguard.core.types import DateType, DecimalType, FieldSpec, IntType, StringType as LGStringType, TimestampType
from lakeguard.core.verdict import Verdict
from lakeguard.oracle.delta_reader import _DELTA_DV_MAGIC, read_delta_table
from lakeguard.oracle.iceberg_reader import read_iceberg_table
from lakeguard.oracle.parquet_reader import audit_parquet_metadata, read_parquet_file_pushdown_free
from lakeguard.oracle.partitions import apply_partition_transform
from lakeguard.oracle.table_state import ReferenceTableState


def test_partitions_spec_transforms() -> None:
    assert apply_partition_transform("identity", 42, IntType(32)) == 42
    assert apply_partition_transform("void", 42, IntType(32)) is None
    assert apply_partition_transform("bucket[16]", 42, IntType(32)) == 14
    assert apply_partition_transform("bucket[16]", "hello", LGStringType()) == 7
    assert apply_partition_transform("truncate[10]", -2147483648, IntType(32)) == -2147483650
    assert apply_partition_transform("year", date(2024, 3, 15), DateType()) == 54
    assert apply_partition_transform("month", date(2024, 3, 15), DateType()) == 650
    assert apply_partition_transform("day", date(2024, 3, 15), DateType()) == 19797
    assert apply_partition_transform("hour", ExactTimestampTZ(3600 * 5 + 123, 0, "us", "UTC"), TimestampType("us", "UTC")) == 5


def test_parquet_audit_int96_and_corruption(tmp_path: Path) -> None:
    # Year 1500 INT96 must decode without int64 nanosecond wraparound
    dt_old = datetime(1500, 5, 1, 12, 30, 45, 123456, tzinfo=timezone.utc)
    p_int96 = tmp_path / "int96.parquet"
    pq.write_table(
        pa.table({"ts": pa.array([dt_old], type=pa.timestamp("us", tz="UTC")), "v": [1.0]}),
        p_int96,
        use_deprecated_int96_timestamps=True,
    )
    audit = audit_parquet_metadata(p_int96)
    assert audit.has_int96
    assert audit.row_group_stats[0][0].column_order == "TYPE_DEFINED_ORDER"
    assert audit.row_group_stats[0][1].nan_count is None
    res = read_parquet_file_pushdown_free(p_int96)
    assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert isinstance(res.rows[0]["ts"], ExactTimestampTZ)
    assert res.rows[0]["ts"].epoch_sec < -14_000_000_000

    # Corrupt Parquet magic -> INCORRECT spec violation
    p_bad = tmp_path / "bad.parquet"
    p_bad.write_bytes(b"NOTPARQUET123456")
    res_bad = read_parquet_file_pushdown_free(p_bad)
    assert res_bad.verdict is Verdict.INCORRECT


def test_iceberg_reader_null_parent_struct_equality_delete_and_seq_rules(tmp_path: Path) -> None:
    wh = tmp_path / "wh"
    wh.mkdir()
    cat = SqlCatalog("t_ice", uri=f"sqlite:///{tmp_path / 'cat.db'}", warehouse=f"file://{wh.as_posix()}")
    try:
        cat.create_namespace("db")
        schema = Schema(
            NestedField(1, "id", IntegerType(), required=False),
            NestedField(
                2,
                "st",
                IceStructType(
                    NestedField(3, "k", IntegerType(), required=False),
                    NestedField(4, "s", StringType(), required=False),
                ),
                required=False,
            ),
        )
        tbl = cat.create_table("db.eq_nested", schema=schema, properties={"format-version": "2"})
        pa_st = pa.struct([pa.field("k", pa.int32()), pa.field("s", pa.string())])
        tbl.append(
            pa.table(
                {
                    "id": pa.array([1, 2, 3], type=pa.int32()),
                    "st": pa.array([None, {"k": None, "s": "x"}, {"k": 7, "s": "y"}], type=pa_st),
                }
            )
        )

        # Commit equality delete at seq=2 targeting st.k = NULL (field_id=3)
        # AND replacement row id=1 at seq=2 (data_seq=2 == del_seq=2 -> MUST SURVIVE!)
        meta = tbl.metadata
        next_seq = meta.next_sequence_number()
        snap_id = meta.new_snapshot_id()
        parent_id = meta.current_snapshot_id
        parent_snap = meta.current_snapshot()
        existing_manifests = parent_snap.manifests(tbl.io) if parent_snap else []
        lp = tbl.location_provider()
        cid = uuid.uuid4()

        def _to_local(uri: str) -> Path:
            if uri.startswith("file:///"):
                return Path(uri[8:])
            if uri.startswith("file://"):
                return Path(uri[7:])
            return Path(uri)

        # Replacement data file at seq=2
        rep_path = lp.new_data_location("rep.parquet")
        rep_local = _to_local(rep_path)
        rep_local.parent.mkdir(parents=True, exist_ok=True)
        rep_tbl = pa.table(
            {
                "id": pa.array([10], type=pa.int32()),
                "st": pa.array([None], type=pa_st),
            },
            schema=pa.schema(
                [
                    pa.field("id", pa.int32(), metadata={"PARQUET:field_id": "1"}),
                    pa.field(
                        "st",
                        pa.struct(
                            [
                                pa.field("k", pa.int32(), metadata={"PARQUET:field_id": "3"}),
                                pa.field("s", pa.string(), metadata={"PARQUET:field_id": "4"}),
                            ]
                        ),
                        metadata={"PARQUET:field_id": "2"},
                    ),
                ]
            ),
        )
        pq.write_table(rep_tbl, rep_local)
        rep_df = DataFile.from_args(
            content=DataFileContent.DATA,
            file_path=rep_path,
            file_format=FileFormat.PARQUET,
            partition=Record(),
            record_count=1,
            file_size_in_bytes=rep_local.stat().st_size,
            spec_id=tbl.spec().spec_id,
        )

        eq_path = lp.new_data_location("eq_del.parquet")
        eq_local = _to_local(eq_path)
        eq_tbl = pa.table(
            {"k": pa.array([None], type=pa.int32())},
            schema=pa.schema([pa.field("k", pa.int32(), metadata={"PARQUET:field_id": "3"})]),
        )
        pq.write_table(eq_tbl, eq_local)
        eq_df = DataFile.from_args(
            content=DataFileContent.EQUALITY_DELETES,
            file_path=eq_path,
            file_format=FileFormat.PARQUET,
            partition=Record(),
            record_count=1,
            file_size_in_bytes=eq_local.stat().st_size,
            spec_id=tbl.spec().spec_id,
            equality_ids=[3],
        )

        class _DelWriter(ManifestWriterV2):
            def content(self) -> ManifestContent:
                return ManifestContent.DELETES

            @property
            def _meta(self) -> dict[str, str]:
                return {**super()._meta, "content": "deletes"}

        dm_path = lp.new_metadata_location(f"{cid}-d.avro")
        with ManifestWriterV2(tbl.spec(), tbl.schema(), tbl.io.new_output(dm_path), snap_id, avro_compression="null") as dw:
            dw.add(
                ManifestEntry.from_args(
                    status=ManifestEntryStatus.ADDED,
                    snapshot_id=snap_id,
                    sequence_number=None,
                    data_file=rep_df,
                )
            )

        em_path = lp.new_metadata_location(f"{cid}-e.avro")
        with _DelWriter(tbl.spec(), tbl.schema(), tbl.io.new_output(em_path), snap_id, avro_compression="null") as ew:
            ew.add(
                ManifestEntry.from_args(
                    status=ManifestEntryStatus.ADDED,
                    snapshot_id=snap_id,
                    sequence_number=None,
                    data_file=eq_df,
                )
            )

        ml_path = lp.new_metadata_location(f"snap-{snap_id}-0-{cid}.avro")
        with write_manifest_list(
            format_version=2,
            output_file=tbl.io.new_output(ml_path),
            snapshot_id=snap_id,
            parent_snapshot_id=parent_id,
            sequence_number=next_seq,
            avro_compression="null",
        ) as mlw:
            mlw.add_manifests([dw.to_manifest_file(), ew.to_manifest_file(), *existing_manifests])

        snap = Snapshot(
            snapshot_id=snap_id,
            parent_snapshot_id=parent_id,
            manifest_list=ml_path,
            sequence_number=next_seq,
            summary=Summary(operation=Operation.DELETE),
            schema_id=meta.current_schema_id,
        )
        with tbl.transaction() as tx:
            tx._updates += (
                AddSnapshotUpdate(snapshot=snap),
                SetSnapshotRefUpdate(
                    snapshot_id=snap_id,
                    parent_snapshot_id=parent_id,
                    ref_name=MAIN_BRANCH,
                    type=SnapshotRefType.BRANCH,
                ),
            )
            tx._requirements += (AssertRefSnapshotId(snapshot_id=parent_id, ref=MAIN_BRANCH),)

        meta_loc = _to_local(tbl.metadata_location)
        tbl_root = _to_local(tbl.location())
        res = read_iceberg_table(meta_loc, table_root=tbl_root)
        assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE
        # Row id=1 (st=None) and id=2 (st={k:None}) MUST BOTH be deleted by LG-001 null-parent expansion!
        # Row id=3 (st={k:7}) and replacement id=10 (seq=2 == del_seq=2) MUST survive!
        ids = sorted(r["id"] for r in res.rows)
        assert ids == [3, 10]
    finally:
        cat.engine.dispose()


def test_delta_reader_partition_empty_string_null_inline_dv_and_unsupported(tmp_path: Path) -> None:
    z85 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#"

    def z85_encode(raw: bytes) -> str:
        out = []
        for i in range(0, len(raw), 4):
            val = struct.unpack(">I", raw[i : i + 4])[0]
            ch = []
            for _ in range(5):
                val, rem = divmod(val, 85)
                ch.append(z85[rem])
            out.append("".join(reversed(ch)))
        return "".join(out)

    dpath = tmp_path / "dt_dv"
    (dpath / "_delta_log").mkdir(parents=True)
    pq.write_table(pa.table({"id": [1, 2, 3, 4]}), dpath / "part-0.parquet")
    sz = (dpath / "part-0.parquet").stat().st_size
    bm = pyroaring.BitMap64([1, 3])
    payload = struct.pack("<I", _DELTA_DV_MAGIC) + bm.serialize()
    enc = z85_encode(payload)

    commits = [
        json.dumps({"protocol": {"minReaderVersion": 3, "minWriterVersion": 7, "readerFeatures": ["deletionVectors"], "writerFeatures": ["deletionVectors"]}}),
        json.dumps(
            {
                "metaData": {
                    "id": "t1",
                    "format": {"provider": "parquet", "options": {}},
                    "schemaString": json.dumps(
                        {
                            "type": "struct",
                            "fields": [
                                {"name": "id", "type": "long", "nullable": True, "metadata": {}},
                                {"name": "p", "type": "string", "nullable": True, "metadata": {}},
                            ],
                        }
                    ),
                    "partitionColumns": ["p"],
                    "configuration": {"delta.enableDeletionVectors": "true"},
                }
            }
        ),
        json.dumps(
            {
                "add": {
                    "path": "part-0.parquet",
                    "partitionValues": {"p": ""},  # "" -> SQL NULL!
                    "size": sz,
                    "modificationTime": 1,
                    "dataChange": True,
                    "stats": json.dumps({"numRecords": 4, "tightBounds": False}),
                    "deletionVector": {
                        "storageType": "i",
                        "pathOrInlineDv": enc,
                        "offset": None,
                        "sizeInBytes": len(payload),
                        "cardinality": 2,
                    },
                }
            }
        ),
    ]
    (dpath / "_delta_log" / "00000000000000000000.json").write_text("\n".join(commits), encoding="utf-8")

    res = read_delta_table(dpath)
    assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert res.snapshot_state is not None and res.snapshot_state.has_non_tight_bounds
    assert res.rows == [{"id": 1, "p": None}, {"id": 3, "p": None}]

    # Unrecognized readerFeature -> UNSUPPORTED
    bad_dt = tmp_path / "dt_unsup"
    (bad_dt / "_delta_log").mkdir(parents=True)
    (bad_dt / "_delta_log" / "00000000000000000000.json").write_text(
        json.dumps({"protocol": {"minReaderVersion": 3, "minWriterVersion": 7, "readerFeatures": ["futureMagicFeature"]}})
        + "\n"
        + commits[1],
        encoding="utf-8",
    )
    assert read_delta_table(bad_dt).verdict is Verdict.UNSUPPORTED


def test_reference_table_state_defaults_and_mutations() -> None:
    st = ReferenceTableState([FieldSpec(1, "id", IntType(64))])
    st.insert([{"id": 1}], file_tag="f0", seq_num=1)
    st.add_column("flag", LGStringType(), initial_default="hist", write_default="curr")
    st.insert([{"id": 2}], file_tag="f1", seq_num=2)
    st.commit_snapshot("s1")
    _, rows = st.rows_for_snapshot("s1")
    assert rows == [{"id": 1, "flag": "hist"}, {"id": 2, "flag": "curr"}]

    # Rollback + monotonic sequence check
    st.commit_snapshot("s2")
    st.insert([{"id": 3}], file_tag="f2", seq_num=3)
    st.rollback_branch("s1")
    assert st.current_sequence_number >= 3


def test_iceberg_path_traversal_containment_and_puffin_dv_decode(tmp_path: Path) -> None:
    from lakeguard.oracle.iceberg_reader import IcebergDataFile, _ICEBERG_DV_MAGIC, _normalize_uri_to_path, _read_puffin_dv_positions
    from lakeguard.core.canonical import SpecViolationError
    import pytest

    tbl_root = tmp_path / "tbl"
    tbl_root.mkdir()
    with pytest.raises(SpecViolationError, match="PATH_TRAVERSAL"):
        _normalize_uri_to_path("../../outside.parquet", tbl_root)

    # Iceberg v3 deletion-vector-v1 Roaring64 blob decoding
    bm = pyroaring.BitMap64([2, 4])
    r64 = bm.serialize()
    inner = struct.pack(">I", _ICEBERG_DV_MAGIC) + r64
    blob = struct.pack(">I", len(inner)) + inner + struct.pack(">I", 0)
    puffin_path = tbl_root / "dv.puffin"
    puffin_path.write_bytes(blob)
    df = IcebergDataFile(
        file_path=puffin_path,
        raw_file_path=str(puffin_path),
        content="POSITION_DELETES",
        file_format="PUFFIN",
        spec_id=0,
        partition=(),
        record_count=2,
        file_size_in_bytes=len(blob),
        data_seq=2,
        referenced_data_file=str(tbl_root / "data.parquet"),
        content_offset=0,
        content_size_in_bytes=len(blob),
    )
    assert _read_puffin_dv_positions(df) == {2, 4}
