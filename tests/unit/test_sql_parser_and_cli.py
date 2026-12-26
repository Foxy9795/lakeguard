from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lakeguard.cli import main
from lakeguard.core.verdict import Verdict
from lakeguard.oracle.query_ast import (
    AggregateNode,
    Cast,
    DateTrunc,
    DistinctNode,
    FilterNode,
    GetField,
    IsNan,
    JoinNode,
    LimitNode,
    ProjectNode,
    ScanNode,
    SortNode,
    UnionAllNode,
)
from lakeguard.adapters import TableRef, get_adapter
from lakeguard.oracle.evaluator import evaluate_query
from lakeguard.core.types import BoolType, FieldSpec, IntType, SchemaSpec, StringType
from lakeguard.sql_parser import UnsupportedSQLSyntaxError, parse_sql_to_ast


def test_sql_parser_supported_queries() -> None:
    ast1 = parse_sql_to_ast("SELECT id, x + 1 AS x1 FROM t WHERE x > 0 AND x IS NOT NULL")
    assert isinstance(ast1, ProjectNode)
    assert isinstance(ast1.child, FilterNode)
    assert isinstance(ast1.child.child, ScanNode)

    ast2 = parse_sql_to_ast(
        "SELECT grp, COUNT(*) AS n, SUM(v) AS s FROM t GROUP BY grp ORDER BY n DESC NULLS LAST LIMIT 5"
    )
    assert isinstance(ast2, LimitNode)
    assert ast2.limit == 5
    assert isinstance(ast2.child, SortNode)
    assert isinstance(ast2.child.child, AggregateNode)

    ast3 = parse_sql_to_ast(
        "SELECT DISTINCT CAST(a AS DOUBLE), DATE_TRUNC('day', ts) AS d, s.inner, ISNAN(f) FROM t"
    )
    assert isinstance(ast3, DistinctNode)
    assert isinstance(ast3.child, ProjectNode)
    exprs = [it.expr for it in ast3.child.items]
    assert isinstance(exprs[0], Cast)
    assert isinstance(exprs[1], DateTrunc)
    assert isinstance(exprs[2], GetField)
    assert isinstance(exprs[3], IsNan)

    ast4 = parse_sql_to_ast("SELECT id FROM t UNION ALL SELECT id FROM t")
    assert isinstance(ast4, UnionAllNode)

    ast5 = parse_sql_to_ast("SELECT a.id, b.tag AS btag, CAST(a.flag AS BOOLEAN) FROM t1 a INNER JOIN t2 b ON a.id = b.id ORDER BY a.id")
    assert isinstance(ast5, SortNode)
    assert isinstance(ast5.child, ProjectNode)
    assert isinstance(ast5.child.child, JoinNode)
    assert isinstance(ast5.child.items[2].expr, Cast)
    assert ast5.child.items[2].expr.target_type == BoolType()


def test_qualified_join_evaluator_and_engines_end_to_end(tmp_path: Path) -> None:
    p1 = tmp_path / "left.parquet"
    p2 = tmp_path / "right.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "v": [10, 20, 30]}), p1)
    pq.write_table(pa.table({"id": [2, 3, 4], "tag": ["x", "y", "z"]}), p2)

    q = parse_sql_to_ast(
        "SELECT a.id, a.v, b.tag AS btag FROM left_t a INNER JOIN right_t b ON a.id = b.id ORDER BY a.id"
    )
    tables = {
        "left_t": (
            SchemaSpec((FieldSpec(1, "id", IntType(64)), FieldSpec(2, "v", IntType(64)))),
            [{"id": 1, "v": 10}, {"id": 2, "v": 20}, {"id": 3, "v": 30}],
        ),
        "right_t": (
            SchemaSpec((FieldSpec(1, "id", IntType(64)), FieldSpec(2, "tag", StringType()))),
            [{"id": 2, "tag": "x"}, {"id": 3, "tag": "y"}, {"id": 4, "tag": "z"}],
        ),
    }
    ev = evaluate_query(q, tables)
    assert ev.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert ev.rows == [{"id": 2, "v": 20, "btag": "x"}, {"id": 3, "v": 30, "btag": "y"}]

    for eng in ("duckdb", "datafusion"):
        res = get_adapter(eng).execute(
            q,
            {"left_t": TableRef("parquet", str(p1)), "right_t": TableRef("parquet", str(p2))},
        )
        assert res.verdict is Verdict.VERIFIED_WITHIN_SCOPE, res.detail
        assert res.table is not None
        assert res.table.to_pylist() == [{"id": 2, "v": 20, "btag": "x"}, {"id": 3, "v": 30, "btag": "y"}]


@pytest.mark.parametrize(
    "bad_sql",
    [
        "",
        "   ",
        "WITH c AS (SELECT * FROM t) SELECT * FROM c",
        "SELECT grp, COUNT(*) FROM t GROUP BY grp HAVING COUNT(*) > 1",
        "SELECT COUNT(*) OVER (PARTITION BY grp) FROM t",
        "SELECT id FROM t UNION SELECT id FROM t",
        "SELECT CASE WHEN x > 0 THEN 1 ELSE 0 END FROM t",
        "SELECT id FROM t WHERE id IN (1, 2, 3)",
        "SELECT id FROM t WHERE id BETWEEN 1 AND 5",
        "SELECT id FROM t WHERE s LIKE '%abc%'",
        "SELECT FOO(x) FROM t",
        "SELECT * FROM t WINDOW w AS (ORDER BY id)",
        "SELECT * FROM t SELECT",
    ],
)
def test_sql_parser_rejects_unsupported_fail_closed(bad_sql: str) -> None:
    with pytest.raises(UnsupportedSQLSyntaxError):
        parse_sql_to_ast(bad_sql)


def test_cli_capabilities_audit_verify_minimize_replay(tmp_path: Path, capsys) -> None:
    rc_cap = main(["capabilities", "--json"])
    assert rc_cap == 0
    caps = json.loads(capsap := capsys.readouterr().out)
    assert {"duckdb", "polars", "pyarrow", "pyiceberg", "deltalake", "datafusion"}.issubset(caps.keys())

    # 1. Valid Parquet verification via CLI -> exit 0
    p_ok = tmp_path / "ok.parquet"
    pq.write_table(pa.table({"id": [1, 2, 3], "v": [10, 20, 30]}), p_ok)

    rc_aud = main(["audit-file", str(p_ok), "--query", "SELECT id, v FROM t WHERE v > 10", "--json"])
    assert rc_aud == 0
    aud_json = json.loads(capsys.readouterr().out)
    assert aud_json["files_audited"] == 1
    assert aud_json["has_int96"] is False

    rc_ok = main(
        [
            "verify",
            "--engine",
            "duckdb,polars",
            "--table",
            str(p_ok),
            "--query",
            "SELECT id, v FROM t WHERE v >= 20 ORDER BY id",
            "--cache-db",
            str(tmp_path / "cache.sqlite"),
            "--strict-exact",
            "--json",
        ]
    )
    assert rc_ok == 0
    ver_ok = json.loads(capsys.readouterr().out)
    assert ver_ok["verdict"] == Verdict.VERIFIED_WITHIN_SCOPE.value

    # 2. Unsupported SQL via CLI -> exit 3 (never exit 0)
    rc_unsup = main(
        [
            "verify",
            "--engine",
            "duckdb",
            "--table",
            str(p_ok),
            "--query",
            "SELECT id FROM t WHERE id IN (1, 2)",
            "--json",
        ]
    )
    assert rc_unsup == 3
    unsup_json = json.loads(capsys.readouterr().out)
    assert unsup_json["verdict"] == Verdict.UNSUPPORTED.value

    # 3. Real silent error via CLI: DuckDB IEEE-754 NaN > 0 mismatch -> exit 2 + minimize + capsule + replay
    p_nan = tmp_path / "nan_trap.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [1, 2, 3, 4],
                "x": pa.array([1.0, float("nan"), -2.0, 3.0], type=pa.float64()),
                "pad": ["a", "b", "c", "d"],
            }
        ),
        p_nan,
    )
    cap_dir = tmp_path / "cap_nan"
    rc_fail = main(
        [
            "verify",
            "--engine",
            "duckdb",
            "--table",
            str(p_nan),
            "--query",
            "SELECT id, x FROM t WHERE x > 0.0",
            "--nan-policy",
            "ieee754",
            "--minimize",
            "--capsule-out",
            str(cap_dir),
            "--json",
        ]
    )
    assert rc_fail == 2
    fail_json = json.loads(capsys.readouterr().out)
    assert fail_json["verdict"] == Verdict.INCORRECT.value
    assert (cap_dir / "manifest.json").exists()

    rc_rep = main(["replay", str(cap_dir), "--engine", "duckdb", "--json"])
    assert rc_rep == 0
    rep_json = json.loads(capsys.readouterr().out)
    assert rep_json["checksums_valid"] is True
    assert rep_json["reproduced"] is True
    assert rep_json["actual_verdict"] == Verdict.INCORRECT.value

    # 4. Guard protect mode on NaN query rewrites safely -> exit 0 without fallback
    rc_guard_nan = main(
        [
            "verify",
            "--engine",
            "duckdb",
            "--table",
            str(p_nan),
            "--query",
            "SELECT id, x FROM t WHERE x > 0.0",
            "--nan-policy",
            "ieee754",
            "--guard",
            "protect",
            "--json",
        ]
    )
    assert rc_guard_nan == 0
    guard_nan_json = json.loads(capsys.readouterr().out)
    assert guard_nan_json["verdict"] == Verdict.VERIFIED_WITHIN_SCOPE.value
    assert guard_nan_json["decision"] == "MITIGATE"
    assert guard_nan_json["used_reference_fallback"] is False

    # 5. INT96 standalone audit + protect fallback
    p_int96 = tmp_path / "int96_sat.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [1, 2],
                "ts": pa.array(
                    [
                        datetime(1990, 1, 1, tzinfo=timezone.utc),
                        datetime(2350, 1, 1, tzinfo=timezone.utc),
                    ],
                    type=pa.timestamp("us", tz="UTC"),
                ),
            }
        ),
        p_int96,
        use_deprecated_int96_timestamps=True,
    )
    rc_aud_96 = main(["audit-file", str(p_int96), "--json"])
    assert rc_aud_96 == 0
    assert json.loads(capsys.readouterr().out)["has_int96"] is True

    rc_guard = main(
        [
            "verify",
            "--engine",
            "polars",
            "--table",
            str(p_int96),
            "--query",
            "SELECT id, ts FROM t",
            "--guard",
            "protect",
            "--fallback",
            "--json",
        ]
    )
    assert rc_guard == 0
    guard_json = json.loads(capsys.readouterr().out)
    assert guard_json["used_reference_fallback"] is True
