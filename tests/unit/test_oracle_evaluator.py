"""Unit tests for lakeguard.oracle.query_ast and lakeguard.oracle.evaluator."""

from __future__ import annotations

from decimal import Decimal

from lakeguard.core.types import BoolType, DecimalType, FieldSpec, FloatType, IntType, SchemaSpec, StringType, StructType
from lakeguard.core.verdict import NaNPolicy, Verdict
from lakeguard.oracle.evaluator import evaluate_query
from lakeguard.oracle.query_ast import (
    AggItem,
    AggregateNode,
    BinaryOp,
    ColRef,
    DistinctNode,
    FilterNode,
    GetField,
    IsDistinctFrom,
    IsNan,
    JoinNode,
    LimitNode,
    Literal,
    OrderByItem,
    ProjectItem,
    ProjectNode,
    ScanNode,
    SortNode,
    UnaryOp,
    UnionAllNode,
)


def test_evaluator_empty_global_aggregate_and_fp_sum_rules() -> None:
    schema = SchemaSpec(
        fields=(
            FieldSpec(1, "id", IntType(64)),
            FieldSpec(2, "f", FloatType(64)),
            FieldSpec(3, "d", DecimalType(10, 2)),
        )
    )
    # Empty relation global scalar aggregate -> 1 row (COUNT(*)=0, SUM/MIN/MAX=NULL)
    q_global = AggregateNode(
        child=FilterNode(ScanNode("t"), BinaryOp(">", ColRef("id"), Literal(100))),
        group_by=(),
        aggregations=(
            AggItem("COUNT", None, "cnt"),
            AggItem("SUM", ColRef("d"), "sum_d"),
            AggItem("MIN", ColRef("id"), "min_id"),
        ),
    )
    res_empty = evaluate_query(q_global, {"t": (schema, [])})
    assert res_empty.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert res_empty.rows == [{"cnt": 0, "sum_d": None, "min_id": None}]

    # Empty relation WITH GROUP BY -> 0 rows
    q_grouped = AggregateNode(
        child=ScanNode("t"),
        group_by=(ColRef("id"),),
        aggregations=(AggItem("COUNT", None, "cnt"),),
    )
    res_grp_empty = evaluate_query(q_grouped, {"t": (schema, [])})
    assert res_grp_empty.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert res_grp_empty.rows == []

    # Floating-point SUM/AVG -> UNSUPPORTED by default, interval bounds when enabled
    q_fp_sum = AggregateNode(
        child=ScanNode("t"),
        group_by=(),
        aggregations=(AggItem("SUM", ColRef("f"), "s_f"),),
    )
    rows = [{"id": 1, "f": 1e16, "d": Decimal("1.10")}, {"id": 2, "f": 1.0, "d": Decimal("2.25")}]
    assert evaluate_query(q_fp_sum, {"t": (schema, rows)}).verdict is Verdict.UNSUPPORTED
    res_iv = evaluate_query(q_fp_sum, {"t": (schema, rows)}, allow_fp_agg_interval=True)
    assert res_iv.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert "s_f" in res_iv.fp_intervals

    # Exact decimal SUM
    q_dec_sum = AggregateNode(
        child=ScanNode("t"),
        group_by=(),
        aggregations=(AggItem("SUM", ColRef("d"), "s_d"),),
    )
    res_dec = evaluate_query(q_dec_sum, {"t": (schema, rows)})
    assert res_dec.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert res_dec.rows == [{"s_d": Decimal("3.35")}]


def test_evaluator_joins_nested_nan_distinct_and_limit() -> None:
    st_t = StructType((FieldSpec(10, "k", IntType(32)),))
    lsch = SchemaSpec((FieldSpec(1, "id", IntType(64)), FieldSpec(2, "v", FloatType(64)), FieldSpec(3, "st", st_t)))
    rsch = SchemaSpec((FieldSpec(4, "rid", IntType(64)), FieldSpec(5, "tag", StringType())))
    lrows = [
        {"id": 1, "v": float("nan"), "st": None},
        {"id": 2, "v": 2.0, "st": {"k": 5}},
        {"id": 3, "v": None, "st": {"k": None}},
    ]
    rrows = [{"rid": 2, "tag": "matched"}]

    # Semi join + Filter IS NAN + GetField
    q_semi = JoinNode(
        left=ScanNode("l"),
        right=ScanNode("r"),
        join_type="semi",
        condition=BinaryOp("=", ColRef("id"), ColRef("rid")),
    )
    res_semi = evaluate_query(q_semi, {"l": (lsch, lrows), "r": (rsch, rrows)})
    assert res_semi.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert [r["id"] for r in res_semi.rows] == [2]

    # IS NAN and IS DISTINCT FROM
    q_flt = ProjectNode(
        child=FilterNode(
            ScanNode("l"),
            BinaryOp(
                "OR",
                IsNan(ColRef("v")),
                UnaryOp("NOT", IsDistinctFrom(GetField(ColRef("st"), "k"), Literal(None, IntType(32)))),
            ),
        ),
        items=(ProjectItem(ColRef("id"), "id"),),
    )
    res_flt = evaluate_query(q_flt, {"l": (lsch, lrows)}, nan_policy=NaNPolicy.IEEE_754)
    assert res_flt.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert sorted(r["id"] for r in res_flt.rows) == [1, 3]

    # Distinct + UnionAll + Sort + Limit
    q_lim = LimitNode(
        SortNode(
            DistinctNode(UnionAllNode(ProjectNode(ScanNode("l"), (ProjectItem(ColRef("id"), "id"),)), ProjectNode(ScanNode("l"), (ProjectItem(ColRef("id"), "id"),)))),
            (OrderByItem(ColRef("id"), ascending=False),),
        ),
        limit=2,
    )
    res_lim = evaluate_query(q_lim, {"l": (lsch, lrows)})
    assert res_lim.verdict is Verdict.VERIFIED_WITHIN_SCOPE
    assert [r["id"] for r in res_lim.rows] == [3, 2]
