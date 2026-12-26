"""Fail-closed SQL parser mapping scoped SQL queries into `F_ref` `QueryNode` ASTs."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re
from typing import Any

from lakeguard.core.multiset import SortKey
from lakeguard.core.types import BoolType, DateType, DecimalType, FloatType, IntType, LogicalType, StringType, TimestampType
from lakeguard.oracle.query_ast import (
    AggItem,
    AggregateNode,
    BinaryOp,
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
    UnsupportedExpr,
)


class UnsupportedSQLSyntaxError(ValueError):
    """Raised when SQL falls outside LakeGuard's formally supported F_ref fragment."""


@dataclass(frozen=True, slots=True)
class _Tok:
    kind: str  # KW, IDENT, NUM, STR, OP, LP, RP, COMMA, DOT, STAR, EOF
    val: str
    pos: int


_KEYWORDS = frozenset(
    {
        "SELECT",
        "DISTINCT",
        "FROM",
        "AS",
        "WHERE",
        "GROUP",
        "BY",
        "ORDER",
        "ASC",
        "DESC",
        "NULLS",
        "FIRST",
        "LAST",
        "LIMIT",
        "OFFSET",
        "AND",
        "OR",
        "NOT",
        "IS",
        "NULL",
        "NAN",
        "FROM",
        "JOIN",
        "INNER",
        "LEFT",
        "RIGHT",
        "FULL",
        "OUTER",
        "CROSS",
        "SEMI",
        "ANTI",
        "ON",
        "UNION",
        "ALL",
        "TRUE",
        "FALSE",
        "CAST",
        "COALESCE",
        "COUNT",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
        "BOOL_AND",
        "BOOL_OR",
        "DATE_TRUNC",
        "ISNAN",
        "HAVING",
        "WINDOW",
        "OVER",
        "WITH",
        "CASE",
        "WHEN",
        "IN",
        "EXISTS",
        "BETWEEN",
        "LIKE",
        "ILIKE",
    }
)


def _tokenize(sql: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if ch == ";":
            i += 1
            continue
        if ch == "(":
            tokens.append(_Tok("LP", "(", i))
            i += 1
            continue
        if ch == ")":
            tokens.append(_Tok("RP", ")", i))
            i += 1
            continue
        if ch == ",":
            tokens.append(_Tok("COMMA", ",", i))
            i += 1
            continue
        if ch == ".":
            tokens.append(_Tok("DOT", ".", i))
            i += 1
            continue
        if ch == "*":
            tokens.append(_Tok("STAR", "*", i))
            i += 1
            continue
        if sql[i : i + 2] in ("<>", "!=", "<=", ">="):
            tokens.append(_Tok("OP", sql[i : i + 2], i))
            i += 2
            continue
        if ch in ("=", "<", ">", "+", "-", "/"):
            tokens.append(_Tok("OP", ch, i))
            i += 1
            continue
        if ch == "'":
            start = i
            i += 1
            buf: list[str] = []
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    break
                buf.append(sql[i])
                i += 1
            if i >= n or sql[i] != "'":
                raise UnsupportedSQLSyntaxError(f"Unterminated string literal at {start}")
            i += 1
            tokens.append(_Tok("STR", "".join(buf), start))
            continue
        if ch == '"':
            start = i
            i += 1
            buf = []
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        buf.append('"')
                        i += 2
                        continue
                    break
                buf.append(sql[i])
                i += 1
            if i >= n or sql[i] != '"':
                raise UnsupportedSQLSyntaxError(f"Unterminated quoted identifier at {start}")
            i += 1
            tokens.append(_Tok("IDENT", "".join(buf), start))
            continue
        if ch.isdigit():
            start = i
            while i < n and (sql[i].isdigit() or sql[i] == "."):
                i += 1
            if i < n and sql[i] in ("e", "E"):
                i += 1
                if i < n and sql[i] in ("+", "-"):
                    i += 1
                while i < n and sql[i].isdigit():
                    i += 1
            tokens.append(_Tok("NUM", sql[start:i], start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
            word = sql[start:i]
            up = word.upper()
            tokens.append(_Tok("KW" if up in _KEYWORDS else "IDENT", up if up in _KEYWORDS else word, start))
            continue
        raise UnsupportedSQLSyntaxError(f"Unexpected character {ch!r} at pos {i}")
    tokens.append(_Tok("EOF", "", n))
    return tokens


def _collect_table_aliases(node: QueryNode) -> set[str]:
    if isinstance(node, ScanNode):
        return {node.alias} if node.alias else {node.table_name}
    if isinstance(node, JoinNode):
        return _collect_table_aliases(node.left) | _collect_table_aliases(node.right)
    if isinstance(node, (FilterNode, ProjectNode, AggregateNode, DistinctNode, SortNode, LimitNode)):
        return _collect_table_aliases(node.child)
    if isinstance(node, UnionAllNode):
        return _collect_table_aliases(node.left) | _collect_table_aliases(node.right)
    return set()


def _resolve_expr_aliases(expr: Expr, aliases: set[str]) -> Expr:
    if not aliases:
        return expr
    if isinstance(expr, GetField):
        chain: list[str] = [expr.field_name]
        cur = expr.expr
        while isinstance(cur, GetField):
            chain.append(cur.field_name)
            cur = cur.expr
        if isinstance(cur, ColRef) and cur.qualifier is None and cur.name in aliases:
            chain.reverse()
            out: Expr = ColRef(name=chain[0], qualifier=cur.name)
            for seg in chain[1:]:
                out = GetField(expr=out, field_name=seg)
            return out
        return GetField(expr=_resolve_expr_aliases(expr.expr, aliases), field_name=expr.field_name)
    if isinstance(expr, UnaryOp):
        return UnaryOp(op=expr.op, expr=_resolve_expr_aliases(expr.expr, aliases))
    if isinstance(expr, BinaryOp):
        return BinaryOp(op=expr.op, left=_resolve_expr_aliases(expr.left, aliases), right=_resolve_expr_aliases(expr.right, aliases))
    if isinstance(expr, (IsNull, IsNotNull, IsNan, IsNotNan)):
        return type(expr)(_resolve_expr_aliases(expr.expr, aliases))
    if isinstance(expr, (IsDistinctFrom, IsNotDistinctFrom)):
        return type(expr)(_resolve_expr_aliases(expr.left, aliases), _resolve_expr_aliases(expr.right, aliases))
    if isinstance(expr, Coalesce):
        return Coalesce(exprs=tuple(_resolve_expr_aliases(e, aliases) for e in expr.exprs))
    if isinstance(expr, Cast):
        return Cast(expr=_resolve_expr_aliases(expr.expr, aliases), target_type=expr.target_type)
    if isinstance(expr, DateTrunc):
        return DateTrunc(unit=expr.unit, expr=_resolve_expr_aliases(expr.expr, aliases))
    return expr


def _resolve_node_aliases(node: QueryNode, aliases: set[str] | None = None) -> QueryNode:
    eff = aliases if aliases is not None else _collect_table_aliases(node)
    if isinstance(node, FilterNode):
        return FilterNode(child=_resolve_node_aliases(node.child, eff), predicate=_resolve_expr_aliases(node.predicate, eff))
    if isinstance(node, JoinNode):
        l_al = _collect_table_aliases(node.left)
        r_al = _collect_table_aliases(node.right)
        cond = _resolve_expr_aliases(node.condition, l_al | r_al) if node.condition is not None else None
        return JoinNode(left=_resolve_node_aliases(node.left, l_al), right=_resolve_node_aliases(node.right, r_al), join_type=node.join_type, condition=cond)
    if isinstance(node, ProjectNode):
        return ProjectNode(
            child=_resolve_node_aliases(node.child, eff),
            items=tuple(ProjectItem(expr=_resolve_expr_aliases(it.expr, eff), alias=it.alias) for it in node.items),
        )
    if isinstance(node, AggregateNode):
        return AggregateNode(
            child=_resolve_node_aliases(node.child, eff),
            group_by=tuple(_resolve_expr_aliases(g, eff) for g in node.group_by),
            aggregations=tuple(
                AggItem(func=a.func, expr=_resolve_expr_aliases(a.expr, eff) if a.expr is not None else None, alias=a.alias, distinct=a.distinct)
                for a in node.aggregations
            ),
            group_by_aliases=node.group_by_aliases,
        )
    if isinstance(node, DistinctNode):
        return DistinctNode(child=_resolve_node_aliases(node.child, eff))
    if isinstance(node, SortNode):
        return SortNode(
            child=_resolve_node_aliases(node.child, eff),
            order_by=tuple(OrderByItem(expr=_resolve_expr_aliases(ob.expr, eff), ascending=ob.ascending, nulls_first=ob.nulls_first) for ob in node.order_by),
        )
    if isinstance(node, LimitNode):
        return LimitNode(child=_resolve_node_aliases(node.child, eff), limit=node.limit, offset=node.offset)
    if isinstance(node, UnionAllNode):
        return UnionAllNode(left=_resolve_node_aliases(node.left), right=_resolve_node_aliases(node.right))
    return node


class _Parser:
    def __init__(self, toks: list[_Tok]) -> None:
        self.toks = toks
        self.pos = 0

    def peek(self, off: int = 0) -> _Tok:
        idx = self.pos + off
        return self.toks[idx] if idx < len(self.toks) else self.toks[-1]

    def match(self, kind: str, val: str | None = None) -> _Tok | None:
        t = self.peek()
        if t.kind == kind and (val is None or t.val == val):
            self.pos += 1
            return t
        return None

    def expect(self, kind: str, val: str | None = None) -> _Tok:
        t = self.match(kind, val)
        if t is None:
            got = self.peek()
            raise UnsupportedSQLSyntaxError(f"Expected {kind} {val or ''}, got {got.kind} {got.val!r} at pos {got.pos}")
        return t

    def parse_query(self) -> QueryNode:
        if self.peek().kind == "KW" and self.peek().val == "WITH":
            raise UnsupportedSQLSyntaxError("CTE (WITH ...) queries are outside F_ref")
        left = self._parse_select_core()
        while self.match("KW", "UNION"):
            if not self.match("KW", "ALL"):
                raise UnsupportedSQLSyntaxError("UNION (distinct deduplication) outside F_ref; use UNION ALL or DISTINCT")
            right = self._parse_select_core()
            left = UnionAllNode(left=left, right=right)
        left = self._parse_order_limit(left)
        if self.peek().kind != "EOF":
            raise UnsupportedSQLSyntaxError(f"Trailing unexpected token {self.peek().val!r} at pos {self.peek().pos}")
        return _resolve_node_aliases(left)

    def _parse_select_core(self) -> QueryNode:
        self.expect("KW", "SELECT")
        is_distinct = self.match("KW", "DISTINCT") is not None

        # Parse select list
        select_all = False
        proj_items: list[tuple[Expr | None, str | None, AggItem | None]] = []
        if self.match("STAR"):
            select_all = True
        else:
            while True:
                item = self._parse_select_item()
                proj_items.append(item)
                if not self.match("COMMA"):
                    break

        self.expect("KW", "FROM")
        base_node = self._parse_from_clause()

        if self.match("KW", "WHERE"):
            pred = self._parse_expr()
            base_node = FilterNode(child=base_node, predicate=pred)

        if self.match("KW", "HAVING"):
            raise UnsupportedSQLSyntaxError("HAVING clause outside F_ref")
        if self.match("KW", "WINDOW"):
            raise UnsupportedSQLSyntaxError("WINDOW clause outside F_ref")

        has_group_by = False
        group_exprs: list[Expr] = []
        if self.match("KW", "GROUP"):
            self.expect("KW", "BY")
            has_group_by = True
            while True:
                group_exprs.append(self._parse_expr())
                if not self.match("COMMA"):
                    break
            if self.match("KW", "HAVING"):
                raise UnsupportedSQLSyntaxError("HAVING clause outside F_ref")

        has_aggs = any(a is not None for _, _, a in proj_items)
        if has_group_by or has_aggs:
            if select_all:
                raise UnsupportedSQLSyntaxError("SELECT * cannot be combined with GROUP BY")
            agg_specs: list[AggItem] = []
            gb_aliases: list[str] = []
            gb_seen_count = 0
            for expr, alias, agg in proj_items:
                if agg is not None:
                    agg_specs.append(agg)
                else:
                    assert expr is not None
                    gb_seen_count += 1
                    gb_aliases.append(alias or (expr.name if isinstance(expr, ColRef) else f"gb_{gb_seen_count}"))
            if len(group_exprs) > len(gb_aliases):
                # Allow unnamed group-by cols if fewer projected
                for k in range(len(gb_aliases), len(group_exprs)):
                    ge = group_exprs[k]
                    gb_aliases.append(ge.name if isinstance(ge, ColRef) else f"gb_{k+1}")
            node: QueryNode = AggregateNode(
                child=base_node,
                group_by=tuple(group_exprs),
                aggregations=tuple(agg_specs),
                group_by_aliases=tuple(gb_aliases[: len(group_exprs)]) if group_exprs else None,
            )
        elif not select_all:
            # Check for plain scan-level column selection vs computed projection
            plain_cols: list[str] = []
            all_plain = True
            pitems: list[ProjectItem] = []
            for idx, (expr, alias, _) in enumerate(proj_items):
                assert expr is not None
                out_name = alias or (expr.name if isinstance(expr, ColRef) else (expr.field_name if isinstance(expr, GetField) else f"col_{idx}"))
                pitems.append(ProjectItem(expr=expr, alias=out_name))
                if isinstance(expr, ColRef) and expr.qualifier is None and (alias is None or alias == expr.name):
                    plain_cols.append(expr.name)
                else:
                    all_plain = False
            if all_plain and isinstance(base_node, ScanNode) and base_node.columns is None:
                node = ScanNode(table_name=base_node.table_name, alias=base_node.alias, columns=tuple(plain_cols))
            else:
                node = ProjectNode(child=base_node, items=tuple(pitems))
        else:
            node = base_node

        if is_distinct:
            node = DistinctNode(child=node)
        return node

    def _parse_select_item(self) -> tuple[Expr | None, str | None, AggItem | None]:
        t = self.peek()
        if t.kind == "KW" and t.val in ("COUNT", "SUM", "AVG", "MIN", "MAX", "BOOL_AND", "BOOL_OR"):
            fn = self.toks[self.pos].val
            self.pos += 1
            self.expect("LP")
            if fn == "COUNT" and self.match("STAR"):
                self.expect("RP")
                if self.match("KW", "OVER"):
                    raise UnsupportedSQLSyntaxError("Window aggregate OVER(...) outside F_ref")
                alias = self._parse_optional_alias() or "count_star"
                return None, alias, AggItem("COUNT", None, alias, False)
            dist = self.match("KW", "DISTINCT") is not None
            arg = self._parse_expr()
            self.expect("RP")
            if self.match("KW", "OVER"):
                raise UnsupportedSQLSyntaxError("Window aggregate OVER(...) outside F_ref")
            alias = self._parse_optional_alias() or f"{fn.lower()}_{arg.name if isinstance(arg, ColRef) else 'expr'}"
            eff_fn = "COUNT_COL" if fn == "COUNT" else fn
            return None, alias, AggItem(eff_fn, arg, alias, dist)  # type: ignore[arg-type]

        expr = self._parse_expr()
        alias = self._parse_optional_alias()
        return expr, alias, None

    def _parse_optional_alias(self) -> str | None:
        if self.match("KW", "AS"):
            return self._expect_ident_val()
        t = self.peek()
        if t.kind == "IDENT":
            self.pos += 1
            return t.val
        return None

    def _expect_ident_val(self) -> str:
        t = self.peek()
        if t.kind in ("IDENT", "KW"):
            self.pos += 1
            return t.val
        raise UnsupportedSQLSyntaxError(f"Expected identifier, got {t.kind} {t.val!r} at pos {t.pos}")

    def _parse_from_clause(self) -> QueryNode:
        if self.match("LP"):
            if self.peek().kind == "KW" and self.peek().val == "SELECT":
                sub = self.parse_query() if False else self._parse_select_core()
                sub = self._parse_order_limit(sub)
                self.expect("RP")
                self._parse_optional_alias()
                left: QueryNode = sub
            else:
                raise UnsupportedSQLSyntaxError("Parenthesized FROM expression not supported")
        else:
            tname = self._expect_ident_val()
            alias = self._parse_optional_alias()
            left = ScanNode(table_name=tname, alias=alias)

        while True:
            jt: str | None = None
            if self.match("KW", "INNER"):
                self.expect("KW", "JOIN")
                jt = "inner"
            elif self.match("KW", "LEFT"):
                self.match("KW", "OUTER")
                if self.match("KW", "SEMI"):
                    self.expect("KW", "JOIN")
                    jt = "semi"
                elif self.match("KW", "ANTI"):
                    self.expect("KW", "JOIN")
                    jt = "anti"
                else:
                    self.expect("KW", "JOIN")
                    jt = "left"
            elif self.match("KW", "RIGHT"):
                self.match("KW", "OUTER")
                self.expect("KW", "JOIN")
                jt = "right"
            elif self.match("KW", "FULL"):
                self.match("KW", "OUTER")
                self.expect("KW", "JOIN")
                jt = "full"
            elif self.match("KW", "CROSS"):
                self.expect("KW", "JOIN")
                jt = "cross"
            elif self.match("KW", "SEMI"):
                self.expect("KW", "JOIN")
                jt = "semi"
            elif self.match("KW", "ANTI"):
                self.expect("KW", "JOIN")
                jt = "anti"
            elif self.match("KW", "JOIN"):
                jt = "inner"

            if jt is None:
                break

            r_name = self._expect_ident_val()
            r_alias = self._parse_optional_alias()
            right = ScanNode(table_name=r_name, alias=r_alias)
            cond: Expr | None = None
            if jt != "cross":
                self.expect("KW", "ON")
                cond = self._parse_expr()
            left = JoinNode(left=left, right=right, join_type=jt, condition=cond)  # type: ignore[arg-type]
        return left

    def _parse_order_limit(self, node: QueryNode) -> QueryNode:
        if self.match("KW", "ORDER"):
            self.expect("KW", "BY")
            obs: list[OrderByItem] = []
            while True:
                e = self._parse_expr()
                asc = True
                if self.match("KW", "DESC"):
                    asc = False
                else:
                    self.match("KW", "ASC")
                nf: bool | None = None
                if self.match("KW", "NULLS"):
                    if self.match("KW", "FIRST"):
                        nf = True
                    else:
                        self.expect("KW", "LAST")
                        nf = False
                obs.append(OrderByItem(expr=e, ascending=asc, nulls_first=nf))
                if not self.match("COMMA"):
                    break
            node = SortNode(child=node, order_by=tuple(obs))

        if self.match("KW", "LIMIT"):
            lim_t = self.expect("NUM")
            lim_val = int(lim_t.val)
            off_val = 0
            if self.match("KW", "OFFSET"):
                off_val = int(self.expect("NUM").val)
            node = LimitNode(child=node, limit=lim_val, offset=off_val)
        return node

    def _parse_expr(self) -> Expr:
        return self._parse_or()

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self.match("KW", "OR"):
            left = BinaryOp("OR", left, self._parse_and())
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_not()
        while self.match("KW", "AND"):
            left = BinaryOp("AND", left, self._parse_not())
        return left

    def _parse_not(self) -> Expr:
        if self.match("KW", "NOT"):
            return UnaryOp("NOT", self._parse_not())
        return self._parse_cmp()

    def _parse_cmp(self) -> Expr:
        left = self._parse_add()
        if self.match("KW", "IS"):
            neg = self.match("KW", "NOT") is not None
            if self.match("KW", "NULL"):
                return IsNotNull(left) if neg else IsNull(left)
            if self.match("KW", "NAN"):
                return IsNotNan(left) if neg else IsNan(left)
            if self.match("KW", "DISTINCT"):
                self.expect("KW", "FROM")
                right = self._parse_add()
                return IsNotDistinctFrom(left, right) if neg else IsDistinctFrom(left, right)
            raise UnsupportedSQLSyntaxError("Unsupported IS ... predicate")
        t = self.peek()
        if t.kind == "OP" and t.val in ("=", "!=", "<>", "<", "<=", ">", ">="):
            self.pos += 1
            op_s = "!=" if t.val == "<>" else t.val
            return BinaryOp(op_s, left, self._parse_add())  # type: ignore[arg-type]
        if self.peek().kind == "KW" and self.peek().val in ("IN", "BETWEEN", "LIKE", "ILIKE"):
            raise UnsupportedSQLSyntaxError(f"Operator {self.peek().val} is outside F_ref core SQL parser")
        return left

    def _parse_add(self) -> Expr:
        left = self._parse_mul()
        while self.peek().kind == "OP" and self.peek().val in ("+", "-"):
            op = self.toks[self.pos].val
            self.pos += 1
            left = BinaryOp(op, left, self._parse_mul())  # type: ignore[arg-type]
        return left

    def _parse_mul(self) -> Expr:
        left = self._parse_unary()
        while self.peek().kind == "OP" and self.peek().val in ("*", "/") or (self.peek().kind == "STAR"):
            if self.match("STAR"):
                op = "*"
            else:
                op = self.toks[self.pos].val
                self.pos += 1
            left = BinaryOp(op, left, self._parse_unary())  # type: ignore[arg-type]
        return left

    def _parse_unary(self) -> Expr:
        if self.match("OP", "-"):
            sub = self._parse_unary()
            if isinstance(sub, Literal) and isinstance(sub.value, (int, float, Decimal)):
                return Literal(-sub.value, sub.logical_type)
            return UnaryOp("-", sub)
        if self.match("OP", "+"):
            return self._parse_unary()
        return self._parse_primary()

    def _parse_primary(self) -> Expr:
        if self.match("LP"):
            e = self._parse_expr()
            self.expect("RP")
            return e
        if self.match("KW", "NULL"):
            return Literal(None, None)
        if self.match("KW", "TRUE"):
            return Literal(True, BoolType())
        if self.match("KW", "FALSE"):
            return Literal(False, BoolType())
        if t := self.match("NUM"):
            if "." in t.val or "e" in t.val or "E" in t.val:
                return Literal(float(t.val), FloatType(64))
            val = int(t.val)
            return Literal(val, IntType(32 if -2**31 <= val < 2**31 else 64))
        if t := self.match("STR"):
            return Literal(t.val, StringType())
        if self.match("KW", "CAST"):
            self.expect("LP")
            inner = self._parse_expr()
            self.expect("KW", "AS")
            lt = self._parse_sql_type()
            self.expect("RP")
            return Cast(inner, lt)
        if self.match("KW", "COALESCE"):
            self.expect("LP")
            args = [self._parse_expr()]
            while self.match("COMMA"):
                args.append(self._parse_expr())
            self.expect("RP")
            return Coalesce(tuple(args))
        if self.match("KW", "ISNAN"):
            self.expect("LP")
            e = self._parse_expr()
            self.expect("RP")
            return IsNan(e)
        if self.match("KW", "DATE_TRUNC"):
            self.expect("LP")
            u_tok = self.expect("STR")
            unit = u_tok.val.lower()
            if unit not in ("year", "month", "day", "hour"):
                raise UnsupportedSQLSyntaxError(f"Unsupported DATE_TRUNC unit {unit!r}")
            self.expect("COMMA")
            e = self._parse_expr()
            self.expect("RP")
            return DateTrunc(unit=unit, expr=e)  # type: ignore[arg-type]

        name = self._expect_ident_val()
        if self.match("LP"):
            # Unknown function call -> fail closed
            raise UnsupportedSQLSyntaxError(f"Unsupported SQL function {name}(...)")
        expr: Expr = ColRef(name=name)
        while self.match("DOT"):
            sub_n = self._expect_ident_val()
            expr = GetField(expr=expr, field_name=sub_n)
        return expr

    def _parse_sql_type(self) -> LogicalType:
        tname = self._expect_ident_val().upper()
        if tname in ("BOOL", "BOOLEAN"):
            return BoolType()
        if tname in ("INT", "INTEGER"):
            return IntType(32)
        if tname in ("BIGINT", "INT8", "LONG"):
            return IntType(64)
        if tname in ("FLOAT", "FLOAT4", "REAL"):
            return FloatType(32)
        if tname in ("DOUBLE", "FLOAT8"):
            return FloatType(64)
        if tname in ("VARCHAR", "TEXT", "STRING"):
            return StringType()
        if tname == "DATE":
            return DateType()
        if tname == "TIMESTAMP":
            return TimestampType(unit="us", tz=None)
        if tname == "TIMESTAMPTZ":
            return TimestampType(unit="us", tz="UTC")
        if tname == "DECIMAL":
            self.expect("LP")
            p = int(self.expect("NUM").val)
            self.expect("COMMA")
            s = int(self.expect("NUM").val)
            self.expect("RP")
            return DecimalType(precision=p, scale=s)
        raise UnsupportedSQLSyntaxError(f"Unsupported CAST target type {tname!r}")


def parse_sql_to_ast(sql: str) -> QueryNode:
    """Parse a scoped SQL string into `QueryNode` AST, raising `UnsupportedSQLSyntaxError` outside scope."""
    text = sql.strip()
    if not text:
        raise UnsupportedSQLSyntaxError("Empty SQL query")
    toks = _tokenize(text)
    return _Parser(toks).parse_query()
