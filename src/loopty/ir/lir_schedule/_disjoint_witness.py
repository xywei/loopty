# SPDX-License-Identifier: MIT
"""Disjoint-write witness AST and text structural verification helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_IDENT_RE_STR = r"[A-Za-z_][A-Za-z0-9_]*"
_INJECTIVE_PRED_RE = re.compile(
    rf"^(?P<prefix>(?:forall|∀)\b[^.,]*[.,]\s*)?(?:Function\.)?Injective\s+(?P<fn>{_IDENT_RE_STR})$"
)
_DISJOINT_PROSE_RE = re.compile(
    rf"^disjoint\s+writes\s+(?:to|on)\s+({_IDENT_RE_STR})\s+across\s+({_IDENT_RE_STR})$",
    re.IGNORECASE,
)
_DEGENERATE_FIN_RE = re.compile(
    r"\bFin\s*(?:\(\s*[01]\s*\)|\[\s*[01]\s*\]|[01]\b)"
)
_VACUOUS_BINDER_TOKEN_RE = re.compile(
    r"\b(?:False|True|Prop|Empty|PEmpty|Unit|PUnit|and|or|not)\b"
    r"|[=≠<>≤≥∧∨¬]"
)
_TEXT_APP_RE = re.compile(
    rf"^({_IDENT_RE_STR})\s*(?:\(\s*({_IDENT_RE_STR})\s*\)|\[\s*({_IDENT_RE_STR})\s*\]|\s+({_IDENT_RE_STR}))$"
)
_TEXT_CMP_RE = re.compile(r"^(.+?)\s*(!=|≠|==|<|>)\s*(.+)$")
_TEXT_FORALL_WHERE_RE = re.compile(
    r"^(?:forall|∀)\s+.+?\bwhere\s+(.+?)\s*[.,]\s*(.+)$",
    re.IGNORECASE,
)
_TEXT_FORALL_COND_RE = re.compile(
    rf"^(?:forall|∀)\s+({_IDENT_RE_STR})\s*(!=|≠|<|>)\s*({_IDENT_RE_STR})"
    r"(?:\s+in\s+[^,]+)?\s*[.,]\s*(.+)$",
    re.IGNORECASE,
)
_TEXT_FORALL_STRIP_RE = re.compile(
    r"^(?:forall|∀)\s+[^,.:|]+(?::\s*[^,.:|]+)?(?:\s*,\s*[^,.:|]+(?::\s*[^,.:|]+)?)*\s*[.,]\s*(.+)$",
    re.IGNORECASE,
)


def _strip_outer_parens(text: str) -> str:
    s = text.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        wraps = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps = False
                    break
        if wraps and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split ``text`` on ``sep`` outside parentheses/brackets/braces."""
    parts: list[str] = []
    depth = 0
    start = 0
    i = 0
    n = len(text)
    m = len(sep)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif depth == 0 and text[i : i + m] == sep:
            # For word separators (like 'or'), require word boundaries.
            if sep.isalpha():
                left_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
                right_ok = i + m == n or not (
                    text[i + m].isalnum() or text[i + m] == "_"
                )
                if not (left_ok and right_ok):
                    i += 1
                    continue
            parts.append(text[start:i].strip())
            start = i + m
            i += m
            continue
        i += 1
    parts.append(text[start:].strip())
    return parts


def _split_sequent_parts(stmt: str) -> tuple[str, str, str]:
    """Split ``vars | hyps |- goal`` into ``(vars_part, hyps_part, goal)``."""
    for sep in ("|-", "⊢"):
        if sep in stmt:
            ctx, goal = stmt.split(sep, 1)
            parts = _split_top_level(ctx, "|")
            hyps = " | ".join(p for p in parts[1:] if p).strip()
            return parts[0].strip(), hyps, goal.strip()
    return "", "", stmt.strip()


def _witness_has_unverified_hypotheses(witness: Any) -> bool:
    """Return True if ``witness`` relies on unverified hypotheses or is vacuous."""
    if any(
        getattr(witness, attr, False)
        for attr in ("is_vacuous", "is_cited", "is_heuristic")
    ):
        return True
    prov = getattr(witness, "provenance", None)
    if isinstance(prov, Mapping):
        seq = prov.get("sequent")
        if (
            prov.get("vacuous")
            or prov.get("hypothesis_names")
            or (isinstance(seq, Mapping) and seq.get("hypotheses"))
        ):
            return True
    stmt = str(getattr(witness, "statement", "") or "").strip()
    return bool(stmt and _split_sequent_parts(stmt)[1])


def _is_degenerate_index_sort(sort: Any) -> bool:
    """Return True if ``sort`` is a vacuous finite index sort (Fin(0)/Fin(1))."""
    bound = getattr(sort, "bound", None)
    return (isinstance(bound, int) and bound <= 1) or bool(
        _DEGENERATE_FIN_RE.search(str(sort))
    )


def _term_disjoint_write_targets(term: Any) -> set[str] | None:
    """Inspect a structured ``lanky.ir.Term`` AST for a sound injectivity claim.

    Returns the set of array/function symbol names proved injective (with zero
    unverified hypotheses and non-degenerate index domains), or ``None``.
    """
    from lanky.ir import (
        Call,
        Comparison,
        Exists,
        Forall,
        LogicalAnd,
        LogicalNot,
        LogicalOr,
        OpaqueCall,
        Subscript,
        Term,
        Var,
        free_names,
        structurally_equal,
    )

    if not isinstance(term, Forall):
        return None

    def _flatten(node: Any, cls: type) -> list[Any]:
        if isinstance(node, cls):
            return [item for c in node.children for item in _flatten(c, cls)]
        return [node]

    def _unwrap_cmp(node: Any, op: str, neg_op: str) -> tuple[Any, Any] | None:
        if isinstance(node, Comparison) and node.operator == op:
            return node.left, node.right
        if (
            isinstance(node, LogicalNot)
            and isinstance(node.child, Comparison)
            and node.child.operator == neg_op
        ):
            return node.child.left, node.child.right
        return None

    def _contains_app_or_quantifier(node: Any) -> bool:
        stack = [node]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (Call, Subscript, OpaqueCall, Forall, Exists)):
                return True
            if isinstance(cur, Term):
                stack.extend(cur.children())
            elif isinstance(cur, tuple):
                stack.extend(cur)
        return False

    def _direct_unary_app(expr: Any, idx_var: str) -> str | None:
        """Match ONLY a bare unary application ``f(idx_var)`` / ``f[idx_var]``."""
        if isinstance(expr, Call):
            if (
                isinstance(expr.function, Var)
                and expr.function.name != idx_var
                and len(expr.parameters) == 1
                and isinstance(expr.parameters[0], Var)
                and expr.parameters[0].name == idx_var
            ):
                return expr.function.name
            return None
        if isinstance(expr, Subscript):
            if (
                isinstance(expr.aggregate, Var)
                and expr.aggregate.name != idx_var
                and isinstance(expr.index, Var)
                and expr.index.name == idx_var
            ):
                return expr.aggregate.name
            return None
        if isinstance(expr, OpaqueCall):
            sym_name = getattr(expr.symbol, "name", str(expr.symbol))
            if (
                sym_name != idx_var
                and len(expr.arguments) == 1
                and isinstance(expr.arguments[0], Var)
                and expr.arguments[0].name == idx_var
            ):
                return sym_name
            return None
        return None

    def _match_injective_pair(lhs: Any, rhs: Any, a: str, b: str) -> set[str] | None:
        for src, dst in ((lhs, rhs), (rhs, lhs)):
            fn = _direct_unary_app(src, a)
            if fn is not None and _direct_unary_app(dst, b) == fn:
                return {fn}
        return None

    # Unwrap nested Forall quantifiers and collect all binders and guards.
    binders: dict[str, Any] = {}
    raw_guards: list[Any] = []
    cur: Any = term
    while isinstance(cur, Forall):
        for v, s in cur.binders:
            binders[v.name if isinstance(v, Var) else str(v)] = s
        if cur.guard is not None:
            raw_guards.extend(_flatten(cur.guard, LogicalAnd))
        cur = cur.body
    body = cur

    def _valid_index_pair(a: str, b: str) -> bool:
        if a == b or a not in binders or b not in binders:
            return False
        sa, sb = binders[a], binders[b]
        if (
            _is_degenerate_index_sort(sa)
            or _is_degenerate_index_sort(sb)
            or repr(sa) != repr(sb)
        ):
            return False
        bound = getattr(sa, "bound", None)
        if bound is not None:
            for dep_name in free_names(bound):
                if dep_name in binders and _is_degenerate_index_sort(binders[dep_name]):
                    return False
        return True

    def _is_int_zero(expr: Any) -> bool:
        return isinstance(expr, int) and not isinstance(expr, bool) and expr == 0

    def _is_unbounded_int_sort(sort: Any) -> bool:
        if getattr(sort, "bound", None) is not None or _is_degenerate_index_sort(sort):
            return False
        sort_name = getattr(sort, "name", str(sort))
        return sort_name in ("Nat", "Int")

    def _other_guards_are_exact_domain_bounds(
        guards: list[Any], a: str, b: str
    ) -> bool:
        """Accept ONLY exact domain range bounds (``0 <= v``, ``v < n``) on ``{a, b}``.

        Rejects every extra constraint that could narrow the domain or introduce
        tautologies (such as ``i <= j``, ``j <= i``, ``i < 1``, ``i < 2``,
        ``i == j``, or constraints on outer parameter binders like ``n <= 1``).
        """
        if not guards:
            return True
        idx_vars = {a, b}
        sort_bound = getattr(binders[a], "bound", None)
        seen_unbounded_ub: str | None = None
        for g in guards:
            if not isinstance(g, Comparison) or _contains_app_or_quantifier(g):
                return False
            # Exact lower bound: 0 <= v  or  v >= 0
            if (
                g.operator == ">="
                and isinstance(g.left, Var)
                and g.left.name in idx_vars
                and _is_int_zero(g.right)
            ) or (
                g.operator == "<="
                and isinstance(g.right, Var)
                and g.right.name in idx_vars
                and _is_int_zero(g.left)
            ):
                continue
            # Exact upper bound: v < bound  or  bound > v
            if (
                g.operator == "<"
                and isinstance(g.left, Var)
                and g.left.name in idx_vars
            ):
                ub = g.right
            elif (
                g.operator == ">"
                and isinstance(g.right, Var)
                and g.right.name in idx_vars
            ):
                ub = g.left
            else:
                return False
            if isinstance(ub, Var) and ub.name in idx_vars:
                return False
            if sort_bound is not None:
                if not structurally_equal(ub, sort_bound) and repr(ub) != repr(
                    sort_bound
                ):
                    return False
            else:
                if (
                    not isinstance(ub, Var)
                    or ub.name not in binders
                    or ub.name in idx_vars
                    or not _is_unbounded_int_sort(binders[ub.name])
                ):
                    return False
                if seen_unbounded_ub is None:
                    seen_unbounded_ub = ub.name
                elif seen_unbounded_ub != ub.name:
                    return False
        return True

    distinct_pairs: list[tuple[str, str, str]] = []
    eq_guards: list[tuple[Any, Any]] = []
    other_guards: list[Any] = []
    for g in raw_guards:
        neg_eq = _unwrap_cmp(g, "!=", "==")
        if (
            neg_eq is not None
            and isinstance(neg_eq[0], Var)
            and isinstance(neg_eq[1], Var)
            and _valid_index_pair(neg_eq[0].name, neg_eq[1].name)
        ):
            distinct_pairs.append((neg_eq[0].name, neg_eq[1].name, "!="))
            continue
        if (
            isinstance(g, Comparison)
            and g.operator in ("<", ">")
            and isinstance(g.left, Var)
            and isinstance(g.right, Var)
            and _valid_index_pair(g.left.name, g.right.name)
        ):
            distinct_pairs.append((g.left.name, g.right.name, g.operator))
            continue
        eq_g = _unwrap_cmp(g, "==", "!=")
        if eq_g is not None and _contains_app_or_quantifier(g):
            eq_guards.append(eq_g)
            continue
        if isinstance(g, Comparison) and not _contains_app_or_quantifier(g):
            other_guards.append(g)
            continue
        return None

    # Form 1: Guarded injectivity (i != j -> E(i) != E(j), or i < j -> E(i) </>/!= E(j))
    if len(distinct_pairs) == 1 and not eq_guards:
        a, b, op = distinct_pairs[0]
        if not _other_guards_are_exact_domain_bounds(other_guards, a, b):
            return None
        if isinstance(body, LogicalOr):
            return None
        for conj in _flatten(body, LogicalAnd):
            neg_c = _unwrap_cmp(conj, "!=", "==")
            if neg_c is not None and (
                syms := _match_injective_pair(neg_c[0], neg_c[1], a, b)
            ):
                return syms
            if (
                op in ("<", ">")
                and isinstance(conj, Comparison)
                and conj.operator in ("<", ">")
                and (syms := _match_injective_pair(conj.left, conj.right, a, b))
            ):
                return syms
        return None

    # Form 2: Contrapositive (E(i) == E(j) -> i == j)
    if not distinct_pairs and len(eq_guards) == 1:
        body_eq = _unwrap_cmp(body, "==", "!=")
        if (
            body_eq is not None
            and isinstance(body_eq[0], Var)
            and isinstance(body_eq[1], Var)
            and _valid_index_pair(body_eq[0].name, body_eq[1].name)
        ):
            if not _other_guards_are_exact_domain_bounds(
                other_guards, body_eq[0].name, body_eq[1].name
            ):
                return None
            return _match_injective_pair(
                eq_guards[0][0], eq_guards[0][1], body_eq[0].name, body_eq[1].name
            )
        return None

    # Form 3: Exact 2-branch disjunctive implication (i == j or E(i) != E(j))
    if not distinct_pairs and not eq_guards and isinstance(body, LogicalOr):
        disjuncts = _flatten(body, LogicalOr)
        if len(disjuncts) != 2:
            return None
        for d_eq, d_neq in ((disjuncts[0], disjuncts[1]), (disjuncts[1], disjuncts[0])):
            eq_ab, neq_e = _unwrap_cmp(d_eq, "==", "!="), _unwrap_cmp(d_neq, "!=", "==")
            if (
                eq_ab is not None
                and neq_e is not None
                and isinstance(eq_ab[0], Var)
                and isinstance(eq_ab[1], Var)
                and _valid_index_pair(eq_ab[0].name, eq_ab[1].name)
                and _other_guards_are_exact_domain_bounds(
                    other_guards, eq_ab[0].name, eq_ab[1].name
                )
                and (
                    syms := _match_injective_pair(
                        neq_e[0], neq_e[1], eq_ab[0].name, eq_ab[1].name
                    )
                )
            ):
                return syms
        return None

    return None


def _parse_text_app(expr: str) -> tuple[str, str] | None:
    """Match ``f(i)``, ``f[i]``, or ``f i`` -> ``(f, i)``."""
    m = _TEXT_APP_RE.match(_strip_outer_parens(expr))
    if not m:
        return None
    fn = m.group(1)
    arg = m.group(2) or m.group(3) or m.group(4)
    if not arg or fn == arg:
        return None
    return fn, arg


def _match_text_app_cmp(
    expr: str, a: str, b: str, allowed_ops: tuple[str, ...]
) -> str | None:
    """Match ``f(a) <op> f(b)`` (or reversed) for ``<op>`` in ``allowed_ops``."""
    m = _TEXT_CMP_RE.match(_strip_outer_parens(expr))
    if not m:
        return None
    lhs_s, op, rhs_s = m.group(1).strip(), m.group(2), m.group(3).strip()
    if op not in allowed_ops:
        return None
    l_app = _parse_text_app(lhs_s)
    r_app = _parse_text_app(rhs_s)
    if l_app is None or r_app is None:
        return None
    if l_app[0] == r_app[0] and {l_app[1], r_app[1]} == {a, b}:
        return l_app[0]
    return None


def _match_text_var_cmp(
    expr: str, allowed_ops: tuple[str, ...]
) -> tuple[str, str, str] | None:
    """Match ``a <op> b`` for distinct identifier variables ``a``, ``b``."""
    m = _TEXT_CMP_RE.match(_strip_outer_parens(expr))
    if not m:
        return None
    lhs_s, op, rhs_s = (
        _strip_outer_parens(m.group(1)),
        m.group(2),
        _strip_outer_parens(m.group(3)),
    )
    if op not in allowed_ops:
        return None
    if (
        re.fullmatch(_IDENT_RE_STR, lhs_s)
        and re.fullmatch(_IDENT_RE_STR, rhs_s)
        and lhs_s != rhs_s
    ):
        return lhs_s, rhs_s, op
    return None


def _forall_prefix_has_hypothesis(prefix: str) -> bool:
    """Return True if a ``forall`` binder prefix smuggles a proposition/constraint."""
    if not prefix:
        return False
    if _DEGENERATE_FIN_RE.search(prefix):
        return True
    # Allow function arrows `->` / `→` in type declarations like `idx : Fin n -> Nat`,
    # while rejecting any relational/logical/Prop/False/True hypothesis binder.
    cleaned = prefix.replace("->", " ").replace("→", " ")
    return bool(_VACUOUS_BINDER_TOKEN_RE.search(cleaned))


def _text_disjoint_write_targets(witness: Any) -> set[str] | None:
    """Strict structural parser for string-only certified facts (``term is None``)."""
    stmt = str(getattr(witness, "statement", "") or "").strip()
    if not stmt:
        return None
    vars_part, hyps_part, goal = _split_sequent_parts(stmt)
    if hyps_part or not goal:
        return None
    if _DEGENERATE_FIN_RE.search(vars_part) or _DEGENERATE_FIN_RE.search(goal):
        return None

    goal_s = _strip_outer_parens(goal)

    # Form S1: Lean ``Function.Injective p`` / ``Injective p``
    m_inj = _INJECTIVE_PRED_RE.match(goal_s)
    if m_inj:
        if _forall_prefix_has_hypothesis(m_inj.group("prefix") or ""):
            return None
        fn = m_inj.group("fn")
        if not re.search(rf"\b{re.escape(fn)}\s*:\s*(?:Nat|Int)\b", vars_part):
            return {fn}
        return None

    # Form S3: Structured disjoint-writes prose (non-sequent certified fact only)
    if (
        getattr(witness, "kind", None) == "disjoint-writes"
        and "|-" not in stmt
        and "⊢" not in stmt
    ):
        m_prose = _DISJOINT_PROSE_RE.match(goal_s)
        if m_prose:
            return {m_prose.group(1)}

    # Form S2: Quantified / implication injectivity statements.
    # Extract (antecedent, consequent) if written as ``forall ... where A. B``,
    # ``forall i != j, B``, or ``A -> B`` / ``A → B``.
    ante: str | None = None
    cons: str | None = None

    if m_where := _TEXT_FORALL_WHERE_RE.match(goal_s):
        where_prefix = goal_s[: m_where.start(1)]
        if _forall_prefix_has_hypothesis(where_prefix):
            return None
        ante, cons = m_where.group(1).strip(), m_where.group(2).strip()
    elif m_cond := _TEXT_FORALL_COND_RE.match(goal_s):
        ante = f"{m_cond.group(1)} {m_cond.group(2)} {m_cond.group(3)}"
        cons = m_cond.group(4).strip()
    else:
        m_strip = _TEXT_FORALL_STRIP_RE.match(goal_s)
        if m_strip is not None and _forall_prefix_has_hypothesis(
            goal_s[: m_strip.start(1)]
        ):
            return None
        stripped = _strip_outer_parens(m_strip.group(1)) if m_strip else goal_s
        for arrow in ("->", "→", "=>"):
            parts = _split_top_level(stripped, arrow)
            if len(parts) == 2:
                ante, cons = parts
                break
            if len(parts) > 2:
                return None
        if ante is None:
            for or_sep in ("or", "|", "∨"):
                or_parts = _split_top_level(stripped, or_sep)
                if len(or_parts) == 2:
                    if any(
                        len(_split_top_level(_strip_outer_parens(p), s)) > 1
                        for p in or_parts
                        for s in ("or", "|", "∨")
                    ):
                        return None
                    for p_eq, p_neq in (
                        (or_parts[0], or_parts[1]),
                        (or_parts[1], or_parts[0]),
                    ):
                        vc = _match_text_var_cmp(p_eq, ("==",))
                        if vc and (
                            fn := _match_text_app_cmp(p_neq, vc[0], vc[1], ("!=", "≠"))
                        ):
                            return {fn}
                    return None
                if len(or_parts) > 2:
                    return None
            return None

    assert ante is not None and cons is not None
    for s in ("or", "|", "∨"):
        if (
            len(_split_top_level(_strip_outer_parens(ante), s)) > 1
            or len(_split_top_level(_strip_outer_parens(cons), s)) > 1
        ):
            return None
    if vc := _match_text_var_cmp(ante, ("!=", "≠", "<", ">")):
        a, b, op = vc
        allowed = ("!=", "≠") if op in ("!=", "≠") else ("!=", "≠", "<", ">")
        fn = _match_text_app_cmp(cons, a, b, allowed)
        return {fn} if fn is not None else None
    if vc_cons := _match_text_var_cmp(cons, ("==",)) :
        fn = _match_text_app_cmp(ante, vc_cons[0], vc_cons[1], ("==",))
        return {fn} if fn is not None else None
    return None


def _disjoint_write_targets(witness: Any) -> set[str] | None:
    """Return proved injectivity/disjoint-write target symbols, or ``None``."""
    if _witness_has_unverified_hypotheses(witness):
        return None
    term = getattr(witness, "term", None)
    if term is not None:
        return _term_disjoint_write_targets(term)
    return _text_disjoint_write_targets(witness)


def _statement_expresses_disjoint_writes(witness: Any) -> bool:
    """Return True iff ``witness`` soundly states a disjoint-write / injectivity claim.

    Inspects the structured Lanky ``Term`` AST (when available) and rejects
    tautologies, disjunctions, unrelated inequalities, degenerate domains, and
    statements depending on unverified hypotheses so they are never stamped
    ``"Lean-proved"`` or ``"ISL-decided"``.
    """
    return bool(_disjoint_write_targets(witness))


