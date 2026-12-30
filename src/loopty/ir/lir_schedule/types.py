# SPDX-License-Identifier: MIT
"""Core types, constants, exceptions, contracts, and compiled handles."""

from __future__ import annotations

import ctypes
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loopty.ir.lir import (
    AddressSpace,
    LIRAffineRegion,
    LIRAtomic,
    LIRExpr,
    LIRForeignCall,
    LIRKernel,
    LIRKernelCall,
    LIRLoad,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRVar,
)
from loopty.ir.region_lineage import (
    AFFINE_STATUS,
    NON_AFFINE_STATUS,
    RegionHandle,
    build_semantic_path,
)

EVIDENCE_LABELS: frozenset[str] = frozenset(
    {
        "structural-checked",
        "Lanky-contract",
        "ISL-decided",
        "Lean-proved",
        "readback-checked",
        "numerically tested",
        "external-ffi-unverified",
        "fp_relaxed",
        "waived",
    }
)

_LIR_SCALAR_TO_CTYPES: dict[str, Any] = {
    "f64": ctypes.c_double,
    "f32": ctypes.c_float,
    "i64": ctypes.c_int64,
    "i32": ctypes.c_int32,
    "u64": ctypes.c_uint64,
    "u32": ctypes.c_uint32,
    "bool": ctypes.c_bool,
    "complex64": ctypes.c_float,
    "complex128": ctypes.c_double,
}

_LIR_SCALAR_TO_NUMPY_NAME: dict[str, str] = {
    "f64": "float64",
    "f32": "float32",
    "i64": "int64",
    "i32": "int32",
    "u64": "uint64",
    "u32": "uint32",
    "bool": "bool",
    "complex64": "complex64",
    "complex128": "complex128",
}

_VALID_LIR_REGION_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.+]*$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LIRTransformError(ValueError):
    """Raised when a structural LIR transform is statically illegal or unsafe."""


class LIRLiftError(ValueError):
    """Raised when an LIR affine region cannot be faithfully lifted to Schedule."""


# ---------------------------------------------------------------------------
# Contracts, Records, Region Descriptors & Compiled Handle
# ---------------------------------------------------------------------------


_IDENT_RE_STR = r"[A-Za-z_][A-Za-z0-9_]*"
_INJECTIVE_PRED_RE = re.compile(
    rf"^(?:(?:forall|∀)\b[^.,]*[.,]\s*)?(?:Function\.)?Injective\s+({_IDENT_RE_STR})$"
)
_DISJOINT_PROSE_RE = re.compile(
    rf"^disjoint\s+writes\s+(?:to|on)\s+({_IDENT_RE_STR})\s+across\s+({_IDENT_RE_STR})$",
    re.IGNORECASE,
)
_DEGENERATE_FIN_RE = re.compile(r"\bFin\s*(?:\(\s*[01]\s*\)|\[\s*[01]\s*\])")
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
            ctx_parts = _split_top_level(ctx, "|")
            if len(ctx_parts) > 1:
                vars_part = ctx_parts[0].strip()
                hyps_part = " | ".join(p for p in ctx_parts[1:] if p).strip()
            else:
                vars_part = ctx.strip()
                hyps_part = ""
            return vars_part, hyps_part, goal.strip()
    return "", "", stmt.strip()


def _witness_has_unverified_hypotheses(witness: Any) -> bool:
    """Return True if ``witness`` relies on unverified hypotheses or is vacuous."""
    if getattr(witness, "is_vacuous", False):
        return True
    if getattr(witness, "is_cited", False):
        return True
    if getattr(witness, "is_heuristic", False):
        return True
    prov = getattr(witness, "provenance", None)
    if isinstance(prov, Mapping):
        if prov.get("vacuous"):
            return True
        if prov.get("hypothesis_names"):
            return True
        seq = prov.get("sequent")
        if isinstance(seq, Mapping) and seq.get("hypotheses"):
            return True
    stmt = str(getattr(witness, "statement", "") or "").strip()
    if stmt:
        _vars, hyps, _goal = _split_sequent_parts(stmt)
        if hyps:
            return True
    return False


def _is_degenerate_index_sort(sort: Any) -> bool:
    """Return True if ``sort`` is a vacuous finite index sort (Fin(0)/Fin(1))."""
    bound = getattr(sort, "bound", None)
    if isinstance(bound, int) and bound <= 1:
        return True
    return bool(_DEGENERATE_FIN_RE.search(str(sort)))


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

    def _flatten_and(node: Any) -> list[Any]:
        if isinstance(node, LogicalAnd):
            out: list[Any] = []
            for c in node.children:
                out.extend(_flatten_and(c))
            return out
        return [node]

    def _flatten_or(node: Any) -> list[Any]:
        if isinstance(node, LogicalOr):
            out: list[Any] = []
            for c in node.children:
                out.extend(_flatten_or(c))
            return out
        return [node]

    def _unwrap_neg_eq(node: Any) -> tuple[Any, Any] | None:
        if isinstance(node, Comparison) and node.operator == "!=":
            return node.left, node.right
        if (
            isinstance(node, LogicalNot)
            and isinstance(node.child, Comparison)
            and node.child.operator == "=="
        ):
            return node.child.left, node.child.right
        return None

    def _unwrap_eq(node: Any) -> tuple[Any, Any] | None:
        if isinstance(node, Comparison) and node.operator == "==":
            return node.left, node.right
        if (
            isinstance(node, LogicalNot)
            and isinstance(node.child, Comparison)
            and node.child.operator == "!="
        ):
            return node.child.left, node.child.right
        return None

    def _subst_var(node: Any, old_name: str, new_var: Any) -> Any:
        if isinstance(node, Var):
            return new_var if node.name == old_name else node
        if isinstance(node, Term):
            kids = node.children()
            new_kids = tuple(_subst_var(k, old_name, new_var) for k in kids)
            if all(a is b for a, b in zip(kids, new_kids, strict=True)):
                return node
            return node.with_children(new_kids)
        if isinstance(node, tuple):
            return tuple(_subst_var(k, old_name, new_var) for k in node)
        return node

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

    def _extract_target_symbols(expr: Any, idx_var: str) -> set[str]:
        targets: set[str] = set()
        stack = [expr]
        while stack:
            cur = stack.pop()
            if isinstance(cur, Call):
                if isinstance(cur.function, Var) and cur.function.name != idx_var:
                    if any(idx_var in free_names(p) for p in cur.parameters):
                        targets.add(cur.function.name)
                stack.extend(cur.parameters)
            elif isinstance(cur, Subscript):
                if isinstance(cur.aggregate, Var) and cur.aggregate.name != idx_var:
                    if idx_var in free_names(cur.index):
                        targets.add(cur.aggregate.name)
                stack.append(cur.index)
            elif isinstance(cur, OpaqueCall):
                sym_name = getattr(cur.symbol, "name", str(cur.symbol))
                if sym_name != idx_var and any(
                    idx_var in free_names(p) for p in cur.arguments
                ):
                    targets.add(sym_name)
                stack.extend(cur.arguments)
            elif isinstance(cur, Term):
                stack.extend(cur.children())
            elif isinstance(cur, tuple):
                stack.extend(cur)
        return targets

    def _match_injective_pair(lhs: Any, rhs: Any, a: str, b: str) -> set[str] | None:
        l_free = free_names(lhs)
        r_free = free_names(rhs)
        if a in l_free and b not in l_free and b in r_free and a not in r_free:
            if structurally_equal(_subst_var(lhs, a, Var(b)), rhs):
                syms = _extract_target_symbols(lhs, a)
                return syms if syms else None
        if b in l_free and a not in l_free and a in r_free and b not in r_free:
            if structurally_equal(_subst_var(rhs, a, Var(b)), lhs):
                syms = _extract_target_symbols(rhs, a)
                return syms if syms else None
        return None

    # Unwrap nested Forall quantifiers and collect all binders and guards.
    binders: dict[str, Any] = {}
    raw_guards: list[Any] = []
    cur: Any = term
    while isinstance(cur, Forall):
        for v, s in cur.binders:
            v_name = v.name if isinstance(v, Var) else str(v)
            binders[v_name] = s
        if cur.guard is not None:
            raw_guards.extend(_flatten_and(cur.guard))
        cur = cur.body
    body = cur

    def _valid_index_pair(a: str, b: str) -> bool:
        if a == b or a not in binders or b not in binders:
            return False
        sa, sb = binders[a], binders[b]
        if _is_degenerate_index_sort(sa) or _is_degenerate_index_sort(sb):
            return False
        return repr(sa) == repr(sb)

    def _is_simple_domain_bound(g: Any) -> bool:
        if not isinstance(g, Comparison) or g.operator not in ("<", "<=", ">", ">="):
            return False
        if _contains_app_or_quantifier(g):
            return False
        g_free = free_names(g)
        if not (g_free & set(binders)):
            return False
        return True

    distinct_pairs: list[tuple[str, str, str]] = []
    eq_guards: list[tuple[Any, Any]] = []
    for g in raw_guards:
        neg_eq = _unwrap_neg_eq(g)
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
        eq_g = _unwrap_eq(g)
        if eq_g is not None and _contains_app_or_quantifier(g):
            eq_guards.append(eq_g)
            continue
        if _is_simple_domain_bound(g):
            continue
        # Any other guard (e.g. unverified hypothesis, False, i + 1 == j) -> reject!
        return None

    # Form 1: Guarded injectivity (i != j -> E(i) != E(j), or i < j -> E(i) </>/!= E(j))
    if len(distinct_pairs) == 1 and not eq_guards:
        a, b, op = distinct_pairs[0]
        if isinstance(body, LogicalOr):
            return None
        for conj in _flatten_and(body):
            neg_c = _unwrap_neg_eq(conj)
            if neg_c is not None:
                syms = _match_injective_pair(neg_c[0], neg_c[1], a, b)
                if syms:
                    return syms
            if (
                op in ("<", ">")
                and isinstance(conj, Comparison)
                and conj.operator in ("<", ">")
            ):
                syms = _match_injective_pair(conj.left, conj.right, a, b)
                if syms:
                    return syms
        return None

    # Form 2: Contrapositive (E(i) == E(j) -> i == j)
    if not distinct_pairs and len(eq_guards) == 1:
        body_eq = _unwrap_eq(body)
        if (
            body_eq is not None
            and isinstance(body_eq[0], Var)
            and isinstance(body_eq[1], Var)
            and _valid_index_pair(body_eq[0].name, body_eq[1].name)
        ):
            return _match_injective_pair(
                eq_guards[0][0], eq_guards[0][1], body_eq[0].name, body_eq[1].name
            )
        return None

    # Form 3: Exact 2-branch disjunctive implication (i == j or E(i) != E(j))
    if not distinct_pairs and not eq_guards and isinstance(body, LogicalOr):
        disjuncts = _flatten_or(body)
        if len(disjuncts) != 2:
            return None
        for d_eq, d_neq in ((disjuncts[0], disjuncts[1]), (disjuncts[1], disjuncts[0])):
            eq_ab = _unwrap_eq(d_eq)
            neq_e = _unwrap_neg_eq(d_neq)
            if (
                eq_ab is not None
                and neq_e is not None
                and isinstance(eq_ab[0], Var)
                and isinstance(eq_ab[1], Var)
                and _valid_index_pair(eq_ab[0].name, eq_ab[1].name)
            ):
                syms = _match_injective_pair(
                    neq_e[0], neq_e[1], eq_ab[0].name, eq_ab[1].name
                )
                if syms:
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
        fn = m_inj.group(1)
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

    m_where = _TEXT_FORALL_WHERE_RE.match(goal_s)
    if m_where:
        ante, cons = m_where.group(1).strip(), m_where.group(2).strip()
    else:
        m_cond = _TEXT_FORALL_COND_RE.match(goal_s)
        if m_cond:
            ante = f"{m_cond.group(1)} {m_cond.group(2)} {m_cond.group(3)}"
            cons = m_cond.group(4).strip()
        else:
            stripped = goal_s
            m_strip = _TEXT_FORALL_STRIP_RE.match(stripped)
            if m_strip:
                stripped = _strip_outer_parens(m_strip.group(1))
            for arrow in ("->", "→", "=>"):
                parts = _split_top_level(stripped, arrow)
                if len(parts) == 2:
                    ante, cons = parts[0], parts[1]
                    break
                if len(parts) > 2:
                    return None
            if ante is None:
                # Exact 2-branch disjunctive implication ``i == j or f(i) != f(j)``.
                for or_sep in ("or", "|", "∨"):
                    or_parts = _split_top_level(stripped, or_sep)
                    if len(or_parts) == 2:
                        # Reject nested disjunctions inside either branch.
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
                            if vc is not None:
                                fn = _match_text_app_cmp(
                                    p_neq, vc[0], vc[1], ("!=", "≠")
                                )
                                if fn is not None:
                                    return {fn}
                        return None
                    if len(or_parts) > 2:
                        return None
                return None

    assert ante is not None and cons is not None
    # Never allow top-level disjunctions in antecedent or consequent.
    for s in ("or", "|", "∨"):
        if len(_split_top_level(_strip_outer_parens(ante), s)) > 1:
            return None
        if len(_split_top_level(_strip_outer_parens(cons), s)) > 1:
            return None

    # Direct form: ``a != b -> f(a) != f(b)`` or ``a < b -> f(a) </>/!= f(b)``
    vc = _match_text_var_cmp(ante, ("!=", "≠", "<", ">"))
    if vc is not None:
        a, b, op = vc
        allowed = ("!=", "≠") if op in ("!=", "≠") else ("!=", "≠", "<", ">")
        fn = _match_text_app_cmp(cons, a, b, allowed)
        if fn is not None:
            return {fn}
        return None

    # Contrapositive form: ``f(a) == f(b) -> a == b``
    vc_cons = _match_text_var_cmp(cons, ("==",))
    if vc_cons is not None:
        a, b, _op = vc_cons
        fn = _match_text_app_cmp(ante, a, b, ("==",))
        if fn is not None:
            return {fn}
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


def collect_index_symbols(expr: LIRExpr, loop_var: str) -> set[str]:
    """Collect indirect buffer names and non-loop symbols referenced in an index."""
    from dataclasses import fields, is_dataclass

    syms: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, LIRLoad):
            syms.add(cur.buffer)
            stack.extend(cur.indices)
        elif isinstance(cur, LIRVar):
            if cur.name != loop_var:
                syms.add(cur.name)
        elif isinstance(cur, (tuple, list)):
            stack.extend(cur)
        elif is_dataclass(cur):
            for f in fields(cur):
                val = getattr(cur, f.name)
                if isinstance(val, (tuple, list)) or is_dataclass(val):
                    stack.append(val)
    return syms


def verify_contract_witness_for_loop(
    contract: DisjointWriteContract,
    loop_var: str,
    unproved_buffers: Mapping[str, str],
    unproved_index_symbols: Mapping[str, set[str]],
    *,
    context: str,
) -> None:
    """Verify that a certified contract witness actually matches the loop's writes.

    For ``"Lean-proved"`` / ``"ISL-decided"`` contracts, refuses any witness
    whose proved statement does not express a sound, hypothesis-free
    disjoint-write obligation or whose proved target symbols do not match every
    unproved buffer (or one of its indirect index symbols).
    """
    if contract.evidence not in ("Lean-proved", "ISL-decided"):
        return
    proved_targets = (
        _disjoint_write_targets(contract.witness)
        if contract.witness is not None
        else None
    )
    if not proved_targets:
        raise LIRTransformError(
            f"{context}: contract claims {contract.evidence!r} without a witness "
            "stating a disjoint-write/injectivity obligation"
        )
    witness_stmt = str(getattr(contract.witness, "statement", "") or "").strip()
    for buf in sorted(unproved_buffers):
        expected = {buf} | set(unproved_index_symbols.get(buf, ()))
        if not (proved_targets & expected):
            raise LIRTransformError(
                f"{context}: {contract.evidence!r} witness ({witness_stmt!r}) "
                f"does not match the disjoint-write obligation for buffer "
                f"{buf!r} across loop {loop_var!r} (expected witness to "
                f"prove disjointness/injectivity for one of {sorted(expected)}, "
                f"got {sorted(proved_targets)})"
            )


def _infer_witness_evidence(witness: Any) -> str:
    """Validate an optional witness (e.g. lanky Fact/Claim/Theorem) and classify it."""
    if witness is None:
        return "Lanky-contract"

    status = getattr(witness, "status", None)
    status_name = getattr(status, "name", None)
    status_val = getattr(status, "value", None)
    if status_name == "REFUTED" or status_val == "refuted":
        stmt = getattr(witness, "statement", repr(witness))
        raise LIRTransformError(
            f"Refused DisjointWriteContract: witness has status REFUTED ({stmt})"
        )
    if status_name in ("CERTIFIED", "PROVED") or status_val in ("certified", "proved"):
        decided_by = str(getattr(witness, "decided_by", "") or "").lower()
        if ("lean" in decided_by or status_name == "CERTIFIED") and (
            _statement_expresses_disjoint_writes(witness)
        ):
            return "Lean-proved"
        return "Lanky-contract"
    if status_name == "DECIDED" or status_val == "decided":
        decided_by = str(getattr(witness, "decided_by", "") or "").lower()
        if "isl" in decided_by and _statement_expresses_disjoint_writes(witness):
            return "ISL-decided"
        return "Lanky-contract"
    return "Lanky-contract"


@dataclass(frozen=True)
class DisjointWriteContract:
    """Explicit disjoint-write contract justifying non-affine loop parallelization.

    Integrates cleanly with ``lanky`` ``Fact``, ``Claim``, ``Theorem``, or
    ``Axiom`` witnesses (without requiring proof execution at schedule time)
    as well as structured injectivity/partition specifications.
    """

    loop_var: str
    buffers: tuple[str, ...] = ()
    statement: str = ""
    kind: str = "injective"
    witness: Any = None
    evidence: str = "Lanky-contract"

    def __post_init__(self) -> None:
        if not self.loop_var or not isinstance(self.loop_var, str):
            raise LIRTransformError(
                f"DisjointWriteContract.loop_var must be a non-empty string, "
                f"got {self.loop_var!r}"
            )
        object.__setattr__(self, "buffers", tuple(self.buffers))
        if self.evidence not in EVIDENCE_LABELS:
            raise LIRTransformError(
                f"Invalid evidence label {self.evidence!r}; expected one of "
                f"{sorted(EVIDENCE_LABELS)}"
            )
        inferred: str | None = None
        if self.witness is not None:
            inferred = _infer_witness_evidence(self.witness)
            if self.evidence == "Lanky-contract":
                object.__setattr__(self, "evidence", inferred)
        if self.evidence == "Lean-proved" and inferred != "Lean-proved":
            if self.witness is not None and not _statement_expresses_disjoint_writes(
                self.witness
            ):
                w_stmt = getattr(self.witness, "statement", repr(self.witness))
                raise LIRTransformError(
                    "DisjointWriteContract cannot claim evidence='Lean-proved': "
                    f"witness statement ({w_stmt!r}) does not express a "
                    "disjoint-write/injectivity obligation"
                )
            raise LIRTransformError(
                "DisjointWriteContract cannot claim evidence='Lean-proved' "
                "without a certified Lean witness (pass a certified lanky.Fact "
                "or use evidence='Lanky-contract')"
            )
        if self.evidence == "ISL-decided" and inferred not in (
            "ISL-decided",
            "Lean-proved",
        ):
            if self.witness is not None and not _statement_expresses_disjoint_writes(
                self.witness
            ):
                w_stmt = getattr(self.witness, "statement", repr(self.witness))
                raise LIRTransformError(
                    "DisjointWriteContract cannot claim evidence='ISL-decided': "
                    f"witness statement ({w_stmt!r}) does not express a "
                    "disjoint-write/injectivity obligation"
                )
            raise LIRTransformError(
                "DisjointWriteContract cannot claim evidence='ISL-decided' "
                "without an ISL-decided witness (use evidence='Lanky-contract')"
            )
        if not self.statement:
            if self.witness is not None and hasattr(self.witness, "statement"):
                object.__setattr__(self, "statement", str(self.witness.statement))
            elif self.witness is not None and hasattr(self.witness, "__name__"):
                object.__setattr__(self, "statement", str(self.witness.__name__))
            else:
                bufs = ", ".join(self.buffers) if self.buffers else "*"
                object.__setattr__(
                    self,
                    "statement",
                    f"disjoint writes across {self.loop_var} on ({bufs})",
                )

    @classmethod
    def from_lanky(
        cls,
        witness: Any,
        *,
        loop_var: str,
        buffers: Sequence[str] = (),
        kind: str = "lanky-fact",
        statement: str | None = None,
    ) -> DisjointWriteContract:
        """Build a :class:`DisjointWriteContract` backed by a ``lanky`` object."""
        if witness is None:
            raise LIRTransformError(
                "DisjointWriteContract.from_lanky requires a non-None witness"
            )
        evidence = _infer_witness_evidence(witness)
        if statement is None:
            if hasattr(witness, "statement") and witness.statement:
                statement = str(witness.statement)
            elif hasattr(witness, "fn") and hasattr(witness.fn, "__name__"):
                statement = f"lanky claim {witness.fn.__name__}"
            elif hasattr(witness, "__name__"):
                statement = str(witness.__name__)
            else:
                statement = repr(witness)
        return cls(
            loop_var=loop_var,
            buffers=tuple(buffers),
            statement=statement,
            kind=kind,
            witness=witness,
            evidence=evidence,
        )

    @classmethod
    def injective(
        cls,
        loop_var: str,
        index_array: str,
        *,
        buffers: Sequence[str] = (),
        witness: Any = None,
    ) -> DisjointWriteContract:
        """Declare that ``index_array[loop_var]`` is injective across iterations."""
        stmt = (
            f"forall {loop_var}_1 != {loop_var}_2, "
            f"{index_array}[{loop_var}_1] != {index_array}[{loop_var}_2]"
        )
        return cls(
            loop_var=loop_var,
            buffers=tuple(buffers),
            statement=stmt,
            kind="injective",
            witness=witness,
        )

    @classmethod
    def partition(
        cls,
        loop_var: str,
        partition_name: str,
        *,
        buffers: Sequence[str] = (),
        witness: Any = None,
    ) -> DisjointWriteContract:
        """Declare that iterations of ``loop_var`` partition ``partition_name``."""
        stmt = f"iterations of {loop_var} partition writes via {partition_name}"
        return cls(
            loop_var=loop_var,
            buffers=tuple(buffers),
            statement=stmt,
            kind="partition",
            witness=witness,
        )


@dataclass(frozen=True)
class LIRTransformRecord:
    """Immutable audit record of one transform applied on :class:`LIRSchedule`."""

    transform: str
    target: str
    evidence: str
    contract: DisjointWriteContract | None = None
    waiver: str | None = None
    details: str = ""
    regions_created: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.evidence not in EVIDENCE_LABELS:
            raise ValueError(
                f"Invalid evidence label {self.evidence!r}; expected one of "
                f"{sorted(EVIDENCE_LABELS)}"
            )
        object.__setattr__(self, "regions_created", tuple(self.regions_created))


@dataclass(frozen=True)
class LIRAffineRegionInfo:
    """Summary of an explicit or auto-discovered region in an LIRKernel."""

    name: str
    explicit: bool
    path: tuple[int | str, ...]
    stmt_slice: tuple[int, int]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    read_write: tuple[str, ...]
    params: tuple[str, ...]
    loop_vars: tuple[str, ...]
    liftable: bool
    region_node: LIRAffineRegion | None
    stmts: tuple[LIRStmt, ...]
    is_affine: bool = True
    semantic_path: str = ""
    enclosing_loops: tuple[str, ...] = ()
    anchor_kind: str = "auto"
    labels: tuple[str, ...] = ()
    hierarchical_path: str = ""
    parent_region: str | None = None

    @property
    def id(self) -> str:
        return self.name

    @property
    def status(self) -> str:
        return AFFINE_STATUS if self.is_affine else NON_AFFINE_STATUS

    @property
    def writes(self) -> tuple[str, ...]:
        return self.outputs

    @property
    def reads(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.inputs, *self.read_write)))

    @property
    def loops(self) -> tuple[str, ...]:
        return self.loop_vars

    def to_handle(self) -> RegionHandle:
        sem = self.semantic_path or build_semantic_path(
            self.enclosing_loops, self.loop_vars, self.outputs, fallback=self.name
        )
        akind: Any = (
            self.anchor_kind
            if self.anchor_kind in ("region", "label", "callee", "transform", "auto")
            else ("region" if self.explicit else "auto")
        )
        return RegionHandle(
            id=self.name,
            semantic_path=sem,
            is_affine=self.is_affine,
            liftable=self.liftable,
            anchor=self.name if self.explicit else None,
            anchor_kind=akind,
            enclosing_loops=self.enclosing_loops,
            loops=self.loop_vars,
            inputs=self.inputs,
            outputs=self.outputs,
            read_write=self.read_write,
            params=self.params,
            labels=self.labels,
            path=self.path,
            stmt_slice=self.stmt_slice,
            hierarchical_path=(
                self.hierarchical_path or (self.name if self.explicit else "")
            ),
            parent_region=self.parent_region,
        )


class CompiledLIRKernel:
    """Compiled pure-LIR C99 shared library callable (zero ``loopy``)."""

    def __init__(
        self,
        kernel: LIRKernel,
        c_source: str,
        lib_path: Path,
        tmpdir: tempfile.TemporaryDirectory[str],
        *,
        evidence: Sequence[str] = (),
    ) -> None:
        self.kernel = kernel
        self.c_source = c_source
        self.lib_path = lib_path
        self._tmpdir = tmpdir
        from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL
        from loopty.ir.lir._foreign_c import has_foreign_calls

        ev_list = list(dict.fromkeys(evidence))
        if has_foreign_calls(kernel):
            ev_list = [
                e for e in ev_list if e not in ("ISL-decided", "Lean-proved")
            ]
            if FOREIGN_EVIDENCE_LABEL not in ev_list:
                ev_list.append(FOREIGN_EVIDENCE_LABEL)
        elif not ev_list:
            ev_list.append("structural-checked")
        self.evidence: tuple[str, ...] = tuple(ev_list)
        self._lib = ctypes.CDLL(str(lib_path))
        self._fn = getattr(self._lib, kernel.name)
        argtypes: list[Any] = []
        for p in kernel.params:
            ct = _LIR_SCALAR_TO_CTYPES[p.dtype.scalar]
            if p.is_buffer:
                argtypes.append(ctypes.POINTER(ct))
            elif p.dtype.is_complex:
                argtypes.extend((ct, ct))
            else:
                argtypes.append(ct)
        self._fn.argtypes = argtypes
        self._fn.restype = (
            None
            if kernel.return_type is None
            else _LIR_SCALAR_TO_CTYPES[kernel.return_type.scalar]
        )

    def execute(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Run the compiled C99 kernel on ``args`` and return buffer outputs."""
        import numpy as np

        unwrapped: dict[str, Any] = {}
        for k, v in args.items():
            if (
                hasattr(v, "numpy")
                and callable(v.numpy)
                and not isinstance(v, np.ndarray)
            ):
                unwrapped[k] = v.numpy()
            else:
                unwrapped[k] = v

        # Infer implicit integer size parameters from passed buffer shapes
        # and validate every buffer's rank & per-axis extents before calling C.
        from loopty.ir._lir_shapes import (
            solve_lir_symbolic_sizes,
            validate_lir_buffer_shapes,
        )

        inferred_sizes = solve_lir_symbolic_sizes(self.kernel.params, unwrapped)
        validate_lir_buffer_shapes(
            self.kernel.name, self.kernel.params, unwrapped, inferred_sizes
        )

        call_vals: list[Any] = []
        outputs: dict[str, Any] = {}
        keepalive: list[Any] = []
        for p in self.kernel.params:
            if p.name in unwrapped:
                val = unwrapped[p.name]
            elif not p.is_buffer and p.name in inferred_sizes:
                val = inferred_sizes[p.name]
            else:
                raise KeyError(
                    f"Missing argument {p.name!r} for LIRKernel {self.kernel.name!r}"
                )
            ct = _LIR_SCALAR_TO_CTYPES[p.dtype.scalar]
            if p.is_buffer:
                expected_dtype = np.dtype(_LIR_SCALAR_TO_NUMPY_NAME[p.dtype.scalar])
                if p.layout == "F":
                    arr = np.asfortranarray(val, dtype=expected_dtype)
                    if (
                        arr is not val
                        and isinstance(val, np.ndarray)
                        and not p.readonly
                    ):
                        f_ok = val.flags["F_CONTIGUOUS"]
                        raise TypeError(
                            f"Mutable Fortran-layout buffer argument {p.name!r} must "
                            f"be F-contiguous with dtype {expected_dtype}, got "
                            f"dtype={val.dtype} f_contiguous={f_ok}"
                        )
                else:
                    arr = np.ascontiguousarray(val, dtype=expected_dtype)
                    if (
                        arr is not val
                        and isinstance(val, np.ndarray)
                        and not p.readonly
                    ):
                        c_ok = val.flags["C_CONTIGUOUS"]
                        raise TypeError(
                            f"Mutable buffer argument {p.name!r} must be C-contiguous "
                            f"with dtype {expected_dtype}, got dtype={val.dtype} "
                            f"c_contiguous={c_ok}"
                        )
                keepalive.append(arr)
                call_vals.append(arr.ctypes.data_as(ctypes.POINTER(ct)))
                if not p.readonly:
                    outputs[p.name] = arr
            else:
                if p.dtype.is_complex:
                    cval = complex(val)
                    call_vals.extend((ct(cval.real), ct(cval.imag)))
                elif p.dtype.is_bool:
                    call_vals.append(ct(bool(val)))
                elif p.dtype.is_int:
                    call_vals.append(ct(int(val)))
                else:
                    call_vals.append(ct(float(val)))

        ret = self._fn(*call_vals)
        if self.kernel.return_type is not None:
            outputs["__return__"] = ret
        return outputs

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if args:
            bound = {
                p.name: v
                for p, v in zip(self.kernel.params, args, strict=False)
            }
            bound.update(kwargs)
            return self.execute(bound)
        return self.execute(kwargs)

    def close(self) -> None:
        self._tmpdir.cleanup()


# ---------------------------------------------------------------------------
# Internal Scope, Effect, Substitution & Path Helpers (ZERO loopy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BufSpec:
    name: str
    dtype: LIRType
    shape: tuple[LIRExpr, ...]
    address_space: AddressSpace
    readonly: bool
    is_scalar_alloc: bool = False


@dataclass
class _BlockEffects:
    vars_read: set[str]
    vars_defined: set[str]
    bufs_read: set[str]
    bufs_written: set[str]
    outer_scalar_writes: set[str]
    local_bufs: set[str]
    local_scalar_allocs: set[str]
    loads: list[LIRLoad]
    stores: list[LIRStore]
    atomics: list[LIRAtomic]
    calls: list[LIRKernelCall]
    has_barrier: bool
    has_while: bool
    loop_vars: list[str]
    foreign_calls: list[LIRForeignCall] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.foreign_calls is None:
            self.foreign_calls = []

