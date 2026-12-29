"""Contraction pattern matching and expression/ISL helpers for symmetric folding."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.term import Term


def _flatten_product(expr: Any) -> list[Any]:
    from lanky.terms import Product

    from loopty.ir.expr import PRODUCT_TYPES
    from loopty.ir.term import ExplicitProduct

    if isinstance(expr, PRODUCT_TYPES | Product | ExplicitProduct):
        out: list[Any] = []
        for c in expr.children:
            out.extend(_flatten_product(c))
        return out
    return [expr]


def _make_product(factors: Sequence[Any]) -> Any:
    from lanky.terms import Product

    items = list(factors)
    if not items:
        return 1
    if len(items) == 1:
        return items[0]
    return Product(tuple(items))


def _expr_uses_var(expr: Any, name: str) -> bool:
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | complex | bool | str | bytes):
            continue
        if isinstance(cur, VAR_TYPES):
            if cur.name == name:
                return True
        elif isinstance(cur, tuple | list):
            stack.extend(cur)
        elif isinstance(cur, SUBSCRIPT_TYPES):
            stack.append(cur.index)
        elif isinstance(kids := getattr(cur, "children", None), tuple):
            stack.extend(kids)
        elif callable(kids):
            stack.extend(kids())
        else:
            for attr in (
                "numerator",
                "denominator",
                "base",
                "exponent",
                "child",
                "operand",
            ):
                val = getattr(cur, attr, None)
                if val is not None:
                    stack.append(val)
    return False


def _replace_var_in_expr(expr: Any, old: str, repl: Any) -> Any:
    from loopty.ir.expr import VAR_TYPES
    from loopty.schedule.batch_lift import _rebuild_expr_children

    def _walk(node: Any) -> Any:
        if isinstance(node, VAR_TYPES) and node.name == old:
            return repl
        return _rebuild_expr_children(node, _walk)

    return _walk(expr)


def _rect_isl_set(
    dim_bounds: Sequence[tuple[str, Any]],
    *,
    extra_params: Sequence[str] = (),
    odd_checks: Sequence[Any] = (),
    pinned_dims: Sequence[tuple[str, Any, Any]] = (),
) -> Any:
    """Build an ``isl.Set`` with rectangular bounds, pinned dims, and odd checks."""
    import islpy as isl

    from loopty.ir.expr import (
        FLOORDIV_TYPES,
        VAR_TYPES,
    )

    params: list[str] = []
    for p in extra_params:
        if p not in params:
            params.append(p)

    def _collect_params(ext: Any) -> None:
        if isinstance(ext, VAR_TYPES):
            if ext.name not in params:
                params.append(ext.name)
        elif isinstance(ext, FLOORDIV_TYPES):
            _collect_params(ext.numerator)
        elif isinstance(kids := getattr(ext, "children", None), tuple):
            for c in kids:
                _collect_params(c)
        elif callable(kids):
            for c in kids():
                _collect_params(c)

    for _d, ext in dim_bounds:
        _collect_params(ext)
    for _d, val_ext, hi_ext in pinned_dims:
        _collect_params(val_ext)
        _collect_params(hi_ext)
    for ext in odd_checks:
        _collect_params(ext)

    def _fmt_ext(ext: Any) -> str:
        if isinstance(ext, int):
            return str(ext)
        if isinstance(ext, VAR_TYPES):
            return ext.name
        if isinstance(ext, FLOORDIV_TYPES):
            return f"floord({_fmt_ext(ext.numerator)}, {ext.denominator})"
        raise ValueError(f"unsupported extent expression {ext!r}")

    constraints: list[str] = [f"{p} >= 0" for p in params]
    all_dims: list[str] = []
    for d, ext in dim_bounds:
        all_dims.append(d)
        constraints.append(f"0 <= {d} < {_fmt_ext(ext)}")
    for d, val_ext, hi_ext in pinned_dims:
        all_dims.append(d)
        constraints.append(f"{d} = {_fmt_ext(val_ext)}")
        constraints.append(f"0 <= {d} < {_fmt_ext(hi_ext)}")
    for ext in odd_checks:
        constraints.append(f"({_fmt_ext(ext)}) % 2 = 1")

    p_hdr = f"[{', '.join(params)}] -> " if params else ""
    d_hdr = ", ".join(all_dims)
    c_str = " and ".join(constraints) if constraints else "true"
    return isl.Set(f"{p_hdr}{{ [{d_hdr}] : {c_str} }}")


def _half_extent(ext: Any) -> Any:
    if isinstance(ext, int):
        return ext // 2
    from lanky.ir import FloorDiv as _lanky_FloorDiv

    return _lanky_FloorDiv(ext, 2)


def _mirror_index(ext: Any, var: Any) -> Any:
    from lanky.terms import Add, Product

    if isinstance(ext, int):
        return Add((ext - 1, Product((-1, var))))
    return Add((ext, -1, Product((-1, var))))


@dataclass
class _MatchedContraction:
    stmt_index: int
    stmt: Any
    red: Any
    j_name: str
    k_name: str
    N_ext: Any
    M_ext: Any
    M_name: str
    m_k_ax: int
    m_j_ax: int
    X_name: str
    x_indices: tuple[Any, ...]
    x_j_ax: int
    y_indices: tuple[Any, ...]
    y_k_ax: int
    other_factors: tuple[Any, ...]


def _match_contractions(
    term: Term,
    axis_name: str,
) -> list[_MatchedContraction]:
    """Find all contraction statements in ``term`` foldable along ``axis_name``."""
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    arr_types = term.array_types
    matches: list[_MatchedContraction] = []

    for s_idx, stmt in enumerate(term.stmts):
        if stmt.kind != "assign" or stmt.guard is not None:
            continue
        if not isinstance(stmt.expr, Reduction) or stmt.expr.op != "sum":
            continue
        red = stmt.expr
        factors = _flatten_product(red.body)
        if len(factors) < 2 or red.clause is not None:
            continue

        # Identify whether axis_name is a reduction iname (j) or output iname (k).
        cand_j: str | None = None
        cand_k: str | None = None
        if axis_name in red.inames:
            cand_j = axis_name
        elif axis_name in stmt.inames:
            cand_k = axis_name
        else:
            continue

        # Find a 2D matrix factor M[k, j] or M[j, k]
        m_factor_idx: int | None = None
        m_name = ""
        m_k_ax = 0
        m_j_ax = 1
        j_name = ""
        k_name = ""

        for f_idx, fac in enumerate(factors):
            if not (
                isinstance(fac, SUBSCRIPT_TYPES)
                and isinstance(fac.aggregate, VAR_TYPES)
                and isinstance(fac.index, tuple)
                and len(fac.index) == 2
            ):
                continue
            i0, i1 = fac.index
            if not (isinstance(i0, VAR_TYPES) and isinstance(i1, VAR_TYPES)):
                continue
            n0, n1 = i0.name, i1.name
            if n0 in stmt.inames and n1 in red.inames:
                if (cand_j is None or n1 == cand_j) and (
                    cand_k is None or n0 == cand_k
                ):
                    m_factor_idx = f_idx
                    m_name = fac.aggregate.name
                    m_k_ax, m_j_ax = 0, 1
                    k_name, j_name = n0, n1
                    break
            elif n1 in stmt.inames and n0 in red.inames:
                if (cand_j is None or n0 == cand_j) and (
                    cand_k is None or n1 == cand_k
                ):
                    m_factor_idx = f_idx
                    m_name = fac.aggregate.name
                    m_k_ax, m_j_ax = 1, 0
                    k_name, j_name = n1, n0
                    break

        if m_factor_idx is None:
            continue

        # Find the unique input factor X[..., j, ...] using j_name (and not k_name)
        x_factor_idx: int | None = None
        x_name = ""
        x_indices: tuple[Any, ...] = ()
        x_j_ax = -1
        bad = False
        for f_idx, fac in enumerate(factors):
            if f_idx == m_factor_idx:
                continue
            uses_j = _expr_uses_var(fac, j_name)
            uses_k = _expr_uses_var(fac, k_name)
            if uses_k:
                bad = True
                break
            if uses_j:
                if x_factor_idx is not None:
                    bad = True
                    break
                if not (
                    isinstance(fac, SUBSCRIPT_TYPES)
                    and isinstance(fac.aggregate, VAR_TYPES)
                ):
                    bad = True
                    break
                idx_t = fac.index if isinstance(fac.index, tuple) else (fac.index,)
                j_positions = [
                    p
                    for p, ix in enumerate(idx_t)
                    if isinstance(ix, VAR_TYPES) and ix.name == j_name
                ]
                if len(j_positions) != 1 or any(
                    _expr_uses_var(ix, j_name)
                    for p, ix in enumerate(idx_t)
                    if p != j_positions[0]
                ):
                    bad = True
                    break
                x_factor_idx = f_idx
                x_name = fac.aggregate.name
                x_indices = idx_t
                x_j_ax = j_positions[0]

        if bad or x_factor_idx is None:
            continue

        # Check assignee Y[..., k, ...] has k_name at exactly one axis
        y_indices = stmt.assignee.indices
        k_positions = [
            p
            for p, ix in enumerate(y_indices)
            if isinstance(ix, VAR_TYPES) and ix.name == k_name
        ]
        if len(k_positions) != 1 or any(
            _expr_uses_var(ix, k_name)
            for p, ix in enumerate(y_indices)
            if p != k_positions[0]
        ):
            continue
        y_k_ax = k_positions[0]

        if (
            m_name not in arr_types
            or x_name not in arr_types
            or stmt.assignee.array not in arr_types
        ):
            continue
        m_type = arr_types[m_name]
        x_type = arr_types[x_name]
        y_type = arr_types[stmt.assignee.array]
        if (
            m_type.domain is not None
            or x_type.domain is not None
            or y_type.domain is not None
            or any(m_type.ragged)
            or any(x_type.ragged)
            or any(y_type.ragged)
        ):
            continue

        N_ext = m_type.axes[m_j_ax]
        M_ext = m_type.axes[m_k_ax]
        other_factors = tuple(
            fac
            for f_idx, fac in enumerate(factors)
            if f_idx not in (m_factor_idx, x_factor_idx)
        )
        matches.append(
            _MatchedContraction(
                stmt_index=s_idx,
                stmt=stmt,
                red=red,
                j_name=j_name,
                k_name=k_name,
                N_ext=N_ext,
                M_ext=M_ext,
                M_name=m_name,
                m_k_ax=m_k_ax,
                m_j_ax=m_j_ax,
                X_name=x_name,
                x_indices=x_indices,
                x_j_ax=x_j_ax,
                y_indices=y_indices,
                y_k_ax=y_k_ax,
                other_factors=other_factors,
            )
        )
    return matches
