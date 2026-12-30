# SPDX-License-Identifier: MIT
"""Generalized vectorized runtime bounds checker for multi-D / guarded / ragged kernels.

Handles open ``in-bounds`` facts whose guards and subscript expressions depend
only on read-only arrays, scalar parameters, size parameters, loop variables,
and ragged row lengths — without ever executing floating-point kernel bodies
or copying output buffers in the pure-Python interpreter.

Key properties:
- **Zero soundness weakening**: exact ISL loop-domain bounds, exact short-circuit
  guard evaluation (``and`` / ``or`` / ``if`` / ``where``), nested subscript
  validation before dereference, exact Python big-int fallback on potential
  ``int64`` overflow, and empty-loop awareness (never falsely refuses when an
  enclosing loop has 0 iterations or a guard is false).
- **Zero irrelevant-dimension work**: loop variables not referenced by the guard
  or checked axis expression are projected out (checking only non-emptiness),
  and separable additive loop variables (e.g. ``ring_mode_idx[j, 0] + r0`` or
  ``offsets[i] + k``) are folded analytically via their exact ``[lo, hi - 1]``
  bounds rather than expanded into a meshgrid.
- **Bounded memory**: multi-dimensional active domains are chunked along the
  outermost active loop variable so peak memory stays small even for huge grids.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "NeedConcreteFallback",
    "VectorizedBoundsPlan",
    "extract_vectorized_checks",
]

_CHUNK_TARGET_POINTS = 262_144
_SAFE_ADD_LIMIT = 1 << 60
_SAFE_MUL_LIMIT = 1 << 30


_EXPR_TYPES: dict[str, Any] | None = None


def _get_expr_types() -> dict[str, Any]:
    global _EXPR_TYPES
    if _EXPR_TYPES is not None:
        return _EXPR_TYPES
    from lanky.ir import Abs, Extremum

    from loopty.ir.expr import (
        ADD_TYPES,
        BITWISE_AND_TYPES,
        BITWISE_NOT_TYPES,
        BITWISE_OR_TYPES,
        BITWISE_XOR_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LEFT_SHIFT_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        MAX_TYPES,
        MIN_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        RIGHT_SHIFT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
        Cast,
    )
    from loopty.ir.term import Access

    _EXPR_TYPES = {
        "Abs": Abs,
        "Access": Access,
        "ADD": ADD_TYPES,
        "BIT_AND": BITWISE_AND_TYPES,
        "BIT_NOT": BITWISE_NOT_TYPES,
        "BIT_OR": BITWISE_OR_TYPES,
        "BIT_XOR": BITWISE_XOR_TYPES,
        "CALL": CALL_TYPES,
        "Cast": Cast,
        "CMP": COMPARISON_TYPES,
        "Extremum": Extremum,
        "FLOORDIV": FLOORDIV_TYPES,
        "IF": IF_TYPES,
        "LSHIFT": LEFT_SHIFT_TYPES,
        "LAND": LOGICAL_AND_TYPES,
        "LNOT": LOGICAL_NOT_TYPES,
        "LOR": LOGICAL_OR_TYPES,
        "MAX": MAX_TYPES,
        "MIN": MIN_TYPES,
        "POW": POWER_TYPES,
        "PROD": PRODUCT_TYPES,
        "QUOT": QUOTIENT_TYPES,
        "REM": REMAINDER_TYPES,
        "RSHIFT": RIGHT_SHIFT_TYPES,
        "SUB": SUBSCRIPT_TYPES,
        "VAR": VAR_TYPES,
    }
    return _EXPR_TYPES


class NeedConcreteFallback(Exception):
    """Signal that a runtime edge case requires concrete interpreter fallback."""


# ---------------------------------------------------------------------------
# Compiled-once descriptors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AffineLinear:
    """Integer linear form ``(const + sum(coeff * var)) / denom``, ``denom >= 1``."""

    const: int
    terms: tuple[tuple[str, int], ...]
    denom: int = 1


@dataclass(frozen=True)
class _LoopAxisBound:
    """Exact affine lower/upper bounds for one loop variable."""

    iname: str
    lowers: tuple[_AffineLinear, ...]
    uppers: tuple[_AffineLinear, ...]  # inclusive: var <= floor(num / denom)
    divisibility: tuple[_AffineLinear, ...] = ()  # exact equality num % denom == 0


@dataclass(frozen=True)
class _FoldedAddVar:
    """A separable additive loop variable ``+ coeff * var`` folded into min/max."""

    bound: _LoopAxisBound
    coeff: int


@dataclass(frozen=True)
class _DirectSliceSpec:
    """Zero-copy NumPy slice fast-path for unguarded ``scale * idx[...] + off``."""

    index_array: str
    scale: int
    const_offset: int
    # Each entry is ("const", int) or ("active", active_bound_idx).
    sub_specs: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class _VectorizedAxisCheck:
    """Compiled-once vectorized bounds check for one axis of one open access."""

    stmt_id: str
    target_array: str
    axis: int  # >= 0 for dense target axis; -1 for 2D ragged target (row, col)
    target_is_ragged: bool
    base_expr: Any  # expression for axis (or (row_expr, col_expr) if ragged)
    scalar_nonempty: tuple[_LoopAxisBound, ...]
    scalar_pcs: tuple[tuple[_AffineLinear, bool], ...]
    deferred_pc_reqs: tuple[tuple[_AffineLinear, bool, frozenset[str]], ...]
    active_bounds: tuple[_LoopAxisBound, ...]
    extra_ne_reqs: tuple[tuple[_LoopAxisBound, frozenset[str]], ...]
    folded_adds: tuple[_FoldedAddVar, ...]
    folded_all_scalar: bool
    guard_reqs: tuple[tuple[Any, frozenset[str]], ...]
    reflected_map: Mapping[str, Any]
    rag_axis_map: Mapping[str, str]
    tables_map: Mapping[str, np.ndarray]
    outer_chunkable: bool
    inner_scalar_bounds: tuple[_LoopAxisBound | None, ...]
    direct_slice: _DirectSliceSpec | None = None
    target_bound_expr: Any | None = None  # Shape expr for scratch/temp targets
    static_proof: Any | None = None
    unguarded_fast: Any | None = None
    fallback_to_concrete: bool = False


@dataclass(frozen=True)
class VectorizedBoundsPlan:
    """Executable collection of vectorized checks covering all open in-bounds facts."""

    term_name: str
    checks: tuple[_VectorizedAxisCheck, ...]

    def check(
        self,
        supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
    ) -> None:
        """Raise ``IndexError`` if any checked access would index out of bounds."""
        from loopty.backends._runtime_bounds_eval import (
            _CallContext,
            _run_axis_check,
        )

        ctx = _CallContext(supplied, sizes)
        for chk in self.checks:
            _run_axis_check(self.term_name, chk, ctx)


# ---------------------------------------------------------------------------
# Expression & ISL inspection helpers (compile-time only)
# ---------------------------------------------------------------------------


def _expr_vars_and_arrays(
    expr: Any,
    reflected_map: Mapping[str, Any],
    *,
    _seen_reflected: frozenset[str] = frozenset(),
) -> tuple[set[str], set[str]] | None:
    """Collect ``(var_names, array_names)`` in ``expr``, or ``None`` if unsupported."""
    from lanky.ir import Abs, Extremum

    from loopty.ir.expr import (
        ADD_TYPES,
        BITWISE_AND_TYPES,
        BITWISE_NOT_TYPES,
        BITWISE_OR_TYPES,
        BITWISE_XOR_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LEFT_SHIFT_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        MAX_TYPES,
        MIN_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        RIGHT_SHIFT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
        Cast,
    )
    from loopty.ir.term import Access

    var_names: set[str] = set()
    arr_names: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        if node is None or isinstance(
            node, (bool, int, float, np.bool_, np.integer, np.floating)
        ):
            continue
        if isinstance(node, VAR_TYPES):
            nm = node.name
            var_names.add(nm)
            if nm in reflected_map and nm not in _seen_reflected:
                sub = _expr_vars_and_arrays(
                    reflected_map[nm],
                    reflected_map,
                    _seen_reflected=_seen_reflected | {nm},
                )
                if sub is None:
                    return None
                var_names.update(sub[0])
                arr_names.update(sub[1])
            continue
        if isinstance(node, Access):
            arr_names.add(node.array)
            stack.extend(node.indices)
            continue
        if isinstance(node, SUBSCRIPT_TYPES):
            agg = node.aggregate
            if not isinstance(agg, VAR_TYPES):
                return None
            arr_names.add(agg.name)
            idx = node.index
            if isinstance(idx, tuple):
                stack.extend(idx)
            else:
                stack.append(idx)
            continue
        if isinstance(
            node,
            (
                ADD_TYPES,
                PRODUCT_TYPES,
                LOGICAL_AND_TYPES,
                LOGICAL_OR_TYPES,
                BITWISE_AND_TYPES,
                BITWISE_OR_TYPES,
                BITWISE_XOR_TYPES,
                MIN_TYPES,
                MAX_TYPES,
            ),
        ):
            stack.extend(node.children)
            continue
        if isinstance(node, Extremum):
            stack.extend(node.children)
            continue
        if isinstance(node, (FLOORDIV_TYPES, REMAINDER_TYPES, QUOTIENT_TYPES)):
            stack.append(node.numerator)
            stack.append(node.denominator)
            continue
        if isinstance(node, POWER_TYPES):
            stack.append(node.base)
            stack.append(node.exponent)
            continue
        if isinstance(node, COMPARISON_TYPES):
            stack.append(node.left)
            stack.append(node.right)
            continue
        if isinstance(node, (LOGICAL_NOT_TYPES, BITWISE_NOT_TYPES)):
            stack.append(node.child)
            continue
        if isinstance(node, Abs):
            stack.append(node.child)
            continue
        if isinstance(node, Cast):
            stack.append(node.operand)
            continue
        if isinstance(node, IF_TYPES):
            stack.append(node.condition)
            stack.append(node.then)
            stack.append(node.else_)
            continue
        if isinstance(node, (LEFT_SHIFT_TYPES, RIGHT_SHIFT_TYPES)):
            stack.append(node.shiftee)
            stack.append(node.shift)
            continue
        if isinstance(node, CALL_TYPES):
            fn = node.function
            if not isinstance(fn, VAR_TYPES) or fn.name not in (
                "abs",
                "min",
                "max",
                "bit_and",
                "bit_or",
                "bit_xor",
                "lshift",
                "rshift",
                "floor",
                "ceil",
                "trunc",
                "cast",
            ):
                return None
            stack.extend(node.parameters)
            continue
        return None
    return var_names, arr_names


def _extract_isl_bounds(
    dom: Any,
    inames: Sequence[str],
) -> tuple[tuple[_LoopAxisBound, ...], tuple[tuple[_AffineLinear, bool], ...]] | None:
    """Extract affine loop bounds and parameter constraints from an ``isl.Set``."""
    import islpy as isl

    if dom is None:
        return None
    bsets = dom.get_basic_sets()
    if len(bsets) != 1:
        return None
    bs = bsets[0]
    n_set = bs.dim(isl.dim_type.set)
    n_param = bs.dim(isl.dim_type.param)
    n_div = bs.dim(isl.dim_type.div)
    if n_set != len(inames):
        return None

    set_names = [bs.get_dim_name(isl.dim_type.set, k) for k in range(n_set)]
    if tuple(set_names) != tuple(inames):
        return None
    param_names = [bs.get_dim_name(isl.dim_type.param, k) for k in range(n_param)]

    lowers: list[list[_AffineLinear]] = [[] for _ in range(n_set)]
    uppers: list[list[_AffineLinear]] = [[] for _ in range(n_set)]
    divis: list[list[_AffineLinear]] = [[] for _ in range(n_set)]
    param_conds: list[tuple[_AffineLinear, bool]] = []

    for c in bs.get_constraints():
        # Any existential div dimension constraint cannot be represented cleanly
        # as a simple affine box bound (when stmt.loop_domain was used, modulo
        # guards live in stmt.guard rather than here).
        for q in range(n_div):
            if int(c.get_coefficient_val(isl.dim_type.div, q).to_python()) != 0:
                return None

        const = int(c.get_constant_val().to_python())
        set_coeffs = [
            int(c.get_coefficient_val(isl.dim_type.set, k).to_python())
            for k in range(n_set)
        ]
        param_coeffs = [
            int(c.get_coefficient_val(isl.dim_type.param, k).to_python())
            for k in range(n_param)
        ]
        is_eq = bool(c.is_equality())

        highest = -1
        for k in range(n_set - 1, -1, -1):
            if set_coeffs[k] != 0:
                highest = k
                break

        if highest == -1:
            terms = tuple(
                (param_names[p], coeff)
                for p, coeff in enumerate(param_coeffs)
                if coeff != 0
            )
            param_conds.append((_AffineLinear(const, terms, 1), is_eq))
            continue

        ak = set_coeffs[highest]
        # Constraint is: ak * v_highest + rest >= 0 (or == 0)
        # where rest = const + sum_{j < highest} a_j * v_j + sum_p b_p * p_p.
        rest_terms_pos: list[tuple[str, int]] = []
        rest_terms_neg: list[tuple[str, int]] = []
        for j in range(highest):
            if set_coeffs[j] != 0:
                rest_terms_pos.append((set_names[j], set_coeffs[j]))
                rest_terms_neg.append((set_names[j], -set_coeffs[j]))
        for p in range(n_param):
            if param_coeffs[p] != 0:
                rest_terms_pos.append((param_names[p], param_coeffs[p]))
                rest_terms_neg.append((param_names[p], -param_coeffs[p]))

        if is_eq:
            # ak * v + rest == 0  <=>  v == -rest / ak
            if ak > 0:
                lin = _AffineLinear(-const, tuple(rest_terms_neg), ak)
            else:
                lin = _AffineLinear(const, tuple(rest_terms_pos), -ak)
            lowers[highest].append(lin)
            uppers[highest].append(lin)
            if lin.denom > 1:
                divis[highest].append(lin)
        elif ak > 0:
            # ak * v + rest >= 0  <=>  v >= ceil(-rest / ak)
            lowers[highest].append(_AffineLinear(-const, tuple(rest_terms_neg), ak))
        else:
            # (-|ak|) * v + rest >= 0  <=>  v <= floor(rest / |ak|)
            uppers[highest].append(_AffineLinear(const, tuple(rest_terms_pos), -ak))

    axis_bounds: list[_LoopAxisBound] = []
    for k in range(n_set):
        if not lowers[k] or not uppers[k]:
            return None
        axis_bounds.append(
            _LoopAxisBound(
                iname=set_names[k],
                lowers=tuple(lowers[k]),
                uppers=tuple(uppers[k]),
                divisibility=tuple(divis[k]),
            )
        )
    return tuple(axis_bounds), tuple(param_conds)


def _bound_vars(
    bound: _LoopAxisBound,
    reflected_map: Mapping[str, Any],
) -> set[str]:
    """Return all variables (including expanded reflected vars) in ``bound``."""
    out: set[str] = set()
    for lin in (*bound.lowers, *bound.uppers, *bound.divisibility):
        for nm, _ in lin.terms:
            out.add(nm)
            if nm in reflected_map:
                res = _expr_vars_and_arrays(reflected_map[nm], reflected_map)
                if res is not None:
                    out.update(res[0])
    return out


def _split_separable_linear_var(expr: Any, var_name: str) -> tuple[Any, int] | None:
    """Split ``expr`` as ``base + coeff * var_name`` where ``base`` omits ``var_name``.

    Returns ``(base_expr, coeff)`` with ``coeff != 0``, or ``None`` if ``var_name``
    appears non-linearly (e.g. inside a subscript, division, product with another
    variable, etc.).
    """
    from loopty.ir.expr import ADD_TYPES, PRODUCT_TYPES, VAR_TYPES

    def _contains(node: Any) -> bool:
        if isinstance(node, VAR_TYPES):
            return node.name == var_name
        if node is None or isinstance(
            node, (bool, int, float, np.bool_, np.integer, np.floating)
        ):
            return False
        kids = getattr(node, "children", None)
        if callable(kids):
            try:
                kids = kids()
            except TypeError:
                kids = None
        if isinstance(kids, (tuple, list)):
            return any(_contains(c) for c in kids)
        for attr in (
            "index",
            "indices",
            "aggregate",
            "numerator",
            "denominator",
            "base",
            "exponent",
            "left",
            "right",
            "child",
            "operand",
            "condition",
            "then",
            "else_",
            "shiftee",
            "shift",
            "parameters",
        ):
            sub = getattr(node, attr, None)
            if sub is not None:
                if isinstance(sub, tuple):
                    if any(_contains(c) for c in sub):
                        return True
                elif _contains(sub):
                    return True
        return False

    def _as_scaled_var(node: Any) -> int | None:
        if isinstance(node, VAR_TYPES) and node.name == var_name:
            return 1
        if isinstance(node, PRODUCT_TYPES):
            coeff = 1
            seen = False
            for ch in node.children:
                if isinstance(ch, int) and not isinstance(ch, bool):
                    coeff *= int(ch)
                elif isinstance(ch, VAR_TYPES) and ch.name == var_name and not seen:
                    seen = True
                else:
                    return None
            if seen and coeff != 0:
                return coeff
        return None

    direct = _as_scaled_var(expr)
    if direct is not None:
        return 0, direct

    if isinstance(expr, ADD_TYPES):
        coeff_total = 0
        rest_children: list[Any] = []
        for ch in expr.children:
            sc = _as_scaled_var(ch)
            if sc is not None:
                coeff_total += sc
            elif _contains(ch):
                return None
            else:
                rest_children.append(ch)
        if coeff_total == 0:
            return None
        if not rest_children:
            return 0, coeff_total
        if len(rest_children) == 1:
            return rest_children[0], coeff_total
        return type(expr)(tuple(rest_children)), coeff_total

    return None


def _try_direct_slice_spec(
    base_expr: Any,
    active_bounds: Sequence[_LoopAxisBound],
    dense_ro_arrays: Mapping[str, Any],
    guards: Sequence[Any],
    param_constraints: Sequence[tuple[_AffineLinear, bool]],
    extra_nonempty: Sequence[_LoopAxisBound],
    reflected_map: Mapping[str, Any],
) -> _DirectSliceSpec | None:
    """Match unguarded dense ``scale * idx[sub_0, ...] + off`` for zero-copy min/max."""
    if guards or extra_nonempty or not active_bounds:
        return None
    active_names = {b.iname for b in active_bounds}
    # Require every active bound to be independent of active inames and reflected vars.
    for b in active_bounds:
        if b.divisibility:
            return None
        bvars = _bound_vars(b, reflected_map)
        if (bvars & active_names) or any(v in reflected_map for v in bvars):
            return None
    for lin, _ in param_constraints:
        if any(nm in reflected_map or nm in active_names for nm, _ in lin.terms):
            return None

    from loopty.ir.expr import ADD_TYPES, PRODUCT_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
    from loopty.ir.term import Access

    active_idx_by_name = {b.iname: idx for idx, b in enumerate(active_bounds)}

    def _match_sub(node: Any) -> tuple[str, tuple[tuple[str, int], ...]] | None:
        if isinstance(node, Access):
            arr_name = node.array
            subs = tuple(node.indices)
        elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            arr_name = node.aggregate.name
            subs = node.index if isinstance(node.index, tuple) else (node.index,)
        else:
            return None
        if arr_name not in dense_ro_arrays:
            return None
        sub_specs: list[tuple[str, int]] = []
        used_active: set[int] = set()
        for s in subs:
            if isinstance(s, int) and not isinstance(s, bool):
                sub_specs.append(("const", int(s)))
            elif isinstance(s, VAR_TYPES) and s.name in active_idx_by_name:
                ai = active_idx_by_name[s.name]
                if ai in used_active:
                    return None
                used_active.add(ai)
                sub_specs.append(("active", ai))
            else:
                return None
        if len(used_active) != len(active_bounds):
            return None
        return arr_name, tuple(sub_specs)

    def _match_scaled(node: Any) -> tuple[str, tuple[tuple[str, int], ...], int] | None:
        m = _match_sub(node)
        if m is not None:
            return m[0], m[1], 1
        if isinstance(node, PRODUCT_TYPES):
            found: tuple[str, tuple[tuple[str, int], ...]] | None = None
            coeff = 1
            for ch in node.children:
                if isinstance(ch, int) and not isinstance(ch, bool):
                    coeff *= int(ch)
                else:
                    m2 = _match_sub(ch)
                    if m2 is not None and found is None:
                        found = m2
                    else:
                        return None
            if found is not None and coeff != 0:
                return found[0], found[1], coeff
        return None

    direct = _match_scaled(base_expr)
    if direct is not None:
        return _DirectSliceSpec(direct[0], direct[2], 0, direct[1])

    if isinstance(base_expr, ADD_TYPES):
        found_scaled: tuple[str, tuple[tuple[str, int], ...], int] | None = None
        off = 0
        for ch in base_expr.children:
            if isinstance(ch, int) and not isinstance(ch, bool):
                off += int(ch)
            else:
                sc = _match_scaled(ch)
                if sc is not None and found_scaled is None:
                    found_scaled = sc
                else:
                    return None
        if found_scaled is not None:
            return _DirectSliceSpec(
                found_scaled[0], found_scaled[2], off, found_scaled[1]
            )
    return None


def _collect_scoped_reads(
    expr: Any,
    inames: tuple[str, ...],
    dom: Any,
    guards: tuple[Any, ...],
    out: list[tuple[str, tuple[Any, ...], tuple[str, ...], Any, tuple[Any, ...]]],
) -> None:
    """Walk an expression tracking enclosing ``Reduction`` domains and ``If`` guards."""
    from lanky.ir import Abs, Extremum

    from loopty.ir.expr import (
        ADD_TYPES,
        BITWISE_AND_TYPES,
        BITWISE_NOT_TYPES,
        BITWISE_OR_TYPES,
        BITWISE_XOR_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LEFT_SHIFT_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        MAX_TYPES,
        MIN_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        RIGHT_SHIFT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
        Cast,
        LogicalNot,
    )
    from loopty.ir.term import Access

    if expr is None or isinstance(
        expr, (bool, int, float, str, bytes, np.bool_, np.integer, np.floating)
    ):
        return
    if type(expr).__name__ == "Reduction":
        red_inames = (*inames, *tuple(getattr(expr, "inames", ())))
        red_dom = getattr(expr, "domain", None)
        red_clause = getattr(expr, "clause", None)
        body_guards = (*guards, red_clause) if red_clause is not None else guards
        if red_clause is not None:
            _collect_scoped_reads(red_clause, red_inames, red_dom, guards, out)
        _collect_scoped_reads(
            getattr(expr, "body", None), red_inames, red_dom, body_guards, out
        )
        return
    if isinstance(expr, Access):
        idxs = tuple(expr.indices)
        out.append((expr.array, idxs, inames, dom, guards))
        for ix in idxs:
            _collect_scoped_reads(ix, inames, dom, guards, out)
        return
    if isinstance(expr, SUBSCRIPT_TYPES):
        if isinstance(expr.aggregate, VAR_TYPES):
            idxs = expr.index if isinstance(expr.index, tuple) else (expr.index,)
            out.append((expr.aggregate.name, tuple(idxs), inames, dom, guards))
            for ix in idxs:
                _collect_scoped_reads(ix, inames, dom, guards, out)
        return
    if isinstance(expr, IF_TYPES):
        _collect_scoped_reads(expr.condition, inames, dom, guards, out)
        _collect_scoped_reads(expr.then, inames, dom, (*guards, expr.condition), out)
        _collect_scoped_reads(
            expr.else_, inames, dom, (*guards, LogicalNot(expr.condition)), out
        )
        return
    if isinstance(expr, LOGICAL_AND_TYPES):
        cur_guards = guards
        for ch in expr.children:
            _collect_scoped_reads(ch, inames, dom, cur_guards, out)
            cur_guards = (*cur_guards, ch)
        return
    if isinstance(expr, LOGICAL_OR_TYPES):
        cur_guards = guards
        for ch in expr.children:
            _collect_scoped_reads(ch, inames, dom, cur_guards, out)
            cur_guards = (*cur_guards, LogicalNot(ch))
        return
    if isinstance(
        expr,
        (
            ADD_TYPES,
            PRODUCT_TYPES,
            BITWISE_AND_TYPES,
            BITWISE_OR_TYPES,
            BITWISE_XOR_TYPES,
            MIN_TYPES,
            MAX_TYPES,
            Extremum,
        ),
    ):
        for ch in expr.children:
            _collect_scoped_reads(ch, inames, dom, guards, out)
        return
    if isinstance(expr, (FLOORDIV_TYPES, REMAINDER_TYPES, QUOTIENT_TYPES)):
        _collect_scoped_reads(expr.numerator, inames, dom, guards, out)
        _collect_scoped_reads(expr.denominator, inames, dom, guards, out)
        return
    if isinstance(expr, POWER_TYPES):
        _collect_scoped_reads(expr.base, inames, dom, guards, out)
        _collect_scoped_reads(expr.exponent, inames, dom, guards, out)
        return
    if isinstance(expr, COMPARISON_TYPES):
        _collect_scoped_reads(expr.left, inames, dom, guards, out)
        _collect_scoped_reads(expr.right, inames, dom, guards, out)
        return
    if isinstance(expr, (LOGICAL_NOT_TYPES, BITWISE_NOT_TYPES, Abs)):
        _collect_scoped_reads(expr.child, inames, dom, guards, out)
        return
    if isinstance(expr, Cast):
        _collect_scoped_reads(expr.operand, inames, dom, guards, out)
        return
    if isinstance(expr, (LEFT_SHIFT_TYPES, RIGHT_SHIFT_TYPES)):
        _collect_scoped_reads(expr.shiftee, inames, dom, guards, out)
        _collect_scoped_reads(expr.shift, inames, dom, guards, out)
        return
    if isinstance(expr, CALL_TYPES):
        for p in expr.parameters:
            _collect_scoped_reads(p, inames, dom, guards, out)
        return


def _build_axis_check(
    *,
    stmt_id: str,
    target_array: str,
    axis: int,
    target_is_ragged: bool,
    axis_expr: Any,
    inames: tuple[str, ...],
    dom: Any,
    guards: tuple[Any, ...],
    reflected_map: Mapping[str, Any],
    ragged_axis_to_array: Mapping[str, str],
    dense_ro_arrays: Mapping[str, Any],
    tables: tuple[tuple[str, np.ndarray], ...],
    target_bound_expr: Any | None = None,
    static_proof: Any | None = None,
    unguarded_fast: Any | None = None,
) -> _VectorizedAxisCheck | None:
    """Compile one axis check with irrelevant-iname projection and additive folding."""
    from loopty.backends._runtime_bounds_static import (
        build_unguarded_fast_check,
        match_static_bound_proof,
    )

    extracted = _extract_isl_bounds(dom, inames)
    if extracted is None:
        return None
    all_bounds, param_conds = extracted

    if not target_is_ragged:
        if static_proof is None:
            static_proof = match_static_bound_proof(
                axis_expr, guards, reflected_map, set(inames), all_bounds
            )
        if unguarded_fast is None:
            unguarded_fast = build_unguarded_fast_check(
                axis_expr, all_bounds, reflected_map, dense_ro_arrays
            )

    # Collect variables used by guards, param constraints, and axis_expr.
    guard_vars: set[str] = set()
    for g in guards:
        va = _expr_vars_and_arrays(g, reflected_map)
        if va is None:
            return None
        guard_vars.update(va[0])

    pc_vars: set[str] = set()
    for lin, _ in param_conds:
        for nm, _ in lin.terms:
            pc_vars.add(nm)
            if nm in reflected_map:
                va = _expr_vars_and_arrays(reflected_map[nm], reflected_map)
                if va is None:
                    return None
                pc_vars.update(va[0])

    axis_vars: set[str] = set()
    expr_items = axis_expr if target_is_ragged else (axis_expr,)
    for ex in expr_items:
        va = _expr_vars_and_arrays(ex, reflected_map)
        if va is None:
            return None
        axis_vars.update(va[0])

    # Step 1: Project out irrelevant inames (iterating innermost -> outermost).
    kept_bounds: list[_LoopAxisBound] = list(all_bounds)
    projected_bounds: list[_LoopAxisBound] = []
    changed = True
    while changed:
        changed = False
        for idx in range(len(kept_bounds) - 1, -1, -1):
            b = kept_bounds[idx]
            nm = b.iname
            if nm in guard_vars or nm in pc_vars or nm in axis_vars:
                continue
            # Also must not be referenced by any other kept or projected bound.
            used_by_other = False
            for other in (*kept_bounds, *projected_bounds):
                if other is b:
                    continue
                if nm in _bound_vars(other, reflected_map):
                    used_by_other = True
                    break
            if used_by_other:
                continue
            projected_bounds.append(kept_bounds.pop(idx))
            changed = True
            break

    # Step 2: Fold separable additive inames for dense axes.
    folded_adds: list[_FoldedAddVar] = []
    base_expr = axis_expr
    if not target_is_ragged:
        changed = True
        while changed:
            changed = False
            for idx in range(len(kept_bounds) - 1, -1, -1):
                b = kept_bounds[idx]
                nm = b.iname
                if b.divisibility:
                    continue
                if nm in guard_vars or nm in pc_vars:
                    continue
                # Must not be referenced by any other kept/projected/folded bound.
                used_by_other = False
                for other in (
                    *kept_bounds,
                    *projected_bounds,
                    *(f.bound for f in folded_adds),
                ):
                    if other is b:
                        continue
                    if nm in _bound_vars(other, reflected_map):
                        used_by_other = True
                        break
                if used_by_other:
                    continue
                split = _split_separable_linear_var(base_expr, nm)
                if split is None:
                    continue
                base_expr, coeff = split
                folded_adds.append(
                    _FoldedAddVar(bound=kept_bounds.pop(idx), coeff=coeff)
                )
                changed = True
                break

    active_names = {b.iname for b in kept_bounds}
    scalar_nonempty: list[_LoopAxisBound] = []
    extra_nonempty: list[_LoopAxisBound] = []
    for pb in reversed(projected_bounds):
        pb_vars = _bound_vars(pb, reflected_map)
        if (pb_vars & active_names) or any(v in reflected_map for v in pb_vars):
            extra_nonempty.append(pb)
        else:
            scalar_nonempty.append(pb)

    direct_slice = (
        None
        if target_is_ragged
        else _try_direct_slice_spec(
            base_expr,
            kept_bounds,
            dense_ro_arrays,
            guards,
            param_conds,
            extra_nonempty,
            reflected_map,
        )
    )

    # Keep only reflected mappings relevant to this check.
    all_used = set(guard_vars) | set(pc_vars) | set(axis_vars)
    for b in (
        *kept_bounds,
        *scalar_nonempty,
        *extra_nonempty,
        *(f.bound for f in folded_adds),
    ):
        all_used.update(_bound_vars(b, reflected_map))
    used_reflected = {k: reflected_map[k] for k in reflected_map if k in all_used}

    # Precompute all call-time filter requirements once at build time.
    scalar_pcs: list[tuple[_AffineLinear, bool]] = []
    deferred_pc_reqs: list[tuple[_AffineLinear, bool, frozenset[str]]] = []
    for lin, is_eq in param_conds:
        if any(nm in used_reflected or nm in active_names for nm, _ in lin.terms):
            pvars: set[str] = set()
            for nm, _ in lin.terms:
                pvars.add(nm)
                if nm in used_reflected:
                    va = _expr_vars_and_arrays(used_reflected[nm], used_reflected)
                    if va is not None:
                        pvars.update(va[0])
            deferred_pc_reqs.append((lin, is_eq, frozenset(pvars & active_names)))
        else:
            scalar_pcs.append((lin, is_eq))

    guard_reqs: list[tuple[Any, frozenset[str]]] = []
    for g in guards:
        va = _expr_vars_and_arrays(g, used_reflected)
        assert va is not None
        guard_reqs.append((g, frozenset(va[0] & active_names)))

    extra_ne_reqs = tuple(
        (eb, frozenset(_bound_vars(eb, used_reflected) & active_names))
        for eb in extra_nonempty
    )

    folded_all_scalar = True
    for fa in folded_adds:
        fb_vars = _bound_vars(fa.bound, used_reflected)
        if (fb_vars & active_names) or any(v in used_reflected for v in fb_vars):
            folded_all_scalar = False
            break

    outer_chunkable = False
    inner_scalar_bounds: list[_LoopAxisBound | None] = []
    if len(kept_bounds) >= 2:
        outer_vars = _bound_vars(kept_bounds[0], used_reflected)
        if not any(v in used_reflected for v in outer_vars):
            outer_chunkable = True
            for ib in kept_bounds[1:]:
                ib_vars = _bound_vars(ib, used_reflected)
                if not (ib_vars & active_names) and not any(
                    v in used_reflected for v in ib_vars
                ):
                    inner_scalar_bounds.append(ib)
                else:
                    inner_scalar_bounds.append(None)

    return _VectorizedAxisCheck(
        stmt_id=stmt_id,
        target_array=target_array,
        axis=axis,
        target_is_ragged=target_is_ragged,
        base_expr=base_expr,
        scalar_nonempty=tuple(scalar_nonempty),
        scalar_pcs=tuple(scalar_pcs),
        deferred_pc_reqs=tuple(deferred_pc_reqs),
        active_bounds=tuple(kept_bounds),
        extra_ne_reqs=extra_ne_reqs,
        folded_adds=tuple(folded_adds),
        folded_all_scalar=folded_all_scalar,
        guard_reqs=tuple(guard_reqs),
        reflected_map=used_reflected,
        rag_axis_map=dict(ragged_axis_to_array),
        tables_map=dict(tables),
        outer_chunkable=outer_chunkable,
        inner_scalar_bounds=tuple(inner_scalar_bounds),
        direct_slice=direct_slice,
        target_bound_expr=target_bound_expr,
        static_proof=static_proof,
        unguarded_fast=unguarded_fast,
    )


def _build_static_only_axis_check(
    *,
    stmt_id: str,
    target_array: str,
    axis: int,
    axis_expr: Any,
    inames: tuple[str, ...],
    dom: Any,
    guards: tuple[Any, ...],
    reflected_map: Mapping[str, Any],
    ragged_axis_to_array: Mapping[str, str],
    dense_ro_arrays: Mapping[str, Any],
    tables: tuple[tuple[str, np.ndarray], ...],
    target_bound_expr: Any | None = None,
) -> _VectorizedAxisCheck | None:
    """Build a static-proof or unguarded-fast check when written arrays are read."""
    from loopty.backends._runtime_bounds_static import (
        build_unguarded_fast_check,
        match_static_bound_proof,
    )

    extracted = _extract_isl_bounds(dom, inames)
    if extracted is None:
        return None
    all_bounds, param_conds = extracted
    all_iname_set = set(inames)

    static_proof = match_static_bound_proof(
        axis_expr, guards, reflected_map, all_iname_set, all_bounds
    )
    unguarded_fast = build_unguarded_fast_check(
        axis_expr, all_bounds, reflected_map, dense_ro_arrays
    )
    if static_proof is None and unguarded_fast is None:
        return None

    scalar_nonempty: list[_LoopAxisBound] = []
    for b in all_bounds:
        bvars = _bound_vars(b, reflected_map)
        if not (bvars & all_iname_set) and not any(v in reflected_map for v in bvars):
            scalar_nonempty.append(b)
    scalar_pcs = tuple(
        (lin, is_eq)
        for lin, is_eq in param_conds
        if not any(
            nm in reflected_map or nm in all_iname_set for nm, _ in lin.terms
        )
    )
    return _VectorizedAxisCheck(
        stmt_id=stmt_id,
        target_array=target_array,
        axis=axis,
        target_is_ragged=False,
        base_expr=axis_expr,
        scalar_nonempty=tuple(scalar_nonempty),
        scalar_pcs=scalar_pcs,
        deferred_pc_reqs=(),
        active_bounds=(),
        extra_ne_reqs=(),
        folded_adds=(),
        folded_all_scalar=True,
        guard_reqs=(),
        reflected_map={},
        rag_axis_map=dict(ragged_axis_to_array),
        tables_map=dict(tables),
        outer_chunkable=False,
        inner_scalar_bounds=(),
        direct_slice=None,
        target_bound_expr=target_bound_expr,
        static_proof=static_proof,
        unguarded_fast=unguarded_fast,
        fallback_to_concrete=True,
    )


def extract_vectorized_checks(
    term: Any,
    open_in_bounds: tuple[Any, ...],
) -> VectorizedBoundsPlan | None:
    """Try to compile every open ``in-bounds`` fact into fast vectorized checks.

    Returns ``None`` if any open fact depends on a written array or uses an
    unsupported construct (in which case the caller falls back to concrete checks).
    """
    from lanky.terms import render as _render_term

    from loopty.ir.term import ArrType

    if (
        getattr(term, "calls", ())
        or getattr(term, "checks", ())
        or getattr(term, "offsets", ())
        or getattr(term, "stored_counts", ())
    ):
        return None

    written = {stmt.assignee.array for stmt in term.stmts}
    reflected_map = dict(getattr(term, "reflected", ()))
    table_map: dict[str, np.ndarray] = {}
    for tname, tvals in getattr(term, "tables", ()):
        arr_v = getattr(tvals, "values", tvals)
        if isinstance(arr_v, np.ndarray):
            table_map[tname] = arr_v

    arr_params: dict[str, Any] = {}
    temp_arrays: dict[str, Any] = {}
    dense_ro_arrays: dict[str, Any] = {}
    ragged_axis_to_array: dict[str, str] = {}
    for pname, ptyp in term.params:
        if not isinstance(ptyp, ArrType):
            continue
        if ptyp.domain is not None:
            return None
        arr_params[pname] = ptyp
        is_rag = bool(any(ptyp.ragged))
        if not is_rag and pname not in written:
            dense_ro_arrays[pname] = ptyp
        if is_rag:
            if len(ptyp.axes) != 2 or tuple(ptyp.ragged) != (False, True):
                return None
            rag_ax_name = getattr(ptyp.axes[1], "name", None)
            if isinstance(rag_ax_name, str) and rag_ax_name not in ragged_axis_to_array:
                ragged_axis_to_array[rag_ax_name] = pname

    # Also register dense scratch / temporary arrays as valid bounds-check
    # targets (their shapes are known symbolically/statically from the Term,
    # even though they are not passed in ``supplied``). Note that temporaries
    # are NOT added to ``allowed_read_arrays`` so any index/guard reading from
    # a written scratch buffer still safely falls back.
    for tname, ttyp in getattr(term, "temporaries", ()):
        if (
            isinstance(ttyp, ArrType)
            and ttyp.domain is None
            and not any(ttyp.ragged)
            and tname not in arr_params
        ):
            temp_arrays[tname] = ttyp
    for stmp in getattr(term, "scoped_temporaries", ()):
        tname = getattr(stmp, "name", None)
        ttyp = getattr(stmp, "typ", None)
        if (
            isinstance(tname, str)
            and isinstance(ttyp, ArrType)
            and ttyp.domain is None
            and not any(ttyp.ragged)
            and tname not in arr_params
            and tname not in temp_arrays
        ):
            temp_arrays[tname] = ttyp
    for tname, src_name in getattr(term, "temporaries_like", ()):
        if (
            tname not in arr_params
            and tname not in temp_arrays
            and src_name in arr_params
            and not any(arr_params[src_name].ragged)
        ):
            temp_arrays[tname] = arr_params[src_name]

    allowed_read_arrays = (
        (set(arr_params) - written) | set(ragged_axis_to_array) | set(table_map)
    )
    stmts_by_id = {
        stmt.id: stmt for stmt in (*term.stmts, *getattr(term, "evaluations", ()))
    }
    tables_tuple = tuple(table_map.items())

    # Verify any evaluation statements (discarded if-conditions) also read only
    # read-only arrays, and check any array accesses inside them so an OOB read
    # in an evaluated condition is never missed even when inner loops are empty.
    eval_stmts = tuple(getattr(term, "evaluations", ()))

    def _render_access(arr_name: str, idxs: tuple[Any, ...]) -> str:
        return f"{arr_name}[{', '.join(_render_term(i) for i in idxs)}]"

    checks: list[_VectorizedAxisCheck] = []
    seen_keys: set[tuple[Any, ...]] = set()

    for fact in open_in_bounds:
        parts = fact.id.split(":", 4)
        if len(parts) < 5:
            return None
        stmt_id = parts[2]
        role = parts[3]
        fact_access_text = parts[4]
        stmt = stmts_by_id.get(stmt_id)
        if stmt is None:
            return None
        target_subject = fact.statement.partition(" is in bounds")[0].strip()

        base_dom = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
        base_inames = tuple(stmt.inames)
        if stmt.path:
            stmt_guards = tuple(c for c, _ in stmt.path if c is not None)
        elif stmt.guard is not None:
            stmt_guards = (stmt.guard,)
        else:
            stmt_guards = ()

        # Collect candidate accesses with their exact enclosing scope & guards.
        candidates: list[
            tuple[str, tuple[Any, ...], tuple[str, ...], Any, tuple[Any, ...]]
        ] = []
        if role in ("write", "acc"):
            a_idxs = tuple(stmt.assignee.indices)
            candidates.append(
                (stmt.assignee.array, a_idxs, base_inames, base_dom, stmt_guards)
            )
        elif role == "read":
            _collect_scoped_reads(
                stmt.expr, base_inames, base_dom, stmt_guards, candidates
            )
            # Also collect reads inside guards with short-circuit prefix guards.
            prefix_guards: tuple[Any, ...] = ()
            for g in stmt_guards:
                _collect_scoped_reads(
                    g, base_inames, base_dom, prefix_guards, candidates
                )
                prefix_guards = (*prefix_guards, g)
        else:
            return None

        matched_any = False
        for arr_name, idxs, sc_inames, sc_dom, sc_guards in candidates:
            is_temp_target = arr_name in temp_arrays
            if arr_name not in arr_params and not is_temp_target:
                continue
            rendered = _render_access(arr_name, idxs)
            if rendered != fact_access_text and rendered != target_subject:
                continue

            # Check whether all guards are pure read-only and supported.
            guards_ro = True
            for g in sc_guards:
                va = _expr_vars_and_arrays(g, reflected_map)
                if va is None or not va[1].issubset(allowed_read_arrays):
                    guards_ro = False
                    break

            ptyp = temp_arrays[arr_name] if is_temp_target else arr_params[arr_name]
            is_rag_target = bool(any(ptyp.ragged))
            if is_rag_target:
                if not guards_ro or len(idxs) != 2:
                    return None
                for ix in idxs:
                    va = _expr_vars_and_arrays(ix, reflected_map)
                    if va is None or not va[1].issubset(allowed_read_arrays):
                        return None
                chk = _build_axis_check(
                    stmt_id=stmt_id,
                    target_array=arr_name,
                    axis=-1,
                    target_is_ragged=True,
                    axis_expr=idxs,
                    inames=sc_inames,
                    dom=sc_dom,
                    guards=sc_guards,
                    reflected_map=reflected_map,
                    ragged_axis_to_array=ragged_axis_to_array,
                    dense_ro_arrays=dense_ro_arrays,
                    tables=tables_tuple,
                )
                if chk is None:
                    return None
                key = (stmt_id, arr_name, -1, rendered, sc_inames, len(sc_guards))
                if key not in seen_keys:
                    seen_keys.add(key)
                    checks.append(chk)
                matched_any = True
            else:
                if len(idxs) != len(ptyp.axes):
                    return None
                for ax_i, ax_expr in enumerate(idxs):
                    tb_expr = ptyp.axes[ax_i] if is_temp_target else None
                    if tb_expr is not None:
                        va_tb = _expr_vars_and_arrays(tb_expr, reflected_map)
                        if va_tb is None or va_tb[1]:
                            return None
                    va_ax = _expr_vars_and_arrays(ax_expr, reflected_map)
                    ax_ro = (
                        va_ax is not None
                        and va_ax[1].issubset(allowed_read_arrays)
                    )
                    if guards_ro and ax_ro:
                        chk = _build_axis_check(
                            stmt_id=stmt_id,
                            target_array=arr_name,
                            axis=ax_i,
                            target_is_ragged=False,
                            axis_expr=ax_expr,
                            inames=sc_inames,
                            dom=sc_dom,
                            guards=sc_guards,
                            reflected_map=reflected_map,
                            ragged_axis_to_array=ragged_axis_to_array,
                            dense_ro_arrays=dense_ro_arrays,
                            tables=tables_tuple,
                            target_bound_expr=tb_expr,
                        )
                    else:
                        chk = _build_static_only_axis_check(
                            stmt_id=stmt_id,
                            target_array=arr_name,
                            axis=ax_i,
                            axis_expr=ax_expr,
                            inames=sc_inames,
                            dom=sc_dom,
                            guards=sc_guards,
                            reflected_map=reflected_map,
                            ragged_axis_to_array=ragged_axis_to_array,
                            dense_ro_arrays=dense_ro_arrays,
                            tables=tables_tuple,
                            target_bound_expr=tb_expr,
                        )
                    if chk is None:
                        return None
                    key = (
                        stmt_id,
                        arr_name,
                        ax_i,
                        _render_term(ax_expr),
                        sc_inames,
                        len(sc_guards),
                    )
                    if key not in seen_keys:
                        seen_keys.add(key)
                        checks.append(chk)
                matched_any = True

        if not matched_any:
            return None

    if not checks:
        return None
    # Also include bounds checks for any array reads inside evaluated guard
    # conditions (``term.evaluations``), so an OOB inside an ``if`` condition
    # itself is still caught even when the guarded body executes 0 times.
    for ev in eval_stmts:
        ev_dom = ev.loop_domain if ev.loop_domain is not None else ev.domain
        ev_inames = tuple(ev.inames)
        if ev.path:
            ev_guards = tuple(c for c, _ in ev.path if c is not None)
        elif ev.guard is not None:
            ev_guards = (ev.guard,)
        else:
            ev_guards = ()
        ev_reads: list[
            tuple[str, tuple[Any, ...], tuple[str, ...], Any, tuple[Any, ...]]
        ] = []
        _collect_scoped_reads(ev.expr, ev_inames, ev_dom, ev_guards, ev_reads)
        prefix_g: tuple[Any, ...] = ()
        for g in ev_guards:
            _collect_scoped_reads(g, ev_inames, ev_dom, prefix_g, ev_reads)
            prefix_g = (*prefix_g, g)
        for arr_name, idxs, sc_inames, sc_dom, sc_guards in ev_reads:
            if arr_name not in arr_params:
                if arr_name in ragged_axis_to_array or arr_name in table_map:
                    continue
                return None
            if arr_name in written:
                return None
            for g in sc_guards:
                va = _expr_vars_and_arrays(g, reflected_map)
                if va is None or not va[1].issubset(allowed_read_arrays):
                    return None
            for ix in idxs:
                va = _expr_vars_and_arrays(ix, reflected_map)
                if va is None or not va[1].issubset(allowed_read_arrays):
                    return None
            ptyp = arr_params[arr_name]
            is_rag_target = bool(any(ptyp.ragged))
            rendered = _render_access(arr_name, idxs)
            if is_rag_target:
                if len(idxs) != 2:
                    return None
                chk = _build_axis_check(
                    stmt_id=ev.id,
                    target_array=arr_name,
                    axis=-1,
                    target_is_ragged=True,
                    axis_expr=idxs,
                    inames=sc_inames,
                    dom=sc_dom,
                    guards=sc_guards,
                    reflected_map=reflected_map,
                    ragged_axis_to_array=ragged_axis_to_array,
                    dense_ro_arrays=dense_ro_arrays,
                    tables=tables_tuple,
                )
                if chk is None:
                    return None
                key = (ev.id, arr_name, -1, rendered, sc_inames, len(sc_guards))
                if key not in seen_keys:
                    seen_keys.add(key)
                    checks.append(chk)
            else:
                if len(idxs) != len(ptyp.axes):
                    return None
                for ax_i, ax_expr in enumerate(idxs):
                    chk = _build_axis_check(
                        stmt_id=ev.id,
                        target_array=arr_name,
                        axis=ax_i,
                        target_is_ragged=False,
                        axis_expr=ax_expr,
                        inames=sc_inames,
                        dom=sc_dom,
                        guards=sc_guards,
                        reflected_map=reflected_map,
                        ragged_axis_to_array=ragged_axis_to_array,
                        dense_ro_arrays=dense_ro_arrays,
                        tables=tables_tuple,
                    )
                    if chk is None:
                        return None
                    key = (
                        ev.id,
                        arr_name,
                        ax_i,
                        _render_term(ax_expr),
                        sc_inames,
                        len(sc_guards),
                    )
                    if key not in seen_keys:
                        seen_keys.add(key)
                        checks.append(chk)

    return VectorizedBoundsPlan(
        term_name=getattr(term, "name", "kernel"),
        checks=tuple(checks),
    )

