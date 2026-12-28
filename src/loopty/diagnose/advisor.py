"""Static performance and anti-pattern advisor for Loopty schedules."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ._common import (
    AdviceList,
    PerfAdvice,
    Severity,
    _arrays_read_in,
    _dtype_itemsize,
    _expr_str,
    _free_vars,
    _unwrap_term_and_schedule,
    _walk_term_expr,
)

_PURE_MATH_FUNCS: frozenset[str] = frozenset(
    {
        "abs",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "cbrt",
        "ceil",
        "conj",
        "copysign",
        "cos",
        "cosh",
        "erf",
        "erfc",
        "exp",
        "exp1",
        "exp2",
        "expm1",
        "fabs",
        "floor",
        "fma",
        "fmax",
        "fmin",
        "hypot",
        "imag",
        "j0",
        "j1",
        "ldexp",
        "log",
        "log10",
        "log1p",
        "log2",
        "max",
        "min",
        "pow",
        "real",
        "rint",
        "round",
        "rsqrt",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
        "y0",
        "y1",
    }
)


def _eval_const_int(expr: Any, hints: Mapping[str, int]) -> int | None:
    """Evaluate a constant or hint-resolvable integer expression."""
    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, bool | np.bool_):
        return int(expr)
    if isinstance(expr, int | np.integer):
        return int(expr)
    if isinstance(expr, VAR_TYPES):
        return hints.get(expr.name)
    if isinstance(expr, ADD_TYPES):
        vals = [_eval_const_int(c, hints) for c in expr.children]
        return (
            None
            if any(v is None for v in vals)
            else sum(v for v in vals if v is not None)
        )
    if isinstance(expr, PRODUCT_TYPES):
        vals = [_eval_const_int(c, hints) for c in expr.children]
        return (
            None
            if any(v is None for v in vals)
            else math.prod(v for v in vals if v is not None)
        )
    return None


def _affine_coeff(expr: Any, var_name: str) -> int | None:
    """Return the constant integer coefficient of ``var_name`` in affine ``expr``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, int | float | np.integer | np.floating):
        return 0
    if isinstance(expr, VAR_TYPES):
        return 1 if expr.name == var_name else 0
    if isinstance(expr, ADD_TYPES):
        total = 0
        for child in expr.children:
            c = _affine_coeff(child, var_name)
            if c is None:
                return None
            total += c
        return total
    if isinstance(expr, PRODUCT_TYPES):
        const_prod = 1
        var_coeff: int | None = None
        for child in expr.children:
            if isinstance(child, int | np.integer) and not isinstance(child, bool):
                const_prod *= int(child)
            elif var_name not in _free_vars(child):
                # Non-constant multiplier if var also appears elsewhere
                if var_coeff is not None:
                    return None
                return 0 if var_name not in _free_vars(expr) else None
            else:
                if var_coeff is not None:
                    return None
                c = _affine_coeff(child, var_name)
                if c is None:
                    return None
                var_coeff = c
        return 0 if var_coeff is None else const_prod * var_coeff
    if var_name not in _free_vars(expr):
        return 0
    return None


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _resolve_array_strides(
    term: Any, sched: Any | None, hints: Mapping[str, int]
) -> dict[str, tuple[tuple[int | None, ...], int]]:
    """Return ``name -> (element_strides_per_axis, itemsize_bytes)``."""
    result: dict[str, tuple[tuple[int | None, ...], int]] = {}

    # Prefer lowered Loopy ArrayArgs when Schedule is present (captures specialize)
    entry = None
    if sched is not None:
        t_unit = getattr(sched, "_kernel", None)
        entry = getattr(t_unit, "default_entrypoint", None)

    if entry is not None:
        import loopy as lp

        for arg in entry.args:
            if not isinstance(arg, lp.ArrayArg):
                continue
            itemsize = _dtype_itemsize(getattr(arg, "dtype", None))
            if itemsize is None:
                continue
            shape = getattr(arg, "shape", None)
            if not isinstance(shape, tuple) or not shape:
                continue
            dim_tags = getattr(arg, "dim_tags", None)
            strides: list[int | None] | None = None
            if dim_tags and len(dim_tags) == len(shape):
                parsed: list[int | None] = []
                ok = True
                for tag in dim_tags:
                    st = getattr(tag, "stride", None)
                    if st is None:
                        ok = False
                        break
                    parsed.append(_eval_const_int(st, hints))
                if ok:
                    strides = parsed
            if strides is None:
                # Default C-contiguous strides from shape
                extents = [_eval_const_int(ax, hints) for ax in shape]
                strides = [None] * len(extents)
                running: int | None = 1
                for idx in range(len(extents) - 1, -1, -1):
                    strides[idx] = running
                    ext = extents[idx]
                    if running is not None and ext is not None:
                        running *= ext
                    else:
                        running = None
            result[arg.name] = (tuple(strides), itemsize)

    # Fill any remaining arrays from Term.array_types
    for name, arr_type in term.array_types.items():
        if name in result or arr_type.domain is not None:
            continue
        itemsize = _dtype_itemsize(arr_type.dtype)
        if itemsize is None or not arr_type.axes:
            continue
        extents = [_eval_const_int(ax, hints) for ax in arr_type.axes]
        strides = [None] * len(extents)
        running = 1
        for idx in range(len(extents) - 1, -1, -1):
            strides[idx] = running
            ext = extents[idx]
            if running is not None and ext is not None:
                running *= ext
            else:
                running = None
        result[name] = (tuple(strides), itemsize)

    return result


def _effective_loop_order(stmt: Any, sched: Any | None) -> tuple[str, ...]:
    """Return ``stmt.inames`` ordered outermost-to-innermost per ``sched``."""
    inames = tuple(stmt.inames)
    if sched is None or len(inames) <= 1:
        return inames
    order = getattr(sched, "_order", None)
    if order:
        pos = {name: i for i, name in enumerate(order)}
        if all(n in pos for n in inames):
            return tuple(sorted(inames, key=lambda n: pos[n]))
    return inames


def _check_cache_set_aliasing(
    term: Any,
    sched: Any | None,
    hints: Mapping[str, int],
    l1_set_stride_bytes: int,
) -> list[PerfAdvice]:
    """Detect non-unit inner-loop strides that alias cache sets (e.g. 4096 B)."""
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, Reduction

    array_strides = _resolve_array_strides(term, sched, hints)
    min_pow2 = max(1024, l1_set_stride_bytes // 2)
    advice: list[PerfAdvice] = []
    seen: set[tuple[str, str, int]] = set()

    def _check_access(
        arr_name: str,
        indices: tuple[Any, ...],
        inner_var: str,
        location: str,
    ) -> None:
        info = array_strides.get(arr_name)
        if info is None:
            return
        strides, itemsize = info
        if len(indices) != len(strides):
            return
        elem_stride = 0
        uses_inner = False
        for idx_expr, axis_stride in zip(indices, strides, strict=True):
            coeff = _affine_coeff(idx_expr, inner_var)
            if coeff is None:
                return
            if coeff != 0:
                uses_inner = True
                if axis_stride is None:
                    return
                elem_stride += coeff * axis_stride
        if not uses_inner:
            return
        elem_stride = abs(elem_stride)
        if elem_stride <= 1:
            return
        stride_bytes = elem_stride * itemsize
        is_exact_mult = (
            l1_set_stride_bytes > 0 and stride_bytes % l1_set_stride_bytes == 0
        )
        is_large_pow2 = stride_bytes >= min_pow2 and _is_power_of_two(stride_bytes)
        if not (is_exact_mult or is_large_pow2):
            return
        key = (arr_name, inner_var, stride_bytes)
        if key in seen:
            return
        seen.add(key)
        sev: Severity = "high" if is_exact_mult else "medium"
        reason = (
            f"exact multiple of {l1_set_stride_bytes} B cache-set stride"
            if is_exact_mult
            else f"power-of-two stride >= {min_pow2} B"
        )
        advice.append(
            PerfAdvice(
                code="CACHE_SET_ALIASING",
                severity=sev,
                location=location,
                summary=(
                    f"Inner loop `{inner_var}` accesses `{arr_name}` with stride "
                    f"{elem_stride} elems ({stride_bytes} B — {reason})."
                ),
                estimated_impact=(
                    "5x-60x slowdown from L1D/L2 cache set-associativity misses"
                ),
                fix_hint=(
                    f"Transpose `{arr_name}` so `{inner_var}` is the contiguous "
                    "unit-stride axis, interchange loops so the contiguous axis is "
                    "innermost, or pad the inner dimension by +1/+8 elements."
                ),
            )
        )

    def _visit(node: Any, inner_var: str | None, location: str) -> None:
        if isinstance(node, Reduction):
            red_inner = node.inames[-1] if node.inames else inner_var
            _visit(node.body, red_inner, location)
            return
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            idx = node.index if isinstance(node.index, tuple) else (node.index,)
            if inner_var is not None:
                _check_access(node.aggregate.name, idx, inner_var, location)
            for c in idx:
                _visit(c, inner_var, location)
            return
        if isinstance(node, Access):
            if inner_var is not None:
                _check_access(node.array, node.indices, inner_var, location)
            for c in node.indices:
                _visit(c, inner_var, location)
            return
        from loopty.backends.exprs import expr_children

        for child in expr_children(node):
            _visit(child, inner_var, location)

    for stmt in term.stmts:
        loc = f"{term.name}:{stmt.id}"
        ordered = _effective_loop_order(stmt, sched)
        inner = ordered[-1] if ordered else None
        _visit(stmt.expr, inner, loc)
        _visit(stmt.assignee, inner, loc)

    return advice


def _check_indirect_accesses(term: Any, sched: Any | None) -> list[PerfAdvice]:
    """Detect indirect gather/scatter lookups ``A[idx[...]]`` inside loops."""
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    advice: list[PerfAdvice] = []
    seen: set[tuple[str, str, str]] = set()

    # Track 1-hop scalar/temp loads from arrays within the same loop nest
    # e.g. `k[i] = idx[i, j]; out[i] = arr[k[i]]` is already a nested Subscript,
    # and scalar temporaries holding array loads are caught via data-dependent reads.

    def _inner_subscripts(expr: Any) -> list[Any]:
        return [
            n
            for n in _walk_term_expr(expr)
            if isinstance(n, SUBSCRIPT_TYPES) and isinstance(n.aggregate, VAR_TYPES)
        ]

    def _visit(
        node: Any,
        active_inames: tuple[str, ...],
        inner_var: str | None,
        location: str,
    ) -> None:
        if isinstance(node, Reduction):
            sub_active = (*active_inames, *node.inames)
            sub_inner = node.inames[-1] if node.inames else inner_var
            _visit(node.body, sub_active, sub_inner, location)
            return
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            idx = node.index if isinstance(node.index, tuple) else (node.index,)
            if active_inames:
                for ix in idx:
                    nested = _inner_subscripts(ix)
                    if nested:
                        outer_arr = node.aggregate.name
                        idx_arr = nested[0].aggregate.name
                        varies_inner = (
                            inner_var is not None and inner_var in _free_vars(ix)
                        )
                        key = ("gather", outer_arr, idx_arr)
                        if key not in seen:
                            seen.add(key)
                            advice.append(
                                PerfAdvice(
                                    code="INDIRECT_INNER_ACCESS",
                                    severity="high" if varies_inner else "medium",
                                    location=location,
                                    summary=(
                                        f"Indirect gather `{_expr_str(node)}` "
                                        f"(indexed by `{idx_arr}`) inside loop "
                                        f"`{inner_var or active_inames[-1]}`."
                                    ),
                                    estimated_impact=(
                                        "3x-16x slowdown (breaks contiguous SIMD loads "
                                        "and forces scalar/vgather traffic)"
                                    ),
                                    fix_hint=(
                                        f"Replace `{outer_arr}[{idx_arr}[...]]` with "
                                        "contiguous pre-packing, a sequential cursor, "
                                        "or a structured `LayoutTransform` (TriPack)."
                                    ),
                                )
                            )
            for c in idx:
                _visit(c, active_inames, inner_var, location)
            return
        from loopty.backends.exprs import expr_children

        for child in expr_children(node):
            _visit(child, active_inames, inner_var, location)

    for stmt in term.stmts:
        loc = f"{term.name}:{stmt.id}"
        ordered = _effective_loop_order(stmt, sched)
        inner = ordered[-1] if ordered else None
        _visit(stmt.expr, ordered, inner, loc)

        if ordered:
            for ix in stmt.assignee.indices:
                nested = _inner_subscripts(ix)
                if nested:
                    outer_arr = stmt.assignee.array
                    idx_arr = nested[0].aggregate.name
                    varies_inner = inner is not None and inner in _free_vars(ix)
                    key = ("scatter", outer_arr, idx_arr)
                    if key not in seen:
                        seen.add(key)
                        advice.append(
                            PerfAdvice(
                                code="INDIRECT_INNER_ACCESS",
                                severity="high" if varies_inner else "medium",
                                location=loc,
                                summary=(
                                    f"Indirect scatter `{outer_arr}[{_expr_str(ix)}]` "
                                    f"(indexed by `{idx_arr}`) inside loop "
                                    f"`{inner or ordered[-1]}`."
                                ),
                                estimated_impact=(
                                    "3x-16x slowdown (breaks SIMD stores and "
                                    "serializes scatter/atomic updates)"
                                ),
                                fix_hint=(
                                    "Invert to a contiguous gather, sort/pack targets "
                                    "into sequential buckets, or use a structured "
                                    "layout."
                                ),
                            )
                        )

    return advice


def _compute_local_mem_bytes(
    term: Any, sched: Any | None, hints: Mapping[str, int]
) -> tuple[int, list[tuple[str, int]]]:
    """Compute total ``__local`` scratch bytes from lowered schedule and Term."""
    breakdown: dict[str, int] = {}

    if sched is not None:
        t_unit = getattr(sched, "_kernel", None)
        entry = getattr(t_unit, "default_entrypoint", None)
        if entry is not None:
            import loopy as lp

            for tv_name, tv in entry.temporary_variables.items():
                if getattr(tv, "address_space", None) != lp.AddressSpace.LOCAL:
                    continue
                shape = getattr(tv, "shape", ()) or ()
                itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
                if itemsize is None:
                    continue
                dims = [_eval_const_int(d, hints) for d in shape]
                if any(d is None for d in dims):
                    continue
                n_elems = math.prod(d for d in dims if d is not None) if dims else 1
                breakdown[tv_name] = n_elems * itemsize

    for temp in term.scoped_temporaries:
        if temp.memory != "local" or temp.name in breakdown:
            continue
        itemsize = _dtype_itemsize(temp.typ.dtype)
        if itemsize is None:
            continue
        dims = [_eval_const_int(ax, hints) for ax in temp.typ.axes]
        if any(d is None for d in dims):
            continue
        n_elems = math.prod(d for d in dims if d is not None) if dims else 1
        breakdown[temp.name] = n_elems * itemsize

    items = sorted(breakdown.items())
    return sum(v for _, v in items), items


def _check_local_mem_occupancy(
    term: Any,
    sched: Any | None,
    hints: Mapping[str, int],
    local_mem_bytes: int,
) -> list[PerfAdvice]:
    """Warn when ``__local`` scratch crosses 50% (cliff) or 100% (launch fail)."""
    smem_bytes, breakdown = _compute_local_mem_bytes(term, sched, hints)
    if smem_bytes <= 0 or local_mem_bytes <= 0:
        return []

    half_limit = local_mem_bytes // 2
    buf_desc = ", ".join(f"{name}={n} B" for name, n in breakdown)

    if smem_bytes > local_mem_bytes:
        return [
            PerfAdvice(
                code="LOCAL_MEM_EXCEEDED",
                severity="high",
                location=term.name,
                summary=(
                    f"__local scratch ({smem_bytes} B: {buf_desc}) exceeds device "
                    f"limit ({local_mem_bytes} B) — launch will fail."
                ),
                estimated_impact=(
                    "Kernel launch failure (CL_OUT_OF_RESOURCES / local mem exceeded)"
                ),
                fix_hint=(
                    f"Reduce __local tile sizes below {local_mem_bytes} B "
                    f"(ideally <= {half_limit} B for >= 2 WGs/SM) or reuse buffers."
                ),
            )
        ]

    if smem_bytes > half_limit:
        return [
            PerfAdvice(
                code="LOCAL_MEM_OCCUPANCY_CLIFF",
                severity="high",
                location=term.name,
                summary=(
                    f"__local scratch ({smem_bytes} B: {buf_desc}) exceeds 50% of "
                    f"{local_mem_bytes} B ({half_limit} B), capping to 1 WG/SM."
                ),
                estimated_impact=(
                    "Up to 2x GPU occupancy loss (1 resident work-group per SM)"
                ),
                fix_hint=(
                    f"Shrink __local buffers to <= {half_limit} B (halve cached tile "
                    "extent or pack scratch buffers) to restore >= 2 WGs/SM."
                ),
            )
        ]

    return []


def _check_uncached_contract_overhead(term: Any, *, is_gpu: bool) -> list[PerfAdvice]:
    """Advise ``.compiled(ctx).checking_once()`` for static GPU index arrays."""
    if not is_gpu:
        return []

    from loopty.ir.expr import SUBSCRIPT_TYPES
    from loopty.ir.term import ArrType

    written = {stmt.assignee.array for stmt in term.stmts}
    index_used: set[str] = set()
    for stmt in term.stmts:
        for node in _walk_term_expr(stmt.expr):
            if isinstance(node, SUBSCRIPT_TYPES):
                idx = node.index if isinstance(node.index, tuple) else (node.index,)
                for ix in idx:
                    index_used.update(_arrays_read_in(ix))
        for ix in stmt.assignee.indices:
            index_used.update(_arrays_read_in(ix))

    static_checked: list[str] = []
    for name, typ in term.params:
        if not isinstance(typ, ArrType) or name in written:
            continue
        dtype_cls = type(typ.dtype).__name__
        has_contract = (
            dtype_cls in ("Fin", "Distinct") or any(typ.ragged) or name in index_used
        )
        if has_contract:
            static_checked.append(name)

    if not static_checked:
        return []

    names_str = ", ".join(static_checked)
    args_str = ", ".join(repr(n) for n in static_checked)
    return [
        PerfAdvice(
            code="UNCACHED_CONTRACT_OVERHEAD",
            severity="medium",
            location=term.name,
            summary=(
                f"Static read-only index/contract array(s) ({names_str}) will trigger "
                "per-launch contract verification on GPU unless cached."
            ),
            estimated_impact=(
                "O(N) host/device contract check overhead per launch in hot GPU loops"
            ),
            fix_hint=(
                f"Compile with `sched.compiled(ctx).checking_once({args_str})` "
                "(or `.checking_once()`) so static index contracts are verified once."
            ),
        )
    ]


def _is_nontrivial_pure_expr(expr: Any, written_in_loop: set[str]) -> bool:
    """True if ``expr`` is a pure computing subexpression worth hoisting."""
    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        FLOORDIV_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    # Must be a computing node (not a bare leaf or bare array load)
    is_compute = isinstance(
        expr,
        ADD_TYPES
        | PRODUCT_TYPES
        | QUOTIENT_TYPES
        | FLOORDIV_TYPES
        | REMAINDER_TYPES
        | POWER_TYPES
        | CALL_TYPES,
    )
    if not is_compute:
        return False

    # Ignore bare unary negation `-x` or `-x[i]`
    if (
        isinstance(expr, PRODUCT_TYPES)
        and len(expr.children) == 2
        and isinstance(expr.children[0], int | float | np.integer | np.floating)
        and expr.children[0] == -1
        and isinstance(expr.children[1], VAR_TYPES | SUBSCRIPT_TYPES)
    ):
        return False

    # Check purity and nontriviality
    has_non_const = False
    for node in _walk_term_expr(expr):
        if isinstance(node, Reduction):
            return False
        if isinstance(node, CALL_TYPES):
            fn = getattr(node.function, "name", "")
            if (
                fn
                and fn not in _PURE_MATH_FUNCS
                and fn != "cast"
                and not fn.startswith("np.")
            ):
                return False
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            if node.aggregate.name in written_in_loop:
                return False
            has_non_const = True
        elif isinstance(node, VAR_TYPES):
            has_non_const = True

    return has_non_const


def _find_maximal_invariants(
    expr: Any,
    inner_vars: set[str],
    outer_vars: set[str],
    written_in_loop: set[str],
) -> list[Any]:
    """Find maximal pure computing subexpressions independent of ``inner_vars``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
    )
    from loopty.ir.term import Reduction

    found: list[Any] = []

    def _rec(node: Any) -> None:
        if isinstance(node, Reduction):
            return
        free = _free_vars(node)
        reads = _arrays_read_in(node)
        depends_on_inner = bool(free & inner_vars) or bool(reads & written_in_loop)
        if not depends_on_inner:
            # Must depend on at least one outer loop variable or array read
            # (avoid noisy warnings on simple scalar parameter math like `n - 1`)
            if _is_nontrivial_pure_expr(node, written_in_loop) and (
                bool(free & outer_vars) or bool(reads)
            ):
                found.append(node)
                return
        # Special case: product/sum with >=2 invariant operands alongside variant ones
        if isinstance(node, PRODUCT_TYPES | ADD_TYPES):
            inv_children = []
            var_children = []
            for c in node.children:
                c_free = _free_vars(c)
                c_reads = _arrays_read_in(c)
                if not ((c_free & inner_vars) or (c_reads & written_in_loop)):
                    inv_children.append(c)
                else:
                    var_children.append(c)
            if var_children and len(inv_children) >= 2:
                grouped = type(node)(tuple(inv_children))
                if _is_nontrivial_pure_expr(grouped, written_in_loop) and (
                    bool(_free_vars(grouped) & outer_vars)
                    or bool(_arrays_read_in(grouped))
                ):
                    found.append(grouped)
                    for vc in var_children:
                        _rec(vc)
                    return
        if isinstance(node, SUBSCRIPT_TYPES):
            # Do not hoist trivial index arithmetic inside subscripts unless expensive
            return
        from loopty.backends.exprs import expr_children

        for child in expr_children(node):
            _rec(child)

    _rec(expr)
    return found


def _check_hoistable_invariants(term: Any, sched: Any | None) -> list[PerfAdvice]:
    """Detect pure subexpressions inside inner loops independent of inner loop var."""
    from loopty.ir.term import Reduction

    # Arrays written inside each loop variable
    written_by_iname: dict[str, set[str]] = {}
    for stmt in term.stmts:
        for iname in stmt.inames:
            written_by_iname.setdefault(iname, set()).add(stmt.assignee.array)

    advice: list[PerfAdvice] = []
    seen: set[tuple[str, str, str]] = set()

    for stmt in term.stmts:
        loc = f"{term.name}:{stmt.id}"
        ordered = _effective_loop_order(stmt, sched)

        # Case A: explicit nested loops (len >= 2)
        if len(ordered) >= 2:
            inner = ordered[-1]
            outer_vars = set(ordered[:-1])
            written_in = written_by_iname.get(inner, set())
            invariants = _find_maximal_invariants(
                stmt.expr, {inner}, outer_vars, written_in
            )
            for inv in invariants:
                inv_s = _expr_str(inv)
                key = (loc, inner, inv_s)
                if key in seen:
                    continue
                seen.add(key)
                advice.append(
                    PerfAdvice(
                        code="HOISTABLE_LOOP_INVARIANT",
                        severity="medium",
                        location=loc,
                        summary=(
                            f"Loop-invariant subexpression `{inv_s}` is recomputed "
                            f"every iteration of inner loop `{inner}`."
                        ),
                        estimated_impact=(
                            "1.5x-3x speedup by lifting invariant math out of loop"
                        ),
                        fix_hint=(
                            f"Hoist `{inv_s}` before `for {inner}` into a `let(...)` "
                            "binding or outer-loop temporary array."
                        ),
                    )
                )

        # Case B: reductions with invariant subexpressions inside reduction body
        for node in _walk_term_expr(stmt.expr):
            if isinstance(node, Reduction):
                red_inames = set(node.inames)
                outer_vars = set(ordered)
                invariants = _find_maximal_invariants(
                    node.body, red_inames, outer_vars, set()
                )
                for inv in invariants:
                    inv_s = _expr_str(inv)
                    inner_s = ", ".join(node.inames)
                    key = (loc, inner_s, inv_s)
                    if key in seen:
                        continue
                    seen.add(key)
                    advice.append(
                        PerfAdvice(
                            code="HOISTABLE_LOOP_INVARIANT",
                            severity="medium",
                            location=f"{loc} (reduction)",
                            summary=(
                                f"Reduction-invariant subexpression `{inv_s}` does not "
                                f"depend on reduction variable(s) `{inner_s}`."
                            ),
                            estimated_impact=(
                                "1.5x-3x speedup by hoisting invariant work outside "
                                "the reduction"
                            ),
                            fix_hint=(
                                f"Factor `{inv_s}` outside `reduce_{node.op}(...)` or "
                                "bind it with `loopty.let(...)` before the reduction."
                            ),
                        )
                    )

    return advice


def advise_schedule(
    sched: Any,
    *,
    target: str = "cpu",
    local_mem_bytes: int = 49152,
    l1_set_stride_bytes: int = 4096,
    shapes: Mapping[str, int] | None = None,
) -> AdviceList:
    """Statically audit a schedule or kernel for performance anti-patterns.

    Checks five high-impact patterns:

    1. ``CACHE_SET_ALIASING`` — non-unit inner-loop stride that is a multiple
       of ``l1_set_stride_bytes`` (default 4096 B) or power-of-two ``>= 2048 B``.
    2. ``INDIRECT_INNER_ACCESS`` — indirect gather/scatter lookups
       (``A[idx[...]]``) inside inner loops.
    3. ``LOCAL_MEM_OCCUPANCY_CLIFF`` / ``LOCAL_MEM_EXCEEDED`` — ``__local``
       scratch exceeding 50% (occupancy cliff) or 100% (launch failure) of
       ``local_mem_bytes`` (default 48 KiB = 49152 B).
    4. ``UNCACHED_CONTRACT_OVERHEAD`` — static read-only index/contract arrays
       on GPU schedules that should use ``.compiled(ctx).checking_once()``.
    5. ``HOISTABLE_LOOP_INVARIANT`` — pure computing subexpressions inside an
       inner loop or reduction that do not depend on the inner loop variable.
    """
    term, resolved_sched = _unwrap_term_and_schedule(sched)
    hints = {str(k): int(v) for k, v in (shapes or {}).items()}
    sched_target = getattr(resolved_sched, "target", None) if resolved_sched else None
    is_gpu = (target.strip().lower() in ("gpu", "opencl", "cuda")) or (
        sched_target in ("opencl", "cuda")
    )

    advice: list[PerfAdvice] = []
    advice.extend(
        _check_cache_set_aliasing(term, resolved_sched, hints, l1_set_stride_bytes)
    )
    advice.extend(_check_indirect_accesses(term, resolved_sched))
    advice.extend(
        _check_local_mem_occupancy(term, resolved_sched, hints, local_mem_bytes)
    )
    advice.extend(_check_uncached_contract_overhead(term, is_gpu=is_gpu))
    advice.extend(_check_hoistable_invariants(term, resolved_sched))

    return AdviceList(advice)
