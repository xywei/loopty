"""Algebra & signal tricks: Gauss 3M, Winograd F(2, 3), Karatsuba, butterfly."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from loopty.derive.accuracy import (
    DerivationError,
    DerivedResult,
    _all_term_names,
    _domain_iname_extent,
    _dtype_info,
    _fresh_name,
    _is_const_number,
    _make_add,
    _make_mul,
    _make_sub,
    _make_sub_expr,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _split_signed_sum_terms,
    _typed_const,
    _verify_and_wrap,
    _walk_bottom_up,
)

# ---------------------------------------------------------------------------
# 2. Algebra & Signal: gauss_3m, winograd_conv1d, karatsuba_poly, factor_butterfly
# ---------------------------------------------------------------------------


def gauss_3m(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite 4-mul complex product ``(ar*br - ai*bi, ar*bi + ai*br)`` into Gauss 3M.

    Computes:
    ``p1 = ar * br``
    ``p2 = ai * bi``
    ``p3 = (ar + ai) * (br + bi)``
    ``out_re = p1 - p2``
    ``out_im = (p3 - p1) - p2``

    Reports explicit Higham (1992) stability comparison vs 4M in ``higham_report``.
    """
    from loopty.derive.accuracy import _match_diff_of_products, _split_dot_factors
    from loopty.ir.expr import ADD_TYPES
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    used = _all_term_names(term)

    # Find pair of statements (re_stmt: ar*br - ai*bi, im_stmt: ar*bi + ai*br)
    re_idx: int | None = None
    im_idx: int | None = None
    quad: tuple[Any, Any, Any, Any] | None = None

    for idx, stmt in enumerate(term.stmts):
        matched = _match_diff_of_products(stmt.expr)
        if matched is None:
            continue
        ar, br, ai, bi = matched
        # Search for matching imaginary statement ar*bi + ai*br
        for jdx, stmt2 in enumerate(term.stmts):
            if jdx == idx or stmt2.inames != stmt.inames:
                continue
            if not isinstance(stmt2.expr, ADD_TYPES):
                continue
            signed = _split_signed_sum_terms(stmt2.expr)
            if len(signed) == 2 and signed[0][0] == 1 and signed[1][0] == 1:
                f0 = _split_dot_factors(signed[0][1])
                f1 = _split_dot_factors(signed[1][1])
                if f0 is not None and f1 is not None:
                    re_idx, im_idx = idx, jdx
                    quad = (ar, br, ai, bi)
                    break
        if re_idx is not None:
            break

    if re_idx is None or im_idx is None or quad is None:
        raise DerivationError(
            "gauss_3m: could not locate complex 4M pair (ar*br - ai*bi, ar*bi + ai*br)"
        )

    ar, br, ai, bi = quad
    re_stmt = term.stmts[re_idx]
    im_stmt = term.stmts[im_idx]
    dtype = term.array_types[re_stmt.assignee.array].dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, re_stmt, dtype)
    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, p1_ref, p1_acc = _alloc("_g3m_p1")
    _, p2_ref, p2_acc = _alloc("_g3m_p2")
    _, p3_ref, p3_acc = _alloc("_g3m_p3")

    _tricks_pkg = sys.modules.get("loopty.derive.tricks")
    _sub_expr = getattr(_tricks_pkg, "_make_sub_expr", _make_sub_expr)
    first_idx = min(re_idx, im_idx)
    base_ord = re_stmt.order or (first_idx,)
    replacement = [
        Stmt(
            id=_sid("g3m_p1"),
            inames=re_stmt.inames,
            domain=re_stmt.domain,
            assignee=p1_acc,
            expr=_make_mul(ar, br),
            kind="assign",
            guard=re_stmt.guard,
            where=re_stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=_sid("g3m_p2"),
            inames=re_stmt.inames,
            domain=re_stmt.domain,
            assignee=p2_acc,
            expr=_make_mul(ai, bi),
            kind="assign",
            guard=re_stmt.guard,
            where=re_stmt.where,
            order=(*base_ord, 1),
        ),
        Stmt(
            id=_sid("g3m_p3"),
            inames=re_stmt.inames,
            domain=re_stmt.domain,
            assignee=p3_acc,
            expr=_make_mul(_make_add(ar, ai), _make_add(br, bi)),
            kind="assign",
            guard=re_stmt.guard,
            where=re_stmt.where,
            order=(*base_ord, 2),
        ),
        Stmt(
            id=_sid("g3m_re"),
            inames=re_stmt.inames,
            domain=re_stmt.domain,
            assignee=re_stmt.assignee,
            expr=_sub_expr(p1_ref, p2_ref),
            kind="assign",
            guard=re_stmt.guard,
            where=re_stmt.where,
            order=(*base_ord, 3),
        ),
        Stmt(
            id=_sid("g3m_im"),
            inames=im_stmt.inames,
            domain=im_stmt.domain,
            assignee=im_stmt.assignee,
            expr=_sub_expr(_sub_expr(p3_ref, p1_ref), p2_ref),
            kind="assign",
            guard=im_stmt.guard,
            where=im_stmt.where,
            order=(*base_ord, 4),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == first_idx:
            all_stmts.extend(replacement)
        elif idx in (re_idx, im_idx):
            continue
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_gauss3m",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    # Higham (1992): stability of 3M complex matrix multiplication
    bound_4m = math.sqrt(2.0) * 2.0 * u
    bound_3m = (1.0 + math.sqrt(2.0)) * 3.0 * u
    higham = {
        "algorithm": "Gauss 3M complex multiplication",
        "muls_before": 4,
        "muls_after": 3,
        "adds_before": 2,
        "adds_after": 5,
        "higham_4m_normwise_bound_coeff": bound_4m,
        "higham_3m_normwise_bound_coeff": bound_3m,
        "stability_ratio_3m_over_4m": bound_3m / bound_4m,
        "note": (
            "Exact over R; Higham (1992) shows 3M is normwise stable with "
            "~2.56x larger constant than 4M."
        ),
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="gauss_3m",
        tier="exact",
        max_error_bound=0.0,
        higham_report=higham,
        statement=(
            "gauss_3m reduced 4M complex product to 3 real multiplies "
            f"(Higham normwise bound ratio 3M/4M = {bound_3m / bound_4m:.2f}x)"
        ),
        provenance={"muls_before": 4, "muls_after": 3},
    )


def _verify_winograd_f23_exact() -> bool:
    """Verify Winograd F(2, 3) identity ``A^T ((G w) * (B^T d)) == conv(d, w)``."""
    g_mat = (
        (Fraction(1), Fraction(0), Fraction(0)),
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)),
        (Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2)),
        (Fraction(0), Fraction(0), Fraction(1)),
    )
    bt_mat = (
        (Fraction(1), Fraction(0), Fraction(-1), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(-1), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(0), Fraction(-1)),
    )
    at_mat = (
        (Fraction(1), Fraction(1), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(-1), Fraction(-1)),
    )
    # Check every basis pair (d_k, w_r)
    for k in range(4):
        d = [Fraction(1 if j == k else 0) for j in range(4)]
        btd = [sum(bt_mat[m][j] * d[j] for j in range(4)) for m in range(4)]
        for r in range(3):
            w = [Fraction(1 if j == r else 0) for j in range(3)]
            gw = [sum(g_mat[m][j] * w[j] for j in range(3)) for m in range(4)]
            ms = [gw[m] * btd[m] for m in range(4)]
            y0 = sum(at_mat[0][m] * ms[m] for m in range(4))
            y1 = sum(at_mat[1][m] * ms[m] for m in range(4))
            exp0 = sum(d[j] * w[j] for j in range(3))
            exp1 = sum(d[1 + j] * w[j] for j in range(3))
            if y0 != exp0 or y1 != exp1:
                return False
    return True


def winograd_conv1d(
    kernel: Any,
    target: Any = None,
    *,
    output_tile: int = 2,
    kernel_size: int = 3,
) -> DerivedResult:
    """Transform 1D 3-tap convolution into Winograd ``F(2, 3)`` (4 muls per 2 outputs).

    Handles arbitrary output length ``n`` (both even and odd) via an ISL-verified
    tile domain ``2*t + 1 < n`` plus an exact odd-tail statement when ``n mod 2 = 1``.
    """
    if output_tile != 2 or kernel_size != 3:
        raise DerivationError(
            f"winograd_conv1d currently supports F(2, 3), "
            f"got F({output_tile}, {kernel_size})"
        )
    assert _verify_winograd_f23_exact()

    import islpy as isl
    from lanky.terms import Var

    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, ArrType, Binder, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    for idx, stmt in enumerate(term.stmts):
        if _matches_target(stmt, target_name) and len(stmt.inames) == 1:
            match_idx = idx
            break
    if match_idx is None:
        raise DerivationError(
            f"winograd_conv1d: no 1D output statement matched target={target!r}"
        )

    stmt = term.stmts[match_idx]
    out_arr = stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    half = _typed_const(0.5, dtype)

    # Identify input signal array x (length n+2) and filter array w (length 3)
    in_arrays: list[str] = []

    def _collect_arrs(n: Any) -> Any:
        if isinstance(n, SUBSCRIPT_TYPES) and isinstance(n.aggregate, VAR_TYPES):
            nm = n.aggregate.name
            if nm != out_arr and nm not in in_arrays:
                in_arrays.append(nm)
        return n

    _walk_bottom_up(stmt.expr, _collect_arrs)
    if len(in_arrays) < 2:
        raise DerivationError(
            f"winograd_conv1d: expected signal and 3-tap filter arrays, "
            f"found {in_arrays}"
        )

    # Distinguish filter array (extent == 3) from signal array
    w_arr: str | None = None
    x_arr: str | None = None
    for nm in in_arrays:
        t = term.array_types.get(nm)
        if t is not None and len(t.axes) == 1 and _is_const_number(t.axes[0], 3.0):
            w_arr = nm
        else:
            x_arr = nm
    if w_arr is None or x_arr is None:
        x_arr, w_arr = in_arrays[0], in_arrays[1]

    # Determine output length symbol from stmt.domain
    orig_iname = stmt.inames[0]
    n_expr = _domain_iname_extent(stmt.domain, orig_iname)
    n_sym = n_expr.name if isinstance(n_expr, VAR_TYPES) else str(n_expr)

    tile_iname = _fresh_name(used, "t")
    used.add(tile_iname)
    t_var = Var(tile_iname)
    tail_iname = _fresh_name(used, "i_tail")
    used.add(tail_iname)
    tail_var = Var(tail_iname)

    # ISL domains:
    # 1. scalar filter transform: { [] } (with param n >= 0)
    # 2. full 2-output tiles: [n] -> { [t] : n >= 0 and 0 <= t and 2*t + 1 < n }
    # 3. odd tail: [n] -> { [i_tail] : n >= 1, i_tail = n - 1, n odd }
    params_str = f"[{n_sym}] -> " if isinstance(n_expr, VAR_TYPES) else ""
    scalar_dom = isl.Set(f"{params_str}{{ [] : {n_sym} >= 0 }}")
    tile_dom = isl.Set(
        f"{params_str}{{ [{tile_iname}] : {n_sym} >= 0 "
        f"and 0 <= {tile_iname} and 2*{tile_iname} + 1 < {n_sym} }}"
    )
    tail_dom = isl.Set(
        f"{params_str}{{ [{tail_iname}] : {n_sym} >= 1 "
        f"and {tail_iname} = {n_sym} - 1 and exists (q : {n_sym} = 2*q + 1) }}"
    )

    g_type = ArrType(axes=(4,), dtype=dtype, ragged=(False,))
    m_type = ArrType(axes=(4,), dtype=dtype, ragged=(False,))
    g_nm = _fresh_name(used, "_wino_g")
    used.add(g_nm)
    m_nm = _fresh_name(used, "_wino_m")
    used.add(m_nm)
    extra_temps = [(g_nm, g_type), (m_nm, m_type)]

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    w0, w1, w2 = _make_sub(w_arr, 0), _make_sub(w_arr, 1), _make_sub(w_arr, 2)
    g0, g1, g2, g3 = (_make_sub(g_nm, k) for k in range(4))
    m0, m1, m2, m3 = (_make_sub(m_nm, k) for k in range(4))

    i0 = _make_mul(2, t_var)
    d0 = _make_sub(x_arr, i0)
    d1 = _make_sub(x_arr, _make_add(i0, 1))
    d2 = _make_sub(x_arr, _make_add(i0, 2))
    d3 = _make_sub(x_arr, _make_add(i0, 3))

    base_ord = stmt.order or (match_idx,)
    sub_stmts = [
        # Filter transform G * w
        Stmt(
            id=_sid("wino_g0"),
            inames=(),
            domain=scalar_dom,
            assignee=Access(g_nm, (0,)),
            expr=w0,
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=_sid("wino_g1"),
            inames=(),
            domain=scalar_dom,
            assignee=Access(g_nm, (1,)),
            expr=_make_mul(half, _make_add(_make_add(w0, w1), w2)),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 1),
        ),
        Stmt(
            id=_sid("wino_g2"),
            inames=(),
            domain=scalar_dom,
            assignee=Access(g_nm, (2,)),
            expr=_make_mul(half, _make_add(_make_sub_expr(w0, w1), w2)),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 2),
        ),
        Stmt(
            id=_sid("wino_g3"),
            inames=(),
            domain=scalar_dom,
            assignee=Access(g_nm, (3,)),
            expr=w2,
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 3),
        ),
        # Tile body: 4 muls for 2 outputs!
        Stmt(
            id=_sid("wino_m0"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(m_nm, (0,)),
            expr=_make_mul(_make_sub_expr(d0, d2), g0),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 0),
        ),
        Stmt(
            id=_sid("wino_m1"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(m_nm, (1,)),
            expr=_make_mul(_make_add(d1, d2), g1),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 1),
        ),
        Stmt(
            id=_sid("wino_m2"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(m_nm, (2,)),
            expr=_make_mul(_make_sub_expr(d2, d1), g2),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 2),
        ),
        Stmt(
            id=_sid("wino_m3"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(m_nm, (3,)),
            expr=_make_mul(_make_sub_expr(d1, d3), g3),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 3),
        ),
        Stmt(
            id=_sid("wino_y0"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(out_arr, (i0,)),
            expr=_make_add(_make_add(m0, m1), m2),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 4),
        ),
        Stmt(
            id=_sid("wino_y1"),
            inames=(tile_iname,),
            domain=tile_dom,
            assignee=Access(out_arr, (_make_add(i0, 1),)),
            expr=_make_sub_expr(_make_sub_expr(m1, m2), m3),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 4, 5),
        ),
        # Odd-length tail element
        Stmt(
            id=_sid("wino_tail"),
            inames=(tail_iname,),
            domain=tail_dom,
            assignee=Access(out_arr, (tail_var,)),
            expr=_make_add(
                _make_add(
                    _make_mul(_make_sub(x_arr, tail_var), w0),
                    _make_mul(_make_sub(x_arr, _make_add(tail_var, 1)), w1),
                ),
                _make_mul(_make_sub(x_arr, _make_add(tail_var, 2)), w2),
            ),
            kind="assign",
            guard=None,
            where=stmt.where,
            order=(*base_ord, 5),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_winograd_f23",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
        extra_binders=(
            Binder(name=tile_iname, binder=tile_iname, where=stmt.where),
            Binder(name=tail_iname, binder=tail_iname, where=stmt.where),
        ),
    )
    higham = {
        "algorithm": "Winograd F(2, 3)",
        "muls_per_tile_before": 6,
        "muls_per_tile_after": 4,
        "mul_reduction_factor": 1.5,
        "exact_rational_identity_verified": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="winograd_conv1d(F2x3)",
        same_loops=False,
        tier="exact",
        max_error_bound=0.0,
        higham_report=higham,
        statement=(
            "winograd_conv1d applied exact Winograd F(2,3) (4 muls/2 outputs = 1.5x "
            "mul reduction, exact over Q, even/odd ISL-verified)"
        ),
        provenance={"muls_per_tile": 4, "naive_muls_per_tile": 6},
    )


def _karatsuba_exprs(
    a_exprs: Sequence[Any],
    b_exprs: Sequence[Any],
    mul_counter: list[int],
) -> list[Any]:
    """Recursive Karatsuba polynomial product over symbolic expressions."""
    n = len(a_exprs)
    if n == 1:
        mul_counter[0] += 1
        return [_make_mul(a_exprs[0], b_exprs[0])]
    m = n // 2
    a0, a1 = a_exprs[:m], a_exprs[m:]
    b0, b1 = b_exprs[:m], b_exprs[m:]
    z0 = _karatsuba_exprs(a0, b0, mul_counter)
    z2 = _karatsuba_exprs(a1, b1, mul_counter)
    a_sum = [_make_add(x, y) for x, y in zip(a0, a1, strict=True)]
    b_sum = [_make_add(x, y) for x, y in zip(b0, b1, strict=True)]
    z1_raw = _karatsuba_exprs(a_sum, b_sum, mul_counter)
    z1 = [
        _make_sub_expr(_make_sub_expr(r, p0), p2)
        for r, p0, p2 in zip(z1_raw, z0, z2, strict=True)
    ]
    out: list[Any] = [None] * (2 * n - 1)
    for i, v in enumerate(z0):
        out[i] = v
    for i, v in enumerate(z1):
        out[i + m] = v if out[i + m] is None else _make_add(out[i + m], v)
    for i, v in enumerate(z2):
        out[i + 2 * m] = v if out[i + 2 * m] is None else _make_add(out[i + 2 * m], v)
    return out


def _verify_karatsuba_exact(length: int) -> bool:
    """Verify Karatsuba polynomial product exactness on all basis pairs over Q."""

    def _k_num(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        n = len(a)
        if n == 1:
            return [a[0] * b[0]]
        m = n // 2
        z0 = _k_num(a[:m], b[:m])
        z2 = _k_num(a[m:], b[m:])
        z1_raw = _k_num(
            [a[i] + a[i + m] for i in range(m)],
            [b[i] + b[i + m] for i in range(m)],
        )
        z1 = [z1_raw[i] - z0[i] - z2[i] for i in range(len(z0))]
        res = [Fraction(0)] * (2 * n - 1)
        for i, v in enumerate(z0):
            res[i] += v
        for i, v in enumerate(z1):
            res[i + m] += v
        for i, v in enumerate(z2):
            res[i + 2 * m] += v
        return res

    for i in range(length):
        a = [Fraction(1 if k == i else 0) for k in range(length)]
        for j in range(length):
            b = [Fraction(1 if k == j else 0) for k in range(length)]
            got = _k_num(a, b)
            for k in range(2 * length - 1):
                want = Fraction(1 if k == i + j else 0)
                if got[k] != want:
                    return False
    return True


def karatsuba_poly(
    kernel: Any,
    target: Any = None,
    *,
    length: int | None = None,
) -> DerivedResult:
    """Rewrite fixed-length polynomial multiplication into recursive Karatsuba.

    Reduces multiplications from ``L^2`` to ``3^(log2 L)`` (e.g. ``L=4``: 9 muls
    vs 16; ``L=8``: 27 muls vs 64), with exact rational verification over Q.
    """
    import islpy as isl

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    # Identify output array and two input arrays (a, b) of power-of-2 length
    out_arr = target_name or term.stmts[-1].assignee.array
    arr_params = [(nm, typ) for nm, typ in term.params if hasattr(typ, "axes")]
    inputs = [(nm, typ) for nm, typ in arr_params if nm != out_arr]
    if len(inputs) < 2:
        raise DerivationError(
            "karatsuba_poly: expected 2 polynomial input arrays, "
            f"got {[n for n, _ in inputs]}"
        )
    a_nm, a_typ = inputs[0]
    b_nm, b_typ = inputs[1]
    if length is None:
        if len(a_typ.axes) == 1 and isinstance(a_typ.axes[0], int):
            length = int(a_typ.axes[0])
        else:
            raise DerivationError(
                "karatsuba_poly: pass static power-of-2 `length` or "
                "declare fixed-size Arr[Fin[L], Real]"
            )
    if length < 2 or (length & (length - 1)) != 0 or length > 16:
        raise DerivationError(
            "karatsuba_poly requires power-of-2 length in {2, 4, 8, 16}, "
            f"got {length}"
        )
    assert _verify_karatsuba_exact(length)

    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    scalar_dom = isl.Set("{ [] }")

    a_exprs = [_make_sub(a_nm, k) for k in range(length)]
    b_exprs = [_make_sub(b_nm, k) for k in range(length)]
    mul_counter = [0]
    c_exprs = _karatsuba_exprs(a_exprs, b_exprs, mul_counter)

    stmts = []
    for k, expr in enumerate(c_exprs):
        sid = _fresh_name(used, f"kara_c{k}")
        used.add(sid)
        stmts.append(
            Stmt(
                id=sid,
                inames=(),
                domain=scalar_dom,
                assignee=Access(out_arr, (k,)),
                expr=expr,
                kind="assign",
                guard=None,
                where=term.where or "<derive:karatsuba>",
                order=(k,),
            )
        )

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_karatsuba_{length}",
        stmts=stmts,
    )
    naive_muls = length * length
    higham = {
        "algorithm": f"Recursive Karatsuba polynomial multiply (L={length})",
        "length": length,
        "degree": length - 1,
        "muls_before": naive_muls,
        "muls_after": mul_counter[0],
        "mul_reduction_factor": naive_muls / mul_counter[0],
        "exact_rational_identity_verified": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"karatsuba_poly(L={length})",
        same_loops=False,
        tier="exact",
        max_error_bound=0.0,
        formula=(
            f"the product of two polynomials with {length} coefficients: {out_arr}[k] "
            f"is the sum of {a_nm}[i] * {b_nm}[k - i], and {out_arr} has "
            f"{2 * length - 1} cells"
        ),
        higham_report=higham,
        statement=(
            f"karatsuba_poly(L={length}) reduced polynomial product from "
            f"{naive_muls} to {mul_counter[0]} multiplications (exact over Q)"
        ),
        provenance={"length": length, "muls": mul_counter[0], "naive_muls": naive_muls},
    )


def factor_butterfly(
    kernel: Any,
    target: Any = None,
    *,
    size: int | None = None,
) -> DerivedResult:
    """Factor a power-of-2 Walsh-Hadamard transform into ``log2(N)`` butterfly stages.

    Replaces an ``O(N^2)`` matrix-vector Walsh-Hadamard kernel with ``log2(N)``
    radix-2 Kronecker butterfly stages using ``N * log2(N)`` adds/subs and
    **zero multiplications**.
    """
    import islpy as isl

    from loopty.ir.term import Access, ArrType, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_arr = target_name or term.stmts[-1].assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)

    if size is None:
        if len(out_typ.axes) == 1 and isinstance(out_typ.axes[0], int):
            size = int(out_typ.axes[0])
        else:
            raise DerivationError(
                "factor_butterfly: pass power-of-2 `size` or "
                "use fixed-size Arr[Fin[N], Real]"
            )
    if size < 2 or (size & (size - 1)) != 0 or size > 64:
        raise DerivationError(
            f"factor_butterfly requires power-of-2 size in [2, 64], got {size}"
        )

    # Locate 1D input vector x (length == size)
    in_arr: str | None = None
    for nm, typ in term.params:
        if nm == out_arr or not hasattr(typ, "axes"):
            continue
        if len(typ.axes) == 1:
            in_arr = nm
            break
    if in_arr is None:
        raise DerivationError(
            "factor_butterfly: could not locate 1D input vector parameter"
        )

    stages = int(math.log2(size))
    scalar_dom = isl.Set("{ [] }")
    buf_type = ArrType(axes=(size,), dtype=dtype, ragged=(False,))
    extra_temps: list[tuple[str, Any]] = []
    buf_names: list[str] = [in_arr]
    for s in range(stages - 1):
        nm = _fresh_name(used, f"_bf_s{s}")
        used.add(nm)
        extra_temps.append((nm, buf_type))
        buf_names.append(nm)
    buf_names.append(out_arr)

    stmts: list[Stmt] = []
    ord_i = 0
    for s in range(stages):
        src = buf_names[s]
        dst = buf_names[s + 1]
        h = 1 << s
        stride = h << 1
        for block_start in range(0, size, stride):
            for off in range(h):
                i0 = block_start + off
                i1 = i0 + h
                v0, v1 = _make_sub(src, i0), _make_sub(src, i1)
                sid0 = _fresh_name(used, f"bf_s{s}_add_{i0}")
                used.add(sid0)
                stmts.append(
                    Stmt(
                        id=sid0,
                        inames=(),
                        domain=scalar_dom,
                        assignee=Access(dst, (i0,)),
                        expr=_make_add(v0, v1),
                        kind="assign",
                        guard=None,
                        where=term.where or "<derive:butterfly>",
                        order=(ord_i,),
                    )
                )
                ord_i += 1
                sid1 = _fresh_name(used, f"bf_s{s}_sub_{i1}")
                used.add(sid1)
                stmts.append(
                    Stmt(
                        id=sid1,
                        inames=(),
                        domain=scalar_dom,
                        assignee=Access(dst, (i1,)),
                        expr=_make_sub_expr(v0, v1),
                        kind="assign",
                        guard=None,
                        where=term.where or "<derive:butterfly>",
                        order=(ord_i,),
                    )
                )
                ord_i += 1

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_butterfly_{size}",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": f"Radix-2 Walsh-Hadamard butterfly (N={size})",
        "size": size,
        "stages": stages,
        "flops_before": 2 * size * size,
        "flops_after": size * stages,
        "muls_after": 0,
        "exact_over_reals": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"factor_butterfly(N={size})",
        same_loops=False,
        tier="exact",
        max_error_bound=0.0,
        formula=(
            f"the Walsh-Hadamard transform of {in_arr}: {out_arr}[i] is the sum of "
            f"(-1)**popcount(i & j) * {in_arr}[j] over j < {size}"
        ),
        higham_report=higham,
        statement=(
            f"factor_butterfly factored N={size} Walsh-Hadamard into {stages} "
            f"radix-2 stages ({size * stages} adds/subs, 0 multiplies)"
        ),
        provenance={"size": size, "stages": stages},
    )
