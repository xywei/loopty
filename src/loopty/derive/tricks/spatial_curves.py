"""Spatial hashing, Bezier/De Casteljau curves, and tail-safe erfcx."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from loopty.derive.accuracy import (
    DerivationError,
    DerivedResult,
    _all_term_names,
    _dtype_info,
    _fresh_name,
    _is_call,
    _make_add,
    _make_call,
    _make_mul,
    _make_sub,
    _make_sub_expr,
    _make_where,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _typed_const,
    _verify_and_wrap,
)
from loopty.derive.approx import (
    _build_poly_expr_horner,
    _fit_rational_sk,
    _scalar_erfcx,
)

_INV_SQRT_PI = 0.5641895835477563


def _part1by1_expr(v: Any) -> Any:
    """Spread low 16 bits of uint32 ``v`` to even bit positions (2D Morton)."""
    x = _make_call("bit_and", v, np.uint32(0x0000FFFF))
    for shift, mask in (
        (8, 0x00FF00FF),
        (4, 0x0F0F0F0F),
        (2, 0x33333333),
        (1, 0x55555555),
    ):
        x = _make_call(
            "bit_and",
            _make_call("bit_or", x, _make_call("lshift", x, np.uint32(shift))),
            np.uint32(mask),
        )
    return x


def _compact1by1_expr(v: Any) -> Any:
    """Compact even bit positions of uint32 ``v`` to low 16 bits (2D Morton inverse)."""
    x = _make_call("bit_and", v, np.uint32(0x55555555))
    for shift, mask in (
        (1, 0x33333333),
        (2, 0x0F0F0F0F),
        (4, 0x00FF00FF),
        (8, 0x0000FFFF),
    ):
        x = _make_call(
            "bit_and",
            _make_call("bit_or", x, _make_call("rshift", x, np.uint32(shift))),
            np.uint32(mask),
        )
    return x


def _part1by2_expr(v: Any) -> Any:
    """Spread low 10 bits of uint32 ``v`` to every 3rd bit position (3D Morton)."""
    x = _make_call("bit_and", v, np.uint32(0x000003FF))
    for shift, mask in (
        (16, 0x030000FF),
        (8, 0x0300F00F),
        (4, 0x030C30C3),
        (2, 0x09249249),
    ):
        x = _make_call(
            "bit_and",
            _make_call("bit_or", x, _make_call("lshift", x, np.uint32(shift))),
            np.uint32(mask),
        )
    return x


def _compact1by2_expr(v: Any) -> Any:
    """Compact every 3rd bit of uint32 ``v`` to low 10 bits (3D Morton inverse)."""
    x = _make_call("bit_and", v, np.uint32(0x09249249))
    for shift, mask in (
        (2, 0x030C30C3),
        (4, 0x0300F00F),
        (8, 0x030000FF),
        (16, 0x000003FF),
    ):
        x = _make_call(
            "bit_and",
            _make_call("bit_or", x, _make_call("rshift", x, np.uint32(shift))),
            np.uint32(mask),
        )
    return x


def morton_encode(
    kernel: Any,
    target: Any = None,
    *,
    dims: int = 2,
) -> DerivedResult:
    """Replace bit-loop Z-order interleaving with branchless magic-mask Morton encode.

    Supports ``dims=2`` (16-bit ``(x, y)`` -> 32-bit Z-order code) and
    ``dims=3`` (10-bit ``(x, y, z)`` -> 30-bit Z-order code).
    """
    if dims not in (2, 3):
        raise DerivationError(f"morton_encode requires dims in (2, 3), got {dims}")

    from lanky.terms import Var

    from loopty.ir.term import Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"morton_encode: no output statement matched target={target!r}"
        )

    out_arr = out_stmt.assignee.array
    coord_params = [
        nm for nm, typ in term.params if nm != out_arr and hasattr(typ, "axes")
    ]
    if len(coord_params) < dims:
        raise DerivationError(
            f"morton_encode(dims={dims}): expected {dims} uint32 coordinate arrays, "
            f"found {coord_params}"
        )

    idx_sub: Any = (
        tuple(Var(v) for v in out_stmt.inames)
        if len(out_stmt.inames) > 1
        else (Var(out_stmt.inames[0]) if out_stmt.inames else 0)
    )
    coords = [_make_sub(nm, idx_sub) for nm in coord_params[:dims]]

    if dims == 2:
        code_expr = _make_call(
            "bit_or",
            _part1by1_expr(coords[0]),
            _make_call("lshift", _part1by1_expr(coords[1]), np.uint32(1)),
        )
    else:
        code_expr = _make_call(
            "bit_or",
            _make_call(
                "bit_or",
                _part1by2_expr(coords[0]),
                _make_call("lshift", _part1by2_expr(coords[1]), np.uint32(1)),
            ),
            _make_call("lshift", _part1by2_expr(coords[2]), np.uint32(2)),
        )

    sid = _fresh_name(used, f"morton_enc_{dims}d")
    new_stmt = Stmt(
        id=sid,
        inames=out_stmt.inames,
        domain=out_stmt.domain,
        assignee=out_stmt.assignee,
        expr=code_expr,
        kind="assign",
        guard=out_stmt.guard,
        where=out_stmt.where,
        order=(0,),
    )
    bits = 16 if dims == 2 else 10
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_morton{dims}d_enc",
        stmts=(new_stmt,),
    )
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"morton_encode({dims}D)",
        tier="exact",
        max_error_bound=0.0,
        formula=(
            f"the Morton code of the low {bits} bits of "
            f"{', '.join(coord_params[:dims])}: bit b of input number c goes to bit "
            f"{dims} * b + c of {out_arr}"
        ),
        higham_report={
            "algorithm": f"Magic-bit-mask {dims}D Morton Z-order encode",
            "dims": dims,
            "coord_bits": bits,
            "code_bits": 32 if dims == 2 else 30,
            "bit_exact": True,
        },
        statement=(
            f"morton_encode({dims}D) lowered coordinate bit-interleaving into "
            "branchless magic-mask uint32 shifts"
        ),
        provenance={"dims": dims},
    )


def morton_decode(
    kernel: Any,
    target: Any = None,
    *,
    dims: int = 2,
) -> DerivedResult:
    """Replace bit-loop Z-order de-interleaving with magic-mask Morton decode.

    Exact inverse of :func:`morton_encode` for ``dims=2`` (32-bit -> 16-bit ``(x, y)``)
    and ``dims=3`` (30-bit -> 10-bit ``(x, y, z)``).
    """
    if dims not in (2, 3):
        raise DerivationError(f"morton_decode requires dims in (2, 3), got {dims}")

    from lanky.terms import Var

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    used = _all_term_names(term)

    written = list(dict.fromkeys(stmt.assignee.array for stmt in term.stmts))
    if len(written) < dims:
        raise DerivationError(
            f"morton_decode(dims={dims}): expected {dims} output coordinate arrays, "
            f"found {written}"
        )
    out_arrs = written[:dims]
    inputs = [
        nm for nm, typ in term.params if nm not in written and hasattr(typ, "axes")
    ]
    if not inputs:
        raise DerivationError(
            "morton_decode: expected 1 uint32 Morton code input array"
        )
    code_nm = inputs[0]

    ref_stmt = term.stmts[0]
    idx_sub: Any = (
        tuple(Var(v) for v in ref_stmt.inames)
        if len(ref_stmt.inames) > 1
        else (Var(ref_stmt.inames[0]) if ref_stmt.inames else 0)
    )
    out_indices = tuple(Var(v) for v in ref_stmt.inames) if ref_stmt.inames else (0,)
    code_ref = _make_sub(code_nm, idx_sub)

    compact_fn = _compact1by1_expr if dims == 2 else _compact1by2_expr
    stmts = []
    for axis in range(dims):
        shifted = (
            code_ref if axis == 0 else _make_call("rshift", code_ref, np.uint32(axis))
        )
        sid = _fresh_name(used, f"morton_dec_{dims}d_c{axis}")
        used.add(sid)
        stmts.append(
            Stmt(
                id=sid,
                inames=ref_stmt.inames,
                domain=ref_stmt.domain,
                assignee=Access(out_arrs[axis], out_indices),
                expr=compact_fn(shifted),
                kind="assign",
                guard=ref_stmt.guard,
                where=ref_stmt.where,
                order=(axis,),
            )
        )

    bits = 16 if dims == 2 else 10
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_morton{dims}d_dec",
        stmts=stmts,
    )
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"morton_decode({dims}D)",
        tier="exact",
        max_error_bound=0.0,
        formula=(
            f"the coordinates of the Morton code {code_nm}: bit b of output number c, "
            f"in the order {', '.join(out_arrs)}, is bit {dims} * b + c of {code_nm}, "
            f"for b < {bits}, and the other bits are 0"
        ),
        higham_report={
            "algorithm": f"Magic-bit-mask {dims}D Morton Z-order decode",
            "dims": dims,
            "bit_exact": True,
        },
        statement=(
            f"morton_decode({dims}D) lowered Z-order de-interleaving into "
            "branchless magic-mask uint32 shifts (exact inverse of morton_encode)"
        ),
        provenance={"dims": dims},
    )


def decasteljau(
    kernel: Any,
    target: Any = None,
    *,
    degree: int | None = None,
    from_monomial: bool = False,
) -> DerivedResult:
    """Evaluate a degree-``d`` Bernstein/Bezier polynomial via De Casteljau's algorithm.

    Takes control points ``ctrl[0..d]`` (or converts monomial coefficients
    ``a[0..d]`` to Bernstein basis when ``from_monomial=True``) and evaluates
    ``b_i^(r) = (1 - t) * b_i^(r-1) + t * b_{i+1}^(r-1)`` for convex-hull
    numerical stability on ``t in [0, 1]``.
    """
    import islpy as isl
    from lanky.terms import Comparison, Var

    from loopty.ir.size_conditions import SizeCondition
    from loopty.ir.term import Access, Stmt
    from loopty.ir.trace import accesses_in

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    out_stmt = None
    for stmt in reversed(term.stmts):
        if _matches_target(stmt, target_name):
            out_stmt = stmt
            break
    if out_stmt is None:
        raise DerivationError(
            f"decasteljau: no output statement matched target={target!r}"
        )

    out_arr = out_stmt.assignee.array
    out_typ = term.array_types[out_arr]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    one = _typed_const(1.0, dtype)

    # Identify parameter arrays: t_arr (eval points) and ctrl_arr (len degree+1)
    inputs = [
        (nm, typ) for nm, typ in term.params if nm != out_arr and hasattr(typ, "axes")
    ]
    if len(inputs) < 2:
        raise DerivationError(
            "decasteljau: expected evaluation array `t` and control-point array `ctrl`"
        )
    ctrl_nm: str | None = None
    t_nm: str | None = None
    for nm, typ in inputs:
        if len(typ.axes) == 1 and isinstance(typ.axes[0], int):
            ctrl_nm = nm
            if degree is None:
                degree = int(typ.axes[0]) - 1
        else:
            t_nm = nm
    if ctrl_nm is None or t_nm is None:
        # no array of a fixed length: the statement says which is which, since
        # it reads the evaluation points in its own loops alone
        t_nm = ctrl_nm = None
        names = {nm for nm, _ in inputs}
        for read in accesses_in(out_stmt.expr):
            if read.array in names:
                if [str(index) for index in read.indices] == list(out_stmt.inames):
                    t_nm = read.array
                else:
                    ctrl_nm = read.array
        if ctrl_nm is None or t_nm is None:
            raise DerivationError(
                "decasteljau: cannot tell the evaluation points from the control "
                "points. Give the control points a fixed length, such as "
                "Arr[Fin[4], Real]"
            )
    if degree is None or degree < 1 or degree > 16:
        raise DerivationError(f"decasteljau requires 1 <= degree <= 16, got {degree}")
    length = term.array_types[ctrl_nm].axes[0]

    idx_sub: Any = (
        tuple(Var(v) for v in out_stmt.inames)
        if len(out_stmt.inames) > 1
        else (Var(out_stmt.inames[0]) if out_stmt.inames else 0)
    )
    t_ref = _make_sub(t_nm, idx_sub)
    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, out_stmt, dtype)
    extra_temps: list[tuple[str, Any]] = []
    stmts: list[Stmt] = []
    ord_i = 0

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, omt_ref, omt_acc = _alloc("_dc_omt")
    stmts.append(
        Stmt(
            id=_sid("dc_omt"),
            inames=out_stmt.inames,
            domain=out_stmt.domain,
            assignee=omt_acc,
            expr=_make_sub_expr(one, t_ref),
            kind="assign",
            guard=out_stmt.guard,
            where=out_stmt.where,
            order=(ord_i,),
        )
    )
    ord_i += 1

    # Level 0: control points b_i^(0)
    level: list[Any] = []
    for i in range(degree + 1):
        if not from_monomial:
            level.append(_make_sub(ctrl_nm, i))
        else:
            # Exact power-to-Bernstein conversion: b_i = sum_{k=0}^i C(i,k)/C(d,k) * a_k
            acc_expr: Any = None
            for k in range(i + 1):
                w = math.comb(i, k) / math.comb(degree, k)
                term_k = _make_mul(_typed_const(w, dtype), _make_sub(ctrl_nm, k))
                acc_expr = term_k if acc_expr is None else _make_add(acc_expr, term_k)
            _, b0_ref, b0_acc = _alloc(f"_dc_b0_{i}")
            stmts.append(
                Stmt(
                    id=_sid(f"dc_b0_{i}"),
                    inames=out_stmt.inames,
                    domain=out_stmt.domain,
                    assignee=b0_acc,
                    expr=acc_expr,
                    kind="assign",
                    guard=out_stmt.guard,
                    where=out_stmt.where,
                    order=(ord_i,),
                )
            )
            ord_i += 1
            level.append(b0_ref)

    # Triangular De Casteljau convex-combination pyramid
    for r in range(1, degree + 1):
        nxt_level: list[Any] = []
        for i in range(degree + 1 - r):
            expr_ri = _make_add(
                _make_mul(omt_ref, level[i]), _make_mul(t_ref, level[i + 1])
            )
            if r == degree:
                stmts.append(
                    Stmt(
                        id=_sid("dc_out"),
                        inames=out_stmt.inames,
                        domain=out_stmt.domain,
                        assignee=out_stmt.assignee,
                        expr=expr_ri,
                        kind="assign",
                        guard=out_stmt.guard,
                        where=out_stmt.where,
                        order=(ord_i,),
                    )
                )
                ord_i += 1
            else:
                _, br_ref, br_acc = _alloc(f"_dc_b{r}_{i}")
                stmts.append(
                    Stmt(
                        id=_sid(f"dc_b{r}_{i}"),
                        inames=out_stmt.inames,
                        domain=out_stmt.domain,
                        assignee=br_acc,
                        expr=expr_ri,
                        kind="assign",
                        guard=out_stmt.guard,
                        where=out_stmt.where,
                        order=(ord_i,),
                    )
                )
                ord_i += 1
                nxt_level.append(br_ref)
        level = nxt_level

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_decasteljau_d{degree}",
        stmts=stmts,
        extra_temporaries=extra_temps,
    )
    if not isinstance(length, int):
        # the polynomial is of this degree at one length of its coefficients
        fits = SizeCondition.of(
            Comparison(length, "==", degree + 1), out_stmt.where
        )
        sizes = ", ".join(sorted(fits.names))
        at = isl.Set(f"[{sizes}] -> {{ : {fits.constraint()} }}")
        new_term = dataclasses.replace(
            new_term,
            stmts=tuple(
                dataclasses.replace(s, domain=s.domain.intersect_params(at))
                for s in new_term.stmts
            ),
            size_conditions=(*new_term.size_conditions, fits),
        )
    higham = {
        "algorithm": f"De Casteljau degree-{degree} Bernstein-Bezier evaluation",
        "degree": degree,
        "from_monomial": from_monomial,
        "convex_hull_stable_on_unit_interval": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"decasteljau(deg={degree})",
        tier="accuracy_rescue",
        max_error_bound=2.0 * degree * u,
        formula=(
            f"the sum of {ctrl_nm}[k] * {t_nm}**k over k <= {degree}"
            if from_monomial
            else f"the sum of comb({degree}, k) * {t_nm}**k * "
            f"(1 - {t_nm})**({degree} - k) * {ctrl_nm}[k] over k <= {degree}. For the "
            f"coefficients of powers of {t_nm} pass from_monomial=True"
        ),
        higham_report=higham,
        statement=(
            f"decasteljau lowered degree-{degree} polynomial into convex-combination "
            "De Casteljau pyramid (optimal Bernstein conditioning on [0, 1])"
        ),
        provenance={"degree": degree, "from_monomial": from_monomial},
    )


def erfcx_tail_safe(
    kernel: Any,
    target: Any = None,
    *,
    crossover: float = 4.0,
) -> DerivedResult:
    """Stabilize ``exp(x*x) * erfc(x)`` against large-``x`` ``inf * 0 = NaN`` overflow.

    - For ``x <= crossover`` (default ``4.0``): evaluates ``exp(x * x) * erfc(x)``
      directly (``exp(16) ~ 8.9e6``, zero overflow).
    - For ``x > crossover``: evaluates a degree-(5, 5) rational
      approximant in ``u = crossover / x in (0, 1]`` of
      ``g(u) = x * sqrt(pi) * erfcx(x)``, giving
      ``erfcx(x) = g(u) / (x * sqrt(pi))`` without overflow up to ``x = 1e200``.

    There is no ``max_error_bound``. ``tail_max_relative_error`` in the report is the
    largest error of the approximant at sample points, in fp64. The first branch rounds
    ``x * x`` before ``exp``, which alone can cost about ``x * x`` units of roundoff.
    """
    from lanky.terms import Comparison, Quotient

    from loopty.ir.expr import PRODUCT_TYPES
    from loopty.ir.term import Access, Stmt

    if crossover < 2.0 or crossover > 20.0:
        raise DerivationError(f"crossover must be in [2.0, 20.0], got {crossover}")

    # Fit g(w) = x*sqrt(pi)*erfcx(x) for w = (crossover/x)^2 in [0, 1]
    def _g_of_w(w: float) -> float:
        if w <= 0.0:
            return 1.0
        x = crossover / math.sqrt(w)
        return x * math.sqrt(math.pi) * _scalar_erfcx(x)

    p_coeffs, q_coeffs, shift = _fit_rational_sk(
        _g_of_w, (0.0, 1.0), num_deg=5, den_deg=5
    )

    # Verify relative accuracy on [crossover, 1e100] across dense + logarithmic grid
    test_xs = np.concatenate(
        [
            np.linspace(crossover, 20.0, 1000),
            np.geomspace(20.0, 1e100, 500),
        ]
    )
    max_rel_err = 0.0
    for xv in test_xs:
        u_v = crossover / float(xv)
        w_v = u_v * u_v
        approx_v = (
            float(np.polyval(p_coeffs[::-1], w_v - shift))
            / float(np.polyval(q_coeffs[::-1], w_v - shift))
            * (_INV_SQRT_PI / float(xv))
        )
        exact_v = _scalar_erfcx(float(xv))
        rel = abs(approx_v - exact_v) / exact_v
        if rel > max_rel_err:
            max_rel_err = rel

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    arg_expr: Any = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        # Match exp(x*x) * erfc(x)
        if isinstance(stmt.expr, PRODUCT_TYPES) and len(stmt.expr.children) == 2:
            c0, c1 = stmt.expr.children
            if _is_call(c0, "exp") and _is_call(c1, "erfc"):
                match_idx = idx
                arg_expr = c1.parameters[0]
                break
            if _is_call(c1, "exp") and _is_call(c0, "erfc"):
                match_idx = idx
                arg_expr = c0.parameters[0]
                break

    if match_idx is None or arg_expr is None:
        raise DerivationError(
            "erfcx_tail_safe: no `exp(x*x) * erfc(x)` pattern matched "
            f"target={target!r}"
        )

    stmt = term.stmts[match_idx]
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)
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

    _, x_ref, x_acc = _alloc("_erfcx_x")
    _, u_ref, u_acc = _alloc("_erfcx_u")
    _, w_ref, w_acc = _alloc("_erfcx_w")

    c_val = _typed_const(crossover, dtype)
    inv_sqrt_pi = _typed_const(_INV_SQRT_PI, dtype)
    is_tail = Comparison(x_ref, ">", c_val)

    # Guard u = crossover / x on tail branch only (0.0 otherwise avoids div-by-0)
    u_expr = _make_where(is_tail, Quotient(c_val, x_ref), _typed_const(0.0, dtype))
    w_shifted = _make_sub_expr(_make_mul(u_ref, u_ref), _typed_const(shift, dtype))
    p_expr = _build_poly_expr_horner(p_coeffs, w_shifted, dtype)
    q_expr = _build_poly_expr_horner(q_coeffs, w_shifted, dtype)
    tail_expr = _make_mul(Quotient(p_expr, q_expr), Quotient(inv_sqrt_pi, x_ref))
    direct_expr = _make_mul(
        _make_call("exp", _make_mul(x_ref, x_ref)),
        _make_call("erfc", x_ref),
    )

    sub_stmts = [
        Stmt(
            _sid(f"{stmt.id}_erfcx_x"),
            stmt.inames,
            stmt.domain,
            x_acc,
            arg_expr,
            "assign",
            stmt.guard,
            stmt.where,
            (*base_ord, 0),
        ),
        Stmt(
            _sid(f"{stmt.id}_erfcx_u"),
            stmt.inames,
            stmt.domain,
            u_acc,
            u_expr,
            "assign",
            stmt.guard,
            stmt.where,
            (*base_ord, 1),
        ),
        Stmt(
            _sid(f"{stmt.id}_erfcx_w"),
            stmt.inames,
            stmt.domain,
            w_acc,
            w_shifted,
            "assign",
            stmt.guard,
            stmt.where,
            (*base_ord, 2),
        ),
        Stmt(
            _sid(f"{stmt.id}_erfcx_out"),
            stmt.inames,
            stmt.domain,
            stmt.assignee,
            _make_where(is_tail, tail_expr, direct_expr),
            "assign",
            stmt.guard,
            stmt.where,
            (*base_ord, 3),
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
        name=f"{term.name}_erfcx_safe",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "algorithm": "Tail-safe erfcx (direct x <= 4, rational asymptotic x > 4)",
        "crossover": crossover,
        "tail_max_relative_error": max_rel_err,
        "overflow_free_up_to": 1e200,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="erfcx_tail_safe",
        tier="accuracy_rescue",
        max_error_bound=None,
        formula="exp(x*x) * erfc(x), with one x",
        higham_report=higham,
        statement=(
            f"erfcx_tail_safe replaced exp(x^2)*erfc(x) with overflow-free "
            f"rational tail approximation for x > {crossover} "
            f"(relative error about {max_rel_err:.2e}, estimated at sample points), "
            "and states no bound of the error"
        ),
        provenance={"crossover": crossover, "tail_max_rel_err": max_rel_err},
    )
