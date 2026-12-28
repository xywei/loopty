"""Ozaki mantissa slicing transform for dot-product and GEMM contractions."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np

from .types import (
    _AS_WRITTEN,
    DerivationError,
    DerivedResult,
    _all_term_names,
    _domain_iname_extent,
    _dtype_info,
    _find_reduction_in_expr,
    _fresh_name,
    _make_abs,
    _make_add,
    _make_call,
    _make_mul,
    _make_neg,
    _make_sub,
    _make_sub_expr,
    _make_where,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _rounding_bound,
    _split_dot_factors,
    _typed_const,
    _verify_and_wrap,
    _walk_bottom_up,
)


def _at_most(term: Any, extents: Sequence[Any], longest: int, where: str) -> Any:
    """``term`` for sums over ``extents`` of at most ``longest`` terms."""
    from lanky.terms import Comparison

    from loopty.ir.size_conditions import SizeCondition

    fixed = math.prod(ext for ext in extents if isinstance(ext, int))
    free = [ext for ext in extents if not isinstance(ext, int)]
    each = longest // max(fixed, 1)
    if free:
        # a product of two sizes is no condition isl can state
        each = int(each ** (1.0 / len(free)) + 1e-9)
    if each < 1:
        raise DerivationError(
            f"ozaki_slice: the sum has {fixed} terms, and its slices are summed "
            f"exactly up to {longest}"
        )
    fits = tuple(SizeCondition.of(Comparison(ext, "<=", each), where) for ext in free)
    return dataclasses.replace(
        term, size_conditions=(*term.size_conditions, *fits)
    )


def ozaki_slice(
    kernel: Any,
    target: Any = None,
    *,
    slices: int = 4,
    slice_dtype: Literal["int8", "fp16"] = "int8",
    triangular: bool | None = None,
    truncate_triangular: bool = False,
) -> DerivedResult:
    """Ozaki mantissa slicing transform for dot-product / GEMM contractions.

    Splits high-precision operands ``a, b`` into ``slices`` exact non-overlapping
    low-precision slices (7-bit signed ``int8`` accumulated in exact ``int32``
    for VNNI/INT8 Tensor Cores, or 8-bit exact ``fp16``-representable slices
    accumulated in ``fp32``), reconstructing the inner product from smallest
    scale to largest scale.

    The slices of ``a`` count in steps of the largest ``|a|`` of the sum, and those
    of ``b`` in steps of the largest ``|b|``. An entry much smaller than the largest
    one is cut off: with 8 slices, what lies ``2**-56`` below it is lost. So the
    error is bounded by ``max_error_bound`` times the length of the sum times
    ``max|a| * max|b|``, and not by a multiple of the result. The bound holds where
    nothing over- or underflows. A NaN or an infinity in the sum gives a result that
    is not finite.

    The sums of the slices are exact up to 524287 terms for ``int8`` and 1024 for
    ``fp16``. A longer sum is refused at the call.

    Pass ``triangular=True`` (or ``truncate_triangular=True``) to restrict the
    slice contraction to upper-triangular pairs ``p + q < slices``
    (``slices*(slices+1)//2`` exact products instead of ``slices**2``).

    ``slices=8, slice_dtype="int8"`` keeps ``8 * 7 = 56`` bits below the largest
    entry. More slices give a smaller error where large terms cancel.
    """
    if triangular is not None:
        truncate_triangular = bool(triangular)
    if slices < 1 or slices > 12:
        raise DerivationError(f"ozaki_slice requires 1 <= slices <= 12, got {slices}")
    if slice_dtype not in ("int8", "fp16"):
        raise DerivationError(
            f"ozaki_slice slice_dtype must be 'int8' or 'fp16', got {slice_dtype!r}"
        )

    from lanky.terms import Comparison, Quotient, Var

    from loopty.ir.term import Access, ArrType, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    factors: tuple[Any, Any] | None = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        red = _find_reduction_in_expr(stmt.expr, op="sum")
        if red is not None:
            pair = _split_dot_factors(red.body)
            if pair is not None:
                match_idx = idx
                factors = pair
                break

    if match_idx is None or factors is None:
        raise DerivationError(
            f"ozaki_slice: no dot-product reduce_sum(a * b) matched target={target!r}"
        )

    stmt = term.stmts[match_idx]
    red = stmt.expr
    a_expr, b_expr = factors
    out_typ = term.array_types[stmt.assignee.array]
    dtype = red.dtype if red.dtype is not None else out_typ.dtype
    u, dtype_label, zero = _dtype_info(dtype)

    # Per-slice mantissa bits (exact power-of-two quantization step)
    # int8: beta = 7 -> digits in [-64, 64] strictly inside int8 [-128, 127],
    #       products in [-4096, 4096] -> exact int32 accumulation up to K=524287
    # fp16: beta = 8 -> digits in [-128, 128] exact in fp16 (10-bit mantissa),
    #       products in [-16384, 16384] -> exact fp32 accumulation up to K=1024
    beta = 7 if slice_dtype == "int8" else 8
    scale_step = float(1 << beta)
    inv_step = 1.0 / scale_step

    def _kept_max(top: Any, size: Any) -> Any:
        """The larger of the two, or NaN where one of them is; fmax drops a NaN."""
        return _make_where(
            Comparison(size, ">", top),
            size,
            _make_add(top, _make_sub_expr(size, size)),
        )

    outer_type, outer_indices, outer_sub = _outer_temp_spec(term, stmt, dtype)
    loop_dom = red.domain

    # Determine inner reduction extents for slice buffers over loop_inames
    import islpy as isl

    from loopty.verify.isl_bridge import find_dim_by_name

    red_axes: list[Any] = [_domain_iname_extent(loop_dom, r) for r in red.inames]

    if stmt.inames:
        vec_axes = (*outer_type.axes, *red_axes)
        vec_indices = (*outer_indices, *(Var(r) for r in red.inames))
    else:
        vec_axes = tuple(red_axes)
        vec_indices = tuple(Var(r) for r in red.inames)
    vec_sub: Any = vec_indices[0] if len(vec_indices) == 1 else vec_indices

    def _vec_arr_type(el_dtype: Any) -> ArrType:
        return ArrType(
            axes=vec_axes,
            dtype=el_dtype,
            ragged=tuple(False for _ in vec_axes),
        )

    def _outer_arr_type(el_dtype: Any) -> ArrType:
        return ArrType(
            axes=outer_type.axes,
            dtype=el_dtype,
            ragged=outer_type.ragged,
        )

    base_ord = stmt.order or (match_idx,)
    extra_temps: list[tuple[str, Any]] = []
    sub_stmts: list[Stmt] = []
    ord_counter = 0

    def _next_ord() -> tuple[int, ...]:
        nonlocal ord_counter
        o = (*base_ord, ord_counter)
        ord_counter += 1
        return o

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    def _alloc_outer(stem: str, el_dtype: Any) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, _outer_arr_type(el_dtype)))
        return nm, _make_sub(nm, outer_sub), Access(nm, outer_indices)

    def _alloc_vec(stem: str, el_dtype: Any) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, _vec_arr_type(el_dtype)))
        return nm, _make_sub(nm, vec_sub), Access(nm, vec_indices)

    # Helper to clone loop_dom with fresh reduction inames for each sequential pass
    # (prevents Loopy loop-nesting CycleError when outer statements sit between passes).
    from loopty.ir.term import Binder

    extra_binders: list[Binder] = []

    def _fresh_loop_pass(
        tag: str,
    ) -> tuple[tuple[str, ...], Any, Any, dict[str, str]]:
        renamed_dom = loop_dom
        rename_map: dict[str, str] = {}
        new_red: list[str] = []
        for r_iname in red.inames:
            fresh = _fresh_name(used, f"{r_iname}_{tag}")
            used.add(fresh)
            pos = find_dim_by_name(renamed_dom, isl.dim_type.set, r_iname)
            renamed_dom = renamed_dom.set_dim_name(isl.dim_type.set, pos, fresh)
            rename_map[r_iname] = fresh
            new_red.append(fresh)
            extra_binders.append(Binder(name=fresh, binder=fresh, where=stmt.where))
        pass_inames = (*stmt.inames, *new_red)
        if stmt.inames:
            pass_vec_indices = (*outer_indices, *(Var(r) for r in new_red))
        else:
            pass_vec_indices = tuple(Var(r) for r in new_red)
        pass_vec_sub: Any = (
            pass_vec_indices[0] if len(pass_vec_indices) == 1 else pass_vec_indices
        )
        return pass_inames, renamed_dom, (pass_vec_indices, pass_vec_sub), rename_map

    def _subst_vars(expr: Any, rename_map: Mapping[str, str]) -> Any:
        import pymbolic.primitives as prim

        def _sub_v(node: Any) -> Any:
            if isinstance(node, prim.Variable) and node.name in rename_map:
                return Var(rename_map[node.name])
            return node

        return _walk_bottom_up(expr, _sub_v)

    # Step 1: Compute power-of-two scaling exponents Ea, Eb = 2^ceil(log2(max|a|))
    _, max_a_ref, max_a_acc = _alloc_outer("_oz_maxa", dtype)
    _, max_b_ref, max_b_acc = _alloc_outer("_oz_maxb", dtype)
    _, ea_ref, ea_acc = _alloc_outer("_oz_ea", dtype)
    _, eb_ref, eb_acc = _alloc_outer("_oz_eb", dtype)
    ra_nm, _, _ = _alloc_vec("_oz_ra", dtype)
    rb_nm, _, _ = _alloc_vec("_oz_rb", dtype)

    scan_inames, scan_dom, (scan_idx, scan_sub), scan_map = _fresh_loop_pass("scan")
    ra_scan_ref, ra_scan_acc = _make_sub(ra_nm, scan_sub), Access(ra_nm, scan_idx)
    rb_scan_ref, rb_scan_acc = _make_sub(rb_nm, scan_sub), Access(rb_nm, scan_idx)

    # Initialize max_a, max_b and residual copies ra, rb
    sub_stmts.extend(
        [
            Stmt(
                id=_sid(f"{stmt.id}_oz_init_maxa"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=max_a_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_init_maxb"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=max_b_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_load_a"),
                inames=scan_inames,
                domain=scan_dom,
                assignee=ra_scan_acc,
                expr=_subst_vars(a_expr, scan_map),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_load_b"),
                inames=scan_inames,
                domain=scan_dom,
                assignee=rb_scan_acc,
                expr=_subst_vars(b_expr, scan_map),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_scan_maxa"),
                inames=scan_inames,
                domain=scan_dom,
                assignee=max_a_acc,
                expr=_kept_max(max_a_ref, _make_abs(ra_scan_ref)),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_scan_maxb"),
                inames=scan_inames,
                domain=scan_dom,
                assignee=max_b_acc,
                expr=_kept_max(max_b_ref, _make_abs(rb_scan_ref)),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            # Ea = 1.0 if max_a == 0 else exp2(ceil(log2(max_a))), NaN where it is NaN
            Stmt(
                id=_sid(f"{stmt.id}_oz_ea"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=ea_acc,
                expr=_make_where(
                    Comparison(max_a_ref, "==", zero),
                    _typed_const(1.0, dtype),
                    _make_call(
                        "exp2",
                        _make_call("ceil", _make_call("log2", max_a_ref)),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_eb"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=eb_acc,
                expr=_make_where(
                    Comparison(max_b_ref, "==", zero),
                    _typed_const(1.0, dtype),
                    _make_call(
                        "exp2",
                        _make_call("ceil", _make_call("log2", max_b_ref)),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
        ]
    )

    # Step 2: Extract S non-overlapping slices in a single (m, k) loop nest!
    # Using indexed slice arrays qa[outer..., m, k], qb[outer..., m, k] keeps IR
    # size O(1) independent of `slices` and maps directly to INT8/FP16 GEMM.
    slice_storage = np.int8 if slice_dtype == "int8" else np.float32
    slice_cast_proto = np.int8(0) if slice_dtype == "int8" else np.float32(0.0)
    acc_dtype = np.int32 if slice_dtype == "int8" else np.float32
    acc_cast_proto = np.int32(0) if slice_dtype == "int8" else np.float32(0.0)
    acc_zero = np.int32(0) if slice_dtype == "int8" else np.float32(0.0)
    out_cast_proto = np.float32(0.0) if dtype_label == "fp32" else np.float64(0.0)

    def _add_dim_to_dom(dom: Any, dim_name: str, bound: int) -> Any:
        pos = dom.dim(isl.dim_type.set)
        d_new = dom.add_dims(isl.dim_type.set, 1)
        d_new = d_new.set_dim_name(isl.dim_type.set, pos, dim_name)
        ls = isl.LocalSpace.from_space(d_new.get_space())
        c_lo = isl.Constraint.ineq_from_names(ls, {dim_name: 1})
        c_hi = isl.Constraint.ineq_from_names(ls, {dim_name: -1, 1: bound - 1})
        return d_new.add_constraint(c_lo).add_constraint(c_hi)

    def _insert_dim_to_dom(
        dom: Any, pos: int, dim_name: str, bound: int
    ) -> Any:
        d_new = dom.insert_dims(isl.dim_type.set, pos, 1)
        d_new = d_new.set_dim_name(isl.dim_type.set, pos, dim_name)
        ls = isl.LocalSpace.from_space(d_new.get_space())
        c_lo = isl.Constraint.ineq_from_names(ls, {dim_name: 1})
        c_hi = isl.Constraint.ineq_from_names(ls, {dim_name: -1, 1: bound - 1})
        return d_new.add_constraint(c_lo).add_constraint(c_hi)

    # Allocate 2D/ND slice arrays qa[outer..., S, red...], qb[outer..., S, red...]
    # and slice-dot accumulator dacc[outer..., S, S].
    if stmt.inames:
        s_vec_axes = (*outer_type.axes, slices, *red_axes)
        s_mat_axes = (*outer_type.axes, slices, slices)
    else:
        s_vec_axes = (slices, *red_axes)
        s_mat_axes = (slices, slices)

    qa_nm = _fresh_name(used, "_oz_qa")
    used.add(qa_nm)
    qb_nm = _fresh_name(used, "_oz_qb")
    used.add(qb_nm)
    dacc_nm = _fresh_name(used, "_oz_dacc")
    used.add(dacc_nm)
    extra_temps.extend(
        [
            (
                qa_nm,
                ArrType(
                    axes=s_vec_axes,
                    dtype=slice_storage,
                    ragged=tuple(False for _ in s_vec_axes),
                ),
            ),
            (
                qb_nm,
                ArrType(
                    axes=s_vec_axes,
                    dtype=slice_storage,
                    ragged=tuple(False for _ in s_vec_axes),
                ),
            ),
            (
                dacc_nm,
                ArrType(
                    axes=s_mat_axes,
                    dtype=acc_dtype,
                    ragged=tuple(False for _ in s_mat_axes),
                ),
            ),
        ]
    )

    m_sl = _fresh_name(used, "m_sl")
    used.add(m_sl)
    extra_binders.append(Binder(name=m_sl, binder=m_sl, where=stmt.where))
    sl_base_inames, sl_base_dom, (sl_idx, sl_sub), _ = _fresh_loop_pass("slice")
    n_outer = len(stmt.inames)
    # Order: (outer..., m_sl, k_slice) so outer loops share a single Loopy domain
    # and slice m=0..S-1 updates residual sequentially inside each outer iteration.
    sl_dom = _insert_dim_to_dom(sl_base_dom, n_outer, m_sl, slices)
    sl_inames = (*stmt.inames, m_sl, *sl_base_inames[n_outer:])

    m_sl_var = Var(m_sl)
    sl_red_vars = tuple(Var(r) for r in sl_base_inames[n_outer:])
    qa_sl_idx = (
        (*outer_indices, m_sl_var, *sl_red_vars)
        if stmt.inames
        else (m_sl_var, *sl_red_vars)
    )
    qa_sl_ref, qa_sl_acc = _make_sub(qa_nm, qa_sl_idx), Access(qa_nm, qa_sl_idx)
    qb_sl_ref, qb_sl_acc = _make_sub(qb_nm, qa_sl_idx), Access(qb_nm, qa_sl_idx)
    ra_sl_ref, ra_sl_acc = _make_sub(ra_nm, sl_sub), Access(ra_nm, sl_idx)
    rb_sl_ref, rb_sl_acc = _make_sub(rb_nm, sl_sub), Access(rb_nm, sl_idx)

    # Power-of-two exact slice scale:
    # factor(m) = exp2(1 - (m + 1) * beta), inv_factor(m) = exp2((m + 1) * beta - 1)
    m_sl_f = _make_call("cast", m_sl_var, out_cast_proto)
    beta_c = _typed_const(float(beta), dtype)
    one_c = _typed_const(1.0, dtype)
    shift_pos = _make_sub_expr(_make_mul(_make_add(m_sl_f, one_c), beta_c), one_c)
    factor_m_expr = _make_call("exp2", _make_neg(shift_pos))
    inv_factor_m_expr = _make_call("exp2", shift_pos)

    qa_f = _make_call("rint", _make_mul(Quotient(ra_sl_ref, ea_ref), inv_factor_m_expr))
    qb_f = _make_call("rint", _make_mul(Quotient(rb_sl_ref, eb_ref), inv_factor_m_expr))
    sub_stmts.extend(
        [
            Stmt(
                id=_sid(f"{stmt.id}_oz_qa"),
                inames=sl_inames,
                domain=sl_dom,
                assignee=qa_sl_acc,
                expr=_make_call("cast", qa_f, slice_cast_proto),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_ra"),
                inames=sl_inames,
                domain=sl_dom,
                assignee=ra_sl_acc,
                expr=_make_sub_expr(
                    ra_sl_ref,
                    _make_mul(
                        _make_call("cast", qa_sl_ref, out_cast_proto),
                        _make_mul(ea_ref, factor_m_expr),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_qb"),
                inames=sl_inames,
                domain=sl_dom,
                assignee=qb_sl_acc,
                expr=_make_call("cast", qb_f, slice_cast_proto),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_rb"),
                inames=sl_inames,
                domain=sl_dom,
                assignee=rb_sl_acc,
                expr=_make_sub_expr(
                    rb_sl_ref,
                    _make_mul(
                        _make_call("cast", qb_sl_ref, out_cast_proto),
                        _make_mul(eb_ref, factor_m_expr),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
        ]
    )

    # Step 3: Exact low-precision slice dot matrix D[m, p] = sum_k qa[m, k] * qb[p, k]
    m_z, p_z = _fresh_name(used, "m_z"), _fresh_name(used, "p_z")
    used.update((m_z, p_z))
    m_d, p_d = _fresh_name(used, "m_d"), _fresh_name(used, "p_d")
    used.update((m_d, p_d))
    m_r, p_r = _fresh_name(used, "m_r"), _fresh_name(used, "p_r")
    used.update((m_r, p_r))
    for bnm in (m_z, p_z, m_d, p_d, m_r, p_r):
        extra_binders.append(Binder(name=bnm, binder=bnm, where=stmt.where))

    zero_dom = _add_dim_to_dom(_add_dim_to_dom(stmt.domain, m_z, slices), p_z, slices)
    zero_inames = (*stmt.inames, m_z, p_z)
    dacc_z_idx = (
        (*outer_indices, Var(m_z), Var(p_z)) if stmt.inames else (Var(m_z), Var(p_z))
    )

    dot_base_inames, dot_base_dom, _, _ = _fresh_loop_pass("dot")
    dot_dom = _insert_dim_to_dom(
        _insert_dim_to_dom(dot_base_dom, n_outer, p_d, slices), n_outer, m_d, slices
    )
    dot_inames = (*stmt.inames, m_d, p_d, *dot_base_inames[n_outer:])
    dot_red_vars = tuple(Var(r) for r in dot_base_inames[len(stmt.inames) :])
    qa_d_idx = (
        (*outer_indices, Var(m_d), *dot_red_vars)
        if stmt.inames
        else (Var(m_d), *dot_red_vars)
    )
    qb_d_idx = (
        (*outer_indices, Var(p_d), *dot_red_vars)
        if stmt.inames
        else (Var(p_d), *dot_red_vars)
    )
    dacc_d_idx = (
        (*outer_indices, Var(m_d), Var(p_d)) if stmt.inames else (Var(m_d), Var(p_d))
    )

    # Step 4: Reconstruct from smallest scale (m=S-1, p=S-1) to largest (0, 0)
    rec_dom = _add_dim_to_dom(_add_dim_to_dom(stmt.domain, m_r, slices), p_r, slices)
    if truncate_triangular:
        ls_z = isl.LocalSpace.from_space(zero_dom.get_space())
        zero_dom = zero_dom.add_constraint(
            isl.Constraint.ineq_from_names(ls_z, {m_z: -1, p_z: -1, 1: slices - 1})
        )
        ls_d = isl.LocalSpace.from_space(dot_dom.get_space())
        dot_dom = dot_dom.add_constraint(
            isl.Constraint.ineq_from_names(ls_d, {m_d: -1, p_d: -1, 1: slices - 1})
        )
        ls_r = isl.LocalSpace.from_space(rec_dom.get_space())
        rec_dom = rec_dom.add_constraint(
            isl.Constraint.ineq_from_names(ls_r, {m_r: 1, p_r: 1, 1: -(slices - 1)})
        )
    rec_inames = (*stmt.inames, m_r, p_r)
    m_rev = _make_sub_expr(slices - 1, Var(m_r))
    p_rev = _make_sub_expr(slices - 1, Var(p_r))
    dacc_r_idx = (*outer_indices, m_rev, p_rev) if stmt.inames else (m_rev, p_rev)

    m_rev_f = _make_call("cast", m_rev, out_cast_proto)
    p_rev_f = _make_call("cast", p_rev, out_cast_proto)
    two_c = _typed_const(2.0, dtype)
    # scale(m, p) = exp2(2 - (m + p + 2) * beta)
    scale_mp_expr = _make_call(
        "exp2",
        _make_sub_expr(
            two_c,
            _make_mul(_make_add(_make_add(m_rev_f, p_rev_f), two_c), beta_c),
        ),
    )

    _, total_ref, total_acc = _alloc_outer("_oz_total", dtype)
    sub_stmts.extend(
        [
            Stmt(
                id=_sid(f"{stmt.id}_oz_zero_dacc"),
                inames=zero_inames,
                domain=zero_dom,
                assignee=Access(dacc_nm, dacc_z_idx),
                expr=acc_zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_dot"),
                inames=dot_inames,
                domain=dot_dom,
                assignee=Access(dacc_nm, dacc_d_idx),
                expr=_make_add(
                    _make_sub(dacc_nm, dacc_d_idx),
                    _make_mul(
                        _make_call("cast", _make_sub(qa_nm, qa_d_idx), acc_cast_proto),
                        _make_call("cast", _make_sub(qb_nm, qb_d_idx), acc_cast_proto),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_init_total"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=total_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_accum"),
                inames=rec_inames,
                domain=rec_dom,
                assignee=total_acc,
                expr=_make_add(
                    total_ref,
                    _make_mul(
                        _make_call(
                            "cast", _make_sub(dacc_nm, dacc_r_idx), out_cast_proto
                        ),
                        _make_mul(_make_mul(ea_ref, eb_ref), scale_mp_expr),
                    ),
                ),
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_oz_out"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=stmt.assignee,
                expr=total_ref,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=_next_ord(),
            ),
        ]
    )

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_ozaki_{slice_dtype}_s{slices}",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
        extra_binders=extra_binders,
    )
    longest = 524287 if slice_dtype == "int8" else 1024
    new_term = _at_most(new_term, red_axes, longest, stmt.where)
    n_pairs = (
        slices * (slices + 1) // 2 if truncate_triangular else slices * slices
    )
    covered_bits = slices * beta
    # With E the power of two above the largest entry, E <= 2 max: slice p is at
    # most E * 2**(-beta*p), and what is left after S slices E * 2**(-beta*S).
    # That leaves 2 E_a E_b * 2**(-beta*S) for each term, and the pairs p + q >= S
    # another S - 1 of them. The sum of the pairs, smallest first, rounds by less
    # than 1.25 u for each E_a E_b.
    cut = (slices + 3) if truncate_triangular else 3
    bound = 4.0 * (cut * 2.0 ** (-covered_bits) + 1.25 * u)
    bound_per = "length * max|a| * max|b| of the sum"
    higham = {
        "slices": slices,
        "slice_dtype": slice_dtype,
        "bits_per_slice": beta,
        "bits_below_largest_entry": covered_bits,
        "truncate_triangular": bool(truncate_triangular),
        "slice_products_computed": n_pairs,
        "longest_sum": longest,
        "inv_step": inv_step,
        "dtype": dtype_label,
        "bound_per": bound_per,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"ozaki_slice(slices={slices},{slice_dtype})",
        tier="bounded_approx",
        max_error_bound=bound,
        higham_report=higham,
        statement=(
            f"ozaki_slice split {stmt.id} ({stmt.assignee.array}) into {slices} "
            f"non-overlapping {slice_dtype} slices ({beta} bits/slice = "
            f"{covered_bits} bits, "
            f"{n_pairs} low-precision dot products)"
        ),
        claims=(
            _rounding_bound(
                f"ozaki_slice(slices={slices},{slice_dtype})",
                new_term,
                f"the error is at most {bound:.2e} * {bound_per}",
                "worked out by hand, and not the bound of Ozaki, Ogita, Oishi and Rump "
                "(2012), whose slices are others",
                ("nothing over- or underflows", _AS_WRITTEN),
            ),
        ),
        provenance={
            "slices": slices,
            "slice_dtype": slice_dtype,
            "bits_per_slice": beta,
            "covered_bits": covered_bits,
            "truncate_triangular": bool(truncate_triangular),
            "slice_products_computed": n_pairs,
        },
    )
