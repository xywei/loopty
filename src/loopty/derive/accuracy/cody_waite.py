"""Cody-Waite range reduction and double-double accumulator promotion."""

from __future__ import annotations

import decimal
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .types import (
    DerivationError,
    DerivedResult,
    _all_term_names,
    _dtype_info,
    _find_reduction_in_expr,
    _fresh_name,
    _is_call,
    _make_add,
    _make_call,
    _make_mul,
    _make_neg,
    _make_sub,
    _make_sub_expr,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _split_dot_factors,
    _split_product_factors,
    _split_signed_sum_terms,
    _typed_const,
    _verify_and_wrap,
)

# ---------------------------------------------------------------------------
# 4. Range Reduction & Emulated Extended Precision
# ---------------------------------------------------------------------------


_HIGH_PRECISION_PERIODS: Mapping[str, str] = {
    "pi_over_2": (
        "1.57079632679489661923132169163975144209858469968755"
        "2910487472296153908203143104499314017412671058534"
    ),
    "pi": (
        "3.14159265358979323846264338327950288419716939937510"
        "5820974944592307816406286208998628034825342117068"
    ),
    "two_pi": (
        "6.28318530717958647692528676655900576839433879875021"
        "1641949889184615632812572417997256069650684234136"
    ),
    "ln2": (
        "0.69314718055994530941723212145817656807550013436025"
        "52541206800094933936219696947156058633269964186875"
    ),
}


def _split_period_fma(
    period: str | float, parts: int, dtype: Any = None
) -> tuple[float, tuple[float, ...], float]:
    """Split ``period`` into ``parts`` numbers of ``dtype``, each next to the rest."""
    from loopty.ir.contract import native_storage

    kind = np.dtype(native_storage(dtype) or np.float64)
    nearest = kind.type if kind.kind == "f" else np.float64
    if parts not in (2, 3):
        raise DerivationError(f"cody_waite parts must be 2 or 3, got {parts}")
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        if isinstance(period, str):
            if period not in _HIGH_PRECISION_PERIODS:
                raise DerivationError(
                    f"unknown period {period!r}; expected one of "
                    f"{sorted(_HIGH_PRECISION_PERIODS)} or a positive float"
                )
            p_dec = decimal.Decimal(_HIGH_PRECISION_PERIODS[period])
        else:
            p_f = float(period)
            if not math.isfinite(p_f) or p_f <= 0.0:
                raise DerivationError(f"period must be finite and > 0, got {period!r}")
            p_dec = decimal.Decimal.from_float(p_f)

        chunks: list[float] = []
        rem = p_dec
        for _ in range(parts):
            c_i = float(nearest(float(rem)))
            chunks.append(c_i)
            rem = rem - decimal.Decimal.from_float(c_i)
        tail_err = abs(float(rem))
        inv_p = float(decimal.Decimal(1) / p_dec)
    return inv_p, tuple(chunks), tail_err


def cody_waite(
    kernel: Any,
    target: Any = None,
    *,
    period: str | float = "pi_over_2",
    parts: int = 3,
) -> DerivedResult:
    """FMA-extended Cody-Waite range reduction splitting ``period`` into exact parts.

    Replaces naive ``x - rint(x / P) * P`` (or a direct range-reduction
    assignment ``out[i] = x[i]`` / ``out[i] = x[i] - floor(...) * P``) on
    ``target`` with chained FMA reductions:

    ``k = rint(x * (1/P))``
    ``r1 = fma(-k, C1, x)``
    ``r2 = fma(-k, C2, r1)``
    ``r3 = fma(-k, C3, r2)``  (when ``parts == 3``)

    The parts are numbers of the type of the result, and their sum is off from the
    period by ``constant_truncation_error`` for each ``k``. There is no
    ``max_error_bound``: the theorem for a first step without rounding (Boldo, Daumas
    and Li 2009, theorem 5) asks for a ``C1`` of two bits less than the format, and this
    one has all of them.
    """
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    for idx, stmt in enumerate(term.stmts):
        if _matches_target(stmt, target_name):
            match_idx = idx
            break
    if match_idx is None:
        raise DerivationError(f"cody_waite: no statement matched target={target!r}")

    stmt = term.stmts[match_idx]
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    inv_p, chunks, tail_err = _split_period_fma(period, parts, dtype)

    # Extract the argument x to reduce:
    # If stmt.expr is `x - rint(x / P) * P` or `x - floor(x / P) * P`, extract x;
    # otherwise reduce stmt.expr directly.
    from loopty.ir.expr import ADD_TYPES

    x_expr = stmt.expr
    if isinstance(stmt.expr, ADD_TYPES):
        signed = _split_signed_sum_terms(stmt.expr)
        if len(signed) == 2:
            (s0, t0), (s1, t1) = signed
            if (
                s0 == 1
                and s1 == -1
                and any(
                    _is_call(f, "rint", "floor") for f in _split_product_factors(t1)
                )
            ):
                x_expr = t0
            elif (
                s1 == 1
                and s0 == -1
                and any(
                    _is_call(f, "rint", "floor") for f in _split_product_factors(t0)
                )
            ):
                x_expr = t1

    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    extra_temps: list[tuple[str, Any]] = []
    sub_stmts: list[Stmt] = []

    x_nm, x_ref, x_acc = _alloc("_cw_x")
    k_nm, k_ref, k_acc = _alloc("_cw_k")
    extra_temps.extend([(x_nm, temp_arr_type), (k_nm, temp_arr_type)])

    sub_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_cw_x"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=x_acc,
            expr=x_expr,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 0),
        )
    )
    sub_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_cw_k"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=k_acc,
            expr=_make_call("rint", _make_mul(x_ref, _typed_const(inv_p, dtype))),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 1),
        )
    )

    prev_ref = x_ref
    for part_idx, chunk in enumerate(chunks):
        is_last = part_idx == len(chunks) - 1
        expr_part = _make_call(
            "fma", _make_neg(k_ref), _typed_const(chunk, dtype), prev_ref
        )
        if is_last:
            sub_stmts.append(
                Stmt(
                    id=_sid(f"{stmt.id}_cw_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=expr_part,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2 + part_idx),
                )
            )
        else:
            r_nm, r_ref, r_acc = _alloc(f"_cw_r{part_idx + 1}")
            extra_temps.append((r_nm, temp_arr_type))
            sub_stmts.append(
                Stmt(
                    id=_sid(f"{stmt.id}_cw_r{part_idx + 1}"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=r_acc,
                    expr=expr_part,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2 + part_idx),
                )
            )
            prev_ref = r_ref

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_cody_waite",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    effective_bits = round(-math.log2(u)) * parts
    higham = {
        "period": period,
        "parts": parts,
        "chunks": chunks,
        "inv_period": inv_p,
        "constant_truncation_error": tail_err,
        "effective_period_bits": effective_bits,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"cody_waite({period},parts={parts})",
        tier="accuracy_rescue",
        max_error_bound=None,
        higham_report=higham,
        statement=(
            f"cody_waite({period!r}, parts={parts}) splits period into {parts} "
            f"FMA-chained chunks, about {effective_bits} bits of it, and states no "
            "bound of the error"
        ),
        provenance={"period": str(period), "parts": parts, "chunks": list(chunks)},
    )


def double_double(
    kernel: Any,
    accumulators: str | Sequence[str] | None = None,
) -> DerivedResult:
    """Promote chosen scalar/reduction accumulators to ``(hi, lo)`` double-double pairs.

    Uses exact Knuth ``TwoSum`` + FMA ``TwoProd`` + Dekker renormalization, so that a
    sum runs with about 106 bits in FP64 (48 in FP32), and the output is rounded once
    more.

    There is no ``max_error_bound``. One addition of two pairs of the same sign is
    within ``3 * u**2`` (Boldo, Jeannerod, Melquiond and Muller 2023, algorithm 12). Two
    pairs of opposite signs may cancel, and then nothing relative to the result holds.
    """
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    used = _all_term_names(term)

    if accumulators is None:
        selected: set[str] | None = None
    elif isinstance(accumulators, str):
        selected = {accumulators}
    else:
        selected = {_resolve_target_name(a) or str(a) for a in accumulators}

    extra_temps: list[tuple[str, Any]] = []
    all_stmts: list[Stmt] = []
    promoted: list[str] = []
    dtype_label = "fp64"
    u = 2.0**-53

    for idx, stmt in enumerate(term.stmts):
        red = _find_reduction_in_expr(stmt.expr, op="sum")
        if red is None or (
            selected is not None
            and stmt.assignee.array not in selected
            and stmt.id not in selected
        ):
            all_stmts.append(stmt)
            continue

        promoted.append(stmt.assignee.array)
        out_typ = term.array_types[stmt.assignee.array]
        dtype = red.dtype if red.dtype is not None else out_typ.dtype
        u, dtype_label, zero = _dtype_info(dtype)
        temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
        loop_inames = (*stmt.inames, *red.inames)
        loop_dom = red.domain
        base_ord = stmt.order or (idx,)

        def _alloc(stem: str) -> tuple[str, Any, Access]:
            nm = _fresh_name(used, stem)
            used.add(nm)
            return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

        def _sid(stem: str) -> str:
            nm = _fresh_name(used, stem)
            used.add(nm)
            return nm

        hi_nm, hi_ref, hi_acc = _alloc("_dd_hi")
        lo_nm, lo_ref, lo_acc = _alloc("_dd_lo")
        xhi_nm, xhi_ref, xhi_acc = _alloc("_dd_xhi")
        xlo_nm, xlo_ref, xlo_acc = _alloc("_dd_xlo")
        sh_nm, sh_ref, sh_acc = _alloc("_dd_shi")
        v_nm, v_ref, v_acc = _alloc("_dd_v")
        sl_nm, sl_ref, sl_acc = _alloc("_dd_slo")
        nh_nm, nh_ref, nh_acc = _alloc("_dd_nhi")
        local_temps = [hi_nm, lo_nm, xhi_nm, xlo_nm, sh_nm, v_nm, sl_nm, nh_nm]

        pair = _split_dot_factors(red.body)
        step_stmts: list[Stmt] = [
            Stmt(
                id=_sid(f"{stmt.id}_dd_init_hi"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=hi_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, 0),
            ),
            Stmt(
                id=_sid(f"{stmt.id}_dd_init_lo"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=lo_acc,
                expr=zero,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, 1),
            ),
        ]

        sub_ord = 0
        if pair is not None:
            a_expr, b_expr = pair
            a_nm, a_ref, a_acc = _alloc("_dd_a")
            b_nm, b_ref, b_acc = _alloc("_dd_b")
            local_temps.extend([a_nm, b_nm])
            step_stmts.extend(
                [
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_a"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=a_acc,
                        expr=a_expr,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord),
                    ),
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_b"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=b_acc,
                        expr=b_expr,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord + 1),
                    ),
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_xhi"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=xhi_acc,
                        expr=_make_mul(a_ref, b_ref),
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord + 2),
                    ),
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_xlo"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=xlo_acc,
                        expr=_make_call("fma", a_ref, b_ref, _make_neg(xhi_ref)),
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord + 3),
                    ),
                ]
            )
            sub_ord += 4
        else:
            step_stmts.extend(
                [
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_xhi"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=xhi_acc,
                        expr=red.body,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord),
                    ),
                    Stmt(
                        id=_sid(f"{stmt.id}_dd_xlo"),
                        inames=loop_inames,
                        domain=loop_dom,
                        assignee=xlo_acc,
                        expr=zero,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 2, sub_ord + 1),
                    ),
                ]
            )
            sub_ord += 2

        # Double-double accumulation: (hi, lo) += (xhi, xlo)
        # 1) TwoSum(hi, xhi) -> (sh, e)
        # 2) sl = (lo + xlo) + e
        # 3) FastTwoSum(sh, sl) -> (hi, lo)
        step_stmts.extend(
            [
                Stmt(
                    id=_sid(f"{stmt.id}_dd_shi"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=sh_acc,
                    expr=_make_add(hi_ref, xhi_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_v"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=v_acc,
                    expr=_make_sub_expr(sh_ref, hi_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 1),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_slo"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=sl_acc,
                    expr=_make_add(
                        _make_add(lo_ref, xlo_ref),
                        _make_add(
                            _make_sub_expr(hi_ref, _make_sub_expr(sh_ref, v_ref)),
                            _make_sub_expr(xhi_ref, v_ref),
                        ),
                    ),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 2),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_nhi"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=nh_acc,
                    expr=_make_add(sh_ref, sl_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 3),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_lo"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=lo_acc,
                    expr=_make_sub_expr(sl_ref, _make_sub_expr(nh_ref, sh_ref)),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 4),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_hi"),
                    inames=loop_inames,
                    domain=loop_dom,
                    assignee=hi_acc,
                    expr=nh_ref,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 2, sub_ord + 5),
                ),
                Stmt(
                    id=_sid(f"{stmt.id}_dd_out"),
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=stmt.assignee,
                    expr=_make_add(hi_ref, lo_ref),
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=(*base_ord, 3),
                ),
            ]
        )
        extra_temps.extend((nm, temp_arr_type) for nm in local_temps)
        all_stmts.extend(step_stmts)

    if not promoted:
        raise DerivationError(
            f"double_double: no reduction accumulator matched "
            f"accumulators={accumulators!r}"
        )

    dd_u = u * u
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_dd",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "promoted_accumulators": tuple(promoted),
        "base_dtype": dtype_label,
        "base_unit_roundoff": u,
        "double_double_unit_roundoff": dd_u,
        "effective_mantissa_bits": 106 if dtype_label == "fp64" else 48,
        "exact_over_reals": True,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="double_double",
        tier="accuracy_rescue",
        max_error_bound=None,
        higham_report=higham,
        statement=(
            f"double_double promoted accumulator(s) {promoted} to (hi, lo) "
            "double-double pairs, the same sum over R, and states no bound of the error"
        ),
        provenance={"promoted": promoted, "effective_u": dd_u},
    )
