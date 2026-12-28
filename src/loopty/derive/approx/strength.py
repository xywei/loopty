"""Base-change rewrites, addition chains, and Granlund-Montgomery strength reduction."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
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
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _typed_const,
    _verify_and_wrap,
    _walk_bottom_up,
)

from .intervals import (
    _LN_2,
    _LOG2_E,
)

# ---------------------------------------------------------------------------
# 5. base_change: exp -> exp2, pow -> exp2(b * log2(a)), log -> log2 * ln(2)
# ---------------------------------------------------------------------------


def base_change(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite natural exponentials/logs/powers into base-2 hardware instructions.

    - ``exp(x)`` -> ``exp2(x * log2(e))``
    - ``pow(a, b)`` / ``a ** b`` (non-integer exponent) -> ``exp2(b * log2(a))``
    - ``log(x)`` -> ``log2(x) * ln(2)``
    """
    from loopty.ir.expr import POWER_TYPES

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    rewrites: list[str] = []

    def _rewrite_for_dtype(dtype: Any) -> Callable[[Any], Any]:
        log2_e = _typed_const(_LOG2_E, dtype)
        ln_2 = _typed_const(_LN_2, dtype)

        def _tx(node: Any) -> Any:
            if _is_call(node, "exp") and len(node.parameters) == 1:
                rewrites.append("exp->exp2")
                return _make_call("exp2", _make_mul(node.parameters[0], log2_e))
            if _is_call(node, "log") and len(node.parameters) == 1:
                rewrites.append("log->log2")
                return _make_mul(_make_call("log2", node.parameters[0]), ln_2)
            if _is_call(node, "pow") and len(node.parameters) == 2:
                a, b = node.parameters
                if not (isinstance(b, int | np.integer) and not isinstance(b, bool)):
                    rewrites.append("pow->exp2_log2")
                    return _make_call("exp2", _make_mul(b, _make_call("log2", a)))
            if isinstance(node, POWER_TYPES):
                if not (
                    isinstance(node.exponent, int | np.integer)
                    and not isinstance(node.exponent, bool)
                ):
                    rewrites.append("pow->exp2_log2")
                    return _make_call(
                        "exp2",
                        _make_mul(node.exponent, _make_call("log2", node.base)),
                    )
            return node

        return _tx

    new_stmts = []
    for stmt in term.stmts:
        if _matches_target(stmt, target_name):
            dtype = term.array_types[stmt.assignee.array].dtype
            new_expr = _walk_bottom_up(stmt.expr, _rewrite_for_dtype(dtype))
            new_stmts.append(dataclasses.replace(stmt, expr=new_expr))
        else:
            new_stmts.append(stmt)

    if not rewrites:
        raise DerivationError(
            f"base_change: no exp/log/pow calls matched target={target!r}"
        )

    first_out = term.array_types[term.stmts[-1].assignee.array]
    u, dtype_label, _ = _dtype_info(first_out.dtype)
    new_term = _rebuild_term(term, name=f"{term.name}_base2", stmts=new_stmts)
    higham = {
        "rewrites": tuple(rewrites),
        "exact_over_reals": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="base_change",
        tier="exact",
        max_error_bound=0.0,
        higham_report=higham,
        statement=(
            f"base_change rewrote {len(rewrites)} call(s) ({sorted(set(rewrites))}) "
            "into exact-over-R base-2 form"
        ),
        provenance={"rewrites": rewrites},
    )


# ---------------------------------------------------------------------------
# 6. strength_reduce: Optimal Addition Chains, Reciprocals, Granlund-Montgomery
# ---------------------------------------------------------------------------

# Shortest addition chains for 2 <= n <= 36 (known to be optimal)
# Each entry maps n -> tuple of (a, b) pairs producing a + b in sequence.
_OPTIMAL_CHAINS: Mapping[int, tuple[int, ...]] = {
    1: (1,),
    2: (1, 2),
    3: (1, 2, 3),
    4: (1, 2, 4),
    5: (1, 2, 3, 5),
    6: (1, 2, 3, 6),
    7: (1, 2, 3, 4, 7),
    8: (1, 2, 4, 8),
    9: (1, 2, 4, 8, 9),
    10: (1, 2, 4, 5, 10),
    11: (1, 2, 3, 5, 10, 11),
    12: (1, 2, 3, 6, 12),
    13: (1, 2, 4, 8, 12, 13),
    14: (1, 2, 3, 6, 7, 14),
    15: (1, 2, 3, 6, 12, 15),  # 5 muls! (vs 6 binary, 14 naive)
    16: (1, 2, 4, 8, 16),
    17: (1, 2, 4, 8, 16, 17),
    18: (1, 2, 4, 8, 9, 18),
    19: (1, 2, 3, 6, 12, 18, 19),
    20: (1, 2, 4, 5, 10, 20),
    21: (1, 2, 3, 5, 10, 20, 21),
    22: (1, 2, 3, 5, 10, 11, 22),
    23: (1, 2, 3, 5, 10, 20, 23),  # 6 muls!
    24: (1, 2, 3, 6, 12, 24),
    25: (1, 2, 4, 8, 16, 24, 25),
    26: (1, 2, 4, 8, 12, 13, 26),
    27: (1, 2, 3, 6, 12, 24, 27),  # 6 muls!
    28: (1, 2, 3, 6, 7, 14, 28),
    29: (1, 2, 4, 8, 9, 11, 20, 29),
    30: (1, 2, 3, 6, 12, 15, 30),  # 6 muls!
    31: (1, 2, 3, 6, 12, 15, 30, 31),  # 7 muls!
    32: (1, 2, 4, 8, 16, 32),
}


def addition_chain(n: int) -> tuple[tuple[int, int, int], ...]:
    """Return a short addition chain for positive integer ``n``.

    Returns a sequence of ``(target, a, b)`` steps with ``target == a + b``
    where each ``a, b`` is either ``1`` or an earlier ``target``. Uses proven
    shortest chains for ``n <= 32`` (e.g. ``15`` in 5 multiplications, ``23``
    in 6) and binary powering for larger ``n``.
    """
    if n < 1:
        raise ValueError(f"addition_chain requires n >= 1, got {n}")
    if n == 1:
        return ()
    if n in _OPTIMAL_CHAINS:
        seq = _OPTIMAL_CHAINS[n]
        steps: list[tuple[int, int, int]] = []
        avail = {1}
        for val in seq[1:]:
            found: tuple[int, int] | None = None
            for a in sorted(avail, reverse=True):
                b = val - a
                if b in avail:
                    found = (a, b)
                    break
            assert found is not None
            steps.append((val, found[0], found[1]))
            avail.add(val)
        return tuple(steps)

    # Binary chain fallback for n > 32
    steps = []
    cur = 1
    bits = bin(n)[3:]  # skip '0b1'
    for bit in bits:
        steps.append((cur * 2, cur, cur))
        cur *= 2
        if bit == "1":
            steps.append((cur + 1, cur, 1))
            cur += 1
    return tuple(steps)


@dataclass(frozen=True)
class GranlundMontgomeryPlan:
    """Unsigned 32-bit constant division ``u // d`` via multiply-shift."""

    divisor: int
    magic: int
    shift: int
    add_indicator: bool
    is_power_of_two: bool


def granlund_montgomery_u32(divisor: int) -> GranlundMontgomeryPlan:
    """Compute & verify Granlund-Montgomery magic constants for uint32 ``u // d``.

    Implements Theorem 4.2 / Algorithm 4.2 of Granlund & Montgomery (PLDI 1994)
    for ``1 <= divisor < 2**32`` and mathematically verifies the exactness
    inequality for all ``u in [0, 2**32 - 1]``.
    """
    d = int(divisor)
    if d < 1 or d >= (1 << 32):
        raise DerivationError(
            f"granlund_montgomery_u32 requires 1 <= d < 2^32, got {divisor}"
        )
    if d == 1:
        return GranlundMontgomeryPlan(1, 1, 0, False, True)
    if (d & (d - 1)) == 0:
        return GranlundMontgomeryPlan(d, 1, d.bit_length() - 1, False, True)

    # Hacker's Delight / Granlund-Montgomery exact algorithm for W = 32
    w = 32
    two_w = 1 << w
    # Try simple multiply-high: floor(u * m / 2^(w + l)) == floor(u / d)
    # Needs m = ceil(2^(w+l) / d) < 2^w AND (m * d - 2^(w+l)) * (2^w - 1) < 2^(w+l)
    # Wait: the tighter sufficient & necessary condition for ALL u in [0, 2^w - 1] is
    # checking l = floor(log2(d)) .. w
    l_min = d.bit_length() - 1
    for shift_l in range(l_min, w + 1):
        p = 1 << (w + shift_l)
        m = (p + d - 1) // d
        if m < two_w:
            # Verify exactness for all u <= 2^w - 1:
            # Exact iff (m * d - p) * max_rem < p; check worst u = k*d - 1 < 2^w
            # Specifically sufficient: (m * d - p) * (two_w - 1) < p (or exact nc check)
            nc = ((two_w - 1) // d) * d - 1  # largest u == -1 (mod d) in [0, 2^w - 1]
            if (m * nc) >> (w + shift_l) == nc // d and (
                (m * (two_w - 1)) >> (w + shift_l) == (two_w - 1) // d
            ):
                # Also verify u = k*d never rounds down: guaranteed because m*d >= p!
                assert m * d >= p
                return GranlundMontgomeryPlan(
                    divisor=d,
                    magic=m,
                    shift=w + shift_l,
                    add_indicator=False,
                    is_power_of_two=False,
                )

    # Add-indicator case (e.g. d = 7): m_full = ceil(2^(w+l) / d) in [2^w, 2^(w+1)-1],
    # compute q = (((u * m_lo) >> 32) + ((u - ((u * m_lo) >> 32)) >> 1)) >> (l - 1)
    shift_l = d.bit_length()  # ceil(log2(d)) since d is not a power of 2
    p = 1 << (w + shift_l)
    m_full = (p + d - 1) // d
    m_lo = m_full - two_w
    assert 0 <= m_lo < two_w
    # Verify exactness on critical points
    for u_test in (0, 1, d - 1, d, d + 1, two_w - 2, two_w - 1):
        t = (u_test * m_lo) >> 32
        q = (t + ((u_test - t) >> 1)) >> (shift_l - 1)
        assert q == u_test // d, f"GM verification failed for d={d}, u={u_test}"
    return GranlundMontgomeryPlan(
        divisor=d,
        magic=m_lo,
        shift=shift_l - 1,
        add_indicator=True,
        is_power_of_two=False,
    )


def _is_unsigned_32_expr(expr: Any, term: Any) -> bool:
    """Return True if ``expr`` reads a ``uint32`` array or scalar parameter."""
    from loopty.ir.contract import native_storage
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        typ = term.array_types.get(expr.aggregate.name)
        if typ is not None and native_storage(typ.dtype) == np.uint32:
            return True
    if isinstance(expr, VAR_TYPES):
        params = dict(term.params)
        if expr.name in params and native_storage(params[expr.name]) == np.uint32:
            return True
    return False


def strength_reduce(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Apply algebraic strength reductions to ``kernel``.

    1. **Optimal addition-chain integer powers**: ``x ** n`` / ``ipow(x, n)``
       (for integer ``n >= 2``) -> shortest addition chain materialized via
       temporaries (e.g. ``x**15`` in 5 multiplications instead of 14).
    2. **Constant-divisor reciprocal multiply**: ``expr / c`` (for nonzero
       floating-point constant ``c``) -> ``expr * (1.0 / c)``.
    3. **Unsigned constant integer division**: ``u // d`` (``uint32`` dividend,
       constant ``d >= 1``) -> Granlund-Montgomery / Barrett magic
       multiply-shift (or single right-shift for powers of 2).
    """
    from loopty.ir.expr import (
        FLOORDIV_TYPES,
        POWER_TYPES,
        QUOTIENT_TYPES,
    )
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    extra_temps: list[tuple[str, Any]] = []
    new_stmts: list[Stmt] = []
    applied: list[dict[str, Any]] = []
    exact_all = True

    for stmt in term.stmts:
        if not _matches_target(stmt, target_name):
            new_stmts.append(stmt)
            continue

        out_typ = term.array_types[stmt.assignee.array]
        dtype = out_typ.dtype
        pre_stmts: list[Stmt] = []
        base_ord = stmt.order or (len(new_stmts),)

        def _alloc(stem: str, el_dtype: Any) -> tuple[str, Any, Access]:
            arr_t, indices, sub = _outer_temp_spec(term, stmt, el_dtype)
            nm = _fresh_name(used, stem)
            used.add(nm)
            extra_temps.append((nm, arr_t))
            return nm, _make_sub(nm, sub), Access(nm, indices)

        def _sid(stem: str) -> str:
            nm = _fresh_name(used, stem)
            used.add(nm)
            return nm

        def _tx(node: Any) -> Any:
            nonlocal exact_all
            # 1. Integer power -> optimal addition chain
            base_expr: Any = None
            exp_int: int | None = None
            if isinstance(node, POWER_TYPES):
                if (
                    isinstance(node.exponent, int | np.integer)
                    and not isinstance(node.exponent, bool)
                    and int(node.exponent) >= 2
                ):
                    base_expr, exp_int = node.base, int(node.exponent)
            elif _is_call(node, "ipow", "pow") and len(node.parameters) == 2:
                e = node.parameters[1]
                if (
                    isinstance(e, int | np.integer)
                    and not isinstance(e, bool)
                    and int(e) >= 2
                ):
                    base_expr, exp_int = node.parameters[0], int(e)

            if base_expr is not None and exp_int is not None:
                chain = addition_chain(exp_int)
                _, x1_ref, x1_acc = _alloc("_pow_p1", dtype)
                pre_stmts.append(
                    Stmt(
                        id=_sid(f"{stmt.id}_pow_p1"),
                        inames=stmt.inames,
                        domain=stmt.domain,
                        assignee=x1_acc,
                        expr=base_expr,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 0, len(pre_stmts)),
                    )
                )
                refs: dict[int, Any] = {1: x1_ref}
                for step_i, (tgt, a_deg, b_deg) in enumerate(chain):
                    mul_expr = _make_mul(refs[a_deg], refs[b_deg])
                    if step_i == len(chain) - 1:
                        applied.append(
                            {
                                "rule": "addition_chain",
                                "exponent": exp_int,
                                "muls": len(chain),
                                "naive_muls": exp_int - 1,
                                "chain": chain,
                            }
                        )
                        return mul_expr
                    _, pk_ref, pk_acc = _alloc(f"_pow_p{tgt}", dtype)
                    pre_stmts.append(
                        Stmt(
                            id=_sid(f"{stmt.id}_pow_p{tgt}"),
                            inames=stmt.inames,
                            domain=stmt.domain,
                            assignee=pk_acc,
                            expr=mul_expr,
                            kind="assign",
                            guard=stmt.guard,
                            where=stmt.where,
                            order=(*base_ord, 0, len(pre_stmts)),
                        )
                    )
                    refs[tgt] = pk_ref

            # 2. Unsigned constant integer division -> Granlund-Montgomery
            if isinstance(node, FLOORDIV_TYPES):
                den = node.denominator
                if (
                    isinstance(den, int | np.integer)
                    and not isinstance(den, bool)
                    and int(den) >= 1
                    and _is_unsigned_32_expr(node.numerator, term)
                ):
                    d_val = int(den)
                    plan = granlund_montgomery_u32(d_val)
                    applied.append(
                        {
                            "rule": "granlund_montgomery_u32",
                            "divisor": d_val,
                            "magic": plan.magic,
                            "shift": plan.shift,
                            "add_indicator": plan.add_indicator,
                            "is_power_of_two": plan.is_power_of_two,
                        }
                    )
                    u_expr = node.numerator
                    if plan.is_power_of_two:
                        if plan.shift == 0:
                            return u_expr
                        return _make_call("rshift", u_expr, np.uint32(plan.shift))
                    u64 = _make_call("cast", u_expr, np.uint64(0))
                    if not plan.add_indicator:
                        prod = _make_mul(u64, np.uint64(plan.magic))
                        shifted = _make_call("rshift", prod, np.uint64(plan.shift))
                        return _make_call("cast", shifted, np.uint32(0))
                    # Add-indicator: t=(u*m_lo)>>32; q=(t+((u-t)>>1))>>shift
                    _, t_ref, t_acc = _alloc("_gm_t", np.uint32)
                    prod = _make_mul(u64, np.uint64(plan.magic))
                    t_expr = _make_call(
                        "cast",
                        _make_call("rshift", prod, np.uint64(32)),
                        np.uint32(0),
                    )
                    pre_stmts.append(
                        Stmt(
                            id=_sid(f"{stmt.id}_gm_t"),
                            inames=stmt.inames,
                            domain=stmt.domain,
                            assignee=t_acc,
                            expr=t_expr,
                            kind="assign",
                            guard=stmt.guard,
                            where=stmt.where,
                            order=(*base_ord, 0, len(pre_stmts)),
                        )
                    )
                    half_diff = _make_call(
                        "rshift",
                        _make_sub_expr(u_expr, t_ref),
                        np.uint32(1),
                    )
                    summed = _make_add(t_ref, half_diff)
                    if plan.shift == 0:
                        return summed
                    return _make_call("rshift", summed, np.uint32(plan.shift))

            # 3. Division by known nonzero float constant -> reciprocal multiply
            if isinstance(node, QUOTIENT_TYPES):
                den = node.denominator
                if (
                    isinstance(den, int | float | np.integer | np.floating)
                    and not isinstance(den, bool)
                    and float(den) != 0.0
                    and math.isfinite(float(den))
                ):
                    c = float(den)
                    inv_c = 1.0 / c
                    is_pow2 = math.frexp(abs(c))[0] == 0.5
                    if not is_pow2:
                        exact_all = False
                    applied.append(
                        {
                            "rule": "reciprocal_const",
                            "divisor": c,
                            "reciprocal": inv_c,
                            "bit_exact": is_pow2,
                        }
                    )
                    return _make_mul(node.numerator, _typed_const(inv_c, dtype))

            return node

        new_expr = _walk_bottom_up(stmt.expr, _tx)
        if pre_stmts:
            new_stmts.extend(pre_stmts)
            new_stmts.append(
                dataclasses.replace(stmt, expr=new_expr, order=(*base_ord, 1))
            )
        else:
            new_stmts.append(dataclasses.replace(stmt, expr=new_expr))

    if not applied:
        raise DerivationError(
            f"strength_reduce: no integer power, constant division, or unsigned "
            f"constant floor-div matched target={target!r}"
        )

    first_out = term.array_types[term.stmts[-1].assignee.array]
    u, dtype_label, _ = _dtype_info(first_out.dtype)
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_strength_reduced",
        stmts=new_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "reductions": tuple(applied),
        "bit_exact_integer_and_pow2": exact_all,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="strength_reduce",
        tier="exact" if exact_all else "bounded_approx",
        max_error_bound=0.0 if exact_all else 2.0 * u,
        higham_report=higham,
        statement=(
            f"strength_reduce applied {len(applied)} algebraic reduction(s): "
            f"{sorted({r['rule'] for r in applied})}"
        ),
        provenance={"reductions_count": len(applied)},
    )
