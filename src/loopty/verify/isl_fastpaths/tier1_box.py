"""Tier 1 axis-aligned hyper-rectangle (box) interval solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .cache import FastDecision, _is_basic_isl_set
from .parser import _LinConstraint, _parse_single_set, _ParsedSet

# An affine expression in parameters only: (const, sorted ((param, coeff), ...))
_ParamExpr = tuple[int, tuple[tuple[str, int], ...]]


def _pexpr_sub(a: _ParamExpr, b: _ParamExpr) -> _ParamExpr:
    """Return ``a - b`` as a canonical ``_ParamExpr``."""
    da = dict(a[1])
    for k, v in b[1]:
        da[k] = da.get(k, 0) - v
    items = tuple(sorted((k, v) for k, v in da.items() if v != 0))
    return a[0] - b[0], items


def _pexpr_eval(expr: _ParamExpr, valuation: dict[str, int]) -> int:
    val = expr[0]
    for k, c in expr[1]:
        val += c * valuation[k]
    return val


@dataclass(frozen=True)
class _Box:
    params: tuple[str, ...]
    dims: tuple[str, ...]
    # Pure param constraints: (const, coeffs, is_eq) with coeffs over params only
    param_constraints: tuple[_LinConstraint, ...]
    # Per-dim lists of lower bounds (x_d >= expr) and upper bounds (x_d <= expr)
    lowers: tuple[tuple[_ParamExpr, ...], ...]
    uppers: tuple[tuple[_ParamExpr, ...], ...]
    trivially_empty: bool = False


def _extract_box(parsed: _ParsedSet) -> _Box | None:
    """Extract an axis-aligned box from ``parsed``, or ``None`` if not a pure box."""
    if parsed.is_false:
        return _Box(
            parsed.params,
            parsed.dims,
            (),
            tuple(() for _ in parsed.dims),
            tuple(() for _ in parsed.dims),
            trivially_empty=True,
        )
    dim_index = {name: i for i, name in enumerate(parsed.dims)}
    lowers: list[list[_ParamExpr]] = [[] for _ in parsed.dims]
    uppers: list[list[_ParamExpr]] = [[] for _ in parsed.dims]
    param_cs: list[_LinConstraint] = []

    for c in parsed.constraints:
        # Fast scan: reject immediately if >= 2 set dims appear in one constraint
        var_name = ""
        coeff = 0
        n_set = 0
        param_vars_list: list[tuple[str, int]] = []
        for k, v in c.coeffs:
            if k in dim_index:
                n_set += 1
                if n_set > 1:
                    return None
                var_name, coeff = k, v
            else:
                param_vars_list.append((k, v))
        param_vars = tuple(param_vars_list)
        if n_set == 0:
            if not param_vars:
                if (c.is_eq and c.const != 0) or (not c.is_eq and c.const < 0):
                    return _Box(
                        parsed.params,
                        parsed.dims,
                        (),
                        tuple(() for _ in parsed.dims),
                        tuple(() for _ in parsed.dims),
                        trivially_empty=True,
                    )
                continue
            param_cs.append(c)
            continue
        d_idx = dim_index[var_name]
        if abs(coeff) == 1:
            # coeff * x + const + sum(p*P) >= 0 (or == 0)
            if coeff == 1:
                # x >= -const - sum(p*P)
                lb: _ParamExpr = (
                    -c.const,
                    tuple((k, -v) for k, v in param_vars),
                )
                lowers[d_idx].append(lb)
                if c.is_eq:
                    uppers[d_idx].append(lb)
            else:
                # -x + const + sum(p*P) >= 0  ==>  x <= const + sum(p*P)
                ub: _ParamExpr = (c.const, param_vars)
                uppers[d_idx].append(ub)
                if c.is_eq:
                    lowers[d_idx].append(ub)
        else:
            # Non-unit coefficient: exact integer reduction only if no params
            if param_vars:
                return None
            if c.is_eq:
                if c.const % coeff != 0:
                    return _Box(
                        parsed.params,
                        parsed.dims,
                        (),
                        tuple(() for _ in parsed.dims),
                        tuple(() for _ in parsed.dims),
                        trivially_empty=True,
                    )
                val = -c.const // coeff
                lowers[d_idx].append((val, ()))
                uppers[d_idx].append((val, ()))
            elif coeff > 0:
                # coeff * x + const >= 0  ==>  x >= -(const // coeff)
                val = -(c.const // coeff)
                lowers[d_idx].append((val, ()))
            else:
                # -b * x + const >= 0  (b = -coeff > 0)  ==>  x <= const // b
                val = c.const // (-coeff)
                uppers[d_idx].append((val, ()))

    return _Box(
        parsed.params,
        parsed.dims,
        tuple(param_cs),
        tuple(tuple(ls) for ls in lowers),
        tuple(tuple(us) for us in uppers),
        trivially_empty=False,
    )


def _derive_param_bounds(
    box: _Box,
) -> tuple[
    dict[str, int], dict[str, int], dict[tuple[tuple[str, int], ...], int], bool
]:
    """Derive constant param bounds ``p_lo``, ``p_hi``, and linear lower constants."""
    p_lo: dict[str, int] = {}
    p_hi: dict[str, int] = {}
    lin_best: dict[tuple[tuple[str, int], ...], int] = {}

    def record_ineq(const: int, coeffs: tuple[tuple[str, int], ...]) -> bool:
        if not coeffs:
            return const < 0
        prev = lin_best.get(coeffs)
        if prev is None or const < prev:
            lin_best[coeffs] = const
        if len(coeffs) == 1:
            pname, pc = coeffs[0]
            if pc > 0:
                lb = -(const // pc)
                if pname not in p_lo or lb > p_lo[pname]:
                    p_lo[pname] = lb
            else:
                ub = const // (-pc)
                if pname not in p_hi or ub < p_hi[pname]:
                    p_hi[pname] = ub
        return False

    for c in box.param_constraints:
        if record_ineq(c.const, c.coeffs):
            return p_lo, p_hi, lin_best, True
        if c.is_eq:
            neg = tuple((k, -v) for k, v in c.coeffs)
            if record_ineq(-c.const, neg):
                return p_lo, p_hi, lin_best, True

    # Each dim's (L, U) pair implies U - L >= 0!
    for ls, us in zip(box.lowers, box.uppers, strict=True):
        for lb in ls:
            for ub in us:
                diff = _pexpr_sub(ub, lb)
                if record_ineq(diff[0], diff[1]):
                    return p_lo, p_hi, lin_best, True

    for pname, lb in p_lo.items():
        if pname in p_hi and lb > p_hi[pname]:
            return p_lo, p_hi, lin_best, True

    return p_lo, p_hi, lin_best, False


def _expr_nonneg_under_params(
    expr: _ParamExpr,
    p_lo: dict[str, int],
    p_hi: dict[str, int],
    lin_best: dict[tuple[tuple[str, int], ...], int],
) -> bool:
    """Return ``True`` only when ``expr >= 0`` is provably implied by param bounds."""
    const, coeffs = expr
    if not coeffs:
        return const >= 0
    # Direct match against a derived linear inequality: known_const + sum >= 0
    # implies const + sum >= 0 whenever const >= known_const.
    known_const = lin_best.get(coeffs)
    if known_const is not None and const >= known_const:
        return True
    # Interval bound over per-parameter box bounds.
    min_val = const
    for pname, pc in coeffs:
        if pc > 0:
            if pname not in p_lo:
                return False
            min_val += pc * p_lo[pname]
        else:
            if pname not in p_hi:
                return False
            min_val += pc * p_hi[pname]
    return min_val >= 0


def _box_is_empty(box: _Box) -> bool | None:
    """Decide emptiness of a :class:`_Box` with 100% soundness."""
    if box.trivially_empty:
        return True
    p_lo, p_hi, _lin_best, contradiction = _derive_param_bounds(box)
    if contradiction:
        return True
    if not box.params:
        # Exact constant box: non-empty iff every dim has max(lo) <= min(hi).
        for ls, us in zip(box.lowers, box.uppers, strict=True):
            if ls and us:
                if max(e[0] for e in ls) > min(e[0] for e in us):
                    return True
        return False

    # Parametric box: check if any (L, U) has provable max(U - L) < 0.
    for ls, us in zip(box.lowers, box.uppers, strict=True):
        for lb in ls:
            for ub in us:
                diff = _pexpr_sub(ub, lb)
                # Check if max of diff over [p_lo, p_hi] is < 0
                max_val: int | None = diff[0]
                for pname, pc in diff[1]:
                    if pc > 0:
                        if pname not in p_hi:
                            max_val = None
                            break
                        max_val += pc * p_hi[pname]
                    else:
                        if pname not in p_lo:
                            max_val = None
                            break
                        max_val += pc * p_lo[pname]
                if max_val is not None and max_val < 0:
                    return True

    # Try to construct and explicitly verify a concrete witness (P*, x*) in box.
    candidates: list[dict[str, int]] = []
    # Candidate 1: large positive values respecting [p_lo, p_hi]
    c1: dict[str, int] = {}
    c2: dict[str, int] = {}
    for pname in box.params:
        lo = p_lo.get(pname)
        hi = p_hi.get(pname)
        if lo is not None and hi is not None:
            c1[pname] = lo
            c2[pname] = (lo + hi) // 2
        elif lo is not None:
            c1[pname] = max(lo, 64)
            c2[pname] = lo
        elif hi is not None:
            c1[pname] = min(hi, -64)
            c2[pname] = hi
        else:
            c1[pname] = 64
            c2[pname] = 0
    candidates.append(c1)
    if c2 != c1:
        candidates.append(c2)

    for p_val in candidates:
        ok = True
        for pc in box.param_constraints:
            val = pc.const + sum(v * p_val[k] for k, v in pc.coeffs)
            if (pc.is_eq and val != 0) or (not pc.is_eq and val < 0):
                ok = False
                break
        if not ok:
            continue
        for ls, us in zip(box.lowers, box.uppers, strict=True):
            if ls and us:
                lo_v = max(_pexpr_eval(e, p_val) for e in ls)
                hi_v = min(_pexpr_eval(e, p_val) for e in us)
                if lo_v > hi_v:
                    ok = False
                    break
        if ok:
            return False  # Explicit witness verified!
    return None


def _box_is_subset(
    small: _Box, large: _Box
) -> tuple[bool, tuple[int, ...] | None] | None:
    """Decide ``small <= large`` on two boxes over the same space."""
    small_empty = _box_is_empty(small)
    if small_empty is True:
        return True, None
    p_lo, p_hi, lin_best, contradiction = _derive_param_bounds(small)
    if contradiction:
        return True, None
    if large.trivially_empty:
        if small_empty is False:
            if not small.params:
                base: list[int] = []
                for ls, us in zip(small.lowers, small.uppers, strict=True):
                    if ls:
                        base.append(max(e[0] for e in ls))
                    elif us:
                        base.append(min(e[0] for e in us))
                    else:
                        base.append(0)
                return False, tuple(base)
            return False, None
        return None

    # Check if every constraint of `large` is implied by `small`.
    all_implied = True
    for pc in large.param_constraints:
        if not _expr_nonneg_under_params((pc.const, pc.coeffs), p_lo, p_hi, lin_best):
            all_implied = False
            break
        if pc.is_eq:
            neg = tuple((k, -v) for k, v in pc.coeffs)
            if not _expr_nonneg_under_params((-pc.const, neg), p_lo, p_hi, lin_best):
                all_implied = False
                break

    if all_implied:
        for d in range(len(small.dims)):
            s_ls, s_us = small.lowers[d], small.uppers[d]
            l_ls, l_us = large.lowers[d], large.uppers[d]
            for lb_b in l_ls:
                if not any(
                    _expr_nonneg_under_params(
                        _pexpr_sub(lb_a, lb_b), p_lo, p_hi, lin_best
                    )
                    for lb_a in s_ls
                ):
                    all_implied = False
                    break
            if not all_implied:
                break
            for ub_b in l_us:
                if not any(
                    _expr_nonneg_under_params(
                        _pexpr_sub(ub_b, ub_a), p_lo, p_hi, lin_best
                    )
                    for ub_a in s_us
                ):
                    all_implied = False
                    break
            if not all_implied:
                break

    if all_implied:
        return True, None

    # For non-parametric boxes (p == 0), if small is non-empty and a bound fails,
    # we can directly construct and verify an exact counterexample corner point!
    if not small.params and small_empty is False:
        n_dims = len(small.dims)
        s_lo = [max(e[0] for e in ls) if ls else None for ls in small.lowers]
        s_hi = [min(e[0] for e in us) if us else None for us in small.uppers]
        l_lo = [max(e[0] for e in ls) if ls else None for ls in large.lowers]
        l_hi = [min(e[0] for e in us) if us else None for us in large.uppers]

        # Pick a valid baseline point inside small.
        base: list[int] = []
        for d in range(n_dims):
            if s_lo[d] is not None:
                base.append(s_lo[d])
            elif s_hi[d] is not None:
                base.append(s_hi[d])
            else:
                base.append(0)

        if large.trivially_empty:
            return False, tuple(base)

        for d in range(n_dims):
            if l_lo[d] is not None:
                if s_lo[d] is None:
                    base[d] = (
                        min(l_lo[d] - 1, s_hi[d])
                        if s_hi[d] is not None
                        else l_lo[d] - 1
                    )
                    return False, tuple(base)
                if s_lo[d] < l_lo[d]:
                    base[d] = s_lo[d]
                    return False, tuple(base)
            if l_hi[d] is not None:
                if s_hi[d] is None:
                    base[d] = (
                        max(l_hi[d] + 1, s_lo[d])
                        if s_lo[d] is not None
                        else l_hi[d] + 1
                    )
                    return False, tuple(base)
                if s_hi[d] > l_hi[d]:
                    base[d] = s_hi[d]
                    return False, tuple(base)
    return None


def _tier1_is_empty(a_set: Any) -> FastDecision | None:
    parsed = _parse_single_set(a_set)
    if parsed is None:
        return None
    box = _extract_box(parsed)
    if box is None:
        return None
    res = _box_is_empty(box)
    if res is None:
        return None
    return FastDecision(res, "tier1")


def _parse_subset_pair(
    small: Any, large: Any
) -> tuple[_ParsedSet, _ParsedSet | None] | None:
    if not (_is_basic_isl_set(small) and _is_basic_isl_set(large)):
        return None
    if small.get_ctx() != large.get_ctx() or not small.has_equal_space(large):
        return None
    p_small = _parse_single_set(small)
    if p_small is None:
        return None
    if p_small.is_false:
        return p_small, None
    p_large = _parse_single_set(large)
    return None if p_large is None else (p_small, p_large)


def _tier1_is_subset(small: Any, large: Any) -> FastDecision | None:
    pair = _parse_subset_pair(small, large)
    if pair is None:
        return None
    p_small, p_large = pair
    if p_large is None:
        return FastDecision(True, "tier1")
    b_small = _extract_box(p_small)
    b_large = _extract_box(p_large) if b_small is not None else None
    if b_small is None or b_large is None:
        return None
    if not p_large.is_false and p_small.dims != p_large.dims:
        b_large = _rename_box_dims(b_large, p_small.dims)
    res = _box_is_subset(b_small, b_large)
    return None if res is None else FastDecision(res[0], "tier1", witness=res[1])


def _rename_box_dims(box: _Box, target_dims: tuple[str, ...]) -> _Box:
    return _Box(
        box.params,
        target_dims,
        box.param_constraints,
        box.lowers,
        box.uppers,
        box.trivially_empty,
    )
