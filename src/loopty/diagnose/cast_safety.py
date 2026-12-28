"""Static unsigned-cast and signedness safety audit using ISL polyhedral domains."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from ._common import (
    CastFinding,
    FindingList,
    _expr_str,
    _free_vars,
    _unwrap_term_and_schedule,
)

_UNSIGNED_DTYPE_ALIASES: dict[str, str] = {
    "uint8": "uint8",
    "uint16": "uint16",
    "uint32": "uint32",
    "uint64": "uint64",
    "uchar": "uint8",
    "ushort": "uint16",
    "uint": "uint32",
    "ulong": "uint64",
    "uint8_t": "uint8",
    "uint16_t": "uint16",
    "uint32_t": "uint32",
    "uint64_t": "uint64",
    "np.uint8": "uint8",
    "np.uint16": "uint16",
    "np.uint32": "uint32",
    "np.uint64": "uint64",
    "convert_uchar": "uint8",
    "convert_ushort": "uint16",
    "convert_uint": "uint32",
    "convert_ulong": "uint64",
}


def _unsigned_dtype_name(dtype_obj: Any) -> str | None:
    """Return canonical unsigned dtype name if ``dtype_obj`` is unsigned or ``Nat``."""
    if dtype_obj is None:
        return None
    if isinstance(dtype_obj, str):
        key = dtype_obj.strip().lower()
        if key == "nat":
            return "Nat"
        return _UNSIGNED_DTYPE_ALIASES.get(key)
    # lanky Sort(name="Nat", ...)
    if getattr(dtype_obj, "name", None) == "Nat":
        return "Nat"
    # loopy NumpyType
    np_dt = getattr(dtype_obj, "numpy_dtype", None)
    if np_dt is not None:
        return _unsigned_dtype_name(np_dt)
    if isinstance(dtype_obj, np.generic):
        return _unsigned_dtype_name(dtype_obj.dtype)
    try:
        dt = np.dtype(dtype_obj)
    except (TypeError, ValueError):
        return None
    if dt.kind == "u":
        return dt.name
    return None


def _is_nonneg_sort(dtype_obj: Any) -> bool:
    """Whether values of ``dtype_obj`` are guaranteed non-negative."""
    if _unsigned_dtype_name(dtype_obj) is not None:
        return True
    cls_name = type(dtype_obj).__name__
    return cls_name in ("Fin", "Distinct")


def _ensure_isl_params(
    domain: Any, extra_params: Iterable[str], nonneg_params: set[str]
) -> Any:
    """Return ``domain`` with ``extra_params`` added as ISL parameter dimensions."""
    import islpy as isl

    set_names = {
        domain.get_dim_name(isl.dim_type.set, k)
        for k in range(domain.dim(isl.dim_type.set))
    }
    param_names = {
        domain.get_dim_name(isl.dim_type.param, k)
        for k in range(domain.dim(isl.dim_type.param))
    }
    for name in sorted(extra_params):
        if name in set_names or name in param_names:
            continue
        pos = domain.dim(isl.dim_type.param)
        domain = domain.add_dims(isl.dim_type.param, 1)
        domain = domain.set_dim_name(isl.dim_type.param, pos, name)
        param_names.add(name)
        if name in nonneg_params:
            ls = isl.LocalSpace.from_space(domain.get_space())
            p_aff = isl.Aff.var_on_domain(ls, isl.dim_type.param, pos)
            zero = isl.Aff.zero_on_domain(ls)
            domain = domain.intersect(p_aff.ge_set(zero))
    return domain


def _expr_to_scaled_isl_aff(expr: Any, space: Any) -> tuple[Any, int] | None:
    """Convert an affine expression to ``(isl.Aff, positive_denom)`` or ``None``.

    Returns ``(aff, d)`` representing ``expr == aff / d`` with integer ``d >= 1``
    so exact rational/float-literal affine expressions like ``2.5*m - 1.5`` or
    ``2.0*m - 1.0`` can also be decided via ISL sign checks.
    """
    import islpy as isl
    from loopy.symbolic import TypeCast

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        FLOORDIV_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        VAR_TYPES,
    )

    ctx = space.get_ctx()
    ls = isl.LocalSpace.from_space(space)
    set_pos = {
        space.get_dim_name(isl.dim_type.set, k): k
        for k in range(space.dim(isl.dim_type.set))
    }
    param_pos = {
        space.get_dim_name(isl.dim_type.param, k): k
        for k in range(space.dim(isl.dim_type.param))
    }

    def _const(num: int) -> Any:
        return isl.Aff.val_on_domain(ls, isl.Val.int_from_si(ctx, num))

    def _scale(aff: Any, factor: int) -> Any:
        if factor == 1:
            return aff
        return aff.scale_val(isl.Val.int_from_si(ctx, factor))

    def _rec(node: Any) -> tuple[Any, int] | None:
        if isinstance(node, bool | np.bool_):
            return _const(int(node)), 1
        if isinstance(node, int | np.integer):
            return _const(int(node)), 1
        if isinstance(node, float | np.floating):
            val = float(node)
            if not math.isfinite(val):
                return None
            if val.is_integer():
                return _const(int(val)), 1
            frac = Fraction(val).limit_denominator(1024)
            if abs(float(frac) - val) <= 1e-12 * max(1.0, abs(val)):
                return _const(frac.numerator), frac.denominator
            return None
        if isinstance(node, VAR_TYPES):
            if node.name in set_pos:
                return (
                    isl.Aff.var_on_domain(ls, isl.dim_type.set, set_pos[node.name]),
                    1,
                )
            if node.name in param_pos:
                return (
                    isl.Aff.var_on_domain(ls, isl.dim_type.param, param_pos[node.name]),
                    1,
                )
            return None
        if isinstance(node, TypeCast):
            # Signed/floating cast preserves sign; unsigned cast does not.
            if _unsigned_dtype_name(node.type) is not None:
                return None
            return _rec(node.child)
        if isinstance(node, CALL_TYPES):
            fn = getattr(node.function, "name", "")
            if fn == "cast" and len(node.parameters) == 2:
                if _unsigned_dtype_name(node.parameters[1]) is not None:
                    return None
                return _rec(node.parameters[0])
            return None
        if isinstance(node, ADD_TYPES):
            converted = [_rec(c) for c in node.children]
            if any(c is None for c in converted):
                return None
            denom = 1
            for item in converted:
                assert item is not None
                denom = math.lcm(denom, item[1])
            acc = _const(0)
            for item in converted:
                assert item is not None
                aff, d = item
                acc = acc.add(_scale(aff, denom // d))
            return acc, denom
        if isinstance(node, PRODUCT_TYPES):
            const_num = 1
            const_den = 1
            linear_aff: Any = None
            linear_den = 1
            for child in node.children:
                if isinstance(child, int | np.integer) and not isinstance(child, bool):
                    const_num *= int(child)
                elif isinstance(child, float | np.floating):
                    val = float(child)
                    if not math.isfinite(val):
                        return None
                    frac = Fraction(val).limit_denominator(1024)
                    if abs(float(frac) - val) > 1e-12 * max(1.0, abs(val)):
                        return None
                    const_num *= frac.numerator
                    const_den *= frac.denominator
                else:
                    if linear_aff is not None:
                        return None
                    res = _rec(child)
                    if res is None:
                        return None
                    linear_aff, linear_den = res
            g = math.gcd(abs(const_num), const_den)
            const_num //= g
            const_den //= g
            if linear_aff is None:
                return _const(const_num), const_den
            return _scale(linear_aff, const_num), linear_den * const_den
        if isinstance(node, QUOTIENT_TYPES):
            num = _rec(node.numerator)
            den = _rec(node.denominator)
            if num is None or den is None:
                return None
            if not den[0].is_cst():
                return None
            den_val = den[0].get_constant_val().to_python()
            if den_val == 0:
                return None
            # (num_aff / num_d) / (den_val / den_d)
            sign = 1 if den_val > 0 else -1
            return (
                _scale(num[0], sign * den[1]),
                num[1] * abs(den_val),
            )
        if isinstance(node, FLOORDIV_TYPES):
            num = _rec(node.numerator)
            if num is None or num[1] != 1:
                return None
            if (
                isinstance(node.denominator, int | np.integer)
                and not isinstance(node.denominator, bool)
                and int(node.denominator) > 0
            ):
                d = int(node.denominator)
                return num[0].scale_down_val(isl.Val.int_from_si(ctx, d)).floor(), 1
            return None
        return None

    return _rec(expr)


def _refine_domain_with_cond(domain: Any, cond: Any, *, truth: bool) -> Any:
    """Intersect ``domain`` with affine comparison ``cond`` (or its negation)."""
    import islpy as isl

    from loopty.ir.expr import (
        COMPARISON_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
    )

    if cond is None:
        return domain
    if isinstance(cond, LOGICAL_NOT_TYPES):
        return _refine_domain_with_cond(domain, cond.child, truth=not truth)
    if isinstance(cond, LOGICAL_AND_TYPES):
        if truth:
            for c in cond.children:
                domain = _refine_domain_with_cond(domain, c, truth=True)
            return domain
        # Negation of AND is OR
        pieces = [
            _refine_domain_with_cond(domain, c, truth=False) for c in cond.children
        ]
        acc = pieces[0]
        for p in pieces[1:]:
            acc = acc.union(p)
        return acc
    if isinstance(cond, LOGICAL_OR_TYPES):
        if truth:
            pieces = [
                _refine_domain_with_cond(domain, c, truth=True) for c in cond.children
            ]
            acc = pieces[0]
            for p in pieces[1:]:
                acc = acc.union(p)
            return acc
        for c in cond.children:
            domain = _refine_domain_with_cond(domain, c, truth=False)
        return domain
    if isinstance(cond, COMPARISON_TYPES):
        op = cond.operator
        if not truth:
            flip = {
                "<": ">=",
                "<=": ">",
                ">": "<=",
                ">=": "<",
                "==": "!=",
                "!=": "==",
            }
            op = flip.get(op, op)
        lhs = _expr_to_scaled_isl_aff(cond.left, domain.get_space())
        rhs = _expr_to_scaled_isl_aff(cond.right, domain.get_space())
        if lhs is None or rhs is None:
            return domain
        ctx = domain.get_ctx()
        denom = math.lcm(lhs[1], rhs[1])
        la = lhs[0].scale_val(isl.Val.int_from_si(ctx, denom // lhs[1]))
        ra = rhs[0].scale_val(isl.Val.int_from_si(ctx, denom // rhs[1]))
        if op == "<":
            return domain.intersect(la.lt_set(ra))
        if op == "<=":
            return domain.intersect(la.le_set(ra))
        if op == ">":
            return domain.intersect(la.gt_set(ra))
        if op == ">=":
            return domain.intersect(la.ge_set(ra))
        if op == "==":
            return domain.intersect(la.eq_set(ra))
        if op == "!=":
            return domain.intersect(la.ne_set(ra))
    return domain


def _sample_isl_witness(
    neg_set: Any, aff: Any, denom: int
) -> tuple[dict[str, int], int | float]:
    """Return a deterministic minimal counterexample point and expression value."""
    import islpy as isl

    try:
        target = neg_set.lexmin()
        if target.is_empty():
            target = neg_set
    except Exception:  # noqa: BLE001
        target = neg_set
    pt = target.sample_point()
    witness: dict[str, int] = {}
    for k in range(target.dim(isl.dim_type.set)):
        name = target.get_dim_name(isl.dim_type.set, k) or f"i{k}"
        witness[name] = int(pt.get_coordinate_val(isl.dim_type.set, k).to_python())
    for k in range(target.dim(isl.dim_type.param)):
        name = target.get_dim_name(isl.dim_type.param, k) or f"p{k}"
        witness[name] = int(pt.get_coordinate_val(isl.dim_type.param, k).to_python())
    raw_val = int(aff.eval(pt).to_python())
    val: int | float = (
        raw_val // denom if raw_val % denom == 0 else raw_val / float(denom)
    )
    return witness, val


def _suggest_nonneg_guard(domain: Any, aff: Any, denom: int) -> str | None:
    """Derive a clean guard string like ``m >= 1`` from ``aff >= 0`` when simple."""
    import islpy as isl

    try:
        ls = isl.LocalSpace.from_space(domain.get_space())
        zero = isl.Aff.zero_on_domain(ls)
        safe = domain.intersect(aff.ge_set(zero))
        if safe.is_empty():
            return None
        diff = safe.gist(domain).coalesce()
        bsets = diff.get_basic_sets()
        if len(bsets) != 1:
            return None
        bs = bsets[0]
        if bs.dim(isl.dim_type.div) > 0:
            return None
        n_set = bs.dim(isl.dim_type.set)
        n_param = bs.dim(isl.dim_type.param)
        set_names = [bs.get_dim_name(isl.dim_type.set, k) for k in range(n_set)]
        param_names = [bs.get_dim_name(isl.dim_type.param, k) for k in range(n_param)]
        clauses: list[str] = []
        for c in bs.get_constraints():
            coeffs: list[tuple[str, int]] = []
            for k, name in enumerate(set_names):
                v = int(c.get_coefficient_val(isl.dim_type.set, k).to_python())
                if v != 0 and name:
                    coeffs.append((name, v))
            for k, name in enumerate(param_names):
                v = int(c.get_coefficient_val(isl.dim_type.param, k).to_python())
                if v != 0 and name:
                    coeffs.append((name, v))
            cst = int(c.get_constant_val().to_python())
            if len(coeffs) == 1:
                var_name, coeff = coeffs[0]
                if c.is_equality():
                    if (-cst) % coeff == 0:
                        clauses.append(f"{var_name} == {-cst // coeff}")
                elif coeff > 0:
                    # coeff * var + cst >= 0 => var >= ceil(-cst / coeff)
                    bound = math.ceil(-cst / coeff)
                    clauses.append(f"{var_name} >= {bound}")
                else:
                    # coeff * var + cst >= 0 => var <= floor(cst / -coeff)
                    bound = math.floor(cst / (-coeff))
                    clauses.append(f"{var_name} <= {bound}")
        if clauses:
            return " and ".join(clauses)
    except Exception:  # noqa: BLE001
        return None
    return None


def _is_obviously_nonneg(
    expr: Any,
    array_types: Mapping[str, Any],
    scalar_types: Mapping[str, Any],
    domain_vars: set[str],
) -> bool:
    """Fast structural non-negativity prover for non-affine expressions."""
    from lanky.terms import Abs, Extremum

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, bool | np.bool_):
        return True
    if isinstance(expr, int | float | np.integer | np.floating):
        return bool(float(expr) >= 0.0)
    if isinstance(expr, Abs):
        return True
    if isinstance(expr, Extremum) and expr.function == "max":
        return any(
            _is_obviously_nonneg(c, array_types, scalar_types, domain_vars)
            for c in expr.arguments
        )
    if isinstance(expr, VAR_TYPES):
        if expr.name in scalar_types and _is_nonneg_sort(scalar_types[expr.name]):
            return True
        return False
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        arr = array_types.get(expr.aggregate.name)
        return arr is not None and _is_nonneg_sort(arr.dtype)
    if isinstance(expr, CALL_TYPES):
        fn = getattr(expr.function, "name", "")
        if fn in ("abs", "fabs", "sqrt", "exp", "exp2", "hypot", "popcount", "clz"):
            return True
        if fn in ("max", "fmax") and any(
            _is_obviously_nonneg(p, array_types, scalar_types, domain_vars)
            for p in expr.parameters
        ):
            return True
        if fn == "cast" and len(expr.parameters) == 2:
            return _unsigned_dtype_name(expr.parameters[1]) is not None
        if fn in _UNSIGNED_DTYPE_ALIASES:
            return True
    if isinstance(expr, POWER_TYPES):
        if (
            isinstance(expr.exponent, int | np.integer)
            and int(expr.exponent) >= 0
            and int(expr.exponent) % 2 == 0
        ):
            return True
        return _is_obviously_nonneg(expr.base, array_types, scalar_types, domain_vars)
    if isinstance(expr, PRODUCT_TYPES):
        # x * x is always non-negative
        from lanky.terms import structurally_equal

        if len(expr.children) == 2 and structurally_equal(
            expr.children[0], expr.children[1]
        ):
            return True
        return all(
            _is_obviously_nonneg(c, array_types, scalar_types, domain_vars)
            for c in expr.children
        )
    if isinstance(expr, ADD_TYPES):
        return all(
            _is_obviously_nonneg(c, array_types, scalar_types, domain_vars)
            for c in expr.children
        )
    return False


def _guard_proves_ge(guards: Sequence[Any], lhs: Any, rhs: Any) -> bool:
    """Return True if any active guard syntactically establishes ``lhs >= rhs``."""
    from lanky.terms import structurally_equal

    from loopty.ir.expr import (
        COMPARISON_TYPES,
        LOGICAL_AND_TYPES,
    )

    for g in guards:
        if isinstance(g, LOGICAL_AND_TYPES):
            if _guard_proves_ge(g.children, lhs, rhs):
                return True
        elif isinstance(g, COMPARISON_TYPES):
            if (
                g.operator in (">=", ">", "==")
                and structurally_equal(g.left, lhs)
                and structurally_equal(g.right, rhs)
            ):
                return True
            if (
                g.operator in ("<=", "<", "==")
                and structurally_equal(g.left, rhs)
                and structurally_equal(g.right, lhs)
            ):
                return True
    return False


def _guard_proves_nonneg(guards: Sequence[Any], expr: Any) -> bool:
    """Return True if any active guard syntactically establishes ``expr >= 0``."""
    from lanky.terms import structurally_equal

    from loopty.ir.expr import (
        COMPARISON_TYPES,
        LOGICAL_AND_TYPES,
    )

    for g in guards:
        if isinstance(g, LOGICAL_AND_TYPES):
            if _guard_proves_nonneg(g.children, expr):
                return True
        elif isinstance(g, COMPARISON_TYPES):
            if (
                g.operator in (">=", ">")
                and structurally_equal(g.left, expr)
                and isinstance(g.right, int | float | np.integer | np.floating)
                and float(g.right) >= 0.0
            ):
                return True
            if (
                g.operator in ("<=", "<")
                and structurally_equal(g.right, expr)
                and isinstance(g.left, int | float | np.integer | np.floating)
                and float(g.left) >= 0.0
            ):
                return True
    return False


def _audit_nonneg_expr(
    child: Any,
    *,
    domain: Any,
    guards: Sequence[Any],
    target_dtype: str,
    location: str,
    kind: str,
    array_types: Mapping[str, Any],
    scalar_types: Mapping[str, Any],
    nonneg_params: set[str],
    display_expr: str | None = None,
) -> CastFinding:
    """Check whether ``child >= 0`` holds over ``domain`` and build a CastFinding."""
    import islpy as isl

    expr_text = display_expr or _expr_str(child)

    # 1. Exact constant check
    if isinstance(child, int | float | np.integer | np.floating) and not isinstance(
        child, bool | np.bool_
    ):
        val: int | float = (
            int(child) if isinstance(child, int | np.integer) else float(child)
        )
        if val >= 0:
            return CastFinding(
                location=location,
                expr=expr_text,
                target_dtype=target_dtype,
                status="SAFE",
                witness=None,
                recommendation="",
                kind=kind,
            )
        return CastFinding(
            location=location,
            expr=expr_text,
            target_dtype=target_dtype,
            status="POTENTIAL_NEGATIVE",
            witness={"value": int(val) if float(val).is_integer() else 0},
            witness_value=val,
            recommendation=(
                f"Negative constant ({val}) converted to unsigned `{target_dtype}` "
                "is undefined/clamped on OpenCL devices; cast to `np.float64` or "
                "`np.int64` instead."
            ),
            kind=kind,
        )

    # 2. ISL affine decision procedure
    free = _free_vars(child)
    # Only promote scalar parameters (not arrays or non-integer vars) to ISL params
    scalar_free = {name for name in free if name not in array_types}
    ext_domain = _ensure_isl_params(domain, scalar_free, nonneg_params)
    aff_pair = _expr_to_scaled_isl_aff(child, ext_domain.get_space())
    if aff_pair is not None:
        aff, denom = aff_pair
        ls = isl.LocalSpace.from_space(ext_domain.get_space())
        zero = isl.Aff.zero_on_domain(ls)
        neg_set = ext_domain.intersect(aff.lt_set(zero))
        if neg_set.is_empty():
            return CastFinding(
                location=location,
                expr=expr_text,
                target_dtype=target_dtype,
                status="SAFE",
                witness=None,
                recommendation="",
                kind=kind,
            )
        witness, wval = _sample_isl_witness(neg_set, aff, denom)
        guard_hint = _suggest_nonneg_guard(ext_domain, aff, denom)
        guard_clause = (
            f"add a guard (`if {guard_hint}:`)"
            if guard_hint
            else "guard the domain so the expression is >= 0"
        )
        rec = (
            f"`{expr_text}` can evaluate to {wval} (negative) when "
            f"{', '.join(f'{k}={v}' for k, v in sorted(witness.items()))}, "
            f"which may wrap or silently clamp to 0 under unsigned `{target_dtype}` "
            f"(e.g. OpenCL `convert_ulong`); {guard_clause} or cast explicitly to "
            "`np.float64` / `np.int64`."
        )
        return CastFinding(
            location=location,
            expr=expr_text,
            target_dtype=target_dtype,
            status="POTENTIAL_NEGATIVE",
            witness=witness,
            witness_value=wval,
            recommendation=rec,
            kind=kind,
        )

    # 3. Syntactic guards / obviously non-negative forms
    if _guard_proves_nonneg(guards, child) or _is_obviously_nonneg(
        child, array_types, scalar_types, set()
    ):
        return CastFinding(
            location=location,
            expr=expr_text,
            target_dtype=target_dtype,
            status="SAFE",
            witness=None,
            recommendation="",
            kind=kind,
        )

    # 4. Non-affine expression: cannot statically prove non-negativity
    return CastFinding(
        location=location,
        expr=expr_text,
        target_dtype=target_dtype,
        status="UNPROVEN",
        witness=None,
        recommendation=(
            f"Cannot statically prove `{expr_text} >= 0` before unsigned "
            f"`{target_dtype}` conversion; add an explicit `>= 0` guard, clamp "
            "with `max(0, ...)`, or use signed `np.int64` / `np.float64`."
        ),
        kind=kind,
    )


def _split_subtraction(node: Any) -> tuple[Any, Any] | None:
    """Split ``lhs - rhs`` (``Difference`` or sum with negated term) into operands."""

    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
    )
    from loopty.ir.term import Difference

    if not isinstance(node, ADD_TYPES):
        return None
    children = node.children
    if len(children) < 2:
        return None
    last = children[-1]
    is_diff = isinstance(node, Difference)
    if (
        isinstance(last, PRODUCT_TYPES)
        and len(last.children) >= 2
        and isinstance(last.children[0], int | float | np.integer | np.floating)
        and last.children[0] == -1
    ):
        from lanky.ir import Product

        rhs = (
            last.children[1]
            if len(last.children) == 2
            else Product(last.children[1:])
        )
        lhs = children[0] if len(children) == 2 else type(node)(children[:-1])
        return lhs, rhs
    if (
        is_diff
        and isinstance(last, int | float | np.integer | np.floating)
        and last < 0
    ):
        lhs = children[0] if len(children) == 2 else type(node)(children[:-1])
        return lhs, -last
    return None


def _expr_unsigned_dtype(
    expr: Any,
    array_types: Mapping[str, Any],
    scalar_types: Mapping[str, Any],
) -> str | None:
    """Infer whether ``expr`` directly holds an unsigned or ``Nat`` value."""
    from loopy.symbolic import TypeCast

    from loopty.ir.expr import (
        CALL_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, VAR_TYPES):
        return _unsigned_dtype_name(scalar_types.get(expr.name))
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        arr = array_types.get(expr.aggregate.name)
        return _unsigned_dtype_name(arr.dtype) if arr is not None else None
    if isinstance(expr, np.unsignedinteger):
        return _unsigned_dtype_name(expr.dtype)
    if isinstance(expr, TypeCast):
        return _unsigned_dtype_name(expr.type)
    if isinstance(expr, CALL_TYPES):
        fn = getattr(expr.function, "name", "")
        if fn == "cast" and len(expr.parameters) == 2:
            return _unsigned_dtype_name(expr.parameters[1])
        if fn in _UNSIGNED_DTYPE_ALIASES:
            return _UNSIGNED_DTYPE_ALIASES[fn]
    return None


def check_cast_safety(
    kernel_or_sched: Any,
    *,
    include_safe: bool = True,
) -> FindingList:
    """Statically audit unsigned casts and unsigned/``Nat`` subtractions via ISL.

    Parameters
    ----------
    kernel_or_sched:
        A Loopty ``@kernel``, :class:`~loopty.Schedule`, or :class:`~loopty.Term`.
    include_safe:
        When ``True`` (default), include findings statically proven ``"SAFE"``
        alongside ``"POTENTIAL_NEGATIVE"`` and ``"UNPROVEN"`` findings.
    """
    from loopy.symbolic import TypeCast

    from loopty.ir.expr import (
        CALL_TYPES,
        IF_TYPES,
    )
    from loopty.ir.term import ArrType, Reduction
    from loopty.verify.named import as_isl_set

    term, _sched = _unwrap_term_and_schedule(kernel_or_sched)
    array_types = term.array_types
    scalar_types: dict[str, Any] = {
        name: typ for name, typ in term.params if not isinstance(typ, ArrType)
    }
    nonneg_params: set[str] = set(term.sizes) | {
        name for name, typ in scalar_types.items() if _is_nonneg_sort(typ)
    }

    findings: list[CastFinding] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    def _record(finding: CastFinding) -> None:
        if not include_safe and finding.status == "SAFE":
            return
        key = (finding.location, finding.kind, finding.target_dtype, finding.expr)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(finding)

    def _inspect_expr(
        node: Any,
        domain: Any,
        guards: tuple[Any, ...],
        location: str,
    ) -> None:
        if isinstance(node, Reduction):
            red_dom = as_isl_set(node.domain)
            _inspect_expr(node.body, red_dom, guards, f"{location} (reduction)")
            return

        if isinstance(node, IF_TYPES):
            _inspect_expr(node.condition, domain, guards, location)
            then_dom = _refine_domain_with_cond(domain, node.condition, truth=True)
            else_dom = _refine_domain_with_cond(domain, node.condition, truth=False)
            _inspect_expr(node.then, then_dom, (*guards, node.condition), location)
            from lanky.ir import LogicalNot

            _inspect_expr(
                node.else_,
                else_dom,
                (*guards, LogicalNot(node.condition)),
                location,
            )
            return

        # Explicit unsigned cast: loopty.math.cast(x, np.uint64), np.uint64(x), TypeCast
        cast_target: str | None = None
        cast_child: Any = None
        if isinstance(node, CALL_TYPES):
            fn = getattr(node.function, "name", "")
            if fn == "cast" and len(node.parameters) == 2:
                cast_target = _unsigned_dtype_name(node.parameters[1])
                cast_child = node.parameters[0]
            elif fn in _UNSIGNED_DTYPE_ALIASES and len(node.parameters) == 1:
                cast_target = _UNSIGNED_DTYPE_ALIASES[fn]
                cast_child = node.parameters[0]
        elif isinstance(node, TypeCast):
            cast_target = _unsigned_dtype_name(node.type)
            cast_child = node.child

        if cast_target is not None:
            finding = _audit_nonneg_expr(
                cast_child,
                domain=domain,
                guards=guards,
                target_dtype=cast_target,
                location=location,
                kind="unsigned_cast",
                array_types=array_types,
                scalar_types=scalar_types,
                nonneg_params=nonneg_params,
            )
            _record(finding)
            _inspect_expr(cast_child, domain, guards, location)
            return

        # Unsigned / Nat subtraction: lhs - rhs where operands are unsigned/Nat
        sub = _split_subtraction(node)
        if sub is not None:
            lhs, rhs = sub
            u_lhs = _expr_unsigned_dtype(lhs, array_types, scalar_types)
            u_rhs = _expr_unsigned_dtype(rhs, array_types, scalar_types)
            u_type = u_lhs or u_rhs
            if u_type is not None:
                if _guard_proves_ge(guards, lhs, rhs):
                    _record(
                        CastFinding(
                            location=location,
                            expr=_expr_str(node),
                            target_dtype=u_type,
                            status="SAFE",
                            witness=None,
                            recommendation="",
                            kind="unsigned_subtraction",
                        )
                    )
                else:
                    finding = _audit_nonneg_expr(
                        node,
                        domain=domain,
                        guards=guards,
                        target_dtype=u_type,
                        location=location,
                        kind="unsigned_subtraction",
                        array_types=array_types,
                        scalar_types=scalar_types,
                        nonneg_params=nonneg_params,
                        display_expr=_expr_str(node),
                    )
                    # Unconstrained unsigned/Nat array subtraction `a[i] - b[i]`
                    # can underflow whenever `a[i] < b[i]` (unless guarded).
                    if (
                        finding.status == "UNPROVEN"
                        and u_lhs is not None
                        and u_rhs is not None
                    ):
                        lhs_s, rhs_s = _expr_str(lhs), _expr_str(rhs)
                        finding = CastFinding(
                            location=location,
                            expr=_expr_str(node),
                            target_dtype=u_type,
                            status="POTENTIAL_NEGATIVE",
                            witness=None,
                            recommendation=(
                                f"Unsigned/`{u_type}` subtraction `{lhs_s} - {rhs_s}` "
                                f"underflows when `{lhs_s} < {rhs_s}`; guard with "
                                f"`if {lhs_s} >= {rhs_s}:` or cast operands to "
                                "`np.int64` / `np.float64` before subtracting."
                            ),
                            kind="unsigned_subtraction",
                        )
                    _record(finding)

        # Recurse into children
        from loopty.backends.exprs import expr_children

        for child in expr_children(node):
            _inspect_expr(child, domain, guards, location)

    for stmt in term.stmts:
        loc = f"{term.name}:{stmt.id}"
        if stmt.where:
            loc = f"{loc} ({stmt.where})"
        dom = as_isl_set(stmt.domain)
        guards: tuple[Any, ...] = (stmt.guard,) if stmt.guard is not None else ()
        if stmt.guard is not None:
            dom = _refine_domain_with_cond(dom, stmt.guard, truth=True)

        before_count = len(findings)
        _inspect_expr(stmt.expr, dom, guards, loc)
        for idx_expr in stmt.assignee.indices:
            _inspect_expr(idx_expr, dom, guards, f"{loc}[index]")

        # Implicit unsigned/Nat store: e.g. `out[m] = 2 * m - 1` into Nat/uint64 array
        target_arr = array_types.get(stmt.assignee.array)
        target_u = (
            _unsigned_dtype_name(target_arr.dtype) if target_arr is not None else None
        )
        if target_u is not None and len(findings) == before_count:
            # Skip if RHS is already an explicit unsigned cast or plain unsigned load
            rhs_u = _expr_unsigned_dtype(stmt.expr, array_types, scalar_types)
            if rhs_u is None and not isinstance(stmt.expr, Reduction):
                finding = _audit_nonneg_expr(
                    stmt.expr,
                    domain=dom,
                    guards=guards,
                    target_dtype=target_u,
                    location=loc,
                    kind="unsigned_store",
                    array_types=array_types,
                    scalar_types=scalar_types,
                    nonneg_params=nonneg_params,
                )
                _record(finding)

    return FindingList(findings)
