# SPDX-License-Identifier: MIT
"""Normalized algebraic IR and cancellation pattern matchers for ``numeric_lint``.

Zero heavy top-level imports (preserves Loopty's lazy import boundary).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class _NExpr:
    """Base class for lightweight hashable normalized expressions."""

    __slots__ = ()


@dataclass(frozen=True)
class _NConst(_NExpr):
    value: float


@dataclass(frozen=True)
class _NAtom(_NExpr):
    label: str


@dataclass(frozen=True)
class _NAdd(_NExpr):
    terms: tuple[tuple[float, _NExpr], ...]
    raw_text: str


@dataclass(frozen=True)
class _NMul(_NExpr):
    coeff: float
    factors: tuple[_NExpr, ...]
    raw_text: str


@dataclass(frozen=True)
class _NDiv(_NExpr):
    num: _NExpr
    den: _NExpr
    raw_text: str


@dataclass(frozen=True)
class _NPow(_NExpr):
    base: _NExpr
    exp: _NExpr
    raw_text: str


@dataclass(frozen=True)
class _NCall(_NExpr):
    func: str
    args: tuple[_NExpr, ...]
    raw_text: str


@dataclass(frozen=True)
class _NRed(_NExpr):
    op: str
    inames: tuple[str, ...]
    body: _NExpr
    raw_text: str


@dataclass(frozen=True)
class _NSelect(_NExpr):
    cond: _NExpr
    then: _NExpr
    else_: _NExpr
    raw_text: str


_UNIT_CONST = _NConst(1.0)


def _norm_key(node: _NExpr) -> Any:
    """Deterministic structural comparison key ignoring ``raw_text``."""
    if isinstance(node, _NConst):
        return ("c", node.value)
    if isinstance(node, _NAtom):
        return ("a", node.label)
    if isinstance(node, _NAdd):
        return (
            "add",
            tuple(
                sorted(
                    ((round(c, 12), _norm_key(t)) for c, t in node.terms),
                    key=repr,
                )
            ),
        )
    if isinstance(node, _NMul):
        return (
            "mul",
            round(node.coeff, 12),
            tuple(sorted((_norm_key(f) for f in node.factors), key=repr)),
        )
    if isinstance(node, _NDiv):
        return ("div", _norm_key(node.num), _norm_key(node.den))
    if isinstance(node, _NPow):
        return ("pow", _norm_key(node.base), _norm_key(node.exp))
    if isinstance(node, _NCall):
        return ("call", node.func, tuple(_norm_key(a) for a in node.args))
    if isinstance(node, _NRed):
        return ("red", node.op, node.inames, _norm_key(node.body))
    if isinstance(node, _NSelect):
        return (
            "sel",
            _norm_key(node.cond),
            _norm_key(node.then),
            _norm_key(node.else_),
        )
    return ("other", repr(node))


def _render_nexpr(node: _NExpr) -> str:
    if isinstance(node, _NConst):
        if node.value == int(node.value) and abs(node.value) < 1e9:
            return str(int(node.value))
        return f"{node.value:g}"
    if isinstance(node, _NAtom):
        return node.label
    raw = getattr(node, "raw_text", None)
    if isinstance(raw, str) and raw:
        return raw
    return repr(node)


def _close(a: float, b: float, *, rtol: float = 1e-12, atol: float = 1e-12) -> bool:
    return math.isclose(a, b, rel_tol=rtol, abs_tol=atol)


def _as_const(node: _NExpr) -> float | None:
    return node.value if isinstance(node, _NConst) else None


def _scale_nexpr(coeff: float, node: _NExpr) -> list[tuple[float, _NExpr]]:
    """Expand ``coeff * node`` into additive ``(c, base_term)`` pairs."""
    if _close(coeff, 0.0):
        return []
    if isinstance(node, _NConst):
        return [(coeff * node.value, _UNIT_CONST)]
    if isinstance(node, _NAdd):
        out: list[tuple[float, _NExpr]] = []
        for c, t in node.terms:
            out.extend(_scale_nexpr(coeff * c, t))
        return out
    if isinstance(node, _NMul):
        total_c = coeff * node.coeff
        if not node.factors:
            return [(total_c, _UNIT_CONST)]
        if len(node.factors) == 1:
            return _scale_nexpr(total_c, node.factors[0])
        return [(total_c, _NMul(1.0, node.factors, node.raw_text))]
    return [(coeff, node)]


def _make_nadd(
    signed_items: Sequence[tuple[float, _NExpr]],
    raw_text: str,
) -> _NExpr:
    """Flatten additive terms and combine structurally identical bases."""
    buckets: dict[Any, tuple[float, _NExpr]] = {}
    for coeff, term in signed_items:
        for sc, base in _scale_nexpr(coeff, term):
            key = _norm_key(base)
            if key in buckets:
                prev_c, prev_b = buckets[key]
                buckets[key] = (prev_c + sc, prev_b)
            else:
                buckets[key] = (sc, base)
    kept = tuple((c, b) for c, b in buckets.values() if not _close(c, 0.0))
    if not kept:
        return _NConst(0.0)
    if len(kept) == 1:
        c0, b0 = kept[0]
        if isinstance(b0, _NConst):
            return _NConst(c0 * b0.value)
        if _close(c0, 1.0):
            return b0
        return _NMul(c0, (b0,), raw_text)
    return _NAdd(kept, raw_text)


def _make_nmul(factors: Sequence[_NExpr], raw_text: str) -> _NExpr:
    """Combine numeric constants and flatten nested products."""
    coeff = 1.0
    non_const: list[_NExpr] = []
    for f in factors:
        if isinstance(f, _NConst):
            coeff *= f.value
        elif isinstance(f, _NMul):
            coeff *= f.coeff
            non_const.extend(f.factors)
        else:
            non_const.append(f)
    if _close(coeff, 0.0):
        return _NConst(0.0)
    if not non_const:
        return _NConst(coeff)
    # Distribute scalar constant over a single sum so `-2*(u0*y0 + u1*y1)`
    # flattens cleanly into additive monomials.
    if len(non_const) == 1 and isinstance(non_const[0], _NAdd):
        return _make_nadd([(coeff, non_const[0])], raw_text)
    if len(non_const) == 1 and _close(coeff, 1.0):
        return non_const[0]
    non_const.sort(key=lambda x: repr(_norm_key(x)))
    return _NMul(coeff, tuple(non_const), raw_text)


def _as_square_base(node: _NExpr) -> _NExpr | None:
    """Return ``u`` if ``node`` represents ``u * u`` or ``u ** 2`` (non-constant)."""
    if isinstance(node, _NPow):
        exp_val = _as_const(node.exp)
        if (
            exp_val is not None
            and _close(exp_val, 2.0)
            and not isinstance(node.base, _NConst)
        ):
            return node.base
    if isinstance(node, _NMul) and _close(node.coeff, 1.0) and len(node.factors) == 2:
        f0, f1 = node.factors
        if _norm_key(f0) == _norm_key(f1) and not isinstance(f0, _NConst):
            return f0
    return None


def _as_binary_product(node: _NExpr) -> tuple[_NExpr, _NExpr] | None:
    """Return ``(a, b)`` if ``node`` represents ``a * b`` (unit coeff, 2 factors)."""
    if isinstance(node, _NMul) and _close(node.coeff, 1.0) and len(node.factors) == 2:
        return node.factors[0], node.factors[1]
    return None


def _as_call(node: _NExpr, *names: str) -> _NCall | None:
    if isinstance(node, _NCall) and node.func in names:
        return node
    return None


def _canonical_math_name(name: str) -> str:
    norm = name.strip().lower()
    for prefix in ("math.", "np.", "numpy.", "loopty.math."):
        if norm.startswith(prefix):
            norm = norm[len(prefix) :]
    c_map = {
        "cosf": "cos",
        "sinf": "sin",
        "tanf": "tan",
        "expf": "exp",
        "expm1f": "expm1",
        "logf": "log",
        "log1pf": "log1p",
        "sqrtf": "sqrt",
        "coshf": "cosh",
        "sinhf": "sinh",
        "fabs": "abs",
        "fabsf": "abs",
    }
    return c_map.get(norm, norm)


def _term_to_nexpr(
    expr: Any,
    temp_env: Mapping[str, Any] | None = None,
    *,
    _depth: int = 0,
) -> _NExpr:
    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        IF_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
        Cast,
        render_expr,
    )
    from loopty.ir.term import Access, Reduction

    if isinstance(expr, bool):
        return _NAtom(str(expr))
    if isinstance(expr, str | bytes):
        return _NAtom(str(expr))
    if isinstance(expr, int | float):
        return _NConst(float(expr))
    if hasattr(expr, "item"):
        try:
            v = expr.item()
            if isinstance(v, int | float) and not isinstance(v, bool):
                return _NConst(float(v))
        except Exception:  # noqa: BLE001
            pass

    if isinstance(expr, Access):
        if temp_env and expr.array in temp_env and _depth < 8:
            return _term_to_nexpr(temp_env[expr.array], temp_env, _depth=_depth + 1)
        idx_s = ", ".join(render_expr(i) for i in expr.indices)
        return _NAtom(f"{expr.array}[{idx_s}]" if idx_s else expr.array)

    if isinstance(expr, SUBSCRIPT_TYPES):
        agg = getattr(expr, "aggregate", None)
        if (
            temp_env
            and agg is not None
            and isinstance(agg, VAR_TYPES)
            and agg.name in temp_env
            and _depth < 8
        ):
            return _term_to_nexpr(temp_env[agg.name], temp_env, _depth=_depth + 1)
        return _NAtom(render_expr(expr))

    if isinstance(expr, VAR_TYPES):
        if temp_env and expr.name in temp_env and _depth < 8:
            return _term_to_nexpr(temp_env[expr.name], temp_env, _depth=_depth + 1)
        return _NAtom(expr.name)

    if isinstance(expr, Cast):
        return _term_to_nexpr(expr.operand, temp_env, _depth=_depth)

    if isinstance(expr, Reduction):
        body = _term_to_nexpr(expr.body, temp_env, _depth=_depth)
        inames = tuple(str(i) for i in getattr(expr, "inames", ()))
        return _NRed(
            op=str(expr.op),
            inames=inames,
            body=body,
            raw_text=f"reduce_{expr.op}({_render_nexpr(body)})",
        )

    if isinstance(expr, ADD_TYPES):
        raw = render_expr(expr)
        items = [
            (1.0, _term_to_nexpr(c, temp_env, _depth=_depth)) for c in expr.children
        ]
        return _make_nadd(items, raw)

    if isinstance(expr, PRODUCT_TYPES):
        raw = render_expr(expr)
        facs = [_term_to_nexpr(c, temp_env, _depth=_depth) for c in expr.children]
        return _make_nmul(facs, raw)

    if isinstance(expr, QUOTIENT_TYPES):
        raw = render_expr(expr)
        return _NDiv(
            _term_to_nexpr(expr.numerator, temp_env, _depth=_depth),
            _term_to_nexpr(expr.denominator, temp_env, _depth=_depth),
            raw,
        )

    if isinstance(expr, POWER_TYPES):
        raw = render_expr(expr)
        return _NPow(
            _term_to_nexpr(expr.base, temp_env, _depth=_depth),
            _term_to_nexpr(expr.exponent, temp_env, _depth=_depth),
            raw,
        )

    if isinstance(expr, CALL_TYPES):
        raw = render_expr(expr)
        fn = expr.function
        fname = _canonical_math_name(fn.name if isinstance(fn, VAR_TYPES) else str(fn))
        args = tuple(
            _term_to_nexpr(a, temp_env, _depth=_depth) for a in expr.parameters
        )
        return _NCall(fname, args, raw)

    if isinstance(expr, IF_TYPES):
        raw = render_expr(expr)
        return _NSelect(
            _term_to_nexpr(expr.condition, temp_env, _depth=_depth),
            _term_to_nexpr(expr.then, temp_env, _depth=_depth),
            _term_to_nexpr(expr.else_, temp_env, _depth=_depth),
            raw,
        )

    if type(expr).__name__ == "Elementary":
        raw = render_expr(expr)
        fname = _canonical_math_name(str(getattr(expr, "name", "")))
        arg = getattr(expr, "operand", getattr(expr, "argument", None))
        args = (
            (_term_to_nexpr(arg, temp_env, _depth=_depth),) if arg is not None else ()
        )
        return _NCall(fname, args, raw)
    return _NAtom(render_expr(expr))


def _lir_to_nexpr(
    expr: Any,
    let_env: Mapping[str, Any] | None = None,
    *,
    _depth: int = 0,
) -> _NExpr:
    from loopty.ir.lir import (
        LIRBinary,
        LIRCall,
        LIRCast,
        LIRConst,
        LIRLoad,
        LIRSelect,
        LIRUnary,
        LIRVar,
    )

    if isinstance(expr, LIRConst):
        if isinstance(expr.value, int | float) and not isinstance(expr.value, bool):
            return _NConst(float(expr.value))
        return _NAtom(str(expr.value))
    if isinstance(expr, LIRVar):
        if let_env and expr.name in let_env and _depth < 8:
            return _lir_to_nexpr(let_env[expr.name], let_env, _depth=_depth + 1)
        return _NAtom(expr.name)
    if isinstance(expr, LIRLoad):
        idx_s = ", ".join(_render_nexpr(_lir_to_nexpr(i)) for i in expr.indices)
        return _NAtom(f"{expr.buffer}[{idx_s}]" if idx_s else expr.buffer)
    if isinstance(expr, LIRCast):
        return _lir_to_nexpr(expr.expr, let_env, _depth=_depth)
    if isinstance(expr, LIRUnary):
        inner = _lir_to_nexpr(expr.operand, let_env, _depth=_depth)
        if expr.op == "-":
            return _make_nmul((_NConst(-1.0), inner), f"-({_render_nexpr(inner)})")
        return _NCall(expr.op, (inner,), f"{expr.op}({_render_nexpr(inner)})")
    if isinstance(expr, LIRBinary):
        lhs = _lir_to_nexpr(expr.left, let_env, _depth=_depth)
        rhs = _lir_to_nexpr(expr.right, let_env, _depth=_depth)
        raw = f"({_render_nexpr(lhs)} {expr.op} {_render_nexpr(rhs)})"
        if expr.op == "+":
            return _make_nadd([(1.0, lhs), (1.0, rhs)], raw)
        if expr.op == "-":
            return _make_nadd([(1.0, lhs), (-1.0, rhs)], raw)
        if expr.op == "*":
            return _make_nmul((lhs, rhs), raw)
        if expr.op == "/":
            return _NDiv(lhs, rhs, raw)
        if expr.op == "pow":
            return _NPow(lhs, rhs, raw)
        return _NAtom(raw)
    if isinstance(expr, LIRCall):
        fname = _canonical_math_name(expr.func)
        args = tuple(_lir_to_nexpr(a, let_env, _depth=_depth) for a in expr.args)
        raw = f"{fname}({', '.join(_render_nexpr(a) for a in args)})"
        return _NCall(fname, args, raw)
    if isinstance(expr, LIRSelect):
        c = _lir_to_nexpr(expr.cond, let_env, _depth=_depth)
        t = _lir_to_nexpr(expr.then_val, let_env, _depth=_depth)
        e = _lir_to_nexpr(expr.else_val, let_env, _depth=_depth)
        sel_s = f"where({_render_nexpr(c)}, {_render_nexpr(t)}, {_render_nexpr(e)})"
        return _NSelect(c, t, e, sel_s)
    return _NAtom(str(expr))


def _children_of(node: _NExpr) -> list[_NExpr]:
    if isinstance(node, _NAdd):
        return [t for _, t in node.terms]
    if isinstance(node, _NMul):
        return list(node.factors)
    if isinstance(node, _NDiv):
        return [node.num, node.den]
    if isinstance(node, _NPow):
        return [node.base, node.exp]
    if isinstance(node, _NCall):
        return list(node.args)
    if isinstance(node, _NRed):
        return [node.body]
    if isinstance(node, _NSelect):
        return [node.cond, node.then, node.else_]
    return []


# ---------------------------------------------------------------------------
# Catastrophic-Cancellation Pattern Matchers
# ---------------------------------------------------------------------------


def _match_expanded_squared_distance(
    node: _NExpr,
) -> tuple[str, str, str] | None:
    """Detect expanded ``|u|^2 - 2*(u·y) + |y|^2`` (1D, 2D, ND, or Reduction)."""
    if not isinstance(node, _NAdd) or len(node.terms) < 3:
        return None

    squares: dict[Any, tuple[float, _NExpr]] = {}
    crosses: list[tuple[float, _NExpr, _NExpr]] = []
    for coeff, term in node.terms:
        sq = _as_square_base(term)
        if sq is not None:
            squares[_norm_key(sq)] = (coeff, sq)
            continue
        bp = _as_binary_product(term)
        if bp is not None and _norm_key(bp[0]) != _norm_key(bp[1]):
            crosses.append((coeff, bp[0], bp[1]))

    matched_pairs: list[tuple[_NExpr, _NExpr]] = []
    used_keys: set[Any] = set()
    for c_cross, a, b in crosses:
        ka, kb = _norm_key(a), _norm_key(b)
        if ka in used_keys or kb in used_keys:
            continue
        if ka in squares and kb in squares:
            ca, qa = squares[ka]
            cb, qb = squares[kb]
            if _close(ca, cb) and _close(c_cross, -2.0 * ca):
                matched_pairs.append((qa, qb))
                used_keys.add(ka)
                used_keys.add(kb)

    if matched_pairs:
        diff_terms = " + ".join(
            f"({_render_nexpr(a)} - {_render_nexpr(b)})**2" for a, b in matched_pairs
        )
        if len(matched_pairs) == 1:
            a0, b0 = matched_pairs[0]
            locus = f"{_render_nexpr(a0)} -> {_render_nexpr(b0)}"
        else:
            locus = "u -> y (points close relative to origin distance)"
        return _render_nexpr(node), diff_terms, locus

    red_squares: dict[tuple[tuple[str, ...], Any], tuple[float, _NExpr]] = {}
    red_crosses: list[tuple[float, tuple[str, ...], _NExpr, _NExpr]] = []
    for coeff, term in node.terms:
        if isinstance(term, _NRed) and term.op == "sum":
            sq = _as_square_base(term.body)
            if sq is not None:
                red_squares[(term.inames, _norm_key(sq))] = (coeff, sq)
                continue
            bp = _as_binary_product(term.body)
            if bp is not None and _norm_key(bp[0]) != _norm_key(bp[1]):
                red_crosses.append((coeff, term.inames, bp[0], bp[1]))

    for c_cross, inames, a, b in red_crosses:
        ka, kb = (inames, _norm_key(a)), (inames, _norm_key(b))
        if ka in red_squares and kb in red_squares:
            ca, qa = red_squares[ka]
            cb, qb = red_squares[kb]
            if _close(ca, cb) and _close(c_cross, -2.0 * ca):
                hint = f"reduce_sum(({_render_nexpr(qa)} - {_render_nexpr(qb)})**2)"
                return _render_nexpr(node), hint, "u -> y"

    return None


def _match_one_minus_cos(node: _NExpr) -> tuple[str, str] | None:
    """Match ``1 - cos(x)``, ``cos(x) - 1``, or ``c * (1 - cos(x))``."""
    if not isinstance(node, _NAdd):
        return None
    const_val: float | None = None
    cos_terms: list[tuple[float, _NExpr]] = []
    for c, t in node.terms:
        if isinstance(t, _NConst):
            const_val = c * t.value
        else:
            call = _as_call(t, "cos")
            if (
                call is not None
                and len(call.args) == 1
                and not isinstance(call.args[0], _NConst)
            ):
                cos_terms.append((c, call.args[0]))
    if const_val is None or len(cos_terms) != 1:
        return None
    c_cos, x_arg = cos_terms[0]
    if _close(const_val, -c_cos):
        x_s = _render_nexpr(x_arg)
        sign = "" if const_val > 0 else "-"
        scale = "" if _close(abs(const_val), 1.0) else f"{abs(const_val):g} * "
        return _render_nexpr(node), f"{sign}{scale}2.0 * sin(0.5 * {x_s})**2"
    return None


def _match_exp_minus_one(node: _NExpr) -> tuple[str, str] | None:
    """Match ``exp(x) - 1``, ``1 - exp(x)``, or ``c * (exp(x) - 1)``."""
    if not isinstance(node, _NAdd):
        return None
    const_val: float | None = None
    exp_terms: list[tuple[float, _NExpr]] = []
    for c, t in node.terms:
        if isinstance(t, _NConst):
            const_val = c * t.value
        else:
            call = _as_call(t, "exp")
            if (
                call is not None
                and len(call.args) == 1
                and not isinstance(call.args[0], _NConst)
            ):
                exp_terms.append((c, call.args[0]))
    if const_val is None or len(exp_terms) != 1:
        return None
    c_exp, x_arg = exp_terms[0]
    if _close(const_val, -c_exp):
        x_s = _render_nexpr(x_arg)
        sign = "" if c_exp > 0 else "-"
        scale = "" if _close(abs(c_exp), 1.0) else f"{abs(c_exp):g} * "
        return _render_nexpr(node), f"{sign}{scale}expm1({x_s})"
    return None


def _match_cosh_minus_one(node: _NExpr) -> tuple[str, str] | None:
    """Match ``cosh(x) - 1`` or ``1 - cosh(x)``."""
    if not isinstance(node, _NAdd):
        return None
    const_val: float | None = None
    cosh_terms: list[tuple[float, _NExpr]] = []
    for c, t in node.terms:
        if isinstance(t, _NConst):
            const_val = c * t.value
        else:
            call = _as_call(t, "cosh")
            if (
                call is not None
                and len(call.args) == 1
                and not isinstance(call.args[0], _NConst)
            ):
                cosh_terms.append((c, call.args[0]))
    if const_val is None or len(cosh_terms) != 1:
        return None
    c_ch, x_arg = cosh_terms[0]
    if _close(const_val, -c_ch):
        x_s = _render_nexpr(x_arg)
        sign = "" if c_ch > 0 else "-"
        return _render_nexpr(node), f"{sign}2.0 * sinh(0.5 * {x_s})**2"
    return None


def _match_log_patterns(node: _NExpr) -> tuple[str, str, str, str] | None:
    """Match ``log(1 + exp(x))``, ``log(exp(a) + exp(b))``, and ``log(1 +/- x)``."""
    call = _as_call(node, "log")
    if call is None or len(call.args) != 1:
        return None
    arg = call.args[0]
    if not isinstance(arg, _NAdd) or len(arg.terms) != 2:
        return None
    (c0, t0), (c1, t1) = arg.terms

    e0, e1 = _as_call(t0, "exp"), _as_call(t1, "exp")
    if (
        e0 is not None
        and e1 is not None
        and len(e0.args) == 1
        and len(e1.args) == 1
        and _close(c0, 1.0)
        and _close(c1, 1.0)
    ):
        a_s, b_s = _render_nexpr(e0.args[0]), _render_nexpr(e1.args[0])
        return (
            "log_add_exp",
            _render_nexpr(node),
            f"fmax({a_s}, {b_s}) + log1p(exp(-abs({a_s} - {b_s})))",
            "large |a|, |b| (overflow/underflow)",
        )

    other_c: float | None = None
    other_t: _NExpr | None = None
    if isinstance(t0, _NConst) and _close(c0 * t0.value, 1.0):
        other_c, other_t = c1, t1
    elif isinstance(t1, _NConst) and _close(c1 * t1.value, 1.0):
        other_c, other_t = c0, t0
    if other_t is None or other_c is None or isinstance(other_t, _NConst):
        return None

    exp_call = _as_call(other_t, "exp")
    if exp_call is not None and len(exp_call.args) == 1 and _close(other_c, 1.0):
        x_s = _render_nexpr(exp_call.args[0])
        return (
            "softplus",
            _render_nexpr(node),
            f"fmax({x_s}, 0.0) + log1p(exp(-abs({x_s})))",
            "x >> 1 (overflow) or x << 0 (cancellation near log(1 + eps))",
        )

    x_s = _render_nexpr(other_t)
    if _close(other_c, 1.0):
        hint = f"log1p({x_s})"
    elif _close(other_c, -1.0):
        hint = f"log1p(-({x_s}))"
    else:
        hint = f"log1p({other_c:g} * {x_s})"
    return (
        "log_one_plus",
        _render_nexpr(node),
        hint,
        f"|{x_s}| << 1 (argument near 1)",
    )


def _match_sqrt_difference(node: _NExpr) -> tuple[str, str, str] | None:
    """Match ``sqrt(a) - sqrt(b)`` (including ``sqrt(x + eps) - sqrt(x)``)."""
    if not isinstance(node, _NAdd) or len(node.terms) != 2:
        return None
    (c0, t0), (c1, t1) = node.terms
    s0, s1 = _as_call(t0, "sqrt"), _as_call(t1, "sqrt")
    if s0 is None or s1 is None or len(s0.args) != 1 or len(s1.args) != 1:
        return None
    if not _close(c0, -c1):
        return None
    pos_arg, neg_arg = (s0.args[0], s1.args[0]) if c0 > 0 else (s1.args[0], s0.args[0])
    if _norm_key(pos_arg) == _norm_key(neg_arg):
        return None
    if isinstance(pos_arg, _NConst) and isinstance(neg_arg, _NConst):
        return None
    diff_expr = _make_nadd([(1.0, pos_arg), (-1.0, neg_arg)], "")
    a_s, b_s = _render_nexpr(pos_arg), _render_nexpr(neg_arg)
    if isinstance(diff_expr, _NAtom | _NConst | _NMul | _NCall | _NDiv | _NPow):
        num_s = _render_nexpr(diff_expr)
    else:
        num_s = f"({a_s} - {b_s})"
    scale = "" if _close(abs(c0), 1.0) else f"{abs(c0):g} * "
    hint = f"{scale}({num_s}) / (sqrt({a_s}) + sqrt({b_s}))"
    return _render_nexpr(node), hint, f"{a_s} -> {b_s} (small difference)"


def _match_sqrt_rationalize(node: _NExpr) -> tuple[str, str, str] | None:
    """Match ``sqrt(x*x + c) - x`` (c > 0 or symbolic)."""
    if not isinstance(node, _NAdd) or len(node.terms) != 2:
        return None
    (c0, t0), (c1, t1) = node.terms
    if not _close(c0, -c1):
        return None
    sqrt_call = _as_call(t0, "sqrt")
    x_term = t1
    if sqrt_call is None:
        sqrt_call = _as_call(t1, "sqrt")
        x_term = t0
    if sqrt_call is None or len(sqrt_call.args) != 1 or isinstance(x_term, _NConst):
        return None
    inner = sqrt_call.args[0]
    if not isinstance(inner, _NAdd) or len(inner.terms) != 2:
        return None
    (ic0, it0), (ic1, it1) = inner.terms
    c_other: tuple[float, _NExpr] | None = None
    sq0, sq1 = _as_square_base(it0), _as_square_base(it1)
    if sq0 is not None and _close(ic0, 1.0) and _norm_key(sq0) == _norm_key(x_term):
        c_other = (ic1, it1)
    elif sq1 is not None and _close(ic1, 1.0) and _norm_key(sq1) == _norm_key(x_term):
        c_other = (ic0, it0)
    if c_other is None:
        return None
    cc, ct = c_other
    if isinstance(ct, _NConst) and cc * ct.value <= 0.0:
        return None
    c_s = (
        f"{cc * ct.value:g}"
        if isinstance(ct, _NConst)
        else (
            _render_nexpr(ct) if _close(cc, 1.0) else f"{cc:g} * {_render_nexpr(ct)}"
        )
    )
    x_s = _render_nexpr(x_term)
    hint = f"({c_s}) / (sqrt({x_s}**2 + {c_s}) + {x_s})"
    return _render_nexpr(node), hint, f"{x_s} -> +inf (|{c_s}| << {x_s}^2)"


def _match_naive_quadratic(node: _NExpr) -> tuple[str, str] | None:
    """Match ``(-b +/- sqrt(b*b - 4*a*c)) / (2*a)``."""
    if not isinstance(node, _NDiv):
        return None
    num, den = node.num, node.den
    if not isinstance(num, _NAdd) or len(num.terms) != 2:
        return None
    (c0, t0), (c1, t1) = num.terms
    sqrt_call: _NCall | None = None
    b_term: _NExpr | None = None
    if _as_call(t0, "sqrt") is not None and _close(abs(c0), 1.0) and _close(c1, -1.0):
        sqrt_call, b_term = _as_call(t0, "sqrt"), t1
    elif (
        _as_call(t1, "sqrt") is not None and _close(abs(c1), 1.0) and _close(c0, -1.0)
    ):
        sqrt_call, b_term = _as_call(t1, "sqrt"), t0
    if sqrt_call is None or b_term is None or len(sqrt_call.args) != 1:
        return None
    disc = sqrt_call.args[0]
    if not isinstance(disc, _NAdd) or len(disc.terms) != 2:
        return None
    (dc0, dt0), (dc1, dt1) = disc.terms
    b_sq_ok = False
    ac_coeff: float | None = None
    ac_term: _NExpr | None = None
    if (
        _close(dc0, 1.0)
        and (sq := _as_square_base(dt0)) is not None
        and _norm_key(sq) == _norm_key(b_term)
    ):
        b_sq_ok, ac_coeff, ac_term = True, dc1, dt1
    elif (
        _close(dc1, 1.0)
        and (sq := _as_square_base(dt1)) is not None
        and _norm_key(sq) == _norm_key(b_term)
    ):
        b_sq_ok, ac_coeff, ac_term = True, dc0, dt0
    if (
        not b_sq_ok
        or ac_coeff is None
        or not _close(ac_coeff, -4.0)
        or ac_term is None
    ):
        return None
    if isinstance(den, _NMul) and _close(den.coeff, 2.0) and len(den.factors) == 1:
        a_den = den.factors[0]
        bp = _as_binary_product(ac_term)
        if bp is not None and (
            _norm_key(a_den) == _norm_key(bp[0])
            or _norm_key(a_den) == _norm_key(bp[1])
        ):
            return (
                _render_nexpr(node),
                "loopty.derive.cancellation_rescue(kernel, rules='citardauq')",
            )
    return None
