"""Multi-index recurrence error-amplification analysis: ``growth(kernel, ...)``."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from loopty.derive._core import Derivation

from .point_eval import _normalize_points, _safe_lost_digits

# ---------------------------------------------------------------------------
# 7. Multi-index recurrence error-amplification: growth(kernel, wrt=..., at=...)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GrowthHotspot:
    """Worst offending target cell and originating perturbation step."""

    target: str
    index: tuple[int, ...]
    factor: float
    lost_digits: float
    point_index: int
    point: Any
    source_target: str
    source_index: tuple[int, ...]
    source_step: int


@dataclass(frozen=True)
class GrowthStepReport:
    """Per-step sensitivity summary for one recurrence write instance."""

    step: int
    stmt_id: str
    target: str
    index: tuple[int, ...]
    value: float
    factor: float
    lost_digits: float
    worst_source_step: int
    worst_source_target: str
    worst_source_index: tuple[int, ...]


@dataclass(frozen=True)
class GrowthReport:
    """Structured error-amplification report from :func:`growth`."""

    kernel_name: str
    targets: tuple[str, ...]
    factors: Mapping[str, float]
    lost_digits_by_target: Mapping[str, float]
    per_point_factors: Mapping[str, Any]
    per_point_lost_digits: Mapping[str, Any]
    points: Any
    max_factor: float
    lost_digits: float
    worst: GrowthHotspot | None
    steps: tuple[GrowthStepReport, ...]
    perturbation: Literal["relative", "unit"] = "relative"

    def __getitem__(self, target: str) -> float:
        return self.factors[target]

    def summary(self) -> str:
        """Format a readable summary of amplification factors and lost digits."""
        lines = [
            f"GrowthReport({self.kernel_name}, mode={self.perturbation}, "
            f"max_factor={self.max_factor:.3e}, lost_digits={self.lost_digits:.2f})",
        ]
        for tgt in self.targets:
            fac = self.factors[tgt]
            ld = self.lost_digits_by_target[tgt]
            lines.append(f"  target {tgt!r}: factor={fac:.3e} ({ld:.2f} lost digits)")
        if self.worst is not None:
            w = self.worst
            lines.append(
                f"  worst: {w.target}{w.index} <- {w.source_target}{w.source_index} "
                f"(step {w.source_step}): factor={w.factor:.3e} "
                f"({w.lost_digits:.2f} lost digits)"
            )
        return "\n".join(lines)


def _extract_term_for_growth(obj: Any) -> Any:
    """Unwrap a Loopty ``@kernel``, ``Derivation``, ``Schedule``, or ``Term``."""
    from loopty.ir.term import Term as TermCls

    if isinstance(obj, TermCls):
        return obj
    if isinstance(obj, Derivation):
        return obj.term
    if hasattr(obj, "term") and isinstance(obj.term, TermCls):
        return obj.term
    if hasattr(obj, "kernel") and obj.kernel is not obj:
        return _extract_term_for_growth(obj.kernel)
    trace_fn = getattr(obj, "trace", None)
    if callable(trace_fn):
        return trace_fn()
    raise TypeError(
        f"growth() expects a Loopty @kernel, Derivation, Schedule, or Term, "
        f"got {type(obj).__name__}"
    )


def _is_floating_dtype(dtype_obj: Any) -> bool:
    import numpy as np

    if dtype_obj is float or dtype_obj is complex:
        return True
    name = getattr(dtype_obj, "name", None)
    if name in ("Real", "Complex", "Float32", "Float64", "Float16"):
        return True
    try:
        dt = np.dtype(dtype_obj)
        return bool(
            np.issubdtype(dt, np.floating)
            or np.issubdtype(dt, np.complexfloating)
        )
    except TypeError:
        return False


def _add_tangents(
    a: Any, b: Any, ca: float = 1.0, cb: float = 1.0
) -> Any:
    """Linear combination ``ca * a + cb * b`` of optional 1-D tangent vectors."""
    import numpy as np

    if a is None and b is None:
        return None
    if a is None:
        return cb * b if cb != 1.0 else b.copy()
    if b is None:
        return ca * a if ca != 1.0 else a.copy()
    la, lb = len(a), len(b)
    if la == lb:
        return ca * a + cb * b
    m = la if la > lb else lb
    out = np.zeros(m, dtype=np.float64)
    out[:la] += ca * a
    out[:lb] += cb * b
    return out


def _scale_tangent(a: Any, coeff: float) -> Any:
    if a is None or coeff == 0.0:
        return None
    return coeff * a


def _run_tangent_analysis(
    term: Any,
    arguments: Mapping[str, Any],
    targets: tuple[str, ...],
    perturbation: Literal["relative", "unit"],
    precision: Literal["auto", "fp64", "exact"],
    point_index: int,
    point_value: Any,
) -> tuple[
    dict[str, float],
    dict[str, float],
    GrowthHotspot | None,
    list[GrowthStepReport],
]:
    """Propagate exact forward-mode unit perturbations through ``term``."""
    import builtins
    import operator

    import numpy as np
    import pymbolic.primitives as prim
    from lanky.terms import Abs, Extremum

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.interpret import _COMPARISONS, _FUNCTIONS, InterpretError, _key, _Run
    from loopty.ir.promotion import _integer_literal, _subtrahend
    from loopty.ir.term import Access, Reduction, subtracted
    from loopty.ir.trace import Masked

    # Determine which arrays are floating-point (eligible for tangent injection).
    float_arrays: set[str] = set()
    for pname, ptyp in (*term.params, *term.temporaries):
        if hasattr(ptyp, "dtype") and _is_floating_dtype(ptyp.dtype):
            float_arrays.add(pname)
    float_arrays.update(targets)

    class _TangentRun(_Run):
        def __init__(self, t: Any, args: Mapping[str, Any]) -> None:
            super().__init__(t, args, log=None)
            self.cell_tangents: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}
            self.step_records: list[dict[str, Any]] = []
            self.trace: list[tuple[Any, dict[str, Any], str, tuple[int, ...]]] = []

        def instance(self, member: Any) -> None:
            if member.points is not None:
                if not member.points:
                    return
            else:
                assert member.space is not None
                self.read_bounds(member, len(member.stmt.inames))
                if member.pending:
                    raise InterpretError(
                        "the domain parameters "
                        + ", ".join(member.pending)
                        + " are still unknown once every loop variable has a value"
                    )
                if member.space.is_empty():
                    return
            self.spend()
            stmt, point = member.stmt, {**member.read, **member.env}
            if stmt.guard is not None and not self.truth(stmt.guard, point):
                return
            val, d_vec, op_scale = self._eval_tangent(stmt.expr, point)
            if stmt.kind == "evaluate":
                return
            indices = [self.index(i, point) for i in stmt.assignee.indices]
            arr_name = stmt.assignee.array
            array = self.arrays[arr_name]
            array[_key(indices, array)] = val
            cell = tuple(
                int(idx) if isinstance(idx, int | np.integer) else idx
                for idx in indices
            )
            if arr_name in float_arrays:
                step_id = len(self.step_records)
                fval = float(np.real(val))
                stored = np.zeros(step_id + 1, dtype=np.float64)
                if d_vec is not None and len(d_vec) > 0:
                    stored[: len(d_vec)] = d_vec
                stored[step_id] = 1.0
                self.cell_tangents[(arr_name, cell)] = stored
                self.step_records.append(
                    {
                        "step": step_id,
                        "stmt_id": stmt.id,
                        "array": arr_name,
                        "cell": cell,
                        "value": fval,
                        "op_scale": float(op_scale),
                        "tangent": stored,
                    }
                )
                self.trace.append((stmt, dict(point), arr_name, cell))

        def _eval_tangent(
            self, node: Any, env: Mapping[str, Any]
        ) -> tuple[Any, Any, float]:
            if isinstance(node, bool | int | float | complex | np.generic):
                return (node, None, abs(float(np.real(node))))
            if isinstance(node, VAR_TYPES):
                v = self.variable(node.name, env)
                av = (
                    abs(float(np.real(v)))
                    if isinstance(v, int | float | complex | np.generic)
                    else 0.0
                )
                return (v, None, av)
            if isinstance(node, Access):
                return self._read_tangent(node.array, node.indices, env)
            if isinstance(node, SUBSCRIPT_TYPES):
                agg = node.aggregate
                if not isinstance(agg, VAR_TYPES):
                    return (self.value(node, env), None, 0.0)
                idx = node.index
                indices = idx if isinstance(idx, tuple) else (idx,)
                return self._read_tangent(agg.name, indices, env)
            if isinstance(node, ADD_TYPES):
                children = node.children
                val, tang, op_s = self._eval_tangent(children[0], env)
                max_term = max(op_s, abs(float(np.real(val))))
                for pos, child in enumerate(children[1:], start=1):
                    if subtracted(node, pos):
                        sub = _subtrahend(child)
                        if sub is not None:
                            cv, ct, cs = self._eval_tangent(sub, env)
                            val = val - cv
                            tang = _add_tangents(tang, ct, 1.0, -1.0)
                            max_term = max(max_term, cs, abs(float(np.real(cv))))
                            continue
                        if _integer_literal(child):
                            cv = -child
                            val = val - cv
                            max_term = max(max_term, abs(float(cv)))
                            continue
                    cv, ct, cs = self._eval_tangent(child, env)
                    val = val + cv
                    tang = _add_tangents(tang, ct, 1.0, 1.0)
                    max_term = max(max_term, cs, abs(float(np.real(cv))))
                return (val, tang, max_term)
            if isinstance(node, PRODUCT_TYPES):
                negated = _subtrahend(node)
                if negated is not None:
                    cv, ct, cs = self._eval_tangent(negated, env)
                    return (-cv, _scale_tangent(ct, -1.0), cs)
                val, tang, _ = self._eval_tangent(node.children[0], env)
                for child in node.children[1:]:
                    cv, ct, _ = self._eval_tangent(child, env)
                    new_tang = _add_tangents(
                        tang, ct, float(np.real(cv)), float(np.real(val))
                    )
                    val = val * cv
                    tang = new_tang
                return (val, tang, abs(float(np.real(val))))
            if isinstance(node, QUOTIENT_TYPES):
                nv, nt, _ = self._eval_tangent(node.numerator, env)
                dv, dt, _ = self._eval_tangent(node.denominator, env)
                val = nv / dv
                fdv = float(np.real(dv))
                fnv = float(np.real(nv))
                if dt is None:
                    tang = _scale_tangent(nt, 1.0 / fdv) if fdv != 0.0 else None
                else:
                    inv_d2 = 1.0 / (fdv * fdv) if fdv != 0.0 else 0.0
                    tang = _add_tangents(nt, dt, fdv * inv_d2, -fnv * inv_d2)
                return (val, tang, abs(float(np.real(val))))
            if isinstance(node, POWER_TYPES):
                bv, bt, _ = self._eval_tangent(node.base, env)
                ev, et, _ = self._eval_tangent(node.exponent, env)
                val = bv**ev
                fb, fe = float(np.real(bv)), float(np.real(ev))
                db_coeff = (
                    fe * (fb ** (fe - 1.0)) if bt is not None and fb != 0.0 else 0.0
                )
                de_coeff = (
                    float(np.real(val)) * math.log(abs(fb))
                    if et is not None and fb > 0.0
                    else 0.0
                )
                tang = _add_tangents(bt, et, db_coeff, de_coeff)
                return (val, tang, abs(float(np.real(val))))
            if isinstance(node, IF_TYPES):
                branch = node.then if self.truth(node.condition, env) else node.else_
                return self._eval_tangent(branch, env)
            if isinstance(node, Abs):
                ov, ot, os_ = self._eval_tangent(node.operand, env)
                fov = float(np.real(ov))
                sgn = 1.0 if fov >= 0.0 else -1.0
                return (builtins.abs(ov), _scale_tangent(ot, sgn), os_)
            if isinstance(node, Extremum | prim.Min | prim.Max):
                is_min = (
                    node.function == "min"
                    if isinstance(node, Extremum)
                    else isinstance(node, prim.Min)
                )
                args = node.arguments if isinstance(node, Extremum) else node.children
                best = self._eval_tangent(args[0], env)
                for c in args[1:]:
                    cand = self._eval_tangent(c, env)
                    if (cand[0] < best[0]) if is_min else (cand[0] > best[0]):
                        best = cand
                return best
            if isinstance(node, Reduction):
                return self._reduction_tangent(node, env)
            if isinstance(node, CALL_TYPES):
                return self._call_tangent(node, env)
            # Non-differentiable / integer / boolean expressions
            val = self.value(node, env)
            av = (
                abs(float(np.real(val)))
                if isinstance(val, int | float | complex | np.generic)
                and not isinstance(val, bool | np.bool_)
                else 0.0
            )
            return (val, None, av)

        def _read_tangent(
            self, array: str, indices: Sequence[Any], env: Mapping[str, Any]
        ) -> tuple[Any, Any, float]:
            computed = [self.index(i, env) for i in indices]
            key = _key(computed, self.arrays[array])
            val = self.arrays[array][key]
            read_in = self.read_as.get(array)
            if read_in is not None and isinstance(val, np.generic):
                val = read_in.type(val)
            cell = tuple(
                int(idx) if isinstance(idx, int | np.integer) else idx
                for idx in computed
            )
            tang = self.cell_tangents.get((array, cell))
            av = (
                abs(float(np.real(val)))
                if isinstance(val, int | float | complex | np.generic)
                else 0.0
            )
            return (val, tang, av)

        def _call_tangent(
            self, node: prim.Call, env: Mapping[str, Any]
        ) -> tuple[Any, Any, float]:
            fn = node.function
            name = fn.name if isinstance(fn, VAR_TYPES) else None
            evaled = [self._eval_tangent(arg, env) for arg in node.parameters]
            arg_vals = [e[0] for e in evaled]
            if all(e[1] is None for e in evaled):
                val = self.call(node, env)
                av = (
                    abs(float(np.real(val)))
                    if isinstance(val, int | float | complex | np.generic)
                    else 0.0
                )
                return (val, None, av)

            numpy_fn = _FUNCTIONS.get(name) if name is not None else None
            val = numpy_fn(*arg_vals) if numpy_fn is not None else self.call(node, env)
            fv = float(np.real(val))
            if len(evaled) == 1:
                x0, t0, _ = evaled[0]
                fx = float(np.real(x0))
                deriv: float | None = None
                if name == "sqrt":
                    deriv = 0.5 / fv if fv != 0.0 else 0.0
                elif name == "exp":
                    deriv = fv
                elif name == "exp2":
                    deriv = fv * math.log(2.0)
                elif name == "log":
                    deriv = 1.0 / fx if fx != 0.0 else 0.0
                elif name == "log2":
                    deriv = 1.0 / (fx * math.log(2.0)) if fx != 0.0 else 0.0
                elif name == "log10":
                    deriv = 1.0 / (fx * math.log(10.0)) if fx != 0.0 else 0.0
                elif name == "sin":
                    deriv = math.cos(fx)
                elif name == "cos":
                    deriv = -math.sin(fx)
                elif name == "tan":
                    c = math.cos(fx)
                    deriv = 1.0 / (c * c) if c != 0.0 else 0.0
                elif name == "sinh":
                    deriv = math.cosh(fx)
                elif name == "cosh":
                    deriv = math.sinh(fx)
                elif name == "tanh":
                    c = math.cosh(fx)
                    deriv = 1.0 / (c * c)
                elif name in ("abs", "fabs"):
                    deriv = 1.0 if fx >= 0.0 else -1.0
                elif name in ("float32", "float64", "real"):
                    deriv = 1.0
                elif name == "erf":
                    deriv = (2.0 / math.sqrt(math.pi)) * math.exp(-fx * fx)
                elif name == "erfc":
                    deriv = -(2.0 / math.sqrt(math.pi)) * math.exp(-fx * fx)
                if deriv is not None:
                    return (val, _scale_tangent(t0, deriv), abs(fv))
            elif len(evaled) == 2:
                (x0, t0, _), (x1, t1, _) = evaled
                fx0, fx1 = float(np.real(x0)), float(np.real(x1))
                if name in ("pow", "ipow"):
                    c0 = (
                        fx1 * (fx0 ** (fx1 - 1.0))
                        if t0 is not None and fx0 != 0.0
                        else 0.0
                    )
                    c1 = (
                        fv * math.log(abs(fx0))
                        if t1 is not None and fx0 > 0.0
                        else 0.0
                    )
                    return (val, _add_tangents(t0, t1, c0, c1), abs(fv))
                if name == "fmin":
                    return evaled[0] if fx0 <= fx1 else evaled[1]
                if name == "fmax":
                    return evaled[0] if fx0 >= fx1 else evaled[1]
                if name == "cast":
                    return (val, t0, abs(fv))
            return (val, None, abs(fv))

        def _reduction_tangent(
            self, node: Reduction, env: Mapping[str, Any]
        ) -> tuple[Any, Any, float]:
            if node.op in ("argmin", "argmax"):
                return (self.reduction(node, env), None, 0.0)
            known = {**self._known(), **env}
            body = node.body
            cond = body.condition if isinstance(body, Masked) else None
            summand = body.then if cond is not None else body
            items: list[tuple[Any, Any, float]] = []
            for pt in self.points(node.domain, known):
                self.spend()
                at_env = {**env, **pt}
                if cond is not None and not self.truth(cond, at_env):
                    continue
                items.append(self._eval_tangent(summand, at_env))
            if node.op == "sum":
                if not items:
                    return (0.0, None, 0.0)
                total_v = items[0][0]
                total_t = items[0][1]
                max_s = max(items[0][2], abs(float(np.real(total_v))))
                for iv, it, is_ in items[1:]:
                    total_v = total_v + iv
                    total_t = _add_tangents(total_t, it, 1.0, 1.0)
                    max_s = max(max_s, is_, abs(float(np.real(iv))))
                return (total_v, total_t, max_s)
            is_min = node.op == "min"
            best = items[0]
            for cand in items[1:]:
                if (cand[0] < best[0]) if is_min else (cand[0] > best[0]):
                    best = cand
            return best

    def _replay_highprec_primal(run: _TangentRun, dps: int = 100) -> list[Any] | None:
        """Re-evaluate primal values in extended precision after large FP64 growth.

        Uses ``mpmath`` when installed, otherwise falls back to Python's stdlib
        :mod:`decimal` (zero external dependencies) for algebraic/log/exp/sqrt/
        hyperbolic recurrences.
        """
        try:
            import mpmath as mp

            has_mp = True
        except ImportError:
            mp = None
            has_mp = False

        if has_mp:
            assert mp is not None
            ctx_mgr: Any = mp.workdps(dps)
            to_hp: Callable[[Any], Any] = lambda v: mp.mpf(float(v))  # noqa: E731
            zero_hp: Any = mp.mpf(0)
            hp_map: dict[str, Callable[..., Any]] = {
                "sqrt": mp.sqrt,
                "exp": mp.exp,
                "log": mp.log,
                "sin": mp.sin,
                "cos": mp.cos,
                "tan": mp.tan,
                "sinh": mp.sinh,
                "cosh": mp.cosh,
                "tanh": mp.tanh,
                "fabs": abs,
                "abs": abs,
                "pow": mp.power,
                "ipow": lambda b, e: mp.power(mp.mpf(b), int(e)),
            }
            hp_pow: Callable[[Any, Any], Any] = lambda b, e: mp.power(  # noqa: E731
                mp.mpf(b), mp.mpf(e)
            )
        else:
            import decimal

            ctx_mgr = decimal.localcontext()
            to_hp = lambda v: decimal.Decimal.from_float(float(v))  # noqa: E731
            zero_hp = decimal.Decimal(0)
            half_d = decimal.Decimal("0.5")

            def _d_sinh(z: Any) -> Any:
                ez = to_hp(z).exp() if not isinstance(z, decimal.Decimal) else z.exp()
                return half_d * (ez - (decimal.Decimal(1) / ez))

            def _d_cosh(z: Any) -> Any:
                ez = to_hp(z).exp() if not isinstance(z, decimal.Decimal) else z.exp()
                return half_d * (ez + (decimal.Decimal(1) / ez))

            def _d_tanh(z: Any) -> Any:
                ez = to_hp(z).exp() if not isinstance(z, decimal.Decimal) else z.exp()
                inv = decimal.Decimal(1) / ez
                return (ez - inv) / (ez + inv)

            hp_map = {
                "sqrt": lambda z: (
                    z.sqrt() if isinstance(z, decimal.Decimal) else to_hp(z).sqrt()
                ),
                "exp": lambda z: (
                    z.exp() if isinstance(z, decimal.Decimal) else to_hp(z).exp()
                ),
                "log": lambda z: (
                    z.ln() if isinstance(z, decimal.Decimal) else to_hp(z).ln()
                ),
                "sinh": _d_sinh,
                "cosh": _d_cosh,
                "tanh": _d_tanh,
                "fabs": abs,
                "abs": abs,
                "pow": lambda b, e: to_hp(b) ** to_hp(e),
                "ipow": lambda b, e: to_hp(b) ** int(e),
            }
            hp_pow = lambda b, e: to_hp(b) ** to_hp(e)  # noqa: E731

        with ctx_mgr as active_ctx:
            if not has_mp and active_ctx is not None:
                active_ctx.prec = dps
            hp_arrays: dict[str, dict[tuple[int, ...], Any]] = {}
            for aname, arr_obj in run.arrays.items():
                if aname not in run.written:
                    np_a = arr_obj.numpy()
                    cells: dict[tuple[int, ...], Any] = {}
                    for idx in np.ndindex(np_a.shape):
                        v = np_a[idx]
                        cells[idx] = (
                            to_hp(v) if isinstance(v, float | np.floating) else v
                        )
                    hp_arrays[aname] = cells
                else:
                    hp_arrays[aname] = {}

            hp_scalars = {
                k: (to_hp(v) if isinstance(v, float | np.floating) else v)
                for k, v in run.scalars.items()
            }

            def _hp_num(v: Any) -> Any:
                if has_mp:
                    assert mp is not None
                    return v if isinstance(v, mp.mpf) else to_hp(v)
                import decimal

                return v if isinstance(v, decimal.Decimal) else to_hp(v)

            def _hp_eval(node: Any, env: Mapping[str, Any]) -> Any:
                if isinstance(node, bool | np.bool_):
                    return bool(node)
                if isinstance(node, int | np.integer):
                    return int(node)
                if isinstance(node, float | np.floating):
                    return to_hp(node)
                if isinstance(node, VAR_TYPES):
                    name = node.name
                    if name in env:
                        return env[name]
                    if name in hp_scalars:
                        return hp_scalars[name]
                    if name in run.sizes:
                        return run.sizes[name]
                    return run.variable(name, env)
                if isinstance(node, Access):
                    idxs = tuple(int(run.index(i, env)) for i in node.indices)
                    return hp_arrays.get(node.array, {}).get(idxs, zero_hp)
                if isinstance(node, SUBSCRIPT_TYPES):
                    agg = node.aggregate
                    if isinstance(agg, VAR_TYPES):
                        raw = (
                            node.index
                            if isinstance(node.index, tuple)
                            else (node.index,)
                        )
                        idxs = tuple(int(run.index(i, env)) for i in raw)
                        return hp_arrays.get(agg.name, {}).get(idxs, zero_hp)
                if isinstance(node, ADD_TYPES):
                    ch = node.children
                    acc = _hp_eval(ch[0], env)
                    for pos, c in enumerate(ch[1:], start=1):
                        if subtracted(node, pos):
                            sub = _subtrahend(c)
                            if sub is not None:
                                acc = acc - _hp_eval(sub, env)
                                continue
                            if _integer_literal(c):
                                acc = acc - (-c)
                                continue
                        acc = acc + _hp_eval(c, env)
                    return acc
                if isinstance(node, PRODUCT_TYPES):
                    neg = _subtrahend(node)
                    if neg is not None:
                        return -_hp_eval(neg, env)
                    acc = _hp_eval(node.children[0], env)
                    for c in node.children[1:]:
                        acc = acc * _hp_eval(c, env)
                    return acc
                if isinstance(node, QUOTIENT_TYPES):
                    return _hp_num(_hp_eval(node.numerator, env)) / _hp_num(
                        _hp_eval(node.denominator, env)
                    )
                if isinstance(node, FLOORDIV_TYPES):
                    return operator.floordiv(
                        _hp_eval(node.numerator, env),
                        _hp_eval(node.denominator, env),
                    )
                if isinstance(node, REMAINDER_TYPES):
                    return operator.mod(
                        _hp_eval(node.numerator, env),
                        _hp_eval(node.denominator, env),
                    )
                if isinstance(node, POWER_TYPES):
                    return hp_pow(
                        _hp_eval(node.base, env), _hp_eval(node.exponent, env)
                    )
                if isinstance(node, COMPARISON_TYPES):
                    return _COMPARISONS[node.operator](
                        _hp_eval(node.left, env), _hp_eval(node.right, env)
                    )
                if isinstance(node, LOGICAL_AND_TYPES):
                    return all(bool(_hp_eval(c, env)) for c in node.children)
                if isinstance(node, LOGICAL_OR_TYPES):
                    return any(bool(_hp_eval(c, env)) for c in node.children)
                if isinstance(node, LOGICAL_NOT_TYPES):
                    return not bool(_hp_eval(node.child, env))
                if isinstance(node, IF_TYPES):
                    branch = (
                        node.then if bool(_hp_eval(node.condition, env)) else node.else_
                    )
                    return _hp_eval(branch, env)
                if isinstance(node, Abs):
                    return abs(_hp_eval(node.operand, env))
                if isinstance(node, CALL_TYPES):
                    fn = node.function
                    fname = fn.name if isinstance(fn, VAR_TYPES) else None
                    args = [_hp_eval(a, env) for a in node.parameters]
                    if fname in hp_map:
                        return hp_map[fname](*args)
                    return to_hp(run.call(node, env))
                if isinstance(node, Reduction) and node.op == "sum":
                    known = {**run._known(), **env}
                    body = node.body
                    cond = body.condition if isinstance(body, Masked) else None
                    summand = body.then if cond is not None else body
                    total = zero_hp
                    for pt in run.points(node.domain, known):
                        at_env = {**env, **pt}
                        if cond is not None and not bool(_hp_eval(cond, at_env)):
                            continue
                        total = total + _hp_eval(summand, at_env)
                    return total
                return to_hp(np.real(run.value(node, env)))

            vals_hp: list[Any] = []
            try:
                for stmt, pt, arr_name, cell in run.trace:
                    v = _hp_eval(stmt.expr, pt)
                    hp_arrays.setdefault(arr_name, {})[cell] = v
                    vals_hp.append(v)
            except Exception:  # noqa: BLE001
                return None
            return vals_hp

    run = _TangentRun(term, arguments)
    run.run(limit=None)

    recs = run.step_records
    n_steps = len(recs)
    if n_steps == 0:
        return (
            {t: 1.0 for t in targets},
            {t: 0.0 for t in targets},
            None,
            [],
        )

    def _compute_factors(
        primal_vals: Sequence[Any], use_mp: bool
    ) -> tuple[
        dict[str, float],
        dict[str, float],
        GrowthHotspot | None,
        list[GrowthStepReport],
    ]:
        # Per-target characteristic scale fallback when a target entry is exact 0.
        arr_max_abs: dict[str, float] = {}
        for r, pv in zip(recs, primal_vals, strict=True):
            av = float(abs(pv)) if not use_mp else float(abs(pv))
            if not math.isfinite(av):
                av = 1.0
            prev = arr_max_abs.get(r["array"], 0.0)
            if av > prev:
                arr_max_abs[r["array"]] = av

        src_scales_f = np.empty(n_steps, dtype=np.float64)
        src_scales_mp: list[Any] | None = [] if use_mp else None
        for idx, (r, pv) in enumerate(zip(recs, primal_vals, strict=True)):
            if use_mp:
                assert src_scales_mp is not None
                apv = abs(pv)
                if apv > 0:
                    src_scales_mp.append(apv)
                else:
                    src_scales_mp.append(r["op_scale"])
                src_scales_f[idx] = float(apv) if apv > 0 else r["op_scale"]
            else:
                av = abs(float(pv))
                src_scales_f[idx] = av if av > 0.0 else r["op_scale"]

        target_set = set(targets)
        target_factors: dict[str, float] = {t: 1.0 for t in targets}
        target_log10: dict[str, float] = {t: 0.0 for t in targets}
        step_reports: list[GrowthStepReport] = []
        worst_spot: GrowthHotspot | None = None
        worst_log10 = -1.0

        for idx, (r, pv) in enumerate(zip(recs, primal_vals, strict=True)):
            arr = r["array"]
            if arr not in target_set:
                continue
            tang = r["tangent"]
            m = len(tang)
            if perturbation == "unit":
                mags = np.abs(tang)
                best_s = int(np.argmax(mags))
                fac = max(1.0, float(mags[best_s]))
                ld = _safe_lost_digits(fac)
            elif use_mp:
                import decimal

                assert src_scales_mp is not None
                apv = abs(pv)
                is_dec = isinstance(apv, decimal.Decimal)
                if is_dec:
                    to_num: Callable[[Any], Any] = lambda v: (  # noqa: E731
                        v
                        if isinstance(v, decimal.Decimal)
                        else decimal.Decimal.from_float(float(v))
                    )
                    log10_fn: Callable[[Any], float] = lambda v: float(v.log10())  # noqa: E731
                else:
                    import mpmath as mp

                    to_num = lambda v: mp.mpf(v)  # noqa: E731
                    log10_fn = lambda v: float(mp.log10(v))  # noqa: E731

                denom_mp = (
                    apv
                    if apv > 0
                    else to_num(max(arr_max_abs.get(arr, 1.0), 1.0))
                )
                best_s = idx
                best_val_mp = to_num(1.0)
                for s_i in range(m):
                    gs = abs(float(tang[s_i]))
                    if gs == 0.0:
                        continue
                    sc_s = src_scales_mp[s_i]
                    if sc_s == 0:
                        continue
                    cand_mp = to_num(gs) * to_num(sc_s) / denom_mp
                    if cand_mp > best_val_mp:
                        best_val_mp = cand_mp
                        best_s = s_i
                ld = log10_fn(best_val_mp) if best_val_mp > 1 else 0.0
                fac = float(best_val_mp) if ld < 308.0 else float("inf")
            else:
                av = abs(float(pv))
                denom = av if av > 0.0 else max(arr_max_abs.get(arr, 1.0), 1.0)
                kappas = (np.abs(tang) * src_scales_f[:m]) / denom
                best_s = int(np.argmax(kappas))
                fac = max(1.0, float(kappas[best_s]))
                ld = _safe_lost_digits(fac)

            src_rec = recs[best_s]
            step_reports.append(
                GrowthStepReport(
                    step=idx,
                    stmt_id=r["stmt_id"],
                    target=arr,
                    index=r["cell"],
                    value=float(pv),
                    factor=fac,
                    lost_digits=ld,
                    worst_source_step=best_s,
                    worst_source_target=src_rec["array"],
                    worst_source_index=src_rec["cell"],
                )
            )
            if ld > target_log10[arr]:
                target_log10[arr] = ld
                target_factors[arr] = fac
            if ld > worst_log10:
                worst_log10 = ld
                worst_spot = GrowthHotspot(
                    target=arr,
                    index=r["cell"],
                    factor=fac,
                    lost_digits=ld,
                    point_index=point_index,
                    point=point_value,
                    source_target=src_rec["array"],
                    source_index=src_rec["cell"],
                    source_step=best_s,
                )

        return (target_factors, target_log10, worst_spot, step_reports)

    fp_vals = [r["value"] for r in recs]
    t_fac, t_ld, worst, s_reps = _compute_factors(fp_vals, use_mp=False)
    peak_fp = max(t_fac.values(), default=1.0)
    if (
        perturbation == "relative"
        and precision in ("auto", "exact")
        and (precision == "exact" or peak_fp >= 1e12)
    ):
        hp_vals = _replay_highprec_primal(run, dps=100)
        if hp_vals is not None:
            t_fac, t_ld, worst, s_reps = _compute_factors(hp_vals, use_mp=True)

    return (t_fac, t_ld, worst, s_reps)


def _auto_allocate_args_for_point(
    term: Any,
    written: set[str],
    base_args: Mapping[str, Any],
    sizes: Mapping[str, int],
) -> dict[str, Any]:
    """Complete a kernel argument dict by allocating zero buffers for written arrays."""
    import numpy as np
    from lanky.terms import evaluate

    from loopty.ir.contract import native_storage, resolve_sizes
    from loopty.ir.term import ArrType

    args: dict[str, Any] = dict(base_args)
    known_sizes: dict[str, int] = {k: int(v) for k, v in sizes.items()}
    # Infer sizes from any arrays already present in args
    present_params = {
        name: typ for name, typ in term.params if name in args
    }
    if present_params:
        try:
            inferred = resolve_sizes(present_params, args)
            for k, v in inferred.items():
                known_sizes.setdefault(k, int(v))
        except Exception:  # noqa: BLE001
            pass

    for name, typ in term.params:
        if name in args:
            continue
        if isinstance(typ, ArrType):
            if name not in written:
                raise ValueError(
                    f"growth(): missing required input array argument {name!r}"
                )
            shape: list[int] = []
            for axis in typ.axes:
                try:
                    ext = int(evaluate(axis, known_sizes))
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(
                        f"growth(): cannot determine extent {axis!r} for array "
                        f"{name!r}; pass sizes={{...}} or an explicit buffer in `at`"
                    ) from exc
                shape.append(ext)
            dtype = native_storage(typ.dtype) or np.dtype(np.float64)
            args[name] = np.zeros(tuple(shape), dtype=dtype)
        elif name in known_sizes:
            args[name] = known_sizes[name]
        else:
            raise ValueError(
                f"growth(): missing required scalar argument {name!r}; "
                "supply it via `at={...}` or `sizes={...}`"
            )
    return args


def growth(
    kernel_or_deriv: Any,
    wrt: str | Sequence[str] | None = None,
    *,
    at: Any = None,
    sizes: Mapping[str, int] | None = None,
    perturbation: Literal["relative", "unit"] = "relative",
    precision: Literal["auto", "fp64", "exact"] = "auto",
) -> GrowthReport:
    """Measure recurrence error amplification by propagating unit perturbations.

    Executes the exact forward-mode tangent (directional sensitivity) through
    any traced Loopty ``@kernel``, :class:`Derivation`, :class:`~loopty.Schedule`,
    or :class:`~loopty.ir.term.Term` — supporting 1-index, 2-index, and 3-index
    coupled linear (or nonlinear) recurrences — and returns a structured
    :class:`GrowthReport` with per-target amplification factors, estimated lost
    decimal digits (``log10(factor)``), the worst offending target/index, and a
    per-step sensitivity breakdown.

    Args:
        kernel_or_deriv: Traced ``@kernel``, ``Derivation``, ``Schedule``, or ``Term``.
        wrt: Target array name or sequence of target array names to report on
            (e.g. ``wrt=("a", "b", "c")``). Defaults to all written floating-point
            parameter arrays.
        at: Evaluation point (scalar float), 1-D array/sequence of points, or an
            explicit argument mapping ``dict[str, Any]`` passed to the kernel.
        sizes: Optional mapping of symbolic dimension names to integer extents
            used to auto-allocate written target buffers.
        perturbation: ``"relative"`` (default, measures digit loss
            ``|G_{t,s} * y_s / y_t|``) or ``"unit"`` (raw Jacobian sensitivity
            ``|G_{t,s}|``).
        precision: ``"auto"`` (uses FP64 and replays primal in extended precision
            via ``mpmath`` if amplification exceeds ``1e12``), ``"fp64"``, or
            ``"exact"``.
    """
    import numpy as np

    from loopty.ir.term import ArrType

    if perturbation not in ("relative", "unit"):
        raise ValueError(
            f"perturbation must be 'relative' or 'unit', got {perturbation!r}"
        )
    if precision not in ("auto", "fp64", "exact"):
        raise ValueError(
            f"precision must be 'auto', 'fp64', or 'exact', got {precision!r}"
        )

    term = _extract_term_for_growth(kernel_or_deriv)
    written_order = list(dict.fromkeys(stmt.assignee.array for stmt in term.stmts))
    written_set = set(written_order)
    param_map = dict(term.params)

    if wrt is None:
        targets = tuple(
            name
            for name in written_order
            if name in param_map
            and isinstance(param_map[name], ArrType)
            and _is_floating_dtype(param_map[name].dtype)
        )
        if not targets:
            targets = tuple(written_order)
    elif isinstance(wrt, str):
        targets = (wrt,)
    else:
        targets = tuple(str(w) for w in wrt)

    if not targets:
        raise ValueError(f"kernel {term.name!r} has no written target arrays")
    for t in targets:
        if t not in written_set:
            raise ValueError(
                f"target {t!r} is not written by kernel {term.name!r} "
                f"(written arrays: {written_order})"
            )

    size_map: dict[str, int] = dict(sizes or {})

    # Construct list of (point_value, arg_dict) runs from `at`
    runs: list[tuple[Any, dict[str, Any]]] = []
    if isinstance(at, Mapping):
        full_args = _auto_allocate_args_for_point(term, written_set, at, size_map)
        runs.append((dict(at), full_args))
        points_out: Any = dict(at)
    else:
        # Identify non-written floating-point input parameter(s)
        float_inputs = [
            (name, typ)
            for name, typ in term.params
            if name not in written_set
            and (
                (isinstance(typ, ArrType) and _is_floating_dtype(typ.dtype))
                or (not isinstance(typ, ArrType) and _is_floating_dtype(typ))
            )
        ]
        if at is None:
            if float_inputs:
                raise ValueError(
                    f"growth() requires `at=...` for input parameter(s) "
                    f"{[n for n, _ in float_inputs]}"
                )
            full_args = _auto_allocate_args_for_point(term, written_set, {}, size_map)
            runs.append((None, full_args))
            points_out = None
        else:
            pts, is_scalar = _normalize_points(at)
            if len(float_inputs) != 1:
                found_names = [n for n, _ in float_inputs]
                raise ValueError(
                    "growth() with positional/array `at` expects a single "
                    f"floating-point input parameter, found {found_names}; "
                    "pass an explicit dict `at={...}` instead"
                )
            in_name, in_typ = float_inputs[0]
            for pt in pts:
                if isinstance(in_typ, ArrType):
                    if len(in_typ.axes) != 1:
                        raise ValueError(
                            f"input array {in_name!r} has rank {len(in_typ.axes)}; "
                            "pass an explicit dict `at={...}`"
                        )
                    base = {in_name: np.array([pt], dtype=np.float64)}
                else:
                    base = {in_name: float(pt)}
                full_args = _auto_allocate_args_for_point(
                    term, written_set, base, size_map
                )
                runs.append((pt, full_args))
            points_out = pts[0] if is_scalar else np.array(pts, dtype=np.float64)

    n_pts = len(runs)
    per_pt_factors: dict[str, np.ndarray] = {
        t: np.ones(n_pts, dtype=np.float64) for t in targets
    }
    per_pt_lost: dict[str, np.ndarray] = {
        t: np.zeros(n_pts, dtype=np.float64) for t in targets
    }
    overall_factors: dict[str, float] = {t: 1.0 for t in targets}
    overall_lost: dict[str, float] = {t: 0.0 for t in targets}
    best_worst: GrowthHotspot | None = None
    best_worst_ld = -1.0
    all_steps: list[GrowthStepReport] = []

    for p_idx, (pt_val, arg_dict) in enumerate(runs):
        t_fac, t_ld, spot, s_reps = _run_tangent_analysis(
            term,
            arg_dict,
            targets,
            perturbation,
            precision,
            p_idx,
            pt_val,
        )
        for t in targets:
            per_pt_factors[t][p_idx] = t_fac[t]
            per_pt_lost[t][p_idx] = t_ld[t]
            if t_ld[t] > overall_lost[t]:
                overall_lost[t] = t_ld[t]
                overall_factors[t] = t_fac[t]
        if spot is not None and spot.lost_digits > best_worst_ld:
            best_worst_ld = spot.lost_digits
            best_worst = spot
        all_steps.extend(s_reps)

    max_lost = max(overall_lost.values(), default=0.0)
    # Pick factor matching max_lost
    max_fac = 1.0
    for t in targets:
        if overall_lost[t] == max_lost:
            max_fac = max(max_fac, overall_factors[t])

    return GrowthReport(
        kernel_name=term.name,
        targets=targets,
        factors=overall_factors,
        lost_digits_by_target=overall_lost,
        per_point_factors=per_pt_factors,
        per_point_lost_digits=per_pt_lost,
        points=points_out,
        max_factor=max_fac,
        lost_digits=max_lost,
        worst=best_worst,
        steps=tuple(all_steps),
        perturbation=perturbation,
    )
