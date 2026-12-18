"""Reduction frontends for Loopty kernels.

Loopty owns the computational reduction API. Lanky supplies the generator/binder
capture machinery used by the frontend, but the tracer converts the captured
node into :class:`loopty.term.Reduction`, where the reduced ISL domain and
exactness contract live.

``reduce_max`` and ``reduce_min`` are the largest and the smallest of their
terms, ``m[i] = reduce_max(s[i, j] for j in Fin[n])``: the row maximum of a
softmax. Compiled they are loopy's max and min reductions, which start from
``-inf`` (``+inf`` for the minimum) and take C's ``fmax`` (``fmin``) of each
term in turn, and the native run does the same, in numpy, so the two runs
agree to the bit: the result is the largest term that is not a NaN, and
``-inf`` when every term is one. Of integers they are Python's ``max`` and
``min``. A maximum rounds nothing, so it is ``exact`` whatever its terms are.

A maximum of nothing has no value, so a domain with no point is refused:
natively when the generator yields nothing, and when the kernel is traced
wherever isl finds an instance of the statement whose domain is empty, with
that instance and the fix (:func:`loopty.trace.lower_reductions`).
"""

from __future__ import annotations

import builtins
import inspect
import linecache
import math
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import Any, ClassVar

import numpy as np
import pymbolic.primitives as prim
from lanky import sum as _lanky_sum
from lanky.terms import Sum as _LankySum
from pymbolic.primitives import expr_dataclass

__all__ = [
    "ArgMax",
    "ArgMin",
    "Extreme",
    "TypedSum",
    "argmax",
    "argmin",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
]


@expr_dataclass(eq=False)
class TypedSum(_LankySum):
    """``reduce_sum(..., dtype=...)`` over a symbolic domain with explicit dtype."""

    acc_dtype: Any = None


def _resolve_reduction_dtype(dtype: Any, name: str) -> np.dtype:
    from loopty.contract import compiled_storage

    resolved = compiled_storage(dtype)
    if resolved is None:
        raise TypeError(
            f"{name}(): dtype= must be a scalar numeric type "
            f"(such as np.float32 or Real), not {dtype!r}"
        )
    return resolved


def reduce_sum(gen: Iterable[Any], *, dtype: Any | None = None) -> Any:
    """Sum a generator over a concrete or symbolic Loopty domain.

    On concrete domains this behaves like Python's :func:`sum`. During
    tracing, Lanky captures the generator binders and Loopty immediately lowers
    that temporary node to :class:`loopty.term.Reduction` with its polyhedral
    iteration domain.

    Pass ``dtype=np.float32`` (or another numeric type such as ``Real``) to
    accumulate the sum in that explicit precision (e.g. FP16xFP16 dot products
    accumulated in FP32 without precision loss or overflow).

    A sum over a ``Fin`` of a number, ``reduce_sum(... for d in Fin[3])``, is
    traced as its terms added up, since lanky walks the ``Fin`` as a
    ``range``. The tracer is told the binder and the count
    (:meth:`loopty.trace.Tracer.unrolled_sum`), so that the ledger states
    the terms' accesses once, over ``d``, as the source writes them.
    """
    unrolled = _over_a_number(gen)
    if dtype is None:
        value = _lanky_sum(gen)
        if unrolled is not None and isinstance(value, prim.ExpressionNode):
            from loopty.trace import current_tracer

            tracer = current_tracer()
            if tracer is not None:
                tracer.unrolled_sum(value, *unrolled)
        return value

    target = _resolve_reduction_dtype(dtype, "reduce_sum")
    from lanky.terms import Var, _drive, _refuse_a_dropped_guard

    driven = _drive(gen)
    if driven.binders:
        return TypedSum(driven.binders, driven.body, driven.guard, acc_dtype=dtype)
    _refuse_a_dropped_guard(driven, "reduce_sum")
    values = list(driven.values)
    if not values:
        return target.type(0)
    if any(isinstance(v, prim.ExpressionNode) for v in values):
        from loopty.contract import conversion_name
        from loopty.trace import current_tracer

        conv_fn = Var(conversion_name(target))
        casted = [prim.Call(conv_fn, (v,)) for v in values]
        value: Any = casted[0] if len(casted) == 1 else prim.Sum(tuple(casted))
        if unrolled is not None and isinstance(value, prim.ExpressionNode):
            tracer = current_tracer()
            if tracer is not None:
                tracer.unrolled_sum(value, *unrolled)
        return value
    from loopty.contract import convert_scalar

    total: Any = target.type(0)
    for item in values:
        total = total + convert_scalar(target, item)
    return total


def _over_a_number(gen: Any) -> tuple[str, int] | None:
    """``(binder, count)`` of a generator expression over a range, before it runs.

    ``(d, 3)`` for ``(... for d in Fin[3])``, whose iterable lanky made
    ``range(3)``. ``None`` for anything else: a generator with more than one
    ``for`` or a target that is not a name (whose terms are not one per
    point of the range), one already started, or one over a symbolic
    domain, which lanky binds a variable over.
    """
    code = getattr(gen, "gi_code", None)
    frame = getattr(gen, "gi_frame", None)
    if code is None or frame is None or getattr(gen, "gi_running", False):
        return None
    if code.co_varnames[:1] != (".0",):
        return None
    # The target is a cell variable where a sum inside the body reads it.
    names = [name for name in (*code.co_varnames, *code.co_cellvars) if name != ".0"]
    if len(names) != 1:
        return None
    try:
        iterator = frame.f_locals.get(".0")
    except Exception:  # noqa: BLE001 - a frame that will not show its locals
        return None
    if type(iterator).__name__ not in ("range_iterator", "longrange_iterator"):
        return None
    return names[0], iterator.__length_hint__()


class Extreme(_LankySum):
    """The largest or the smallest of a generator's terms, before it is traced.

    lanky captures the binders of ``reduce_max(... for j in D)`` as it does a
    sum's, and the node is a :class:`lanky.terms.Sum` with the operation
    named, ``op``: the tracer lowers it to a :class:`loopty.term.Reduction`
    of that operation, where a sum's is ``"sum"``. :class:`Maximum` and
    :class:`Minimum` are the two.
    """

    op: ClassVar[str] = ""


class Maximum(Extreme):
    """``reduce_max(... for j in D)`` over a symbolic domain."""

    op: ClassVar[str] = "max"


class Minimum(Extreme):
    """``reduce_min(... for j in D)`` over a symbolic domain."""

    op: ClassVar[str] = "min"


class ArgMin(Extreme):
    """``argmin(dom, body)`` over a 1-D finite domain."""

    op: ClassVar[str] = "argmin"


class ArgMax(Extreme):
    """``argmax(dom, body)`` over a 1-D finite domain."""

    op: ClassVar[str] = "argmax"


def argmin(dom_or_gen: Any, body: Callable[[Any], Any] | None = None) -> Any:
    """Index of the smallest value over a 1-D domain.

    Accepts either a generator expression ``argmin(expr for j in dom)`` (matching
    :func:`reduce_sum`, :func:`reduce_min`, and :func:`reduce_max`) or the
    two-argument form ``argmin(dom, lambda j: expr)``.

    Ties are broken deterministically in favour of the first (smallest) index
    using strict ``<``. Supports ``int32``, ``int64``, ``float32``, and
    ``float64`` values across native execution, C, and OpenCL. Refuses empty
    constant ``Fin[0]`` with :class:`ValueError` and complex or boolean bodies
    with :class:`~loopty.TraceError`.
    """
    if body is None:
        return _arg_extreme_gen(dom_or_gen, ArgMin)
    return _arg_extreme(dom_or_gen, body, ArgMin)


def argmax(dom_or_gen: Any, body: Callable[[Any], Any] | None = None) -> Any:
    """Index of the largest value over a 1-D domain.

    Accepts either a generator expression ``argmax(expr for j in dom)`` (matching
    :func:`reduce_sum`, :func:`reduce_min`, and :func:`reduce_max`) or the
    two-argument form ``argmax(dom, lambda j: expr)``.

    Ties are broken deterministically in favour of the first (smallest) index
    using strict ``>``. Supports ``int32``, ``int64``, ``float32``, and
    ``float64`` values across native execution, C, and OpenCL. Refuses empty
    constant ``Fin[0]`` with :class:`ValueError` and complex or boolean bodies
    with :class:`~loopty.TraceError`.
    """
    if body is None:
        return _arg_extreme_gen(dom_or_gen, ArgMax)
    return _arg_extreme(dom_or_gen, body, ArgMax)


def _arg_extreme_gen(gen: Any, node: type[Extreme]) -> Any:
    """Evaluate or trace generator ``argmin(expr for j in dom)`` / ``argmax(...)``."""
    from lanky.prelude import FinType
    from lanky.terms import _drive, _refuse_a_dropped_guard

    name = node.op
    if isinstance(gen, FinType) or (
        type(gen).__name__ in ("Dom", "SymDom") and hasattr(gen, "array")
    ):
        raise TypeError(
            f"{name}(dom, body) expects a body callable as its second argument, "
            f"or pass a generator expression {name}(expr for j in dom)"
        )
    if not isinstance(gen, Iterable):
        raise TypeError(
            f"{name} expects a generator expression (expr for j in dom) or "
            f"(dom, body), got {type(gen).__name__}"
        )

    where = _written(gen)
    unrolled = _over_a_number(gen)
    driven = _drive(gen)
    if driven.binders:
        from loopty.trace import SymDom, TraceError

        if len(driven.binders) != 1:
            raise TraceError(
                f"{name}{where} expects a 1-D Fin[n] or array domain, "
                f"got {len(driven.binders)} loop binders"
            )
        if driven.guard is not None:
            raise TraceError(
                f"{name}{where} does not support filtered generators (if ...); "
                "use where(...) from loopty.math to mask excluded indices"
            )
        (_var, domain_obj) = driven.binders[0]
        if isinstance(domain_obj, SymDom) and domain_obj.pieces is not None:
            raise TraceError(
                f"{name} expects a 1-D Fin[n] domain, not union domain "
                f"{domain_obj.array.name}.dom"
            )
        val_expr = driven.body
        if isinstance(val_expr, bool | np.bool_):
            raise TraceError(
                f"{name} takes integers or real numbers, and was given truth values"
            )
        if isinstance(val_expr, complex | np.complexfloating):
            raise TraceError(
                f"{name} takes integers or real numbers, and was given complex "
                "numbers: complex numbers have no order"
            )
        return node(driven.binders, val_expr, None)

    _refuse_a_dropped_guard(driven, name)
    values = list(driven.values)
    if not values:
        raise ValueError(f"{name}{where} over empty domain has no value")

    if any(isinstance(v, prim.ExpressionNode) for v in values):
        return _unrolled_arg_extreme(values, node, unrolled, where)

    is_min = node.op == "argmin"
    best_idx: int | None = None
    best_val: Any = None
    for idx, val in enumerate(values):
        if isinstance(val, bool | np.bool_):
            from loopty.trace import TraceError

            raise TraceError(
                f"{name} takes integers or real numbers, and was given truth values"
            )
        if isinstance(val, complex | np.complexfloating):
            from loopty.trace import TraceError

            raise TraceError(
                f"{name} takes integers or real numbers, and was given complex "
                "numbers: complex numbers have no order"
            )
        if best_idx is None:
            best_idx = idx
            best_val = val
        elif (val < best_val) if is_min else (val > best_val):
            best_idx = idx
            best_val = val
    assert best_idx is not None
    return best_idx


def _unrolled_arg_extreme(
    values: list[Any],
    node: type[Extreme],
    unrolled: tuple[str, int] | None,
    where: str,
) -> Any:
    """Fold constant-extent generator ``argmin`` / ``argmax`` via ``where``."""
    from loopty.math import where as lp_where
    from loopty.trace import TraceError, _extreme_kind, current_tracer

    name = node.op
    tracer = current_tracer()
    over = f" over {unrolled[0]} in Fin[{unrolled[1]}]" if unrolled else ""
    for value in values:
        kind: str | None = None
        if isinstance(value, bool | np.bool_):
            kind = "b"
        elif isinstance(value, complex | np.complexfloating):
            kind = "c"
        elif tracer is not None and isinstance(value, prim.ExpressionNode):
            kind = _extreme_kind(value, tracer)
        if kind in ("b", "c"):
            given = "truth values" if kind == "b" else "complex numbers"
            raise TraceError(
                f"{name}{over}{where} takes integers or real numbers, and was "
                f"given {given}"
            )
    if len(values) == 1:
        return np.int64(0)
    is_min = node.op == "argmin"
    best_idx: Any = np.int64(0)
    best_val: Any = values[0]
    for idx in range(1, len(values)):
        val = values[idx]
        better = (val < best_val) if is_min else (val > best_val)
        best_idx = lp_where(better, np.int64(idx), best_idx)
        if idx + 1 < len(values):
            best_val = lp_where(better, val, best_val)
    if (
        unrolled is not None
        and len(values) == unrolled[1]
        and isinstance(best_idx, prim.ExpressionNode)
        and tracer is not None
    ):
        tracer.unrolled_sum(best_idx, *unrolled)
    return best_idx


def _arg_binder_hint(body: Callable[[Any], Any]) -> str:
    """Preferred binder name from ``body``'s first parameter, defaulting to ``j``."""
    try:
        params = list(inspect.signature(body).parameters)
    except (TypeError, ValueError):
        return "j"
    if params and params[0].isidentifier():
        return params[0]
    return "j"


def _arg_extreme(dom: Any, body: Callable[[Any], Any], node: type[Extreme]) -> Any:
    """Evaluate or trace ``argmin(dom, body)`` / ``argmax(dom, body)``."""
    from lanky.prelude import Fin as LankyFin
    from lanky.prelude import FinType

    name = node.op
    if not callable(body):
        raise TypeError(
            f"{name}(dom, body) expects a callable body(i), got {type(body).__name__}"
        )

    trace_mod = sys.modules.get("loopty.trace")
    tracer = trace_mod.current_tracer() if trace_mod is not None else None
    is_sym_dom = trace_mod is not None and isinstance(dom, trace_mod.SymDom)

    if tracer is not None or is_sym_dom:
        from lanky.terms import Var

        from loopty.trace import SymDom, TraceError, _normalize_dim, is_isl_keyword

        if isinstance(dom, SymDom):
            if dom.pieces is not None:
                raise TraceError(
                    f"{name} expects a 1-D Fin[n] domain, not union domain "
                    f"{dom.array.name}.dom"
                )
            bound = _normalize_dim(dom.bound)
            if (
                isinstance(bound, int | np.integer)
                and not isinstance(bound, bool)
                and int(bound) <= 0
            ):
                raise ValueError(
                    f"{name} over empty domain Fin[{int(bound)}] has no value"
                )
            domain_obj: Any = dom
        elif isinstance(dom, FinType):
            bound = _normalize_dim(dom.bound)
            if isinstance(bound, int | np.integer) and not isinstance(bound, bool):
                if int(bound) <= 0:
                    raise ValueError(
                        f"{name} over empty domain Fin[{int(bound)}] has no value"
                    )
                domain_obj = LankyFin[int(bound)]
            else:
                domain_obj = LankyFin[bound]
        else:
            raise TypeError(
                f"{name} expects a 1-D Fin[n] or array domain, got {dom!r}"
            )

        hint = _arg_binder_hint(body)
        taken: set[str] = set()
        if tracer is not None:
            taken |= set(tracer.inames)
            taken |= set(tracer.integers - tracer._inames)
            taken |= set(tracer.reflections.names)
            taken |= set(tracer.params)
            taken |= set(tracer.array_types)
        binder_name = hint
        if binder_name in taken or is_isl_keyword(binder_name):
            suffix = 0
            while f"{hint}_{suffix}" in taken or is_isl_keyword(f"{hint}_{suffix}"):
                suffix += 1
            binder_name = f"{hint}_{suffix}"
        var = Var(binder_name)
        val_expr = body(var)
        if isinstance(val_expr, bool | np.bool_):
            raise TraceError(
                f"{name} takes integers or real numbers, and was given truth values"
            )
        if isinstance(val_expr, complex | np.complexfloating):
            raise TraceError(
                f"{name} takes integers or real numbers, and was given complex "
                "numbers: complex numbers have no order"
            )
        return node(((var, domain_obj),), val_expr, None)

    # Native execution
    indices: Sequence[int]
    if isinstance(dom, FinType):
        bound = dom.bound
        if not isinstance(bound, int | np.integer) or isinstance(bound, bool):
            raise TypeError(
                f"{name} cannot iterate symbolic domain {dom!r} natively; "
                "sizes come from data at run time"
            )
        if int(bound) <= 0:
            raise ValueError(
                f"{name} over empty domain Fin[{int(bound)}] has no value"
            )
        indices = range(int(bound))
    elif (
        type(dom).__name__ == "Dom"
        and hasattr(dom, "array")
        and hasattr(dom, "prefix")
    ):
        indices = dom.array._fiber(dom.prefix)
        if len(indices) == 0:
            raise ValueError(f"{name} over empty domain has no value")
    else:
        raise TypeError(
            f"{name} expects a 1-D Fin[n] or array domain, got {dom!r}"
        )

    is_min = node.op == "argmin"
    best_idx: int | None = None
    best_val: Any = None
    for idx in indices:
        val = body(idx)
        if isinstance(val, bool | np.bool_):
            from loopty.trace import TraceError

            raise TraceError(
                f"{name} takes integers or real numbers, and was given truth values"
            )
        if isinstance(val, complex | np.complexfloating):
            from loopty.trace import TraceError

            raise TraceError(
                f"{name} takes integers or real numbers, and was given complex "
                "numbers: complex numbers have no order"
            )
        if best_idx is None:
            best_idx = int(idx)
            best_val = val
        elif (val < best_val) if is_min else (val > best_val):
            best_idx = int(idx)
            best_val = val
    assert best_idx is not None
    return best_idx


def reduce_max(gen: Iterable[Any]) -> Any:
    """The largest of a generator's terms, over a concrete or symbolic domain.

    ``m[i] = reduce_max(s[i, j] for j in Fin[n])``. Natively it is the
    largest term that is not a NaN, as C's ``fmax`` folds it from ``-inf``
    (Python's ``max`` of integers); traced it is a max reduction over the
    generator's domain, which loopy computes the same way. A domain with no
    point is refused, since a maximum of nothing has no value.
    """
    return _extreme(gen, Maximum)


def reduce_min(gen: Iterable[Any]) -> Any:
    """The smallest of a generator's terms: :func:`reduce_max` the other way."""
    return _extreme(gen, Minimum)


def _extreme(gen: Iterable[Any], node: type[Extreme]) -> Any:
    """``node``'s reduction of ``gen``: a term over a symbolic domain, else a number."""
    from lanky.terms import _drive, _refuse_a_dropped_guard

    name = f"reduce_{node.op}"
    where = _written(gen)
    unrolled = _over_a_number(gen)
    driven = _drive(gen)
    if driven.binders:
        return node(driven.binders, driven.body, driven.guard)
    _refuse_a_dropped_guard(driven, name)
    values = list(driven.values)
    if not values:
        binders = _binder_names(gen)
        over = f" over {', '.join(binders)}" if binders else ""
        raise ValueError(
            f"{name}{over}{where} has no terms: the domain it is taken over is "
            f"empty here, and a {_word(node)} of nothing has no value. Keep the "
            "statement where the domain has a point, under an if that says so "
            "(if n > 0:)"
        )
    if any(isinstance(value, prim.ExpressionNode) for value in values):
        return _unrolled_extreme(values, node, unrolled, where)
    return _folded(values, node.op, name)


def _unrolled_extreme(
    values: list[Any],
    node: type[Extreme],
    unrolled: tuple[str, int] | None,
    where: str,
) -> Any:
    """Fold constant-extent ``reduce_max`` / ``reduce_min`` via ``fmax`` / ``fmin``."""
    from loopty.math import fmax, fmin
    from loopty.trace import TraceError, _extreme_kind, current_tracer

    name = f"reduce_{node.op}"
    tracer = current_tracer()
    over = f" over {unrolled[0]} in Fin[{unrolled[1]}]" if unrolled else ""
    for value in values:
        kind: str | None = None
        if isinstance(value, bool | np.bool_):
            kind = "b"
        elif isinstance(value, complex | np.complexfloating):
            kind = "c"
        elif tracer is not None and isinstance(value, prim.ExpressionNode):
            kind = _extreme_kind(value, tracer)
        if kind in ("b", "c"):
            given = "truth values" if kind == "b" else "complex numbers"
            raise TraceError(
                f"{name}{over}{where} takes the {_word(node)} of {given}: "
                "complex numbers have no order, and the largest of truth values "
                "is any(...). Take it of integers or real numbers"
            )
    combine = fmax if node.op == "max" else fmin
    layer = list(values)
    while len(layer) > 1:
        nxt = [
            combine(layer[idx], layer[idx + 1])
            for idx in range(0, len(layer) - 1, 2)
        ]
        if len(layer) % 2:
            nxt.append(layer[-1])
        layer = nxt
    result = layer[0]
    if (
        unrolled is not None
        and len(values) == unrolled[1]
        and isinstance(result, prim.ExpressionNode)
        and tracer is not None
    ):
        tracer.unrolled_sum(result, *unrolled)
    return result


def _word(node: type[Extreme]) -> str:
    return "maximum" if node.op == "max" else "minimum"


def _folded(values: list[Any], op: str, name: str) -> Any:
    """The native value: C's ``fmax`` folded from ``-inf``, or Python's of integers."""
    kinds = set()
    for value in values:
        if isinstance(value, bool | np.bool_):
            kinds.add("b")
        elif isinstance(value, int | np.integer):
            kinds.add("i")
        elif isinstance(value, float | np.floating):
            kinds.add("f")
        else:
            kinds.add("c")
    if kinds & {"b", "c"}:
        given = "truth values" if "b" in kinds else "complex numbers"
        raise TypeError(
            f"{name} takes integers or real numbers, and was given {given}: "
            "complex numbers have no order, and the largest of truth values "
            "is any(...)"
        )
    if kinds == {"i"}:
        pick = builtins.max if op == "max" else builtins.min
        return pick(values)
    step = np.fmax if op == "max" else np.fmin
    folded: Any = -math.inf if op == "max" else math.inf
    with np.errstate(invalid="ignore"):
        for value in values:
            folded = step(folded, value)
    return folded


def _written(gen: Any) -> str:
    """`` at file:line`` of the generator's source, or ``""``."""
    code = getattr(gen, "gi_code", None)
    if code is None:
        return ""
    filename = code.co_filename
    line = code.co_firstlineno
    short = filename.rsplit("/", 1)[-1]
    text = linecache.getline(filename, line).strip()
    shown = f" ({text})" if text and len(text) <= 100 else ""
    return f" at {short}:{line}{shown}"


def _binder_names(gen: Any) -> list[str]:
    """The generator's loop targets, as its code names them."""
    code = getattr(gen, "gi_code", None)
    if code is None:
        return []
    return [
        name for name in (*code.co_varnames, *code.co_cellvars) if name != ".0"
    ]
