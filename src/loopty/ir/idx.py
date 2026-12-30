"""Index types as isl objects."""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any

from lanky.prelude import Fin as LankyFin
from lanky.prelude import FinType

from loopty import _lazy_module

if TYPE_CHECKING:
    import islpy as isl
    import pymbolic.primitives as prim
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    prim: Any = _lazy_module("pymbolic.primitives", globals(), "prim")
from loopty.ir.expr import (
    ADD_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
    Select,
    render_expr,
)

_names: Any = _lazy_module("loopty.ir.names", globals(), "_names")

__all__ = [
    "Distinct",
    "Fin",
    "Layout",
    "NonAffineLayout",
    "RaggedLayout",
    "Reflections",
    "axis_size",
    "delinearize",
    "is_affine",
    "isl_expr",
    "linearize",
    "normalize",
    "size_params",
    "strides_of",
    "to_set",
    "while_bounded",
]


class _DistinctMeta(type):
    """Metaclass enabling typed value-level ``Distinct[Fin[n]]`` indexing."""

    def __getitem__(cls, sort: Any) -> Distinct:
        if not isinstance(sort, FinType):
            raise TypeError("Distinct takes a finite index sort, such as Fin[n]")
        return cls(sort.bound)


class Distinct(FinType, metaclass=_DistinctMeta):
    """Finite index entries that occur at most once in their array."""

    def __str__(self) -> str:
        return f"Distinct[{super().__str__()}]"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, Distinct) and super().__eq__(other)

    def __hash__(self) -> int:
        return hash((Distinct, self.bound))


class NonAffineLayout(ValueError):
    """Raised when a layout has no quasi-affine isl representation."""


Expression = Any
Axis = Any


def _open_tracer() -> Any:
    """The trace being run, or ``None``, without importing the tracer to ask."""
    trace = sys.modules.get("loopty.ir.trace")
    return None if trace is None else trace.current_tracer()


class _TracedFin(FinType):
    def __iter__(self):
        """Select the reduction binder or the statement loop at the first point."""
        from loopty.ir.trace import _loop_targets, current_tracer

        tracer = current_tracer()
        if tracer is None:
            return iter(LankyFin[self.bound])
        # Capture loop targets at GET_ITER time so CPython 3.12.12+ FOR_ITER_GEN
        # f_lasti shifts onto inline CACHE slots never drop the source loop name.
        iter_names = _loop_targets(sys._getframe(1))
        return self._iter_traced(tracer, iter_names)

    def _iter_traced(self, tracer: Any, iter_names: tuple[str, ...] | None):
        from lanky.terms import current_trace

        from loopty.ir.trace import _location, _loop_targets

        frame = sys._getframe(1)
        owner = object()
        binder_trace = current_trace()
        if binder_trace is not None:
            try:
                yield tracer.bind(owner, binder_trace, self, _location(frame))
            finally:
                tracer.release(owner)
            return
        names = _loop_targets(frame) or iter_names
        bound = self.bound
        guard = tracer.guard()
        if guard is not None:
            # Entering a loop in a skipped branch does not evaluate its count.
            # The bound initializer retains the source evaluation point.
            bound = Select(guard, bound, 0)
        point = tracer.enter_loop(bound, names[0] if names else None, owner, frame)
        try:
            yield point
        finally:
            tracer.leave_loop(owner, frame)

    def __reversed__(self):
        """``n - 1, ..., 0``. The loop counts its steps up, as every loop does."""
        if _open_tracer() is None:
            return reversed(range(self.bound))
        return _Downward(self)


class _LoopFin(_TracedFin):
    """``Fin.loop(n)``: a loop in the kernel, also for a fixed count."""


def _refuse_a_sum(frame: Any) -> None:
    """A binder of a sum is one point of a set, and a set has no last point."""
    from lanky.terms import current_trace

    from loopty.ir.trace import TraceError, _location

    if current_trace() is not None:
        raise TraceError(
            f"a sum at {_location(frame)} runs over a reversed loop, and a sum "
            "has no direction: write it without reversed()"
        )


class _Downward:
    """The iterator of ``reversed(Fin[n])`` in a trace: one generic point."""

    def __init__(self, domain: _TracedFin) -> None:
        self.domain = domain
        self.done = False

    def __iter__(self) -> _Downward:
        return self

    def __next__(self) -> Any:
        from loopty.ir.trace import _loop_targets, current_tracer

        tracer = current_tracer()
        frame = sys._getframe(1)
        if self.done:
            tracer.leave_loop(self, frame)
            raise StopIteration
        self.done = True
        _refuse_a_sum(frame)
        names = _loop_targets(frame)
        bound = self.domain.bound
        guard = tracer.guard()
        count = bound if guard is None else Select(guard, bound, 0)
        step = tracer.enter_loop(count, names[0] if names else None, self, frame)
        return bound - 1 - step


class _UnrolledFin(FinType):
    """``Fin[4]`` written in a kernel body: Python walks its points.

    The points and what they record are those of lanky's ``Fin``. Walking them
    in a ``for`` statement also tells the trace how many statements the loop
    recorded, for :func:`loopty.ir.trace.unrolling.report`.
    """

    def __iter__(self):
        from lanky.terms import current_trace

        tracer = _open_tracer()
        points = super().__iter__()
        if tracer is None or tracer.inlining or current_trace() is not None:
            return points
        from loopty.ir.trace.unrolling import walk

        return walk(tracer, self.bound, points, sys._getframe(1))

    def __reversed__(self):
        """The points from the last to the first, written out as ``Fin[4]`` is.

        A long unrolling is not reported here: the ``for`` has not started yet.
        """
        if _open_tracer() is not None:
            _refuse_a_sum(sys._getframe(1))
        return reversed(range(self.bound))


class _FinMeta(type):
    """Metaclass enabling typed value-level ``Fin[n]`` / ``Fin[2]`` indexing."""

    def __getitem__(cls, bound: Any) -> FinType:
        if isinstance(bound, Integral):
            plain = LankyFin[int(bound)]
            return plain if _open_tracer() is None else _UnrolledFin(plain.bound)
        from loopty.ir.trace import current_tracer

        if current_tracer() is not None and isinstance(bound, EXPR_NODE_TYPES):
            return _TracedFin(bound)
        return LankyFin[bound]


class Fin(metaclass=_FinMeta):
    """Finite index domain ``0 .. k - 1`` with explicit unroll vs. IR-loop control.

    Choose the spelling based on whether a fixed integer bound ``k`` should stay
    a real loop in the IR or unroll at trace time in Python:

    +--------------------+---------------------------+------------------------------+
    | Spelling           | Concrete ``int`` bound    | Symbolic ``Dim`` bound       |
    +====================+===========================+==============================+
    | ``Fin[k]``         | Trace-time Python unroll  | Real IR loop (``0<=i<k``)    |
    |                    | (warns if many copies)    |                              |
    +--------------------+---------------------------+------------------------------+
    | ``Fin.loop(k)``    | **Always a real IR loop** | Real IR loop (``0<=i<k``)    |
    |                    | (compact IR, no quota hit)|                              |
    +--------------------+---------------------------+------------------------------+
    | ``Fin.unrolled(k)``| Explicit trace unroll     | ``TypeError`` (fixed ``int``)|
    |                    | (no warning on large k)   |                              |
    +--------------------+---------------------------+------------------------------+

    When to use / Gotchas:
        - Use ``Fin[n]`` for symbolic dimensions ``n = dims("n")[0]`` and array
          shape annotations (``Arr[Fin[n], Real]``).
        - Use ``Fin.loop(k)`` for concrete-int loops (SIMD lanes ``vec_w=8/16``,
          fixed-step recurrences, small matrix axes). Writing ``for i in Fin[16]:``
          duplicates the body 16x in Python, bloats IR, triggers
          :class:`~loopty.PerformanceWarning`, and can exhaust ISL op quota.
        - Use ``Fin.unrolled(k)`` only for tiny fixed counts where the body
          needs ``i`` as a Python ``int`` (e.g. indexing a Python list of
          weights). Unbound ``Fin[d]`` in a signature raises at trace time.

    Example::

        from loopty import Arr, Fin, Real, dims, kernel

        (n,) = dims("n")

        @kernel
        def scale_lanes(x: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Fin[8], Real]):
            for i in Fin[n]:
                for lane in Fin.loop(8):   # real IR loop (auto-vectorizable)
                    y[i, lane] = 2.0 * x[i, lane]

    Evidence:
        ``ISL-decided`` (every ``Fin`` bound emits ``0 <= i < k`` domain
        constraints checked by :class:`~loopty.IslOracle`).
    """

    @staticmethod
    def loop(bound: Any) -> FinType:
        """Iterate ``0 .. bound - 1`` as a **real IR loop**, even for concrete ``int``.

        When to use / Gotchas:
            - Default choice for any fixed-count loop (``vec_w=8/16``, fixed
              quadrature/recurrence steps) so IR stays compact, ISL op quota
              does not blow up, and ``Schedule``/Loopy/C can vectorize or tile
              the loop cleanly.
            - Unlike ``Fin[k]`` / ``Fin.unrolled(k)``, the loop variable is a
              symbolic index term (not a Python ``int``), so it cannot index a
              plain Python ``list``; use a ``@table`` or ``Arr`` instead.

        Example::

            for lane in Fin.loop(8):
                y[i, lane] = a[i, lane] + b[i, lane]

        Evidence:
            ``ISL-decided`` (single Presburger loop domain ``0 <= i < bound``).
        """
        if isinstance(bound, Integral) and not isinstance(bound, bool):
            if bound < 0:
                raise ValueError("Fin.loop needs a nonnegative count")
            return _LoopFin(int(bound))
        if isinstance(bound, EXPR_NODE_TYPES):
            return Fin[bound] if _open_tracer() is None else _LoopFin(bound)
        raise TypeError("Fin.loop needs an integer or symbolic count")

    @staticmethod
    def unrolled(count: Any) -> FinType:
        """Explicitly unroll ``0 .. count - 1`` at trace time without warning.

        When to use / Gotchas:
            - Use only for tiny fixed counts where the loop body genuinely
              needs a Python ``int`` (e.g. selecting from a Python tuple of
              arrays or coefficients, or unrolling 2-3 spatial dimensions).
            - Duplicates the traced body ``count`` times; prefer
              :meth:`Fin.loop` + ``Schedule.unroll(...)`` for numerical loops so
              ISL verifies one compact loop instead of ``count`` copies.
            - Raises ``TypeError`` on symbolic ``Dim`` bounds (write ``Fin[n]``).

        Example::

            weights = (0.25, 0.5, 0.25)
            for k in Fin.unrolled(3):
                acc = acc + weights[k] * x[i + k]

        Evidence:
            ``ISL-decided`` (each emitted copy is individually checked by ISL).
        """
        if not isinstance(count, Integral) or isinstance(count, bool):
            raise TypeError(
                "Fin.unrolled needs a fixed integer count, such as "
                "Fin.unrolled(4). A size known only when the kernel is called "
                "stays a loop: write Fin[n]"
            )
        if count < 0:
            raise ValueError("Fin.unrolled needs a nonnegative count")
        return LankyFin[int(count)]


def _eval_while_cond(cond: Any) -> Any:
    """Evaluate a ``while_bounded`` condition callable (supporting double-wrapped)."""
    val = (
        cond()
        if callable(cond) and not isinstance(cond, EXPR_NODE_TYPES)
        else cond
    )
    if callable(val) and not isinstance(val, EXPR_NODE_TYPES):
        val = val()
    return val


class _WhileBoundedIterator:
    """Tracer iterator for ``for step in while_bounded(max_steps, cond):``."""

    def __init__(self, max_steps: Any, cond: Any) -> None:
        self.max_steps = max_steps
        self.cond = cond
        self.done = False

    def __iter__(self) -> _WhileBoundedIterator:
        return self

    def __next__(self) -> Any:
        import numpy as np

        from loopty.ir.trace import _location, _loop_targets, current_tracer
        from loopty.math import where

        tracer = current_tracer()
        assert tracer is not None
        frame = sys._getframe(1)
        if self.done:
            tracer.leave_loop(self, frame)
            raise StopIteration
        self.done = True
        _refuse_a_sum(frame)
        wb_active = tracer.scoped_temporary(
            (1,),
            np.int8,
            frame,
            memory="private",
            init=1,
            caller="while_bounded()",
            name_hint="wb_active",
        )
        names = _loop_targets(frame)
        guard = tracer.guard()
        from lanky.ir import Comparison, LogicalAnd

        count = self.max_steps if guard is None else Select(guard, self.max_steps, 0)
        step = tracer.enter_loop(count, names[0] if names else None, self, frame)
        cond_expr = _eval_while_cond(self.cond)
        if isinstance(cond_expr, bool | np.bool_):
            cond_bool: Any = Comparison(1 if cond_expr else 0, "!=", 0)
        elif isinstance(
            cond_expr,
            COMPARISON_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES | LOGICAL_NOT_TYPES,
        ):
            cond_bool = cond_expr
        else:
            cond_bool = Comparison(cond_expr, "!=", 0)
        latch_cond = LogicalAnd(
            (Comparison(wb_active[0], "!=", 0), cond_bool)
        )
        wb_active[0] = where(latch_cond, np.int8(1), np.int8(0))
        tracer.attach_loop_guard(
            Comparison(wb_active[0], "!=", 0),
            _location(frame),
        )
        return step


class _WhileBounded:
    """Iterable returned by :func:`while_bounded`."""

    __slots__ = ("max_steps", "cond")

    def __init__(self, max_steps: Any, cond: Any) -> None:
        self.max_steps = max_steps
        self.cond = cond

    def __iter__(self) -> Any:
        if _open_tracer() is not None:
            return _WhileBoundedIterator(self.max_steps, self.cond)
        return self._native_iter()

    def _native_iter(self) -> Any:
        for step in range(int(self.max_steps)):
            if not bool(_eval_while_cond(self.cond)):
                break
            yield step


def while_bounded(max_steps: Any, cond: Any) -> _WhileBounded:
    """Statically bounded step loop with dynamic early-exit condition ``cond``.

    Enables data-dependent stack traversal (e.g. ``while_bounded(max_steps,
    top[0] > 0)`` or ``while_bounded(max_steps, lambda: top[0] > 0)``) inside
    ``@kernel`` bodies while preserving static termination (``0 <= step <
    max_steps``) and ISL in-bounds verification.
    """
    if isinstance(max_steps, Integral) and not isinstance(max_steps, bool):
        if int(max_steps) < 0:
            raise ValueError("while_bounded needs a nonnegative max_steps")
        bound: Any = int(max_steps)
    elif isinstance(max_steps, EXPR_NODE_TYPES):
        bound = max_steps
    else:
        raise TypeError("while_bounded needs an integer or symbolic max_steps")
    if _open_tracer() is None and not callable(cond):
        raise TypeError(
            "while_bounded(max_steps, cond) outside a @kernel requires a "
            "zero-argument callable such as `lambda: top[0] > 0` so the "
            "condition is re-evaluated on every step"
        )
    return _WhileBounded(bound, cond)


def translation_offset(
    expr: Any, axis: str, error: type[ValueError] = ValueError
) -> int:
    """Accept only x + integer constants; no modular or scaled index is a shift."""

    def parts(node: Any) -> tuple[int, int]:
        if isinstance(node, VAR_TYPES) and node.name == axis:
            return 1, 0
        if type(node) is int and -(2**31) <= node < 2**31:
            return 0, node
        if isinstance(node, ADD_TYPES):
            children = [parts(child) for child in node.children]
            return sum(x for x, _ in children), sum(k for _, k in children)
        raise error(f"index {expr} is outside translation of {axis}")

    count, delta = parts(expr)
    if count != 1:
        raise error(f"index {expr} does not translate the loop coordinate {axis}")
    return delta


def axis_size(axis: Axis) -> Any:
    """Return the size of one axis, given ``Fin[n]``, an int, or a term."""
    if isinstance(axis, int | EXPR_NODE_TYPES):
        return axis
    for attr in ("size", "n", "bound"):
        size = getattr(axis, attr, None)
        if size is not None:
            return size
    raise TypeError(f"not an axis: {axis!r}")


def _product_factors(expr: Any) -> tuple[Any, ...]:
    """Flatten nested products into a tuple of factors."""
    if isinstance(expr, PRODUCT_TYPES):
        out: list[Any] = []
        for child in expr.children:
            out.extend(_product_factors(child))
        return tuple(out)
    return (expr,)


def normalize(shape: Sequence[Axis]) -> tuple[Fin, ...]:
    """Split every product axis, so ``Fin[a*b]`` becomes ``Fin[a] x Fin[b]``."""
    out: list[Fin] = []
    for axis in shape:
        size = axis_size(axis)
        factors = _product_factors(size)
        if len(factors) == 1:
            out.append(Fin[size])
            continue
        # Fold the numeric factors together; each symbolic factor gets an axis.
        constant = 1
        symbolic: list[Any] = []
        for factor in factors:
            if isinstance(factor, int):
                constant *= factor
            else:
                symbolic.append(factor)
        if constant != 1:
            out.append(Fin[constant])
        out.extend(Fin[f] for f in symbolic)
    return tuple(out)


def is_affine(expr: Any) -> bool:
    """Is ``expr`` quasi-affine, hence writable as an isl constraint?"""
    if isinstance(expr, int):
        return True
    if isinstance(expr, VAR_TYPES):
        return True
    if isinstance(expr, ADD_TYPES):
        return all(is_affine(child) for child in expr.children)
    if isinstance(expr, PRODUCT_TYPES):
        non_constant = [c for c in expr.children if not isinstance(c, int)]
        if len(non_constant) > 1:
            return False
        return all(is_affine(child) for child in expr.children)
    if isinstance(expr, FLOORDIV_TYPES | REMAINDER_TYPES):
        denominator = expr.denominator
        return (
            isinstance(denominator, int)
            and denominator > 0
            and is_affine(expr.numerator)
        )
    return False


def isl_expr(expr: Any) -> str:
    """Render a quasi-affine term in isl's input syntax."""
    if isinstance(expr, int):
        return str(expr)
    if isinstance(expr, VAR_TYPES):
        return expr.name
    if isinstance(expr, FLOORDIV_TYPES):
        return f"floord({isl_expr(expr.numerator)}, {isl_expr(expr.denominator)})"
    if isinstance(expr, REMAINDER_TYPES):
        return f"(({isl_expr(expr.numerator)}) % {isl_expr(expr.denominator)})"
    if isinstance(expr, ADD_TYPES):
        return "(" + " + ".join(isl_expr(c) for c in expr.children) + ")"
    if isinstance(expr, PRODUCT_TYPES):
        return "(" + " * ".join(isl_expr(c) for c in expr.children) + ")"
    raise NonAffineLayout(f"cannot render {expr!r} in isl syntax")


def _reflected_name(expr: Any) -> str:
    """The *preferred spelling* of the parameter standing for a non-affine term."""
    stem = re.sub(r"\W+", "_", render_expr(expr)).strip("_") or "x"
    return f"nl_{stem}"


def _structural_key(expr: Any) -> str:
    """The identity of a reflected term: two terms share a parameter iff equal."""
    return render_expr(expr)


class Reflections:
    """The non-affine terms of one term, and the isl parameter each stands for."""

    __slots__ = ("_by_key", "_exprs", "_reserved", "fibers")

    def __init__(self, reserved: Iterable[str] = ()) -> None:
        self._reserved: set[str] = set(reserved)
        self._by_key: dict[str, str] = {}
        self._exprs: dict[str, Any] = {}
        self.fibers: set[tuple[str, str]] = set()

    def reserve(self, names: Iterable[str]) -> None:
        """Forbid these names to future allocations."""
        self._reserved.update(names)

    def taken(self, name: str) -> bool:
        """Whether ``name`` is reserved or already stands for a term."""
        return name in self._reserved or name in self._exprs

    def adopt(self, name: str, expr: Any) -> str:
        """Record a name that was already allocated for ``expr``."""
        self._by_key[_structural_key(expr)] = name
        self._exprs[name] = expr
        return name

    def symbol(self, expr: Any) -> str:
        """The parameter standing for ``expr``, allocating one if it has none."""
        key = _structural_key(expr)
        existing = self._by_key.get(key)
        if existing is not None:
            return existing
        base = _reflected_name(expr)
        name = base
        suffix = 2
        while name in self._reserved or name in self._exprs:
            name = f"{base}_{suffix}"
            suffix += 1
        return self.adopt(name, expr)

    def items(self) -> tuple[tuple[str, Any], ...]:
        """Every allocated parameter with the term it stands for."""
        return tuple(self._exprs.items())

    @property
    def names(self) -> tuple[str, ...]:
        """Every allocated parameter name, in allocation order."""
        return tuple(self._exprs)

    def get(self, name: str) -> Any:
        """The term parameter ``name`` stands for, or ``None``."""
        return self._exprs.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._exprs

    def __repr__(self) -> str:
        inner = ", ".join(f"{name}={expr}" for name, expr in self._exprs.items())
        return f"Reflections({inner})"


def size_params(sizes: Iterable[Any]) -> tuple[str, ...]:
    """Free variable names occurring in a collection of sizes, sorted."""
    from loopty.ir.visitor import expr_vars

    names: set[str] = set()
    for size in sizes:
        if isinstance(size, int):
            continue
        names.update(expr_vars(size))
    return tuple(sorted(names))


def _bound_string(
    size: Any, reflected: dict[str, Any], table: Reflections
) -> str:
    """isl text for an axis bound, reflecting it as a parameter if non-affine."""
    if is_affine(size):
        return isl_expr(size)
    name = table.symbol(size)
    reflected[name] = size
    return name


def to_set(
    shape: Sequence[Axis],
    params: Sequence[str] = (),
    names: Sequence[str] | None = None,
    reflections: Reflections | None = None,
) -> isl.Set:
    """The isl set of index tuples of ``shape``."""
    sizes = [axis_size(axis) for axis in shape]
    if names is None:
        # Clear of every size and parameter: isl reads a dimension spelled
        # like a parameter as that parameter (loopty.ir.names), so i0 over
        # Fin[i0] would be cut by 0 <= i0 < i0 and have no points.
        avoid = {*size_params(sizes), *params}
        prefix = "i"
        while any(f"{prefix}{k}" in avoid for k in range(len(sizes))):
            prefix = f"{prefix}_"
        names = tuple(f"{prefix}{k}" for k in range(len(sizes)))
    if len(names) != len(sizes):
        raise ValueError(f"{len(names)} names for {len(sizes)} axes")

    table = reflections
    if table is None:
        table = Reflections([*size_params(sizes), *params, *names])
    reflected: dict[str, Any] = {}
    bounds = [_bound_string(size, reflected, table) for size in sizes]
    # Only the sizes that survived as affine text contribute their free names;
    # a reflected size hides its own names behind the fresh parameter.
    affine_sizes = [size for size in sizes if is_affine(size)]

    param_names = list(dict.fromkeys([*size_params(affine_sizes), *params, *reflected]))
    head = f"[{', '.join(param_names)}] -> " if param_names else ""
    if not sizes:
        return isl.Set(f"{head}{{ [] }}")
    dims = ", ".join(names)
    constraints = " and ".join(
        f"0 <= {name} < {bound}" for name, bound in zip(names, bounds, strict=True)
    )
    return _names.check_names(
        isl.Set(f"{head}{{ [{dims}] : {constraints} }}"),
        f"the index tuples of {', '.join(str(size) for size in sizes)}",
    )


def _mul(a: Any, b: Any) -> Any:
    """Multiply, folding the integer cases so strides stay literals when they can."""
    if isinstance(a, int) and isinstance(b, int):
        return a * b
    if isinstance(a, int) and not isinstance(a, bool) and a == 1:
        return b
    if isinstance(b, int) and not isinstance(b, bool) and b == 1:
        return a
    return a * b


def _floordiv(a: Any, b: Any) -> Any:
    """Floor division, folded when both sides are integer literals."""
    if isinstance(a, int) and isinstance(b, int):
        return a // b
    from lanky.ir import FloorDiv

    return FloorDiv(a, b)


def _mod(a: Any, b: Any) -> Any:
    """Remainder, folded when both sides are integer literals."""
    if isinstance(a, int) and isinstance(b, int):
        return a % b
    from lanky.ir import Remainder

    return Remainder(a, b)


def strides_of(shape: Sequence[Axis], order: str = "C") -> tuple[Any, ...]:
    """Strides of a dense layout, in units of elements."""
    sizes = [axis_size(axis) for axis in shape]
    strides: list[Any] = [1] * len(sizes)
    if order == "C":
        for k in range(len(sizes) - 2, -1, -1):
            strides[k] = _mul(strides[k + 1], sizes[k + 1])
    elif order == "F":
        for k in range(1, len(sizes)):
            strides[k] = _mul(strides[k - 1], sizes[k - 1])
    else:
        raise ValueError(f"order must be 'C' or 'F', not {order!r}")
    return tuple(strides)


def linearize(indices: Sequence[Any], shape: Sequence[Axis], order: str = "C") -> Any:
    """The flat address of an index tuple under a dense layout."""
    strides = strides_of(shape, order)
    if len(indices) != len(strides):
        raise ValueError(f"{len(indices)} indices for {len(strides)} axes")
    total: Any = 0
    for index, stride in zip(indices, strides, strict=True):
        term = _mul(index, stride)
        total = (
            term
            if isinstance(total, int) and not isinstance(total, bool) and total == 0
            else total + term
        )
    return total


def delinearize(flat: Any, shape: Sequence[Axis], order: str = "C") -> tuple[Any, ...]:
    """Recover the index tuple from a flat address."""
    strides = strides_of(shape, order)
    sizes = [axis_size(axis) for axis in shape]
    # The axis with the largest stride needs no remainder: the flat address is
    # already below its extent, and leaving the modulo out keeps the term affine
    # when the other sizes are literals.
    outermost = 0 if order == "C" else len(sizes) - 1
    out: list[Any] = []
    for k, (stride, size) in enumerate(zip(strides, sizes, strict=True)):
        quotient = (
            flat
            if isinstance(stride, int) and not isinstance(stride, bool) and stride == 1
            else _floordiv(flat, stride)
        )
        out.append(quotient if k == outermost else _mod(quotient, size))
    return tuple(out)


@dataclass(frozen=True)
class Layout:
    """A dense layout: the affine map from an index tuple to a flat address."""

    shape: tuple[Axis, ...]
    order: str = "C"

    @property
    def strides(self) -> tuple[Any, ...]:
        """Element strides, outermost axis first."""
        return strides_of(self.shape, self.order)

    @property
    def sizes(self) -> tuple[Any, ...]:
        """Axis sizes, outermost first."""
        return tuple(axis_size(axis) for axis in self.shape)

    def flat_index(self, indices: Sequence[Any]) -> Any:
        """The flat address of ``indices`` as a term."""
        return linearize(indices, self.shape, self.order)

    def delinearize(self, flat: Any) -> tuple[Any, ...]:
        """The index tuple of a flat address, as terms."""
        return delinearize(flat, self.shape, self.order)

    def domain(self, params: Sequence[str] = ()) -> isl.Set:
        """The isl set of index tuples this layout is defined on."""
        return to_set(self.shape, params)

    def to_map(self, params: Sequence[str] = ()) -> isl.Map:
        """The isl map from index tuple to flat address."""
        strides = self.strides
        if not all(isinstance(stride, int) for stride in strides):
            raise NonAffineLayout(
                f"layout {self} has symbolic strides {strides}; isl cannot "
                "multiply an index by an unknown. Instantiate the sizes, or "
                "reason on the index tuple instead of the address."
            )
        domain = self.domain(params)
        names = list(domain.get_var_names(isl.dim_type.set))
        terms = " + ".join(
            f"{stride}*{name}" if stride != 1 else name
            for name, stride in zip(names, strides, strict=True)
        )
        param_names = domain.get_var_names(isl.dim_type.param)
        head = f"[{', '.join(param_names)}] -> " if param_names else ""
        dims = ", ".join(names)
        flat = terms if terms else "0"
        universe = isl.Map(f"{head}{{ [{dims}] -> [{flat}] }}")
        return _names.check_names(
            universe.intersect_domain(domain),
            f"the layout {self}",
            positional=(isl.dim_type.out,),
        )


@dataclass(frozen=True)
class RaggedLayout:
    """A ragged layout: row ``r`` starts at ``offsets[r]`` in a flat buffer."""

    offsets: tuple[int, ...]
    name: str = "off"

    def __post_init__(self) -> None:
        if len(self.offsets) < 1:
            raise ValueError("offsets must have at least one entry")
        if any(b < a for a, b in zip(self.offsets, self.offsets[1:], strict=False)):
            raise ValueError(f"offsets must be non-decreasing: {self.offsets}")

    @property
    def nrows(self) -> int:
        """Number of rows (the extent of the outer axis)."""
        return len(self.offsets) - 1

    @property
    def counts(self) -> tuple[int, ...]:
        """Per-row counts, the differences of the offsets."""
        return tuple(
            b - a for a, b in zip(self.offsets, self.offsets[1:], strict=False)
        )

    @property
    def total(self) -> int:
        """Number of stored elements."""
        return self.offsets[-1]

    def flat_index(self, row: Any, column: Any) -> Any:
        """The flat address of ``(row, column)`` as a term: ``off[r] + j``."""
        import pymbolic.primitives as prim
        from lanky.ir import Subscript, Var

        if isinstance(row, prim.ExpressionNode) or isinstance(
            column, prim.ExpressionNode
        ):
            return prim.Subscript(prim.Variable(self.name), row) + column
        return Subscript(Var(self.name), row) + column

    def to_set(self) -> isl.Set:
        """The isl set ``{ [r, j] : 0 <= r < nrows and 0 <= j < cnt[r] }``."""
        pieces = [
            f"[{r}, j] : 0 <= j < {count}"
            for r, count in enumerate(self.counts)
            if count > 0
        ]
        if not pieces:
            return isl.Set("{ [r, j] : 1 = 0 }")
        return isl.Set("{ " + "; ".join(pieces) + " }")

    def to_map(self) -> isl.Map:
        """The isl map ``{ [r, j] -> [off[r] + j] }`` over the ragged domain."""
        pieces = [
            f"[{r}, j] -> [{self.offsets[r]} + j] : 0 <= j < {count}"
            for r, count in enumerate(self.counts)
            if count > 0
        ]
        if not pieces:
            return isl.Map("{ [r, j] -> [a] : 1 = 0 }")
        return isl.Map("{ " + "; ".join(pieces) + " }")
