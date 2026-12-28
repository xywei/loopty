"""How large and how small the values of a pipeline's stages can get.

A table's entries are known, and the caller says how large the inputs are. From
these :func:`ranges_of` bounds each product and each sum, for each index of a
table's axis on its own, and lists the ones that may leave the normal numbers of
their type. What it cannot bound it names. It never guesses.

A bound has three parts, all powers of two: no value is larger than ``high``, no
value but 0 is smaller than ``low``, and every value is a multiple of ``grid``.
The grid says how small a sum may get when its terms cancel: a sum of multiples
of ``grid``, rounded, is a multiple of ``grid``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.ir import Subscript as _lanky_Subscript
from lanky.ir import Var as _lanky_Var
from lanky.terms import structurally_equal

from loopty.ir.term import ArrType, Reduction, Stmt, Term
from loopty.pipeline.edge_scales import indices_of, shown

if TYPE_CHECKING:
    from loopty.pipeline.arena import Pipeline
from loopty.ir.expr import (
    ADD_TYPES,
    IF_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

__all__ = ["Leaves", "Ranges", "power_text", "ranges_of"]

#: What rounding once may add to a bound, in powers of two; more than 2**-23.
_ROUNDING = 1e-6

#: A larger intermediate table of bounds is reduced to its worst entry.
_MOST = 4_000_000


def power_text(exponent: float) -> str:
    """``2**exponent`` in decimal, also where no float holds it."""
    if not math.isfinite(exponent):
        return "0" if exponent < 0 else "inf"
    decimal = exponent * math.log10(2)
    whole = math.floor(decimal)
    return f"{10 ** (decimal - whole):.1f}e{whole:+03d}"


@dataclass(frozen=True)
class Leaves:
    """A result that may be too large, or subnormal, in the type it is computed in."""

    stage: str
    statement: str
    text: str
    where: str
    dtype: str
    #: The largest or the smallest it may be, as a power of two.
    exponent: float
    large: bool
    #: The place of the stage in the pipeline; two stages may have one name.
    index: int = 0

    def __str__(self) -> str:
        info = np.finfo(self.dtype)
        size = "as large" if self.large else "as small"
        limit = "largest" if self.large else "smallest normal"
        value = info.max if self.large else info.tiny
        return (
            f"{self.text} in {self.stage} ({self.where}) may be {size} as "
            f"{power_text(self.exponent)}; the {limit} {self.dtype} is {value:.1e}"
        )


@dataclass(frozen=True)
class Ranges:
    """What :func:`ranges_of` found: the results that may leave, and the gaps."""

    leaves: tuple[Leaves, ...]
    unknown: tuple[str, ...]


class _Unknown(Exception):
    """Something has no bound; the text says what."""


@dataclass(frozen=True)
class _Bound:
    """Bounds for each value of the named loops, or of an array's axes ``#k``."""

    names: tuple[str, ...]
    high: np.ndarray
    low: np.ndarray
    grid: np.ndarray

    def over(self, names: Sequence[str], sizes: Mapping[str, int]) -> _Bound:
        """These bounds with the axes ``names``, each cut to its size."""
        def laid(part: np.ndarray) -> np.ndarray:
            cut = part[tuple(slice(sizes[name]) for name in self.names)]
            order = np.argsort([names.index(name) for name in self.names]).tolist()
            shape = [sizes[name] if name in self.names else 1 for name in names]
            return cut.transpose(order).reshape(shape)

        return _Bound(tuple(names), *map(laid, (self.high, self.low, self.grid)))

    def worst(self, names: Sequence[str]) -> _Bound:
        """These bounds without the axes ``names``: they hold for all of them."""
        at = tuple(k for k, name in enumerate(self.names) if name in names)
        if not at:
            return self
        return _Bound(
            tuple(name for name in self.names if name not in names),
            self.high.max(axis=at, initial=-np.inf),
            self.low.min(axis=at, initial=np.inf),
            self.grid.min(axis=at, initial=np.inf),
        )

    def renamed(self, names: Mapping[str, str]) -> _Bound:
        return _Bound(
            tuple(names[name] for name in self.names), self.high, self.low, self.grid
        )


def _aligned(first: _Bound, second: _Bound) -> tuple[_Bound, _Bound]:
    sizes: dict[str, int] = {}
    for bound in (first, second):
        for name, size in zip(bound.names, bound.high.shape, strict=True):
            sizes[name] = min(size, sizes.get(name, size))
    while math.prod(sizes.values()) > _MOST:
        largest = max(sizes, key=lambda name: sizes[name])
        first, second = first.worst([largest]), second.worst([largest])
        del sizes[largest]
    names = tuple(sizes)
    return first.over(names, sizes), second.over(names, sizes)


_ZERO = _Bound((), np.array(-np.inf), np.array(np.inf), np.array(np.inf))


def _either(first: _Bound, second: _Bound) -> _Bound:
    first, second = _aligned(first, second)
    return _Bound(
        first.names,
        np.maximum(first.high, second.high),
        np.minimum(first.low, second.low),
        np.minimum(first.grid, second.grid),
    )


def _added(first: _Bound, second: _Bound) -> _Bound:
    first, second = _aligned(first, second)
    grid = np.minimum(first.grid, second.grid)
    alone = np.isinf(first.grid) | np.isinf(second.grid)  # one of them is 0
    return _Bound(
        first.names,
        np.logaddexp2(first.high, second.high) + _ROUNDING,
        np.where(alone, np.minimum(first.low, second.low), grid),
        grid,
    )


def _times(first: _Bound, second: _Bound) -> _Bound:
    first, second = _aligned(first, second)
    zero = np.isinf(first.grid) | np.isinf(second.grid)
    with np.errstate(invalid="ignore"):
        grid = np.where(zero, np.inf, first.grid + second.grid)
        low = np.where(zero, np.inf, first.low + second.low - _ROUNDING)
        high = np.where(zero, -np.inf, first.high + second.high + _ROUNDING)
    return _Bound(first.names, high, np.maximum(low, grid), grid)


def _of_values(values: Any, names: tuple[str, ...] = ()) -> _Bound:
    """The bounds of known numbers, exact."""
    given = np.asarray(values)
    parts = [given.real, given.imag] if given.dtype.kind == "c" else [given]
    if not all(np.isfinite(part).all() for part in parts):
        raise _Unknown("a table holds a value that is not finite")
    bounds = []
    for part in parts:
        mantissa, exponent = np.frexp(np.abs(part.astype(np.float64)))
        there = mantissa != 0
        digits = np.ldexp(mantissa, 53).astype(np.int64)
        trailing = np.frexp((digits & -digits).astype(np.float64))[1] - 1
        with np.errstate(divide="ignore"):
            size = np.log2(mantissa) + exponent
        bounds.append(_Bound(
            names,
            np.where(there, size, -np.inf),
            np.where(there, size, np.inf),
            np.where(there, exponent - 53.0 + trailing, np.inf),
        ))
    out = bounds[0]
    for other in bounds[1:]:
        out = _either(out, other)
        out = _Bound(out.names, out.high + 0.5, out.low, out.grid)
    return out


def _stated(name: str, given: Any, dtype: np.dtype) -> _Bound:
    """The bounds of an input whose nonzero entries lie in ``(smallest, largest)``."""
    try:
        smallest, largest = (float(value) for value in given)
    except (TypeError, ValueError):
        smallest = largest = math.nan
    if not (0 < smallest <= largest < math.inf):
        raise ValueError(
            f"magnitudes[{name!r}] is {given!r}; write the smallest and the largest "
            "absolute value that a nonzero entry has, such as (1e-6, 1.0)"
        )
    digits = np.finfo(dtype).nmant
    low = math.log2(smallest)
    return _Bound(
        (), np.array(math.log2(largest) + _ROUNDING), np.array(low - _ROUNDING),
        np.array(float(math.floor(low)) - digits),
    )


class _Stage:
    """Bounds the statements of one stage, in the order they stand in."""

    def __init__(
        self,
        term: Term,
        label: str,
        arrays: dict[str, _Bound | str],
        sizes: Mapping[str, int],
    ) -> None:
        from loopty.ir.promotion import Promotion

        self.term, self.label, self.arrays = term, label, arrays
        self.sizes, self.types = dict(sizes), Promotion(term)
        self.tables = dict(term.tables)
        self.leaves: list[Leaves] = []
        self.unknown: list[str] = []
        self.stmt: Stmt | None = None

    def count(self, domain: isl.Set, names: Sequence[str]) -> int:
        """At most how many values the loops ``names`` take together."""
        for at, size in enumerate(domain.get_var_names(isl.dim_type.param)):
            if size not in self.sizes:
                raise _Unknown(f"no value for the size {size}; pass sizes={{...}}")
            domain = domain.fix_val(
                isl.dim_type.param, at, isl.Val(self.sizes[size], domain.get_ctx())
            )
        if domain.is_empty():
            return 0
        total = 1
        for at, name in enumerate(domain.get_var_names(isl.dim_type.set)):
            if name in names:
                low, high = domain.dim_min_val(at), domain.dim_max_val(at)
                total *= high.to_python() - low.to_python() + 1
        return total

    def checked(self, expr: Any, bound: _Bound, dtype: Any = None) -> _Bound:
        """``bound``, noted where it leaves the normal numbers of its type."""
        dt = self.types.types(expr)[1] if dtype is None else np.dtype(dtype)
        if dt is None or dt.kind not in "fc":
            dt = np.dtype(np.float64)
        info = np.finfo(dt)
        assert self.stmt is not None
        most = float(np.max(bound.high, initial=-np.inf))
        least = float(np.min(bound.low, initial=np.inf))
        for large, worst, bad in (
            (True, most, most >= info.maxexp),
            (False, least, least < info.minexp),
        ):
            if bad:
                self.leaves.append(Leaves(
                    self.label, self.stmt.id, shown(expr), self.stmt.where,
                    info.dtype.name, worst, large,
                ))
        return bound

    def read(self, node: prim.Subscript) -> _Bound:
        name = node.aggregate.name
        at = indices_of(node)
        if name in self.tables:
            values = self.tables[name].values
            if values.dtype.kind not in "fc":
                raise _Unknown(f"the integers of {name}")
            bound = _of_values(values, tuple(f"#{k}" for k in range(values.ndim)))
        else:
            known = self.arrays.get(name, f"what {name} holds")
            if isinstance(known, str):
                raise _Unknown(known)
            bound = known
        loops: dict[str, str] = {}
        for axis in bound.names:
            index = at[int(axis[1:])]
            if isinstance(index, VAR_TYPES) and index.name not in loops.values():
                loops[axis] = index.name
        return bound.worst([a for a in bound.names if a not in loops]).renamed(loops)

    def bound(self, expr: Any) -> _Bound:
        if prim.is_constant(expr):
            return _of_values(expr)
        if isinstance(expr, SUBSCRIPT_TYPES):
            return self.read(expr)
        if isinstance(expr, VAR_TYPES):
            known = self.arrays.get(expr.name, f"how large {expr.name} is")
            if isinstance(known, str):
                raise _Unknown(known)
            return known
        if isinstance(expr, PRODUCT_TYPES):
            out = self.bound(expr.children[0])
            for child in expr.children[1:]:
                out = self.checked(expr, _times(out, self.bound(child)))
            return out
        if isinstance(expr, ADD_TYPES):
            out = self.bound(expr.children[0])
            for child in expr.children[1:]:
                out = self.checked(expr, _added(out, self.bound(child)))
            return out
        if isinstance(expr, IF_TYPES):
            return _either(self.bound(expr.then), self.bound(expr.else_))
        if isinstance(expr, QUOTIENT_TYPES) and prim.is_constant(expr.denominator):
            below = float(abs(expr.denominator))
            half = math.frexp(below)[0] == 0.5
            top = self.bound(expr.numerator)
            by = math.log2(below)
            low = top.low - by - (0 if half else _ROUNDING)
            digits = np.finfo(self.types.types(expr)[1] or np.float64).nmant
            grid = top.grid - by if half else np.floor(low) - digits
            high = top.high - by + _ROUNDING
            return self.checked(expr, _Bound(top.names, high, low, grid))
        if isinstance(expr, Reduction) and expr.op in ("sum", "max", "min"):
            return self.reduced(expr)
        raise _Unknown(f"how large {shown(expr)} is")

    def reduced(self, expr: Reduction) -> _Bound:
        body = self.bound(expr.body)
        if expr.op != "sum":
            return body.worst(expr.inames)
        return self.checked(expr, self.total(body, expr.domain, expr.inames))

    def total(self, body: _Bound, domain: isl.Set, names: Sequence[str]) -> _Bound:
        """The sum of ``body`` over the loops ``names``."""
        along = [name for name in names if name in body.names]
        rest = [name for name in names if name not in body.names]
        times = self.count(domain, rest) if rest else 1
        if times == 0:
            return _ZERO
        terms = times * math.prod(
            size for name, size in zip(body.names, body.high.shape, strict=True)
            if name in along
        )
        high = body.high
        for at in reversed([body.names.index(name) for name in along]):
            high = np.logaddexp2.reduce(high, axis=at, initial=-np.inf)
        worst = body.worst(along)
        return _Bound(
            worst.names,
            high + math.log2(times) + (terms - 1) * _ROUNDING,
            worst.low if terms <= 1 else worst.grid,
            worst.grid,
        )

    def stored(self, stmt: Stmt, bound: _Bound) -> _Bound:
        """``bound`` over the axes of the array that ``stmt`` stores into."""
        typ = self.term.array_types[stmt.assignee.array]
        names: dict[str, str] = {}
        for k, index in enumerate(stmt.assignee.indices):
            if isinstance(index, VAR_TYPES) and index.name in bound.names:
                extent = self.extent(typ, k)
                if extent is None:
                    continue
                names.setdefault(index.name, f"#{k}")
                at = bound.names.index(index.name)
                short = extent - bound.high.shape[at]
                if short > 0:  # cells this statement does not reach
                    pad = [(0, short if a == at else 0) for a in range(bound.high.ndim)]
                    bound = _Bound(bound.names, *(
                        np.pad(part, pad, constant_values=fill)
                        for part, fill in (
                            (bound.high, -np.inf), (bound.low, np.inf),
                            (bound.grid, np.inf),
                        )
                    ))
        return bound.worst([n for n in bound.names if n not in names]).renamed(names)

    def extent(self, typ: ArrType, axis: int) -> int | None:
        if typ.domain is not None:
            return None
        size = typ.axes[axis]
        if isinstance(size, int | np.integer):
            return int(size)
        if isinstance(size, VAR_TYPES):
            return self.sizes.get(size.name)
        return None

    def run(self) -> None:
        """Bound every statement, and what each array holds after them all."""
        from loopty.ir.flow import statement_accesses

        later = [stmt.assignee.array for stmt in self.term.stmts]
        began: set[str] = set()
        for stmt in self.term.stmts:
            self.stmt, array = stmt, stmt.assignee.array
            to = _lanky_Subscript(_lanky_Var(array), stmt.assignee.indices)
            expr, grows = stmt.expr, False
            if isinstance(expr, ADD_TYPES) and stmt.kind == "accumulate":
                rest = [c for c in expr.children if not self.same(c, to)]
                grows = len(rest) == len(expr.children) - 1
                expr = rest[0] if len(rest) == 1 else type(expr)(tuple(rest))
            read = {
                a[0] for a in statement_accesses(stmt, self.term) if a[2] != "write"
            } - ({array} if grows else set())
            try:
                again = read & set(later)
                if again:
                    raise _Unknown(
                        f"how {sorted(again)[0]} of {self.label} grows, since a "
                        "statement reads it before one that writes it"
                    )
                bound = self.bound(expr)
                if grows:
                    inner = [
                        name for name in stmt.inames
                        if not any(self.same(i, _lanky_Var(name))
                                   for i in stmt.assignee.indices)
                    ]
                    bound = self.total(bound, stmt.domain, inner)
                    before = self.arrays.get(array, f"what {array} holds at first")
                    if isinstance(before, str):
                        raise _Unknown(before)
                    bound = _added(before, self.stored(stmt, bound))
                else:
                    bound = self.stored(stmt, bound)
                    if array in began:
                        before = self.arrays[array]
                        if isinstance(before, str):
                            raise _Unknown(before)
                        bound = _either(before, bound)
                typ = self.term.array_types[array].dtype
                self.arrays[array] = self.checked(to, bound, _float(typ))
            except _Unknown as why:
                self.arrays[array] = str(why)
                self.unknown.append(str(why))
            began.add(array)
            later.pop(0)

    @staticmethod
    def same(one: Any, other: Any) -> bool:
        if isinstance(one, SUBSCRIPT_TYPES) and isinstance(other, SUBSCRIPT_TYPES):
            return structurally_equal(one.aggregate, other.aggregate) and (
                structurally_equal(indices_of(one), indices_of(other))
            )
        return structurally_equal(one, other)


def _float(sort: Any) -> np.dtype:
    """The floating type a sort is held in, ``float64`` for ``Real``."""
    try:
        dtype = np.dtype(sort)
    except TypeError:
        return np.dtype(np.float64)
    return dtype if dtype.kind in "fc" else np.dtype(np.float64)


def ranges_of(
    pipeline: Pipeline,
    magnitudes: Mapping[str, tuple[float, float]],
    sizes: Mapping[str, int],
) -> Ranges:
    """The results of the pipeline that may leave the normal numbers."""
    from loopty.pipeline.arena import _binding_target
    from loopty.pipeline.stage_rewrites import label, source_term

    specs = pipeline.buffer_specs
    known = {
        name for name in (*pipeline.inputs, *pipeline.outputs) if name in specs
    }
    strange = sorted(set(magnitudes) - known)
    if strange:
        raise ValueError(
            f"magnitudes names {strange[0]!r}, and {pipeline.name} has the inputs "
            f"{', '.join(pipeline.inputs)}"
        )
    held: dict[str, _Bound | str] = {}
    for name in known:
        held[name] = (
            _stated(name, magnitudes[name], _float(specs[name].dtype))
            if name in magnitudes
            else f"how large the nonzero entries of {name} are"
        )
    for name in pipeline.internal_buffers:
        held[name] = _ZERO if specs[name].zero_init else f"what {name} holds at first"
    leaves: list[Leaves] = []
    unknown: list[str] = []
    for flat in pipeline._flat_stages:
        name, term = label(flat.stage), source_term(flat.stage)
        plain = {
            p: b for p, b in flat.resolved_args.items() if isinstance(b, str)
        }
        arrays: dict[str, _Bound | str] = {}
        for param in term.param_names:
            _target, _offset, number = _binding_target(flat.resolved_args[param])
            if number is not None and prim.is_constant(number):
                arrays[param] = _of_values(number)
            elif param in plain:
                arrays[param] = held.get(plain[param], f"what {plain[param]} holds")
            else:
                arrays[param] = f"what {name} reads through a view"
        here = {**sizes}
        for own, outer in pipeline._stage_size_maps.get(flat.index, {}).items():
            value = int(outer) if outer.isdigit() else sizes.get(outer)
            if value is not None:
                here[own] = value
        stage = _Stage(term, name, arrays, here)
        stage.run()
        for param, buffer in plain.items():
            if param in flat.term.param_names and buffer in flat.written_buffers:
                held[buffer] = (
                    f"what {buffer} holds after a round of a loop" if flat.loop_stack
                    else arrays[param]
                )
        if flat.loop_stack:
            unknown += [f"what {b} holds after a round of a loop"
                        for b in sorted(flat.written_buffers)]
        leaves += [replace(leaf, index=flat.index) for leaf in stage.leaves]
        unknown += stage.unknown
    return Ranges(tuple(leaves), tuple(dict.fromkeys(unknown)))
