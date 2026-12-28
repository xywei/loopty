"""Where a packed cell is stored, as a formula in place of a table of row starts.

``Schedule.pack`` stores an array over a domain row after row, in lexicographic
order. A cell's place is then the number of cells before it. For a triangle, a band
from the diagonal, a block triangle, or a stack of them, that number is a polynomial
in the cell's indices and the sizes, and :func:`packed_place` finds it.

Two questions are decided for every size, and where one fails there is no formula and
the table stays:

- isl decides that the values an index takes, the ones before it fixed, are an
  interval whose ends are one affine expression each. The outermost one may stop at
  any size, as at the smaller of two.
- Exact polynomial arithmetic decides that the count of cells before a row is a
  running sum: nothing comes before the first row, and the next row starts where this
  one ends.

That rows laid end to end use every place of the buffer once is then an induction over
the rows. Lanky has it with a proof, as ``lanky.known.rows_covered_once``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any

import islpy as isl

from loopty import _lazy_module
from loopty.ir.domain import Polyhedron, dimension_names

_isl_quota: Any = _lazy_module("loopty.verify.isl_quota", globals(), "_isl_quota")

__all__ = ["PackedPlace", "packed_place", "place_fact"]

#: A polynomial with rational coefficients: ``{(("m", 2), ("n", 1)): c}`` is c m² n.
Polynomial = dict[tuple[tuple[str, int], ...], Fraction]


def _plus(one: Polynomial, other: Polynomial, times: Fraction | int = 1) -> Polynomial:
    out = dict(one)
    for key, value in other.items():
        out[key] = out.get(key, Fraction(0)) + times * value
    return {key: value for key, value in out.items() if value}


def _times(one: Polynomial, other: Polynomial) -> Polynomial:
    out: Polynomial = {}
    for first, a in one.items():
        for second, b in other.items():
            powers = dict(first)
            for name, power in second:
                powers[name] = powers.get(name, 0) + power
            key = tuple(sorted(powers.items()))
            out[key] = out.get(key, Fraction(0)) + a * b
    return {key: value for key, value in out.items() if value}


def _constant(value: Fraction | int) -> Polynomial:
    return {(): Fraction(value)} if value else {}


def _at(found: Polynomial, name: str, value: Polynomial) -> Polynomial:
    """``found`` with the polynomial ``value`` in place of ``name``."""
    out: Polynomial = {}
    for key, coefficient in found.items():
        term = {tuple(k for k in key if k[0] != name): coefficient}
        for _ in range(dict(key).get(name, 0)):
            term = _times(term, value)
        out = _plus(out, term)
    return out


def _running(found: Polynomial, name: str) -> Polynomial:
    """A polynomial S with S(name + 1) - S(name) equal to ``found``."""
    left, out = dict(found), Polynomial()
    after = {((name, 1),): Fraction(1), (): Fraction(1)}
    while left:
        # The difference of x**(k + 1) leads with (k + 1) x**k: take the highest
        # power away, and lower powers are left.
        key = max(left, key=lambda key: dict(key).get(name, 0))
        power = dict(key).get(name, 0)
        raised = tuple(sorted({**dict(key), name: power + 1}.items()))
        term = {raised: left[key] / (power + 1)}
        out = _plus(out, term)
        left = _plus(left, _plus(_at(term, name, after), term, -1), -1)
    return out


def _is_running_sum(before: Polynomial, count: Polynomial, name: str,
                    first: Polynomial) -> bool:
    """Whether ``before`` is 0 at ``first`` and grows by ``count`` at each step."""
    after = {((name, 1),): Fraction(1), (): Fraction(1)}
    step = _plus(_at(before, name, after), before, -1)
    return not _at(before, name, first) and step == count


def _affine(ends: isl.PwAff, names: Sequence[str]) -> Polynomial | None:
    """The one affine expression ``ends`` is, its coefficients whole, or ``None``."""
    pieces = ends.coalesce().get_pieces()
    if len(pieces) != 1:
        return None
    aff = pieces[0][1]
    if aff.dim(isl.dim_type.div):
        return None
    values = [((), aff.get_constant_val())]
    for k in range(aff.dim(isl.dim_type.param)):
        name = aff.get_dim_name(isl.dim_type.param, k)
        values.append((((name, 1),), aff.get_coefficient_val(isl.dim_type.param, k)))
    for k in range(aff.dim(isl.dim_type.in_)):
        value = aff.get_coefficient_val(isl.dim_type.in_, k)
        values.append((((names[k], 1),), value))
    if any(not value.is_int() for _key, value in values):
        return None
    return {key: Fraction(v.to_python()) for key, v in values if not v.is_zero()}


def _ends(
    points: isl.Set, names: Sequence[str]
) -> tuple[Polynomial, Polynomial | None] | None:
    """The first and the last value of the last axis, where they bound an interval.

    The outermost axis may stop anywhere: no cell's place depends on its last value.
    """
    axis = len(names) - 1
    rows = isl.Map.from_range(points).move_dims(
        isl.dim_type.in_, 0, isl.dim_type.out, 0, axis
    )
    low, high = rows.dim_min(0), rows.dim_max(0)
    first, last = _affine(low, names), _affine(high, names)
    if first is None or (last is None and axis):
        return None
    above = isl.Map.from_pw_aff(low).apply_range(isl.Map("{ [a] -> [v] : v >= a }"))
    below = isl.Map.from_pw_aff(high).apply_range(isl.Map("{ [a] -> [v] : v <= a }"))
    return (first, last) if above.intersect(below).is_equal(rows) else None


@dataclass(frozen=True)
class _Part:
    """The cells before a cell that axis ``name`` accounts for.

    ``count`` cells for each earlier value where that is one number for all of them,
    and the polynomial ``before`` where the rows differ.
    """

    name: str
    first: Polynomial
    before: Polynomial
    count: Polynomial | None


@dataclass(frozen=True)
class PackedPlace:
    """The place of a packed cell, one part for each axis; see :func:`packed_place`."""

    names: tuple[str, ...]
    parts: tuple[_Part, ...]
    #: The names the domain is written with, for messages.
    written: tuple[str, ...] = ()

    def at(self, indices: Sequence[Any], sizes: Mapping[str, Any] | None = None) -> Any:
        """The place of the cell ``indices``: a number, or a term in what they name."""
        import pymbolic.primitives as prim
        from lanky.terms import Var

        values = {**(sizes or {}), **dict(zip(self.names, indices, strict=True))}
        use_pymbolic = any(isinstance(v, prim.ExpressionNode) for v in values.values())
        var_ctor = prim.Variable if use_pymbolic else Var

        def value(name: str) -> Any:
            if name in values:
                v = values[name]
                if use_pymbolic and not isinstance(
                    v, prim.ExpressionNode | int | float | complex | bool
                ):
                    from loopty.ir.expr import loopty_to_pymbolic

                    return loopty_to_pymbolic(v)
                return v
            return var_ctor(name)

        total: Any = 0
        for part in self.parts:
            if part.count is None:
                total = _add(total, _written(part.before, value))
                continue
            steps, first = value(part.name), _written(part.first, value)
            if not (type(first) is int and first == 0):
                steps = steps - first
            total = _add(total, _multiply(steps, _written(part.count, value)))
        return total

    def __str__(self) -> str:
        from lanky.terms import Var, render

        return render(self.at([Var(name) for name in self.written or self.names]))


def _add(left: Any, right: Any) -> Any:
    if type(left) is int and left == 0:
        return right
    return left if type(right) is int and right == 0 else left + right


def _multiply(left: Any, right: Any) -> Any:
    for one, other in ((left, right), (right, left)):
        if type(one) is int and one in (0, 1):
            return other if one else 0
    return left * right


def _written(found: Polynomial, value: Any) -> Any:
    """``found`` as a term, as ``m*(2*size - m + 1) // 2``.

    It is a whole number at every cell, so the division is exact.
    """
    if not found:
        return 0
    under = math.lcm(*(c.denominator for c in found.values()))
    common = dict(next(iter(found)))
    for key in found:
        powers = dict(key)
        common = {n: min(p, powers[n]) for n, p in common.items() if n in powers}
    inner: Any = 0
    monomials = []
    for key, coefficient in found.items():
        left = [(n, p - common.get(n, 0)) for n, p in key]
        whole = coefficient * under
        monomials.append((whole < 0, -sum(p for _n, p in left), left, int(whole)))
    for negative, _degree, powers, whole in sorted(monomials):
        term: Any = abs(whole)
        for name, power in powers:
            for _ in range(power):
                term = _multiply(term, value(name))
        inner = inner - term if negative else _add(inner, term)
    for name, power in sorted(common.items(), reverse=True):
        for _ in range(power):
            inner = _multiply(value(name), inner)
    return inner if under == 1 else inner // under


@lru_cache(maxsize=256)
def packed_place(piece: Polyhedron) -> PackedPlace | None:
    """The number of cells of ``piece`` before a cell, for every size, or ``None``."""
    dims = dimension_names(piece.ndim, piece.size_names())
    points = piece.isl_set(dims)
    with _isl_quota.isl_quota(
        points.get_ctx(), label="packing.packed_place", objects=(points,)
    ):
        ends = []
        for axis in range(piece.ndim):
            prefixes = points.project_out(
                isl.dim_type.set, axis + 1, piece.ndim - axis - 1
            )
            found = _ends(prefixes, dims[: axis + 1])
            if found is None:
                return None
            ends.append(found)
    parts: list[_Part] = []
    count = _constant(1)
    for name, (first, last) in reversed(list(zip(dims, ends, strict=True))):
        running = _running(count, name)
        before = _plus(running, _at(running, name, first), -1)
        if not _is_running_sum(before, count, name, first):
            return None
        same = all(name not in dict(key) for key in count)
        parts.append(_Part(name, first, before, count if same else None))
        if last is None:
            break
        # Up to one past the last value: every cell that follows this prefix.
        count = _at(before, name, _plus(last, _constant(1)))
    return PackedPlace(dims, tuple(reversed(parts)), piece.names)


def place_fact(array: str, domain: Any, owner: str) -> Any:
    """What was decided of a packed array's formula, or ``None`` where it has none."""
    from lanky.ledger import Fact, Status, fact_id

    place = packed_place(domain) if isinstance(domain, Polyhedron) else None
    if place is None:
        return None
    return Fact(
        id=fact_id("packed-rows", owner, detail=array),
        kind="packed-rows",
        statement=(
            f"{array} is stored row after row: {array}[{', '.join(domain.names)}] is "
            f"at {place}, and each row starts where the one before it ends"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=owner,
        provenance={
            "array": array,
            "domain": str(domain),
            "method": "isl for the rows, exact polynomial arithmetic for their starts",
            "each place is used once": "lanky.known.rows_covered_once",
        },
    )
