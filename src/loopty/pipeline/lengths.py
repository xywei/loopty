"""Whether two stages give one buffer the same shape, for all sizes.

The stage that writes a buffer and the stage that reads it declare its lengths
apart from each other. :func:`compare` asks isl whether two lengths are equal for
every size, and finds the smallest sizes where they are not.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import islpy as isl
import pymbolic.primitives as prim

from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)
from loopty.pipeline.expr import parse_dim

__all__ = ["Difference", "compare", "parsed", "size_names"]

_PARAM = isl.dim_type.param
#: How far to look for sizes where isl cannot say, and to name those that agree.
_TRIED = 7
_MOST_NAMES = 5
_LISTED = 40


@dataclass(frozen=True)
class Difference:
    """Two lengths that differ at ``sizes``, or that nobody can compare."""

    sizes: Mapping[str, int]
    lengths: tuple[int, int] | None
    agree: str

    def __str__(self) -> str:
        if self.lengths is None:
            return (
                "loopty cannot tell whether they are equal for all sizes. Write the "
                "same length on both sides"
            )
        one, other = self.lengths
        at = " and ".join(f"{name} = {value}" for name, value in self.sizes.items())
        at = f" at {at}" if at else ""
        return f"{one} and {other}{at}. {self.agree}"


def parsed(length: Any) -> Any:
    """A length over names. A pipeline may write it as text."""
    return parse_dim(length) if isinstance(length, str) else length


def size_names(length: Any) -> frozenset[str]:
    """The sizes a length depends on."""
    from loopty.ir.flow import variables_in

    length = parsed(length)
    if not isinstance(length, EXPR_NODE_TYPES):
        return frozenset()
    return frozenset(variables_in(length))


def compare(one: Any, other: Any) -> Difference | None:
    """The smallest sizes where two lengths differ, or ``None`` if there are none."""
    from lanky.terms import structurally_equal

    one, other = parsed(one), parsed(other)
    if structurally_equal(one, other):
        return None
    names = sorted(size_names(one) | size_names(other))
    space = isl.Space.create_from_names(isl.DEFAULT_CONTEXT, set=[], params=names)
    try:
        lengths = [_at_least_0(_piecewise(length, space)) for length in (one, other)]
    except NotImplementedError:
        return _tried(one, other, names)
    sizes = isl.Set.universe(space)
    for name in names:
        sizes &= _piecewise(prim.Variable(name), space).ge_set(_constant(0, space))
    differ, agree = (
        (sizes & getattr(lengths[0], relation)(lengths[1])).params()
        for relation in ("ne_set", "eq_set")
    )
    if differ.is_empty():
        return None
    at = _smallest(differ, names)
    return Difference(at, (_at(one, at), _at(other, at)), _where(agree, names))


def _constant(value: int, space: isl.Space) -> isl.PwAff:
    local = isl.LocalSpace.from_space(space)
    value = isl.Val.int_from_si(isl.DEFAULT_CONTEXT, value)
    return isl.PwAff.from_aff(isl.Aff.zero_on_domain(local).add_constant_val(value))


def _at_least_0(length: isl.PwAff) -> isl.PwAff:
    return length.max(_constant(0, length.get_domain_space()))


def _piecewise(length: Any, space: isl.Space) -> isl.PwAff:
    """``length`` as isl has it. A product of two sizes is not one it has."""
    if isinstance(length, int):
        return _constant(length, space)
    if isinstance(length, VAR_TYPES):
        return isl.PwAff.from_aff(isl.Aff.var_on_domain(
            isl.LocalSpace.from_space(space), _PARAM,
            space.find_dim_by_name(_PARAM, length.name),
        ))
    from lanky.ir import Extremum

    if isinstance(length, ADD_TYPES | PRODUCT_TYPES | Extremum | prim.Min | prim.Max):
        raw_kids = length.children
        kids = raw_kids() if callable(raw_kids) else raw_kids
        parts = [_piecewise(child, space) for child in kids]
        if isinstance(length, PRODUCT_TYPES):
            if sum(not part.is_cst() for part in parts) > 1:
                raise NotImplementedError(length)
            combine = isl.PwAff.mul
        elif isinstance(length, Extremum):
            combine = isl.PwAff.min if length.function == "min" else isl.PwAff.max
        else:
            combine = {
                prim.Min: isl.PwAff.min, prim.Max: isl.PwAff.max,
            }.get(type(length), isl.PwAff.add)
        return functools.reduce(combine, parts)
    if isinstance(length, FLOORDIV_TYPES | REMAINDER_TYPES):
        by = length.denominator
        if not isinstance(by, int) or by <= 0:
            raise NotImplementedError(length)
        whole = _piecewise(length.numerator, space)
        times = _constant(by, space)
        rounded = whole.div(times).floor()
        if isinstance(length, FLOORDIV_TYPES):
            return rounded
        return whole.sub(rounded.mul(times))
    raise NotImplementedError(length)


def _at(length: Any, sizes: Mapping[str, int]) -> int:
    from lanky.terms import evaluate

    return max(0, int(evaluate(length, dict(sizes))))


def _smallest(differ: isl.Set, names: Sequence[str]) -> dict[str, int]:
    """The sizes in ``differ`` with the smallest sum, the first names first."""
    count = len(names)
    points = isl.Set.from_params(differ)
    if not count:
        return {}
    points = points.move_dims(isl.dim_type.set, 0, _PARAM, 0, count)
    total = " + ".join(f"s{k}" for k in range(count))
    cells = ", ".join(f"s{k}" for k in range(count))
    order = isl.Map(f"{{ [{cells}] -> [{total}, {cells}] }}")
    first = points.apply(order).lexmin().sample_point()
    return {
        name: first.get_coordinate_val(isl.dim_type.set, k + 1).to_python()
        for k, name in enumerate(names)
    }


def _where(agree: isl.Set, names: Sequence[str]) -> str:
    """For which sizes two lengths agree, in words."""
    if agree.is_empty():
        return "They agree for no size"
    if len(names) != 1:
        return "They agree only for some sizes"
    (name,) = names
    points = isl.Set.from_params(agree).move_dims(isl.dim_type.set, 0, _PARAM, 0, 1)
    listed = [
        at
        for at in range(_LISTED)
        if not points.intersect(isl.Set(f"{{ [{at}] }}")).is_empty()
    ]
    if points.is_bounded() and points.dim_max_val(0).to_python() < _LISTED:
        return f"They agree only for {name} = {_listing(listed, last=' and ')}"
    if not listed:
        return "They agree only for some sizes"
    text = _listing(listed[:4], last=", ")
    return f"They agree only for some sizes: {name} = {text}, ..."


def _listing(numbers: Sequence[int], *, last: str) -> str:
    texts = [str(number) for number in numbers]
    return last.join([", ".join(texts[:-1]), texts[-1]]) if texts[1:] else texts[0]


def _tried(one: Any, other: Any, names: Sequence[str]) -> Difference | None:
    """The answer for lengths with products of sizes, which isl does not take."""
    from lanky.terms import evaluate

    if len(names) > _MOST_NAMES:
        return Difference({}, None, "")
    same = _is_polynomial(one) and _is_polynomial(other)
    tried = itertools.product(range(_TRIED), repeat=len(names))
    for values in sorted(tried, key=lambda at: (sum(at), at)):
        at = dict(zip(names, values, strict=True))
        if _at(one, at) != _at(other, at):
            lengths = _at(one, at), _at(other, at)
            return Difference(at, lengths, "They agree only for some sizes")
        same = same and evaluate(one, at) == evaluate(other, at)
    # Two polynomials that agree at more points than their degree are the same one.
    if same and max(_degree(one), _degree(other)) < _TRIED:
        return None
    return Difference({}, None, "")


def _is_polynomial(length: Any) -> bool:
    if isinstance(length, ADD_TYPES | PRODUCT_TYPES):
        return all(_is_polynomial(child) for child in length.children)
    return isinstance(length, int | VAR_TYPES)


def _degree(length: Any) -> int:
    if isinstance(length, ADD_TYPES):
        return max(_degree(child) for child in length.children)
    if isinstance(length, PRODUCT_TYPES):
        return sum(_degree(child) for child in length.children)
    return 0 if isinstance(length, int) else 1
