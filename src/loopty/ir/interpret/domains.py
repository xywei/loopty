"""Interpreter exceptions, domain-enumeration helpers, and loop-walk state."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import islpy as isl
import numpy as np
from lanky.terms import init_args, render, structurally_equal

from loopty.ir.arr import Arr
from loopty.ir.contract import native_copy, read_storage
from loopty.ir.expr import EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.names import check_names, rename
from loopty.ir.term import ArrType, Reduction, Stmt


class InterpretError(RuntimeError):
    """A term the interpreter cannot give a meaning to, with the reason."""


class TooLarge(InterpretError):
    """More statement instances than the caller allowed."""


class CheckFailed(ValueError):
    """A checked point of a program found a cell its requirement excludes."""


class _Unknown(Exception):
    """A name with no value yet: a loop variable of a level not reached."""


#: The most points a reduction's domain is enumerated in one go to be read
#: from a table (:meth:`_Run._table`) when no limit bounds the run.
TABLE_POINTS = 200_000


def _is_row(expr: Any, counts: str, row: Any) -> bool:
    """Whether ``expr`` is ``counts[row]``, compared as syntax trees."""
    if not (
        isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES)
    ):
        return False
    index = expr.index
    if isinstance(index, tuple):
        if len(index) != 1:
            return False
        index = index[0]
    return expr.aggregate.name == counts and structurally_equal(index, row)


@dataclass(frozen=True)
class Touch:
    """One cell one statement instance touched, as :func:`interpret` logs it."""

    stmt: str
    coords: tuple[int, ...]
    array: str
    cell: tuple[Any, ...]
    kind: str
    value: Any = None
    # The source subscript identifies one of several reads of the same array.
    indices: tuple[Any, ...] | None = field(default=None, compare=False, repr=False)


def _storage(value: Any, typ: ArrType, written: bool) -> Arr:
    """The runtime array the interpreter reads and writes for one argument."""
    if isinstance(value, np.ndarray) and not isinstance(value, Arr):
        value = Arr(value)
    if not isinstance(value, Arr):
        raise InterpretError(f"an array parameter was given {value!r}")
    want = None if written else read_storage(typ.dtype, value.numpy().dtype)
    return value if want is None else native_copy(value, want)


def _key(indices: Sequence[Any], array: Arr | None = None) -> Any:
    """A source subscript, removing the fixed-rank padding of a union piece."""
    if array is not None and array.domain is not None and array.domain.union:
        rank = array._point_rank(indices)
        if any(indices[rank:]):
            raise InterpretError(
                f"the union point {tuple(indices)} has nonzero padding"
            )
        indices = indices[:rank]
    return indices[0] if len(indices) == 1 else tuple(indices)


@dataclass
class _Member:
    """One statement as the walk of the loop tree has reached it."""

    index: int
    stmt: Stmt
    order: tuple[int, ...]
    env: dict[str, int]
    space: isl.Set | None
    pending: dict[str, Any]
    levels: dict[str, int]
    points: list[tuple[int, ...]] | None = None
    read: dict[str, int] = field(default_factory=dict)

    def at(
        self,
        env: dict[str, int],
        *,
        space: isl.Set | None = None,
        points: list[tuple[int, ...]] | None = None,
    ) -> _Member:
        """This statement one iteration further down, at ``env``."""
        return replace(
            self,
            env=env,
            space=space,
            pending=dict(self.pending),
            points=points,
            read=dict(self.read),
        )


def _innermost(constraint: isl.Constraint) -> int | None:
    """The innermost set dimension a constraint mentions, or ``None``."""
    mentioned = [
        level
        for level in range(constraint.get_space().dim(isl.dim_type.set))
        if not constraint.get_coefficient_val(isl.dim_type.set, level).is_zero()
    ]
    return max(mentioned, default=None)


def _narrowing(
    narrowed: isl.Set,
    loops: isl.Set,
    apart: Mapping[str, Any],
    where: str,
) -> isl.Set:
    """What a guard or a clause adds to ``loops``: ``narrowed``'s gist in it."""
    narrowed = narrowed.align_params(loops.get_space())
    loops = loops.align_params(narrowed.get_space())
    gist = narrowed.gist(loops)
    for name in apart:
        position = gist.find_dim_by_name(isl.dim_type.param, name)
        if position >= 0 and gist.involves_dims(isl.dim_type.param, position, 1):
            raise InterpretError(
                f"the guard of {where} narrows it by {gist}, which names the "
                f"bound {name}: the term writes what {name} reads, the loops "
                "it bounds read it apart, and the interpreter cannot tell which "
                "reading the guard is about"
            )
    return gist


def _intersected(first: isl.Set, second: isl.Set) -> isl.Set:
    """``first`` intersected with ``second``, their parameters aligned."""
    first = first.align_params(second.get_space())
    return first.intersect(second.align_params(first.get_space()))


def _read_apart(domain: isl.Set, name: str, reading: Any) -> isl.Set:
    """``domain`` with the parameter ``name`` read as ``reading(constraint)``."""
    position = domain.find_dim_by_name(isl.dim_type.param, name)
    targets: dict[str, None] = {}
    local = False

    def survey(basic: isl.BasicSet) -> None:
        nonlocal local
        local = local or basic.dim(isl.dim_type.div) > 0
        for constraint in basic.get_constraints():
            if constraint.get_coefficient_val(isl.dim_type.param, position).is_zero():
                continue
            target = reading(constraint)
            if target != name:
                targets[target] = None

    domain.foreach_basic_set(survey)
    if not targets:
        return domain
    if local:
        raise InterpretError(
            f"the domain {domain} reads the bound {name} where more than one "
            "loop or sum starts, and its constraints have local variables, "
            "which the interpreter cannot state of each reading apart"
        )
    count = domain.dim(isl.dim_type.param)
    widened = domain.add_dims(isl.dim_type.param, len(targets))
    index: dict[str, int] = {}
    for offset, target in enumerate(targets):
        widened = widened.set_dim_name(isl.dim_type.param, count + offset, target)
        index[target] = count + offset
    pieces: list[isl.BasicSet] = []

    def rebuild(basic: isl.BasicSet) -> None:
        piece = isl.BasicSet.universe(basic.get_space())
        for constraint in basic.get_constraints():
            coefficient = constraint.get_coefficient_val(isl.dim_type.param, position)
            if not coefficient.is_zero():
                target = reading(constraint)
                if target != name:
                    constraint = constraint.set_coefficient_val(
                        isl.dim_type.param, position, 0
                    )
                    constraint = constraint.set_coefficient_val(
                        isl.dim_type.param, index[target], coefficient
                    )
            piece = piece.add_constraint(constraint)
        pieces.append(piece)

    widened.foreach_basic_set(rebuild)
    out = isl.Set.empty(widened.get_space())
    for piece in pieces:
        out = out.union(piece)
    return check_names(out, f"a domain with the bound {name} read apart")


def _with_domains(node: Any, rewrite: Any) -> Any:
    """``node`` with each reduction's domain replaced by ``rewrite(reduction)``."""
    if isinstance(node, Reduction):
        return replace(
            node, domain=rewrite(node), body=_with_domains(node.body, rewrite)
        )
    if isinstance(node, EXPR_NODE_TYPES):
        args = init_args(node)
        rebuilt = tuple(_with_domains(arg, rewrite) for arg in args)
        if all(new is old for new, old in zip(rebuilt, args, strict=True)):
            return node
        return type(node)(*rebuilt)
    if isinstance(node, tuple):
        return tuple(_with_domains(item, rewrite) for item in node)
    return node


def _fold(apply: Any, values: Sequence[Any]) -> Any:
    """``((a op b) op c) ...``: Python's order for a chain of one operator."""
    out = values[0]
    for value in values[1:]:
        out = apply(out, value)
    return out


def _fix_param(space: isl.Set, name: str, value: Any) -> isl.Set:
    """``space`` with the parameter ``name`` replaced by an integer value."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        if isinstance(value, float | np.floating) and float(value).is_integer():
            value = int(value)
        else:
            shown = value.item() if isinstance(value, np.generic) else value
            raise InterpretError(
                f"the domain parameter {name} is {shown!r}, which is not an integer"
            )
    return rename(space, exprs={name: int(value)}, what=f"a domain at {name}")


def _enumerate(space: isl.Set, positions: Sequence[int]) -> list[tuple[int, ...]]:
    """The distinct values of the dimensions at ``positions``, sorted."""
    if space.is_empty():
        return []
    if not space.is_bounded():
        raise InterpretError(
            f"the domain {space} is unbounded at these sizes, so its points "
            "cannot be enumerated"
        )
    found: set[tuple[int, ...]] = set()

    def visit(point: Any) -> None:
        found.add(
            tuple(
                point.get_coordinate_val(isl.dim_type.set, k).to_python()
                for k in positions
            )
        )

    space.foreach_point(visit)
    return sorted(found)


def _call_enumerate(space: isl.Set, positions: Sequence[int]) -> list[tuple[int, ...]]:
    """Call ``_enumerate`` through the package so monkeypatches apply."""
    pkg = sys.modules.get(__package__ or "")
    fn = getattr(pkg, "_enumerate", _enumerate) if pkg is not None else _enumerate
    return fn(space, positions)


def _product(space: isl.Set, count: int) -> tuple[isl.Set, isl.Set] | None:
    """``space`` as its first ``count`` dimensions times the rest, when it is that."""
    total = space.dim(isl.dim_type.set)
    if not 0 < count < total:
        return None
    head = space.project_out(isl.dim_type.set, count, total - count)
    tail = space.project_out(isl.dim_type.set, 0, count)
    try:
        product = head.flat_product(tail)
        same = product.reset_tuple_id().is_equal(space.reset_tuple_id())
    except isl.Error:
        return None
    return (head, tail) if same else None


def _volume(points: Any, count: int) -> int:
    """How many points the box around ``points``, ``count`` coordinates each, holds."""
    volume = 1
    for position in range(count):
        values = [point[position] for point in points]
        volume *= max(values) - min(values) + 1
    return volume


def _box_volume(space: isl.Set) -> int:
    """How many points the bounding box of a bounded, non-empty set holds."""
    volume = 1
    for position in range(space.dim(isl.dim_type.set)):
        low = space.dim_min_val(position).to_python()
        high = space.dim_max_val(position).to_python()
        volume *= high - low + 1
    return volume


def _text(node: Any) -> str:
    """A node rendered for a message, or its ``repr`` when lanky cannot."""
    try:
        return render(node)
    except Exception:  # noqa: BLE001 - a message, not a result
        return repr(node)
