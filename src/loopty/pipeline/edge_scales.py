"""Powers of two moved across a buffer, from a producer's table to a consumer's.

Let ``u`` be a buffer between two stages, and ``j`` an index into one of its axes.
Every statement that writes ``u[j]`` computes ``2**k[j]`` times what it computed,
and every read of ``u[j]`` stands beside a table that gives the power back. So
each cell holds ``2**k[j]`` times the old value at all times, whatever the order
of the stages. :func:`rewrite` finds the tables, and :func:`check` goes through
the old and the new kernel side by side without knowing what ``rewrite`` did.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pymbolic.primitives as prim
from lanky.terms import init_args, render, structurally_equal

from loopty.ir.flow import free_names
from loopty.ir.term import Access, Reduction, Stmt, Term
from loopty.schedule.rewrites import _equal_index

if TYPE_CHECKING:
    from loopty.ir.table import Table
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

__all__ = [
    "Absorber",
    "Unscalable",
    "beside",
    "check",
    "marked",
    "rewrite",
    "scaled",
    "shifts",
    "shown",
    "sizes_at",
]

#: A power that an expression has to carry: ``2**k[index]`` to the power ``sign``.
Power = tuple[Any, int]

#: Sums and extrema that a positive factor moves through.
_MOVES_THROUGH = ("sum", "max", "min")


class Unscalable(Exception):
    """Why a stage cannot hold a buffer scaled; the text is for the caller."""


@dataclass(frozen=True)
class Absorber:
    """A table that takes the powers, and at which of its axes, with which sign."""

    table: str
    axes: tuple[tuple[int, int], ...]


def indices_of(node: prim.Subscript) -> tuple[Any, ...]:
    index = node.index
    return index if isinstance(index, tuple) else (index,)


def _name(node: Any) -> str | None:
    if isinstance(node, SUBSCRIPT_TYPES) and isinstance(node.aggregate, VAR_TYPES):
        return node.aggregate.name
    return None


def _is_zero(expr: Any) -> bool:
    return prim.is_constant(expr) and bool(expr == 0)


def shown(expr: Any) -> str:
    """``expr`` for a message: a reduction as its loop, and cut where it is long."""
    if isinstance(expr, Reduction):
        return f"{expr.op}({shown(expr.body)} for {', '.join(expr.inames)})"
    text = render(expr)
    if "Reduction(" in text and isinstance(expr, ADD_TYPES | PRODUCT_TYPES):
        sign = " + " if isinstance(expr, ADD_TYPES) else "*"
        text = sign.join(shown(child) for child in expr.children)
    return text if len(text) <= 70 else text[:67] + "..."


def _cancelled(powers: Sequence[Power]) -> tuple[Power, ...]:
    """``powers`` without the pairs that undo each other."""
    left: list[Power] = []
    for index, sign in powers:
        for at, (other, was) in enumerate(left):
            if was == -sign and _equal_index(index, other):
                del left[at]
                break
        else:
            left.append((index, sign))
    return tuple(left)


def _rebuilt(expr: Any, args: Sequence[Any]) -> Any:
    old = init_args(expr)
    if all(a is b for a, b in zip(old, args, strict=True)):
        return expr
    return type(expr)(*args)


def _parts(expr: Any) -> tuple[Any, ...]:
    """What ``expr`` is made of, in one order for expressions of one shape."""
    if isinstance(expr, tuple):
        return expr
    if isinstance(expr, Reduction):
        return (expr.body,) if expr.clause is None else (expr.body, expr.clause)
    return tuple(init_args(expr)) if isinstance(expr, EXPR_NODE_TYPES) else ()


def _pairs(was: Any, now: Any) -> Iterator[tuple[Any, Any]]:
    """Each part of ``was`` with the part of ``now`` at the same place."""
    yield was, now
    for a, b in zip(_parts(was), _parts(now), strict=True):
        yield from _pairs(a, b)


def _alike(a: Any, b: Any) -> bool:
    """``structurally_equal``, which does not look into a reduction."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, Reduction):
        if (a.op, a.inames, a.dtype) != (b.op, b.inames, b.dtype) or not (
            a.domain.is_equal(b.domain) and (a.clause is None) == (b.clause is None)
        ):
            return False
    elif not isinstance(a, tuple | EXPR_NODE_TYPES):
        return bool(a == b)
    here, there = _parts(a), _parts(b)
    return len(here) == len(there) and all(map(_alike, here, there))


def _is_one_of(expr: Any, others: Sequence[Any]) -> bool:
    return any(_alike(expr, other) for other in others)


# {{{ finding the tables


class _Rewriter:
    """Rewrites one stage's expressions; ``markers`` names the tables it needs."""

    def __init__(
        self, term: Term, params: Collection[str], buffer: str, axis: int
    ) -> None:
        self.params, self.buffer, self.axis = frozenset(params), buffer, axis
        self.tables = {
            name: table for name, table in term.tables if table.dtype.kind in "fc"
        }
        self.markers: dict[str, Absorber] = {}

    def _at(self, node: prim.Subscript) -> Any:
        return indices_of(node)[self.axis]

    def _marker(self, table: str, axes: Sequence[tuple[int, int]]) -> prim.Variable:
        said = Absorber(table, tuple(sorted(axes)))
        name = f"{table}@" + ",".join(f"{axis}:{sign}" for axis, sign in said.axes)
        self.markers[name] = said
        return prim.Variable(name)

    def _absorbed(self, node: prim.Subscript, need: Sequence[Power]) -> tuple:
        """``node`` read from a table that carries what it can of ``need``."""
        axes: list[tuple[int, int]] = []
        rest = []
        for index, sign in need:
            for axis, own in enumerate(indices_of(node)):
                if axis not in dict(axes) and _equal_index(own, index):
                    axes.append((axis, sign))
                    break
            else:
                rest.append((index, sign))
        if not axes:
            return node, need
        name = _name(node)
        assert name is not None
        return type(node)(self._marker(name, axes), node.index), rest

    def neutral(self, expr: Any) -> Any:
        return self.carrying(expr, ())

    def carrying(self, expr: Any, want: tuple[Power, ...]) -> Any:
        """``expr`` times ``want``, in the new meaning of the buffer."""
        if _is_zero(expr):
            return expr
        if isinstance(expr, tuple):
            new = tuple(self.carrying(item, want) for item in expr)
            return expr if all(a is b for a, b in zip(expr, new, strict=True)) else new
        if isinstance(expr, PRODUCT_TYPES | QUOTIENT_TYPES) or _name(expr) is not None:
            return self._product(expr, want)
        if isinstance(expr, ADD_TYPES):
            return _rebuilt(
                expr, (tuple(self.carrying(c, want) for c in expr.children),)
            )
        if isinstance(expr, IF_TYPES):
            return _rebuilt(expr, (
                self.neutral(expr.condition),
                self.carrying(expr.then, want),
                self.carrying(expr.else_, want),
            ))
        if isinstance(expr, Reduction):
            if want and expr.op not in _MOVES_THROUGH:
                raise Unscalable(f"`{shown(expr)}` is a {expr.op}, which is not linear")
            if any(
                free_names(render(index)) & set(expr.inames) for index, _sign in want
            ):
                raise Unscalable(
                    f"`{shown(expr)}` uses the name of an outer loop again"
                )
            clause = None if expr.clause is None else self.neutral(expr.clause)
            body = self.carrying(expr.body, want)
            if body is expr.body and clause is expr.clause:
                return expr
            return replace(expr, body=body, clause=clause)
        if want:
            raise self._no_table(expr, want)
        if isinstance(expr, EXPR_NODE_TYPES):
            return _rebuilt(expr, tuple(self.neutral(arg) for arg in init_args(expr)))
        return expr

    def _no_table(self, expr: Any, want: Sequence[Power]) -> Unscalable:
        at = shown(want[0][0])
        return Unscalable(
            f"`{shown(expr)}` has no factor from a table at index {at} that could "
            "hold the power of two"
        )

    def _factors(self, expr: Any) -> Iterator[Any]:
        """What ``expr`` multiplies, through nested products and numerators."""
        if isinstance(expr, PRODUCT_TYPES):
            for child in expr.children:
                yield from self._factors(child)
        elif isinstance(expr, QUOTIENT_TYPES):
            yield from self._factors(expr.numerator)
        else:
            yield expr

    def _product(self, expr: Any, want: tuple[Power, ...]) -> Any:
        factors = list(self._factors(expr))
        reads = [f for f in factors if _name(f) in self.params]
        if len(reads) > 1:
            raise Unscalable(
                f"`{shown(expr)}` multiplies two values of {self.buffer}, and is "
                "not linear in it"
            )
        need: Any = _cancelled([*want, *((self._at(r), -1) for r in reads)])
        new = list(factors)
        for at, factor in enumerate(factors):
            if need and _name(factor) in self.tables:
                new[at], need = self._absorbed(factor, need)
        for at, factor in enumerate(factors):
            if _name(factor) is not None or prim.is_constant(factor):
                continue
            if need:
                try:
                    new[at], need = self.carrying(factor, tuple(need)), ()
                    continue
                except Unscalable:
                    pass
            new[at] = self.neutral(factor)
        if need:
            raise self._no_table(expr, need)
        given = iter(new)

        def rebuilt(node: Any) -> Any:
            if isinstance(node, PRODUCT_TYPES):
                return _rebuilt(node, (tuple(rebuilt(c) for c in node.children),))
            if isinstance(node, QUOTIENT_TYPES):
                top = rebuilt(node.numerator)
                return _rebuilt(node, (top, self.neutral(node.denominator)))
            return next(given)

        return rebuilt(expr)


def _named_values(stmt: Stmt, expr: Any) -> tuple[Any, ...]:
    """The ``let`` values of ``stmt`` as they stand in ``expr``, its new expression.

    The generated code computes a value once only where it finds it in the
    expression, so a value that kept an old table would no longer be shared.
    """
    pairs = list(_pairs(stmt.expr, expr)) if stmt.lets else []
    values: list[Any] = []
    for let in stmt.lets:
        found = [now for was, now in pairs if _alike(was, let)] or [let]
        for value in found:
            if not _is_one_of(value, values):
                values.append(value)
    return tuple(values)


def _claimed(term: Term) -> str:
    """The text of what a kernel evaluates and claims without storing it."""
    return repr((term.evaluations, term.post))


def marked(
    term: Term, params: Collection[str], buffer: str, axis: int
) -> tuple[tuple[Stmt, ...], dict[str, Absorber]]:
    """The statements with each table that takes a power under a name of its own."""
    from loopty.ir.flow import statement_accesses

    rewriter = _Rewriter(term, params, buffer, axis)
    stmts = []
    for stmt in term.stmts:
        touched = {access[0] for access in statement_accesses(stmt, term)}
        if not touched & rewriter.params:
            stmts.append(stmt)
            continue
        to = stmt.assignee
        want = ((to.indices[axis], 1),) if to.array in rewriter.params else ()
        try:
            expr = rewriter.carrying(stmt.expr, want)
            conditions = [stmt.guard, *(condition for condition, _on in stmt.path)]
            changed = [
                was is not None and rewriter.neutral(was) is not was
                for was in conditions
            ]
        except Unscalable as why:
            raise Unscalable(f"{why} ({stmt.where})") from None
        if any(changed):
            raise Unscalable(f"a condition reads {buffer} ({stmt.where})")
        stmts.append(replace(stmt, expr=expr, lets=_named_values(stmt, expr)))
    text = _claimed(term)
    for name in rewriter.params:
        if f"'{name}'" in text:
            raise Unscalable(f"a condition or a claim of {term.name} reads {buffer}")
    return tuple(stmts), rewriter.markers


def beside(term: Term, params: Collection[str], axis: int) -> dict[int, list]:
    """The tables near each access of the buffer: ``{sign: [(table, axis)]}``.

    ``1`` has those of the statements that write it, ``-1`` those of the ones that
    read it. This looks only at the indices, so it also says something where the
    buffer cannot be scaled.
    """
    tables = {name for name, table in term.tables if table.dtype.kind in "fc"}
    found: dict[int, list] = {1: [], -1: []}

    def subscripts(expr: Any) -> Iterator[prim.Subscript]:
        if _name(expr) is not None:
            yield expr
        args = expr if isinstance(expr, tuple) else (
            (expr.body,) if isinstance(expr, Reduction)
            else init_args(expr) if isinstance(expr, EXPR_NODE_TYPES) else ()
        )
        for arg in args:
            yield from subscripts(arg)

    for stmt in term.stmts:
        nodes = list(subscripts(stmt.expr))
        wanted = [
            (-1, indices_of(n)[axis]) for n in nodes if _name(n) in params
        ]
        if stmt.assignee.array in params:
            wanted.append((1, stmt.assignee.indices[axis]))
        for sign, index in wanted:
            for node in nodes:
                if _name(node) not in tables:
                    continue
                same = [
                    at for at, own in enumerate(indices_of(node))
                    if _equal_index(own, index)
                ]
                # At `T[0, 0]` either axis could be the one that is meant.
                if len(same) == 1:
                    found[sign].append((_name(node), same[0]))
    return {sign: list(dict.fromkeys(near)) for sign, near in found.items()}


# }}}


# {{{ the new tables


def _shift(shape: Sequence[int], axes: Any, powers: np.ndarray) -> np.ndarray:
    """The exponent each entry of a table of ``shape`` is shifted by."""
    total = np.zeros((1,) * len(shape), dtype=np.int64)
    for axis, sign in axes:
        along = np.zeros(shape[axis], dtype=np.int64)
        size = min(len(along), len(powers))
        along[:size] = powers[:size]
        total = total + sign * along.reshape(
            [-1 if at == axis else 1 for at in range(len(shape))]
        )
    return np.broadcast_to(total, tuple(shape))


def scaled(values: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """``values * 2**shift`` in their own type. The caller checks that it is exact."""
    with np.errstate(over="ignore", under="ignore"):
        if values.dtype.kind == "c":
            out = np.empty_like(values)
            out.real = np.ldexp(values.real, shift)
            out.imag = np.ldexp(values.imag, shift)
            return out
        return np.ldexp(values, shift).astype(values.dtype)


def rewrite(
    term: Term, params: Collection[str], buffer: str, axis: int, powers: np.ndarray
) -> tuple[Term, dict[str, Absorber]]:
    """``term`` with ``buffer`` scaled by ``2**powers[j]`` along ``axis``.

    Also which new table holds which powers, a claim that :func:`check` tests.
    """
    from loopty.ir.compose import rename_expr
    from loopty.ir.table import table

    stmts, markers = marked(term, params, buffer, axis)
    tables: dict[str, Table] = dict(term.tables)
    text = " ".join(
        repr((s.expr, s.lets, s.guard, s.path, s.assignee)) for s in stmts
    ) + _claimed(term)
    used = {*term.array_types, *term.param_names, *term.sizes}
    names: dict[str, str] = {}
    made: dict[str, Table] = {}
    claims: dict[str, Absorber] = {}
    for marker, absorber in markers.items():
        old = tables[absorber.table]
        name, count = absorber.table, 1
        # The name stays where nothing reads the old table any more.
        while name in made or f"'{name}'" in text or (count > 1 and name in used):
            count += 1
            name = f"{absorber.table}_{count}"
        new = scaled(old.values, _shift(old.shape, absorber.axes, powers))
        names[marker], made[name] = name, table(new, dtype=old.dtype)
        claims[name] = absorber
    kept = {n: t for n, t in tables.items() if n not in made and f"'{n}'" in text}
    changed = replace(
        term,
        stmts=tuple(
            replace(
                s,
                expr=rename_expr(s.expr, names, {}),
                lets=tuple(rename_expr(let, names, {}) for let in s.lets),
            )
            for s in stmts
        ),
        tables=tuple({**kept, **made}.items()),
    )
    return changed, claims


# }}}


# {{{ the check


class _Check:
    """The power each new expression carries, against the old one."""

    def __init__(
        self,
        old: Term,
        new: Term,
        params: Collection[str],
        axis: int,
        powers: np.ndarray,
        claims: Mapping[str, Absorber],
    ) -> None:
        self.claims = claims
        self.old, self.new = dict(old.tables), dict(new.tables)
        self.params, self.axis, self.powers = frozenset(params), axis, powers

    def table(self, was: prim.Subscript, now: prim.Subscript) -> tuple[Power, ...]:
        """The powers the new table claims to hold, after a look at its entries."""
        mine, name = _name(was), _name(now)
        old, new = self.old[mine], self.new.get(name)
        if new is None:
            raise Unscalable(f"`{shown(now)}` reads {name}, which is no table")
        claim = self.claims.get(name, Absorber(mine, ()))
        shift = _shift(old.shape, claim.axes, self.powers)
        # There and back again: an entry that lost a digit or left the range
        # does not come back.
        if (
            claim.table != mine
            or old.dtype != new.dtype
            or not np.array_equal(scaled(old.values, shift), new.values)
            or not np.array_equal(scaled(new.values, -shift), old.values)
        ):
            raise Unscalable(
                f"the entries of {name} are not those of {mine} times powers of two"
            )
        at = indices_of(was)
        return tuple((at[axis], sign) for axis, sign in claim.axes)

    def same(self, was: Any, now: Any, powers: Sequence[Power] = ()) -> None:
        got = self.power(was, now)
        if got is None:  # a zero carries any power
            return
        if _cancelled([*got, *((index, -sign) for index, sign in powers)]):
            raise Unscalable(
                f"`{shown(now)}` is not `{shown(was)}` scaled as it has to be"
            )

    def power(self, was: Any, now: Any) -> tuple[Power, ...] | None:
        """The ``p`` with ``now == p * was``; ``None`` where both are 0."""
        if _is_zero(was) and _is_zero(now):
            return None
        if type(was) is not type(now):
            raise Unscalable(f"`{shown(now)}` stands for `{shown(was)}`")
        name = _name(was)
        if name is not None:
            if not structurally_equal(was.index, now.index):
                raise Unscalable(f"`{shown(now)}` stands for `{shown(was)}`")
            if name in self.old:
                return self.table(was, now)
            if name != _name(now):
                raise Unscalable(f"`{shown(now)}` stands for `{shown(was)}`")
            if name in self.params:
                return ((indices_of(was)[self.axis], 1),)
            return ()
        if isinstance(was, PRODUCT_TYPES):
            total: list[Power] = []
            for a, b in zip(was.children, now.children, strict=True):
                got = self.power(a, b)
                if got is None:
                    return None
                total += got
            return _cancelled(total)
        if isinstance(was, QUOTIENT_TYPES):
            self.same(was.denominator, now.denominator)
            return self.power(was.numerator, now.numerator)
        if isinstance(was, ADD_TYPES):
            pairs = list(zip(was.children, now.children, strict=True))
            return self.common(was, now, pairs)
        if isinstance(was, IF_TYPES):
            self.same(was.condition, now.condition)
            return self.common(was, now, [(was.then, now.then), (was.else_, now.else_)])
        if isinstance(was, Reduction):
            if (was.op, was.inames, was.exactness, was.dtype) != (
                now.op, now.inames, now.exactness, now.dtype
            ) or not was.domain.is_equal(now.domain):
                raise Unscalable(f"`{shown(now)}` runs over other values")
            self.same(was.clause, now.clause)
            got = self.power(was.body, now.body)
            for index, _sign in got or ():
                if free_names(render(index)) & set(was.inames):
                    raise Unscalable(f"`{shown(now)}` adds up terms of unequal scale")
            if got and was.op not in _MOVES_THROUGH:
                raise Unscalable(f"`{shown(now)}` is not linear")
            return got
        if isinstance(was, tuple) or isinstance(was, EXPR_NODE_TYPES):
            olds = was if isinstance(was, tuple) else init_args(was)
            news = now if isinstance(now, tuple) else init_args(now)
            for a, b in zip(olds, news, strict=True):
                self.same(a, b)
            return ()
        if was is not now and was != now:
            raise Unscalable(f"`{now}` stands for `{was}`")
        return ()

    def common(self, was: Any, now: Any, pairs: Sequence) -> tuple[Power, ...] | None:
        """The one power that all parts carry."""
        found = [got for a, b in pairs if (got := self.power(a, b)) is not None]
        for got in found[1:]:
            if _cancelled([*got, *((index, -sign) for index, sign in found[0])]):
                raise Unscalable(f"`{shown(now)}` adds up terms of unequal scale")
        return found[0] if found else None


def _check_named_values(checker: _Check, was: Stmt, now: Stmt) -> None:
    """Each ``let`` value is a part of the new expression where the old one was.

    :meth:`_Check.same` has compared the expressions already, so their parts at
    one place are the old value times the power it has to carry.
    """
    pairs = list(_pairs(was.expr, now.expr)) if was.lets or now.lets else []
    named = [(a, b) for a, b in pairs if _is_one_of(a, was.lets)]
    for value in now.lets:
        if _is_one_of(value, [b for _a, b in named]):
            continue
        old = [let for let in was.lets if _alike(let, value)]
        if not old:
            raise Unscalable(f"the named value `{shown(value)}` is not in the kernel")
        if any(_name(node) in checker.params for node, _same in _pairs(value, value)):
            raise Unscalable(f"the named value `{shown(value)}` reads the buffer")
        checker.same(old[0], value)
    for _a, b in named:
        if not _is_one_of(b, now.lets):
            raise Unscalable(f"`{shown(b)}` has lost its name")


def _same_access(a: Access, b: Access) -> bool:
    return a.array == b.array and structurally_equal(a.indices, b.indices)


def check(
    old: Term,
    new: Term,
    params: Collection[str],
    axis: int,
    powers: np.ndarray,
    claims: Mapping[str, Absorber],
) -> None:
    """Refuse ``new`` unless it is ``old`` with the buffer scaled, to the last bit.

    Same instances, same cells, same operations. Each expression carries the
    power of the cell it is stored in, and none where that is another array.
    """
    if [(n, t) for n, t in old.params] != [(n, t) for n, t in new.params]:
        raise Unscalable("the kernel takes other arguments")
    checker = _Check(old, new, params, axis, powers, claims)
    for was, now in zip(old.stmts, new.stmts, strict=True):
        if (
            was.inames != now.inames
            or was.kind != now.kind
            or was.order != now.order
            or not was.domain.is_equal(now.domain)
            or not _same_access(was.assignee, now.assignee)
        ):
            raise Unscalable(f"statement {now.id} runs at other places")
        checker.same(was.guard, now.guard)
        if len(was.path) != len(now.path):
            raise Unscalable(f"statement {now.id} has other conditions")
        for (a, there), (b, here) in zip(was.path, now.path, strict=True):
            if not there.is_equal(here):
                raise Unscalable(f"a condition of statement {now.id} has other places")
            checker.same(a, b)
        to = was.assignee
        checker.same(
            was.expr, now.expr,
            ((to.indices[axis], 1),) if to.array in checker.params else (),
        )
        _check_named_values(checker, was, now)
    claimed = _claimed(old)
    if claimed != _claimed(new):
        raise Unscalable("the kernel claims something else")
    for name, was_table in checker.old.items():
        if f"'{name}'" in claimed and (
            name not in checker.new
            or not np.array_equal(was_table.values, checker.new[name].values)
        ):
            raise Unscalable(f"a claim of {old.name} reads {name}, which has changed")


# }}}


def headroom(values: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """The powers of two each slice along ``axis`` can take and stay as exact."""
    info = np.finfo(values.dtype)
    parts = [values.real, values.imag] if values.dtype.kind == "c" else [values]
    size = values.shape[axis]
    low, high = np.full(size, -4000), np.full(size, 4000)
    for part in parts:
        flat = np.moveaxis(part, axis, 0).reshape(size, -1)
        exponent = np.frexp(flat)[1].astype(np.int64)
        there = flat != 0
        top = np.where(there, exponent, -4000).max(axis=1)
        least = np.where(there, exponent, 4000).min(axis=1)
        high = np.minimum(high, info.maxexp - top)
        # An entry that is subnormal already may only grow.
        low = np.maximum(low, np.minimum(info.minexp + 1 - least, 0))
    return low, high


def sizes_at(values: np.ndarray, axis: int) -> np.ndarray:
    """The largest entry of each slice of a table along ``axis``."""
    flat = np.moveaxis(np.abs(values), axis, 0).reshape(values.shape[axis], -1)
    return flat.max(axis=1).astype(np.float64)


def shifts(
    old: Mapping[str, Any], absorbers: Collection[Absorber], size: int
) -> tuple[np.ndarray, np.ndarray]:
    """The powers that every table among ``absorbers`` can take."""
    low, high = np.full(size, -4000), np.full(size, 4000)
    for absorber in absorbers:
        values = old[absorber.table].values
        for axis, sign in absorber.axes:
            least, most = headroom(values, axis)
            if sign < 0:
                least, most = -most, -least
            n = min(size, len(least))
            low[:n] = np.maximum(low[:n], least[:n])
            high[:n] = np.minimum(high[:n], most[:n])
    return low, high
