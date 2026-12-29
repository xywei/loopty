"""Core Term IR expression, access, reduction, statement, and array-type nodes."""

from __future__ import annotations

from collections.abc import (
    Iterable,
    Sequence,
)
from dataclasses import (
    dataclass,
    field,
    replace,
)
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Self,
)

import islpy as isl
from lanky.ir import (
    Add,
    Comparison,
    ExprTerm,
    LogicalAnd,
    OpKind,
    Product,
    render,
    structurally_equal,
)
from lanky.traits import OpTrait as LankyOpTrait
from lanky.traits import register_op_traits as register_lanky_op_traits

from loopty import _lazy_module
from loopty.ir.expr import (
    VAR_TYPES,
    Select,
    structural_value_key,
)

if TYPE_CHECKING:
    import numpy as np
else:
    np: Any = _lazy_module("numpy", globals(), "np")


#: A pymbolic expression. Kept loose on purpose: lanky's term classes (``Sum``,
#: ``Forall``, ``Abs``) and pymbolic's primitives both appear here.
Expression = Any


#: Candidate names for the offsets array of a ragged axis, most specific first.
#: The first one that is a parameter of the term is the array a ragged access is
#: flattened through; if none is, lowering adds an argument named
#: ``off_<counts>``. The rule lives here rather than in :mod:`loopty.backends.lower`
#: because several modules read it: lowering, which indexes through the
#: offsets, :func:`loopty.ir.flow.statement_accesses`, which lists that index as a
#: read, and the native run and the interpreter, which index through the same
#: array (:func:`declared_layout`).
OFFSETS_CANDIDATES = ("off_{counts}", "{counts}_off", "off")


#: How a ragged loop bound appears as a parameter of a statement domain: the
#: counts name, an underscore, and the enclosing iname. For a loop over
#: ``val.dom[r]`` of ``val: Arr[Fin[n], Fin[cnt], Real]`` that is ``cnt_r``, and
#: lowering assigns it ``off[r+1] - off[r]`` (or ``cnt[r]`` when the counts array
#: itself is a parameter) in a scalar temporary inside the ``r`` loop. It lives
#: here, with :data:`COUNT_PARAM_REFLECTED`, because two modules recognize it:
#: lowering, which assigns the parameter, and :mod:`loopty.ir.flow`, which lists
#: the read that assignment makes.
COUNT_PARAM = "{counts}_{iname}"


#: The same bound as the tracer spells it when it reflects the non-affine term
#: ``cnt[r]`` into a fresh isl parameter (see ``loopty.ir.idx``). Both spellings are
#: recognized, so that a hand-written term and a traced one lower the same way.
#:
#: It is a spelling and not the definition. A traced term records what it
#: actually allocated on :attr:`Term.reflected`, which is where a parameter that
#: had to be suffixed to dodge a collision is found; this pattern is the
#: fallback for a term written by hand, which records nothing.
COUNT_PARAM_REFLECTED = "nl_{counts}_{iname}"


def count_param_names(counts: str, iname: str) -> tuple[str, ...]:
    """Every spelling of one ragged bound parameter, most direct first."""
    return (
        COUNT_PARAM.format(counts=counts, iname=iname),
        COUNT_PARAM_REFLECTED.format(counts=counts, iname=iname),
    )


def declared_offsets(params: Iterable[tuple[str, Any]], counts: str) -> str | None:
    """The parameter holding the offsets of a ragged axis over ``counts``."""
    names = {name for name, _ in params}
    for pattern in OFFSETS_CANDIDATES:
        candidate = pattern.format(counts=counts)
        if candidate in names:
            return candidate
    return None


def declared_layout(
    params: Iterable[tuple[str, Any]],
    stated: Iterable[tuple[str, str | None]] = (),
) -> dict[str, tuple[str | None, str | None]]:
    """The arguments each ragged parameter is indexed through, as lowering does."""
    listed = tuple(params)
    types = dict(listed)
    overrides = dict(stated)
    out: dict[str, tuple[str | None, str | None]] = {}
    for name, typ in listed:
        if not isinstance(typ, ArrType) or not any(typ.ragged):
            continue
        axis = typ.ragged.index(True)
        size = typ.axes[axis]
        if axis != 1 or len(typ.axes) != 2 or not isinstance(size, VAR_TYPES):
            continue
        counts = size.name if isinstance(types.get(size.name), ArrType) else None
        if size.name in overrides:
            offsets = overrides[size.name]
        else:
            offsets = declared_offsets(listed, size.name)
        if counts is None and offsets is None:
            continue
        out[name] = (counts, offsets)
    return out


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class ExplicitProduct(Product):
    """A written multiplication by -1, distinct from a symbolic negation."""


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class Difference(Add):
    """``a - b`` as a kernel's body wrote it: a sum whose last term is subtracted."""


def subtracted(expr: Any, position: int) -> bool:
    """Whether the operand at ``position`` of the sum ``expr`` is subtracted."""
    return (
        isinstance(expr, Difference)
        and position > 0
        and position == len(expr.children) - 1
    )


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class FiberSelector(Select):
    """A source coordinate if it selects an existing row, or the empty row -1."""

    @classmethod
    def at(cls, index: Any, extent: Any) -> FiberSelector:
        return cls(
            LogicalAnd((
                Comparison(index, ">=", 0),
                Comparison(index, "<", extent),
            )),
            index,
            -1,
        )


@dataclass(frozen=True, eq=False, repr=False)
class Access(ExprTerm):
    """One array reference."""

    op: ClassVar[OpKind] = OpKind.CUSTOM
    op_trait: ClassVar[LankyOpTrait] = LankyOpTrait.PURE

    array: str
    indices: tuple[Expression, ...]

    def children(self) -> tuple[Any, ...]:
        return tuple(self.indices)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        old = self.indices
        if len(old) == len(new_children) and all(
            a is b for a, b in zip(old, new_children, strict=True)
        ):
            return self
        return type(self)(self.array, tuple(new_children))

    def structural_key(self) -> tuple[Any, ...]:
        return (
            OpKind.CUSTOM,
            type(self),
            self.array,
            tuple(structural_value_key(i) for i in self.indices),
        )

    def render_term(self, outer: int = 0) -> str:
        idx = ", ".join(render(i) for i in self.indices)
        return f"{self.array}[{idx}]"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Access):
            return NotImplemented
        return self.array == other.array and structurally_equal(
            self.indices, other.indices
        )

    def __ne__(self, other: object) -> bool:
        res = self.__eq__(other)
        return NotImplemented if res is NotImplemented else not res

    def __hash__(self) -> int:
        return self._structural_hash()


@dataclass(frozen=True, eq=False, repr=False)
class Reduction(ExprTerm):
    """A reduction over ``inames``, the term ``lanky.sum`` and friends lower to."""

    op_trait: ClassVar[LankyOpTrait] = LankyOpTrait.PURE

    op: str = field()
    inames: tuple[str, ...]
    domain: isl.Set
    body: Expression
    exactness: str
    loop_domain: isl.Set | None = None
    unnarrowed: tuple[tuple[str, str], ...] = ()
    clause: Expression | None = None
    outer: isl.Set | None = None
    dtype: Any | None = None

    def __post_init__(self) -> None:
        binders = ", ".join(self.inames)
        _check_domains(self.domain, self.loop_domain, f"the sum over {binders}")

    def children(self) -> tuple[Any, ...]:
        if self.clause is not None:
            return (self.body, self.clause)
        return (self.body,)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        expected = 2 if self.clause is not None else 1
        if len(new_children) != expected:
            raise ValueError(
                f"Reduction expects {expected} child(ren), got {len(new_children)}"
            )
        new_body = new_children[0]
        new_clause = None if expected == 1 else new_children[1]
        if new_body is self.body and new_clause is self.clause:
            return self
        return replace(self, body=new_body, clause=new_clause)

    def structural_key(self) -> tuple[Any, ...]:
        return (
            OpKind.CUSTOM,
            type(self),
            self.op,
            self.inames,
            str(self.domain),
            structural_value_key(self.body),
            self.exactness,
            None if self.loop_domain is None else str(self.loop_domain),
            self.unnarrowed,
            structural_value_key(self.clause),
            None if self.outer is None else str(self.outer),
            getattr(self.dtype, "str", repr(self.dtype)),
        )

    def render_term(self, outer: int = 0) -> str:
        binders = ", ".join(self.inames)
        clause = f" if {render(self.clause)}" if self.clause is not None else ""
        return f"{self.op}({render(self.body)} for {binders}{clause})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Reduction):
            return NotImplemented
        return (
            self.op == other.op
            and self.inames == other.inames
            and self.domain == other.domain
            and structurally_equal(self.body, other.body)
            and self.exactness == other.exactness
            and self.loop_domain == other.loop_domain
            and self.unnarrowed == other.unnarrowed
            and structurally_equal(self.clause, other.clause)
            and self.outer == other.outer
            and structurally_equal(self.dtype, other.dtype)
        )

    def __ne__(self, other: object) -> bool:
        res = self.__eq__(other)
        return NotImplemented if res is NotImplemented else not res

    def __hash__(self) -> int:
        return self._structural_hash()


register_lanky_op_traits(FiberSelector, LankyOpTrait.PURE)


register_lanky_op_traits(Access, LankyOpTrait.PURE)


register_lanky_op_traits(Reduction, LankyOpTrait.PURE)


@dataclass(frozen=True)
class Stmt:
    """One statement instance family: a domain plus what it computes."""

    id: str
    inames: tuple[str, ...]
    domain: isl.Set
    assignee: Access
    expr: Expression
    kind: str
    guard: Expression | None
    where: str
    order: tuple[int, ...] = ()
    loop_domain: isl.Set | None = None
    unnarrowed: tuple[tuple[str, str], ...] = ()
    exactness: str | None = None
    text: str = ""
    spelled: tuple[str, ...] = ()
    unrolled: tuple[tuple[str, int], ...] = ()
    path: tuple[tuple[Expression, isl.Set], ...] = ()
    role: str = ""
    lets: tuple[Expression, ...] = ()

    def __post_init__(self) -> None:
        _check_domains(self.domain, self.loop_domain, f"statement {self.id}")


def numbered(
    stmts: Iterable[Stmt], places: Iterable[Iterable[tuple[float, ...]]]
) -> tuple[Stmt, ...]:
    """``stmts`` in the order ``places`` gives, one position per loop depth.

    A statement's ``order`` is its position outside its first loop, then inside
    that loop, and so on: one number more than it has loops. ``places`` has a
    tuple for each of them, compared as tuples are, so that a transform can put
    a statement between two others. They become consecutive integers here.
    """
    stmts = tuple(stmts)
    left = [list(place) for place in places]
    done: list[list[int]] = [[] for _ in stmts]
    for depth in range(max(map(len, left), default=0)):
        bodies: dict[tuple, set[tuple[float, ...]]] = {}
        keys = [
            (tuple(own), tuple(stmt.inames[:depth]))
            for own, stmt in zip(done, stmts, strict=True)
        ]
        for key, place in zip(keys, left, strict=True):
            if depth < len(place):
                bodies.setdefault(key, set()).add(place[depth])
        numbers = {
            key: {at: k for k, at in enumerate(sorted(found))}
            for key, found in bodies.items()
        }
        for key, place, own in zip(keys, left, done, strict=True):
            if depth < len(place):
                own.append(numbers[key][place[depth]])
    return tuple(
        replace(stmt, order=tuple(own)) for stmt, own in zip(stmts, done, strict=True)
    )


def own_places(stmt: Stmt) -> list[tuple[float, ...]]:
    """The positions of ``stmt`` as it has them, for :func:`numbered`.

    A transform may write fewer numbers than there are depths: the place of a
    nest, and then the place of the statement in the innermost loop. The depths
    between them hold one loop each, and are zeros here.
    """
    depth = len(stmt.inames) + 1
    outer, inner = stmt.order[:1], stmt.order[1:]
    zeros = (0,) * (depth - len(stmt.order))
    return [(at,) for at in (*outer, *zeros, *inner)[:depth]]


def placed(stmts: Iterable[Stmt], replaced: Iterable[Stmt]) -> tuple[Stmt, ...]:
    """``stmts`` with one position per loop depth, where a transform wrote more.

    A transform that puts several statements where one of ``replaced`` was
    gives them that statement's order followed by numbers of its own. isl reads
    one position per depth and would drop what is left over, so two statements
    of one loop body would have no order. Their numbers say only which comes
    first. Two that follow each other are in one loop where they name one loop,
    as loopy reads them.
    """
    stmts = tuple(stmts)
    present = {stmt.order for stmt in stmts}
    places = [own_places(stmt) for stmt in stmts]
    changed = False
    for old in replaced:
        base = old.order
        if len(base) != len(old.inames) + 1 or base in present:
            continue
        group = [k for k, stmt in enumerate(stmts) if stmt.order[: len(base)] == base]
        if all(len(stmts[k].order) <= len(stmts[k].inames) + 1 for k in group):
            continue
        changed = True
        group.sort(key=lambda k: stmts[k].order)
        # the loops every one of them is in; the others are loops they add
        outer = min(_shared(stmts[k].inames, old.inames) for k in group)
        follow = _followed([stmts[k] for k in group], outer)
        for k, at in zip(group, follow, strict=True):
            places[k][outer:] = [(base[outer], at[0]), *((here,) for here in at[1:])]
    return numbered(stmts, places) if changed else _filled(stmts)


def sequenced(stmts: Iterable[Stmt]) -> tuple[Stmt, ...]:
    """``stmts`` with one position per loop depth, whatever a transform wrote.

    :func:`placed` for a transform that replaces a whole loop nest: the numbers
    past a statement's own depth say which statement of the nest comes first.
    :func:`own_places` says what an order that is too short means.
    """
    stmts = tuple(stmts)
    nests: dict[Any, list[int]] = {}
    for k, stmt in enumerate(stmts):
        nests.setdefault(stmt.order[:1], []).append(k)
    places = [own_places(stmt) for stmt in stmts]
    changed = False
    for first, group in nests.items():
        if all(len(stmts[k].order) <= len(stmts[k].inames) + 1 for k in group):
            continue
        changed = True
        group.sort(key=lambda k: stmts[k].order)
        follow = _followed([stmts[k] for k in group], 0)
        for k, at in zip(group, follow, strict=True):
            places[k] = [(*first, at[0]), *((here,) for here in at[1:])]
    return numbered(stmts, places) if changed else _filled(stmts)


def _filled(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
    """``stmts``, those with a number for some depths given one for each."""
    return tuple(
        replace(stmt, order=tuple(at for (at,) in own_places(stmt)))
        if stmt.order and len(stmt.order) <= len(stmt.inames)
        else stmt
        for stmt in stmts
    )


def _followed(stmts: Sequence[Stmt], outer: int) -> list[list[int]]:
    """The positions, from depth ``outer`` in, of statements that follow each other.

    Two of them are in one loop where they name one loop, as loopy reads them.
    """
    out: list[list[int]] = []
    before: tuple[str, ...] = ()
    for stmt in stmts:
        depth = len(stmt.inames) - outer
        if out:
            same = _shared(before, stmt.inames) - outer
            at = [*out[-1][:same], out[-1][same] + 1, *(0,) * (depth - same)]
        else:
            at = [0] * (depth + 1)
        out.append(at)
        before = stmt.inames
    return out


def _shared(some: Sequence[str], others: Sequence[str]) -> int:
    """How many loops two statements have in common, from the outermost in."""
    count = 0
    for one, other in zip(some, others, strict=False):
        if one != other:
            break
        count += 1
    return count


def _check_domains(domain: Any, loop_domain: Any, what: str) -> None:
    """Refuse a domain whose dimensions break :func:`loopty.ir.names.check_names`."""
    from loopty.ir.names import check_names

    check_names(domain, f"the domain of {what}")
    if loop_domain is not None:
        check_names(loop_domain, f"the loop domain of {what}")


@dataclass(frozen=True, eq=False)
class ArrType:
    """The type of an array parameter: axis sizes, element sort, raggedness."""

    axes: tuple[Expression, ...]
    dtype: object
    ragged: tuple[bool, ...]
    domain: Any = None
    layout: Any = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArrType):
            return NotImplemented
        from lanky.terms import structurally_equal

        return (
            self.ragged == other.ragged
            and self.domain == other.domain
            and self.layout == other.layout
            and structurally_equal(self.dtype, other.dtype)
            and structurally_equal(self.axes, other.axes)
        )

    def __hash__(self) -> int:
        return hash((self.axes, self.dtype, self.ragged, self.domain, self.layout))

    def __post_init__(self) -> None:
        if len(self.axes) != len(self.ragged):
            raise ValueError(
                f"{len(self.axes)} axes but {len(self.ragged)} raggedness flags"
            )
        if self.layout is not None:
            if self.domain is None:
                raise ValueError("a declared storage layout needs a logical domain")
            self.layout.check_domain(self.domain)
        if self.domain is not None and self.axes:
            raise ValueError("an array over a domain has no axes of its own")

    @property
    def ndim(self) -> int:
        """Number of index axes."""
        if self.domain is not None:
            return int(self.domain.ndim)
        return len(self.axes)

    @property
    def shape_terms(self) -> tuple[Expression, ...]:
        """The terms the array's shape mentions sizes in."""
        if self.domain is None:
            return tuple(
                axis
                for axis, ragged in zip(self.axes, self.ragged, strict=True)
                if not ragged
            )
        from lanky.terms import Var

        return tuple(Var(name) for name in sorted(self.domain.size_names()))


class _Names(frozenset):
    """A frozenset of names that prints them sorted (see :class:`Hypothesis`)."""

    def __repr__(self) -> str:
        if not self:
            return "frozenset()"
        return "frozenset({" + ", ".join(repr(name) for name in sorted(self)) + "})"
