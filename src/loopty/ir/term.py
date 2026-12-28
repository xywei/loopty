"""The Term IR: what tracing produces and what lowering consumes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Self

import islpy as isl
from lanky.ir import (
    Add,
    Comparison,
    ExprTerm,
    LogicalAnd,
    OpKind,
    Product,
    Subscript,
    Var,
    render,
    structurally_equal,
)
from lanky.traits import OpTrait as LankyOpTrait
from lanky.traits import register_op_traits as register_lanky_op_traits

from loopty import _lazy_module
from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_OR_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    Select,
    structural_value_key,
)

if TYPE_CHECKING:
    import numpy as np
else:
    np: Any = _lazy_module("numpy", globals(), "np")

__all__ = [
    "COUNT_PARAM",
    "COUNT_PARAM_REFLECTED",
    "OFFSETS_CANDIDATES",
    "Access",
    "Argument",
    "ArrType",
    "Binder",
    "Call",
    "Callsite",
    "Difference",
    "Expression",
    "ExplicitProduct",
    "Fiber",
    "FiberSelector",
    "Hypothesis",
    "Reduction",
    "Requirement",
    "Scope",
    "ScopedTemp",
    "Stmt",
    "Term",
    "commutes",
    "commuting_op",
    "count_param_names",
    "declared_layout",
    "declared_offsets",
    "free_name_sorts",
    "free_name_sorts_message",
    "subtracted",
]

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


def commutes(stmt: Stmt, term: Term | None = None) -> bool:
    """Whether two of ``stmt``'s updates of one cell may be reordered."""
    from lanky.terms import Extremum

    if (
        stmt.exactness is not None
        and isinstance(stmt.expr, Extremum)
        and stmt.expr.function in ("min", "max")
    ):
        return True
    return stmt.exactness in ("reassoc", "approx") or (
        stmt.exactness == "exact"
        and term is not None
        and stmt.id in term.integer_accumulations
    )


def commuting_op(stmt: Stmt, term: Term | None = None) -> str | None:
    """The commutative-associative update operator of ``stmt``, or ``None``.

    Two updates of one cell commute only when both use the same operator:
    ``"sum"`` (``+=`` and ``-=``), ``"min"``, ``"max"``, or ``"or"`` (``|=``).
    """
    if stmt.kind != "accumulate" or not commutes(stmt, term):
        return None
    from lanky.terms import Extremum

    expr = stmt.expr
    if isinstance(expr, ADD_TYPES):
        return "sum"
    if isinstance(expr, BITWISE_OR_TYPES):
        return "or"
    if isinstance(expr, Extremum) and expr.function in ("min", "max"):
        return expr.function
    return None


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


@dataclass(frozen=True, eq=False)
class Hypothesis:
    """A proposition a fact about a program may assume, and what it rests on."""

    claim: Any
    source: str
    rests_on: tuple[str, ...] = ()
    mentions: frozenset[str] = frozenset()
    #: Producer values whose native storage width the proof relies on.
    stored_arrays: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # A frozenset of strings prints in the order of the process's hash
        # seed, and a program fact's term in the JSON ledger is a repr with
        # this in it, so two runs of one file wrote two ledgers (#298).
        object.__setattr__(self, "mentions", _Names(self.mentions))


@dataclass(frozen=True, eq=False)
class Requirement:
    """What a call's contract checks of an array an earlier call wrote."""

    call: str
    kernel: str
    definition: str
    where: str
    param: str
    array: str
    kind: str
    writer: str
    statement: str
    claim: Any
    offered: tuple[Hypothesis, ...] = ()
    used: tuple[Hypothesis, ...] = ()
    question: Any = None
    reason: str = ""
    flag: str | None = None
    message: str = ""

    @property
    def decided(self) -> bool:
        """Whether isl decided the requirement; ``flag`` says whether it is checked."""
        return self.question is not None


@dataclass(frozen=True, eq=False)
class Scope:
    """What holds where one call of a program runs."""

    call: str
    kernel: str
    where: str
    statements: tuple[str, ...]
    hypotheses: tuple[Hypothesis, ...] = ()


@dataclass(frozen=True)
class Binder:
    """A loop of the source: the target of a ``for``, or the binder of a sum."""

    name: str
    binder: str
    where: str = ""
    sum: bool = False
    scope: tuple[str, ...] = ()
    #: One of the loops over the axis of a ``batch``, which are one loop to a user.
    lanes: bool = False


@dataclass(frozen=True, eq=False)
class Fiber:
    """A fiber a program's body reads a size off, ``x.dom[0].size``."""

    made: str
    where: str
    array: str
    index: tuple[int, ...]
    extents: tuple[Expression, ...]

    @property
    def spelled(self) -> str:
        """The fiber as the body wrote it: ``x.dom[0]``."""
        return f"{self.array}.dom" + "".join(f"[{k}]" for k in self.index)


@dataclass(frozen=True)
class Callsite:
    """A call a term holds: a kernel's inlined call, or a program's call."""

    labels: tuple[str, ...]
    kernel: str
    where: str = ""
    arrays: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, eq=False)
class Argument:
    """What one argument of a call inside a kernel's body is, in the caller's names."""

    param: str
    kind: str
    spelled: str
    array: str | None = None
    prefix: tuple[Expression, ...] = ()
    index: Argument | None = None
    value: Expression = None
    sort: Any = None
    written: bool = False
    unfixed: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class Call:
    """One call of a kernel inside another kernel's body, inlined."""

    callee: str
    definition: str
    label: str
    where: str
    inames: tuple[str, ...]
    domain: isl.Set
    arguments: tuple[Argument, ...] = ()
    statements: tuple[str, ...] = ()
    post: Expression | None = None
    postcondition: str | None = None
    returns: bool = False
    loop_domain: isl.Set | None = None
    unnarrowed: tuple[tuple[str, str], ...] = ()
    unknown: str = ""
    within: tuple[str, ...] = ()
    paths: tuple[isl.Set, ...] = ()


@dataclass(frozen=True)
class ScopedTemp:
    """A scratch array declared with ``scratch(...)``, scoped to enclosing loops."""

    name: str
    typ: ArrType
    scope: tuple[str, ...] = ()
    memory: str = "auto"

    def __post_init__(self) -> None:
        if self.memory not in ("auto", "private", "local"):
            raise ValueError(
                f"ScopedTemp memory must be 'auto', 'private', or 'local', "
                f"got {self.memory!r}"
            )


@dataclass(frozen=True)
class Term:
    """A traced kernel."""

    name: str
    params: tuple[tuple[str, ArrType | object], ...]
    sizes: tuple[str, ...]
    stmts: tuple[Stmt, ...]
    post: Expression | None
    reflected: tuple[tuple[str, Expression], ...] = ()
    temporaries: tuple[tuple[str, ArrType], ...] = ()
    #: The temporaries a kernel declares ``Scratch[...]``: its own arrays, which
    #: no caller passes and which it reads only where it wrote them.
    scratch: tuple[str, ...] = ()
    #: Loop-scoped (or top-level) scratch arrays declared via ``scratch(...)``.
    #: Each entry is also listed in ``temporaries`` for its ``ArrType``, while
    #: this record carries its enclosing ``scope`` and ``memory`` preference.
    scoped_temporaries: tuple[ScopedTemp, ...] = ()
    offsets: tuple[tuple[str, str | None], ...] = ()
    where: str = ""
    temporaries_like: tuple[tuple[str, str], ...] = ()
    requirements: tuple[Requirement, ...] = ()
    scopes: tuple[Scope, ...] = ()
    deferred_offsets: tuple[str, ...] = ()
    fibers: tuple[Fiber, ...] = ()
    tables: tuple[tuple[str, Any], ...] = ()
    calls: tuple[Call, ...] = ()
    result: str | None = None
    binders: tuple[Binder, ...] = ()
    callsites: tuple[Callsite, ...] = ()
    set_aside: tuple[str, ...] = ()
    exit_hypotheses: tuple[Hypothesis, ...] = ()
    #: Conditions Python evaluated whose branches left no use in a statement.
    #: They read at their source position and write no cell.
    evaluations: tuple[Stmt, ...] = ()
    #: Storage explicitly selected for a program-owned domain array.
    temporary_storage: tuple[tuple[str, str], ...] = ()
    #: Each immutable buffer of physical row lengths and its ragged argument.
    stored_counts: tuple[tuple[str, str], ...] = ()
    #: Counts whose first ragged consumer occurs after a write.
    deferred_counts: tuple[str, ...] = ()
    #: What every call's sizes satisfy, by ``require(n >= 1)``
    #: (:mod:`loopty.ir.size_conditions`). The statements' domains assume it.
    size_conditions: tuple[Any, ...] = ()

    @property
    def omittable_inputs(self) -> frozenset[str]:
        """Source arguments that may disappear from the checked device signature."""
        from loopty.ir.flow import statement_accesses

        return frozenset(self.set_aside).union(
            access[0] for event in self.evaluations
            for access in statement_accesses(event, self)
        )

    @property
    def param_names(self) -> tuple[str, ...]:
        """Parameter names, in signature order."""
        return tuple(name for name, _ in self.params)

    @property
    def checks(self) -> tuple[tuple[str, str], ...]:
        """The checked points: each flag temporary, with what a failure raises."""
        return tuple(
            (requirement.flag, requirement.message)
            for requirement in self.requirements
            if requirement.flag is not None
        )

    @property
    def checked_arrays(self) -> frozenset[str]:
        """The arrays a checked point reads, each stored in 64 bits compiled."""
        checked = {req.array for req in self.requirements if req.flag is not None}
        for group in (
            *(req.used for req in self.requirements),
            *(scope.hypotheses for scope in self.scopes),
        ):
            for hypothesis in group:
                checked.update(hypothesis.stored_arrays)
        return frozenset(checked)

    @property
    def array_types(self) -> dict[str, ArrType]:
        """The type of every array the term touches: parameters, temporaries, tables."""
        from loopty.ir.table import table_type

        out = {name: typ for name, typ in self.params if isinstance(typ, ArrType)}
        out.update(self.temporaries)
        for name, owner in self.stored_counts:
            out[name] = ArrType((out[owner].axes[0],), np.int64, (False,))
        out.update((name, table_type(values)) for name, values in self.tables)
        return out

    @cached_property
    def access_check_sizes(self) -> tuple[isl.Set, ...] | None:
        """Sizes at which an access may leave its array, or None when data decides."""
        from loopty.verify.refusal import access_check_sizes

        return access_check_sizes(self)

    @cached_property
    def subscript_spans(self) -> tuple[Any, ...]:
        """Index arithmetic computed in a numpy integer, bounded at each size."""
        from loopty.verify.refusal import subscript_spans

        return subscript_spans(self)

    @cached_property
    def condition_spans(self) -> tuple[Any, ...]:
        """Arithmetic of a condition isl states, computed in a numpy integer."""
        from loopty.verify.refusal import condition_spans

        return condition_spans(self)

    @cached_property
    def explicit_data_bounds(self) -> dict[str, Any]:
        """Reflected data-dependent expressions outside the declared ragged layout."""
        from loopty.ir.flow import _bound_rows
        from loopty.ir.trace import accesses_in

        if not self.reflected:
            return {}
        layout = _bound_rows(self)
        return {
            name: value for name, value in self.reflected
            if name not in layout and accesses_in(value)
        }

    @cached_property
    def lengths_read(self) -> frozenset[str]:
        """The ragged row lengths the body reads as values, by their parameters."""
        from loopty.ir.flow import _bound_rows
        from loopty.ir.trace import _nodes

        if not self.reflected:
            return frozenset()
        rows = _bound_rows(self)
        if not rows:
            return frozenset()
        named: set[str] = set()
        for stmt in (*self.stmts, *self.evaluations):
            for source in (stmt.expr, stmt.guard, tuple(stmt.assignee.indices)):
                named.update(
                    node.name
                    for node in _nodes(source)
                    if isinstance(node, VAR_TYPES)
                )
        return frozenset(name for name in rows if name in named)

    @cached_property
    def integer_accumulations(self) -> frozenset[str]:
        """Updates and sums for which reordering addition preserves every bit."""
        from loopty.ir.contract import native_storage
        from loopty.ir.promotion import Promotion
        from loopty.ir.trace import reductions_in

        promotion = Promotion(self)
        integral = set()
        for stmt in self.stmts:
            if stmt.exactness is not None or stmt.kind == "accumulate":
                array = promotion.arrays.get(stmt.assignee.array)
                storage = native_storage(array.dtype) if array is not None else None
                dtype = promotion.types(stmt.expr)[1]
                if (
                    storage is not None
                    and storage.kind in "iu"
                    and dtype is not None
                    and dtype.kind in "iu"
                ):
                    integral.add(stmt.id)
            for position, reduction in enumerate(reductions_in(stmt.expr)):
                dtype = promotion.types(reduction)[1]
                if reduction.op == "sum" and dtype is not None and dtype.kind in "iu":
                    integral.add(f"{stmt.id}:{position}")
        return frozenset(integral)

    def offsets_of(self, counts: str) -> str | None:
        """The offsets array the rows over ``counts`` are indexed through."""
        stated = dict(self.offsets)
        if counts in stated:
            return stated[counts]
        return declared_offsets(self.params, counts)

    @cached_property
    def distinct_inputs(self) -> frozenset[str]:
        """Index arrays whose verified injectivity remains true throughout the term."""
        from loopty.ir.contract import counts_family
        from loopty.ir.idx import Distinct

        writes = {stmt.assignee.array for stmt in self.stmts}
        inputs = set()
        for name, typ in self.params:
            if not isinstance(typ, ArrType) or not isinstance(typ.dtype, Distinct):
                continue
            family = counts_family(typ)
            if name in writes or (
                family and (family in writes or self.offsets_of(family) in writes)
            ):
                continue
            inputs.add(name)
        return frozenset(inputs)

    @property
    def reflections(self) -> Any:
        """This term's :class:`loopty.ir.idx.Reflections`, rebuilt from the record."""
        from loopty.ir.idx import Reflections

        table = Reflections()
        table.reserve(self.param_names)
        table.reserve(name for name, _ in self.temporaries)
        table.reserve(name for name, _ in self.tables)
        table.reserve(self.sizes)
        for stmt in self.stmts:
            table.reserve(stmt.inames)
        for name, expr in self.reflected:
            table.adopt(name, expr)
        return table

    def stmt(self, stmt_id: str) -> Stmt:
        """The statement with the given id."""
        for stmt in self.stmts:
            if stmt.id == stmt_id:
                return stmt
        raise KeyError(stmt_id)

    def scoped_temp(self, name: str) -> ScopedTemp | None:
        """The :class:`ScopedTemp` record for ``name``, or ``None``."""
        for temp in self.scoped_temporaries:
            if temp.name == name:
                return temp
        return None

    def scope_of(self, name: str) -> tuple[str, ...]:
        """Enclosing loop inames scoping ``name``, or ``()`` if not loop-scoped."""
        temp = self.scoped_temp(name)
        return () if temp is None else temp.scope


# {{{ sorts that are free names


#: What to write instead of a builtin type name, by that name.
_SORT_HINTS = {
    "float": "Real (from lanky.prelude) or a numpy type such as np.float64",
    "complex": "Complex (from lanky.prelude) or a numpy type such as np.complex128",
    "int": (
        "Nat or Int (from lanky.prelude), Fin[n] for an index, or a numpy "
        "type such as np.int64"
    ),
}


def free_name_sorts(params: Iterable[tuple[str, Any]]) -> tuple[tuple[str, str], ...]:
    """Every parameter whose sort is a bare free name, with that name."""
    out: list[tuple[str, str]] = []
    for name, typ in params:
        sort = typ.dtype if isinstance(typ, ArrType) else typ
        if isinstance(sort, VAR_TYPES):
            out.append((name, sort.name))
    return tuple(out)


def free_name_sorts_message(
    owner: str, params: Iterable[tuple[str, Any]], found: Iterable[tuple[str, str]]
) -> str:
    """The refusal of a signature whose sorts include free names."""
    arrays = {name for name, typ in params if isinstance(typ, ArrType)}
    found = tuple(found)
    items = [
        f"the elements of {name} as {sort}" if name in arrays else f"{name}: {sort}"
        for name, sort in found
    ]
    listing = items[-1]
    if len(items) > 1:
        listing = f"{', '.join(items[:-1])} and {listing}"
    hints = []
    for sort in dict.fromkeys(sort for _name, sort in found):
        hint = _SORT_HINTS.get(sort)
        if hint is None:
            hint = (
                "Real or a numpy type such as np.float64 for a floating-point "
                "value, and Nat, Int or Fin[n] for a whole number, or import "
                "the sort you meant"
            )
        hints.append(f"for {sort} write {hint}")
    advice = "; ".join(hints)
    return (
        f"{owner} declares {listing}, and a sort written that way is a free "
        "name, not a type. An annotation is evaluated in a scope that invents "
        "every name it does not define, and under 'from __future__ import "
        "annotations' that includes builtins such as float and int, so loopy "
        "would get no dtype from it and the ledger would call it an exact index "
        f"type. {advice[0].upper()}{advice[1:]}."
    )


# }}}


# {{{ term-level reduction expansion


@dataclass(frozen=True)
class ExpandedReduction:
    """Result of expanding a ``reduce_sum`` into explicit accumulation loops."""

    after: Term
    stmt_id: str
    zero_id: str | None
    array: str
    exactness: str
    is_integer: bool
    reassociates: bool
    #: The binders of the sum that became loops, and the names they got.
    binders: tuple[str, ...]
    expanded_binders: tuple[str, ...]
    outer_loops: tuple[str, ...]
    inner_loops: tuple[str, ...]
    aliased_binders: tuple[tuple[Binder, str], ...]
    #: For each statement of ``after``, in order: the statement of the term it
    #: runs a part of, and where among its own loops that statement's loops are.
    origins: tuple[tuple[str, tuple[int, ...]], ...]
    #: The term with the sum in an array of its own, :func:`held_sum_term`, where
    #: the output's sort is another one. ``origins`` then names its statements.
    held: Term | None = None


def _permute_isl_set(
    domain: isl.Set,
    old_names: tuple[str, ...],
    new_names: tuple[str, ...],
) -> isl.Set:
    """Permute/project set dimensions of ``domain`` to ``new_names``."""
    if old_names == new_names:
        return domain
    params = [
        domain.get_dim_name(isl.dim_type.param, i)
        for i in range(domain.dim(isl.dim_type.param))
    ]
    pstr = "[" + ", ".join(params) + "] -> " if params else ""
    src = ", ".join(f"_a{i}" for i in range(len(old_names)))
    index = {name: i for i, name in enumerate(old_names)}
    dst = ", ".join(f"_a{index[name]}" for name in new_names)
    mapping = isl.Map(f"{pstr}{{ [{src}] -> [{dst}] }}")
    out = domain.apply(mapping)
    for i, name in enumerate(new_names):
        out = out.set_dim_name(isl.dim_type.set, i, name)
    return out


def _rename_isl_set_dims(domain: isl.Set, rename: dict[str, str]) -> isl.Set:
    """Rename set dimensions of ``domain`` according to ``rename``."""
    out = domain
    for i in range(out.dim(isl.dim_type.set)):
        name = out.get_dim_name(isl.dim_type.set, i)
        if name in rename:
            out = out.set_dim_name(isl.dim_type.set, i, rename[name])
    return out


def _fresh_term_name(stem: str, taken: set[str]) -> str:
    candidate = stem
    suffix = 0
    while candidate in taken:
        candidate = f"{stem}_{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def _same_expr(a: Any, b: Any) -> bool:
    """Structural equality on pymbolic/lanky expressions without symbolic bool."""
    if type(a) is not type(b):
        return False
    if isinstance(a, VAR_TYPES):
        return a.name == b.name
    if isinstance(a, int | float | complex | str | bool | np.generic):
        return a == b
    if isinstance(a, tuple | list):
        return len(a) == len(b) and all(
            _same_expr(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, EXPR_NODE_TYPES):
        import dataclasses

        if dataclasses.is_dataclass(a):
            return all(
                _same_expr(getattr(a, f.name), getattr(b, f.name))
                for f in dataclasses.fields(a)
            )
        return _same_expr(a.__getinitargs__(), b.__getinitargs__())
    return repr(a) == repr(b)


def _same_subscript(node: Any, assignee: Access) -> bool:
    if not isinstance(node, SUBSCRIPT_TYPES):
        return False
    if not isinstance(node.aggregate, VAR_TYPES):
        return False
    if node.aggregate.name != assignee.array:
        return False
    return _same_expr(node.index_tuple, assignee.indices)


def _has_reduction(node: Any) -> bool:
    """Return True if ``node`` contains any :class:`Reduction` subexpression."""
    import dataclasses

    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Reduction):
            return True
        if isinstance(cur, tuple | list):
            stack.extend(cur)
        elif isinstance(cur, EXPR_NODE_TYPES):
            if dataclasses.is_dataclass(cur):
                for fld in dataclasses.fields(cur):
                    stack.append(getattr(cur, fld.name))
            else:
                stack.extend(cur.__getinitargs__())
    return False


def _extract_top_sum(stmt: Stmt) -> tuple[Reduction, bool, Any]:
    """Return ``(reduction, is_accumulate, init_expr)`` for a top-level sum."""
    if stmt.kind == "assign":
        if isinstance(stmt.expr, Reduction) and stmt.expr.op == "sum":
            return stmt.expr, False, 0
        if isinstance(stmt.expr, ADD_TYPES) and len(stmt.expr.children) == 2:
            left, right = stmt.expr.children
            if (
                isinstance(right, Reduction)
                and right.op == "sum"
                and not _has_reduction(left)
            ):
                return right, False, left
            if (
                isinstance(left, Reduction)
                and left.op == "sum"
                and not _has_reduction(right)
            ):
                return left, False, right
        raise ValueError(
            f"expand_reduction requires a statement assigning a top-level "
            f"reduce_sum(...), not {stmt.text or stmt.id}"
        )
    if stmt.kind == "accumulate" and isinstance(stmt.expr, ADD_TYPES):
        children = stmt.expr.children
        if len(children) == 2:
            left, right = children
            if _same_subscript(left, stmt.assignee) and (
                isinstance(right, Reduction) and right.op == "sum"
            ):
                return right, True, None
            if _same_subscript(right, stmt.assignee) and (
                isinstance(left, Reduction) and left.op == "sum"
            ):
                return left, True, None
    raise ValueError(
        f"expand_reduction requires a statement of the form "
        f"out[...] = reduce_sum(...) or out[...] += reduce_sum(...), "
        f"not {stmt.text or stmt.id}"
    )


def _expr_var_names(expr: Any) -> set[str]:
    """Collect all variable names referenced anywhere inside ``expr``."""
    from loopty.ir.description import fast_init_args

    out: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, VAR_TYPES):
            out.add(node.name)
        elif isinstance(node, SUBSCRIPT_TYPES):
            stack.append(node.aggregate)
            stack.append(node.index)
        elif isinstance(node, tuple | list):
            stack.extend(node)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in fast_init_args(node):
                stack.append(arg)
    return out


def _isl_dims_independent(
    domain: isl.Set,
    loop: str,
    others: tuple[str, ...],
) -> bool:
    """True when ``domain`` has no constraint coupling ``loop`` with ``others``."""
    pos = domain.find_dim_by_name(isl.dim_type.set, loop)
    if pos < 0:
        return True
    without_loop = domain.eliminate(isl.dim_type.set, pos, 1)
    without_others = domain
    for other in others:
        opos = without_others.find_dim_by_name(isl.dim_type.set, other)
        if opos >= 0:
            without_others = without_others.eliminate(isl.dim_type.set, opos, 1)
    return bool(domain.is_equal(without_loop.intersect(without_others)))


def _adds_in_another_sort(red: Reduction, held: ArrType) -> bool:
    """Whether ``red`` names an accumulator of another sort than ``held`` stores."""
    from lanky.terms import structurally_equal

    from loopty.ir.contract import compiled_storage

    if red.dtype is None or structurally_equal(red.dtype, held.dtype):
        return False
    sorts = compiled_storage(red.dtype), compiled_storage(held.dtype)
    return None in sorts or sorts[0] != sorts[1]


def plain_sums(expr: Any) -> tuple[Reduction, ...]:
    """The sums that ``expr`` always adds up: outermost, and under no condition."""
    from loopty.ir.trace import init_args

    if isinstance(expr, Reduction):
        return (expr,) if expr.op == "sum" else ()
    if isinstance(
        expr, SUBSCRIPT_TYPES | IF_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
    ):
        return ()
    if isinstance(expr, tuple | list):
        return tuple(red for child in expr for red in plain_sums(child))
    if isinstance(expr, EXPR_NODE_TYPES):
        return plain_sums(init_args(expr))
    return ()


def _with_node(expr: Any, old: Any, new: Any) -> Any:
    """``expr`` with ``new`` where the node ``old`` itself stands."""
    from loopty.ir.trace import init_args

    if expr is old:
        return new
    if isinstance(expr, tuple | list):
        parts = [_with_node(child, old, new) for child in expr]
        same = all(a is b for a, b in zip(parts, expr, strict=True))
        return expr if same else type(expr)(parts)
    if isinstance(expr, EXPR_NODE_TYPES) and not isinstance(expr, Reduction):
        args = tuple(init_args(expr))
        parts = _with_node(args, old, new)
        return expr if parts is args else type(expr)(*parts)
    return expr


def held_sum_term(
    term: Term, stmt_id: str, into: str | None = None
) -> tuple[Term, str]:
    """``term`` with the sum of ``stmt_id`` stored on its own first, in its sort.

    ``y[i] = reduce_sum(..., dtype=wide)`` becomes ``y_sum[i] = reduce_sum(...)``
    and ``y[i] = y_sum[i]``, where ``y_sum`` has the sort the sum adds in.
    ``into`` names the array. The sum may then stand anywhere in the expression that
    is always computed, and it is the first there.
    Returns the term and the id of the statement with the sum.
    """
    from dataclasses import replace

    from loopty.ir import flow

    stmt = term.stmt(stmt_id)
    target = stmt.assignee
    typ = term.array_types[target.array]
    if into is None:
        red = _extract_top_sum(stmt)[0]
    else:
        found = plain_sums(stmt.expr)
        if not found:
            raise ValueError(
                f"{stmt.text or stmt.id} has no reduce_sum(...) that is always "
                f"computed, so there is nothing to keep in {into}"
            )
        red = found[0]
    why = (
        f"cannot expand reduction into {target.array}: it adds in "
        f"{getattr(red.dtype, 'name', red.dtype)}, and {target.array} holds "
        f"{getattr(typ.dtype, 'name', typ.dtype)}, so the sum needs an array of its "
        "own, and "
        if into is None
        else f"cannot keep the sum of {target.array} in {into}: "
    )
    if any(typ.ragged) or typ.domain is not None:
        raise ValueError(
            f"{why}one with rows of their own lengths is not made here"
            if into is None
            else f"{why}{target.array} has rows of their own lengths, and an array the "
            "kernel makes for itself has not. Give its rows one length, such as "
            "Arr[b, most, R]"
        )
    try:
        cells = flow.access_relation(stmt.inames, stmt.domain, target.indices)
        apart = cells.is_injective()
    except (flow.NonAffine, ValueError):
        apart = False
    if not apart:
        raise ValueError(f"{why}two instances of the statement may store one cell")

    taken = {
        *(name for name, _ in term.params),
        *(name for name, _ in term.temporaries),
        *term.sizes,
        *(name for name, _ in term.reflected),
        *(name for name, _ in term.tables),
        *(name for other in term.stmts for name in (other.id, *other.inames)),
        *(name for binder in term.binders for name in (binder.name, binder.binder)),
    }
    if into is not None and into in taken:
        raise ValueError(f"{why}{term.name} has something of that name already")
    array = into or _fresh_term_name(f"{target.array}_sum", taken)
    made = _fresh_term_name(f"{stmt.id}_sum", taken)
    cell = Subscript(Var(array), target.indices)
    summed = replace(
        stmt,
        id=made,
        assignee=Access(array, target.indices),
        expr=red,
        kind="assign",
        exactness=red.exactness,
        unnarrowed=(),
        role="sum in its own sort" if into is None else f"the sum kept in {into}",
    )
    stored = replace(
        stmt,
        expr=_with_node(stmt.expr, red, cell),
    )
    stmts: list[Stmt] = []
    places: list[list[tuple[float, ...]]] = []
    for other in term.stmts:
        for one, position in (
            ((summed, 0), (stored, 1)) if other.id == stmt.id else ((other, 0),)
        ):
            stmts.append(one)
            *above, last = own_places(other)
            places.append([*above, (*last, position)])

    def with_sum(group: Any) -> Any:
        return replace(
            group,
            statements=tuple(
                name
                for old in group.statements
                for name in ((made, old) if old == stmt.id else (old,))
            ),
        )

    after = replace(
        term,
        stmts=numbered(stmts, places),
        temporaries=(
            *term.temporaries,
            (
                array,
                ArrType(axes=typ.axes, dtype=red.dtype or typ.dtype, ragged=typ.ragged),
            ),
        ),
        scopes=tuple(map(with_sum, term.scopes)),
        calls=tuple(map(with_sum, term.calls)),
    )
    return after, made


def _sums_in_loops(expr: Any, old: tuple[str, ...], new: tuple[str, ...]) -> Any:
    """``expr`` where its statement has the loops ``new``, and not ``old``.

    The domain of a sum names the loops of its statement first. What is bound by a sum
    around it is a parameter there, and becomes one of the loops with that sum.
    """
    from loopty.ir.trace import init_args

    def moved(domain: isl.Set | None) -> isl.Set | None:
        if domain is None:
            return None
        names = tuple(domain.get_var_names(isl.dim_type.set))
        if names[: len(old)] != old:
            return domain  # a term written by hand may leave them out
        for loop in new:
            at = domain.find_dim_by_name(isl.dim_type.param, loop)
            if loop in names:
                continue
            count = domain.dim(isl.dim_type.set)
            if at < 0:
                domain = domain.add_dims(isl.dim_type.set, 1).set_dim_name(
                    isl.dim_type.set, count, loop
                )
            else:
                domain = domain.move_dims(
                    isl.dim_type.set, count, isl.dim_type.param, at, 1
                )
        have = tuple(domain.get_var_names(isl.dim_type.set))
        return _permute_isl_set(domain, have, (*new, *names[len(old):]))

    if isinstance(expr, Reduction):
        return replace(
            expr,
            domain=moved(expr.domain),
            loop_domain=moved(expr.loop_domain),
            body=_sums_in_loops(expr.body, old, new),
        )
    if isinstance(expr, tuple | list):
        return type(expr)([_sums_in_loops(child, old, new) for child in expr])
    if isinstance(expr, EXPR_NODE_TYPES) and _has_reduction(expr):
        return type(expr)(*_sums_in_loops(tuple(init_args(expr)), old, new))
    return expr


def _loops_read_by_bounds(term: Term, domain: isl.Set) -> set[str]:
    """The loops that index what the bounds of ``domain`` read, as in ``near[t]``."""
    reflected = dict(term.reflected)
    out: set[str] = set()
    for name in domain.get_var_names(isl.dim_type.param):
        if name in reflected:
            out |= _expr_var_names(reflected[name])
    return out


def bounds_need(
    term: Term, red: Reduction, loop: str, binders: tuple[str, ...] | None = None
) -> bool:
    """Whether which terms ``red`` has depends on the loop ``loop`` around it."""
    domain = red.loop_domain if red.loop_domain is not None else red.domain
    if loop in _loops_read_by_bounds(term, domain):
        return True
    return not _isl_dims_independent(
        domain, loop, red.inames if binders is None else binders
    )


def expand_reduction_term(
    term: Term,
    stmt_id: str,
    *,
    inner_loops: tuple[str, ...] | None = None,
    binders: tuple[str, ...] | None = None,
    into: str | None = None,
) -> ExpandedReduction:
    """Expand a top-level ``reduce_sum`` in ``stmt_id`` into explicit loops.

    ``into`` names an array that the sum gets of its own, :func:`held_sum_term`.
    """
    from dataclasses import replace

    from loopty.ir.compose import rename_expr
    from loopty.ir.trace import accesses_in

    stmt = term.stmt(stmt_id)
    if into is None:
        red, is_accumulate, init_expr = _extract_top_sum(stmt)
    if into is not None or _adds_in_another_sort(
        red, term.array_types[stmt.assignee.array]
    ):
        # The steps of the sum add in the cell they store it in.
        held, summed = held_sum_term(term, stmt_id, into)
        expanded = expand_reduction_term(
            held, summed, inner_loops=inner_loops, binders=binders
        )
        return replace(expanded, held=held, array=stmt.assignee.array)

    # Guard against clobbering: if the summand reads the output array, zeroing
    # or incrementally updating out[...] before all terms are read changes semantics.
    if any(a.array == stmt.assignee.array for a in accesses_in(red.body)):
        raise ValueError(
            f"cannot expand reduction into {stmt.assignee.array}: the summand "
            f"reads {stmt.assignee.array}, so initializing or updating cells "
            "before all terms are evaluated would overwrite values still read"
        )
    if (
        not is_accumulate
        and stmt.guard is not None
        and any(a.array == stmt.assignee.array for a in accesses_in(stmt.guard))
    ):
        raise ValueError(
            f"cannot expand reduction into {stmt.assignee.array}: the guard "
            f"reads {stmt.assignee.array}"
        )

    if binders is None:
        expanded_binders = red.inames
    else:
        expanded_binders = tuple(binders)
        if not expanded_binders:
            raise ValueError("expand_reduction requires at least one reduction binder")
        if len(set(expanded_binders)) != len(expanded_binders):
            raise ValueError("expand_reduction names a reduction binder twice")
        unknown = [b for b in expanded_binders if b not in red.inames]
        if unknown:
            raise ValueError(
                f"expand_reduction: {', '.join(unknown)} is not a binder of the "
                f"reduction over {', '.join(red.inames)}"
            )
    remaining_binders = tuple(b for b in red.inames if b not in expanded_binders)
    reordered_binders = (expanded_binders + remaining_binders) != red.inames
    init_is_zero = (
        isinstance(init_expr, int | float)
        and not isinstance(init_expr, bool)
        and init_expr == 0
    )
    reassociates = is_accumulate or reordered_binders or (not init_is_zero)

    # Determine which statement loops have reduction bounds depending on them.
    check_dom = red.loop_domain if red.loop_domain is not None else red.domain
    reflected_deps = _loops_read_by_bounds(term, check_dom)

    def can_move_inside(loop: str) -> bool:
        return not bounds_need(term, red, loop, expanded_binders)

    if inner_loops is None:
        last_dep = -1
        for idx, loop in enumerate(stmt.inames):
            if not can_move_inside(loop):
                last_dep = idx
        if last_dep >= 0:
            outer = stmt.inames[: last_dep + 1]
            inner = stmt.inames[last_dep + 1 :]
        elif len(stmt.inames) >= 2:
            outer = stmt.inames[:-1]
            inner = stmt.inames[-1:]
        else:
            outer = ()
            inner = stmt.inames
    else:
        inner = tuple(inner_loops)
        if len(set(inner)) != len(inner):
            raise ValueError("expand_reduction names a statement loop twice")
        unknown = [loop for loop in inner if loop not in stmt.inames]
        if unknown:
            raise ValueError(
                f"expand_reduction: {', '.join(unknown)} is not a loop of "
                f"{stmt.text or stmt.id}"
            )
        for loop in inner:
            if not can_move_inside(loop):
                raise ValueError(
                    f"expand_reduction: the reduction's bounds depend on {loop}, "
                    f"so {loop} cannot be moved inside {', '.join(expanded_binders)}"
                )
        outer = tuple(loop for loop in stmt.inames if loop not in inner)
        stmt_check_dom = (
            stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
        )
        for oloop in outer:
            if not _isl_dims_independent(stmt_check_dom, oloop, inner):
                raise ValueError(
                    f"expand_reduction: {oloop} and {', '.join(inner)} have "
                    "coupled bounds and cannot be separated"
                )

    if (
        not is_accumulate
        and not init_is_zero
        and (*outer, *inner) != stmt.inames
        and any(a.array == stmt.assignee.array for a in accesses_in(init_expr))
    ):
        raise ValueError(
            f"cannot expand reduction into {stmt.assignee.array}: "
            f"reordering loops around an initializer that reads "
            f"{stmt.assignee.array} is not supported"
        )

    # Check if any inverted pair of reduction binders has coupled bounds.
    if reordered_binders:
        orig_pos = {name: idx for idx, name in enumerate(red.inames)}
        ordered_binders = (*expanded_binders, *remaining_binders)
        for i, earlier in enumerate(ordered_binders):
            for later in ordered_binders[i + 1 :]:
                if orig_pos[earlier] <= orig_pos[later]:
                    continue
                if later in reflected_deps or not _isl_dims_independent(
                    check_dom, earlier, (later,)
                ):
                    raise ValueError(
                        f"expand_reduction: {earlier} has bounds depending on "
                        f"{later} and cannot be ordered outside it"
                    )

    # Collect all taken identifiers so fresh zeroing loops/ids never collide.
    stmt_inames_all: set[str] = set()
    other_stmt_inames: set[str] = set()
    taken: set[str] = {
        *(name for name, _ in term.params),
        *(name for name, _ in term.temporaries),
        *term.sizes,
        *(name for name, _ in term.reflected),
        *(s.id for s in term.stmts),
        *(b.name for b in term.binders),
    }
    for s in term.stmts:
        taken.update(s.inames)
        stmt_inames_all.update(s.inames)
        if s.id != stmt.id:
            other_stmt_inames.update(s.inames)

    # Rename any promoted reduction binder whose raw name already belongs to a
    # statement loop in the term, and any moved-inside loop shared with another
    # statement so Loopy does not force the wider loop outside the expanded
    # reduction binder.
    exp_rename: dict[str, str] = {}
    for b in expanded_binders:
        if b in stmt_inames_all:
            exp_rename[b] = _fresh_term_name(f"{b}_exp", taken)
    for loop in inner:
        if loop in other_stmt_inames:
            exp_rename[loop] = _fresh_term_name(f"{loop}_acc", taken)
    # The statement leaves the loops it has with others at depth k. A loop of its new
    # nests below that is no longer the one the others run in.
    k = 0
    while k < len(outer) and outer[k] == stmt.inames[k]:
        k += 1
    moved = tuple(loop for loop in outer[k:] if loop in other_stmt_inames)
    for loop in moved:
        if loop in reflected_deps:
            raise ValueError(
                f"expand_reduction: the reduction has a row of its own for each "
                f"{loop}, and {', '.join(inner)} runs outside {loop}; write the loop "
                f"over {loop} first, so that it is the outer one"
            )
        exp_rename[loop] = _fresh_term_name(f"{loop}_acc", taken)
    promoted_binders = tuple(exp_rename.get(b, b) for b in expanded_binders)
    acc_inner = tuple(exp_rename.get(loop, loop) for loop in inner)

    raw_acc_inames = (*outer, *expanded_binders, *inner)
    acc_outer = tuple(exp_rename.get(loop, loop) for loop in outer)
    acc_inames = (*acc_outer, *promoted_binders, *acc_inner)
    red_dom_names = tuple(
        red.domain.get_dim_name(isl.dim_type.set, i)
        for i in range(red.domain.dim(isl.dim_type.set))
    )
    red_loop_names = (
        None
        if red.loop_domain is None
        else tuple(
            red.loop_domain.get_dim_name(isl.dim_type.set, i)
            for i in range(red.loop_domain.dim(isl.dim_type.set))
        )
    )
    acc_assignee = (
        Access(
            stmt.assignee.array,
            tuple(rename_expr(ix, exp_rename, {}) for ix in stmt.assignee.indices),
        )
        if exp_rename
        else stmt.assignee
    )
    lhs = Subscript(Var(acc_assignee.array), acc_assignee.indices)
    red_body = _sums_in_loops(red.body, stmt.inames, raw_acc_inames)
    if exp_rename:
        red_body = rename_expr(red_body, exp_rename, {})
    if not remaining_binders:
        acc_domain = _permute_isl_set(red.domain, red_dom_names, raw_acc_inames)
        acc_loop_domain = (
            None
            if red.loop_domain is None or red_loop_names is None
            else _permute_isl_set(red.loop_domain, red_loop_names, raw_acc_inames)
        )
        if exp_rename:
            acc_domain = _rename_isl_set_dims(acc_domain, exp_rename)
            if acc_loop_domain is not None:
                acc_loop_domain = _rename_isl_set_dims(acc_loop_domain, exp_rename)
        acc_expr: Any = Add((lhs, red_body))
        acc_unnarrowed = (*stmt.unnarrowed, *red.unnarrowed)
    else:
        acc_domain = _permute_isl_set(red.domain, red_dom_names, raw_acc_inames)
        acc_loop_domain = (
            None
            if red.loop_domain is None or red_loop_names is None
            else _permute_isl_set(red.loop_domain, red_loop_names, raw_acc_inames)
        )
        full_new = (*raw_acc_inames, *remaining_binders)
        rem_domain = _permute_isl_set(red.domain, red_dom_names, full_new)
        rem_loop_domain = (
            None
            if red.loop_domain is None or red_loop_names is None
            else _permute_isl_set(red.loop_domain, red_loop_names, full_new)
        )
        if exp_rename:
            acc_domain = _rename_isl_set_dims(acc_domain, exp_rename)
            rem_domain = _rename_isl_set_dims(rem_domain, exp_rename)
            if acc_loop_domain is not None:
                acc_loop_domain = _rename_isl_set_dims(acc_loop_domain, exp_rename)
            if rem_loop_domain is not None:
                rem_loop_domain = _rename_isl_set_dims(rem_loop_domain, exp_rename)
        inner_red = Reduction(
            op="sum",
            inames=remaining_binders,
            domain=rem_domain,
            body=red_body,
            exactness=red.exactness,
            loop_domain=rem_loop_domain,
            unnarrowed=red.unnarrowed,
            clause=red.clause,
            outer=None,
            dtype=red.dtype,
        )
        acc_expr = Add((lhs, inner_red))
        acc_unnarrowed = stmt.unnarrowed

    orig_order = stmt.order or (0,) * (len(stmt.inames) + 1)
    prefix = orig_order[:k]
    slot = orig_order[k] if k < len(orig_order) else 0

    zero_id: str | None = None
    s_zero: Stmt | None = None
    zero_rename: dict[str, str] = {}
    if not is_accumulate:
        for loop in inner:
            zero_rename[loop] = _fresh_term_name(f"{loop}_zero", taken)
        zero_inames = (*acc_outer, *zero_rename.values())
        zero_rename |= {loop: exp_rename[loop] for loop in moved}
        stmt_dom_names = tuple(
            stmt.domain.get_dim_name(isl.dim_type.set, i)
            for i in range(stmt.domain.dim(isl.dim_type.set))
        )
        ordered_stmt_names = (*outer, *inner)
        zero_domain = _rename_isl_set_dims(
            _permute_isl_set(stmt.domain, stmt_dom_names, ordered_stmt_names),
            zero_rename,
        )
        zero_loop_domain = (
            None
            if stmt.loop_domain is None
            else _rename_isl_set_dims(
                _permute_isl_set(
                    stmt.loop_domain,
                    tuple(
                        stmt.loop_domain.get_dim_name(isl.dim_type.set, i)
                        for i in range(stmt.loop_domain.dim(isl.dim_type.set))
                    ),
                    ordered_stmt_names,
                ),
                zero_rename,
            )
        )
        zero_assignee = Access(
            stmt.assignee.array,
            tuple(rename_expr(ix, zero_rename, {}) for ix in stmt.assignee.indices),
        )
        zero_guard = (
            None if stmt.guard is None else rename_expr(stmt.guard, zero_rename, {})
        )
        zero_path = tuple(
            (
                rename_expr(cond, zero_rename, {}),
                _rename_isl_set_dims(
                    _permute_isl_set(
                        pdom,
                        tuple(
                            pdom.get_dim_name(isl.dim_type.set, i)
                            for i in range(pdom.dim(isl.dim_type.set))
                        ),
                        ordered_stmt_names,
                    ),
                    zero_rename,
                ),
            )
            for cond, pdom in stmt.path
        )
        zero_id = _fresh_term_name(f"{stmt.id}_zero", taken)
        zero_expr = (
            0 if init_is_zero else rename_expr(init_expr, zero_rename, {})
        )
        s_zero = Stmt(
            id=zero_id,
            inames=zero_inames,
            domain=zero_domain,
            assignee=zero_assignee,
            expr=zero_expr,
            kind="assign",
            guard=zero_guard,
            where=stmt.where,
            loop_domain=zero_loop_domain,
            unnarrowed=stmt.unnarrowed,
            exactness=None,
            text=f"{stmt.assignee.array}[...] = {'0' if init_is_zero else 'init'}",
            spelled=zero_inames,
            path=zero_path,
            role="expanded reduction zero",
        )

    # Map original spelled names onto acc_inames.
    spelled_map = dict(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))
    for binder in term.binders:
        if binder.name in expanded_binders:
            target_name = exp_rename.get(binder.name, binder.name)
            spelled_map.setdefault(target_name, binder.binder)
    for orig_b, new_b in exp_rename.items():
        spelled_map.setdefault(new_b, orig_b)
    acc_spelled = tuple(spelled_map.get(name, name) for name in acc_inames)

    # Extend stmt.path domains to acc_inames if guarded.
    acc_guard = (
        None
        if stmt.guard is None
        else (rename_expr(stmt.guard, exp_rename, {}) if exp_rename else stmt.guard)
    )
    acc_path: tuple[tuple[Expression, isl.Set], ...] = ()
    if stmt.path:
        # Intersect each path condition with acc_domain's extra dims when present.
        acc_path = tuple(
            (
                rename_expr(cond, exp_rename, {}) if exp_rename else cond,
                acc_domain,
            )
            for cond, _pdom in stmt.path
        )

    s_acc = Stmt(
        id=stmt.id,
        inames=acc_inames,
        domain=acc_domain,
        assignee=acc_assignee,
        expr=acc_expr,
        kind="accumulate",
        guard=acc_guard,
        where=stmt.where,
        loop_domain=acc_loop_domain,
        unnarrowed=acc_unnarrowed,
        exactness=red.exactness,
        text=stmt.text,
        spelled=acc_spelled,
        path=acc_path,
        role=stmt.role,
    )

    # If any moved-inside loop appears in siblings BOTH before and after stmt,
    # Loopy cannot place a single loop around stmt (which now runs in its own
    # expanded loops in between) without creating a schedule cycle. Split the
    # pre-stmt siblings onto a fresh loop name so both halves remain acyclic.
    stmt_pos = next(i for i, s in enumerate(term.stmts) if s.id == stmt.id)
    before_inames = {
        name for s in term.stmts[:stmt_pos] for name in s.inames
    }
    after_inames = {
        name for s in term.stmts[stmt_pos + 1 :] for name in s.inames
    }
    pre_rename: dict[str, str] = {}
    for loop in (*inner, *moved):
        if loop in before_inames and loop in after_inames:
            pre_rename[loop] = _fresh_term_name(f"{loop}_pre", taken)

    new_stmts: list[Stmt] = []
    for idx_other, other in enumerate(term.stmts):
        if other.id == stmt.id:
            if s_zero is not None:
                new_stmts.append(s_zero)
            new_stmts.append(s_acc)
        else:
            if idx_other < stmt_pos and pre_rename and any(
                n in pre_rename for n in other.inames
            ):
                other_ren = {
                    n: pre_rename[n] for n in other.inames if n in pre_rename
                }
                other_inames = tuple(other_ren.get(n, n) for n in other.inames)
                other_dom = _rename_isl_set_dims(other.domain, other_ren)
                other_ldom = (
                    None
                    if other.loop_domain is None
                    else _rename_isl_set_dims(other.loop_domain, other_ren)
                )
                other_assignee = Access(
                    other.assignee.array,
                    tuple(
                        rename_expr(ix, other_ren, {})
                        for ix in other.assignee.indices
                    ),
                )
                other_expr = rename_expr(other.expr, other_ren, {})
                other_guard = (
                    None
                    if other.guard is None
                    else rename_expr(other.guard, other_ren, {})
                )
                other_path = tuple(
                    (
                        rename_expr(cond, other_ren, {}),
                        _rename_isl_set_dims(pdom, other_ren),
                    )
                    for cond, pdom in other.path
                )
                other = replace(
                    other,
                    inames=other_inames,
                    domain=other_dom,
                    loop_domain=other_ldom,
                    assignee=other_assignee,
                    expr=other_expr,
                    guard=other_guard,
                    path=other_path,
                )
            new_stmts.append(other)

    # The statement leaves its loops for a nest of its own, or two: what stood
    # before it in them stays before, and what stood after it runs after.
    places = {other.id: own_places(other) for other in new_stmts}
    for other in term.stmts:
        at = other.order or (0,) * (len(other.inames) + 1)
        if other.id != stmt.id and at[: k + 1] == (*prefix, slot):
            places[other.id][k] = (slot, -1 if at < orig_order else 2)
    for made, position in ((s_zero, 0), (s_acc, 1)):
        if made is not None:
            places[made.id] = [*((n,) for n in prefix), (slot, 0)]
            places[made.id] += [(0,)] * (len(made.inames) - k)
            places[made.id][len(outer)] = (
                *places[made.id][len(outer)][:1], position
            )
    new_stmts = list(numbered(new_stmts, [places[other.id] for other in new_stmts]))

    # Update binders: flip expanded sum binders from sum=True -> sum=False and
    # record the original sum=True Binder so existing loop handles keep working.
    stmt_scope: tuple[str, ...] = ()
    for binder in term.binders:
        if not binder.sum and binder.name in stmt.inames:
            stmt_scope = binder.scope
            break
    aliased: list[tuple[Binder, str]] = []
    new_binders: list[Binder] = []
    if term.binders:
        promoted_seen: set[str] = set()
        for binder in term.binders:
            if (
                binder.sum
                and binder.name in expanded_binders
                and binder.scope == stmt_scope
            ):
                new_name = exp_rename.get(binder.name, binder.name)
                aliased.append((binder, new_name))
                new_binders.append(replace(binder, name=new_name, sum=False))
                promoted_seen.add(new_name)
            else:
                new_binders.append(binder)
        for orig_b, new_b in zip(expanded_binders, promoted_binders, strict=True):
            if new_b not in promoted_seen:
                new_binders.append(
                    Binder(
                        name=new_b,
                        binder=orig_b,
                        where=stmt.where,
                        sum=False,
                        scope=stmt_scope,
                    )
                )
        for orig_in, new_in in zip(
            (*outer, *inner), (*acc_outer, *acc_inner), strict=True
        ):
            if new_in != orig_in:
                new_binders.append(
                    Binder(
                        name=new_in,
                        binder=orig_in,
                        where=stmt.where,
                        sum=False,
                        scope=stmt_scope,
                    )
                )
        for zname in zero_rename.values():
            if zname in acc_outer:
                continue
            new_binders.append(
                Binder(
                    name=zname,
                    binder=zname,
                    where=stmt.where,
                    sum=False,
                    scope=stmt_scope,
                )
            )
        for orig_p, pname in pre_rename.items():
            new_binders.append(
                Binder(
                    name=pname,
                    binder=orig_p,
                    where=stmt.where,
                    sum=False,
                    scope=stmt_scope,
                )
            )
    else:
        # Hand-built terms with empty binders: synthesize sum=True aliases for
        # any handles created from binders_of(term).
        from loopty.ir.handles import binders_of

        for binder in binders_of(term):
            if binder.sum and binder.name in expanded_binders:
                new_name = exp_rename.get(binder.name, binder.name)
                aliased.append((binder, new_name))

    # Update scopes and calls to include s_zero right before stmt.id.
    new_scopes = term.scopes
    new_calls = term.calls
    if s_zero is not None:
        if term.scopes:
            updated_scopes = []
            for scope in term.scopes:
                if stmt.id in scope.statements:
                    pos = scope.statements.index(stmt.id)
                    updated_scopes.append(
                        replace(
                            scope,
                            statements=(
                                *scope.statements[:pos],
                                s_zero.id,
                                *scope.statements[pos:],
                            ),
                        )
                    )
                else:
                    updated_scopes.append(scope)
            new_scopes = tuple(updated_scopes)
        if term.calls:
            updated_calls = []
            for call in term.calls:
                if stmt.id in call.statements:
                    pos = call.statements.index(stmt.id)
                    updated_calls.append(
                        replace(
                            call,
                            statements=(
                                *call.statements[:pos],
                                s_zero.id,
                                *call.statements[pos:],
                            ),
                        )
                    )
                else:
                    updated_calls.append(call)
            new_calls = tuple(updated_calls)

    is_integer = f"{stmt.id}:0" in term.integer_accumulations
    origins: list[tuple[str, tuple[int, ...]]] = []
    for new in new_stmts:
        if new.id in (stmt.id, zero_id):
            renamed = exp_rename if new.id == stmt.id else zero_rename
            places = tuple(
                new.inames.index(renamed.get(name, name)) for name in stmt.inames
            )
            origins.append((stmt.id, places))
        else:
            origins.append((new.id, tuple(range(len(new.inames)))))
    after = replace(
        term,
        stmts=tuple(new_stmts),
        binders=tuple(new_binders),
        scopes=new_scopes,
        calls=new_calls,
    )
    return ExpandedReduction(
        after=after,
        stmt_id=stmt.id,
        zero_id=zero_id,
        array=stmt.assignee.array,
        exactness=red.exactness,
        is_integer=is_integer,
        reassociates=reassociates,
        binders=tuple(expanded_binders),
        expanded_binders=promoted_binders,
        outer_loops=outer,
        inner_loops=acc_inner,
        aliased_binders=tuple(aliased),
        origins=tuple(origins),
    )


# }}}
