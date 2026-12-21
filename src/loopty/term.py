"""The Term IR: what tracing produces and what lowering consumes.

A term is a kernel in one form: its parameters with their array types, its free
size parameters, and a tuple of statements. Every statement carries its iteration
domain as an isl set, so a statement's type is an isl object and nothing has to
be re-derived from source. Index expressions are pymbolic, in the array's own
index-type axes rather than flattened, so a layout change is a change of map and
not a rewrite of the indices. The ``where`` string is ``file:line`` taken from
the frame that executed the assignment, which is how diagnostics point back at
Python source without an AST pass.

The dataclasses are frozen: a term is a value, and a transformation produces a
new one rather than mutating the old, which is what lets a cast be checked by
comparing the two.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.terms import Add, Product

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
#: ``off_<counts>``. The rule lives here rather than in :mod:`loopty.lower`
#: because several modules read it: lowering, which indexes through the
#: offsets, :func:`loopty.flow.statement_accesses`, which lists that index as a
#: read, and the native run and the interpreter, which index through the same
#: array (:func:`declared_layout`).
OFFSETS_CANDIDATES = ("off_{counts}", "{counts}_off", "off")

#: How a ragged loop bound appears as a parameter of a statement domain: the
#: counts name, an underscore, and the enclosing iname. For a loop over
#: ``val.dom[r]`` of ``val: Arr[Fin[n], Fin[cnt], Real]`` that is ``cnt_r``, and
#: lowering assigns it ``off[r+1] - off[r]`` (or ``cnt[r]`` when the counts array
#: itself is a parameter) in a scalar temporary inside the ``r`` loop. It lives
#: here, with :data:`COUNT_PARAM_REFLECTED`, because two modules recognize it:
#: lowering, which assigns the parameter, and :mod:`loopty.flow`, which lists
#: the read that assignment makes.
COUNT_PARAM = "{counts}_{iname}"

#: The same bound as the tracer spells it when it reflects the non-affine term
#: ``cnt[r]`` into a fresh isl parameter (see ``loopty.idx``). Both spellings are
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
    """The parameter holding the offsets of a ragged axis over ``counts``.

    The first of :data:`OFFSETS_CANDIDATES` that names a parameter, or ``None``
    when the kernel declares none of them, in which case the offsets are an
    argument lowering adds and nothing in the body can name, let alone write.
    """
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
    """The arguments each ragged parameter is indexed through, as lowering does.

    ``{"val": ("cnt", "off")}`` for ``val: Arr[Fin[n], Fin[cnt], Real]`` beside
    ``cnt`` and ``off`` parameters: the first is the counts parameter, which
    bounds a row (``val.dom[r]`` is ``cnt[r]`` long), and the second the offsets
    parameter (:func:`declared_offsets`), where a row starts (``val[r, j]`` is
    ``val[off[r] + j]``). Either is ``None`` when the kernel does not declare
    it, and a ragged parameter that declares neither is left out: it has only
    its own layout.

    ``stated`` is a term's :attr:`Term.offsets`: the offsets of a counts family
    the term states rather than leaves to the parameter names, which it wins
    over. A program's term states them, see :mod:`loopty.compose`.

    This is the layout the lowered kernel reads, because those are the
    arguments it is handed, and the one the native run and the interpreter read
    too, so that a kernel that writes its counts or its offsets means one thing
    however it is run. See :meth:`loopty.arr.Arr.through`.
    """
    listed = tuple(params)
    types = dict(listed)
    overrides = dict(stated)
    out: dict[str, tuple[str | None, str | None]] = {}
    for name, typ in listed:
        if not isinstance(typ, ArrType) or not any(typ.ragged):
            continue
        axis = typ.ragged.index(True)
        size = typ.axes[axis]
        if axis != 1 or len(typ.axes) != 2 or not isinstance(size, prim.Variable):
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


class ExplicitProduct(Product):
    """A written multiplication by -1, distinct from a symbolic negation."""


class Difference(Add):
    """``a - b`` as a kernel's body wrote it: a sum whose last term is subtracted.

    pymbolic builds ``a - b`` as ``a + -1 * b`` and ``u - 1`` as ``u + -1``,
    which are the nodes ``a + -b`` and ``u + -1`` build too, and numpy
    computes the two spellings otherwise (#151): it subtracts ``b`` in the
    type of the two, where ``-b`` negates ``b`` in its own type first, so
    ``c[i] + -a[i]`` of an ``int8`` ``a`` adds ``-128`` at ``a[i] = -128`` and
    ``c[i] - a[i]`` subtracts it; and it refuses ``u[i] + -1`` of an unsigned
    ``u`` at every point (``Python integer -1 out of bounds``), where it
    computes ``u[i] - 1``. So the trace builds every ``-`` the body writes as
    this node (:func:`loopty.trace.trace`), and its last term is what the
    body subtracted: the ``b`` of ``-1 * b``, or the negation of a literal.
    Any other sum is read as written, a negation it adds being numpy's
    negation of its operand in the operand's type, and a literal added as it
    is (:func:`subtracted`).

    The children are pymbolic's, so anything that reads a sum as the number
    it stands for (isl, lanky's oracles and its printer, loopy) reads this one
    as it reads any other, and a rebuild by ``type(node)(children)`` keeps it.
    """


def subtracted(expr: Any, position: int) -> bool:
    """Whether the operand at ``position`` of the sum ``expr`` is subtracted.

    Only the last operand of a :class:`Difference` is. Every other operand of
    a sum, a negation ``-1 * b`` or a negative literal included, is added as
    the body wrote it.
    """
    return (
        isinstance(expr, Difference)
        and position > 0
        and position == len(expr.children) - 1
    )


class FiberSelector(prim.If):
    """A source coordinate if it selects an existing row, or the empty row -1.

    A selected fiber visits exactly the same points after this normalization.
    The sentinel bounds generated loops even for an out-of-range uint64 row.
    """

    @classmethod
    def at(cls, index: Any, extent: Any) -> FiberSelector:
        return cls(prim.LogicalAnd((
            prim.Comparison(index, ">=", 0), prim.Comparison(index, "<", extent),
        )), index, -1)


@dataclass(frozen=True)
class Access:
    """One array reference.

    ``indices`` are in the array's index-type axes, not in flat storage: a
    ragged array is indexed ``(r, j)``, and the offsets enter only at lowering.
    """

    array: str
    indices: tuple[Expression, ...]


@dataclass(frozen=True)
class Reduction:
    """A reduction over ``inames``, the term ``lanky.sum`` and friends lower to.

    ``domain`` is the reduced iteration space, with the enclosing inames present
    as parameters or dimensions so that a ragged reduction bound can depend on
    the row. ``exactness`` is the floating-point contract of the accumulation:
    ``exact`` forbids reassociation (no trees, no atomics), ``reassoc`` permits
    it and marks the result, ``approx`` carries a tolerance.

    ``loop_domain`` is ``domain`` before the statement's guard and the
    generator's own ``if`` clause narrowed it, as :attr:`Stmt.loop_domain` is
    a statement's: the points at which the sum's loops are bounded, a
    superset of where the statement's ``if`` lets the sum start, so an
    obligation over it is harder and never falsely discharged; and ``for k
    in val.dom[r] if k == j`` reads the row's length before it tests ``k``.
    isl simplifies the narrowed set, and ``k == j`` leaves no constraint of
    the sum's own bound in it, so what reads a bound reads it here (#111).
    ``None`` means "the same as ``domain``", which is right for a sum with
    no guard around it and no clause, and for a term written by hand.

    ``unnarrowed`` lists the conjuncts of the generator's ``if`` clause that
    ``domain`` does not state, each as ``(conjunct, why)``, as
    :attr:`Stmt.unnarrowed` lists a statement's: a read of an array, ``!=``,
    a comparison with a ``Real`` scalar. The sum keeps them in its term,
    which is then ``t if c else 0`` (:class:`loopty.trace.Masked`), so
    ``domain`` holds points that add nothing, and a fact about a read of the
    term over it says so (:func:`loopty.typing.in_bounds_facts`). Empty for
    a sum whose clause isl states whole, and for a term written by hand.

    ``op`` is ``"sum"``, or ``"max"`` and ``"min"`` for ``reduce_max`` and
    ``reduce_min``, whose ``outer`` is the set of instances of the enclosing
    loops it is taken at, over the dimensions of ``domain`` before the
    reduction's own: the tracer found ``domain`` to have a point at every one
    of them, since a maximum of nothing has no value, and the ``nonempty``
    fact asks isl again (:func:`loopty.typing.reduction_facts`). ``None`` for
    a sum, and for a term written by hand.

    ``clause`` is the generator's ``if`` clause as the body computes it, or
    ``None`` for a sum with none. isl counts its arithmetic exactly, and
    numpy computes it in the operands' types: ``j + k < m`` of an ``Int``
    ``k`` wraps natively where ``j + k`` passes the int64 limit, which the
    call checks at its sizes (:func:`loopty.refusal.condition_spans`).
    """

    op: str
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


@dataclass(frozen=True)
class Stmt:
    """One statement instance family: a domain plus what it computes.

    ``inames`` are the enclosing loop variables, outer to inner, and ``domain``
    is the isl set of their values. ``guard`` is the statement's path
    condition, the conjunction of the conditions of the ``if`` statements,
    ``and``, ``or`` and conditional expressions around it, each as the branch
    it is on took it (:mod:`loopty.trace`); the statement writes where it holds.

    ``kind`` is ``"assign"`` or ``"accumulate"``, and the difference is a claim
    about ``expr``, not a licence to guess:

    * ``"assign"`` means ``expr`` does not read the cell ``assignee`` names.
    * ``"accumulate"`` means it does. ``expr`` is always the **complete**
      right-hand side, so ``y[r] += t`` is recorded as
      ``assignee=y[r], expr=y[r] + t``, never as the increment ``t`` alone.

    That convention is fixed here because it cannot be recovered afterwards:
    ``y[r] = y[r] + t`` and ``y[r] += t`` are the same Python, an increment and
    a full right-hand side are both well-formed expressions, and a lowering that
    guessed wrong would silently double the term. :mod:`loopty.lower` therefore
    checks the invariant and refuses a term that breaks it, rather than
    repairing it; :mod:`loopty.flow` reads the same convention when it decides
    that the accumulated cell's read is already covered by the ``acc``
    footprint.

    ``order`` is the statement's position in the loop tree, one integer per
    level from the outermost block down to the statement itself, so that
    ``order`` interleaved with ``inames`` is the 2d+1 time vector of the source
    schedule. It is what tells two statements in the same loop nest apart from
    two statements in sequence; see :mod:`loopty.flow`. Defaulted, because a
    term written by hand in a test does not have to care.

    ``loop_domain`` is the enclosing loop nest *before* any guard narrowed it:
    where the loops read their bounds, which isl may no longer show in the
    narrowed ``domain`` (``k == j`` leaves no constraint of the bound of
    ``k``, #111), and where the guard's own reads happen unless ``path`` says
    otherwise. ``None`` means "the same as ``domain``", which is right for a
    statement without a guard and for a term written by hand.

    ``path`` is the guard condition by condition, in the order the body asked
    them, each with the points at which it is asked: the loop nest narrowed
    by the conditions before it, where isl states them, since Python asks a
    condition of ``if i > 0 and x[i - 1] > 0:`` only where those before it
    held. A condition's reads happen there (:func:`loopty.flow.source_accesses`),
    and nowhere else. Empty for a statement without a guard, and for a term
    written by hand, whose guard is read over ``loop_domain``.

    ``unnarrowed`` lists the conjuncts of ``guard`` that ``domain`` does not
    state, each as ``(conjunct, why)`` with the conjunct as the body spells it.
    isl states an affine comparison of integers (loop variables, sizes, scalars
    of an integral sort) and nothing else, so a guard that reads an array,
    compares with ``!=``, or compares with a ``Real`` scalar is evaluated at
    run time only, and ``domain`` is wider than the instances that write. That
    is sound, since an obligation over a wider set is harder, but a fact stated
    over the domain is then about instances that write nothing, and says so
    (see :func:`loopty.typing.in_bounds_facts`). Empty for a statement whose
    guard is stated whole, and for a term written by hand.

    ``exactness`` is set on an accumulation that is an update, a
    scatter-add such as ``y[cell[c, j]] += v``: its right-hand side adds to
    the cell it writes (or takes from it, ``-=``) values that read nothing
    of the array, and its guard and its subscripts read nothing of it
    either. Two updates of one cell then commute, applied in either order,
    to the class named here, which is read off what the update adds as a
    reduction's is (:func:`loopty.trace.update_exactness`): ``approx`` for
    a ``Real`` array, ``exact`` for an integral one. The kernel owes no
    disjoint writes for such a statement, and a schedule may reorder its
    updates of one cell, or run two of them at the same time once they are
    atomic (:meth:`loopty.schedule.Schedule.atomic`). ``None`` for an
    assignment, for any other read-modify-write (``y[i] = 2 * y[i]``), and
    for an update that does not commute: an integral array updated by a
    value that is not, whose every partial sum is truncated when stored.

    ``text`` is the statement as the source writes it, on one line and
    shortened where it is long (:func:`loopty.trace.statement_text`), and
    ``spelled`` the names the source gives the loops of ``inames``, in the
    same order: ``q`` where a program calling the kernel renamed its loop
    ``q_0``. A message that names an instance names it by both, ``R[i, a,
    b] = -R[i, a - 2, b + 2] (l2p.py:269) at i=0, a=3, b=7``, rather than
    by ``id``. Both are empty for a term written by hand, which is then
    named by ``id``. ``role`` says in words where a statement a schedule's
    step made runs, ``the cell before the row's first block``, which names
    it where its text and line are another statement's too.

    ``unrolled`` lists the sums over a ``Fin`` of a number whose terms the
    statement adds one by one, each as ``(binder, count)``:
    ``reduce_sum(... for d in Fin[3])`` is traced as its three terms, since
    lanky walks a ``Fin`` of a number as ``range``. The ledger states the
    facts of the terms' accesses once, over the binder
    (:func:`loopty.typing.in_bounds_facts`), as the source writes them.
    """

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


def commutes(stmt: Stmt, term: Term | None = None) -> bool:
    """Whether two of ``stmt``'s updates of one cell may be reordered.

    An update (:attr:`Stmt.exactness`) whose class allows a reassociation:
    ``reassoc`` or ``approx``. Two such updates of one cell are no
    dependence of each other (:func:`loopty.flow.dependences`), since either
    order gives the sum to that class. Integral additions and bitwise OR give
    the same bits in every order, including at overflow. ``min`` and ``max``
    updates round nothing and commute even at ``exact``. When the term
    provides the types, its integral updates therefore commute even at
    ``exact``.
    """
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


def _check_domains(domain: Any, loop_domain: Any, what: str) -> None:
    """Refuse a domain whose dimensions break :func:`loopty.names.check_names`.

    Every domain a term holds is checked when the statement or the sum
    holding it is made: its loop variables and binders, and its parameters,
    each have a name of their own.
    """
    from loopty.names import check_names

    check_names(domain, f"the domain of {what}")
    if loop_domain is not None:
        check_names(loop_domain, f"the loop domain of {what}")


@dataclass(frozen=True, eq=False)
class ArrType:
    """The type of an array parameter: axis sizes, element sort, raggedness.

    An axis whose size names another array parameter is ragged: for
    ``val: Arr[Fin[n], Fin[cnt], Real]`` the axes are ``(n, cnt)`` and
    ``ragged == (False, True)``, meaning the bound of the second axis at row
    ``r`` is ``cnt[r]``.

    An array over a polyhedral domain (``Arr[Where[...], Real]``, a
    ``Sigma[...]`` or a union of pieces; see :mod:`loopty.domain`) has its
    index set in ``domain`` instead, and no axes of its own: its shape is the
    domain, and a rule that reads ``axes`` as a box finds none to read.
    """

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
        """The terms the array's shape mentions sizes in.

        Its non-ragged axes, or for an array over a domain one variable for
        each size the domain names, so that a rule collecting the sizes of a
        signature finds the domain's too without mistaking a ragged family name
        for a scalar size.
        """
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
    """A proposition a fact about a program may assume, and what it rests on.

    ``claim`` is a proposition about the program's arrays and sizes, in the
    program's names: a callee's postcondition after the call, a theorem the
    program cites instantiated at its arrays, the type the program's
    contract checks of an argument nothing has written yet, or the zeros an
    ``Arr.zeros_like`` starts an array with. ``source`` says which, in words,
    for a fact's provenance; ``rests_on`` names the facts the claim is
    established by, which a fact that uses it rests on in turn (lanky's
    ``rests_on``), and is empty for what the program's contract or its own
    statements establish. ``mentions`` names the arrays the claim is about,
    so that a call writing one of them can retire it.

    Compared by identity, as :class:`Requirement` and :class:`Scope` are: a
    claim is a lanky term, whose ``==`` builds a proposition.
    """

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
    """What a call's contract checks of an array an earlier call wrote.

    A kernel's requirements on its inputs are its argument types, and three
    of them are about what an array's cells hold: an element of a ``Fin[m]``
    sort is a point of it (``kind="element"``), one of the ``Nat`` sort is
    not negative (``kind="nat"``), and the offsets a ragged family is read
    through are the offsets its counts give (``kind="layout"``), which makes
    them naturals too. Natively the call's contract checks them; a program
    is one call, so where an earlier call wrote the array, the requirement
    is an obligation of the program (see :mod:`loopty.compose`).

    ``call`` is the label of the call (``gather``, ``scan@2``) and
    ``definition`` the callee's (``spmv.scan@69``); ``param`` is the
    callee's parameter and ``array`` the program's array passed for it, and
    ``writer`` says what wrote the array first. ``statement`` is the
    requirement in words, and ``claim`` as a proposition in the program's
    names.

    ``offered`` lists the hypotheses that held at the call. When isl
    decides the requirement under them, ``question`` is the set of cells
    that break it where the hypotheses ``used`` hold, an empty one, and the
    fact rests on what those rest on. Otherwise ``question`` is ``None``,
    ``reason`` says why, and the requirement is a checked point: the
    lowered program checks the cells between the calls and sets the cell
    of the one-cell array ``flag`` when one fails, every later statement is
    guarded by that cell, and the compiled run raises ``message``.

    A decided requirement is a checked point too when a fact it rests on is
    not at least ``tested``: a postcondition its kernel's native runs
    refuted, or a theorem the property tester does not pass. It keeps its
    ``question``, and ``reason`` says why it is checked all the same; the
    compiled program trusts no more than a run has borne out (#115).
    """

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
    """What holds where one call of a program runs.

    ``statements`` are the ids of the call's statements in the program's
    term, and ``hypotheses`` what may be assumed there: the postconditions
    of earlier calls that nothing has written over, the theorems the
    program cites, instantiated at them, and the callee's own argument
    types, which the program's contract checks when it starts, or a
    requirement decides or checks at the call. A callee's fact that its own
    term leaves ``assumed`` can be decided here; see
    :func:`loopty.typing.scoped_in_bounds_facts`.
    """

    call: str
    kernel: str
    where: str
    statements: tuple[str, ...]
    hypotheses: tuple[Hypothesis, ...] = ()


@dataclass(frozen=True)
class Binder:
    """A loop of the source: the target of a ``for``, or the binder of a sum.

    ``name`` is what the term calls it, an iname of its statements or a
    binder of a sum in them, and ``binder`` what the source calls it: the
    second ``for r`` of a body is ``r_0`` in the term and ``r`` here.
    ``where`` is the line of the ``for``, or of the sum's ``for`` clause.
    ``scope`` is the labels of the calls the loop is inside, outermost
    first: empty for a kernel's own loops, ``("dot",)`` for a loop of a
    kernel its body calls and inlines (:mod:`loopty.calls`), and
    ``("unpack",)`` in a program for a loop of its call of ``unpack``
    (:mod:`loopty.compose`). ``sum`` says that it binds a sum.

    A schedule names a loop by a handle (:mod:`loopty.handles`), which is
    this record seen from the kernel or the program: ``l2p.reconstruct.box``
    is the binder ``box`` in the scope ``("reconstruct",)`` of ``l2p``.
    """

    name: str
    binder: str
    where: str = ""
    sum: bool = False
    scope: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class Fiber:
    """A fiber a program's body reads a size off, ``x.dom[0].size``.

    The array the program makes with that size is ``made``, at ``where``,
    and the fiber is of the program's array ``array`` at the indices
    ``index``, each of an axis of the length ``extents`` gives, in the
    program's sizes: ``Arr.zeros((x.dom[0].size,))`` of an ``x`` of
    ``n`` rows is the fiber at ``(0,)`` of an axis of length ``n``.
    Natively ``x.dom[0]`` raises ``IndexError`` where the axis has no
    index 0, ``n = 0``, so the compiled run is refused at such sizes
    (:func:`loopty.contract.made_fibers`); an index out of range at every
    size is refused when the term is built.
    """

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
    """A call a term holds: a kernel's inlined call, or a program's call.

    ``labels`` are the labels of the calls it is inside and its own, last,
    outermost first: ``("evaluate",)`` for a program's call, and
    ``("assemble", "dot@2")`` for the second call of ``dot`` that the
    program's call of ``assemble`` makes. ``kernel`` is the callee's name,
    ``where`` the line of the call, and ``arrays`` the term's array passed
    for each of the callee's array parameters, ``(param, array)``. A handle
    reaches a call's loops and arrays through it (:mod:`loopty.handles`).
    """

    labels: tuple[str, ...]
    kernel: str
    where: str = ""
    arrays: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, eq=False)
class Argument:
    """What one argument of a call inside a kernel's body is, in the caller's names.

    ``param`` is the callee's parameter and ``kind`` what the caller passed
    for it:

    * ``"array"``, a whole array of the caller's term, ``array``;
    * ``"row"``, a part of one, ``A[i]``: ``array`` with its leading axes
      fixed at ``prefix``, the indices as the caller wrote them;
    * ``"gather"``, the cells of ``array`` an index array's row picks,
      ``u[cell[c]]``: ``index`` is the argument the indices are read from
      (a row or a whole array), and the gathered array is read only;
    * ``"scalar"``, a value, ``value``, of the callee's ``sort``, with the
      callee's sizes replaced by what they are in the caller;
    * ``"function"``, a Python function or a rule, which the callee's body
      called where it uses it.

    ``spelled`` is how a message writes it, ``A[i]``, and ``written`` says
    whether the callee writes it. ``unfixed`` names the callee's sizes a
    scalar's sort mentions that nothing the call passed fixes, so that the
    sort has no meaning in the caller's names.
    """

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
    """One call of a kernel inside another kernel's body, inlined.

    A kernel called where its caller computes, ``y[i] = dot(A[i], x)`` inside
    ``for i in y.dom``, is traced in place: its body runs once more against
    views of the caller's arrays, so its loops and its sums are the caller's,
    under names of their own, nested inside the loops around the call, and
    instantiated at each of their points. That is the term every fact of the
    caller is about, and what the lowering compiles; this record is what the
    call owes on top of it.

    ``callee`` and ``definition`` name the kernel called (``calls.dot@40``),
    ``label`` the call (``dot``, ``dot@2`` for its second call in the body),
    and ``where`` the line of the call. ``inames`` are the caller's loops
    around the call and ``domain`` the points at which it is made, narrowed
    by the guards around it where isl can state them (``unnarrowed`` lists
    the others, as a statement's do); ``loop_domain`` is the nest before the
    guards, ``None`` when there are none.

    ``arguments`` say what was passed (:class:`Argument`), ``statements`` are
    the ids of the statements the call wrote into the caller's term, and
    ``post`` is the callee's postcondition, its parameters replaced by what
    the call passed, a claim about the caller's arrays at each point of
    ``domain``; ``postcondition`` is the id of the callee's own fact for it.
    ``returns`` says whether the callee is a rule, whose call is a value.
    ``unknown`` says why the points of the call cannot be stated, where they
    cannot (inside a sum over a binder the trace does not bind itself), and
    is empty otherwise; the facts of such a call are left ``assumed``.
    ``within`` are the labels of the calls this one is made inside,
    outermost first, empty for a call the body makes itself. ``paths`` are
    the points of each path the call is made on, where its paths do not
    join into one (the ``else`` of ``if a and b:``) and isl states each:
    ``domain`` then holds their union, with a source description of each
    disjunct. If a guard cannot be stated, the shared constraints still
    bound the call and ``unnarrowed`` names the missing conditions.
    """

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
    """A scratch array declared with ``scratch(...)``, scoped to enclosing loops.

    Logically fresh on every iteration of ``scope`` (enclosing loop inames,
    outermost first; ``()`` for a top-level ``scratch(...)``). Two accesses to
    ``name`` touch the same logical cell only when their ``scope`` iteration
    vectors match, so distinct iterations of any loop in ``scope`` carry zero
    dependence through ``name``.

    ``memory`` is ``"auto"``, ``"private"``, or ``"local"``.
    """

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
    """A traced kernel.

    ``params`` are in signature order, each with its :class:`ArrType` (arrays) or
    a scalar sort. ``sizes`` are the free size parameters, which are the isl
    parameters of every statement domain. ``post`` is the return annotation, a
    proposition about the parameters, which becomes a fact to establish rather
    than an assertion to trust.

    ``reflected`` names the isl parameters that stand for the term's non-affine
    subexpressions, each with the subexpression it stands for: ``nl_cnt_r`` and
    ``cnt[r]``. It travels with the term because the allocation is a table
    rather than a rule (see :class:`loopty.idx.Reflections`), so anything that
    builds another isl set about this term, or that has to read ``cnt[r]`` back
    out of a domain parameter, has to be told what was allocated instead of
    guessing from the spelling. A term written by hand leaves it empty and is
    read by spelling, which is what :data:`COUNT_PARAM_REFLECTED` is for.

    Five fields are empty for a kernel's term and filled in for a program's
    (:mod:`loopty.compose`), which is one term made of several kernels':

    * ``temporaries`` are the arrays the term writes and reads that are not
      parameters, each with its type: an array a program makes for itself,
      which the lowering declares as a loopy temporary rather than an
      argument, so nobody passes it.
    * ``offsets`` states the offsets array each counts family is indexed
      through, as ``(counts, offsets)``, with ``None`` for the array's own
      offsets, which lowering adds as an argument. A kernel leaves this to the
      names of its parameters (:func:`declared_offsets`); a program cannot,
      because its parameters are named by the program and not by the kernels
      whose layout they carry, and a program parameter called ``off`` is not
      the offsets of a kernel that declares none. See :meth:`offsets_of`.
    * ``where`` is ``file:line`` of the definition when the term is not one
      kernel's statements, for the facts about the whole term; a kernel's term
      leaves it empty, and those facts point at its first statement.
    * ``temporaries_like`` pairs a temporary with the parameter whose dtype it
      has natively, ``(f, u)`` for ``f = Arr.zeros_like(u)`` given no dtype.
      Natively that dtype is whatever ``u`` is called with, so it is checked
      when the compiled term is run
      (:func:`loopty.contract.inherited_storage`).
    * ``fibers`` are the fibers the body reads sizes off for the arrays it
      makes (:class:`Fiber`), ``x.dom[0].size``, which natively exist only
      at some sizes; the compiled program is refused at the others.

    Two more are a program's alone, and are how its callees' facts travel
    from one call to the next:

    * ``requirements`` lists what a call's contract checks of an array an
      earlier call wrote (:class:`Requirement`), each decided under the
      hypotheses that held at the call or checked by the lowered program
      between the calls, through a one-cell temporary each
      (:attr:`checks`).
    * ``scopes`` gives, call by call, the hypotheses that held where it ran
      (:class:`Scope`).
    * ``deferred_offsets`` names the offsets arrays an earlier call writes
      before any call reads rows through them. The contract of the compiled
      program does not compare them with the rows' own offsets when it
      starts, as a native call that does not read through them does not: a
      layout requirement does, where they are first read.

    And three more are any term's:

    * ``tables`` are the constant tables the body reads
      (:class:`loopty.table.Table`), each under the name the body reads it
      by, with its values. Nothing writes one; the lowering declares each as
      a read-only temporary with its values as the initializer, and the
      interpreter reads them.
    * ``calls`` are the kernels the body calls, each inlined where it is
      called (:class:`Call`): its statements and its sums are in ``stmts``,
      and the record is what the call owes besides, its arguments' facts and
      its postcondition restated at every point it is made.
    * ``result`` names the parameter a rule's value is written into: a
      kernel whose body returns a value, ``-> Real``, is called as a value
      inside other kernels, and on its own its term is the kernel that
      writes that value into a one-cell array, ``result[0] = ...``, which
      the lowering compiles and the native run fills in. ``None`` for a
      kernel that writes its parameters.

    Two more say what the source calls what the term holds, for the handles
    a schedule names its loops and arrays by (:mod:`loopty.handles`):

    * ``binders`` are the loops of the source, each with the name the term
      gives it, its line and the calls it is inside (:class:`Binder`);
    * ``callsites`` are the calls, inlined or composed, each with the
      arrays it was passed (:class:`Callsite`).

    Both are empty for a term written by hand, whose statements' loops are
    then its binders, each named as the term names it.

    And one is a schedule's alone:

    * ``set_aside`` names the array parameters a math step left unread
      (:meth:`loopty.schedule.Schedule.rewrite`): ``M`` once the inverse
      mass has cancelled it. The schedule still takes them, as the kernel
      does, so that both are called alike; the lowering declares no
      argument for them, and the compiled run passes none.
    """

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

    @property
    def omittable_inputs(self) -> frozenset[str]:
        """Source arguments that may disappear from the checked device signature."""
        from loopty.flow import statement_accesses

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
        """The checked points: each flag temporary, with what a failure raises.

        In the order the program reaches them. A flag is a one-cell
        temporary of the term that a check statement sets when a cell fails
        its requirement; the lowering passes it as an argument, so that the
        executor can read it after the run and raise the message, and the
        interpreter raises it too (:class:`Requirement`).
        """
        return tuple(
            (requirement.flag, requirement.message)
            for requirement in self.requirements
            if requirement.flag is not None
        )

    @property
    def checked_arrays(self) -> frozenset[str]:
        """The arrays a checked point reads, each stored in 64 bits compiled.

        A checked point reads, between two calls, the cells an earlier call
        wrote, so that the compiled program stops where the later call's
        native contract refuses them. The native run holds an integer in 64
        bits as a rule, and the compiled one stores an index in fewer
        (``Fin[m]`` in 32, where ``Nat`` and ``Int`` are 64 bits wide, #101):
        ``perm[i] = 2**32`` was narrowed to ``0`` by the store, and the
        checked point read a point of ``Fin[n]`` where the native contract
        refuses ``2**32`` (#128). So the lowering stores an integral array a
        checked point reads in 64 bits (:func:`loopty.contract.array_storage`),
        and the compiled run refuses one passed in fewer, which the native run
        would narrow (:func:`loopty.contract.checked_storage`): the checked
        point reads what the native contract reads. A store proof replacing a
        check, or establishing a theorem's family type, needs the same width.
        """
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
        from loopty.table import table_type

        out = {name: typ for name, typ in self.params if isinstance(typ, ArrType)}
        out.update(self.temporaries)
        for name, owner in self.stored_counts:
            out[name] = ArrType((out[owner].axes[0],), np.int64, (False,))
        out.update((name, table_type(values)) for name, values in self.tables)
        return out

    @cached_property
    def access_check_sizes(self) -> tuple[isl.Set, ...] | None:
        """Sizes at which an access may leave its array, or None when data decides."""
        from loopty.refusal import access_check_sizes

        return access_check_sizes(self)

    @cached_property
    def subscript_spans(self) -> tuple[Any, ...]:
        """Index arithmetic computed in a numpy integer, bounded at each size.

        See :func:`loopty.refusal.subscript_spans`.
        """
        from loopty.refusal import subscript_spans

        return subscript_spans(self)

    @cached_property
    def condition_spans(self) -> tuple[Any, ...]:
        """Arithmetic of a condition isl states, computed in a numpy integer.

        See :func:`loopty.refusal.condition_spans`.
        """
        from loopty.refusal import condition_spans

        return condition_spans(self)

    @cached_property
    def explicit_data_bounds(self) -> dict[str, Any]:
        """Reflected data-dependent expressions outside the declared ragged layout."""
        from loopty.flow import _bound_rows
        from loopty.trace import accesses_in

        if not self.reflected:
            return {}
        layout = _bound_rows(self)
        return {
            name: value for name, value in self.reflected
            if name not in layout and accesses_in(value)
        }

    @cached_property
    def lengths_read(self) -> frozenset[str]:
        """The ragged row lengths the body reads as values, by their parameters.

        ``val.dom[r].size`` is the parameter a loop over the row runs to
        (:meth:`loopty.trace.Tracer.row_length`), and here it is also a
        variable of a statement's value, subscripts or guard, which the
        lowering and the interpreter compute from the counts or the offsets
        where it is read. A parameter that only bounds loops is not listed.
        """
        from loopty.flow import _bound_rows
        from loopty.trace import _nodes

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
                    if isinstance(node, prim.Variable)
                )
        return frozenset(name for name in rows if name in named)

    @cached_property
    def integer_accumulations(self) -> frozenset[str]:
        """Updates and sums for which reordering addition preserves every bit.

        An update must both compute and store an integer. A reduction has its
        own accumulator type even when the surrounding expression is floating
        point. Its key pairs the statement id with its outermost-first position.
        """
        from loopty.contract import native_storage
        from loopty.promotion import Promotion
        from loopty.trace import reductions_in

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
        """The offsets array the rows over ``counts`` are indexed through.

        What :attr:`offsets` states for the family, when it states anything,
        and otherwise the parameter :func:`declared_offsets` finds by name.
        ``None`` means the array's own offsets, an argument the lowering adds
        and nothing in the term can name.
        """
        stated = dict(self.offsets)
        if counts in stated:
            return stated[counts]
        return declared_offsets(self.params, counts)

    @cached_property
    def distinct_inputs(self) -> frozenset[str]:
        """Index arrays whose verified injectivity remains true throughout the term."""
        from loopty.contract import counts_family
        from loopty.idx import Distinct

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
        """This term's :class:`loopty.idx.Reflections`, rebuilt from the record.

        Every parameter it already allocated is adopted, and every name the term
        uses is reserved, so a set built later (the cell set of an in-bounds
        obligation, say) reuses the parameter for a term it has already seen and
        cannot collide with one it has not.
        """
        from loopty.idx import Reflections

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
    """Every parameter whose sort is a bare free name, with that name.

    A kernel's annotations are evaluated by lanky in a scope that invents the
    names it does not define, which is how a size such as ``n`` in
    ``Arr[Fin[n], Real]`` comes to exist. Under ``from __future__ import
    annotations`` the builtins are among those names, so ``a: float`` and
    ``Arr[Fin[n], float]`` give the sort ``Var("float")``: a free variable,
    not a type. It has no numpy dtype, it is not an integral sort, and lanky
    reads anything that is not one of its sorts as an exact index type, so an
    accumulation of it would be called ``exact``. A misspelled or unimported
    sort (``Reel``) arrives the same way. The sort of a scalar parameter and the
    element sort of an array are the places a sort is written; a free name in
    an axis is a size, and is not asked about here.
    """
    out: list[tuple[str, str]] = []
    for name, typ in params:
        sort = typ.dtype if isinstance(typ, ArrType) else typ
        if isinstance(sort, prim.Variable):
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
    expanded_binders: tuple[str, ...]
    outer_loops: tuple[str, ...]
    inner_loops: tuple[str, ...]
    aliased_binders: tuple[tuple[Binder, str], ...]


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
    if isinstance(a, prim.Variable):
        return a.name == b.name
    if isinstance(a, int | float | complex | str | bool | np.generic):
        return a == b
    if isinstance(a, tuple | list):
        return len(a) == len(b) and all(
            _same_expr(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, prim.ExpressionNode):
        return _same_expr(a.__getinitargs__(), b.__getinitargs__())
    return repr(a) == repr(b)


def _same_subscript(node: Any, assignee: Access) -> bool:
    if not isinstance(node, prim.Subscript):
        return False
    if not isinstance(node.aggregate, prim.Variable):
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
        elif isinstance(cur, prim.ExpressionNode):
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
        if isinstance(stmt.expr, prim.Sum) and len(stmt.expr.children) == 2:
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
    if stmt.kind == "accumulate" and isinstance(stmt.expr, prim.Sum):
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
    out: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, prim.Variable):
            out.add(node.name)
        elif isinstance(node, prim.Subscript):
            stack.append(node.aggregate)
            stack.append(node.index)
        elif isinstance(node, tuple | list):
            stack.extend(node)
        elif isinstance(node, prim.ExpressionNode):
            for arg in node.__getinitargs__():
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


def expand_reduction_term(
    term: Term,
    stmt_id: str,
    *,
    inner_loops: tuple[str, ...] | None = None,
    binders: tuple[str, ...] | None = None,
) -> ExpandedReduction:
    """Expand a top-level ``reduce_sum`` in ``stmt_id`` into explicit loops.

    Rewrites::

        for ti, h:
            out[ti, h] = reduce_sum(body for p in ... for m in ...)

    into::

        for ti:
            for h_zero:
                out[ti, h_zero] = 0
            for p:
                for m:
                    for h:
                        out[ti, h] += body

    When the original statement was already ``+=``, no zeroing statement is
    emitted. Supports both dense and ragged reduction binders and multi-binder
    reductions.
    """
    from dataclasses import replace

    from loopty.compose import rename_expr
    from loopty.trace import accesses_in

    stmt = term.stmt(stmt_id)
    red, is_accumulate, init_expr = _extract_top_sum(stmt)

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
    reassociates = is_accumulate or reordered_binders or (init_expr != 0)

    # Determine which statement loops have reduction bounds depending on them.
    check_dom = red.loop_domain if red.loop_domain is not None else red.domain
    reflected_map = dict(term.reflected)
    reflected_deps: set[str] = set()
    for pname in check_dom.get_var_names(isl.dim_type.param):
        if pname in reflected_map:
            reflected_deps |= _expr_var_names(reflected_map[pname])

    def can_move_inside(loop: str) -> bool:
        if loop in reflected_deps:
            return False
        return _isl_dims_independent(check_dom, loop, expanded_binders)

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
        and init_expr != 0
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
    exp_sub = {old: prim.Variable(new) for old, new in exp_rename.items()}
    promoted_binders = tuple(exp_rename.get(b, b) for b in expanded_binders)
    acc_inner = tuple(exp_rename.get(loop, loop) for loop in inner)

    raw_acc_inames = (*outer, *expanded_binders, *inner)
    acc_inames = (*outer, *promoted_binders, *acc_inner)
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
            tuple(rename_expr(ix, {}, exp_sub) for ix in stmt.assignee.indices),
        )
        if exp_sub
        else stmt.assignee
    )
    lhs = prim.Subscript(prim.Variable(acc_assignee.array), acc_assignee.indices)
    red_body = rename_expr(red.body, {}, exp_sub) if exp_sub else red.body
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
        )
        acc_expr = Add((lhs, inner_red))
        acc_unnarrowed = stmt.unnarrowed

    # Compute statement orders cleanly at depth k = len(outer).
    k = len(outer)
    orig_order = stmt.order or (0,) * (len(stmt.inames) + 1)
    prefix = orig_order[:k]
    slot = orig_order[k] if k < len(orig_order) else 0

    zero_id: str | None = None
    s_zero: Stmt | None = None
    zero_rename: dict[str, str] = {}
    if not is_accumulate:
        for loop in inner:
            zero_rename[loop] = _fresh_term_name(f"{loop}_zero", taken)
        zero_inames = (*outer, *(zero_rename[loop] for loop in inner))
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
        sub_map = {old: prim.Variable(new) for old, new in zero_rename.items()}
        zero_assignee = Access(
            stmt.assignee.array,
            tuple(rename_expr(ix, {}, sub_map) for ix in stmt.assignee.indices),
        )
        zero_guard = (
            None if stmt.guard is None else rename_expr(stmt.guard, {}, sub_map)
        )
        zero_path = tuple(
            (
                rename_expr(cond, {}, sub_map),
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
        zero_order = (*prefix, slot, *(0,) * len(inner))
        acc_order = (*prefix, slot + 1, *(0,) * (len(expanded_binders) + len(inner)))
        zero_expr = (
            0 if init_expr == 0 else rename_expr(init_expr, {}, sub_map)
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
            order=zero_order,
            loop_domain=zero_loop_domain,
            unnarrowed=stmt.unnarrowed,
            exactness=None,
            text=f"{stmt.assignee.array}[...] = {'0' if init_expr == 0 else 'init'}",
            spelled=zero_inames,
            path=zero_path,
            role="expanded reduction zero",
        )
    else:
        acc_order = (*prefix, slot, *(0,) * (len(expanded_binders) + len(inner)))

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
        else (rename_expr(stmt.guard, {}, exp_sub) if exp_sub else stmt.guard)
    )
    acc_path: tuple[tuple[Expression, isl.Set], ...] = ()
    if stmt.path:
        # Intersect each path condition with acc_domain's extra dims when present.
        acc_path = tuple(
            (
                rename_expr(cond, {}, exp_sub) if exp_sub else cond,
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
        order=acc_order,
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
    for loop in inner:
        if loop in before_inames and loop in after_inames:
            pre_rename[loop] = _fresh_term_name(f"{loop}_pre", taken)
    pre_sub = {old: prim.Variable(new) for old, new in pre_rename.items()}

    # Rebuild stmts list, shifting any sibling orders at depth k after slot.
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
                other_sub = {
                    old: pre_sub[old] for old in other_ren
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
                        rename_expr(ix, {}, other_sub)
                        for ix in other.assignee.indices
                    ),
                )
                other_expr = rename_expr(other.expr, {}, other_sub)
                other_guard = (
                    None
                    if other.guard is None
                    else rename_expr(other.guard, {}, other_sub)
                )
                other_path = tuple(
                    (
                        rename_expr(cond, {}, other_sub),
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
            if s_zero is not None:
                other_order = other.order or (0,) * (len(other.inames) + 1)
                if (
                    len(other_order) > k
                    and other_order[:k] == prefix
                    and other_order[k] > slot
                ):
                    other = replace(
                        other,
                        order=(
                            *other_order[:k],
                            other_order[k] + 1,
                            *other_order[k + 1 :],
                        ),
                    )
            new_stmts.append(other)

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
        for orig_in, new_in in zip(inner, acc_inner, strict=True):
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
        from loopty.handles import binders_of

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
        expanded_binders=promoted_binders,
        outer_loops=outer,
        inner_loops=acc_inner,
        aliased_binders=tuple(aliased),
    )


# }}}
