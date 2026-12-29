"""Top-level ``Term`` IR container, scopes, calls, hypotheses, and free-name sorting."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import islpy as isl

from loopty import _lazy_module
from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_OR_TYPES,
    VAR_TYPES,
)

from .nodes import (
    ArrType,
    Expression,
    Stmt,
    _Names,
    declared_offsets,
)

if TYPE_CHECKING:
    import numpy as np
else:
    np: Any = _lazy_module("numpy", globals(), "np")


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
