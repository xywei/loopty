"""loopy's refusals of a kernel, said in the kernel's own terms.

loopy checks and generates a kernel loopty lowered, and two of its refusals
name an instruction of its own and no fix:

* its bounds check reads a guard into isl only where the guard is an affine
  comparison of integers, and under any other guard it checks an access at
  every point of the loop, so it refuses one the guard keeps in bounds:
  ``x[i + 4]`` under ``if i * 0.5 < 2:``, ``if i * i < 16:`` or
  ``if m[i] > 0.5:`` fails with ``LoopyIndexError: 'x[i + 4]' in
  instruction 'S0' ... could not establish ...`` (#148, note 23 in
  ``docs/loopy-notes.md``);
* its type inference visits an instruction's value and never its guard, so a
  function only a guard calls is never resolved, and loopy fails with
  ``KeyError`` and the function's name (#154, note 20).

:func:`naming_the_fix` runs loopy, and where it refuses so, raises instead an
error that names the statement, where the body wrote it, the guard, and what
to write: :class:`GuardNotRead`, a ``LoopyIndexError`` still, with loopy's
message at its end, and a :class:`~loopty.lower.LoweringError` for a call.
:meth:`loopty.executor.LoopyExecutor.run` and :func:`loopty.executor.emit_code`
run loopy inside it. Any other refusal is loopy's own, raised as it is.

The compiled run is also refused where the native run is, at a point the
call's sizes reach: numpy converts a Python int beside a numpy integer into
the integer's type, and refuses one the type does not hold, so ``u[i] + (i -
3)`` of a ``uint32`` ``u`` is refused natively at ``i = 0`` and ``a[i] * (i *
100)`` of an ``int8`` ``a`` from ``i = 2``, where C computes both (#153).
:func:`refuse_where_native_does` finds such a point with isl before the
compiled run starts, and raises :class:`RefusedNatively`, an
``OverflowError`` as numpy's is.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, NamedTuple

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.terms import Abs, Extremum
from loopy.diagnostic import LoopyIndexError

from loopty._isl_quota import IslQuotaExceeded, isl_quota
from loopty.lower import LoweringError, walk
from loopty.names import NamingError, check_names
from loopty.term import Access, ArrType, Reduction, Stmt, Term, subtracted

if TYPE_CHECKING:
    from loopty.lower import Lowering

__all__ = [
    "GuardNotRead",
    "NeedsHostValues",
    "RefusedNatively",
    "WrappedCondition",
    "naming_the_fix",
    "refuse_where_native_does",
]

#: How loopy's bounds check names the instruction it refuses an access of.
_INSTRUCTION = re.compile(r"in instruction '([^']+)'")


class GuardNotRead(LoopyIndexError):
    """loopy's bounds check refused an access under a guard it does not read.

    The message names the statement, the guard and the fix, and ends with
    loopy's own; a caller catching loopy's ``LoopyIndexError`` catches this
    too (#148).
    """


@contextmanager
def naming_the_fix(lowering: Lowering) -> Iterator[None]:
    """Run loopy on ``lowering``'s kernel, naming the fix where it refuses a guard.

    See the module. loopy prints the translation unit it refuses before it
    raises, which is left as it is.
    """
    try:
        yield
    except LoopyIndexError as exc:
        if isinstance(exc, GuardNotRead):
            raise
        named = _unread_guard(exc, lowering)
        if named is None:
            raise
        raise named from exc
    except KeyError as exc:
        named = _called_in_a_guard(exc, lowering)
        if named is None:
            raise
        raise named from exc


def _statement(lowering: Lowering, instruction: str) -> Stmt | None:
    """The statement of the term that became the loopy instruction ``instruction``."""
    for stmt_id, insn_id in lowering.insn_ids.items():
        if insn_id == instruction:
            return next(
                (stmt for stmt in lowering.term.stmts if stmt.id == stmt_id), None
            )
    return None


def _said(term: Term, stmt_id: str) -> str:
    """A statement as a message names it: ``y[i] = x[i] (f.py:3)``."""
    from loopty.handles import statement_names

    return statement_names(term)(stmt_id)


def _unread_guard(error: LoopyIndexError, lowering: Lowering) -> GuardNotRead | None:
    """:class:`GuardNotRead` for loopy's refusal where a guard explains it, or ``None``.

    The statement has to have a guard conjunct its domain does not state
    (:attr:`loopty.term.Stmt.unnarrowed`): those are the guards loopy reads
    no more than loopty does, a product of loop variables, a guard computed in
    floating point, a ``Real`` scalar's, or an array's entry. Under a guard
    it does read, the refusal is loopy's to make.
    """
    text = str(error)
    found = _INSTRUCTION.search(text)
    if found is None:
        return None
    stmt = _statement(lowering, found.group(1))
    if stmt is None or not stmt.unnarrowed:
        return None
    term = lowering.term
    conjuncts = [conjunct for conjunct, _why in stmt.unnarrowed]
    guard = " and ".join(f"'{conjunct}'" for conjunct in conjuncts)
    suggested = _in_bounds_guards(stmt, lowering)
    if suggested:
        fix = (
            "Write the guard as a comparison of integers, which loopy reads, "
            "or add one that keeps the access in bounds, which it reads too: "
            + " and ".join(f"'if {condition}:'" for condition in suggested)
        )
    else:
        fix = (
            "Write the guard as a comparison of integers, which loopy reads "
            "('if i < 4:' for 'if i * 0.5 < 2:'), or add one that keeps "
            "the access in bounds"
        )
    plural = "s" if len(conjuncts) > 1 else ""
    return GuardNotRead(
        f"loopy's bounds check refuses an access of {_said(term, stmt.id)} in "
        f"{term.name}: it reads into isl only a guard that is an affine "
        f"comparison of integers, so under the guard{plural} {guard} it checks "
        "the access at every point of the loops around it, and cannot show it "
        f"in bounds there. {fix}. loopy said: {text}"
    )


def _in_bounds_guards(stmt: Stmt, lowering: Lowering) -> list[str]:
    """Guards over the loops under which every access loopy refused is in bounds.

    For each access of the statement's value and its assignee that is not in
    bounds at every point of the statement's domain, the points where it is,
    less what the domain says already, written as the body would write it:
    ``i <= x.dom.size - 5`` for ``x[i + 4]`` of an ``x`` of ``n`` cells, a
    size as an array's domain reads it (:func:`_size_spellings`), since the
    body has no name ``n``. Only one isl writes with no quotient and over the
    loop variables, the scalars and the sizes an axis of an array is is
    given; anything else, or an error, gives none.
    """
    from loopty import flow

    term = lowering.term
    types = dict(term.params)
    names = dict.fromkeys(stmt.inames, "")
    names.update(_size_spellings(term, stmt))
    names.update(
        (name, "") for name, sort in term.params if not isinstance(sort, ArrType)
    )
    names = {name: spelled or name for name, spelled in names.items()}
    out: list[str] = []
    try:
        for array, indices, _kind, inames, domain in flow.statement_accesses(
            stmt, term
        ):
            arrtype = types.get(array)
            if not isinstance(arrtype, ArrType):
                continue
            if tuple(inames) != tuple(stmt.inames) or domain is not stmt.domain:
                continue
            relation = flow.access_relation(inames, domain, indices)
            cells = flow.cell_set(arrtype, indices, reflections=term.reflections)
            cells = cells.align_params(relation.get_space().params())
            relation = relation.align_params(cells.get_space().params())
            inside = relation.intersect_range(cells).domain()
            whole = relation.domain()
            if inside.is_equal(whole):
                continue
            guard = _guard_text(inside.gist(whole), names)
            if guard is None:
                return []
            if guard not in out:
                out.append(guard)
    except NamingError:
        # Not the kernel's: an isl object loopty built is misnamed.
        raise
    except Exception:  # noqa: BLE001 - a suggestion is extra; the message stands
        return []
    return out


def _size_spellings(term: Term, stmt: Stmt) -> dict[str, str]:
    """How the body reads each size that is an axis of an array parameter.

    ``x.dom.size`` for the ``n`` of ``x: Arr[Fin[n], Real]``, and
    ``m.dom[0].size`` for the ``k`` of ``m: Arr[Fin[n], Fin[k], Real]``: a
    body asks an array's domain for a size, and has no name for it. The
    statement's own array is asked first, then the parameters in order. A
    ragged axis, an extent that is not one size, and an array over a
    polyhedral domain spell none.
    """
    types = dict(term.params)
    order = [stmt.assignee.array, *(name for name, _ in term.params)]
    out: dict[str, str] = {}
    for array in order:
        typ = types.get(array)
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        for axis, (extent, ragged) in enumerate(zip(typ.axes, typ.ragged, strict=True)):
            if ragged or not isinstance(extent, prim.Variable) or extent.name in out:
                continue
            fiber = f"[{', '.join(['0'] * axis)}]" if axis else ""
            out[extent.name] = f"{array}.dom{fiber}.size"
    return out


def _guard_text(points: isl.Set, names: Mapping[str, str]) -> str | None:
    """``points`` as a Python guard, ``(i <= x.dom.size - 5) & (j >= 1)``, or ``None``.

    ``names`` holds the names a guard may use, each with how the body writes
    it.
    """
    from loopty.flow import _constraint_text

    pieces = points.coalesce().get_basic_sets()
    if len(pieces) != 1 or pieces[0].dim(isl.dim_type.div):
        return None
    piece = pieces[0]
    dims = [
        piece.get_dim_name(isl.dim_type.set, k)
        for k in range(piece.dim(isl.dim_type.set))
    ]
    params = [
        piece.get_dim_name(isl.dim_type.param, k)
        for k in range(piece.dim(isl.dim_type.param))
    ]
    texts: list[str] = []
    for constraint in piece.get_constraints():
        on = _coefficients(constraint, isl.dim_type.set, dims)
        by = _coefficients(constraint, isl.dim_type.param, params)
        if not on and not by:
            continue
        if any(name not in names for name, _ in (*on, *by)):
            return None
        on = [(names[name], value) for name, value in on]
        by = [(names[name], value) for name, value in by]
        constant = int(constraint.get_constant_val().to_python())
        text = _constraint_text(on, by, constant, bool(constraint.is_equality()))
        texts.append(text.replace(" = ", " == ").replace("*", " * "))
    if not texts:
        return None
    if len(texts) == 1:
        return texts[0]
    return " & ".join(f"({text})" for text in texts)


def _coefficients(
    constraint: Any, kind: Any, names: Sequence[str]
) -> list[tuple[str, int]]:
    """The names of one kind a constraint has, with their nonzero coefficients."""
    out = []
    for k, name in enumerate(names):
        value = int(constraint.get_coefficient_val(kind, k).to_python())
        if value:
            out.append((name, value))
    return out


def _called_in_a_guard(error: KeyError, lowering: Lowering) -> LoweringError | None:
    """A :class:`~loopty.lower.LoweringError` for a function only a guard calls.

    loopy's ``KeyError`` names the function. It is explained only where a
    statement's guard calls a function of that name and no statement's value
    does; any other ``KeyError`` is loopy's, or loopty's own, and stands.
    """
    if len(error.args) != 1 or not isinstance(error.args[0], str):
        return None
    name = error.args[0]
    term = lowering.term

    def calls(expr: Any) -> bool:
        return expr is not None and any(
            isinstance(node, prim.Call)
            and isinstance(node.function, prim.Variable)
            and node.function.name == name
            for node in walk(expr)
        )

    if any(calls(stmt.expr) for stmt in term.stmts):
        return None
    guarded = [stmt for stmt in term.stmts if calls(stmt.guard)]
    if not guarded:
        return None
    stmt = guarded[0]
    return LoweringError(
        f"the guard of {_said(term, stmt.id)} in {term.name} calls {name}, "
        "which loopy cannot call there: its type inference visits a statement's "
        "value and never its guard, so a function only a guard calls is never "
        f"resolved, and loopy failed with KeyError: {name!r} (note 20 in "
        "docs/loopy-notes.md). Compute the value the guard calls it on in a "
        "statement first, into an array the guard then reads. abs of a real "
        "is written without a call, and needs none of this"
    )


# {{{ loop arithmetic beside a numpy integer that does not hold it (#153)


class _CallRefusal(OverflowError):
    """A refusal that may belong after a program's checked points."""

    checks: frozenset[str] = frozenset()
    statement: str | None = None


class RefusedNatively(_CallRefusal):
    """The compiled run refused a call at a point where the native run is refused.

    numpy refuses there, with an ``OverflowError``, a Python int beside a
    numpy integer whose type does not hold it, and the compiled kernel would
    compute a value in C's type instead (#153). The message names the point
    and the fix. ``checks`` names the flags of a program's checked points the
    refused statement runs after, empty for one every run reaches, and
    ``statement`` the refused statement's id, for the executor to stop the
    program at the call it is in (#176).
    """


class _CompiledIntegerOverflow(_CallRefusal):
    """Exact Python index arithmetic exceeds the compiled integer range."""


class _NeedsValues(Exception):
    """The concrete guard, row length or expression decides this conversion."""


class NeedsHostValues(Exception):
    """:func:`refuse_where_native_does` cannot answer from the sizes alone.

    Raised when it is asked with ``values=False`` and the answer rests on the
    argument values: a guard or a row length the data decide, a conversion
    whose operands are read from an array, or an access whose in-bounds fact
    is not decided at the call's sizes. Each is checked natively by replaying
    the body on host copies of the arguments, which a compiled call on a
    device does not make (:mod:`loopty.compiled`).
    """


def _access_facts(term: Term) -> list[Any]:
    """Include discarded conditions with the writes their index sorts depend on."""
    from dataclasses import replace

    from loopty.typing import in_bounds_facts

    if term.evaluations:
        term = replace(term, stmts=(*term.stmts, *term.evaluations), evaluations=())
    return in_bounds_facts(term, term.name, include_temporaries=True)


def access_check_sizes(term: Term) -> tuple[isl.Set, ...] | None:
    """Project the ledger's possible out-of-bounds accesses onto call parameters.

    An isl witness under an omitted guard may be masked at run time, and an
    access whose fact rests on what the term writes is decided by the data:
    ``None``, which a check of the actual source execution answers. isl
    counts exactly, so the facts hold natively only where no index
    arithmetic in a numpy integer wraps, which the sizes decide
    (:attr:`loopty.term.Term.subscript_spans`, asked with these sets by
    :func:`_check_access_values`).
    """
    from lanky.ledger import Status

    from loopty.oracle import Empty, Subset

    doubtful = []
    try:
        with isl_quota(label="refusal.access_check_sizes"):
            facts = _access_facts(term)
    except IslQuotaExceeded:
        return None
    for fact in facts:
        if fact.rests_on:
            # A type or layout that the term writes can change during this call.
            return None
        if fact.status is Status.DECIDED:
            continue
        if isinstance(fact.term, Subset):
            objs: tuple[Any, ...] = (fact.term.small, fact.term.large)
            ctx = fact.term.small.get_ctx()
        elif isinstance(fact.term, Empty):
            objs = (fact.term.obj,)
            ctx = fact.term.obj.get_ctx()
        else:
            return None
        try:
            with isl_quota(ctx, label="refusal.access_check_sizes", objects=objs):
                outside = (
                    fact.term.small.subtract(fact.term.large)
                    if isinstance(fact.term, Subset)
                    else fact.term.obj
                )
                if not outside.is_empty():
                    doubtful.append(outside.params())
        except IslQuotaExceeded:
            return None
    return tuple(doubtful)


def _check_access_values(term: Term, sizes: Mapping[str, int]) -> bool:
    """Whether a call at ``sizes`` checks its accesses on the argument values.

    It does where an access may leave its array at these sizes, or where the
    data decide its fact (:func:`access_check_sizes`), and where index
    arithmetic computed in a numpy integer may wrap there, so that the facts,
    which count exactly, do not hold natively (:func:`wrapping_spans`).
    """
    possible = term.access_check_sizes
    if possible is None:
        return True
    if wrapping_spans(term, sizes, first=True):
        return True
    for outside in possible:
        try:
            with isl_quota(
                outside.get_ctx(),
                label="refusal.check_access_values",
                objects=(outside,),
            ):
                for position, name in enumerate(
                    outside.get_var_names(isl.dim_type.param)
                ):
                    if name in sizes:
                        value = isl.Val.read_from_str(
                            outside.get_ctx(), str(sizes[name])
                        )
                        outside = outside.fix_val(isl.dim_type.param, position, value)
                if not outside.is_empty():
                    return True
        except IslQuotaExceeded:
            return True
    return False


def undecided_accesses(term: Term, sizes: Mapping[str, int]) -> list[str]:
    """The accesses a call at ``sizes`` checks on its values, as the ledger says them.

    Those whose in-bounds fact is not decided and may reach outside the array
    at these sizes (:func:`access_check_sizes`). Those whose fact rests on
    what the term writes, decided or not, are said by
    :func:`resting_accesses`, with what they rest on.
    """
    from lanky.ledger import Status

    from loopty.oracle import Empty, Subset

    found: list[str] = []
    try:
        with isl_quota(label="refusal.undecided_accesses"):
            facts = _access_facts(term)
    except IslQuotaExceeded:
        return found
    for fact in facts:
        if fact.rests_on or fact.status is Status.DECIDED:
            continue
        if isinstance(fact.term, Subset):
            objs: tuple[Any, ...] = (fact.term.small, fact.term.large)
            ctx = fact.term.small.get_ctx()
        elif isinstance(fact.term, Empty):
            objs = (fact.term.obj,)
            ctx = fact.term.obj.get_ctx()
        else:
            found.append(fact.statement)
            continue
        try:
            with isl_quota(ctx, label="refusal.undecided_accesses", objects=objs):
                outside = (
                    fact.term.small.subtract(fact.term.large).params()
                    if isinstance(fact.term, Subset)
                    else fact.term.obj.params()
                )
                for position, name in enumerate(
                    outside.get_var_names(isl.dim_type.param)
                ):
                    if name in sizes:
                        value = isl.Val.read_from_str(
                            outside.get_ctx(), str(sizes[name])
                        )
                        outside = outside.fix_val(isl.dim_type.param, position, value)
                if not outside.is_empty():
                    found.append(fact.statement)
        except IslQuotaExceeded:
            found.append(fact.statement)
    return found


def resting_accesses(term: Term) -> tuple[list[str], list[str]]:
    """The accesses whose in-bounds fact rests on what ``term`` writes, said in words.

    Such a fact is decided by the element sort of the index array an access
    reads its index from, or by the layout of a ragged array's rows, both of
    which the contract checks when the call starts. A term that writes that
    array or that layout can change it before the access reads it, so no size
    decides the access, and the call checks it on its values whatever the
    fact's status (:func:`access_check_sizes`). Each access is said with what
    its fact rests on: ``x[idx[i]] rests on the element sort of idx, which K
    writes``. The second list is the arrays the term writes that those facts
    rest on, which the fix names.
    """
    from lanky.ledger import fact_id

    from loopty.term import ArrType
    from loopty.typing import _element_sort_ids, _rewritten_layouts

    owner = term.name
    meaning: dict[str, tuple[str, tuple[str, ...]]] = {}
    sorts = _element_sort_ids(term, owner, module=None, line=None, naturals=True)
    for array, identifiers in sorts.items():
        for identifier in identifiers:
            meaning[identifier] = (
                f"the element sort of {array}, which {owner} writes",
                (array,),
            )
    for counts, family in _rewritten_layouts(term).items():
        identifier = fact_id("layout", owner, module=None, line=None, detail=counts)
        written = tuple(family["written"])
        meaning[identifier] = (
            f"the layout of the rows counted by {counts}, which {owner} rewrites "
            f"by writing {_listed(written)}",
            written,
        )
    for name, typ in (*term.params, *term.temporaries):
        if isinstance(typ, ArrType) and typ.layout is not None:
            for fact in typ.layout.facts():
                meaning.setdefault(fact.id, (f"the declared layout of {name}", ()))
    found: list[str] = []
    names: list[str] = []
    for fact in _access_facts(term):
        if not fact.rests_on:
            continue
        subject, cut, _rest = fact.statement.partition(" is in bounds")
        if not cut:
            subject = fact.statement
        reasons: list[str] = []
        for identifier in fact.rests_on:
            reason, written = meaning.get(identifier, (f"the fact {identifier}", ()))
            if reason not in reasons:
                reasons.append(reason)
            names.extend(name for name in written if name not in names)
        said = f"{subject} rests on {' and on '.join(reasons)}"
        if said not in found:
            found.append(said)
    return found, names


def _listed(names: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


# {{{ index arithmetic in a numpy integer, bounded at the sizes


class Span(NamedTuple):
    """Index arithmetic computed natively in a numpy integer, to bound at each size.

    ``expr`` is the arithmetic, a prefix of a sum or a product of several
    where numpy computes that prefix first; ``dtypes`` the numpy integers
    the native run may compute it in, each of which has to hold it;
    ``points`` the loop points it is computed at; ``stmt`` the statement.
    ``why`` is set, and the rest may be ``None``, for arithmetic no size can
    bound, such as a sum's ``if`` clause the term no longer holds.
    """

    expr: Any
    dtypes: tuple[np.dtype, ...]
    points: isl.Set | None
    stmt: Stmt
    why: str | None = None
    #: Whether the arithmetic is a sum's ``if`` clause's, for
    #: :func:`condition_spans`.
    of_sum: bool = False


def subscript_spans(term: Term) -> tuple[Span, ...]:
    """The index arithmetic of ``term`` whose wrap-around isl's facts do not see.

    isl counts in mathematical integers, so an in-bounds fact about
    ``x[idx[i] + 1]`` holds natively only where ``idx[i] + 1`` does not wrap
    in the dtype numpy computes it in. numpy computes each operation in its
    operands' dtype (NEP 50): ``b[i] + 1`` of an ``np.int8`` ``b`` is an
    int8 addition, even inside ``b[i] + 1 + k`` with ``k: Int``. So every
    operation in a subscript whose native type is a numpy integer is a
    :class:`Span`, nested ones and each prefix of a sum of several included,
    each against its own dtypes; and, in a term that has one, every such
    operation in a condition that narrows the points (a statement's guard,
    its path, a conditional expression), since the facts are stated over
    those points. A sum's ``if`` clause narrows its points and is not kept
    in the term: where it can read an integer scalar computed in a numpy
    integer, no size bounds it. Asked at each size by :func:`wrapping_spans`.
    """
    from lanky.terms import init_args

    from loopty.flow import statement_accesses
    from loopty.promotion import Promotion

    promotion = Promotion(term)
    numpy_scalars = {
        name
        for name in promotion.scalars
        if any(
            isinstance(sample, np.integer)
            for sample in promotion.types(prim.Variable(name))[0] or ()
        )
    }
    in_subscripts: list[Span] = []
    in_conditions: list[Span] = []

    def add(node: Any, points: isl.Set, stmt: Stmt, into: list[Span]) -> None:
        _add_spans(promotion, node, points, stmt, into)

    def visit(
        expr: Any, points: isl.Set, stmt: Stmt, into: list[Span] | None
    ) -> None:
        # ``into`` is where an operation here goes: the subscripts' list,
        # the conditions', or nowhere for a value the access does not read.
        if expr is None:
            return
        if isinstance(expr, Reduction):
            if expr.clause is not None:
                # The clause is asked over the sum's points before it.
                summed = (
                    expr.loop_domain if expr.loop_domain is not None
                    else expr.domain
                )
                visit(expr.clause, summed, stmt, in_conditions)
            elif (
                expr.loop_domain is not None
                and _clause_possible(expr, stmt)
                and numpy_scalars.intersection(
                    expr.domain.get_var_names(isl.dim_type.param)
                )
                and not _traced(term)
            ):
                in_conditions.append(Span(
                    None, (), None, stmt,
                    why="the if clause of a sum in it reads an integer scalar, "
                    "and the term does not keep the clause's arithmetic to "
                    "bound it, so the call checks it on its values at every "
                    "size",
                ))
            visit(expr.body, expr.domain, stmt, into)
            return
        if isinstance(expr, Access | prim.Subscript):
            # Each nested access has its own entry in statement_accesses.
            return
        if isinstance(expr, prim.If):
            visit(
                expr.condition, points, stmt,
                in_conditions if into is None else into,
            )
            visit(expr.then, points, stmt, into)
            visit(expr.else_, points, stmt, into)
            return
        if isinstance(expr, tuple | list):
            for item in expr:
                visit(item, points, stmt, into)
            return
        if not isinstance(expr, prim.ExpressionNode):
            return
        if into is not None and (
            isinstance(expr, (*_CONVERTING, Abs)) or _abs_call(expr)
        ):
            add(expr, points, stmt, into)
        for arg in init_args(expr):
            visit(arg, points, stmt, into)

    # Discarded conditions are evaluated by Python even when lowering omits
    # them. Their in-bounds facts also count in mathematical integers.
    try:
        with isl_quota(label="refusal.subscript_spans"):
            for stmt in (*term.stmts, *term.evaluations):
                loops = (
                    stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
                )
                # Use the same access domains as the in-bounds facts. In particular,
                # Fin[cnt[s + 1]] and val.dom[s + 1] read cnt before entering the
                # loop, even when its body has no points and never mentions cnt.
                for _array, indices, _kind, _inames, points in statement_accesses(
                    stmt, term
                ):
                    visit(indices, points, stmt, in_subscripts)
                visit(stmt.expr, stmt.domain, stmt, None)
                if stmt.path:
                    for condition, points in stmt.path:
                        visit(condition, points, stmt, in_conditions)
                else:
                    visit(stmt.guard, loops, stmt, in_conditions)
    except IslQuotaExceeded:
        if term.stmts:
            return (
                Span(
                    None,
                    (),
                    None,
                    term.stmts[0],
                    why="ISL operation quota exceeded while collecting subscript spans",
                ),
            )
        return ()
    if not in_subscripts:
        # No index arithmetic is computed in a numpy integer: the term's
        # conditions are asked as before this check existed.
        return ()
    return (*in_subscripts, *in_conditions)


def _add_spans(
    promotion: Any, node: Any, points: isl.Set | None, stmt: Stmt, into: list[Span]
) -> None:
    """Add a :class:`Span` for ``node``, and for each prefix numpy computes first.

    numpy computes ``a + b + c`` as ``(a + b) + c``, each step in its own
    dtype (:meth:`loopty.promotion.Promotion.steps`), so every left-to-right
    prefix of a sum or a product of several is bounded against its own.
    """
    if isinstance(node, _CONVERTING):
        operands = _operands(node)
        steps = promotion.steps(node)
        prefixes = []
        for position in range(1, len(operands)):
            prefix = node
            if position < len(operands) - 1:
                prefix = type(node)(operands[: position + 1])
            native = (
                steps[position - 1].native
                if position - 1 < len(steps)
                else promotion.types(node)[0]
            )
            prefixes.append((prefix, native))
    else:
        prefixes = [(node, promotion.types(node)[0])]
    for prefix, native in prefixes:
        dtypes = tuple(
            dict.fromkeys(
                sample.dtype
                for sample in native or ()
                if isinstance(sample, np.integer)
            )
        )
        if dtypes:
            into.append(Span(prefix, dtypes, points, stmt))


def _traced(term: Term) -> bool:
    """Whether ``term`` came of a trace, which keeps every sum's ``if`` clause.

    A traced statement has the source's text; one written by hand has none,
    and a sum of it whose domain a clause may have narrowed has no clause to
    bound (:attr:`loopty.term.Reduction.clause`).
    """
    return all(stmt.text for stmt in term.stmts)


def _abs_call(expr: Any) -> bool:
    """Whether ``expr`` is Python's ``abs`` of one value, as the trace keeps it."""
    return (
        isinstance(expr, prim.Call)
        and isinstance(expr.function, prim.Variable)
        and expr.function.name == "abs"
        and len(expr.parameters) == 1
    )


def _clause_possible(reduction: Reduction, stmt: Stmt) -> bool:
    """Whether a sum's own ``if`` clause may have narrowed its points.

    Not where the statement's guard alone narrowed them
    (:func:`_summed_points`), whose arithmetic the term keeps.
    """
    if stmt.guard is None or stmt.path:
        return True
    return _summed_points(reduction, stmt) is not reduction.loop_domain


def wrapping_spans(
    term: Term, sizes: Mapping[str, int], *, first: bool = False
) -> list[str]:
    """Why each span of ``term`` may wrap at ``sizes``; empty where none can.

    Each :class:`Span` is bounded with the interval routine of the integer
    range check (:func:`_integer_span`): a loop variable over its loop at the
    sizes, a size or an integer scalar at its value (so a span reading a
    scalar is asked at each call's value), and an array's cell over what the
    call knows of it (:func:`_cell_range`). A span that fits every dtype
    numpy may compute it in is computed exactly natively; one that may not,
    or that nothing bounds, is said, with the fix. ``first`` stops at the
    first one.
    """
    found: list[str] = []
    for span in term.subscript_spans:
        why = _span_fault(term, span, sizes)
        if why is not None and why not in found:
            # A guard and the subscript it protects often spell one sum.
            found.append(why)
            if first:
                break
    return found


def _span_fault(
    term: Term,
    span: Span,
    sizes: Mapping[str, int],
    *,
    consequence: str = "the facts would not hold",
) -> str | None:
    """Why ``span`` may leave a dtype it is computed in at ``sizes``, or ``None``.

    ``consequence`` says what a wrap would do, after "numpy would wrap it
    there, and".
    """
    stmt = span.stmt
    if span.why is not None:
        return f"{_said(term, stmt.id)}: {span.why}"
    expr = span.expr
    leaves: dict[int, tuple[int, int]] = {}
    variables: set[str] = set()
    cells: list[tuple[Any, str]] = []

    def collect(node: Any) -> None:
        if isinstance(node, np.integer | bool) or type(node) is int:
            if not isinstance(node, int):
                leaves[id(node)] = int(node), int(node)
            return
        if isinstance(node, prim.Variable):
            variables.add(node.name)
            return
        if isinstance(node, prim.Call):
            # A call's function, ``abs``, is not a value it reads.
            collect(node.parameters)
            return
        if isinstance(node, Access):
            cells.append((node, node.array))
            return
        if isinstance(node, prim.Subscript):
            name = (
                node.aggregate.name
                if isinstance(node.aggregate, prim.Variable)
                else None
            )
            cells.append((node, name))
            return
        if isinstance(node, tuple | list):
            for item in node:
                collect(item)
            return
        if isinstance(node, prim.ExpressionNode):
            from lanky.terms import init_args

            for arg in init_args(node):
                collect(arg)

    collect(expr)
    written = f"{_written(expr)} at {stmt.where}"
    ranges: dict[str, tuple[int, int]] = {}
    loops = _loop_ranges(span.points, sizes, variables)
    if loops is None:
        return None  # the arithmetic is computed at no point at these sizes
    for name in sorted(variables):
        if name in loops:
            ranges[name] = loops[name]
        elif name in sizes:
            ranges[name] = int(sizes[name]), int(sizes[name])
        else:
            return (
                f"{written} is computed in {_dtypes(span.dtypes)}, and nothing "
                f"bounds {name} at these sizes"
            )
    blame: list[tuple[str, str]] = []
    for node, name in cells:
        found = _cell_range(term, name, sizes)
        if found is None:
            return (
                f"{written} is computed in {_dtypes(span.dtypes)}, and nothing "
                f"bounds {_shown(node)}"
            )
        (low, high), described, fix = found
        leaves[id(node)] = low, high
        blame.append((f"{_shown(node)} ranges over {described}", fix))
    value = _integer_span(expr, ranges, leaves=leaves)
    if value is None:
        return (
            f"{written} is computed in {_dtypes(span.dtypes)}, and loopty "
            "cannot bound its value"
        )
    for dtype in span.dtypes:
        info = np.iinfo(dtype)
        if int(info.min) <= value[0] and value[1] <= int(info.max):
            continue
        reasons = [said for said, _fix in blame]
        fixes = [fix for _said_, fix in blame if fix]
        for name in sorted(variables):
            if name in sizes and name not in loops and name in _numpy_scalars(term):
                reasons.append(f"{name} is {sizes[name]}")
                sort = dict(term.params).get(name)
                if _narrow(sort):
                    fixes.append(
                        f"declare {name} as Int, which a call passes as an int64"
                    )
        because = f" ({'; '.join(reasons)})" if reasons else ""
        fix = (
            ". " + _capital("; or ".join(dict.fromkeys(fixes)))
            if fixes
            else ""
        )
        return (
            f"{written} is computed in {dtype} and may reach {value[0]} to "
            f"{value[1]} at these sizes{because}, past what {dtype} holds: "
            f"numpy would wrap it there, and {consequence}{fix}"
        )
    return None


class WrappedCondition(_CallRefusal):
    """A condition isl states exactly wraps natively, and the runs would differ.

    isl counts a guard's arithmetic in mathematical integers, and the
    compiled kernel visits only the points isl finds; numpy computes it in
    the operands' types, and where it wraps the native run takes the branch
    the wrapped value chooses: ``if i + k < n`` of a ``Nat`` ``k`` near the
    int64 limit holds natively where ``i + k`` wraps to a negative number.
    At sizes where a guard may wrap the call walks the statement over its
    loops with the guard computed natively, and raises this where numpy
    would run an instance isl leaves out and the instance raises nothing
    there (:func:`_check_concrete_values`); a sum's ``if`` clause that may
    wrap refuses the sizes outright. The message names the instance, the
    arithmetic, its dtype and its range (:func:`condition_spans`).
    """


def condition_spans(term: Term) -> tuple[Span, ...]:
    """The arithmetic of the conditions isl states, computed in a numpy integer.

    A statement's guard, each condition of its path, and a sum's ``if``
    clause narrow the points the term runs at, and where isl states one,
    an affine comparison of loop variables, sizes and integer scalars
    (:attr:`loopty.term.Stmt.unnarrowed` lists the rest), isl decides in
    mathematical integers which points the compiled kernel visits; a
    guard's predicate, computed in numpy's types, is asked only at those.
    numpy computes it in the operands' types, so each operation of
    such a comparison whose native type is a numpy integer is a
    :class:`Span`, bounded at each size (:func:`wrapping_conditions`) over
    the points the condition is asked at. A comparison that reads an array
    or compares with ``!=`` is computed at run time, by the compiled kernel
    in numpy's types as natively, and is left out. Unlike
    :func:`subscript_spans` these are asked whether or not a subscript has
    arithmetic of its own: a wrapped guard changes what the kernel writes,
    not only where it reads.
    """
    from loopty.promotion import Promotion

    promotion = Promotion(term)
    found: list[Span] = []

    def operations(expr: Any, points: isl.Set | None, stmt: Stmt) -> None:
        from lanky.terms import init_args

        if isinstance(expr, Access | prim.Subscript | Reduction):
            return
        if isinstance(expr, tuple | list):
            for item in expr:
                operations(item, points, stmt)
            return
        if not isinstance(expr, prim.ExpressionNode):
            return
        if isinstance(expr, (*_CONVERTING, Abs)) or _abs_call(expr):
            _add_spans(promotion, expr, points, stmt, found)
        for arg in init_args(expr):
            operations(arg, points, stmt)

    def condition(expr: Any, points: isl.Set | None, stmt: Stmt) -> None:
        if isinstance(expr, prim.Comparison):
            if expr.operator != "!=" and not _reads_an_array(expr):
                operations((expr.left, expr.right), points, stmt)
            return
        if isinstance(expr, prim.LogicalAnd | prim.LogicalOr):
            for child in expr.children:
                condition(child, points, stmt)
            return
        if isinstance(expr, prim.LogicalNot):
            condition(expr.child, points, stmt)

    try:
        with isl_quota(label="refusal.condition_spans"):
            for stmt in (*term.stmts, *term.evaluations):
                loops = (
                    stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
                )
                if stmt.path:
                    for asked, points in stmt.path:
                        condition(asked, points, stmt)
                else:
                    condition(stmt.guard, loops, stmt)
            guards = len(found)
            for stmt in (*term.stmts, *term.evaluations):
                for node in walk(stmt.expr):
                    if isinstance(node, Reduction) and node.clause is not None:
                        summed = (
                            node.loop_domain
                            if node.loop_domain is not None
                            else node.domain
                        )
                        condition(node.clause, summed, stmt)
    except IslQuotaExceeded:
        return ()
    return (
        *found[:guards],
        *(span._replace(of_sum=True) for span in found[guards:]),
    )


def _reads_an_array(expr: Any) -> bool:
    """Whether ``expr`` reads a cell of an array, which isl does not state."""
    return any(isinstance(node, Access | prim.Subscript) for node in walk(expr))


def wrapping_conditions(
    term: Term,
    sizes: Mapping[str, int],
    stmt: Stmt | None = None,
    *,
    of_sum: bool | None = None,
) -> list[tuple[str, str]]:
    """Each condition of ``term`` that may wrap at ``sizes``: its statement and why.

    Each of :func:`condition_spans` bounded as :func:`wrapping_spans` bounds
    a subscript's; empty where none can wrap. ``stmt`` keeps one statement's,
    and ``of_sum`` the sums' clauses alone (``True``) or the statements'
    conditions alone (``False``).
    """
    found: list[tuple[str, str]] = []
    for span in term.condition_spans:
        if stmt is not None and span.stmt.id != stmt.id:
            continue
        if of_sum is not None and span.of_sum is not of_sum:
            continue
        why = _span_fault(
            term, span, sizes,
            consequence=(
                "the native run would take the branch the wrapped value "
                "chooses, which the compiled kernel, deciding the condition "
                "by isl's exact count, does not"
            ),
        )
        if why is not None and (span.stmt.id, why) not in found:
            found.append((span.stmt.id, why))
    return found


def _refuse_wrapping_clauses(
    term: Term, stmt: Stmt, sizes: Mapping[str, int]
) -> None:
    """Raise :class:`WrappedCondition` where a sum's clause in ``stmt`` may wrap.

    The replay sums over the points isl leaves, as the compiled kernel
    does, and does not compute the clause natively, so nothing follows
    numpy there: the call is refused at these sizes, in words.
    """
    if not term.condition_spans:
        return
    found = wrapping_conditions(term, sizes, stmt, of_sum=True)
    if not found:
        return
    refusal = WrappedCondition(
        f"the compiled run of {term.name} refuses these sizes and scalars: "
        f"{found[0][1]}. The if clause of a sum is decided by isl over the "
        "points it sums, and a run that computed it natively would take "
        "other points. Values whose arithmetic stays in its dtype are run"
    )
    refusal.statement = stmt.id
    raise refusal


def _wrapped_guards(term: Term, sizes: Mapping[str, int]) -> dict[str, str]:
    """The statements whose guard may wrap at ``sizes``, each with why.

    Their points are walked over their loops by the replay, with the guard
    computed natively, as the body does (:func:`_check_concrete_values`).
    """
    if not term.condition_spans:
        return {}
    found: dict[str, str] = {}
    for stmt_id, why in wrapping_conditions(term, sizes, of_sum=False):
        found.setdefault(stmt_id, why)
    return found


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _dtypes(dtypes: Sequence[np.dtype]) -> str:
    return " or ".join(str(dtype) for dtype in dtypes)


def _narrow(sort: Any) -> bool:
    """Whether ``sort`` is a numpy integer narrower than 64 bits, or unsigned."""
    from loopty.contract import native_storage

    try:
        stored = native_storage(sort)
    except Exception:  # noqa: BLE001 - not a sort this check knows
        return False
    return stored is not None and stored.kind in "iu" and (
        stored.itemsize < 8 or stored.kind == "u"
    )


def _numpy_scalars(term: Term) -> set[str]:
    """The integer scalars a call passes natively as numpy integers."""
    from loopty.contract import native_storage

    out = set()
    for name, sort in term.params:
        if isinstance(sort, ArrType):
            continue
        try:
            stored = native_storage(sort)
        except Exception:  # noqa: BLE001 - not a sort this check knows
            continue
        if stored is not None and stored.kind in "iu":
            out.add(name)
    return out


def _loop_ranges(
    points: isl.Set | None, sizes: Mapping[str, int], names: Collection[str]
) -> dict[str, tuple[int, int]] | None:
    """The range of each loop variable of ``points`` named in ``names``, at ``sizes``.

    ``None`` where ``points`` is empty at the sizes. A parameter no size fixes,
    the length of a ragged row, ranges over the compiled index type, as in
    :func:`_integer_overflow`; a variable with no finite bound is left out,
    for the caller to say that nothing bounds it.
    """
    if points is None:
        return {}
    index_limits = -(2**31), 2**31 - 1
    try:
        with isl_quota(
            points.get_ctx(), label="refusal.loop_ranges", objects=(points,)
        ):
            for k, name in reversed(
                list(enumerate(points.get_var_names(isl.dim_type.param)))
            ):
                if name in sizes:
                    value = isl.Val.read_from_str(
                        points.get_ctx(), str(int(sizes[name]))
                    )
                    points = points.fix_val(isl.dim_type.param, k, value)
                    continue
                points = points.lower_bound_val(isl.dim_type.param, k, index_limits[0])
                points = points.upper_bound_val(isl.dim_type.param, k, index_limits[1])
                last = points.dim(isl.dim_type.set)
                points = points.move_dims(
                    isl.dim_type.set, last, isl.dim_type.param, k, 1
                )
                points = points.set_dim_name(isl.dim_type.set, last, name)
            if points.is_empty():
                return None
            out: dict[str, tuple[int, int]] = {}
            for k, name in enumerate(points.get_var_names(isl.dim_type.set)):
                if name not in names:
                    continue
                low, high = points.dim_min_val(k), points.dim_max_val(k)
                if not (low.is_int() and high.is_int()):
                    continue
                out[name] = low.to_python(), high.to_python()
    except IslQuotaExceeded:
        return {}
    return out


def _cell_range(
    term: Term, name: str | None, sizes: Mapping[str, int]
) -> tuple[tuple[int, int], str, str] | None:
    """What a call knows bounds a cell of array ``name``: the range, said, and a fix.

    A cell of an array the term does not write ranges over its element sort,
    which the call's contract checks before the sizes are asked: ``Fin[m]``
    over ``0 .. m - 1``, ``Nat`` and ``Int`` over int64, read natively in
    int64 whatever the array's dtype, and a numpy integer sort over its
    dtype. The sort of an array the term writes is not trusted, since the
    term may store a value outside it before it reads one: its cell ranges
    over the dtype it is held in natively. ``None`` where nothing bounds it.
    """
    from lanky.prelude import FinType
    from lanky.terms import evaluate

    from loopty.contract import _base_sort, native_storage

    if name is None:
        return None
    typ = term.array_types.get(name)
    if typ is None:
        return None
    sort = typ.dtype
    try:
        stored = native_storage(sort)
    except Exception:  # noqa: BLE001 - not a sort this check knows
        stored = None
    if stored is not None and stored.kind == "b":
        return (0, 1), "a truth value", ""
    whole = None
    if stored is not None and stored.kind in "iu":
        info = np.iinfo(stored)
        whole = int(info.min), int(info.max)
    if name in {stmt.assignee.array for stmt in term.stmts}:
        if whole is None:
            return None
        return (
            whole,
            f"{stored}, since this kernel writes {name} and so its declared sort "
            "is not used",
            f"do not write {name} in this kernel, so that its declared sort "
            "bounds it",
        )
    base = _base_sort(sort)
    if isinstance(base, FinType):
        try:
            bound = int(evaluate(base.bound, dict(sizes)))
        except Exception:  # noqa: BLE001 - a bound the sizes do not fix
            bound = None
        if bound is not None:
            return (0, bound - 1), f"its element sort, 0 to {bound - 1}", ""
    if getattr(base, "name", None) == "Nat" and whole is not None:
        return (0, whole[1]), "Nat, in int64", ""
    if whole is None:
        return None
    if _narrow(sort):
        return (
            whole,
            f"{stored}, {name}'s element sort",
            f"declare {name}'s elements Fin[m] or Int, which a call reads in int64",
        )
    return whole, f"{stored}", ""


# }}}


def _rounded_address(term: Term, promotion: Any) -> bool:
    """Whether target-dependent rounding can select a different access at execution.

    Walk the guards and subscripts, following arrays that the term writes.
    A comparison of input cells observes the same stored bits on both targets.
    A comparison of library calls or floating arithmetic may choose a different
    branch. A reference execution alone cannot validate that branch's addresses.
    """
    from loopty.flow import statement_accesses

    writes: dict[str, list[Stmt]] = {}
    pending = [expression for _name, expression in term.reflected]
    for stmt in term.stmts:
        writes.setdefault(stmt.assignee.array, []).append(stmt)
        pending.append(stmt.guard)
        for _array, indices, _kind, _inames, _domain in statement_accesses(stmt, term):
            pending.append(indices)
    followed = set()
    while pending:
        for node in walk(pending.pop()):
            if isinstance(node, Access):
                name = node.array
            elif isinstance(node, prim.Subscript) and isinstance(
                node.aggregate, prim.Variable
            ):
                name = node.aggregate.name
            else:
                name = None
            if name in writes and name not in followed:
                followed.add(name)
                pending.extend(stmt.expr for stmt in writes[name])
            if isinstance(node, (*_CONVERTING, prim.Quotient, prim.Call, Reduction)):
                dtype = promotion.types(node)[1]
                if dtype is None or dtype.kind in "fc":
                    return True
    return False


#: The operations numpy converts a Python int beside a numpy integer for, into
#: the integer's type, refusing one it does not hold. A comparison compares
#: the two exactly, and ``/`` divides them in double.
_CONVERTING = (
    prim.Sum,
    prim.Product,
    prim.FloorDiv,
    prim.Remainder,
    prim.Power,
    prim.BitwiseXor,
    prim.LeftShift,
    prim.RightShift,
)


#: Calls the refusal walk found nothing to refuse in, by their key (:func:`call_key`),
#: with the term each key names kept alive so that its identity is not reused.
_NOT_REFUSED: dict[tuple, Term] = {}

#: How many times the walk has run the native interpreter on a call's values.
_VALUE_CHECKS = [0]

#: The largest integer array whose contents a key hashes; a call with a larger
#: one, or with one not stored contiguously, is walked every time.
_FINGERPRINT_LIMIT = 1 << 22


def _fingerprint(value: Any) -> Any:
    """What of an argument the walk can depend on, in a hashable form.

    The walk asks about the sizes (in the key separately), the dtypes, and the
    integers a call computes with: an integer or truth-valued array's contents
    (an index, a row length), an integer scalar's value. A floating array's
    values are read only on the native-interpreter path, which a cached result
    never took. ``None`` where an argument is not understood: such a call is
    not cached.
    """
    import hashlib

    from loopty.arr import Arr

    if isinstance(value, Arr):
        ragged = getattr(value, "_offsets", None) is not None
        if ragged or getattr(value, "domain", None) is not None:
            return None
        value = value.numpy()
    if isinstance(value, bool | np.bool_ | int | np.integer):
        return ("int", type(value).__name__, int(value))
    if isinstance(value, float | complex | np.floating | np.complexfloating):
        return ("num", type(value).__name__)
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biu":
            if value.size > _FINGERPRINT_LIMIT or not value.flags.c_contiguous:
                return None
            digest = hashlib.blake2b(memoryview(value).cast("B"), digest_size=16)
            return ("ints", value.dtype.str, value.shape, digest.hexdigest())
        if value.dtype.kind in "fc":
            return ("floats", value.dtype.str, value.shape)
    return None


def call_key(term: Term, supplied: Mapping[str, Any]) -> tuple | None:
    """A key under which two calls of ``term`` are walked alike, or ``None``.

    It includes the count of ``@library`` registrations
    (``loopty.library._VERSION``): the walk types a library call by what is
    registered under its name.
    """
    from loopty.contract import resolve_sizes
    from loopty.library import _VERSION

    try:
        sizes = resolve_sizes(dict(term.params), supplied)
    except Exception:  # noqa: BLE001 - the walk itself will say what is wrong
        return None
    parts = []
    for name in sorted(supplied):
        found = _fingerprint(supplied[name])
        if found is None:
            return None
        parts.append((name, found))
    return (id(term), _VERSION[0], tuple(sorted(sizes.items())), tuple(parts))


def refuse_where_native_does_cached(
    term: Term, supplied: Mapping[str, Any], *, kernel: Any, lowering: Lowering,
) -> _CallRefusal | None:
    """:func:`refuse_where_native_does`, remembered for a call it refused nothing in.

    The walk visits every operation of every statement and types each with
    numpy's promotion, which for a kernel of hundreds of statements cost most
    of a second at every call. Its answer depends only on the term, the sizes,
    the dtypes and the integers the call passes (:func:`call_key`), except
    where it runs the native interpreter on the call's values; so a call that
    was walked, refused nothing and needed no values is not walked again with
    the same key. A refusal is never remembered.
    """
    key = call_key(term, supplied)
    if key is not None and _NOT_REFUSED.get(key) is term:
        return None
    before = _VALUE_CHECKS[0]
    refused = refuse_where_native_does(
        term, supplied, kernel=kernel, lowering=lowering
    )
    if refused is None and key is not None and _VALUE_CHECKS[0] == before:
        if len(_NOT_REFUSED) >= 1024:
            _NOT_REFUSED.clear()
        _NOT_REFUSED[key] = term
    return refused


def refuse_where_native_does(
    term: Term,
    supplied: Mapping[str, Any],
    *,
    kernel: Any,
    lowering: Lowering,
    values: bool = True,
) -> _CallRefusal | None:
    """Refuse the compiled run of ``term`` on ``supplied`` where the native run is.

    Arithmetic of loop variables and sizes is a Python int natively, and
    beside a numpy integer numpy converts it into the integer's type and
    refuses a value the type does not hold (NEP 50). The compiled kernel
    computes it in C's type, so it computed a value at a point where the
    native run has none: ``u[i] + (i - 3)`` of a ``uint32`` ``u``, and ``y[i]
    = i`` of an ``int8`` ``y`` from ``i = 128`` (#153). The value is known
    only once the sizes are, which the call gives, and isl finds whether the
    loops reach a point where the type does not hold it:

    * an operation, ``+``, ``*``, ``//``, ``%``, ``**``, ``^``, ``<<`` or
      ``>>``, of such arithmetic beside a numpy integer narrower than 64 bits
      or an unsigned one, where the body computes it: a statement's value and
      subscripts over its domain, which its path condition narrows, and each
      condition of the path over the points it is asked at
      (:attr:`loopty.term.Stmt.path`); a guard with no path, a program's
      checked point, over the loops with no guard applied; inside a sum, over
      the sum's own, narrowed by the generator's ``if`` clause, which skips
      the body (:func:`_summed_points`). A point where one of the integer's
      reads is out of bounds is left out, since the native run stops at the
      read;
    * a store of such arithmetic into an array stored so natively, over the
      points the statement stores at, when its guard narrows its domain
      whole, a program's checked points apart (:func:`_store`); and of a
      literal the array's type does not hold on a branch, which the trace
      leaves here (:func:`loopty.trace.trace`), since the branch may be taken
      nowhere: ``if i < 0: y[i] = 300``;
    * such arithmetic a kernel called in a loop is given for a scalar of a
      numpy integer sort, which its contract converts into that type, over
      the points the call is made at (:func:`_converted`, #232).

    An integer of 64 bits that is signed is not asked about, since loop
    arithmetic leaves it only past 64 bits, which is #139's limit. A square
    uses the integer square root of the limit. For unresolved products,
    data-dependent guards and ragged bounds, a NumPy reference run on
    private written buffers checks the actual conversions (#166). This also
    catches an unsigned value too large for a signed integer store (#159).

    A program's statement after a checked point runs only where the point
    passed (:meth:`loopty.compose._Composer.guarded`), and natively the call
    after a point that fails is refused before it starts, with the point's
    error. So its refusal is returned, not raised, with the flags of the
    points before it (:attr:`RefusedNatively.checks`) and the statement
    (:attr:`RefusedNatively.statement`), for the executor to run the program
    up to the statement's call and raise it once the run has shown that
    those points passed, before anything a later point says. A later call
    every run reaches likewise keeps the writes before it.

    With ``values=False`` the arguments are read for their sizes only, and a
    question the values decide raises :class:`NeedsHostValues` instead of
    replaying the body on them. The answer then depends on the sizes alone,
    which is what a compiled call keeps per size (:mod:`loopty.compiled`).
    """
    from loopty.contract import resolve_sizes

    sizes = resolve_sizes(dict(term.params), supplied)
    walk_ = walk_of(term)
    flags = walk_.flags
    # Statements whose guard numpy may compute otherwise than isl counts it.
    wrapped = _wrapped_guards(term, sizes)
    deferred: _CallRefusal | None = None
    checked_values = False
    needs_values: set[str] = set()
    for position in range(len(term.calls)):
        for probe in walk_.call(position):
            probe(sizes)
    for position, stmt in enumerate(term.stmts):
        try:
            units, store = walk_.statement(position)
            _ask(units, stmt, sizes, needs_values)
            _refuse_wrapping_clauses(term, stmt, sizes)
            if stmt.id in wrapped:
                if not values:
                    raise NeedsHostValues(stmt.id, "condition")
                needs_values.add(stmt.id)
            try:
                if store is not None:
                    store(sizes, supplied if values else None)
            except _NeedsValues:
                needs_values.add(stmt.id)
            if needs_values and not checked_values:
                if not values:
                    raise NeedsHostValues(stmt.id)
                concrete = _check_concrete_values(term, supplied, flags, wrapped)
                if concrete is not None:
                    return concrete
                checked_values = True
        except _CallRefusal as refusal:
            before = _checks_before(stmt, flags)
            if not before and not _has_earlier_call(term, stmt.id):
                raise
            reason = (
                ", since the program's checked points before the call passed, "
                "which only the run shows, and "
                if before
                else " and "
            )
            deferred = type(refusal)(
                str(refusal).replace(
                    "stops before it starts",
                    f"stops at the call{reason}keeps what the calls before it "
                    "wrote, as natively",
                    1,
                )
            )
            deferred.checks = before
            deferred.statement = stmt.id
            break
    if deferred is None:
        for stmt in term.evaluations:
            # A discarded condition is computed natively before its call.
            _refuse_wrapping_clauses(term, stmt, sizes)
            if stmt.id in wrapped and not checked_values:
                if not values:
                    raise NeedsHostValues(stmt.id, "condition")
                concrete = _check_concrete_values(term, supplied, flags, wrapped)
                if concrete is not None:
                    return concrete
                checked_values = True
    if _check_access_values(term, sizes):
        unnarrowed = any(stmt.unnarrowed for stmt in term.stmts)
        if unnarrowed and walk_.generated is not kernel:
            # Some non-affine guards already have a source-located static
            # diagnostic. Preserve it before walking any concrete bad cell.
            # The code of one kernel is generated once: it raised nothing.
            import loopy as lp

            with naming_the_fix(lowering):
                lp.generate_code_v2(kernel)
            walk_.generated = kernel
        if not checked_values:
            if not values:
                raise NeedsHostValues(term.name)
            concrete = _check_concrete_values(term, supplied, flags, wrapped)
            if concrete is not None:
                if deferred is not None and deferred.statement == concrete.statement:
                    return deferred
                return concrete
        if walk_.rounded():
            raise IndexError(
                f"{term.name}: a floating-point computation can change which cells "
                "the compiled kernel accesses, and its in-bounds facts do not "
                "cover every possible access at these sizes. Add an integer guard "
                "that puts the index inside its array before reading or writing it"
            )
    return deferred


# {{{ the walk, found once per term

#: A question the walk asks of a call's sizes: it returns, or raises the
#: refusal (or :class:`_NeedsValues`) the walk raised there.
Probe = Any


class Walk:
    """:func:`refuse_where_native_does` of one term, all but its sizes done once.

    The walk visits every operation of every statement and types each with
    numpy's promotion, which costs the same at every size: for a kernel of
    a few hundred operations, tens of milliseconds, which a compiled call
    paid at every new set of sizes. What the sizes decide is a few questions
    to isl, only where the types make one: loop arithmetic beside a numpy
    integer narrower than 64 bits or unsigned, loop arithmetic whose exact
    value may leave the compiled integer, a store into an integer array, a
    scalar a call converts, a row a call is passed. Here the typing is done
    once and those questions are kept, as probes, in the order the walk
    asks them; a call at new sizes asks the probes alone, and is answered
    as the whole walk answered it.

    Each statement's and each call's probes are found when the walk first
    reaches it, the whole statement at once: an error typing a statement is
    raised when the walk reaches that statement, before any probe of it is
    asked. Within one statement the typing comes first, so an error typing a
    later operation is raised ahead of a refusal the sizes decide of an
    earlier one. The typing depends on what ``@library`` has registered,
    which the walk is kept with (:func:`walk_of`).
    """

    def __init__(self, term: Term, version: int) -> None:
        from loopty.promotion import Promotion

        self.term = term
        #: The count of ``@library`` registrations the types were found at.
        self.version = version
        self.promotion = Promotion(term)
        #: The flags of the program's checked points.
        self.flags = {flag for flag, _message in term.checks}
        #: The kernel whose code generated with no diagnostic, once asked.
        self.generated: Any = None
        self._calls: dict[int, tuple[Probe, ...]] = {}
        self._stmts: dict[int, tuple[tuple[tuple[Probe, ...], ...], Probe | None]] = {}
        self._rounded: bool | None = None

    def call(self, position: int) -> tuple[Probe, ...]:
        """The probes of the term's call at ``position``: its rows, then its scalars."""
        kept = self._calls.get(position)
        if kept is None:
            call = self.term.calls[position]
            kept = (
                *_domain_row_probes(self.term, call),
                *_converted_probes(self.term, call, self.promotion),
            )
            self._calls[position] = kept
        return kept

    def statement(
        self, position: int
    ) -> tuple[tuple[tuple[Probe, ...], ...], Probe | None]:
        """The probes of the statement at ``position``: its operations, then its store.

        The operations' come in units, one per operation, in the order the
        walk visits them; a unit stops at the first probe that needs the
        argument values (:func:`_ask`). The store's probe takes the sizes and
        the arguments, or ``None``.
        """
        kept = self._stmts.get(position)
        if kept is None:
            term, promotion = self.term, self.promotion
            stmt = term.stmts[position]
            loops = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
            parts: tuple[tuple[Any, Any], ...] = (
                (stmt.assignee.indices, loops),
                (stmt.expr, loops),
                (stmt.guard, loops),
            )
            if stmt.path:
                parts = (
                    (stmt.assignee.indices, stmt.domain),
                    (stmt.expr, stmt.domain),
                    *stmt.path,
                )
            units: list[tuple[Probe, ...]] = []
            for part, points in parts:
                _operation_units(
                    part, term, stmt, promotion, points,
                    index_value=part is not stmt.assignee.indices, into=units,
                )
            kept = (tuple(units), _store_probe(term, stmt, promotion, self.flags))
            self._stmts[position] = kept
        return kept

    def rounded(self) -> bool:
        """:func:`_rounded_address` of the term, asked once."""
        if self._rounded is None:
            self._rounded = _rounded_address(self.term, self.promotion)
        return self._rounded

    def find_probes(self) -> None:
        """Find every statement's and every call's probes now, before a call asks.

        A statement whose typing raises is left for the walk to reach, which
        raises it where it did.
        """
        for position in range(len(self.term.calls)):
            try:
                self.call(position)
            except Exception:  # noqa: BLE001 - raised again where the walk reaches it
                return
        for position in range(len(self.term.stmts)):
            try:
                self.statement(position)
            except Exception:  # noqa: BLE001 - raised again where the walk reaches it
                return


def walk_of(term: Term) -> Walk:
    """The :class:`Walk` of ``term``, found once and kept with the term.

    Found again once ``@library`` registers a function
    (``loopty.library._VERSION``), which can change how a call types.
    """
    from loopty.library import _VERSION

    kept = term.__dict__.get("_refusal_walk")
    if kept is None or kept.version != _VERSION[0]:
        kept = Walk(term, _VERSION[0])
        # A term is frozen; what it caches lives in its __dict__, as a
        # cached property's value does.
        term.__dict__["_refusal_walk"] = kept
    return kept


def _ask(
    units: Sequence[Sequence[Probe]],
    stmt: Stmt,
    sizes: Mapping[str, int],
    needs_values: set[str],
) -> None:
    """Ask each operation's probes at ``sizes``, as :func:`_operations` asks them.

    An operation whose question its values decide stops there, and the
    statement is noted in ``needs_values``; a refusal is raised.
    """
    for unit in units:
        try:
            for probe in unit:
                probe(sizes)
        except _NeedsValues:
            # An unresolved conversion still has children whose exact integer
            # intermediates must fit the compiled type.
            needs_values.add(stmt.id)


# }}}


def _check_concrete_values(
    term: Term,
    supplied: Mapping[str, Any],
    flags: set[str],
    wrapped: Mapping[str, str] | None = None,
) -> _CallRefusal | None:
    """Run the existing NumPy term interpreter on private written buffers.

    Counted in :data:`_VALUE_CHECKS`: a call whose walk ran this is not
    remembered as refusing nothing (:func:`refuse_where_native_does_cached`).

    A shape proof cannot see a row length that the code reads, the contents
    of a masked store, or a value produced by an earlier program call. Walking
    the source schedule keeps those reads, writes and checkpoint failures in
    their native order. Successful calls still execute their compiled schedule.

    ``wrapped`` names the statements whose guard numpy may compute otherwise
    than isl counts it at these sizes (:func:`_wrapped_guards`), each with
    why. Those are walked over their loops, not over the points isl leaves,
    with the guard computed natively, as the body runs: a point where it holds
    natively and isl's count leaves out runs the statement here, so that an
    access it makes out of bounds is raised as natively, and where it runs
    without one the call is refused in words (:class:`WrappedCondition`),
    since the compiled kernel would not run it there. Where the guard fails
    natively inside isl's points the compiled kernel's predicate, computed in
    numpy's types, skips it too.
    """
    _VALUE_CHECKS[0] += 1
    from dataclasses import replace

    from loopty.executor import _copy
    from loopty.interpret import CheckFailed, _enumerate, _fix_param, _Run
    from loopty.lower import guarded_on_its_loops

    wrapped = dict(wrapped or {})
    exact = {
        stmt.id: stmt
        for stmt in (*term.stmts, *term.evaluations)
        if stmt.id in wrapped and stmt.loop_domain is not None
    }
    # The kernel runs these over their loops too, the guard a predicate in
    # numpy's types: it leaves out no instance the body runs. A discarded
    # condition writes nothing, and only what it raises natively counts.
    scalars = [name for name, typ in term.params if not isinstance(typ, ArrType)]
    statements = {stmt.id for stmt in term.stmts}
    on_loops = {
        name for name, stmt in exact.items()
        if name not in statements or guarded_on_its_loops(stmt, scalars)
    }
    walked = term
    if exact:
        walked = replace(
            term,
            stmts=tuple(
                replace(stmt, domain=stmt.loop_domain) if stmt.id in exact else stmt
                for stmt in term.stmts
            ),
            evaluations=tuple(
                replace(stmt, domain=stmt.loop_domain) if stmt.id in exact else stmt
                for stmt in term.evaluations
            ),
        )
    outside: dict[tuple[str, tuple], set[tuple[int, ...]] | None] = {}

    class ConversionCheck(_Run):
        def left_out(self, member: Any, point: Mapping[str, Any]) -> bool:
            """Whether isl's count leaves out the instance at ``point``.

            Where a parameter of the statement's domain has no value here,
            every instance may be, which refuses wherever the guard holds.
            """
            stmt = exact[member.stmt.id]
            if stmt.id in on_loops:
                return False
            read = tuple(sorted(member.read.items()))
            key = (stmt.id, read)
            if key not in outside:
                known = {**self._known(), **member.read}
                sets = []
                for domain in (stmt.loop_domain, stmt.domain):
                    for name in domain.get_var_names(isl.dim_type.param):
                        if name not in known:
                            break
                        domain = _fix_param(domain, name, known[name])
                    else:
                        sets.append(domain)
                        continue
                    break
                if len(sets) == 2:
                    rest = sets[0].subtract(sets[1])
                    outside[key] = set(
                        _enumerate(rest, range(rest.dim(isl.dim_type.set)))
                    )
                else:
                    outside[key] = None
            found = outside[key]
            if found is None:
                return True
            return tuple(int(point[name]) for name in stmt.inames) in found

        def has_point(self, member: Any) -> bool:
            """Whether ``member`` has an instance where the walk is now."""
            if member.points is not None:
                return bool(member.points)
            self.read_bounds(member, len(member.stmt.inames))
            return not member.pending and not member.space.is_empty()

        def instance(self, member: Any) -> None:
            stmt = member.stmt
            if stmt.id in exact and self.has_point(member):
                point = {**member.read, **member.env}
                if self.left_out(member, point) and self.holds(member, point):
                    # Natively the body runs this instance; compiled, isl's
                    # count leaves it out.
                    self.checked(member)
                    where = ", ".join(
                        f"{name} = {point[name]}" for name in stmt.inames
                    )
                    refusal = WrappedCondition(
                        f"the compiled run of {term.name} refuses this call: "
                        f"{_said(term, stmt.id)} runs natively at {where}, "
                        "where isl's exact count of its condition leaves it "
                        "out, so the compiled kernel would not run it there. "
                        f"{_capital(wrapped[stmt.id])}"
                    )
                    refusal.statement = stmt.id
                    refusal.checks = _checks_before(stmt, flags)
                    raise refusal
            self.checked(member)

        def holds(self, member: Any, point: Mapping[str, Any]) -> bool:
            """Whether the guard of ``member`` holds natively at ``point``."""
            guard = member.stmt.guard
            if guard is None:
                return True
            try:
                return self.truth(guard, point)
            except IndexError as error:
                raise IndexError(
                    f"{term.name}, {_said(term, member.stmt.id)}: {error}"
                ) from error

        def checked(self, member: Any) -> None:
            try:
                super().instance(member)
            except IndexError as error:
                raise IndexError(
                    f"{term.name}, {_said(term, member.stmt.id)}: {error}"
                ) from error
            except OverflowError as error:
                stmt = member.stmt
                point = ", ".join(
                    f"{name} = {member.env[name]}" for name in stmt.inames
                )
                refusal = RefusedNatively(
                    f"the compiled run of {term.name} refuses the conversion at "
                    f"{stmt.where}{' (' + point + ')' if point else ''}: {error}"
                )
                refusal.statement = stmt.id
                refusal.checks = _checks_before(stmt, flags)
                raise refusal from error

    written = {stmt.assignee.array for stmt in term.stmts}
    copies = {
        name: _copy(value) if name in written else value
        for name, value in supplied.items()
    }
    try:
        ConversionCheck(walked, copies).run(limit=None)
    except IndexError:
        # The access failed before a compiled buffer was touched. Expose
        # precisely the preceding writes, as the native call does.
        from loopty.arr import Arr

        for name in written.intersection(supplied):
            original, checked = supplied[name], copies[name]
            if isinstance(original, Arr):
                original.numpy()[...] = checked.numpy()
            else:
                original[...] = checked
        raise
    except (RefusedNatively, WrappedCondition) as refusal:
        if refusal.checks or _has_earlier_call(term, refusal.statement):
            return refusal
        raise
    except CheckFailed:
        # The compiled program runs until this checkpoint and reports it.
        pass
    return None


def _has_earlier_call(term: Term, statement: str) -> bool:
    """Whether the program entered a previous call before this statement."""
    scope = next((s for s in term.scopes if statement in s.statements), None)
    return scope is not None and term.stmts[0].id not in scope.statements


def _checks_before(stmt: Stmt, flags: set[str]) -> frozenset[str]:
    """The flags of a program's checked points ``stmt`` runs only after."""
    if not flags or stmt.guard is None:
        return frozenset()
    out: set[str] = set()
    for node in walk(stmt.guard):
        if isinstance(node, Access) and node.array in flags:
            out.add(node.array)
        elif (
            isinstance(node, prim.Subscript)
            and isinstance(node.aggregate, prim.Variable)
            and node.aggregate.name in flags
        ):
            out.add(node.aggregate.name)
    return frozenset(out)


def _operations(
    expr: Any,
    term: Term,
    stmt: Stmt,
    promotion: Any,
    loops: isl.Set,
    sizes: Mapping[str, int],
    *,
    index_value: bool = True,
    needs_values: set[str],
) -> None:
    """:func:`refuse_where_native_does` of the operations in ``expr``."""
    units: list[tuple[Probe, ...]] = []
    _operation_units(
        expr, term, stmt, promotion, loops, index_value=index_value, into=units
    )
    _ask(units, stmt, sizes, needs_values)


def _operation_units(
    expr: Any,
    term: Term,
    stmt: Stmt,
    promotion: Any,
    loops: isl.Set,
    *,
    index_value: bool = True,
    into: list[tuple[Probe, ...]],
) -> None:
    """The probes of the operations in ``expr``, a unit per operation, into ``into``.

    The walk of :func:`refuse_where_native_does` without the sizes: each
    operation's questions (:func:`_operation_probes`), then its operands',
    in the order the walk asks them.
    """
    from lanky.terms import init_args

    def visit(node: Any, points: isl.Set = loops, *, value: bool = index_value) -> None:
        _operation_units(
            node, term, stmt, promotion, points, index_value=value, into=into
        )

    if expr is None:
        return
    if isinstance(expr, Reduction):
        inner = _summed_points(expr, stmt)
        visit(expr.body, inner)
        return
    if isinstance(expr, Access):
        visit(expr.indices, value=False)
        return
    if isinstance(expr, prim.Subscript):
        visit(expr.index, value=False)
        return
    if isinstance(expr, prim.If):
        visit(expr.condition)
        from loopty.trace import _unstated, constraints_of

        constraints = constraints_of(expr.condition)
        if constraints and not _unstated(expr.condition):
            params = loops.get_var_names(isl.dim_type.param)
            dims = loops.get_var_names(isl.dim_type.set)
            try:
                selected = isl.Set(
                    f"[{', '.join(params)}] -> {{ [{', '.join(dims)}] : "
                    f"{' and '.join(constraints)} }}"
                )
            except isl.Error:
                # A condition can name a scalar absent from this loop domain.
                selected = None
            if selected is not None:
                visit(expr.then, loops & selected)
                visit(expr.else_, loops - selected)
                return
        visit(expr.then)
        visit(expr.else_)
        return
    if isinstance(expr, tuple | list):
        for item in expr:
            visit(item)
        return
    if not isinstance(expr, prim.ExpressionNode):
        return
    if isinstance(expr, _CONVERTING):
        probes = _operation_probes(
            expr, term, stmt, promotion, loops, index_value=index_value
        )
        if probes:
            into.append(probes)
    for arg in init_args(expr):
        visit(arg)


def _summed_points(reduction: Reduction, stmt: Stmt) -> isl.Set:
    """The points at which the native run computes a sum's body.

    The sum's loops, narrowed by the generator's own ``if`` clause, which
    skips the body where it is false, and not by the statement's guard,
    which masks only the write: ``reduce_sum(a[j] + j for j in a.dom if j <
    100)`` computes ``a[j] + j`` for ``j < 100`` alone. The sum's
    ``loop_domain`` is narrowed by neither and its ``domain`` by both. Under a
    guard the clause cannot be told apart from the guard once both narrow the
    domain, and then the sum's ``domain`` is asked, a part of those points;
    the points the guard leaves out are left to the native refusal (#166).
    """
    if stmt.path or reduction.loop_domain is None:
        # A Python if skips the entire statement, including the creation and
        # evaluation of its generator. The reduction's domain includes both
        # that path and the generator's own clauses, even when they coincide.
        return reduction.domain
    if stmt.guard is None:
        # Nothing but the clause narrowed the domain.
        return reduction.domain
    try:
        loops = reduction.loop_domain
        names = loops.get_var_names(isl.dim_type.set)
        outer = stmt.domain.get_var_names(isl.dim_type.set)
        if names[: len(outer)] != outer:
            return reduction.domain
        guarded = stmt.domain.add_dims(isl.dim_type.set, len(names) - len(outer))
        for k in range(len(outer), len(names)):
            guarded = guarded.set_dim_name(isl.dim_type.set, k, names[k])
        guarded = check_names(guarded, f"the domain of {stmt.id} over its sum's loops")
        guarded, loops = isl.align_two(guarded, loops)
        narrowed, domain = isl.align_two(loops.intersect(guarded), reduction.domain)
        if narrowed.is_equal(domain):
            # The guard alone narrowed it: there is no clause.
            return reduction.loop_domain
    except isl.Error:
        pass
    return reduction.domain


def _operands(node: Any) -> tuple[Any, ...]:
    """The operands of an operation of :data:`_CONVERTING`, in numpy's order."""
    if isinstance(node, prim.Sum | prim.Product | prim.BitwiseXor):
        return tuple(node.children)
    if isinstance(node, prim.Power):
        return (node.base, node.exponent)
    if isinstance(node, prim.LeftShift | prim.RightShift):
        return (node.shiftee, node.shift)
    return (node.numerator, node.denominator)


def _operation(
    node: Any,
    term: Term,
    stmt: Stmt,
    promotion: Any,
    loops: isl.Set,
    sizes: Mapping[str, int],
    *,
    index_value: bool,
) -> None:
    """:func:`refuse_where_native_does` of one operation, operand by operand."""
    for probe in _operation_probes(
        node, term, stmt, promotion, loops, index_value=index_value
    ):
        probe(sizes)


def _operation_probes(
    node: Any,
    term: Term,
    stmt: Stmt,
    promotion: Any,
    loops: isl.Set,
    *,
    index_value: bool,
) -> tuple[Probe, ...]:
    """What the sizes decide of one operation, operand by operand, as probes.

    numpy computes a sum or a product of several from the left, so an
    operand after the first stands beside what the ones before it make, and
    the first beside the second. A difference subtracts the operand its last
    term negates (:func:`loopty.term.subtracted`). Loop arithmetic beside a
    narrow or unsigned integer is asked where it leaves that integer
    (:func:`_leaves_beside`), and loop arithmetic where its exact value leaves
    the compiled integer (:func:`_overflows`); the types, which decide
    whether either is asked, are the same at every size.
    """
    from functools import partial

    from loopty.promotion import _subtrahend

    probes: list[Probe] = []
    operands = _operands(node)
    steps = promotion.steps(node)
    accumulated = promotion.types(operands[0])[0]
    for position, operand in enumerate(operands[1:], start=1):
        native = promotion.types(operand)[0]
        pairs = [(operand, native, accumulated, operands[:position])]
        if position == 1:
            pairs.append((operands[0], accumulated, native, (operand,)))
        for value, value_native, beside, others in pairs:
            if value is operand and subtracted(node, position):
                inner = _subtrahend(value)
                if inner is not None:
                    value, value_native = inner, promotion.types(inner)[0]
            dtype = _narrow_integer(beside)
            if dtype is None or not _loop_arithmetic(value, value_native):
                continue
            probes.append(
                partial(_leaves_beside, node, value, dtype, loops, term, others, stmt)
            )
        if position - 1 < len(steps):
            accumulated = steps[position - 1].native
            if (
                isinstance(node, prim.Sum | prim.Product | prim.Power | prim.LeftShift)
                and _loop_arithmetic(node, accumulated)
            ):
                prefix = node
                if position < len(operands) - 1:
                    prefix = type(node)(operands[: position + 1])
                bits = 32 if index_value and promotion.index_sum(prefix) else 64
                probes.append(partial(_overflows, prefix, loops, bits, term, stmt))
    return tuple(probes)


def _leaves_beside(
    node: Any,
    value: Any,
    dtype: np.dtype,
    loops: isl.Set,
    term: Term,
    others: Sequence[Any],
    stmt: Stmt,
    sizes: Mapping[str, int],
) -> None:
    """Refuse loop arithmetic ``value`` beside a ``dtype`` where it leaves ``dtype``."""
    leaves = _leaves(value, dtype, loops, sizes, term, others, concrete=True)
    if leaves is None:
        return
    if _runtime_guard(stmt, dict(term.checks)):
        raise _NeedsValues
    raise RefusedNatively(_operation_message(node, value, dtype, leaves, stmt))


def _overflows(
    prefix: Any,
    loops: isl.Set,
    bits: int,
    term: Term,
    stmt: Stmt,
    sizes: Mapping[str, int],
) -> None:
    """Refuse loop arithmetic ``prefix`` where its value leaves a signed ``bits``.

    A ragged row's length the body reads as a value, ``2 * val.dom[r].size``
    (:attr:`loopty.term.Term.lengths_read`), is a parameter of the loops here
    as it is of the loop over the row, which no domain outside that loop
    names: so it ranges over the index type, as the loop's bound does
    (:func:`_integer_overflow`), rather than over values nothing bounds.
    """
    named = {node.name for node in walk(prefix) if isinstance(node, prim.Variable)}
    for name in sorted(named & term.lengths_read):
        if loops.find_dim_by_name(isl.dim_type.param, name) < 0:
            last = loops.dim(isl.dim_type.param)
            loops = loops.add_dims(isl.dim_type.param, 1)
            loops = loops.set_dim_name(isl.dim_type.param, last, name)
    witness = _integer_overflow(prefix, loops, sizes, bits=bits)
    if witness is None:
        return
    raise _CompiledIntegerOverflow(
        _overflow_message(term, stmt, prefix, bits, witness)
    )


def _overflow_message(
    term: Term, stmt: Stmt, prefix: Any, bits: int, witness: _Witness
) -> str:
    """Why the compiled run refuses exact loop arithmetic, and the fix."""
    fix = (
        "Convert one operand to np.int64 before a value sum, "
        "or keep a loop predicate's arithmetic inside int32"
        if bits == 32 else
        "Use the native run for exact integers, or convert an "
        "operand to a real before the operation if floating-point "
        "arithmetic is intended"
    )
    written = f"{_written(prefix)} at {stmt.where}"
    if not witness.unresolved and not witness.unbounded:
        return (
            f"the compiled run of {term.name} stops before it starts: "
            f"it cannot represent {written} as a signed {bits}-bit "
            f"integer ({witness.point}). Python computes this loop "
            f"arithmetic exactly. {fix}"
        )
    if witness.unbounded:
        why = witness.point
    else:
        spelled = dict(term.reflected)
        lengths = ", ".join(
            _shown(spelled[name]) if name in spelled else name
            for name in witness.unresolved
        )
        why = (
            f"{witness.point}, a point the loops reach for some value of "
            f"{lengths}, which the call's sizes do not fix"
        )
    return (
        f"the compiled run of {term.name} stops before it starts: "
        f"it cannot show that {written} fits a signed {bits}-bit "
        f"integer ({why}). Python computes this loop arithmetic "
        "exactly, and the compiled kernel would compute it in C's type, "
        f"where it may wrap. {fix}"
    )


def _integer_span(
    expr: Any,
    variables: Mapping[str, tuple[int, int]],
    affines: Mapping[int, isl.PwAff] | None = None,
    region: isl.Set | None = None,
    leaves: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Enclose a Python integer expression using the ranges of its variables.

    ``leaves`` gives the range of a node by its ``id``, for the leaves no name
    stands for: an array's cell and a numpy integer literal
    (:func:`_span_fault`).
    """
    if leaves is not None and id(expr) in leaves:
        return leaves[id(expr)]
    if isinstance(expr, int):
        return expr, expr
    if isinstance(expr, prim.Variable):
        return variables.get(expr.name)
    if affines is not None and region is not None and id(expr) in affines:
        values = affines[id(expr)].intersect_domain(region)
        return values.min_val().to_python(), values.max_val().to_python()
    if isinstance(
        expr, prim.Comparison | prim.LogicalNot | prim.LogicalAnd | prim.LogicalOr
    ):
        # A truth value, which Python adds as 0 or 1.
        return 0, 1
    absolute = None
    if isinstance(expr, Abs):
        absolute = expr.operand
    elif (
        isinstance(expr, prim.Call)
        and isinstance(expr.function, prim.Variable)
        and expr.function.name == "abs"
        and len(expr.parameters) == 1
    ):
        absolute = expr.parameters[0]
    if absolute is not None:
        # Python's abs keeps a Python int one (loopty.promotion).
        inner = _integer_span(absolute, variables, affines, region, leaves)
        if inner is None:
            return None
        low, high = inner
        if low >= 0:
            return low, high
        if high <= 0:
            return -high, -low
        return 0, max(-low, high)
    smallest = isinstance(expr, prim.Min) or (
        isinstance(expr, Extremum) and expr.function == "min"
    )
    largest = isinstance(expr, prim.Max) or (
        isinstance(expr, Extremum) and expr.function == "max"
    )
    if smallest or largest or isinstance(expr, prim.If):
        # A conditional expression is either branch, whichever the
        # condition picks.
        if isinstance(expr, prim.If):
            parts = (expr.then, expr.else_)
        elif isinstance(expr, Extremum):
            parts = tuple(expr.arguments)
        else:
            parts = tuple(expr.children)
        spans = [
            _integer_span(part, variables, affines, region, leaves) for part in parts
        ]
        if not spans or any(span is None for span in spans):
            return None
        if smallest:
            return min(a for a, _ in spans), min(b for _, b in spans)
        if largest:
            return max(a for a, _ in spans), max(b for _, b in spans)
        return min(a for a, _ in spans), max(b for _, b in spans)
    if not isinstance(expr, _CONVERTING):
        return None
    operands = _operands(expr)
    current = _integer_span(operands[0], variables, affines, region, leaves)
    for operand in operands[1:]:
        right = _integer_span(operand, variables, affines, region, leaves)
        if current is None or right is None:
            return None
        low, high = current
        a, b = right
        if isinstance(expr, prim.Sum):
            current = low + a, high + b
        elif isinstance(expr, prim.Product):
            ends = (low * a, low * b, high * a, high * b)
            current = min(ends), max(ends)
        elif isinstance(expr, prim.Power | prim.LeftShift):
            if a < 0:
                return None
            # Beyond 64, only the sign, parity and whether |base| exceeds
            # one matter for leaving int64. Do not allocate a huge Python int
            # just to diagnose a loop-dependent exponent or shift.
            exponents = {min(x, 64 + x % 2) for x in (a, b)}
            if b > a:
                exponents.update(min(x, 64 + x % 2) for x in (a + 1, b - 1))
            bases = {low, high} | {x for x in (-1, 0, 1) if low <= x <= high}
            if isinstance(expr, prim.Power):
                ends = [x ** e for x in bases for e in exponents]
            else:
                ends = [x << e for x in bases for e in exponents]
            current = min(ends), max(ends)
        elif isinstance(expr, prim.FloorDiv):
            divisors = {a, b} | {x for x in (-1, 1) if a <= x <= b}
            divisors.discard(0)
            if not divisors:
                return None
            ends = [x // d for x in (low, high) for d in divisors]
            current = min(ends), max(ends)
        elif isinstance(expr, prim.Remainder):
            if a == b and low == high and a != 0:
                current = low % a, low % a
            else:
                current = min(a + 1, 0), max(b - 1, 0)
        elif isinstance(expr, prim.RightShift) and a >= 0:
            ends = [x >> min(e, 64) for x in (low, high) for e in (a, b)]
            current = min(ends), max(ends)
        elif isinstance(expr, prim.BitwiseXor):
            if low == high and a == b:
                current = low ^ a, low ^ a
            else:
                bits = max(abs(x).bit_length() for x in (low, high, a, b))
                current = (-(1 << bits) if low < 0 or a < 0 else 0, (1 << bits) - 1)
        else:
            return None
    return current


class _Witness(NamedTuple):
    """Where :func:`_integer_overflow` finds loop arithmetic leaving its range.

    ``point`` says where, as ``outside int64 at i = 6209``. ``unresolved``
    names the parameters of the loops no size of the call fixes (a ragged
    row's length), over every value of which the point was looked for, and
    ``unbounded`` says that no bound of the value is known at all; either
    makes the witness one the loops may reach rather than one they reach.
    """

    point: str
    unresolved: tuple[str, ...] = ()
    unbounded: bool = False


def _integer_overflow(
    expr: Any, loops: isl.Set, sizes: Mapping[str, int], *, bits: int = 64
) -> _Witness | None:
    """Find a point where exact index arithmetic may leave its compiled range.

    Most expressions fit even over the whole index type. For the rest,
    intersect with the actual loop domain, using interval bounds to discard
    whole regions at once. Splitting a possibly overflowing box until its
    coordinates are fixed prevents spurious reports from correlated inames.

    ``None`` only where the value is shown to fit. A parameter of the loops
    that no size fixes, the length of a ragged row, ranges over the index
    type, as the compiled loop's own counter does, and an expression whose
    value has no known bound is a witness: unknown is never taken to fit.
    """
    names = {node.name for node in walk(expr) if isinstance(node, prim.Variable)}
    index_limits = -(2**31), 2**31 - 1
    unresolved = tuple(
        name for name in loops.get_var_names(isl.dim_type.param) if name not in sizes
    )
    for name in unresolved:
        # A parameter no size fixes, the length of a ragged row or the binder
        # of an enclosing sum, is a value of the index type in the compiled
        # code, like the counter of a loop: a dimension of the points, over
        # every value of it, which keeps how it bounds the others.
        k = loops.find_dim_by_name(isl.dim_type.param, name)
        loops = loops.lower_bound_val(isl.dim_type.param, k, index_limits[0])
        loops = loops.upper_bound_val(isl.dim_type.param, k, index_limits[1])
        last = loops.dim(isl.dim_type.set)
        loops = loops.move_dims(isl.dim_type.set, last, isl.dim_type.param, k, 1)
        loops = loops.set_dim_name(isl.dim_type.set, last, name)
    dims = loops.get_var_names(isl.dim_type.set)
    params = loops.get_var_names(isl.dim_type.param)
    fixed = {name: (int(value), int(value)) for name, value in sizes.items()}
    positions = [i for i, name in enumerate(dims) if name in names]
    full = {**fixed, **{dims[i]: index_limits for i in positions}}

    from loopty import flow

    affines: dict[int, isl.PwAff] = {}
    limit = 1 << (bits - 1)

    def span(
        ranges: Mapping[str, tuple[int, int]], region: isl.Set | None
    ) -> tuple[int, int] | None:
        return _integer_span(expr, ranges, affines, region)

    def fits(found: tuple[int, int] | None) -> bool:
        return found is not None and -limit <= found[0] and found[1] < limit

    if fits(span(full, None)):
        return None
    for k, name in enumerate(params):
        loops = loops.fix_val(isl.dim_type.param, k, int(sizes[name]))
    if unresolved:
        # The compiled loop counters are of the index type, as in ``full``.
        for k in positions:
            loops = loops.lower_bound_val(isl.dim_type.set, k, index_limits[0])
            loops = loops.upper_bound_val(isl.dim_type.set, k, index_limits[1])
    # Correlated variables can give much sharper bounds than their individual
    # ranges. In a diagonal domain i-j may be identically zero.
    known = {name: str(value) for name, value in sizes.items() if name not in dims}
    space = f"[{', '.join(params)}] -> {{ [{', '.join(dims)}] -> "
    for node in walk(expr):
        if isinstance(node, prim.Sum | prim.Product | prim.FloorDiv | prim.Remainder):
            try:
                reading = flow.expr_text(node, known)
                affines[id(node)] = isl.PwAff(space + f"[{reading}] }}")
            except (flow.NonAffine, isl.Error):
                pass
    pending = [loops]
    while pending:
        region = pending.pop()
        if region.is_empty():
            continue
        ranges = fixed.copy()
        widest = None
        width = 0
        for k in positions:
            low = region.dim_min_val(k).to_python()
            high = region.dim_max_val(k).to_python()
            ranges[dims[k]] = low, high
            if high - low > width:
                width, widest = high - low, k
        found = span(ranges, region)
        if fits(found):
            continue
        coords = ", ".join(f"{dims[k]} = {ranges[dims[k]][0]}" for k in positions)
        if found is None:
            # No bound is known; splitting the region would not find one.
            return _Witness(
                "no bound of its value over the loops is known",
                unresolved, unbounded=True,
            )
        if widest is None:
            point = f"outside int{bits} at {coords}" if coords else f"outside int{bits}"
            return _Witness(point, unresolved)
        low, high = ranges[dims[widest]]
        mid = (low + high) // 2
        pending.append(region.lower_bound_val(isl.dim_type.set, widest, mid + 1))
        pending.append(region.upper_bound_val(isl.dim_type.set, widest, mid))
    return None


def _runtime_guard(stmt: Stmt, flags: Collection[str]) -> bool:
    """Whether actual values beyond a program's checkpoint flags mask the store."""
    if not stmt.unnarrowed:
        return False
    from lanky.terms import Comparison, Subscript, Var, render

    checks = {render(Comparison(Subscript(Var(flag), 0), "==", 0)) for flag in flags}
    return any(conjunct not in checks for conjunct, _why in stmt.unnarrowed)


def _store(
    term: Term,
    stmt: Stmt,
    promotion: Any,
    sizes: Mapping[str, int],
    flags: Collection[str] = (),
    supplied: Mapping[str, Any] | None = None,
) -> None:
    """:func:`refuse_where_native_does` of the store a statement makes.

    A guard isl does not read leaves points in the statement's domain at
    which nothing is stored, and the store is not asked about; but for the
    flags of a program's checked points (``flags``), which say whether the
    statement runs at all, and are asked after the run
    (:attr:`RefusedNatively.checks`).
    """
    probe = _store_probe(term, stmt, promotion, flags)
    if probe is not None:
        probe(sizes, supplied)


def _store_probe(
    term: Term, stmt: Stmt, promotion: Any, flags: Collection[str] = ()
) -> Probe | None:
    """What the sizes and the values decide of a statement's store, or ``None``.

    The probe takes the sizes and the arguments (``None`` for a call read
    for its sizes alone); see :func:`_store`.
    """
    from functools import partial

    from loopty.contract import native_storage

    typ = dict(term.params).get(stmt.assignee.array)
    if typ is None:
        typ = dict(term.temporaries).get(stmt.assignee.array)
    if not isinstance(typ, ArrType):
        return None
    stored = native_storage(typ.dtype)
    if stored is None or stored.kind not in "iu":
        return None
    dtype = _narrow_integer((stored.type(0),))
    value = stmt.expr
    native = promotion.types(value)[0]
    if native and stored.kind == "i" and any(
        isinstance(sample, np.integer)
        and not np.can_cast(sample.dtype, stored, casting="safe")
        for sample in native
    ):
        return partial(_stored_read_fits, term, value, stored)
    # A literal under a guard, which the trace leaves to the call's sizes: the
    # guard masks the store, and numpy converts only what is stored.
    literal = isinstance(value, int) and not isinstance(value, bool)
    if dtype is None or not (
        literal or _loop_arithmetic(value, native)
    ):
        return None
    return partial(_stored_leaves, term, stmt, value, dtype, flags)


def _stored_read_fits(
    term: Term,
    value: Any,
    stored: np.dtype,
    sizes: Mapping[str, int],
    supplied: Mapping[str, Any] | None,
) -> None:
    """Leave to the values a read copied into a narrower signed array (``_store``)."""
    if not _read_fits(term, value, stored, supplied or {}):
        raise _NeedsValues


def _stored_leaves(
    term: Term,
    stmt: Stmt,
    value: Any,
    dtype: np.dtype,
    flags: Collection[str],
    sizes: Mapping[str, int],
    supplied: Mapping[str, Any] | None,
) -> None:
    """Refuse the store of loop arithmetic where it leaves ``dtype`` (``_store``)."""
    leaves = _leaves(value, dtype, stmt.domain, sizes, term, (), concrete=True)
    if leaves is None:
        return
    if _runtime_guard(stmt, flags):
        raise _NeedsValues
    raise RefusedNatively(
        f"the compiled run of {term.name} stops before it starts: the store of "
        f"{_shown(value)} into {stmt.assignee.array} at {stmt.where} stores a "
        f"Python int into an array of {dtype}, which does not hold it, "
        f"{leaves}. numpy refuses it there ('Python integer out of bounds for "
        f"{dtype}'), so the native run stops there, and the compiled kernel "
        "would convert it as C does and store a value where the native one "
        f"has none. Give {stmt.assignee.array} a type that holds it, as an "
        f"array of Int, or keep the value inside {dtype}"
    )


def _read_fits(
    term: Term, value: Any, stored: np.dtype, supplied: Mapping[str, Any]
) -> bool:
    """Fast path for a read-only integer array copied into a signed dtype."""
    if isinstance(value, prim.Product) and len(value.children) == 2:
        left, right = value.children
        if isinstance(right, int) and right == 1:
            value = left
        elif isinstance(left, int) and left == 1:
            value = right
    if isinstance(value, Access):
        name = value.array
    elif (
        isinstance(value, prim.Subscript) and isinstance(value.aggregate, prim.Variable)
    ):
        name = value.aggregate.name
    else:
        return False
    if any(stmt.assignee.array == name for stmt in term.stmts) or name not in supplied:
        return False
    source = supplied[name]
    array = source.numpy() if hasattr(source, "numpy") else np.asarray(source)
    info = np.iinfo(stored)
    return not array.size or (
        int(array.min()) >= int(info.min) and int(array.max()) <= int(info.max)
    )


def _check_domain_rows(term: Term, call: Any, sizes: Mapping[str, int]) -> None:
    """Check row selection itself, even when the callee never reads the row."""
    for probe in _domain_row_probes(term, call):
        probe(sizes)


def _domain_row_probes(term: Term, call: Any) -> tuple[Probe, ...]:
    """The rows ``call`` is passed that may leave their arrays, as probes.

    Each is the points the row reaches outside the array, over the size
    parameters; the probe fixes the sizes and asks whether one is left.
    """
    from functools import partial

    from loopty.flow import access_relation

    probes: list[Probe] = []
    types = dict(term.params)
    types.update(term.temporaries)
    for arg in call.arguments:
        if arg.kind != "row":
            continue
        typ = types.get(arg.array)
        if not isinstance(typ, ArrType) or typ.domain is None:
            continue
        valid = typ.domain.leading(len(arg.prefix)).isl_set()
        for points in call.paths or (call.domain,):
            reached = access_relation(call.inames, points, arg.prefix).range()
            probes.append(
                partial(_row_outside, term, call, arg, reached.subtract(valid))
            )
    return tuple(probes)


def _row_outside(
    term: Term, call: Any, arg: Any, outside: isl.Set, sizes: Mapping[str, int]
) -> None:
    """Refuse a row of a call that reaches ``outside`` its array at ``sizes``."""
    for k, name in enumerate(outside.get_var_names(isl.dim_type.param)):
        if name in sizes:
            outside = outside.fix_val(isl.dim_type.param, k, int(sizes[name]))
    if not outside.is_empty():
        raise IndexError(
            f"{term.name} cannot establish that {arg.spelled}, the row "
            f"passed to {call.callee} at {call.where}, is a row of "
            f"{arg.array} at these sizes. Iterate these axes of "
            f"{arg.array}.dom or guard the call with their constraints"
        )


def _converted(
    term: Term, call: Any, promotion: Any, sizes: Mapping[str, int]
) -> None:
    """:func:`refuse_where_native_does` of the scalars a call converts.

    Natively a kernel called in a loop converts each scalar it is given into
    the numpy type its sort is stored in, and numpy refuses a Python int that
    type does not hold: ``i - 1`` for an ``np.uint32`` parameter at ``i = 0``,
    ``i + 120`` for an ``np.int8`` one from ``i = 8``. The compiled kernel
    converts it as C does, and wraps round (:mod:`loopty.calls`, #232). The
    points are the call's, narrowed by the guards around it, under which the
    native run makes no call, and those of each of its paths where they do
    not join into one (:attr:`loopty.term.Call.paths`); a call under a guard
    isl does not read is left to the native refusal, as a store is.
    """
    for probe in _converted_probes(term, call, promotion):
        probe(sizes)


def _converted_probes(term: Term, call: Any, promotion: Any) -> tuple[Probe, ...]:
    """The scalars ``call`` converts that its sizes decide, as probes."""
    from functools import partial

    from loopty.contract import native_storage

    if call.unknown or call.unnarrowed:
        return ()
    probes: list[Probe] = []
    for argument in call.arguments:
        if argument.kind != "scalar":
            continue
        stored = native_storage(argument.sort)
        if stored is None or stored.kind not in "iu":
            continue
        dtype = _narrow_integer((stored.type(0),))
        value = argument.value
        if dtype is None or not _loop_arithmetic(value, promotion.types(value)[0]):
            continue
        probes.append(partial(_converted_leaves, term, call, argument, dtype))
    return tuple(probes)


def _converted_leaves(
    term: Term, call: Any, argument: Any, dtype: np.dtype, sizes: Mapping[str, int]
) -> None:
    """Refuse a scalar ``call`` converts where it leaves ``dtype``."""
    value = argument.value
    leaves = next(
        (
            found
            for points in call.paths or (call.domain,)
            if (found := _leaves(value, dtype, points, sizes, term, ()))
            is not None
        ),
        None,
    )
    if leaves is None:
        return
    raise RefusedNatively(
        f"the compiled run of {term.name} stops before it starts: the call "
        f"of {call.callee} at {call.where} passes {_shown(value)}, a Python "
        f"int, for its {argument.param}, which it declares {dtype}, and a "
        f"{dtype} does not hold it, {leaves}. Natively the contract of "
        f"{call.callee} converts it into a {dtype}, which numpy refuses there "
        f"('Python integer out of bounds for {dtype}'), so the native run "
        "stops there, and the compiled kernel would convert it as C does and "
        f"wrap round. Keep the value inside {dtype}, or declare "
        f"{argument.param} Int"
    )


def _narrow_integer(native: Any) -> np.dtype | None:
    """The dtype of a native type that is one numpy integer narrower than 64
    bits, or an unsigned one, of any width: what loop arithmetic can leave."""
    dtype = None
    for sample in native or ():
        if not isinstance(sample, np.integer):
            return None
        if dtype is not None and sample.dtype != dtype:
            return None
        dtype = sample.dtype
    if dtype is None or (dtype.itemsize == 8 and dtype.kind == "i"):
        return None
    return dtype


def _loop_arithmetic(expr: Any, native: Any) -> bool:
    """Whether ``expr`` is arithmetic of loop variables and sizes.

    A Python int natively, and no literal: the trace refuses a literal a
    numpy integer does not hold, at every point (#141).
    """
    from loopty.promotion import _weak_integers

    if isinstance(expr, bool | int | np.generic):
        return False
    return bool(native) and _weak_integers(native)


def _leaves(
    expr: Any,
    dtype: np.dtype,
    loops: isl.Set,
    sizes: Mapping[str, int],
    term: Term,
    others: Sequence[Any],
    *,
    concrete: bool = False,
) -> str | None:
    """Where the loop arithmetic ``expr`` leaves ``dtype``, at the call's sizes.

    ``loops`` with its parameters fixed to ``sizes``, less the points where a
    read in ``others`` is out of bounds, and the least point there at which
    the value of ``expr`` is outside ``dtype``, as ``-3 at i = 0``. ``None``
    where there is none, and where isl cannot say: ``expr`` is not
    quasi-affine, or a parameter of the loops or of ``expr`` is no size the
    call fixes.
    """
    from lanky.terms import evaluate

    from loopty import flow
    from loopty.trace import accesses_in

    info = np.iinfo(dtype)
    try:
        text = flow.expr_text(expr, None, None)
        condition = f"{text} < {int(info.min)} or {text} > {int(info.max)}"
    except (flow.NonAffine, TypeError, ValueError):
        # i*i fits precisely when |i| <= floor(sqrt(max)). This gives isl an
        # affine query even for a billion-point loop, without walking it.
        if (
            isinstance(expr, prim.Product) and len(expr.children) == 2
            and all(isinstance(c, prim.Variable) for c in expr.children)
            and expr.children[0].name == expr.children[1].name
        ):
            text = expr.children[0].name
            limit = math.isqrt(int(info.max))
            condition = f"{text} < {-limit} or {text} > {limit}"
        elif concrete:
            raise _NeedsValues from None
        else:
            return None
    dims = list(loops.get_var_names(isl.dim_type.set))
    named = flow.free_names(text)
    params = sorted((named | set(loops.get_var_names(isl.dim_type.param))) - set(dims))
    if any(name not in sizes for name in params):
        if concrete:
            raise _NeedsValues
        return None
    fixed = " and ".join(f"{name} = {sizes[name]}" for name in params) or "true"
    try:
        # A size the text reads is a parameter, which a loop of its name
        # would take for itself (loopty.names).
        outside = check_names(
            isl.Set(
                f"[{', '.join(params)}] -> {{ [{', '.join(dims)}] : "
                f"({condition}) "
                f"and {fixed} }}"
            ),
            f"the points where {text} leaves {dtype}",
            meant=named & set(sizes),
        )
        loops = loops.align_params(outside.get_space().params())
        outside = outside.align_params(loops.get_space().params()).intersect(loops)
        types = dict(term.params)
        for access in accesses_in(tuple(others)):
            arrtype = types.get(access.array)
            if not isinstance(arrtype, ArrType):
                continue
            relation = flow.access_relation(dims, outside, access.indices)
            cells = flow.cell_set(arrtype, access.indices, reflections=term.reflections)
            cells = cells.align_params(relation.get_space().params())
            relation = relation.align_params(cells.get_space().params())
            inside = relation.intersect_range(cells).domain()
            outside, inside = isl.align_two(outside, inside)
            outside = outside.intersect(inside)
        if outside.is_empty():
            return None
        point = outside.lexmin().sample_point()
        values = {
            name: int(point.get_coordinate_val(isl.dim_type.set, k).to_python())
            for k, name in enumerate(dims)
        }
    except NamingError:
        raise
    except (isl.Error, flow.NonAffine, ValueError):
        if concrete:
            raise _NeedsValues from None
        return None
    values.update({name: sizes[name] for name in params})
    try:
        value = str(evaluate(expr, values))
    except Exception:  # noqa: BLE001 - the point says where without it
        value = "a value outside it"
    at = ", ".join(f"{name} = {values[name]}" for name in dims)
    return f"{value} at {at}" if at else value


def _operation_message(
    node: Any, value: Any, dtype: np.dtype, leaves: str, stmt: Stmt
) -> str:
    """Why the compiled run refuses loop arithmetic beside ``dtype``, and the fix."""
    shown = _shown(value)
    bracketed = shown if isinstance(value, prim.Variable) else f"({shown})"
    article = "an" if dtype.name.startswith("int") else "a"
    double = " (in double beside a uint64)" if dtype == np.uint64 else ""
    return (
        f"the compiled run stops before it starts: {_written(node)} at "
        f"{stmt.where} computes the loop arithmetic {shown} with {article} "
        f"{dtype} value, whose type does not hold it, {leaves}. numpy refuses "
        f"it there ('Python integer out of bounds for {dtype}', NEP 50), so "
        "the native run stops there, and the compiled kernel would compute a "
        "value in C's type where the native one has none. Compute it in int64, "
        f"'{bracketed} * np.int64(1)', with which numpy computes in a type that "
        f"holds both{double}, as the compiled run does too, or keep it inside "
        f"{dtype}"
    )


def _shown(value: Any) -> str:
    """A term as the trace's messages print it."""
    from loopty.trace import _shown as shown

    return shown(value)


def _written(value: Any) -> str:
    """A sum as the body wrote it (:func:`loopty.trace._written`)."""
    from loopty.trace import _written as written

    return written(value)


# }}}
