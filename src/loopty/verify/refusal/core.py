"""Core refusal exceptions, diagnostic wording, constants, and backend bridges."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import islpy as isl
from loopy.diagnostic import LoopyIndexError

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    FLOORDIV_TYPES,
    LEFT_SHIFT_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    RIGHT_SHIFT_TYPES,
    VAR_TYPES,
)
from loopty.ir.names import NamingError
from loopty.ir.term import ArrType, Stmt, Term

if TYPE_CHECKING:
    from loopty.backends.lower import Lowering, LoweringError


def walk(expr: Any) -> Iterator[Any]:
    from loopty.backends.exprs import walk as _walk

    return _walk(expr)


#: How loopy's bounds check names the instruction it refuses an access of.
_INSTRUCTION = re.compile(r"in instruction '([^']+)'")


class GuardNotRead(LoopyIndexError):
    """loopy's bounds check refused an access under a guard it does not read."""


@contextmanager
def naming_the_fix(lowering: Lowering) -> Iterator[None]:
    """Run loopy on ``lowering``'s kernel, naming the fix where it refuses a guard."""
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
    from loopty.ir.handles import statement_names

    return statement_names(term)(stmt_id)


def _unread_guard(error: LoopyIndexError, lowering: Lowering) -> GuardNotRead | None:
    """:class:`GuardNotRead` for loopy's refusal where a guard explains it, or ``None``.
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
    """Guards over the loops under which every access loopy refused is in bounds."""
    from loopty.ir import flow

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
    """How the body reads each size that is an axis of an array parameter."""
    types = dict(term.params)
    order = [stmt.assignee.array, *(name for name, _ in term.params)]
    out: dict[str, str] = {}
    for array in order:
        typ = types.get(array)
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        for axis, (extent, ragged) in enumerate(zip(typ.axes, typ.ragged, strict=True)):
            if ragged or not isinstance(extent, VAR_TYPES) or extent.name in out:
                continue
            fiber = f"[{', '.join(['0'] * axis)}]" if axis else ""
            out[extent.name] = f"{array}.dom{fiber}.size"
    return out


def _guard_text(points: isl.Set, names: Mapping[str, str]) -> str | None:
    """``points`` as a Python guard, ``(i <= x.dom.size - 5) & (j >= 1)``, or ``None``.
    """
    from loopty.ir.flow import _constraint_text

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
    """A :class:`~loopty.backends.lower.LoweringError` for a function only a guard
    calls."""
    if len(error.args) != 1 or not isinstance(error.args[0], str):
        return None
    name = error.args[0]
    term = lowering.term

    def calls(expr: Any) -> bool:
        return expr is not None and any(
            isinstance(node, CALL_TYPES)
            and isinstance(node.function, VAR_TYPES)
            and node.function.name == name
            for node in walk(expr)
        )

    if any(calls(stmt.expr) for stmt in term.stmts):
        return None
    guarded = [stmt for stmt in term.stmts if calls(stmt.guard)]
    if not guarded:
        return None
    stmt = guarded[0]
    from loopty.backends.lower import LoweringError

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
    """The compiled run refused a call at a point where the native run is refused."""


class _CompiledIntegerOverflow(_CallRefusal):
    """Exact Python index arithmetic exceeds the compiled integer range."""


class _NeedsValues(Exception):
    """The concrete guard, row length or expression decides this conversion."""


class NeedsHostValues(Exception):
    """:func:`refuse_where_native_does` cannot answer from the sizes alone."""


#: The operations numpy converts a Python int beside a numpy integer for, into
#: the integer's type, refusing one it does not hold. A comparison compares
#: the two exactly, and ``/`` divides them in double.
_CONVERTING = (
    ADD_TYPES,
    PRODUCT_TYPES,
    FLOORDIV_TYPES,
    REMAINDER_TYPES,
    POWER_TYPES,
    BITWISE_XOR_TYPES,
    LEFT_SHIFT_TYPES,
    RIGHT_SHIFT_TYPES,
)


#: Calls the refusal walk found nothing to refuse in, by their key (:func:`call_key`),
#: with the term each key names kept alive so that its identity is not reused.
_NOT_REFUSED: dict[tuple, Term] = {}

#: How many times the walk has run the native interpreter on a call's values.
_VALUE_CHECKS = [0]

#: The largest integer array whose contents a key hashes; a call with a larger
#: one, or with one not stored contiguously, is walked every time.
_FINGERPRINT_LIMIT = 1 << 22


#: A question the walk asks of a call's sizes: it returns, or raises the
#: refusal (or :class:`_NeedsValues`) the walk raised there.
Probe = Any


def _executor_copy(value: Any) -> Any:
    """Lazy wrapper around :func:`loopty.backends.executor._copy`."""
    from loopty.backends.executor import _copy

    return _copy(value)


def _guarded_on_its_loops(stmt: Any, scalars: Any) -> bool:
    """Lazy wrapper around :func:`loopty.backends.lower.guarded_on_its_loops`."""
    from loopty.backends.lower import guarded_on_its_loops

    return guarded_on_its_loops(stmt, scalars)
