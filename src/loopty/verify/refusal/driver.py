"""Cached refusal driver, per-term Walk, and concrete value fallback checks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl
import numpy as np

from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.term import Access, ArrType, Stmt, Term

from .core import (
    _FINGERPRINT_LIMIT,
    NeedsHostValues,
    Probe,
    RefusedNatively,
    _CallRefusal,
    _executor_copy,
    _guarded_on_its_loops,
    _NeedsValues,
    _said,
    naming_the_fix,
    walk,
)
from .overflow import (
    _converted_probes,
    _domain_row_probes,
    _operation_units,
    _store_probe,
)
from .spans import (
    WrappedCondition,
    _capital,
    _check_access_values,
    _refuse_wrapping_clauses,
    _rounded_address,
    _wrapped_guards,
)

if TYPE_CHECKING:
    from loopty.backends.lower import Lowering


def _pkg() -> Any:
    import sys

    return sys.modules["loopty.verify.refusal"]


def _fingerprint(value: Any) -> Any:
    """What of an argument the walk can depend on, in a hashable form."""
    import hashlib

    from loopty.ir.arr import Arr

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
            cells = memoryview(value).cast("B") if value.size else b""
            digest = hashlib.blake2b(cells, digest_size=16)
            return ("ints", value.dtype.str, value.shape, digest.hexdigest())
        if value.dtype.kind in "fc":
            return ("floats", value.dtype.str, value.shape)
    return None


def call_key(term: Term, supplied: Mapping[str, Any]) -> tuple | None:
    """A key under which two calls of ``term`` are walked alike, or ``None``."""
    from loopty.ir.contract import resolve_sizes
    from loopty.ir.library import _VERSION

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
    """:func:`refuse_where_native_does`, remembered for a call it refused nothing in."""
    key = call_key(term, supplied)
    pkg = _pkg()
    not_refused = pkg._NOT_REFUSED
    value_checks = pkg._VALUE_CHECKS
    if key is not None and not_refused.get(key) is term:
        return None
    before = value_checks[0]
    refused = pkg.refuse_where_native_does(
        term, supplied, kernel=kernel, lowering=lowering
    )
    if refused is None and key is not None and value_checks[0] == before:
        if len(not_refused) >= 1024:
            not_refused.clear()
        not_refused[key] = term
    return refused


def refuse_where_native_does(
    term: Term,
    supplied: Mapping[str, Any],
    *,
    kernel: Any,
    lowering: Lowering,
    values: bool = True,
) -> _CallRefusal | None:
    """Refuse the compiled run of ``term`` on ``supplied`` where the native run is."""
    from loopty.ir.contract import resolve_sizes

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
                concrete = _pkg()._check_concrete_values(term, supplied, flags, wrapped)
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
                concrete = _pkg()._check_concrete_values(term, supplied, flags, wrapped)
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
            concrete = _pkg()._check_concrete_values(term, supplied, flags, wrapped)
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


class Walk:
    """:func:`refuse_where_native_does` of one term, all but its sizes done once."""

    def __init__(self, term: Term, version: int) -> None:
        from loopty.ir.promotion import Promotion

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
        """Find every statement's and every call's probes now, before a call asks."""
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
    """The :class:`Walk` of ``term``, found once and kept with the term."""
    from loopty.ir.library import _VERSION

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
    """Ask each operation's probes at ``sizes``, as :func:`_operations` asks them."""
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
    """Run the existing NumPy term interpreter on private written buffers."""
    _pkg()._VALUE_CHECKS[0] += 1
    from dataclasses import replace

    from loopty.ir.interpret import CheckFailed, _enumerate, _fix_param, _Run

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
        if name not in statements or _guarded_on_its_loops(stmt, scalars)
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
            """Whether isl's count leaves out the instance at ``point``."""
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
        name: _executor_copy(value) if name in written else value
        for name, value in supplied.items()
    }
    try:
        ConversionCheck(walked, copies).run(limit=None)
    except IndexError:
        # The access failed before a compiled buffer was touched. Expose
        # precisely the preceding writes, as the native call does.
        from loopty.ir.arr import Arr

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
            isinstance(node, SUBSCRIPT_TYPES)
            and isinstance(node.aggregate, VAR_TYPES)
            and node.aggregate.name in flags
        ):
            out.add(node.aggregate.name)
    return frozenset(out)
