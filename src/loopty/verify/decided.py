"""Claims, decided facts, and what a build rests on that nobody proved.

A :class:`Claim` is an obligation a typing rule generated. It has no status:
asking for one raises. A :class:`DecidedFact` is what an oracle, or the lack of
one, left of a claim. It is proved, refuted or undecided, and an undecided one
says why (:class:`Undecided`). :func:`loopty.verify.oracle.settle` turns the
first into the second, and code that gates something takes only the second
(:func:`require_decided`).

A build asks what it rests on with :func:`check_basis`. An undecided fact under it
is said once, as a warning (:class:`UndecidedFact`). In strict mode
(:func:`strict`, or ``LOOPTY_STRICT=1``) the build is refused instead. Either
way ``waive(name, reason=...)`` accepts one fact by its name.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import warnings
from collections.abc import Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lanky.ledger import Fact, Status

__all__ = [
    "ENV_STRICT",
    "ENV_STRICT_SOUNDNESS",
    "Basis",
    "Cause",
    "Claim",
    "DecidedFact",
    "Outcome",
    "Undecided",
    "UndecidedBuild",
    "UndecidedFact",
    "Waiver",
    "about_the_numbers",
    "basis_of",
    "check_basis",
    "known_facts",
    "refuse_refuted_basis",
    "refuse_refuted_waiver",
    "require_decided",
    "strict",
    "strict_mode",
    "waive",
]

#: Set to ``1`` to refuse a build that rests on an undecided fact.
ENV_STRICT = "LOOPTY_STRICT"
#: Alias for :data:`ENV_STRICT` controlling strict soundness mode.
ENV_STRICT_SOUNDNESS = "LOOPTY_STRICT_SOUNDNESS"

#: Where the provenance of an undecided fact keeps its :class:`Cause`.
CAUSE = "undecided_cause"


# {{{ a claim, and a decided fact


class Outcome(StrEnum):
    """What is known of a decided fact."""

    PROVED = "proved"
    REFUTED = "refuted"
    UNDECIDED = "undecided"


class Cause(StrEnum):
    """Why a fact is undecided."""

    TOO_HARD = "too hard"
    NOT_AFFINE = "not affine"
    TIME_LIMIT = "time limit"
    EXCEPTION = "an exception"
    NO_SOLVER = "no solver"
    #: Shown at some sizes or on some inputs only.
    TESTED = "tested only"
    #: The caller's word, or a check the compiled code makes when it runs.
    CHECKED_IN_USE = "checked when it runs"


_CAUSE_CODES: Mapping[Cause, str] = {
    Cause.TOO_HARD: "too_hard",
    Cause.NOT_AFFINE: "not_affine",
    Cause.TIME_LIMIT: "time_limit",
    Cause.EXCEPTION: "exception",
    Cause.NO_SOLVER: "no_solver",
    Cause.TESTED: "tested",
    Cause.CHECKED_IN_USE: "checked_in_use",
}


@dataclass(frozen=True)
class Undecided:
    """Why a fact is undecided: the cause, and the details in words."""

    cause: Cause
    detail: str = ""

    @property
    def code(self) -> str:
        """Canonical snake_case machine code for :attr:`cause`."""
        return _CAUSE_CODES[self.cause]

    @property
    def exception_type(self) -> str | None:
        """Exception class name when :attr:`cause` is :attr:`Cause.EXCEPTION`."""
        if self.cause is not Cause.EXCEPTION or not self.detail:
            return None
        head, sep, _rest = self.detail.partition(": ")
        if sep and head.isidentifier():
            return head
        return head if head.isidentifier() else None

    @property
    def exception_message(self) -> str | None:
        """Exception message when :attr:`cause` is :attr:`Cause.EXCEPTION`."""
        if self.cause is not Cause.EXCEPTION:
            return None
        head, sep, rest = self.detail.partition(": ")
        if sep and head.isidentifier():
            return rest
        return self.detail

    def __str__(self) -> str:
        return f"{self.cause}: {self.detail}" if self.detail else str(self.cause)


def cause_of(exc: BaseException) -> Cause:
    """The cause an exception met while stating or deciding a fact stands for."""
    from loopty.ir.flow import NonAffine
    from loopty.verify.isl_quota import IslQuotaExceeded, _is_quota_error

    if isinstance(exc, IslQuotaExceeded) or _is_quota_error(exc):
        return Cause.TIME_LIMIT
    if isinstance(exc, NonAffine):
        return Cause.NOT_AFFINE
    return Cause.EXCEPTION


def why_not(exc: BaseException) -> dict[str, str]:
    """What an undecided fact keeps of the exception that left it so."""
    return {
        CAUSE: cause_of(exc).value,
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "reason": f"{type(exc).__name__}: {exc}",
    }


@dataclass(frozen=True)
class Claim:
    """An obligation a typing rule generated, which nothing has decided yet."""

    #: The ledger row lanky's oracles take. What it says of its status is where
    #: a rule left it, and not a decision.
    row: Fact

    @property
    def id(self) -> str:
        return self.row.id

    @property
    def kind(self) -> str:
        return self.row.kind

    @property
    def statement(self) -> str:
        return self.row.statement

    @property
    def term(self) -> object | None:
        return self.row.term

    @property
    def provenance(self) -> dict:
        return self.row.provenance

    @property
    def where(self) -> str:
        return self.row.where

    @property
    def owner(self) -> str:
        return self.row.owner

    @property
    def rests_on(self) -> tuple[str, ...]:
        return self.row.rests_on

    if not TYPE_CHECKING:
        # A type checker reports the missing attribute. A TypeError rather than
        # an AttributeError, so that getattr(claim, "status", None) is not None.

        @property
        def status(self) -> Status:
            raise TypeError(
                f"{self.id} is a claim, which has no status until it is decided. "
                "Call decided_facts(term) for the decided facts of a term, or "
                "settle(claim) for one of them"
            )


class DecidedFact(Fact):
    """A ledger row an oracle was asked about: proved, refuted or undecided."""

    @property
    def outcome(self) -> Outcome:
        """Proved, refuted or undecided."""
        if self.status is Status.REFUTED:
            return Outcome.REFUTED
        if self.status in (Status.DECIDED, Status.PROVED, Status.CERTIFIED):
            return Outcome.PROVED
        return Outcome.UNDECIDED

    @property
    def undecided(self) -> Undecided | None:
        """Why the fact is undecided, or ``None`` where it is proved or refuted."""
        if self.outcome is not Outcome.UNDECIDED:
            return None
        said = self.provenance
        detail = str(said.get("reason") or said.get("detail") or "")
        if self.status is Status.TESTED:
            return Undecided(Cause.TESTED, str(said.get("detail") or detail))
        if (
            self.kind == "assumption"
            or self.status is getattr(Status, "CHECKED", None)
            or said.get("runtime_check") is True
            or said.get("checked")
        ):
            return Undecided(Cause.CHECKED_IN_USE, detail)
        if CAUSE in said:
            return Undecided(Cause(said[CAUSE]), detail)
        if self.term is not None:
            return Undecided(Cause.NO_SOLVER, detail or "isl is not asked this")
        return Undecided(Cause.TOO_HARD, detail)


def as_decided(fact: Fact) -> DecidedFact:
    """``fact`` as a decided fact. Only :func:`settle` may say so."""
    if isinstance(fact, Claim):
        raise TypeError(
            f"{fact.id} is a Claim, which cannot be coerced to DecidedFact without "
            "deciding it. Call settle(claim) or decided_facts(term)"
        )
    if isinstance(fact, DecidedFact):
        return fact
    return DecidedFact(
        id=fact.id,
        kind=fact.kind,
        statement=fact.statement,
        term=fact.term,
        status=fact.status,
        decided_by=fact.decided_by,
        provenance=fact.provenance,
        where=fact.where,
        owner=fact.owner,
        rests_on=fact.rests_on,
        opaque_premises=fact.opaque_premises,
    )


def require_decided(facts: Iterable[DecidedFact]) -> list[DecidedFact]:
    """``facts``, each checked to be decided; a claim is a ``TypeError``."""
    out = list(facts)
    for fact in out:
        if not isinstance(fact, DecidedFact):
            name = getattr(fact, "id", None) or repr(fact)
            raise TypeError(
                f"{name} is a {type(fact).__name__}, and a DecidedFact is needed "
                "here: it has no status until it is decided. Call "
                "decided_facts(term), or settle(fact) for one fact"
            )
    return out


# }}}


# {{{ the facts of a term, decided once


#: The facts of a term by its content, for as long as the process runs.
_KNOWN: dict[tuple[Any, ...], tuple[DecidedFact, ...]] = {}
_MAX_KNOWN = 256
#: Bump when the fact checker or undecided-classification logic changes.
_FACT_CACHE_VERSION = 1


def _content_key(term: Any, assumed: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """What the facts of ``term`` depend on, or ``None`` where it cannot be read."""
    import islpy as isl

    from loopty.backends.build_cache import _term_digest_bytes
    from loopty.ir.library import _VERSION
    from loopty.verify.isl_quota import default_isl_max_ops, limit_in_force

    content = _term_digest_bytes(term)
    if content is None:
        return None
    # A fact left undecided at a time limit may be decided under a longer one.
    limits = (default_isl_max_ops(), limit_in_force(isl.DEFAULT_CONTEXT))
    return (
        _FACT_CACHE_VERSION,
        content,
        tuple(map(str, assumed)),
        _VERSION[0],
        *limits,
    )


def known_facts(
    term: Any, assumed: tuple[Any, ...] = ()
) -> tuple[DecidedFact, ...]:
    """:func:`~loopty.verify.typing.build_facts` of ``term``, kept by its content."""
    from loopty.verify.typing import build_facts

    key = _content_key(term, assumed)
    kept = _KNOWN.get(key) if key is not None else None
    if kept is not None:
        return kept
    facts = tuple(build_facts(term, assumed))
    failed = any(
        fact.undecided is not None and fact.undecided.cause is Cause.EXCEPTION
        for fact in facts
    )
    if key is not None and not failed:
        if len(_KNOWN) >= _MAX_KNOWN:
            _KNOWN.clear()
        _KNOWN[key] = facts
    return facts


# }}}


# {{{ what a build rests on


#: The facts a build does not rest on for its own sake, with why. One of them
#: counts where a fact the build rests on names it in ``rests_on``. A kind not
#: listed is one the build rests on, so that a new kind is not passed over.
_INFORMATION: Mapping[str, str] = {
    "disjoint-writes": (
        "the source order runs the writes one after another, and a cast is "
        "refused where two of them may meet"
    ),
    "assumption": "the author's word, which every call checks",
    "element-sort": "it says what a written value is, and moves no access",
    "layout": "it says what the stored rows are, and moves no access",
    "postcondition": "it says what the result is, not how it is computed",
    "postcondition-in-scope": "it says what a call leaves behind",
    "exactness": "it says how a sum may be rounded",
    "rounding-bound": "it says how far rounding may move a result",
    "buildable": "require_buildable refuses it",
}


def about_the_numbers(fact: Any) -> bool:
    """Whether ``fact`` says what a derived kernel computes, and not where it reads.

    The rows of the typing rules, and those named ``...-cells``, say that the accesses
    are in range and in order. What ``_INFORMATION`` lists is no claim about a result.
    """
    kind = str(getattr(fact, "kind", ""))
    return not (
        isinstance(fact, DecidedFact)
        or kind.endswith("-cells")
        or kind in _INFORMATION
    )


#: The kinds a compiled call checks on its arguments where they are undecided
#: (:func:`loopty.verify.refusal.refuse_where_native_does`).
_CHECKED_BY_A_CALL = frozenset({"in-bounds"})


@dataclass(frozen=True)
class Basis:
    """The facts a build rests on that are not proved."""

    #: What was built, as a message names it.
    name: str
    #: Undecided or refuted, and accepted by nobody.
    open: tuple[DecidedFact, ...] = ()
    #: Accepted by name, each with the reason given.
    waived: tuple[tuple[DecidedFact, str], ...] = ()
    #: Waivers attached directly to a :class:`~loopty.Schedule` via ``.waive()``.
    schedule_waivers: tuple[tuple[str, str], ...] = field(
        default=(), repr=False, compare=False
    )

    def __str__(self) -> str:
        if not self.open and not self.waived:
            return f"{self.name} rests on proved facts"
        lines = [f"{self.name} rests on facts that are not proved:"]
        lines += [f"  {_said(fact)}" for fact in self.open]
        lines += [
            f"  {_said(fact)}\n    waived: {reason}" for fact, reason in self.waived
        ]
        return "\n".join(lines)


def _said(fact: DecidedFact) -> str:
    """One line on a fact that is not proved: its place, statement and reason."""
    at = f"{fact.where}: " if fact.where else ""
    why = fact.undecided
    if why is None:
        reason = str(fact.provenance.get("reason") or "")
        said = f"refuted: {reason}" if reason else "refuted"
    else:
        said = f"undecided, {why}"
    return f"{at}{fact.statement} [{fact.id}] ({said})"


def _rested_on(
    facts: Iterable[DecidedFact], *, checked_by_calls: bool
) -> tuple[DecidedFact, ...]:
    """The facts among ``facts`` a build rests on that are not proved, in order."""
    facts = require_decided(facts)
    by_id = {fact.id: fact for fact in facts}
    pending = [
        fact.id
        for fact in facts
        if fact.kind not in _INFORMATION
        and not (checked_by_calls and fact.kind in _CHECKED_BY_A_CALL)
    ]
    reached: set[str] = set()
    while pending:
        name = pending.pop()
        if name in reached or name not in by_id:
            # a premise filed elsewhere: a callee's fact, or a condition a call
            # checks
            continue
        reached.add(name)
        pending.extend(by_id[name].rests_on)
    return tuple(
        fact
        for fact in by_id.values()
        if fact.id in reached
        and fact.outcome is not Outcome.PROVED
        and (fact.undecided is None or fact.undecided.cause is not Cause.CHECKED_IN_USE)
    )


def basis_of(obj: Any, *, checked_by_calls: bool = False) -> Basis:
    """The facts a build of ``obj`` rests on that are not proved.

    ``obj`` is a kernel, a program, a schedule or a term. What a schedule assumes of
    the sizes is given, since the calls check it.

    ``checked_by_calls`` is for a build whose calls check an undecided access on
    their arguments. Code handed out as text makes no such check.
    """
    if isinstance(obj, Claim):
        raise TypeError(
            f"{obj.id} is a Claim, and a DecidedFact (or Kernel/Program/Schedule/"
            "Term) is needed here: it has no status until it is decided"
        )
    from loopty.ir.term import Term

    origin_sched = getattr(obj, "_origin_schedule", None)
    term = obj if isinstance(obj, Term) else getattr(obj, "term", None)
    if term is None and origin_sched is not None:
        term = getattr(origin_sched, "_term", None)
    if term is None:
        term = obj.trace()
    assumed = getattr(obj, "_assumptions", None) or ()
    if not assumed and origin_sched is not None:
        assumed = getattr(origin_sched, "_assumptions", None) or ()
    origin_waivers = (
        getattr(origin_sched, "_waivers", None) if origin_sched is not None else None
    )
    own_waivers = getattr(obj, "_waivers", None) or None
    if origin_waivers and own_waivers:
        sched_waivers: Mapping[str, str] | None = {**origin_waivers, **own_waivers}
    else:
        sched_waivers = own_waivers or origin_waivers or None
    try:
        facts = known_facts(term, tuple(assumed))
    except Exception as exc:  # noqa: BLE001 - said as an undecided fact
        facts = (
            DecidedFact(
                id=f"facts:{term.name}",
                kind="facts",
                statement=f"the facts of {term.name} can be stated",
                provenance=why_not(exc),
                where=term.where,
                owner=term.name,
            ),
        )
    return _basis(
        term.name,
        _rested_on(facts, checked_by_calls=checked_by_calls),
        extra_waivers=sched_waivers,
    )


def _basis(
    name: str,
    unproved: Iterable[DecidedFact],
    *,
    extra_waivers: Mapping[str, str] | None = None,
) -> Basis:
    """The facts ``unproved``, by whether a waiver in force accepts them."""
    waivers: dict[str, str] = dict(_WAIVERS.get())
    sched_waivers: tuple[tuple[str, str], ...] = ()
    if extra_waivers:
        waivers.update(extra_waivers)
        sched_waivers = tuple(sorted(extra_waivers.items()))
    unproved = tuple(require_decided(unproved))
    # Refuted facts carry a proved counterexample and can never be waived.
    open_facts: list[DecidedFact] = []
    waived_facts: list[tuple[DecidedFact, str]] = []
    for fact in unproved:
        if fact.id in waivers and fact.outcome is not Outcome.REFUTED:
            waived_facts.append((fact, waivers[fact.id]))
        else:
            open_facts.append(fact)
    return Basis(
        name=name,
        open=tuple(open_facts),
        waived=tuple(waived_facts),
        schedule_waivers=sched_waivers,
    )


def kept_basis(basis: Basis) -> Basis:
    """``basis`` as a file keeps it: what a message says of each fact, in words."""

    def plain(fact: DecidedFact) -> DecidedFact:
        said = {
            name: str(fact.provenance[name])
            for name in (CAUSE, "reason", "exception_type", "exception_message")
            if name in fact.provenance
        }
        return dataclasses.replace(fact, term=None, provenance=said)

    return Basis(
        name=basis.name,
        open=tuple(plain(fact) for fact in basis.open),
        waived=tuple((plain(fact), reason) for fact, reason in basis.waived),
        schedule_waivers=basis.schedule_waivers,
    )


# }}}


# {{{ saying it, refusing it, and accepting it


class UndecidedFact(UserWarning):
    """A build rests on a fact that nobody proved."""


class UndecidedBuild(ValueError):
    """Strict mode refuses a build that rests on facts nobody proved."""

    def __init__(self, message: str, basis: Basis) -> None:
        super().__init__(message)
        self.basis = basis


#: The facts already warned of, by name and place.
_SAID: set[tuple[str, str]] = set()

_WAIVERS: ContextVar[Mapping[str, str]] = ContextVar("loopty_waivers", default={})
_STRICT: ContextVar[bool | None] = ContextVar("loopty_strict", default=None)

#: The code a warning is not about: loopty's, and the decorators it runs under. A
#: whole file name is not a prefix to ``warnings``, so contextlib's goes without .py.
_NOT_THE_CALLER = (
    str(Path(__file__).resolve().parents[1]) + os.sep,
    str(Path(contextlib.__file__).with_suffix("")),
)


def _what_to_do(fact: DecidedFact) -> str:
    if fact.outcome is Outcome.REFUTED:
        return (
            "Fix the kernel or constrain sizes with .assume(...) so that isl "
            "can prove it (a refuted fact cannot be waived)"
        )
    return (
        "Change the kernel so that isl can decide it, or accept it by name: "
        f"with waive({fact.id!r}, reason=...)"
    )


def refuse_refuted_basis(basis: Basis, *, context: str = "C compilation") -> None:
    """Raise ``ValueError`` if ``basis`` contains any refuted fact."""
    refuted = [
        f
        for f in (*basis.open, *(wf for wf, _reason in basis.waived))
        if f.outcome is Outcome.REFUTED
    ]
    if refuted:
        first = refuted[0]
        kind_note = (
            "out-of-bounds array access" if first.kind == "in-bounds" else first.kind
        )
        raise ValueError(
            f"Refused {context} for {basis.name!r}: {kind_note} "
            f"({first.statement}; {first.id})"
        )


def refuse_refuted_waiver(obj: Any, name: str) -> None:
    """Raise ``ValueError`` if ``name`` identifies a refuted fact on ``obj``."""
    from loopty.ir.term import Term

    for f in getattr(obj, "_facts", ()) or ():
        if (
            getattr(f, "id", None) == name
            and getattr(f, "status", None) is Status.REFUTED
        ):
            raise ValueError(
                f"waive({name!r}) cannot waive a refuted fact ({f.statement}). "
                "Waivers only accept undecided facts; fix the kernel or constrain "
                "sizes with .assume(...) so the obligation holds."
            )

    origin_sched = getattr(obj, "_origin_schedule", None)
    term = obj if isinstance(obj, Term) else getattr(obj, "_term", None)
    if term is None and origin_sched is not None:
        term = getattr(origin_sched, "_term", None)
    if term is None:
        src = getattr(obj, "_source", None)
        if isinstance(src, Term):
            term = src
        elif src is not None:
            term = getattr(src, "_term", None)
    if not isinstance(term, Term):
        return
    assumed = tuple(getattr(obj, "_assumptions", None) or ())
    if not assumed and origin_sched is not None:
        assumed = tuple(getattr(origin_sched, "_assumptions", None) or ())
    try:
        facts = known_facts(term, assumed)
    except Exception:  # noqa: BLE001
        return
    for fact in facts:
        if fact.id == name and fact.outcome is Outcome.REFUTED:
            reason = str(fact.provenance.get("reason") or "")
            detail = f": {reason}" if reason else ""
            raise ValueError(
                f"waive({name!r}) cannot waive a refuted fact "
                f"({fact.statement}{detail}). Waivers only accept undecided "
                "facts; fix the kernel or constrain sizes with .assume(...) "
                "so the access is in bounds."
            )


def check_basis(
    obj: Any, *, checked_by_calls: bool, strict_soundness: bool | None = None
) -> Basis:
    """What building ``obj`` rests on, said aloud.

    Each fact not said before is a warning. In strict mode the build is refused.
    """
    basis = basis_of(obj, checked_by_calls=checked_by_calls)
    effective_strict = (
        strict_soundness
        if strict_soundness is not None
        else getattr(obj, "_strict_soundness", None)
    )
    if effective_strict is not None:
        with strict(effective_strict):
            return _say(basis)
    return _say(basis)


def check_kept_basis(basis: Basis) -> Basis:
    """:func:`check_basis` of code built earlier, under the waivers in force now."""
    accepted = (fact for fact, _reason in basis.waived)
    extra = dict(basis.schedule_waivers) if basis.schedule_waivers else None
    return _say(_basis(basis.name, (*basis.open, *accepted), extra_waivers=extra))


def _say(basis: Basis) -> Basis:
    """Warn of each open fact not said before; in strict mode refuse them."""
    if not basis.open:
        return basis
    if strict_mode():
        listed = "\n".join(f"  {_said(fact)}" for fact in basis.open)
        raise UndecidedBuild(
            f"{basis.name} rests on facts that are not proved:\n{listed}\n"
            f"{_what_to_do(basis.open[0])}",
            basis,
        )
    for fact in basis.open:
        key = (fact.id, fact.where)
        if key in _SAID:
            continue
        _SAID.add(key)
        warnings.warn(
            UndecidedFact(
                f"{basis.name} is built on a fact that is not proved:\n"
                f"  {_said(fact)}\n"
                f"{_what_to_do(fact)}. loopty 0.17 refuses such a build"
            ),
            stacklevel=2,
            skip_file_prefixes=_NOT_THE_CALLER,
        )
    return basis


def strict_mode() -> bool:
    """Whether a build that rests on an undecided fact is refused."""
    chosen = _STRICT.get()
    if chosen is not None:
        return chosen
    truthy = ("1", "true", "yes", "on")
    for var in (ENV_STRICT, ENV_STRICT_SOUNDNESS):
        if os.environ.get(var, "").strip().lower() in truthy:
            return True
    return False


@contextlib.contextmanager
def strict(enabled: bool = True) -> Iterator[None]:
    """Refuse, inside the block, a build that rests on an undecided fact."""
    token = _STRICT.set(enabled)
    try:
        yield
    finally:
        _STRICT.reset(token)


@dataclass
class Waiver:
    """One fact accepted by name for the builds made inside a ``with`` block."""

    name: str
    reason: str
    _tokens: list[Any] = field(default_factory=list, repr=False)

    def __enter__(self) -> Waiver:
        held = {**_WAIVERS.get(), self.name: self.reason}
        self._tokens.append(_WAIVERS.set(held))
        return self

    def __exit__(self, *_exc: Any) -> None:
        _WAIVERS.reset(self._tokens.pop())


def waive(name: str, *, reason: str) -> Waiver:
    """Accept the undecided fact ``name`` for the builds of a ``with`` block.

    ``name`` is the one the warning gives in brackets::

        with waive("in-bounds:gather:S0:read:x[idx[i]]", reason="idx < m"):
            call = Schedule(gather).compiled()

    The compiled call keeps the fact and the reason in its ``basis``.
    """
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"waive() takes the name of a fact, got {name!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"waive({name!r}) needs a reason, in words")
    return Waiver(name, reason)


def held_waivers() -> Mapping[str, str]:
    """The waivers in force here, for a build that is made later."""
    return _WAIVERS.get()


@contextlib.contextmanager
def under_waivers(waivers: Mapping[str, str]) -> Iterator[None]:
    """Build under ``waivers`` as well as those in force."""
    token = _WAIVERS.set({**_WAIVERS.get(), **waivers})
    try:
        yield
    finally:
        _WAIVERS.reset(token)


# }}}
