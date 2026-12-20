"""The isl oracle: a decision procedure with witnesses.

Types are isl objects, so type checking is emptiness, subset, bijectivity, and
one more question that belongs to scheduling: is the new execution order monotone
on the dependence relation? All four are decidable in Presburger arithmetic, and
isl decides them. That is the oracle's trust class: ``decision-procedure``, below
a Lean kernel proof and above a property test, and re-derivable later by ``omega``
because the same statements are expressible in Lean.

What makes the verdicts usable is the witness. A failed check returns a concrete
point of the offending set, or a concrete pair of statement instances, so a
rejected schedule can say *which* two instances it would reorder rather than
merely refusing. Every primitive here returns a :class:`Verdict` carrying that
witness.

The fact-level entry points (``can_establish``, ``establish``) dispatch on the
four question types below. A typing rule states an obligation by putting one of
them in a fact's ``term``; the oracle answers it and writes back ``DECIDED`` or
``REFUTED``, and a refuted fact carries the witness in its provenance, labelled
with the names of the coordinates so that it reads ``S0[r=4]`` rather than
``(0, 4)``. The labelled witness is also in the fact's ``reason``, next to what
the question asked, because the reason is what lanky prints under a
``REFUTED`` line (``lanky.cli.refutation_lines``). A fact whose term is not one
of them is declined, which leaves it to a weaker oracle (the property tester)
or to ``ASSUMED``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from inspect import signature
from threading import get_ident
from typing import Any

import islpy as isl
from lanky.ledger import Fact, Status

from loopty._isl_fastpaths import (
    ENV_ISL_FASTPATHS,
    cache_tier4_result,
    clear_oracle_fastpath_cache,
    fast_is_bijection_on,
    fast_is_bijective,
    fast_is_empty,
    fast_is_monotone,
    fast_is_subset,
    fastpaths_enabled,
    oracle_fastpath_stats,
    record_tier_hit,
    reset_oracle_fastpath_stats,
)
from loopty._isl_quota import IslQuotaExceeded, isl_quota

__all__ = [
    "ENV_ISL_FASTPATHS",
    "TRUST_CLASS",
    "AtSizes",
    "Bijective",
    "DecisionStats",
    "Empty",
    "IslOracle",
    "IslQuestion",
    "Monotone",
    "Subset",
    "Verdict",
    "clear_oracle_fastpath_cache",
    "decide",
    "fastpaths_enabled",
    "is_bijection_on",
    "is_bijective",
    "is_empty",
    "is_monotone",
    "is_subset",
    "label_witness",
    "oracle_fastpath_stats",
    "reset_oracle_fastpath_stats",
    "reuse_decisions",
    "sample_pair",
    "sample_parameters",
    "sample_point",
    "settle",
]

#: How much a verdict from this oracle should be trusted. isl is a complete
#: decision procedure for the fragment, but it is not a proof-checking kernel.
TRUST_CLASS = "decision-procedure"


@dataclass(frozen=True)
class Verdict:
    """The answer to one decidable question, with a witness when it fails.

    ``witness`` is a concrete counterexample: a point of an index space, or a
    pair of statement instances. ``parameters`` is the size valuation isl chose
    at the same time, which a parametric question needs: the cell ``a0=2`` is
    out of bounds only for some ``n``, and without the ``n`` the witness reads as
    if it were in bounds. ``detail`` is one line naming what went wrong, for the
    ledger's provenance record.
    """

    ok: bool
    witness: Any = None
    detail: str = ""
    parameters: dict[str, int] | None = None
    unproved: bool = False
    status: str = ""
    reason: str = ""

    def __bool__(self) -> bool:
        return self.ok


def _unproved_verdict(exc: IslQuotaExceeded) -> Verdict:
    """Build an ``UNPROVED`` verdict when a Presburger check hits its quota."""
    reason = f"isl_quota_exceeded: {exc}"
    return Verdict(
        ok=False,
        witness=None,
        detail=reason,
        parameters=None,
        unproved=True,
        status="UNPROVED",
        reason=reason,
    )


def _sample_full(a_set: isl.Set) -> tuple[tuple[int, ...], dict[str, int]] | None:
    """Sample ``a_set`` once and read back both its point and its parameters.

    Sampling once matters: a parametric set has a point only *at* a parameter
    valuation, and reading the two from separate samples could report a cell and
    a size that do not belong together.
    """
    with isl_quota(a_set.get_ctx(), label="oracle.sample", objects=(a_set,)):
        if a_set.is_empty():
            return None
        if isinstance(a_set, isl.UnionSet):
            # a union over several statements' spaces: one of its sets, sampled
            pieces = a_set.get_set_list()
            a_set = next(
                piece
                for piece in (pieces.get_at(k) for k in range(pieces.n_set()))
                if not piece.is_empty()
            )
        point = a_set.sample_point()
        n_dims = a_set.dim(isl.dim_type.set)
        coordinates = tuple(
            point.get_coordinate_val(isl.dim_type.set, k).to_python()
            for k in range(n_dims)
        )
        parameters = {}
        for k in range(a_set.dim(isl.dim_type.param)):
            name = a_set.get_dim_name(isl.dim_type.param, k) or f"p{k}"
            parameters[name] = point.get_coordinate_val(
                isl.dim_type.param, k
            ).to_python()
        return coordinates, parameters


def sample_point(a_set: isl.Set) -> tuple[int, ...] | None:
    """One concrete point of ``a_set``, or ``None`` if it is empty.

    isl's ``sample`` returns a basic set containing a single point; the
    coordinates are read out as Python ints so that a witness can be printed and
    compared without isl on the other end.
    """
    sampled = _sample_full(a_set)
    return None if sampled is None else sampled[0]


def sample_parameters(a_set: isl.Set | isl.Map) -> dict[str, int]:
    """The parameter valuation at which ``a_set`` has the point ``sample_point``
    returns.

    Empty for a set with no parameters, and for an empty set, which has no
    witness to place.
    """
    if isinstance(a_set, isl.Map):
        a_set = a_set.wrap()
    sampled = _sample_full(a_set)
    return {} if sampled is None else sampled[1]


def sample_pair(a_map: isl.Map) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """One concrete ``(source, target)`` pair of ``a_map``, or ``None``.

    The map is wrapped into a set of pairs, sampled, and split back at the
    domain dimension, which is how a dependence violation becomes a pair of
    statement instances.
    """
    sampled = _sample_pair_full(a_map)
    return None if sampled is None else sampled[0]


def _sample_pair_full(
    a_map: isl.Map,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], dict[str, int]] | None:
    """:func:`sample_pair` and the parameters it holds at, from one sample."""
    with isl_quota(a_map.get_ctx(), label="oracle.sample_pair", objects=(a_map,)):
        if a_map.is_empty():
            return None
        n_in = a_map.dim(isl.dim_type.in_)
        sampled = _sample_full(a_map.wrap())
        if sampled is None:  # pragma: no cover - is_empty already ruled this out
            return None
        coordinates, parameters = sampled
        return (coordinates[:n_in], coordinates[n_in:]), parameters


def _witness(obj: isl.Set | isl.Map) -> tuple[Any, dict[str, int]]:
    """A counterexample and the parameter valuation it is one at, sampled once.

    Every refutation below reports a point (or a pair of instances) together
    with the sizes it was read off at, and the two only belong together if they
    come from the same sample: asking isl twice leaves it free to answer with
    two different points, and a cell reported outside an array at a size where
    it is inside is a counterexample to nothing. A map is sampled as a pair.
    """
    if isinstance(obj, isl.Map):
        sampled = _sample_pair_full(obj)
    else:
        sampled = _sample_full(obj)
    if sampled is None:
        return None, {}
    return sampled


def _at_text(parameters: dict[str, int] | None) -> str:
    """`` at [n=1]``, or the empty string when there is nothing to say."""
    if not parameters:
        return ""
    return " at [" + ", ".join(f"{k}={v}" for k, v in parameters.items()) + "]"


def _identity_like(a_map: isl.Map) -> isl.Map:
    """The identity map on ``a_map``'s domain space."""
    return isl.Map.identity(a_map.get_space().domain().map_from_set())


@dataclass(frozen=True, eq=False)
class _Operand:
    """The native hash selects a bucket. Require structural equality too."""

    value: isl.Map | isl.Set

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        if not isinstance(other, _Operand):
            return NotImplemented
        a, b = self.value, other.value
        return type(a) is type(b) and a.get_ctx() == b.get_ctx() and a.plain_is_equal(b)


@dataclass
class DecisionStats:
    """Counts of successful lookups and fresh checks within one scope."""

    hits: int = 0
    misses: int = 0


@dataclass
class _Session:
    capacity: int
    owner: int = field(default_factory=get_ident)
    entries: OrderedDict = field(default_factory=OrderedDict)
    stats: DecisionStats = field(default_factory=DecisionStats)


_session: ContextVar[_Session | None] = ContextVar("isl_decisions", default=None)


@contextmanager
def reuse_decisions(capacity: int = 128) -> Iterator[DecisionStats]:
    """Reuse successful isl checks while exploring related schedules.

    Keys are the primitive and structural copies of all its isl operands.
    A refutation is always recomputed to give this caller its own witness.
    Each scope starts empty, evicts least recently used entries, and drops
    its references on exit. Work sent to another thread bypasses this scope.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    session = _Session(capacity)
    token = _session.set(session)
    try:
        yield session.stats
    finally:
        _session.reset(token)
        session.entries.clear()
        session.owner = -1  # an async task may still hold a copied context


def _reusable(check):
    params = signature(check)

    @wraps(check)
    def wrapped(*args, **kwargs):
        session = _session.get()
        if session is None or session.owner != get_ident():
            return check(*args, **kwargs)
        if kwargs:
            args = params.bind(*args, **kwargs).args
        if not all(type(a) in (isl.Set, isl.Map) for a in args):
            return check(*args)
        key = (check, *(_Operand(a.copy()) for a in args))
        cache = session.entries
        if key in cache:
            session.stats.hits += 1
            cache.move_to_end(key)
            return cache[key]
        session.stats.misses += 1
        verdict = check(*args)
        if verdict:
            if len(cache) == session.capacity:
                cache.popitem(last=False)
            cache[key] = verdict
        return verdict

    return wrapped


@_reusable
def is_empty(a_set: isl.Set | isl.Map) -> bool:
    """Is the set (or map) empty? The base question every other one reduces to."""
    fast = fast_is_empty(a_set)
    if fast is not None:
        record_tier_hit(fast.tier)
        return fast.value
    with isl_quota(a_set.get_ctx(), label="oracle.is_empty", objects=(a_set,)):
        result = bool(a_set.is_empty())
    record_tier_hit("tier4_isl")
    cache_tier4_result("empty", result, a_set)
    return result


@_reusable
def is_subset(small: isl.Set, large: isl.Set) -> Verdict:
    """Is every point of ``small`` a point of ``large``?

    This is the in-bounds check: ``small`` is the set of addresses an access can
    produce, ``large`` is the set the array has. The witness is a point that the
    access reaches and the array does not.
    """
    try:
        fast = fast_is_subset(small, large)
        if fast is not None:
            if fast.value:
                record_tier_hit(fast.tier)
                return Verdict(True, None, "subset")
            if fast.witness is not None:
                record_tier_hit(fast.tier)
                point = fast.witness
                return Verdict(
                    False,
                    point,
                    f"point {point} is in the first set but not in the second",
                    {},
                )
        with isl_quota(
            small.get_ctx(), label="oracle.is_subset", objects=(small, large)
        ):
            outside = small.subtract(large)
            if outside.is_empty():
                record_tier_hit("tier4_isl")
                cache_tier4_result("subset", True, small, large)
                return Verdict(True, None, "subset")
            point, parameters = _witness(outside)
    except IslQuotaExceeded as exc:
        return _unproved_verdict(exc)
    record_tier_hit("tier4_isl")
    at = _at_text(parameters)
    return Verdict(
        False,
        point,
        f"point {point} is in the first set but not in the second{at}",
        parameters,
    )


@_reusable
def is_bijective(a_map: isl.Map) -> Verdict:
    """Is ``a_map`` a bijection between its domain and its range?

    This is the obligation of a reindexing cast: split, tile, interchange, and
    skew are admissible exactly when they rename statement instances one for one.
    The witness distinguishes the two failure modes. Not injective: two domain
    instances that would collapse onto one. Not single-valued: one instance sent
    to two places.
    """
    try:
        fast = fast_is_bijective(a_map)
        if fast is not None and fast.value:
            record_tier_hit(fast.tier)
            return Verdict(True, None, "bijective")
        with isl_quota(a_map.get_ctx(), label="oracle.is_bijective", objects=(a_map,)):
            if a_map.is_bijective():
                record_tier_hit("tier4_isl")
                cache_tier4_result("bijective", True, a_map)
                return Verdict(True, None, "bijective")
            if not a_map.is_injective():
                collisions = a_map.apply_range(a_map.reverse()).subtract(
                    _identity_like(a_map)
                )
                pair, parameters = _witness(collisions)
                record_tier_hit("tier4_isl")
                return Verdict(
                    False,
                    pair,
                    f"not injective: instances {pair[0]} and {pair[1]} share an image"
                    f"{_at_text(parameters)}"
                    if pair
                    else "not injective",
                    parameters,
                )
            inverse = a_map.reverse()
            splits = inverse.apply_range(inverse.reverse()).subtract(
                _identity_like(inverse)
            )
            pair, parameters = _witness(splits)
            record_tier_hit("tier4_isl")
            return Verdict(
                False,
                pair,
                f"not single-valued: one instance reaches both {pair[0]} and {pair[1]}"
                f"{_at_text(parameters)}"
                if pair
                else "not single-valued",
                parameters,
            )
    except IslQuotaExceeded as exc:
        return _unproved_verdict(exc)


@_reusable
def is_bijection_on(a_map: isl.Map, domain: isl.Set) -> Verdict:
    """Is ``a_map`` defined at every point of ``domain``, and a bijection there?

    :func:`is_bijective` asks about the map's own domain, which is the whole
    question for a reindexing loopty writes and not for one a caller writes: a
    map that is undefined at some statement instance renames the others one
    for one and drops that instance from the program. The witness of the
    first failure is the point the map misses.
    """
    try:
        fast = fast_is_bijection_on(a_map, domain)
        if fast is not None and fast.value:
            record_tier_hit(fast.tier)
            return Verdict(True, None, "bijective")
        with isl_quota(
            a_map.get_ctx(), label="oracle.is_bijection_on", objects=(a_map, domain)
        ):
            missing = domain.subtract(a_map.domain())
            if not missing.is_empty():
                point, parameters = _witness(missing)
                record_tier_hit("tier4_isl")
                return Verdict(
                    False,
                    point,
                    f"not total: instance {point} has no image{_at_text(parameters)}",
                    parameters,
                )
            verdict = is_bijective(a_map.intersect_domain(domain))
            if verdict.ok:
                cache_tier4_result("bijection_on", True, a_map, domain)
            return verdict
    except IslQuotaExceeded as exc:
        return _unproved_verdict(exc)


@_reusable
def is_monotone(schedule: isl.Map, deps: isl.Map) -> Verdict:
    """Does ``schedule`` order every dependence forward in time?

    ``schedule`` maps statement instances to logical time (the loop nest, one
    dimension per level); ``deps`` maps a source instance to a sink instance that
    must run after it. The schedule is legal when, for every dependence, the
    source's time is lexicographically strictly before the sink's.

    The check runs in time space and the witness is pulled back to instance
    space: the violating times are mapped back through the inverse schedule and
    intersected with the dependences, so the pair reported is a real source and
    sink of the program, which is what the tutorial's rejected tiling prints.

    Self-dependences are dropped first: an instance never has to run before
    itself. Parallel (``g.*``, ``l.*``) inames are unordered and must be removed
    from the schedule by the caller before asking, because this question is about
    a sequential order. That a dependence joins no two work items of a hardware
    axis is a separate question, which :mod:`loopty.schedule` asks.
    """
    try:
        fast = fast_is_monotone(schedule, deps)
        if fast is not None and fast.value:
            record_tier_hit(fast.tier)
            detail = (
                "no dependences to violate"
                if deps.plain_is_empty()
                else "schedule is monotone on the dependences"
            )
            return Verdict(True, None, detail)
        with isl_quota(
            schedule.get_ctx(), label="oracle.is_monotone", objects=(schedule, deps)
        ):
            orig_deps = deps
            deps = deps.subtract(_identity_like(deps))
            if deps.is_empty():
                record_tier_hit("tier4_isl")
                cache_tier4_result("monotone", True, schedule, orig_deps)
                return Verdict(True, None, "no dependences to violate")

            timed = deps.apply_domain(schedule).apply_range(schedule)
            before = isl.Map.lex_lt(timed.get_space().domain())
            violating_times = timed.subtract(before)
            if violating_times.is_empty():
                record_tier_hit("tier4_isl")
                cache_tier4_result("monotone", True, schedule, orig_deps)
                return Verdict(True, None, "schedule is monotone on the dependences")

            inverse = schedule.reverse()
            bad = (
                violating_times.apply_domain(inverse)
                .apply_range(inverse)
                .intersect(deps)
            )
            sampled = bad if not bad.is_empty() else violating_times
            pair, parameters = _witness(sampled)
    except IslQuotaExceeded as exc:
        return _unproved_verdict(exc)
    record_tier_hit("tier4_isl")
    return Verdict(
        False,
        pair,
        f"dependence {pair[0]} -> {pair[1]} is not ordered forward by the schedule"
        f"{_at_text(parameters)}"
        if pair
        else "the schedule reorders a dependence",
        parameters,
    )


# {{{ the questions a typing rule may ask


class _Stated:
    """What every question has: a way to state it for Lean.

    ``lean`` is a function of isl's verdict that states the question's fact
    from loopty's own description of the kernel (:mod:`loopty.obligations`),
    or ``None`` for a question loopty states for isl only. lanky's Lean
    oracle calls :meth:`lean_obligation` when it is asked about the fact,
    and isl decides the question first, so that a refuted fact is stated
    with its counterexample.
    """

    lean: Any
    #: A function of a refuting verdict that says what refutes the question
    #: in the user's words, or ``None`` for the witness and the description
    #: (see :func:`_refutation`).
    explain: Any

    def lean_obligation(self) -> Any:
        """How Lean is to check this question's fact (see :mod:`lanky.obligations`)."""
        from loopty.obligations import IslOnly

        if self.lean is None:
            return IslOnly().lean_obligation()
        return self.lean(decide(self))


@dataclass(frozen=True)
class Empty(_Stated):
    """Is this set (or map) empty?

    The shape of a disjointness obligation: the set is the *bad* case, the pairs
    of instances that write the same cell, so emptiness is the good news and a
    sample point is the counterexample.
    """

    obj: Any
    description: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Subset(_Stated):
    """Is every point of ``small`` a point of ``large``?

    The shape of an in-bounds obligation: ``small`` is the set of cells an
    access reaches, ``large`` is the set of cells the array has.
    """

    small: Any
    large: Any
    description: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Bijective(_Stated):
    """Is this map a bijection?

    The shape of a reindexing cast: split, tile, interchange and skew are
    admissible exactly when they rename statement instances one for one.
    """

    map: Any
    description: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Monotone(_Stated):
    """Does ``schedule`` run every dependence of ``deps`` forward in time?

    The shape of a legality obligation, asked of the source order by the typing
    rules and of every proposed schedule by :mod:`loopty.schedule`.
    """

    schedule: Any
    deps: Any
    description: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, eq=False)
class AtSizes(_Stated):
    """A question isl cannot ask at every size, asked at each of a few.

    The shape of a layout's facts where a size multiplies an index,
    ``n**3 * e + (i + n * j + n**2 * k)``, which isl cannot state for every
    ``n`` (:mod:`loopty.layout`). ``sizes`` are the sizes fixed, ``samples``
    the values they are fixed at, and ``ask`` the question isl answers at one
    of them. Held at every sample, the claim is ``tested`` there, and Lean is
    asked about every size; failing at one, it is refuted by that sample's
    witness, read at the sizes it failed at. ``why`` says in words why isl
    asks so.
    """

    sizes: tuple[str, ...]
    samples: tuple[dict[str, int], ...]
    ask: Any = field(compare=False, repr=False)
    why: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)
    #: isl's verdict, asked once (see :func:`decide`).
    answered: list = field(default_factory=list, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.explain is None:
            # the sample's own words, which decide() keeps in the detail
            object.__setattr__(self, "explain", lambda verdict: verdict.detail)


def _sampled_words(samples: Any) -> str:
    """``n = 1 to 6``, or the samples listed: where isl asked a question."""
    names = sorted({name for sample in samples for name in sample})
    if len(names) == 1:
        (name,) = names
        values = sorted(sample[name] for sample in samples)
        if values == list(range(values[0], values[-1] + 1)) and len(values) > 2:
            return f"{name} = {values[0]} to {values[-1]}"
        return f"{name} = " + ", ".join(str(value) for value in values)
    return "; ".join(
        ", ".join(f"{name}={sample[name]}" for name in names) for sample in samples
    )


def _decide_at_sizes(question: AtSizes) -> Verdict:
    """:func:`decide` of an :class:`AtSizes`: each sample in turn, the first failure."""
    if question.answered:
        return question.answered[0]
    where = _sampled_words(question.samples)
    verdict = Verdict(True, None, f"decided by isl at {where}")
    for sample in question.samples:
        try:
            asked = question.ask(sample)
        except IslQuotaExceeded as exc:
            verdict = _unproved_verdict(exc)
            break
        found = decide(asked)
        if found.ok:
            continue
        if found.unproved:
            verdict = found
            break
        parameters = {**sample, **dict(found.parameters or {})}
        verdict = Verdict(
            False,
            found.witness,
            _refutation(asked, Verdict(False, found.witness, found.detail, parameters)),
            parameters,
        )
        break
    question.answered.append(verdict)
    return verdict


#: The questions :class:`IslOracle` answers.
IslQuestion = Empty | Subset | Bijective | Monotone | AtSizes


def label_witness(witness: Any, labels: tuple[str, ...]) -> str:
    """Render a witness with the names of its coordinates.

    A witness is a tuple of integers, or a pair of them; the labels are the
    dimension names of the space it lives in, which is what turns ``(0, 4, 0)``
    into ``s=0, d0=4, d1=0`` and makes a rejected schedule readable.
    """
    if witness is None:
        return ""
    if (
        isinstance(witness, tuple)
        and len(witness) == 2
        and all(isinstance(half, tuple) for half in witness)
    ):
        return " -> ".join(label_witness(half, labels) for half in witness)
    if not labels or len(labels) != len(witness):
        return "(" + ", ".join(str(c) for c in witness) + ")"
    pairs = ", ".join(f"{n}={v}" for n, v in zip(labels, witness, strict=True))
    return f"[{pairs}]"


def decide(question: IslQuestion) -> Verdict:
    """Answer one question with the matching decision primitive."""
    if isinstance(question, Subset):
        return is_subset(question.small, question.large)
    if isinstance(question, Bijective):
        return is_bijective(question.map)
    if isinstance(question, Monotone):
        return is_monotone(question.schedule, question.deps)
    if isinstance(question, AtSizes):
        return _decide_at_sizes(question)
    if isinstance(question, Empty):
        obj = question.obj
        try:
            with isl_quota(obj.get_ctx(), label="oracle.empty", objects=(obj,)):
                if is_empty(obj):
                    return Verdict(True, None, "empty")
                witness, parameters = _witness(obj)
        except IslQuotaExceeded as exc:
            return _unproved_verdict(exc)
        text = label_witness(witness, question.labels)
        return Verdict(
            False,
            witness,
            f"{text} is in the set{_at_text(parameters)}",
            parameters,
        )
    raise TypeError(f"not an isl question: {question!r}")


def _refutation(question: IslQuestion, verdict: Verdict) -> str:
    """What refutes ``question``, in words: the labelled witness and the question.

    The question's ``description`` says what was asked. For :class:`Empty` it
    names the bad case, so the witness is one of them: ``[s=0, d0=1] -> [s=0,
    d0=0] is one of the pairs of instances of y[i // 2] = x[i] (f.py:3)
    writing the same cell``. For the
    other three it states the claim, so the witness is the exception: ``cells
    u[i + 1] reaches are cells u has, except [a0=1]``. The sizes the witness was
    read off at close the sentence. A question with no description, or a
    verdict with no witness, is explained by the verdict's own ``detail``. A
    question that says how to put its witness in words (``explain``, as a
    layout's do: ``fold stores (a=1, b=3) and (a=3, b=2) both at 7``) is
    explained so.
    """
    if question.explain is not None:
        said = question.explain(verdict)
        if said:
            return said
    labelled = label_witness(verdict.witness, question.labels)
    if not question.description or not labelled:
        return verdict.detail
    at = _at_text(verdict.parameters)
    if isinstance(question, Empty):
        return f"{labelled} is one of the {question.description}{at}"
    return f"{question.description}, except {labelled}{at}"


def _wider_lines(unnarrowed: Any) -> list[str]:
    """What a refutation over a domain a guard left wide adds to its reason.

    ``unnarrowed`` is what :mod:`loopty.typing` records: a list of
    ``{"conjunct", "why"}`` for a fact about one statement, or a dictionary of
    such lists by statement for the ordering fact, which is about all of
    them. Nothing when it is empty, which is the case of a guard stated whole.
    """
    if not unnarrowed:
        return []
    listed: list[tuple[str, dict[str, str]]] = []
    if isinstance(unnarrowed, dict):
        for statement, entries in unnarrowed.items():
            listed.extend((f" in {statement}", entry) for entry in entries)
    else:
        listed.extend(("", entry) for entry in unnarrowed)
    lines = [
        "the domain is wider than the instances that write: a guard conjunct "
        "isl cannot state is left out of it, so the witness may be an "
        "instance the guard masks, which writes nothing. Left out:"
    ]
    for where, entry in listed:
        lines.append(f"  {entry['conjunct']}{where}, which {entry['why']}")
    return lines


# }}}


class IslOracle:
    """lanky's oracle for the Presburger fragment.

    Registered under the ``lanky.oracles`` entry-point group. The primitives
    above are the whole decision procedure; this class is the adapter that
    lanky's ledger talks to. The typing rules in :mod:`loopty.typing` state
    their obligations as :data:`IslQuestion` terms, and this class answers them,
    attaching the witness of a failure to the ``REFUTED`` fact's provenance, and
    a ``reason`` that puts it in words, so that the ledger can say which cell or
    which pair of statement instances went wrong.
    """

    name = "isl"

    #: Fact kinds this oracle recognizes even before looking at the term.
    KINDS = ("empty", "subset", "bijective", "monotone")

    def trust_class(self) -> str:
        """``"decision-procedure"``: complete for the fragment, not a kernel."""
        return TRUST_CLASS

    def can_establish(self, fact: Any) -> bool:
        """Can this oracle decide ``fact``?

        True for a fact whose term is one of the four questions, and for the
        four kind names as a courtesy to a caller that has not built the term
        yet. Anything else -- a postcondition with multiplication in it, a claim
        about floating point -- belongs to a stronger or a weaker oracle, and
        saying so here is what lets lanky try them strongest first.
        """
        if isinstance(getattr(fact, "term", None), IslQuestion):
            return True
        return getattr(fact, "kind", None) in self.KINDS

    def establish(self, fact: Any) -> Any:
        """Decide ``fact``; a refuted one comes back with a witness and a reason.

        Returns ``None`` to decline a fact whose term is not an isl question,
        which is how a fact merely *named* like one is passed on to the next
        oracle rather than silently failed.

        A fact stated over a domain a guard left wide (``unnarrowed`` in its
        provenance, see :mod:`loopty.typing`) is decided as it stands, because
        a wider domain is a harder obligation. Refuted, its witness may be an
        instance the guard masks, which writes nothing, so its reason says so
        and names each conjunct left out and why (see :func:`_wider_lines`):
        read without it, a refuted in-bounds fact is taken for an access that
        does go out of bounds.
        """
        question = getattr(fact, "term", None)
        if not isinstance(question, IslQuestion):
            return None
        verdict = decide(question)
        if verdict.unproved:
            reason = verdict.reason or verdict.detail
            return fact.with_status(
                Status.ASSUMED,
                declined=[f"{self.name}: {reason}"],
                reason=reason,
                detail=verdict.detail,
                question=type(question).__name__.lower(),
                unproved=True,
                quota_exceeded=True,
            )
        if verdict.ok and isinstance(question, AtSizes):
            # decided at a few sizes is tested at every size
            return fact.with_status(
                Status.TESTED,
                self.name,
                detail=f"{verdict.detail}; {question.why}",
                question="at-sizes",
            )
        if verdict.ok:
            return fact.with_status(
                Status.DECIDED,
                self.name,
                detail=verdict.detail,
                question=type(question).__name__.lower(),
            )
        return fact.with_status(
            Status.REFUTED,
            self.name,
            witness=verdict.witness,
            witness_text=label_witness(verdict.witness, question.labels)
            + _at_text(verdict.parameters),
            witness_params=dict(verdict.parameters or {}),
            detail=verdict.detail,
            question=type(question).__name__.lower(),
            reason="\n".join(
                [
                    _refutation(question, verdict),
                    *_wider_lines(fact.provenance.get("unnarrowed")),
                ]
            ),
        )

    # The primitives, also exposed as methods so that a plugin holding only the
    # oracle object can ask the questions directly.
    is_empty = staticmethod(is_empty)
    is_subset = staticmethod(is_subset)
    is_bijective = staticmethod(is_bijective)
    is_monotone = staticmethod(is_monotone)
    sample_point = staticmethod(sample_point)
    sample_pair = staticmethod(sample_pair)
    decide = staticmethod(decide)


def settle(fact: Fact) -> Fact:
    """``fact`` decided by isl where isl decides it, as it stands otherwise."""
    oracle = IslOracle()
    try:
        if fact.status is Status.ASSUMED and oracle.can_establish(fact):
            return oracle.establish(fact) or fact
    except Exception:  # noqa: BLE001 - a fact isl cannot answer stays as it is
        pass
    return fact
