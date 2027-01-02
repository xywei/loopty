"""The isl oracle: a decision procedure with witnesses."""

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

from loopty.verify.decided import (
    CAUSE,
    Cause,
    Claim,
    DecidedFact,
    as_decided,
    why_not,
)
from loopty.verify.isl_fastpaths import (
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
from loopty.verify.isl_quota import (
    DEFAULT_ISL_MAX_OPS,
    IslQuotaExceeded,
    default_isl_max_ops,
    isl_quota,
    limit_in_force,
)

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
    """The answer to one decidable question, with a witness when it fails."""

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
    """Sample ``a_set`` once and read back both its point and its parameters."""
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


_SAMPLE_FULL_ORIG = _sample_full


def sample_point(a_set: isl.Set) -> tuple[int, ...] | None:
    """One concrete point of ``a_set``, or ``None`` if it is empty."""
    sampled = _sample_full(a_set)
    return None if sampled is None else sampled[0]


def sample_parameters(a_set: isl.Set | isl.Map) -> dict[str, int]:
    """
    The parameter valuation at which ``a_set`` has the point ``sample_point`` returns.
    """
    if isinstance(a_set, isl.Map):
        a_set = a_set.wrap()
    sampled = _sample_full(a_set)
    return {} if sampled is None else sampled[1]


def sample_pair(a_map: isl.Map) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """One concrete ``(source, target)`` pair of ``a_map``, or ``None``."""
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
    """A counterexample and the parameter valuation it is one at, sampled once."""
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
    """Reuse successful isl checks while exploring related schedules."""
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


def _disk_isl_key(op: str, *objs: Any) -> str | None:
    """Build a persistent ISL verdict cache key, or ``None`` when bypassed."""
    from loopty.backends.disk_cache import (
        cache_root as _disk_cache_root,
    )
    from loopty.backends.disk_cache import (
        isl_verdict_key as _disk_isl_verdict_key,
    )

    if (
        not objs
        or not fastpaths_enabled()
        or _disk_cache_root() is None
        or _sample_full is not _SAMPLE_FULL_ORIG
    ):
        return None
    # Respect active/tightened ISL quotas so quota tests always run real ISL ops.
    try:
        ctx_max = limit_in_force(objs[0].get_ctx())
    except Exception:  # noqa: BLE001
        ctx_max = 0
    if 0 < ctx_max < DEFAULT_ISL_MAX_OPS:
        return None
    env_max = default_isl_max_ops()
    if 0 < env_max < DEFAULT_ISL_MAX_OPS:
        return None
    try:
        canonical = tuple(f"{type(o).__qualname__}:{o.to_str()}" for o in objs)
    except Exception:  # noqa: BLE001
        return None
    return _disk_isl_verdict_key(op, canonical)


def _disk_isl_lookup(key: str | None) -> Verdict | None:
    if key is None:
        return None
    from loopty.backends.disk_cache import get_isl_verdict as _disk_get_isl_verdict

    hit = _disk_get_isl_verdict(key)
    if hit is None:
        return None
    # The cache keeps this answer in memory too, and a verdict's parameters are the
    # caller's to change.
    parameters = hit["parameters"]
    return Verdict(
        hit["ok"],
        hit["witness"],
        hit["detail"],
        None if parameters is None else dict(parameters),
    )


def _disk_isl_store(key: str | None, verdict: Verdict) -> None:
    if key is None or verdict.unproved:
        return
    from loopty.backends.disk_cache import put_isl_verdict as _disk_put_isl_verdict

    _disk_put_isl_verdict(
        key,
        ok=verdict.ok,
        witness=verdict.witness,
        detail=verdict.detail,
        parameters=verdict.parameters,
    )


@_reusable
def is_empty(a_set: isl.Set | isl.Map) -> bool:
    """Is the set (or map) empty? The base question every other one reduces to."""
    fast = fast_is_empty(a_set)
    if fast is not None:
        record_tier_hit(fast.tier)
        return fast.value
    dkey = _disk_isl_key("empty", a_set)
    hit = _disk_isl_lookup(dkey)
    if hit is not None:
        record_tier_hit("tier4_isl")
        cache_tier4_result("empty", hit.ok, a_set)
        return hit.ok
    with isl_quota(a_set.get_ctx(), label="oracle.is_empty", objects=(a_set,)):
        result = bool(a_set.is_empty())
    record_tier_hit("tier4_isl")
    cache_tier4_result("empty", result, a_set)
    _disk_isl_store(dkey, Verdict(result, None, "empty" if result else "nonempty"))
    return result


@_reusable
def is_subset(small: isl.Set, large: isl.Set) -> Verdict:
    """Is every point of ``small`` a point of ``large``?"""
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
        dkey = _disk_isl_key("subset", small, large)
        hit = _disk_isl_lookup(dkey)
        if hit is not None:
            record_tier_hit("tier4_isl")
            if hit.ok:
                cache_tier4_result("subset", True, small, large)
            return hit
        with isl_quota(
            small.get_ctx(), label="oracle.is_subset", objects=(small, large)
        ):
            outside = small.subtract(large)
            if outside.is_empty():
                record_tier_hit("tier4_isl")
                cache_tier4_result("subset", True, small, large)
                verdict = Verdict(True, None, "subset")
                _disk_isl_store(dkey, verdict)
                return verdict
            point, parameters = _witness(outside)
    except IslQuotaExceeded as exc:
        return _unproved_verdict(exc)
    record_tier_hit("tier4_isl")
    at = _at_text(parameters)
    verdict = Verdict(
        False,
        point,
        f"point {point} is in the first set but not in the second{at}",
        parameters,
    )
    _disk_isl_store(dkey, verdict)
    return verdict


@_reusable
def is_bijective(a_map: isl.Map) -> Verdict:
    """Is ``a_map`` a bijection between its domain and its range?"""
    try:
        fast = fast_is_bijective(a_map)
        if fast is not None and fast.value:
            record_tier_hit(fast.tier)
            return Verdict(True, None, "bijective")
        dkey = _disk_isl_key("bijective", a_map)
        hit = _disk_isl_lookup(dkey)
        if hit is not None:
            record_tier_hit("tier4_isl")
            if hit.ok:
                cache_tier4_result("bijective", True, a_map)
            return hit
        with isl_quota(a_map.get_ctx(), label="oracle.is_bijective", objects=(a_map,)):
            if a_map.is_bijective():
                record_tier_hit("tier4_isl")
                cache_tier4_result("bijective", True, a_map)
                verdict = Verdict(True, None, "bijective")
                _disk_isl_store(dkey, verdict)
                return verdict
            if not a_map.is_injective():
                collisions = a_map.apply_range(a_map.reverse()).subtract(
                    _identity_like(a_map)
                )
                pair, parameters = _witness(collisions)
                record_tier_hit("tier4_isl")
                verdict = Verdict(
                    False,
                    pair,
                    f"not injective: instances {pair[0]} and {pair[1]} share an image"
                    f"{_at_text(parameters)}"
                    if pair
                    else "not injective",
                    parameters,
                )
                _disk_isl_store(dkey, verdict)
                return verdict
            inverse = a_map.reverse()
            splits = inverse.apply_range(inverse.reverse()).subtract(
                _identity_like(inverse)
            )
            pair, parameters = _witness(splits)
            record_tier_hit("tier4_isl")
            verdict = Verdict(
                False,
                pair,
                f"not single-valued: one instance reaches both {pair[0]} and {pair[1]}"
                f"{_at_text(parameters)}"
                if pair
                else "not single-valued",
                parameters,
            )
            _disk_isl_store(dkey, verdict)
            return verdict
    except IslQuotaExceeded as exc:
        return _unproved_verdict(exc)


@_reusable
def is_bijection_on(a_map: isl.Map, domain: isl.Set) -> Verdict:
    """Is ``a_map`` defined at every point of ``domain``, and a bijection there?"""
    try:
        fast = fast_is_bijection_on(a_map, domain)
        if fast is not None and fast.value:
            record_tier_hit(fast.tier)
            return Verdict(True, None, "bijective")
        dkey = _disk_isl_key("bijection_on", a_map, domain)
        hit = _disk_isl_lookup(dkey)
        if hit is not None:
            record_tier_hit("tier4_isl")
            if hit.ok:
                cache_tier4_result("bijection_on", True, a_map, domain)
            return hit
        with isl_quota(
            a_map.get_ctx(), label="oracle.is_bijection_on", objects=(a_map, domain)
        ):
            missing = domain.subtract(a_map.domain())
            if not missing.is_empty():
                point, parameters = _witness(missing)
                record_tier_hit("tier4_isl")
                verdict = Verdict(
                    False,
                    point,
                    f"not total: instance {point} has no image{_at_text(parameters)}",
                    parameters,
                )
                _disk_isl_store(dkey, verdict)
                return verdict
            verdict = is_bijective(a_map.intersect_domain(domain))
            if verdict.ok:
                cache_tier4_result("bijection_on", True, a_map, domain)
            _disk_isl_store(dkey, verdict)
            return verdict
    except IslQuotaExceeded as exc:
        return _unproved_verdict(exc)


@_reusable
def is_monotone(schedule: isl.Map, deps: isl.Map) -> Verdict:
    """Does ``schedule`` order every dependence forward in time?"""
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
        dkey = _disk_isl_key("monotone", schedule, deps)
        hit = _disk_isl_lookup(dkey)
        if hit is not None:
            record_tier_hit("tier4_isl")
            if hit.ok:
                cache_tier4_result("monotone", True, schedule, deps)
            return hit
        with isl_quota(
            schedule.get_ctx(), label="oracle.is_monotone", objects=(schedule, deps)
        ):
            orig_deps = deps
            deps = deps.subtract(_identity_like(deps))
            if deps.is_empty():
                record_tier_hit("tier4_isl")
                cache_tier4_result("monotone", True, schedule, orig_deps)
                verdict = Verdict(True, None, "no dependences to violate")
                _disk_isl_store(dkey, verdict)
                return verdict

            timed = deps.apply_domain(schedule).apply_range(schedule)
            before = isl.Map.lex_lt(timed.get_space().domain())
            violating_times = timed.subtract(before)
            if violating_times.is_empty():
                record_tier_hit("tier4_isl")
                cache_tier4_result("monotone", True, schedule, orig_deps)
                verdict = Verdict(
                    True, None, "schedule is monotone on the dependences"
                )
                _disk_isl_store(dkey, verdict)
                return verdict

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
    verdict = Verdict(
        False,
        pair,
        f"dependence {pair[0]} -> {pair[1]} is not ordered forward by the schedule"
        f"{_at_text(parameters)}"
        if pair
        else "the schedule reorders a dependence",
        parameters,
    )
    _disk_isl_store(dkey, verdict)
    return verdict


# {{{ the questions a typing rule may ask


class _Stated:
    """What every question has: a way to state it for Lean."""

    lean: Any
    #: A function of a refuting verdict that says what refutes the question
    #: in the user's words, or ``None`` for the witness and the description
    #: (see :func:`_refutation`).
    explain: Any

    def lean_obligation(self) -> Any:
        """How Lean is to check this question's fact (see :mod:`lanky.obligations`)."""
        from loopty.verify.obligations import IslOnly

        if self.lean is None:
            return IslOnly().lean_obligation()
        return self.lean(decide(self))


@dataclass(frozen=True)
class Empty(_Stated):
    """Is this set (or map) empty?"""

    obj: Any
    description: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Subset(_Stated):
    """Is every point of ``small`` a point of ``large``?"""

    small: Any
    large: Any
    description: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Bijective(_Stated):
    """Is this map a bijection?"""

    map: Any
    description: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Monotone(_Stated):
    """Does ``schedule`` run every dependence of ``deps`` forward in time?"""

    schedule: Any
    deps: Any
    description: str = ""
    labels: tuple[str, ...] = ()
    lean: Any = field(default=None, compare=False, repr=False)
    explain: Any = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, eq=False)
class AtSizes(_Stated):
    """A question isl cannot ask at every size, asked at each of a few."""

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
    """Render a witness with the names of its coordinates."""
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
                wkey = _disk_isl_key("empty_witness", obj)
                whit = _disk_isl_lookup(wkey)
                if whit is not None:
                    witness, parameters = whit.witness, whit.parameters
                else:
                    witness, parameters = _witness(obj)
                    _disk_isl_store(
                        wkey, Verdict(False, witness, "nonempty", parameters)
                    )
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
    """What refutes ``question``, in words: the labelled witness and the question."""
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
    """What a refutation over a domain a guard left wide adds to its reason."""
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
    """lanky's oracle for the Presburger fragment."""

    name = "isl"

    #: Fact kinds this oracle recognizes even before looking at the term.
    KINDS = ("empty", "subset", "bijective", "monotone")

    def trust_class(self) -> str:
        """``"decision-procedure"``: complete for the fragment, not a kernel."""
        return TRUST_CLASS

    def limits(self) -> dict[str, int]:
        """What one question may use, for ``lanky check --report json``: no clock."""
        return {"operations_per_query": default_isl_max_ops()}

    def can_establish(self, fact: Any) -> bool:
        """Can this oracle decide ``fact``? It settles any claim, one way or another."""
        if isinstance(fact, Claim):
            return True
        if isinstance(getattr(fact, "term", None), IslQuestion):
            return True
        return getattr(fact, "kind", None) in self.KINDS

    def establish(self, fact: Any) -> Any:
        """Decide ``fact``; a refuted one comes back with a witness and a reason."""
        if isinstance(fact, Claim):
            return settle(fact)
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
                **{CAUSE: Cause.TIME_LIMIT.value},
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


def settle(fact: Fact | Claim) -> DecidedFact:
    """``fact`` as isl leaves it: proved, refuted, or undecided with the reason."""
    if isinstance(fact, Claim):
        fact = fact.row
    if fact.status is Status.ASSUMED and isinstance(fact.term, IslQuestion):
        try:
            fact = IslOracle().establish(fact) or fact
        except Exception as exc:  # noqa: BLE001 - undecided, and said why
            fact = fact.with_status(Status.ASSUMED, **why_not(exc))
    return as_decided(fact)
