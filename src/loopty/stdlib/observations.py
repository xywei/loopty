"""Compare chosen observations and inspect existing ledger dependencies."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Protocol

import numpy as np
from lanky.ledger import Fact, Ledger, Support

from loopty.tolerance import TOLERANCE, disagreement


@dataclass(frozen=True)
class Dependencies:
    fact: Fact
    support: Support
    reached: tuple[Fact, ...]
    missing: tuple[str, ...]
    _parent: Mapping[str, str | None]

    def path_to(self, prerequisite: str) -> tuple[str, ...]:
        """One shortest citation path, including both endpoints."""
        path = []
        key: str | None = prerequisite
        while key is not None:
            path.append(key)
            key = self._parent[key]
        return tuple(reversed(path))


def dependencies(facts: Iterable[Fact], target_id: str) -> Dependencies:
    """Follow rests_on links and retain Lanky's scoped support verdict."""
    ledger = Ledger(facts)
    target = ledger[target_id]
    parent: dict[str, str | None] = {target_id: None}
    pending = deque([target_id])
    missing = []
    while pending:
        key = pending.popleft()
        if key not in ledger:
            missing.append(key)
            continue
        for child in ledger[key].rests_on:
            if child not in parent:
                parent[child] = key
                pending.append(child)
    return Dependencies(
        target,
        ledger.support(target),
        tuple(ledger[k] for k in parent if k in ledger),
        tuple(missing),
        MappingProxyType(parent),
    )


class Result(Protocol):
    @property
    def equal(self) -> bool: ...


@dataclass(frozen=True)
class Report:
    results: Mapping[str, Result]

    @property
    def equal(self) -> bool:
        return all(result.equal for result in self.results.values())


def compare[T](left: T, right: T, **checks: Callable[[T, T], Result]) -> Report:
    """Apply every named comparison. Unsupported checks propagate their errors."""
    if not checks:
        raise ValueError("supply at least one comparison")
    results = {name: check(left, right) for name, check in checks.items()}
    for name, result in results.items():
        if type(getattr(result, "equal", None)) is not bool:
            raise TypeError(f"{name} must return a result with boolean .equal")
    return Report(MappingProxyType(results))


@dataclass(frozen=True)
class Difference:
    at: object
    left: object
    right: object


@dataclass(frozen=True)
class ValueComparison:
    witness: Difference | None = None

    @property
    def equal(self) -> bool:
        return self.witness is None


def compare_outputs(got, want, *, exactness: str) -> ValueComparison:
    """Observe two numerical arrays using the same policy as Loopty runs."""
    if exactness not in TOLERANCE:
        raise ValueError(f"unknown exactness {exactness!r}")
    got, want = np.asarray(got), np.asarray(want)
    if got.shape != want.shape:
        return ValueComparison(Difference("shape", got.shape, want.shape))
    if got.dtype != want.dtype:
        return ValueComparison(Difference("dtype", got.dtype, want.dtype))
    if got.dtype.kind not in "biufc":
        raise TypeError("expected numeric or boolean arrays")
    mask = disagreement(got, want, exactness)
    if not mask.any():
        return ValueComparison()
    index = np.unravel_index(mask.argmax(), mask.shape)
    return ValueComparison(Difference(index, got[index], want[index]))


def _rational(value) -> Fraction:
    if type(value) not in (int, Fraction):
        raise TypeError("exact values must be Python integers or fractions")
    return Fraction(value)


def compare_rational(
    left, right, *, points: Iterable[tuple[int | Fraction, ...]]
) -> ValueComparison:
    """Compare two exact scalar functions at a finite set of rational arguments."""
    seen = False
    for point in points:
        seen = True
        args = tuple(map(_rational, point))
        a = _rational(left(*args))
        b = _rational(right(*args))
        if a != b:
            return ValueComparison(Difference(args, a, b))
    if not seen:
        raise ValueError("supply a nonempty finite domain")
    return ValueComparison()


class SupportIndex:
    """Incremental Lanky support verdicts for successive collections of facts.

    A replacement fact, even with the same id, invalidates all its dependents.
    Snapshot the mutable provenance fields used by Ledger.support as well.
    This caches only strength/assumption reports, never an oracle decision.
    """

    def __init__(self, facts: Iterable[Fact], *, previous: SupportIndex | None = None):
        ledger = Ledger(facts)
        self._facts = {f.id: f for f in ledger}
        self._scope = {
            f.id: (
                f.is_heuristic,
                f.provenance.get("runtime_check") is True,
                tuple(f.provenance.get("passed_runtime_checks", ())),
            )
            for f in ledger
        }
        changed = set(self._facts)
        if previous is not None:
            changed.update(previous._facts)
            changed = {
                k
                for k in changed
                if self._facts.get(k) is not previous._facts.get(k)
                or self._scope.get(k) != previous._scope.get(k)
            }
            users: dict[str, set[str]] = {}
            for fact in ledger:
                for key in fact.rests_on:
                    users.setdefault(key, set()).add(fact.id)
            pending = list(changed)
            while pending:
                for user in users.get(pending.pop(), ()):
                    if user not in changed:
                        changed.add(user)
                        pending.append(user)

        self.reused = frozenset(self._facts.keys() - changed)
        self.invalidated = frozenset(
            previous._facts.keys() & changed if previous else ()
        )
        self.support = MappingProxyType(
            {
                k: previous.support[k] if k in self.reused else ledger.support(k)
                for k in self._facts
            }
        )

    def refresh(self, facts: Iterable[Fact]) -> SupportIndex:
        return SupportIndex(facts, previous=self)


def _finite_fraction(value) -> Fraction:
    if isinstance(value, np.integer):
        return Fraction(int(value))
    if isinstance(value, float | np.floating):
        if not np.isfinite(value):
            raise ValueError("expected a finite number")
        return Fraction(*value.as_integer_ratio())
    return _rational(value)


@dataclass(frozen=True, kw_only=True)
class ErrorBudget:
    """A numerical check on a finite sample against a fixed reference.

    Compare each value to an exact rational or a machine number, with
    abs(error) <= atol + rtol * abs(reference). Use exact arithmetic in
    the comparison itself, even if subtracting two floats would overflow.
    This is for small verification samples, outside a timed loop. It does
    not change a schedule's own arithmetic permissions or certify a domain.
    """

    atol: float | Fraction = 0
    rtol: float | Fraction = 0

    def __post_init__(self):
        for bound in (self.atol, self.rtol):
            if _finite_fraction(bound) < 0:
                raise ValueError("tolerances must be nonnegative")

    def __call__(self, got, want) -> ValueComparison:
        a, b = np.asarray(got, dtype=object), np.asarray(want, dtype=object)
        if a.shape != b.shape:
            return ValueComparison(Difference("shape", a.shape, b.shape))
        if not a.size:
            raise ValueError("provide a nonempty verification sample")
        absolute = _finite_fraction(self.atol)
        relative = _finite_fraction(self.rtol)
        for i in np.ndindex(a.shape):
            try:
                x, y = _finite_fraction(a[i]), _finite_fraction(b[i])
            except ValueError:
                return ValueComparison(Difference(i, a[i], b[i]))
            if abs(x - y) > absolute + relative * abs(y):
                return ValueComparison(Difference(i, a[i], b[i]))
        return ValueComparison()

    def against(self, reference, *, observe: Callable):
        """For preserving(), check each new schedule against the same reference.

        Compare to the specified result even if an earlier edit already used
        part of the budget. Observe must return the result for that same sample.
        """
        expected = np.array(reference, dtype=object, copy=True)

        def check(_before, after):
            return self(observe(after), expected)

        return check
