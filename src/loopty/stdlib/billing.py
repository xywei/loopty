"""Pure arithmetic for reservations. No discovery, credentials or purchases.

All prices use billionths of a dollar. Round each reservation up once.
Durations include any billed setup and cleanup. Concurrent reservations
cost the sum of their individual bills, even when their times overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

SECOND = 1_000_000_000
HOUR = 3600 * SECOND


def _count(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return value


def _ceil(n, d):
    return (n + d - 1) // d


@dataclass(frozen=True)
class Rate:
    """Price of one reserved bundle, including any per-use charges."""

    nano_usd_per_hour: int
    quantum_ns: int = 1
    minimum_ns: int = 0
    fixed_nano_usd: int = 0

    def __post_init__(self):
        _count(self.nano_usd_per_hour)
        _count(self.quantum_ns, 1)
        _count(self.minimum_ns)
        _count(self.fixed_nano_usd)

    def charge(self, elapsed_ns):
        ticks = _ceil(max(_count(elapsed_ns), self.minimum_ns), self.quantum_ns)
        return self.fixed_nano_usd + _ceil(
            ticks * self.quantum_ns * self.nano_usd_per_hour, HOUR
        )


@dataclass(frozen=True)
class Offer:
    """An expiring snapshot. Multiple offers may draw on one quota pool."""

    name: str
    rate: Rate
    available: int
    pool: str
    units: int
    usable_bytes: int
    observed: int
    expires: int

    def __post_init__(self):
        if not all(isinstance(s, str) and s.strip() for s in (self.name, self.pool)):
            raise ValueError("expected offer and pool names")
        if not isinstance(self.rate, Rate):
            raise TypeError("expected a Rate")
        _count(self.available)
        _count(self.units, 1)
        _count(self.usable_bytes)
        _count(self.expires, _count(self.observed) + 1)


@dataclass(frozen=True)
class Reservation:
    """One instance in a simultaneous launch, with a peak live byte count."""

    offer: Offer
    duration_ns: int
    peak_bytes: int

    def __post_init__(self):
        if not isinstance(self.offer, Offer):
            raise TypeError("expected an Offer")
        _count(self.duration_ns, 1)
        _count(self.peak_bytes)


def quote(reservations, *, now, quotas, deadline_ns, cap_nano_usd):
    """Validate a concurrent launch at a Unix timestamp and return nano-USD.

    Expiry limits when an offer may be accepted. The quoted rate is assumed
    fixed for the reservation. A cap checks this estimate only.
    """
    _count(now)
    _count(deadline_ns)
    _count(cap_nano_usd)
    offers = {}
    used = {}
    counts = {}
    total = 0
    for request in reservations:
        offer = request.offer
        if offers.setdefault(offer.name, offer) != offer:
            raise ValueError("inconsistent offer")
        if not offer.observed <= now < offer.expires:
            raise ValueError("offer outside validity window")
        if request.duration_ns > deadline_ns or request.peak_bytes > offer.usable_bytes:
            raise ValueError("deadline or memory exceeded")
        counts[offer.name] = counts.get(offer.name, 0) + 1
        used[offer.pool] = used.get(offer.pool, 0) + offer.units
        if counts[offer.name] > offer.available or used[offer.pool] > _count(
            quotas.get(offer.pool, 0)
        ):
            raise ValueError("availability or shared quota exceeded")
        total += offer.rate.charge(request.duration_ns)
    if not offers or total > cap_nano_usd:
        raise ValueError("empty plan or spend cap exceeded")
    return total


@dataclass(frozen=True)
class Receipt:
    """Measured lifetime of a reservation, including failed attempts."""

    offer: Offer
    elapsed_ns: int
    failed: bool

    def __post_init__(self):
        if not isinstance(self.offer, Offer) or type(self.failed) is not bool:
            raise ValueError("expected an offer and outcome")
        _count(self.elapsed_ns)

    def cost(self, rate: Rate | None = None):
        """Replay the same lifetime at another price or billing granularity."""
        return (rate or self.offer.rate).charge(self.elapsed_ns)


class Market:
    """Meter local experiments as simulated rentals. Single coordinator.

    Use a fresh market per budget. A booking checks predicted time, storage
    and cost first. The clock spans setup through cleanup inside the context.
    An overrun is charged in full and reduces remaining budget. This simulator
    has no infrastructure access and imposes no physical spending limit.
    """

    def __init__(self, *, quotas, cap_nano_usd, clock=None, wall=None):
        from time import perf_counter_ns, time

        self._clock = clock or perf_counter_ns
        self._wall = wall or (lambda: int(time()))
        self._quotas = dict(quotas)
        self._cap = _count(cap_nano_usd)
        self._receipts = []
        self._active = False

    @property
    def receipts(self):
        return tuple(self._receipts)

    @property
    def remaining(self):
        return self._cap - sum(r.cost() for r in self._receipts)

    def reserve(self, *requests, deadline_ns):
        """Start a concurrent group, billed until the group is released."""
        from contextlib import contextmanager

        @contextmanager
        def group():
            if self._active or self.remaining < 0:
                raise ValueError("another reservation active or cap exceeded")
            # All instances stay booked for the full predicted makespan.
            longest = max((r.duration_ns for r in requests), default=0)
            quote(
                [Reservation(r.offer, longest, r.peak_bytes) for r in requests],
                now=self._wall(),
                quotas=self._quotas,
                deadline_ns=deadline_ns,
                cap_nano_usd=self.remaining,
            )
            start = self._clock()
            self._active = True
            failed = True
            try:
                yield
                failed = False
            finally:
                self._active = False
                elapsed = self._clock() - start
                self._receipts.extend(
                    Receipt(r.offer, elapsed, failed) for r in requests
                )

        return group()
