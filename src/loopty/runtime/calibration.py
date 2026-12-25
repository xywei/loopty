"""Fit batch profiles to stage timings observed on the coordinator."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from statistics import median
from time import perf_counter

from loopty.runtime._common import check_int, check_name, check_real
from loopty.runtime.batches import Link, Profile


@dataclass(frozen=True)
class Sample:
    """Seconds spent processing one batch. Omit both transfers for local calls."""

    rows: int
    compute: float
    upload: float | None = None
    download: float | None = None

    def __post_init__(self):
        check_int(self.rows, "expected a positive integer size", lo=1)
        if (self.upload is None) != (self.download is None):
            raise ValueError("measure both directions or neither")
        for t in (self.compute, self.upload, self.download):
            if t is not None:
                check_real(t, "expected finite nonnegative seconds", strict=False)


def measure(worker, operation: str, data, *, clock=perf_counter):
    """Return ``(sample, result)`` for one put/apply/get/release cycle."""
    start = clock()
    handle = worker.put(data)
    try:
        uploaded = clock()
        worker.apply(operation, handle)
        computed = clock()
        result = worker.get(handle)
    except BaseException as error:
        try:
            worker.release(handle)
        except Exception as cleanup:
            error.add_note(f"could not release calibration buffer: {cleanup}")
        raise
    worker.release(handle)
    finished = clock()
    return Sample(
        len(data), computed - uploaded, uploaded - start, finished - computed
    ), result


def _fit(samples, field):
    groups = defaultdict(list)
    for s in samples:
        groups[s.rows].append(getattr(s, field))
    points = sorted((n, median(times)) for n, times in groups.items())
    if len(points) < 2:
        raise ValueError("need at least two different batch sizes")
    slope = median((b - a) / (j - i) for (i, a), (j, b) in combinations(points, 2))
    if slope <= 0:
        raise ValueError(f"no positive {field} slope, try wider sizes or more repeats")
    return max(median(t - n * slope for n, t in points), 0.0), slope


def fit(
    samples: Iterable[Sample], *, limit: int, sent: int = 8, received: int = 8
) -> Profile:
    """Fit one workload on one worker using median pairwise slopes."""
    series = tuple(samples)
    if len({s.upload is None for s in series}) > 1:
        raise ValueError("cannot mix local and transferred samples")
    fixed, seconds = _fit(series, "compute")
    if series[0].upload is None:
        return Profile(1 / seconds, limit, fixed)

    def link(field, size):
        check_int(size, "expected positive bytes per record", lo=1)
        latency, slope = _fit(series, field)
        return Link(latency, size / slope)

    return Profile(
        1 / seconds, limit, fixed, link("upload", sent), link("download", received)
    )


@dataclass(frozen=True)
class Timings:
    """Complete elapsed times for one fixed plan, one value per trial."""

    plan: str
    seconds: tuple[float, ...]

    def __post_init__(self):
        values = tuple(self.seconds)
        check_name(self.plan, "supply a plan identifier")
        if not values:
            raise ValueError("expected nonnegative finite elapsed times")
        for t in values:
            check_real(t, "expected nonnegative finite elapsed times")
        object.__setattr__(self, "seconds", values)

    def quantile(self, probability: float) -> float:
        """Nearest rank. Half of four observations selects the second."""
        from fractions import Fraction
        from math import ceil

        if type(probability) not in (int, float) or not 0 < probability <= 1:
            raise ValueError("expected a probability in (0, 1]")
        return sorted(self.seconds)[
            ceil(Fraction(str(probability)) * len(self.seconds)) - 1
        ]

    def miss_rate(self, deadline: float) -> float:
        """Fraction strictly later than the supplied deadline in seconds."""
        check_real(deadline, "expected a nonnegative finite deadline")
        return sum(t > deadline for t in self.seconds) / len(self.seconds)
