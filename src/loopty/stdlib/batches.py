"""Cost and execute explicit splits of independent, ordered records.

The caller establishes that a slice is self-contained and chooses its size.
Workers are ordinary synchronous functions on batches. They may implement
different schedules, provided they preserve record count and order.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite

import numpy as np

from loopty.effects import Event
from loopty.execution import ExecutionPlan
from loopty.instructions import Group
from loopty.stdlib.progress import Protocol, handoff


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError("expected a nonnegative integer count")
    return n


@dataclass(frozen=True)
class Link:
    """One directed transfer. Seconds per message and payload bytes per second."""

    latency: float
    bandwidth: float

    def __post_init__(self):
        if not isfinite(self.latency) or self.latency < 0:
            raise ValueError("expected finite nonnegative latency")
        if not isfinite(self.bandwidth) or self.bandwidth <= 0:
            raise ValueError("expected finite positive bandwidth")

    def seconds(self, size: int) -> float:
        return self.latency + _count(size) / self.bandwidth


@dataclass(frozen=True)
class Profile:
    """A measured or hypothetical service for one particular computation.

    Rate is records per second. Limit includes the worker's memory constraint
    expressed in records. Omit links for local or end-to-end measurements.
    """

    rate: float
    limit: int
    startup: float = 0.0
    upload: Link | None = None
    download: Link | None = None

    def __post_init__(self):
        if not isfinite(self.rate) or self.rate <= 0:
            raise ValueError("expected finite positive rate")
        if not isfinite(self.startup) or self.startup < 0:
            raise ValueError("expected finite nonnegative startup")
        _count(self.limit)

    def seconds(self, count: int, *, sent: int, received: int) -> float:
        """One request and response. Byte counts are per record."""
        _count(sent)
        _count(received)
        if _count(count) > self.limit:
            raise ValueError("batch exceeds worker limit")
        if not count:
            return 0.0
        return (
            self.startup
            + count / self.rate
            + (self.upload.seconds(count * sent) if self.upload else 0.0)
            + (self.download.seconds(count * received) if self.download else 0.0)
        )


@dataclass(frozen=True)
class Batch:
    """One contiguous slice per member. Equal cuts leave a member idle."""

    group: Group
    cuts: tuple[int, ...]

    def __post_init__(self):
        cuts = tuple(map(_count, self.cuts))
        if (
            len(cuts) != len(self.group.members) + 1
            or cuts[0] != 0
            or tuple(sorted(cuts)) != cuts
        ):
            raise ValueError("expected ordered cuts from zero, one slice per worker")
        object.__setattr__(self, "cuts", cuts)

    @property
    def active(self) -> dict[str, slice]:
        return {
            member: slice(a, b)
            for member, a, b in zip(
                self.group.members, self.cuts[:-1], self.cuts[1:], strict=True
            )
            if a < b
        }

    def seconds(self, profiles: Mapping[str, Profile], **sizes: int) -> float:
        """Estimate elapsed time assuming independent concurrent connections."""
        costs = (
            profiles[m].seconds(s.stop - s.start, **sizes)
            for m, s in self.active.items()
        )
        return max(costs, default=0.0)

    def protocol(self, name: str = "batch") -> Protocol:
        """Each client sends a private slice, runs the worker and receives it."""
        if not name.isidentifier():
            raise ValueError("choose a batch identifier")
        protocol = Protocol(ExecutionPlan(()))
        for i, (worker, part) in enumerate(self.active.items()):
            key = f"{name}/{part.start}-{part.stop}"
            client = f"{name}/client/{i}"
            if client in self.group.members:
                raise ValueError("client name conflicts with worker")
            send = Event(
                key + "/send",
                client,
                reads=(key + "/input",),
                writes=(key + "/local",),
                asynchronous=True,
            )
            run = Event(
                key + "/run", worker, reads=send.writes, writes=(key + "/result",)
            )
            get = Event(
                key + "/return",
                worker,
                reads=run.writes,
                writes=(key + "/output",),
                asynchronous=True,
            )
            protocol = (
                protocol.then(handoff(send, receiver=worker))
                .then(Protocol(ExecutionPlan((run,))))
                .then(handoff(get, receiver=client))
            )
        protocol.check().require()
        return protocol

    def run(
        self,
        data: np.ndarray,
        workers: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    ) -> np.ndarray:
        """Run same-shape transformations concurrently and gather in input order.

        Each worker gets an isolated copy. A failed call never publishes a
        partial result. Adapters must complete transfers before returning.
        """
        if (
            not isinstance(data, np.ndarray)
            or data.ndim == 0
            or len(data) != self.cuts[-1]
            or data.dtype.hasobject
        ):
            raise ValueError("expected one fixed-width row per input record")
        self.protocol()
        jobs = [(workers[m], s) for m, s in self.active.items()]
        if not all(callable(f) for f, _ in jobs):
            raise TypeError("expected worker functions")
        result = np.empty_like(data)
        if jobs:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                pending = [
                    (pool.submit(f, data[s].copy(order="C")), s) for f, s in jobs
                ]
                for future, s in pending:
                    value = future.result()
                    if (
                        not isinstance(value, np.ndarray)
                        or value.shape != data[s].shape
                        or value.dtype != data.dtype
                    ):
                        raise ValueError("worker changed batch shape or dtype")
                    result[s] = value
        return result
