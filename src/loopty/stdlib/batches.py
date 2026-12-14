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
from types import MappingProxyType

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

    def bind(self, workers: Mapping[str, Callable]) -> BoundBatch:
        """Use a batch of devices as one callable worker of a larger batch."""
        return BoundBatch(self, workers)

    def run(
        self,
        data: np.ndarray,
        workers: Mapping[str, Callable[[np.ndarray], np.ndarray]],
        *,
        reschedule: Callable[[str, slice, tuple[str, ...]], str] | None = None,
    ) -> np.ndarray:
        """Run same-shape transformations concurrently and gather in input order.

        Each worker gets an isolated copy. A failed call never publishes a
        partial result. Adapters must complete transfers before returning.

        For pure independent work only, supply reschedule(failed, part, live).
        After the initial concurrent round, replay a lost slice on the live
        worker it names. Live includes idle group members with adapters.
        Each ConnectionError or TimeoutError retires that worker for the
        remainder of this call. A late reply might mean the computation ran
        twice. The first-round protocol does not model failures or retries.
        Adapters must enforce their own deadlines.
        """
        if (
            not isinstance(data, np.ndarray)
            or data.ndim == 0
            or len(data) != self.cuts[-1]
            or data.dtype.hasobject
        ):
            raise ValueError("expected one fixed-width row per input record")
        self.protocol()
        if reschedule is not None and not callable(reschedule):
            raise TypeError("expected a rescheduling function")
        live = {m: workers[m] for m in self.group.members if m in workers}
        active = self.active
        if not all(callable(live[m]) for m in active):
            raise TypeError("expected worker functions")
        result = np.empty_like(data)

        def commit(s, value):
            if (
                not isinstance(value, np.ndarray)
                or value.shape != data[s].shape
                or value.dtype != data.dtype
            ):
                raise ValueError("worker changed batch shape or dtype")
            result[s] = value

        lost = []
        if active:
            with ThreadPoolExecutor(max_workers=len(active)) as pool:
                pending = {
                    m: pool.submit(live[m], data[s].copy(order="C"))
                    for m, s in active.items()
                }
                for m, s in active.items():
                    try:
                        value = pending[m].result()
                    except (ConnectionError, TimeoutError) as error:
                        if reschedule is None:
                            raise
                        del live[m]
                        lost.append((m, s, error))
                    else:
                        commit(s, value)
        # Gather the whole first round before a retry. Thus no two requests
        # use the same live worker at once, even if several peers failed.
        for failed, s, error in lost:
            while live:
                target = reschedule(failed, s, tuple(live))
                if target not in live:
                    raise ValueError("choose a live worker")
                try:
                    value = live[target](data[s].copy(order="C"))
                except (ConnectionError, TimeoutError) as exc:
                    del live[target]
                    failed, error = target, exc
                else:
                    commit(s, value)
                    break
            else:
                raise ConnectionError("no live worker remains") from error
        return result


@dataclass(frozen=True)
class BoundBatch:
    """Nested batches use coordinates relative to their parent slice."""

    batch: Batch
    workers: Mapping[str, Callable]

    def __post_init__(self):
        bound = {}
        for member, part in self.batch.active.items():
            f = self.workers[member]
            if not callable(f):
                raise TypeError("expected worker functions")
            if isinstance(f, BoundBatch) and f.batch.cuts[-1] != part.stop - part.start:
                raise ValueError(f"{member} cuts must cover its parent slice")
            bound[member] = f
        object.__setattr__(self, "workers", MappingProxyType(bound))

    def __call__(self, data: np.ndarray) -> np.ndarray:
        return self.batch.run(data, self.workers)

    @property
    def leaves(self) -> dict[tuple[str, ...], slice]:
        """Global input interval assigned to each active path of worker names."""
        result = {}
        for member, part in self.batch.active.items():
            f = self.workers[member]
            if isinstance(f, BoundBatch):
                for path, span in f.leaves.items():
                    result[member, *path] = slice(
                        part.start + span.start, part.start + span.stop
                    )
            else:
                result[member,] = part
        return result
