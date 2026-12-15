"""Cooperative copies and reads of a finite sequence through rotating slots."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from itertools import chain

from loopty.effects import Event, Sync
from loopty.execution import ExecutionPlan
from loopty.stdlib.opencl_staging import Pipeline as Pipeline
from loopty.stdlib.physical import View


@dataclass(frozen=True)
class Rotation:
    """Issue one asynchronous copy per tick and read it after stages - 1 ticks.

    All workers follow the same loop, synchronizing at team barriers.
    A visibility barrier follows the wait. With one or more spare slots the
    next such barrier also protects the previous read against slot reuse.
    """

    stages: int
    slots: int

    def __post_init__(self):
        if type(self.stages) is not int or not 1 <= self.stages:
            raise ValueError("stages must be a positive integer")
        if type(self.slots) is not int or self.slots < self.stages:
            raise ValueError("need at least one slot per stage")

    @property
    def wait_depth(self) -> int:
        """How many newer groups may remain outstanding after the wait."""
        return self.stages - 1

    @property
    def release_barrier(self) -> bool:
        """Whether a second barrier is needed immediately after each read."""
        return self.slots == self.stages

    def read_slot(self, tick: int) -> int:
        """Physical slot to read, counting ticks from zero."""
        if type(tick) is not int or tick < self.wait_depth:
            raise ValueError("no read during warmup")
        return (tick - self.wait_depth) % self.slots

    def plan(
        self,
        count: int,
        *,
        name: str = "ring",
        source: View | None = None,
        scratch: View | None = None,
    ) -> ExecutionPlan:
        """Describe one team. Both views count whole panels of the same size.

        Use distinct names for independently scheduled teams. Reusing the
        same physical View across plans exposes conflicts to ExecutionPlan.
        Each copy reads one immutable input panel and fills a disjoint slot.
        The read event covers all workers' uses of the slot, synchronously.
        """
        ticks = self._ticks(count)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("supply a nonempty name")
        if source is None:
            source = View(f"{name}/input")
        if scratch is None:
            scratch = View(f"{name}/scratch")
        if not isinstance(source, View) or not isinstance(scratch, View):
            raise TypeError("expected physical views in units of panels")
        if (
            source.allocation == scratch.allocation
            and count
            and (
                source.base < scratch.base + self.slots
                and scratch.base < source.base + count
            )
        ):
            raise ValueError("source overlaps rotating scratch slots")

        # Each worker performs both roles. Distinct agents model a writer
        # and a different reader so local order alone cannot imply a handoff.
        writer, reader = team = (f"{name}/writer", f"{name}/reader")
        events, edges = [], []
        for tick in ticks:
            if tick < count:
                events.append(
                    Event(
                        f"{name}/copy/{tick}",
                        writer,
                        asynchronous=True,
                        reads=source.resources([tick]),
                        writes=scratch.resources([tick % self.slots]),
                    )
                )
            if tick < self.wait_depth:
                continue
            # A tick beyond the last copy still advances the wait queue.
            panel = tick - self.wait_depth
            wait = Event(
                f"{name}/wait/{panel}", writer, completes=(f"{name}/copy/{panel}",)
            )
            read = Event(
                f"{name}/read/{panel}",
                reader,
                reads=scratch.resources([self.read_slot(tick)]),
            )
            events.extend((wait, read))
            edges.append(Sync(wait.name, read.name, participants=team, endpoints=team))
            # Project the barrier onto the two roles. A post-read barrier
            # protects this read. The pre-read barrier protects the last one.
            protected = panel if self.release_barrier else panel - 1
            if protected >= 0 and tick + 1 < count:
                edges.append(
                    Sync(
                        f"{name}/read/{protected}",
                        f"{name}/copy/{tick + 1}",
                        participants=team,
                        endpoints=(reader, writer),
                    )
                )
        return ExecutionPlan(events, edges)

    def _ticks(self, count: int):
        # Skip empty warmup ticks for inputs shorter than the wait depth.
        if type(count) is not int or count < 0:
            raise ValueError("expected a nonnegative integer count")
        return chain(
            range(min(count, self.wait_depth)),
            range(self.wait_depth, count + self.wait_depth),
        )

    def run(
        self,
        count: int,
        *,
        issue: Callable[[int, int], Future],
        consume: Callable[[int, int], None],
    ) -> None:
        """Execute the same rotation with asynchronous copies on the host.

        issue(panel, slot) starts filling the slot and returns a Future
        that finishes when the data is visible. If issue raises, it must
        leave no untracked work. consume(panel, slot) reads synchronously.
        The caller owns disjoint buffers and any executor. Return only
        after all accepted requests terminate, including on failure.

        Unlike plan(), this streams arbitrarily many panels in O(stages)
        space. Host program order also protects reads with spare slots.
        """
        pending = {}
        try:
            for tick in self._ticks(count):
                if tick < count:
                    request = issue(tick, tick % self.slots)
                    if not isinstance(request, Future):
                        raise TypeError("issue must return a concurrent.futures.Future")
                    pending[tick] = request
                if tick >= self.wait_depth:
                    panel = tick - self.wait_depth
                    pending[panel].result()
                    del pending[panel]
                    consume(panel, self.read_slot(tick))
        finally:
            # Preserve the original error while draining other copies.
            for request in pending.values():
                with suppress(CancelledError):
                    request.exception()

    def prefetch[T](
        self,
        count: int,
        *,
        fetch: Callable[[int], T],
        consume: Callable[[int, T], None],
    ) -> None:
        """Overlap ordered calls to one blocking link with local consumption.

        At most stages transfers can be queued, running or awaiting consumption.
        One background thread owns fetch, so a single synchronous connection is
        enough. Give each panel its own storage and finish all uses in consume.
        A failed operation drains accepted transfers before returning control.
        """
        pending = {}
        with ThreadPoolExecutor(max_workers=1) as link:

            def issue(i, slot):
                pending[slot] = link.submit(fetch, i)
                return pending[slot]

            def read(i, slot):
                consume(i, pending.pop(slot).result())

            self.run(count, issue=issue, consume=read)
