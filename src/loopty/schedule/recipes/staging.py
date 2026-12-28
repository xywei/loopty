"""Cooperative copies and reads of a finite sequence through rotating slots."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING

from loopty.schedule.recipes._common import check_int, check_name
from loopty.schedule.recipes.opencl_staging import Pipeline as Pipeline

if TYPE_CHECKING:
    from loopty.pipeline.execution import ExecutionPlan
    from loopty.runtime.physical import View


@dataclass(frozen=True)
class Rotation:
    """Issue one asynchronous copy per tick and read it after stages - 1 ticks."""

    stages: int
    slots: int

    def __post_init__(self):
        check_int(self.stages, "stages must be a positive integer", lo=1)
        check_int(self.slots, "need at least one slot per stage", lo=self.stages)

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
        return (
            check_int(tick, "no read during warmup", lo=self.wait_depth)
            - self.wait_depth
        ) % self.slots

    def plan(
        self,
        count: int,
        *,
        name: str = "ring",
        source: View | None = None,
        scratch: View | None = None,
    ) -> ExecutionPlan:
        """Describe one team. Both views count whole panels of the same size."""
        from loopty.pipeline.effects import Event, Sync
        from loopty.pipeline.execution import ExecutionPlan
        from loopty.runtime.physical import View

        ticks = self._ticks(count)
        check_name(name, "supply a nonempty name")
        source = View(f"{name}/input") if source is None else source
        scratch = View(f"{name}/scratch") if scratch is None else scratch
        if not isinstance(source, View) or not isinstance(scratch, View):
            raise TypeError("expected physical views in units of panels")
        if (
            source.allocation == scratch.allocation
            and count
            and source.base < scratch.base + self.slots
            and scratch.base < source.base + count
        ):
            raise ValueError("source overlaps rotating scratch slots")

        writer, reader = team = (f"{name}/writer", f"{name}/reader")
        events, edges = [], []
        for tick in ticks:
            if tick < count:
                events.append(
                    Event(
                        f"{name}/copy/{tick}", writer, asynchronous=True,
                        reads=source.resources([tick]),
                        writes=scratch.resources([tick % self.slots]),
                    )
                )
            if tick < self.wait_depth:
                continue
            panel = tick - self.wait_depth
            wait = Event(
                f"{name}/wait/{panel}", writer, completes=(f"{name}/copy/{panel}",)
            )
            read = Event(
                f"{name}/read/{panel}", reader,
                reads=scratch.resources([self.read_slot(tick)]),
            )
            events.extend((wait, read))
            edges.append(Sync(wait.name, read.name, participants=team, endpoints=team))
            protected = panel if self.release_barrier else panel - 1
            if protected >= 0 and tick + 1 < count:
                edges.append(
                    Sync(
                        f"{name}/read/{protected}", f"{name}/copy/{tick + 1}",
                        participants=team, endpoints=(reader, writer),
                    )
                )
        return ExecutionPlan(events, edges)

    def _ticks(self, count: int):
        check_int(count, "expected a nonnegative integer count")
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
        """Execute the same rotation with asynchronous copies on the host."""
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
        """Overlap ordered calls to one blocking link with local consumption."""
        pending = {}
        with ThreadPoolExecutor(max_workers=1) as link:

            def issue(i, slot):
                pending[slot] = link.submit(fetch, i)
                return pending[slot]

            self.run(
                count,
                issue=issue,
                consume=lambda i, slot: consume(i, pending.pop(slot).result()),
            )
