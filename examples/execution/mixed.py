"""A copy, a compiled kernel and a library call on a shared set of arrays."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.execution import call_event, host


@kernel
def square(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = x[i] * x[i]


schedule = Schedule(square)
plan = ExecutionPlan(
    (
        Event("copy", "io", reads=("source",), writes=("x",)),
        call_event("square", "worker", schedule),
        Event("sum", "worker", reads=("y",), writes=("total",)),
    ),
    (Sync("copy", "square", participants=("io", "worker"), resources=("x",)),),
)
broken = replace(plan, syncs=())


def bindings(kernel_call=schedule):
    return host(
        {
            "copy": lambda source, x: np.copyto(x, source),
            "square": kernel_call,
            "sum": lambda y, total: np.sum(y, out=total),
        }
    )


if __name__ == "__main__":
    run = plan.lower(bindings(schedule.split(square.i, 4)))
    a = np.arange(7, dtype=float)
    result = np.empty(())
    run(source=a, x=np.empty_like(a), y=np.empty_like(a), total=result)
    print(result)
    print(broken.check().witness)
