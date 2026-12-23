"""Realize one checked pipeline using OpenCL completion events and NumPy."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from examples.execution.mixed import square

from loopty import Schedule
from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.execution import call_event

schedule = Schedule(square, target="opencl").on_groups(square.i)
issue = replace(call_event("square", "queue", schedule), asynchronous=True)
plan = ExecutionPlan(
    (
        Event("upload", "queue", reads=("source",), writes=("x",)),
        issue,
        Event("wait", "host", completes=("square",)),
        Event("download", "host", reads=("y",), writes=("result",)),
        Event("sum", "host", reads=("result",), writes=("total",)),
    ),
    (Sync("square", "wait", participants=("queue", "host")),),
)


def opencl(candidate):
    """A deliberately narrow adapter. Every event has a fixed implementation."""
    if candidate.events != plan.events or candidate.syncs != plan.syncs:
        raise ValueError("this example implements only the displayed pipeline")

    import pyopencl as cl
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    launch = schedule.compiled(queue)

    def run(source):
        x = ca.to_device(queue, source)
        y = ca.empty_like(x)
        launch(x=x, y=y)
        launch.last_event.wait()
        result = y.get()
        return np.sum(result)

    return run


if __name__ == "__main__":
    print(plan.lower(opencl)(np.arange(7, dtype=float)))
