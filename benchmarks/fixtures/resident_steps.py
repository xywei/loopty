"""resident steps. Keep a two-dimensional heat simulation on a worker.

Run python resident_steps.py with NumPy, Loopty, Lanky and a C compiler.
Add --ssh lab to use a configured worker with this file installed.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.progress import Protocol
from loopty.stdlib.workers import Worker, resident, serve


# 1. A heater injects a small amount of heat at the center of a plate.
# The whole plate begins at zero and its edges stay cold.
@kernel
def heat(
    plate: Arr[Fin[h], Fin[w], Real],
    source: Arr[Fin[h], Fin[w], Real],
    hot: Arr[Fin[h], Fin[w], Real],
):
    for i, j in hot.dom:
        hot[i, j] = plate[i, j] + source[i, j]


# 2. Each interior point retains half its heat. Four neighbors each
# contribute one eighth. Keep the heated snapshot intact for all reads.
@kernel
def spread(
    hot: Arr[Fin[h], Fin[w], Real],
    plate: Arr[Fin[h], Fin[w], Real],
):
    for i, j in plate.dom:
        if i > 0 and i + 1 < plate.dom.size and j > 0 and j + 1 < plate.dom[i].size:
            plate[i, j] = (
                hot[i, j] * 4.0
                + hot[i - 1, j]
                + hot[i + 1, j]
                + hot[i, j - 1]
                + hot[i, j + 1]
            ) / 8.0


def plan():
    # A tile of two rows and four columns can be visited together since
    # each point reads from hot and writes to its own position in plate.
    return Schedule(spread).tile(spread.i, spread.j, 2, 4)


def native():
    warm = Schedule(heat).compiled()
    mix = plan().compiled()

    def add(plate, source):
        hot = np.empty_like(plate)
        warm(plate=plate, source=source, hot=hot)
        return hot

    def diffuse(hot):
        plate = np.zeros_like(hot)
        mix(hot=hot, plate=plate)
        return plate

    return {"heat": add, "spread": diffuse}


# 3. An event reads its operands in order. The first operand of heat
# comes from the preceding spread, or the original input on round zero.
def simulation(steps):
    events, operations = [], {}
    for t in range(steps):
        for op, inputs, output in [
            ("heat", ("plate", "source"), "hot"),
            ("spread", ("hot",), "plate"),
        ]:
            name = f"{op}/{t}"
            events.append(Event(name, "lab", reads=inputs, writes=(output,)))
            operations[name] = op
    return ExecutionPlan(tuple(events)), operations


def walkthrough():
    for i, j in ((3, 4), (1, 1), (5, 7)):
        yield plan().explain(point={"i": i, "j": j}, sizes={"h": 7, "w": 9})


def timelines():
    yield "Two updates", Protocol(simulation(2)[0])


def evolve(w, initial, source, steps):
    # 4. Upload each array once. The execution adapter keeps intermediate
    # arrays on the worker and frees them after their final consumer.
    graph, ops = simulation(steps)
    run = graph.lower(resident(w, ops, outputs=("plate",)))
    start, heater = w.put(initial), w.put(source)
    final = run(plate=start, source=heater)["plate"]
    result = w.get(final)
    # Inputs are borrowed. We still own them after the simulation.
    for ref in (start, heater, final):
        w.release(ref)
    return result


def check(host=None):
    source = np.zeros((7, 9))
    source[3, 4] = 1.0
    initial = np.zeros_like(source)
    steps = 5
    with Worker(__file__, host=host).connect() as w:
        result = evolve(w, initial, source, steps)
        assert w.sent_bytes == 2 * initial.nbytes
        assert w.received_bytes == result.nbytes
        print("Bytes sent and received", w.sent_bytes, w.received_bytes)

    # 5. Independent NumPy check. At each step the two named operations
    # implement the same injection followed by the same local average.
    # Five divisions by eight preserve these small binary fractions exactly.
    ref = initial.copy()
    for _ in range(steps):
        hot = ref + source
        ref[1:-1, 1:-1] = (
            4 * hot[1:-1, 1:-1]
            + hot[:-2, 1:-1]
            + hot[2:, 1:-1]
            + hot[1:-1, :-2]
            + hot[1:-1, 2:]
        ) / 8
    np.testing.assert_array_equal(result, ref)
    print("Center", result[3, 4])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        serve(__file__, native())
    else:
        check(args.ssh)
