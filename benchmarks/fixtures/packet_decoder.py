"""packet decoder. Decode two kinds of sensor packets.

Run python packet_decoder.py with Loopty, Lanky and NumPy. No device required.
Use --source to see the OpenCL emitted for each placement.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, program
from loopty.backends.executor import emit_code
from loopty.pipeline.launches import launch_plan
from loopty.stdlib.transforms import compose


# 1. Each row contains eight samples arriving in reverse order, in units
# of half a degree. A second instrument sends four pressure readings in
# tenths. The two batches can have different lengths.
@kernel
def degrees(raw: Arr[Fin[n], Fin[8], Real], temp: Arr[Fin[n], Fin[8], Real]):
    for i, j in temp.dom:
        temp[i, j] = raw[i, 7 - j] * 0.5


@kernel
def pressure(code: Arr[Fin[m], Fin[4], Real], value: Arr[Fin[m], Fin[4], Real]):
    for r, c in value.dom:
        value[r, c] = code[r, c] * 0.1


@program
def decode(raw, temp, code, value):
    degrees(raw, temp)
    pressure(code, value)


def mixed():
    # 2. A group is a team of workers sharing a small scratch area.
    # Assign two groups to temperature, then three to pressure, and repeat.
    # Within each group give a sample to each worker. Unneeded workers
    # and groups do no writes. The schedule checks both the separation
    # of the groups and the absence of dependencies between the calls.
    k = decode
    plan = Schedule(k, target="opencl")
    rows = plan.beside(k.degrees.i, k.pressure.r, share=(2, 3))
    return rows.on_items(k.degrees.j, k.pressure.c)


# 3. If the temperature sensor needs a forward read, stage all eight
# values before reversing. Start from two more ordinary computations.
@kernel
def unpack(raw: Arr[Fin[n], Fin[8], Real], buf: Arr[Fin[n], Fin[8], Real]):
    for i, j in raw.dom:
        buf[i, j] = raw[i, j] * 0.5


@kernel
def reverse(buf: Arr[Fin[n], Fin[8], Real], temp: Arr[Fin[n], Fin[8], Real]):
    for r, c in temp.dom:
        temp[r, c] = buf[r, 7 - c]


@program
def staged(raw, temp):
    buf = Arr.zeros_like(raw)
    unpack(raw, buf)
    reverse(buf, temp)


def exchange():
    # 4. Fuse makes one row before reading it. Contract removes the row
    # number from the address, leaving just eight slots in group memory.
    # Lane c reads the slot written by lane 7-c, so a barrier must
    # separate writes and reads. A second barrier protects a reused row.
    k = staged
    recipe = compose(
        lambda s: s.fuse(k.unpack.i, k.reverse.r),
        lambda s: s.contract(k.buf, lambda i, j: j, memory="local"),
        lambda s: s.on_items(k.unpack.j, k.reverse.c),
    )
    shared = recipe(Schedule(k, target="opencl"))
    # With one group per row, each allocation is used for only one row.
    return shared, shared.on_groups(k.unpack.i)


def walkthrough():
    for i in (0, 1, 2):
        yield mixed().explain(
            of=decode.temp, point={"i": i, "j": 3}, sizes={"n": 3, "m": 2}
        )


def implementation():
    return {
        name: f"{len(launch_plan(s).launches[0].barriers)} barriers in loop body."
        for name, s in zip(
            ("Reuse one row", "One group per row"), exchange(), strict=True
        )
    }


def check(source=False):
    raw = np.arange(24.0).reshape(3, 8)
    code = np.arange(8.0).reshape(2, 4)
    temp = np.empty_like(raw)
    value = np.empty_like(code)
    decode(*map(Arr.from_numpy, (raw, temp, code, value)))
    np.testing.assert_array_equal(temp, raw[:, ::-1] * 0.5)
    np.testing.assert_allclose(value, code / 10)
    temp.fill(np.nan)
    staged(*map(Arr.from_numpy, (raw, temp)))
    np.testing.assert_array_equal(temp, raw[:, ::-1] * 0.5)
    print("First packet in degrees", temp[0])
    # These checks inspect generated device code. The numerical comparison
    # above runs the two Python programs on the host.
    for plan, expected in zip((mixed(), *exchange()), (0, 2, 1), strict=True):
        launches = launch_plan(plan).launches
        assert len(launches) == 1
        assert len(launches[0].barriers) == expected
        print("Barriers", len(launches[0].barriers))
        if source:
            print(emit_code(plan))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true")
    check(parser.parse_args().source)
