"""detector tile. Turn rows of detector readings into columns.

Run python detector_tile.py with Loopty, Lanky and NumPy. For the OpenCL
source add --source. The bank calculation needs no device.
"""

from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, program
from loopty.backends.executor import emit_code
from loopty.pipeline.launches import launch_plan
from loopty.stdlib.physical import Banks, PitchedRows

N = 32


# 1. A detector sends 32 rows of 32 readings as a single vector. Keep
# the incoming order on the first pass. This lets adjacent workers read
# adjacent values from device memory.
@kernel
def stage(image: Arr[Fin[N * N], Real], buf: Arr[Fin[N * N], Real]):
    for x in image.dom:
        buf[x] = image[x]


# 2. Output y = row * N + column needs input column * N + row.
# Swapping twice recovers the original index. Every input has exactly
# one destination, and adjacent workers write adjacent outputs.
@kernel
def exchange(buf: Arr[Fin[N * N], Real], out: Arr[Fin[N * N], Real]):
    for y in out.dom:
        out[y] = buf[(y % N) * N + y // N]


@program
def transpose(image, out):
    buf = Arr.zeros_like(image)
    stage(image, buf)
    exchange(buf, out)


def plan(layout):
    # 3. Turn the intermediate vector into local memory shared by
    # one team of 1024 workers. Worker x fills slot layout.flat(x).
    # Worker y may need a different worker's value. The generated
    # barrier makes everyone finish stage before anyone reads the tile.
    p = Schedule(transpose, target="opencl")
    shared = p.contract(transpose.buf, layout.flat, memory="local")
    return shared.on_items(transpose.stage.x, transpose.exchange.y)


def peak(layout):
    # 4. Model a target serving 16 simultaneous doubles per transaction
    # with 32 four-byte banks. Each double needs two adjacent banks.
    # A column read steps by the row pitch, so padding changes which
    # bank each worker visits. Evaluate every transaction of the tile.
    banks = Banks(count=32, word_bytes=4)
    return max(
        max(banks.reads((layout(i, j) for i in range(a, a + 16)), element_bytes=8))
        for j in range(N)
        for a in (0, 16)
    )


def walkthrough():
    for y in (1, 32, 1023):
        yield plan(PitchedRows(N, padding=1)).explain(
            of=transpose.out, point={"y": y}, sizes={}
        )


def implementation():
    return {
        f"Pitch {N + pad}": f"Peak demand of {peak(PitchedRows(N, pad))} "
        "words per bank in a read transaction."
        for pad in (0, 1)
    }


def check(source=False):
    image = np.arange(N * N, dtype=float)
    expected = image.reshape(N, N).T.ravel()
    out = np.empty_like(image)
    transpose(*map(Arr.from_numpy, (image, out)))
    np.testing.assert_array_equal(out, expected)
    for pad, demand in ((0, 16), (1, 1)):
        layout = PitchedRows(N, padding=pad)
        schedule = plan(layout)
        (launch,) = launch_plan(schedule).launches
        assert len(launch.barriers) == 1
        assert peak(layout) == demand
        # Replay the exact scratch addresses separately from the Python
        # definition. Holes contain NaN to expose an accidental read.
        scratch = np.full(layout.flat(image.size - 1) + 1, np.nan)
        for x in range(image.size):
            scratch[layout.flat(x)] = image[x]
        for y in range(image.size):
            out[y] = scratch[layout(y % N, y // N)]
        np.testing.assert_array_equal(out, expected)
        print("Pitch", N + pad, "peak words per bank", demand)
        if source:
            print(emit_code(schedule))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true")
    check(parser.parse_args().source)
