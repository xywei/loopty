"""Convert thermometer readings on a native worker.

Run python ssh_call.py to try a local subprocess. For a trusted SSH alias,
copy this file to ~/loopty-worker/ssh_call.py and install the same Loopty
revision with a C compiler and ~/loopty-worker/.venv/bin/python there.
Then run python ssh_call.py --ssh lab. Only the coordinator needs SSH access.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import platform

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.workers import Worker, serve


# 1. Convert whole or fractional degrees Celsius to Fahrenheit.
# Each reading is independent. No neighboring value is needed.
@kernel
def degrees(celsius: Arr[Fin[n], Real], result: Arr[Fin[n], Real]):
    for i in result.dom:
        result[i] = 1.8 * celsius[i] + 32.0


# 2. Group four readings together. The final group can be short.
# The compiler on each machine selects the available instructions.
def plan():
    i = degrees.i
    return Schedule(degrees).split(i, 4).simd(i.inner)


def native():
    compiled = plan().compiled()

    def convert(x):
        y = np.empty_like(x)
        compiled(celsius=x, result=y)
        return y

    return convert


# 3. Both ends run the same trusted script. A request selects one
# operation by name. The compiled function stays in the worker process.
def check(host=None):
    with Worker(__file__, host=host).connect() as worker:
        print("Coordinator", platform.machine(), "worker", worker.machine)
        for samples in [[-40.0, 0.0, 20.0, 37.0, 100.0], [10.0, -12.5]]:
            x = np.array(samples)
            y = worker.call("degrees", x)
            # Use the equivalent ratio 9/5 for a separate numerical check.
            # Allow rounding differences across native compilers.
            np.testing.assert_allclose(y, x * 9 / 5 + 32, atol=1e-12, rtol=0)
            print(y)


def walkthrough():
    for i in (4, 0, 3):
        yield plan().explain(point={"i": i}, sizes={"n": 5})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        serve(__file__, {"degrees": native()})
    else:
        check(args.ssh)
