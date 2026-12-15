"""heat pulse. Follow a pulse of heat down a rod with fixed cold ends.

Run python heat_pulse.py with Loopty, Lanky, NumPy and a C compiler.
Add --bench 64 4096 65536 --repeat 16 for timings in microseconds.
Choose one free core and set OMP_NUM_THREADS=1 before timing.
"""

from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.execution import sequence


# 1. Each interior point keeps half its heat and takes a quarter from
# either neighbor. Both arrays start with zero endpoints. No assignment
# touches those endpoints, so they stay cold throughout the experiment.
@kernel
def diffuse(old: Arr[Fin[n], Real], new: Arr[Fin[n], Real]):  # noqa: F821
    for i in new.dom:
        if i > 0 and i + 1 < new.dom.size:
            new[i] = (old[i - 1] + 2.0 * old[i] + old[i + 1]) * 0.25


def schedule():
    # 2. Each i reads only the previous array and writes its own cell in
    # the next array. The compiler may update adjacent i's in one vector
    # instruction (SIMD). Keep separate roundings for multiply and add.
    return Schedule(diffuse).simd(diffuse.i).with_host_isa(contract=False)


def walkthrough():
    for i in (1, 4, 7):
        yield schedule().explain(point={"i": i}, sizes={"n": 9})


def setup(initial):
    # 3. Alternating arrays avoid copying the whole rod between steps.
    # Preparation checks and runs each call once. Reset before starting
    # the experiment so the initial pulse is at time zero again.
    a = initial.copy()
    b = np.zeros_like(a)
    call = schedule().compiled()
    forward = call.prepare(old=a, new=b)
    back = call.prepare(old=b, new=a)
    advance = sequence(forward, back)
    a[:] = initial
    b.fill(0)
    return a, b, forward, back, advance


def reference(initial, repeat):
    # Slice endpoints are exclusive. All three slices have length n-2.
    field = initial.copy()
    for _ in range(2 * repeat):
        field[1:-1] = 0.25 * (field[:-2] + 2.0 * field[1:-1] + field[2:])
    return field


def run(n=9, repeat=2, *, timing=False):
    # 4. Proof by induction. If a holds the field at time 2k, then
    # forward puts time 2k+1 in b. Back reads that b and writes time
    # 2k+2 to a, preserving both endpoints. Thus after r pairs, a holds
    # time 2r. A native sequence preserves this exact order. The numerical
    # test below also checks the intermediate field left in b.
    if n < 3 or repeat < 1:
        raise ValueError("use at least three points and one pair")
    initial = np.zeros(n)
    initial[n // 2] = 1.0
    start = perf_counter_ns()
    a, b, forward, back, advance = setup(initial)
    compiled = (perf_counter_ns() - start) / 1e6

    def separate():
        for _ in range(repeat):
            forward()
            back()

    def together():
        advance(repeat=repeat)

    expected = reference(initial, repeat)
    previous = reference(initial, repeat - 1)
    previous[1:-1] = 0.25 * (
        previous[:-2] + 2.0 * previous[1:-1] + previous[2:]
    )
    methods = [separate, together]
    for method in methods:
        a[:] = initial
        b.fill(0)
        method()
        np.testing.assert_allclose(a, expected, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(b, previous, rtol=1e-13, atol=1e-15)
    if not timing:
        print("Initial temperature", initial)
        print("After", 2 * repeat, "steps", a)
        return a

    # 5. Each sample starts with the same pulse. Both paths run exactly
    # the same machine kernels. The native path checks the two buffers
    # once and keeps the loop over time inside the compiled wrapper.
    samples = [[], []]
    rng = np.random.default_rng(930)
    for _ in range(31):
        for i in rng.permutation(2):
            a[:] = initial
            b.fill(0)
            method = methods[i]
            start = perf_counter_ns()
            method()
            samples[i].append((perf_counter_ns() - start) / 1000)
    py, native = map(median, samples)
    print(
        f"n={n} steps={2 * repeat} setup_ms={compiled:.3f} "
        f"separate_us={py:.3f} native_us={native:.3f} speedup={py/native:.2f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", nargs="+", type=int)
    parser.add_argument("--repeat", type=int, default=16)
    args = parser.parse_args()
    run()
    for size in args.bench or []:
        run(size, args.repeat, timing=True)
