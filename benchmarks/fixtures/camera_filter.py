"""camera filter. Model a camera that combines two equally bright light paths.

Install Loopty with Lanky, NumPy and a C compiler. Save this file anywhere.
Run python camera_filter.py first. Add --bench 256 1024 to time 256 pixels and
1,024 exposures. Set OMP_NUM_THREADS=1 and choose one free CPU core.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.math import exp


# 1. Each pixel i collects light along two paths with different filters.
# A filter with optical depth d passes exp(-d) of the incident light.
# The paths each receive half the light for exposure j. The pixel adds
# their contributions. Depths stay fixed during the exposure series.
@kernel
def camera(
    near: Arr[Fin[m], Real],
    far: Arr[Fin[m], Real],
    light: Arr[Fin[n], Real],
    image: Arr[Fin[m], Fin[n], Real],
):
    for i, j in image.dom:
        image[i, j] = (exp(-near[i]) + exp(-far[i])) * 0.5 * light[j]


def plans():
    direct = Schedule(camera)

    # 2. Mark exactly the two exponential calls. The expression writing
    # image contains exp twice, so identify each by the input it reads.
    # Adding selectors chooses the sum already present in the formula.
    first = camera.image.call(exp, reading=camera.near)
    second = camera.image.call(exp, reading=camera.far)
    both = first + second

    # 3. For a fixed pixel i, neither depth changes with j. Store the
    # sum as T[i] once per pixel. Every read can use this same value.
    # Substitution makes the opposite choice and computes it on demand.
    table = direct.precompute(both, over=camera.i, name="T")
    inline = table.substitute(table.T)

    # 4. Keep just the current value. Give the storage planner the
    # expression, the index that distinguishes its values, and the
    # loop inside which we want it to live. The resulting edits:
    #   precompute   create the producer of T[i]
    #   fuse         run producer and consumers under the same i
    #   contract     give all T[i] the same private slot
    # Each consumer reads after its producer. All n consumers finish
    # before the next i begins, so overwriting the slot is safe.
    storage = direct.storage(direct.part(both, over=camera.i))
    storage.stage(name="T", at=(camera.i,), memory="private")
    local = direct.materialize(storage)
    return {"direct": direct, "table": table, "inline": inline, "private": local}


def walkthrough():
    local = plans()["private"]
    sizes = {"m": 3, "n": 4}
    yield local.explain(of=local.T, point={"i": 1}, sizes=sizes)
    yield local.explain(of=camera.image, point={"i": 1, "j": 2}, sizes=sizes)


def implementation():
    value, _ = walkthrough()
    return {
        "One temporary": f"All pixels reuse slot {value.lifetime.slot}.",
        "Reads before reuse": f"{value.lifetime.readers} exposures use pixel 1.",
    }


def run(m=3, n=4, *, timing=False):
    if m < 1 or n < 1:
        raise ValueError("choose positive counts of pixels and exposures")
    rng = np.random.default_rng(110)
    near = rng.uniform(0, 2, m)
    far = rng.uniform(0, 3, m)
    light = np.linspace(0, 1, n)
    image = np.empty((m, n))
    buffers = dict(near=near, far=far, light=light, image=image)

    # 5. A separate reference computes the two paths before adding them.
    # Comparing finite inputs checks rounding for these cases. The index
    # and storage arguments above explain the transformation itself.
    scale = 0.5 * light
    expected = np.outer(np.exp(-near), scale) + np.outer(np.exp(-far), scale)
    calls = {}
    for name, plan in plans().items():
        image.fill(np.nan)
        calls[name] = plan.compiled().prepare(**buffers)
        np.testing.assert_allclose(image, expected, rtol=1e-13, atol=1e-15)
    if not timing:
        print("All four schedules agree.")
        print(next(walkthrough()))
        return

    # 6. Every call includes filling T when present. Change the order
    # each round. The compiler may hoist the exponentials itself, so the
    # source operation count alone cannot predict the fastest variant.
    times = {name: [] for name in calls}
    for _ in range(31):
        for name in rng.permutation(list(calls)):
            call = calls[name]
            start = perf_counter_ns()
            call()
            times[name].append((perf_counter_ns() - start) / 1000)
    for name, samples in times.items():
        print(name, f"{median(samples):.3f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=int, nargs=2, metavar=("PIXELS", "EXPOSURES"))
    args = parser.parse_args()
    run()
    if args.bench:
        run(*args.bench, timing=True)
