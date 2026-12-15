"""filter replay. Replay an image filter with Loopty, Lanky, NumPy and a C compiler.

python filter_replay.py
python filter_replay.py --save filter.json
python filter_replay.py --replay filter.json
python filter_replay.py --bench --save trial.json
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.execution import evaluate
from loopty.stdlib.transforms import compose, record, replay, variants


# 1. Smooth each row of a noisy image with weights 1/4, 1/2, 1/4.
# The image includes one extra column at each end. These supply neighbors
# to the first and last output pixels. No conditional reads are needed.
@kernel
def filter_row(
    pixels: Arr[Fin[h], Fin[w + 2], Real],
    result: Arr[Fin[h], Fin[w], Real],
):
    for i, j in result.dom:
        result[i, j] = (pixels[i, j] + 2 * pixels[i, j + 1] + pixels[i, j + 2]) / 4


# 2. Only these named recipes are available for replay. A machine may
# update adjacent pixels in parallel because they write distinct cells.
# Tiling changes the visit order. Each output belongs to exactly one
# group, even when a row ends partway through the last group.
def tile(s):
    return s.tile(filter_row.i, filter_row.j, 4, 16)


def vector(s):
    return s.simd(filter_row.j)


def inner(s):
    return s.simd(filter_row.j.inner)


RECIPES = {"plain": compose(), "vector": vector, "blocks": compose(tile, inner)}


def walkthrough():
    yield RECIPES["blocks"](Schedule(filter_row)).explain(
        point={"i": 4, "j": 16}, sizes={"h": 5, "w": 17}
    )


def sample(h, w, seed):
    # 3. A separate NumPy calculation on integer intensities is exact.
    # Every intermediate integer fits in 10 bits. Division by 4 just
    # shifts the binary point. Require agreement on every output.
    rng = np.random.default_rng(seed)
    p = rng.integers(0, 256, size=(h, w + 2)).astype(float)
    return p, (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4


def trial(bench=False):
    # 4. The driver owns the search policy. The default is a small
    # deterministic demonstration. Only --bench selects by measured time.
    h, w = (256, 1025) if bench else (5, 17)
    pixels, expected = sample(h, w, seed=42)
    plans = dict(variants(Schedule(filter_row), RECIPES))
    candidates = {}
    calls = {}
    for name, plan in plans.items():
        out = np.full_like(expected, np.nan)
        calls[name] = plan.compiled().prepare(pixels=pixels, result=out)
        np.testing.assert_array_equal(out, expected)
        candidates[name] = record(name, plan)
    selected = "blocks"
    times = {}
    if bench:
        # Timings include one prepared call. Compilation, allocation and
        # validation are outside. Shuffle to limit order bias.
        rng = np.random.default_rng(17)
        times = {k: [] for k in plans}
        for _ in range(31):
            for name in rng.permutation(list(plans)):
                call = calls[name]
                start = perf_counter_ns()
                call()
                times[name].append(perf_counter_ns() - start)
        selected = min(times, key=lambda k: median(times[k]))
    return {
        "workload": {"height": h, "width": w, "seed": 42, "precision": "FP64"},
        "machine": platform.machine(),
        "candidates": candidates,
        "samples_ns": times,
        "selected": selected,
    }


def verify(report):
    # 5. No code, array dimensions or iteration counts come from the
    # record. Check the local recipe, evidence and emitted source again.
    # A separate seed and new, uneven extents exercise the chosen recipe.
    name = report["selected"]
    saved = report["candidates"][name]
    if saved["recipe"] != name:
        raise ValueError("selected recipe disagrees with record")
    plan = replay(Schedule(filter_row), RECIPES, saved)
    pixels, expected = sample(7, 35, seed=79)
    np.testing.assert_array_equal(evaluate(plan, pixels=pixels), expected)
    print("Verified", plan.key)
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--replay", type=Path)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    report = json.loads(args.replay.read_text()) if args.replay else trial(args.bench)
    verify(report)
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n")
    if args.bench:
        for name, samples in report["samples_ns"].items():
            print(name, median(samples), "ns")
