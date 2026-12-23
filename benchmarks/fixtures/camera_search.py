"""Optimize a camera response with Loopty, Lanky, NumPy and a C compiler.

python camera_search.py --save camera.json
python camera_search.py --replay camera.json
python camera_search.py --ssh helper --save live.json
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
import math
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch, Link, Profile
from loopty.stdlib.transforms import compose, record, replay, variants
from loopty.verify.proof_gate import proof_gate


# 1. A camera's response curve maps each 12-bit count to a corrected
# intensity. Each output reads one input, with no dependence on its
# absolute index. Any consecutive slice is a complete smaller problem.
@kernel
def camera(raw: Arr[Fin[n], Real], result: Arr[Fin[n], Real]):
    for i in result.dom:
        result[i] = raw[i] * raw[i] + 3.0 * raw[i]


# 2. One proposal changes the math. Expand the right side by the
# distributive law. With integer counts 0 through 4095, all intermediate
# integers in either expression fit in 25 bits, safely inside FP64.
@claim
def common(x: Real, a: Real) -> x * x + a * x == (x + a) * x:
    """Collect a common factor over the reals."""


def factor(s):
    return s.rewrite(camera.result, by=common)


def lanes(s):
    # Another proposal changes the schedule. Split each index into
    # a block of eight and a position within it. SIMD tells the compiler
    # that the positions can run together, including in a short last block.
    return s.split(camera.i, 8).simd(camera.i.inner)


RECIPES = {
    "plain": compose(),
    "lanes": lanes,
    "factor": factor,
    "both": compose(factor, lanes),
}


def walkthrough():
    yield RECIPES["both"](Schedule(camera)).explain(point={"i": 16}, sizes={"n": 17})


def image(n, seed):
    x = np.random.default_rng(seed).integers(0, 4096, n)
    return x.astype(np.float64), x * x + 3 * x


def build(s):
    call = s.compiled()

    def run(raw):
        result = np.full_like(raw, np.nan)
        call(raw=raw, result=result)
        return result

    return run


def checked(s):
    # Check evidence first, then compare every permitted camera count
    # to independent integer arithmetic before considering a cost.
    x = np.arange(4096)
    args = {"raw": x.astype(float), "result": np.zeros(4096)}
    reason, strength, _ = proof_gate(
        s.example(**args), Schedule(camera).example(**args).facts(), minimum="tested"
    )
    if reason:
        raise ValueError(reason)
    run = build(s)
    np.testing.assert_array_equal(run(args["raw"]), x * x + 3 * x)
    return run, strength


# 3. A human sets the workload, allowed recipes and trial budget.
# An agent can propose recipes with --try and compare the retained
# alternatives in the saved JSON. The original kernel always competes.
TEAM = Group("camera", ("desk", "helper"))
ROWS = 32_768
QUARTER = ROWS // 4


def prices(delay=0.009):
    # Invented pixel rates and a round trip delay, for a repeatable lesson.
    # Each link carries eight bytes per pixel. Bandwidth is directional.
    up, down = Link(delay / 2, 320e6), Link(delay / 2, 640e6)
    return {
        "desk": {
            key: Profile(rate, ROWS)
            for key, rate in dict(
                plain=1.28e6, lanes=1.6e6, factor=1.92e6, both=2.88e6
            ).items()
        },
        "helper": {
            key: Profile(rate, ROWS, upload=up, download=down)
            for key, rate in dict(
                plain=4.48e6, lanes=12.16e6, factor=5.6e6, both=9.6e6
            ).items()
        },
    }


def modeled(rules, delay=0.009):
    return {
        who: {
            key: [[p.seconds(q * QUARTER, sent=8, received=8)] for q in range(1, 5)]
            for key, p in choices.items()
            if key in rules
        }
        for who, choices in prices(delay).items()
    }


def rank(samples):
    # Try 0, 1, 2, 3 or 4 quarters on the desk. Pay no cost for an
    # idle worker. The two active jobs can run concurrently, so price
    # the slower one. Use total time only to break ties.
    options = []
    for q in range(5):
        batch = Batch(TEAM, (0, q * QUARTER, ROWS))
        for a in samples["desk"] if q else [None]:
            for b in samples["helper"] if q < 4 else [None]:
                names = {m: k for m, k in zip(TEAM.members, (a, b), strict=True) if k}
                costs = [
                    median(samples[m][names[m]][(s.stop - s.start) // QUARTER - 1])
                    for m, s in batch.active.items()
                ]
                options.append(
                    dict(
                        desk_quarters=q,
                        recipes=names,
                        seconds=max(costs),
                        total=sum(costs),
                    )
                )
    return sorted(options, key=lambda r: (r["seconds"], r["total"]))


def placement(choice):
    return Batch(TEAM, (0, QUARTER * choice["desk_quarters"], ROWS))


def timelines():
    for label, rules in [("Original", ["plain"]), ("All proposals", RECIPES)]:
        yield label, placement(rank(modeled(rules))[0]).protocol()


# 4. Optional measurement. Time each combination of worker, slice size
# and recipe including the remote round trip. Avoid recounting link
# costs. Rotate the order, with one warm-up and three measured samples.
def measure(runs, rules):
    samples = {
        who: {name: [[] for _ in range(4)] for name in rules} for who in TEAM.members
    }
    x, expected = image(ROWS, 42)
    jobs = [(who, name, q) for who in TEAM.members for name in rules for q in range(4)]
    rng = np.random.default_rng(42)
    for rep in range(4):
        rng.shuffle(jobs)
        for who, name, q in jobs:
            n = (q + 1) * QUARTER
            start = perf_counter_ns()
            actual = runs[who][name](x[:n])
            seconds = (perf_counter_ns() - start) * 1e-9
            np.testing.assert_array_equal(actual, expected[:n])
            if rep:
                samples[who][name][q].append(seconds)
    return samples


def observations(saved, plans):
    # Recompute the model on replay. For recorded timings, verify the
    # expected shape and range. Neither check authenticates the author.
    if saved["mode"] == "modeled":
        return modeled(plans)
    prices = saved["samples"]
    if saved["mode"] != "measured" or set(prices) != set(TEAM.members):
        raise ValueError("unexpected sample source")
    for machine in prices.values():
        if machine.keys() != plans.keys():
            raise ValueError("unexpected recipes")
        for costs in machine.values():
            if len(costs) != 4 or any(
                len(row) != 3
                or any(
                    type(t) is not float or not math.isfinite(t) or t <= 0 for t in row
                )
                for row in costs
            ):
                raise ValueError("expected three positive finite times per slice")
    return prices


def verify(best, tasks, live=False):
    # 5. Freeze the winner. Use a new seed and include the complete
    # dispatch, copies, computation and gathering in the live comparison.
    # Replay checks results but does not repeat performance measurements.
    x, expected = image(ROWS, 91)
    calls = {m: tasks[m][k] for m, k in best["recipes"].items()}
    # A desk-only placement is the original direct call. Sending it
    # through the batch adapter would add copies and thread startup
    # missing from the cost of the direct baseline.
    if set(calls) == {"desk"}:
        chosen = partial(calls["desk"], x)
    else:
        chosen = partial(placement(best).run, x, calls)
    if not live:
        np.testing.assert_array_equal(chosen(), expected)
        return {}
    baseline = partial(tasks["desk"]["plain"], x)
    results = {"plain_desktop": [], "chosen_batch": []}
    pair = [("plain_desktop", baseline), ("chosen_batch", chosen)]
    for turn in range(8):
        pair.reverse()
        for name, invoke in pair:
            start = perf_counter_ns()
            actual = invoke()
            seconds = (perf_counter_ns() - start) * 1e-9
            np.testing.assert_array_equal(actual, expected)
            if turn:
                results[name].append(seconds)
    times = {k: median(v) for k, v in results.items()}
    print("End-to-end median seconds", times)
    if times["chosen_batch"] >= times["plain_desktop"]:
        print("No measured win. Retain the original local implementation.")
    return results


def search(rules=RECIPES, worker=None, saved=None):
    if saved is not None:
        rules = saved["plans"]
    if "plain" not in rules or not set(rules) <= RECIPES.keys():
        raise ValueError("expected known recipes including plain")
    plans = {k: RECIPES[k] for k in RECIPES if k in rules}
    base = Schedule(camera)
    runs, evidence, checks = {}, {}, {}
    helper = {}
    for name, recipe in plans.items():
        s = recipe(base) if saved is None else replay(base, plans, saved["plans"][name])
        runs[name], checks[name] = checked(s)
        evidence[name] = record(name, s)
        helper[name] = partial(worker.call, name) if worker else build(s)

    tasks = {"desk": runs, "helper": helper}
    if saved is not None:
        samples, mode = observations(saved, plans), saved["mode"]
    elif worker:
        samples, mode = measure(tasks, plans), "measured"
    else:
        samples, mode = modeled(plans), "modeled"
    choices = rank(samples)
    report = dict(
        plans=evidence,
        checks=checks,
        mode=mode,
        samples=samples,
        choices=choices,
        workload=dict(pixels=ROWS, dtype="FP64", training_seed=42, check_seed=91),
    )
    if saved is not None and saved != {**report, "held_out": saved["held_out"]}:
        raise ValueError("changed evidence, workload or ranking")
    print("Predicted from", mode, "costs", choices[0])
    actual = verify(choices[0], tasks, live=worker is not None and saved is None)
    report["held_out"] = actual if saved is None else saved["held_out"]
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path)
    cli.add_argument("--replay", type=Path)
    helper = cli.add_mutually_exclusive_group()
    helper.add_argument("--ssh")
    helper.add_argument("--local", action="store_true")
    cli.add_argument("--worker", action="store_true")
    cli.add_argument("--try", dest="recipes", choices=RECIPES, nargs="+")
    args = cli.parse_args()
    if args.worker:
        from loopty.stdlib.workers import serve

        serve(
            __file__, {k: checked(s)[0] for k, s in variants(Schedule(camera), RECIPES)}
        )
    else:
        rules = ["plain", *args.recipes] if args.recipes else list(RECIPES)
        prior = json.loads(args.replay.read_text()) if args.replay else None
        if args.ssh or args.local:
            from loopty.stdlib.workers import Worker

            with Worker(__file__, host=args.ssh).connect() as w:
                result = search(rules, w, prior)
        else:
            result = search(rules, saved=prior)
        if args.save:
            args.save.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
