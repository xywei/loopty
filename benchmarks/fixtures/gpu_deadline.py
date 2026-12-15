"""Find a low-cost schedule under a wall-clock deadline. Offline only.

python gpu_deadline.py --deadline 960
python gpu_deadline.py --export offers.json
python gpu_deadline.py --offers offers.json --deadline 600 --save plan.json

Prices and speed assumptions are examples. This file never contacts a
provider, submits jobs or spends money. Times are integer seconds, costs
integer millionths of a US dollar. Run with Loopty and a C compiler.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.resources import ByteBudget, chunks


# 1. A two-channel instrument measures a vector at each pixel.
# A full frame has 2**32 pixels. The two input components and the output
# require 24 bytes per pixel, or 96 GiB per frame. Splitting the pixels
# into eight strips brings the live payload down to 12 GiB per GPU.
@kernel
def intensity(signal: Arr[Fin[n], Fin[2], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = signal[i, 0] ** 2 + signal[i, 1] ** 2


def plan():
    return Schedule(intensity).split(intensity.i, 8)


def walkthrough():
    for i in (8, 7, 16):
        yield plan().explain(point={"i": i}, sizes={"n": 17})


def check():
    # Independent pixels and frames allow arbitrary disjoint strips.
    # Local index i maps to global start+i on both sides. The formula
    # never reads the index as a value. Test an uneven last strip too.
    x = np.arange(34.0, dtype=np.float64).reshape(17, 2)
    expected = np.sum(x * x, axis=1)
    run = plan().compiled()
    for size in (17, 3):
        y = np.full(17, np.nan)
        budget = ByteBudget("payload", capacity=size * 24, per_record=24)
        for part in chunks(len(x), budget):
            run(signal=x[part], out=y[part])
        np.testing.assert_array_equal(y, expected)


# 2. One offer is a rentable bundle. Each GPU gets a whole frame in
# parallel, so a partial last wave still pays for the complete bundle.
# Usable memory is AFTER reserving space for the runtime and scratch.
@dataclass(frozen=True)
class Offer:
    name: str
    available: int
    gpus: int
    usable_gib: int
    compute_per_second: int
    startup: int
    whole: int
    streamed: int
    transfer_seconds: int
    storage_per_second: int = 0
    transfer_per_frame: int = 0
    teardown: int = 0
    billing_quantum: int = 1
    minimum_bill: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("expected a named offer")
        for field, value in asdict(self).items():
            if field != "name" and (type(value) is not int or value < 0):
                raise ValueError(f"invalid {field}")
        if not all((self.gpus, self.whole, self.streamed, self.billing_quantum)):
            raise ValueError(
                "positive GPU count, processing times and quantum required"
            )

    def quote(self, frames, recipe):
        if type(frames) is not int or frames <= 0:
            raise ValueError("expected a positive frame count")
        need = {"whole": 96, "streamed": 12}[recipe]
        if self.usable_gib < need:
            return None
        waves = (frames + self.gpus - 1) // self.gpus
        # Transfer time is per wave at the full bundle's traffic level.
        seconds = (
            self.startup
            + waves * (getattr(self, recipe) + self.transfer_seconds)
            + self.teardown
        )
        q = self.billing_quantum
        billed = ((max(seconds, self.minimum_bill) + q - 1) // q) * q
        cost = (
            billed * self.compute_per_second
            + seconds * self.storage_per_second
            + frames * self.transfer_per_frame
        )
        return dict(
            offer=self.name,
            recipe=recipe,
            frames=frames,
            seconds=seconds,
            billed=billed,
            micro_usd=cost,
        )


# Illustrative capacity, speed and data costs. The first three GPU
# rates use a snapshot of Modal list prices. The fourth is fictional.
OFFERS = (
    Offer("8x H200", 1, 8, 120, 8 * 1386, 45, 5, 8, 15, 100, 500, 5),
    Offer("1x A100", 4, 1, 32, 608, 45, 8, 14, 15, 25, 500, 5),
    Offer("1x L4", 8, 1, 18, 206, 45, 16, 30, 15, 15, 500, 5),
    Offer("marketplace pair", 2, 2, 16, 340, 150, 20, 34, 32, 60, 4200, 10),
)


# 3. Minimize total cost subject to an upper bound on each concurrent
# instance's elapsed time. Work is independent and every instance has
# its own reserved bandwidth. Shared bottlenecks need different estimates.
def choose(offers, deadline, frames=96, reserve=0):
    if (
        any(type(n) is not int or n < 0 for n in (frames, deadline, reserve))
        or not frames
    ):
        raise ValueError("expected positive frame count and nonnegative time budgets")
    offers = tuple(offers)
    if len({o.name for o in offers}) != len(offers):
        raise ValueError("use distinct offer names")
    # For k frames keep the cheapest schedule using instances seen so
    # far. Future costs add independently, so dominated states can go.
    best = {0: (0, 0, [])}
    for offer in offers:
        menu = []
        for recipe in ("whole", "streamed"):
            for n in range(1, frames + 1):
                item = offer.quote(n, recipe)
                if item is None or item["seconds"] + reserve > deadline:
                    break
                menu.append(item)
        for _ in range(min(frames, offer.available)):
            next_best = best.copy()  # skipping a machine is always allowed
            for done, (cost, elapsed, path) in best.items():
                for item in menu:
                    k = done + item["frames"]
                    if k > frames:
                        continue
                    score = cost + item["micro_usd"], max(elapsed, item["seconds"])
                    if k not in next_best or score < next_best[k][:2]:
                        next_best[k] = (*score, [*path, item])
            best = next_best
    if frames not in best:
        return None
    cost, elapsed, path = best[frames]
    # Each frame belongs to exactly one half-open interval. This manifest
    # is data for a runner, never a purchase or a provider instruction.
    start = 0
    jobs = []
    for item in path:
        stop = start + item["frames"]
        jobs.append(dict(item, start=start, stop=stop))
        start = stop
    return dict(
        deadline=deadline, reserve=reserve, seconds=elapsed, micro_usd=cost, jobs=jobs
    )


def scenarios():
    # The documentation runs the same solver at each tick on its slider.
    result = []
    for deadline in (
        120,
        180,
        240,
        300,
        360,
        420,
        480,
        540,
        600,
        720,
        960,
        1200,
        1800,
        2400,
        4800,
    ):
        solution = choose(OFFERS, deadline)
        row = {"deadline": deadline}
        if solution:
            row.update(
                seconds=solution["seconds"],
                micro_usd=solution["micro_usd"],
                instances=dict(Counter(j["offer"] for j in solution["jobs"])),
            )
        result.append(row)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deadline", type=int, default=960)
    cli.add_argument("--reserve", type=int, default=0)
    cli.add_argument("--offers", type=Path)
    cli.add_argument("--export", type=Path)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    check()
    offers = (
        OFFERS
        if args.offers is None
        else [Offer(**v) for v in json.loads(args.offers.read_text())]
    )
    if args.export:
        args.export.write_text(json.dumps([asdict(o) for o in offers], indent=2) + "\n")
    result = choose(offers, args.deadline, reserve=args.reserve)
    if result is None:
        print("No feasible assignment for this deadline")
    else:
        print("Modeled USD", result["micro_usd"] / 1e6, "seconds", result["seconds"])
        for job in result["jobs"]:
            print(
                job["offer"],
                job["recipe"],
                job["start"],
                "to",
                job["stop"],
                "exclusive",
            )
    if args.save:
        args.save.write_text(json.dumps(result, indent=2) + "\n")
