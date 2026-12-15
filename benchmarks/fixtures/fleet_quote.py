"""Price a simultaneous launch. python fleet_quote.py --save plan.json

The example uses illustrative durations, prices and Unix timestamps.
Only a small correctness check runs. No machines are provisioned.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.billing import SECOND, Offer, Rate, Reservation, quote


# 1. Calibrate a line of measurements by subtracting a known offset.
# Rows are independent. Each row needs two doubles in the live payload.
@kernel
def correct(raw: Arr[Fin[n], Real], calibrated: Arr[Fin[n], Real]):
    for i in raw.dom:
        calibrated[i] = raw[i] - 4.0


def plan():
    # Group four consecutive samples. The last group can be short.
    return Schedule(correct).split(correct.i, 4)


def walkthrough():
    for i in (0, 4, 8):
        yield plan().explain(point={"i": i}, sizes={"n": 9})


# 2. Both sizes draw from the same pool. The large instance takes two
# quota units. Prices below include a one-minute minimum per instance.
def manifest(now=100, quota=3, cap=25_000_000):
    small = Offer(
        "small", Rate(360_000_000, SECOND, 60 * SECOND), 2, "lab", 1, 64, 90, 120
    )
    large = Offer(
        "large", Rate(720_000_000, SECOND, 60 * SECOND), 1, "lab", 2, 128, 90, 120
    )
    jobs = []
    for start, stop, offer, seconds in [(0, 3, small, 43), (3, 9, large, 67)]:
        reservation = Reservation(offer, seconds * SECOND, (stop - start) * 16)
        jobs.append((start, stop, reservation))
    limits = dict(
        now=now, quotas={"lab": quota}, deadline_ns=70 * SECOND, cap_nano_usd=cap
    )
    cost = quote([r for _, _, r in jobs], **limits)
    return dict(
        limits=limits,
        nano_usd=cost,
        jobs=[dict(start=a, stop=b, reservation=asdict(r)) for a, b, r in jobs],
    )


def check(report):
    # 3. Replay only the arithmetic on this CPU. The first unprocessed
    # index must always equal the next start. Gaps and overlaps fail.
    run = plan().compiled()
    x = np.arange(9, dtype=float)
    y = np.full_like(x, np.nan)
    cursor = 0
    for job in report["jobs"]:
        a, b = job["start"], job["stop"]
        if not cursor == a < b <= len(x):
            raise ValueError("invalid coverage")
        run(raw=x[a:b], calibrated=y[a:b])
        cursor = b
    np.testing.assert_array_equal(y, x - 4)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    report = manifest()
    check(report)
    print("Estimated USD", report["nano_usd"] / 1e9)
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n")
