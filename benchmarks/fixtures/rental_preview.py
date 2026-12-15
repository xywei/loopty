"""Compare offline provider snapshots. No credentials or network required.

python rental_preview.py --export snapshots.json
python rental_preview.py --snapshots snapshots.json --now 100 --save preview.json
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.billing import SECOND, Offer, Rate, Reservation, quote


# 1. Convert voltage samples to power across a one-ohm resistor.
# Each sample can be checked independently before releasing the worker.
@kernel
def power(volts: Arr[Fin[n], Real], watts: Arr[Fin[n], Real]):
    for i in volts.dom:
        watts[i] = volts[i] ** 2


def plan():
    return Schedule(power).split(power.i, 8)


def walkthrough():
    for i in (0, 7, 8):
        yield plan().explain(point={"i": i}, sizes={"n": 9})


def check():
    x = np.arange(-4.0, 5.0)
    out = np.empty_like(x)
    plan().compiled()(volts=x, watts=out)
    np.testing.assert_array_equal(out, x * x)


# 2. The first snapshot uses Modal list rates for an L4, one physical
# core and two GiB of RAM. The Vast offer is fictional. Both assume
# one GPU, inputs already staged, and no extra transfer/storage costs.
SNAPSHOTS = [
    dict(
        provider="modal",
        gpu="L4",
        gpu_sec="0.000206",
        core_sec="0.0000131",
        gib_sec="0.00000222",
        usable_gib=18,
        observed=90,
        expires=140,
        extra_usd="0",
        seconds=70,
    ),
    dict(
        provider="vast",
        id=123,
        num_gpus=1,
        rentable=True,
        rented=False,
        dph_total="0.48",
        gpu_ram=24000,
        usable_gib=18,
        observed=90,
        expires=110,
        extra_usd="0",
        seconds=95,
    ),
]


def dollars(value):
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("expected nonnegative finite price")
    return amount


def nano(amount):
    return int((amount * SECOND).to_integral_value(rounding=ROUND_CEILING))


def modal(row):
    hourly = 3600 * (
        dollars(row["gpu_sec"]) + dollars(row["core_sec"]) + 2 * dollars(row["gib_sec"])
    )
    return "modal/" + row["gpu"], hourly, "close function and remove temporary storage"


def vast(row):
    if (
        type(row["num_gpus"]) is not int
        or row["num_gpus"] != 1
        or row["rentable"] is not True
        or row["rented"] is not False
        or type(row["id"]) is not int
        or row["id"] <= 0
        or type(row["gpu_ram"]) is not int
        or row["usable_gib"] * 2**30 > row["gpu_ram"] * 10**6
    ):
        raise ValueError("expected one available GPU with sufficient memory")
    return (
        f"vast/{row['id']}",
        dollars(row["dph_total"]),
        "destroy instance and verify storage release",
    )


def preview(row, *, now, cap=20_000_000, deadline=100):
    # 3. Normalize one alternative at a time. Charge the full lifetime
    # including startup and cleanup. No alternative is ever submitted.
    provider = row["provider"]
    name, hourly, cleanup = {"modal": modal, "vast": vast}[provider](row)
    if any(type(row[k]) is not int or row[k] <= 0 for k in ("usable_gib", "seconds")):
        raise ValueError("expected integer capacity and duration")
    rate = Rate(
        nano(hourly), quantum_ns=SECOND, fixed_nano_usd=nano(dollars(row["extra_usd"]))
    )
    offer = Offer(
        name,
        rate,
        1,
        provider,
        1,
        row["usable_gib"] * 2**30,
        row["observed"],
        row["expires"],
    )
    # Two double arrays of 2**30 elements. Leave device overhead outside usable_gib.
    request = Reservation(offer, row["seconds"] * SECOND, 16 * 2**30)
    charge = quote(
        [request],
        now=now,
        quotas={provider: 1},
        deadline_ns=deadline * SECOND,
        cap_nano_usd=cap,
    )
    return dict(
        dry_run=True,
        request=asdict(request),
        nano_usd=charge,
        cap_nano_usd=cap,
        deadline_seconds=deadline,
        now=now,
        on_success_or_failure=cleanup,
    )


def rehearse(action, release):
    # Exercise the failure path locally. A real provider would also need
    # an external expiry mechanism in case the coordinator itself dies.
    try:
        action()
    finally:
        release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--export", type=Path)
    cli.add_argument("--snapshots", type=Path)
    cli.add_argument("--now", type=int)
    cli.add_argument("--cap", type=int, default=20_000_000)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    if args.snapshots and args.now is None:
        cli.error("supply --now in Unix seconds with an external snapshot")
    if args.export:
        args.export.write_text(json.dumps(SNAPSHOTS, indent=2) + "\n")
    rows = json.loads(args.snapshots.read_text()) if args.snapshots else SNAPSHOTS
    plans = []
    for row in rows:
        try:
            report = preview(
                row, now=100 if args.now is None else args.now, cap=args.cap
            )
        except ValueError as reason:
            print("Rejected", reason)
            continue
        plans.append(report)
        rehearse(
            check, lambda: print("Simulated cleanup", report["on_success_or_failure"])
        )
        print(report["request"]["offer"]["name"], report["nano_usd"], "nano-USD")
    if args.save:
        args.save.write_text(json.dumps(plans, indent=2) + "\n")
