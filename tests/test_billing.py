"""Reprice the published samples without needing a GPU or an account."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import pytest
from benchmarks.fixtures import fleet_quote, metered_run, rental_preview

from loopty.stdlib.billing import SECOND, Offer, Rate, Reservation, quote


def test_round_once_per_reservation():
    rate = Rate(3600, 60 * SECOND, 61 * SECOND, 7)
    assert rate.charge(1) == 127
    assert Rate(1).charge(SECOND) == 1
    for v in [-1, 0.2, True]:
        with pytest.raises(ValueError):
            rate.charge(v)
    with pytest.raises(ValueError):
        Rate(1, quantum_ns=0)


def test_fleet():
    report = fleet_quote.manifest()
    assert report["nano_usd"] == 19_400_000
    for opts in (dict(quota=2), dict(now=89), dict(now=120), dict(cap=19_399_999)):
        with pytest.raises(ValueError):
            fleet_quote.manifest(**opts)
    offer = Offer("a", Rate(1), 1, "lab", 1, 128, 90, 120)
    a = Reservation(offer, SECOND, 128)
    for jobs in [
        [],
        [a, a],
        [a, replace(a, offer=replace(offer, units=2))],
        [replace(a, peak_bytes=129)],
        [replace(a, duration_ns=71 * SECOND)],
    ]:
        with pytest.raises(ValueError):
            quote(jobs, **report["limits"])


def test_previews_and_cleanup():
    modal, vast = rental_preview.SNAPSHOTS
    assert rental_preview.preview(modal, now=100)["nano_usd"] == 15_647_800
    assert rental_preview.preview(vast, now=100)["nano_usd"] == 12_666_667
    for invalid in (
        dict(rented=True),
        dict(rentable=False),
        dict(gpu_ram=16000),
        dict(extra_usd="1"),
        dict(dph_total="NaN"),
        dict(seconds=101),
    ):
        with pytest.raises(ValueError):
            rental_preview.preview(vast | invalid, now=100)
    cleaned = []

    def fail():
        raise RuntimeError

    with pytest.raises(RuntimeError):
        rental_preview.rehearse(fail, lambda: cleaned.append(True))
    assert cleaned == [True]


def test_bills_match_published_samples():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/meter.json").read_text()
    )
    assert (
        data["script_sha256"]
        == hashlib.sha256(Path(metered_run.__file__).read_bytes()).hexdigest()
    )
    for report in (data["measured"], data["second_cpu"], data["repetition"]):
        for row in report["trials"].values():
            ns = median(row["validation_ns"])
            assert ns == row["median_ns"]
            assert Rate(row["hourly"]).charge(ns) == row["nano_usd"]
            assert (
                Rate(row["hourly"], minimum_ns=SECOND).charge(ns)
                == row["one_second_minimum"]
            )
