"""Offline checks of the worker installer and the two placement examples."""

import itertools
import subprocess
import sys
from dataclasses import replace

import pytest
from benchmarks.fixtures import lab_tuning, worker_install
from benchmarks.fixtures.gpu_deadline import OFFERS, choose

from loopty.stdlib.workers import Worker


def test_preview(monkeypatch, tmp_path, capsys):
    def forbid(*args, **kwargs):
        pytest.fail("preview launched a command")

    monkeypatch.setattr(subprocess, "run", forbid)
    worker = Worker(worker_install.__file__, host="lab")
    worker_install.prepare(worker, tmp_path, [])
    assert "worker_install.py" in capsys.readouterr().out


def test_install_refuses_corruption_and_existing_directory(tmp_path):
    dest = tmp_path / "worker"
    cmd = [sys.executable, "-c", worker_install.INSTALL, str(dest)]
    result = subprocess.run(cmd, input=b'{"x.py":["bad","YQ=="]}', capture_output=True)
    assert result.returncode and b"digest mismatch" in result.stderr
    assert not dest.exists()
    dest.mkdir()
    marker = dest / "keep"
    marker.write_bytes(b"original")
    result = subprocess.run(cmd, input=b"{}", capture_output=True)
    assert result.returncode and b"FileExistsError" in result.stderr
    assert marker.read_bytes() == b"original"


def test_allocations():
    costs = [dict(a=[3, 7, 10], b=[6, 6, 9]), dict(c=[4, 8, 13]), dict(d=[20] * 3)]
    predicted, path = lab_tuning.allocation(costs, parts=3)
    best = min(
        max(x, y, z)
        for a in costs[0].values()
        for (i, x), (j, y), (k, z) in itertools.product(
            *(enumerate([0, *times]) for times in (a, costs[1]["c"], costs[2]["d"]))
        )
        if i + j + k == 3
    )
    assert predicted == best
    assert path == [[2, "b"], [1, "c"], [0, None]]


@pytest.mark.parametrize("limit", [50, 75, 95, 140, 230, 450])
def test_cheapest_mix(limit):
    offers = [replace(o, available=1) for o in OFFERS[:3]]
    options = [
        [None]
        + [
            item
            for i in range(1, 6)
            for recipe in ("whole", "streamed")
            if (item := o.quote(i, recipe)) and item["seconds"] <= limit
        ]
        for o in offers
    ]
    feasible = []
    for selection in itertools.product(*options):
        jobs = [j for j in selection if j]
        if sum(j["frames"] for j in jobs) == 5:
            feasible.append(
                (sum(j["micro_usd"] for j in jobs), max(j["seconds"] for j in jobs))
            )
    result = choose(iter(offers), limit + 10, frames=5, reserve=10)
    if not feasible:
        assert result is None
        return
    assert (result["micro_usd"], result["seconds"]) == min(feasible)
    assert [i for j in result["jobs"] for i in range(j["start"], j["stop"])] == list(
        range(5)
    )


def test_billing_and_capacity():
    offer = replace(OFFERS[0], minimum_bill=121, billing_quantum=60)
    job = offer.quote(9, "whole")
    assert job["seconds"] == 90 and job["billed"] == 180
    assert job["micro_usd"] == 180 * 8 * 1386 + 90 * 100 + 9 * 500
    assert choose([replace(offer, usable_gib=11)], 10000) is None
    assert choose([replace(offer, available=0)], 10000) is None
    assert choose(OFFERS, 600)["micro_usd"] == 1091120
    with pytest.raises(ValueError):
        offer.quote(-1, "whole")
    with pytest.raises(ValueError):
        choose([offer, offer], 100)
