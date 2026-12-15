"""Check decisions against known inputs without renting anything."""

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest
from examples.steps import step_50 as orders
from examples.steps import step_54 as audio

from loopty.stdlib.billing import SECOND, Market, Offer, Rate, Reservation


def test_simulated_reservations_bill_idle_time_and_failures():
    cpu = Offer("cpu", Rate(3600), 2, "pool", 1, 256, 10, 100)
    a = Reservation(cpu, SECOND, 64)
    b = Reservation(cpu, 2 * SECOND, 128)
    stamps = iter([0, 2 * SECOND, 3 * SECOND, 7 * SECOND])
    market = Market(
        quotas={"pool": 2}, cap_nano_usd=7, clock=lambda: next(stamps), wall=lambda: 15
    )
    with market.reserve(a, b, deadline_ns=2 * SECOND):
        with pytest.raises(ValueError, match="active"):
            with market.reserve(a, deadline_ns=SECOND):
                pytest.fail("nested reservation")
    assert market.remaining == 3
    with pytest.raises(ValueError, match="cap"):
        with market.reserve(a, b, deadline_ns=2 * SECOND):
            pytest.fail("shorter request must pay until the group finishes")
    with pytest.raises(ConnectionError):
        with market.reserve(a, deadline_ns=SECOND):
            raise ConnectionError
    assert market.remaining == -1
    assert market.receipts[-1].failed
    assert market.receipts[-1].cost(Rate(7200)) == 8


def test_wave_report_and_recovery(tmp_path):
    path = tmp_path / "week.csv"
    orders.write(path, orders.sample())
    with path.open(newline="") as f:
        labels, x, w = orders.unpack(list(csv.reader(f)))
    expected = orders.reference(x, w)
    actual = orders.cpu(orders.fused())(x, w)
    np.testing.assert_array_equal(actual, expected)
    assert list(orders.staffing(labels, actual, 4, 90))[3] == ["Wed", 22140, 5, 540]
    with orders.Worker(orders.__file__).connect() as peer:
        recovered, prefix = orders.share(x, w, peer, interrupt=True)
    assert prefix == 3
    np.testing.assert_array_equal(recovered, expected)
    w[-1] = 108
    assert max(orders.reference(x, w)) == 21600
    w[-1] = 2**52
    with pytest.raises(ValueError):
        orders.reference(x, w)


def test_measured_market_replay():
    path = Path(__file__).resolve().parents[1] / "docs/application-runs.json"
    rows = json.loads(path.read_text())["tune"]["trials"]
    assert not orders.frontier(rows, 1)
    assert orders.frontier(rows, 6_000_000)[-1][2] == "fused"
    for row in rows:
        assert row["search_nano_usd"] == Rate(row["hourly"]).charge(
            row["receipt"]["elapsed_ns"]
        )
        assert median(row["validation_ns"]) > 0


def test_chirp_at_boundary_and_quiet_wave(tmp_path):
    rate, x, clips = audio.demo()
    path = tmp_path / "line.wav"
    audio.save_wav(path, rate, x)
    hz, y = audio.mono(path)
    assert hz == rate
    np.testing.assert_array_equal(x, y)
    scores = audio.scan(y, clips, block=8192)
    assert [i for i, _, _ in audio.peaks(scores, 0.8, 800)] == [2400, 8170, 18560]
    assert [i for i, _, _ in audio.peaks(scores, 0.9, 800)] == [2400, 18560]
    bank = np.stack((clips[0], -clips[0]))
    pair = audio.scan(y[8160:8490], bank, block=10, verify=True)
    assert audio.peaks(pair, 0.8, 800)[0][:2] == (10, 0)
    assert not audio.scan(np.zeros(300), clips).any()
