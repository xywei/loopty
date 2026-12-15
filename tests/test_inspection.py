"""Check the line inspection example against supplied and generated frames."""

import json
import sys

import numpy as np
import pytest
from examples.steps import step_51 as line


def test_thresholds_and_dust():
    x = line.sample()
    run = line.plan().compiled()

    def matches(t, n):
        return [
            m["row"] for m in line.inspect(x, threshold=t, length=n, run=run)["marks"]
        ]

    assert matches(25, 12) == [17]
    assert matches(17, 68) == [17, 45]
    assert matches(15, 4) == [17, 45, 61]
    assert matches(43, 12) == []
    assert matches(1, 91) == []


def test_odd_width_and_edges():
    x = np.full((5, 19), 255, dtype=np.uint8)
    x[2, :8] = 0
    x[2, 10:] = 1
    marks = line.inspect(x, length=8)["marks"]
    assert [(r["start"], r["stop"], r["peak"]) for r in marks] == [
        (0, 8, 255),
        (10, 19, 254),
    ]


def test_binary_header_and_malformed_bytes(tmp_path):
    path = tmp_path / "frame.pgm"
    header = b"P5\n# dust\n2 3\n255\r\n"
    for first in (10, 32, 35, 0, 255):
        payload = bytes([first, 0, 0, 3, 4, 5])
        path.write_bytes(header + payload)
        assert line.read_pgm(path).tobytes() == payload
    for data in (b"P2\n", b"P5\n0 0\n255\n", header + b"1", header + b"1234567"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            line.read_pgm(path)


def test_save_and_rescan(tmp_path, monkeypatch):
    demo = tmp_path / "demo"
    monkeypatch.setattr(sys, "argv", ["step_51.py", "--out", str(demo)])
    assert line.main() == 0
    assert (demo / "0001.ppm").read_bytes().count(bytes([255, 55, 35])) == 90
    report = json.loads((demo / "0001.json").read_text())
    assert report["marks"][0]["length"] == 90
    monkeypatch.setattr(
        sys, "argv", ["step_51.py", str(demo / "sample.pgm"), "--fail-on-review"]
    )
    assert line.main() == 1
