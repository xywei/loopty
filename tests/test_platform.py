"""The platform file: its schema, its key, reading costs, and measuring one."""

from __future__ import annotations

import copy
import json
import platform as stdlib_platform
from pathlib import Path

import pytest
from benchmarks.experiments.platform import (
    SCHEMA,
    Platform,
    build_isa,
    c_toolchain,
    identity_key,
    synthetic,
)

DATA = Path(__file__).resolve().parent / "data" / "platform-synthetic.json"


def test_the_synthetic_file_loads_and_its_key_is_its_identitys() -> None:
    found = Platform.load(DATA)
    assert found.label == "synthetic"
    assert found.key == identity_key(found.identity)
    assert found.key == json.loads(DATA.read_text())["key"]


def test_a_platform_round_trips_through_its_file(tmp_path) -> None:
    made = synthetic()
    path = tmp_path / "p.json"
    made.save(path)
    again = Platform.load(path)
    assert again.key == made.key
    assert again.to_json() == made.to_json()
    assert again.to_json()["schema"] == SCHEMA


def test_the_key_changes_with_the_flags_and_not_with_the_numbers() -> None:
    made = synthetic()
    numbers = copy.deepcopy(made)
    numbers.measured["operators"]["exp.f64"]["ns"] = 99.0
    assert numbers.key == made.key
    flags = copy.deepcopy(made)
    flags.identity["toolchain"]["cflags"] = ["-O2"]
    assert flags.key != made.key


def test_an_edited_identity_is_refused() -> None:
    data = json.loads(DATA.read_text())
    data["identity"]["libm"] = "another"
    with pytest.raises(ValueError, match="edited"):
        Platform.load(data)


def test_another_schema_is_refused() -> None:
    data = json.loads(DATA.read_text())
    data["schema"] = "loopty-platform/0"
    with pytest.raises(ValueError, match="schema"):
        Platform.load(data)


def test_costs_and_rates_are_read_and_interpolated() -> None:
    found = Platform.load(DATA)
    assert found.ns("exp.f64") == 5.0
    assert found.madds("exp.f64") == pytest.approx(5.0 / 0.33, rel=1e-5)
    assert found.ns("bessel.f64") is None
    assert found.stream_gbps(16384) == 90.0
    middle = found.stream_gbps(131072)
    assert 50.0 < middle < 90.0
    assert found.stream_gbps(1 << 40) == 12.0
    assert found.gather_gbps(1024) == 25.0


def test_the_build_isa_is_read_off_the_compilers_macros() -> None:
    toolchain = c_toolchain()
    found = build_isa(toolchain["cc"].split(), toolchain["cflags"])
    assert isinstance(found["fma"], bool)
    assert found["vector_f64"] >= 1
    if stdlib_platform.machine() == "x86_64":
        assert "__x86_64__" in found["macros"]


def test_a_quick_measure_gives_positive_costs_and_exp_above_add() -> None:
    from benchmarks.experiments.platform import measure

    found = measure(quick=True)
    operators = found.measured["operators"]
    assert operators["exp.f64"]["ns"] > operators["add.f64"]["ns"]
    assert all(entry["ns"] >= 0 for entry in operators.values())
    assert found.measured["memory"]["stream"]
    stream = found.measured["memory"]["stream"]
    assert all(row["gbps"] is None or row["gbps"] > 0 for row in stream)
    assert stream[-1]["gbps"], "4 MiB of stream is well past the call's overhead"
    assert found.measured["memory"]["call_overhead_ns"] > 0
    assert found.measured["memory"]["gather"]
    assert found.key == identity_key(found.identity)
    assert "hostname" not in json.dumps(found.to_json())


def test_checkout_experiment_commands(capsys, monkeypatch) -> None:
    from benchmarks.experiments import search
    from benchmarks.experiments.__main__ import main

    from loopty.cli import build_parser

    for verb in ("platform", "search"):
        with pytest.raises(SystemExit):
            build_parser().parse_args([verb])
    assert main(["platform", "show", str(DATA)]) == 0
    assert "synthetic" in capsys.readouterr().out
    monkeypatch.setattr(search, "compare", lambda paths: " + ".join(paths))
    assert main(["search", "--compare", "first.json", "second.json"]) == 0
    assert capsys.readouterr().out.strip() == "first.json + second.json"
