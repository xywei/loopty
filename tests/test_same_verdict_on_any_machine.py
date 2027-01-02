"""A count of steps stops Lean and isl, and what a clock stopped says that it did.

Lean is replaced here by what it prints, so that the limits are tested without it.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from kernels import lean_programs as kernels
from loopty import Schedule
from loopty.schedule.certificate.types import HEARTBEATS
from loopty.verify import isl_quota, lean_files

SPENT = (
    "Step.lean:9:2: error: (deterministic) timeout at `whnf`, maximum number of "
    f"heartbeats ({HEARTBEATS}) has been reached"
)
LATE = "timed out (machine-dependent)"


@pytest.fixture()
def module():
    import importlib

    return importlib.import_module("loopty.schedule.certificate.certify")


def _verdict(monkeypatch, module, run):
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    monkeypatch.setattr(module.shutil, "which", lambda name: "lean")
    monkeypatch.setattr(module, "_compiled", lambda lean, timeout: ".")
    monkeypatch.setattr(module, "_run", run)
    k = kernels.triangle
    return Schedule(k).split(k.loops.i, 4).certify(read_back=False).steps[0]


def test_a_certificate_has_a_count_of_steps() -> None:
    k = kernels.triangle
    step = Schedule(k).split(k.loops.i, 4).certify(read_back=False).steps[0]
    assert f"set_option maxHeartbeats {HEARTBEATS}\n" in step.certificate.lean()


def test_a_certificate_that_used_up_its_steps_is_not_refused(
    monkeypatch, module
) -> None:
    done = SimpleNamespace(returncode=1, stdout=SPENT, stderr="")
    step = _verdict(monkeypatch, module, lambda *args: done)
    assert step.verdict == "not checked"
    assert step.reason == f"Lean used up its {HEARTBEATS} heartbeats"


def test_a_certificate_lean_did_not_finish_says_a_clock_stopped_it(
    monkeypatch, module
) -> None:
    def late(*args):
        raise subprocess.TimeoutExpired("lean", 1)

    step = _verdict(monkeypatch, module, late)
    assert step.verdict == "not checked"
    assert LATE in step.reason


def test_a_right_value_lean_did_not_finish_is_computed_and_says_why(
    monkeypatch,
) -> None:
    from test_right_value import DOT, SIXTEEN, value_of

    def late(text, **kwargs):
        raise subprocess.TimeoutExpired("lean", 1)

    monkeypatch.setattr(lean_files, "check", late)
    right = value_of(DOT, SIXTEEN)
    assert right.how == "computed"
    assert LATE in right.why_computed

    spent = lean_files.Checked(False, SPENT, (), 1.0, "4.29.1")
    monkeypatch.setattr(lean_files, "check", lambda text, **kwargs: spent)
    right = value_of(DOT, SIXTEEN)  # no LeanDisagrees: Lean gave no verdict
    assert right.how == "computed"
    assert right.why_computed == "Lean used up its heartbeats, so it gave no verdict"


def test_isl_questions_are_counted_where_lanky_reports_costs(monkeypatch) -> None:
    import islpy as isl

    counted: list[dict] = []
    costs = SimpleNamespace(count=lambda checker, **n: counted.append({checker: n}))
    monkeypatch.setattr(isl_quota, "_costs", costs)
    with isl_quota.isl_quota(isl.DEFAULT_CONTEXT, 1000):
        with isl_quota.isl_quota(isl.DEFAULT_CONTEXT):  # part of the same question
            pass
    assert counted == [{"isl": {"queries": 1}}]


@pytest.mark.lean
def test_lean_stops_at_the_count(monkeypatch) -> None:
    """Lean itself: with almost no heartbeats a good certificate is not refused."""
    from loopty.schedule.certificate import types
    from test_lean_program import _lean_command

    _lean_command()
    monkeypatch.setattr(types, "HEARTBEATS", 1)
    k = kernels.triangle
    step = Schedule(k).split(k.loops.i, 4).certify(read_back=False).steps[0]
    assert step.verdict == "not checked", step
    assert "heartbeats" in step.reason
