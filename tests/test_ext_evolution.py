"""Evolution uses the ordinary build and correctness gates on every generation."""

import json
from itertools import count

import numpy as np
import pytest
from benchmarks.kernels import Gemm, Mma, Simd, tuning

from evolution_driver import Evolution


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(tuning, "perf_counter", count().__next__)


def test_evolve_and_resume_without_trusting_timings():
    p = Gemm(3, 4, 2)
    a = np.arange(6, dtype=float).reshape(3, 2)
    b = np.arange(8, dtype=float).reshape(2, 4)
    policy = Evolution([Simd(rows=2), Simd().packed()], population=2)
    result = policy.run(p, a, b, reference=a @ b, budget=5, rounds=1, include_blas=True)
    assert [t.generation for t in result.trials] == [0, 0, 0, 1, 1, 2]
    np.testing.assert_array_equal(result.run(), a @ b)
    report = json.loads(json.dumps(result.to_json(), allow_nan=False))
    report["trials"][1]["samples_s"] = [-42]
    replay = Evolution.from_report(report).run(
        p, a, b, reference=a @ b, budget=2, rounds=2
    )
    assert [t.schedule for t in replay.trials] == [
        t.schedule for t in result.trials[1:3]
    ]
    assert replay.best.samples_s == (1, 1)


def test_proposals_have_no_arithmetic_permission():
    parents_seen = []

    def propose(parents, rng):
        parents_seen.extend(t.schedule for t in parents)
        yield Simd(contract=True)
        yield Mma(sm=90)
        raise AssertionError("exceeded the budget")

    x, y = np.eye(3), np.eye(3)
    policy = Evolution([Simd()], population=4, propose=propose)
    result = policy.run(Gemm(3, 3, 3), x, y, reference=x, budget=3, include_blas=True)
    assert parents_seen == [Simd()]
    assert len(result.refused) == 2
    assert "allow_fma" in result.refused[0].reason
    assert "backend" in result.refused[1].reason


def test_compile_refusal_does_not_swallow_runtime_failures(monkeypatch):
    from benchmarks.kernels import Kernel
    from codepy import CompileError

    x, y = np.eye(3), np.eye(3)
    error = CompileError("unsupported flag")

    def prepare(*args, **kwargs):
        def call():
            raise error

        return call

    monkeypatch.setattr(Kernel, "prepare", prepare)
    p = Gemm(3, 3, 3)
    result = p.tune([Simd()], x, y, reference=x, include_blas=True)
    assert result.best.schedule == "numpy.matmul"
    assert "unsupported flag" in result.refused[0].reason
    error = RuntimeError("device execution failed")
    with pytest.raises(RuntimeError, match="device execution"):
        p.tune([Simd()], x, y, reference=x)


def test_gpu_report_roundtrip():
    t = tuning.Trial(Mma(sm=90, warps=(2, 2)).stage("B"), 2.0, (1.0,), 0.0, ())
    report = json.loads(json.dumps(tuning.Selection((t,), (), None).to_json()))
    assert Evolution.from_report(report).initial == (t.schedule,)
    with pytest.raises(ValueError, match="version"):
        Evolution.from_report(dict(report, version=2))
    with pytest.raises(ValueError, match="positive"):
        Evolution([], population=0)


@pytest.mark.parametrize("vendor", [False, True])
def test_retry_rejected_seed_batches_and_save_report(vendor):
    a, b = np.eye(3), np.eye(3)
    policy = Evolution(
        [Simd(width=np.int64(4)), Simd(width=float("nan")), Simd()], population=1
    )
    result = policy.run(
        Gemm(3, 3, 3), a, b, reference=a, budget=3, rounds=1, include_blas=vendor
    )
    assert len(result.refused) == 2
    report = json.loads(json.dumps(result.to_json(), allow_nan=False))
    assert Evolution.from_report(report).initial == (Simd(),)
