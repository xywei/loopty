"""Selection exercises real tiny kernels with a deterministic test clock."""

from itertools import count

import numpy as np
import pytest
from benchmarks.kernels import Gemm, Mma, Simd, tuning


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr(tuning, "perf_counter", count().__next__)


def test_search_replay_and_bound():
    a = np.arange(12, dtype=float).reshape(3, 4)
    b = np.arange(20, dtype=float).reshape(4, 5)
    schedule = Simd(rows=2, width=4, pack=True)

    def proposals():
        yield Mma(sm=90)
        yield Simd(contract=True)
        yield schedule
        raise AssertionError("over budget")

    report = Gemm(3, 5, 4).tune(
        proposals(), a, b, reference=a @ b, budget=3, rounds=3, batch=2
    )
    assert report.best.schedule == schedule
    assert report.best.checks
    assert report.best.samples_s == (0.5,) * 3
    assert len(report.refused) == 2
    assert "backend" in report.refused[0].reason
    assert "allow_fma" in report.refused[1].reason
    a += 1
    np.testing.assert_array_equal(report.run(), a @ b)


def test_include_vendor_explicitly(monkeypatch):
    a = np.arange(12, dtype=float).reshape(4, 3)
    b = np.arange(20, dtype=float).reshape(5, 4)
    s = Simd(rows=2, width=4, pack=True)
    p = Gemm(3, 5, 4, transpose_a=True, transpose_b=True)
    # First two intervals are initial calls. Then time one shuffled round.
    monkeypatch.setattr(tuning, "perf_counter", iter([0, 1, 1, 2, 2, 6, 6, 7]).__next__)
    result = p.tune([s], a, b, reference=a.T @ b.T, include_blas=True, rounds=1, seed=0)
    assert [x.median_s for x in result.trials] == [1, 4]
    assert result.best.schedule == s
    assert result.trials[-1].schedule == "numpy.matmul"
    np.testing.assert_array_equal(result.run(), a.T @ b.T)


def test_bad_reference_and_no_winner():
    x, y = np.eye(2), np.eye(2)
    p = Gemm(2, 2, 2)
    r = p.tune([Simd()], x, y, reference=x + 1, include_blas=True)
    assert r.best is None
    assert len(r.refused) == 2
    assert all("reference mismatch" in row.reason for row in r.refused)
    with pytest.raises(ValueError, match="no candidate"):
        r.run()
    with pytest.raises(ValueError, match="finite FP64"):
        p.tune([], x, y, reference=x * np.nan)
    with pytest.raises(ValueError, match="finite nonnegative"):
        p.tune([], x, y, reference=x, rtol=np.inf)
    with pytest.raises(ValueError, match="boolean"):
        p.tune([], x, y, reference=x, include_blas=1)
    with pytest.raises(ValueError, match="rounds"):
        p.tune([], x, y, reference=x, rounds=0)


def test_caller_controls_batches_and_survivors_are_remeasured(monkeypatch):
    from benchmarks.kernels import Kernel

    prepared = []
    prepare = Kernel.prepare

    def track(kernel, *args, **kwargs):
        prepared.append(kernel.schedule)
        return prepare(kernel, *args, **kwargs)

    monkeypatch.setattr(Kernel, "prepare", track)
    a, b = np.eye(3), np.eye(3)
    first, second = Simd(rows=2), Simd(rows=4)
    measure = tuning.measurement_session(Gemm(3, 3, 3), a, b, reference=a, rounds=1)
    initial = measure([first])
    assert initial.best.samples_s == (1,)
    # Bind only the newcomer. The first recipe's old sample would beat it,
    # but the shared timing round shows the newcomer is faster.
    monkeypatch.setattr(tuning, "perf_counter", iter([0, 1, 1, 3, 3, 9]).__next__)
    result = measure([first, second])
    assert prepared == [first, second]
    assert [(t.schedule, t.generation, t.samples_s) for t in result.trials] == [
        (second, 1, (2,)),
        (first, 0, (6,)),
    ]
    assert tuning.schedules_from_report(result.to_json()) == (second, first)
    monkeypatch.setattr(tuning, "perf_counter", count().__next__)
    assert [t.samples_s for t in measure([]).trials] == [(1,), (1,)]
    assert prepared == [first, second]
    assert initial.best.samples_s == (1,)
