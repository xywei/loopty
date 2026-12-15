"""Hand-sized verification only. No timing assertions."""

import numpy as np
import pytest
from benchmarks.plate_crossing import POLICIES, Engine, initial, spectral, validate
from examples.steps.step_52 import plan, reference, sample


@pytest.mark.parametrize("tick", [0, 1, 7, 36])
def test_independent_sine_solution(tick):
    rng = np.random.default_rng(52)
    field = np.zeros((11, 16))
    field[1:-1, 1:-1] = rng.uniform(0, 80, (9, 14))
    np.testing.assert_allclose(
        spectral(field, tick), reference(field, tick), atol=1e-12
    )


@pytest.fixture(scope="module")
def engine():
    return Engine(sample(), plan().compiled())


@pytest.mark.parametrize(
    "goal,limit,expected", [(80, 10, 0), (12, 36, 36), (12, 50, 36), (12, 35, None)]
)
def test_exact_detection(engine, goal, limit, expected):
    assert validate(engine, goal, limit)[0] == expected
    for method in ("every", *POLICIES):
        engine.reset()
        result = engine.measure(method, 1 if method == "every" else 7, goal, limit)
        if method == "sample" and expected == 36:
            assert result.first == min(limit, 42)
        else:
            assert result.first == expected
        assert result.ticks >= (limit if expected is None else expected)
        assert result.checks <= result.scans <= result.ticks
        if method.endswith("local"):
            assert result.scans == result.ticks
            assert result.replay == 0


def test_checkpoint_bisection_and_overrun(engine):
    engine.reset()
    result = engine.measure("periodic-replay", 8, 12, 64)
    assert (result.first, result.checks, result.replay, result.ticks) == (36, 8, 7, 47)
    engine.reset()
    result = engine.measure("batched-local", 8, 12, 64)
    assert (result.first, result.checks, result.replay, result.ticks) == (36, 5, 0, 40)


def test_tied_threshold_and_changing_peak():
    a = initial(24, "two")
    goal = float(reference(a, 10).max())
    engine = Engine(a, plan().compiled())
    tick, _ = validate(engine, goal, 22)
    assert tick == 10
    for method in POLICIES[1:]:
        engine.reset()
        assert engine.measure(method, 16, goal, 22).first == tick


def test_constant_patch_never_heats_up():
    from benchmarks.plate_holdout import cases

    # Preserve the actual counterexamples. The original left fold
    # rounded one ulp above the incoming maximum on these five fields.
    run = plan().compiled()
    failures = []
    for index, x, _ in cases():
        m = float(x.max())
        old = (
            4 * x[1:-1, 1:-1] + x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:]
        ) / 8
        if old.max() > m:
            failures.append(index)
        out = np.zeros_like(x)
        run(old=x, new=out)
        np.testing.assert_array_equal(out, reference(x, 1))
        assert out.max() <= m
    assert failures == [0, 7, 11, 13, 18]
