"""Tests for #755 (L5): proved rounding bounds in schedule.certify()."""
# ruff: noqa: F821 - kernel annotations bind symbolic size parameters

from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.schedule.certificate import RoundingBound

F32 = np.float32
F64 = np.float64


@pytest.fixture(scope="module")
def lean() -> None:
    if shutil.which("lean") and not os.environ.get("LANKY_LEAN_DISABLE"):
        return
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail("LANKY_LEAN_TEST_REQUIRED is set, but there is no Lean")
    pytest.skip("no Lean")


@kernel
def sum_f32(x: Arr[Fin[n], F32], y: Arr[Fin[1], F32]):
    y[0] = reduce_sum(x[j] for j in x.dom)


@kernel
def sum_f64(x: Arr[Fin[n], F64], y: Arr[Fin[1], F64]):
    y[0] = reduce_sum(x[j] for j in x.dom)


@kernel
def dot_f32(x: Arr[Fin[n], F32], w: Arr[Fin[n], F32], y: Arr[Fin[1], F32]):
    y[0] = reduce_sum(x[j] * w[j] for j in x.dom)


@kernel
def dot_f64(x: Arr[Fin[n], F64], w: Arr[Fin[n], F64], y: Arr[Fin[1], F64]):
    y[0] = reduce_sum(x[j] * w[j] for j in x.dom)


@kernel
def matvec_f32(
    A: Arr[Fin[m], Fin[n], F32], x: Arr[Fin[n], F32], y: Arr[Fin[m], F32]
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


def _bad_inputs(rng: np.random.Generator, size: int, dtype: Any) -> np.ndarray:
    """Adversarial inputs with wide dynamic range and severe cancellation."""
    half = rng.standard_normal(size // 2) * (10.0 ** rng.uniform(-4, 4, size // 2))
    cancel = -half * (1.0 + 1e-5 * rng.standard_normal(size // 2))
    vals = np.concatenate([half, cancel])
    return rng.permutation(vals).astype(dtype)


# {{{ 1. certify() reports proved bounds for split, reordered, and vector reductions


@pytest.mark.lean
def test_certify_reports_proved_bound_for_reordered_sum_and_dot(lean: None) -> None:
    # Sum: expand + split + interchange regroups the addition order.
    s_sum = (
        Schedule(sum_f32)
        .expand_reduction(sum_f32.loops.j)
        .split(sum_f32.loops.j, 4)
        .interchange(sum_f32.loops.j.inner, sum_f32.loops.j.outer)
    )
    res_sum = s_sum.certify()
    assert res_sum.certified, str(res_sum)
    assert len(res_sum.rounding_bounds) == 1
    b_sum = res_sum.rounding_bounds[0]
    assert isinstance(b_sum, RoundingBound)
    assert b_sum.applies is True
    assert b_sum.kind == "sum"
    assert b_sum.precision == "float32"
    assert b_sum.digits == 24
    assert b_sum.theorem == "Loopty.numbers_diff_within"
    assert "Loopty.numbers_diff_within" in str(res_sum)

    # Dot product: expand + split + interchange regroups the dot product.
    s_dot = (
        Schedule(dot_f64)
        .expand_reduction(dot_f64.loops.j)
        .split(dot_f64.loops.j, 4)
        .interchange(dot_f64.loops.j.inner, dot_f64.loops.j.outer)
    )
    res_dot = s_dot.certify()
    assert res_dot.certified, str(res_dot)
    assert len(res_dot.rounding_bounds) == 1
    b_dot = res_dot.rounding_bounds[0]
    assert b_dot.applies is True
    assert b_dot.kind == "dot"
    assert b_dot.precision == "float64"
    assert b_dot.digits == 53
    assert b_dot.theorem == "Loopty.dot_diff_within"
    assert "Loopty.dot_diff_within" in str(res_dot)


def test_certify_reports_bound_for_split_and_vector_reductions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Split and vectorized reductions attach their proved rounding bound."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")

    # Vector reduction via split + simd on an expanded dot product.
    s_vec = (
        Schedule(dot_f32)
        .expand_reduction(dot_f32.loops.j)
        .split(dot_f32.loops.j, 4)
        .interchange(dot_f32.loops.j.inner, dot_f32.loops.j.outer)
    )
    res_vec = s_vec.certify()
    assert len(res_vec.rounding_bounds) == 1
    b_vec = res_vec.rounding_bounds[0]
    assert b_vec.applies and b_vec.kind == "dot"
    assert b_vec.theorem == "Loopty.dot_diff_within"

    # Split reduction (`split_reduce` via `running`).
    s_split_red = (
        Schedule(sum_f32)
        .split(sum_f32.y.j, 4)
        .running(sum_f32.y.j.outer, keep="R")
        .split_reduce(sum_f32.y.j.outer, parts=2)
    )
    res_sr = s_split_red.certify()
    assert res_sr.rounding_bounds
    b_sr = res_sr.rounding_bounds[0]
    assert b_sr.applies and b_sr.kind == "sum"
    assert b_sr.theorem == "Loopty.numbers_diff_within"


# }}}


# {{{ 2. Proved bound compared with measured differences on bad inputs


@pytest.mark.parametrize(
    ("knl", "dtype"),
    [(sum_f32, F32), (sum_f64, F64)],
)
def test_sum_bound_holds_on_adversarial_cancellation_inputs(
    knl, dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    base = Schedule(knl)
    reordered = (
        Schedule(knl)
        .expand_reduction(knl.loops.j)
        .split(knl.loops.j, 8)
        .interchange(knl.loops.j.inner, knl.loops.j.outer)
    )
    split_red = (
        Schedule(knl)
        .split(knl.y.j, 8)
        .running(knl.y.j.outer, keep="R")
        .split_reduce(knl.y.j.outer, parts=4)
    )
    (bound,) = reordered.certify().rounding_bounds
    assert bound.applies

    run_base = base.compiled()
    run_reord = reordered.compiled()
    run_split = split_red.compiled()

    rng = np.random.default_rng(123)
    for size in (64, 256, 1024):
        x = _bad_inputs(rng, size, dtype)
        y_base = np.zeros(1, dtype)
        y_reord = np.zeros(1, dtype)
        y_split = np.zeros(1, dtype)
        run_base(x=x, y=y_base)
        run_reord(x=x, y=y_reord)
        run_split(x=x, y=y_split)

        limit = bound.evaluate(np.abs(x))
        assert limit > 0.0
        diff_reord = abs(float(y_reord[0]) - float(y_base[0]))
        diff_split = abs(float(y_split[0]) - float(y_base[0]))
        assert diff_reord <= limit
        assert diff_split <= limit


@pytest.mark.parametrize(
    ("knl", "dtype"),
    [(dot_f32, F32), (dot_f64, F64)],
)
def test_dot_bound_holds_on_adversarial_cancellation_inputs(
    knl, dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    base = Schedule(knl)
    reordered = (
        Schedule(knl)
        .expand_reduction(knl.loops.j)
        .split(knl.loops.j, 8)
        .interchange(knl.loops.j.inner, knl.loops.j.outer)
    )
    (bound,) = reordered.certify().rounding_bounds
    assert bound.applies

    run_base = base.compiled()
    run_reord = reordered.compiled()

    rng = np.random.default_rng(456)
    for size in (64, 256, 1024):
        x = _bad_inputs(rng, size, dtype)
        w = _bad_inputs(rng, size, dtype)
        y_base = np.zeros(1, dtype)
        y_reord = np.zeros(1, dtype)
        run_base(x=x, w=w, y=y_base)
        run_reord(x=x, w=w, y=y_reord)

        prod_abs = np.abs(x.astype(np.float64) * w.astype(np.float64))
        limit = bound.evaluate(prod_abs)
        assert limit > 0.0
        diff = abs(float(y_reord[0]) - float(y_base[0]))
        assert diff <= limit


def test_vectorized_matvec_dot_bound_holds_on_bad_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    base = Schedule(matvec_f32)
    vec = (
        Schedule(matvec_f32)
        .expand_reduction(matvec_f32.loops.j)
        .split(matvec_f32.loops.j, 4)
        .interchange(matvec_f32.loops.j.inner, matvec_f32.loops.j.outer)
        .assume(matvec_f32.sizes.m % 4 == 0)
        .split(matvec_f32.loops.i, 4)
        .simd(matvec_f32.loops.i.inner)
    )
    (bound,) = vec.certify().rounding_bounds
    assert bound.applies and bound.kind == "dot"

    rng = np.random.default_rng(789)
    m_sz, n_sz = 8, 128
    A = np.stack([_bad_inputs(rng, n_sz, F32) for _ in range(m_sz)])
    x = _bad_inputs(rng, n_sz, F32)
    y_base = np.zeros(m_sz, F32)
    y_vec = np.zeros(m_sz, F32)
    base.compiled()(A=A, x=x, y=y_base)
    vec.compiled()(A=A, x=x, y=y_vec)

    for row in range(m_sz):
        limit = bound.evaluate(np.abs(A[row].astype(np.float64) * x.astype(np.float64)))
        assert abs(float(y_vec[row]) - float(y_base[row])) <= limit


# }}}


# {{{ 3. Fast-math flags invalidate the rounding bound


@pytest.mark.parametrize(
    "flags",
    [
        ["-ffast-math"],
        "-Ofast",
        ["-O3", "-fassociative-math"],
        ["-funsafe-math-optimizations"],
        ["-cl-fast-relaxed-math"],
        ["--use_fast_math"],
    ],
)
def test_fast_math_flag_reports_bound_does_not_apply(
    flags, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    sched = (
        Schedule(dot_f32)
        .expand_reduction(dot_f32.loops.j)
        .split(dot_f32.loops.j, 4)
        .interchange(dot_f32.loops.j.inner, dot_f32.loops.j.outer)
    )
    result = sched.certify(flags=flags)
    assert len(result.rounding_bounds) == 1
    bound = result.rounding_bounds[0]
    assert bound.applies is False
    assert "breaks the standard rounding model" in bound.inapplicable_reason
    assert "does not apply" in str(result)
    with pytest.raises(ValueError, match="breaks the standard rounding model"):
        bound.evaluate([1.0, 2.0, 3.0, 4.0])


# }}}
