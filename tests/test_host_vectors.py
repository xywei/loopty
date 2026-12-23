from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.executor import emit_code
from loopty.math import abs, cosh, sqrt
from loopty.schedule import IllegalCast
from loopty.stdlib.host_vectors import vectorize


@kernel
def samples(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    center: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in y.dom:
        d = x[i, j] - center[i]
        y[i, j] = abs(x[i, j]) * 2.0 + 1.0 / sqrt(1.0 + d * d)


@kernel
def hyperbolic(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = cosh(x[i])


@kernel
def transpose(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i, j in y.dom:
        y[i, j] = x[j, i]


@kernel
def reverse(x: Arr[Fin[8], Real], y: Arr[Fin[8], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = x[7 - i]


@kernel
def guarded(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if x[i] > 0.0:
            y[i] = x[i]


@pytest.mark.parametrize("width", [2, 4, 8])
def test_vector_body_and_partial_rows(width):
    start = Schedule(samples).with_host_isa(contract=False)
    v = vectorize(start, samples.j, width)
    assert len(v.schedule.history) == len(start.history) + 2
    assert f"vector_size({width * 8})" in v.source
    assert "vector_size" not in emit_code(v.schedule)
    assert v.source.count("__builtin_memcpy") == 2
    assert "__builtin_sqrt" in v.source
    assert "__builtin_fabs" in v.source
    call = v.compiled()
    for n in (0, 1, width - 1, width, width + 1, 3 * width - 1):
        # Deliberately start one double past a naturally aligned array.
        data = np.linspace(-1, 2, 2 * n + 1)[1:].reshape(2, n)
        center = np.array([1.0, -1.0])
        buf = np.full(data.size + 2, -20.0)
        out = buf[1:-1].reshape(data.shape)
        call(x=data, center=center, y=out)
        delta = data - center[:, None]
        np.testing.assert_allclose(
            out, np.abs(data) * 2 + 1 / np.sqrt(1.0 + delta * delta), rtol=1e-14
        )
        np.testing.assert_array_equal(buf[[0, -1]], [-20.0, -20.0])


def test_math_tail_and_assumption_contract():
    op = vectorize(Schedule(hyperbolic).assume(hyperbolic.n >= 4), hyperbolic.i, 4)
    call = op.compiled()
    x = np.arange(7.0)
    out = np.empty_like(x)
    call.prepare(x=x, y=out)()
    np.testing.assert_allclose(out, np.cosh(x), rtol=1e-14)
    with pytest.raises(ValueError):
        call(x=x[:2], y=out[:2])


def test_refuse_missing_access_proofs():
    with pytest.raises(ValueError, match="stride-one"):
        vectorize(Schedule(transpose), transpose.j, 4)
    with pytest.raises(ValueError, match="stride-one"):
        vectorize(Schedule(reverse), reverse.i, 4)
    with pytest.raises(ValueError, match="innermost"):
        vectorize(Schedule(samples), samples.i, 4)
    with pytest.raises(ValueError, match="unguarded"):
        vectorize(Schedule(guarded), guarded.i, 4)
    with pytest.raises(ValueError, match="width"):
        vectorize(Schedule(hyperbolic), hyperbolic.i, True)


@kernel
def fill(y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = 2.0


@kernel
def scale(a: Real, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = a * x[i]


@kernel
def single(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = x[i]


def test_broadcast_constants_and_scalar():
    x, y = np.arange(7.0), np.empty(7)
    vectorize(Schedule(fill), fill.i, 4).compiled()(y=y)
    np.testing.assert_array_equal(y, np.full(7, 2.0))
    vectorize(Schedule(scale), scale.i, 4).compiled()(a=1.5, x=x, y=y)
    np.testing.assert_array_equal(y, 1.5 * x)


def test_unsupported_edits_and_precision():
    prior = Schedule(samples).split(samples.i, 4)
    with pytest.raises(ValueError, match="splits"):
        vectorize(prior, samples.j, 4)
    prior = Schedule(samples).simd(samples.i)
    with pytest.raises(ValueError, match="tags"):
        vectorize(prior, samples.j, 4)
    with pytest.raises(ValueError, match="Real"):
        vectorize(Schedule(single), single.i, 4)
    outer = vectorize(Schedule(samples).parallel(samples.i), samples.j, 4)
    assert "#pragma omp parallel for" in outer.source
    assert "vector_size(32)" in outer.source


@kernel
def dots(
    a: Arr[Fin[m], Fin[n], Real.reassoc],  # noqa: F821
    b: Arr[Fin[n], Real.reassoc],  # noqa: F821
    y: Arr[Fin[m], Real.reassoc],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] * b[j] for j in b.dom)


@kernel
def strict(
    x: Arr[Fin[m], Fin[n], Real.exact],  # noqa: F821
    y: Arr[Fin[m], Real.exact],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def reciprocal(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = 1.0 / x[i]


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("width", [2, 4, 8])
def test_lane_sums(width, masked):
    plan = Schedule(dots).realize(dots.y, tree=True)
    op = vectorize(plan, dots.j, width, masked=masked)
    assert op.schedule.reassociated == {"y"}
    assert op.masked == masked
    assert "ltv_sum += ltv_result" in op.source
    assert ("ltv_count" in op.source) == masked
    run = op.compiled()
    rng = np.random.default_rng(13)
    for n in (0, 1, width - 1, width, width + 1, 2 * width + 3):
        x = rng.normal(size=3 * n + 2)
        x[0] = x[-1] = np.nan
        a = x[1:-1].reshape(3, n)
        b = rng.normal(size=n)
        result = np.full(5, -2.0)
        run(a=a, b=b, y=result[1:-1])
        np.testing.assert_allclose(result[1:-1], a @ b, atol=1e-14, rtol=1e-14)
        np.testing.assert_array_equal(result[[0, -1]], -2.0)


def test_vector_sum_permissions():
    with pytest.raises(ValueError, match="realize"):
        vectorize(Schedule(dots), dots.j, 4)
    with pytest.raises(ValueError, match="realize"):
        vectorize(Schedule(dots).realize(dots.y, tree=False), dots.j, 4)
    with pytest.raises(IllegalCast, match="exact"):
        Schedule(strict).realize(strict.y)
    with pytest.raises(ValueError, match="only reduction axis"):
        vectorize(Schedule(dots).realize(dots.y), dots.i, 4)
    with pytest.raises(ValueError, match="masked"):
        vectorize(Schedule(scale), scale.i, 4, masked=1)


def test_masked_loads_and_stores():
    op = vectorize(Schedule(reciprocal), reciprocal.i, 4, masked=True)
    assert "ltv_x0[ltv_j] = ltv_x0[0]" in op.source
    call = op.compiled()
    for n in range(10):
        x = np.arange(1.0, n + 1.0)
        out = np.full(n + 2, 77.0)
        call(x=x, y=out[1:-1])
        np.testing.assert_array_equal(out[1:-1], 1 / x)
        np.testing.assert_array_equal(out[[0, -1]], 77.0)


@kernel
def positive_root(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        if x[i] > 0.0:
            y[i] = sqrt(x[i])


def test_masked_predicate_compacts_and_scatters():
    op = vectorize(Schedule(positive_root), positive_root.i, 4, masked=True)
    assert "ltv_pos" in op.source
    call = op.compiled()
    x = np.array([-1.0, 4.0, -2.0, 16.0, -2.0, -3.0, -4.0, -5.0, 25.0, -6.0, 36.0])
    for n in (0, 1, 3, 4, 5, 8, 10, 11):
        out = np.full(13, -10.0)
        call(x=x[:n], y=out[1 : n + 1])
        expected = np.full_like(out, -10.0)
        np.sqrt(x[:n], out=expected[1 : n + 1], where=x[:n] > 0)
        np.testing.assert_array_equal(out, expected)


@kernel
def columns(
    a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for j in y.dom:
        y[j] = reduce_sum(a[i, j] * b[i] for i in b.dom)


def test_strided_reduction_refused():
    with pytest.raises(ValueError, match="stride-one"):
        vectorize(Schedule(columns).realize(columns.y), columns.i, width=4)
