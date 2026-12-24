"""``Schedule.quantize_storage()``: an input kept in 16 or 8 bits."""

from __future__ import annotations

import re
import shutil
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Complex,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    reduce_sum,
)
from loopty.backends.c_isa_simd import encode_bf16_u16
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.schedule.helpers import IllegalCast

n, m = dims("n m")
F32 = np.float32


@kernel
def matvec(w: Arr[Fin[n], Fin[m], F32], x: Arr[Fin[m], F32], y: Arr[Fin[n], F32]):
    for t in y.dom:
        y[t] = reduce_sum(w[t, j] * x[j] for j in x.dom)


@kernel
def near(w: Arr[Fin[n], Ragged("near"), Real], y: Arr[Fin[n], Real]):
    for t in y.dom:
        y[t] = reduce_sum(w[t, j] for j in w.dom[t])


@kernel
def copied(w: Arr[Fin[n], F32], y: Arr[Fin[n], F32]):
    for i in y.dom:
        y[i] = w[i]


@pytest.fixture(scope="module")
def queue():
    cl = pytest.importorskip("pyopencl")
    try:
        return cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error as error:
        pytest.skip(f"no OpenCL device: {error}")


# {{{ every number of the two formats

BITS = np.arange(1 << 16, dtype=np.uint16)


def meaning(storage: str) -> np.ndarray:
    if storage == "fp16":
        return BITS.view(np.float16).astype(F32)
    return (BITS.astype(np.uint32) << 16).view(F32)


def same_numbers(got: np.ndarray, want: np.ndarray) -> None:
    nan = np.isnan(want)
    np.testing.assert_array_equal(np.isnan(got), nan)
    np.testing.assert_array_equal(got.view(np.uint32)[~nan], want.view(np.uint32)[~nan])


@pytest.mark.parametrize("storage", ["fp16", "bf16"])
@pytest.mark.parametrize("build", ["plain", "native", "clang", "compiled", "opencl"])
def test_every_number_is_read_as_numpy_reads_it(storage, build, request) -> None:
    schedule = Schedule(copied, target="c").quantize_storage(
        copied.w, storage, scale=None
    )
    kept = BITS.view(np.float16) if storage == "fp16" else BITS
    y = np.zeros(BITS.size, F32)
    if build == "opencl":
        LoopyExecutor(queue=request.getfixturevalue("queue")).run(
            schedule.retarget("opencl"), w=(kept,), y=y
        )
    elif build == "compiled":
        schedule.compiled()(w=(kept,), y=y)
    else:
        clang = shutil.which("clang")
        if build == "clang" and clang is None:
            pytest.skip("no clang here")
        schedule.compile_c(
            native=build != "plain", explicit_cc=clang if build == "clang" else None
        )(w=(kept,), y=y)
    same_numbers(y, meaning(storage))


@pytest.mark.parametrize("storage", ["fp16", "bf16"])
def test_every_number_is_stored_as_itself(storage) -> None:
    schedule = Schedule(copied, target="c").quantize_storage(
        copied.w, storage, scale=None
    )
    want = meaning(storage)
    kept = schedule.store(w=want)
    assert kept.error == 0
    nan = np.isnan(want)
    np.testing.assert_array_equal(kept.values.view(np.uint16)[~nan], BITS[~nan])


def test_bf16_rounds_once_to_nearest_even() -> None:
    values = np.sort(meaning("bf16")[: 0x7F80].astype(np.float64))
    at = np.random.default_rng(0).integers(0, values.size - 1, 3000)
    low, high = values[at], values[at + 1]
    middle = (low + high) / 2
    tried = np.concatenate([
        middle, np.nextafter(middle, np.inf), np.nextafter(middle, -np.inf),
        middle * (1 + 2.0**-40), low + (high - low) * 0.3,
    ])
    bits = encode_bf16_u16(tried)
    got = (bits.astype(np.uint32) << 16).view(F32).astype(np.float64)
    for value, found, code in zip(tried, got, bits, strict=True):
        k = int(np.searchsorted(values, value))
        around = values[max(k - 1, 0) : k + 1]
        gaps = [abs(Fraction(v) - Fraction(value)) for v in around]
        assert abs(Fraction(found) - Fraction(value)) == min(gaps)
        assert len(set(gaps)) > 1 or len(gaps) == 1 or code % 2 == 0
    np.testing.assert_array_equal(encode_bf16_u16(-tried), bits | 0x8000)


# }}}


def wide(rows: int, columns: int, dtype=F32) -> np.ndarray:
    """Rows of very different sizes, one of zeros, and a zero in each."""
    rng = np.random.default_rng(1)
    value = rng.standard_normal((rows, columns)) * 10.0 ** rng.integers(
        -6, 2, (rows, columns)
    )
    value *= 10.0 ** np.linspace(-37, 36, max(rows, 1))[:rows, None]
    value[1:2] = 0
    value[:, :1] = 0
    return value.astype(dtype)


@pytest.mark.parametrize("scale", ["per_row", "per_array"])
@pytest.mark.parametrize("storage", ["fp16", "bf16", "int8"])
@pytest.mark.parametrize("dtype", [F32, np.float64])
def test_the_bound_holds_for_rows_of_any_size(storage, scale, dtype) -> None:
    @kernel
    def each(w: Arr[Fin[n], Fin[m], dtype], y: Arr[Fin[n], Fin[m], F32]):
        for i in y.dom:
            for j in y.dom[i]:
                y[i, j] = w[i, j]

    schedule = Schedule(each, target="c").quantize_storage(
        each.w, storage, scale=scale
    )
    run = schedule.compiled()
    for shape in ((9, 40), (1, 1), (3, 0), (0, 3)):
        w, y = wide(*shape, dtype), np.zeros(shape, F32)
        kept = schedule.store(w=w)
        run(w=kept, y=y)
        away = np.abs(y.astype(np.float64) - w)
        assert kept.error == away.max(initial=0.0)
        factor = np.asarray(kept.scale, np.float64)
        factor = factor[:, None] if scale == "per_row" else factor
        if storage == "int8":
            assert np.all(np.abs(kept.values, dtype=np.int16) <= 127)
            allowed = factor * (0.5 + 2.0**-16)
        else:
            assert np.all(np.frexp(factor)[0] == 0.5)
            unit, least = (2.0**-11, -25) if storage == "fp16" else (2.0**-8, -134)
            allowed = np.maximum(unit * np.abs(w), np.ldexp(factor, least)) + 2.0**-150
        assert np.all(away <= allowed)
    if scale == "per_row" and storage != "int8":
        big = np.abs(wide(9, 40, dtype)[2:])
        kept = schedule.store(w=wide(9, 40, dtype))
        assert np.all(kept.values[1] == 0) and kept.scale[1] == 1
        assert big.max() > 1e30 and np.isfinite(kept.scale).all()


@pytest.mark.parametrize("storage", ["fp16", "bf16", "int8"])
def test_it_computes_what_the_kernel_does_on_the_stored_numbers(storage, queue) -> None:
    base = Schedule(matvec, target="c").quantize_storage(matvec.w, storage)
    fast = base.parallel(matvec.t).simd(matvec.j).with_host_isa()
    runs = [base.compiled(), base.compile_c(), fast.compiled(), fast.compile_c()]
    for rows, columns in ((5, 37), (3, 1), (0, 4), (4, 0)):
        w = np.random.default_rng(2).standard_normal((rows, columns)).astype(F32)
        x = np.linspace(-1, 1, columns, dtype=F32)
        want = np.zeros(rows, F32)
        kept = base.store(w=w)
        read = kept.values.astype(F32) if storage != "bf16" else (
            (kept.values.astype(np.uint32) << 16).view(F32)
        )
        matvec(w=read * kept.scale[:, None], x=x, y=want)
        for run in runs:
            for given in (w, kept, (kept.values, kept.scale)):
                y = np.ones(rows, F32)
                run(w=given, x=x, y=y)
                np.testing.assert_allclose(y, want, rtol=1e-5, atol=1e-6)
        if rows and columns:
            y = np.ones(rows, F32)
            LoopyExecutor(queue=queue).run(
                base.retarget("opencl"), w=kept, x=x, y=y
            )
            np.testing.assert_allclose(y, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("storage", ["fp16", "bf16", "int8"])
def test_ragged_rows_have_a_factor_each(storage) -> None:
    run = Schedule(near, target="c").quantize_storage(near.w, storage).compiled()
    offsets = np.array([0, 0, 2, 2, 5, 5], np.int32)
    w = np.array([1e30, -3e30, 1e-30, 2e-30, 5e-30])
    y = np.zeros(5)
    run(w=Rows(w, offsets=offsets), y=y)
    np.testing.assert_allclose(y, [0, -2e30, 0, 8e-30, 0], rtol=1e-2)


def test_numbers_that_are_not_finite() -> None:
    schedule = Schedule(matvec, target="c").quantize_storage(matvec.w)
    w = np.array([[np.inf, 1.0], [np.nan, -2.0]], F32)
    kept = schedule.store(w=w)
    assert kept.scale.tolist() == [2.0**-14, 2.0**-13]
    np.testing.assert_array_equal(kept.values * kept.scale[:, None], w)
    with pytest.raises(ValueError, match=r"w\[0, 0\] = inf, and int8 has no number"):
        Schedule(matvec).quantize_storage(matvec.w, "int8").store(w=w)


def test_a_number_that_would_overflow_is_refused() -> None:
    plain = Schedule(matvec, target="c").quantize_storage(matvec.w, scale=None)
    w = np.array([[1, 2], [3, 65520]], F32)
    with pytest.raises(OverflowError, match=r"w\[1, 1\] = 65520.0 is an infinity in "
                       r"fp16: pass scale='per_row'"):
        plain.store(w=w)
    w[1, 1] = 65519
    assert plain.store(w=w).values[1, 1] == 65504
    top = np.finfo(F32).max
    with pytest.raises(OverflowError, match="compute_dtype='fp64'"):
        Schedule(matvec).quantize_storage(matvec.w).store(w=np.full((1, 1), top))

    ragged = Schedule(near, target="c")
    rows = Rows(np.array([1.0, 1e300]), offsets=np.array([0, 1, 2], np.int32))
    with pytest.raises(OverflowError, match=r"w\[1, 0\] = 1e\+300 is outside float32"):
        ragged.quantize_storage(near.w).store(w=rows)
    y = np.zeros(2)
    ragged.quantize_storage(near.w, compute_dtype="fp64").compiled()(w=rows, y=y)
    np.testing.assert_allclose(y, [1, 1e300], rtol=2.0**-11)


def test_the_bound_is_in_the_reports() -> None:
    for storage, unit in (("fp16", 2.0**-11), ("bf16", 2.0**-8), ("int8", 1 / 254)):
        schedule = Schedule(matvec, target="c").quantize_storage(matvec.w, storage)
        (fact,) = [f for f in schedule.facts() if f.kind == "quant-error-bound"]
        said = fact.statement
        assert said.startswith("where store() or the call itself stores w in "), said
        assert "a caller passes in its place are not checked" in said
        assert fact.provenance["tier"] == "BOUNDED_APPROX"
        report = schedule.precision_report()
        assert fact in report.facts
        assert unit < report.worst_error_bound < 2.01 * unit + 1e-5


def test_the_conversion_of_each_target() -> None:
    schedule = Schedule(matvec, target="c").quantize_storage(matvec.w)
    assert "#if defined(__F16C__) && defined(__clang__)" in emit_code(schedule)
    assert "vload_half(" in emit_code(schedule.retarget("opencl"))
    assert "__half2float(w_fp16[" in emit_code(schedule.retarget("cuda"))
    brain = Schedule(matvec, target="c").quantize_storage(matvec.w, "bf16")
    assert "as_float(((uint) h) << 16)" in emit_code(brain.retarget("opencl"))
    assert "__uint_as_float(" in emit_code(brain.retarget("cuda"))


def test_the_parts_of_a_complex_array() -> None:
    @kernel
    def scaled(w: Arr[Fin[n], Fin[m], Complex], y: Arr[Fin[n], Complex]):
        for t in y.dom:
            y[t] = reduce_sum(1j * w[t, j] for j in w.dom[t])

    split = Schedule(scaled, target="c").split_complex()
    schedule = split.quantize_storage("w_re").quantize_storage("w_im")
    w, y = np.arange(6).reshape(2, 3) * (1 + 2j), np.zeros(2, np.complex128)
    schedule.compiled()(w=w, y=y)
    np.testing.assert_array_equal(y, 1j * w.sum(1))
    with pytest.raises(IllegalCast, match=r"take split_complex\(\) first"):
        Schedule(scaled, target="c").quantize_storage(scaled.w)


def test_what_is_refused() -> None:
    schedule = Schedule(matvec, target="c")
    with pytest.raises(IllegalCast, match="stores into y"):
        schedule.quantize_storage(matvec.y, scale=None)
    with pytest.raises(IllegalCast, match="has one index; pass scale='per_array'"):
        schedule.quantize_storage(matvec.x)
    with pytest.raises(IllegalCast, match="has to come before it"):
        schedule.simd(matvec.j).quantize_storage(matvec.w)
    with pytest.raises(ValueError, match="int8 holds whole numbers"):
        schedule.quantize_storage(matvec.w, "int8", scale=None)
    with pytest.raises(ValueError, match="stores fp16, bf16 or int8, not 'fp32'"):
        schedule.quantize_storage(matvec.w, "fp32")

    @kernel
    def positive(w: Arr[Fin[n], F32], y: Arr[Fin[n], F32]):
        for i in y.dom:
            y[i] = 0.0
            if w[i] > 0:
                y[i] = 1.0

    with pytest.raises(IllegalCast, match="can decide it the other way"):
        Schedule(positive).quantize_storage(positive.w, scale=None)

    given = {"x": np.zeros(2, F32), "y": np.zeros(1, F32)}
    stored = schedule.quantize_storage(matvec.w)
    with pytest.raises(TypeError, match=r"pass w\.astype\(np\.float32\)"):
        stored.compiled()(w=np.zeros((1, 2)), **given)
    with pytest.raises(TypeError, match=r"w=schedule\.store\(w=w\)"):
        stored.compile_c().bind(w=np.zeros((1, 2), F32), **given)
    other = schedule.quantize_storage(matvec.w, "bf16").store(w=np.zeros((1, 2), F32))
    with pytest.raises(TypeError, match="is stored as bf16"):
        stored.compiled()(w=other, **given)
    with pytest.raises(TypeError, match="takes w, the arrays that"):
        stored.store(x=given["x"])


def test_the_c_target_does_not_store_float16() -> None:
    @kernel
    def halved(x: Arr[Fin[n], F32], y: Arr[Fin[n], np.float16]):
        for i in y.dom:
            y[i] = x[i]

    with pytest.raises(Exception, match="reads float16 arrays and does not store"):
        emit_code(Schedule(halved, target="c"))


def test_the_page_runs(capsys) -> None:
    page = (Path(__file__).parents[1] / "docs/quantize-storage.md").read_text()
    code = "\n".join(re.findall(r"^```python\n(.*?)^```$", page, flags=re.M | re.S))
    exec(compile(code, "quantize-storage.md", "exec"), {"__name__": "page"})
    assert "w is stored in fp16" in capsys.readouterr().out
