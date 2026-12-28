# ruff: noqa: F821
"""``precision()`` of kernels with complex numbers."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import (
    Arr,
    Complex,
    DType,
    Fin,
    Real,
    Schedule,
    dims,
    emit_code,
    kernel,
    let,
    reduce_sum,
    trace_precision,
)
from loopty.ir.term import ArrType

n, m = dims("n m")
T = DType("T", default=Real, kind="floating")


@kernel
def rows(
    a: Arr[Fin[n], Fin[m], Real],
    z: Arr[Fin[m], Complex],
    c: Arr[Fin[1], Complex],
    y: Arr[Fin[n], Complex],
):
    for i in y.dom:
        y[i] = c[0] * reduce_sum(a[i, j] * z[j] * 2j for j in z.dom) + 0.1


@kernel
def of_a_name(z: Arr[Fin[n], np.complex128], y: Arr[Fin[n], np.complex128]):
    for i in y.dom:
        twice = let(z[i] * 2j)
        y[i] = reduce_sum(twice * j for j in Fin[3])


@kernel
def squares(z: Arr[Fin[n], Complex], y: Arr[Fin[1], Real]):
    y[0] = reduce_sum(abs(z[i]) ** 2 + z[i].real for i in z.dom)


@kernel
def beside_a_type(a: Arr[Fin[n], T], z: Arr[Fin[n], Complex]):
    for i in z.dom:
        z[i] = a[i] * 1j


@kernel
def narrow_beside_complex(a: Arr[Fin[n], Real], z: Arr[Fin[n], Complex]):
    for i in z.dom:
        z[i] = a[i] * 1j


@kernel
def scaled(c: Complex, s: Real, y: Arr[Fin[n], Complex]):
    for i in y.dom:
        y[i] *= c * s


def dtypes(term) -> dict:
    found = {}
    for name, typ in term.params:
        array = isinstance(typ, ArrType)
        found[name] = typ.dtype if array else typ
    return found


def inputs(knl, real=np.float64, size=5):
    """Arrays for ``knl``, whose output is zero, in the precision of ``real``."""
    rng = np.random.default_rng(0)
    kinds = {np.float32: np.complex64, np.float64: np.complex128}
    made = {}
    for name, typ in knl.term.params:
        shape = tuple(a if isinstance(a, int) else size for a in typ.axes)
        values = rng.normal(size=shape)
        if "omplex" in str(typ.dtype):
            values = values + 1j * rng.normal(size=shape)
            made[name] = values.astype(kinds[real])
        else:
            made[name] = values.astype(real)
    out = knl.term.params[-1][0]
    made[out] = np.zeros_like(made[out])
    return made, out


KERNELS = [rows, of_a_name, squares, beside_a_type]


@pytest.mark.parametrize("knl", [*KERNELS, scaled], ids=lambda k: k.__name__)
@pytest.mark.parametrize("target", ["c", "opencl"])
def test_a_complex_kernel_in_fp32_has_no_double_array(knl, target) -> None:
    schedule = Schedule(knl, target=target).precision("fp32")
    held = dtypes(schedule.term)
    assert set(held.values()) <= {np.complex64, np.float32}
    code = emit_code(schedule)
    header = code[code.index("(", code.index(schedule.term.name)) :].split("{")[0]
    assert "double" not in header, code
    assert schedule.precision_report().stages[0].storage_fmt == "fp32"


@pytest.mark.parametrize("knl", KERNELS, ids=lambda k: k.__name__)
@pytest.mark.parametrize("accum", [None, "fp64"])
def test_a_complex_kernel_in_fp32_computes_the_same(knl, accum) -> None:
    compiled = Schedule(knl, target="c").precision("fp32", accum=accum).compiled()
    for size in (1, 5):
        given, out = inputs(knl, size=size)
        knl(**given)
        single, _ = inputs(knl, np.float32, size)
        compiled(**single)
        assert np.any(single[out])
        np.testing.assert_allclose(single[out], given[out], rtol=2e-5, atol=1e-6)


def test_the_accumulator_of_a_complex_sum_is_complex() -> None:
    """It was a float, and the imaginary part of the sum was gone."""
    code = emit_code(Schedule(rows, target="c").precision("fp32", accum="fp64"))
    assert "double complex acc_j" in code
    code = emit_code(Schedule(rows, target="c").precision("fp32"))
    assert "float complex acc_j" in code


def test_one_complex_array_by_its_name() -> None:
    schedule = Schedule(rows, target="c").precision({"z": "fp32", "*": "fp64"})
    held = dtypes(schedule.term)
    assert held["z"] == np.complex64 and held["y"] == np.complex128
    assert held["a"] == np.float64


def test_formats_that_c_does_not_have_are_rounded_at_the_call() -> None:
    given, _ = inputs(rows)
    rows(**given)
    rounded, _ = inputs(rows)
    schedule = Schedule(rows, target="c").precision("bf16", strict=False)
    schedule.compiled()(**rounded)
    np.testing.assert_allclose(rounded["y"], given["y"], rtol=0.05)
    assert "double" not in emit_code(schedule).split("{")[0]


def test_two_halves_are_refused_with_what_to_do() -> None:
    with pytest.raises(TypeError, match=r"z is complex.*precision\(\{'z': 'fp32'"):
        rows.refine_precision("fp16")
    single = {name: "fp32" for name in ("z", "c", "y")}
    assert rows.refine_precision({"*": "fp16", **single})


def test_the_parts_of_a_split_kernel_are_single_too() -> None:
    schedule = Schedule(rows, target="c").split_complex().precision("fp32")
    assert "double" not in emit_code(schedule).split("{")[0]
    given, _ = inputs(rows)
    rows(**given)
    single, _ = inputs(rows, np.float32)
    schedule.compiled()(**single)
    np.testing.assert_allclose(single["y"], given["y"], rtol=2e-5)


def test_a_batched_complex_kernel() -> None:
    batched = Schedule(rows, target="c").batch("rhs", 2).source
    single = batched.refine_precision(np.float32)
    held = dtypes(single.term)
    assert set(held.values()) <= {np.complex64, np.float32}


def test_single_reals_beside_double_complex_numbers_run_in_python() -> None:
    a, z = np.arange(3, dtype=np.float32), np.zeros(3, np.complex128)
    narrow_beside_complex(a=a, z=z)
    np.testing.assert_array_equal(z, a * 1j)


def test_the_precision_of_a_complex_run_is_traced() -> None:
    given, _ = inputs(rows)
    report = trace_precision(rows, given, candidate_precision="fp32")
    assert "y" in str(report.to_dict())
