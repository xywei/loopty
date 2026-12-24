"""CUDA and OpenCL code computes ``float16`` in ``float32``, and the ledger says so.

(#891) The emitted CUDA is compiled as C++, so no device is needed.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess

import numpy as np
import pytest

from loopty import (
    Arr,
    Real,
    Schedule,
    dims,
    emit_code,
    kernel,
    program,
    reduce_sum,
)
from loopty.schedule import UnbuildableSchedule

n, k = dims("n k")
f16, f32, f64 = np.float16, np.float32, np.float64


def _summed(term, element=f16, out=f16, dtype=None):
    @kernel
    def f(x: Arr[n, k, element], y: Arr[n, out]):
        for i in y.dom:
            y[i] = reduce_sum((term(x[i, r]) for r in x.dom[i]), dtype=dtype)

    return f


def _each(term, element=f16, out=f16):
    @kernel
    def f(x: Arr[n, k, element], y: Arr[n, out]):
        for i in y.dom:
            if x.dom[i].size > 1:
                y[i] = term(x[i, 0], x[i, 1])

    return f


@kernel
def updated(x: Arr[n, k, f16], y: Arr[n, f16]):
    for i, r in x.dom:
        y[i] += x[i, r]


@kernel
def updated_by_products(x: Arr[n, k, f16], y: Arr[n, f16]):
    for i, r in x.dom:
        y[i] += x[i, r] * x[i, r]


@kernel
def compared(x: Arr[n, k, f16], y: Arr[n, f16]):
    for i, r in x.dom:
        if r > 0:
            if x[i, r] * x[i, 0] >= x[i, r - 1]:
                y[i] += x[i, r]


#: A kernel, and the roundings of NumPy that the code leaves out.
CASES = {
    "sum": (_summed(lambda x: x), "each partial sum"),
    "sum to float32": (_summed(lambda x: x, out=f32), "each partial sum"),
    "sum of products": (_summed(lambda x: x * x), "each product and each partial sum"),
    "sum with dtype": (_summed(lambda x: x * x, out=f32, dtype=f32), "each product"),
    "float32 summed in float16": (
        _summed(lambda x: x, element=f32, dtype=f16), "each partial sum"
    ),
    "widened": (_summed(lambda x: np.float32(0) + x), None),
    "sum of float32": (_summed(lambda x: x * x, element=f32), None),
    "one product": (_each(lambda a, b: a * b), None),
    "one difference": (_each(lambda a, b: a - b), None),
    "one quotient": (_each(lambda a, b: a / b), None),
    "a product with a literal": (_each(lambda a, b: a * 0.1), None),
    "one product to float32": (_each(lambda a, b: a * b, out=f32), "each product"),
    "two operations": (_each(lambda a, b: a * b + a), "each product"),
    "three terms": (_each(lambda a, b: a + b + a), "each intermediate result"),
    "update": (updated, None),
    "update by products": (updated_by_products, "each product"),
    "condition": (compared, "each product"),
}


def _said(schedule: Schedule) -> list[str]:
    return [f.statement for f in schedule.facts() if "NumPy does" in f.statement]


@pytest.mark.parametrize("target", ["cuda:sm_90a", "opencl"])
@pytest.mark.parametrize("case", CASES)
def test_the_ledger_names_the_roundings_left_out(case, target) -> None:
    knl, words = CASES[case]
    said = _said(Schedule(knl, target=target))
    if words is None:
        assert said == []
    else:
        (said,) = said
        assert f"the kernel rounds {words} to float16, as NumPy does" in said


def _run_as_cpp(schedule: Schedule, tmp_path, given) -> None:
    """Run the CUDA code of a kernel of one work item, compiled for the host."""
    code = re.sub(r"#include <cuda_\w+\.h>", "", emit_code(schedule))
    source, library = tmp_path / "f.cpp", tmp_path / "f.so"
    source.write_text(
        "#include <cmath>\n#include <cstdint>\ntypedef _Float16 __half;\n"
        "#define __global__\n#define __launch_bounds__(x)\n#define __device__\n"
        "#define __forceinline__ inline\n"
        "static float __half2float(__half x) { return x; }\n"
        "static __half __float2half_rn(float x) { return (__half) x; }\n" + code
    )
    built = subprocess.run(
        ["g++", "-std=c++20", "-O1", "-shared", "-fPIC", "-w", str(source), "-o",
         str(library)], capture_output=True, text=True,
    )
    if "_Float16" in built.stderr:
        pytest.skip("this g++ has no _Float16")
    assert built.returncode == 0, built.stderr
    name = schedule.term.name
    (params,) = re.findall(rf"\b{name}\((.*?)\)\n", code, re.S)
    values = [given[each] for each in re.findall(r"(\w+)(?:,|$)", params)]
    getattr(ctypes.CDLL(str(library)), name)(*(
        value if isinstance(value, int) else value.ctypes.data_as(ctypes.c_void_p)
        for value in values
    ))


needs_gxx = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")


@needs_gxx
@pytest.mark.parametrize("case", CASES)
def test_the_numbers_differ_where_the_ledger_says_so(case, tmp_path) -> None:
    knl, words = CASES[case]
    element, out = (knl.term.array_types[name].dtype for name in "xy")
    x = np.random.default_rng(891).uniform(0.1, 1, (4000, 30)).astype(element)
    want, got = np.zeros(4000, out), np.zeros(4000, out)
    knl(x, want)
    given = {"x": x, "y": got, "n": 4000, "k": 30}
    _run_as_cpp(Schedule(knl, target="cuda:sm_90a"), tmp_path, given)
    assert np.array_equal(got, want) == (words is None)


@kernel
def rounded(x: Arr[n, f32], t: Arr[n, f16]):
    for i in t.dom:
        t[i] = x[i]


@kernel
def added(t: Arr[n, f16], w: Arr[n, f16], y: Arr[n, f32]):
    for i in y.dom:
        y[i] = (np.float32(0) + t[i]) + w[i]


@program
def through(x: Arr[n, f32], w: Arr[n, f16], y: Arr[n, f32]):
    t = Arr.zeros_like(w)
    rounded(x, t)
    added(t, w, y)


@needs_gxx
@pytest.mark.parametrize("step", [None, "contract", "substitute"])
def test_an_array_that_is_no_longer_stored_in_float16(step, tmp_path) -> None:
    """The program rounds what it stores in t. A window of t and its text do not."""
    schedules = [
        Schedule(through, target=target).fuse(through.rounded.i, through.added.i)
        for target in ("cuda:sm_90a", "opencl")
    ]
    if step is not None:
        schedules = [getattr(each, step)(through.t) for each in schedules]
    for each in schedules:
        said = _said(each)
        assert len(said) == (step is not None)
        assert all("rounds each value it stores to float16" in text for text in said)
    x = np.random.default_rng(891).uniform(0.1, 1, 100).astype(f32)
    w, want, got = np.ones(100, f16), np.zeros(100, f32), np.zeros(100, f32)
    through(x, w, want)
    given = {"x": x, "w": w, "y": got, "n": 100, "t": np.zeros(100, f16)}
    _run_as_cpp(schedules[0], tmp_path, given)
    assert np.array_equal(got, want) == (step is None)


@pytest.mark.parametrize("target", ["cuda:sm_90a", "opencl"])
def test_an_exact_result_is_refused(target) -> None:
    schedule = Schedule(_summed(lambda x: x, out=Real.exact), target=target)
    with pytest.raises(UnbuildableSchedule, match="y is exact") as refused:
        emit_code(schedule)
    assert "write np.float32(0) + x[i]" in str(refused.value)
    assert refused.value.fact.kind == "buildable"
    assert not schedule.buildable[0]
    wide = Schedule(_summed(lambda x: np.float64(0) + x, out=Real.exact), target=target)
    assert wide.buildable[0]


def test_an_exact_result_is_refused_through_another_array() -> None:
    @kernel
    def f(x: Arr[n, k, f16], y: Arr[n, f32], z: Arr[n, Real.exact]):
        for i in y.dom:
            y[i] = reduce_sum(x[i, r] for r in x.dom[i])
        for i in y.dom:
            z[i] = y[i]

    ok, reason = Schedule(f, target="cuda:sm_90a").buildable
    assert not ok
    assert "z is exact" in reason
