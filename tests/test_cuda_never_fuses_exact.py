"""An exact result on CUDA has no fused multiply-add, whoever compiles the text (#899).

``ptxas`` fuses as well, so the machine code is read and not the PTX alone. nvcc is
needed for that, and no device.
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
    Pipeline,
    Real,
    Schedule,
    Stage,
    dims,
    emit_code,
    kernel,
    reduce_sum,
)
from loopty.backends.cuda.build import build_cubin, build_kernel, contraction_flags
from loopty.verify.isl_reading import declining

(n,) = dims("n")
f32, exact = np.float32, Real.exact


def _of(term, element=exact, out=exact):
    @kernel
    def f(a: Arr[n, element], b: Arr[n, element], c: Arr[n, element], y: Arr[n, out]):
        for i in y.dom:
            y[i] = term(a[i], b[i], c[i])

    return f


@kernel
def dot(a: Arr[n, exact], b: Arr[n, exact], y: Arr[1, exact]):
    y[0] = reduce_sum(a[i] * b[i] for i in a.dom)


@kernel
def mixed(a: Arr[n, f32], b: Arr[n, np.int32], c: Arr[n, exact], y: Arr[n, exact]):
    for i in y.dom:
        y[i] = a[i] * a[i] + a[i] * 0.1 + c[i] * b[i] - b[i] * b[i] - i


CASES = {
    "a * b + c": _of(lambda a, b, c: a * b + c),
    "a * b - c": _of(lambda a, b, c: a * b - c),
    "c - a * b": _of(lambda a, b, c: c - a * b),
    "three products": _of(lambda a, b, c: a * b + b * c + a * c),
    "nested": _of(lambda a, b, c: a * (b * (c + 0.1) + 0.2) + 0.3),
    "a power": _of(lambda a, b, c: b**2 + a**2 - c),
    "a product divided": _of(lambda a, b, c: (a * b) / c + a * b),
    "float32": _of(lambda a, b, c: a * b + c, f32),
    "a sum": dot,
    "mixed types": mixed,
}


def _fused(source: str, *flags: str) -> int:
    try:
        built = build_cubin(source, arch="sm_80", extra_flags=flags)
    except RuntimeError as error:
        if "No such file" in str(error):
            pytest.skip("nvcc is here without the headers of CUDA")
        raise
    if not built.sass:
        pytest.skip("no cuobjdump here")
    return len(re.findall(r"\b[DF]FMA", built.sass))


needs_nvcc = pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc")


@needs_nvcc
@pytest.mark.parametrize("case", CASES)
def test_the_text_has_no_fused_operation_by_itself(case) -> None:
    """Where nvcc may fuse, it finds no more to fuse than where it may not.

    A division is computed with fused operations of its own, so the count is not 0.
    """
    code = emit_code(Schedule(CASES[case], target="cuda:sm_80"))
    asked_not_to = _fused(code, "-fmad=false")
    assert _fused(code, "-fmad=true") == asked_not_to
    if case != "a product divided":
        assert asked_not_to == 0


@needs_nvcc
def test_an_approximate_kernel_is_fused() -> None:
    code = emit_code(Schedule(_of(lambda a, b, c: a * b + c, f32, f32), target="cuda"))
    assert "a[i] * b[i] + c[i]" in code
    assert _fused(code) > 0


@needs_nvcc
def test_every_build_of_an_exact_kernel_asks_nvcc_not_to_fuse() -> None:
    schedule = Schedule(CASES["a * b + c"], target="cuda:sm_80").split(
        CASES["a * b + c"].i, 4
    )
    with declining():
        assert "-fmad=false" in build_kernel(schedule.kernel).command
    assert "-fmad=false" in build_cubin(emit_code(schedule), arch="sm_80").command


def test_the_flag_is_left_out_where_the_caller_says_one() -> None:
    code = emit_code(Schedule(dot, target="cuda:sm_80"))
    assert contraction_flags(code) == ("-fmad=false",)
    assert contraction_flags(code, ("-fmad=true",)) == ()
    assert contraction_flags(code, ("--use_fast_math",)) == ()
    assert contraction_flags("int x;") == ()


def test_the_driver_of_a_pipeline_guards_its_exact_kernels() -> None:
    product = CASES["a * b + c"]
    pipeline = Pipeline(
        "steps", [Stage(product, {each: each for each in "abcy"})],
        inputs=("a", "b", "c"), outputs=("y",),
    )
    source = pipeline.emit_cuda_driver(arch="sm_80").cuda_source
    assert "__dadd_rn(__dmul_rn(a[i], b[i]), c[i])" in source
    if shutil.which("nvcc") is not None:
        assert _fused(source, "-fmad=true") == 0


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("case", CASES)
def test_the_functions_compute_what_the_kernel_does(case, tmp_path) -> None:
    """The emitted text, compiled for the host, gives the bits of the native run."""
    knl = CASES[case]
    code = emit_code(Schedule(knl, target="cuda:sm_80"))
    functions = "".join(
        f"static {t} __{t[0]}{name}_rn({t} a, {t} b) {{ return a {op} b; }}\n"
        for t in ("float", "double") for name, op in (("add", "+"), ("mul", "*"))
    )
    source, library = tmp_path / "f.cpp", tmp_path / "f.so"
    source.write_text(
        "#define __global__\n#define __device__\n#define __forceinline__ inline\n"
        "#define __launch_bounds__(x)\n" + functions + code
    )
    subprocess.run(
        ["g++", "-O1", "-ffp-contract=off", "-shared", "-fPIC", "-w", str(source),
         "-o", str(library)], check=True,
    )
    (name, params), = re.findall(r"__launch_bounds__\(1\) (\w+)\((.*?)\)\n", code, re.S)
    rng = np.random.default_rng(899)
    types = knl.term.array_types
    given = {"n": 300}
    for each in "abc":
        if each in types:
            stored = np.dtype(
                types[each].dtype if types[each].dtype is not exact else np.float64
            )
            given[each] = (rng.uniform(1, 9, 300)).astype(stored)
    size = 1 if knl is dot else 300
    want, given["y"] = np.zeros(size), np.zeros(size)
    knl(*(given[each] for each in "abc" if each in given), want)
    getattr(ctypes.CDLL(str(library)), name)(*(
        value if isinstance(value, int) else value.ctypes.data_as(ctypes.c_void_p)
        for value in (given[each] for each in re.findall(r"(\w+)(?:,|$)", params))
    ))
    assert np.array_equal(given["y"], want)
