# ruff: noqa: F821
"""Kernels whose names mean something else in the code they are compiled to."""

from __future__ import annotations

import functools
import importlib.util
import shutil

import numpy as np
import pytest

from loopty import Schedule
from loopty.backends.names import meaning
from loopty.ir.handles import _named
from loopty.ir.interpret import interpret
from loopty.ir.trace import TraceError

SOURCE = """
from __future__ import annotations

import numpy as np
from loopty import Arr, Fin, reduce_max, reduce_sum, scratch
from loopty import kernel as _kernel
from loopty.math import exp as _e

_abs = abs

@_kernel
def hostile(
    {a}: Arr[Fin[{n}], Fin[{m}], np.float64],
    {x}: Arr[Fin[{m}], np.float64],
    {y}: Arr[Fin[{n}], np.float64],
):
    for {i} in {a}.dom:
        {t} = scratch({x}.dom.size, np.float64)
        for {j} in {x}.dom:
            {t}[{j}] = {a}[{i}, {j}] * {x}[{j}]
        if {x}.dom.size > 0:
            {y}[{i}] = _e(-_abs(reduce_sum({t}[{k}] for {k} in {x}.dom))) + reduce_max(
                {a}[{i}, {k}] ** 2 for {k} in {x}.dom
            )
"""
ROLES = ("a", "x", "y", "n", "m", "i", "j", "k", "t")

#: Names isl or an annotation reads as its own, which only an array may have.
ARRAYS_ONLY = ("NAN", "max", "abs", "größe", "λ")

#: Names that mean something in every target, and in one.
COMMON = """
    register long double auto inline signed restrict typeof complex I M_PI
    INT32_MAX size_t intmax_t linux unix _Bool __x exp expf pow fmax fabs
    loopy_mod_int64 loopy_old_val lpy_max y0 HUGE_VAL
""".split()
NAMES = {
    "c": [*COMMON, "main", "hasattr", "_lpy_np", "entrypoint", "ValueError"],
    "opencl": [
        *COMMON,
        *"""
        uniform pipe half kernel local private read_only uint float4
        bool2 float2x2 image2d_t M_offset M_arr FLT_MAX DBL_x INT_x LONG_x CLK_x
        event_t get_local_id get_group_id lid gid barrier atomic_add convert_int
        vload4 cdouble_mul cl_khr_fp64 NULL allocator out_host _lpy_queue
        """.split(),
    ],
    "wasm": [*COMMON, "v128_t", "wasm_f32x4_add", "LOOPTY_F", "loopty_wasm_x"],
    "cuda": [
        *COMMON,
        *"""
        new this template delete operator namespace friend xor virtual throw
        threadIdx blockDim gridDim blockIdx warpSize dim3 float4 atomicAdd
        make_float4 kernel
        """.split(),
    ],
}


@functools.cache
def _directory():
    import tempfile

    return tempfile.TemporaryDirectory()


def _kernel(names):
    """The kernel of :data:`SOURCE` with ``names`` for its roles, from a file."""
    from pathlib import Path

    roles = dict(zip(ROLES, names, strict=True))
    stem = f"hostile_{abs(hash(names))}"
    path = Path(_directory().name) / f"{stem}.py"
    path.write_text(SOURCE.format(**roles))
    spec = importlib.util.spec_from_file_location(stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.hostile, roles


#: Rotations covering every syntactic role class (array, size, loop) for every
#: position in ROLES plus 5/9 of all names in the scratch slot ``t``.
_ROLE_TURNS = (0, 2, 4, 6, 8)


def _groups(language):
    """Kernels in which every name of ``language`` is an array, a size, a loop..."""
    names = NAMES[language]
    step = len(ROLES)
    found = []
    padded = [*names, *names[: -len(names) % step]]
    for first in range(0, len(padded), step):
        group = padded[first : first + step]
        for turn in _ROLE_TURNS:
            found.append((*group[turn:], *group[:turn]))
    for turn in range(len(ARRAYS_ONLY)):
        a, x, y, t, _ = (*ARRAYS_ONLY[turn:], *ARRAYS_ONLY[:turn])
        found.append((a, x, y, *names[:5], t))
    return found


def _arguments(roles):
    rng = np.random.default_rng(3)
    return {
        roles["a"]: rng.normal(size=(4, 5)),
        roles["x"]: rng.normal(size=5),
        roles["y"]: np.zeros(4),
    }


def _expected(kern, roles):
    args = _arguments(roles)
    interpret(kern.term, args)
    assert np.all(args[roles["y"]] != 0.0)
    return args[roles["y"]]


def _bounded(kern, roles, target):
    """The schedule, with the bound a private scratch array needs."""
    sizes = kern.sizes
    # ``kern.sizes._Bool`` is no handle: a name with an underscore is Python's.
    size = _named(sizes._index, sizes._labels, roles["m"], "size")
    return Schedule(kern, target=target).assume(size <= 8)


@pytest.mark.parametrize("names", _groups("c"), ids="-".join)
def test_a_c_kernel_agrees_with_the_interpreter(names):
    kern, roles = _kernel(names)
    args = _arguments(roles)
    Schedule(kern, target="c").compiled()(**args)
    np.testing.assert_allclose(args[roles["y"]], _expected(kern, roles), rtol=1e-14)


@pytest.fixture(scope="module")
def queue():
    cl = pytest.importorskip("pyopencl")
    try:
        return cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error as exc:
        pytest.skip(f"no OpenCL device: {exc}")


@pytest.mark.parametrize("names", _groups("opencl"), ids="-".join)
def test_an_opencl_kernel_agrees_with_the_interpreter(names, queue):
    from loopty.backends.executor import LoopyExecutor

    kern, roles = _kernel(names)
    args = _arguments(roles)
    LoopyExecutor("opencl", queue=queue).run(_bounded(kern, roles, "opencl"), **args)
    np.testing.assert_allclose(args[roles["y"]], _expected(kern, roles), rtol=1e-13)


@pytest.mark.parametrize("names", _groups("wasm"), ids="-".join)
def test_a_webassembly_kernel_agrees_with_the_interpreter(names):
    from loopty.backends.wasm import (
        compile_wasm,
        detect_wasm_runtime,
        detect_wasm_toolchain,
    )

    if detect_wasm_toolchain() is None or detect_wasm_runtime() is None:
        pytest.skip("no WebAssembly toolchain and runtime")
    kern, roles = _kernel(names)
    args = _arguments(roles)
    module = compile_wasm(kern)
    out = module.run(next(iter(module.exports)), **args)
    got = out[roles["y"]] if out else args[roles["y"]]
    np.testing.assert_allclose(got, _expected(kern, roles), rtol=1e-6)


@pytest.mark.parametrize("names", _groups("cuda"), ids="-".join)
def test_a_cuda_kernel_is_built(names, monkeypatch):
    if shutil.which("nvcc") is None:
        pytest.skip("no nvcc")
    from loopty.backends.cuda.build import build_kernel
    from loopty.backends.cuda.executor import _arguments as declared
    from loopty.backends.cuda.executor import _signature
    from loopty.verify.isl_reading import declining

    kern, roles = _kernel(names)
    unit = _bounded(kern, roles, "cuda").kernel
    with declining():
        assert build_kernel(unit).cubin
        entry = unit.default_entrypoint
        params = _signature(unit, entry.name, declared(entry))
    assert {roles["a"], roles["x"], roles["y"]} <= set(params)


def test_a_name_that_means_nothing_else_is_kept():
    from loopty.backends.executor import emit_code

    kern, _roles = _kernel(("a", "x", "y", "n", "m", "i", "j", "k", "t"))
    for target in ("c", "wasm"):
        assert "v_" not in emit_code(Schedule(kern, target=target))
    assert "v_" not in emit_code(_bounded(kern, _roles, "opencl"))
    # ``uniform`` is a keyword of OpenCL C and of no other
    assert meaning("uniform", "opencl") and meaning("uniform", "c") is None
    assert meaning("new", "cuda") and meaning("new", "opencl") is None


def test_the_code_says_what_was_renamed():
    from loopty.backends.executor import emit_code

    kern, _roles = _kernel(("long", "x", "y", "n", "m", "i", "j", "k", "t"))
    code = emit_code(Schedule(kern, target="c"))
    assert "// (v_long is long)" in code
    assert "*__restrict__ v_long" in code


def test_a_build_that_fails_names_the_arguments_as_written():
    import loopy as lp

    from loopty.backends.lower import target_for
    from loopty.backends.names import executor
    from loopty.verify.isl_reading import declining

    unit = lp.make_kernel(
        "{ [i] : 0 <= i < 3 }",
        "register[i] = 1",
        [lp.GlobalArg("register", np.float64, shape=(3,))],
        target=target_for("c"),
        lang_version=(2018, 2),
    )
    with declining(), pytest.raises(Exception) as caught:  # noqa: PT011
        executor(unit)(register=np.zeros(3, np.float32))
    assert "register as v_register" in "".join(caught.value.__notes__)


def test_a_size_or_a_binder_outside_ascii_is_refused_and_a_loop_renamed():
    with pytest.raises(TraceError, match="outside ASCII: größe"):
        _kernel(("a", "x", "y", "größe", "m", "i", "j", "k", "t"))[0].trace()
    with pytest.raises(TraceError, match="binder 'λ'.*outside ASCII"):
        _kernel(("a", "x", "y", "n", "m", "i", "j", "λ", "t"))[0].trace()
    kern, roles = _kernel(("a", "x", "y", "n", "m", "λ", "j", "k", "t"))
    assert all(name.isascii() for s in kern.trace().stmts for name in s.inames)
    _expected(kern, roles)
