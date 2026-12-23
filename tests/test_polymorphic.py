"""Tests for DType, Const, unified .specialize(...), and polymorphic dispatch."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.plugins import registry
from lanky.prelude import Complex, Int, Real

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Schedule,
    decided_facts,
    kernel,
    program,
)
from loopty.backends import build_cache

T = DType("T", default=Real, kind="inexact")
U = DType("U", default=Real, kind="floating")
I_T = DType("I_T", default=Int, kind="integer")


@kernel
def poly_axpy(
    x: Arr[Fin[n], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
    a: T,
    *,
    accumulate: Const[bool] = False,
):
    for i in y.dom:
        if accumulate:
            y[i] += a * x[i]
        else:
            y[i] = a * x[i]


@kernel
def poly_unroll_scale(
    x: Arr[Fin[n], Fin[dim], T],  # noqa: F821
    y: Arr[Fin[n], Fin[dim], T],  # noqa: F821
    dim: Const[int] = 3,
):
    for i in y.dom:
        for d in range(dim):
            y[i, d] = 2.0 * x[i, d]


@kernel
def poly_mode(
    x: Arr[Fin[n], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
    *,
    op: Const[str] = "add",
):
    for i in y.dom:
        if op == "add":
            y[i] = x[i] + 1.0
        else:
            y[i] = x[i] - 1.0


@kernel
def poly_two_dtypes(
    x: Arr[Fin[n], U],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[i] + y[i]


@program
def poly_prog(x, y, a, *, accumulate: Const[bool] = False):
    tmp = Arr.zeros((x.dom.size,), dtype=T)
    poly_axpy(x, tmp, a, accumulate=False)
    poly_axpy(tmp, y, a, accumulate=accumulate)


def test_lazy_import_hygiene_for_080_exports() -> None:
    code = (
        "import sys, loopty; "
        "assert 'loopy' not in sys.modules; "
        "assert 'islpy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules; "
        "from loopty import DType, Const; "
        "assert 'loopy' not in sys.modules; "
        "assert 'islpy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules; "
        "from loopty import Ragged; "
        "assert 'loopy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert proc.returncode == 0


def test_dtype_validation_and_hashability() -> None:
    dt = DType("S", default=Real, kind="inexact")
    assert hash(dt) == hash(DType("S", default=Real, kind="inexact"))
    assert dt.check(np.float32) is np.float32
    assert dt.check(np.dtype("complex128")) is np.complex128
    assert dt.check(Complex) is Complex

    with pytest.raises(TypeError, match="kind='inexact'"):
        dt.check(np.int64)
    with pytest.raises(TypeError, match="kind='floating'"):
        DType("F", kind="floating").check(np.complex128)
    with pytest.raises(TypeError, match="kind='complex'"):
        DType("C", default=Complex, kind="complex").check(np.float64)
    with pytest.raises(TypeError, match="kind='integer'"):
        I_T.check(np.float64)
    with pytest.raises(TypeError, match="kind='signed'"):
        DType("SG", kind="signed").check(np.uint32)
    with pytest.raises(ValueError, match="valid Python identifier"):
        DType("not-valid")
    with pytest.raises(ValueError, match="kind must be one of"):
        DType("Bad", kind="unknown")


def test_const_validation() -> None:
    assert Const[bool].check(True) is True
    assert Const[int].check(4) == 4
    assert Const[str].check("add") == "add"
    with pytest.raises(TypeError):
        Const[int].check(True)
    with pytest.raises(TypeError):
        Const[bool].check(1)
    with pytest.raises(TypeError):
        Const[str].check(123)
    with pytest.raises(TypeError):
        _ = Const[float]


def test_kernel_type_params_const_params_and_default_facts() -> None:
    assert poly_axpy.type_params == (T,)
    assert set(poly_axpy.const_params) == {"accumulate"}
    spec, default = poly_axpy.const_params["accumulate"]
    assert spec == Const[bool]
    assert default is False

    # Default tracing uses T.default (Real) and accumulate=False
    term = poly_axpy.term
    assert "accumulate" not in dict(term.params)
    assert [name for name, _ in term.params] == ["x", "y", "a"]

    facts = decided_facts(term)
    assert facts
    assert all(f.status is not Status.REFUTED for f in facts)
    kfacts = poly_axpy.facts()
    assert all(f.status is not Status.REFUTED for f in kfacts)


def test_kernel_specialize_caching_identity_registry_and_digest() -> None:
    before_count = len(registry.objects)
    s1 = poly_axpy.specialize(T=np.complex128, accumulate=True)
    s2 = poly_axpy.specialize({T: np.dtype("complex128")}, accumulate=True)
    s3 = poly_axpy[np.complex128].specialize(accumulate=True)
    assert s1 is s2 is s3
    # Specialized kernels must NOT re-register in lanky.registry
    assert len(registry.objects) == before_count
    assert s1.fn is poly_axpy.fn
    assert s1.where == poly_axpy.where
    assert s1.line == poly_axpy.line
    assert s1.module == poly_axpy.module
    assert s1.uses == poly_axpy.uses
    assert s1.qualname != poly_axpy.qualname
    assert s1.__name__ != poly_axpy.__name__

    # Distinct build_cache digests (and non-None -> no closures!)
    d_default = build_cache.digest(poly_axpy.term)
    d_c128_false = build_cache.digest(poly_axpy.specialize(T=np.complex128).term)
    d_c128_true = build_cache.digest(s1.term)
    assert d_default is not None
    assert d_c128_false is not None
    assert d_c128_true is not None
    assert len({d_default, d_c128_false, d_c128_true}) == 3

    # Distinct fact ids between generic and specialized
    f_gen = {f.id for f in poly_axpy.facts()}
    f_spec = {f.id for f in s1.facts()}
    assert f_gen.isdisjoint(f_spec)
    assert all(f.status is not Status.REFUTED for f in s1.facts())

    # Positional multi-DType __getitem__
    both = poly_two_dtypes[np.float32, np.complex64]
    assert both is poly_two_dtypes.specialize(U=np.float32, T=np.complex64)
    assert both.arg_types["x"].dtype is np.float32
    assert both.arg_types["y"].dtype is np.complex64


def test_native_polymorphic_and_const_execution() -> None:
    # float32 overwrite
    x32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y32 = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    poly_axpy(x32, y32, np.float32(2.0), accumulate=False)
    np.testing.assert_allclose(y32, [2.0, 4.0, 6.0])

    # complex128 accumulate
    xc = np.array([1.0 + 2j, 3.0 - 1j], dtype=np.complex128)
    yc = np.array([5.0 + 0j, 0.0 + 4j], dtype=np.complex128)
    poly_axpy(xc, yc, 2.0 + 1j, accumulate=True)
    np.testing.assert_allclose(
        yc, [5.0 + (2.0 + 1j) * (1.0 + 2j), 4j + (2.0 + 1j) * (3.0 - 1j)]
    )

    # Positional Const[int] unrolling with Fin[dim]
    x_mat = np.arange(8, dtype=np.float64).reshape(2, 4)
    y_mat = np.zeros_like(x_mat)
    poly_unroll_scale(x_mat, y_mat, dim=4)
    np.testing.assert_allclose(y_mat, 2.0 * x_mat)
    s_dim4 = poly_unroll_scale.specialize(T=np.float32, dim=4)
    assert len(s_dim4.term.stmts) == 4
    assert all(f.status is not Status.REFUTED for f in s_dim4.facts())

    # Const[str] static branch folding
    x_s = np.array([5.0, 6.0], dtype=np.float64)
    y_s = np.zeros_like(x_s)
    poly_mode(x_s, y_s, op="sub")
    np.testing.assert_allclose(y_s, [4.0, 5.0])


def test_schedule_specialize_and_polymorphic_compiled_on_c() -> None:
    sched = Schedule(poly_axpy, target="c").split(poly_axpy.i, 4)
    # Schedule.specialize replays steps cleanly
    spec_sched = sched.specialize(T=np.complex128, accumulate=True)
    assert spec_sched.buildable == (True, "")
    assert all(f.status is not Status.REFUTED for f in spec_sched.facts())

    # Auto-dispatching compiled C callable
    call = sched.compiled()
    x_f32 = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    y_f32 = np.full(5, 10.0, dtype=np.float32)
    call(x=x_f32, y=y_f32, a=2.0, accumulate=True)
    np.testing.assert_allclose(y_f32, 10.0 + 2.0 * x_f32)

    x_f64 = np.arange(6, dtype=np.float64)
    y_f64_b = np.ones(6, dtype=np.float64)
    call(x=x_f64, y=y_f64_b, a=1.5, accumulate=False)
    np.testing.assert_allclose(y_f64_b, 1.5 * x_f64)

    # Read-only integer input promoted cleanly when output is float64
    x_i64 = np.array([1, 2, 3, 4], dtype=np.int64)
    y_f64 = np.zeros(4, dtype=np.float64)
    call(x=x_i64, y=y_f64, a=3.0, accumulate=False)
    np.testing.assert_allclose(y_f64, [3.0, 6.0, 9.0, 12.0])

    # Written integer output is NEVER silently copied when T is inexact
    y_i64 = np.zeros(4, dtype=np.int64)
    with pytest.raises(TypeError, match="holds int64"):
        call(x=x_i64, y=y_i64, a=2.0, accumulate=False)


def test_program_with_dtype_const_and_contextvar_propagation() -> None:
    assert poly_prog.type_params == (T,)
    assert "accumulate" in poly_prog.const_params

    # Native call with complex128 + accumulate=True (auto-infers T for Arr.zeros)
    x_arr = Arr.from_numpy(
        np.array([1.0 + 1j, 2.0 - 1j, -1.0 + 3j], dtype=np.complex128)
    )
    y_arr = Arr.from_numpy(
        np.array([10.0 + 0j, 20.0 + 0j, 30.0 + 0j], dtype=np.complex128)
    )
    a_c = 2.0 + 0.5j
    poly_prog(x_arr, y_arr, a_c, accumulate=True)
    np.testing.assert_allclose(
        y_arr.numpy(), [10.0, 20.0, 30.0] + (a_c * a_c) * x_arr.numpy()
    )

    # Specialized program & compiled C execution (float32 + accumulate=True)
    prog_spec = poly_prog.specialize(T=np.float32, accumulate=True)
    assert all(f.status is not Status.REFUTED for f in prog_spec.facts())
    x32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    y32 = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    Schedule(poly_prog, target="c").compiled()(x=x32, y=y32, a=2.0, accumulate=True)
    np.testing.assert_allclose(y32, [10.0, 20.0, 30.0] + 4.0 * x32)
