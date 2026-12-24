"""Scalar temporaries, ``let()``, cross-statement reduction CSE, and ``Const``."""

# ruff: noqa: F821
from __future__ import annotations

import re
import subprocess
import sys

import numpy as np
import pytest
from lanky.prelude import Nat, Real

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Schedule,
    TraceError,
    kernel,
    let,
    program,
    reduce_sum,
)
from loopty.backends.executor import emit_code
from loopty.backends.lower import lower_generic, walk
from loopty.math import conj, imag, real, where

pytest.importorskip("loopy")

T_IN = DType("T_IN", kind="inexact")
T_OUT = DType("T_OUT", kind="inexact")
T_REAL = DType("T_REAL", kind="floating")


@pytest.fixture(scope="module")
def ocl_queue():
    cl = pytest.importorskip("pyopencl")
    try:
        context = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenCL device: {exc}")
    made = cl.CommandQueue(context)
    if not made.device.double_fp_config:
        pytest.skip("the OpenCL device lacks binary64")
    return made


def _count_loopy_reductions(lowering) -> int:
    from loopy.symbolic import Reduction as LoopyReduction

    return sum(
        isinstance(node, LoopyReduction)
        for insn in lowering.kernel.default_entrypoint.instructions
        for node in walk(insn.expression)
    )


def _count_for_loops(code: str, iname_prefix: str) -> int:
    return len(
        re.findall(
            rf"\bfor\s*\(\s*(?:int|long|int32_t|int64_t)\s+{re.escape(iname_prefix)}(?:_\d+)?\s*=",
            code,
        )
    )


# {{{ 1. contract_axis with Const modifiers + real/imag/conj on real & complex


@kernel
def contract_axis(
    mat: Arr[Fin[n_out], Fin[n_in], T_IN],
    x: Arr[Fin[n_batch], Fin[n_in], T_IN],
    out: Arr[Fin[n_batch], Fin[n_out], T_OUT],
    *,
    take_real: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Volumential-style axis contraction unifying 4 bodies with Const modifiers."""
    for b in out.dom:
        for r in out.dom[b]:
            val = reduce_sum(mat[r, c] * x[b, c] for c in mat.dom[r])
            if take_real:
                val = real(val)
            if accumulate:
                out[b, r] += val
            else:
                out[b, r] = val


@pytest.mark.parametrize(
    ("dt_in", "dt_real"),
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.complex64, np.float32),
        (np.complex128, np.float64),
    ],
)
@pytest.mark.parametrize("take_real", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_contract_axis_all_combos_native_c_and_opencl_codegen(
    dt_in, dt_real, take_real: bool, accumulate: bool
) -> None:
    dt_out = dt_real if take_real else dt_in
    spec = contract_axis.specialize(
        T_IN=dt_in, T_OUT=dt_out, take_real=take_real, accumulate=accumulate
    )
    rng = np.random.default_rng(123)
    if np.issubdtype(dt_in, np.complexfloating):
        mat = (rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))).astype(dt_in)
        x = (rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))).astype(dt_in)
    else:
        mat = rng.normal(size=(4, 5)).astype(dt_in)
        x = rng.normal(size=(3, 5)).astype(dt_in)
    if np.issubdtype(dt_out, np.complexfloating):
        init = (rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))).astype(dt_out)
    else:
        init = rng.normal(size=(3, 4)).astype(dt_out)

    expected = x @ mat.T
    if take_real:
        expected = np.real(expected)
    expected = (init + expected if accumulate else expected).astype(dt_out)

    out_nat = init.copy()
    spec(mat, x, out_nat)
    rtol = 1e-5 if dt_real is np.float32 else 1e-12
    np.testing.assert_allclose(out_nat, expected, rtol=rtol, atol=rtol)

    out_c = init.copy()
    Schedule(spec, target="c").compiled()(mat=mat, x=x, out=out_c)
    np.testing.assert_allclose(out_c, out_nat, rtol=rtol, atol=rtol)

    # Verify OpenCL and C codegen emit no spurious real() on real-typed inputs.
    for target in ("c", "opencl"):
        code = emit_code(Schedule(spec, target=target))
        if not np.issubdtype(dt_in, np.complexfloating):
            assert "creal(" not in code, code
            assert "_lpy_real" not in code, code
            assert "real(" not in code, code


@pytest.mark.parametrize(
    ("dt_in", "dt_real"),
    [
        (np.float32, np.float32),
        (np.float64, np.float64),
        (np.complex64, np.float32),
        (np.complex128, np.float64),
    ],
)
@pytest.mark.parametrize("take_real", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_contract_axis_all_combos_opencl_exec(
    ocl_queue, dt_in, dt_real, take_real: bool, accumulate: bool
) -> None:
    import pyopencl.array as cl_array

    dt_out = dt_real if take_real else dt_in
    spec = contract_axis.specialize(
        T_IN=dt_in, T_OUT=dt_out, take_real=take_real, accumulate=accumulate
    )
    rng = np.random.default_rng(77)
    if np.issubdtype(dt_in, np.complexfloating):
        mat = (rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5))).astype(dt_in)
        x = (rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))).astype(dt_in)
    else:
        mat = rng.normal(size=(4, 5)).astype(dt_in)
        x = rng.normal(size=(3, 5)).astype(dt_in)
    if np.issubdtype(dt_out, np.complexfloating):
        init = (rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))).astype(dt_out)
    else:
        init = rng.normal(size=(3, 4)).astype(dt_out)

    out_nat = init.copy()
    spec(mat, x, out_nat)

    cl_mat = cl_array.to_device(ocl_queue, mat)
    cl_x = cl_array.to_device(ocl_queue, x)
    cl_out = cl_array.to_device(ocl_queue, init.copy())
    Schedule(spec, target="opencl").compiled(ocl_queue)(
        mat=cl_mat, x=cl_x, out=cl_out
    )
    rtol = 1e-5 if dt_real is np.float32 else 1e-12
    np.testing.assert_allclose(cl_out.get(), out_nat, rtol=rtol, atol=rtol)


@kernel
def real_ops(
    x: Arr[Fin[n], Fin[m + 1], T_REAL],
    out_r: Arr[Fin[n], T_REAL],
    out_i: Arr[Fin[n], T_REAL],
    out_c: Arr[Fin[n], T_REAL],
    out_w: Arr[Fin[n], T_REAL],
):
    for i in out_r.dom:
        val = reduce_sum(x[i, j] for j in x.dom[i])
        out_r[i] = real(val)
        out_i[i] = imag(val)
        out_c[i] = conj(val)
        out_w[i] = real(where(i > 0, x[i, 0], 0.0))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_real_imag_conj_on_real_arrays_reductions_and_where(dtype) -> None:
    spec = real_ops.specialize(T_REAL=dtype)

    for target in ("c", "opencl"):
        code = emit_code(Schedule(spec, target=target))
        assert "creal(" not in code, code
        assert "cimag(" not in code, code
        assert "conj(" not in code, code
        assert "_lpy_real" not in code, code
        assert "_lpy_imag" not in code, code
        assert "_lpy_conj" not in code, code
        # real(val) and conj(val) share the single reduction; imag(val) lowers to 0.
        assert _count_for_loops(code, "j") == 1, code

    x = np.arange(1, 13, dtype=dtype).reshape(3, 4)
    r_nat, i_nat, c_nat, w_nat = (np.zeros(3, dtype=dtype) for _ in range(4))
    spec(x, r_nat, i_nat, c_nat, w_nat)

    r_c, i_c, c_c, w_c = (np.zeros(3, dtype=dtype) for _ in range(4))
    Schedule(spec, target="c").compiled()(
        x=x, out_r=r_c, out_i=i_c, out_c=c_c, out_w=w_c
    )
    np.testing.assert_allclose(r_c, r_nat, rtol=1e-6)
    np.testing.assert_array_equal(i_c, np.zeros(3, dtype=dtype))
    np.testing.assert_allclose(c_c, c_nat, rtol=1e-6)
    np.testing.assert_allclose(w_c, w_nat, rtol=1e-6)


# }}}


# {{{ 2. Cross-statement reduction CSE and explicit let()


@kernel
def shared_red_auto(
    mat: Arr[Fin[n_out], Fin[n_in], Real],
    x: Arr[Fin[n_batch], Fin[n_in], Real],
    out1: Arr[Fin[n_batch], Fin[n_out], Real],
    out2: Arr[Fin[n_batch], Fin[n_out], Real],
    scale: Real,
):
    """Repeated reduction across consecutive statements without explicit let()."""
    for b in out1.dom:
        for r in out1.dom[b]:
            val = reduce_sum(mat[r, c] * x[b, c] for c in mat.dom[r])
            out1[b, r] = val
            out2[b, r] = scale * val


@kernel
def shared_red_let(
    mat: Arr[Fin[n_out], Fin[n_in], Real],
    x: Arr[Fin[n_batch], Fin[n_in], Real],
    out1: Arr[Fin[n_batch], Fin[n_out], Real],
    out2: Arr[Fin[n_batch], Fin[n_out], Real],
    scale: Real,
):
    """Repeated reduction across consecutive statements with explicit let()."""
    for b in out1.dom:
        for r in out1.dom[b]:
            val = let(reduce_sum(mat[r, c] * x[b, c] for c in mat.dom[r]))
            out1[b, r] = val
            out2[b, r] = scale * val


@pytest.mark.parametrize("kern", [shared_red_auto, shared_red_let])
def test_cross_statement_reduction_emits_single_loop_and_matches_native(kern) -> None:
    lowering = lower_generic(kern.term)
    assert _count_loopy_reductions(lowering) == 1
    assert len(lowering.sum_statements) == 1

    for target in ("c", "opencl"):
        code = emit_code(Schedule(kern, target=target))
        assert _count_for_loops(code, "c") == 1, code
        assert "c_0" not in code, code

    # Schedules over the shared reduction iname work cleanly.
    split_sched = Schedule(kern, target="c").split(kern.c, 2)
    rng = np.random.default_rng(11)
    mat = rng.normal(size=(4, 6))
    x = rng.normal(size=(3, 6))
    scale = 2.5

    o1_nat, o2_nat = np.zeros((3, 4)), np.zeros((3, 4))
    kern(mat, x, o1_nat, o2_nat, scale)

    o1_c, o2_c = np.zeros((3, 4)), np.zeros((3, 4))
    Schedule(kern, target="c").compiled()(
        mat=mat, x=x, out1=o1_c, out2=o2_c, scale=scale
    )
    np.testing.assert_allclose(o1_c, o1_nat, rtol=1e-13)
    np.testing.assert_allclose(o2_c, o2_nat, rtol=1e-13)

    o1_s, o2_s = np.zeros((3, 4)), np.zeros((3, 4))
    split_sched.compiled()(mat=mat, x=x, out1=o1_s, out2=o2_s, scale=scale)
    np.testing.assert_allclose(o1_s, o1_nat, rtol=1e-13)
    np.testing.assert_allclose(o2_s, o2_nat, rtol=1e-13)


@pytest.mark.parametrize("kern", [shared_red_auto, shared_red_let])
def test_cross_statement_reduction_opencl_exec(ocl_queue, kern) -> None:
    import pyopencl.array as cl_array

    rng = np.random.default_rng(19)
    mat = rng.normal(size=(4, 6))
    x = rng.normal(size=(3, 6))
    scale = -1.25

    o1_nat, o2_nat = np.zeros((3, 4)), np.zeros((3, 4))
    kern(mat, x, o1_nat, o2_nat, scale)

    cl_mat = cl_array.to_device(ocl_queue, mat)
    cl_x = cl_array.to_device(ocl_queue, x)
    cl_o1 = cl_array.to_device(ocl_queue, np.zeros((3, 4)))
    cl_o2 = cl_array.to_device(ocl_queue, np.zeros((3, 4)))
    sched = Schedule(kern, target="opencl").tag({kern.b: "g.0", kern.r: "l.0"})
    sched.compiled(ocl_queue)(
        mat=cl_mat, x=cl_x, out1=cl_o1, out2=cl_o2, scale=scale
    )
    np.testing.assert_allclose(cl_o1.get(), o1_nat, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cl_o2.get(), o2_nat, rtol=1e-12, atol=1e-12)


def test_cross_statement_reduction_not_shared_across_intervening_write() -> None:
    @kernel
    def invalidated_mid(
        x: Arr[Fin[n], Fin[m + 1], Real],
        out1: Arr[Fin[n], Real],
        out2: Arr[Fin[n], Real],
    ):
        for i in out1.dom:
            out1[i] = reduce_sum(x[i, j] for j in x.dom[i])
            x[i, 0] = 0.0
            out2[i] = reduce_sum(x[i, j] for j in x.dom[i])

    @kernel
    def invalidated_self(
        x: Arr[Fin[n], Fin[m + 1], Real],
        out: Arr[Fin[n], Real],
    ):
        for i in out.dom:
            x[i, 0] = reduce_sum(x[i, j] for j in x.dom[i])
            out[i] = reduce_sum(x[i, j] for j in x.dom[i])

    for kern in (invalidated_mid, invalidated_self):
        assert _count_loopy_reductions(lower_generic(kern.term)) == 2
        code = emit_code(Schedule(kern, target="c"))
        assert _count_for_loops(code, "j") == 2, code

    x0 = np.arange(1.0, 13.0).reshape(3, 4)
    x_nat, o1_nat, o2_nat = x0.copy(), np.zeros(3), np.zeros(3)
    invalidated_mid(x_nat, o1_nat, o2_nat)
    x_c, o1_c, o2_c = x0.copy(), np.zeros(3), np.zeros(3)
    Schedule(invalidated_mid, target="c").compiled()(x=x_c, out1=o1_c, out2=o2_c)
    np.testing.assert_allclose(o1_c, o1_nat)
    np.testing.assert_allclose(o2_c, o2_nat)
    assert not np.allclose(o1_c, o2_c)

    x_nat2, o_nat2 = x0.copy(), np.zeros(3)
    invalidated_self(x_nat2, o_nat2)
    x_c2, o_c2 = x0.copy(), np.zeros(3)
    Schedule(invalidated_self, target="c").compiled()(x=x_c2, out=o_c2)
    np.testing.assert_allclose(o_c2, o_nat2)
    np.testing.assert_allclose(x_c2, x_nat2)


def test_cross_statement_reduction_complex_real_and_imag_share_single_loop() -> None:
    @kernel
    def split_parts(
        mat: Arr[Fin[n_out], Fin[n_in], np.complex128],
        x: Arr[Fin[n_batch], Fin[n_in], np.complex128],
        out_r: Arr[Fin[n_batch], Fin[n_out], np.float64],
        out_i: Arr[Fin[n_batch], Fin[n_out], np.float64],
    ):
        for b in out_r.dom:
            for r in out_r.dom[b]:
                val = reduce_sum(mat[r, c] * x[b, c] for c in mat.dom[r])
                out_r[b, r] = real(val)
                out_i[b, r] = imag(val)

    for target in ("c", "opencl"):
        code = emit_code(Schedule(split_parts, target=target))
        assert _count_for_loops(code, "c") == 1, code

    rng = np.random.default_rng(5)
    mat = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    x = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    r_nat, i_nat = np.zeros((2, 3)), np.zeros((2, 3))
    split_parts(mat, x, r_nat, i_nat)
    r_c, i_c = np.zeros((2, 3)), np.zeros((2, 3))
    Schedule(split_parts, target="c").compiled()(
        mat=mat, x=x, out_r=r_c, out_i=i_c
    )
    np.testing.assert_allclose(r_c, r_nat, rtol=1e-13)
    np.testing.assert_allclose(i_c, i_nat, rtol=1e-13)


def test_cross_statement_ragged_reduction_sharing() -> None:
    @kernel
    def ragged_pair(
        cnt: Arr[Fin[n], Nat],
        vals: Arr[Fin[n], Fin[cnt], Real],
        out1: Arr[Fin[n], Real],
        out2: Arr[Fin[n], Real],
        scale: Real,
    ):
        for r in vals.dom:
            s = reduce_sum(vals[r, j] for j in vals.dom[r])
            out1[r] = s
            out2[r] = scale * s

    for target in ("c", "opencl"):
        code = emit_code(Schedule(ragged_pair, target=target))
        assert _count_for_loops(code, "j") == 1, code

    from loopty import Rows

    cnt = np.array([2, 0, 3, 1], dtype=np.int64)
    offsets = np.array([0, 2, 2, 5, 6], dtype=np.int32)
    rows = Rows(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64),
        offsets=offsets,
    )
    o1_nat, o2_nat = np.zeros(4), np.zeros(4)
    ragged_pair(cnt, rows.numpy(), o1_nat, o2_nat, 3.0)
    o1_c, o2_c = np.zeros(4), np.zeros(4)
    Schedule(ragged_pair, target="c").compiled()(
        cnt=cnt, vals=rows, out1=o1_c, out2=o2_c, scale=3.0
    )
    np.testing.assert_allclose(o1_c, o1_nat)
    np.testing.assert_allclose(o2_c, o2_nat)


def test_let_hoists_non_reduction_and_nested_scalar_expressions() -> None:
    @kernel
    def nested_let(
        x: Arr[Fin[n], np.float32],
        a: Arr[Fin[n], np.float32],
        out1: Arr[Fin[n], np.float32],
        out2: Arr[Fin[n], np.float32],
    ):
        for i in x.dom:
            u = let(x[i] * x[i] + a[i])
            v = let(u + np.float32(1.0))
            out1[i] = v
            out2[i] = u * v + v

    for target in ("c", "opencl"):
        code = emit_code(Schedule(nested_let, target=target))
        assert code.count("x[i] * x[i]") == 1, code
        assert "let_S0_0" in code and "let_S0_1" in code, code

    x = np.linspace(-2.0, 2.0, 7, dtype=np.float32)
    a = np.linspace(0.5, 3.5, 7, dtype=np.float32)
    o1_nat, o2_nat = np.zeros_like(x), np.zeros_like(x)
    nested_let(x, a, o1_nat, o2_nat)
    o1_c, o2_c = np.zeros_like(x), np.zeros_like(x)
    Schedule(nested_let, target="c").compiled()(x=x, a=a, out1=o1_c, out2=o2_c)
    np.testing.assert_allclose(o1_c, o1_nat, rtol=1e-6)
    np.testing.assert_allclose(o2_c, o2_nat, rtol=1e-6)


def test_let_not_shared_across_intervening_write() -> None:
    @kernel
    def mutated_let(
        x: Arr[Fin[n], Real],
        out1: Arr[Fin[n], Real],
        out2: Arr[Fin[n], Real],
    ):
        for i in x.dom:
            out1[i] = let(x[i] * x[i])
            x[i] = x[i] + 1.0
            out2[i] = let(x[i] * x[i])

    x0 = np.array([1.0, 2.0, 3.0, 4.0])
    x_nat, o1_nat, o2_nat = x0.copy(), np.zeros(4), np.zeros(4)
    mutated_let(x_nat, o1_nat, o2_nat)
    x_c, o1_c, o2_c = x0.copy(), np.zeros(4), np.zeros(4)
    Schedule(mutated_let, target="c").compiled()(x=x_c, out1=o1_c, out2=o2_c)
    np.testing.assert_allclose(o1_c, [1.0, 4.0, 9.0, 16.0])
    np.testing.assert_allclose(o2_c, [4.0, 9.0, 16.0, 25.0])
    np.testing.assert_allclose(o1_c, o1_nat)
    np.testing.assert_allclose(o2_c, o2_nat)


def test_let_in_program_and_native_and_validation() -> None:
    assert let(3.5) == 3.5
    assert let(np.float64(2.0)) == np.float64(2.0)
    with pytest.raises(TypeError, match="scalar value"):
        let(np.zeros(4))

    @program
    def prog_with_let(mat, x, out1, out2, scale):
        shared_red_let(mat, x, out1, out2, scale)

    code = emit_code(Schedule(prog_with_let, target="c"))
    assert _count_for_loops(code, "c") == 1, code


def test_let_lazy_import_hygiene() -> None:
    code = (
        "import sys, loopty; "
        "from loopty import let; "
        "assert let(2.5) == 2.5; "
        "assert 'loopy' not in sys.modules; "
        "assert 'islpy' not in sys.modules; "
        "assert 'pyopencl' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# }}}


# {{{ 3. Pre-loop scalar initialization overwritten before read vs carried recurrence


def test_preloop_scalar_overwritten_before_read_is_allowed() -> None:
    @kernel
    def preloop_nested(
        mat: Arr[Fin[n_out], Fin[n_in], Real],
        x: Arr[Fin[n_batch], Fin[n_in], Real],
        out: Arr[Fin[n_batch], Fin[n_out], Real],
        *,
        take_real: Const[bool] = False,
        accumulate: Const[bool] = False,
    ):
        val = 0.0
        for b in out.dom:
            for r in out.dom[b]:
                val = reduce_sum(mat[r, c] * x[b, c] for c in mat.dom[r])
                if take_real:
                    val = real(val)
                if accumulate:
                    out[b, r] += val
                else:
                    out[b, r] = val

    @kernel
    def preloop_both_branches(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
    ):
        val = 0.0
        for i in x.dom:
            if i > 0:
                val = x[i]
            else:
                val = -x[i]
            y[i] = val

    @kernel
    def preloop_sequential_loops(
        x: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
        z: Arr[Fin[n], Real],
    ):
        val = 0.0
        for i in x.dom:
            val = 2.0 * x[i]
            y[i] = val
        for j in z.dom:
            val = 3.0 * y[j]
            z[j] = val

    @kernel
    def preloop_used_in_genexpr(
        x: Arr[Fin[n], Real],
        a: Arr[Fin[m], Real],
        out: Arr[Fin[n], Real],
    ):
        val = 0.0
        for i in x.dom:
            val = x[i] * 2.0
            out[i] = reduce_sum(val * a[j] for j in a.dom)

    rng = np.random.default_rng(31)
    mat = rng.normal(size=(3, 4))
    x = rng.normal(size=(2, 4))
    for take_real in (False, True):
        for acc in (False, True):
            spec = preloop_nested.specialize(take_real=take_real, accumulate=acc)
            out_nat = np.ones((2, 3))
            out_c = np.ones((2, 3))
            spec(mat, x, out_nat)
            Schedule(spec, target="c").compiled()(mat=mat, x=x, out=out_c)
            np.testing.assert_allclose(out_c, out_nat, rtol=1e-13)

    x1 = np.array([1.0, 2.0, 3.0, 4.0])
    y_nat, y_c = np.zeros(4), np.zeros(4)
    preloop_both_branches(x1, y_nat)
    Schedule(preloop_both_branches, target="c").compiled()(x=x1, y=y_c)
    np.testing.assert_allclose(y_c, y_nat)

    y_nat, z_nat = np.zeros(4), np.zeros(4)
    y_c, z_c = np.zeros(4), np.zeros(4)
    preloop_sequential_loops(x1, y_nat, z_nat)
    Schedule(preloop_sequential_loops, target="c").compiled()(x=x1, y=y_c, z=z_c)
    np.testing.assert_allclose(y_c, y_nat)
    np.testing.assert_allclose(z_c, z_nat)

    a1 = np.array([0.5, 1.5, 2.5])
    o_nat, o_c = np.zeros(4), np.zeros(4)
    preloop_used_in_genexpr(x1, a1, o_nat)
    Schedule(preloop_used_in_genexpr, target="c").compiled()(x=x1, a=a1, out=o_c)
    np.testing.assert_allclose(o_c, o_nat)


def test_genuine_loop_carried_scalars_remain_strictly_rejected() -> None:
    @kernel
    def recurrence_add(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
        val = 0.0
        for i in x.dom:
            val = val + x[i]
        y[0] = val

    @kernel
    def recurrence_aug(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
        val = 0.0
        for i in x.dom:
            val += x[i]
        y[0] = val

    @kernel
    def partial_overwrite(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        val = 0.0
        for i in x.dom:
            if i > 0:
                val = x[i]
            y[i] = val

    @kernel
    def read_before_write(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        val = 0.0
        for i in x.dom:
            y[i] = val
            val = x[i]

    @kernel
    def live_after_loop(
        x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[1], Real]
    ):
        val = 0.0
        for i in x.dom:
            val = 1.0
            y[i] = val
        z[0] = val

    @kernel
    def live_after_inner_loop(
        x: Arr[Fin[n], Fin[m], Real], out: Arr[Fin[n], Real]
    ):
        val = 0.0
        for b in x.dom:
            for r in x.dom[b]:
                val = x[b, r]
            out[b] = val

    @kernel
    def genexpr_before_write(
        x: Arr[Fin[n], Real], a: Arr[Fin[m], Real], out: Arr[Fin[n], Real]
    ):
        val = 0.0
        for i in x.dom:
            out[i] = reduce_sum(val * a[j] for j in a.dom)
            val = x[i]

    for bad in (
        recurrence_add,
        recurrence_aug,
        partial_overwrite,
        read_before_write,
        live_after_loop,
        live_after_inner_loop,
        genexpr_before_write,
    ):
        with pytest.raises(TraceError, match="carries 'val'"):
            _ = bad.term


# }}}
