"""Tests for Schedule.parallel_reduce (work-group __local tree reductions)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Int, Real

import hand_terms as ht
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    IllegalCast,
    Ragged,
    Rows,
    Schedule,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.backends.executor import emit_code
from loopty.ir.handles import scope
from loopty.math import real
from loopty.schedule.storage import UnsupportedStoragePlan
from loopty.verify import cooperative
from loopty.verify.cooperative import verify_local_barriers

T = DType("T", default=Real, kind="inexact")
IT = DType("IT", default=Int, kind="integer")


# {{{ Test kernels


@kernel
def dense_const_row_sum(
    a: Arr[Fin[n], Fin[k], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
    *,
    k: Const[int] = 64,
):
    for r in y.dom:
        y[r] = reduce_sum(a[r, j] for j in a.dom[r])


@kernel
def dense_sym_row_sum(
    a: Arr[Fin[n], Fin[m], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(a[r, j] for j in a.dom[r])


@kernel
def dense_sym_accum(
    a: Arr[Fin[n], Fin[m], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
):
    for r in y.dom:
        y[r] += reduce_sum(a[r, j] for j in a.dom[r])


@kernel
def csr_spmv(
    col: Arr[Fin[n], Ragged["csr"], Fin[m]],  # noqa: F821, UP037
    val: Arr[Fin[n], Ragged["csr"], T],  # noqa: F821, UP037
    x: Arr[Fin[m], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def csr_spmv_accum(
    col: Arr[Fin[n], Ragged["csr"], Fin[m]],  # noqa: F821, UP037
    val: Arr[Fin[n], Ragged["csr"], T],  # noqa: F821, UP037
    x: Arr[Fin[m], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
):
    for r in y.dom:
        y[r] += reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def multi_binder_list1(
    sbox: Arr[Fin[nt], Ragged, Fin[ns]],  # noqa: F821
    src: Arr[Fin[ns], Fin[nm], T],  # noqa: F821
    out: Arr[Fin[nt], T],  # noqa: F821
):
    for ti in out.dom:
        out[ti] = reduce_sum(
            src[sbox[ti, p], m] for p in sbox.dom[ti] for m in src.dom[0]
        )


@kernel
def complex_real_postop(
    a: Arr[Fin[n], Fin[m], T],  # noqa: F821
    alpha: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for r in y.dom:
        y[r] += alpha[r] * real(reduce_sum(a[r, j] for j in a.dom[r]))


@kernel
def two_reductions_one_stmt(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[n], Fin[k], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(a[r, j] for j in a.dom[r]) + reduce_sum(
            b[r, q] for q in b.dom[r]
        )


@kernel
def int_row_sum(
    a: Arr[Fin[n], Fin[m], IT],  # noqa: F821
    y: Arr[Fin[n], IT],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(a[r, j] for j in a.dom[r])


@kernel
def matvec_2d_local(
    a: Arr[Fin[nb], Fin[nc], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[nb], Fin[nc], Real],  # noqa: F821
    *,
    nc: Const[int] = 4,
):
    for i, c in y.dom:
        y[i, c] = reduce_sum(a[i, c, j] for j in a.dom[i, c])


@kernel
def guarded_csr_sum(
    mask: Arr[Fin[n], Int],  # noqa: F821
    val: Arr[Fin[n], Ragged, Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for r in y.dom:
        if mask[r] > 0:
            y[r] = reduce_sum(val[r, j] for j in val.dom[r])


@kernel
def max_kernel(
    a: Arr[Fin[n], Fin[m + 1], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_max(a[r, j] for j in a.dom[r])


# }}}


# {{{ Helpers


def _assert_unpredicated_barriers(code: str, min_barriers: int = 1) -> None:
    """Assert every ``barrier(CLK_LOCAL_MEM_FENCE)`` sits outside any ``if``."""
    kernel_idx = code.index("__kernel")
    body = code[kernel_idx:]
    lines = [line.strip() for line in body.splitlines()]
    bar_lines = [
        i for i, line in enumerate(lines) if "barrier(CLK_LOCAL_MEM_FENCE)" in line
    ]
    assert len(bar_lines) >= min_barriers, (
        f"expected >= {min_barriers} barriers:\n{body}"
    )

    # Track brace blocks and whether each open block was introduced by an `if`.
    block_is_if: list[bool] = []
    pending_if = False
    for idx, line in enumerate(lines):
        if "barrier(CLK_LOCAL_MEM_FENCE)" in line:
            assert not pending_if, f"barrier directly after if at line {idx}:\n{body}"
            assert not any(block_is_if), (
                f"barrier nested inside an if-block at line {idx}:\n{body}"
            )
            continue
        if line.startswith("if (") or line.startswith("if("):
            if "{" in line:
                block_is_if.append(True)
                pending_if = False
            elif line.endswith(";"):
                pending_if = False
            else:
                pending_if = True
            continue
        if line == "{":
            block_is_if.append(pending_if)
            pending_if = False
            continue
        if line.startswith("}"):
            if block_is_if:
                block_is_if.pop()
            pending_if = False
            continue
        if line and not line.startswith("//") and not line.startswith("/*"):
            # Single-statement body after `if (...)` without braces ends here.
            if pending_if:
                pending_if = False


def _opencl_queue():
    cl = pytest.importorskip("pyopencl")
    if not hasattr(cl, "create_some_context"):
        pytest.skip("pyopencl is not installed")
    pytest.importorskip("pyopencl.array")
    ctx = cl.create_some_context(interactive=False)
    return cl, cl.CommandQueue(ctx)


def _rand(rng: np.random.Generator, shape: tuple[int, ...], dtype: type) -> np.ndarray:
    if np.issubdtype(dtype, np.complexfloating):
        re = rng.standard_normal(shape)
        im = rng.standard_normal(shape)
        return (re + 1j * im).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        return rng.integers(-50, 50, size=shape, dtype=dtype)
    return rng.standard_normal(shape).astype(dtype)


# }}}


# {{{ Pure validation, exactness gate, device selection, and backward compatibility


def test_exactness_refusal_and_acceptance_on_host_and_reassoc() -> None:
    """Exact floating-point reduction is refused; reassoc/approx/integer accepted."""
    spmv_exact = scope(ht.spmv_term(exactness="exact"))
    sched_exact = Schedule(ht.spmv_term(exactness="exact"))
    with pytest.raises(
        IllegalCast, match="reassociates an exact reduction"
    ) as exc_info:
        sched_exact.parallel_reduce(spmv_exact.j, width=32)
    assert exc_info.value.fact is not None
    assert exc_info.value.fact.kind == "exactness"
    assert exc_info.value.fact.status is Status.REFUTED

    spmv_reassoc = scope(ht.spmv_term(exactness="reassoc"))
    sched_reassoc = Schedule(ht.spmv_term(exactness="reassoc")).parallel_reduce(
        spmv_reassoc.j, width=32
    )
    assert sched_reassoc.reassociated == frozenset({"y"})
    exact_facts = [f for f in sched_reassoc.facts() if f.kind == "exactness"]
    assert exact_facts
    assert all(f.status is Status.DECIDED for f in exact_facts)
    assert any(
        "strided partition identity" in f.provenance.get("detail", "")
        for f in exact_facts
    )
    # On C target, hardware local axis is not buildable until retargeted to OpenCL.
    assert not sched_reassoc.buildable[0]
    assert "hardware axis" in sched_reassoc.buildable[1]

    # Backward compatibility: realize(out, tree=True) still works identically.
    realized = Schedule(ht.spmv_term(exactness="reassoc")).realize(
        spmv_reassoc.y, tree=True
    )
    assert realized.reassociated == frozenset({"y"})
    assert realized.buildable[0]


def test_width_and_argument_validation() -> None:
    """Invalid width, non-reduction loops, reduce_max, and device strings fail."""
    spmv_reassoc = scope(ht.spmv_term(exactness="reassoc"))
    base = Schedule(ht.spmv_term(exactness="reassoc"))

    for bad_width in (0, -4, 3, 6, 48, True, False, 1.5):
        with pytest.raises(ValueError, match="power of two"):
            base.parallel_reduce(spmv_reassoc.j, width=bad_width)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not a reduction binder"):
        base.parallel_reduce(spmv_reassoc.r, width=32)

    with pytest.raises(ValueError, match="device string"):
        base.parallel_reduce(spmv_reassoc.j, device="fpga")

    with pytest.raises(ValueError, match="reduce_sum only"):
        Schedule(max_kernel).parallel_reduce(max_kernel.j, width=16)


def test_device_cpu_and_width_one_are_no_op() -> None:
    """width=1 or CPU device returns self unchanged with zero barrier overhead."""
    spmv_reassoc = scope(ht.spmv_term(exactness="reassoc"))
    base = Schedule(ht.spmv_term(exactness="reassoc"))

    assert base.parallel_reduce(spmv_reassoc.j, width=1) is base
    assert base.parallel_reduce(spmv_reassoc.j, device="cpu") is base

    cpu_mock = SimpleNamespace(type=2, max_work_group_size=4096)
    assert base.parallel_reduce(spmv_reassoc.j, device=cpu_mock) is base

    # Mock GPU device: preferred multiple 32 with max_work_group_size 16 -> 16.
    gpu_mock = SimpleNamespace(
        type=4, preferred_work_group_size_multiple=32, max_work_group_size=16
    )
    gpu_sched = base.parallel_reduce(spmv_reassoc.j, device=gpu_mock)
    assert gpu_sched.history[-1] == "parallel_reduce(spmv.j, width=16)"

    # Mock GPU device with preferred multiple 32 and large max_wg picks 32.
    gpu_mock_32 = SimpleNamespace(
        type=4, preferred_work_group_size_multiple=32, max_work_group_size=1024
    )
    gpu_sched_32 = base.parallel_reduce(spmv_reassoc.j, device=gpu_mock_32)
    assert gpu_sched_32.history[-1] == "parallel_reduce(spmv.j, width=32)"


# }}}


# {{{ OpenCL PoCL execution & codegen verification tests


@pytest.mark.parametrize("width", [1, 4, 8, 32, 64])
@pytest.mark.parametrize("k_const", [17, 64])
def test_dense_constant_opencl(width: int, k_const: int) -> None:
    """Dense constant-extent reduction works for all widths including width=1."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    k = dense_const_row_sum.specialize(T=np.float64, k=k_const)
    sched = (
        Schedule(k, target="opencl")
        .on_groups(k.r)
        .parallel_reduce(k.j, width=width)
    )
    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]

    code = emit_code(sched)
    if width > 1:
        assert "__local" in code
        _assert_unpredicated_barriers(code, min_barriers=width.bit_length() - 1)
        bar_facts = [f for f in sched.facts() if f.kind == "local-barriers"]
        assert bar_facts and all(f.status is Status.DECIDED for f in bar_facts)
    else:
        assert "__local" not in code
        assert "barrier(" not in code

    rng = np.random.default_rng(100 + width + k_const)
    a = _rand(rng, (6, k_const), np.float64)
    y_dev = cla.zeros(queue, (6,), dtype=np.float64)
    sched.compiled(queue)(a=cla.to_device(queue, a), y=y_dev)
    np.testing.assert_allclose(y_dev.get(), np.sum(a, axis=1), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("width", [1, 4, 8, 32, 64])
def test_dense_symbolic_fin_n_opencl(width: int) -> None:
    """Dense symbolic Fin[N] works for N in (0, 1, 5, 31, 32, 33, 100, 1000)."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    k = dense_sym_row_sum.specialize(T=np.float64)
    sched = (
        Schedule(k, target="opencl")
        .on_groups(k.r)
        .parallel_reduce(k.j, width=width)
    )
    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]

    code = emit_code(sched)
    if width > 1:
        assert "__local" in code
        _assert_unpredicated_barriers(code, min_barriers=width.bit_length() - 1)

    fn = sched.compiled(queue)
    rng = np.random.default_rng(200 + width)
    for n_cols in (0, 1, 5, 31, 32, 33, 100, 1000):
        n_rows = 5
        a = _rand(rng, (n_rows, n_cols), np.float64)
        y_dev = cla.to_device(queue, np.full((n_rows,), -7.0, dtype=np.float64))
        fn(a=cla.to_device(queue, a), y=y_dev)
        ref = np.sum(a, axis=1, dtype=np.float64)
        np.testing.assert_allclose(y_dev.get(), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("width", [1, 4, 8, 32, 64])
def test_ragged_csr_spmv_opencl(width: int) -> None:
    """Ragged CSR SpMV with empty, short, exact, and long rows on OpenCL PoCL."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    k = csr_spmv.specialize(T=np.float64)
    sched = (
        Schedule(k, target="opencl")
        .on_groups(k.r)
        .parallel_reduce(k.j, width=width)
    )
    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]

    code = emit_code(sched)
    if width > 1:
        assert "__local" in code
        _assert_unpredicated_barriers(code, min_barriers=width.bit_length() - 1)

    lens = [0, 1, 5, max(1, width - 1), width, width + 1, 3 * width + 7, 0]
    m = 64
    rng = np.random.default_rng(300 + width)
    offsets = np.zeros(len(lens) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(lens)
    nnz = int(offsets[-1])
    cols = rng.integers(0, m, size=nnz, dtype=np.int32)
    vals = _rand(rng, (nnz,), np.float64)
    xs = _rand(rng, (m,), np.float64)

    ref = np.zeros(len(lens), dtype=np.float64)
    for r in range(len(lens)):
        s0, s1 = offsets[r], offsets[r + 1]
        ref[r] = np.sum(vals[s0:s1] * xs[cols[s0:s1]])

    y_dev = cla.to_device(queue, np.full((len(lens),), -1.0, dtype=np.float64))
    sched.compiled(queue)(
        col=Rows(cla.to_device(queue, cols), offsets=cla.to_device(queue, offsets)),
        val=Rows(cla.to_device(queue, vals), offsets=cla.to_device(queue, offsets)),
        x=cla.to_device(queue, xs),
        y=y_dev,
    )
    np.testing.assert_allclose(y_dev.get(), ref, rtol=1e-12, atol=1e-12)


def test_ragged_csr_sequential_outer_loop_reuse_barriers() -> None:
    """Sequential outer row loop reuses __local buffer with verified reuse barriers."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    k = csr_spmv.specialize(T=np.float64)
    sched = Schedule(k, target="opencl").parallel_reduce(k.j, width=16)
    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]
    bar_facts = [f for f in sched.facts() if f.kind == "local-barriers"]
    assert bar_facts and all(f.status is Status.DECIDED for f in bar_facts)

    code = emit_code(sched)
    assert "__local" in code
    _assert_unpredicated_barriers(code, min_barriers=5)

    lens = [0, 3, 16, 45, 0, 1]
    m = 20
    rng = np.random.default_rng(350)
    offsets = np.zeros(len(lens) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(lens)
    nnz = int(offsets[-1])
    cols = rng.integers(0, m, size=nnz, dtype=np.int32)
    vals = _rand(rng, (nnz,), np.float64)
    xs = _rand(rng, (m,), np.float64)
    ref = np.array(
        [
            np.sum(
                vals[offsets[r] : offsets[r + 1]]
                * xs[cols[offsets[r] : offsets[r + 1]]]
            )
            for r in range(len(lens))
        ],
        dtype=np.float64,
    )
    y_dev = cla.zeros(queue, (len(lens),), dtype=np.float64)
    sched.compiled(queue)(
        col=Rows(cla.to_device(queue, cols), offsets=cla.to_device(queue, offsets)),
        val=Rows(cla.to_device(queue, vals), offsets=cla.to_device(queue, offsets)),
        x=cla.to_device(queue, xs),
        y=y_dev,
    )
    np.testing.assert_allclose(y_dev.get(), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("binder_name", ["p", "m"])
def test_multi_binder_ragged_and_dense_opencl(binder_name: str) -> None:
    """Multi-binder reduction parallelizes either ragged `p` or dense `m`."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    k = multi_binder_list1.specialize(T=np.complex128)
    binder = getattr(k, binder_name)
    sched = (
        Schedule(k, target="opencl")
        .on_groups(k.ti)
        .parallel_reduce(binder, width=16)
    )
    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]

    code = emit_code(sched)
    assert "__local cdouble_t" in code
    _assert_unpredicated_barriers(code, min_barriers=4)

    lens = [0, 1, 7, 16, 37]
    nm, ns = 25, 19
    rng = np.random.default_rng(400 + (0 if binder_name == "p" else 1))
    offsets = np.zeros(len(lens) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(lens)
    nnz = int(offsets[-1])
    sbox = rng.integers(0, ns, size=nnz, dtype=np.int32)
    src = _rand(rng, (ns, nm), np.complex128)

    ref = np.zeros(len(lens), dtype=np.complex128)
    for ti in range(len(lens)):
        for p_idx in range(offsets[ti], offsets[ti + 1]):
            ref[ti] += np.sum(src[sbox[p_idx], :])

    out_dev = cla.zeros(queue, (len(lens),), dtype=np.complex128)
    sched.compiled(queue)(
        sbox=Rows(cla.to_device(queue, sbox), offsets=cla.to_device(queue, offsets)),
        src=cla.to_device(queue, src),
        out=out_dev,
    )
    np.testing.assert_allclose(out_dev.get(), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "dtype,rtol",
    [
        (np.float32, 1e-5),
        (np.float64, 1e-12),
        (np.complex64, 1e-5),
        (np.complex128, 1e-12),
    ],
)
def test_all_floating_and_complex_dtypes_opencl(dtype: type, rtol: float) -> None:
    """float32, float64, complex64, complex128 work for both = and += on CSR SpMV."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    for knl_fn, is_accum in ((csr_spmv, False), (csr_spmv_accum, True)):
        k = knl_fn.specialize(T=dtype)
        sched = (
            Schedule(k, target="opencl")
            .on_groups(k.r)
            .parallel_reduce(k.j, width=32)
        )
        assert sched.buildable[0], sched.buildable
        assert sched.reassociated == frozenset({"y"})
        assert not [f for f in sched.facts() if f.status is Status.REFUTED]

        lens = [0, 2, 31, 32, 33, 99]
        m = 40
        rng = np.random.default_rng(500 + int(is_accum))
        offsets = np.zeros(len(lens) + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(lens)
        nnz = int(offsets[-1])
        cols = rng.integers(0, m, size=nnz, dtype=np.int32)
        vals = _rand(rng, (nnz,), dtype)
        xs = _rand(rng, (m,), dtype)
        y_init = _rand(rng, (len(lens),), dtype)

        ref = y_init.copy() if is_accum else np.zeros(len(lens), dtype=dtype)
        for r in range(len(lens)):
            s0, s1 = offsets[r], offsets[r + 1]
            row_sum = np.sum(vals[s0:s1] * xs[cols[s0:s1]], dtype=dtype)
            ref[r] = ref[r] + row_sum if is_accum else row_sum

        y_dev = cla.to_device(queue, y_init)
        sched.compiled(queue)(
            col=Rows(cla.to_device(queue, cols), offsets=cla.to_device(queue, offsets)),
            val=Rows(cla.to_device(queue, vals), offsets=cla.to_device(queue, offsets)),
            x=cla.to_device(queue, xs),
            y=y_dev,
        )
        np.testing.assert_allclose(y_dev.get(), ref, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_integer_dtypes_exact_opencl(dtype: type) -> None:
    """int32 and int64 parallel_reduce are bitwise exact and not marked reassociated."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    k = int_row_sum.specialize(IT=dtype)
    sched = (
        Schedule(k, target="opencl")
        .on_groups(k.r)
        .parallel_reduce(k.j, width=32)
    )
    assert sched.buildable[0], sched.buildable
    assert sched.reassociated == frozenset()
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]
    exact_facts = [f for f in sched.facts() if f.kind == "exactness"]
    assert exact_facts and all(f.status is Status.DECIDED for f in exact_facts)

    rng = np.random.default_rng(600)
    a = _rand(rng, (7, 130), dtype)
    y_dev = cla.zeros(queue, (7,), dtype=dtype)
    sched.compiled(queue)(a=cla.to_device(queue, a), y=y_dev)
    np.testing.assert_array_equal(y_dev.get(), np.sum(a, axis=1, dtype=dtype))


def test_accum_and_outer_scalar_postop_and_multi_reduction_stmt() -> None:
    """+= with real(reduce_sum(...)), and two reductions in one statement."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    # 1) y[r] += alpha[r] * real(reduce_sum(a[r, j]))
    k = complex_real_postop.specialize(T=np.complex128)
    sched = (
        Schedule(k, target="opencl")
        .on_groups(k.r)
        .parallel_reduce(k.j, width=16)
    )
    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]
    code = emit_code(sched)
    assert "__local cdouble_t" in code
    _assert_unpredicated_barriers(code, min_barriers=4)

    rng = np.random.default_rng(700)
    a = _rand(rng, (5, 53), np.complex128)
    alpha = _rand(rng, (5,), np.float64)
    y_init = _rand(rng, (5,), np.float64)
    y_dev = cla.to_device(queue, y_init)
    sched.compiled(queue)(
        a=cla.to_device(queue, a),
        alpha=cla.to_device(queue, alpha),
        y=y_dev,
    )
    ref = y_init + alpha * np.real(np.sum(a, axis=1))
    np.testing.assert_allclose(y_dev.get(), ref, rtol=1e-12, atol=1e-12)

    # 2) Two reductions in one statement: parallelize BOTH reusing the same l.0 lane!
    sched2 = (
        Schedule(two_reductions_one_stmt, target="opencl")
        .on_groups(two_reductions_one_stmt.r)
        .parallel_reduce(two_reductions_one_stmt.j, width=16)
        .parallel_reduce(two_reductions_one_stmt.q, width=16)
    )
    assert sched2.buildable[0], sched2.buildable
    assert not [f for f in sched2.facts() if f.status is Status.REFUTED]
    code2 = emit_code(sched2)
    _assert_unpredicated_barriers(code2, min_barriers=8)

    a2 = _rand(rng, (4, 35), np.float64)
    b2 = _rand(rng, (4, 21), np.float64)
    y2_dev = cla.zeros(queue, (4,), dtype=np.float64)
    sched2.compiled(queue)(
        a=cla.to_device(queue, a2),
        b=cla.to_device(queue, b2),
        y=y2_dev,
    )
    np.testing.assert_allclose(
        y2_dev.get(), np.sum(a2, axis=1) + np.sum(b2, axis=1), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("items_before", [True, False])
def test_enclosing_local_axis_2d_workgroup_no_collision(items_before: bool) -> None:
    """Enclosing local axis l.1 slices __local partial[l1, tid] without collisions."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    k = matvec_2d_local.specialize(nc=4)
    base = Schedule(k, target="opencl").on_groups(k.i)
    if items_before:
        sched = base.on_items(k.c, axis=1).parallel_reduce(k.j, width=16, axis=0)
    else:
        sched = base.parallel_reduce(k.j, width=16, axis=0).on_items(k.c, axis=1)

    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]
    code = emit_code(sched)
    assert "__local double" in code
    assert "[64]" in code  # 4 * 16 = 64 elements
    _assert_unpredicated_barriers(code, min_barriers=4)

    rng = np.random.default_rng(800 + int(items_before))
    a = _rand(rng, (5, 4, 50), np.float64)
    y_dev = cla.zeros(queue, (5, 4), dtype=np.float64)
    sched.compiled(queue)(a=cla.to_device(queue, a), y=y_dev)
    np.testing.assert_allclose(y_dev.get(), np.sum(a, axis=2), rtol=1e-12, atol=1e-12)


def test_partial_tile_enclosing_local_axis_uniform_barriers() -> None:
    """Split row loop on l.1 with non-divisible n keeps barriers unpredicated."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    k = dense_sym_row_sum.specialize(T=np.float64)
    sched = (
        Schedule(k, target="opencl")
        .split(k.r, 4)
        .on_groups(k.r.outer)
        .on_items(k.r.inner, axis=1)
        .parallel_reduce(k.j, width=8, axis=0)
    )
    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]
    code = emit_code(sched)
    _assert_unpredicated_barriers(code, min_barriers=3)

    rng = np.random.default_rng(850)
    # n=7 is not divisible by 4 -> last work-group has 3 active + 1 inactive l.1 lane.
    a = _rand(rng, (7, 29), np.float64)
    y_dev = cla.zeros(queue, (7,), dtype=np.float64)
    sched.compiled(queue)(a=cla.to_device(queue, a), y=y_dev)
    np.testing.assert_allclose(y_dev.get(), np.sum(a, axis=1), rtol=1e-12, atol=1e-12)


def test_guarded_ragged_reduction_pocl_accuracy() -> None:
    """Guarded ragged reduction executes accurately on PoCL 7.x CPU."""
    _cl, queue = _opencl_queue()
    import pyopencl.array as cla

    sched = (
        Schedule(guarded_csr_sum, target="opencl")
        .on_groups(guarded_csr_sum.r)
        .parallel_reduce(guarded_csr_sum.j, width=16)
    )
    assert sched.buildable[0], sched.buildable
    assert not [f for f in sched.facts() if f.status is Status.REFUTED]
    code = emit_code(sched)
    _assert_unpredicated_barriers(code, min_barriers=4)

    lens = [0, 3, 20, 0, 16, 40, 1]
    offsets = np.zeros(len(lens) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(lens)
    vals = np.arange(1, int(offsets[-1]) + 1, dtype=np.float64)
    mask = np.array([1, 0, 1, 1, 0, 1, 0], dtype=np.int64)
    y_init = np.full(len(lens), -42.0, dtype=np.float64)
    ref = y_init.copy()
    for r in range(len(lens)):
        if mask[r] > 0:
            ref[r] = np.sum(vals[offsets[r] : offsets[r + 1]])

    y_dev = cla.to_device(queue, y_init)
    sched.compiled(queue)(
        mask=cla.to_device(queue, mask),
        val=Rows(cla.to_device(queue, vals), offsets=cla.to_device(queue, offsets)),
        y=y_dev,
    )
    np.testing.assert_allclose(y_dev.get(), ref, rtol=1e-12, atol=1e-12)


def test_device_cpu_opencl_queue_and_retarget_and_axis_collision() -> None:
    """CPU queue picks width=1; C->OpenCL retarget works; axis clash refused."""
    cl, queue = _opencl_queue()
    k = dense_sym_row_sum.specialize(T=np.float64)
    base = Schedule(k, target="opencl").on_groups(k.r)

    if queue.device.type & cl.device_type.CPU:
        # PoCL CPU queue/context/device auto-selects width=1 (returns self).
        assert base.parallel_reduce(k.j, device=queue) is base
        assert base.parallel_reduce(k.j, device=queue.context) is base
        assert base.parallel_reduce(k.j, device=queue.device) is base

    # C target -> retarget("opencl") replays parallel_reduce cleanly.
    c_sched = Schedule(k, target="c").on_groups(k.r).parallel_reduce(k.j, width=16)
    assert not c_sched.buildable[0]
    ocl_sched = c_sched.retarget("opencl")
    assert ocl_sched.buildable[0], ocl_sched.buildable
    assert not [f for f in ocl_sched.facts() if f.status is Status.REFUTED]

    # Axis collision with enclosing local loop is refused cleanly.
    k2 = matvec_2d_local.specialize(nc=4)
    with pytest.raises(ValueError, match="local axis l.0 is already used"):
        (
            Schedule(k2, target="opencl")
            .on_groups(k2.i)
            .on_items(k2.c, axis=0)
            .parallel_reduce(k2.j, width=16, axis=0)
        )


def test_tampered_missing_barrier_rejected_by_cooperative_verifier(monkeypatch) -> None:
    """Dropping or weakening any barrier in parallel_reduce is caught."""
    _cl, _queue = _opencl_queue()
    from loopy.schedule import Barrier

    k = dense_sym_row_sum.specialize(T=np.float64)
    good = (
        Schedule(k, target="opencl")
        .on_groups(k.r)
        .parallel_reduce(k.j, width=8)
    )
    orig_items = list(good.kernel.default_entrypoint.linearization)
    barrier_indices = [
        i for i, item in enumerate(orig_items) if isinstance(item, Barrier)
    ]
    assert len(barrier_indices) >= 3

    real_linearize = cooperative._linearized
    for drop_idx in barrier_indices[:2]:
        for replacement in ([], [replace(orig_items[drop_idx], mem_kind="global")]):

            def tampered(knl, _idx=drop_idx, _rep=replacement):
                unit = real_linearize(knl)
                entry = unit.default_entrypoint
                items = list(entry.linearization)
                b_pos = [
                    i for i, it in enumerate(items) if isinstance(it, Barrier)
                ][barrier_indices.index(_idx)]
                new_order = tuple(items[:b_pos] + _rep + items[b_pos + 1 :])
                return unit.with_kernel(entry.copy(linearization=new_order))

            monkeypatch.setattr(cooperative, "_linearized", tampered)
            with pytest.raises(UnsupportedStoragePlan, match="local memory fence"):
                verify_local_barriers(good, local_temps=good._parallel_reduce_temps)


# }}}
