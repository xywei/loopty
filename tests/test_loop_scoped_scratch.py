"""Loop-scoped ``scratch(...)`` arrays without dummy global arguments."""

from __future__ import annotations

import re

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    IllegalCast,
    Ragged,
    Rows,
    Schedule,
    ScopedTemp,
    Scratch,
    TraceError,
    UnbuildableSchedule,
    kernel,
    program,
    reduce_sum,
    scratch,
)
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.verify.oracle import IslOracle
from loopty.verify.typing import facts_for

T_work = DType("T_work", default=Real, kind="inexact")


@pytest.fixture(scope="module")
def opencl_queue():
    cl = pytest.importorskip("pyopencl")
    pytest.importorskip("pyopencl.array")
    if not hasattr(cl, "create_some_context"):
        pytest.skip("pyopencl runtime not installed")
    try:
        from loopty.backends.executor import process_queue

        return process_queue()
    except Exception as exc:  # pragma: no cover - no OpenCL device
        pytest.skip(f"no OpenCL device available: {exc}")


# {{{ realistic list1-style staged CSR kernel


@kernel
def staged_csr(
    src: Arr[Fin[n_sboxes], Fin[n_q], T_work],  # noqa: F821
    K: Arr[Fin[n_q], Fin[n_q], T_work],  # noqa: F821
    col: Arr[Fin[n_tboxes], Ragged, Fin[n_sboxes]],  # noqa: F821
    out: Arr[Fin[n_tboxes], Fin[n_q], T_work],  # noqa: F821
):
    for ti in out.dom:
        y_t = scratch((out.dom[ti].size,), dtype=T_work)
        for p in col.dom[ti]:
            x_s = scratch((src.dom[0].size,), dtype=T_work)
            for s in x_s.dom:
                x_s[s] = src[col[ti, p], s]
            for q in y_t.dom:
                y_t[q] += reduce_sum(K[q, s] * x_s[s] for s in x_s.dom)
        for q in out.dom[ti]:
            out[ti, q] = y_t[q]


@kernel
def staged_csr_dom_form(
    src: Arr[Fin[n_sboxes], Fin[n_q], T_work],  # noqa: F821
    K: Arr[Fin[n_q], Fin[n_q], T_work],  # noqa: F821
    col: Arr[Fin[n_tboxes], Ragged, Fin[n_sboxes]],  # noqa: F821
    out: Arr[Fin[n_tboxes], Fin[n_q], T_work],  # noqa: F821
):
    for ti in out.dom:
        y_t = scratch(out.dom[ti], dtype=T_work)
        for p in col.dom[ti]:
            x_s = scratch(src.dom[0], dtype=T_work)
            for s in x_s.dom:
                x_s[s] = src[col[ti, p], s]
            for q in y_t.dom:
                y_t[q] += reduce_sum(K[q, s] * x_s[s] for s in x_s.dom)
        for q in out.dom[ti]:
            out[ti, q] = y_t[q]


@kernel
def staged_csr_const(
    src: Arr[Fin[n_sboxes], Fin[n_q], T_work],  # noqa: F821
    K: Arr[Fin[n_q], Fin[n_q], T_work],  # noqa: F821
    col: Arr[Fin[n_tboxes], Ragged, Fin[n_sboxes]],  # noqa: F821
    out: Arr[Fin[n_tboxes], Fin[n_q], T_work],  # noqa: F821
    n_q: Const[int] = 4,
):
    for ti in out.dom:
        y_t = scratch((n_q,), dtype=T_work)
        for p in col.dom[ti]:
            x_s = scratch((n_q,), dtype=T_work)
            for s in x_s.dom:
                x_s[s] = src[col[ti, p], s]
            for q in y_t.dom:
                y_t[q] += reduce_sum(K[q, s] * x_s[s] for s in x_s.dom)
        for q in out.dom[ti]:
            out[ti, q] = y_t[q]


@kernel
def dense_2d_scratch(
    A: Arr[Fin[nb], Fin[m], Fin[k], Real],  # noqa: F821
    x: Arr[Fin[nb], Fin[k], Real],  # noqa: F821
    out: Arr[Fin[nb], Fin[m], Real],  # noqa: F821
):
    for b in out.dom:
        work = scratch((A.dom[b].size, A.dom[b, 0].size), dtype=Real)
        for i in work.dom:
            for j in work.dom[i]:
                work[i, j] = A[b, i, j] * x[b, j]
        for i in out.dom[b]:
            out[b, i] = reduce_sum(work[i, j] for j in work.dom[i])


@kernel
def scratch_like_kernel(
    src: Arr[Fin[n], Fin[m], T_work],  # noqa: F821
    out: Arr[Fin[n], Fin[m], T_work],  # noqa: F821
):
    for i in out.dom:
        buf = scratch(out.dom[i], like=src)
        for j in buf.dom:
            buf[j] = src[i, j] * 2.0 + 1.0
        for j in out.dom[i]:
            out[i, j] = buf[j]


@kernel
def cond_zero_kernel(
    src: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i in out.dom:
        buf = scratch(out.dom[i], dtype=Real)
        for j in buf.dom:
            if j > 0:
                buf[j] = src[i, j]
        for j in out.dom[i]:
            out[i, j] = buf[j]


@kernel
def local_const_kernel(
    src: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    m: Const[int] = 4,
):
    for i in out.dom:
        buf = scratch((m,), dtype=Real, memory="local")
        for j in buf.dom:
            buf[j] = src[i, j] + 3.0
        for j in out.dom[i]:
            out[i, j] = buf[j] * 2.0


@kernel
def stage_a(
    x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    mid: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i in x.dom:
        buf = scratch(x.dom[i], dtype=Real)
        for j in buf.dom:
            buf[j] = x[i, j] * 2.0
        for j in mid.dom[i]:
            mid[i, j] = buf[j] + 1.0


@kernel
def stage_b(
    mid: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i in mid.dom:
        buf = scratch(mid.dom[i], dtype=Real)
        for j in buf.dom:
            buf[j] = mid[i, j] * 3.0
        for j in out.dom[i]:
            out[i, j] = buf[j] - 1.0


@program
def two_stage_program(x, out):
    mid = Arr.zeros_like(x)
    stage_a(x, mid)
    stage_b(mid, out)


# }}}


def _csr_scene(dtype: type, *, nt: int = 8, ns: int = 6, nq: int = 4, seed: int = 11):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 5, size=nt)
    counts[0] = 0  # empty first row
    counts[1] = 3
    counts[nt // 2] = 0  # empty middle row
    counts[-1] = 0  # empty last row
    offsets = np.zeros(nt + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    cols_flat = rng.integers(0, ns, size=int(offsets[-1]), dtype=np.int32)
    col_arr = Arr.ragged(offsets=offsets, values=cols_flat)
    if np.issubdtype(dtype, np.complexfloating):
        src = (
            rng.standard_normal((ns, nq)) + 1j * rng.standard_normal((ns, nq))
        ).astype(dtype)
        K = (
            rng.standard_normal((nq, nq)) + 1j * rng.standard_normal((nq, nq))
        ).astype(dtype)
    else:
        src = rng.standard_normal((ns, nq)).astype(dtype)
        K = rng.standard_normal((nq, nq)).astype(dtype)
    return src, K, col_arr, offsets, cols_flat


def _function_signature(code: str, name_prefix: str) -> str:
    match = re.search(rf"{re.escape(name_prefix)}\w*\(([^)]*)\)", code)
    assert match is not None, f"signature for {name_prefix} not found in:\n{code}"
    return match.group(1)


# {{{ term structure, obligations, and zero-init elimination


def test_scoped_term_metadata_and_obligations() -> None:
    term = staged_csr.term
    assert term.param_names == ("src", "K", "col", "out")
    assert len(term.scoped_temporaries) == 2
    by_name = {st.name: st for st in term.scoped_temporaries}
    assert isinstance(by_name["y_t"], ScopedTemp)
    assert by_name["y_t"].scope == ("ti",)
    assert by_name["x_s"].scope == ("ti", "p")
    assert by_name["y_t"].memory == "auto"

    oracle = IslOracle()
    facts = facts_for(term)
    assert facts
    for fact in facts:
        decided = oracle.establish(fact) or fact
        assert decided.status is not Status.REFUTED, f"refuted: {fact.id}: {decided}"


def test_overwritten_scratch_drops_zeros_while_accumulated_keeps_zeros() -> None:
    sched = Schedule(staged_csr).parallel(staged_csr.ti)
    code = emit_code(sched)
    # x_s is completely overwritten before read -> x_s.zeros eliminated!
    assert "x_s_zero_0" not in code
    # y_t is accumulated into across ragged p (possibly empty) -> y_t.zeros kept!
    assert "y_t_zero_0" in code
    # Zero dummy global arguments in C signature!
    sig = _function_signature(code, "staged_csr")
    assert "y_t" not in sig
    assert "x_s" not in sig
    assert "#pragma omp parallel for" in code
    assert "private(" in code and "y_t" in code and "x_s" in code


# }}}


# {{{ host/C execution: dense, ragged CSR, polymorphic, 2D, program composition


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("fn", [staged_csr, staged_csr_dom_form])
def test_staged_csr_native_and_c_parallel_simd(fn, dtype) -> None:
    src, K, col_arr, _offsets, _cols = _csr_scene(dtype)
    nt, nq = col_arr.shape[0], src.shape[1]

    out_nat = Arr.zeros((nt, nq), dtype=dtype)
    fn(Arr.from_numpy(src), Arr.from_numpy(K), col_arr, out_nat)

    spec = fn.specialize(T_work=dtype)
    sched = Schedule(spec).parallel(spec.ti).simd(spec.s[0])
    code = emit_code(sched)
    sig = _function_signature(code, fn.__name__)
    assert "y_t" not in sig and "x_s" not in sig
    assert "#pragma omp parallel for" in code
    assert "#pragma omp simd" in code

    out_c = np.full((nt, nq), np.nan, dtype=dtype)
    sched.compiled()(src=src, K=K, col=col_arr, out=out_c)
    np.testing.assert_allclose(out_c, out_nat.numpy(), rtol=1e-12, atol=1e-12)
    # Empty rows must be exact zeros.
    np.testing.assert_array_equal(out_c[0], np.zeros(nq, dtype=dtype))
    np.testing.assert_array_equal(out_c[-1], np.zeros(nq, dtype=dtype))


def test_staged_csr_polymorphic_auto_dispatch_c() -> None:
    run = Schedule(staged_csr).parallel(staged_csr.ti).compiled()
    for dtype in (np.float64, np.complex128):
        src, K, col_arr, _offsets, _cols = _csr_scene(dtype, nt=6, ns=5, nq=3)
        out_nat = Arr.zeros((6, 3), dtype=dtype)
        staged_csr(Arr.from_numpy(src), Arr.from_numpy(K), col_arr, out_nat)

        out_c = np.zeros((6, 3), dtype=dtype)
        run(src=src, K=K, col=col_arr, out=out_c)
        np.testing.assert_allclose(out_c, out_nat.numpy(), rtol=1e-12, atol=1e-12)


def test_dense_2d_and_like_and_cond_zero_c() -> None:
    rng = np.random.default_rng(9)
    A = rng.standard_normal((5, 4, 3))
    x = rng.standard_normal((5, 3))
    out_nat = Arr.zeros((5, 4))
    dense_2d_scratch(Arr.from_numpy(A), Arr.from_numpy(x), out_nat)
    out_c = np.zeros((5, 4))
    Schedule(dense_2d_scratch).parallel(dense_2d_scratch.b).compiled()(
        A=A, x=x, out=out_c
    )
    np.testing.assert_allclose(out_c, out_nat.numpy(), rtol=1e-12, atol=1e-12)

    # scratch(shape, like=src) with float32 and complex128
    for dtype in (np.float32, np.complex128):
        s = rng.standard_normal((4, 5)).astype(dtype)
        if np.issubdtype(dtype, np.complexfloating):
            s = s + 1j * rng.standard_normal((4, 5)).astype(np.float64)
        spec = scratch_like_kernel.specialize(T_work=dtype)
        o_nat = Arr.zeros((4, 5), dtype=dtype)
        spec(Arr.from_numpy(s), o_nat)
        o_c = np.zeros((4, 5), dtype=dtype)
        Schedule(spec).parallel(spec.i).compiled()(src=s, out=o_c)
        np.testing.assert_allclose(o_c, o_nat.numpy(), rtol=1e-6, atol=1e-6)

    # Conditional overwrite keeps zero-init
    s64 = rng.standard_normal((4, 5))
    o_cz = np.full((4, 5), 42.0)
    Schedule(cond_zero_kernel).parallel(cond_zero_kernel.i).compiled()(
        src=s64, out=o_cz
    )
    expected = s64.copy()
    expected[:, 0] = 0.0
    np.testing.assert_allclose(o_cz, expected)


def test_program_composing_kernels_with_loop_scoped_scratch() -> None:
    rng = np.random.default_rng(21)
    x = rng.standard_normal((6, 4))
    out_nat = Arr.zeros((6, 4))
    two_stage_program(Arr.from_numpy(x), out_nat)
    assert len(two_stage_program.term.scoped_temporaries) == 2
    out_c = np.zeros((6, 4))
    Schedule(two_stage_program).compiled()(x=x, out=out_c)
    np.testing.assert_allclose(out_c, out_nat.numpy(), rtol=1e-12, atol=1e-12)


# }}}


# {{{ OpenCL PoCL execution: on_groups, parallel_for, assume, Const[int], local


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_staged_csr_opencl_on_groups_and_parallel_for(opencl_queue, dtype) -> None:
    import pyopencl.array as cla

    src, K, col_arr, offsets, cols_flat = _csr_scene(dtype)
    nt, nq = col_arr.shape[0], src.shape[1]
    spec = staged_csr.specialize(T_work=dtype)

    out_nat = Arr.zeros((nt, nq), dtype=dtype)
    spec(Arr.from_numpy(src), Arr.from_numpy(K), col_arr, out_nat)

    # Unbounded OpenCL refuses buildability cleanly before assume().
    unbounded = Schedule(spec, target="opencl")
    assert not unbounded.buildable[0]
    assert "finite constant bound" in (unbounded.buildable[1] or "")
    with pytest.raises(UnbuildableSchedule, match="finite constant bound"):
        unbounded.require_buildable()

    dev_src = cla.to_device(opencl_queue, src)
    dev_K = cla.to_device(opencl_queue, K)
    dev_col = Rows(
        offsets=cla.to_device(opencl_queue, offsets.astype(np.int32)),
        values=cla.to_device(opencl_queue, cols_flat),
    )

    for sched in (
        Schedule(spec, target="opencl").assume(spec.n_q <= 16).on_groups(spec.ti),
        Schedule(spec, target="opencl").assume(spec.n_q <= 16).parallel_for(spec.ti),
        Schedule(spec, target="opencl")
        .assume(spec.n_q <= 16)
        .parallel_for(spec.ti, local_size=4),
    ):
        assert sched.buildable[0], sched.buildable
        code = emit_code(sched)
        sig = _function_signature(code, "staged_csr")
        assert "y_t" not in sig and "x_s" not in sig
        assert "[16]" in code

        dev_out = cla.zeros(opencl_queue, (nt, nq), dtype=dtype)
        sched.compiled(opencl_queue)(src=dev_src, K=dev_K, col=dev_col, out=dev_out)
        np.testing.assert_allclose(
            dev_out.get(), out_nat.numpy(), rtol=1e-12, atol=1e-12
        )

    # Also check LoopyExecutor OpenCL path.
    ex = LoopyExecutor(target="opencl", queue=opencl_queue)
    sc_g = Schedule(spec, target="opencl").assume(spec.n_q <= 16).on_groups(spec.ti)
    res = ex.run(
        sc_g,
        src=Arr.from_numpy(src),
        K=Arr.from_numpy(K),
        col=col_arr,
        out=Arr.zeros((nt, nq), dtype=dtype),
    )
    np.testing.assert_allclose(
        np.asarray(res["out"]), out_nat.numpy(), rtol=1e-12, atol=1e-12
    )


def test_staged_csr_opencl_polymorphic_auto_dispatch(opencl_queue) -> None:
    import pyopencl.array as cla

    cl_run = (
        Schedule(staged_csr, target="opencl")
        .assume(staged_csr.n_q <= 16)
        .on_groups(staged_csr.ti)
        .compiled(opencl_queue)
    )
    for dtype in (np.float64, np.complex128):
        src, K, col_arr, offsets, cols_flat = _csr_scene(dtype, nt=6, ns=4, nq=3)
        out_nat = Arr.zeros((6, 3), dtype=dtype)
        staged_csr(Arr.from_numpy(src), Arr.from_numpy(K), col_arr, out_nat)

        dev_col = Rows(
            offsets=cla.to_device(opencl_queue, offsets.astype(np.int32)),
            values=cla.to_device(opencl_queue, cols_flat),
        )
        dev_out = cla.zeros(opencl_queue, (6, 3), dtype=dtype)
        cl_run(
            src=cla.to_device(opencl_queue, src),
            K=cla.to_device(opencl_queue, K),
            col=dev_col,
            out=dev_out,
        )
        np.testing.assert_allclose(
            dev_out.get(), out_nat.numpy(), rtol=1e-12, atol=1e-12
        )


def test_const_extent_opencl_without_assume(opencl_queue) -> None:
    import pyopencl.array as cla

    src, K, col_arr, offsets, cols_flat = _csr_scene(np.float64, nt=6, ns=5, nq=4)
    spec = staged_csr_const.specialize(T_work=np.float64, n_q=4)
    out_nat = Arr.zeros((6, 4))
    spec(Arr.from_numpy(src), Arr.from_numpy(K), col_arr, out_nat)

    sched = Schedule(spec, target="opencl").on_groups(spec.ti)
    assert sched.buildable[0], sched.buildable
    dev_col = Rows(
        offsets=cla.to_device(opencl_queue, offsets.astype(np.int32)),
        values=cla.to_device(opencl_queue, cols_flat),
    )
    dev_out = cla.zeros(opencl_queue, (6, 4), dtype=np.float64)
    sched.compiled(opencl_queue)(
        src=cla.to_device(opencl_queue, src),
        K=cla.to_device(opencl_queue, K),
        col=dev_col,
        out=dev_out,
    )
    np.testing.assert_allclose(dev_out.get(), out_nat.numpy(), rtol=1e-12, atol=1e-12)


def test_opencl_local_memory_and_set_memory_and_safety(opencl_queue) -> None:
    import pyopencl.array as cla

    rng = np.random.default_rng(5)
    src = rng.standard_normal((6, 4))
    dev_src = cla.to_device(opencl_queue, src)

    # Declared memory="local" works with on_groups(i)
    spec_l = local_const_kernel.specialize(m=4)
    sc_g = Schedule(spec_l, target="opencl").on_groups(spec_l.i)
    assert "__local" in emit_code(sc_g)
    dev_out = cla.zeros(opencl_queue, (6, 4), dtype=np.float64)
    sc_g.compiled(opencl_queue)(src=dev_src, out=dev_out)
    np.testing.assert_allclose(dev_out.get(), (src + 3.0) * 2.0)

    # Mapping local scratch's scope loop onto work-items l.* MUST be rejected!
    with pytest.raises(IllegalCast, match="local scratch array"):
        Schedule(spec_l, target="opencl").on_items(spec_l.i)
    with pytest.raises(IllegalCast, match="local scratch array"):
        Schedule(spec_l, target="opencl").parallel_for(spec_l.i, local_size=4)

    # Overriding memory via set_memory("local") + retarget("opencl")
    spec_s = staged_csr.specialize(T_work=np.float64)
    sc_rt = (
        Schedule(spec_s)
        .assume(spec_s.n_q <= 16)
        .set_memory(spec_s.y_t, "local")
        .set_memory(spec_s.x_s, "local")
        .retarget("opencl")
        .on_groups(spec_s.ti)
    )
    code_rt = emit_code(sc_rt)
    assert "__local double y_t[16]" in code_rt
    assert "__local double x_s[16]" in code_rt

    # Setting memory="local" after mapping scope loop to l.0 raises ValueError.
    sc_pf = (
        Schedule(spec_s, target="opencl")
        .assume(spec_s.n_q <= 16)
        .parallel_for(spec_s.ti, local_size=4)
    )
    with pytest.raises(ValueError, match="local scratch array"):
        sc_pf.set_memory(spec_s.y_t, "local")

    # Invalid arguments to set_memory
    with pytest.raises(ValueError, match="not a scratch"):
        Schedule(spec_s).set_memory(spec_s.out, "local")
    with pytest.raises(ValueError, match="memory must be"):
        Schedule(spec_s).set_memory(spec_s.y_t, "shared")


# }}}


# {{{ escape rejection, invalid shapes, top-level scratch, backward compat


def test_escape_rejection() -> None:
    @kernel
    def escape_read(
        x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in x.dom:
            buf = scratch(x.dom[i], dtype=Real)
            buf[0] = x[i, 0]
        y[0] = buf[0]

    @kernel
    def escape_write(
        x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in x.dom:
            buf = scratch(x.dom[i], dtype=Real)
            buf[0] = x[i, 0]
        buf[0] = 1.0
        y[0] = x[0, 0]

    @kernel
    def escape_held_value(
        x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in x.dom:
            buf = scratch(x.dom[i], dtype=Real)
            buf[0] = x[i, 0]
            v = buf[0]
        y[0] = v

    @kernel
    def escape_dom(
        x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
        y: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    ):
        for i in x.dom:
            buf = scratch(x.dom[i], dtype=Real)
            d = buf.dom
            for j in d:
                buf[j] = x[i, j]
        for j in d:
            y[0, j] = 1.0

    for bad in (escape_read, escape_write, escape_held_value, escape_dom):
        with pytest.raises(TraceError, match="escaped its enclosing loop"):
            _ = bad.term


def test_invalid_scratch_shapes_and_contexts() -> None:
    @kernel
    def ragged_extent(
        col: Arr[Fin[n], Ragged, Fin[n]],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for ti in col.dom:
            buf = scratch((col.dom[ti].size,), dtype=Real)
            out[ti] = buf[0]

    @kernel
    def data_extent(
        idx: Arr[Fin[n], Fin[n]],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in out.dom:
            buf = scratch((idx[i],), dtype=Real)
            out[i] = buf[0]

    @kernel
    def loop_var_extent(
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in out.dom:
            buf = scratch((i + 1,), dtype=Real)
            out[i] = buf[0]

    @kernel
    def inside_reduction(
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = reduce_sum(scratch((1,), dtype=Real)[0] + x[j] for j in x.dom)

    with pytest.raises(TraceError, match="ragged or data-dependent"):
        _ = ragged_extent.term
    with pytest.raises(TraceError, match="ragged or data-dependent"):
        _ = data_extent.term
    with pytest.raises(TraceError, match="depends on loop variable"):
        _ = loop_var_extent.term
    with pytest.raises(TraceError, match="inside a reduction"):
        _ = inside_reduction.term
    with pytest.raises(ValueError, match="scratch memory must be"):
        scratch((4,), memory="global")


def test_top_level_scratch_preserves_cross_iteration_dependence() -> None:
    @kernel
    def prefix_top_scratch(
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        buf = scratch(like=x)
        for i in x.dom:
            if i == 0:
                buf[i] = x[i]
            else:
                buf[i] = buf[i - 1] + x[i]
            y[i] = buf[i]

    assert prefix_top_scratch.term.scoped_temporaries[0].scope == ()
    with pytest.raises(IllegalCast):
        Schedule(prefix_top_scratch).parallel(prefix_top_scratch.i)

    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.zeros_like(x)
    Schedule(prefix_top_scratch).compiled()(x=x, y=y)
    np.testing.assert_allclose(y, np.cumsum(x))


def test_backward_compatibility_with_arr_zeros_and_scratch_annotation() -> None:
    @kernel
    def with_scratch_param(
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
        tmp: Scratch[Fin[n], Real],  # noqa: F821
    ):
        for i in x.dom:
            tmp[i] = x[i] * 2.0
        for i in y.dom:
            y[i] = tmp[i] + 1.0

    x = np.array([1.0, 2.0, 3.0])
    y_nat = Arr.zeros(3)
    with_scratch_param(Arr.from_numpy(x), y_nat)
    y_c = np.zeros(3)
    Schedule(with_scratch_param).compiled()(x=x, y=y_c)
    np.testing.assert_allclose(y_c, y_nat.numpy())

    # Arr.zeros inside a loop continues to raise TraceError("outside loops")
    @kernel
    def zeros_in_loop(y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            a = Arr.zeros(1)
            y[i] = a[0]

    with pytest.raises(TraceError, match="outside loops"):
        _ = zeros_in_loop.term


# }}}
