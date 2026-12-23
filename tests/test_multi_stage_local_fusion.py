"""Box-local multi-stage fusion: 2D/3D tensor contractions in OpenCL __local and C."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real
from loopy.schedule import Barrier, EnterLoop, LeaveLoop

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    IllegalCast,
    Schedule,
    kernel,
    program,
    reduce_sum,
)
from loopty.backends.executor import emit_code
from loopty.schedule.storage import UnsupportedStoragePlan
from loopty.verify import cooperative
from loopty.verify.cooperative import _bind_exchange, _verify_order

T = DType("T", default=Real, kind="inexact")


# {{{ Generic 2D & 3D batched tensor contraction programs (DType + Const[int])


@kernel
def ax0_2d(
    A0: Arr[Fin[p], Fin[q], T],  # noqa: F821
    u: Arr[Fin[nb], Fin[q], Fin[q], T],  # noqa: F821
    t1: Arr[Fin[nb], Fin[p], Fin[q], T],  # noqa: F821
    *,
    p: Const[int] = 4,
    q: Const[int] = 4,
):
    for b, i, j in t1.dom:
        t1[b, i, j] = reduce_sum(A0[i, r] * u[b, r, j] for r in A0.dom[0])


@kernel
def ax1_2d(
    A1: Arr[Fin[p], Fin[q], T],  # noqa: F821
    t1: Arr[Fin[nb], Fin[p], Fin[q], T],  # noqa: F821
    out: Arr[Fin[nb], Fin[p], Fin[p], T],  # noqa: F821
    *,
    p: Const[int] = 4,
    q: Const[int] = 4,
):
    for b, i, j in out.dom:
        out[b, i, j] = reduce_sum(A1[j, r] * t1[b, i, r] for r in A1.dom[0])


@program
def tensor_contract_2d(A0, A1, u, out, *, p: Const[int] = 4, q: Const[int] = 4):
    t1 = Arr.zeros((u.dom.size, p, q), dtype=T)
    ax0_2d(A0, u, t1, p=p, q=q)
    ax1_2d(A1, t1, out, p=p, q=q)


@kernel
def s0_3d(
    A0: Arr[Fin[p], Fin[q], T],  # noqa: F821
    u: Arr[Fin[nb], Fin[q], Fin[q], Fin[q], T],  # noqa: F821
    t1: Arr[Fin[nb], Fin[p], Fin[q], Fin[q], T],  # noqa: F821
    *,
    p: Const[int] = 4,
    q: Const[int] = 4,
):
    for b, i, j, k in t1.dom:
        t1[b, i, j, k] = reduce_sum(A0[i, r] * u[b, r, j, k] for r in A0.dom[0])


@kernel
def s1_3d(
    A1: Arr[Fin[p], Fin[q], T],  # noqa: F821
    t1: Arr[Fin[nb], Fin[p], Fin[q], Fin[q], T],  # noqa: F821
    t2: Arr[Fin[nb], Fin[p], Fin[p], Fin[q], T],  # noqa: F821
    *,
    p: Const[int] = 4,
    q: Const[int] = 4,
):
    for b, i, j, k in t2.dom:
        t2[b, i, j, k] = reduce_sum(A1[j, r] * t1[b, i, r, k] for r in A1.dom[0])


@kernel
def s2_3d(
    A2: Arr[Fin[p], Fin[q], T],  # noqa: F821
    t2: Arr[Fin[nb], Fin[p], Fin[p], Fin[q], T],  # noqa: F821
    out: Arr[Fin[nb], Fin[p], Fin[p], Fin[p], T],  # noqa: F821
    *,
    p: Const[int] = 4,
    q: Const[int] = 4,
):
    for b, i, j, k in out.dom:
        out[b, i, j, k] = reduce_sum(A2[k, r] * t2[b, i, j, r] for r in A2.dom[0])


@program
def tensor_contract_3d(A0, A1, A2, u, out, *, p: Const[int] = 4, q: Const[int] = 4):
    t1 = Arr.zeros((u.dom.size, p, q, q), dtype=T)
    t2 = Arr.zeros((u.dom.size, p, p, q), dtype=T)
    s0_3d(A0, u, t1, p=p, q=q)
    s1_3d(A1, t1, t2, p=p, q=q)
    s2_3d(A2, t2, out, p=p, q=q)


def _ref_contract_2d(A0, A1, u):
    return np.einsum("ir,js,brs->bij", A0, A1, u)


def _ref_contract_3d(A0, A1, A2, u):
    t1 = np.einsum("ir,brjk->bijk", A0, u)
    t2 = np.einsum("jr,birk->bijk", A1, t1)
    return np.einsum("kr,bijr->bijk", A2, t2)


def _rand(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.complexfloating):
        re = rng.standard_normal(shape)
        im = rng.standard_normal(shape)
        return (re + 1j * im).astype(dtype)
    return rng.standard_normal(shape).astype(dtype)


# }}}


# {{{ Hero Test 1: 2D and 3D fused tensor_contract_nd on OpenCL (__local + barriers)


@pytest.mark.parametrize("p_val,q_val", [(4, 4), (6, 4), (4, 6)])
@pytest.mark.parametrize(
    "np_dtype,cl_type",
    [(np.float64, "double"), (np.complex128, "cdouble_t")],
)
def test_3d_fused_local_codegen_and_opencl(p_val, q_val, np_dtype, cl_type):
    """3D 3-stage contraction with 2 __local scratchpads (t1, t2) on 2D work-group."""
    prog = tensor_contract_3d.specialize(T=np_dtype, p=p_val, q=q_val)

    # Fuse over box loop b, keep t1 and t2 in __local, map b -> g.0, k -> l.0, j -> l.1.
    # Mapping BOTH l.0 and l.1 forces cross-lane communication on BOTH t1 and t2!
    sched = (
        Schedule(prog, target="opencl")
        .fuse_stages(
            (prog.s0_3d.b, prog.s1_3d.b, prog.s2_3d.b),
            shared=(prog.t1, prog.t2),
            memory="local",
            group_axis=0,
        )
        .on_items(prog.s0_3d.j, prog.s1_3d.j, prog.s2_3d.j, axis=1)
    )

    # Check obligations: zero refuted facts, local-barriers decided for both t1 and t2.
    facts = sched.facts()
    assert not any(f.status is Status.REFUTED for f in facts)
    barriers_facts = [f for f in facts if f.kind == "local-barriers"]
    assert barriers_facts
    assert all(f.status is Status.DECIDED for f in barriers_facts)
    assert "t1" in barriers_facts[-1].statement and "t2" in barriers_facts[-1].statement
    assert sched._checked_exchange.arrays == ("t1", "t2")
    assert len(sched._checked_exchange.witnesses) == 2

    # Generated OpenCL C: single kernel, __local t1/t2, 2 barriers, no global t1/t2.
    code = emit_code(sched)
    assert code.count("__kernel void") == 1
    assert f"__local {cl_type} t1_window[" in code
    assert f"__local {cl_type} t2_window[" in code
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") == 2
    kernel_sig = code.split("__kernel void")[1].split("{")[0]
    assert "t1" not in kernel_sig and "t2" not in kernel_sig

    # Verify Schedule replay preserves identical verified exchange.
    replayed = Schedule(sched)
    assert emit_code(replayed) == code

    # Execute on OpenCL PoCL if available and check exact numerical match.
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    run = sched.compiled(queue)
    rng = np.random.default_rng(100 + p_val * 10 + q_val)
    for nb in (1, 5):
        A0 = _rand(rng, (p_val, q_val), np_dtype)
        A1 = _rand(rng, (p_val, q_val), np_dtype)
        A2 = _rand(rng, (p_val, q_val), np_dtype)
        u = _rand(rng, (nb, q_val, q_val, q_val), np_dtype)
        out = ca.empty(queue, (nb, p_val, p_val, p_val), dtype=np_dtype)
        run(
            A0=ca.to_device(queue, A0),
            A1=ca.to_device(queue, A1),
            A2=ca.to_device(queue, A2),
            u=ca.to_device(queue, u),
            out=out,
        )
        expected = _ref_contract_3d(A0, A1, A2, u)
        np.testing.assert_allclose(out.get(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("p_val,q_val", [(4, 4), (6, 4), (4, 6)])
def test_2d_fused_local_opencl(p_val, q_val):
    """2D 2-stage contraction fused into one __local work-group kernel."""
    prog = tensor_contract_2d.specialize(T=np.float64, p=p_val, q=q_val)
    sched = Schedule(prog, target="opencl").fuse_stages(
        (prog.ax0_2d.b, prog.ax1_2d.b),
        shared=(prog.t1,),
        memory="local",
        group_axis=0,
    )
    code = emit_code(sched)
    assert "__local double t1_window[" in code
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") == 1
    assert not any(f.status is Status.REFUTED for f in sched.facts())

    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    run = sched.compiled(queue)
    rng = np.random.default_rng(42 + p_val + q_val)
    A0 = _rand(rng, (p_val, q_val), np.float64)
    A1 = _rand(rng, (p_val, q_val), np.float64)
    u = _rand(rng, (7, q_val, q_val), np.float64)
    out = ca.empty(queue, (7, p_val, p_val), dtype=np.float64)
    run(
        A0=ca.to_device(queue, A0),
        A1=ca.to_device(queue, A1),
        u=ca.to_device(queue, u),
        out=out,
    )
    np.testing.assert_allclose(
        out.get(), _ref_contract_2d(A0, A1, u), rtol=1e-12, atol=1e-12
    )


def test_3d_fused_local_with_outer_loop_reuse_and_blocking():
    """Cyclic loop-reuse barriers for 2 __local scratchpads in a blocked box loop."""
    prog = tensor_contract_3d.specialize(T=np.float64, p=6, q=4)
    # Leave outer loop sequential, split by 3 -> g.0 outer + sequential inner.
    # Inside the inner loop, 2 barriers protect RAW and cyclic WAR for t1 & t2!
    sched = (
        Schedule(prog, target="opencl")
        .fuse_stages(
            (prog.s0_3d.b, prog.s1_3d.b, prog.s2_3d.b),
            shared=(prog.t1, prog.t2),
            memory="local",
            group_axis=None,
        )
        .on_items(prog.s0_3d.j, prog.s1_3d.j, prog.s2_3d.j, axis=1)
        .split(prog.s0_3d.b, 3)
        .on_groups(prog.s0_3d.b.outer)
    )
    assert sched._checked_exchange.arrays == ("t1", "t2")
    # Every witness must have both intra-iteration AND loop-reuse barrier witnesses!
    for w in sched._checked_exchange.witnesses:
        assert w.intra_barriers
        assert w.reuse_barriers
    code = emit_code(sched)
    assert "__local double t1_window[" in code
    assert "__local double t2_window[" in code
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") >= 2

    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    run = sched.compiled(queue)
    rng = np.random.default_rng(77)
    A0 = _rand(rng, (6, 4), np.float64)
    A1 = _rand(rng, (6, 4), np.float64)
    A2 = _rand(rng, (6, 4), np.float64)
    for nb in (2, 7):
        u = _rand(rng, (nb, 4, 4, 4), np.float64)
        out = ca.empty(queue, (nb, 6, 6, 6), dtype=np.float64)
        run(
            A0=ca.to_device(queue, A0),
            A1=ca.to_device(queue, A1),
            A2=ca.to_device(queue, A2),
            u=ca.to_device(queue, u),
            out=out,
        )
        np.testing.assert_allclose(
            out.get(), _ref_contract_3d(A0, A1, A2, u), rtol=1e-12, atol=1e-12
        )


def test_3d_fused_local_with_local_size_tiling_and_symbolic_sizes():
    """local_size=WG tiles inner loops to uniform l.0 width even for symbolic p != q."""

    @kernel
    def s0(
        A0: Arr[Fin[p], Fin[q], Real],  # noqa: F821
        u: Arr[Fin[nb], Fin[q], Fin[q], Fin[q], Real],  # noqa: F821
        t1: Arr[Fin[nb], Fin[p], Fin[q], Fin[q], Real],  # noqa: F821
    ):
        for b, i, j, k in t1.dom:
            t1[b, i, j, k] = reduce_sum(A0[i, r] * u[b, r, j, k] for r in A0.dom[0])

    @kernel
    def s1(
        A1: Arr[Fin[p], Fin[q], Real],  # noqa: F821
        t1: Arr[Fin[nb], Fin[p], Fin[q], Fin[q], Real],  # noqa: F821
        t2: Arr[Fin[nb], Fin[p], Fin[p], Fin[q], Real],  # noqa: F821
    ):
        for b, i, j, k in t2.dom:
            t2[b, i, j, k] = reduce_sum(A1[j, r] * t1[b, i, r, k] for r in A1.dom[0])

    @kernel
    def s2(
        A2: Arr[Fin[p], Fin[q], Real],  # noqa: F821
        t2: Arr[Fin[nb], Fin[p], Fin[p], Fin[q], Real],  # noqa: F821
        out: Arr[Fin[nb], Fin[p], Fin[p], Fin[p], Real],  # noqa: F821
    ):
        for b, i, j, k in out.dom:
            out[b, i, j, k] = reduce_sum(A2[k, r] * t2[b, i, j, r] for r in A2.dom[0])

    @program
    def sym_3d(A0, A1, A2, u, out):
        t1 = Arr.zeros((u.dom.size, A0.dom.size, u.dom[0][0].size, u.dom[0][0][0].size))
        t2 = Arr.zeros((u.dom.size, A0.dom.size, A1.dom.size, u.dom[0][0][0].size))
        s0(A0, u, t1)
        s1(A1, t1, t2)
        s2(A2, t2, out)

    sched = (
        Schedule(sym_3d, target="opencl")
        .assume(sym_3d.p <= 8)
        .assume(sym_3d.q <= 8)
        .fuse_stages(
            (sym_3d.s0.b, sym_3d.s1.b, sym_3d.s2.b),
            shared=(sym_3d.t1, sym_3d.t2),
            memory="local",
            group_axis=0,
            local_size=4,
        )
    )
    code = emit_code(sched)
    assert "reqd_work_group_size(4, 1, 1)" in code
    assert "__local double t1_window[" in code
    assert "__local double t2_window[" in code
    assert "barrier(CLK_LOCAL_MEM_FENCE)" in code
    assert not any(f.status is Status.REFUTED for f in sched.facts())

    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    run = sched.compiled(queue)
    rng = np.random.default_rng(123)
    for p_val, q_val in ((6, 4), (3, 7), (5, 5)):
        A0 = _rand(rng, (p_val, q_val), np.float64)
        A1 = _rand(rng, (p_val, q_val), np.float64)
        A2 = _rand(rng, (p_val, q_val), np.float64)
        u = _rand(rng, (4, q_val, q_val, q_val), np.float64)
        out = ca.empty(queue, (4, p_val, p_val, p_val), dtype=np.float64)
        run(
            A0=ca.to_device(queue, A0),
            A1=ca.to_device(queue, A1),
            A2=ca.to_device(queue, A2),
            u=ca.to_device(queue, u),
            out=out,
        )
        np.testing.assert_allclose(
            out.get(), _ref_contract_3d(A0, A1, A2, u), rtol=1e-12, atol=1e-12
        )


def test_lower_level_api_and_multi_plan_materialize():
    """Lower-level fuse + materialize(p1, p2) + on_groups + on_items works directly."""
    prog = tensor_contract_3d.specialize(T=np.float64, p=4, q=4)
    fused = Schedule(prog, target="opencl").fuse(
        prog.s0_3d.b, prog.s1_3d.b, prog.s2_3d.b
    )
    p1 = fused.storage(prog.t1)
    p1.stage(name="t1_loc", memory="local")
    p2 = fused.storage(prog.t2)
    p2.stage(name="t2_loc", memory="local")
    sched = (
        fused.materialize(p1, p2)
        .on_groups(prog.s0_3d.b)
        .on_items(prog.s0_3d.k, prog.s1_3d.k, prog.s2_3d.k, axis=0)
        .on_items(prog.s0_3d.j, prog.s1_3d.j, prog.s2_3d.j, axis=1)
    )
    code = emit_code(sched)
    assert "__local double t1_window[" in code
    assert "__local double t2_window[" in code
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") == 2
    assert sched._checked_exchange.arrays == ("t1", "t2")


# }}}


# {{{ Hero Test 2: fuse_stages on C target (private + OpenMP) and OpenCL private


def test_fuse_stages_c_target_private_and_openmp():
    """Schedule.fuse_stages works on C target with private tiles and OpenMP."""
    prog = tensor_contract_3d.specialize(T=np.float64, p=6, q=4)
    for group_axis in (0, None):
        sched = Schedule(prog, target="c").fuse_stages(
            (prog.s0_3d.b, prog.s1_3d.b, prog.s2_3d.b),
            shared=(prog.t1, prog.t2),
            memory="private",
            group_axis=group_axis,
        )
        assert sched.windows["t1"].private and sched.windows["t2"].private
        code = emit_code(sched)
        if group_axis == 0:
            assert "#pragma omp parallel for" in code
        assert not any(f.status is Status.REFUTED for f in sched.facts())

        run = sched.compiled()
        rng = np.random.default_rng(55)
        A0 = _rand(rng, (6, 4), np.float64)
        A1 = _rand(rng, (6, 4), np.float64)
        A2 = _rand(rng, (6, 4), np.float64)
        u = _rand(rng, (5, 4, 4, 4), np.float64)
        out = np.empty((5, 6, 6, 6), dtype=np.float64)
        run(A0=A0, A1=A1, A2=A2, u=u, out=out)
        np.testing.assert_allclose(
            out, _ref_contract_3d(A0, A1, A2, u), rtol=1e-12, atol=1e-12
        )


def test_fuse_stages_opencl_private():
    """Schedule.fuse_stages with memory='private' runs per-work-group private tiles."""
    prog = tensor_contract_3d.specialize(T=np.float64, p=4, q=4)
    sched = Schedule(prog, target="opencl").fuse_stages(
        (prog.s0_3d.b, prog.s1_3d.b, prog.s2_3d.b),
        shared=(prog.t1, prog.t2),
        memory="private",
        group_axis=0,
    )
    assert sched.windows["t1"].private and sched.windows["t2"].private
    code = emit_code(sched)
    assert "__local" not in code
    assert "t1_window[" in code and "t2_window[" in code

    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    run = sched.compiled(queue)
    rng = np.random.default_rng(88)
    A0 = _rand(rng, (4, 4), np.float64)
    A1 = _rand(rng, (4, 4), np.float64)
    A2 = _rand(rng, (4, 4), np.float64)
    u = _rand(rng, (4, 4, 4, 4), np.float64)
    out = ca.empty(queue, (4, 4, 4, 4), dtype=np.float64)
    run(
        A0=ca.to_device(queue, A0),
        A1=ca.to_device(queue, A1),
        A2=ca.to_device(queue, A2),
        u=ca.to_device(queue, u),
        out=out,
    )
    np.testing.assert_allclose(
        out.get(), _ref_contract_3d(A0, A1, A2, u), rtol=1e-12, atol=1e-12
    )


# }}}


# {{{ Hero Test 3: alias_shared ping-pong __local buffer reuse in 4-stage pipeline


def test_alias_shared_reuses_disjoint_local_buffers():
    """4-stage pipeline aliases non-overlapping __local t1 and t3 into one buffer."""

    @kernel
    def p0(x: Arr[Fin[nb], Fin[8], Real], t1: Arr[Fin[nb], Fin[8], Real]):  # noqa: F821
        for b, j in t1.dom:
            t1[b, j] = x[b, j] + 1.0

    @kernel
    def p1(t1: Arr[Fin[nb], Fin[8], Real], t2: Arr[Fin[nb], Fin[8], Real]):  # noqa: F821
        for b, j in t2.dom:
            t2[b, j] = t1[b, 7 - j] * 2.0

    @kernel
    def p2(t2: Arr[Fin[nb], Fin[8], Real], t3: Arr[Fin[nb], Fin[8], Real]):  # noqa: F821
        for b, j in t3.dom:
            t3[b, j] = t2[b, 7 - j] + 3.0

    @kernel
    def p3(t3: Arr[Fin[nb], Fin[8], Real], y: Arr[Fin[nb], Fin[8], Real]):  # noqa: F821
        for b, j in y.dom:
            y[b, j] = t3[b, 7 - j] * 0.5

    @program
    def four_stage(x, y):
        t1 = Arr.zeros_like(x)
        t2 = Arr.zeros_like(x)
        t3 = Arr.zeros_like(x)
        p0(x, t1)
        p1(t1, t2)
        p2(t2, t3)
        p3(t3, y)

    unaliased = Schedule(four_stage, target="opencl").fuse_stages(
        (four_stage.p0.b, four_stage.p1.b, four_stage.p2.b, four_stage.p3.b),
        shared=(four_stage.t1, four_stage.t2, four_stage.t3),
        memory="local",
        group_axis=0,
        alias_shared=False,
    )
    aliased = Schedule(four_stage, target="opencl").fuse_stages(
        (four_stage.p0.b, four_stage.p1.b, four_stage.p2.b, four_stage.p3.b),
        shared=(four_stage.t1, four_stage.t2, four_stage.t3),
        memory="local",
        group_axis=0,
        alias_shared=True,
    )
    unaliased_allocs = [
        ln
        for ln in emit_code(unaliased).splitlines()
        if "__local double " in ln and "[" in ln
    ]
    assert len(unaliased_allocs) == 3
    # t1 and t3 share one __local buffer, t2 keeps its own -> 2 __local allocations.
    aliased_code = emit_code(aliased)
    aliased_allocs = [
        ln
        for ln in aliased_code.splitlines()
        if "__local double " in ln and "[" in ln
    ]
    assert len(aliased_allocs) == 2
    assert "__local double t1_shared[8]" in aliased_code
    assert aliased_code.count("barrier(CLK_LOCAL_MEM_FENCE)") == 3

    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    run = aliased.compiled(queue)
    x = np.arange(5 * 8, dtype=np.float64).reshape(5, 8)
    y = ca.empty(queue, x.shape, dtype=np.float64)
    run(x=ca.to_device(queue, x), y=y)
    t1_ref = x + 1.0
    t2_ref = t1_ref[:, ::-1] * 2.0
    t3_ref = t2_ref[:, ::-1] + 3.0
    y_ref = t3_ref[:, ::-1] * 0.5
    np.testing.assert_allclose(y.get(), y_ref, rtol=1e-12, atol=1e-12)


# }}}


# {{{ Negative / Soundness Tests: Missing/Divergent Barriers & Write Races Refused


def test_missing_or_wrong_barrier_rejected_for_multi_scratchpad(monkeypatch):
    """Dropping either barrier or changing mem_kind to global fails closed."""
    prog = tensor_contract_3d.specialize(T=np.float64, p=4, q=4)
    base = (
        Schedule(prog, target="opencl")
        .fuse(prog.s0_3d.b, prog.s1_3d.b, prog.s2_3d.b)
        .contract(prog.t1, memory="local")
        .contract(prog.t2, memory="local")
        .on_groups(prog.s0_3d.b)
    )
    good = base.tag(
        {
            prog.s0_3d.k: "l.0",
            prog.s1_3d.k: "l.0",
            prog.s2_3d.k: "l.0",
            prog.s0_3d.j: "l.1",
            prog.s1_3d.j: "l.1",
            prog.s2_3d.j: "l.1",
        }
    )
    orig_items = list(good.kernel.default_entrypoint.linearization)
    barrier_indices = [
        i for i, item in enumerate(orig_items) if isinstance(item, Barrier)
    ]
    assert len(barrier_indices) == 2

    real_linearize = cooperative._linearized
    for drop_idx in barrier_indices:
        for replacement in ([], [replace(orig_items[drop_idx], mem_kind="global")]):
            def tampered(knl, _idx=drop_idx, _rep=replacement):
                unit = real_linearize(knl)
                entry = unit.default_entrypoint
                items = list(entry.linearization)
                b_positions = [
                    i for i, it in enumerate(items) if isinstance(it, Barrier)
                ]
                pos = b_positions[barrier_indices.index(_idx)]
                new_order = tuple(items[:pos] + _rep + items[pos + 1 :])
                return unit.with_kernel(entry.copy(linearization=new_order))

            monkeypatch.setattr(cooperative, "_linearized", tampered)
            with pytest.raises(UnsupportedStoragePlan, match="local memory fence"):
                _bind_exchange(good, ("t1", "t2"))


def test_divergent_barrier_inside_narrowed_local_loop_rejected(monkeypatch):
    """A barrier nested inside a loop with narrowed local lanes (4 < 6) is rejected."""
    prog = tensor_contract_2d.specialize(T=np.float64, p=6, q=4)
    good = Schedule(prog, target="opencl").fuse_stages(
        (prog.ax0_2d.b, prog.ax1_2d.b),
        shared=(prog.t1,),
        memory="local",
        group_axis=0,
    )
    # Move barrier INSIDE ax0's loop i (domain has j with extent 4 < wg_size 6).
    real_linearize = cooperative._linearized

    def move_barrier_inside_narrow_loop(knl):
        unit = real_linearize(knl)
        entry = unit.default_entrypoint
        items = list(entry.linearization)
        b_idx = next(i for i, it in enumerate(items) if isinstance(it, Barrier))
        bar = items.pop(b_idx)
        # Insert barrier before LeaveLoop of ax0's loop (guarded by lid(0) < 4).
        first_leave = next(i for i, it in enumerate(items) if isinstance(it, LeaveLoop))
        items.insert(first_leave, bar)
        return unit.with_kernel(entry.copy(linearization=tuple(items)))

    monkeypatch.setattr(cooperative, "_linearized", move_barrier_inside_narrow_loop)
    with pytest.raises(UnsupportedStoragePlan, match="all work items active"):
        _bind_exchange(good, ("t1",))


def test_divergent_barrier_inside_local_loop_rejected(monkeypatch):
    """A barrier syntactically nested inside a local iname loop is rejected."""
    prog = tensor_contract_2d.specialize(T=np.float64, p=4, q=4)
    good = Schedule(prog, target="opencl").fuse_stages(
        (prog.ax0_2d.b, prog.ax1_2d.b),
        shared=(prog.t1,),
        memory="local",
        group_axis=0,
    )
    real_linearize = cooperative._linearized
    entry0 = good.kernel.default_entrypoint
    local_iname = next(
        iname
        for iname in entry0.all_inames()
        if any(
            getattr(t, "axis", None) == 0 and "Local" in type(t).__name__
            for t in entry0.iname_tags(iname)
        )
    )

    def wrap_barrier_in_local_loop(knl):
        unit = real_linearize(knl)
        entry = unit.default_entrypoint
        items = list(entry.linearization)
        b_idx = next(i for i, it in enumerate(items) if isinstance(it, Barrier))
        bar = items[b_idx]
        new_order = tuple(
            items[:b_idx]
            + [EnterLoop(local_iname), bar, LeaveLoop(local_iname)]
            + items[b_idx + 1 :]
        )
        return unit.with_kernel(entry.copy(linearization=new_order))

    monkeypatch.setattr(cooperative, "_linearized", wrap_barrier_in_local_loop)
    with pytest.raises(UnsupportedStoragePlan, match="outside local loop"):
        _bind_exchange(good, ("t1",))


def test_intra_statement_write_race_still_refused():
    """Intra-statement cross-lane race on a __local scratchpad is refused by isl."""

    @kernel
    def race_fill(x: Arr[Fin[nb], Fin[8], Real], buf: Arr[Fin[nb], Fin[8], Real]):  # noqa: F821
        for b, j in buf.dom:
            buf[b, j] = x[b, j] + (buf[b, j - 1] if j > 0 else 0.0)

    @kernel
    def race_read(buf: Arr[Fin[nb], Fin[8], Real], y: Arr[Fin[nb], Fin[8], Real]):  # noqa: F821
        for b, j in y.dom:
            y[b, j] = buf[b, 7 - j]

    @program
    def racy(x, y):
        buf = Arr.zeros_like(x)
        race_fill(x, buf)
        race_read(buf, y)

    staged = (
        Schedule(racy, target="opencl")
        .fuse(racy.race_fill.b, racy.race_read.b)
        .contract(racy.buf, lambda b, j: j, memory="local")
    )
    with pytest.raises(IllegalCast):
        staged.tag({racy.race_fill.j: "l.0", racy.race_read.j: "l.0"})


def test_group_exchange_and_c_target_local_refused():
    """Groups cannot exchange via __local; C rejects memory='local' / local_size."""
    prog = tensor_contract_2d.specialize(T=np.float64, p=4, q=4)
    staged = (
        Schedule(prog, target="opencl")
        .fuse(prog.ax0_2d.b, prog.ax1_2d.b)
        .contract(prog.t1, memory="local")
    )
    with pytest.raises(IllegalCast):
        staged.on_groups(prog.ax0_2d.j, prog.ax1_2d.j)

    with pytest.raises(UnsupportedStoragePlan, match="requires OpenCL"):
        Schedule(prog, target="c").fuse_stages(
            (prog.ax0_2d.b, prog.ax1_2d.b), shared=(prog.t1,), memory="local"
        )
    with pytest.raises(UnsupportedStoragePlan, match="local_size requires OpenCL"):
        Schedule(prog, target="c").fuse_stages(
            (prog.ax0_2d.b, prog.ax1_2d.b),
            shared=(prog.t1,),
            memory="private",
            local_size=4,
        )


def test_verify_order_rejects_missing_reuse_barrier():
    """Direct _verify_order test confirms reuse barrier inside sequential loops."""
    from loopy.schedule import CallKernel, ReturnFromKernel, RunInstruction

    items = [
        CallKernel("k"),
        EnterLoop("b"),
        RunInstruction("w"),
        Barrier(
            comment="",
            synchronization_kind="local",
            mem_kind="local",
            originating_insn_id=None,
        ),
        RunInstruction("r"),
        LeaveLoop("b"),
        ReturnFromKernel("k"),
    ]
    with pytest.raises(UnsupportedStoragePlan, match="local memory fence"):
        _verify_order(items, ["b"], "w", "r")


# }}}
