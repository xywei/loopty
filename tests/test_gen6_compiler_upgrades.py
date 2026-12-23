# ruff: noqa: F821
"""Tests for Gen-6 general-purpose compiler upgrades.

Covers:
1. Cooperative local reductions & lane-0 global commits under strided
   ``split_reduce`` loops (warp-coalesced 2-kernel Split-K FlashDecoding).
2. Parametric-offset constant-width ``unr`` zero-basing, independent-param
   detachment on reorder, and per-work-item ``PRIVATE`` axis shrinking
   (coalesced 2D per-thread register-tiled GPU FlashAttention-2).
3. Host C ``#pragma omp simd reduction(+:...)`` (with exactness gating) and
   ``expand_reduction`` on ``init_expr + reduce_sum(...)`` + window contraction
   for fused L1-contracted SIMD dense & sliding-window CPU attention.
4. Portable OpenCL 1.2+ Core ``np.float16`` storage via ``vload_half`` /
   ``vstore_half_rte`` guarded by ``#ifdef cl_khr_fp16``.
"""

from __future__ import annotations

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    IllegalCast,
    Real,
    Schedule,
    Scratch,
    Where,
    kernel,
    launch_plan,
    reduce_sum,
    running_max,
)
from loopty.backends.executor import emit_code
from loopty.math import exp
from loopty.perf.tools import inspect
from loopty.stdlib.identities import exp_as_exp2

GROUP = 2
WINDOW = 6


@kernel
def _dense_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    sink: Arr[Fin[GROUP * nkv], np.float32],
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], np.float32],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def _window_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    sink: Arr[Fin[GROUP * nkv], np.float32],
    scale: np.float32,
    s: Scratch[
        Where[
            b : Fin[nb],
            h : Fin[GROUP * nkv],
            i : Fin[n],
            j : Fin[n],
            i - WINDOW < j,
            j <= i,
        ],
        np.float32,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def _decode_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
    sink: Arr[Fin[GROUP * nkv], np.float32],
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[nk], np.float32],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def _dense_fp16(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float16],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float16],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float16],
    sink: Arr[Fin[GROUP * nkv], np.float32],
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], np.float32],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float16],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def _exact_dot(
    a: Arr[Fin[m], Fin[k], Real.exact],
    b: Arr[Fin[m], Fin[k], Real.exact],
    out: Arr[Fin[m], Real.exact],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] * b[i, j] for j in a.dom[i])


def _opencl_queue():
    try:
        import pyopencl as cl
    except ImportError:
        pytest.skip("pyopencl not installed")
    try:
        platforms = cl.get_platforms()
    except cl.LogicError:
        pytest.skip("no OpenCL platforms available")
    devices = [dev for plat in platforms for dev in plat.get_devices()]
    if not devices:
        pytest.skip("no OpenCL devices available")
    return cl.CommandQueue(cl.Context([devices[0]]))


def _ref_attn(q, k, v, sink, scale, *, window: int | None = None) -> np.ndarray:
    q64, k64, v64 = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    s64 = np.asarray(sink, dtype=np.float64)
    k64 = np.repeat(k64, GROUP, axis=1)
    v64 = np.repeat(v64, GROUP, axis=1)
    nq, nk = q64.shape[2], k64.shape[2]
    ii, jj = np.indices((nq, nk))
    if window is not None:
        mask = (jj <= ii) & (ii - window < jj)
    else:
        mask = np.ones((nq, nk), dtype=bool)
    sc = np.where(mask, float(scale) * np.einsum("bhie,bhje->bhij", q64, k64), -np.inf)
    top = np.maximum(sc.max(axis=-1), s64[None, :, None])
    w = np.exp(sc - top[..., None])
    tot = np.exp(s64[None, :, None] - top) + w.sum(axis=-1)
    return np.einsum("bhij,bhje->bhie", w, v64) / tot[..., None]


# {{{ Upgrade 1: Warp-coalesced Split-K FlashDecoding


def test_warp_coalesced_splitk_flashdecoding():
    """Warp-coalesced Split-K has 0 REFUTED, 0 strided R/W, and OpenCL parity."""
    B_c, parts, head_dim = 4, 4, 8
    sr = (
        Schedule(_decode_attn, target="opencl")
        .split(_decode_attn.o.j, B_c)
        .running(_decode_attn.o.j.outer, keep=("O", "l"))
        .offset(
            _decode_attn.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
        .split_reduce(_decode_attn.o.j.outer, parts=parts)
    )

    built: list[Schedule] = []

    def sched_stage1(ps: Schedule) -> Schedule:
        s1 = (
            ps.assume(_decode_attn.d == head_dim)
            .fuse(_decode_attn.s.i, ps.m_part.i)
            .split(_decode_attn.s.j, B_c)
            .split(_decode_attn.s.j.outer, parts)
            .interchange(_decode_attn.s.j.outer.inner, _decode_attn.s.j.outer.outer)
            .fuse(_decode_attn.s.j.outer.inner, ps.m_part.p)
            .fuse(_decode_attn.s.j.outer.outer, ps.m_part.q)
            .contract(_decode_attn.s, lambda b, h, i, j: j % B_c, memory="local")
            .contract(ps.P, lambda b, h, i, j: j % B_c, memory="private")
            .contract(ps.alpha, memory="private")
            .contract(ps.m, memory="private")
            .contract(ps.l, memory="private")
            .contract(ps.O, memory="private")
            .parallel_reduce(_decode_attn.s.e, axis=0, width=head_dim)
            .tag(
                {
                    ps.m_part.p: "g.0",
                    ps.m_part.h: "g.1",
                    ps.m_part.b: "g.2",
                    ps.O_part.e: "l.0",
                }
            )
        )
        built.append(s1)
        return s1

    def sched_stage2(ps: Schedule) -> Schedule:
        s2 = (
            ps.assume(_decode_attn.d == head_dim)
            .contract(ps.m_merge, memory="private")
            .tag({ps.o.h: "g.0", ps.o.b: "g.1", ps.o.e: "l.0"})
            .realize(ps.o, exactness="approx")
        )
        built.append(s2)
        return s2

    plan = launch_plan(sr, schedules=(sched_stage1, sched_stage2))
    assert len(plan.launches) == 2

    s1, s2 = built
    assert s1.buildable[0], s1.buildable[1]
    assert s2.buildable[0], s2.buildable[1]
    assert sum(1 for f in s1.facts() if f.status.value == "refuted") == 0
    assert sum(1 for f in s2.facts() if f.status.value == "refuted") == 0
    barrier_facts = [f for f in s1.facts() if f.kind == "local-barriers"]
    assert barrier_facts and all(f.status.value == "decided" for f in barrier_facts)

    r1, r2 = inspect(s1), inspect(s2)
    assert r1.cost_model is not None and r2.cost_model is not None
    assert r1.cost_model.wg_size == head_dim
    assert r2.cost_model.wg_size == head_dim
    assert r1.cost_model.strided_global_reads == 0
    assert r1.cost_model.strided_global_writes == 0
    assert r2.cost_model.strided_global_reads == 0
    assert r2.cost_model.strided_global_writes == 0

    queue = _opencl_queue()
    import pyopencl.array as cl_array

    rng = np.random.default_rng(11)
    nb, nkv, nq, nk = 1, 2, 1, 32
    nh = GROUP * nkv
    q = rng.normal(size=(nb, nh, nq, head_dim)).astype(np.float32) * 0.25
    k = rng.normal(size=(nb, nkv, nk, head_dim)).astype(np.float32) * 0.25
    v = rng.normal(size=(nb, nkv, nk, head_dim)).astype(np.float32) * 0.25
    sink = rng.normal(size=(nh,)).astype(np.float32) * 0.25
    scale = np.float32(1.0 / np.sqrt(head_dim))
    ref = _ref_attn(q, k, v, sink, scale)

    o_dev = cl_array.zeros(queue, (nb, nh, nq, head_dim), np.float32)
    plan.compiled(queue)(
        q=cl_array.to_device(queue, q),
        k=cl_array.to_device(queue, k),
        v=cl_array.to_device(queue, v),
        sink=cl_array.to_device(queue, sink),
        scale=scale,
        o=o_dev,
    )
    err = float(np.max(np.abs(o_dev.get() - ref)))
    assert err < 1e-5, f"Split-K OpenCL error {err}"


# }}}


# {{{ Upgrade 2: Parametric-offset unroll + 2D register tiling & private shrinking


def test_gpu_fa2_unroll_and_2d_register_tiling():
    """2D register-tiled FA2 with unroll shrinks private memory and matches FP64."""
    B_r, B_c, head_dim, R_r, R_d = 8, 8, 8, 2, 2
    wg_x, wg_y = head_dim // R_d, B_r // R_r
    base = (
        Schedule(_dense_attn, target="opencl")
        .split(_dense_attn.o.j, B_c)
        .running(_dense_attn.o.j.outer, keep=("O", "l"))
        .offset(
            _dense_attn.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    s1 = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(_dense_attn.n % B_r == 0)
        .assume(_dense_attn.n % B_c == 0)
        .assume(_dense_attn.d == head_dim)
        .fuse(_dense_attn.s.i, _dense_attn.o.i)
        .split(_dense_attn.s.j, B_c)
        .fuse(_dense_attn.s.j.outer, _dense_attn.o.j.outer)
        .split(_dense_attn.o.i, B_r)
        .interchange(_dense_attn.o.j.outer, _dense_attn.o.i.inner)
        .split(base.P.j, B_c)
        .cache_local(_dense_attn.k, at=_dense_attn.o.j.outer, name="k_loc", pad=(0, 1))
        .cache_local(_dense_attn.v, at=_dense_attn.o.j.outer, name="v_loc", pad=(0, 1))
    )
    s1 = (
        s1.split(_dense_attn.o.i.inner, R_r)
        .interchange(_dense_attn.o.j.outer, _dense_attn.o.i.inner.inner)
        .split(_dense_attn.o.e, wg_x)
        .split(_dense_attn.s.j.inner, wg_x)
        .split(base.P.j.inner, wg_x)
        .split(s1.k_loc.j, wg_y)
        .split(s1.k_loc.e, wg_x)
        .split(s1.v_loc.j, wg_y)
        .split(s1.v_loc.e, wg_x)
    )
    sc = (
        s1.contract(
            _dense_attn.s,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .contract(
            base.P,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .alias_scratchpads(_dense_attn.s, base.P)
        .contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
        .tag(
            {
                _dense_attn.o.b: "g.2",
                _dense_attn.o.h: "g.1",
                _dense_attn.o.i.outer: "g.0",
                _dense_attn.o.i.inner.outer: "l.1",
                _dense_attn.o.e.inner: "l.0",
                _dense_attn.o.e.outer: "unr",
                _dense_attn.s.j.inner.inner: "l.0",
                _dense_attn.s.j.inner.outer: "unr",
                base.P.j.inner.inner: "l.0",
                base.P.j.inner.outer: "unr",
                s1.k_loc.j.inner: "l.1",
                s1.k_loc.e.inner: "l.0",
                s1.v_loc.j.inner: "l.1",
                s1.v_loc.e.inner: "l.0",
                _dense_attn.o.j.inner: "unr",
            }
        )
        .realize(_dense_attn.o, exactness="approx")
    )
    assert sc.buildable[0], sc.buildable[1]
    assert sum(1 for f in sc.facts() if f.status.value == "refuted") == 0
    barrier_facts = [f for f in sc.facts() if f.kind == "local-barriers"]
    assert barrier_facts and all(f.status.value == "decided" for f in barrier_facts)

    rep = inspect(sc)
    assert rep.cost_model is not None
    assert rep.cost_model.wg_size == wg_x * wg_y
    assert rep.cost_model.strided_global_reads == 0
    assert rep.cost_model.strided_global_writes == 0
    # Unshrunk O_window alone would be 2 * B_r * d * 4 = 512 B; shrunk is <= 96 B.
    assert rep.private_mem_bytes <= 96

    queue = _opencl_queue()
    import pyopencl.array as cl_array

    rng = np.random.default_rng(17)
    nb, nkv, n = 1, 2, 16
    nh = GROUP * nkv
    q = rng.normal(size=(nb, nh, n, head_dim)).astype(np.float32) * 0.25
    k = rng.normal(size=(nb, nkv, n, head_dim)).astype(np.float32) * 0.25
    v = rng.normal(size=(nb, nkv, n, head_dim)).astype(np.float32) * 0.25
    sink = rng.normal(size=(nh,)).astype(np.float32) * 0.25
    scale = np.float32(1.0 / np.sqrt(head_dim))
    ref = _ref_attn(q, k, v, sink, scale)

    o_dev = cl_array.zeros(queue, (nb, nh, n, head_dim), np.float32)
    sc.compiled(queue)(
        q=cl_array.to_device(queue, q),
        k=cl_array.to_device(queue, k),
        v=cl_array.to_device(queue, v),
        sink=cl_array.to_device(queue, sink),
        scale=scale,
        o=o_dev,
    )
    err = float(np.max(np.abs(o_dev.get() - ref)))
    assert err < 1e-5, f"2D regtile FA2 OpenCL error {err}"


# }}}


# {{{ Upgrade 3: CPU C OpenMP SIMD reductions + expand_reduction with init_expr


def test_cpu_simd_reduction_exactness_gate():
    """simd() on an exact FP reduction is refused with IllegalCast."""
    with pytest.raises(IllegalCast):
        Schedule(_exact_dot, target="c").simd(_exact_dot.out.j)


@pytest.mark.parametrize("is_window", [False, True])
def test_cpu_expand_reduction_and_full_simd(is_window: bool):
    """Fused L1 expand_reduction + 4x OpenMP SIMD works on dense and sliding_window."""
    att = _window_attn if is_window else _dense_attn
    B_c = 4
    st = (
        Schedule(att, target="c")
        .split(att.o.j, B_c)
        .running(att.o.j.outer, keep=("O", "l"))
        .offset(
            att.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    st = st.expand_reduction(st.O, over=att.o.e)
    st = (
        st.fuse(att.s.i, att.o.i)
        .split(att.s.j, B_c)
        .fuse(att.s.j.outer, att.o.j.outer)
        .split(st.P.j, B_c)
        .contract(att.s, lambda b, h, i, j: (h, j % B_c))
        .contract(st.P, lambda b, h, i, j: (h, j % B_c))
        .contract(st.alpha, lambda b, h, i, t: h)
        .contract(st.m, lambda b, h, i, t: (h, t % 2))
        .contract(st.l, lambda b, h, i, t: (h, t % 2))
        .contract(st.O, lambda b, h, i, t, e: (h, t % 2, e))
        .parallel(att.o.h)
        .simd(att.s.e)
        .simd(st.loops.e_acc)
        .simd(st.loops.e_zero)
        .simd(att.o.e)
        .with_host_isa()
    )
    assert st.buildable[0], st.buildable[1]
    assert sum(1 for f in st.facts() if f.status.value == "refuted") == 0

    code = emit_code(st)
    assert "#pragma omp parallel for" in code
    assert "#pragma omp simd reduction(+:" in code
    assert code.count("#pragma omp simd") >= 4

    rng = np.random.default_rng(23)
    nb, nkv, n, head_dim = 1, 2, 16, 16
    nh = GROUP * nkv
    q = rng.normal(size=(nb, nh, n, head_dim)).astype(np.float32) * 0.25
    k = rng.normal(size=(nb, nkv, n, head_dim)).astype(np.float32) * 0.25
    v = rng.normal(size=(nb, nkv, n, head_dim)).astype(np.float32) * 0.25
    sink = rng.normal(size=(nh,)).astype(np.float32) * 0.25
    scale = np.float32(1.0 / np.sqrt(head_dim))
    ref = _ref_attn(q, k, v, sink, scale, window=WINDOW if is_window else None)

    out = Arr.zeros((nb, nh, n, head_dim), np.float32)
    st.compiled()(
        q=Arr.from_numpy(q),
        k=Arr.from_numpy(k),
        v=Arr.from_numpy(v),
        sink=Arr.from_numpy(sink),
        scale=scale,
        o=out,
    )
    err = float(np.max(np.abs(out.numpy() - ref)))
    assert err < 1e-5, f"CPU SIMD error {err}"


# }}}


# {{{ Upgrade 4: Portable OpenCL Core FP16 via vload_half / vstore_half_rte


def test_opencl_portable_fp16_vload_vstore():
    """OpenCL FP16 emits portable Core vload_half/vstore_half_rte (no half casts)."""
    B_r, B_c, head_dim = 4, 4, 4
    base = (
        Schedule(_dense_fp16, target="opencl")
        .split(_dense_fp16.o.j, B_c)
        .running(_dense_fp16.o.j.outer, keep=("O", "l"))
        .offset(
            _dense_fp16.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    sc = (
        base.assume(_dense_fp16.n % B_r == 0)
        .assume(_dense_fp16.n % B_c == 0)
        .assume(_dense_fp16.d == head_dim)
        .fuse(_dense_fp16.s.i, _dense_fp16.o.i)
        .split(_dense_fp16.s.j, B_c)
        .fuse(_dense_fp16.s.j.outer, _dense_fp16.o.j.outer)
        .split(_dense_fp16.o.i, B_r)
        .interchange(_dense_fp16.o.j.outer, _dense_fp16.o.i.inner)
        .split(base.P.j, B_c)
        .contract(
            _dense_fp16.s, lambda b, h, i, j: (i % B_r, j % B_c), memory="local"
        )
        .contract(base.P, lambda b, h, i, j: (i % B_r, j % B_c), memory="local")
        .contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
        .tag(
            {
                _dense_fp16.o.b: "g.2",
                _dense_fp16.o.h: "g.1",
                _dense_fp16.o.i.outer: "g.0",
                _dense_fp16.o.i.inner: "l.1",
                _dense_fp16.s.j.inner: "l.0",
                base.P.j.inner: "l.0",
                _dense_fp16.o.e: "l.0",
            }
        )
    )
    assert sc.buildable[0], sc.buildable[1]
    code = emit_code(sc)
    assert "#ifdef cl_khr_fp16" in code
    assert "vload_half(" in code
    assert "vstore_half_rte(" in code
    assert "(half)" not in code

    queue = _opencl_queue()
    import pyopencl.array as cl_array

    rng = np.random.default_rng(29)
    nb, nkv, n = 1, 2, 8
    nh = GROUP * nkv
    q = rng.normal(size=(nb, nh, n, head_dim)).astype(np.float16) * np.float16(0.25)
    k = rng.normal(size=(nb, nkv, n, head_dim)).astype(np.float16) * np.float16(0.25)
    v = rng.normal(size=(nb, nkv, n, head_dim)).astype(np.float16) * np.float16(0.25)
    sink = rng.normal(size=(nh,)).astype(np.float32) * 0.25
    scale = np.float32(1.0 / np.sqrt(head_dim))
    ref = _ref_attn(q, k, v, sink, scale)

    o_dev = cl_array.zeros(queue, (nb, nh, n, head_dim), np.float16)
    sc.compiled(queue)(
        q=cl_array.to_device(queue, q),
        k=cl_array.to_device(queue, k),
        v=cl_array.to_device(queue, v),
        sink=cl_array.to_device(queue, sink),
        scale=scale,
        o=o_dev,
    )
    err = float(np.max(np.abs(o_dev.get().astype(np.float64) - ref)))
    assert err < 2e-3, f"OpenCL FP16 error {err}"


# }}}
