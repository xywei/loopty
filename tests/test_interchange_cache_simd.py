"""Tests for PR-H (Feature 2): loop interchange across reductions,
expand_reduction, cache_local/cache_private, and portable unroll/vectorize.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Int, Nat, Real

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
    program,
    reduce_sum,
)
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.schedule.storage import UnsupportedStoragePlan

T = DType("T", default=Real, kind="inexact")


def _rand(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.complexfloating):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
            dtype
        )
    return rng.standard_normal(shape).astype(dtype)


# {{{ Kernels & programs


@kernel
def double_sum_approx(
    A: Arr[Fin[n], Fin[p], Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = reduce_sum(
            A[i, a, b] for a in A.dom[i] for b in A.dom[i, a]
        )


@kernel
def double_sum_reassoc(
    A: Arr[Fin[n], Fin[p], Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Real.reassoc],  # noqa: F821
):
    for i in out.dom:
        out[i] = reduce_sum(
            A[i, a, b] for a in A.dom[i] for b in A.dom[i, a]
        )


@kernel
def double_sum_exact(
    A: Arr[Fin[n], Fin[p], Fin[m], Real.exact],  # noqa: F821
    out: Arr[Fin[n], Real.exact],  # noqa: F821
):
    for i in out.dom:
        out[i] = reduce_sum(
            A[i, a, b] for a in A.dom[i] for b in A.dom[i, a]
        )


@kernel
def double_sum_int(
    A: Arr[Fin[n], Fin[p], Fin[m], Int],  # noqa: F821
    out: Arr[Fin[n], Int],  # noqa: F821
):
    for i in out.dom:
        out[i] = reduce_sum(
            A[i, a, b] for a in A.dom[i] for b in A.dom[i, a]
        )


@kernel
def list1_csr_countfree(
    sbox: Arr[Fin[nt], Ragged["csr"], Fin[ns]],  # noqa: F821, UP037
    cid: Arr[Fin[nt], Ragged["csr"], Fin[nc]],  # noqa: F821, UP037
    src: Arr[Fin[ns], Fin[nd], T],  # noqa: F821
    M: Arr[Fin[nc], Fin[nd], Fin[nh], T],  # noqa: F821
    u_H: Arr[Fin[nt], Fin[nh], T],  # noqa: F821
    s: Real,
):
    """Volumential-style compressed List 1 CSR kernel: ONE kernel for GPU and CPU."""
    for ti, h in u_H.dom:
        u_H[ti, h] = reduce_sum(
            s * src[sbox[ti, p], m] * M[cid[ti, p], m, h]
            for p in sbox.dom[ti]
            for m in src.dom[0]
        )


@kernel
def list1_csr_cnt(
    cnt: Arr[Fin[nt], Nat],  # noqa: F821
    sbox: Arr[Fin[nt], Fin[cnt], Fin[ns]],  # noqa: F821
    cid: Arr[Fin[nt], Fin[cnt], Fin[nc]],  # noqa: F821
    src: Arr[Fin[ns], Fin[nd], Real],  # noqa: F821
    M: Arr[Fin[nc], Fin[nd], Fin[nh], Real],  # noqa: F821
    u_H: Arr[Fin[nt], Fin[nh], Real],  # noqa: F821
    s: Real,
):
    for ti, h in u_H.dom:
        u_H[ti, h] = reduce_sum(
            s * src[sbox[ti, p], m] * M[cid[ti, p], m, h]
            for p in sbox.dom[ti]
            for m in src.dom[0]
        )


@kernel
def list1_csr_accum(
    cnt: Arr[Fin[nt], Nat],  # noqa: F821
    sbox: Arr[Fin[nt], Fin[cnt], Fin[ns]],  # noqa: F821
    cid: Arr[Fin[nt], Fin[cnt], Fin[nc]],  # noqa: F821
    src: Arr[Fin[ns], Fin[nd], Real],  # noqa: F821
    M: Arr[Fin[nc], Fin[nd], Fin[nh], Real],  # noqa: F821
    u_H: Arr[Fin[nt], Fin[nh], Real],  # noqa: F821
    s: Real,
):
    for ti, h in u_H.dom:
        u_H[ti, h] += reduce_sum(
            s * src[sbox[ti, p], m] * M[cid[ti, p], m, h]
            for p in sbox.dom[ti]
            for m in src.dom[0]
        )


@kernel
def list1_csr_exact(
    cnt: Arr[Fin[nt], Nat],  # noqa: F821
    sbox: Arr[Fin[nt], Fin[cnt], Fin[ns]],  # noqa: F821
    cid: Arr[Fin[nt], Fin[cnt], Fin[nc]],  # noqa: F821
    src: Arr[Fin[ns], Fin[nd], Real.exact],  # noqa: F821
    M: Arr[Fin[nc], Fin[nd], Fin[nh], Real.exact],  # noqa: F821
    u_H: Arr[Fin[nt], Fin[nh], Real.exact],  # noqa: F821
    s: Real.exact,
):
    for ti, h in u_H.dom:
        u_H[ti, h] = reduce_sum(
            s * src[sbox[ti, p], m] * M[cid[ti, p], m, h]
            for p in sbox.dom[ti]
            for m in src.dom[0]
        )


@kernel
def list1_csr_accum_exact(
    cnt: Arr[Fin[nt], Nat],  # noqa: F821
    sbox: Arr[Fin[nt], Fin[cnt], Fin[ns]],  # noqa: F821
    cid: Arr[Fin[nt], Fin[cnt], Fin[nc]],  # noqa: F821
    src: Arr[Fin[ns], Fin[nd], Real.exact],  # noqa: F821
    M: Arr[Fin[nc], Fin[nd], Fin[nh], Real.exact],  # noqa: F821
    u_H: Arr[Fin[nt], Fin[nh], Real.exact],  # noqa: F821
    s: Real.exact,
):
    for ti, h in u_H.dom:
        u_H[ti, h] += reduce_sum(
            s * src[sbox[ti, p], m] * M[cid[ti, p], m, h]
            for p in sbox.dom[ti]
            for m in src.dom[0]
        )


@kernel
def apply_mat_const(
    M: Arr[Fin[p], Fin[q], T],  # noqa: F821
    u: Arr[Fin[nb], Fin[q], Fin[q], T],  # noqa: F821
    out: Arr[Fin[nb], Fin[p], Fin[q], T],  # noqa: F821
    *,
    p: Const[int] = 4,
    q: Const[int] = 4,
):
    for b, i, j in out.dom:
        out[b, i, j] = reduce_sum(M[i, r] * u[b, r, j] for r in M.dom[0])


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
def contract_2d(A0, A1, u, out, *, p: Const[int] = 4, q: Const[int] = 4):
    t1 = Arr.zeros((u.dom.size, p, q), dtype=T)
    ax0_2d(A0, u, t1, p=p, q=q)
    ax1_2d(A1, t1, out, p=p, q=q)


@kernel
def row_scale(
    A: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    B: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in B.dom:
        B[i, j] = 2.0 * A[i, j] + 1.0


@kernel
def row_scale_const(
    A: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    B: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    *,
    n: Const[int] = 8,
):
    for i, j in B.dom:
        B[i, j] = 2.0 * A[i, j] + 1.0


def _make_list1_data(
    dtype,
    nt: int = 7,
    ns: int = 9,
    nc: int = 5,
    nd: int = 6,
    nh: int = 12,
    seed: int = 17,
):
    rng = np.random.default_rng(seed)
    counts = np.array([0, 3, 1, 4, 2, 0, 5][:nt], dtype=np.int64)
    offsets = np.zeros(nt + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    nnz = int(offsets[-1])
    sbox_vals = rng.integers(0, ns, size=nnz, dtype=np.int64)
    cid_vals = rng.integers(0, nc, size=nnz, dtype=np.int64)
    src = _rand(rng, (ns, nd), dtype)
    M = _rand(rng, (nc, nd, nh), dtype)
    s = 0.75

    # Reference computation
    ref = np.zeros((nt, nh), dtype=dtype)
    for ti in range(nt):
        for p in range(offsets[ti], offsets[ti + 1]):
            ref[ti] += s * (src[sbox_vals[p]] @ M[cid_vals[p]])
    return {
        "counts": counts,
        "offsets": offsets,
        "sbox_vals": sbox_vals,
        "cid_vals": cid_vals,
        "src": src,
        "M": M,
        "s": s,
        "ref": ref,
    }


# }}}


# {{{ Part 1: Schedule.reorder + reduction-binder reordering


def test_reorder_alias_statement_loops() -> None:
    s1 = Schedule(row_scale, target="c").interchange(row_scale.j, row_scale.i)
    s2 = Schedule(row_scale, target="c").reorder(row_scale.j, row_scale.i)
    assert s2.order == ("j", "i") == s1.order
    assert s2.history == ("reorder(row_scale.j, row_scale.i)",)
    # Replay preserves order and code.
    assert emit_code(Schedule(s2)) == emit_code(s2)
    A = np.arange(12.0).reshape(3, 4)
    out = LoopyExecutor().run(s2, A=A, B=np.zeros_like(A))["B"]
    np.testing.assert_array_equal(out, 2.0 * A + 1.0)


@pytest.mark.parametrize("kern", [double_sum_approx, double_sum_reassoc])
def test_reorder_reduction_binders_inexact_allowed(kern) -> None:
    sched = Schedule(kern, target="c").reorder(kern.b, kern.a)
    assert sched.reassociated == frozenset({"out"})
    assert ("b", "a") in sched.kernel.default_entrypoint.loop_priority
    exactness = [f for f in sched.facts() if f.kind == "exactness"]
    assert exactness and exactness[-1].status is Status.DECIDED
    assert sched.buildable == (True, "")
    # Replay preserves priority and reassociation.
    replayed = Schedule(sched)
    assert replayed.reassociated == frozenset({"out"})
    assert ("b", "a") in replayed.kernel.default_entrypoint.loop_priority

    rng = np.random.default_rng(5)
    A = rng.standard_normal((4, 3, 5))
    out = LoopyExecutor().run(sched, A=A, out=np.zeros(4))["out"]
    np.testing.assert_allclose(out, A.sum(axis=(1, 2)), rtol=1e-13, atol=1e-13)


def test_reorder_reduction_binders_exact_float_refused() -> None:
    with pytest.raises(IllegalCast) as caught:
        Schedule(double_sum_exact, target="c").reorder(
            double_sum_exact.b, double_sum_exact.a
        )
    assert caught.value.fact.kind == "exactness"
    assert caught.value.fact.status is Status.REFUTED
    assert "reassociates an exact reduction" in str(caught.value)


def test_reorder_reduction_binders_int_exact_allowed() -> None:
    sched = Schedule(double_sum_int, target="c").reorder(
        double_sum_int.b, double_sum_int.a
    )
    assert sched.reassociated == frozenset()
    assert ("b", "a") in sched.kernel.default_entrypoint.loop_priority
    assert sched.buildable == (True, "")
    A = np.arange(60, dtype=np.int64).reshape(3, 4, 5) - 20
    out = LoopyExecutor().run(sched, A=A, out=np.zeros(3, dtype=np.int64))["out"]
    np.testing.assert_array_equal(out, A.sum(axis=(1, 2)))


# }}}


# {{{ Part 2: expand_reduction & interchange(..., accumulate=True)


@pytest.mark.parametrize("np_dtype", [np.float64, np.complex128])
def test_list1_csr_one_kernel_gpu_and_cpu_simd(np_dtype) -> None:
    """Hero test: ONE ragged CSR List 1 kernel for CPU SIMD and GPU OpenCL."""
    kern = list1_csr_countfree.specialize(T=np_dtype)
    data = _make_list1_data(np_dtype)
    sbox_rows = Rows(
        data["sbox_vals"].astype(np.int32), offsets=data["offsets"]
    )
    cid_rows = Rows(
        data["cid_vals"].astype(np.int32), offsets=data["offsets"]
    )

    # Native reference check (native takes Arr.ragged; compiled takes Rows)
    u_native = np.zeros_like(data["ref"])
    kern(
        sbox=Arr.ragged(data["counts"], values=data["sbox_vals"], dtype=np.int64),
        cid=Arr.ragged(data["counts"], values=data["cid_vals"], dtype=np.int64),
        src=data["src"],
        M=data["M"],
        u_H=u_native,
        s=data["s"],
    )
    np.testing.assert_allclose(u_native, data["ref"], rtol=1e-12, atol=1e-12)

    # 1. CPU SIMD via expand_reduction -> ti -> p -> m -> h + parallel + vectorize
    cpu_exp = (
        Schedule(kern, target="c")
        .expand_reduction(kern.u_H)
        .parallel(kern.ti)
        .vectorize(kern.h)
    )
    assert cpu_exp.order == ("ti", "h_zero", "p", "m", "h")
    assert cpu_exp.reassociated == frozenset()
    assert cpu_exp.buildable == (True, "")
    code_exp = emit_code(cpu_exp)
    assert "#pragma omp parallel for" in code_exp
    assert "#pragma omp simd" in code_exp
    # Replay matches identically
    assert emit_code(Schedule(cpu_exp)) == code_exp

    u_c_exp = np.full_like(data["ref"], np.nan)
    cpu_exp.compiled()(
        sbox=sbox_rows,
        cid=cid_rows,
        src=data["src"],
        M=data["M"],
        u_H=u_c_exp,
        s=data["s"],
    )
    np.testing.assert_allclose(u_c_exp, data["ref"], rtol=1e-12, atol=1e-12)

    # 2. CPU SIMD via interchange(p, m, h, accumulate=True)
    cpu_int = (
        Schedule(kern, target="c")
        .interchange(kern.p, kern.m, kern.h, accumulate=True)
        .parallel(kern.ti)
        .vectorize(kern.h)
    )
    assert cpu_int.order == ("ti", "h_zero", "p", "m", "h")
    assert cpu_int.buildable == (True, "")
    u_c_int = np.full_like(data["ref"], np.nan)
    cpu_int.compiled()(
        sbox=sbox_rows,
        cid=cid_rows,
        src=data["src"],
        M=data["M"],
        u_H=u_c_int,
        s=data["s"],
    )
    np.testing.assert_allclose(u_c_int, data["ref"], rtol=1e-12, atol=1e-12)

    # 3. GPU OpenCL: SAME @kernel, direct on_groups(ti) + on_items(h)
    ca = pytest.importorskip("pyopencl.array")
    import pyopencl as cl

    gpu_sched = (
        Schedule(kern, target="opencl").on_groups(kern.ti).on_items(kern.h)
    )
    assert gpu_sched.buildable == (True, "")
    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    u_gpu = ca.empty(queue, data["ref"].shape, dtype=np_dtype)
    gpu_sched.compiled(queue)(
        sbox=Rows(
            ca.to_device(queue, data["sbox_vals"].astype(np.int32)),
            offsets=ca.to_device(queue, data["offsets"]),
        ),
        cid=Rows(
            ca.to_device(queue, data["cid_vals"].astype(np.int32)),
            offsets=ca.to_device(queue, data["offsets"]),
        ),
        src=ca.to_device(queue, data["src"]),
        M=ca.to_device(queue, data["M"]),
        u_H=u_gpu,
        s=data["s"],
    )
    np.testing.assert_allclose(u_gpu.get(), data["ref"], rtol=1e-12, atol=1e-12)


def test_expand_reduction_explicit_cnt_and_accumulate_stmt() -> None:
    data = _make_list1_data(np.float64, seed=23)
    sbox = Arr.ragged(data["counts"], values=data["sbox_vals"], dtype=np.int64)
    cid = Arr.ragged(data["counts"], values=data["cid_vals"], dtype=np.int64)

    # 1. Explicit Fin[cnt] with '='
    sched_eq = (
        Schedule(list1_csr_cnt, target="c")
        .expand_reduction(list1_csr_cnt.u_H)
        .parallel(list1_csr_cnt.ti)
        .vectorize(list1_csr_cnt.h)
    )
    assert len(sched_eq.term.stmts) == 2
    out_eq = LoopyExecutor().run(
        sched_eq,
        cnt=data["counts"],
        sbox=sbox,
        cid=cid,
        src=data["src"],
        M=data["M"],
        u_H=np.full_like(data["ref"], 999.0),
        s=data["s"],
    )["u_H"]
    np.testing.assert_allclose(out_eq, data["ref"], rtol=1e-12, atol=1e-12)

    # 2. Explicit Fin[cnt] with '+=' omits zeroing statement and preserves initial u_H!
    sched_acc = (
        Schedule(list1_csr_accum, target="c")
        .expand_reduction(list1_csr_accum.u_H)
        .parallel(list1_csr_accum.ti)
        .vectorize(list1_csr_accum.h)
    )
    assert len(sched_acc.term.stmts) == 1
    assert sched_acc.reassociated == frozenset({"u_H"})
    init = np.arange(data["ref"].size, dtype=np.float64).reshape(data["ref"].shape)
    out_acc = LoopyExecutor().run(
        sched_acc,
        cnt=data["counts"],
        sbox=sbox,
        cid=cid,
        src=data["src"],
        M=data["M"],
        u_H=init.copy(),
        s=data["s"],
    )["u_H"]
    np.testing.assert_allclose(out_acc, init + data["ref"], rtol=1e-12, atol=1e-12)


def test_expand_reduction_exactness_and_safety_checks() -> None:
    data = _make_list1_data(np.float64, seed=31)
    sbox = Arr.ragged(data["counts"], values=data["sbox_vals"], dtype=np.int64)
    cid = Arr.ragged(data["counts"], values=data["cid_vals"], dtype=np.int64)

    # '=' with preserved (p, m) order on Real.exact: bit-for-bit identical!
    exact_sched = (
        Schedule(list1_csr_exact, target="c")
        .expand_reduction(list1_csr_exact.u_H)
        .parallel(list1_csr_exact.ti)
        .vectorize(list1_csr_exact.h)
    )
    assert exact_sched.reassociated == frozenset()
    native = {
        "cnt": Arr.from_numpy(data["counts"]),
        "sbox": sbox,
        "cid": cid,
        "src": Arr.from_numpy(data["src"]),
        "M": Arr.from_numpy(data["M"]),
        "u_H": Arr.zeros(data["ref"].shape),
        "s": data["s"],
    }
    list1_csr_exact(**native)
    out_exact = LoopyExecutor().run(
        exact_sched,
        cnt=data["counts"],
        sbox=sbox,
        cid=cid,
        src=data["src"],
        M=data["M"],
        u_H=np.zeros_like(data["ref"]),
        s=data["s"],
    )["u_H"]
    np.testing.assert_array_equal(out_exact, native["u_H"].numpy())

    # '+=' on Real.exact reassociates initial value with sum -> refused!
    with pytest.raises(IllegalCast) as caught:
        Schedule(list1_csr_accum_exact, target="c").expand_reduction(
            list1_csr_accum_exact.u_H
        )
    assert caught.value.fact.kind == "exactness"
    assert caught.value.fact.status is Status.REFUTED

    # Reordering binders (m, p) on Real.exact -> refused with exactness fact!
    with pytest.raises(IllegalCast) as caught2:
        Schedule(list1_csr_exact, target="c").expand_reduction(
            list1_csr_exact.u_H, over=(list1_csr_exact.m, list1_csr_exact.p)
        )
    assert caught2.value.fact.kind == "exactness"
    assert caught2.value.fact.status is Status.REFUTED

    # Trying to push ragged-bound dependency ti inside p -> refused with ValueError!
    with pytest.raises(ValueError, match="bounds depend on ti"):
        Schedule(list1_csr_cnt, target="c").expand_reduction(
            list1_csr_cnt.u_H, over=(list1_csr_cnt.ti, list1_csr_cnt.h)
        )

    # Partial expansion: over=p leaves reduce_sum(... for m) intact!
    partial = Schedule(list1_csr_cnt, target="c").expand_reduction(
        list1_csr_cnt.u_H, over=list1_csr_cnt.p
    )
    assert partial.order == ("ti", "h_zero", "p", "h")
    out_part = LoopyExecutor().run(
        partial,
        cnt=data["counts"],
        sbox=sbox,
        cid=cid,
        src=data["src"],
        M=data["M"],
        u_H=np.zeros_like(data["ref"]),
        s=data["s"],
    )["u_H"]
    np.testing.assert_allclose(out_part, data["ref"], rtol=1e-12, atol=1e-12)


def test_expand_reduction_refuses_self_reading_summand() -> None:
    @kernel
    def self_read(
        A: Arr[Fin[n], Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = reduce_sum(A[i, j] * y[j] for j in y.dom)

    with pytest.raises(ValueError, match="reads y"):
        Schedule(self_read, target="c").expand_reduction(self_read.y)


# }}}


# {{{ Part 3: cache_local and cache_private


@pytest.mark.parametrize(
    "np_dtype,cl_type",
    [(np.float64, "double"), (np.complex128, "cdouble_t")],
)
def test_cache_local_read_only_operator_matrix_and_chaining_opencl(
    np_dtype, cl_type
) -> None:
    """Cache small (p, q) matrix M (independent of b) and u slice into __local."""
    ca = pytest.importorskip("pyopencl.array")
    import pyopencl as cl

    kern = apply_mat_const.specialize(T=np_dtype, p=4, q=4)

    # 1. Cache M into __local inside work-group loop b
    staged_m = Schedule(kern, target="opencl").cache_local(
        kern.M, at=kern.b, name="M_loc"
    )
    mapped_m = (
        staged_m.on_groups(kern.b)
        .on_items(staged_m.M_loc.r, kern.j, axis=0)
        .on_items(staged_m.M_loc.i, kern.i, axis=1)
    )
    facts_m = mapped_m.facts()
    assert not any(f.status is Status.REFUTED for f in facts_m)
    assert any(
        f.kind == "local-barriers" and f.status is Status.DECIDED for f in facts_m
    )
    code_m = emit_code(mapped_m)
    assert f"__local {cl_type} " in code_m and "M_loc_window[16]" in code_m
    assert "barrier(CLK_LOCAL_MEM_FENCE)" in code_m
    assert emit_code(Schedule(mapped_m)) == code_m

    # 2. Chain cache_local(M) AND cache_local(u) in the same work-group!
    staged_both = (
        Schedule(kern, target="opencl")
        .cache_local(kern.M, at=kern.b, name="M_loc")
        .cache_local(kern.u, at=kern.b, name="u_loc")
    )
    mapped_both = (
        staged_both.on_groups(kern.b)
        .on_items(staged_both.M_loc.r, staged_both.u_loc.j, kern.j, axis=0)
        .on_items(staged_both.M_loc.i, staged_both.u_loc.r, kern.i, axis=1)
    )
    facts_both = mapped_both.facts()
    assert not any(f.status is Status.REFUTED for f in facts_both)
    assert any(
        f.kind == "local-barriers" and f.status is Status.DECIDED for f in facts_both
    )
    code_both = emit_code(mapped_both)
    assert f"__local {cl_type} " in code_both and "M_loc_window[16]" in code_both
    assert f"__local {cl_type} u_loc_window[16]" in code_both
    assert emit_code(Schedule(mapped_both)) == code_both

    # Execute both on PoCL OpenCL and verify numerical accuracy
    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    rng = np.random.default_rng(77)
    M = _rand(rng, (4, 4), np_dtype)
    u = _rand(rng, (6, 4, 4), np_dtype)
    expected = np.einsum("ir,brj->bij", M, u)

    for sched in (mapped_m, mapped_both):
        out = ca.empty(queue, (6, 4, 4), dtype=np_dtype)
        sched.compiled(queue)(
            M=ca.to_device(queue, M),
            u=ca.to_device(queue, u),
            out=out,
        )
        np.testing.assert_allclose(out.get(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("np_dtype", [np.float64, np.complex128])
def test_cache_local_and_private_on_intermediate_program_array(np_dtype) -> None:
    prog = contract_2d.specialize(T=np_dtype, p=4, q=4)
    rng = np.random.default_rng(91)
    A0 = _rand(rng, (4, 4), np_dtype)
    A1 = _rand(rng, (4, 4), np_dtype)
    u = _rand(rng, (5, 4, 4), np_dtype)
    expected = np.einsum("ir,js,brs->bij", A0, A1, u)

    # C target: cache_private on intermediate t1 (auto-fuses at loops!)
    c_sched = (
        Schedule(prog, target="c")
        .cache_private(prog.t1, at=(prog.ax0_2d.b, prog.ax1_2d.b))
        .parallel(prog.ax0_2d.b)
    )
    assert c_sched.windows["t1"].private
    assert c_sched.buildable == (True, "")
    out_c = np.empty((5, 4, 4), dtype=np_dtype)
    c_sched.compiled()(A0=A0, A1=A1, u=u, out=out_c)
    np.testing.assert_allclose(out_c, expected, rtol=1e-12, atol=1e-12)

    # OpenCL target: cache_local on intermediate t1
    ca = pytest.importorskip("pyopencl.array")
    import pyopencl as cl

    ocl_sched = (
        Schedule(prog, target="opencl")
        .cache_local(prog.t1, at=(prog.ax0_2d.b, prog.ax1_2d.b))
        .on_groups(prog.ax0_2d.b)
        .on_items(prog.ax0_2d.j, prog.ax1_2d.j, axis=0)
    )
    assert ocl_sched.windows["t1"].scratchpad
    assert any(
        f.kind == "local-barriers" and f.status is Status.DECIDED
        for f in ocl_sched.facts()
    )
    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    out_gpu = ca.empty(queue, (5, 4, 4), dtype=np_dtype)
    ocl_sched.compiled(queue)(
        A0=ca.to_device(queue, A0),
        A1=ca.to_device(queue, A1),
        u=ca.to_device(queue, u),
        out=out_gpu,
    )
    np.testing.assert_allclose(out_gpu.get(), expected, rtol=1e-12, atol=1e-12)


def test_cache_private_read_only_input_and_part_on_c() -> None:
    kern = apply_mat_const.specialize(T=np.float64, p=4, q=4)
    rng = np.random.default_rng(105)
    M = _rand(rng, (4, 4), np.float64)
    u = _rand(rng, (5, 4, 4), np.float64)
    expected = np.einsum("ir,brj->bij", M, u)

    # Direct read-only input array handle
    s_direct = (
        Schedule(kern, target="c")
        .cache_private(kern.u, at=kern.b, name="u_priv")
        .parallel(kern.b)
    )
    assert s_direct.windows["u_priv"].private
    out = np.empty((5, 4, 4), dtype=np.float64)
    s_direct.compiled()(M=M, u=u, out=out)
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

    # Part handle wrapper
    s0 = Schedule(kern, target="c")
    part = s0.part(kern.out.read(kern.u), over=(kern.b, kern.r, kern.j))
    s_part = s0.cache_private(part, at=kern.b, name="u_part_priv")
    assert s_part.windows["u_part_priv"].private
    out2 = np.empty((5, 4, 4), dtype=np.float64)
    s_part.compiled()(M=M, u=u, out=out2)
    np.testing.assert_allclose(out2, expected, rtol=1e-12, atol=1e-12)


def test_cache_local_refusals() -> None:
    kern = apply_mat_const.specialize(T=np.float64, p=4, q=4)
    with pytest.raises(UnsupportedStoragePlan, match="requires OpenCL"):
        Schedule(kern, target="c").cache_local(kern.M, at=kern.b)
    with pytest.raises(ValueError, match="written by the kernel"):
        Schedule(kern, target="c").cache_private(kern.out, at=kern.b)
    with pytest.raises(ValueError, match="requires at="):
        Schedule(kern, target="c").cache_private(kern.M)


# }}}


# {{{ Part 4: Portable unroll & vectorize


def test_unroll_full_and_partial_c() -> None:
    # Full unroll of constant-extent loop
    k_const = row_scale_const.specialize(n=4)
    s_full = Schedule(k_const, target="c").unroll(k_const.j)
    assert s_full.buildable == (True, "")
    code_full = emit_code(s_full)
    assert "for (int64_t j" not in code_full
    A = np.arange(12.0).reshape(3, 4)
    out = LoopyExecutor().run(s_full, A=A, B=np.zeros_like(A))["B"]
    np.testing.assert_array_equal(out, 2.0 * A + 1.0)

    # Full unroll of symbolic loop refutes buildable cleanly
    s_sym = Schedule(row_scale, target="c").unroll(row_scale.j)
    ok, reason = s_sym.buildable
    assert not ok and "unrolls" in reason

    # Partial unroll with factor=4 on symbolic loop builds and handles tails!
    s_part = Schedule(row_scale, target="c").unroll(row_scale.j, factor=4)
    assert s_part.buildable == (True, "")
    for n in (3, 4, 7, 13):
        A2 = np.arange(3 * n, dtype=float).reshape(3, n)
        out2 = LoopyExecutor().run(s_part, A=A2, B=np.zeros_like(A2))["B"]
        np.testing.assert_array_equal(out2, 2.0 * A2 + 1.0)


def test_vectorize_c_with_and_without_width() -> None:
    # width=None -> #pragma omp simd, safe with arbitrary tails
    s_auto = Schedule(row_scale, target="c").vectorize(row_scale.j)
    assert s_auto.buildable == (True, "")
    assert "#pragma omp simd" in emit_code(s_auto)

    # width=4 on symbolic n (tails possible) -> splits + simd
    s_tail = Schedule(row_scale, target="c").vectorize(row_scale.j, width=4)
    assert s_tail.buildable == (True, "")
    assert "#pragma omp simd" in emit_code(s_tail)

    # width=4 on constant n=8 (full lanes) -> splits + omp_simd
    k_const = row_scale_const.specialize(n=8)
    s_full = Schedule(k_const, target="c").vectorize(k_const.j, width=4)
    assert s_full.buildable == (True, "")
    assert s_full.tags["j_inner"] == "omp_simd"
    assert "#pragma omp simd" in emit_code(s_full)

    for n in (3, 8, 11):
        A = np.arange(2 * n, dtype=float).reshape(2, n)
        for sched in (s_auto, s_tail):
            out = LoopyExecutor().run(sched, A=A, B=np.zeros_like(A))["B"]
            np.testing.assert_array_equal(out, 2.0 * A + 1.0)
    A8 = np.arange(16.0).reshape(2, 8)
    out8 = LoopyExecutor().run(s_full, A=A8, B=np.zeros_like(A8))["B"]
    np.testing.assert_array_equal(out8, 2.0 * A8 + 1.0)


def test_vectorize_and_unroll_opencl() -> None:
    ca = pytest.importorskip("pyopencl.array")
    import pyopencl as cl

    # Invalid OpenCL vector width refused immediately
    with pytest.raises(ValueError, match="width in \\(2, 4, 8, 16\\)"):
        Schedule(row_scale, target="opencl").vectorize(row_scale.j, width=3)

    # Non-unit-stride vectorization on OpenCL refutes buildable clearly!
    s_bad = Schedule(row_scale, target="opencl").vectorize(row_scale.i, width=4)
    ok, reason = s_bad.buildable
    assert not ok and "unit-stride" in reason

    # Unit-stride vectorization (default width=4 and explicit width=4) builds and runs!
    s_vec = (
        Schedule(row_scale, target="opencl")
        .vectorize(row_scale.j)
        .on_groups(row_scale.i)
    )
    assert s_vec.buildable == (True, "")
    assert s_vec.tags["j_inner"] == "vec"

    # Partial unroll on OpenCL
    s_unr = (
        Schedule(row_scale, target="opencl")
        .unroll(row_scale.j, factor=4)
        .on_groups(row_scale.i)
    )
    assert s_unr.buildable == (True, "")

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    for sched in (s_vec, s_unr):
        run = sched.compiled(queue)
        for n in (3, 7, 16, 19):
            A = np.arange(4 * n, dtype=np.float64).reshape(4, n)
            B = ca.empty(queue, A.shape, dtype=np.float64)
            run(A=ca.to_device(queue, A), B=B)
            np.testing.assert_array_equal(B.get(), 2.0 * A + 1.0)


# }}}
