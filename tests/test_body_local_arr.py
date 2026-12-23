# ruff: noqa: F821
"""Tests for body-level ``name: Arr[...]`` locals and ``Scratch[...]`` deprecation."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Complex, Nat, Real

from loopty import (
    Arr,
    Const,
    Dim,
    DType,
    Fin,
    IslOracle,
    Ragged,
    Schedule,
    Scratch,
    Where,
    kernel,
    layout,
    program,
    reduce_max,
    reduce_sum,
)
from loopty.backends.executor import emit_code
from loopty.ir.trace import TraceError
from loopty.math import exp

T_POLY = DType("T", default=np.float64, kind="inexact")


@layout
def flat_grid(i: Fin[n], a: Fin[4]) -> Fin[4 * n]:
    return 4 * i + a


# {{{ Test kernels with body-level `name: Arr[...]`


@kernel
def dense_1d_local(
    x: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    buf: Arr[Fin[n], Real]  # noqa: F821
    for i in buf.dom:
        buf[i] = x[i] * x[i] + 1.0
    for i in out.dom:
        if i > 0:
            out[i] = buf[i] + buf[i - 1]
        else:
            out[i] = buf[i]


@kernel
def dense_2d_3d_const_local(
    a: Arr[Fin[b], Fin[m], Fin[k], np.float32],  # noqa: F821
    out: Arr[Fin[b], Fin[m], np.float32],  # noqa: F821
):
    weights: Arr[Fin[4], np.float32]
    scaled: Arr[Fin[b], Fin[m], Fin[k], np.float32]  # noqa: F821
    row_sum: Arr[Fin[b], Fin[m], np.float32]  # noqa: F821
    for c in weights.dom:
        weights[c] = np.float32(1.0) * (c + 1)
    for bi, i, j in scaled.dom:
        scaled[bi, i, j] = a[bi, i, j] * weights[j % 4]
    for bi, i in row_sum.dom:
        row_sum[bi, i] = reduce_sum(scaled[bi, i, j] for j in scaled.dom[bi, i])
    for bi, i in out.dom:
        out[bi, i] = row_sum[bi, i] * np.float32(0.5)


@kernel
def shorthand_complex_local(
    x: Arr[n, Complex],  # noqa: F821
    out: Arr[n, Complex],  # noqa: F821
):
    tmp: Arr[n, Complex]  # noqa: F821
    for i in tmp.dom:
        tmp[i] = x[i] * x[i]
    for i in out.dom:
        out[i] = tmp[i] + x[i]


@kernel
def causal_where_local(
    q: Arr[Fin[n], Fin[d], np.float32],  # noqa: F821
    k: Arr[Fin[n], Fin[d], np.float32],  # noqa: F821
    v: Arr[Fin[n], Fin[d], np.float32],  # noqa: F821
    scale: np.float32,
    out: Arr[Fin[n], Fin[d], np.float32],  # noqa: F821
):
    s: Arr[Where[i : Fin[n], j : Fin[n], j <= i], np.float32]  # noqa: F821
    for i, j in s.dom:
        s[i, j] = scale * reduce_sum(q[i, e] * k[j, e] for e in q.dom[i])
    for i, e in out.dom:
        out[i, e] = reduce_sum(
            exp(s[i, j]) * v[j, e] for j in s.dom[i]
        ) / reduce_sum(exp(s[i, j]) for j in s.dom[i])


@kernel
def layout_where_local(
    x: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    grid: Arr[Where[i : Fin[n], a : Fin[4]], Real, flat_grid]
    for i, a in grid.dom:
        grid[i, a] = x[i] + a
    for i in out.dom:
        out[i] = reduce_sum(grid[i, a] for a in grid.dom[i])


@kernel
def ragged_cnt_local(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    tmp: Arr[Fin[n], Fin[cnt], Real]  # noqa: F821
    for r in tmp.dom:
        for j in tmp.dom[r]:
            tmp[r, j] = val[r, j] * val[r, j]
        out[r] = reduce_sum(tmp[r, j] for j in tmp.dom[r])


@kernel
def ragged_explicit_offsets_local(
    off: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Ragged[off], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    tmp: Arr[Fin[n], Ragged[off], Real]  # noqa: F821
    for r in tmp.dom:
        for j in tmp.dom[r]:
            tmp[r, j] = val[r, j] + 2.0
    for r in out.dom:
        out[r] = reduce_sum(tmp[r, j] for j in tmp.dom[r])


@kernel
def ragged_family_local(
    val: Arr[Fin[n], Ragged("csr"), Real],
    out: Arr[Fin[n], Real],
):
    tmp: Arr[Fin[n], Ragged("csr"), Real]
    for r in tmp.dom:
        for j in tmp.dom[r]:
            tmp[r, j] = val[r, j] * 3.0
    for r in out.dom:
        out[r] = reduce_sum(tmp[r, j] for j in tmp.dom[r])


@kernel
def poly_dtype_const_local(
    x: Arr[Fin[n], T_POLY],  # noqa: F821
    out: Arr[Fin[n], T_POLY],  # noqa: F821
    k: Const[int] = 3,
):
    tmp: Arr[Fin[n], Fin[k], T_POLY]  # noqa: F821
    for i in x.dom:
        for c in tmp.dom[i]:
            tmp[i, c] = x[i] * (c + 1)
    for i in out.dom:
        out[i] = reduce_sum(tmp[i, c] for c in tmp.dom[i])


@kernel
def cls_only_mha_body_local(
    q0: Arr[Fin[nh], Fin[d], np.float32],  # noqa: F821
    kv: Arr[Fin[seq], Fin[2], Fin[nh], Fin[d], np.float32],  # noqa: F821
    inv_sqrt_d: np.float32,
    out0: Arr[Fin[nh], Fin[d], np.float32],  # noqa: F821
):
    """Exact ``[CLS]``-only multi-head attention using body-local ``Arr[...]``."""
    s: Arr[Fin[nh], Fin[seq], np.float32]  # noqa: F821
    m_buf: Arr[Fin[nh], np.float32]  # noqa: F821
    p: Arr[Fin[nh], Fin[seq], np.float32]  # noqa: F821
    l_buf: Arr[Fin[nh], np.float32]  # noqa: F821
    for h, j in s.dom:
        s[h, j] = inv_sqrt_d * reduce_sum(
            q0[h, e] * kv[j, 0, h, e] for e in q0.dom[h]
        )
    for h in m_buf.dom:
        if s.dom[h].size > 0:
            m_buf[h] = reduce_max(s[h, j] for j in s.dom[h])
    for h, j in p.dom:
        p[h, j] = exp(s[h, j] - m_buf[h])
    for h in l_buf.dom:
        if p.dom[h].size > 0:
            l_buf[h] = np.float32(1.0) / reduce_sum(p[h, j] for j in p.dom[h])
    for h in l_buf.dom:
        for e in out0.dom[h]:
            out0[h, e] = np.float32(0.0)
    for h, j in p.dom:
        for e in out0.dom[h]:
            if p.dom[h].size > 0:
                out0[h, e] += (p[h, j] * l_buf[h]) * kv[j, 1, h, e]


@kernel
def stale_body_local(
    x: Arr[Fin[n], np.float32],  # noqa: F821
    y: Arr[Fin[n], np.float32],  # noqa: F821
):
    t: Arr[Fin[n], np.float32]  # noqa: F821
    for i in y.dom:
        y[i] = t[i] + x[i]
    for i in t.dom:
        t[i] = x[i]


@kernel
def ordinary_annotations_preserved(
    x: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    i: int
    bias: float = 2.5
    s: Arr[Fin[n], Real]  # noqa: F821
    for i in s.dom:
        s[i] = x[i] + bias
    for i in out.dom:
        out[i] = s[i] * 2.0


@program
def two_stage_program(
    x: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    mid = Arr.zeros_like(x)
    dense_1d_local(x, mid)
    dense_1d_local(mid, out)


# }}}


def _assert_zero_refuted(k) -> None:
    oracle = IslOracle()
    refuted = []
    for fact in k.facts():
        settled = oracle.establish(fact) or fact
        if settled.status is Status.REFUTED:
            refuted.append((fact.kind, fact.statement, settled.provenance))
    assert not refuted, refuted


# {{{ 1. Plain-Python native execution


def test_native_dense_1d_2d_3d_and_complex():
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    out = np.zeros_like(x)
    dense_1d_local(x, out)
    buf = x * x + 1.0
    expected = np.array([buf[0], buf[1] + buf[0], buf[2] + buf[1], buf[3] + buf[2]])
    np.testing.assert_allclose(out, expected)

    rng = np.random.default_rng(0)
    a = rng.standard_normal((2, 3, 5)).astype(np.float32)
    out2 = np.zeros((2, 3), dtype=np.float32)
    dense_2d_3d_const_local(a, out2)
    w = np.array([1, 2, 3, 4], dtype=np.float32)
    exp2 = 0.5 * np.sum(a * w[np.arange(5) % 4], axis=2)
    np.testing.assert_allclose(out2, exp2, rtol=1e-5, atol=1e-5)

    xc = np.array([1.0 + 2.0j, -0.5 + 1.5j, 3.0 - 1.0j], dtype=np.complex128)
    outc = np.zeros_like(xc)
    shorthand_complex_local(xc, outc)
    np.testing.assert_allclose(outc, xc * xc + xc)


def test_native_where_domain_and_custom_layout():
    rng = np.random.default_rng(7)
    n, d = 6, 4
    q = rng.standard_normal((n, d)).astype(np.float32)
    k = rng.standard_normal((n, d)).astype(np.float32)
    v = rng.standard_normal((n, d)).astype(np.float32)
    scale = np.float32(1.0 / np.sqrt(d))
    out = np.zeros((n, d), dtype=np.float32)
    causal_where_local(q, k, v, scale, out)

    scores = (q.astype(np.float64) @ k.astype(np.float64).T) * float(scale)
    mask = np.tril(np.ones((n, n), dtype=bool))
    weights = np.where(mask, np.exp(scores), 0.0)
    ref = (weights @ v.astype(np.float64)) / weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(out, ref.astype(np.float32), rtol=1e-5, atol=1e-5)

    xv = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    out_grid = np.zeros_like(xv)
    layout_where_local(xv, out_grid)
    ref_grid = np.array([sum(xv[i] + a for a in range(4)) for i in range(4)])
    np.testing.assert_allclose(out_grid, ref_grid)


def test_native_and_traced_ragged_local():
    cnt = Arr.from_numpy(np.array([2, 0, 3, 1], dtype=np.int64))
    vals_flat = np.array([1.5, -2.0, 3.0, 4.0, 5.0, 2.5], dtype=np.float64)
    val = Arr.ragged(cnt.numpy(), vals_flat)
    out = Arr.zeros(Fin[4], np.float64)
    ragged_cnt_local(cnt, val, out)
    expected = np.array([1.5**2 + (-2.0) ** 2, 0.0, 9.0 + 16.0 + 25.0, 6.25])
    np.testing.assert_allclose(out.numpy(), expected)

    # Traced term & IslOracle check on ragged body-local array.
    term = ragged_cnt_local.term
    assert "tmp" not in dict(term.params)
    assert "tmp" in dict(term.temporaries)
    assert term.scratch == ("tmp",)
    assert dict(term.temporaries)["tmp"].ragged == (False, True)
    _assert_zero_refuted(ragged_cnt_local)

    # Explicit CSR offsets `Ragged[off]`.
    off = Arr.from_numpy(np.array([0, 2, 2, 5, 6], dtype=np.int64))
    val_off = Arr.ragged(offsets=off.numpy(), values=vals_flat)
    out_off = Arr.zeros(Fin[4], np.float64)
    ragged_explicit_offsets_local(off, val_off, out_off)
    expected_off = np.array([(1.5 + 2) + (-2.0 + 2), 0.0, 5.0 + 6.0 + 7.0, 4.5])
    np.testing.assert_allclose(out_off.numpy(), expected_off)

    # Named ragged family `Ragged["csr"]`.
    out_fam = Arr.zeros(Fin[4], np.float64)
    ragged_family_local(val_off, out_fam)
    expected_fam = np.array([3 * (1.5 - 2.0), 0.0, 3 * (3.0 + 4.0 + 5.0), 3 * 2.5])
    np.testing.assert_allclose(out_fam.numpy(), expected_fam)


def test_native_and_compiled_dtype_polymorphic_and_const():
    assert poly_dtype_const_local.type_params == (T_POLY,)

    # float32 specialization inferred natively
    x32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    out32 = np.zeros_like(x32)
    poly_dtype_const_local(x32, out32)
    np.testing.assert_allclose(out32, x32 * 6.0)  # 1 + 2 + 3 = 6

    # complex128 + Const[int] k=4 specialization
    spec = poly_dtype_const_local.specialize(T=np.complex128, k=4)
    xc = np.array([1.0 + 1.0j, 2.0 - 0.5j], dtype=np.complex128)
    outc_nat = np.zeros_like(xc)
    spec(xc, outc_nat)
    np.testing.assert_allclose(outc_nat, xc * 10.0)  # 1 + 2 + 3 + 4 = 10

    outc_c = np.zeros_like(xc)
    Schedule(spec, target="c").compiled()(x=xc, out=outc_c)
    np.testing.assert_allclose(outc_c, outc_nat)
    assert dict(spec.term.temporaries)["tmp"].dtype == np.complex128
    assert dict(spec.term.temporaries)["tmp"].axes[1] == 4


# }}}


# {{{ 2. Tracing, ABI cleanliness, scheduling, compiled parity & IslOracle


def test_signature_and_c_abi_exclude_body_locals():
    sig = inspect.signature(cls_only_mha_body_local)
    assert list(sig.parameters) == ["q0", "kv", "inv_sqrt_d", "out0"]

    term = cls_only_mha_body_local.term
    assert list(dict(term.params)) == ["q0", "kv", "inv_sqrt_d", "out0"]
    assert list(dict(term.temporaries)) == ["s", "m_buf", "p", "l_buf"]
    assert term.scratch == ("s", "m_buf", "p", "l_buf")

    # Lowered loopy kernel puts body locals in temporary_variables, never in args.
    sched_raw = Schedule(cls_only_mha_body_local, target="c")
    entry = sched_raw.kernel.default_entrypoint
    arg_names = {arg.name for arg in entry.args}
    temp_names = set(entry.temporary_variables)
    for local_name in ("s", "m_buf", "p", "l_buf"):
        assert local_name not in arg_names
        assert local_name in temp_names

    # Compiled caller ABI accepts ONLY the I/O parameters (never body locals).
    compiled = sched_raw.compiled()
    rng = np.random.default_rng(1)
    q0 = rng.standard_normal((2, 4)).astype(np.float32)
    kv = rng.standard_normal((3, 2, 2, 4)).astype(np.float32)
    out0 = np.zeros((2, 4), dtype=np.float32)
    compiled(q0=q0, kv=kv, inv_sqrt_d=np.float32(0.5), out0=out0)
    with pytest.raises(TypeError):
        compiled(
            q0=q0,
            kv=kv,
            inv_sqrt_d=np.float32(0.5),
            s=np.zeros((2, 3), dtype=np.float32),
            out0=out0,
        )

    # Contracted body locals stay internal C stack locals, absent from C ABI header.
    kc = cls_only_mha_body_local
    sched_contracted = (
        Schedule(kc, target="c")
        .fuse(kc.h[0], kc.h[1], kc.h[2], kc.h[3], kc.h[4], kc.h[5])
        .contract(kc.s, lambda h, j: j)
        .contract(kc.m_buf, lambda h: 0)
        .contract(kc.p, lambda h, j: j)
        .contract(kc.l_buf, lambda h: 0)
    )
    code = emit_code(sched_contracted)
    header_line = next(
        line
        for line in code.splitlines()
        if "void cls_only_mha_body_local(" in line
    )
    for local_name in ("s", "m_buf", "p", "l_buf"):
        assert f" {local_name}," not in header_line
        assert f" {local_name})" not in header_line


def test_cls_only_mha_fuse_contract_compiled_parity_and_oracle():
    _assert_zero_refuted(cls_only_mha_body_local)

    kc = cls_only_mha_body_local
    sched = (
        Schedule(kc, target="c")
        .fuse(kc.h[0], kc.h[1], kc.h[2], kc.h[3], kc.h[4], kc.h[5])
        .contract(kc.s, lambda h, j: j)
        .contract(kc.m_buf, lambda h: 0)
        .contract(kc.p, lambda h, j: j)
        .contract(kc.l_buf, lambda h: 0)
    )
    code = emit_code(sched)
    assert "void cls_only_mha_body_local(" in code

    rng = np.random.default_rng(42)
    nh, d, seq = 4, 8, 12
    q0 = rng.standard_normal((nh, d)).astype(np.float32)
    kv = rng.standard_normal((seq, 2, nh, d)).astype(np.float32)
    inv_sqrt_d = np.float32(1.0 / np.sqrt(d))

    out_nat = np.zeros((nh, d), dtype=np.float32)
    kc(q0, kv, inv_sqrt_d, out_nat)

    out_c = np.zeros((nh, d), dtype=np.float32)
    sched.compiled()(q0=q0, kv=kv, inv_sqrt_d=inv_sqrt_d, out0=out_c)
    np.testing.assert_allclose(out_c, out_nat, rtol=1e-5, atol=1e-5)

    # Also verify against NumPy float64 reference.
    scores = np.einsum("he,jhe->hj", q0.astype(np.float64), kv[:, 0].astype(np.float64))
    scores *= float(inv_sqrt_d)
    scores -= scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True)
    ref = np.einsum("hj,jhe->he", probs, kv[:, 1].astype(np.float64))
    np.testing.assert_allclose(out_nat, ref.astype(np.float32), rtol=1e-5, atol=1e-5)


def test_compiled_c_parity_for_dense_where_layout_and_program():
    for k in (
        dense_1d_local,
        dense_2d_3d_const_local,
        causal_where_local,
        layout_where_local,
    ):
        _assert_zero_refuted(k)

    # Dense 1D with fuse + contract
    s_dense = (
        Schedule(dense_1d_local, target="c")
        .compile_ready()
        if hasattr(Schedule(dense_1d_local, target="c"), "compile_ready")
        else Schedule(dense_1d_local, target="c")
    )
    x = np.linspace(0.5, 4.0, 16, dtype=np.float64)
    y_nat = np.zeros_like(x)
    y_c = np.zeros_like(x)
    dense_1d_local(x, y_nat)
    s_dense.compiled()(x=x, out=y_c)
    np.testing.assert_allclose(y_c, y_nat)

    # Causal Where[...] compiled C parity against native Python execution
    sched_causal = Schedule(causal_where_local, target="c")
    rng = np.random.default_rng(11)
    n, d = 8, 6
    q = rng.standard_normal((n, d)).astype(np.float32)
    k = rng.standard_normal((n, d)).astype(np.float32)
    v = rng.standard_normal((n, d)).astype(np.float32)
    scale = np.float32(1.0 / np.sqrt(d))
    o_nat = np.zeros((n, d), dtype=np.float32)
    o_c = np.zeros((n, d), dtype=np.float32)
    causal_where_local(q, k, v, scale, o_nat)
    sched_causal.compiled()(q=q, k=k, v=v, scale=scale, out=o_c)
    np.testing.assert_allclose(o_c, o_nat, rtol=1e-5, atol=1e-5)

    # Triangular Where[...] with fuse + contract on body-local `tri`
    @kernel
    def tri_row_sum(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
        tri: Arr[Where[i : Fin[n], j : Fin[n], j <= i], Real]
        for i, j in tri.dom:
            tri[i, j] = x[i] + x[j]
        for i in out.dom:
            out[i] = reduce_sum(tri[i, j] for j in tri.dom[i])

    _assert_zero_refuted(tri_row_sum)
    sched_tri = (
        Schedule(tri_row_sum, target="c")
        .fuse(tri_row_sum.tri.i, tri_row_sum.out.i)
        .contract(tri_row_sum.tri, lambda i, j: j)
    )
    tri_nat = np.zeros_like(x[:6])
    tri_c = np.zeros_like(x[:6])
    tri_row_sum(x[:6], tri_nat)
    sched_tri.compiled()(x=x[:6], out=tri_c)
    np.testing.assert_allclose(tri_c, tri_nat)

    # Custom @layout on body-local `tri`
    out_l_nat = np.zeros_like(x[:6])
    out_l_c = np.zeros_like(x[:6])
    layout_where_local(x[:6], out_l_nat)
    Schedule(layout_where_local, target="c").compiled()(x=x[:6], out=out_l_c)
    np.testing.assert_allclose(out_l_c, out_l_nat)

    # @program calling a kernel with body-local `Arr[...]`
    p_nat = np.zeros_like(x)
    p_c = np.zeros_like(x)
    two_stage_program(x, p_nat)
    Schedule(two_stage_program, target="c").compiled()(x=x, out=p_c)
    np.testing.assert_allclose(p_c, p_nat)


def test_read_before_write_on_body_local_is_refuted_by_isl_oracle():
    (fact,) = [f for f in stale_body_local.facts() if f.kind == "definedness"]
    settled = IslOracle().establish(fact)
    assert settled.status is Status.REFUTED, settled.provenance
    assert "t[0]" in settled.provenance["reason"]
    assert "before any statement writes it" in settled.provenance["reason"]


# }}}


# {{{ 3. Non-Arr local annotations, closures, line numbers & error diagnostics


def test_ordinary_non_arr_annotations_preserved():
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    out_nat = np.zeros_like(x)
    out_c = np.zeros_like(x)
    ordinary_annotations_preserved(x, out_nat)
    Schedule(ordinary_annotations_preserved, target="c").compiled()(x=x, out=out_c)
    np.testing.assert_allclose(out_nat, (x + 2.5) * 2.0)
    np.testing.assert_allclose(out_c, out_nat)
    assert list(dict(ordinary_annotations_preserved.term.temporaries)) == ["s"]
    _assert_zero_refuted(ordinary_annotations_preserved)


def test_nested_kernel_closure_and_exact_source_lines():
    factor = 3.0

    @kernel
    def nested_with_closure(
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        tmp: Arr[Fin[n], Real]  # noqa: F821
        for i in tmp.dom:
            tmp[i] = x[i] * factor
        for i in out.dom:
            out[i] = tmp[i] + 1.0

    x = np.array([2.0, 5.0], dtype=np.float64)
    out_nat = np.zeros_like(x)
    out_c = np.zeros_like(x)
    nested_with_closure(x, out_nat)
    Schedule(nested_with_closure, target="c").compiled()(x=x, out=out_c)
    np.testing.assert_allclose(out_nat, x * 3.0 + 1.0)
    np.testing.assert_allclose(out_c, out_nat)
    # Statement source text and line locations must stay intact.
    texts = [stmt.text for stmt in nested_with_closure.term.stmts]
    assert any("tmp[i] = x[i] * factor" in t for t in texts)
    assert any("out[i] = tmp[i] + 1.0" in t for t in texts)


def test_shadowing_parameter_is_rejected():
    @kernel
    def shadow_param(
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        x: Arr[Fin[n], Real]  # noqa: F821
        for i in out.dom:
            out[i] = x[i]

    with pytest.raises((TypeError, TraceError), match="shadows parameter 'x'"):
        shadow_param(np.zeros(4), np.zeros(4))

    with pytest.raises((TypeError, TraceError), match="shadows parameter 'x'"):
        shadow_param.trace()


def test_duplicate_local_declaration_is_rejected():
    @kernel
    def dup_local(
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        s: Arr[Fin[n], Real]  # noqa: F842
        s: Arr[Fin[n], Real]  # noqa: F842
        for i in out.dom:
            out[i] = x[i]

    with pytest.raises((TypeError, TraceError), match="declared more than once"):
        dup_local.trace()


def test_unresolved_free_dimension_rejected_with_missing_name():
    @kernel
    def missing_dim_kernel(
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        s: Arr[Fin[n], Fin[mystery_k], Real]  # noqa: F821
        for i, j in s.dom:
            s[i, j] = x[i]
        for i in out.dom:
            out[i] = reduce_sum(s[i, j] for j in s.dom[i])

    with pytest.raises(TypeError, match="mystery_k"):
        missing_dim_kernel(np.ones(4), np.zeros(4))

    with pytest.raises(TraceError, match="mystery_k"):
        missing_dim_kernel.trace()


def test_nested_kernel_with_lazy_local_imports(tmp_path):
    """Factory-scoped @kernel with local `import numpy` + `Arr`/`Fin` works cleanly."""
    import importlib.util

    mod_path = tmp_path / "lazy_factory.py"
    mod_path.write_text(
        """
def make_kernel():
    import numpy as local_np
    from lanky.terms import dims
    from loopty.ir.arr import Arr as LocalArr
    from loopty.ir.idx import Fin as LocalFin
    from loopty.ir.kernel import kernel as local_kernel

    (n,) = dims("n")

    @local_kernel
    def scale_shift(
        x: LocalArr[LocalFin[n], local_np.float32],
        out: LocalArr[LocalFin[n], local_np.float32],
    ):
        buf: LocalArr[LocalFin[n], local_np.float32]
        for i in buf.dom:
            buf[i] = x[i] * local_np.float32(2.0)
        for i in out.dom:
            out[i] = buf[i] + local_np.float32(1.0)

    return scale_shift
""",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("lazy_factory", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        knl = mod.make_kernel()
        assert list(inspect.signature(knl).parameters) == ["x", "out"]
        assert list(dict(knl.term.temporaries)) == ["buf"]
        _assert_zero_refuted(knl)

        x = np.array([1.0, -2.5, 4.0], dtype=np.float32)
        out_nat = np.zeros_like(x)
        out_c = np.zeros_like(x)
        knl(x, out_nat)
        Schedule(knl, target="c").compiled()(x=x, out=out_c)
        np.testing.assert_allclose(out_nat, x * 2.0 + 1.0)
        np.testing.assert_allclose(out_c, out_nat)


def test_unresolved_attribute_in_body_local_raises_trace_error_not_recursion():
    """Malformed attribute in body `name: Arr[...]` raises TraceError cleanly."""

    @kernel
    def bad_attr_local(
        x: Arr[Fin[n], np.float32],  # noqa: F821
        out: Arr[Fin[n], np.float32],  # noqa: F821
    ):
        buf: Arr[Fin[n], missing_mod.float32]  # noqa: F821
        for i in buf.dom:
            buf[i] = x[i]
        for i in out.dom:
            out[i] = buf[i]

    with pytest.raises(TraceError, match="missing_mod"):
        _ = bad_attr_local.term


# }}}


# {{{ 4. DeprecationWarning for parameter-level Scratch[...] + backwards compat


def test_scratch_parameter_postponed_emits_deprecation_and_still_works():
    with pytest.warns(
        DeprecationWarning,
        match=r"Scratch\[\.\.\.\] in kernel parameters is deprecated",
    ) as record:

        @kernel
        def legacy_postponed(
            x: Arr[Fin[n], Real],  # noqa: F821
            s: Scratch[Fin[n], Real],  # noqa: F821
            out: Arr[Fin[n], Real],  # noqa: F821
        ):
            for i in s.dom:
                s[i] = x[i] * 2.0
            for i in out.dom:
                out[i] = s[i] + 1.0

    # Stacklevel must point to this test file, not loopty internals.
    assert any(w.filename == __file__ for w in record)

    # Verify backwards compatibility natively and compiled without duplicate warning.
    x = np.array([1.0, 3.0, 5.0], dtype=np.float64)
    out_nat = np.zeros_like(x)
    out_c = np.zeros_like(x)
    with warnings.catch_warnings(record=True) as later:
        warnings.simplefilter("always", DeprecationWarning)
        legacy_postponed(x, out=out_nat)
        Schedule(legacy_postponed, target="c").compiled()(x=x, out=out_c)
    scratch_warns = [
        w
        for w in later
        if "Scratch[...] in kernel parameters is deprecated" in str(w.message)
    ]
    assert not scratch_warns
    np.testing.assert_allclose(out_nat, x * 2.0 + 1.0)
    np.testing.assert_allclose(out_c, out_nat)


def test_scratch_eager_subscript_emits_deprecation_at_user_site():
    n = Dim("n")
    with pytest.warns(
        DeprecationWarning,
        match=r"Scratch\[\.\.\.\] in kernel parameters is deprecated",
    ) as record:
        spec = Scratch[Fin[n], Real]

    assert spec.scratch is True
    assert any(w.filename == __file__ for w in record)


# }}}
