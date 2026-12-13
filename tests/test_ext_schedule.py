"""Register tiles compose with ordinary schedules and extracted contractions."""

from __future__ import annotations

import numpy as np
import pytest
from benchmarks.kernels import gemms, specialize
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.transforms import register_tile


@kernel
def mm(
    A: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    B: Arr[Fin[k], Fin[n], Real],  # noqa: F821
    C: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


def test_register_tile_history_and_guarded_tails():
    base = Schedule(mm, target="c")
    plan = register_tile(base, mm.i, mm.j, rows=2, cols=3)
    manual = base.tile(mm.i, mm.j, 2, 3).tag({mm.i.inner: "ilp", mm.j.inner: "ilp"})
    assert not base.history
    assert plan.history == manual.history
    assert len(plan.history) == 2
    assert not plan.assumptions

    call = plan.compiled()
    a = np.arange(20, dtype=np.float64).reshape(5, 4)
    b = np.arange(28, dtype=np.float64).reshape(4, 7)
    for left, right in [
        (a, b),
        (np.pad(a, ((0, 1), (0, 0))), np.pad(b, ((0, 0), (0, 2)))),
    ]:
        out = np.full((len(left), right.shape[1]), -1.0)
        call(A=left, B=right, C=out)
        np.testing.assert_array_equal(out, left @ right)


@pytest.mark.parametrize("rows,cols", [(True, 4), (1.5, 4), (3, 0), (4, -1)])
def test_register_tile_invalid_sizes(rows, cols):
    with pytest.raises(ValueError, match="positive integer"):
        register_tile(Schedule(mm), mm.i, mm.j, rows, cols)


def test_register_tile_requires_two_distinct_output_loops():
    base = Schedule(mm)
    with pytest.raises(ValueError, match="two different loops"):
        register_tile(base, mm.i, mm.i)
    with pytest.raises(ValueError, match="loop of a sum"):
        register_tile(base, mm.i, mm.t)
    assert not base.history


@kernel
def dense(
    A: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    B: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    U: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    Y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in Y.dom:
        Y[i, j] = reduce_sum(
            A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
        )


def test_register_tile_both_passes_after_extraction():
    pytest.importorskip("egglog")
    if not hasattr(pytest.importorskip("lanky.known"), "two_passes"):
        pytest.skip("requires lanky.known.two_passes")
    from benchmarks.experiments.egraphs import ContractionSearch, propose

    base = Schedule(dense, target="c")
    staged = propose(base, ContractionSearch(dense.Y))
    assert staged is not None
    v = staged.V
    plan = register_tile(register_tile(staged, v.r, v.j, 2, 3), dense.i, dense.j, 2, 3)
    assert plan.history[:-4] == staged.history
    assert plan.rewrites == staged.rewrites
    rng = np.random.default_rng(23)
    a = rng.normal(size=(3, 5))
    b = rng.normal(size=(5, 3))
    u = rng.normal(size=(5, 3))
    out = np.zeros((3, 5))
    plan.compiled()(A=a, B=b, U=u, Y=out)
    np.testing.assert_allclose(out, a @ u @ b.T)

    from benchmarks.kernels import Simd, match_gemms

    passes = match_gemms(staged.term, m=3, n=5)
    assert [p.output for p in passes] == ["V", "Y"]
    assert passes[0].problem.transpose_b
    buffers = dict(A=a, B=b, U=u)
    for p in passes:
        left, right = (buffers[x] for x in (p.left, p.right))
        buffers[p.output] = p.problem.build(Simd(rows=2, pack=True)).run(left, right)
    np.testing.assert_allclose(buffers["Y"], out)


def test_match_single_pass_and_refuse_unfactored():
    from benchmarks.kernels import Gemm, match_gemms

    term = Schedule(mm).term
    (p,) = match_gemms(term, m=3, n=4, k=7)
    assert p.problem == Gemm(3, 4, 7)
    assert (p.left, p.right, p.output) == ("A", "B", "C")
    with pytest.raises(ValueError, match="sizes"):
        match_gemms(term, m=3, n=4)
    with pytest.raises(ValueError, match="single-axis"):
        match_gemms(Schedule(dense).term, m=3, n=4)


def test_reject_narrowed_sum():
    from dataclasses import replace

    import islpy as isl
    from benchmarks.kernels import match_gemms

    term = Schedule(mm).term
    (stmt,) = term.stmts
    total = stmt.expr
    domain = total.domain.lower_bound_val(isl.dim_type.set, 2, 1)
    altered = replace(stmt, expr=replace(total, domain=domain))
    with pytest.raises(ValueError, match="full rectangular"):
        match_gemms(replace(term, stmts=(altered,)), m=3, n=4, k=7)


def test_bind_product_and_tune(monkeypatch):
    from benchmarks.kernels import Gemm, Simd

    sizes = dict(m=2, n=4, k=5)
    chain = gemms(Schedule(mm, sizes=dict(m=2, n=3, k=5)), n=4)
    (p,) = chain
    assert p == chain[0] and len(chain) == 1
    assert p.problem == Gemm(**sizes)
    a = np.arange(10, dtype=float).reshape(2, 5)
    b = np.arange(20, dtype=float).reshape(5, 4)
    out = np.empty((2, 4))
    buffers = dict(A=a, B=b, C=out)
    run = p.prepare(buffers, Simd())
    assert run() is out
    np.testing.assert_array_equal(out, a @ b)
    with pytest.raises(ValueError, match="C .*FMA"):
        p.prepare(buffers, Simd(contract=True))
    run = p.prepare(buffers, Simd(contract=True), allow_fma=True)
    assert run() is out

    # Check the tuning boundary without timing a candidate in this test.
    def tune(self, proposals, left, right, *, reference, budget):
        assert self.allow_fma and not self.allow_mma
        assert left is a and right is b and reference is out
        assert budget == 1
        return tuple(proposals)

    monkeypatch.setattr(Gemm, "tune", tune)
    assert p.tune(buffers, [Simd()], reference=out, budget=1, allow_fma=True) == (
        Simd(),
    )


def test_refuse_dropped_steps_and_missing_buffers():
    from benchmarks.kernels import Simd

    s = Schedule(mm, sizes=dict(m=2, n=3, k=4))
    with pytest.raises(ValueError, match="before other steps"):
        gemms(s.split(mm.i, 2))
    with pytest.raises(ValueError, match="minimum_rewrite"):
        gemms(s, minimum_rewrite=None)
    with pytest.raises(ValueError, match="buffer A"):
        gemms(s).prepare({}, Simd())
    with pytest.raises(ValueError, match="each output"):
        gemms(s).prepare({}, dict(Y=Simd()))
    with pytest.raises(ValueError, match="C-contiguous"):
        gemms(s).prepare(dict(A=np.ones((4, 2)).T, B=np.ones((4, 3))), Simd())


def test_egraph_chain_order_and_reuse():
    pytest.importorskip("egglog")
    if not hasattr(pytest.importorskip("lanky.known"), "two_passes"):
        pytest.skip("requires lanky.known.two_passes")
    from benchmarks.experiments.egraphs import ContractionSearch, propose
    from benchmarks.kernels import Mma, Simd

    staged = propose(Schedule(dense), ContractionSearch(dense.Y))
    assert staged is not None
    a = np.arange(15, dtype=float).reshape(3, 5)
    b = np.arange(15, dtype=float).reshape(5, 3)
    u = b.copy() + 1
    y = np.zeros((3, 5))
    buffers = dict(A=a, B=b, U=u, Y=y)
    with pytest.raises(ValueError, match="example"):
        gemms(staged.example(A=a, B=b, U=u), m=3, n=5)
    with pytest.raises(ValueError, match="multiple products"):
        specialize(staged.example(**buffers), m=3, n=5)
    chain = gemms(staged.example(**buffers), m=3, n=5)
    assert [p.output for p in chain] == ["V", "Y"]
    schedules = dict(V=Simd(pack=True, block_k=2), Y=Simd(rows=2))
    run = chain.prepare(buffers, schedules)
    assert "V" not in buffers
    outputs = run()
    assert outputs["Y"] is y
    np.testing.assert_array_equal(outputs["V"], u @ b.T)
    np.testing.assert_array_equal(y, a @ u @ b.T)
    u += 1
    assert run() is outputs
    np.testing.assert_array_equal(y, a @ u @ b.T)
    with pytest.raises(ValueError, match="same backend"):
        chain.prepare(buffers, dict(V=Simd(), Y=Mma(sm=80)))
    # U is read only in the first pass and Y is written in the second.
    with pytest.raises(ValueError, match="disjoint"):
        chain.prepare(dict(buffers, Y=u.reshape(3, 5)), Simd(pack=True))


def test_exact_sum_permission_and_dependence_refusals():
    from dataclasses import replace

    import islpy as isl
    from benchmarks.kernels import Simd, match_gemms

    schedule = Schedule(mm)
    term = schedule.term
    (stmt,) = term.stmts
    exact = replace(stmt, expr=replace(stmt.expr, exactness="exact"))
    (product,) = match_gemms(replace(term, stmts=(exact,)), m=2, n=3, k=4)
    buffers = dict(A=np.ones((2, 4)), B=np.ones((4, 3)))
    with pytest.raises(ValueError, match="exact accumulation"):
        product.prepare(buffers, Simd(contract=True), allow_fma=True)
    with pytest.raises(ValueError, match="exact accumulation"):
        product.tune(buffers, [], reference=np.ones((2, 3)), include_blas=True)
    with pytest.raises(ValueError, match="exact accumulation"):
        product.problem.tune(
            [], buffers["A"], buffers["B"], reference=np.ones((2, 3)), include_blas=True
        )
    schedule._deps_total = isl.Map("{[0,0,0] -> [0,0,1]}")
    with pytest.raises(ValueError, match="dependence"):
        gemms(schedule, m=2, n=3, k=4)
