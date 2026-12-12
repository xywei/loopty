"""Register tiles compose with ordinary schedules and extracted contractions."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum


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
    plan = base.register_tile(mm.i, mm.j, rows=2, cols=3)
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
        Schedule(mm).register_tile(mm.i, mm.j, rows, cols)


def test_register_tile_requires_two_distinct_output_loops():
    base = Schedule(mm)
    with pytest.raises(ValueError, match="two different loops"):
        base.register_tile(mm.i, mm.i)
    with pytest.raises(ValueError, match="loop of a sum"):
        base.register_tile(mm.i, mm.t)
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
    from loopty.egraphs import ContractionSearch, propose

    base = Schedule(dense, target="c")
    staged = propose(base, ContractionSearch(dense.Y))
    assert staged is not None
    v = staged.V
    plan = staged.register_tile(v.r, v.j, 2, 3).register_tile(dense.i, dense.j, 2, 3)
    assert plan.history[:-4] == staged.history
    assert plan.rewrites == staged.rewrites
    rng = np.random.default_rng(23)
    a = rng.normal(size=(3, 5))
    b = rng.normal(size=(5, 3))
    u = rng.normal(size=(5, 3))
    out = np.zeros((3, 5))
    plan.compiled()(A=a, B=b, U=u, Y=out)
    np.testing.assert_allclose(out, a @ u @ b.T)

    from loopty.loopy_ext import Simd, match_gemms

    passes = match_gemms(staged.term, m=3, n=5)
    assert [p.output for p in passes] == ["V", "Y"]
    assert passes[0].problem.transpose_b
    buffers = dict(A=a, B=b, U=u)
    for p in passes:
        left, right = (buffers[x] for x in (p.left, p.right))
        buffers[p.output] = p.problem.build(Simd(rows=2, pack=True)).run(left, right)
    np.testing.assert_allclose(buffers["Y"], out)


def test_match_single_pass_and_refuse_unfactored():
    from loopty.loopy_ext import Gemm, match_gemms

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

    from loopty.loopy_ext import match_gemms

    term = Schedule(mm).term
    (stmt,) = term.stmts
    total = stmt.expr
    domain = total.domain.lower_bound_val(isl.dim_type.set, 2, 1)
    altered = replace(stmt, expr=replace(total, domain=domain))
    with pytest.raises(ValueError, match="full rectangular"):
        match_gemms(replace(term, stmts=(altered,)), m=3, n=4, k=7)
