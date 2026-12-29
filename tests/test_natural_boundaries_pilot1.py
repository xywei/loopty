"""End-to-end tests for Loopty v0.20 Pilot 1 natural kernel-boundary primitives.

Covers the 4 composable primitives that eliminate engineering-imposed kernel
clones (_even/_odd, _acc, _tiled/_tail, _batch, _box_scale/_out_scale):

1. Compile-time specialization (``Const[bool]`` / ``Const[int]`` / ``Const[str]``)
   with trace- and lowering-time dead-branch elimination.
2. Schedule-level automatic tail handling (``Schedule.tile(..., tail="guard"|"peel")``
   and ``Schedule.split(..., tail="guard"|"peel")``) with strict C99 readback.
3. Schedule-level RHS batching (``Schedule.batch(n_rhs, batched_args=..., axis=-1|0)``)
   composing with ``.tile(..., tail="peel")``, ``.reorder``, ``.parallelize``,
   and ``.tag(..., "omp_simd")``.
4. Composable pointwise pre/post epilogue & prologue fusion
   (``Schedule.with_epilogue``, ``Schedule.scale_output``, ``Schedule.with_prologue``).
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Const,
    Fin,
    IllegalCast,
    Schedule,
    TraceError,
    decided_facts,
    dims,
    kernel,
    reduce_sum,
)

m, n, p, n_rhs = dims("m n p n_rhs")


def _assert_zero_refuted_and_decided(term_or_sched) -> None:
    if hasattr(term_or_sched, "facts") and callable(term_or_sched.facts):
        facts = term_or_sched.facts()
        refuted = [f for f in facts if f.status is Status.REFUTED]
        assert not refuted, f"refuted schedule facts: {refuted}"
        term = getattr(term_or_sched, "_term", None)
        if term is not None:
            t_facts = decided_facts(term)
            t_refuted = [f for f in t_facts if f.status is Status.REFUTED]
            assert not t_refuted, f"refuted term facts: {t_refuted}"
    else:
        facts = decided_facts(term_or_sched)
        refuted = [f for f in facts if f.status is Status.REFUTED]
        open_facts = [f for f in facts if f.status is not Status.DECIDED]
        assert not refuted, f"refuted facts: {refuted}"
        assert not open_facts, f"undecided facts: {open_facts}"


# ---------------------------------------------------------------------------
# 1. Compile-Time Specialization: Const[bool] / Const[int] / Const[str]
# ---------------------------------------------------------------------------


@kernel
def _parity_sog_apply(
    W: Arr[Fin[m], Fin[p], np.float64],
    u_pos: Arr[Fin[p], np.float64],
    u_neg: Arr[Fin[p], np.float64],
    out: Arr[Fin[m], np.float64],
    is_odd: Const[bool] = False,
    accumulate: Const[bool] = False,
):
    """Single parity-generic symmetric contraction replacing 4 kernel clones."""
    for i in out.dom:
        val = reduce_sum(
            W[i, k] * ((u_pos[k] - u_neg[k]) if is_odd else (u_pos[k] + u_neg[k]))
            for k in u_pos.dom
        )
        if accumulate:
            out[i] = out[i] + val
        else:
            out[i] = val


@kernel
def _hand_odd_acc(
    W: Arr[Fin[m], Fin[p], np.float64],
    u_pos: Arr[Fin[p], np.float64],
    u_neg: Arr[Fin[p], np.float64],
    out: Arr[Fin[m], np.float64],
):
    """Hand-written reference kernel for (is_odd=True, accumulate=True)."""
    for i in out.dom:
        out[i] = out[i] + reduce_sum(W[i, k] * (u_pos[k] - u_neg[k]) for k in u_pos.dom)


@pytest.mark.parametrize("is_odd", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_const_parity_sog_replaces_four_clones(is_odd: bool, accumulate: bool) -> None:
    """One Const[bool]-parameterized @kernel replaces _even/_odd/_acc clones."""
    ks = _parity_sog_apply.specialize(is_odd=is_odd, accumulate=accumulate)
    _assert_zero_refuted_and_decided(ks.term)

    sched = Schedule(ks, target="c")
    c_src = sched.emit_c()
    # Dead branches must be folded before ISL/Term lowering: zero runtime branches.
    assert "if (" not in c_src
    assert "?" not in c_src

    fn = sched.compile("c", verify_readback="strict")
    rng = np.random.default_rng(100 + 2 * int(is_odd) + int(accumulate))
    for M, P in ((0, 5), (1, 1), (17, 9), (31, 12), (64, 8)):
        W = rng.standard_normal((M, P))
        u_pos = rng.standard_normal(P)
        u_neg = rng.standard_normal(P)
        init = (
            rng.standard_normal(M)
            if accumulate
            else np.full(M, np.nan, dtype=np.float64)
        )
        out_got = init.copy()
        out_native = init.copy()
        fn(W, u_pos, u_neg, out_got)
        ks(W, u_pos, u_neg, out_native)
        comb = (u_pos - u_neg) if is_odd else (u_pos + u_neg)
        expected = (init + W @ comb) if accumulate else (W @ comb)
        if M > 0:
            assert float(np.max(np.abs(out_got - expected))) <= 1e-14
            assert float(np.max(np.abs(out_native - expected))) <= 1e-14

    if is_odd and accumulate:
        hand_c = Schedule(_hand_odd_acc, target="c").emit_c()
        # Normalize function name: body statements match hand-written kernel.
        spec_body = c_src.split("{", 1)[1]
        hand_body = hand_c.split("{", 1)[1]
        assert spec_body == hand_body


def test_const_required_int_str_and_dead_branch_elimination() -> None:
    """Required Const[bool]/Const[int]/Const[str] fold cleanly with dead branches."""

    @kernel
    def axis_scale(
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[n], np.float64],
        is_odd: Const[bool],
        axis: Const[int],
        mode: Const[str] = "set",
    ):
        for i in y.dom:
            if axis == 0:
                val = -x[i] if is_odd else x[i]
            elif axis == 1:
                val = (-3.0 * x[i]) if is_odd else (3.0 * x[i])
            else:
                raise ValueError("dead branch must never be traced")
            if mode == "acc":
                y[i] += val
            else:
                y[i] = val

    with pytest.raises(TraceError, match="no default"):
        _ = axis_scale.term

    ks = axis_scale.specialize(is_odd=True, axis=1, mode="acc")
    _assert_zero_refuted_and_decided(ks.term)
    c_src = Schedule(ks, target="c").emit_c()
    assert "if (" not in c_src and "?" not in c_src

    fn = Schedule(ks, target="c").compile("c", verify_readback="strict")
    x = np.linspace(-2.0, 2.0, 19, dtype=np.float64)
    y_direct = np.full(19, 5.0, dtype=np.float64)
    y_comp = y_direct.copy()
    # Direct call with constant arguments + compiled specialized kernel match.
    axis_scale(x, y_direct, True, 1, "acc")
    fn(x, y_comp)
    assert float(np.max(np.abs(y_comp - (5.0 - 3.0 * x)))) <= 1e-14
    assert float(np.max(np.abs(y_direct - y_comp))) <= 1e-14


def test_const_folds_in_non_polyhedral_lir_frontend() -> None:
    """Const[bool]/Const[int] fold statically in @kernel(non_polyhedral=True)."""

    @kernel(non_polyhedral=True)
    def while_parity(
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[n], np.float64],
        limit: int,
        is_odd: Const[bool],
        accumulate: Const[bool] = False,
    ):
        i = 0
        while i < limit:
            v = -x[i] if is_odd else x[i]
            if accumulate:
                y[i] = y[i] + v
            else:
                y[i] = v
            i = i + 1

    ks = while_parity.specialize(is_odd=True, accumulate=True)
    assert ks.requires_lir_frontend
    sched = Schedule(ks, target="c")
    c_src = sched.emit_c()
    assert "if (" not in c_src and "?" not in c_src

    fn = sched.compile("c")
    x = np.arange(1.0, 18.0, dtype=np.float64)
    y_ref = np.full(17, 10.0, dtype=np.float64)
    y_got = y_ref.copy()
    ks(x, y_ref, 17)
    fn(x, y_got, 17)
    assert float(np.max(np.abs(y_got - (10.0 - x)))) == 0.0
    assert float(np.max(np.abs(y_got - y_ref))) == 0.0


# ---------------------------------------------------------------------------
# 2. Automatic Tail Handling: Schedule.tile(..., tail="guard" | "peel")
# ---------------------------------------------------------------------------


@kernel
def _matvec(
    A: Arr[Fin[m], Fin[n], np.float64],
    x: Arr[Fin[n], np.float64],
    y: Arr[Fin[m], np.float64],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def _add2d(
    a: Arr[Fin[m], Fin[n], np.float64],
    b: Arr[Fin[m], Fin[n], np.float64],
    c: Arr[Fin[m], Fin[n], np.float64],
):
    for i, j in c.dom:
        c[i, j] = a[i, j] + b[i, j]


def test_tile_and_split_tail_guard_vs_peel_1d() -> None:
    """1D tile/split with tail='peel' emits unguarded full tiles + remainder."""
    s_guard = Schedule(_matvec, target="c").tile(_matvec.i, 4, tail="guard")
    s_peel = Schedule(_matvec, target="c").tile(_matvec.i, 4, tail="peel")
    s_split_peel = Schedule(_matvec, target="c").split(_matvec.i, 4, tail="peel")

    c_guard = s_guard.emit_c()
    c_peel = s_peel.emit_c()
    assert "loopty_min_i64" in c_guard
    assert "i_inner < 4LL" in c_peel
    assert "loopty_min_i64" not in c_peel
    assert c_peel == s_split_peel.emit_c()

    _assert_zero_refuted_and_decided(s_peel)
    fn_peel = s_peel.compile("c", verify_readback="strict")
    fn_guard = s_guard.compile("c", verify_readback="strict")

    rng = np.random.default_rng(7)
    for size in (0, 1, 3, 4, 16, 17, 31, 100):
        A = rng.standard_normal((size, 13))
        x = rng.standard_normal(13)
        y_peel = np.full(size, np.nan)
        y_guard = np.full(size, np.nan)
        fn_peel(A, x, y_peel)
        fn_guard(A, x, y_guard)
        ref = A @ x
        if size > 0:
            assert float(np.max(np.abs(y_peel - ref))) <= 1e-14
            assert float(np.max(np.abs(y_peel - y_guard))) <= 1e-14


def test_tile_tail_peel_2d_strict_readback_and_validation() -> None:
    """2D tile(..., tail='peel') peels both axes with strict readback parity."""
    with pytest.raises(ValueError, match="tail must be 'guard' or 'peel'"):
        Schedule(_add2d, target="c").tile(_add2d.i, _add2d.j, 4, 8, tail="invalid")  # type: ignore[arg-type]

    s_peel = Schedule(_add2d, target="c").tile(_add2d.i, _add2d.j, 4, 8, tail="peel")
    c_peel = s_peel.emit_c()
    assert "i_inner < 4LL" in c_peel
    assert "j_inner < 8LL" in c_peel
    assert "loopty_min_i64" not in c_peel

    _assert_zero_refuted_and_decided(s_peel)
    fn = s_peel.compile("c", verify_readback="strict")

    rng = np.random.default_rng(19)
    for M, N in ((0, 0), (1, 1), (3, 7), (4, 8), (17, 31), (100, 17)):
        a = rng.standard_normal((M, N))
        b = rng.standard_normal((M, N))
        c = np.full((M, N), np.nan)
        fn(a, b, c)
        if M * N > 0:
            assert float(np.max(np.abs(c - (a + b)))) == 0.0


# ---------------------------------------------------------------------------
# 3. Schedule-Level RHS Batching: Schedule.batch(n_rhs, batched_args=..., axis=...)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis", [-1, 0])
def test_batch_ergonomic_api_composes_with_peel_reorder_parallel_simd(
    axis: int,
) -> None:
    """Schedule.batch(n_rhs, batched_args=..., axis=-1|0) lifts & schedules cleanly."""
    sb = Schedule(_matvec, target="c").batch(
        n_rhs, batched_args=("x", "y"), axis=axis
    )
    assert sb._batch_meta.shared_arrays == frozenset({"A"})
    assert sb._batch_meta.batched_arrays == frozenset({"x", "y"})
    assert sb._batch_meta.layout == ("trailing" if axis == -1 else "leading")

    if axis == -1:
        s_sched = (
            sb.tile(_matvec.i, sb.loops.r, 4, 4, tail="peel")
            .reorder(
                _matvec.i.outer, sb.loops.r.outer, _matvec.i.inner, sb.loops.r.inner
            )
            .parallelize(_matvec.i.outer)
            .tag(sb.loops.r.inner, "omp_simd")
        )
    else:
        s_sched = (
            sb.tile(sb.loops.r, _matvec.i, 4, 4, tail="peel")
            .parallelize(sb.loops.r.outer)
            .tag(_matvec.i.inner, "omp_simd")
        )
    _assert_zero_refuted_and_decided(s_sched)
    fn = s_sched.compile("c")

    rng = np.random.default_rng(42 + axis)
    for M, N, R in ((0, 5, 3), (17, 13, 7), (31, 11, 4)):
        A = rng.standard_normal((M, N))
        if axis == -1:
            X = rng.standard_normal((N, R))
            Y = np.full((M, R), np.nan)
            Y_ref = A @ X
        else:
            X = rng.standard_normal((R, N))
            Y = np.full((R, M), np.nan)
            Y_ref = (A @ X.T).T
        fn(A, X, Y)
        if M * R > 0:
            assert float(np.max(np.abs(Y - Y_ref))) <= 1e-13


def test_batch_ergonomic_validation_refusals() -> None:
    """Invalid batch(n_rhs, ...) combinations fail with crisp diagnostics."""
    with pytest.raises(ValueError, match="axis must be -1"):
        Schedule(_matvec, target="c").batch(n_rhs, axis=1)

    with pytest.raises(ValueError, match="conflicting layout"):
        Schedule(_matvec, target="c").batch(n_rhs, layout="leading", axis=-1)

    with pytest.raises(ValueError, match="either shared_arrays or batched_args"):
        Schedule(_matvec, target="c").batch(
            n_rhs, shared_arrays=("A",), batched_args=("x", "y")
        )

    # Leaving out written output 'y' puts it into shared_arrays -> IllegalCast.
    with pytest.raises(IllegalCast, match="written"):
        Schedule(_matvec, target="c").batch(n_rhs, batched_args=("x",))


# ---------------------------------------------------------------------------
# 4. Composable Pre/Post Epilogue & Prologue Fusion
# ---------------------------------------------------------------------------


def test_epilogue_and_prologue_fusion_modes() -> None:
    """with_epilogue, scale_output, and with_prologue fuse into one C99/LIR loop."""
    rng = np.random.default_rng(314)
    A = rng.standard_normal((17, 13))
    x = rng.standard_normal(13)

    # 4a. with_epilogue with multi-use `val` CSE (single reduction loop!)
    s_cse = (
        Schedule(_matvec, target="c")
        .with_epilogue(
            lambda val, alpha: alpha * (val * val) + 0.5 * val,
            extra_params={"alpha": (0, np.float64)},
        )
        .tile(_matvec.i, 4, tail="peel")
    )
    _assert_zero_refuted_and_decided(s_cse)
    fn_cse = s_cse.compile("c", verify_readback="strict")
    alpha = rng.standard_normal(17)
    y = np.full(17, np.nan)
    fn_cse(A, x, y, alpha)
    mv = A @ x
    assert float(np.max(np.abs(y - (alpha * (mv * mv) + 0.5 * mv)))) <= 1e-12

    # 4b. scale_output with beta * y + scale * (A @ x) (GEMV / AXPY epilogue)
    s_gemv = Schedule(_matvec, target="c").scale_output(
        "alpha", axis="scalar", beta="beta"
    )
    _assert_zero_refuted_and_decided(s_gemv)
    fn_gemv = s_gemv.compile("c", verify_readback="strict")
    y0 = rng.standard_normal(17)
    y_got = y0.copy()
    fn_gemv(A, x, y_got, 2.5, -0.75)
    assert float(np.max(np.abs(y_got - (-0.75 * y0 + 2.5 * mv)))) <= 1e-13

    # 4c. with_prologue: box_scale input view + fp16 on-the-fly unpack
    s_pro = (
        Schedule(_matvec, target="c")
        .with_prologue(
            "x",
            lambda v, box_scale: box_scale * v,
            extra_params={"box_scale": (0, np.float64)},
        )
        .with_prologue("A", cast=np.float16)
        .tile(_matvec.i, 4, tail="peel")
    )
    _assert_zero_refuted_and_decided(s_pro)
    fn_pro = s_pro.compile("c")
    A16 = A.astype(np.float16)
    box_scale = rng.standard_normal(13)
    y_pro = np.full(17, np.nan)
    fn_pro(A16, x, y_pro, box_scale)
    ref_pro = A16.astype(np.float64) @ (box_scale * x)
    assert float(np.max(np.abs(y_pro - ref_pro))) <= 1e-12

    # 4d. Refusal on applying prologue to a written output array
    with pytest.raises(IllegalCast, match="written"):
        Schedule(_matvec, target="c").with_prologue("y", lambda v: 2.0 * v)


# ---------------------------------------------------------------------------
# 5. End-to-End Pilot: ONE matvec @kernel Replacing 8 Clones
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("accumulate", [False, True])
@pytest.mark.parametrize("scale_axis", [0, -1])
def test_pilot1_unified_matvec_replaces_eight_clones(
    accumulate: bool, scale_axis: int
) -> None:
    """One matvec @kernel + batch + tile(tail='peel') + scale_output replaces 8 clones.

    Covers:
    - batched trailing RHS layout (``axis=-1``)
    - 2D peeled tiling (unguarded 4x4 full-tile bulk + remainder tiles)
    - fused output scaling along row axis (``0``) or RHS axis (``-1``)
    - both overwrite (``accumulate=False``) and accumulate (``accumulate=True``)
    - strict C99 readback and <= 1e-14 parity on divisible & non-divisible sizes.
    """
    sb = Schedule(_matvec, target="c").batch(
        n_rhs, batched_args=("x", "y"), axis=-1
    )
    sched = (
        sb.tile(_matvec.i, sb.loops.r, 4, 4, tail="peel")
        .scale_output("out_scale", axis=scale_axis, accumulate=accumulate)
    )
    _assert_zero_refuted_and_decided(sched)

    c_src = sched.emit_c()
    # Peeled 2D tiling emits unguarded constant-width full-tile inner loops.
    assert "i_inner < 4LL" in c_src
    assert "r_inner < 4LL" in c_src
    assert "loopty_min_i64" not in c_src

    fn = sched.compile("c", verify_readback="strict")
    rng = np.random.default_rng(2026 + int(accumulate) + 10 * (scale_axis + 2))
    for M, N, R in ((0, 5, 3), (16, 12, 8), (17, 13, 7), (31, 9, 5), (100, 11, 3)):
        A = rng.standard_normal((M, N))
        X = rng.standard_normal((N, R))
        scale_len = M if scale_axis == 0 else R
        out_scale = rng.standard_normal(scale_len)
        Y0 = (
            rng.standard_normal((M, R))
            if accumulate
            else np.full((M, R), np.nan, dtype=np.float64)
        )
        Y_got = Y0.copy()
        fn(A, X, Y_got, out_scale)
        mv = A @ X
        scaled = (
            out_scale[:, None] * mv if scale_axis == 0 else mv * out_scale[None, :]
        )
        Y_ref = (Y0 + scaled) if accumulate else scaled
        if M * R > 0:
            err = float(np.max(np.abs(Y_got - Y_ref)))
            assert err <= 1e-13, (M, N, R, err)
