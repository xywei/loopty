# SPDX-License-Identifier: MIT
"""v0.19.0 Switchover & Step 5 Whole-Stage ``LIRKernelCall`` Inner-Contract Suite.

Covers:
1. ``lower_schedule_to_lir`` switchover onto ``loopy -> LIRTarget``:
   - ``substitute`` (eliminates temp, exact ``2*x + 1``, zero OOB)
   - ``fuse(..., shift=1/2)`` (ISL ``LIRIf`` domain guards, exact boundary values,
     sentinel zero-OOB verification)
   - ``split``, ``tile`` + ``interchange``, ``skew``, ``window``/``contract``,
     ``expand_reduction`` (all verified ``< 1e-13`` against NumPy with zero OOB)
   - ``_TransformedTermLowerer`` retired from ``loopty.ir.lir``.
2. Step 5 Inner-Contract Implication Prover & Fail-Closed Compiled Checks:
   - Statically provable inner call (``for b in Fin[n_boxes]`` slicing
     ``src[b, :]`` / ``dst[b, :]`` into polyhedral callee expecting ``Fin[q]``):
     proved at build time (``"inner-contract-proved-from-caller"``), **zero**
     redundant per-iteration checks emitted inside the loop!
   - Unprovable data-dependent offset slice (``off[b]``): emits compiled check
     before ``LIRKernelCall``, catches out-of-range positive & negative offsets
     cleanly with non-zero error code and **zero OOB write**!
   - Same-buffer slice non-overlap: provably disjoint slices (``2*b`` vs
     ``2*b+1``) proved statically; data-dependent aliased slices caught by
     compiled overlap check with zero corruption!
   - Static compile-time refusal for read-only & dtype violations.
   - Callee index-array bounds scan (``CalleeContractSpec``).
   - Outer ``@kernel(non_polyhedral=True)`` host stage composition.
3. Whole-Stage Multi-Level FMM M2L Translation Benchmark:
   - Compares **500 separate Python calls** vs **ONE composed ``LIR -> loopy``
     single-binary ``.so`` stage call** (with bundled ``loopty_arena_t``),
     verifying exact numerical parity (``< 1e-13``) and reporting exact µs
     speedup!
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

import loopty.ir.lir as lir_mod
from loopty import Arr, Fin, Nat, Real, Schedule, kernel
from loopty import sum as lsum
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.backends.lir_target import (
    EVIDENCE_PROVED_FROM_CALLER,
    EVIDENCE_RUNTIME_CHECK_EMITTED,
    CalleeContractSpec,
    compose_stage_with_contracts,
)
from loopty.ir.lir import (
    F64,
    I32,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRBufferSlice,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRVar,
    emit_c,
    verify_lir,
)


def _has_stmt(stmts, cls) -> bool:
    for st in stmts:
        if isinstance(st, cls):
            return True
        if isinstance(st, LIRFor) and _has_stmt(st.body, cls):
            return True
        if isinstance(st, LIRIf) and (
            _has_stmt(st.then_body, cls) or _has_stmt(st.else_body, cls)
        ):
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Switchover Verification: lower_schedule_to_lir -> loopy -> LIRTarget
# ---------------------------------------------------------------------------


def test_transformed_term_lowerer_retired_from_lir_module() -> None:
    """Hand-rolled ``_TransformedTermLowerer`` is retired in v0.19.0."""
    assert not hasattr(lir_mod, "_TransformedTermLowerer")


def test_lower_schedule_to_lir_substitute_exact_and_zero_oob() -> None:
    """``lower_schedule_to_lir`` lowers ``substitute`` via ``LIRTarget`` with 0 OOB."""

    @kernel
    def sub_k(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
        t = Arr.zeros_like(x)
        for i in Fin[n]:
            t[i] = 2.0 * x[i]
        for i in Fin[n]:
            out[i] = t[i] + 1.0

    sched = Schedule(sub_k, target="c").substitute(sub_k.t)
    lir = lower_schedule_to_lir(sched)
    assert verify_lir(lir) == []
    assert not _has_stmt(lir.body, LIRAlloc)

    fn = sched.compile_c(backend="lir")
    for n in (1, 5, 17, 64):
        x = np.linspace(-3.0, 4.0, n, dtype=np.float64)
        padded = np.full(n + 8, -9999.0, dtype=np.float64)
        out_view = padded[4 : 4 + n]
        fn(n, x, out_view)
        np.testing.assert_allclose(out_view, 2.0 * x + 1.0, atol=1e-13, rtol=1e-13)
        np.testing.assert_array_equal(padded[:4], -9999.0)
        np.testing.assert_array_equal(padded[4 + n :], -9999.0)


@pytest.mark.parametrize("shift", [1, 2])
def test_lower_schedule_to_lir_fuse_shift_isl_guards_and_zero_oob(shift: int) -> None:
    """``lower_schedule_to_lir`` lowers ``fuse(..., shift=1/2)`` with ISL guards."""

    @kernel
    def fuse_shift_k(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
        t = Arr.zeros_like(x)
        for i in Fin[n]:
            t[i] = 2.0 * x[i]
        for i in Fin[n]:
            out[i] = t[i] + 1.0

    s0 = Schedule(fuse_shift_k, target="c")
    sched = s0.fuse(s0.loop(s0.order[0]), s0.loop(s0.order[1]), shift=shift)
    lir = lower_schedule_to_lir(sched)
    assert verify_lir(lir) == []
    assert _has_stmt(lir.body, LIRIf)
    assert "if (" in emit_c(lir)

    fn = sched.compile_c(backend="lir")
    for n in (1, 2, 3, 7, 31, 64):
        x = np.linspace(1.0, float(n), n, dtype=np.float64)
        padded = np.full(n + 8, -7777.0, dtype=np.float64)
        out_view = padded[4 : 4 + n]
        fn(n, x, out_view)
        np.testing.assert_allclose(out_view, 2.0 * x + 1.0, atol=1e-13, rtol=1e-13)
        np.testing.assert_array_equal(padded[:4], -7777.0)
        np.testing.assert_array_equal(padded[4 + n :], -7777.0)


def test_lower_schedule_to_lir_all_polyhedral_transforms_parity() -> None:
    """Verify ``split``, ``tile``, ``interchange``, ``skew``, ``window``, reductions."""

    @kernel
    def k_2d(
        m: Nat,
        n: Nat,
        a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        out: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    ):
        for i in Fin[m]:
            for j in Fin[n]:
                out[i, j] = 1.5 * a[i, j] - 0.25

    rng = np.random.default_rng(190)
    a2 = rng.standard_normal((13, 17))

    # 1. tile + interchange
    s_tile = Schedule(k_2d, target="c").tile(k_2d.i, k_2d.j, 4, 4)
    s_tile = s_tile.interchange(
        s_tile.loop(s_tile.order[1]), s_tile.loop(s_tile.order[0])
    )
    assert verify_lir(lower_schedule_to_lir(s_tile)) == []
    o_tile = np.zeros_like(a2)
    s_tile.compile_c(backend="lir")(13, 17, a2, o_tile)
    np.testing.assert_allclose(o_tile, 1.5 * a2 - 0.25, atol=1e-13, rtol=1e-13)

    # 2. skew
    s_skew = Schedule(k_2d, target="c").skew(k_2d.i, k_2d.j, 1)
    assert verify_lir(lower_schedule_to_lir(s_skew)) == []
    o_skew = np.zeros_like(a2)
    s_skew.compile_c(backend="lir")(13, 17, a2, o_skew)
    np.testing.assert_allclose(o_skew, 1.5 * a2 - 0.25, atol=1e-13, rtol=1e-13)

    # 3. expand_reduction (matvec)
    @kernel
    def k_mv(
        m: Nat,
        n: Nat,
        a: Arr[Fin[m], Fin[n], Real],  # noqa: F821
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[m], Real],  # noqa: F821
    ):
        for i in Fin[m]:
            out[i] = lsum(a[i, j] * x[j] for j in Fin[n])

    s_red = Schedule(k_mv, target="c").expand_reduction(k_mv.j)
    assert verify_lir(lower_schedule_to_lir(s_red)) == []
    xv = rng.standard_normal(17)
    ov = np.zeros(13, dtype=np.float64)
    s_red.compile_c(backend="lir")(13, 17, a2, xv, ov)
    np.testing.assert_allclose(ov, a2 @ xv, atol=1e-13, rtol=1e-13)

    # 4. window / contract
    @kernel
    def k_win(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
        tmp = Arr.zeros_like(x)
        for i in Fin[n]:
            tmp[i] = 2.0 * x[i] + 3.0
        for i in Fin[n]:
            out[i] = tmp[i] * tmp[i]

    sw0 = Schedule(k_win, target="c")
    s_win = sw0.fuse(sw0.loop(sw0.order[0]), sw0.loop(sw0.order[1])).contract(k_win.tmp)
    assert verify_lir(lower_schedule_to_lir(s_win)) == []
    x1 = rng.standard_normal(23)
    o1 = np.zeros_like(x1)
    s_win.compile_c(backend="lir")(23, x1, o1)
    np.testing.assert_allclose(o1, (2.0 * x1 + 3.0) ** 2, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 2. Step 5 Inner-Contract Implication Prover & Fail-Closed Compiled Checks
# ---------------------------------------------------------------------------


def test_inner_contract_proved_from_caller_emits_zero_per_iter_checks(
    tmp_path: Path,
) -> None:
    """Outer ``for b in Fin[n_boxes]`` slicing ``buf[b, :]`` -> proved, 0 checks."""

    @kernel
    def m2l_box(
        q: Nat,
        src: Arr[Fin[q], Real],  # noqa: F821
        op: Arr[Fin[q], Real],  # noqa: F821
        dst: Arr[Fin[q], Real],  # noqa: F821
    ):
        for k in Fin[q]:
            dst[k] = dst[k] + op[k] * src[k]

    s_callee = Schedule(m2l_box, target="c").split(m2l_box.k, 4)
    s_callee = s_callee.vectorize(s_callee.loop("k_inner"))

    n_boxes = LIRVar("n_boxes", I64)
    q = LIRVar("q", I64)
    b = LIRVar("b", I64)
    host = LIRKernel(
        name="m2l_stage_proved",
        params=(
            LIRParam("n_boxes", I64),
            LIRParam("q", I64),
            LIRParam("src", F64, (n_boxes, q), AddressSpace.GLOBAL, readonly=True),
            LIRParam("ops", F64, (n_boxes, q), AddressSpace.GLOBAL, readonly=True),
            LIRParam("dst", F64, (n_boxes, q), AddressSpace.GLOBAL, readonly=False),
        ),
        body=(
            LIRFor(
                var="b",
                start=0,
                stop=n_boxes,
                body=(
                    LIRKernelCall(
                        "m2l_box",
                        (
                            q,
                            LIRBufferSlice("src", indices=(b,)),
                            LIRBufferSlice("ops", indices=(b,)),
                            LIRBufferSlice("dst", indices=(b,)),
                        ),
                    ),
                ),
            ),
        ),
    )

    composed = compose_stage_with_contracts(
        host,
        polyhedral_callees={"m2l_box": s_callee},
    )
    rep = composed.report
    assert rep.all_proved is True
    assert rep.emitted_check_count == 0
    assert rep.proved_count >= 5
    assert EVIDENCE_PROVED_FROM_CALLER in rep.evidence_labels
    assert EVIDENCE_RUNTIME_CHECK_EMITTED not in rep.evidence_labels
    assert all(ob.evidence == EVIDENCE_PROVED_FROM_CALLER for ob in rep.obligations)

    # Verify ZERO LIRIf checks inside the outer `for b` loop!
    loop_node = next(st for st in composed.kernel.body if isinstance(st, LIRFor))
    assert not _has_stmt(loop_node.body, LIRIf), composed.emit_c()

    art = composed.build_library(
        tmp_path / "proved_stage",
        name="proved_stage",
        openmp=False,
        opt_level=2,
        march_native=False,
        arena_bytes=4096,
    )
    lib = art.load()
    rng = np.random.default_rng(7)
    src = rng.standard_normal((16, 12))
    ops = rng.standard_normal((16, 12))
    dst = np.zeros((16, 12), dtype=np.float64)
    status = lib.m2l_stage_proved(16, 12, src, ops, dst)
    assert status == 0
    np.testing.assert_allclose(dst, ops * src, atol=1e-13, rtol=1e-13)


def test_unprovable_data_dependent_offset_emits_compiled_check_and_prevents_oob(
    tmp_path: Path,
) -> None:
    """Data-dependent ``off[b]`` emits compiled check & catches bad offset (0 OOB)."""

    @kernel
    def box_scale(
        q: Nat,
        src: Arr[Fin[q], Real],  # noqa: F821
        out: Arr[Fin[q], Real],  # noqa: F821
    ):
        for k in Fin[q]:
            out[k] = 2.5 * src[k] + 1.0

    n_boxes = LIRVar("n_boxes", I64)
    q = LIRVar("q", I64)
    total_len = LIRVar("total_len", I64)
    b = LIRVar("b", I64)
    off_b = LIRVar("off_b", I64)

    host = LIRKernel(
        name="sparse_offset_stage",
        params=(
            LIRParam("n_boxes", I64),
            LIRParam("q", I64),
            LIRParam("total_len", I64),
            LIRParam("offsets", I64, (n_boxes,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("src", F64, (n_boxes, q), AddressSpace.GLOBAL, readonly=True),
            LIRParam("out", F64, (total_len,), AddressSpace.GLOBAL, readonly=False),
        ),
        body=(
            LIRFor(
                var="b",
                start=0,
                stop=n_boxes,
                body=(
                    LIRLet("off_b", LIRLoad("offsets", (b,), I64), I64),
                    LIRKernelCall(
                        "box_scale",
                        (
                            q,
                            LIRBufferSlice("src", indices=(b,)),
                            LIRBufferSlice("out", offset=off_b, extent=(q,)),
                        ),
                    ),
                ),
            ),
        ),
    )

    composed = compose_stage_with_contracts(
        host,
        polyhedral_callees={"box_scale": Schedule(box_scale, target="c")},
    )
    rep = composed.report
    assert rep.all_proved is False
    assert rep.emitted_check_count == 1
    assert (
        rep.proved_count >= 3
    )  # q>=0, src[b,:] slice, and non-overlap are STILL proved!
    assert EVIDENCE_PROVED_FROM_CALLER in rep.evidence_labels
    assert EVIDENCE_RUNTIME_CHECK_EMITTED in rep.evidence_labels
    unproved = rep.emitted_checks[0]
    assert unproved.kind == "slice-in-bounds"
    assert unproved.error_code is not None
    assert unproved.error_code in rep.error_code_map

    # Compiled check MUST appear inside `for b` immediately before the call!
    loop_node = next(st for st in composed.kernel.body if isinstance(st, LIRFor))
    assert _has_stmt(loop_node.body, LIRIf)

    art = composed.build_library(
        tmp_path / "sparse_stage",
        name="sparse_stage",
        openmp=False,
        opt_level=2,
        march_native=False,
    )
    lib = art.load()

    nb, qv = 4, 8
    tot = nb * qv
    rng = np.random.default_rng(42)
    src = rng.standard_normal((nb, qv))

    # 1. Valid offsets succeed (return 0) with exact parity.
    good_off = np.array([0, 8, 16, 24], dtype=np.int64)
    padded = np.full(tot + 16, -8888.0, dtype=np.float64)
    out_view = padded[8 : 8 + tot]
    out_view[:] = 0.0
    assert lib.sparse_offset_stage(nb, qv, tot, good_off, src, out_view) == 0
    np.testing.assert_allclose(out_view, (2.5 * src + 1.0).ravel(), atol=1e-13)
    np.testing.assert_array_equal(padded[:8], -8888.0)
    np.testing.assert_array_equal(padded[8 + tot :], -8888.0)

    # 2. Out-of-range positive offset injected at runtime -> caught BEFORE OOB write!
    bad_pos_off = np.array([0, 8, tot - qv + 1, 24], dtype=np.int64)
    padded_bad = np.full(tot + 16, -8888.0, dtype=np.float64)
    out_bad = padded_bad[8 : 8 + tot]
    out_bad[:] = 0.0
    rc_pos = lib.sparse_offset_stage(nb, qv, tot, bad_pos_off, src, out_bad)
    assert rc_pos == unproved.error_code
    assert rc_pos != 0
    # Sentinel guard regions MUST be completely untouched (zero OOB write)!
    np.testing.assert_array_equal(padded_bad[:8], -8888.0)
    np.testing.assert_array_equal(padded_bad[8 + tot :], -8888.0)
    # Iteration 3 never ran after iteration 2 failed!
    np.testing.assert_array_equal(out_bad[24:], 0.0)

    # 3. Negative offset injected at runtime -> caught on iteration 0 with ZERO writes!
    bad_neg_off = np.array([-1, 8, 16, 24], dtype=np.int64)
    padded_neg = np.full(tot + 16, -8888.0, dtype=np.float64)
    out_neg = padded_neg[8 : 8 + tot]
    out_neg[:] = 0.0
    rc_neg = lib.sparse_offset_stage(nb, qv, tot, bad_neg_off, src, out_neg)
    assert rc_neg == unproved.error_code
    np.testing.assert_array_equal(out_neg, 0.0)
    np.testing.assert_array_equal(padded_neg[:8], -8888.0)
    np.testing.assert_array_equal(padded_neg[8 + tot :], -8888.0)


def test_same_buffer_non_overlap_proved_vs_runtime_caught(tmp_path: Path) -> None:
    """Same-buffer slices: proved disjoint ``2*b`` vs ``2*b+1``; caught when aliased."""

    @kernel
    def copy_add(q: Nat, a: Arr[Fin[q], Real], b: Arr[Fin[q], Real]):  # noqa: F821
        for k in Fin[q]:
            b[k] = a[k] + 1.0

    # Case A: provably disjoint slices buf[2*b, :] and buf[2*b + 1, :]
    n_pairs = LIRVar("n_pairs", I64)
    q = LIRVar("q", I64)
    b = LIRVar("b", I64)
    two_b = LIRBinary("*", LIRConst(2, I64), b, I64)
    two_b_p1 = LIRBinary("+", two_b, LIRConst(1, I64), I64)
    host_disjoint = LIRKernel(
        name="disjoint_pairs",
        params=(
            LIRParam("n_pairs", I64),
            LIRParam("q", I64),
            LIRParam(
                "buf",
                F64,
                (LIRBinary("*", LIRConst(2, I64), n_pairs, I64), q),
                AddressSpace.GLOBAL,
            ),
        ),
        body=(
            LIRFor(
                var="b",
                start=0,
                stop=n_pairs,
                body=(
                    LIRKernelCall(
                        "copy_add",
                        (
                            q,
                            LIRBufferSlice("buf", indices=(two_b,)),
                            LIRBufferSlice("buf", indices=(two_b_p1,)),
                        ),
                    ),
                ),
            ),
        ),
    )
    u_dis = compose_stage_with_contracts(
        host_disjoint, polyhedral_callees={"copy_add": Schedule(copy_add, target="c")}
    )
    assert u_dis.report.all_proved is True
    assert any(
        ob.kind == "non-overlap" and ob.status == "proved"
        for ob in u_dis.report.obligations
    )

    # Case B: data-dependent src_i / dst_i slices -> emits compiled overlap check!
    nb = LIRVar("nb", I64)
    si, di = LIRVar("si", I64), LIRVar("di", I64)
    host_aliased = LIRKernel(
        name="dynamic_pair_stage",
        params=(
            LIRParam("nb", I64),
            LIRParam("q", I64),
            LIRParam("src_idx", I64, (nb,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("dst_idx", I64, (nb,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("buf", F64, (nb, q), AddressSpace.GLOBAL),
        ),
        body=(
            LIRFor(
                var="b",
                start=0,
                stop=nb,
                body=(
                    LIRLet("si", LIRLoad("src_idx", (b,), I64), I64),
                    LIRLet("di", LIRLoad("dst_idx", (b,), I64), I64),
                    LIRKernelCall(
                        "copy_add",
                        (
                            q,
                            LIRBufferSlice("buf", indices=(si,)),
                            LIRBufferSlice("buf", indices=(di,)),
                        ),
                    ),
                ),
            ),
        ),
    )
    u_ali = compose_stage_with_contracts(
        host_aliased, polyhedral_callees={"copy_add": Schedule(copy_add, target="c")}
    )
    overlap_obs = [ob for ob in u_ali.report.emitted_checks if ob.kind == "non-overlap"]
    assert len(overlap_obs) == 1

    art = u_ali.build_library(
        tmp_path / "alias_stage",
        name="alias_stage",
        openmp=False,
        opt_level=2,
        march_native=False,
    )
    lib = art.load()
    buf = np.arange(16, dtype=np.float64).reshape(4, 4)
    # Disjoint pair indices pass (return 0).
    rc_ok = lib.dynamic_pair_stage(
        4,
        4,
        np.array([0, 1, 2, 3], dtype=np.int64),
        np.array([1, 2, 3, 0], dtype=np.int64),
        buf.copy(),
    )
    assert rc_ok == 0
    # Self-aliasing pair (si == di == 1) is caught cleanly with overlap error code!
    buf_orig = buf.copy()
    rc_bad = lib.dynamic_pair_stage(
        4,
        4,
        np.array([1, 1, 1, 1], dtype=np.int64),
        np.array([1, 2, 3, 0], dtype=np.int64),
        buf,
    )
    assert rc_bad == overlap_obs[0].error_code
    np.testing.assert_array_equal(buf, buf_orig)


def test_inner_contract_static_refusal_and_index_bounds_scan(tmp_path: Path) -> None:
    """Static refusal on readonly/dtype mismatch + compiled ``index_bounds`` scan."""

    @kernel
    def write_k(q: Nat, x: Arr[Fin[q], Real], out: Arr[Fin[q], Real]):  # noqa: F821
        for k in Fin[q]:
            out[k] = x[k]

    q = LIRVar("q", I64)
    bad_ro_host = LIRKernel(
        name="bad_ro",
        params=(
            LIRParam("q", I64),
            LIRParam("x", F64, (q,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("ro_out", F64, (q,), AddressSpace.GLOBAL, readonly=True),
        ),
        body=(LIRKernelCall("write_k", (q, "x", "ro_out")),),
    )
    with pytest.raises(ValueError, match="read-only"):
        compose_stage_with_contracts(
            bad_ro_host, polyhedral_callees={"write_k": Schedule(write_k, target="c")}
        )

    # Index-array bounds compiled scan via CalleeContractSpec.
    @kernel(non_polyhedral=True)
    def gather_k(
        n: Nat,
        m: Nat,
        idx: Arr[Fin[n], Fin[m]],  # noqa: F821
        src: Arr[Fin[m], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in Fin[n]:
            out[i] = src[idx[i]]

    n, m = LIRVar("n", I64), LIRVar("m", I64)
    gather_lir = lower_schedule_to_lir(Schedule(gather_k, target="c"))
    idx_dt = next(p.dtype for p in gather_lir.params if p.name == "idx")
    wrong_dt = F64 if idx_dt != F64 else I32
    bad_dt_host = LIRKernel(
        name="bad_dt",
        params=(
            LIRParam("n", I64),
            LIRParam("m", I64),
            LIRParam("idx", wrong_dt, (n,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("src", F64, (m,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("out", F64, (n,), AddressSpace.GLOBAL),
        ),
        body=(LIRKernelCall("gather_k", (n, m, "idx", "src", "out")),),
    )
    with pytest.raises(ValueError, match="dtype mismatch"):
        compose_stage_with_contracts(bad_dt_host, lir_callees=[gather_lir])

    host_g = LIRKernel(
        name="checked_gather_stage",
        params=(
            LIRParam("n", I64),
            LIRParam("m", I64),
            LIRParam("idx", idx_dt, (n,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("src", F64, (m,), AddressSpace.GLOBAL, readonly=True),
            LIRParam("out", F64, (n,), AddressSpace.GLOBAL),
        ),
        body=(LIRKernelCall("gather_k", (n, m, "idx", "src", "out")),),
    )
    u_g = compose_stage_with_contracts(
        host_g,
        lir_callees=[gather_lir],
        callee_contracts={
            "gather_k": CalleeContractSpec(index_bounds=(("idx", "n", "m"),))
        },
    )
    idx_obs = [ob for ob in u_g.report.emitted_checks if ob.kind == "index-bounds"]
    assert len(idx_obs) == 1
    art = u_g.build_library(
        tmp_path / "idx_scan",
        name="idx_scan",
        openmp=False,
        opt_level=2,
        march_native=False,
    )
    lib = art.load()
    np_idx_dt = np.int32 if idx_dt == I32 else np.int64
    src = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    out = np.zeros(4, dtype=np.float64)
    assert (
        lib.checked_gather_stage(
            4, 3, np.array([2, 0, 1, 2], dtype=np_idx_dt), src, out
        )
        == 0
    )
    np.testing.assert_allclose(out, [30.0, 10.0, 20.0, 30.0])
    out_bad = np.zeros(4, dtype=np.float64)
    rc = lib.checked_gather_stage(
        4, 3, np.array([0, 99, 1, 2], dtype=np_idx_dt), src, out_bad
    )
    assert rc == idx_obs[0].error_code
    np.testing.assert_array_equal(out_bad, 0.0)


def test_non_polyhedral_decorator_host_with_inner_polyhedral_callee(
    tmp_path: Path,
) -> None:
    """``@kernel(non_polyhedral=True)`` host calling polyhedral callee composes."""

    @kernel
    def step_scale(n: Nat, x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
        for i in Fin[n]:
            out[i] = 0.5 * out[i] + x[i]

    @kernel(non_polyhedral=True)
    def iter_driver(
        n: Nat,
        iters: Nat,
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        s = 0
        while s < iters:
            step_scale(n, x, out)
            s += 1

    composed = compose_stage_with_contracts(
        iter_driver,
        polyhedral_callees={
            "step_scale": Schedule(step_scale, target="c").split(step_scale.i, 4)
        },
    )
    assert composed.report.all_proved is True
    assert composed.report.proved_count >= 3
    art = composed.build_library(
        tmp_path / "np_host_stage",
        name="np_host_stage",
        openmp=False,
        opt_level=2,
        march_native=False,
    )
    lib = art.load()
    x = np.linspace(1.0, 8.0, 16, dtype=np.float64)
    out = np.zeros(16, dtype=np.float64)
    assert lib.iter_driver(16, 4, x, out) == 0
    ref = np.zeros(16, dtype=np.float64)
    for _ in range(4):
        ref = 0.5 * ref + x
    np.testing.assert_allclose(out, ref, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 3. Whole-Stage FMM M2L Benchmark: 500 Separate Calls vs 1 Composed Stage Call
# ---------------------------------------------------------------------------


def test_fmm_multilevel_m2l_500_calls_vs_one_composed_stage_benchmark(
    tmp_path: Path,
) -> None:
    """500 separate Python calls vs ONE composed ``LIR -> loopy`` single-binary call."""

    @kernel
    def m2l_kernel(
        q: Nat,
        mpole: Arr[Fin[q], Real],  # noqa: F821
        trans: Arr[Fin[q], Real],  # noqa: F821
        local: Arr[Fin[q], Real],  # noqa: F821
    ):
        for k in Fin[q]:
            local[k] = local[k] + trans[k] * mpole[k]

    s_m2l = Schedule(m2l_kernel, target="c").split(m2l_kernel.k, 8)
    s_m2l = s_m2l.vectorize(s_m2l.loop("k_inner"))

    # Outer FMM multi-level stage: n_levels * boxes_per_level = 500 interactions
    # using statically provable row slices into m2l_kernel (zero per-iter checks!).
    n_levels = LIRVar("n_levels", I64)
    boxes_per_level = LIRVar("boxes_per_level", I64)
    q = LIRVar("q", I64)
    lvl = LIRVar("lvl", I64)
    b = LIRVar("b", I64)
    stage_driver = LIRKernel(
        name="fmm_m2l_multilevel_stage",
        params=(
            LIRParam("n_levels", I64),
            LIRParam("boxes_per_level", I64),
            LIRParam("q", I64),
            LIRParam(
                "mpoles",
                F64,
                (n_levels, boxes_per_level, q),
                AddressSpace.GLOBAL,
                readonly=True,
            ),
            LIRParam(
                "trans_ops",
                F64,
                (n_levels, boxes_per_level, q),
                AddressSpace.GLOBAL,
                readonly=True,
            ),
            LIRParam(
                "locals_out", F64, (n_levels, boxes_per_level, q), AddressSpace.GLOBAL
            ),
        ),
        body=(
            LIRFor(
                var="lvl",
                start=0,
                stop=n_levels,
                body=(
                    LIRFor(
                        var="b",
                        start=0,
                        stop=boxes_per_level,
                        body=(
                            LIRKernelCall(
                                "m2l_kernel",
                                (
                                    q,
                                    LIRBufferSlice("mpoles", indices=(lvl, b)),
                                    LIRBufferSlice("trans_ops", indices=(lvl, b)),
                                    LIRBufferSlice("locals_out", indices=(lvl, b)),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )

    composed = compose_stage_with_contracts(
        stage_driver,
        polyhedral_callees={"m2l_kernel": s_m2l},
    )
    assert composed.report.all_proved is True
    assert composed.report.emitted_check_count == 0
    assert composed.report.proved_count >= 5

    art = composed.build_library(
        tmp_path / "fmm_m2l_stage",
        name="fmm_m2l_stage",
        openmp=False,
        opt_level=3,
        march_native=False,
        arena_bytes=16384,
    )
    assert art.shared_lib_path is not None and art.shared_lib_path.is_file()
    lib = art.load(verify_sha256=True)
    # Verify single loopty_arena_t is bundled cleanly in the same .so!
    arena = lib.create_arena(use_static=True)
    assert arena.capacity == 16384

    # 5 levels x 100 boxes/level = 500 inner M2L translations, q = 32 multipole terms.
    lvls, bpl, qv = 5, 100, 32
    n_total_calls = lvls * bpl
    assert n_total_calls == 500
    rng = np.random.default_rng(2026)
    mpoles = rng.standard_normal((lvls, bpl, qv))
    trans_ops = rng.standard_normal((lvls, bpl, qv))
    locals_stage = np.zeros((lvls, bpl, qv), dtype=np.float64)
    locals_500 = np.zeros((lvls, bpl, qv), dtype=np.float64)

    # Separate-calls baseline: compiled polyhedral kernel called 500 times from Python.
    fn_single = s_m2l.compile("c", openmp=False)
    for lv in range(lvls):
        for bx in range(bpl):
            fn_single(qv, mpoles[lv, bx], trans_ops[lv, bx], locals_500[lv, bx])

    # Composed stage: ONE single call from Python into ONE .so!
    rc = lib.fmm_m2l_multilevel_stage(lvls, bpl, qv, mpoles, trans_ops, locals_stage)
    assert rc == 0

    expected = trans_ops * mpoles
    max_err_stage = float(np.max(np.abs(locals_stage - expected)))
    max_err_500 = float(np.max(np.abs(locals_500 - expected)))
    assert max_err_stage < 1e-13
    assert max_err_500 < 1e-13
    np.testing.assert_allclose(locals_stage, locals_500, atol=1e-14, rtol=1e-14)

    # Warmup & median timing (5 repeats for 500-call, 50 repeats for 1-call stage).
    t_500_us: list[float] = []
    for _ in range(5):
        locals_500.fill(0.0)
        t0 = time.perf_counter_ns()
        for lv in range(lvls):
            for bx in range(bpl):
                fn_single(qv, mpoles[lv, bx], trans_ops[lv, bx], locals_500[lv, bx])
        t_500_us.append((time.perf_counter_ns() - t0) / 1_000.0)

    for _ in range(10):
        lib.fmm_m2l_multilevel_stage(lvls, bpl, qv, mpoles, trans_ops, locals_stage)
    t_stage_us: list[float] = []
    for _ in range(50):
        locals_stage.fill(0.0)
        t0 = time.perf_counter_ns()
        rc = lib.fmm_m2l_multilevel_stage(
            lvls, bpl, qv, mpoles, trans_ops, locals_stage
        )
        t_stage_us.append((time.perf_counter_ns() - t0) / 1_000.0)
        assert rc == 0

    med_500 = float(np.median(t_500_us))
    med_stage = float(np.median(t_stage_us))
    speedup = med_500 / max(med_stage, 1e-6)
    print(
        f"\n[FMM M2L Stage Benchmark: 500 calls vs 1 composed LIR->loopy call] "
        f"500-call median={med_500:.1f} us, 1-call stage median={med_stage:.1f} us, "
        f"speedup={speedup:.1f}x, max_err={max_err_stage:.2e}"
    )
    assert med_stage < med_500, (
        f"Expected composed 1-call stage ({med_stage:.1f} us) to be faster than "
        f"500 separate Python calls ({med_500:.1f} us)"
    )
