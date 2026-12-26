# ruff: noqa: F821
"""Regression tests for xywei/loopty#992: MPI halo & attention window soundness."""

from __future__ import annotations

import re

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    Nat,
    Real,
    Schedule,
    Scratch,
    Where,
    dims,
    kernel,
    reduce_sum,
)
from loopty.backends.c_isa_simd import (
    compile_c_bf16_flash_attention,
    decode_bf16_u16,
    encode_bf16_u16,
)
from loopty.math import exp
from loopty.pipeline.mpi import (
    MPIPartitionError,
    compute_halo_regions,
    verify_mpi_partition,
)
from loopty.pipeline.mpi_nd import (
    CartesianProcessGrid,
    DomainDecompositionND,
    HaloExchangeND,
)
from loopty.verify.decided import (
    Cause,
    Outcome,
    UndecidedBuild,
    UndecidedFact,
    strict,
    waive,
)
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

n, nx, ny, n_in, n_out = dims("n nx ny n_in n_out")
nb, nh, nseq, dhead = dims("nb nh nseq dhead")


# {{{ 1D / 2D MPI test kernels


@kernel
def stencil_1d_5pt(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    """Clamped 1D 5-point stencil reading 2 cells to each side."""
    for i in y.dom:
        im2 = i - 2 if i >= 2 else 0
        im1 = i - 1 if i >= 1 else 0
        ip1 = i + 1 if i + 1 < n else n - 1
        ip2 = i + 2 if i + 2 < n else n - 1
        if (
            (im2 >= 0)
            & (im2 < n)
            & (im1 >= 0)
            & (im1 < n)
            & (ip1 >= 0)
            & (ip1 < n)
            & (ip2 >= 0)
            & (ip2 < n)
        ):
            y[i] = (
                0.0625 * x[im2]
                + 0.25 * x[im1]
                + 0.375 * x[i]
                + 0.25 * x[ip1]
                + 0.0625 * x[ip2]
            )


@kernel
def stencil_1d_asym_1_2(
    x: Arr[Fin[n], Real],
    coeff: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    """Asymmetric 1D stencil requiring halo=(1, 2) on x and (0, 0) on coeff."""
    for i in y.dom:
        im1 = i - 1 if i >= 1 else 0
        ip1 = i + 1 if i + 1 < n else n - 1
        ip2 = i + 2 if i + 2 < n else n - 1
        if (
            (im1 >= 0)
            & (im1 < n)
            & (ip1 >= 0)
            & (ip1 < n)
            & (ip2 >= 0)
            & (ip2 < n)
        ):
            y[i] = coeff[i] * (0.2 * x[im1] + 0.5 * x[i] + 0.2 * x[ip1] + 0.1 * x[ip2])


@kernel
def stencil_1d_periodic_3pt(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    """Periodic 1D 3-point stencil."""
    for i in y.dom:
        im1 = i - 1 if i > 0 else n - 1
        ip1 = i + 1 if i + 1 < n else 0
        if (im1 >= 0) & (im1 < n) & (ip1 >= 0) & (ip1 < n):
            y[i] = 0.25 * x[im1] + 0.5 * x[i] + 0.25 * x[ip1]


@kernel
def stencil_1d_offset_3pt(
    x: Arr[Fin[n_in], Real],
    y: Arr[Fin[n_out], Real],
    left_halo: Nat,
):
    """Explicit halo-offset 3-point stencil."""
    for j in y.dom:
        k_raw = j + left_halo
        k = k_raw if k_raw < n_in else n_in - 1
        km1 = k - 1 if k > 0 else 0
        kp1 = k + 1 if k + 1 < n_in else n_in - 1
        if (
            (km1 >= 0)
            & (km1 < n_in)
            & (k >= 0)
            & (k < n_in)
            & (kp1 >= 0)
            & (kp1 < n_in)
        ):
            y[j] = 0.25 * x[km1] + 0.5 * x[k] + 0.25 * x[kp1]


@kernel
def running_sum_1d(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    """Prefix / running sum carrying a cross-iteration dependence along axis 0."""
    for i in y.dom:
        if i == 0:
            y[i] = x[i]
        else:
            y[i] = y[i - 1] + x[i]


@kernel
def running_sum_2d_axis0(
    x: Arr[Fin[nx], Fin[ny], Real],
    y: Arr[Fin[nx], Fin[ny], Real],
):
    """2D running sum carrying a dependence along axis 0 only (axis 1 independent)."""
    for i, j in y.dom:
        if i == 0:
            y[i, j] = x[i, j]
        else:
            y[i, j] = y[i - 1, j] + x[i, j]


@kernel
def gather_1d_non_affine(
    x: Arr[Fin[n], Real],
    idx: Arr[Fin[n], Fin[n]],
    y: Arr[Fin[n], Real],
):
    """Non-affine indirect read along the divided axis."""
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def stencil_2d_rad2(
    u: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[nx], Fin[ny], Real],
):
    """2D cross stencil of radius 2 along both axes (requires halo >= 2)."""
    for i, j in out.dom:
        if (i >= 2) & (i + 2 < nx) & (j >= 2) & (j + 2 < ny):
            out[i, j] = 0.2 * u[i, j] + 0.1 * (
                u[i - 2, j]
                + u[i - 1, j]
                + u[i + 1, j]
                + u[i + 2, j]
                + u[i, j - 2]
                + u[i, j - 1]
                + u[i, j + 1]
                + u[i, j + 2]
            )
        else:
            out[i, j] = u[i, j]


@kernel
def stencil_2d_9pt_box(
    u: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[nx], Fin[ny], Real],
):
    """2D 9-point box stencil requiring corner ghosts when both axes are split."""
    for i, j in out.dom:
        if (i >= 1) & (i + 1 < nx) & (j >= 1) & (j + 1 < ny):
            out[i, j] = (
                0.4 * u[i, j]
                + 0.1 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])
                + 0.05
                * (
                    u[i - 1, j - 1]
                    + u[i - 1, j + 1]
                    + u[i + 1, j - 1]
                    + u[i + 1, j + 1]
                )
            )
        else:
            out[i, j] = u[i, j]


@kernel
def gather_2d_non_affine(
    x: Arr[Fin[nx], Fin[ny], Real],
    idx: Arr[Fin[nx], Fin[ny], Fin[nx]],
    y: Arr[Fin[nx], Fin[ny], Real],
):
    """2D kernel with a non-affine read along axis 0."""
    for i, j in y.dom:
        y[i, j] = x[idx[i, j], j]


# }}}


# {{{ 1. 1D distribute_mpi halo width soundness (#992)


def test_1d_stencil_narrow_halo_refused_with_witness_and_wide_halo_exact() -> None:
    """5-pt stencil (radius 2) is refused for halo=(1, 1) and exact for (2, 2)."""
    sched = Schedule(stencil_1d_5pt)

    # Narrow halo=(1, 1) must be refused immediately with a concrete index witness.
    with pytest.raises(MPIPartitionError) as excinfo:
        sched.distribute_mpi(axis=0, halo=(1, 1))
    msg = str(excinfo.value)
    assert "x[i - 2]" in msg or "x[i + 2]" in msg
    assert "offset -2" in msg or "offset +2" in msg
    assert "declared halo (1, 1)" in msg

    # Direct verify_mpi_partition(..., schedule=...) must also refuse.
    part_narrow = compute_halo_regions(20, 2, halo=(1, 1))
    with pytest.raises(MPIPartitionError, match="outside declared MPI halo"):
        verify_mpi_partition(part_narrow, schedule=sched)

    # Matching halo=(2, 2) is proved DECIDED and matches single-rank bit-exact on P=2.
    dsched = sched.distribute_mpi(axis=0, halo=(2, 2), backend="native_c")
    fact = dsched.verify(total_size=32, comm_size=2)
    assert fact.status == Status.DECIDED
    assert fact.outcome == Outcome.PROVED
    assert fact.provenance["halo_sufficiency"] == "proved"
    assert fact.provenance["required_halo"] == (2, 2)
    assert fact.provenance["carried_dependence"] is False

    rng = np.random.default_rng(99201)
    x = rng.standard_normal(32)
    y_ref = np.full(32, np.nan)
    sched.compile_c()(x=x, y=y_ref)
    out, _stats = dsched.run_global_loopback(2, inputs={"x": x})
    np.testing.assert_array_equal(out["y"], y_ref)


def test_1d_asymmetric_periodic_and_offset_halo_checks() -> None:
    """Asymmetric, selective halo_inputs, periodic, and halo_offset_arg checks."""
    # Asymmetric [-1, +2]: halo=(1, 1) refused, halo=(1, 2) accepted.
    asym = Schedule(stencil_1d_asym_1_2)
    with pytest.raises(MPIPartitionError, match="offset \\+2"):
        asym.distribute_mpi(axis=0, halo=(1, 1))
    d_asym = asym.distribute_mpi(
        axis=0,
        halo=(1, 2),
        distributed_inputs=("x", "coeff"),
        halo_inputs=("x",),
    )
    assert d_asym.halo_fact.status == Status.DECIDED

    # Omitting x from halo_inputs while x is read at i-1 / i+2 must be refused!
    with pytest.raises(MPIPartitionError, match="outside declared MPI halo"):
        asym.distribute_mpi(
            axis=0,
            halo=(1, 2),
            distributed_inputs=("x", "coeff"),
            halo_inputs=("coeff",),
        )

    # Periodic 3-pt stencil: non-periodic halo=(1, 1) and periodic halo=(0, 0) refuse;
    # periodic halo=(1, 1) is accepted.
    per = Schedule(stencil_1d_periodic_3pt)
    with pytest.raises(MPIPartitionError, match="outside declared MPI halo"):
        per.distribute_mpi(axis=0, halo=(1, 1), periodic=False)
    with pytest.raises(MPIPartitionError, match="outside declared MPI halo"):
        per.distribute_mpi(axis=0, halo=(0, 0), periodic=True)
    d_per = per.distribute_mpi(axis=0, halo=(1, 1), periodic=True)
    assert d_per.verify(total_size=24, comm_size=2).status == Status.DECIDED

    # Explicit halo_offset_arg stencil: halo=(0, 0) refused; halo=(1, 1) accepted.
    off = Schedule(stencil_1d_offset_3pt)
    with pytest.raises(MPIPartitionError, match="outside declared MPI halo"):
        off.distribute_mpi(axis=0, halo=(0, 0), halo_offset_arg="left_halo")
    d_off = off.distribute_mpi(axis=0, halo=(1, 1), halo_offset_arg="left_halo")
    assert d_off.verify(total_size=24, comm_size=2).status == Status.DECIDED


# }}}


# {{{ 2. Loop-carried dependence along divided axis (#992)


@pytest.mark.parametrize("halo", [(0, 0), (1, 0), (4, 4)])
def test_running_sum_along_divided_axis_refused_for_any_halo(
    halo: tuple[int, int],
) -> None:
    """Running sum y[i] = y[i-1] + x[i] along divided axis is always refused."""
    sched = Schedule(running_sum_1d)
    with pytest.raises(MPIPartitionError, match="loop-carried dependence") as excinfo:
        sched.distribute_mpi(axis=0, halo=halo)
    assert "axis 0" in str(excinfo.value)

    part = compute_halo_regions(16, 2, halo=halo)
    with pytest.raises(MPIPartitionError, match="loop-carried dependence"):
        verify_mpi_partition(part, schedule=sched)


def test_2d_running_sum_refused_on_carried_axis_accepted_on_independent_axis() -> None:
    """2D recurrence along axis 0 refuses axis=0 split but allows axis=1 split."""
    sched = Schedule(running_sum_2d_axis0)

    with pytest.raises(MPIPartitionError, match="loop-carried dependence"):
        sched.distribute_mpi(axis=0, halo=(1, 0))

    dsched = sched.distribute_mpi(axis=1, halo=(0, 0), backend="native_c")
    fact = dsched.verify(total_size=12, comm_size=2)
    assert fact.status == Status.DECIDED
    assert fact.provenance["carried_dependence"] is False

    rng = np.random.default_rng(99202)
    x = rng.standard_normal((8, 12))
    y_ref = np.full_like(x, np.nan)
    sched.compile_c()(x=x, y=y_ref)
    out, _ = dsched.run_global_loopback(2, inputs={"x": x})
    np.testing.assert_allclose(out["y"], y_ref, rtol=0.0, atol=1e-14)


# }}}


# {{{ 3. Non-affine subscripts -> UNDECIDED (S2 warning / strict / waive) (#992)


def test_non_affine_subscript_is_undecided_not_decided_and_supports_strict_waive() -> (
    None
):
    """Non-affine read along divided axis is UNDECIDED (not_affine), never DECIDED."""
    sched = Schedule(gather_1d_non_affine)
    dsched = sched.distribute_mpi(axis=0, halo=(0, 0), backend="native_c")

    # 1. Both halo_fact and verify() report Status.ASSUMED / UNDECIDED (not_affine).
    hf = dsched.halo_fact
    assert hf is not None
    assert hf.status == Status.ASSUMED
    assert hf.status != Status.DECIDED
    assert hf.outcome == Outcome.UNDECIDED
    assert hf.undecided is not None
    assert hf.undecided.cause == Cause.NOT_AFFINE
    assert hf.undecided.code == "not_affine"

    vfact = dsched.verify(total_size=16, comm_size=2)
    assert vfact.status == Status.ASSUMED
    assert vfact.status != Status.DECIDED
    assert vfact.outcome == Outcome.UNDECIDED
    assert vfact.undecided is not None
    assert vfact.undecided.cause == Cause.NOT_AFFINE
    assert vfact.undecided.code == "not_affine"
    assert vfact.provenance["halo_sufficiency"] == "assumed"

    # Prepare local-only identity permutation so loopback execution is well-defined.
    n_val = 16
    rng = np.random.default_rng(99203)
    x = rng.standard_normal(n_val)
    idx_local = np.arange(n_val // 2, dtype=np.int64)
    idx_global = np.concatenate([idx_local, idx_local])

    # 2. Strict mode refuses unwaived execution (schedule toggle, context, or kwarg).
    strict_dsched = Schedule(
        gather_1d_non_affine, strict_soundness=True
    ).distribute_mpi(axis=0, halo=(0, 0), backend="native_c")
    with pytest.raises(UndecidedBuild, match=re.escape(hf.id)):
        strict_dsched.run_global_loopback(2, inputs={"x": x, "idx": idx_global})

    with strict(), pytest.raises(UndecidedBuild, match=re.escape(hf.id)):
        dsched.compiled()

    with pytest.raises(UndecidedBuild, match=re.escape(hf.id)):
        dsched.run_global_loopback(
            2, inputs={"x": x, "idx": idx_global}, strict_soundness=True
        )

    # 3. Explicit waive() (context manager or method) accepts under strict mode.
    with strict(), waive(hf.id, reason="indices are local to each rank"):
        out_ctx, _ = strict_dsched.run_global_loopback(
            2, inputs={"x": x, "idx": idx_global}
        )
    np.testing.assert_array_equal(out_ctx["y"], x)

    waived_dsched = strict_dsched.waive(hf.id, reason="indices are local to each rank")
    out_meth, _ = waived_dsched.run_global_loopback(
        2, inputs={"x": x, "idx": idx_global}
    )
    np.testing.assert_array_equal(out_meth["y"], x)

    # Waiving by verify()'s partition fact id also works seamlessly.
    with strict(), waive(vfact.id, reason="verified externally"):
        out_vwaive, _ = strict_dsched.run_global_loopback(
            2, inputs={"x": x, "idx": idx_global}
        )
    np.testing.assert_array_equal(out_vwaive["y"], x)

    # 4. Non-strict mode emits an UndecidedFact warning (never silent).
    from loopty.verify.decided import _SAID

    _SAID.discard((hf.id, hf.where))
    with pytest.warns(UndecidedFact, match="not affine"):
        dsched.compiled()


# }}}


# {{{ 4. N-D pipeline/mpi_nd.py halo, corner, dependence & non-affine soundness


def test_nd_halo_width_corner_dependence_and_non_affine_soundness() -> None:
    """N-D verify_partition_nd and HaloExchangeND enforce all soundness checks."""
    grid_2x2 = CartesianProcessGrid((2, 2), periodic=False)

    # 4a. Radius-2 2D stencil with halo=1 -> REFUSED; with halo=2 -> ACCEPTED & exact!
    sched_rad2 = Schedule(stencil_2d_rad2)
    decomp_narrow = DomainDecompositionND((16, 16), grid_2x2, halo=1)
    with pytest.raises(MPIPartitionError, match="outside declared MPI halo"):
        decomp_narrow.verify_partition_nd(schedule=sched_rad2)

    ex_narrow = HaloExchangeND(decomp_narrow)
    u = np.random.default_rng(99204).standard_normal((16, 16))
    with pytest.raises(MPIPartitionError, match="outside declared MPI halo"):
        ex_narrow.run_global_loopback(sched_rad2, inputs={"u": u})

    decomp_ok = DomainDecompositionND((16, 16), grid_2x2, halo=2)
    fact_ok = decomp_ok.verify_partition_nd(schedule=sched_rad2)
    assert fact_ok.status == Status.DECIDED
    assert fact_ok.provenance["halo_sufficiency"] == "proved"

    ref = np.full_like(u, np.nan)
    sched_rad2.compile_c()(u=u, out=ref)
    out_nd, _ = HaloExchangeND(decomp_ok).run_global_loopback(
        sched_rad2, inputs={"u": u}
    )
    np.testing.assert_array_equal(out_nd["out"], ref)

    # 4b. 2D 9-pt box stencil with include_corners=False -> REFUSED; True -> ACCEPTED!
    sched_9pt = Schedule(stencil_2d_9pt_box)
    decomp_no_corners = DomainDecompositionND(
        (16, 16), grid_2x2, halo=1, include_corners=False
    )
    with pytest.raises(MPIPartitionError, match="include_corners=True"):
        decomp_no_corners.verify_partition_nd(schedule=sched_9pt)
    with pytest.raises(MPIPartitionError, match="include_corners=True"):
        HaloExchangeND(decomp_no_corners).run_global_loopback(
            sched_9pt, inputs={"u": u}
        )

    decomp_corners = DomainDecompositionND(
        (16, 16), grid_2x2, halo=1, include_corners=True
    )
    fact_9pt = decomp_corners.verify_partition_nd(schedule=sched_9pt)
    assert fact_9pt.status == Status.DECIDED

    # 4c. 2D running sum along axis 0: refused on (2, 2), accepted on (1, 2).
    sched_rsum2 = Schedule(running_sum_2d_axis0)
    with pytest.raises(MPIPartitionError, match="loop-carried dependence"):
        decomp_narrow.verify_partition_nd(schedule=sched_rsum2)
    with pytest.raises(MPIPartitionError, match="loop-carried dependence"):
        HaloExchangeND(decomp_narrow).run_global_loopback(
            sched_rsum2, inputs={"x": u}
        )

    grid_1x2 = CartesianProcessGrid((1, 2), periodic=False)
    decomp_1x2 = DomainDecompositionND((16, 16), grid_1x2, halo=0)
    assert decomp_1x2.verify_partition_nd(schedule=sched_rsum2).status == Status.DECIDED
    y_rsum_ref = np.full_like(u, np.nan)
    sched_rsum2.compile_c()(x=u, y=y_rsum_ref)
    out_rsum, _ = HaloExchangeND(decomp_1x2).run_global_loopback(
        sched_rsum2, inputs={"x": u}
    )
    np.testing.assert_allclose(out_rsum["y"], y_rsum_ref, rtol=0.0, atol=1e-14)

    # 4d. 2D non-affine gather -> Status.ASSUMED / UNDECIDED; strict refuses, waive ok.
    sched_g2 = Schedule(gather_2d_non_affine, strict_soundness=True)
    decomp_g2 = DomainDecompositionND((8, 8), grid_2x2, halo=0)
    vfact_g2 = decomp_g2.verify_partition_nd(schedule=sched_g2)
    assert vfact_g2.status == Status.ASSUMED
    assert vfact_g2.outcome == Outcome.UNDECIDED
    assert vfact_g2.undecided is not None
    assert vfact_g2.undecided.cause == Cause.NOT_AFFINE
    assert vfact_g2.undecided.code == "not_affine"

    x2 = np.random.default_rng(99205).standard_normal((8, 8))
    # Local identity indices inside each 4x4 brick
    idx2 = np.broadcast_to(
        np.concatenate([np.arange(4, dtype=np.int64), np.arange(4, dtype=np.int64)])[
            :, None
        ],
        (8, 8),
    ).copy()
    ex_g2 = HaloExchangeND(decomp_g2)
    with pytest.raises(UndecidedBuild):
        ex_g2.run_global_loopback(sched_g2, inputs={"x": x2, "idx": idx2})

    halo_fid = vfact_g2.provenance["halo_fact_id"]
    with waive(halo_fid, reason="indices stay within each 4x4 rank brick"):
        out_g2, _ = ex_g2.run_global_loopback(sched_g2, inputs={"x": x2, "idx": idx2})
    np.testing.assert_array_equal(out_g2["y"], x2)


# }}}


# {{{ 5. C BF16 FlashAttention template window_size / mask consistency check (#992)


def _fp64_sw_attention_ref(
    q_u16: np.ndarray, k_u16: np.ndarray, v_u16: np.ndarray, *, window_size: int
) -> np.ndarray:
    q = decode_bf16_u16(q_u16).astype(np.float64)
    k = decode_bf16_u16(k_u16).astype(np.float64)
    v = decode_bf16_u16(v_u16).astype(np.float64)
    _, _, n_q, d = q.shape
    _, _, m_k, _ = k.shape
    scores = np.einsum("bhnd,bhmd->bhnm", q, k) / np.sqrt(float(d))
    qi = np.arange(n_q)[:, None]
    kj = np.arange(m_k)[None, :]
    valid = (kj <= qi) & (kj > qi - window_size)
    masked = np.where(valid[None, None, :, :], scores, -np.inf)
    row_max = np.max(masked, axis=-1, keepdims=True)
    exps = np.where(valid[None, None, :, :], np.exp(masked - row_max), 0.0)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return np.einsum("bhnm,bhmd->bhnd", probs, v)


def test_c_bf16_flash_attention_refuses_mismatched_window_size_and_accepts_match() -> (
    None
):
    """Kernel with window=6 refuses caller window_size=4 (or 8/pair), accepts 6."""

    @kernel
    def sw6_attn(
        q_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        k_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        v_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        scale: np.float32,
        s: Scratch[
            Where[
                b : Fin[nb],
                h : Fin[nh],
                i : Fin[nseq],
                j : Fin[nseq],
                i - 6 < j,
                j <= i,
            ],
            np.float32,
        ],
        o: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q_a[b, h, i, e] * k_a[b, h, j, e] for e in q_a.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v_a[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    # Narrower caller window_size=4 MUST be refused!
    with pytest.raises(UnsupportedTemplateLowering, match="window=6"):
        compile_c_bf16_flash_attention(kernel=sw6_attn, window_size=4)

    # Wider or non-causal caller window_size MUST also be refused!
    with pytest.raises(UnsupportedTemplateLowering, match="window=6"):
        compile_c_bf16_flash_attention(kernel=sw6_attn, window_size=8)
    with pytest.raises(UnsupportedTemplateLowering, match="window=6"):
        compile_c_bf16_flash_attention(kernel=sw6_attn, window_size=(3, 0))
    with pytest.raises(UnsupportedTemplateLowering, match="window=6"):
        compile_c_bf16_flash_attention(kernel=sw6_attn, window_size=(5, 1))

    # Matching window_size=6 (and equivalent (5, 0)) is accepted and accurate!
    compiled_6 = compile_c_bf16_flash_attention(kernel=sw6_attn, window_size=6)
    assert compiled_6.is_causal is True
    assert compiled_6.window_size == 6
    assert compiled_6.certificate is not None
    assert compiled_6.certificate.mask_params["window"] == 6

    compiled_pair = compile_c_bf16_flash_attention(kernel=sw6_attn, window_size=(5, 0))
    assert compiled_pair.window_size == (5, 0)

    rng = np.random.default_rng(99206)
    q = encode_bf16_u16((rng.standard_normal((1, 2, 20, 64)) * 0.5).astype(np.float32))
    k = encode_bf16_u16((rng.standard_normal((1, 2, 20, 64)) * 0.5).astype(np.float32))
    v = encode_bf16_u16((rng.standard_normal((1, 2, 20, 64)) * 0.5).astype(np.float32))
    ref = _fp64_sw_attention_ref(q, k, v, window_size=6)
    out = compiled_6(q, k, v)
    assert float(np.max(np.abs(out.astype(np.float64) - ref))) < 3e-3

    # Overriding to a mismatched window_size at call time on a certified kernel fails!
    with pytest.raises(UnsupportedTemplateLowering, match="window=6"):
        compiled_6(q, k, v, window_size=4)
    # Passing matching window_size=6 at call time succeeds!
    out_match = compiled_6(q, k, v, window_size=6)
    np.testing.assert_array_equal(out_match, out)


def test_c_bf16_flash_attention_refuses_causal_and_dense_mask_overrides() -> None:
    """Causal kernel refuses narrower window_size; dense refuses causal/window."""

    @kernel
    def causal_attn(
        q_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        k_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        v_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        scale: np.float32,
        s: Scratch[
            Where[b : Fin[nb], h : Fin[nh], i : Fin[nseq], j : Fin[nseq], j <= i],
            np.float32,
        ],
        o: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q_a[b, h, i, e] * k_a[b, h, j, e] for e in q_a.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v_a[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    @kernel
    def dense_attn(
        q_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        k_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        v_a: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
        scale: np.float32,
        s: Scratch[Fin[nb], Fin[nh], Fin[nseq], Fin[nseq], np.float32],
        o: Arr[Fin[nb], Fin[nh], Fin[nseq], Fin[dhead], np.float32],
    ):
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q_a[b, h, i, e] * k_a[b, h, j, e] for e in q_a.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v_a[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    with pytest.raises(UnsupportedTemplateLowering, match="causal"):
        compile_c_bf16_flash_attention(kernel=causal_attn, window_size=4)

    compiled_c = compile_c_bf16_flash_attention(kernel=causal_attn, is_causal=True)
    assert compiled_c.is_causal is True
    q = encode_bf16_u16(np.ones((1, 1, 8, 64), dtype=np.float32))
    with pytest.raises(UnsupportedTemplateLowering, match="causal"):
        compiled_c(q, q, q, is_causal=False)
    with pytest.raises(UnsupportedTemplateLowering, match="causal"):
        compiled_c(q, q, q, window_size=4)

    with pytest.raises(UnsupportedTemplateLowering, match="dense"):
        compile_c_bf16_flash_attention(kernel=dense_attn, is_causal=True)
    with pytest.raises(UnsupportedTemplateLowering, match="dense"):
        compile_c_bf16_flash_attention(kernel=dense_attn, window_size=4)
    compiled_d = compile_c_bf16_flash_attention(kernel=dense_attn)
    assert compiled_d.is_causal is False
    assert compiled_d.window_size is None


# }}}
