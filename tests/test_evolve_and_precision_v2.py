# ruff: noqa: F821
"""Tests for loopty.perf.evolve & loopty.verify.precision v2 upgrades.

Covers:
1. ``diff_roofline`` distinct-shape support (``shapes_a`` / ``shapes_b``) for
   tile-size mutations (e.g. ``tile_b=24`` vs ``tile_b=16`` at matched total
   work with 0 FLOP mismatch) and >5% FLOP mismatch warning detection.
2. Faster, smarter GPU ``legal_moves`` (``target="opencl"`` and ``"cuda"``):
   - 0 already-mapped ``on_groups`` / ``on_items`` duplicates,
   - 0 oversized ``split(k >= const_extent)`` or ``tile`` moves,
   - GPU ``vectorize`` (widths 2, 4) on inner unit-stride loops,
   - GPU ``cache_local`` with ``+1`` bank-conflict padding on read-reused arrays,
   - accurate symbolic size-parameter filtering for ``specialize_when``,
   - ``max_moves`` early stopping and fast runtime.
3. ``per_box_rescale`` / ``per_box_unscale`` arbitrary-axis support
   (``axis=0`` per-column rescaling on a 10^8-column-range operator matrix
   cutting FP16 error from >0.5 to <1e-3, plus squeezed-scale round-trips).
4. ``recommend_precision`` scientific ``error_model="rms"`` (Higham
   probabilistic ``sqrt(n) * u`` selecting ``fp32`` cleanly at ``eps=1e-6``)
   and target-aware OpenCL vs CUDA throughput multipliers.
5. Lazy import boundary preservation.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.perf.evolve import RooflineDelta, diff_roofline, legal_moves
from loopty.verify.precision import (
    PRECISION_SPECS,
    PrecisionPlan,
    per_box_rescale,
    per_box_unscale,
    recommend_precision,
)

# {{{ Shared 3D GPU test kernels


@kernel
def _fmm_tile_b24(
    src: Arr[Fin[n_g], Fin[24], Fin[8], Fin[8], np.float32],
    op: Arr[Fin[8], Fin[8], np.float32],
    dst: Arr[Fin[n_g], Fin[24], Fin[8], Fin[8], np.float32],
):
    for g, b, i, j in dst.dom:
        dst[g, b, i, j] = reduce_sum(
            src[g, b, i, k] * op[k, j] for k in src.dom[g, b, i]
        )


@kernel
def _fmm_tile_b16(
    src: Arr[Fin[n_g], Fin[16], Fin[8], Fin[8], np.float32],
    op: Arr[Fin[8], Fin[8], np.float32],
    dst: Arr[Fin[n_g], Fin[16], Fin[8], Fin[8], np.float32],
):
    for g, b, i, j in dst.dom:
        dst[g, b, i, j] = reduce_sum(
            src[g, b, i, k] * op[k, j] for k in src.dom[g, b, i]
        )


@kernel
def _fmm_scale_3d(
    src: Arr[Fin[n_g], Fin[16], Fin[8], Fin[8], np.float32],
    weight: Arr[Fin[8], Fin[8], np.float32],
    dst: Arr[Fin[n_g], Fin[16], Fin[8], Fin[8], np.float32],
):
    for g, b, i, j in dst.dom:
        dst[g, b, i, j] = src[g, b, i, j] * weight[i, j]


# }}}


# {{{ 1. diff_roofline distinct-shape & FLOP-conservation support


def test_diff_roofline_distinct_shapes_tile_b24_vs_tile_b16_and_mismatch_warning() -> (
    None
):
    """Matched shapes_a/shapes_b conserve FLOPs; mismatched single shape warns."""
    # Both represent n_boxes = 480: 20 * 24 == 30 * 16 == 480.
    s_b24 = (
        Schedule(_fmm_tile_b24, target="opencl")
        .on_groups(_fmm_tile_b24.dst.g)
        .on_items(_fmm_tile_b24.dst.b)
    )
    s_b16 = (
        Schedule(_fmm_tile_b16, target="opencl")
        .on_groups(_fmm_tile_b16.dst.g)
        .on_items(_fmm_tile_b16.dst.b)
    )

    # Exact matched shapes_a / shapes_b -> 0 FLOP mismatch, no warning
    delta_ok = diff_roofline(
        s_b24,
        s_b16,
        target="opencl",
        shapes_a={"n_g": 20},
        shapes_b={"n_g": 30},
    )
    assert isinstance(delta_ok, RooflineDelta)
    assert delta_ok.flops_a > 0.0
    assert delta_ok.flops_b == pytest.approx(delta_ok.flops_a)
    assert delta_ok.flops_delta == pytest.approx(0.0)
    assert delta_ok.flop_mismatch_warning is None
    assert "FLOP mismatch" not in delta_ok.summary()

    # Partial override (shapes fallback for A, explicit shapes_b for B) also matches
    delta_fallback = diff_roofline(
        s_b24,
        s_b16,
        target="opencl",
        shapes={"n_g": 20},
        shapes_b={"n_g": 30},
    )
    assert delta_fallback.flops_delta == pytest.approx(0.0)
    assert delta_fallback.flop_mismatch_warning is None

    # Deliberate mismatch: passing one shapes={"n_g": 20} across tile_b=24 vs 16
    # causes a 33.3% FLOP discrepancy (> 5% threshold) -> warning attached & surfaced!
    delta_bad = diff_roofline(
        s_b24,
        s_b16,
        target="opencl",
        shapes={"n_g": 20},
    )
    rel_diff = abs(delta_bad.flops_b - delta_bad.flops_a) / max(delta_bad.flops_a, 1.0)
    assert rel_diff > 0.05
    assert delta_bad.flop_mismatch_warning is not None
    assert "shapes_a" in delta_bad.flop_mismatch_warning
    assert "shapes_b" in delta_bad.flop_mismatch_warning
    summary_bad = delta_bad.summary()
    assert "WARNING (FLOP mismatch):" in summary_bad
    assert delta_bad.flop_mismatch_warning in summary_bad


# }}}


# {{{ 2. Faster, smarter GPU legal_moves


def test_legal_moves_opencl_mapped_no_duplicates_no_oversized_splits_and_fast() -> None:
    """Mapped 3D GPU schedules yield 0 dup HW maps, 0 oversized splits, fast runtime."""
    s_m2l_mapped = (
        Schedule(_fmm_tile_b16, target="opencl")
        .on_groups(_fmm_tile_b16.dst.g)
        .on_items(_fmm_tile_b16.dst.b)
    )
    t0 = time.perf_counter()
    moves_m2l = legal_moves(s_m2l_mapped, target="opencl", include_guarded=True)
    dt_m2l = time.perf_counter() - t0
    assert dt_m2l < 2.0, f"legal_moves took {dt_m2l:.3f}s on mapped 3D OpenCL kernel"

    names_m2l = {m.name for m in moves_m2l}
    # 0 already-mapped on_groups / on_items duplicates!
    assert not any(
        n.startswith(("on_groups_", "on_items_")) for n in names_m2l
    ), f"unexpected already-mapped GPU parallelism moves: {names_m2l}"
    # 0 oversized splits on extent-8 loops i, j, k (never split by 8, 16, or 32)!
    assert not any(
        n.startswith("split_") for n in names_m2l
    ), f"unexpected oversized splits on extent-8 loops: {names_m2l}"
    # All returned moves must apply cleanly and remain buildable with 0 refuted facts
    for mv in moves_m2l:
        res = mv.apply(s_m2l_mapped)
        assert res.buildable[0], f"{mv.name}: {res.buildable[1]}"
        assert all(f.status.value != "refuted" for f in res.facts()), mv.name

    # Mapped elementwise 3D kernel: proposes GPU vectorize (widths 2, 4) on inner
    # unit-stride loop j, and never on outer non-unit-stride loops!
    s_scale_mapped = (
        Schedule(_fmm_scale_3d, target="opencl")
        .on_groups(_fmm_scale_3d.dst.g)
        .on_items(_fmm_scale_3d.dst.b)
    )
    t1 = time.perf_counter()
    moves_scale = legal_moves(s_scale_mapped, target="opencl", include_guarded=True)
    dt_scale = time.perf_counter() - t1
    assert dt_scale < 2.0, f"legal_moves took {dt_scale:.3f}s on mapped scale kernel"

    vec_moves = [m for m in moves_scale if m.category == "vectorization"]
    vec_names = {m.name for m in vec_moves}
    assert any(n.endswith(".j_2") for n in vec_names), vec_names
    assert any(n.endswith(".j_4") for n in vec_names), vec_names
    assert not any(
        ".g_" in n or ".b_" in n or ".i_" in n for n in vec_names
    ), f"non-unit-stride loop vectorized: {vec_names}"
    for mv in vec_moves:
        res = mv.apply(s_scale_mapped)
        assert res.buildable[0], f"{mv.name}: {res.buildable[1]}"
        assert all(f.status.value != "refuted" for f in res.facts()), mv.name


def test_legal_moves_opencl_and_cuda_unmapped_cache_local_pad_and_max_moves() -> None:
    """Unmapped 3D GPU schedules stage read-reused arrays (+1 pad) & obey max_moves."""
    for target in ("opencl", "cuda"):
        s_scale = Schedule(_fmm_scale_3d, target=target)
        t0 = time.perf_counter()
        moves = legal_moves(s_scale, target=target, include_guarded=True)
        dt = time.perf_counter() - t0
        assert dt < 3.0, f"legal_moves(target={target}) took {dt:.3f}s"

        names = {m.name for m in moves}
        # Constant-extent loops b (16), i (8), j (8) must NOT get oversized splits
        assert not any(n.endswith(".b_16") or n.endswith(".b_32") for n in names)
        assert not any(
            n.startswith("split_") and (".i_" in n or ".j_" in n) for n in names
        )
        # Valid split on b (extent 16 > 8) IS included
        assert any(n.startswith("split_") and n.endswith(".b_8") for n in names)

        # GPU vectorize on unit-stride inner loop j
        vec_moves = [m for m in moves if m.category == "vectorization"]
        assert len(vec_moves) == 2

        # GPU cache_local with +1 bank-conflict padding on read-reused `weight`
        # (and NOT on non-reused streaming `src` or written `dst`)
        mem_moves = [m for m in moves if m.category == "memory"]
        mem_names = {m.name for m in mem_moves}
        assert any("cache_local_weight_" in n and "_pad1" in n for n in mem_names), (
            mem_names
        )
        assert not any("cache_local_src_" in n for n in mem_names), mem_names
        assert not any("cache_local_dst_" in n for n in mem_names), mem_names

        # Guarded specialization ONLY targets symbolic loop `g` (n_g), never const loops
        guard_moves = [m for m in moves if m.category == "guarded_specialization"]
        assert guard_moves
        assert all(".g" in m.name for m in guard_moves), [m.name for m in guard_moves]

        # Every returned move applies cleanly and stays legal
        for mv in moves:
            res = mv.apply(s_scale)
            assert res.buildable[0], f"{mv.name}: {res.buildable[1]}"
            assert all(f.status.value != "refuted" for f in res.facts()), mv.name

    # max_moves early-stop behavior & validation
    s_raw = Schedule(_fmm_scale_3d, target="opencl")
    assert legal_moves(s_raw, target="opencl", max_moves=0) == []
    capped = legal_moves(s_raw, target="opencl", max_moves=5)
    assert len(capped) == 5
    with pytest.raises(ValueError, match="max_moves"):
        legal_moves(s_raw, target="opencl", max_moves=-1)


# }}}


# {{{ 3. Per-axis per_box_rescale & per_box_unscale


def test_per_box_rescale_axis0_1e8_column_range_and_roundtrip() -> None:
    """axis=0 per-col rescaling cuts 10^8-range FP16 op error from >0.5 to <1e-3."""
    rng = np.random.default_rng(2026)
    m, n = 32, 32
    # Equilibrated FMM/harmonic-style operator: 24 high-order columns at O(1)
    # and 8 low-order columns spanning 10^2..10^8, paired with inversely scaled
    # multipole vector so every column contributes O(1) to the product.
    col_scales = np.concatenate(
        [
            np.ones(24, dtype=np.float64),
            10.0 ** np.linspace(2.0, 8.0, 8, dtype=np.float64),
        ]
    )
    base_op = rng.standard_normal((m, n)).astype(np.float64)
    op = base_op * col_scales[None, :]
    x_vec = rng.standard_normal(n).astype(np.float64) / col_scales
    y_ref = op @ x_vec

    # axis=0 (per-column rescaling): preserves every column cleanly in FP16
    q_col, scales_col = per_box_rescale(op, axis=0, target_fmt="fp16")
    assert q_col.dtype == np.float16
    assert scales_col.shape == (1, n)
    assert np.all(np.isfinite(q_col))
    op_col = per_box_unscale(q_col, scales_col, axis=0, dtype=np.float64)
    assert op_col.shape == op.shape
    y_col = op_col @ x_vec
    rel_l2_col = float(np.linalg.norm(y_col - y_ref) / np.linalg.norm(y_ref))
    assert rel_l2_col < 1e-3, f"axis=0 rel_l2={rel_l2_col}"

    # Per-column relative error is also < 1e-3 across all 32 columns
    per_col_errs = [
        float(np.linalg.norm(op_col[:, j] - op[:, j]) / np.linalg.norm(op[:, j]))
        for j in range(n)
    ]
    assert max(per_col_errs) < 1e-3

    # axis=-1 (per-row): 10^8 row dynamic range flushes small columns to 0 in FP16
    q_row, scales_row = per_box_rescale(op, axis=-1, target_fmt="fp16")
    assert scales_row.shape == (m, 1)
    op_row = per_box_unscale(q_row, scales_row, axis=-1, dtype=np.float64)
    y_row = op_row @ x_vec
    rel_l2_row = float(np.linalg.norm(y_row - y_ref) / np.linalg.norm(y_ref))
    assert rel_l2_row > 0.5, f"expected axis=-1 error > 0.5, got {rel_l2_row}"

    # Squeezed scales (keepdims=False) round-trip via per_box_unscale(..., axis=0)
    q_sq, scales_sq = per_box_rescale(op, axis=0, target_fmt="fp16", keepdims=False)
    assert scales_sq.shape == (n,)
    op_sq = per_box_unscale(q_sq, scales_sq, axis=0, dtype=np.float64)
    np.testing.assert_allclose(op_sq, op_col, rtol=0.0, atol=0.0)

    # Multi-axis 3D tensor & complex tensor support
    tensor_3d = rng.standard_normal((4, 8, 6)) * np.array([1e-5, 1.0, 1e3, 1e6])[
        :, None, None
    ]
    q3, s3 = per_box_rescale(tensor_3d, axis=(1, 2), target_fmt="fp16", keepdims=False)
    assert s3.shape == (4,)
    rec3 = per_box_unscale(q3, s3, axis=(1, 2), dtype=np.float64)
    for b in range(4):
        err_b = float(
            np.linalg.norm(rec3[b] - tensor_3d[b]) / np.linalg.norm(tensor_3d[b])
        )
        assert err_b < 1e-3

    cplx = (op + 1j * (rng.standard_normal((m, n)) * col_scales[None, :])).astype(
        np.complex128
    )
    qc, sc = per_box_rescale(cplx, axis=0, target_fmt="fp16")
    rec_c = per_box_unscale(qc, sc, axis=0, dtype=np.float64)
    assert np.iscomplexobj(rec_c)
    rel_c = float(np.linalg.norm((rec_c - cplx) @ x_vec) / np.linalg.norm(cplx @ x_vec))
    assert rel_c < 1e-3

    # Out-of-bounds axis raises ValueError
    with pytest.raises(ValueError, match="out of bounds"):
        per_box_rescale(op, axis=3, target_fmt="fp16")


# }}}


# {{{ 4. recommend_precision RMS error model & OpenCL target multipliers


def test_recommend_precision_rms_error_model_and_opencl_multipliers() -> None:
    """RMS error model picks fp32 cleanly at eps=1e-6 with realistic OpenCL speed."""
    # At eps=1e-6, n=64, cond_est=1.0:
    # - worst_case: 65 * 2^-24 ~ 3.87e-6 > 1e-6 -> forces fp64
    # - rms:         9 * 2^-24 ~ 5.36e-7 <= 1e-6 -> selects fp32!
    plan_wc = recommend_precision(
        1e-6,
        n=64,
        cond_est=1.0,
        target="opencl",
        error_model="worst_case",
    )
    assert plan_wc.name == "fp64"
    assert plan_wc.error_model == "worst_case"
    assert plan_wc.gpu_peak_multiplier == pytest.approx(1.0)

    plan_rms = recommend_precision(
        1e-6,
        n=64,
        cond_est=1.0,
        target="opencl",
        error_model="rms",
    )
    assert isinstance(plan_rms, PrecisionPlan)
    assert plan_rms.name == "fp32"
    assert plan_rms.error_model == "rms"
    assert plan_rms.fits_budget is True
    assert plan_rms.estimated_error < 1e-6
    assert plan_rms.gpu_peak_multiplier == pytest.approx(2.0)
    assert plan_rms.gpu_peak_multiplier <= 4.0
    assert plan_rms.fact.status == Status.DECIDED
    assert plan_rms.fact.provenance["error_model"] == "rms"

    # At n=16, RMS bound for fp32 is ~2.98e-7 (~3e-7)
    fp32_rms_16 = PRECISION_SPECS["fp32"].error_bound(n=16, error_model="rms")
    assert 2e-7 < fp32_rms_16 < 4e-7

    # Target-aware OpenCL vs CUDA multipliers (no Tensor Core 16x/32x/64x on OpenCL)
    cl_fp16 = recommend_precision(
        1e-3, n=64, target="opencl", error_model="rms"
    )
    cu_fp16 = recommend_precision(
        1e-3, n=64, target="cuda", error_model="rms"
    )
    assert cl_fp16.name == "fp16_fp32acc"
    assert cu_fp16.name == "fp16_fp32acc"
    assert cl_fp16.gpu_peak_multiplier <= 4.0
    assert cu_fp16.gpu_peak_multiplier == pytest.approx(16.0)

    # Target prefix forms (cuda:sm_90a, opencl:gpu) work cleanly
    assert (
        PRECISION_SPECS["fp16_fp32acc"].peak_multiplier("cuda:sm_90a")
        == pytest.approx(16.0)
    )
    assert (
        PRECISION_SPECS["fp16_fp32acc"].peak_multiplier("opencl:gpu")
        <= 4.0
    )

    # Summary and RFC-8259 JSON export include error_model
    md = plan_rms.summary()
    assert "rms" in md
    payload = json.loads(json.dumps(plan_rms.to_dict(), allow_nan=False))
    assert payload["error_model"] == "rms"
    assert payload["target"] == "opencl"

    # Unknown error_model raises ValueError
    with pytest.raises(ValueError, match="error_model"):
        recommend_precision(1e-6, error_model="bogus")  # type: ignore[arg-type]


# }}}


# {{{ 5. Lazy import boundary


def test_evolve_and_precision_v2_preserve_lazy_import_boundary() -> None:
    """Importing loopty.perf.evolve and loopty.verify.precision loads zero heavy deps.
    """
    probe = """import sys
import loopty
import loopty.perf.evolve
import loopty.verify.precision

bad = [m for m in ("loopy", "islpy", "pyopencl", "lanky") if m in sys.modules]
assert not bad, f"eager heavy imports detected: {bad}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
