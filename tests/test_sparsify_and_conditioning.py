"""Tests for verified sparse-operator compression, conditioning, and equilibration.

Covers:
1. ``pack_sparse_verified``, ``sparse_matvec``, and ``sparsify_table``
   (``loopty.derive.structured``)
2. ``check_conditioning`` and ``check_sparse_pack`` (``loopty.verify.precision``)
3. ``equilibrate_operator``, ``equilibrate_operator_pair``, and ``equilibrate``
   (``loopty.derive.accuracy``)
4. Semantics-preserving ``Derivation`` integration
   (``.approximate(..., method='sparsify')``, ``.stabilize(..., method='equilibrate')``,
   ``.audit(check_conditioning=True)``), pipeable ``rules``, ``0 REFUTED`` ISL
   verification, Native-C compilation, and zero-heavy-dep lazy imports.
5. Regression tests for the ``p=24`` ``1/p!`` silent truncation bug plus extreme
   edge cases (sub-1e-162 norms, subnormal/mixed-dtype equilibration, NaN/OOB
   sparse-pack checks, structural-mask omissions, and per-table dtype audits).
"""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status

import loopty
from loopty import (
    Arr,
    Fin,
    Real,
    derive,
    dims,
    kernel,
    reduce_sum,
    table,
)
from loopty.derive import (
    DerivationRefusal,
    EquilibratedOperator,
    EquilibratedOperatorPair,
    PackedSparseBlock,
    SoundnessTier,
    SparseCompressionError,
    equilibrate,
    equilibrate_operator,
    equilibrate_operator_pair,
    pack_sparse_verified,
    rules,
    sparse_matvec,
    sparsify_table,
)
from loopty.verify import (
    ConditioningReport,
    check_conditioning,
    check_sparse_pack,
)

(N,) = dims("N")


@kernel
def _seed_kernel(x: Arr[Fin[N], Real], y: Arr[Fin[N], Real]) -> None:
    for i in Fin[N]:
        y[i] = x[i]


def _make_factorial_taylor_operator(p: int = 24) -> np.ndarray:
    """Build a ``(p+1, p+1)`` sparse operator whose col ``j`` scales as ``1/j!``.

    Mimics high-degree Taylor/multipole translation tables where column norms span
    ``1.0`` down to ``~1e-24`` (dynamic range ``> 1e23``), with true structural zeros
    in the lower triangle and tiny high-degree entries in the upper triangle.
    """
    n = p + 1
    rng = np.random.default_rng(2026)
    A = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        inv_fact = 1.0 / math.factorial(j)
        for i in range(j + 1):
            if i == j or (i + j) % 2 == 0:
                A[i, j] = (0.75 + 0.5 * rng.random()) * inv_fact
    return A


def _make_naive_abs_sparse_pack(
    A: np.ndarray, tol: float = 1e-14
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deliberately buggy absolute-threshold sparse pack that drops ``|A| <= tol``."""
    n_rows = A.shape[0]
    mask = np.abs(A) > tol
    nnz_per_row = np.sum(mask, axis=1, dtype=np.int32)
    max_nnz = int(np.max(nnz_per_row))
    val = np.zeros((n_rows, max_nnz), dtype=A.dtype)
    col = np.zeros((n_rows, max_nnz), dtype=np.int32)
    for i in range(n_rows):
        cols = np.flatnonzero(mask[i])
        val[i, : cols.size] = A[i, cols]
        col[i, : cols.size] = cols.astype(np.int32)
    return val, col, nnz_per_row


# ---------------------------------------------------------------------------
# 1. Lazy import & public export checks
# ---------------------------------------------------------------------------


def test_lazy_imports_keep_heavy_deps_out() -> None:
    code = """
import sys
import loopty
import loopty.derive
import loopty.derive.rules
import loopty.verify

for heavy in ("numpy", "sympy", "scipy", "loopy", "islpy"):
    assert heavy not in sys.modules, f"{heavy} eagerly imported!"

assert len(loopty.__all__) <= 100
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_top_level_and_submodule_lazy_exports() -> None:
    assert loopty.pack_sparse_verified is pack_sparse_verified
    assert loopty.PackedSparseBlock is PackedSparseBlock
    assert loopty.SparseCompressionError is SparseCompressionError
    assert loopty.check_conditioning is check_conditioning
    assert loopty.check_sparse_pack is check_sparse_pack
    assert loopty.ConditioningReport is ConditioningReport
    assert loopty.equilibrate_operator is equilibrate_operator
    assert loopty.equilibrate_operator_pair is equilibrate_operator_pair
    assert loopty.EquilibratedOperator is EquilibratedOperator
    assert loopty.EquilibratedOperatorPair is EquilibratedOperatorPair

    from loopty.derive import accuracy, structured
    from loopty.verify import precision

    assert accuracy.equilibrate_operator is equilibrate_operator
    assert accuracy.equilibrate_operator_pair is equilibrate_operator_pair
    assert structured.sparsify_table is sparsify_table
    assert precision.check_conditioning is check_conditioning
    assert precision.check_sparse_pack is check_sparse_pack


# ---------------------------------------------------------------------------
# 2. Signature p=24 1/p! dynamic-range 1e-22 regression suite
# ---------------------------------------------------------------------------


def test_p24_factorial_silent_truncation_caught_and_prevented() -> None:
    A = _make_factorial_taylor_operator(p=24)

    # 1) Conditioning audit warns by default and fails when dynamic_range_fail is set
    cond_warn = check_conditioning(A, name="c2f_p24")
    assert cond_warn.ok
    assert cond_warn.dynamic_range > 1e22
    assert cond_warn.min_col_norm < 1e-22
    assert cond_warn.max_col_norm > 0.5
    assert cond_warn.dead_columns == ()
    assert cond_warn.recommended_equilibration is not None
    assert any("dynamic range" in w.lower() for w in cond_warn.warnings)

    cond_fail = check_conditioning(A, name="c2f_p24", dynamic_range_fail=1e12)
    assert not cond_fail.ok
    assert cond_fail.facts[0].status is Status.REFUTED
    assert "dynamic range" in cond_fail.summary().lower()

    # 2) Naive absolute tol=1e-14 silently zeroes out columns 17..24 (1/17! ~ 2.8e-15)
    bad_val, bad_col, bad_nnz = _make_naive_abs_sparse_pack(A, tol=1e-14)
    audit_bad = check_sparse_pack(
        A, bad_val, bad_col, nnz_per_row=bad_nnz, tol=1e-14, name="naive_p24"
    )
    assert not audit_bad.ok
    assert len(audit_bad.dead_columns) >= 7
    assert 24 in audit_bad.dead_columns
    assert audit_bad.max_col_rel_err is not None and audit_bad.max_col_rel_err == 1.0
    assert audit_bad.recommended_equilibration is not None
    assert any("dropped" in e.lower() for e in audit_bad.errors)

    # 3) Frobenius global packing at tol=1e-14 would drop those columns -> HARD REFUSAL
    with pytest.raises(SparseCompressionError) as exc_info:
        pack_sparse_verified(A, tol=1e-14, mode="frobenius", name="c2f_p24")
    err = exc_info.value
    assert isinstance(err, ValueError)
    assert isinstance(err, DerivationRefusal)
    assert 24 in err.dropped_columns
    assert err.dynamic_range > 1e22
    assert err.min_col_norm < 1e-22
    msg = str(err).lower()
    assert "equilibrate" in msg
    assert "structural" in msg

    # 4) Default relative column-norm packing preserves ALL 25 modes to <= 1e-14
    packed = pack_sparse_verified(A, tol=1e-14, mode="relative", name="c2f_p24")
    assert packed.dropped_columns == ()
    assert packed.max_col_rel_err <= 1e-14
    assert packed.tier is SoundnessTier.BOUNDED_APPROX
    assert packed.certificate.status is Status.TESTED

    audit_good = check_sparse_pack(
        A,
        packed.val,
        packed.col,
        nnz_per_row=packed.nnz_per_row,
        tol=1e-14,
        name="verified_p24",
    )
    assert audit_good.ok
    assert audit_good.dead_columns == ()
    assert audit_good.max_col_rel_err is not None
    assert audit_good.max_col_rel_err <= 1e-14

    # High-degree unit mode e_24 scaled by 24! must be recovered to machine precision
    x_high = np.zeros(25, dtype=np.float64)
    x_high[24] = float(math.factorial(24))
    y_ref = A @ x_high
    y_got = packed.matvec(x_high)
    rel_err = np.linalg.norm(y_got - y_ref) / np.linalg.norm(y_ref)
    assert rel_err < 1e-14

    # 5) Structural mode is SoundnessTier.EXACT with 0.0 error
    packed_exact = pack_sparse_verified(A, mode="structural", name="c2f_p24")
    assert packed_exact.tier is SoundnessTier.EXACT
    assert packed_exact.max_col_rel_err == 0.0
    assert packed_exact.frobenius_rel_err == 0.0
    assert packed_exact.dropped_columns == ()
    assert np.array_equal(packed_exact.to_dense(), A)


def test_p24_composed_horner_c2f_pair_radix2_equilibration() -> None:
    """Composed ``B @ A`` mimicking ``Horner(lam^d) @ C2F(1/d!)`` for ``p=24``."""
    p = 24
    k = p + 1
    rng = np.random.default_rng(7)
    lam = 4.0

    A = np.zeros((k, k), dtype=np.float64)
    for j in range(k):
        A[j, :] = (0.5 + rng.random(k)) / math.factorial(j)

    B = np.zeros((16, k), dtype=np.float64)
    for j in range(k):
        B[:, j] = (0.5 + rng.random(16)) * (lam**j)

    assert not check_conditioning(A, name="C2F", dynamic_range_fail=1e12).ok
    assert not check_conditioning(B, name="Horner", dynamic_range_fail=1e12).ok

    eq = equilibrate_operator_pair(B, A, radix2=True, name="horner_c2f")
    assert eq.tier is SoundnessTier.EXACT
    assert eq.certificate.status is Status.DECIDED
    assert eq.max_scaling_ulp == 0
    for s in eq.scale:
        mant, _ = math.frexp(float(s))
        assert mant == 0.5
    assert eq.original_A_dynamic_range > 1e22
    assert eq.original_B_dynamic_range > 1e14
    assert eq.equilibrated_A_dynamic_range < 1e6
    assert eq.equilibrated_B_dynamic_range < 1e6
    assert eq.max_pair_dynamic_range_after < 1e6
    assert eq.max_composition_rel_err < 1e-14

    assert check_conditioning(eq.A_scaled, name="C2F_eq", dynamic_range_fail=1e12).ok
    assert check_conditioning(eq.B_scaled, name="Horner_eq", dynamic_range_fail=1e12).ok

    packed_a = pack_sparse_verified(eq.A_scaled, tol=1e-14, mode="frobenius")
    assert packed_a.dropped_columns == ()
    assert packed_a.max_col_rel_err <= 1e-8


# ---------------------------------------------------------------------------
# 3. Review-driven numerical & soundness regression tests (Points 1-8)
# ---------------------------------------------------------------------------


def test_tiny_sub_1e162_columns_never_dropped_or_marked_dead() -> None:
    """Point 1: columns below 1e-162 must not underflow to 0 when squared."""
    A = np.array([[1.0, 1e-170], [2.0, 3e-170]], dtype=np.float64)

    # pack_sparse_verified preserves column 1 completely
    p = pack_sparse_verified(A, tol=1e-14, mode="relative")
    assert p.nnz_total == 4
    assert p.dropped_columns == ()
    assert p.max_col_rel_err == 0.0
    assert np.array_equal(p.to_dense(), A)

    # check_sparse_pack catches dropping column 1
    rep_bad = check_sparse_pack(A, [[1.0], [2.0]], [[0], [0]], tol=1e-14)
    assert not rep_bad.ok
    assert rep_bad.dead_columns == (1,)
    assert rep_bad.max_col_rel_err == 1.0

    # check_conditioning computes exact scaled L2 norm and does not call col 1 dead
    rep_cond = check_conditioning(A, check_dead_columns=True)
    assert rep_cond.dead_columns == ()
    assert rep_cond.min_col_norm == pytest.approx(math.hypot(1e-170, 3e-170), rel=1e-14)


def test_equilibrate_extreme_exponents_mixed_dtypes_and_radix2_false() -> None:
    """Point 2: never silently overflow, underflow, or mislabel non-exact scaling."""
    # Subnormal + huge entry in same column: clamping prevents flushing 3e-310 to 0
    A_sub = np.array([[1e100], [3e-310]], dtype=np.float64)
    eq_sub = equilibrate_operator(A_sub, norm="linf", radix2=True)
    assert eq_sub.tier is SoundnessTier.EXACT
    assert eq_sub.max_reconstruction_ulp == 0
    assert eq_sub.scaled[1, 0] != 0.0
    assert np.array_equal(eq_sub.reconstruct(), A_sub)

    # Pair with 1e-200 vs 1e200 (would overflow naive l2 norm): exact 0-ULP
    B_ext = np.array([[1e-200, 1.0]], dtype=np.float64)
    A_ext = np.array([[1e200], [1.0]], dtype=np.float64)
    eq_ext = equilibrate_operator_pair(B_ext, A_ext, radix2=True)
    assert eq_ext.tier is SoundnessTier.EXACT
    assert eq_ext.max_scaling_ulp == 0
    assert np.all(np.isfinite(eq_ext.B_scaled))
    assert np.all(np.isfinite(eq_ext.A_scaled))
    assert eq_ext.B_scaled[0, 0] != 0.0
    assert eq_ext.A_scaled[0, 0] != 0.0
    assert eq_ext.max_composition_rel_err < 1e-14

    # Mixed float32 / float64 with extreme range: clamped to float32 headroom, finite
    B_f32 = np.array([[1e-30, 1.0]], dtype=np.float32)
    A_f64 = np.array([[1e200], [1.0]], dtype=np.float64)
    eq_mix = equilibrate_operator_pair(B_f32, A_f64, radix2=True)
    assert eq_mix.tier is SoundnessTier.EXACT
    assert eq_mix.max_scaling_ulp == 0
    assert np.all(np.isfinite(eq_mix.B_scaled))
    assert np.all(np.isfinite(eq_mix.A_scaled))
    assert eq_mix.B_scaled.dtype == np.float32
    assert eq_mix.A_scaled.dtype == np.float64

    # radix2=False returns BOUNDED_APPROX (never EXACT / 0.0 bound)
    eq_approx = equilibrate_operator(
        np.array([[1.0, 3.0], [2.0, 5.0]], dtype=np.float64), radix2=False
    )
    assert eq_approx.tier is SoundnessTier.BOUNDED_APPROX
    assert eq_approx.certificate.status is Status.TESTED

    eq_pair_approx = equilibrate_operator_pair(
        np.array([[1.0, 3.0]], dtype=np.float64),
        np.array([[2.0], [7.0]], dtype=np.float64),
        radix2=False,
    )
    assert eq_pair_approx.tier is SoundnessTier.BOUNDED_APPROX
    assert eq_pair_approx.certificate.status is Status.TESTED

    res_approx = equilibrate(
        matrix=np.array([[1.0, 3.0], [2.0, 5.0]], dtype=np.float64), radix2=False
    )
    assert res_approx.evidence.tier == "bounded_approx"
    assert res_approx.evidence.max_error_bound is not None
    assert res_approx.evidence.max_error_bound > 0.0


def test_structural_mode_refuses_mask_omitting_nonzeros() -> None:
    """Point 3: structural mode is EXACT and refuses masks that drop any nonzero."""
    A = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.float64)
    with pytest.raises(SparseCompressionError, match="omits 2 nonzero"):
        pack_sparse_verified(
            A, mode="structural", structural_mask=np.eye(2, dtype=bool)
        )

    # Superset mask covering all nonzeros succeeds at EXACT with 0.0 error
    sup_mask = np.ones((2, 2), dtype=bool)
    p = pack_sparse_verified(A, mode="structural", structural_mask=sup_mask)
    assert p.tier is SoundnessTier.EXACT
    assert p.max_col_rel_err == 0.0


def test_check_sparse_pack_rejects_nan_inf_and_padded_oob() -> None:
    """Points 5 & 7: NaN/Inf and unmasked OOB padding must fail check_sparse_pack."""
    eye2 = np.eye(2, dtype=np.float64)

    # NaN in val must fail (not pass because nan > tol is False)
    rep_nan_val = check_sparse_pack(
        eye2, np.array([[np.nan], [1.0]]), np.array([[0], [1]], dtype=np.int32)
    )
    assert not rep_nan_val.ok
    assert rep_nan_val.facts[0].status is Status.REFUTED

    # NaN in dense must fail
    rep_nan_dense = check_sparse_pack(
        np.array([[np.nan, 0.0], [0.0, 1.0]]),
        np.array([[1.0], [1.0]]),
        np.array([[0], [1]], dtype=np.int32),
    )
    assert not rep_nan_dense.ok

    # Padded 0.0 entry with OOB column index fails when nnz_per_row is omitted
    val_pad = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    col_oob = np.array([[0, 99], [1, 0]], dtype=np.int32)
    rep_oob = check_sparse_pack(eye2, val_pad, col_oob)
    assert not rep_oob.ok
    assert any("out-of-bounds" in e for e in rep_oob.errors)

    # With explicit nnz_per_row masking out the padded slot, it passes
    rep_masked = check_sparse_pack(eye2, val_pad, col_oob, nnz_per_row=[1, 1])
    assert rep_masked.ok


def test_conditioning_uses_table_own_dtype_and_treats_range_as_hint() -> None:
    """Points 6 & 8: per-table dtype inference, range hints, and size-0 safety."""
    # Point 6: float32 table with 1e-41 subnormal detected automatically
    W32 = table(
        np.array([[1.0, 1e-41], [0.0, 1.0]], dtype=np.float32), dtype=np.float32
    )

    @kernel
    def f32_apply(x: Arr[Fin[2], np.float32], y: Arr[Fin[2], np.float32]) -> None:
        for i in Fin.loop(2):
            y[i] = reduce_sum(W32[i, j] * x[j] for j in Fin.loop(2))

    rep_audit = derive(f32_apply).audit(check_conditioning=True)
    assert rep_audit.conditioning is not None
    assert rep_audit.conditioning.dtype == "fp32"
    assert rep_audit.conditioning.subnormal_risk is True
    assert rep_audit.conditioning.subnormal_count >= 1

    # Point 8: np.diag([1, 1e13]) is ok=True by default (warning+hint), fails on opt-in
    D = np.diag([1.0, 1e13])
    rep_hint = check_conditioning(D)
    assert rep_hint.ok
    assert rep_hint.warnings
    assert rep_hint.recommended_equilibration is not None
    assert not check_conditioning(D, dynamic_range_fail=1e12).ok

    # Size-0 matrix does not spuriously report dead columns
    rep_zero = check_conditioning(np.zeros((0, 3)), check_dead_columns=True)
    assert rep_zero.ok
    assert rep_zero.dead_columns == ()


# ---------------------------------------------------------------------------
# 4. Verified Sparse-Operator Compression unit tests
# ---------------------------------------------------------------------------


def test_pack_sparse_verified_modes_and_refusals() -> None:
    A = np.array(
        [
            [1.0, 1e-16, 0.0, 2.0],
            [0.0, 1e-16, 3.0, 1e-18],
            [1e-17, 0.0, 4.0, 1.0],
        ],
        dtype=np.float64,
    )

    p_rel = pack_sparse_verified(A, tol=1e-14, mode="relative")
    assert p_rel.dropped_columns == ()
    assert p_rel.max_col_rel_err <= 1e-14
    dense_rel = p_rel.to_dense()
    assert dense_rel[2, 0] == 0.0
    assert dense_rel[1, 3] == 0.0
    assert dense_rel[0, 1] == 1e-16 and dense_rel[1, 1] == 1e-16

    with pytest.raises(SparseCompressionError) as exc_info:
        pack_sparse_verified(A, tol=1e-14, mode="row_relative")
    assert exc_info.value.dropped_columns == (1,)

    p_row_ok = pack_sparse_verified(
        A, tol=1e-14, mode="row_relative", allow_dropped_columns=True
    )
    assert p_row_ok.dropped_columns == (1,)
    assert p_row_ok.max_row_rel_err <= 1e-14

    # Exact structural mask covering all nonzeros succeeds
    smask = A != 0.0
    p_struct = pack_sparse_verified(A, mode="structural", structural_mask=smask)
    assert p_struct.tier is SoundnessTier.EXACT
    assert p_struct.nnz_total == int(smask.sum())
    assert p_struct.dropped_columns == ()

    X = np.arange(12, dtype=np.float64).reshape(4, 3)
    np.testing.assert_allclose(p_rel.matvec(X), p_rel.to_dense() @ X, rtol=1e-15)
    assert "PackedSparseBlock" in p_rel.summary()


def test_pack_sparse_verified_complex_and_zero_edge_cases() -> None:
    Z = np.array(
        [[1.0 + 2.0j, 0.0, 1e-20 + 0.0j], [0.0, 3.0 - 1.0j, 2e-20j]],
        dtype=np.complex128,
    )
    packed = pack_sparse_verified(Z, tol=1e-14, mode="relative")
    assert packed.dropped_columns == ()
    assert packed.max_col_rel_err <= 1e-14
    x = np.array([1.0 + 0.5j, -2.0 + 1.0j, 1e20 + 0.0j], dtype=np.complex128)
    np.testing.assert_allclose(packed.matvec(x), Z @ x, rtol=1e-14)

    zero_mat = np.zeros((4, 3), dtype=np.float64)
    p0 = pack_sparse_verified(zero_mat, mode="relative")
    assert p0.nnz_total == 0
    assert p0.max_nnz_per_row == 0
    assert p0.dropped_columns == ()
    np.testing.assert_array_equal(p0.matvec(np.ones(3)), np.zeros(4))

    with pytest.raises(ValueError, match="2D"):
        pack_sparse_verified(np.ones(4))
    with pytest.raises(ValueError, match="non-finite"):
        pack_sparse_verified(np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError, match="unknown mode"):
        pack_sparse_verified(np.eye(2), mode="absolute")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. Conditioning, Subnormal/Underflow & Dead-Mode Audit tests
# ---------------------------------------------------------------------------


def test_check_conditioning_hazards_and_equilibration_recommendation() -> None:
    Q = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64)
    rep_ok = check_conditioning(Q, name="well_cond")
    assert rep_ok.ok
    assert rep_ok.warnings == ()
    assert rep_ok.errors == ()
    assert rep_ok.cond_2 == pytest.approx(2.0, rel=1e-12)
    assert rep_ok.recommended_equilibration is None
    assert rep_ok.to_dict()["ok"] is True

    # Dead column & dead row detection (warn by default, fail when opted in)
    dead_col_mat = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 4.0]])
    rep_dc_warn = check_conditioning(dead_col_mat)
    assert rep_dc_warn.ok
    assert rep_dc_warn.dead_columns == (1,)
    assert rep_dc_warn.warnings
    rep_dc_fail = check_conditioning(dead_col_mat, check_dead_columns=True)
    assert not rep_dc_fail.ok
    assert rep_dc_fail.dead_columns == (1,)

    dead_row_mat = np.array([[1.0, 2.0], [0.0, 0.0]])
    assert check_conditioning(dead_row_mat, check_dead_rows=False).ok
    rep_dr = check_conditioning(dead_row_mat, check_dead_rows=True)
    assert not rep_dr.ok
    assert rep_dr.dead_rows == (1,)

    # Subnormal & underflow hazards in fp16 and fp32
    small_mat = np.array([[1.0, 1e-6], [1e-10, 1e-40]], dtype=np.float64)
    rep_fp16 = check_conditioning(small_mat, dtype=np.float16, name="fp16_op")
    assert not rep_fp16.ok
    assert rep_fp16.subnormal_risk is True
    assert rep_fp16.subnormal_count >= 1
    assert rep_fp16.underflow_count >= 2

    rep_fp32 = check_conditioning(small_mat, dtype="fp32", name="fp32_op")
    assert rep_fp32.subnormal_risk is True
    assert rep_fp32.subnormal_count >= 1

    rep_map = check_conditioning(
        {"good": Q, "bad": dead_col_mat}, name="bundle", check_dead_columns=True
    )
    assert not rep_map.ok
    assert set(rep_map.per_table.keys()) == {"good", "bad"}
    assert rep_map.per_table["good"].ok
    assert not rep_map.per_table["bad"].ok

    # Recommended equilibration fixes ill-conditioned matrix to dynamic_range <= 4
    A = _make_factorial_taylor_operator(p=20)
    rep_ill = check_conditioning(A)
    assert rep_ill.recommended_equilibration is not None
    r, c = rep_ill.recommended_equilibration
    A_eq = (r[:, None] * A) * c[None, :]
    rep_fixed = check_conditioning(A_eq, dynamic_range_fail=1e12)
    assert rep_fixed.ok
    assert rep_fixed.dynamic_range <= 4.0


def test_check_sparse_pack_1d_and_oob_detection() -> None:
    A = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=np.float64)
    val_1d = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    col_1d = np.array([0, 2, 1], dtype=np.int32)
    nnz = np.array([2, 1], dtype=np.int32)
    rep = check_sparse_pack(A, val_1d, col_1d, nnz_per_row=nnz, tol=1e-14)
    assert rep.ok
    assert rep.max_col_rel_err == 0.0
    assert rep.frobenius_rel_err == 0.0

    bad_col = np.array([0, 99, 1], dtype=np.int32)
    rep_oob = check_sparse_pack(A, val_1d, bad_col, nnz_per_row=nnz, tol=1e-14)
    assert not rep_oob.ok
    assert any("out-of-bounds" in e for e in rep_oob.errors)


# ---------------------------------------------------------------------------
# 6. Diagonal Scale Equilibration unit tests
# ---------------------------------------------------------------------------


def test_equilibrate_operator_axes_norms_and_zero_ulp() -> None:
    A = _make_factorial_taylor_operator(p=20)
    for axis in ("col", "row", "both"):
        eq = equilibrate_operator(A, axis=axis, radix2=True)  # type: ignore[arg-type]
        assert eq.tier is SoundnessTier.EXACT
        assert eq.max_reconstruction_ulp == 0
        assert eq.max_reconstruction_rel_err == 0.0
        assert np.array_equal(eq.reconstruct(), A)
        if axis == "col":
            assert eq.equilibrated_dynamic_range <= 2.0 + 1e-12
        assert "EquilibratedOperator" in eq.summary()

    eq_approx = equilibrate_operator(A, axis="col", radix2=False, norm="linf")
    assert eq_approx.tier is SoundnessTier.BOUNDED_APPROX
    assert eq_approx.equilibrated_dynamic_range == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(eq_approx.reconstruct(), A, rtol=1e-14)


def test_equilibrate_operator_pair_optimality_and_zero_modes() -> None:
    rng = np.random.default_rng(123)
    k = 10
    a_scales = np.geomspace(1.0, 1e-15, k)
    b_scales = np.geomspace(1.0, 1e9, k)
    A = rng.standard_normal((k, 8)) * a_scales[:, None]
    B = rng.standard_normal((6, k)) * b_scales[None, :]
    A[5, :] = 0.0
    B[:, 5] = 0.0

    eq_cont = equilibrate_operator_pair(B, A, radix2=False)
    assert eq_cont.tier is SoundnessTier.BOUNDED_APPROX
    assert eq_cont.equilibrated_B_dynamic_range == pytest.approx(
        eq_cont.equilibrated_A_dynamic_range, rel=1e-12
    )
    assert eq_cont.max_composition_rel_err < 1e-14

    eq_r2 = equilibrate_operator_pair(B, A, radix2=True)
    assert eq_r2.tier is SoundnessTier.EXACT
    assert eq_r2.max_scaling_ulp == 0
    assert (
        eq_r2.max_pair_dynamic_range_after
        <= 2.0 * eq_cont.max_pair_dynamic_range_after
    )
    assert eq_r2.max_composition_rel_err < 1e-14


# ---------------------------------------------------------------------------
# 7. End-to-end Derivation, Rules, ISL (0 REFUTED), and Native C Compilation
# ---------------------------------------------------------------------------


def test_sparse_matvec_kernel_isl_and_compile_c() -> None:
    A = _make_factorial_taylor_operator(p=16)
    res = sparse_matvec(matrix=A, tol=1e-14, mode="relative")
    facts = res.verify_isl()
    assert len(facts) > 0
    # only the entries were compared, and not the kernel
    assert not res.evidence.verified and res.evidence.refuted_count == 0

    x = np.arange(1, 18, dtype=np.float64)
    x[16] = float(math.factorial(16))
    y_nat = np.zeros(17, dtype=np.float64)
    res(x, y_nat)
    y_ref = A @ x
    np.testing.assert_allclose(y_nat, y_ref, rtol=1e-13)

    fn_c = res.schedule(target="c").compile_c()
    y_c = np.zeros(17, dtype=np.float64)
    fn_c(x, y_c)
    np.testing.assert_allclose(y_c, y_ref, rtol=1e-13)


def test_derivation_sparsify_preserves_semantics_and_refuses_mismatches() -> None:
    """Point 4: Derivation.approximate(..., method='sparsify') rewrites in-place."""
    W_arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    W = table(W_arr, dtype=np.float64)

    @kernel
    def shifted_scaled_matvec(x: Arr[Fin[2], Real], y: Arr[Fin[2], Real]) -> None:
        for i in Fin.loop(2):
            y[i] = 5.0 + 2.0 * reduce_sum(W[i, j] * x[j] for j in Fin.loop(2))

    x = np.array([1.0, 1.0], dtype=np.float64)
    y_orig = np.zeros(2, dtype=np.float64)
    shifted_scaled_matvec(x, y_orig)
    np.testing.assert_allclose(y_orig, [11.0, 19.0])

    # Sparsifying W in-place preserves the surrounding 5.0 + 2.0 * (...)
    d_sp = derive(shifted_scaled_matvec).approximate(
        "W", tol=1e-14, method="sparsify"
    )
    assert d_sp.soundness_tier is SoundnessTier.BOUNDED_APPROX
    assert d_sp.audit().refuted_count == 0
    assert "sparsify_table" in d_sp.explain()

    y_sp_nat = np.zeros(2, dtype=np.float64)
    y_sp_c = np.zeros(2, dtype=np.float64)
    d_sp.kernel(x=x, y=y_sp_nat)
    d_sp.schedule(target="c").compile_c()(x, y_sp_c)
    np.testing.assert_allclose(y_sp_nat, [11.0, 19.0], rtol=1e-14)
    np.testing.assert_allclose(y_sp_c, [11.0, 19.0], rtol=1e-14)

    # Exact structural mode + pipeable rule form
    d_struct = derive(shifted_scaled_matvec) | rules.sparsify("W", mode="structural")
    assert d_struct.soundness_tier is SoundnessTier.EXACT
    assert d_struct.audit().refuted_count == 0
    y_st = np.zeros(2, dtype=np.float64)
    d_struct.kernel(x=x, y=y_st)
    np.testing.assert_allclose(y_st, [11.0, 19.0], rtol=1e-14)

    # Refuses external matrix= that would discard an unrelated kernel body
    with pytest.raises(DerivationRefusal, match="discard the kernel"):
        derive(_seed_kernel).approximate(matrix=W_arr, tol=1e-14, method="sparsify")

    # Refuses non-homogeneous sum where skipping W == 0 would drop x[j]
    @kernel
    def non_homogeneous(x: Arr[Fin[2], Real], y: Arr[Fin[2], Real]) -> None:
        for i in Fin.loop(2):
            y[i] = reduce_sum(W[i, j] + x[j] for j in Fin.loop(2))

    with pytest.raises(DerivationRefusal, match="is not 0 where"):
        derive(non_homogeneous).approximate("W", tol=1e-14, method="sparsify")


def test_derivation_equilibrate_table_rewrite_and_audit() -> None:
    A = _make_factorial_taylor_operator(p=18)
    W = table(A, dtype=np.float64)
    n_dim = A.shape[0]

    @kernel
    def raw_taylor_apply(x: Arr[Fin[19], Real], y: Arr[Fin[19], Real]) -> None:
        for i in Fin.loop(19):
            y[i] = 5.0 + 2.0 * reduce_sum(W[i, j] * x[j] for j in Fin.loop(19))

    # Strict conditioning audit catches the 1e15+ column dynamic range
    with pytest.raises(DerivationRefusal, match="conditioning audit failed"):
        derive(raw_taylor_apply).audit(
            check_conditioning=True, dynamic_range_fail=1e12
        )

    # Equilibrate the embedded table via stabilize(..., method="equilibrate")
    d_eq = derive(raw_taylor_apply).stabilize("W", method="equilibrate", radix2=True)
    assert d_eq.soundness_tier is SoundnessTier.EXACT
    assert d_eq.audit().refuted_count == 0

    tbl_dict = dict(d_eq.term.tables)
    assert "W_eq" in tbl_dict
    w_eq_cond = check_conditioning(
        tbl_dict["W_eq"], name="W_eq", dynamic_range_fail=1e12
    )
    assert w_eq_cond.ok
    assert w_eq_cond.dynamic_range <= 2.0 + 1e-12

    # Native & C-compiled parity with the original kernel (including 5.0 + 2.0 * ...)
    x = np.linspace(0.5, 2.5, n_dim, dtype=np.float64)
    x[-1] = float(math.factorial(18))
    y_orig = np.zeros(n_dim, dtype=np.float64)
    y_eq_nat = np.zeros(n_dim, dtype=np.float64)
    y_eq_c = np.zeros(n_dim, dtype=np.float64)
    raw_taylor_apply(x, y_orig)
    d_eq.kernel(x=x, y=y_eq_nat)
    d_eq.schedule(target="c").compile_c()(x, y_eq_c)
    np.testing.assert_allclose(y_eq_nat, y_orig, rtol=1e-14)
    np.testing.assert_allclose(y_eq_c, y_orig, rtol=1e-14)

    # Pipeable rule form works identically
    d_pipe = derive(raw_taylor_apply) | rules.equilibrate("W", radix2=True)
    assert d_pipe.audit().refuted_count == 0

    # Refuses external matrix= or pair= that would discard an unrelated kernel body
    with pytest.raises(DerivationRefusal, match="discard the kernel"):
        derive(_seed_kernel).stabilize(method="equilibrate", matrix=A)


def test_standalone_equilibrate_pair_and_single_kernels() -> None:
    p = 18
    k = p + 1
    rng = np.random.default_rng(99)
    A = np.zeros((k, 8), dtype=np.float64)
    B = np.zeros((6, k), dtype=np.float64)
    for j in range(k):
        A[j, :] = (0.5 + rng.random(8)) / math.factorial(j)
        B[:, j] = (0.5 + rng.random(6)) * (3.0**j)

    res_pair = equilibrate(pair=(B, A), radix2=True)
    assert not res_pair.evidence.verified  # the entries were compared, not the kernel
    assert res_pair.evidence.tier == "exact"

    cond_pair = check_conditioning(res_pair.kernel, dynamic_range_fail=1e12)
    assert cond_pair.ok

    x = np.linspace(1.0, 2.0, 8, dtype=np.float64)
    y_ref = B @ (A @ x)
    y_nat = np.zeros(6, dtype=np.float64)
    y_c = np.zeros(6, dtype=np.float64)
    res_pair.kernel(x=x, y=y_nat)
    res_pair.kernel.compile_c()(x=x, y=y_c)
    np.testing.assert_allclose(y_nat, y_ref, rtol=1e-13)
    np.testing.assert_allclose(y_c, y_ref, rtol=1e-13)

    # Standalone single-operator synthesis also works
    res_single = equilibrate(matrix=A, axis="row", radix2=True)
    assert not res_single.evidence.verified
    y_s = np.zeros(k, dtype=np.float64)
    res_single.kernel(x=x, y=y_s)
    np.testing.assert_allclose(y_s, A @ x, rtol=1e-14)
