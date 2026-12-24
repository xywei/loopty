"""What a scaled or packed table may claim, at the edges of the number range."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, derive, kernel, reduce_max, reduce_sum, table
from loopty.derive import (
    DerivationRefusal,
    SoundnessTier,
    SparseCompressionError,
    equilibrate,
    equilibrate_operator,
    equilibrate_operator_pair,
    pack_sparse_verified,
)
from loopty.derive.structured import DERIVE_METHODS
from loopty.verify import check_conditioning, check_sparse_pack

EXACT, BOUNDED = SoundnessTier.EXACT, SoundnessTier.BOUNDED_APPROX

DENSE = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]])
W = table(DENSE)
W32 = table(DENSE.astype(np.float32))
NONE = table(np.zeros((2, 3)))
TINY32 = table(np.array([[1.0, 1e-41]], dtype=np.float32))


def _exact(values) -> list:
    return [Fraction(float(v)) for v in np.ravel(values)]


def _within(a, b, tol: float) -> bool:
    """``|a - b| <= tol |a|`` in the 2-norm, in rationals."""
    off = sum((p - q) ** 2 for p, q in zip(_exact(a), _exact(b), strict=True))
    return off <= Fraction(tol) ** 2 * sum(p * p for p in _exact(a))


def _same_product(scaled, scale, original) -> bool:
    """Whether ``scaled[i, j] * scale[j]`` is the original entry in rationals."""
    return all(
        Fraction(float(scaled[i, j])) * Fraction(float(scale[j]))
        == Fraction(float(original[i, j]))
        for i, j in np.ndindex(original.shape)
    )


# {{{ packing


@pytest.mark.parametrize("size", [1e-170, 1e-310, 1e200])
@pytest.mark.parametrize("mode", ["relative", "row_relative", "frobenius"])
def test_a_column_near_the_edge_of_the_range_is_measured(size, mode):
    A = np.array([[1.0, 0.0], [0.0, size], [0.0, size / 4]])
    if mode == "frobenius" and size != 1.0:
        with pytest.raises(SparseCompressionError) as refused:
            pack_sparse_verified(A, tol=1e-14, mode=mode)
        assert refused.value.dropped_columns == ((1,) if size < 1 else (0,))
        return
    packed = pack_sparse_verified(A, tol=1e-14, mode=mode)
    np.testing.assert_array_equal(packed.to_dense(), A)
    assert packed.min_col_norm > 0
    assert math.isfinite(packed.max_col_norm)


def test_the_error_of_a_pack_is_within_tol_in_rationals():
    rng = np.random.default_rng(5)
    for scale in (1.0, 1e-160, 1e160):
        A = scale * 10.0 ** rng.uniform(-12, 0, (30, 3))
        for tol in (1e-3, 1e-7):
            hat = pack_sparse_verified(A, tol=tol).to_dense()
            assert np.count_nonzero(hat) < A.size
            assert all(_within(A[:, j], hat[:, j], tol) for j in range(3))


def test_a_mask_that_leaves_out_an_entry_is_not_exact():
    A = np.array([[1.0, 0.5], [0.5, 1.0]])
    with pytest.raises(SparseCompressionError, match="omits 2 nonzero"):
        pack_sparse_verified(A, mode="structural", structural_mask=np.eye(2))
    packed = pack_sparse_verified(
        np.eye(2), mode="structural", structural_mask=np.ones((2, 2))
    )
    assert packed.tier is EXACT and packed.nnz_total == 4


@pytest.mark.parametrize(
    "wide",
    [np.array([[2**53 + 1, 0]]), np.array([[np.longdouble(1) + 2.0**-60, 0]])],
    ids=["int64", "longdouble"],
)
@pytest.mark.parametrize(
    "step", [lambda A: pack_sparse_verified(A, mode="structural"), equilibrate_operator]
)
def test_a_matrix_that_double_precision_does_not_hold(wide, step):
    if wide.dtype.kind == "f" and np.finfo(wide.dtype).nmant < 60:
        pytest.skip("long double is double precision here")
    with pytest.raises(ValueError, match="double precision does not hold"):
        step(wide)


# }}}
# {{{ checking a pack


def test_check_sparse_pack_sees_a_lost_tiny_column():
    A = np.array([[1.0, 1e-170], [2.0, 1e-170]])
    report = check_sparse_pack(A, [[1.0], [2.0]], np.array([[0], [0]]))
    assert not report.ok and report.dead_columns == (1,)
    assert check_conditioning(A).dead_columns == ()
    assert check_conditioning(A).min_col_norm > 0


@pytest.mark.parametrize(
    ("dense", "val"),
    [
        (np.eye(2), [[1.0], [math.nan]]),
        (np.eye(2), [[1.0], [math.inf]]),
        (np.array([[1.0, 0.0], [0.0, math.nan]]), [[1.0], [1.0]]),
    ],
)
def test_check_sparse_pack_refuses_what_is_not_finite(dense, val):
    report = check_sparse_pack(dense, val, np.array([[0], [1]]))
    assert not report.ok
    assert "non-finite" in report.errors[0]
    assert report.facts[0].status is Status.REFUTED


def test_check_sparse_pack_reads_the_padding_as_the_kernel_does():
    val, col = [[1.0, 0.0], [1.0, 0.0]], np.array([[0, 99], [1, 0]])
    report = check_sparse_pack(np.eye(2), val, col)
    assert not report.ok and "out-of-bounds" in report.errors[0]
    assert check_sparse_pack(np.eye(2), val, col, nnz_per_row=[1, 1]).ok


def test_check_sparse_pack_sees_entries_in_an_empty_column():
    A = np.array([[1.0, 0.0]])
    report = check_sparse_pack(A, [[1.0, 5.0]], np.array([[0, 1]]))
    assert not report.ok and report.max_col_rel_err == math.inf


def test_check_sparse_pack_wants_whole_columns():
    with pytest.raises(TypeError, match="integers"):
        check_sparse_pack(np.eye(2), [[1.0], [1.0]], np.array([[0.0], [1.9]]))


def test_check_sparse_pack_allows_the_columns_it_was_told_to():
    A = np.array([[1.0, 1e-20], [2.0, 1e-20]])
    val, col = [[1.0], [2.0]], np.array([[0], [0]])
    assert not check_sparse_pack(A, val, col).ok
    assert check_sparse_pack(A, val, col, allow_dropped_columns=True).ok


# }}}
# {{{ scaling


@pytest.mark.parametrize("norm", ["l2", "linf", "l1"])
@pytest.mark.parametrize("axis", ["col", "row", "both"])
def test_powers_of_two_stay_exact_at_both_ends_of_the_range(axis, norm):
    A = np.array([[1e100, 1e300, 0.0], [3e-310, 1e-200, 0.0]])
    eq = equilibrate_operator(A, axis=axis, norm=norm)
    assert eq.tier is EXACT and eq.certificate.status is Status.PROVED
    rows = np.ones(2) if eq.row_scale is None else eq.row_scale
    cols = np.ones(3) if eq.col_scale is None else eq.col_scale
    for i, j in np.ndindex(A.shape):
        product = [Fraction(float(v)) for v in (rows[i], eq.scaled[i, j], cols[j])]
        assert math.prod(product) == Fraction(float(A[i, j]))
    assert np.array_equal(eq.reconstruct(), A)


@pytest.mark.parametrize(
    ("B", "A"),
    [
        (np.array([[1e-200, 1.0]]), np.array([[1e200], [1.0]])),
        (np.array([[1e-30]], dtype=np.float32), np.array([[1e200]])),
        (np.array([[1.0], [3e-310]]), np.array([[1e-300]])),
    ],
    ids=["product", "single", "subnormal"],
)
def test_a_pair_is_scaled_exactly_or_less(B, A):
    eq = equilibrate_operator_pair(B, A)
    assert eq.tier is EXACT
    assert np.all(np.isfinite(eq.B_scaled)) and np.all(np.isfinite(eq.A_scaled))
    assert _same_product(eq.B_scaled, eq.inv_scale, B)
    assert _same_product(eq.A_scaled.T, eq.scale, A.T)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("axis", ["col", "row", "both"])
def test_scales_that_are_no_powers_of_two_have_a_bound(axis, dtype):
    A = np.random.default_rng(3).standard_normal((20, 20)).astype(dtype)
    eq = equilibrate_operator(A, axis=axis, radix2=False)
    assert eq.tier is BOUNDED and eq.certificate.status is Status.CERTIFIED
    assert 0 < eq.error_bound < 4 * np.finfo(dtype).eps
    rows = np.ones(20) if eq.row_scale is None else eq.row_scale
    cols = np.ones(20) if eq.col_scale is None else eq.col_scale
    worst = max(
        abs(
            math.prod(Fraction(float(v)) for v in (rows[i], eq.scaled[i, j], cols[j]))
            / Fraction(float(A[i, j]))
            - 1
        )
        for i, j in np.ndindex(A.shape)
    )
    assert 0 < worst <= Fraction(eq.error_bound)
    step = equilibrate(matrix=A, axis=axis, radix2=False).evidence
    assert step.tier == "bounded_approx" and step.max_error_bound == eq.error_bound


def test_the_bound_of_a_rounded_table_is_a_relative_one():
    step = derive(more_than_a_product).stabilize(
        "W", method="equilibrate", radix2=False
    )
    bound = step.steps[-1].error_bound
    assert bound.max_abs is None and 0 < bound.max_rel < 4 * np.finfo(float).eps


def test_a_pair_that_is_rounded_has_a_bound():
    rng = np.random.default_rng(4)
    B, A = rng.random((3, 5)).astype(np.float32), rng.random((5, 4)) * 1e-9
    eq = equilibrate_operator_pair(B, A, radix2=False)
    assert eq.tier is BOUNDED and eq.certificate.status is Status.CERTIFIED
    for i, j, k in np.ndindex(3, 5, 4):
        old = Fraction(float(B[i, j])) * Fraction(float(A[j, k]))
        new = Fraction(float(eq.B_scaled[i, j])) * Fraction(float(eq.A_scaled[j, k]))
        assert abs(new / old - 1) <= Fraction(eq.error_bound)


def test_rounded_scales_stop_at_the_normal_range():
    A = np.array([[3e200], [1e-150]])
    eq = equilibrate_operator(A, radix2=False)
    assert np.all(np.abs(eq.scaled) >= np.finfo(float).tiny)
    for i in range(2):
        product = Fraction(float(eq.scaled[i, 0])) * Fraction(float(eq.scale[0]))
        assert abs(product / Fraction(float(A[i, 0])) - 1) <= Fraction(eq.error_bound)


# }}}
# {{{ a table in a kernel


@kernel
def more_than_a_product(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real]) -> None:
    for i in Fin.loop(2):
        y[i] = 5 + 2 * reduce_sum(W[i, j] * x[j] for j in Fin.loop(3))


@kernel
def two_uses(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real], z: Arr[Fin[3], Real]) -> None:
    for i in Fin.loop(2):
        y[i] = y[i] - reduce_sum(x[j] * (W[1 - i, j] / 3) * z[j] for j in Fin.loop(3))
    for j in Fin.loop(3):
        z[j] = x[j] + j


@kernel
def of_an_empty_table(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real]) -> None:
    for i in Fin.loop(2):
        y[i] = 1 + reduce_sum(NONE[i, j] * x[j] for j in Fin.loop(3))


def _run(knl, *shapes):
    args = {name: np.arange(1.0, n + 1) for name, n in zip("xyz", shapes, strict=False)}
    knl(**args)
    return list(args.values())


@pytest.mark.parametrize(
    ("knl", "shapes", "name"),
    [
        (more_than_a_product, (3, 2), "W"),
        (two_uses, (3, 2, 3), "W"),
        (of_an_empty_table, (3, 2), "NONE"),
    ],
)
def test_a_step_on_a_table_keeps_the_rest_of_the_kernel(knl, shapes, name):
    wanted = _run(knl, *shapes)
    for step in (
        derive(knl).approximate(name, method="sparsify", mode="structural"),
        derive(knl).approximate(name, 1e-12, method="sparsify"),
        derive(knl).stabilize(name, method="equilibrate"),
        derive(knl).stabilize(name, method="equilibrate", axis="both"),
    ):
        assert step.audit().refuted_count == 0
        compiled = step.schedule(target="c").compile_c()
        for run in (step.kernel, compiled):
            for got, want in zip(_run(run, *shapes), wanted, strict=True):
                np.testing.assert_array_equal(got, want)
        assert name not in dict(step.term.tables)


def test_a_single_precision_table_stays_one():
    @kernel
    def product(x: Arr[Fin[3], np.float32], y: Arr[Fin[2], np.float32]) -> None:
        for i in Fin.loop(2):
            y[i] = reduce_sum(W32[i, j] * x[j] for j in Fin.loop(3))

    step = derive(product).approximate("W32", 1e-6, method="sparsify")
    assert dict(step.term.tables)["W32_val"].dtype == np.float32
    y = np.zeros(2, np.float32)
    step.kernel(x=np.arange(3, dtype=np.float32), y=y)
    assert y.tolist() == [4.0, 3.0]


@kernel
def adds_in_a_loop(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real]) -> None:
    for i in Fin.loop(2):
        for j in Fin.loop(3):
            y[i] += W[i, j] * x[j]


@kernel
def looks_at_zeros(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real]) -> None:
    for i in Fin.loop(2):
        y[i] = reduce_sum(W[i, j] + x[j] for j in Fin.loop(3))


@kernel
def part_of_the_columns(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real]) -> None:
    for i in Fin.loop(2):
        y[i] = reduce_sum(W[i, j] * x[j] for j in Fin.loop(2))


@kernel
def largest(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real]) -> None:
    for i in Fin.loop(2):
        y[i] = reduce_max(W[i, j] * x[j] for j in Fin.loop(3))


@kernel
def square(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real]) -> None:
    for i in Fin.loop(2):
        y[i] = reduce_sum(W[i, j] * W[1 - i, j] * x[j] for j in Fin.loop(3))


@pytest.mark.parametrize(
    ("knl", "why"),
    [
        (adds_in_a_loop, "outside a sum over its column"),
        (looks_at_zeros, "is not 0 where"),
        (part_of_the_columns, "does not run over every column"),
        (largest, "'max'"),
        (square, "several of its cells"),
    ],
)
def test_a_read_that_has_no_sparse_form_is_refused(knl, why):
    with pytest.raises(DerivationRefusal, match=why) as refused:
        derive(knl).approximate("W", method="sparsify", mode="structural")
    assert "reduce_sum(W[i, j] * ... for j in Fin[n])" in str(refused.value)


@kernel
def in_a_condition(x: Arr[Fin[3], Real], y: Arr[Fin[2], Real]) -> None:
    for i in Fin.loop(2):
        if W[i, 1] > 1:
            y[i] = reduce_sum(W[i, j] * x[j] for j in Fin.loop(3))


def test_a_table_in_a_condition_is_refused():
    for step in (
        lambda d: d.approximate("W", method="sparsify", mode="structural"),
        lambda d: d.stabilize("W", method="equilibrate"),
    ):
        with pytest.raises(DerivationRefusal, match="in a condition|has conditions"):
            step(derive(in_a_condition))


def test_a_matrix_of_its_own_does_not_replace_a_kernel():
    other, d = np.ones((2, 3)), derive(more_than_a_product)
    for step in (
        lambda: d.approximate(method="sparsify", matrix=other, tol=1e-9),
        lambda: d.stabilize(method="equilibrate", matrix=other),
        lambda: d.stabilize(method="equilibrate", pair=(np.eye(2), other)),
        lambda: DERIVE_METHODS["sparse_matvec"](d, matrix=other),
    ):
        with pytest.raises(DerivationRefusal, match="kernel"):
            step()


# }}}
# {{{ auditing


def test_the_audit_judges_a_table_in_its_own_type():
    @kernel
    def f(x: Arr[Fin[2], np.float32], y: Arr[Fin[1], np.float32]) -> None:
        for i in Fin.loop(1):
            y[i] = reduce_sum(TINY32[i, j] * x[j] for j in Fin.loop(2))

    report = derive(f).audit(check_conditioning=True).conditioning
    assert report.subnormal_count == 1 and report.dtype == "fp32"
    assert any("subnormal" in text for text in report.warnings)
    half = check_conditioning({"a": TINY32.values, "b": np.eye(2)})
    assert [half.per_table[name].dtype for name in "ab"] == ["fp32", "fp64"]
    assert not check_conditioning(TINY32.values, dtype=np.float16).ok


def test_a_wide_range_is_a_warning_and_no_refutation():
    for A in (np.diag([1.0, 1e13]), np.array([[1.0, 0.0], [2.0, 0.0]])):
        report = check_conditioning(A)
        assert report.ok and report.warnings
        assert report.facts[0].status is not Status.REFUTED
    assert not check_conditioning(np.diag([1.0, 1e13]), dynamic_range_fail=1e12).ok
    assert not check_conditioning(np.zeros((2, 1)), check_dead_columns=True).ok


def test_an_empty_matrix_has_no_dead_columns():
    for shape in ((0, 3), (3, 0), (0, 0)):
        A = np.zeros(shape)
        report = check_conditioning(A, check_dead_columns=True, check_dead_rows=True)
        assert report.ok and report.dead_columns == () and report.dead_rows == ()
        assert pack_sparse_verified(A).to_dense().shape == shape
        assert equilibrate_operator(A, axis="both").scaled.shape == shape


# }}}
