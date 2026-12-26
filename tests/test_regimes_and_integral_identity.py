"""Tests for #714 (value-based batch splitting) & #721 (integral identity)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.derive import (
    DerivationRefusal,
    HomogeneousExpr,
    derive_derivative_integral_recurrence,
    derive_homogeneous_integral_recurrence,
)
from loopty.schedule.regimes import (
    Field,
    RegimeCoverageError,
    RegimeOverlapError,
    RegimeRefusal,
    refuse,
    regimes,
    when,
)

# {{{ #714: value-based batch splitting with checked coverage


@kernel
def double_vals(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
    for i in out.dom:
        out[i] = 2.0 * x[i]


@kernel
def square_vals(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
    for i in out.dom:
        out[i] = x[i] * x[i]


def test_regimes_splits_batch_with_group_by_and_plan() -> None:
    growth = Field("growth")
    nodes = Field("nodes")
    axis = Field("axis")

    calls: list[tuple[str, int, tuple[tuple[str, int], ...]]] = []

    def recurrence_faces(x, **_kw):
        calls.append(("recurrence", len(x), ()))
        return 10.0 * x

    def gauss_faces(x, axis, nodes, **_kw):
        calls.append(("gauss", len(x), (("axis", int(axis)), ("nodes", int(nodes)))))
        return x + 100.0 * int(axis) + float(int(nodes))

    cap = 16
    faces = regimes(
        when(growth <= 10, recurrence_faces),
        when(nodes <= cap, gauss_faces, group_by=(axis, nodes)),
        otherwise=refuse("a face needs more than {cap} nodes", cap=cap),
    )

    g = np.array([5, 20, 3, 25, 30, 15], dtype=np.int64)
    n = np.array([4, 8, 12, 8, 12, 8], dtype=np.int64)
    ax = np.array([0, 1, 2, 1, 0, 2], dtype=np.int64)
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)

    plan = faces.plan(growth=g, nodes=n, axis=ax, x=x)
    assert plan.total_points == 6
    assert plan.covered_points == 6
    assert plan.isl_verified is True
    assert plan.clause_counts["recurrence_faces"] == 2
    assert plan.clause_counts["gauss_faces"] == 4
    # (axis=1, nodes=8) has 2 points sharing 1 call -> 4 calls total
    assert plan.num_calls == 4
    assert "6 points" in plan.summary()

    out = faces(growth=g, nodes=n, axis=ax, x=x)
    expected = np.array(
        [
            10.0 * 1.0,
            2.0 + 100.0 * 1 + 8.0,
            10.0 * 3.0,
            4.0 + 100.0 * 1 + 8.0,
            5.0 + 100.0 * 0 + 12.0,
            6.0 + 100.0 * 2 + 8.0,
        ]
    )
    np.testing.assert_allclose(out, expected)
    # Equal (axis=1, nodes=8) shared a single gauss_faces call
    gauss_sizes = sorted(cnt for name, cnt, _ in calls if name == "gauss")
    assert gauss_sizes == [1, 1, 2]

    # Trigger refusal when a point exceeds cap
    n_bad = np.array([4, 24, 12, 8, 12, 8], dtype=np.int64)
    with pytest.raises(RegimeRefusal, match="more than 16 nodes") as exc:
        faces(growth=g, nodes=n_bad, axis=ax, x=x)
    assert exc.value.indices.tolist() == [1]


def test_regimes_isl_static_coverage_and_disjoint_checks() -> None:
    k = Field("k")
    # Uncovered integer gap k == 5 is caught statically by ISL at construction
    with pytest.raises(RegimeCoverageError) as cov_exc:
        regimes(
            when(k <= 4, lambda x: x),
            when(k >= 6, lambda x: x),
        )
    assert cov_exc.value.counterexample == {"k": 5}

    # Complete Presburger cover without otherwise passes ISL statically
    full = regimes(
        when(k <= 4, lambda x: x + 1.0),
        when(k >= 5, lambda x: x - 1.0),
        strict_disjoint=True,
    )
    assert full.isl_verified is True
    out = full(k=np.array([0, 4, 5, 9]), x=np.array([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_allclose(out, [2.0, 3.0, 2.0, 3.0])

    # Overlapping Presburger clauses caught statically under strict_disjoint=True
    with pytest.raises(RegimeOverlapError) as ov_exc:
        regimes(
            when(k <= 5, lambda x: x),
            when(k >= 5, lambda x: x),
            strict_disjoint=True,
        )
    assert ov_exc.value.counterexample == {"k": 5}


def test_regimes_dispatches_compiled_loopty_kernels_in_place() -> None:
    c_double = Schedule(double_vals, target="c").compile_c()
    c_square = Schedule(square_vals, target="c").compile_c()
    tag = Field("tag")

    dispatch = regimes(
        when(tag == 0, c_double, output_arg="out"),
        otherwise=c_square,
        output_arg="out",
    )
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    tags = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    out = np.zeros_like(x)
    res = dispatch(tag=tags, x=x, out=out)
    assert res is out
    np.testing.assert_allclose(out, [2.0, 4.0, 6.0, 16.0, 10.0])


# }}}


# {{{ #721: integral identity derivation step via Euler + divergence theorem


def test_homogeneous_expr_derivatives_euler_and_plane_rewriting() -> None:
    # 3D Laplace kernel K(r) = r^-1 (homogeneous of degree -1)
    k3 = HomogeneousExpr.r_power(3, -1)
    assert k3.homogeneity_degree() == Fraction(-1)
    assert k3.euler_check() is True

    # d/dx (r^-1) = -x * r^-3 (homogeneous of degree -2)
    dk_dx = k3.diff(0)
    assert dk_dx.homogeneity_degree() == Fraction(-2)
    assert dk_dx.euler_check() is True
    pt = (1.5, -0.7, 2.3)
    r = float(np.linalg.norm(pt))
    assert dk_dx.evaluate(pt) == pytest.approx(-pt[0] / (r**3), rel=1e-14)

    # d^2/dx^2 (r^-1) + d^2/dy^2 (r^-1) + d^2/dz^2 (r^-1) == 0 (harmonic!)
    laplacian = k3.diff(0, 2) + k3.diff(1, 2) + k3.diff(2, 2)
    assert laplacian.evaluate(pt) == pytest.approx(0.0, abs=1e-14)

    # Face rewriting: substitute x_0 = 2 into x_0 * r^-3 -> 2 * r^-3
    on_face = dk_dx.rewrite_on_plane(0, 2)
    assert on_face.evaluate((2.0, 3.0, 6.0)) == pytest.approx(
        dk_dx.evaluate((2.0, 3.0, 6.0)), rel=1e-14
    )

    # Mixed homogeneity degrees are refused
    mixed = k3 + dk_dx
    with pytest.raises(DerivationRefusal, match="not homogeneous"):
        mixed.homogeneity_degree()


@pytest.mark.parametrize(
    ("dim", "power", "diff_idx", "alpha", "box", "target"),
    [
        # 2D 1/r (degree -1, d+h+|alpha| = 1)
        (2, -1, (0, 0), (0, 0), [(-0.5, 0.5), (-0.5, 0.5)], (1.7, -1.2)),
        # 2D d_x (1/r) with monomial x * y^2 (degree -2, |alpha|=3, denom=3)
        (2, -1, (1, 0), (1, 2), [(-0.5, 0.5), (-0.25, 0.75)], (1.9, 1.4)),
        # 3D Laplace 1/r (degree -1, d+h+|alpha| = 2)
        (3, -1, (0, 0, 0), (0, 0, 0), [(-0.5, 0.5)] * 3, (1.8, -1.1, 0.9)),
        # 3D d_z (1/r) with monomial x * y (degree -2, |alpha|=2, denom=3)
        (
            3,
            -1,
            (0, 0, 1),
            (1, 1, 0),
            [(-0.4, 0.6), (-0.5, 0.5), (-0.3, 0.7)],
            (2.1, 1.3, -1.5),
        ),
        # 3D biharmonic r (degree +1, d+h+|alpha| = 4)
        (3, 1, (0, 0, 0), (0, 1, 0), [(-0.5, 0.5)] * 3, (1.5, 1.2, 1.1)),
    ],
)
def test_divergence_theorem_volume_recurrence_matches_quadrature(
    dim, power, diff_idx, alpha, box, target
) -> None:
    expr = HomogeneousExpr.r_power(dim, power).multi_diff(diff_idx)
    ident = derive_homogeneous_integral_recurrence(dim, expr, alpha=alpha)
    assert ident.euler_verified is True
    assert ident.denominator == Fraction(dim) + expr.homogeneity_degree() + sum(alpha)
    assert len(ident.faces) == 2 * dim
    vol_q, vol_f, err = ident.verify_numerically(box, target, quad_order=10)
    assert err <= 1e-11 * max(1.0, abs(vol_q))
    assert vol_f == pytest.approx(vol_q, rel=1e-11)


def test_logarithmic_resonance_refused_and_derivative_ibp_recurrence() -> None:
    # 2D r^-2 has d + h + |alpha| = 2 + (-2) + 0 = 0 -> logarithmic resonance
    with pytest.raises(DerivationRefusal, match="logarithmic scaling resonance"):
        derive_homogeneous_integral_recurrence(2, -2, alpha=(0, 0))

    # 3D d_x (r^-2) = -2x r^-4 has degree -3 -> 3 + (-3) + 0 = 0 -> refused
    with pytest.raises(DerivationRefusal, match="logarithmic scaling resonance"):
        derive_homogeneous_integral_recurrence(
            3, HomogeneousExpr.r_power(3, -2).diff(0)
        )

    # Integration-by-parts derivative recurrence
    ibp = derive_derivative_integral_recurrence(3, axis=1, alpha=(2, 3, 0))
    assert ibp.lower_coeff == -3
    assert ibp.lower_alpha == (2, 2, 0)
    assert "- 3 * I_K[2, 2, 0]" in ibp.formula

    ibp0 = derive_derivative_integral_recurrence(3, axis=2, alpha=(2, 3, 0))
    assert ibp0.lower_coeff == 0
    assert ibp0.lower_alpha is None


# }}}
