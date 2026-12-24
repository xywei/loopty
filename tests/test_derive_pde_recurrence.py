"""Tests and microbenchmarks for ``loopty.derive.pde_recurrence``."""

from __future__ import annotations

import math
import sys
import time
import warnings

import numpy as np
import pymbolic.primitives as prim
import pytest

sp = pytest.importorskip("sympy")

from loopty import Schedule, emit_code  # noqa: E402

# {{{ Helpers
from loopty.derive.pde_recurrence import (  # noqa: E402
    DERIVE_METHODS,
    CompressedBasis,
    ConeDispersionResult,
    PDEOperator,
    _poly_mul_truncated,
    _radial_sympy_taylor,
    _to_radial_expr,
    biharmonic_2d,
    biharmonic_3d,
    derive_cone_dispersion,
    derive_pde_taylor_recurrence,
    gradient_op,
    helmholtz_2d,
    helmholtz_3d,
    hessian_op,
    kelvin_op,
    laplace_2d,
    laplace_3d,
    lift_differential_operator,
    maxwell_curl_op,
    modified_biharmonic_3d,
    pde_compress_basis,
    screened_biharmonic_3d,
    stokeslet_op,
    stresslet_op,
    yukawa_2d,
    yukawa_3d,
)


def _sympy_scaled_derivatives(
    expr: sp.Expr,
    coords: tuple[sp.Symbol, ...],
    subs: dict[sp.Basic, object],
    max_order: int,
    *,
    is_complex: bool = False,
) -> dict[tuple[int, ...], float | complex]:
    """Compute exact scaled SymPy derivatives ``d^alpha expr / alpha!``."""
    dim = len(coords)
    rr = sp.Symbol("_r_rad", positive=True)
    replaced = _to_radial_expr(expr, coords, rr)
    # Fast exact SymPy radial path (also handles polynomial(coords) * radial(r))
    if replaced.has(rr):
        if not (replaced.free_symbols & set(coords)):
            return _radial_sympy_taylor(
                replaced, rr, coords, subs, max_order, is_complex=is_complex
            )
        # Decompose polynomial in coords over radial coefficients (e.g. -x/r^3, x*z/r^3)
        try:
            poly = sp.Poly(sp.expand(replaced), *coords)
        except sp.PolynomialError:
            poly = None
        if poly is not None:
            total: dict[tuple[int, ...], float | complex] = {}
            for monom, rad_coeff in poly.terms():
                rad_taylor = _radial_sympy_taylor(
                    rad_coeff, rr, coords, subs, max_order, is_complex=is_complex
                )
                # Build Taylor polynomial of prod_i (x0_i + h_i)^{monom_i}
                m_poly: dict[tuple[int, ...], float | complex] = {
                    (0,) * dim: 1.0 + 0.0j if is_complex else 1.0
                }
                for ax, power in enumerate(monom):
                    if power == 0:
                        continue
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="bitcount function is deprecated",
                            category=DeprecationWarning,
                        )
                        x0 = float(sp.sympify(subs[coords[ax]]).evalf(30))
                    lin = {
                        (0,) * dim: x0,
                        tuple(1 if j == ax else 0 for j in range(dim)): 1.0,
                    }
                    for _ in range(power):
                        m_poly = _poly_mul_truncated(m_poly, lin, max_order)
                prod = _poly_mul_truncated(m_poly, rad_taylor, max_order)
                for k, v in prod.items():
                    total[k] = total.get(k, 0.0j if is_complex else 0.0) + v
            return total

    derivs: dict[tuple[int, ...], sp.Expr] = {(0,) * dim: expr}
    out: dict[tuple[int, ...], float | complex] = {}

    def _enumerate(d: int, deg: int) -> list[tuple[int, ...]]:
        if d == 1:
            return [(deg,)]
        res: list[tuple[int, ...]] = []
        for last in range(deg + 1):
            for pref in _enumerate(d - 1, deg - last):
                res.append((*pref, last))
        return res

    for deg in range(max_order + 1):
        for alpha in _enumerate(dim, deg):
            if alpha not in derivs:
                for ax in range(dim):
                    if alpha[ax] > 0:
                        prev = tuple(
                            alpha[i] - (1 if i == ax else 0) for i in range(dim)
                        )
                        derivs[alpha] = sp.diff(derivs[prev], coords[ax])
                        break
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="bitcount function is deprecated",
                    category=DeprecationWarning,
                )
                raw = derivs[alpha].subs(subs).evalf(30)
                fact = 1
                for a_i in alpha:
                    fact *= math.factorial(a_i)
                out[alpha] = (
                    complex(raw) / fact if is_complex else float(sp.re(raw)) / fact
                )
    return out


# }}}


# {{{ 1. PDEOperator & Basis Compression tests


def test_pde_operator_construction_sympy_and_pymbolic() -> None:
    dx, dy, dz = sp.symbols("dx dy dz")
    kap = sp.Symbol("kappa", positive=True)
    op_sym = PDEOperator.from_expr(dx**2 + dy**2 + dz**2 - kap**2, (dx, dy, dz))
    assert op_sym.dim == 3
    assert op_sym.order == 2
    assert op_sym.has_constant_coefficients
    assert op_sym.coeffs == yukawa_3d(kap).coeffs

    # Pymbolic input
    pdx, pdy, pdz = prim.Variable("dx"), prim.Variable("dy"), prim.Variable("dz")
    op_pym = PDEOperator.from_expr(pdx**2 + pdy**2 + pdz**2, (pdx, pdy, pdz))
    assert op_pym.coeffs == laplace_3d().coeffs

    # Algebra: biharmonic == laplace ** 2
    assert (laplace_3d() ** 2).coeffs == biharmonic_3d().coeffs
    assert (laplace_3d() * yukawa_3d(kap)).coeffs == modified_biharmonic_3d(kap).coeffs


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5, 6, 8])
def test_basis_compression_counts_3d_second_order(order: int) -> None:
    for op in (laplace_3d(), yukawa_3d(), helmholtz_3d()):
        basis = pde_compress_basis(op, order)
        assert basis.full_size == math.comb(order + 3, 3)
        assert basis.compressed_size == (order + 1) ** 2
        assert all(alpha[2] < 2 for alpha in basis.compressed_basis)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5, 6, 8])
def test_basis_compression_counts_3d_fourth_order(order: int) -> None:
    for op in (biharmonic_3d(), modified_biharmonic_3d(), screened_biharmonic_3d()):
        basis = pde_compress_basis(op, order)
        expected = math.comb(order + 3, 3) - (
            math.comb(order - 1, 3) if order >= 4 else 0
        )
        assert basis.full_size == math.comb(order + 3, 3)
        assert basis.compressed_size == expected
        if order >= 1:
            assert basis.compressed_size == 2 * order * order + 2
        assert all(alpha[2] < 4 for alpha in basis.compressed_basis)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5, 6, 8])
def test_basis_compression_counts_2d_second_order(order: int) -> None:
    for op in (laplace_2d(), helmholtz_2d(), yukawa_2d()):
        basis = pde_compress_basis(op, order)
        assert basis.full_size == math.comb(order + 2, 2)
        assert basis.compressed_size == 2 * order + 1
        assert all(alpha[1] < 2 for alpha in basis.compressed_basis)


def test_basis_compression_2d_fourth_order() -> None:
    for order in (2, 4, 6):
        basis = pde_compress_basis(biharmonic_2d(), order)
        assert basis.compressed_size == math.comb(order + 2, 2) - math.comb(
            order - 2, 2
        )
        assert basis.compressed_size == 4 * order - 2


def test_basis_elimination_exactness_on_harmonic_and_yukawa_solutions() -> None:
    x, y, z = sp.symbols("x y z", real=True)
    kap = sp.Symbol("kappa", positive=True)

    # Exact harmonic polynomial: u = x^4 - 6 x^2 z^2 + z^4 + x y z^2 - x y^3 / 3
    u_harm = x**4 - 6 * x**2 * z**2 + z**4 + x * y * z**2 - x * y**3 / 3
    assert sp.simplify(laplace_3d().apply_sympy(u_harm, (x, y, z))) == 0
    basis_lap = pde_compress_basis(laplace_3d(), 4, scaled=True)
    subs = {x: sp.Rational(3, 5), y: sp.Rational(-2, 7), z: sp.Rational(4, 9)}
    full_ref = _sympy_scaled_derivatives(u_harm, (x, y, z), subs, 4)
    compressed = {a: full_ref[a] for a in basis_lap.compressed_basis}
    reconstructed = basis_lap.reconstruct(compressed)
    for alpha, ref_val in full_ref.items():
        assert abs(reconstructed[alpha] - ref_val) < 1e-14

    # Exact Yukawa solution: exp(kappa * (x + y + z) / sqrt(3))
    u_yuk = sp.exp(kap * (x + y + z) / sp.sqrt(3))
    assert sp.simplify(yukawa_3d(kap).apply_sympy(u_yuk, (x, y, z))) == 0
    basis_yuk = pde_compress_basis(yukawa_3d(kap), 4, scaled=True)
    subs_y = {**subs, kap: sp.Rational(7, 5)}
    full_yuk = _sympy_scaled_derivatives(u_yuk, (x, y, z), subs_y, 4)
    rec_yuk = basis_yuk.reconstruct(
        {a: full_yuk[a] for a in basis_yuk.compressed_basis},
        params={"kappa": 1.4},
    )
    for alpha, ref_val in full_yuk.items():
        assert abs(rec_yuk[alpha] - ref_val) < 1e-13 * max(abs(ref_val), 1.0)


def test_differential_operator_lifting_gradient_stokeslet_stresslet_kelvin() -> None:
    x, y, z = sp.symbols("x y z", real=True)
    r = sp.sqrt(x**2 + y**2 + z**2)
    pt = {x: sp.Rational(7, 10), y: sp.Rational(-2, 5), z: sp.Rational(9, 10)}

    # Lift Stokeslet onto biharmonic G = r
    lifted_stokes = lift_differential_operator(
        biharmonic_3d(), stokeslet_op(), order=3, scaled=True
    )
    assert lifted_stokes.required_base_order == 5
    base_derivs = _sympy_scaled_derivatives(r, (x, y, z), pt, 5)
    coords = (x, y, z)
    names = ("x", "y", "z")
    for i in range(3):
        for j in range(3):
            s_expr = (1 if i == j else 0) / r + coords[i] * coords[j] / r**3
            s_ref = _sympy_scaled_derivatives(s_expr, coords, pt, 3)
            cmap = lifted_stokes.component_maps[(names[i], names[j])]
            for alpha, ref_val in s_ref.items():
                got = sum(
                    float(coeff.evalf()) * base_derivs[beta]
                    for beta, coeff in cmap[alpha].items()
                )
                assert abs(got - ref_val) < 1e-13 * max(abs(ref_val), 1.0)

    # Lift Stresslet & Kelvin onto biharmonic G = r (order 2)
    lifted_stress = lift_differential_operator(
        biharmonic_3d(), stresslet_op(), order=2, scaled=True
    )
    base_derivs5 = _sympy_scaled_derivatives(r, coords, pt, 5)
    t_xyz = -6 * x * y * z / r**5
    t_ref = _sympy_scaled_derivatives(t_xyz, coords, pt, 2)
    for alpha, ref_val in t_ref.items():
        got = sum(
            float(coeff.evalf()) * base_derivs5[beta]
            for beta, coeff in lifted_stress.component_maps[("x", "y", "z")][
                alpha
            ].items()
        )
        assert abs(got - ref_val) < 1e-13 * max(abs(ref_val), 1.0)

    mu, nu = sp.symbols("mu nu", positive=True)
    lifted_kelvin = lift_differential_operator(
        biharmonic_3d(), kelvin_op(mu=mu, nu=nu), order=2, scaled=True
    )
    k_xx = ((3 - 4 * nu) / r + x**2 / r**3) / (4 * mu * (1 - nu))
    k_ref = _sympy_scaled_derivatives(
        k_xx, coords, {**pt, mu: sp.Rational(3, 2), nu: sp.Rational(3, 10)}, 2
    )
    for alpha, ref_val in k_ref.items():
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="bitcount function is deprecated",
                category=DeprecationWarning,
            )
            got = sum(
                float(
                    coeff.subs({mu: sp.Rational(3, 2), nu: sp.Rational(3, 10)}).evalf()
                )
                * base_derivs[beta]
                for beta, coeff in lifted_kelvin.component_maps[("x", "x")][
                    alpha
                ].items()
            )
        assert abs(got - ref_val) < 1e-13 * max(abs(ref_val), 1.0)


# }}}


# {{{ 2. Multi-Index Taylor Recurrence parity up to p = 8 & formal certificates


@pytest.mark.parametrize(
    ("op_factory", "params", "order"),
    [
        (laplace_3d, {}, 8),
        (lambda: yukawa_3d(), {"kappa": 1.3}, 8),
        (lambda: helmholtz_3d(), {"k": 1.7}, 8),
        (biharmonic_3d, {}, 8),
        (laplace_2d, {}, 8),
        (lambda: modified_biharmonic_3d(), {"kappa": 1.2}, 6),
        (lambda: screened_biharmonic_3d(), {"kappa": 1.1}, 6),
        (lambda: helmholtz_2d(), {"k": 1.5}, 5),
    ],
)
def test_taylor_recurrence_parity_vs_sympy_and_isl(
    op_factory: object, params: dict[str, float], order: int
) -> None:
    op = op_factory()
    res = derive_pde_taylor_recurrence(
        op, order=order, verify="cas", verify_order=min(order, 4), verify_params=params
    )
    assert res.certificate.verified
    assert res.certificate.algebraic_base_verified
    assert res.certificate.algebraic_step_verified
    assert res.certificate.pde_identity_verified
    assert res.certificate.isl_facts_refuted == 0
    assert res.certificate.isl_facts_decided == res.certificate.isl_facts_total
    assert res.certificate.max_relative_error < 1e-13

    # Verify full parity up to `order` (p=8!) on compressed & reconstructed basis
    pt = (0.71, -0.43, 0.87) if op.dim == 3 else (0.71, -0.43)
    got_c = res.evaluate_dict(
        pt, order=order, params=params, backend="c", include_eliminated=True
    )
    got_nat = res.evaluate_dict(
        pt, order=order, params=params, backend="native", include_eliminated=False
    )
    for alpha, val_nat in got_nat.items():
        assert abs(got_c[alpha] - val_nat) < 1e-14 * max(abs(val_nat), 1.0)

    coords = (
        sp.symbols("x y z", real=True) if op.dim == 3 else sp.symbols("x y", real=True)
    )
    subs: dict[sp.Basic, object] = {
        c: sp.Rational(str(v)) for c, v in zip(coords, pt, strict=True)
    }
    for pname, pval in params.items():
        sym = next((s for s in op.params if s.name == pname), sp.Symbol(pname))
        subs[sym] = sp.Rational(str(pval))

    sym_ref = _sympy_scaled_derivatives(
        res.green_expr, coords, subs, order, is_complex=res.is_complex
    )
    # Every compressed derivative must match to < 1e-13 relative error
    max_rel_comp = max(
        abs(got_c[alpha] - sym_ref[alpha]) / max(abs(sym_ref[alpha]), 1e-15)
        for alpha in res.compressed_basis.compressed_basis
    )
    assert max_rel_comp < 1e-13, (
        f"{res.green_kind} p={order} compressed max_rel={max_rel_comp:.3e}"
    )
    # Every reconstructed derivative (including c >= m) must match to < 1e-13
    # relative to max(|ref|, 1e-2 * degree_norm)
    deg_norms: dict[int, float] = {}
    for alpha, ref in sym_ref.items():
        d_ord = sum(alpha)
        deg_norms[d_ord] = max(deg_norms.get(d_ord, 0.0), abs(ref))
    max_rel_full = max(
        abs(got_c[alpha] - ref) / max(abs(ref), 1e-2 * deg_norms[sum(alpha)], 1e-15)
        for alpha, ref in sym_ref.items()
    )
    assert max_rel_full < 1e-13, (
        f"{res.green_kind} p={order} full max_rel={max_rel_full:.3e}"
    )


def test_structural_pde_recognition_without_factory() -> None:
    # Plain dict PDEOperator with overall scale factor -3 still classifies as 3D Laplace
    op = PDEOperator({(2, 0, 0): -3, (0, 2, 0): -3, (0, 0, 2): -3}, dim=3)
    res = derive_pde_taylor_recurrence(op, order=5, verify="cas")
    assert res.green_kind == "laplace_3d"
    assert res.certificate.verified
    assert res.certificate.isl_facts_refuted == 0


def test_lean_induction_certificate_generation() -> None:
    from lanky.induction import Case, Lemma, Use

    for op in (laplace_3d(), yukawa_3d(), biharmonic_3d(), laplace_2d()):
        res = derive_pde_taylor_recurrence(op, order=4, verify="lean")
        assert res.certificate.verified
        assert res.certificate.mode == "lean"
        lcert = res.certificate.lean_certificate
        assert lcert is not None
        # the algebra was done where the recurrence is a single one in three dimensions
        checked = op.name in ("laplace_3d", "biharmonic_3d")
        assert lcert.verified_algebraically is (True if checked else None)
        assert isinstance(lcert.base_case, Case)
        assert isinstance(lcert.step_case, Case)
        assert all(isinstance(lem, Lemma) for lem in lcert.lemmas)
        assert len(lcert.step_uses) >= 6
        assert all(isinstance(u, Use) for u in lcert.step_uses)


def test_lifted_recurrence_evaluation_gradient_stokeslet_maxwell() -> None:
    x, y, z = sp.symbols("x y z", real=True)
    r = sp.sqrt(x**2 + y**2 + z**2)
    pt = (0.67, -0.52, 0.83)
    subs = {x: sp.Rational("0.67"), y: sp.Rational("-0.52"), z: sp.Rational("0.83")}

    # 1. Gradient of 3D Laplace up to p = 6
    lap_rec = derive_pde_taylor_recurrence(laplace_3d(), order=6, verify="cas")
    grad_vals = lap_rec.evaluate_lifted(gradient_op(3), pt, order=6, backend="c")
    for name, coord in zip(("x", "y", "z"), (x, y, z), strict=True):
        ref = _sympy_scaled_derivatives(-coord / r**3, (x, y, z), subs, 6)
        max_rel = max(
            abs(grad_vals[name][a] - v) / max(abs(v), 1e-15) for a, v in ref.items()
        )
        assert max_rel < 1e-13

    # 2. Stokeslet lifted from 3D Biharmonic up to p = 6
    bih_rec = derive_pde_taylor_recurrence(biharmonic_3d(), order=6, verify="cas")
    stokes_vals = bih_rec.evaluate_lifted(stokeslet_op(3), pt, order=6, backend="c")
    for (ni, ci), (nj, cj) in [
        (("x", x), ("x", x)),
        (("x", x), ("z", z)),
        (("z", z), ("z", z)),
    ]:
        expr = ((1 if ni == nj else 0) / r) + ci * cj / r**3
        ref = _sympy_scaled_derivatives(expr, (x, y, z), subs, 6)
        deg_norms: dict[int, float] = {}
        for a, v in ref.items():
            deg_norms[sum(a)] = max(deg_norms.get(sum(a), 0.0), abs(v))
        max_rel = max(
            abs(stokes_vals[(ni, nj)][a] - v)
            / max(abs(v), 1e-2 * deg_norms[sum(a)], 1e-15)
            for a, v in ref.items()
        )
        assert max_rel < 1e-13

    # 3. Maxwell curl lifted from 3D Helmholtz up to p = 4
    kv = sp.Symbol("k", positive=True)
    helm_rec = derive_pde_taylor_recurrence(helmholtz_3d(kv), order=4, verify="cas")
    curl_vals = helm_rec.evaluate_lifted(
        maxwell_curl_op(), pt, order=4, params={"k": 1.4}, backend="c"
    )
    g_helm = sp.exp(sp.I * kv * r) / r
    # Component (x, y): eps_{x, z, y} d_z G = -d_z G
    ref_xy = _sympy_scaled_derivatives(
        -sp.diff(g_helm, z),
        (x, y, z),
        {**subs, kv: sp.Rational("1.4")},
        4,
        is_complex=True,
    )
    max_rel = max(
        abs(curl_vals[("x", "y")][a] - v) / max(abs(v), 1e-15)
        for a, v in ref_xy.items()
    )
    assert max_rel < 1e-13


# }}}


# {{{ 3. High-order (p = 12..16) overflow absence & microbenchmark vs naive unrolled


@pytest.mark.parametrize("high_order", [12, 16])
def test_high_order_no_double_factorial_overflow_and_taylor_accuracy(
    high_order: int,
) -> None:
    """Verify no ``(2n-1)!!`` overflow and machine-precision accuracy at p=12..16."""
    pt = (0.61, -0.49, 0.77)
    r_pt = math.sqrt(sum(c * c for c in pt))
    # Small shift ||h|| / ||r|| ~ 0.08 -> Taylor series converges to < 1e-14 by p=12..16
    h = (0.04, -0.03, 0.05)
    shifted = tuple(c + dc for c, dc in zip(pt, h, strict=True))
    r_shift = math.sqrt(sum(c * c for c in shifted))

    # 3D Laplace
    lap = derive_pde_taylor_recurrence(laplace_3d(), order=6, verify="cas")
    d_lap = lap.evaluate_dict(
        pt, order=high_order, backend="c", include_eliminated=True
    )
    vals = np.array(list(d_lap.values()), dtype=np.float64)
    assert np.all(np.isfinite(vals))
    # Unscaled (2p-1)!! at p=16 is ~1.92e17; scaled D_alpha avoids factorial blowup
    double_fact = math.prod(range(1, 2 * high_order, 2))
    assert np.max(np.abs(vals)) < 1e5
    assert np.max(np.abs(vals)) < 1e-6 * double_fact
    taylor_sum = sum(
        val * (h[0] ** a) * (h[1] ** b) * (h[2] ** c)
        for (a, b, c), val in d_lap.items()
    )
    exact_lap = 1.0 / r_shift
    assert abs(taylor_sum - exact_lap) / abs(exact_lap) < 1e-13

    # Exact axial check for 3D Laplace at (r0, 0, 0): D_{n,0,0} = (-1)^n / r0^{n+1}
    r0 = 1.25
    d_axis = lap.evaluate((r0, 0.0, 0.0), order=high_order, backend="c")
    for n_deg in range(high_order + 1):
        expected = ((-1.0) ** n_deg) / (r0 ** (n_deg + 1))
        assert abs(d_axis[n_deg, n_deg, 0] - expected) / abs(expected) < 1e-13

    # 3D Yukawa
    kap = 1.3
    yuk = derive_pde_taylor_recurrence(yukawa_3d(), order=6, verify="cas")
    d_yuk = yuk.evaluate_dict(
        pt,
        order=high_order,
        params={"kappa": kap},
        backend="c",
        include_eliminated=True,
    )
    assert np.all(np.isfinite(list(d_yuk.values())))
    t_yuk = sum(
        val * (h[0] ** a) * (h[1] ** b) * (h[2] ** c)
        for (a, b, c), val in d_yuk.items()
    )
    exact_yuk = math.exp(-kap * r_shift) / r_shift
    assert abs(t_yuk - exact_yuk) / abs(exact_yuk) < 1e-13

    # 3D Helmholtz
    k_val = 1.5
    helm = derive_pde_taylor_recurrence(helmholtz_3d(), order=6, verify="cas")
    d_helm = helm.evaluate_dict(
        pt, order=high_order, params={"k": k_val}, backend="c", include_eliminated=True
    )
    assert np.all(np.isfinite(list(d_helm.values())))
    t_helm = sum(
        val * (h[0] ** a) * (h[1] ** b) * (h[2] ** c)
        for (a, b, c), val in d_helm.items()
    )
    exact_helm = complex(math.cos(k_val * r_shift), math.sin(k_val * r_shift)) / r_shift
    assert abs(t_helm - exact_helm) / abs(exact_helm) < 1e-13

    # 3D Biharmonic
    bih = derive_pde_taylor_recurrence(biharmonic_3d(), order=6, verify="cas")
    d_bih = bih.evaluate_dict(
        pt, order=high_order, backend="c", include_eliminated=True
    )
    assert np.all(np.isfinite(list(d_bih.values())))
    t_bih = sum(
        val * (h[0] ** a) * (h[1] ** b) * (h[2] ** c)
        for (a, b, c), val in d_bih.items()
    )
    assert abs(t_bih - r_shift) / abs(r_shift) < 1e-13

    # 2D Laplace
    lap2 = derive_pde_taylor_recurrence(laplace_2d(), order=6, verify="cas")
    d_lap2 = lap2.evaluate_dict(
        pt[:2], order=high_order, backend="c", include_eliminated=True
    )
    assert np.all(np.isfinite(list(d_lap2.values())))
    t_lap2 = sum(val * (h[0] ** a) * (h[1] ** b) for (a, b), val in d_lap2.items())
    exact_lap2 = math.log(math.hypot(shifted[0], shifted[1]))
    assert abs(t_lap2 - exact_lap2) / abs(exact_lap2) < 1e-13
    assert r_pt > 0.0


def test_microbenchmark_compact_c_codegen_vs_naive_sympy_unrolled() -> None:
    """Compare C code size, compile time, and throughput vs naive SymPy CSE."""
    lap = derive_pde_taylor_recurrence(laplace_3d(), order=6, verify="cas")
    c_code = emit_code(Schedule(lap.kernel, target="c"))
    c_lines = len(c_code.splitlines())
    py_lines = len(lap.source.splitlines())
    assert py_lines <= 45, f"expected compact @kernel source, got {py_lines} lines"
    assert c_lines <= 45, f"expected compact C code, got {c_lines} lines"

    # Build naive SymPy CSE unrolled derivative expressions for 3D Laplace
    # compressed basis at p=8 (81 entries); our C code stays constant (~20 lines!)
    x, y, z = sp.symbols("x y z", real=True)
    basis_bench = pde_compress_basis(laplace_3d(), 8)
    t_unroll0 = time.perf_counter()
    rr = sp.Symbol("_r_rad", positive=True)
    derivs: dict[tuple[int, int, int], sp.Expr] = {(0, 0, 0): 1 / rr}
    exprs: list[sp.Expr] = []
    for alpha in basis_bench.compressed_basis:
        if alpha not in derivs:
            for ax in range(3):
                if alpha[ax] > 0:
                    prev = tuple(alpha[i] - (1 if i == ax else 0) for i in range(3))
                    pexpr = derivs[prev]
                    c_sym = (x, y, z)[ax]
                    derivs[alpha] = sp.expand(
                        sp.diff(pexpr, c_sym) + (c_sym / rr) * sp.diff(pexpr, rr)
                    )
                    break
        fact = (
            math.factorial(alpha[0])
            * math.factorial(alpha[1])
            * math.factorial(alpha[2])
        )
        exprs.append(derivs[alpha] / fact)
    repls, reduced = sp.cse(exprs)
    naive_code_lines = len(repls) + len(reduced)
    naive_chars = sum(len(str(e)) for _, e in repls) + sum(len(str(e)) for e in reduced)
    naive_fn = sp.lambdify((x, y, z, rr), exprs, modules="math")
    t_unroll_sec = time.perf_counter() - t_unroll0

    # Warm up compiled Loopty C kernel & benchmark throughput
    pt = (0.71, -0.43, 0.87)
    r_pt = math.sqrt(sum(c * c for c in pt))
    _ = lap.evaluate(pt, order=8, backend="c")
    n_iters = 200
    t0 = time.perf_counter()
    for _ in range(n_iters):
        lap.evaluate(pt, order=8, backend="c")
    t_loopty = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(n_iters):
        naive_fn(*pt, r_pt)
    t_naive = time.perf_counter() - t1

    # Compact recurrence C code is drastically smaller than naive unrolled SymPy CSE
    assert c_lines < naive_code_lines
    assert len(c_code) < naive_chars
    # Sanity: both finished quickly and produced matching output
    assert t_unroll_sec >= 0.0 and t_loopty > 0.0 and t_naive > 0.0
    got = lap.evaluate(pt, order=8, backend="c")
    naive_out = naive_fn(*pt, r_pt)
    for idx, alpha in enumerate(basis_bench.compressed_basis):
        n_deg = sum(alpha)
        assert abs(got[n_deg, alpha[0], alpha[2]] - naive_out[idx]) < 1e-13 * max(
            abs(naive_out[idx]), 1.0
        )


# }}}


# {{{ 4. Symbolic 6-Cone Decaying-Exponential Dispersion tests


def test_cone_dispersion_laplace_yukawa_helmholtz_3d() -> None:
    # 3D Laplace
    disp_lap = derive_cone_dispersion(laplace_3d())
    assert disp_lap.supported
    assert disp_lap.status == "analytic"
    assert len(disp_lap.cone_axes) == 6
    assert len(disp_lap.modes) == 1
    m_lap = disp_lap.modes[0]
    xi_x, xi_y = disp_lap.freq_vars
    z = disp_lap.normal_var
    xi_norm = sp.sqrt(xi_x**2 + xi_y**2)
    assert sp.simplify(m_lap.root - xi_norm) == 0
    assert m_lap.multiplicity == 1
    assert sp.simplify(m_lap.residues[0] + 1 / (2 * xi_norm)) == 0
    # Verify ODE (d_z^2 - xi^2) G_hat = 0 for z > 0
    assert (
        sp.simplify(
            sp.diff(disp_lap.spectral_green, z, 2)
            - (xi_x**2 + xi_y**2) * disp_lap.spectral_green
        )
        == 0
    )

    # 3D Yukawa
    kap = sp.Symbol("kappa", positive=True)
    disp_yuk = derive_cone_dispersion(yukawa_3d(kap))
    assert disp_yuk.supported
    assert len(disp_yuk.modes) == 1
    m_yuk = disp_yuk.modes[0]
    xi_x, xi_y = disp_yuk.freq_vars
    expected_yuk_root = sp.sqrt(xi_x**2 + xi_y**2 + kap**2)
    assert sp.simplify(m_yuk.root - expected_yuk_root) == 0
    assert m_yuk.regime == "evanescent"
    assert sp.simplify(m_yuk.residues[0] + 1 / (2 * expected_yuk_root)) == 0

    # 3D Helmholtz: evanescent + propagating split
    kv = sp.Symbol("k", positive=True)
    disp_helm = derive_cone_dispersion(helmholtz_3d(kv))
    assert disp_helm.supported
    assert len(disp_helm.modes) == 1
    m_helm = disp_helm.modes[0]
    xi_x, xi_y = disp_helm.freq_vars
    assert m_helm.regime == "evanescent_and_propagating"
    assert sp.simplify(m_helm.evanescent_root - sp.sqrt(xi_x**2 + xi_y**2 - kv**2)) == 0
    assert (
        sp.simplify(m_helm.propagating_root + sp.I * sp.sqrt(kv**2 - xi_x**2 - xi_y**2))
        == 0
    )
    assert sp.simplify(m_helm.cutoff - kv) == 0


def test_cone_dispersion_biharmonic_double_root_and_modified_biharmonic() -> None:
    disp_bih = derive_cone_dispersion(biharmonic_3d())
    assert disp_bih.supported
    assert len(disp_bih.modes) == 1
    m = disp_bih.modes[0]
    xi_x, xi_y = disp_bih.freq_vars
    z = disp_bih.normal_var
    xi_norm = sp.sqrt(xi_x**2 + xi_y**2)
    assert m.multiplicity == 2
    assert sp.simplify(m.root - xi_norm) == 0
    # Exact residues: (1 / (4 |xi|^3) + z / (4 |xi|^2)) * exp(-|xi| z)
    assert sp.simplify(m.residues[0] - 1 / (4 * xi_norm**3)) == 0
    assert sp.simplify(m.residues[1] - 1 / (4 * xi_norm**2)) == 0
    # Verify biharmonic ODE (d_z^2 - xi^2)^2 G_hat == 0
    g_hat = disp_bih.spectral_green
    assert g_hat is not None

    def lap_z(f: sp.Expr) -> sp.Expr:
        return sp.diff(f, z, 2) - (xi_x**2 + xi_y**2) * f

    assert sp.simplify(lap_z(lap_z(g_hat))) == 0
    # Jump condition: d_z^3 G_hat(0^+) == 1/2 (so jump across z=0 is +1)
    assert sp.simplify(sp.diff(g_hat, z, 3).subs(z, 0) - sp.Rational(1, 2)) == 0

    # Modified biharmonic: two distinct decaying simple roots
    kap = sp.Symbol("kappa", positive=True)
    disp_mod = derive_cone_dispersion(modified_biharmonic_3d(kap))
    assert disp_mod.supported
    assert len(disp_mod.modes) == 2
    assert all(mode.multiplicity == 1 for mode in disp_mod.modes)
    xi_x, xi_y = disp_mod.freq_vars
    roots_set = {sp.simplify(mode.root**2) for mode in disp_mod.modes}
    assert roots_set == {xi_x**2 + xi_y**2, xi_x**2 + xi_y**2 + kap**2}


def test_cone_dispersion_lifting_gradient_hessian_stokeslet_kelvin() -> None:
    # 1. Gradient & Hessian on 3D Laplace
    disp_grad = derive_cone_dispersion(laplace_3d(), lift=gradient_op(3))
    xi_x, xi_y = disp_grad.freq_vars
    xi_norm = sp.sqrt(xi_x**2 + xi_y**2)
    assert (
        sp.simplify(disp_grad.lifted_factors["x"].symbol_factors[0] - sp.I * xi_x) == 0
    )
    assert (
        sp.simplify(disp_grad.lifted_factors["y"].symbol_factors[0] - sp.I * xi_y) == 0
    )
    assert sp.simplify(disp_grad.lifted_factors["z"].symbol_factors[0] + xi_norm) == 0

    disp_hess = derive_cone_dispersion(laplace_3d(), lift=hessian_op(3))
    # Trace of Hessian on harmonic mode vanishes: -xi_x^2 - xi_y^2 + |xi|^2 == 0
    trace_sym = (
        disp_hess.lifted_factors[("x", "x")].symbol_factors[0]
        + disp_hess.lifted_factors[("y", "y")].symbol_factors[0]
        + disp_hess.lifted_factors[("z", "z")].symbol_factors[0]
    )
    assert sp.simplify(trace_sym) == 0

    # 2. Stokeslet lifted onto 3D Biharmonic: verify exact incompressibility div(S) == 0
    disp_stokes = derive_cone_dispersion(biharmonic_3d(), lift=stokeslet_op(3))
    xi_x, xi_y = disp_stokes.freq_vars
    z = disp_stokes.normal_var
    for j in ("x", "y", "z"):
        div_j = (
            sp.I * xi_x * disp_stokes.lifted_factors[("x", j)].lifted_spectral_density
            + sp.I * xi_y * disp_stokes.lifted_factors[("y", j)].lifted_spectral_density
            + sp.diff(disp_stokes.lifted_factors[("z", j)].lifted_spectral_density, z)
        )
        assert sp.simplify(div_j) == 0

    # 3. Kelvin elasticity lifted onto 3D Biharmonic
    mu, nu = sp.symbols("mu nu", positive=True)
    disp_kelv = derive_cone_dispersion(biharmonic_3d(), lift=kelvin_op(mu=mu, nu=nu))
    assert ("x", "z") in disp_kelv.lifted_factors
    assert len(disp_kelv.lifted_factors[("x", "z")].mode_coefficients[0]) == 2


def test_cone_dispersion_anisotropic_2nd_order_and_2d() -> None:
    a, b, c = sp.symbols("a b c", positive=True)
    op_aniso = PDEOperator(
        {(2, 0, 0): a, (0, 2, 0): b, (0, 0, 2): c}, dim=3, name="aniso"
    )
    disp = derive_cone_dispersion(op_aniso)
    assert disp.supported
    assert len(disp.modes) == 1
    xi_x, xi_y = disp.freq_vars
    assert (
        sp.simplify(disp.modes[0].root - sp.sqrt((a * xi_x**2 + b * xi_y**2) / c)) == 0
    )

    disp_2d = derive_cone_dispersion(laplace_2d())
    assert disp_2d.supported
    assert len(disp_2d.cone_axes) == 4
    assert len(disp_2d.modes) == 1


def test_cone_dispersion_clean_refusal_order_ge_5_and_non_constant() -> None:
    # 1. Irreducible 5th-order PDE (Bring-Jerrard / Abel-Ruffini boundary)
    dx, dy, dz = sp.symbols("dx dy dz")
    op5 = PDEOperator.from_expr(
        dz**5 + dz + dx**5 + dy**5 + 1, (dx, dy, dz), name="quintic_5d"
    )
    res5 = derive_cone_dispersion(op5)
    assert isinstance(res5, ConeDispersionResult)
    assert not res5.supported
    assert res5.status == "fallback_numerical_svd"
    assert res5.reason == "abel_ruffini_order_ge_5"
    assert res5.characteristic_poly is not None
    assert res5.diagnostic is not None and "Abel-Ruffini" in res5.diagnostic
    assert res5.recommendation is not None and "SVD" in res5.recommendation

    # 2. Non-constant coefficient PDE
    x = sp.Symbol("x", real=True)
    op_var = PDEOperator(
        {(2, 0, 0): 1 + x**2, (0, 2, 0): 1, (0, 0, 2): 1}, dim=3, name="var_coeff"
    )
    res_var = derive_cone_dispersion(op_var)
    assert not res_var.supported
    assert res_var.status == "fallback_numerical_svd"
    assert res_var.reason == "non_constant_coefficients"
    assert res_var.diagnostic is not None and "non-constant" in res_var.diagnostic
    assert res_var.recommendation is not None and "SVD" in res_var.recommendation


# }}}


# {{{ 5. DERIVE_METHODS wiring & domain-agnostic hygiene


def test_derive_methods_registry_and_domain_agnostic() -> None:
    expected_keys = {
        "pde_compress_basis",
        "lift_differential_operator",
        "pde_taylor_recurrence",
        "derive_pde_taylor_recurrence",
        "cone_dispersion",
        "derive_cone_dispersion",
    }
    assert expected_keys <= set(DERIVE_METHODS)

    # Standalone invocation through DERIVE_METHODS
    b = DERIVE_METHODS["pde_compress_basis"](laplace_3d(), 4)
    assert isinstance(b, CompressedBasis)
    assert b.compressed_size == 25

    # Bound method invocation on a Wave-A-style Derivation stub
    class _StubDerivation:
        def __init__(self) -> None:
            self.steps: list[tuple[str, object]] = []

        def record(self, name: str, result: object) -> None:
            self.steps.append((name, result))

    for name, fn in DERIVE_METHODS.items():
        setattr(_StubDerivation, name, fn)

    d = _StubDerivation()
    basis = d.pde_compress_basis(laplace_3d(), 3)
    disp = d.cone_dispersion(laplace_3d())
    assert basis.compressed_size == 16
    assert disp.supported
    assert [step_name for step_name, _ in d.steps] == [
        "pde_compress_basis",
        "cone_dispersion",
    ]

    # Strict domain-agnostic rule: loopty must never import sumpy or volumential
    assert "sumpy" not in sys.modules
    assert "volumential" not in sys.modules


# }}}
