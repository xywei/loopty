"""Phase 3 tests for loopty.methods (fft, ode, quadrature, minres, lanczos) & #985."""

from __future__ import annotations

import importlib
import math
import subprocess
import sys
import warnings

import numpy as np
import pytest

from loopty import decided_facts
from loopty.backends import doctor, known_faults
from loopty.backends.known_faults import (
    KNOWN_FAULTS,
    FaultyCompilerError,
    Finding,
    OpenCLDevice,
    Outcome,
    UncheckedCompiler,
    flags_that_avoid,
)
from loopty.methods import (
    DEFAULT_REGISTRY,
    fft,
    get_method,
    krylov,
    list_methods,
    ode,
    quadrature,
    search_methods,
)

# ---------------------------------------------------------------------------
# 1. Zero eager loopy / islpy imports & catalogue discovery
# ---------------------------------------------------------------------------


def test_phase3_modules_import_strictly_lazily() -> None:
    """Importing fft, ode, quadrature, krylov & browsing loads no loopy or islpy."""
    probe = """
import sys
import loopty.methods as lm
from loopty.methods import fft, krylov, ode, quadrature

assert lm.fft is fft
assert lm.ode is ode
assert lm.quadrature is quadrature
assert lm.krylov is krylov

all_methods = lm.list_methods()
assert len(all_methods) >= 30
assert len(lm.list_methods(domain="fft")) == 4
assert len(lm.list_methods(domain="ode")) == 3
assert len(lm.list_methods(domain="quadrature")) == 2
assert len(lm.list_methods(domain="krylov")) == 6
assert lm.get_method("walsh_hadamard").spec.lanky_ref == "lanky.algebra.walsh_hadamard"

bad = [m for m in ("loopy", "islpy", "pyopencl") if m in sys.modules]
assert not bad, f"Unexpected heavy imports: {bad}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_phase3_catalogue_registration_and_lanky_specs() -> None:
    expected_domains = {"fft", "ode", "quadrature", "krylov"}
    assert expected_domains.issubset(set(DEFAULT_REGISTRY.domains()))

    expected_names = {
        "walsh_hadamard",
        "fft_1d",
        "dft_1d",
        "dct_ii_1d",
        "rk4_step",
        "velocity_verlet_step",
        "gauss_legendre_quad",
        "singular_quadrature",
        "weighted_quadrature",
        "minres",
        "lanczos",
    }
    all_names = {m.name for m in list_methods()}
    assert expected_names.issubset(all_names)

    assert any(m.name == "walsh_hadamard" for m in search_methods("walsh_hadamard"))
    assert any(m.name == "singular_quadrature" for m in search_methods("legendre"))
    assert any(m.name == "minres" for m in search_methods("indefinite"))
    assert any(m.name == "lanczos" for m in search_methods("tridiagonal"))

    wh = get_method("walsh_hadamard")
    assert wh.spec.lanky_ref == "lanky.algebra.walsh_hadamard"

    # Every new method must resolve a real lanky symbol on both lanky 0.12.x and main.
    for name in sorted(expected_names):
        resolved = get_method(name).resolve_lanky_spec()
        assert resolved is not None, name
        mod_name = getattr(resolved, "__module__", "")
        assert mod_name.startswith("lanky"), (
            f"{name} resolved unexpected object from {mod_name!r}"
        )

    # When lanky.algebra is available (lanky main), walsh_hadamard resolves there.
    try:
        lanky_algebra = importlib.import_module("lanky.algebra")
    except ModuleNotFoundError:
        lanky_algebra = None
    if lanky_algebra is not None:
        resolved_wh = wh.resolve_lanky_spec()
        assert resolved_wh.__module__ == "lanky.algebra"


def test_phase3_all_new_kernels_zero_refuted_isl_facts() -> None:
    kernels = [
        *fft.make_fft_kernels().values(),
        *ode.make_ode_kernels().values(),
        *quadrature.make_quadrature_kernels().values(),
    ]
    for knl in kernels:
        facts = decided_facts(knl.term)
        refuted = [f for f in facts if f.status.name == "REFUTED"]
        assert not refuted, f"{knl.__name__} had REFUTED facts: {refuted}"


# ---------------------------------------------------------------------------
# 2. FFT domain: FWHT, radix-2 FFT, DFT, DCT-II
# ---------------------------------------------------------------------------


def test_walsh_hadamard_compiled_c_parity_and_involution() -> None:
    rng = np.random.default_rng(101)
    for dim in (1, 3, 5, 7):
        n = 1 << dim
        x = rng.normal(size=n)
        got = get_method("walsh_hadamard").check_parity(x, rtol=1e-13, atol=1e-13)
        # Unnormalized involution: H (H x) = n x
        back = fft.walsh_hadamard(got, target="c")
        np.testing.assert_allclose(back, n * x, rtol=1e-13, atol=1e-13)

        # Normalized transform is orthogonal and self-inverse.
        got_norm = fft.walsh_hadamard(x, normalize=True, target="c")
        np.testing.assert_allclose(
            np.linalg.norm(got_norm), np.linalg.norm(x), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            fft.walsh_hadamard(got_norm, normalize=True, target="c"),
            x,
            rtol=1e-13,
            atol=1e-13,
        )

    # Cross-check against lanky.algebra.walsh_hadamard_butterfly when present.
    try:
        lanky_algebra = importlib.import_module("lanky.algebra")
    except ModuleNotFoundError:
        lanky_algebra = None
    if lanky_algebra is not None and hasattr(
        lanky_algebra, "walsh_hadamard_butterfly"
    ):
        q = [1, -2, 3, 4, -5, 6, -7, 8]
        want = np.asarray(lanky_algebra.walsh_hadamard_butterfly(q, 3), dtype=float)
        got = fft.walsh_hadamard(q, target="c")
        np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-14)


def test_fft_1d_radix2_and_dft_compiled_c_parity() -> None:
    rng = np.random.default_rng(102)
    # Power-of-two lengths exercise the O(n log n) Cooley-Tukey radix2_fft_stage kernel.
    for n in (1, 2, 8, 16, 64, 256):
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        got = get_method("fft_1d").check_parity(x, rtol=1e-12, atol=1e-12)
        want = np.fft.fft(x)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
        # Parseval's identity
        np.testing.assert_allclose(
            np.sum(np.abs(got) ** 2), n * np.sum(np.abs(x) ** 2), rtol=1e-12
        )
        # Inverse round-trip
        inv = fft.fft_1d(got, inverse=True, target="c")
        np.testing.assert_allclose(inv, x, rtol=1e-12, atol=1e-12)

    # Arbitrary non-power-of-two lengths exercise the compiled dft_1d kernel.
    for n in (7, 15, 23):
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        got_dft = get_method("dft_1d").check_parity(x, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got_dft, np.fft.fft(x), rtol=1e-12, atol=1e-12)
        got_fft = fft.fft_1d(x, target="c")
        np.testing.assert_allclose(got_fft, np.fft.fft(x), rtol=1e-12, atol=1e-12)


def test_dct_ii_1d_compiled_c_parity() -> None:
    rng = np.random.default_rng(103)
    for n in (1, 8, 17, 32):
        x = rng.normal(size=n)
        got = get_method("dct_ii_1d").check_parity(x, rtol=1e-12, atol=1e-12)
        got_ortho = get_method("dct_ii_1d").check_parity(
            x, ortho=True, rtol=1e-12, atol=1e-12
        )
        # Orthogonal DCT-II preserves Euclidean norm.
        np.testing.assert_allclose(
            np.linalg.norm(got_ortho), np.linalg.norm(x), rtol=1e-12, atol=1e-12
        )
        # Cross-check against scipy.fft.dct when scipy is installed.
        try:
            scipy_fft = importlib.import_module("scipy.fft")
        except ModuleNotFoundError:
            scipy_fft = None
        if scipy_fft is not None:
            np.testing.assert_allclose(
                got, scipy_fft.dct(x, type=2), rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                got_ortho,
                scipy_fft.dct(x, type=2, norm="ortho"),
                rtol=1e-12,
                atol=1e-12,
            )


# ---------------------------------------------------------------------------
# 3. ODE domain: RK4, Velocity Verlet (energy conservation), Gauss-Legendre
# ---------------------------------------------------------------------------


def test_rk4_compiled_c_parity_and_fourth_order_convergence() -> None:
    rng = np.random.default_rng(201)
    y = rng.normal(size=12)
    k1, k2, k3, k4 = (rng.normal(size=12) for _ in range(4))
    get_method("rk4_step").check_parity(y, k1, k2, k3, k4, 0.05, rtol=1e-13, atol=1e-13)

    # Integrate harmonic oscillator y' = [v, -omega^2 * q] and verify O(dt^4) scaling.
    omega = 1.7
    y0 = np.array([1.0, 0.0], dtype=np.float64)
    t1 = 2.0
    exact = np.array([math.cos(omega * t1), -omega * math.sin(omega * t1)])

    def rhs(_t: float, state: np.ndarray) -> np.ndarray:
        return np.array([state[1], -(omega**2) * state[0]], dtype=np.float64)

    err_coarse = np.linalg.norm(ode.rk4_integrate(rhs, y0, 0.0, t1, 40) - exact)
    err_fine = np.linalg.norm(ode.rk4_integrate(rhs, y0, 0.0, t1, 80) - exact)
    ratio = err_coarse / err_fine
    assert 15.0 < ratio < 17.5, f"Expected ~16x 4th-order error reduction, got {ratio}"
    assert err_fine < 1e-6


def test_velocity_verlet_compiled_c_parity_and_energy_conservation() -> None:
    rng = np.random.default_rng(202)
    q, v, a_old, a_new = (rng.normal(size=10) for _ in range(4))
    get_method("velocity_verlet_step").check_parity(
        q, v, a_old, a_new, 0.02, rtol=1e-13, atol=1e-13
    )

    # Symplectic harmonic oscillator H(q, v) = 0.5 * (v^2 + omega^2 q^2).
    omega = 2.0
    q0 = np.array([1.0, -0.5, 0.25], dtype=np.float64)
    v0 = np.array([0.0, 1.2, -0.8], dtype=np.float64)

    def accel(pos: np.ndarray) -> np.ndarray:
        return -(omega**2) * pos

    def energy(pos: np.ndarray, vel: np.ndarray) -> float:
        return float(0.5 * np.sum(vel**2 + (omega**2) * (pos**2)))

    e0 = energy(q0, v0)
    dt = 0.01
    q_cur, v_cur = q0.copy(), v0.copy()
    max_rel_drift = 0.0
    for _ in range(20):
        q_cur, v_cur = ode.velocity_verlet_integrate(accel, q_cur, v_cur, dt, 100)
        rel_err = abs(energy(q_cur, v_cur) - e0) / e0
        max_rel_drift = max(max_rel_drift, rel_err)

    # After 2000 steps (T = 20.0), symplectic energy error stays tiny and bounded.
    assert max_rel_drift < 2e-4, f"Energy drift too large: {max_rel_drift}"
    # Exact analytical position at T = 20.0:
    T = 2000 * dt
    q_exact = q0 * math.cos(omega * T) + (v0 / omega) * math.sin(omega * T)
    np.testing.assert_allclose(q_cur, q_exact, rtol=2e-3, atol=2e-3)


def test_gauss_legendre_quad_compiled_c_parity_and_polynomial_exactness() -> None:
    order = 8
    nodes, weights = ode.gauss_legendre_nodes_weights(order)
    rng = np.random.default_rng(203)
    f = rng.normal(size=(5, order))
    scale = rng.uniform(0.5, 2.0, size=5)
    get_method("gauss_legendre_quad").check_parity(
        f, weights, scale, rtol=1e-13, atol=1e-13
    )

    # 8-point Gauss-Legendre is exact for every polynomial up to degree 15.
    for deg in (0, 1, 7, 14, 15):
        got = ode.integrate_gauss_legendre(
            lambda x, d=deg: x**d, 0.0, 1.0, order=order, n_panels=1, target="c"
        )
        want = 1.0 / (deg + 1)
        assert abs(got - want) < 1e-14, f"deg={deg}: got={got}, want={want}"

    # Composite integration of sin(x) over [0, pi] equals 2.0 to machine precision.
    got_sin = ode.integrate_gauss_legendre(
        np.sin, 0.0, math.pi, order=12, n_panels=4, target="c"
    )
    assert abs(got_sin - 2.0) < 1e-14


# ---------------------------------------------------------------------------
# 4. Quadrature domain: backward-stable Legendre-moment singular quadrature
# ---------------------------------------------------------------------------


def _eval_shifted_legendre(k: int, x: np.ndarray) -> np.ndarray:
    t = 2.0 * x - 1.0
    if k == 0:
        return np.ones_like(t)
    if k == 1:
        return t
    p0 = np.ones_like(t)
    p1 = t
    for j in range(1, k):
        p2 = ((2.0 * j + 1.0) * t * p1 - j * p0) / (j + 1.0)
        p0, p1 = p1, p2
    return p1


@pytest.mark.parametrize("alpha", [-0.75, -0.5, 0.5, 1.5])
def test_singular_quadrature_power_stable_at_n32(alpha: float) -> None:
    """Verify < 1e-13 accuracy on int_0^1 x^alpha p(x) dx at N = 32."""
    n = 32
    nodes, weights = quadrature.singular_quadrature_rule(
        n, kind="power", alpha=alpha, target="c"
    )
    assert np.all(np.isfinite(weights))

    # Test monomials x^d across the full exactness range 0 <= d <= N - 1.
    for deg in (0, 1, 5, 12, 20, 28, 31):
        f_vals = nodes**deg
        got = quadrature.singular_quadrature(
            f_vals, kind="power", alpha=alpha, weights=weights, target="c"
        )
        exact = 1.0 / (alpha + deg + 1.0)
        assert abs(got - exact) < 1e-13, (
            f"alpha={alpha}, deg={deg}: err={abs(got - exact):.3e}"
        )

    # Also test high-degree shifted Legendre polynomials (orthogonal basis up to N - 1).
    moments_exact = quadrature.legendre_moments_power(n, alpha)
    P = quadrature.shifted_legendre_table(nodes, n)
    got_batch = get_method("singular_quadrature").check_parity(
        P, kind="power", alpha=alpha, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(got_batch, moments_exact, rtol=1e-13, atol=1e-13)


def test_singular_quadrature_log_and_power_log_stable_at_n32() -> None:
    """Verify < 1e-13 accuracy on int_0^1 log(x) p(x) dx and x^alpha log(x) p(x) dx."""
    n = 32
    nodes_log, w_log = quadrature.singular_quadrature_rule(n, kind="log", target="c")

    # int_0^1 log(x) * x^d dx = -1 / (d + 1)^2
    for deg in (0, 1, 4, 15, 27, 31):
        got = quadrature.singular_quadrature(
            nodes_log**deg, kind="log", weights=w_log, target="c"
        )
        exact = -1.0 / ((deg + 1.0) ** 2)
        assert abs(got - exact) < 1e-13, (
            f"log deg={deg}: err={abs(got - exact):.3e}"
        )

    # Also check smooth non-polynomial integrand int_0^1 log(x) exp(x) dx via high-deg.
    f_poly = sum(
        (1.0 / (k + 1.0)) * _eval_shifted_legendre(k, nodes_log) for k in range(25)
    )
    exact_poly = sum(
        (1.0 / (k + 1.0)) * float(quadrature.legendre_moments_log(25)[k])
        for k in range(25)
    )
    got_poly = get_method("singular_quadrature").check_parity(
        f_poly, kind="log", rtol=1e-13, atol=1e-13
    )
    assert abs(got_poly - exact_poly) < 1e-13

    # Weight x^alpha * log(x): int_0^1 x^(alpha + d) log(x) dx = -1/(alpha + d + 1)^2.
    for alpha in (-0.75, -0.5, 0.0, 0.5, 1.5):
        nodes_pl, w_pl = quadrature.singular_quadrature_rule(
            n, kind="power_log", alpha=alpha, target="c"
        )
        for deg in (0, 1, 8, 22, 31):
            got = quadrature.singular_quadrature(
                nodes_pl**deg, kind="power_log", alpha=alpha, weights=w_pl, target="c"
            )
            exact = -1.0 / ((alpha + deg + 1.0) ** 2)
            rel_err = abs(got - exact) / max(1.0, abs(exact))
            assert rel_err < 1e-13, (
                f"power_log alpha={alpha}, deg={deg}: rel_err={rel_err:.3e}"
            )

    # Weighted quadrature catalogue parity check.
    f_mat = np.vstack([nodes_log**d for d in range(6)])
    get_method("weighted_quadrature").check_parity(
        f_mat, w_log, rtol=1e-13, atol=1e-13
    )


def test_singular_quadrature_stable_beyond_n32() -> None:
    """Verify no monomial-conditioning blowup even at N = 48."""
    n = 48
    nodes, weights = quadrature.singular_quadrature_rule(
        n, kind="power", alpha=-0.5, target="c"
    )
    assert np.max(np.abs(weights)) < 5.0
    for deg in (0, 10, 30, 47):
        got = quadrature.singular_quadrature(
            nodes**deg, kind="power", alpha=-0.5, weights=weights, target="c"
        )
        exact = 1.0 / (deg + 0.5)
        assert abs(got - exact) < 1e-13


# ---------------------------------------------------------------------------
# 5. Krylov additions: MINRES (symmetric indefinite) & Lanczos
# ---------------------------------------------------------------------------


def test_minres_symmetric_indefinite_compiled_c_parity() -> None:
    rng = np.random.default_rng(301)
    n = 16
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    # Indefinite spectrum spanning both negative and positive eigenvalues.
    eigs = np.concatenate(
        [np.linspace(-6.0, -1.0, n // 2), np.linspace(1.5, 7.0, n // 2)]
    )
    A = Q @ np.diag(eigs) @ Q.T
    A = 0.5 * (A + A.T)
    x_true = rng.normal(size=n)
    b = A @ x_true

    res = get_method("minres").check_parity(A, b, rtol=1e-11, atol=1e-11)
    assert res.converged
    assert res.residual_norm < 1e-12 * np.linalg.norm(b)
    np.testing.assert_allclose(res.x, x_true, rtol=1e-11, atol=1e-11)

    # Saddle-point matrix with zero diagonal block (where CG immediately fails).
    k = 6
    B = rng.normal(size=(k, k)) + 3.0 * np.eye(k)
    S = np.block([[np.zeros((k, k)), B], [B.T, np.zeros((k, k))]])
    x_sp = rng.normal(size=2 * k)
    b_sp = S @ x_sp
    res_sp = krylov.minres(S, b_sp, tol=1e-12, target="c")
    assert res_sp.converged
    np.testing.assert_allclose(res_sp.x, x_sp, rtol=1e-11, atol=1e-11)


def test_lanczos_tridiagonalization_and_eigenvalues_compiled_c_parity() -> None:
    rng = np.random.default_rng(302)
    n = 14
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs_true = np.linspace(-5.0, 12.0, n)
    A = Q @ np.diag(eigs_true) @ Q.T
    A = 0.5 * (A + A.T)
    v0 = rng.normal(size=n)

    # Full Lanczos tridiagonalization reproduces the entire spectrum.
    res = krylov.lanczos(A, v0, steps=n, reorthogonalize=True, target="c")
    assert res.iterations == n
    # Orthonormal basis V V^T = I
    np.testing.assert_allclose(res.V @ res.V.T, np.eye(n), rtol=1e-12, atol=1e-12)
    # Tridiagonal projection V A V^T = T
    T = (
        np.diag(res.alphas)
        + np.diag(res.betas, 1)
        + np.diag(res.betas, -1)
    )
    np.testing.assert_allclose(res.V @ A @ res.V.T, T, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.eigenvalues, eigs_true, rtol=1e-11, atol=1e-11)
    # Ritz eigenvectors satisfy A u = lambda u.
    np.testing.assert_allclose(
        A @ res.eigenvectors,
        res.eigenvectors * res.eigenvalues[np.newaxis, :],
        rtol=1e-11,
        atol=1e-11,
    )

    # Catalogue check_parity on lanczos.
    get_method("lanczos").check_parity(A, v0, rtol=1e-11, atol=1e-11)

    # Partial Lanczos accurately captures extreme eigenvalues on a larger matrix.
    n_big = 30
    Q_big, _ = np.linalg.qr(rng.normal(size=(n_big, n_big)))
    eigs_big = np.concatenate([[-15.0], np.linspace(-2.0, 2.0, n_big - 2), [18.0]])
    A_big = Q_big @ np.diag(eigs_big) @ Q_big.T
    A_big = 0.5 * (A_big + A_big.T)
    res_part = krylov.lanczos(A_big, rng.normal(size=n_big), steps=14, target="c")
    assert abs(res_part.eigenvalues[0] - (-15.0)) < 1e-9
    assert abs(res_part.eigenvalues[-1] - 18.0) < 1e-9


# ---------------------------------------------------------------------------
# 6. Regression test for xywei/loopty#985 (PoCL 7.2 error message)
# ---------------------------------------------------------------------------


def test_known_faults_pocl_72_does_not_recommend_pocl_72() -> None:
    """Issue #985: firing on PoCL 7.2 must not recommend installing PoCL 7.2."""
    held_loop = next(
        f for f in KNOWN_FAULTS if f.name == "a loop under a condition"
    )
    finding = Finding(held_loop, Outcome("wrong", (0,)), ())

    # On PoCL 7.2 (and newer), never recommend PoCL 7.2 / pip install pyopencl[pocl].
    for dev_name in ("PoCL 7.2, CPU", "PoCL 7.3, CPU", "PoCL 8.0, a GPU"):
        with pytest.raises(FaultyCompilerError) as exc_info:
            flags_that_avoid((finding,), dev_name)
        msg = str(exc_info.value)
        assert "Use target='c' or another OpenCL device." in msg
        assert "or PoCL 7.2" not in msg
        assert "pyopencl[pocl]" not in msg

        # doctor.advice matches the same non-confusing guidance.
        tool = doctor.Tool(
            target="opencl",
            name=dev_name,
            kind="pocl",
            found=(finding,),
        )
        adv = doctor.advice(tool)
        assert adv == "Use target='c' or another OpenCL device."
        assert "PoCL 7.2" not in adv

    # Unfinished check warning on PoCL 7.2 also omits the PoCL 7.2 recommendation.
    timeout_finding = Finding(held_loop, Outcome("timed out"), ())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        known_faults._say_what_did_not_finish("PoCL 7.2, CPU", (timeout_finding,))
    assert len(caught) == 1
    assert issubclass(caught[0].category, UncheckedCompiler)
    warn_text = str(caught[0].message)
    assert "Use target='c' or another OpenCL device." in warn_text
    assert "or PoCL 7.2" not in warn_text

    # On older PoCL 7.0, upgrading to PoCL 7.2 is still recommended.
    pocl_70 = OpenCLDevice(
        platform=0,
        index=0,
        runtime="Portable Computing Language",
        version="OpenCL 3.0 PoCL 7.0  Linux",
        name="cpu",
        driver="7.0",
        is_cpu=True,
    )
    with pytest.raises(FaultyCompilerError) as exc_70:
        flags_that_avoid((finding,), pocl_70.title)
    assert "or PoCL 7.2: pip install 'pyopencl[pocl]'." in str(exc_70.value)
