"""Tests for the verified numerical methods catalogue (:mod:`loopty.methods`)."""

from __future__ import annotations

import importlib
import subprocess
import sys

import numpy as np
import pytest

from loopty import Schedule, decided_facts
from loopty.methods import (
    DEFAULT_REGISTRY,
    Method,
    MethodRegistry,
    MethodSpec,
    get_method,
    krylov,
    linalg,
    list_methods,
    ml,
    parallel,
    search_methods,
    sparse,
    special,
    stencil,
)

# ---------------------------------------------------------------------------
# 1. Lazy import & discovery / registry tests
# ---------------------------------------------------------------------------


def test_import_loopty_methods_is_strictly_lazy() -> None:
    """Importing loopty.methods and browsing the catalogue loads no loopy or islpy."""
    probe = """
import sys
import loopty
import loopty.methods as lm

assert loopty.methods is lm
methods = lm.list_methods()
assert len(methods) >= 18
assert len(lm.list_methods(domain="krylov")) == 6
assert len(lm.search_methods("horner")) >= 1
assert lm.get_method("gemm").domain == "linalg"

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


def test_registry_discovery_filtering_and_search() -> None:
    expected_domains = {
        "krylov",
        "linalg",
        "ml",
        "parallel",
        "sparse",
        "special",
        "stencil",
    }
    assert expected_domains.issubset(set(DEFAULT_REGISTRY.domains()))

    all_names = {m.name for m in list_methods()}
    required = {
        "cg",
        "pcg",
        "bicgstab",
        "gmres",
        "gemv",
        "gemm",
        "trsv_lower",
        "cholesky",
        "qr_mgs",
        "spmv_csr",
        "horner",
        "estrin",
        "exp1",
        "ein",
        "owens_t",
        "exclusive_scan",
        "inclusive_scan",
        "stencil_1d",
        "jacobi_2d",
        "flash_attention",
        "relu",
    }
    assert required.issubset(all_names)

    krylov_names = {m.name for m in list_methods(domain="krylov")}
    assert krylov_names == {"bicgstab", "cg", "gmres", "lanczos", "minres", "pcg"}

    linalg_names = {m.name for m in list_methods(domain="linalg")}
    assert linalg_names == {"cholesky", "gemm", "gemv", "qr_mgs", "trsv_lower"}

    assert any(m.name == "spmv_csr" for m in search_methods("ragged"))
    assert any(m.name == "horner" for m in search_methods("horner_rounding_bound"))
    assert any(
        m.name == "exclusive_scan" for m in search_methods("exclusive_scan_monotone")
    )
    assert len(search_methods("")) == len(list_methods())

    with pytest.raises(KeyError, match="did you mean"):
        get_method("choleski")


def test_custom_registry_registration_and_duplicate_guard() -> None:
    reg = MethodRegistry(_builtin_domains=())
    spec = MethodSpec(lanky_ref="lanky.known.distribute")
    m1 = Method(
        name="demo_op",
        domain="custom",
        summary="Demo op.",
        kernel=linalg.make_gemv_kernel,
        spec=spec,
    )
    reg.register_method(m1)
    assert reg.get_method("demo_op") is m1
    assert reg.list_methods("custom") == (m1,)

    m2 = Method(
        name="demo_op",
        domain="custom",
        summary="Updated demo op.",
        kernel=linalg.make_gemv_kernel,
        spec=spec,
    )
    with pytest.raises(ValueError, match="already registered"):
        reg.register_method(m2)
    reg.register_method(m2, replace=True)
    assert reg.get_method("demo_op") is m2


# ---------------------------------------------------------------------------
# 2. Live lanky cross-link resolution tests
# ---------------------------------------------------------------------------


def test_all_methods_resolve_live_lanky_spec() -> None:
    """Every registered method resolves a real lanky (or stdlib claim) object."""
    for method in list_methods():
        resolved = method.resolve_lanky_spec()
        assert resolved is not None, method.name
        mod_name = getattr(resolved, "__module__", "")
        assert mod_name.startswith(("lanky", "loopty.stdlib")), (
            f"{method.name} resolved unexpected object from {mod_name!r}"
        )


def test_strict_lanky_resolution_for_available_symbols() -> None:
    """Verify exact lanky symbol resolution for core and lanky-main claims."""
    import lanky.known

    assert get_method("gemv").resolve_lanky_spec(strict=True) is lanky.known.distribute
    assert (
        get_method("gemm").resolve_lanky_spec(strict=True) is lanky.known.sum_exchange
    )
    assert (
        get_method("trsv_lower").resolve_lanky_spec(strict=True)
        is lanky.known.lower_triangle_covered_once
    )
    assert (
        get_method("cholesky").resolve_lanky_spec(strict=True)
        is lanky.known.lower_triangle_covered_once
    )

    if hasattr(lanky.known, "horner_rounding_bound"):
        assert (
            get_method("horner").resolve_lanky_spec(strict=True)
            is lanky.known.horner_rounding_bound
        )
    if hasattr(lanky.known, "estrin_rounding_bound"):
        assert (
            get_method("estrin").resolve_lanky_spec(strict=True)
            is lanky.known.estrin_rounding_bound
        )
    try:
        lanky_hpc = importlib.import_module("lanky.hpc")
    except ModuleNotFoundError:
        lanky_hpc = None
    if lanky_hpc is not None:
        if hasattr(lanky_hpc, "exclusive_scan_monotone"):
            assert (
                get_method("exclusive_scan").resolve_lanky_spec(strict=True)
                is lanky_hpc.exclusive_scan_monotone
            )
        if hasattr(lanky_hpc, "csr_range_in_bounds"):
            assert (
                get_method("spmv_csr").resolve_lanky_spec(strict=True)
                is lanky_hpc.csr_range_in_bounds
            )

    # Direct lanky_object override in MethodSpec returns the exact object.
    direct = MethodSpec(
        lanky_ref="lanky.known.distribute",
        lanky_object=lanky.known.sum_of_sums,
    )
    assert direct.resolve() is lanky.known.sum_of_sums


# ---------------------------------------------------------------------------
# 3. ISL obligation verification (0 REFUTED across all declarative kernels)
# ---------------------------------------------------------------------------


def test_all_declarative_kernels_have_zero_refuted_isl_facts() -> None:
    kernels_to_check = [
        *krylov.make_krylov_kernels().values(),
        linalg.gemv,
        linalg.gemm,
        linalg.trsv_lower,
        linalg.cholesky,
        linalg.qr_mgs,
        sparse.spmv_csr,
        special.horner,
        special.make_estrin_kernel(5),
        special.make_estrin_kernel(7),
        stencil.stencil_1d,
        stencil.jacobi_2d,
        ml.relu,
    ]
    for knl in kernels_to_check:
        facts = decided_facts(knl.term)
        refuted = [f for f in facts if f.status.name == "REFUTED"]
        assert not refuted, f"{knl.__name__} had REFUTED facts: {refuted}"


# ---------------------------------------------------------------------------
# 4. Compiled C execution & numerical parity tests
# ---------------------------------------------------------------------------


def _make_spd_system(
    n: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(n, n))
    A = M @ M.T + n * np.eye(n)
    x_true = rng.normal(size=n)
    b = A @ x_true
    return A, b, x_true


def _make_nonsymmetric_system(
    n: int, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(n, n))
    A = M + (n + 2.0) * np.eye(n)
    x_true = rng.normal(size=n)
    b = A @ x_true
    return A, b, x_true


def test_krylov_building_blocks_compiled_c_parity() -> None:
    rng = np.random.default_rng(11)
    n = 16
    x = rng.normal(size=n)
    y = rng.normal(size=n)
    out = np.zeros(n)
    Schedule(krylov.axpy, target="c").compile()(alpha=2.5, x=x, y=y, out=out)
    np.testing.assert_allclose(out, 2.5 * x + y, rtol=1e-13, atol=1e-13)

    d_out = np.zeros(1)
    Schedule(krylov.dot, target="c").compile()(x=x, y=y, out=d_out)
    np.testing.assert_allclose(d_out[0], np.dot(x, y), rtol=1e-13, atol=1e-13)

    A = rng.normal(size=(10, n))
    mv_out = np.zeros(10)
    Schedule(krylov.matvec, target="c").compile()(A=A, x=x, y=mv_out)
    np.testing.assert_allclose(mv_out, A @ x, rtol=1e-12, atol=1e-12)


def test_krylov_cg_pcg_bicgstab_gmres_compiled_c_parity() -> None:
    A_spd, b_spd, x_spd = _make_spd_system(14, seed=1)

    res_cg = get_method("cg").check_parity(A_spd, b_spd, rtol=1e-11, atol=1e-11)
    assert res_cg.converged
    assert res_cg.residual_norm < 1e-12 * np.linalg.norm(b_spd)
    np.testing.assert_allclose(res_cg.x, x_spd, rtol=1e-11, atol=1e-11)

    # Diagonal-scaled SPD system to exercise Jacobi & custom preconditioners in PCG.
    scale = np.geomspace(1.0, 25.0, len(b_spd))
    A_scaled = np.diag(scale) @ A_spd @ np.diag(scale)
    b_scaled = A_scaled @ x_spd
    res_pcg = get_method("pcg").check_parity(A_scaled, b_scaled, rtol=1e-11, atol=1e-11)
    assert res_pcg.converged
    assert res_pcg.residual_norm < 1e-12 * np.linalg.norm(b_scaled)
    np.testing.assert_allclose(res_pcg.x, x_spd, rtol=1e-11, atol=1e-11)

    A_ns, b_ns, x_ns = _make_nonsymmetric_system(14, seed=2)

    res_bicg = get_method("bicgstab").check_parity(A_ns, b_ns, rtol=1e-11, atol=1e-11)
    assert res_bicg.converged
    assert res_bicg.residual_norm < 1e-12 * np.linalg.norm(b_ns)
    np.testing.assert_allclose(res_bicg.x, x_ns, rtol=1e-11, atol=1e-11)

    # Restarted GMRES(6) on a 14x14 nonsymmetric system exercises restarts & Givens.
    res_gmres = krylov.gmres(A_ns, b_ns, restart=6, tol=1e-12, target="c")
    assert res_gmres.converged
    assert res_gmres.residual_norm < 1e-12 * np.linalg.norm(b_ns)
    np.testing.assert_allclose(res_gmres.x, x_ns, rtol=1e-11, atol=1e-11)
    get_method("gmres").check_parity(A_ns, b_ns, rtol=1e-11, atol=1e-11)


def test_linalg_methods_compiled_c_parity() -> None:
    rng = np.random.default_rng(3)

    A_mv = rng.normal(size=(12, 9))
    x_mv = rng.normal(size=9)
    get_method("gemv").check_parity(A_mv, x_mv, rtol=1e-12, atol=1e-12)

    A_mm = rng.normal(size=(13, 11))
    B_mm = rng.normal(size=(11, 10))
    get_method("gemm").check_parity(A_mm, B_mm, rtol=1e-12, atol=1e-12)

    # Lower triangular solve
    M = rng.normal(size=(10, 10))
    L = np.tril(M)
    np.fill_diagonal(L, np.abs(np.diag(L)) + 2.0)
    b = rng.normal(size=10)
    x_sol = get_method("trsv_lower").check_parity(L, b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(L @ x_sol, b, rtol=1e-12, atol=1e-12)

    # Cholesky factorization
    A_spd, _, _ = _make_spd_system(10, seed=4)
    L_chol = get_method("cholesky").check_parity(A_spd, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(L_chol @ L_chol.T, A_spd, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.triu(L_chol, k=1), 0.0, atol=1e-15)

    # Modified Gram-Schmidt QR
    A_tall = rng.normal(size=(14, 6))
    Q, R = get_method("qr_mgs").check_parity(A_tall, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(Q @ R, A_tall, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(Q.T @ Q, np.eye(6), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.tril(R, k=-1), 0.0, atol=1e-15)


def test_sparse_spmv_csr_compiled_c_parity() -> None:
    rng = np.random.default_rng(5)
    dense = rng.normal(size=(12, 10))
    dense[np.abs(dense) < 0.7] = 0.0
    # Include an explicitly empty row to verify ragged edge cases.
    dense[3, :] = 0.0
    csr = sparse.csr_from_dense(dense)
    x = rng.normal(size=10)

    y_out = get_method("spmv_csr").check_parity(
        csr["cnt"], csr["col"], csr["val"], x, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(y_out, dense @ x, rtol=1e-12, atol=1e-12)

    # Also verify split-j checked schedule preset compiles and agrees.
    from loopty import Rows

    y_split = np.zeros(12, dtype=np.float64)
    compiled_split = get_method("spmv_csr").compile(target="c", split_j=2)
    off64 = csr["col"].offsets.astype(np.int64)
    compiled_split(
        cnt=csr["cnt"].numpy(),
        col=Rows(csr["col"].numpy(), offsets=off64),
        val=Rows(csr["val"].numpy(), offsets=off64),
        x=x,
        y=y_split,
    )
    np.testing.assert_allclose(y_split, dense @ x, rtol=1e-12, atol=1e-12)


def test_special_horner_estrin_and_stdlib_wrappers_compiled_c_parity() -> None:
    xs = np.linspace(-2.5, 2.5, 21)
    for coeffs in (
        np.array([3.25]),
        np.array([1.0, -2.0, 0.5, 4.0]),
        np.array([1.5, -2.0, 0.75, 3.0, -0.5, 0.25, -1.25, 0.1]),
        np.linspace(-1.0, 1.5, 11),
    ):
        get_method("horner").check_parity(coeffs, xs, rtol=1e-12, atol=1e-12)
        get_method("estrin").check_parity(coeffs, xs, rtol=1e-12, atol=1e-12)

    x_pos = np.array([0.05, 0.5, 1.0, 2.5, 8.0, 25.0])
    get_method("exp1").check_parity(x_pos, rtol=1e-12, atol=1e-12)
    get_method("ein").check_parity(
        np.array([0.0, 0.2, 1.0, 3.0]), rtol=1e-12, atol=1e-12
    )

    h = np.array([-1.5, 0.0, 0.75, 2.0])
    a = np.array([-2.0, 0.5, 1.5, -0.25])
    get_method("owens_t").check_parity(h, a, rtol=1e-12, atol=1e-12)


def test_parallel_scans_compiled_c_parity() -> None:
    arr_i = np.arange(1, 150, dtype=np.int32)
    get_method("exclusive_scan").check_parity(arr_i, rtol=0, atol=0)
    get_method("inclusive_scan").check_parity(arr_i, rtol=0, atol=0)

    arr_f = np.linspace(-3.0, 5.0, 130, dtype=np.float64)
    out_ex, total_ex = parallel.exclusive_scan(arr_f, target="c", return_total=True)
    np.testing.assert_allclose(total_ex, np.sum(arr_f), rtol=1e-12, atol=1e-12)
    assert out_ex[0] == 0.0


def test_stencil_1d_and_jacobi_2d_checked_tiled_c_parity() -> None:
    rng = np.random.default_rng(9)
    u1 = rng.normal(size=35)
    out1 = get_method("stencil_1d").check_parity(
        u1, 0.2, 0.6, 0.2, rtol=1e-12, atol=1e-12
    )
    assert out1[0] == u1[0] and out1[-1] == u1[-1]

    u2 = rng.normal(size=(19, 23))
    out2 = get_method("jacobi_2d").check_parity(u2, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(out2[0, :], u2[0, :])
    np.testing.assert_array_equal(out2[-1, :], u2[-1, :])
    np.testing.assert_array_equal(out2[:, 0], u2[:, 0])
    np.testing.assert_array_equal(out2[:, -1], u2[:, -1])


def test_ml_relu_and_flash_attention_wrappers() -> None:
    x = np.array([-3.0, -0.0, 0.0, 1.5, 4.25])
    get_method("relu").check_parity(x, rtol=1e-13, atol=1e-13)

    # Verify FlashAttention wrapper parity (native oracle + compiled C if available).
    rng = np.random.default_rng(12)
    q = rng.normal(size=(1, 2, 16, 16)).astype(np.float32)
    k = rng.normal(size=(1, 2, 16, 16)).astype(np.float32)
    v = rng.normal(size=(1, 2, 16, 16)).astype(np.float32)

    ref = ml._ref_flash_attention(q, k, v, is_causal=True)
    got_native = ml.flash_attention(q, k, v, is_causal=True, target="native")
    np.testing.assert_allclose(got_native, ref, rtol=1e-6, atol=1e-6)

    # BF16 FlashAttention-2 native-C path has BF16 precision (~1e-2).
    get_method("flash_attention").check_parity(
        q, k, v, is_causal=True, rtol=3e-2, atol=3e-2
    )
