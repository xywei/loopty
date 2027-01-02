"""Tests for ``loopty.stdlib.linalg`` verified batched small-block linear algebra.

Verifies:
- Lazy import hygiene (importing ``loopty.stdlib.linalg`` or ``loopty.stdlib``
  does not load ``loopy``, ``islpy``, ``numpy``, ``pyopencl``, or ``lanky``).
- Zero ``DeprecationWarning``s, zero ``Scratch`` params (body-local ``Arr[...]``
  only), and top-level ``len(loopty.__all__) <= 100``.
- ``0 REFUTED`` obligations under ``IslOracle()`` and 100% ``DECIDED`` facts on
  every kernel.
- ``0`` ``lint_numerics`` catastrophic-cancellation findings on every kernel.
- Exact numerical parity vs independent NumPy references and cross-backend
  agreement via ``loopty.testing.check_backends_agree`` (with non-zero sentinel
  outputs) across ``float32`` and ``float64``, rectangular & square shapes,
  multi-RHS solves, and ``N=0`` / ``B=0`` / ``N=1`` edge cases.
- Checked CPU/GPU schedule factories and CUDA C++ codegen across
  ``CudaTarget("sm_100a")``, ``CudaTarget("sm_90a")``, ``"cuda:sm_80"``, and
  ``"cuda"``.
- Single-``.so`` ``batched_linalg_bundle(...)`` compilation and execution.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import numpy as np
import pytest

import loopty
from loopty import IslOracle, Schedule, decided_facts, emit_code, facts_for
from loopty.backends.cuda import CudaTarget
from loopty.stdlib import linalg
from loopty.testing import check_backends_agree
from loopty.verify.numeric_lint import lint_numerics

ALL_LINALG_KERNELS = (
    "batched_gemm",
    "batched_matvec",
    "batched_cholesky",
    "batched_trsm_lower",
    "batched_trsm_upper",
    "batched_cholesky_solve",
    "batched_lu_nopivot",
    "batched_lu_solve",
    "batched_qr_mgs",
    "batched_qr_solve",
)

ALL_LINALG_SCHEDULES = (
    "schedule_batched_gemm",
    "schedule_batched_matvec",
    "schedule_batched_cholesky",
    "schedule_batched_trsm_lower",
    "schedule_batched_trsm_upper",
    "schedule_batched_cholesky_solve",
    "schedule_batched_lu_nopivot",
    "schedule_batched_lu_solve",
    "schedule_batched_qr_mgs",
    "schedule_batched_qr_solve",
)

_SENTINEL = 123.456


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in sys.path if p]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _compile_sched_c(sched: Schedule):
    ok, reason = sched.buildable
    assert ok, f"Schedule for {sched.source} not buildable: {reason}"
    return sched.compiled()


def _make_spd_batch(
    rng: np.random.Generator, batch: int, n: int, dtype: type[np.floating]
) -> np.ndarray:
    m = rng.standard_normal((batch, n, n))
    a = np.matmul(m, m.transpose(0, 2, 1)) + (n + 2.0) * np.eye(n)[None, :, :]
    return np.ascontiguousarray(a, dtype=dtype)


def _make_diag_dom_batch(
    rng: np.random.Generator, batch: int, n: int, dtype: type[np.floating]
) -> np.ndarray:
    a = rng.standard_normal((batch, n, n))
    a += (n + 4.0) * np.eye(n)[None, :, :]
    return np.ascontiguousarray(a, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Lazy import hygiene, deprecation-freedom, and API boundary checks
# ---------------------------------------------------------------------------


def test_lazy_import_hygiene():
    """Importing ``loopty.stdlib.linalg`` must not import heavy scientific deps."""
    code = (
        "import sys\n"
        "import loopty.stdlib as stdlib\n"
        "assert 'loopty.stdlib.linalg' not in sys.modules\n"
        "import loopty.stdlib.linalg as linalg\n"
        "assert stdlib.linalg is linalg\n"
        "heavy = ('numpy', 'loopy', 'islpy', 'pyopencl', 'lanky')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy top-level imports: {loaded}'\n"
        "assert 'batched_gemm' in dir(linalg)\n"
        "assert 'batched_cholesky' in linalg.__all__\n"
        "assert 'batched_linalg_bundle' in linalg.__all__\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_zero_deprecation_warnings_on_import_and_trace():
    """Accessing and tracing every kernel in ``stdlib.linalg`` emits 0 warnings."""
    code = (
        "import loopty.stdlib.linalg as linalg\n"
        "for name in linalg.__all__:\n"
        "    if name.startswith('schedule_') or name == 'batched_linalg_bundle':\n"
        "        continue\n"
        "    obj = getattr(linalg, name)\n"
        "    _ = obj.term\n"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_top_level_all_cap_preserved():
    assert len(loopty.__all__) <= 100


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = linalg.nonexistent_linalg_kernel_xyz


@pytest.mark.parametrize("name", ALL_LINALG_KERNELS)
def test_body_local_temporaries_zero_scratch_params(name: str):
    """Every kernel uses body-local ``Arr[...]`` only (zero ``Scratch`` params)."""
    knl = getattr(linalg, name)
    sig_params = set(inspect.signature(knl.fn).parameters)
    assert set(knl.scratch) == set(knl.local_types)
    for local_name in knl.scratch:
        assert local_name not in sig_params
    for param_name, ann in knl.annotations.items():
        assert "Scratch" not in str(ann), f"{name}.{param_name} uses deprecated Scratch"


# ---------------------------------------------------------------------------
# 2. Formal verification (0 REFUTED ISL) & numerical cancellation lint (0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL_LINALG_KERNELS)
def test_isl_oracle_zero_refuted(name: str):
    knl = getattr(linalg, name)
    oracle = IslOracle()
    claims = facts_for(knl.term)
    assert len(claims) > 0, f"{name} produced no formal claims"
    oracle_facts = [oracle.establish(c) for c in claims]
    refuted = [f for f in oracle_facts if f.status.name == "REFUTED"]
    assert not refuted, f"{name} had REFUTED IslOracle obligations: {refuted}"

    decided = decided_facts(knl.term)
    non_decided = [f for f in decided if f.status.name != "DECIDED"]
    assert not non_decided, f"{name} had non-DECIDED obligations: {non_decided}"


@pytest.mark.parametrize("name", ALL_LINALG_KERNELS)
def test_lint_numerics_zero_cancellation_findings(name: str):
    knl = getattr(linalg, name)
    report = lint_numerics(knl)
    assert report.passed, f"{name} failed lint_numerics:\n{report.summary()}"
    assert len(report.findings) == 0


# ---------------------------------------------------------------------------
# 3. Cross-backend agreement & NumPy numerical parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nb,m,k,n", [(3, 5, 4, 6), (1, 1, 1, 1), (2, 4, 0, 3)])
def test_batched_gemm_parity_all_backends(dtype, nb: int, m: int, k: int, n: int):
    rng = np.random.default_rng(100 + nb * 7 + m * 11 + k * 13 + n)
    a = rng.standard_normal((nb, m, k)).astype(dtype)
    b = rng.standard_normal((nb, k, n)).astype(dtype)
    ref = np.matmul(a.astype(np.float64), b.astype(np.float64)).astype(dtype)
    tol = 1e-4 if dtype is np.float32 else 1e-12

    rep = check_backends_agree(
        linalg.batched_gemm[dtype],
        {"a": a, "b": b, "out": np.zeros((nb, m, n), dtype=dtype)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(rep.outputs["out"], ref, rtol=tol, atol=tol)

    out_sched = np.full((nb, m, n), _SENTINEL, dtype=dtype)
    _compile_sched_c(
        linalg.schedule_batched_gemm(
            linalg.batched_gemm[dtype], target="c", tile_m=2, tile_n=2
        )
    )(a=a, b=b, out=out_sched)
    np.testing.assert_allclose(out_sched, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nb,m,n", [(4, 7, 5), (0, 3, 4), (2, 5, 0)])
def test_batched_matvec_parity_all_backends(dtype, nb: int, m: int, n: int):
    rng = np.random.default_rng(200 + nb * 13 + m * 5 + n)
    a = rng.standard_normal((nb, m, n)).astype(dtype)
    x = rng.standard_normal((nb, n)).astype(dtype)
    ref = np.einsum("bmn,bn->bm", a.astype(np.float64), x.astype(np.float64)).astype(
        dtype
    )
    tol = 1e-4 if dtype is np.float32 else 1e-12

    rep = check_backends_agree(
        linalg.batched_matvec[dtype],
        {"a": a, "x": x, "out": np.zeros((nb, m), dtype=dtype)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(rep.outputs["out"], ref, rtol=tol, atol=tol)

    out_sched = np.full((nb, m), _SENTINEL, dtype=dtype)
    _compile_sched_c(linalg.schedule_batched_matvec(linalg.batched_matvec[dtype]))(
        a=a, x=x, out=out_sched
    )
    np.testing.assert_allclose(out_sched, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nb,n", [(4, 5), (2, 1), (0, 3)])
def test_batched_cholesky_parity_all_backends(dtype, nb: int, n: int):
    rng = np.random.default_rng(300 + nb * 17 + n)
    a = _make_spd_batch(rng, nb, n, dtype)
    ref = (
        np.linalg.cholesky(a.astype(np.float64)).astype(dtype)
        if nb > 0
        else np.empty((0, n, n), dtype=dtype)
    )
    tol = 1e-4 if dtype is np.float32 else 1e-11

    rep = check_backends_agree(
        linalg.batched_cholesky[dtype],
        {"a": a, "out": np.zeros((nb, n, n), dtype=dtype)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(rep.outputs["out"], ref, rtol=tol, atol=tol)
    if nb > 0 and n > 1:
        upper = np.triu(rep.outputs["out"], k=1)
        np.testing.assert_array_equal(upper, np.zeros_like(upper))

    out_sched = np.full((nb, n, n), _SENTINEL, dtype=dtype)
    _compile_sched_c(linalg.schedule_batched_cholesky(linalg.batched_cholesky[dtype]))(
        a=a, out=out_sched
    )
    np.testing.assert_allclose(out_sched, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nb,n,nrhs", [(4, 5, 3), (2, 1, 1)])
def test_batched_trsm_lower_and_upper_parity(dtype, nb: int, n: int, nrhs: int):
    rng = np.random.default_rng(400 + nb * 19 + n * 7 + nrhs)
    a_spd = _make_spd_batch(rng, nb, n, dtype)
    l_mat = np.ascontiguousarray(
        np.linalg.cholesky(a_spd.astype(np.float64)), dtype=dtype
    )
    u_mat = np.ascontiguousarray(l_mat.transpose(0, 2, 1), dtype=dtype)
    rhs = rng.standard_normal((nb, n, nrhs)).astype(dtype)
    tol = 1e-4 if dtype is np.float32 else 1e-11

    ref_low = np.linalg.solve(l_mat.astype(np.float64), rhs.astype(np.float64)).astype(
        dtype
    )
    rep_low = check_backends_agree(
        linalg.batched_trsm_lower[dtype],
        {"l_mat": l_mat, "rhs": rhs, "out": np.zeros((nb, n, nrhs), dtype=dtype)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(rep_low.outputs["out"], ref_low, rtol=tol, atol=tol)

    ref_up = np.linalg.solve(u_mat.astype(np.float64), rhs.astype(np.float64)).astype(
        dtype
    )
    rep_up = check_backends_agree(
        linalg.batched_trsm_upper[dtype],
        {"u_mat": u_mat, "rhs": rhs, "out": np.zeros((nb, n, nrhs), dtype=dtype)},
        backends=("python", "interpret", "loopy", "lir", "optimize_lir"),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(rep_up.outputs["out"], ref_up, rtol=tol, atol=tol)

    # Composed SPD solve via L @ Y = B then L^T @ X = Y matches np.linalg.solve(A, B).
    y_out = np.full((nb, n, nrhs), _SENTINEL, dtype=dtype)
    x_out = np.full((nb, n, nrhs), _SENTINEL, dtype=dtype)
    _compile_sched_c(
        linalg.schedule_batched_trsm_lower(linalg.batched_trsm_lower[dtype])
    )(l_mat=l_mat, rhs=rhs, out=y_out)
    _compile_sched_c(
        linalg.schedule_batched_trsm_upper(linalg.batched_trsm_upper[dtype])
    )(u_mat=u_mat, rhs=y_out, out=x_out)
    ref_spd = np.linalg.solve(a_spd.astype(np.float64), rhs.astype(np.float64)).astype(
        dtype
    )
    np.testing.assert_allclose(x_out, ref_spd, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_cholesky_solve_parity(dtype):
    rng = np.random.default_rng(500)
    nb, n, nrhs = 5, 6, 3
    a_spd = _make_spd_batch(rng, nb, n, dtype)
    rhs = rng.standard_normal((nb, n, nrhs)).astype(dtype)
    ref = np.linalg.solve(
        a_spd.astype(np.float64), rhs.astype(np.float64)
    ).astype(dtype)
    tol = 1e-4 if dtype is np.float32 else 1e-11

    rep = check_backends_agree(
        linalg.batched_cholesky_solve[dtype],
        {"a": a_spd, "rhs": rhs, "out": np.zeros((nb, n, nrhs), dtype=dtype)},
        backends=("python", "loopy", "lir"),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(rep.outputs["out"], ref, rtol=tol, atol=tol)

    out_sched = np.full((nb, n, nrhs), _SENTINEL, dtype=dtype)
    _compile_sched_c(
        linalg.schedule_batched_cholesky_solve(linalg.batched_cholesky_solve[dtype])
    )(a=a_spd, rhs=rhs, out=out_sched)
    np.testing.assert_allclose(out_sched, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_lu_nopivot_and_solve_parity(dtype):
    rng = np.random.default_rng(600)
    nb, n, nrhs = 5, 6, 2
    a = _make_diag_dom_batch(rng, nb, n, dtype)
    rhs = rng.standard_normal((nb, n, nrhs)).astype(dtype)
    tol = 1e-4 if dtype is np.float32 else 1e-11

    rep_lu = check_backends_agree(
        linalg.batched_lu_nopivot[dtype],
        {
            "a": a,
            "l_out": np.zeros((nb, n, n), dtype=dtype),
            "u_out": np.zeros((nb, n, n), dtype=dtype),
        },
        backends=("python", "interpret", "loopy", "lir"),
        rtol=tol,
        atol=tol,
    )
    l_mat = rep_lu.outputs["l_out"]
    u_mat = rep_lu.outputs["u_out"]
    np.testing.assert_allclose(np.matmul(l_mat, u_mat), a, rtol=tol, atol=tol)
    for bi in range(nb):
        np.testing.assert_allclose(
            np.diag(l_mat[bi]), np.ones(n, dtype=dtype), atol=tol
        )
        np.testing.assert_array_equal(
            np.triu(l_mat[bi], k=1), np.zeros((n, n), dtype=dtype)
        )
        np.testing.assert_array_equal(
            np.tril(u_mat[bi], k=-1), np.zeros((n, n), dtype=dtype)
        )

    ref = np.linalg.solve(a.astype(np.float64), rhs.astype(np.float64)).astype(dtype)
    rep_solve = check_backends_agree(
        linalg.batched_lu_solve[dtype],
        {"a": a, "rhs": rhs, "out": np.zeros((nb, n, nrhs), dtype=dtype)},
        backends=("python", "loopy", "lir"),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(rep_solve.outputs["out"], ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nb,m,n,nrhs", [(4, 5, 5, 2), (4, 8, 4, 3)])
def test_batched_qr_mgs_and_solve_parity(dtype, nb: int, m: int, n: int, nrhs: int):
    rng = np.random.default_rng(700 + m * 13 + n)
    a = rng.standard_normal((nb, m, n)).astype(dtype)
    if m == n:
        a += (n + 2.0) * np.eye(n, dtype=dtype)[None, :, :]
    rhs = rng.standard_normal((nb, m, nrhs)).astype(dtype)
    tol = 5e-4 if dtype is np.float32 else 1e-11

    rep_qr = check_backends_agree(
        linalg.batched_qr_mgs[dtype],
        {
            "a": a,
            "q_out": np.zeros((nb, m, n), dtype=dtype),
            "r_out": np.zeros((nb, n, n), dtype=dtype),
        },
        backends=("python", "loopy", "lir"),
        rtol=tol,
        atol=tol,
    )
    q_mat = rep_qr.outputs["q_out"]
    r_mat = rep_qr.outputs["r_out"]
    np.testing.assert_allclose(np.matmul(q_mat, r_mat), a, rtol=tol, atol=tol)
    qtq = np.matmul(q_mat.transpose(0, 2, 1), q_mat)
    np.testing.assert_allclose(
        qtq, np.broadcast_to(np.eye(n, dtype=dtype), (nb, n, n)), rtol=tol, atol=tol
    )
    for bi in range(nb):
        np.testing.assert_array_equal(
            np.tril(r_mat[bi], k=-1), np.zeros((n, n), dtype=dtype)
        )

    ref_lstsq = np.stack(
        [
            np.linalg.lstsq(
                a[bi].astype(np.float64), rhs[bi].astype(np.float64), rcond=None
            )[0]
            for bi in range(nb)
        ],
        axis=0,
    ).astype(dtype)

    rep_solve = check_backends_agree(
        linalg.batched_qr_solve[dtype],
        {"a": a, "rhs": rhs, "out": np.zeros((nb, n, nrhs), dtype=dtype)},
        backends=("python", "loopy", "lir"),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(rep_solve.outputs["out"], ref_lstsq, rtol=tol, atol=tol)


# ---------------------------------------------------------------------------
# 4. CUDA C++ codegen & multi-target schedule factory verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory_name,kernel_name",
    list(zip(ALL_LINALG_SCHEDULES, ALL_LINALG_KERNELS, strict=True)),
)
@pytest.mark.parametrize(
    "target_spec,expected_arch",
    [
        (CudaTarget("sm_100a"), "sm_100a"),
        ("cuda:sm_80", "sm_80"),
    ],
)
def test_cuda_codegen_schedules(
    factory_name: str,
    kernel_name: str,
    target_spec,
    expected_arch: str | None,
):
    """Codegen-tested CUDA emission across sm_80 and sm_100a."""
    factory = getattr(linalg, factory_name)
    knl = getattr(linalg, kernel_name)[np.float32]
    sched = factory(knl, target=target_spec)
    ok, reason = sched.buildable
    assert ok, f"{factory_name}({kernel_name}, target={target_spec!r}) failed: {reason}"
    if expected_arch is not None:
        assert sched.kernel.target.arch == expected_arch
    code = emit_code(sched)
    assert 'extern "C" __global__ void' in code
    assert kernel_name in code
    assert ("blockIdx" in code) or ("bIdx" in code)


@pytest.mark.parametrize(
    "target_spec,expected_arch",
    [
        (CudaTarget("sm_90a"), "sm_90a"),
        ("cuda", None),
    ],
)
def test_cuda_codegen_extra_targets_and_default_arch(
    target_spec, expected_arch: str | None
):
    """Verify sm_90a and default ``"cuda"`` target normalization."""
    for factory_name, kernel_name in (
        ("schedule_batched_gemm", "batched_gemm"),
        ("schedule_batched_cholesky", "batched_cholesky"),
        ("schedule_batched_trsm_lower", "batched_trsm_lower"),
    ):
        factory = getattr(linalg, factory_name)
        knl = getattr(linalg, kernel_name)[np.float32]
        sched = factory(knl, target=target_spec)
        assert sched.buildable == (True, "")
        if expected_arch is not None:
            assert sched.kernel.target.arch == expected_arch
        code = emit_code(sched)
        assert 'extern "C" __global__ void' in code
        assert kernel_name in code


@pytest.mark.parametrize("factory_name", ALL_LINALG_SCHEDULES)
def test_schedule_factories_default_polymorphic_c_and_cuda(factory_name: str):
    """Every schedule factory works with default (polymorphic ``Real``) kernel args."""
    factory = getattr(linalg, factory_name)
    sched_c = factory(target="c")
    assert sched_c.buildable == (True, "")
    assert len(emit_code(sched_c)) > 0

    sched_cuda = factory(target=CudaTarget("sm_100a"))
    assert sched_cuda.buildable == (True, "")
    assert 'extern "C" __global__ void' in emit_code(sched_cuda)


# ---------------------------------------------------------------------------
# 5. StageBundle builder (batched_linalg_bundle)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batched_linalg_bundle_single_so_workflow(dtype):
    """One-line ``batched_linalg_bundle`` compiles all stages into one ``.so``."""
    bundle = linalg.batched_linalg_bundle(
        dtype=dtype,
        target="c",
        stages=(
            "batched_gemm",
            "batched_matvec",
            "batched_cholesky",
            "batched_trsm_lower",
            "batched_trsm_upper",
            "batched_cholesky_solve",
            "batched_lu_solve",
            "batched_qr_solve",
        ),
        name=f"test_linalg_bundle_{np.dtype(dtype).name}",
    )
    compiled = bundle.compile()
    assert compiled.cc_invocations <= 1

    rng = np.random.default_rng(900)
    nb, n, nrhs = 32, 6, 2
    a_spd = _make_spd_batch(rng, nb, n, dtype)
    rhs = rng.standard_normal((nb, n, nrhs)).astype(dtype)
    ref = np.linalg.solve(
        a_spd.astype(np.float64), rhs.astype(np.float64)
    ).astype(dtype)
    tol = 5e-4 if dtype is np.float32 else 1e-11

    out_chol = np.full_like(rhs, _SENTINEL)
    out_lu = np.full_like(rhs, _SENTINEL)
    out_qr = np.full_like(rhs, _SENTINEL)
    compiled["batched_cholesky_solve"](a=a_spd, rhs=rhs, out=out_chol)
    compiled["batched_lu_solve"](a=a_spd, rhs=rhs, out=out_lu)
    compiled["batched_qr_solve"](a=a_spd, rhs=rhs, out=out_qr)

    np.testing.assert_allclose(out_chol, ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(out_lu, ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(out_qr, ref, rtol=tol, atol=tol)


def test_batched_linalg_bundle_invalid_stage_raises():
    with pytest.raises(ValueError, match="unknown batched_linalg_bundle stage"):
        linalg.batched_linalg_bundle(stages=("not_a_real_stage",))
