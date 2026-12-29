# SPDX-License-Identifier: MIT
"""Verification tests for Wave R0 FMM special-function recurrences & 3D tensor sweep.

Covers:
1. Zero-``loopy`` AST guards and ``sys.modules['loopy'] = None`` subprocess
   isolation for :mod:`loopty.methods.special_recurrences` and
   :mod:`loopty.methods.tensor_sweep`.
2. Register-resident 3-term recurrence ``LIRKernel`` generators:
   - :func:`~loopty.methods.special_recurrences.make_legendre_pl_eval_kernel`
     (value and pole-safe derivative at ``t = +/- 1``)
   - :func:`~loopty.methods.special_recurrences.make_gegenbauer_cl_eval_kernel`
   - :func:`~loopty.methods.special_recurrences.make_modified_bessel_ik_ratio_kernel`
   - :func:`~loopty.methods.special_recurrences.make_cartesian_solid_harmonics_kernel`
     (trig-free, exact on the vertical ``z``-axis and origin)
   All numerically tested against SciPy to ``<= 1e-13`` across ``p = 4..16``
   and ``N = 1..10,000``, and bundled via :func:`~loopty.backends.aot.build_library`
   with Proof L3 ``"readback-checked"`` verification.
3. High-throughput batched 3D separable tensor contraction
   (:mod:`loopty.methods.tensor_sweep`):
   - :func:`~loopty.methods.tensor_sweep.make_tensor_sweep_3d_kernel`
   - :class:`~loopty.methods.tensor_sweep.TensorSweep3DExecutor`
     (``backend="lir"`` and ``backend="blas"``, standard and ``parity_fold=True``)
   - :func:`~loopty.methods.tensor_sweep.tensor_contract_3d`
   All numerically tested against ``np.einsum`` to ``<= 1e-13`` across
   ``q = 4, 5, 6, 8, 10, 12, 16``, plus register-accumulator promotion and
   AOT readback verification.
"""

from __future__ import annotations

import ast
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopty.backends.aot import AOTLibrary, build_library
from loopty.ir.lir import emit_c, verify_lir
from loopty.methods.special_recurrences import (
    make_cartesian_solid_harmonics_kernel,
    make_gegenbauer_cl_eval_kernel,
    make_legendre_pl_eval_kernel,
    make_modified_bessel_ik_ratio_kernel,
    solid_harmonic_count,
    solid_harmonic_index,
)
from loopty.methods.tensor_sweep import (
    TensorSweep3DExecutor,
    make_tensor_sweep_3d_kernel,
    tensor_contract_3d,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"


def _make_centrosymmetric(
    rng: np.random.Generator, m: int, q: int
) -> np.ndarray:
    mat = rng.normal(size=(m, q, q))
    return np.ascontiguousarray(0.5 * (mat + mat[:, ::-1, ::-1]), dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Zero-loopy AST & Subprocess Isolation Guards
# ---------------------------------------------------------------------------


def test_zero_loopy_ast_imports_in_r0_fmm_methods() -> None:
    """Neither special_recurrences.py nor tensor_sweep/ may import loopy."""
    sweep_files = sorted(
        (REPO_SRC / "loopty" / "methods" / "tensor_sweep").rglob("*.py")
    )
    assert len(sweep_files) >= 2
    targets = (
        REPO_SRC / "loopty" / "methods" / "special_recurrences.py",
        *sweep_files,
    )
    violations: list[str] = []
    for path in targets:
        assert path.is_file(), f"Missing module: {path}"
        tree = ast.parse(path.read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "loopy" or alias.name.startswith("loopy."):
                        violations.append(
                            f"{path.name}:{node.lineno} imports {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "loopy" or mod.startswith("loopy."):
                    violations.append(f"{path.name}:{node.lineno} imports from {mod}")
    assert not violations, "\n".join(violations)


def test_zero_loopy_subprocess_end_to_end(tmp_path: Path) -> None:
    """Fresh subprocess with sys.modules['loopy'] = None builds & runs all kernels."""
    probe = f"""
import sys
from pathlib import Path

sys.modules["loopy"] = None

import numpy as np
import loopty.methods as lm
from loopty.backends.aot import AOTLibrary, build_library

sr = lm.special_recurrences
ts = lm.tensor_sweep

assert sys.modules.get("loopy") is None
assert "islpy" not in sys.modules

kernels = [
    sr.make_legendre_pl_eval_kernel(6, with_deriv=True),
    sr.make_gegenbauer_cl_eval_kernel(6),
    sr.make_modified_bessel_ik_ratio_kernel(6),
    sr.make_cartesian_solid_harmonics_kernel(6),
    ts.make_tensor_sweep_3d_kernel(4, parity_fold=False),
    ts.make_tensor_sweep_3d_kernel(4, parity_fold=True),
]
art = build_library(
    kernels,
    Path({str(tmp_path)!r}) / "zero_loopy_bundle",
    name="r0_zero_loopy",
    openmp=True,
    verify_readback=False,
    build_static=False,
)
lib = AOTLibrary.load(art.shared_lib_path)

t = np.ascontiguousarray([-1.0, 0.0, 0.5, 1.0], dtype=np.float64)
c = np.ascontiguousarray([1.0, 0.5, -0.25, 0.1, 0.05, -0.02, 0.01], dtype=np.float64)
out = np.zeros_like(t)
dout = np.zeros_like(t)
lib.legendre_pl_deriv_eval_p6(t=t, coeffs=c, out=out, dout=dout)
assert np.all(np.isfinite(out)) and np.all(np.isfinite(dout))

F = np.ones((2, 4, 4, 4), dtype=np.float64)
T = np.broadcast_to(np.eye(4, dtype=np.float64), (2, 4, 4)).copy()
w = np.array([1.0, 2.0], dtype=np.float64)
U = np.zeros_like(F)
lib.tensor_sweep_3d_q4(F=F, Tx=T, Ty=T, Tz=T, w=w, U=U)
assert np.allclose(U, 3.0)

U_par = np.zeros_like(F)
lib.tensor_sweep_3d_q4_parity(F=F, Tx=T, Ty=T, Tz=T, w=w, U=U_par)
assert np.allclose(U_par, 3.0)
assert sys.modules.get("loopy") is None
"""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_SRC}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_SRC)
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Register-Resident 3-Term Recurrence Kernels
# ---------------------------------------------------------------------------


def test_recurrence_kernels_structural_invariants_and_c_codegen() -> None:
    """Verify LIR invariants, OpenMP pragmas, zero stack arrays, and trig-free C."""
    leg = make_legendre_pl_eval_kernel(8, with_deriv=True)
    geg = make_gegenbauer_cl_eval_kernel(8)
    bes = make_modified_bessel_ik_ratio_kernel(8)
    sh = make_cartesian_solid_harmonics_kernel(8)

    for knl in (leg, geg, bes, sh):
        assert verify_lir(knl) == []
        code = emit_c(knl, openmp=True)
        assert "#pragma omp parallel for" in code
        # Zero local stack array allocations (e.g. `double tmp[...];`)
        assert not re.search(r"\bdouble\s+[A-Za-z_][A-Za-z0-9_]*\s*\[", code), (
            f"Unexpected stack array in {knl.name}"
        )

    # Solid harmonics must be completely trig-free and sqrt-free at runtime.
    sh_code = emit_c(sh, openmp=True)
    for forbidden in ("sin(", "cos(", "tan(", "atan2(", "acos(", "sqrt("):
        assert forbidden not in sh_code, f"Found {forbidden!r} in solid harmonics C"


def test_recurrence_kernels_aot_bundle_and_scipy_accuracy(tmp_path: Path) -> None:
    """Bundle all 4 recurrence families via loopty.aot and check <= 1e-13 vs SciPy."""
    sp = pytest.importorskip("scipy.special")

    orders = (4, 8, 12, 16)
    kernels = []
    for p in orders:
        kernels.append(make_legendre_pl_eval_kernel(p, with_deriv=False))
        kernels.append(make_legendre_pl_eval_kernel(p, with_deriv=True))
        kernels.append(make_gegenbauer_cl_eval_kernel(p))
        kernels.append(make_modified_bessel_ik_ratio_kernel(p))
        kernels.append(make_cartesian_solid_harmonics_kernel(p))
    kernels.append(
        make_cartesian_solid_harmonics_kernel(
            8, normalization="schmidt", name="solid_harm_schmidt_p8"
        )
    )

    art = build_library(
        kernels,
        tmp_path / "recurrences_aot",
        name="r0_special_recurrences",
        openmp=True,
        verify_readback=True,
        build_shared=True,
        build_static=False,
    )
    assert art.shared_lib_path is not None and art.shared_lib_path.is_file()
    for ke in art.manifest.kernels:
        assert ke.plain_c99_readback_verdict == "accepted"
        assert ke.plain_c99_readback_label == "readback-checked"

    lib = AOTLibrary.load(art.shared_lib_path)
    rng = np.random.default_rng(12345)

    # 1. Legendre P_l and P_l' across N = 1 and N = 10,000 including poles +/- 1
    t_large = np.ascontiguousarray(
        np.concatenate(
            [
                np.array([-1.0, 1.0, 0.0, -1.0 + 1e-12, 1.0 - 1e-12]),
                rng.uniform(-1.0, 1.0, size=9995),
            ]
        ),
        dtype=np.float64,
    )
    t_single = np.ascontiguousarray([1.0], dtype=np.float64)

    for p in orders:
        c = np.ascontiguousarray(
            rng.normal(size=p + 1) / (np.arange(1, p + 2, dtype=np.float64) ** 1.5),
            dtype=np.float64,
        )
        for t_arr in (t_single, t_large):
            out = np.zeros_like(t_arr)
            lib[f"legendre_pl_eval_p{p}"](t=t_arr, coeffs=c, out=out)
            ref_val = sum(c[deg] * sp.eval_legendre(deg, t_arr) for deg in range(p + 1))
            val_err = np.max(
                np.abs(out - ref_val) / np.maximum(np.abs(ref_val), 1.0)
            )
            assert val_err <= 1e-13, f"Legendre p={p} N={len(t_arr)}: err={val_err}"

            out2 = np.zeros_like(t_arr)
            dout = np.zeros_like(t_arr)
            lib[f"legendre_pl_deriv_eval_p{p}"](
                t=t_arr, coeffs=c, out=out2, dout=dout
            )
            # Exact pole-safe reference: P_l'(t) = C_{l-1}^{(3/2)}(t)
            ref_der = sum(
                c[deg] * sp.eval_gegenbauer(deg - 1, 1.5, t_arr)
                for deg in range(1, p + 1)
            )
            der_err = np.max(
                np.abs(dout - ref_der) / np.maximum(np.abs(ref_der), 1.0)
            )
            assert np.max(np.abs(out2 - out)) <= 1e-15
            assert der_err <= 1e-13, f"Legendre' p={p} N={len(t_arr)}: err={der_err}"

    # 2. Gegenbauer C_l^(alpha) across fractional alpha and poles
    t_geg = np.ascontiguousarray(
        np.concatenate([[-1.0, 1.0, 0.0], rng.uniform(-1.0, 1.0, size=1000)]),
        dtype=np.float64,
    )
    for p in orders:
        c = np.ascontiguousarray(
            rng.normal(size=p + 1) / (np.arange(1, p + 2, dtype=np.float64) ** 2.0),
            dtype=np.float64,
        )
        for alpha in (0.25, 0.5, 0.75, 1.5):
            out = np.zeros_like(t_geg)
            lib[f"gegenbauer_cl_eval_p{p}"](
                t=t_geg, coeffs=c, alpha=alpha, out=out
            )
            ref = sum(
                c[deg] * sp.eval_gegenbauer(deg, alpha, t_geg)
                for deg in range(p + 1)
            )
            err = np.max(np.abs(out - ref) / np.maximum(np.abs(ref), 1.0))
            assert err <= 1e-13, f"Gegenbauer p={p} alpha={alpha}: err={err}"

    # 3. Modified spherical Bessel i_l(x), k_l(x) across 8 orders of magnitude in x
    x_bes = np.ascontiguousarray(
        np.concatenate([[1e-6, 1e-3, 9.99e-3, 1.01e-2], np.geomspace(1e-5, 80.0, 500)]),
        dtype=np.float64,
    )
    for p in orders:
        i_out = np.zeros((len(x_bes), p + 1), dtype=np.float64)
        k_out = np.zeros((len(x_bes), p + 1), dtype=np.float64)
        lib[f"modified_bessel_ik_ratio_p{p}"](x=x_bes, i_out=i_out, k_out=k_out)
        for deg in range(p + 1):
            ref_i = sp.spherical_in(deg, x_bes)
            ref_k = sp.spherical_kn(deg, x_bes)
            err_i = np.max(
                np.abs(i_out[:, deg] - ref_i) / np.maximum(np.abs(ref_i), 1e-300)
            )
            err_k = np.max(
                np.abs(k_out[:, deg] - ref_k) / np.maximum(np.abs(ref_k), 1e-300)
            )
            assert err_i <= 1e-13, f"i_{deg}(x) p={p}: rel_err={err_i}"
            assert err_k <= 1e-13, f"k_{deg}(x) p={p}: rel_err={err_k}"

    # 4. Trig-free Cartesian solid harmonics R_{lm}(x, y, z), including z-axis & origin
    pts = rng.normal(size=(1000, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    pts *= rng.uniform(0.1, 1.4, size=(1000, 1))
    pts[0] = [0.0, 0.0, 1.25]
    pts[1] = [0.0, 0.0, -1.25]
    pts[2] = [0.0, 0.0, 0.0]
    pts[3] = [1.1, 0.0, 0.0]
    pts[4] = [0.0, -0.9, 0.0]
    xx = np.ascontiguousarray(pts[:, 0], dtype=np.float64)
    yy = np.ascontiguousarray(pts[:, 1], dtype=np.float64)
    zz = np.ascontiguousarray(pts[:, 2], dtype=np.float64)
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    theta = np.where(
        rr > 0.0, np.arccos(np.clip(zz / np.where(rr > 0.0, rr, 1.0), -1.0, 1.0)), 0.0
    )
    phi = np.arctan2(yy, xx)

    for p in orders:
        nmodes = solid_harmonic_count(p)
        ore = np.zeros((len(pts), nmodes), dtype=np.float64)
        oim = np.zeros((len(pts), nmodes), dtype=np.float64)
        lib[f"cartesian_solid_harmonics_p{p}"](
            x=xx, y=yy, z=zz, out_re=ore, out_im=oim
        )
        for deg in range(p + 1):
            for m in range(deg + 1):
                idx = solid_harmonic_index(deg, m)
                got = ore[:, idx] + 1j * oim[:, idx]
                # Exact analytic checks on vertical z-axis (+/- 1.25) and origin
                if m > 0:
                    assert got[0] == 0.0 and got[1] == 0.0 and got[2] == 0.0
                else:
                    norm0 = math.sqrt((2 * deg + 1) / (4.0 * math.pi))
                    assert abs(got[0] - norm0 * (1.25**deg)) <= 1e-13 * max(
                        1.0, norm0 * (1.25**deg)
                    )
                    assert abs(got[1] - norm0 * ((-1.25) ** deg)) <= 1e-13 * max(
                        1.0, norm0 * (1.25**deg)
                    )
                    assert got[2] == (norm0 if deg == 0 else 0.0)
                # General 3D points vs SciPy sph_harm_y
                if hasattr(sp, "sph_harm_y"):
                    ref_y = sp.sph_harm_y(deg, m, theta[3:], phi[3:])
                else:
                    ref_y = sp.sph_harm(m, deg, phi[3:], theta[3:])
                ref = (rr[3:] ** deg) * ref_y
                err = np.max(
                    np.abs(got[3:] - ref) / np.maximum(rr[3:] ** deg, 1.0)
                )
                assert err <= 1e-13, f"R_{deg}^{m} p={p}: err={err}"

    # Verify Schmidt normalization matches sqrt(4*pi / (2*l + 1)) * orthonormal
    nmodes8 = solid_harmonic_count(8)
    sre = np.zeros((len(pts), nmodes8), dtype=np.float64)
    sim = np.zeros((len(pts), nmodes8), dtype=np.float64)
    ore8 = np.zeros((len(pts), nmodes8), dtype=np.float64)
    oim8 = np.zeros((len(pts), nmodes8), dtype=np.float64)
    lib.solid_harm_schmidt_p8(x=xx, y=yy, z=zz, out_re=sre, out_im=sim)
    lib.cartesian_solid_harmonics_p8(x=xx, y=yy, z=zz, out_re=ore8, out_im=oim8)
    for deg in range(9):
        scale = math.sqrt(4.0 * math.pi / (2 * deg + 1))
        for m in range(deg + 1):
            idx = solid_harmonic_index(deg, m)
            got_s = sre[:, idx] + 1j * sim[:, idx]
            got_o = ore8[:, idx] + 1j * oim8[:, idx]
            diff = np.max(np.abs(got_s - scale * got_o) / np.maximum(rr**deg, 1.0))
            assert diff <= 1e-13


# ---------------------------------------------------------------------------
# 3. Batched 3D Separable Tensor Contraction Sweep (tensor_contract_3d)
# ---------------------------------------------------------------------------


def test_tensor_sweep_lir_register_promotion_and_readback(tmp_path: Path) -> None:
    """Verify optimize_lir register promotion and Proof L3 C99 readback."""
    for parity in (False, True):
        knl = make_tensor_sweep_3d_kernel(8, parity_fold=parity)
        assert verify_lir(knl) == []
        code = emit_c(knl, openmp=True)
        assert "#pragma omp parallel for" in code
        assert "__reg_" in code, "Expected optimize_lir scalar register accumulators"

        with TensorSweep3DExecutor(
            8,
            backend="lir",
            parity_fold=parity,
            verify_readback=True,
            build_dir=tmp_path / f"rb_q8_par_{int(parity)}",
        ) as ex:
            ke = ex.artifact.manifest.kernels[0]
            assert ke.plain_c99_readback_verdict == "accepted"
            assert ke.plain_c99_readback_label == "readback-checked"


@pytest.mark.parametrize("q", [4, 5, 6, 8, 10, 12, 16])
def test_tensor_sweep_3d_accuracy_vs_einsum(q: int) -> None:
    """Verify <= 1e-13 vs np.einsum for LIR & BLAS (standard & parity-folded)."""
    rng = np.random.default_rng(100 + q)
    B, M = 6, 4
    F = np.ascontiguousarray(rng.normal(size=(B, q, q, q)), dtype=np.float64)
    w = np.ascontiguousarray(rng.normal(size=M), dtype=np.float64)

    # 1. General (non-centrosymmetric) operators with parity_fold=False
    Tx_gen = np.ascontiguousarray(rng.normal(size=(M, q, q)), dtype=np.float64)
    Ty_gen = np.ascontiguousarray(rng.normal(size=(M, q, q)), dtype=np.float64)
    Tz_gen = np.ascontiguousarray(rng.normal(size=(M, q, q)), dtype=np.float64)
    ref_gen = np.einsum(
        "m,mir,mjs,mkt,brst->bijk", w, Tx_gen, Ty_gen, Tz_gen, F, optimize=True
    )
    scale_gen = max(float(np.max(np.abs(ref_gen))), 1.0)

    for backend in ("lir", "blas"):
        with TensorSweep3DExecutor(
            q,
            backend=backend,
            parity_fold=False,
            verify_readback=False,
        ) as ex:
            got = ex(F, Tx_gen, Ty_gen, Tz_gen, w)
            err = float(np.max(np.abs(got - ref_gen))) / scale_gen
            assert err <= 1e-13, f"q={q} std backend={backend}: err={err}"

            # Verify in-place accumulation (`U += ...`) preserves initial contents
            init = rng.normal(size=(B, q, q, q))
            out_buf = init.copy()
            ex(F, Tx_gen, Ty_gen, Tz_gen, w, out=out_buf)
            err_acc = float(np.max(np.abs(out_buf - (init + ref_gen)))) / scale_gen
            assert err_acc <= 1e-13, f"q={q} std accum backend={backend}: err={err_acc}"

    # 2. Centrosymmetric operators with parity_fold=True (exact 2x FLOP reduction)
    Tx_sym = _make_centrosymmetric(rng, M, q)
    Ty_sym = _make_centrosymmetric(rng, M, q)
    Tz_sym = _make_centrosymmetric(rng, M, q)
    ref_sym = np.einsum(
        "m,mir,mjs,mkt,brst->bijk", w, Tx_sym, Ty_sym, Tz_sym, F, optimize=True
    )
    scale_sym = max(float(np.max(np.abs(ref_sym))), 1.0)

    for backend in ("lir", "blas"):
        with TensorSweep3DExecutor(
            q,
            backend=backend,
            parity_fold=True,
            verify_readback=False,
        ) as ex:
            got = ex(F, Tx_sym, Ty_sym, Tz_sym, w)
            err = float(np.max(np.abs(got - ref_sym))) / scale_sym
            assert err <= 1e-13, f"q={q} parity backend={backend}: err={err}"


def test_tensor_contract_3d_convenience_and_validation() -> None:
    """Verify tensor_contract_3d convenience entrypoint and input validation."""
    rng = np.random.default_rng(77)
    B, M, q = 4, 3, 6
    F = np.ascontiguousarray(rng.normal(size=(B, q, q, q)), dtype=np.float64)
    Tx = _make_centrosymmetric(rng, M, q)
    Ty = _make_centrosymmetric(rng, M, q)
    Tz = _make_centrosymmetric(rng, M, q)
    w = np.ascontiguousarray(rng.normal(size=M), dtype=np.float64)
    ref = np.einsum("m,mir,mjs,mkt,brst->bijk", w, Tx, Ty, Tz, F, optimize=True)

    got_lir = tensor_contract_3d(F, Tx, Ty, Tz, w, backend="lir", parity_fold=True)
    got_blas = tensor_contract_3d(F, Tx, Ty, Tz, w, backend="blas", parity_fold=True)
    scale = max(float(np.max(np.abs(ref))), 1.0)
    assert float(np.max(np.abs(got_lir - ref))) / scale <= 1e-13
    assert float(np.max(np.abs(got_blas - ref))) / scale <= 1e-13

    with pytest.raises(ValueError, match="cubic boxes"):
        tensor_contract_3d(np.zeros((2, 4, 5, 4)), Tx, Ty, Tz, w)

    with pytest.raises(ValueError, match="Order q must be an integer >= 2"):
        make_tensor_sweep_3d_kernel(1)

    with pytest.raises(ValueError, match="order_p must be a non-negative integer"):
        make_legendre_pl_eval_kernel(-1)
