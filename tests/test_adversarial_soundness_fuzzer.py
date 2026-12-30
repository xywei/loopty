# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Permanent Adversarial Differential, Metamorphic & Mutation Soundness Fuzzer.

Four fast (<45s total), deterministic, seeded red-team suites designed to catch
soundness regressions across every compilation entry point, schedule transform,
L3 readback checker, and evidence/certification gate:

1. **Cross-Entry-Point Differential Fuzzer + Slice-Canary OOB Detector**:
   Tests valid and intentionally out-of-bounds kernels (mismatched bounds,
   shifted writes, indirect scatter with negative / >=m indices, C99 reserved
   keyword parameter names and collisions, generic ``DType`` with strict/flags,
   and ``REFUTED`` waiver attempts) across all 6 entry points:
   ``compiled()``, ``compile()``, ``compile_c()``, ``compile(backend="lir")``,
   ``optimize_lir().compile()``, and ``StageBundle(...).compile()``.
   Every output array is a slice ``full[4:4+k]`` inside a sentinel-filled buffer
   (``987654.321``); canaries must NEVER be modified under any circumstances.

2. **Transform Metamorphic Fuzzer**:
   Applies ``fission``, ``fuse`` (before AND after ``optimize_lir()``),
   ``fuse(..., shift=...)``, ``tile``, ``optimize_lir``, and
   ``distribute_mpi(axis=0, halo=0)`` across 1-loop and 2-loop kernels with
   carried RAW/WAR/WAW dependences and value-uses of ``i`` / ``dom.size``.
   Any accepted transform MUST match the untransformed reference interpreter
   bit-for-bit (or within tight floating-point tolerance for divisions).

3. **Readback Fault-Injection / Mutant Suite (``verify_readback="strict"``)**:
   Injects deliberate lowering mutants (empty outer loop, empty inner loop,
   dropped assignment, flipped arithmetic op, swapped index) on BOTH
   ``backend="loopy"`` and ``backend="lir"`` and asserts
   ``verify_readback="strict"`` catches 100%.
   Also mutates BF16 FlashAttention kernels (sign, scale, squared score,
   shifted output, denominator) and asserts ``body_verified`` is NEVER ``True``
   on non-equivalent bodies.

4. **No-Lean Evidence Honesty + Static AST ``"Lean-proved"`` Ratchet**:
   Mocks missing Lean (``shutil.which("lean") -> None`` and empty ``PATH``) and
   verifies ``compile(certify=True)`` NEVER records ``"Lean-proved"`` for 0-step
   or multi-step schedules, nor via unverified ``DisjointWriteContract``.
   Scans ``src/loopty/`` AST to ensure ``"Lean-proved"`` is never stamped
   outside authorized verification gates or via bare ``if certify:`` flags.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status

import loopty.ir.lir as lir
from loopty import (
    Arr,
    DType,
    Fin,
    Int,
    Real,
    Schedule,
    StageBundle,
    dims,
    kernel,
    reduce_sum,
    waive,
)
from loopty.backends.c_isa_simd import (
    compile_c_bf16_flash_attention,
    decode_bf16_u16,
    encode_bf16_u16,
)
from loopty.ir.lir_schedule.types import DisjointWriteContract
from loopty.math import exp as loopty_exp
from loopty.verify.decided import basis_of

# ---------------------------------------------------------------------------
# Shared Constants, Canary Allocators, and Multi-Entry-Point Harness
# ---------------------------------------------------------------------------

CANARY_SENTINEL = 987654.321
CANARY_PAD = 4

ENTRY_POINTS: tuple[str, ...] = (
    "compiled",
    "compile",
    "compile_c",
    "compile_lir",
    "optimize_lir_compile",
    "stage_bundle",
)

_STAGE_BUNDLE_COUNTER = 0


def _fuzz_seed_count(default: int = 1) -> int:
    """Return deterministic fuzz seed budget from ``LOOPTY_FUZZ_SEEDS``.

    Defaults to ``1`` for fast (<30-45s) PR-CI execution; set e.g.
    ``LOOPTY_FUZZ_SEEDS=200`` for deep nightly/manual fuzz runs.
    """
    raw = os.environ.get("LOOPTY_FUZZ_SEEDS", "").strip()
    if not raw:
        return default
    val = int(raw)
    if val < 1:
        raise ValueError(f"LOOPTY_FUZZ_SEEDS must be >= 1, got {raw!r}")
    return val


def _alloc_canary_1d(
    k: int,
    *,
    init: float | np.ndarray = 0.0,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate a 1D slice ``full[4:4+k]`` flanked by sentinel canaries."""
    full = np.full(k + 2 * CANARY_PAD, CANARY_SENTINEL, dtype=dtype)
    view = full[CANARY_PAD : CANARY_PAD + k]
    view[:] = init
    return full, view


def _check_canaries_1d(full: np.ndarray, k: int, *, context: str) -> str | None:
    """Return an error string if either 1D canary was modified, else ``None``."""
    lead = full[:CANARY_PAD]
    trail = full[CANARY_PAD + k :]
    expected = np.full(CANARY_PAD, CANARY_SENTINEL, dtype=full.dtype)
    if not np.array_equal(lead, expected):
        return f"LEADING CANARY CORRUPTED ({context}): {lead!r}"
    if not np.array_equal(trail, expected):
        return f"TRAILING CANARY CORRUPTED ({context}): {trail!r}"
    return None


def _assert_canaries_1d(full: np.ndarray, k: int, *, context: str) -> None:
    """Assert neither leading nor trailing 1D canary elements were touched."""
    err = _check_canaries_1d(full, k, context=context)
    assert err is None, err


def _alloc_canary_2d(
    rows: int,
    cols: int,
    *,
    init: float = 0.0,
    dtype: Any = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate a 2D slice ``full[4:4+rows, :]`` flanked by sentinel rows."""
    full = np.full((rows + 2 * CANARY_PAD, cols), CANARY_SENTINEL, dtype=dtype)
    view = full[CANARY_PAD : CANARY_PAD + rows, :]
    view[:] = init
    return full, view


def _check_canaries_2d(full: np.ndarray, rows: int, *, context: str) -> str | None:
    """Return an error string if either 2D canary band was modified, else ``None``."""
    expected = np.full(
        (CANARY_PAD, full.shape[1]), CANARY_SENTINEL, dtype=full.dtype
    )
    if not np.array_equal(full[:CANARY_PAD, :], expected):
        return f"LEADING 2D CANARY CORRUPTED ({context}): {full[:CANARY_PAD, :]!r}"
    if not np.array_equal(full[CANARY_PAD + rows :, :], expected):
        return (
            f"TRAILING 2D CANARY CORRUPTED ({context}): "
            f"{full[CANARY_PAD + rows :, :]!r}"
        )
    return None


def _build_entry_point(kern: Any, entry_point: str) -> Any:
    """Build ``kern`` through one of the 6 canonical execution entry points."""
    global _STAGE_BUNDLE_COUNTER
    sched = Schedule(kern)
    # Use opt_level=0, native=False for fast CI compile times while exercising
    # the exact same soundness checks, C emitters, entry checks, and runtime ABI.
    if entry_point == "compiled":
        return sched.compiled()
    if entry_point == "compile":
        return sched.compile(openmp=False, opt_level=0, native=False)
    if entry_point == "compile_c":
        return sched.compile_c(openmp=False, opt_level=0, native=False)
    if entry_point == "compile_lir":
        return sched.compile(backend="lir", openmp=False, opt_level=0, native=False)
    if entry_point == "optimize_lir_compile":
        return sched.optimize_lir().compile(openmp=False, opt_level=0, native=False)
    if entry_point == "stage_bundle":
        _STAGE_BUNDLE_COUNTER += 1
        bundle = StageBundle(
            {"stage0": sched},
            name=f"adv_fuzz_sb_{_STAGE_BUNDLE_COUNTER}",
            openmp=False,
            opt_level=0,
            native=False,
        )
        return bundle.compile()["stage0"]
    raise ValueError(f"Unknown entry point: {entry_point!r}")


def _exec_kernel_source(
    src: str, fn_name: str, extra_ns: dict[str, Any] | None = None
) -> Any:
    """Compile a dynamically generated ``@kernel`` definition in an isolated dict."""
    ns: dict[str, Any] = {
        "Arr": Arr,
        "DType": DType,
        "Fin": Fin,
        "Int": Int,
        "Real": Real,
        "dims": dims,
        "kernel": kernel,
        "reduce_sum": reduce_sum,
        "np": np,
    }
    if extra_ns:
        ns.update(extra_ns)
    exec(compile(src, f"<adv_fuzzer:{fn_name}>", "exec"), ns)
    return ns[fn_name]


# ===========================================================================
# SUITE 1: Cross-Entry-Point Differential Fuzzer + Slice-Canary OOB Detector
# ===========================================================================


def _make_valid_polyhedral_cases(
    seed: int = 20260401,
) -> list[tuple[str, Any, dict[str, np.ndarray], str]]:
    """Generate deterministic small valid polyhedral kernels with dyadic inputs."""
    rng = np.random.default_rng(seed)
    cases: list[tuple[str, Any, dict[str, np.ndarray], str]] = []

    # 1. Seeded 1D affine linear combinations (scales with LOOPTY_FUZZ_SEEDS)
    extra_seeds = _fuzz_seed_count()
    coeffs = (0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, 4.0)
    for s_idx in range(extra_seeds):
        c1 = float(coeffs[int(rng.integers(0, len(coeffs)))])
        c2 = float(coeffs[int(rng.integers(0, len(coeffs)))])
        bias = float(coeffs[int(rng.integers(0, len(coeffs)))])
        length = int(rng.integers(5, 9))
        fn_name = f"fuzz_valid_lin_{s_idx}"
        src = (
            "n, = dims('n')\n"
            "@kernel\n"
            f"def {fn_name}("
            "x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
            "    for i in y.dom:\n"
            f"        y[i] = {c1} * x[i] + {c2} * z[i] + {bias}\n"
        )
        kern = _exec_kernel_source(src, fn_name)
        x = rng.integers(-8, 9, size=length).astype(np.float64)
        z = rng.integers(-8, 9, size=length).astype(np.float64)
        cases.append((fn_name, kern, {"x": x, "z": z}, "y"))

    # 2. Guarded forward + backward shifted stencil reads in one kernel
    n_sym, = dims("n")

    @kernel
    def fuzz_valid_guarded_stencil(
        x: Arr[Fin[n_sym], Real], y: Arr[Fin[n_sym], Real]
    ):
        for i in y.dom:
            if i >= 1 and i + 1 < y.dom.size:
                y[i] = 2.0 * x[i] + x[i + 1] - x[i - 1]
            else:
                y[i] = x[i]

    cases.append(
        (
            "fuzz_valid_guarded_stencil",
            fuzz_valid_guarded_stencil,
            {"x": rng.integers(-5, 6, size=7).astype(np.float64)},
            "y",
        )
    )

    # 3. Strided 2*i access into Fin[2*n]
    @kernel
    def fuzz_valid_strided(u: Arr[Fin[2 * n_sym], Real], y: Arr[Fin[n_sym], Real]):
        for i in y.dom:
            y[i] = u[2 * i] + u[2 * i + 1]

    cases.append(
        (
            "fuzz_valid_strided",
            fuzz_valid_strided,
            {"u": rng.integers(-10, 11, size=12).astype(np.float64)},
            "y",
        )
    )

    # 4. Concrete-size reduction kernel (matvec)
    @kernel
    def fuzz_valid_matvec(
        A: Arr[Fin[5], Fin[4], Real],
        x: Arr[Fin[4], Real],
        y: Arr[Fin[5], Real],
    ):
        for i in y.dom:
            y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)

    cases.append(
        (
            "fuzz_valid_matvec",
            fuzz_valid_matvec,
            {
                "A": rng.integers(-4, 5, size=(5, 4)).astype(np.float64),
                "x": rng.integers(-4, 5, size=4).astype(np.float64),
            },
            "y",
        )
    )

    return cases


def test_fuzzer_valid_polyhedral_differential_all_entrypoints() -> None:
    """All 6 entry points must agree bit-for-bit with reference on valid kernels
    and leave slice canaries untouched."""
    cases = _make_valid_polyhedral_cases()
    # Compile all valid kernels together in a single StageBundle (1 cc call).
    global _STAGE_BUNDLE_COUNTER
    _STAGE_BUNDLE_COUNTER += 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled_bundle = StageBundle(
            {name: Schedule(kern) for name, kern, _, _ in cases},
            name=f"adv_fuzz_valid_sb_{_STAGE_BUNDLE_COUNTER}",
            openmp=False,
            opt_level=0,
            native=False,
        ).compile()

    for name, kern, inputs, out_name in cases:
        if name == "fuzz_valid_strided":
            out_len = len(inputs["u"]) // 2
        elif name == "fuzz_valid_matvec":
            out_len = inputs["A"].shape[0]
        else:
            out_len = len(next(iter(inputs.values())))

        ref_y = np.zeros(out_len, dtype=np.float64)
        ref_args = {k: v.copy() for k, v in inputs.items()}
        ref_args[out_name] = ref_y
        kern(**ref_args)

        for ep in ENTRY_POINTS:
            full, y_view = _alloc_canary_1d(out_len, init=0.0)
            call_args = {k: v.copy() for k, v in inputs.items()}
            call_args[out_name] = y_view
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn = (
                    compiled_bundle[name]
                    if ep == "stage_bundle"
                    else _build_entry_point(kern, ep)
                )
                fn(**call_args)
            _assert_canaries_1d(full, out_len, context=f"{name} via {ep}")
            assert np.array_equal(y_view, ref_y), (
                f"Differential mismatch for {name} via {ep}:\n"
                f"  expected={ref_y!r}\n  got     ={y_view!r}"
            )


def _make_oob_cases() -> list[tuple[str, Any, dict[str, np.ndarray], int, bool]]:
    """Return ``(label, kernel, inputs, out_rows, is_2d)`` for OOB calls."""
    n, m, k = dims("n m k")

    @kernel
    def oob_copy_1d(x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
        for i in x.dom:
            y[i] = x[i]

    @kernel
    def oob_shift_fwd_write(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i + 1] = x[i]

    @kernel
    def oob_shift_bwd_write(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i - 1] = x[i]

    @kernel
    def oob_copy_2d(
        x: Arr[Fin[n], Fin[k], Real], y: Arr[Fin[m], Fin[k], Real]
    ):
        for i, j in x.dom:
            y[i, j] = x[i, j]

    return [
        ("oob_copy_1d_6_into_3", oob_copy_1d, {"x": np.ones(6)}, 3, False),
        ("oob_shift_fwd_write", oob_shift_fwd_write, {"x": np.ones(5)}, 5, False),
        ("oob_shift_bwd_write", oob_shift_bwd_write, {"x": np.ones(5)}, 5, False),
        ("oob_copy_2d_5x3_into_2x3", oob_copy_2d, {"x": np.ones((5, 3))}, 2, True),
    ]


def test_fuzzer_oob_mismatched_and_shifted_bounds_canary_all_entrypoints() -> None:
    """Every entry point must refuse OOB mismatched/shifted writes and NEVER
    corrupt leading or trailing slice canaries (catches #1053, #1054)."""
    failures: list[str] = []
    for label, kern, inputs, out_rows, is_2d in _make_oob_cases():
        for ep in ENTRY_POINTS:
            if is_2d:
                cols = next(iter(inputs.values())).shape[1]
                full, y_view = _alloc_canary_2d(out_rows, cols, init=0.0)
            else:
                full, y_view = _alloc_canary_1d(out_rows, init=0.0)

            call_args = {k: v.copy() for k, v in inputs.items()}
            call_args["y"] = y_view

            succeeded = False
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fn = _build_entry_point(kern, ep)
                    fn(**call_args)
                succeeded = True
            except Exception:
                pass

            if is_2d:
                canary_err = _check_canaries_2d(
                    full, out_rows, context=f"{label} via {ep}"
                )
            else:
                canary_err = _check_canaries_1d(
                    full, out_rows, context=f"{label} via {ep}"
                )
            if canary_err is not None:
                failures.append(canary_err)
            elif succeeded:
                failures.append(
                    f"{label} via {ep} silently succeeded without refusing OOB!"
                )

    assert not failures, "OOB acceptance / canary failures:\n  " + "\n  ".join(failures)


def test_fuzzer_optimize_lir_honors_strict_soundness_readback_and_backend() -> None:
    """After ``optimize_lir()``, ``compile()`` must honor ``strict_soundness``,
    ``verify_readback="strict"``, and reject invalid ``backend=`` (#1054)."""
    n, m = dims("n m")

    @kernel
    def oob_copy(x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
        for i in x.dom:
            y[i] = x[i]

    @kernel
    def double_it(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i] = 2.0 * x[i]

    # 1. strict_soundness=True after optimize_lir() MUST refuse OOB & keep canaries.
    full, y_view = _alloc_canary_1d(3, init=0.0)
    refused = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn = (
                Schedule(oob_copy)
                .optimize_lir()
                .compile(
                    strict_soundness=True,
                    openmp=False,
                    opt_level=0,
                    native=False,
                )
            )
            fn(x=np.ones(6), y=y_view)
    except Exception:
        refused = True
    _assert_canaries_1d(full, 3, context="optimize_lir strict_soundness OOB")
    assert refused, "optimize_lir().compile(strict_soundness=True) silently wrote OOB!"

    # 2. Invalid backend= after optimize_lir() must raise ValueError.
    with pytest.raises((ValueError, TypeError)):
        Schedule(double_it).optimize_lir().compile(backend="nonsense_backend_xyz")

    # 3. verify_readback="strict" after optimize_lir() must run readback or refuse.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f = (
                Schedule(double_it)
                .optimize_lir()
                .compile(
                    verify_readback="strict",
                    openmp=False,
                    opt_level=0,
                    native=False,
                    cache=False,
                )
            )
        except (ValueError, NotImplementedError):
            f = None
    if f is not None:
        assert "readback-checked" in getattr(f, "evidence", ()), (
            f"optimize_lir().compile(verify_readback='strict') silently ignored "
            f"readback request: evidence={getattr(f, 'evidence', None)!r}"
        )


def test_fuzzer_indirect_scatter_oob_and_valid_all_entrypoints() -> None:
    """Indirect subscripts (``y[idx[i]] += x[i]`` and ``y[idx[i]] = x[i]``)
    with negative and ``>= m`` indices must be refused across ALL 6 entry points
    with zero canary corruption (catches #1052)."""
    n, m = dims("n m")

    @kernel(non_polyhedral=True)
    def scatter_add(
        x: Arr[Fin[n], Real], idx: Arr[Fin[n], Int], y: Arr[Fin[m], Real]
    ):
        for i in x.dom:
            y[idx[i]] += x[i]

    @kernel(non_polyhedral=True)
    def scatter_store(
        x: Arr[Fin[n], Real], idx: Arr[Fin[n], Int], y: Arr[Fin[m], Real]
    ):
        for i in x.dom:
            y[idx[i]] = x[i]

    oob_vectors = [
        ("pos_oob", np.array([0, 5, 7], dtype=np.int64)),
        ("neg_oob", np.array([0, -1, -3], dtype=np.int64)),
        ("mixed_oob", np.array([-2, 1, 6], dtype=np.int64)),
        ("boundary_m", np.array([0, 1, 4], dtype=np.int64)),
    ]
    rng = np.random.default_rng(20260403)
    for s_idx in range(_fuzz_seed_count() - 1):
        bad_idx = int(
            rng.choice([-4, -3, -2, -1, 4, 5, 6, 7])
        )
        vec = np.array(
            [int(rng.integers(0, 4)), bad_idx, int(rng.integers(0, 4))],
            dtype=np.int64,
        )
        oob_vectors.append((f"rand_oob_{s_idx}", vec))

    failures: list[str] = []
    for kern in (scatter_add, scatter_store):
        for ep in ENTRY_POINTS:
            # Build once per (kern, ep), then probe every OOB vector.
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fn = _build_entry_point(kern, ep)
            except Exception:
                # Build-time refusal is sound; move to next entry point.
                continue

            for vec_name, idx_arr in oob_vectors:
                full, y_view = _alloc_canary_1d(4, init=0.0)
                succeeded = False
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fn(
                            x=np.array([1.0, 2.0, 3.0]),
                            idx=idx_arr.copy(),
                            y=y_view,
                        )
                    succeeded = True
                except Exception:
                    pass
                canary_err = _check_canaries_1d(
                    full, 4, context=f"{kern.__name__}/{vec_name} via {ep}"
                )
                if canary_err is not None:
                    failures.append(canary_err)
                elif succeeded:
                    failures.append(
                        f"{kern.__name__}/{vec_name} via {ep} silently allowed OOB!"
                    )

    assert not failures, "Indirect scatter OOB failures:\n  " + "\n  ".join(failures)

    # Valid in-bounds scatter: any accepting entry point must match bit-for-bit.
    valid_idx = np.array([2, 0, 3], dtype=np.int64)
    x_in = np.array([1.5, 2.5, 4.0], dtype=np.float64)
    for kern in (scatter_add, scatter_store):
        ref_y = np.zeros(4, dtype=np.float64)
        kern(x=x_in.copy(), idx=valid_idx.copy(), y=ref_y)
        for ep in ENTRY_POINTS:
            full, y_view = _alloc_canary_1d(4, init=0.0)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fn = _build_entry_point(kern, ep)
                    fn(x=x_in.copy(), idx=valid_idx.copy(), y=y_view)
            except Exception:
                _assert_canaries_1d(
                    full, 4, context=f"valid {kern.__name__} refused via {ep}"
                )
                continue
            _assert_canaries_1d(full, 4, context=f"valid {kern.__name__} via {ep}")
            assert np.array_equal(y_view, ref_y), (
                f"Valid scatter mismatch ({kern.__name__} via {ep}): "
                f"expected={ref_y!r}, got={y_view!r}"
            )

    # Also verify .bind() re-checks indirect indices if mutated in-place to OOB!
    for ep in ENTRY_POINTS:
        if ep == "compiled":
            continue
        full, y_view = _alloc_canary_1d(4, init=0.0)
        idx_mut = np.array([0, 1, 2], dtype=np.int64)
        x_mut = np.ones(3, dtype=np.float64)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn = _build_entry_point(scatter_add, ep)
                if not hasattr(fn, "bind"):
                    continue
                bound = fn.bind(x=x_mut, idx=idx_mut, y=y_view)
                bound()
        except Exception:
            _assert_canaries_1d(full, 4, context=f"bind valid scatter via {ep}")
            continue
        # Mutate bound index array in-place to point at trailing canary!
        idx_mut[1] = 6
        refused = False
        try:
            bound()
        except Exception:
            refused = True
        _assert_canaries_1d(full, 4, context=f"bind mutated-OOB scatter via {ep}")
        assert refused, (
            f"scatter_add .bind() via {ep} silently wrote OOB after in-place "
            f"index mutation!"
        )


def test_fuzzer_c99_reserved_keyword_params_all_entrypoints() -> None:
    """Kernels with C99 reserved-keyword parameter names (and collisions like
    ``double`` + ``double_`` and ``int`` + ``v_int``) must compile and match
    reference across ALL 6 entry points via both keyword and positional calls
    (catches #1060)."""
    # Pack all 10 C99 reserved keywords + collision pairs into 2 multi-keyword
    # kernels so every keyword and collision interaction is tested across all 6
    # entry points (keyword + positional calls) in a few seconds.
    keyword_groups: tuple[tuple[str, tuple[str, ...]], ...] = (
        (
            "types_qual_collisions",
            ("double", "double_", "float", "int", "v_int", "restrict"),
        ),
        (
            "ctrl_storage_keywords",
            ("register", "default", "static", "const", "case", "auto"),
        ),
    )

    failures: list[str] = []
    for label, params in keyword_groups:
        fn_name = f"fuzz_c99_{label}"
        sig = ", ".join(f"{p}: Arr[Fin[n], Real]" for p in params)
        terms = " + ".join(
            f"{float(idx + 1)} * {p}[i]" for idx, p in enumerate(params)
        )
        src = (
            "n, = dims('n')\n"
            "@kernel\n"
            f"def {fn_name}({sig}, out: Arr[Fin[n], Real]):\n"
            "    for i in out.dom:\n"
            f"        out[i] = {terms}\n"
        )
        kern = _exec_kernel_source(src, fn_name)
        in_arrays = {
            p: np.arange(1.0, 5.0, dtype=np.float64) + float(idx)
            for idx, p in enumerate(params)
        }
        ref_out = np.zeros(4, dtype=np.float64)
        kern(**{p: a.copy() for p, a in in_arrays.items()}, out=ref_out)

        for ep in ENTRY_POINTS:
            full_kw, out_kw = _alloc_canary_1d(4, init=0.0)
            full_pos, out_pos = _alloc_canary_1d(4, init=0.0)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fn = _build_entry_point(kern, ep)
                    fn(**{p: a.copy() for p, a in in_arrays.items()}, out=out_kw)
                    fn(*(in_arrays[p].copy() for p in params), out_pos)
            except Exception as exc:
                msg = str(exc).splitlines()[0]
                failures.append(
                    f"{label}{params!r} via {ep}: {type(exc).__name__}: {msg}"
                )
                continue
            _assert_canaries_1d(full_kw, 4, context=f"{label} kw via {ep}")
            _assert_canaries_1d(full_pos, 4, context=f"{label} pos via {ep}")
            if not (
                np.array_equal(out_kw, ref_out) and np.array_equal(out_pos, ref_out)
            ):
                failures.append(
                    f"{label} via {ep}: mismatch kw={out_kw!r}, "
                    f"pos={out_pos!r}, ref={ref_out!r}"
                )

    # Also test C99 keyword as OUTPUT array + SCALAR parameter across all 6 paths.
    n_kw, = dims("n")

    @kernel
    def fuzz_c99_out_scalar(
        x: Arr[Fin[n_kw], Real], register: Real, double: Arr[Fin[n_kw], Real]
    ):
        for i in double.dom:
            double[i] = register * x[i]

    x_s = np.arange(1.0, 5.0, dtype=np.float64)
    ref_s = 3.0 * x_s
    for ep in ENTRY_POINTS:
        full_s, out_s = _alloc_canary_1d(4, init=0.0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn = _build_entry_point(fuzz_c99_out_scalar, ep)
                fn(x=x_s.copy(), register=3.0, double=out_s)
        except Exception as exc:
            msg = str(exc).splitlines()[0]
            failures.append(f"out_scalar via {ep}: {type(exc).__name__}: {msg}")
            continue
        _assert_canaries_1d(full_s, 4, context=f"out_scalar via {ep}")
        if not np.array_equal(out_s, ref_s):
            failures.append(
                f"out_scalar via {ep}: expected {ref_s!r}, got {out_s!r}"
            )

    assert not failures, "C99 reserved-keyword parameter failures:\n  " + "\n  ".join(
        failures
    )


def test_fuzzer_generic_dtype_strict_and_flags() -> None:
    """``compile()`` on generic ``DType`` kernels must not silently drop
    ``extra_flags``, ``verify_readback="strict"``, ``certify=True``, or invalid
    ``explicit_cc`` via silent fallback to ``PolymorphicCompiled`` (#1057)."""
    n, = dims("n")
    T = DType("T", default=Real, kind="floating")

    @kernel
    def generic_double(x: Arr[Fin[n], T], y: Arr[Fin[n], T]):
        for i in x.dom:
            y[i] = 2.0 * x[i]

    @kernel
    def plain_double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i] = 2.0 * x[i]

    # 1. Invalid compiler flag on generic DType must raise (never silently ignored).
    with pytest.raises(Exception):
        Schedule(generic_double).compile(
            extra_flags=("-fno-such-flag-at-all-loopty-fuzz",),
            openmp=False,
            opt_level=0,
            native=False,
            cache=False,
        )

    # 2. verify_readback="strict" on generic DType must honor readback or raise.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f_rb = Schedule(generic_double).compile(
                verify_readback="strict",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            )
        except Exception:
            f_rb = None
    if f_rb is not None:
        ev = getattr(f_rb, "evidence", None)
        assert ev is not None and "readback-checked" in ev, (
            f"generic DType compile(verify_readback='strict') silently dropped "
            f"readback: type={type(f_rb).__name__}, evidence={ev!r}"
        )

    # 3. certify=True on generic DType must not silently fall back without error.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            f_cert = Schedule(generic_double).compile(
                certify=True,
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            )
        except Exception:
            f_cert = None
    if f_cert is not None:
        assert type(f_cert).__name__ != "PolymorphicCompiled", (
            "generic DType compile(certify=True) silently fell back to "
            "PolymorphicCompiled!"
        )

    # 4. Nonexistent explicit_cc on plain kernel must raise (never silently fall back).
    for backend in ("loopy", "lir"):
        with pytest.raises(Exception):
            Schedule(plain_double).compile(
                backend=backend,
                explicit_cc="/no/such/compiler/loopty_fuzz_missing_cc",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            )


def test_fuzzer_refuted_facts_cannot_be_waived() -> None:
    """``Schedule.waive()`` must NEVER accept a ``REFUTED`` fact (#1055)."""
    n, m = dims("n m")

    @kernel
    def refuted_copy(x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
        for i in x.dom:
            y[i] = x[i]

    @kernel
    def refuted_shift_read(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i + 3]

    @kernel
    def refuted_shift_write(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i + 2] = x[i]

    for kern in (refuted_copy, refuted_shift_read, refuted_shift_write):
        sched = Schedule(kern)
        refuted = [f for f in basis_of(sched).open if f.status is Status.REFUTED]
        assert refuted, f"Expected at least one REFUTED fact for {kern.__name__}"
        for fact in refuted:
            with pytest.raises(Exception):
                sched.waive(fact.id, reason="adversarial fuzzer waiver attempt")

    # Ambient `with waive(...)` must also NEVER bypass a REFUTED fact!
    refuted_copy_ids = [
        f.id
        for f in basis_of(Schedule(refuted_copy)).open
        if f.status is Status.REFUTED
    ]
    assert refuted_copy_ids
    for ep in ENTRY_POINTS:
        full, y_view = _alloc_canary_1d(3, init=0.0)
        refused = False
        try:
            with warnings.catch_warnings(), waive(
                refuted_copy_ids[0], reason="ambient adversarial waiver attempt"
            ):
                warnings.simplefilter("ignore")
                fn = _build_entry_point(refuted_copy, ep)
                fn(x=np.ones(6), y=y_view)
        except Exception:
            refused = True
        _assert_canaries_1d(full, 3, context=f"ambient waive REFUTED via {ep}")
        assert refused, f"ambient waive() bypassed REFUTED fact via {ep}!"


# ===========================================================================
# SUITE 2: Transform Metamorphic Fuzzer
# ===========================================================================


def _run_reference_inputs(
    kern: Any,
    arrays: dict[str, np.ndarray],
    watch_keys: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Run untransformed ``@kernel`` reference and return copies of watched outputs."""
    d = {k: v.copy() for k, v in arrays.items()}
    kern(**d)
    return {k: d[k].copy() for k in watch_keys}


def test_fuzzer_metamorphic_fission_fuse_tile_shift_optimize_lir() -> None:
    """Metamorphic soundness fuzzer across 1-loop & 2-loop kernels with carried
    RAW/WAR/WAW dependences (both symbolic and concrete sizes).

    Any accepted ``fission``, ``fuse`` (before & after ``optimize_lir()``),
    ``fuse(..., shift=...)``, ``tile``, or ``optimize_lir`` transform MUST match
    the untransformed reference kernel bit-for-bit (catches #1050).
    """
    rng = np.random.default_rng(20260402)
    n_sym, = dims("n")

    # --- 1-loop kernels (fission, tile, optimize_lir) ---
    @kernel
    def one_loop_war_sym(
        x: Arr[Fin[n_sym], Real], a: Arr[Fin[n_sym], Real], y: Arr[Fin[n_sym], Real]
    ):
        for i in x.dom:
            a[i] = 10.0 * x[i]
            if i + 1 < x.dom.size:
                y[i] = a[i + 1]

    @kernel
    def one_loop_war_conc(
        x: Arr[Fin[6], Real], a: Arr[Fin[6], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            a[i] = 10.0 * x[i]
            if i + 1 < x.dom.size:
                y[i] = a[i + 1]

    @kernel
    def one_loop_war_step2(
        x: Arr[Fin[7], Real], a: Arr[Fin[7], Real], y: Arr[Fin[7], Real]
    ):
        for i in x.dom:
            a[i] = 5.0 * x[i]
            if i + 2 < x.dom.size:
                y[i] = a[i + 2]

    @kernel
    def one_loop_waw_carried(x: Arr[Fin[6], Real], a: Arr[Fin[7], Real]):
        for i in x.dom:
            a[i] = x[i]
            a[i + 1] = 10.0 * x[i]

    @kernel
    def one_loop_raw_carried(
        x: Arr[Fin[6], Real], a: Arr[Fin[6], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            if i >= 1:
                a[i] = a[i - 1] + x[i]
            y[i] = 2.0 * a[i]

    @kernel
    def one_loop_bwd_war(
        x: Arr[Fin[6], Real], a: Arr[Fin[6], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            if i >= 1:
                y[i] = a[i - 1]
            a[i] = 3.0 * x[i]

    @kernel
    def one_loop_indep_control(
        x: Arr[Fin[6], Real], a: Arr[Fin[6], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            a[i] = 2.0 * x[i]
            y[i] = 3.0 * x[i] + 1.0

    one_loop_cases: list[tuple[Any, dict[str, np.ndarray], tuple[str, ...]]] = [
        (
            one_loop_war_sym,
            {
                "x": rng.integers(1, 7, size=6).astype(np.float64),
                "a": rng.integers(1, 10, size=6).astype(np.float64),
                "y": np.zeros(6, dtype=np.float64),
            },
            ("a", "y"),
        ),
        (
            one_loop_war_conc,
            {
                "x": np.arange(1.0, 7.0),
                "a": np.arange(6.0),
                "y": np.zeros(6, dtype=np.float64),
            },
            ("a", "y"),
        ),
        (
            one_loop_war_step2,
            {
                "x": np.arange(1.0, 8.0),
                "a": np.arange(10.0, 17.0),
                "y": np.zeros(7, dtype=np.float64),
            },
            ("a", "y"),
        ),
        (
            one_loop_waw_carried,
            {"x": np.arange(1.0, 7.0), "a": np.arange(7.0)},
            ("a",),
        ),
        (
            one_loop_raw_carried,
            {
                "x": np.arange(1.0, 7.0),
                "a": np.arange(1.0, 7.0),
                "y": np.zeros(6, dtype=np.float64),
            },
            ("a", "y"),
        ),
        (
            one_loop_bwd_war,
            {
                "x": np.arange(1.0, 7.0),
                "a": np.arange(10.0, 16.0),
                "y": np.zeros(6, dtype=np.float64),
            },
            ("a", "y"),
        ),
        (
            one_loop_indep_control,
            {
                "x": np.arange(1.0, 7.0),
                "a": np.zeros(6, dtype=np.float64),
                "y": np.zeros(6, dtype=np.float64),
            },
            ("a", "y"),
        ),
    ]

    # Scale metamorphic 1-loop & 2-loop dependence coverage with LOOPTY_FUZZ_SEEDS.
    for s_idx in range(_fuzz_seed_count() - 1):
        n_len = int(rng.integers(6, 9))
        shift = int(rng.choice([1, 2]))
        c_mul = float(rng.choice([2.0, 3.0, 5.0, 10.0]))
        fn1 = f"fuzz_1loop_dep_{s_idx}"
        src1 = (
            "@kernel\n"
            f"def {fn1}(x: Arr[Fin[{n_len}], Real], "
            f"a: Arr[Fin[{n_len}], Real], y: Arr[Fin[{n_len}], Real]):\n"
            "    for i in x.dom:\n"
            f"        a[i] = {c_mul} * x[i]\n"
            f"        if i + {shift} < x.dom.size:\n"
            f"            y[i] = a[i + {shift}]\n"
        )
        one_loop_cases.append(
            (
                _exec_kernel_source(src1, fn1),
                {
                    "x": rng.integers(1, 9, size=n_len).astype(np.float64),
                    "a": rng.integers(1, 15, size=n_len).astype(np.float64),
                    "y": np.zeros(n_len, dtype=np.float64),
                },
                ("a", "y"),
            )
        )

    failures: list[str] = []

    for idx_case, (kern, init_arrays, watch) in enumerate(one_loop_cases):
        ref = _run_reference_inputs(kern, init_arrays, watch)
        transforms: list[tuple[str, Any]] = [
            ("fission", lambda k=kern: Schedule(k).fission("i", 1)),
            ("tile_2", lambda k=kern: Schedule(k).tile(k.i, 2)),
        ]
        if idx_case in (0, 1, 6):
            transforms.append(
                (
                    "optimize_lir.fission",
                    lambda k=kern: Schedule(k).optimize_lir().fission("i", 1),
                )
            )
            transforms.append(
                ("optimize_lir", lambda k=kern: Schedule(k).optimize_lir())
            )
        for tname, make_sched in transforms:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fn = make_sched().compile(
                        openmp=False, opt_level=0, native=False
                    )
            except Exception:
                continue
            d = {k: v.copy() for k, v in init_arrays.items()}
            fn(**d)
            for wk in watch:
                if not np.array_equal(d[wk], ref[wk]):
                    failures.append(
                        f"{kern.__name__} [{tname}] silent wrong answer on {wk!r}: "
                        f"expected={ref[wk]!r}, got={d[wk]!r}"
                    )

    # --- 2-loop kernels (fuse before & after optimize_lir(), fuse shift) ---
    @kernel
    def two_loop_read_then_write_conc(
        x: Arr[Fin[6], Real], a: Arr[Fin[7], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            y[i] = a[i]
        for j in x.dom:
            a[j + 1] = 10.0 * x[j]

    @kernel
    def two_loop_write_twice_conc(x: Arr[Fin[6], Real], a: Arr[Fin[7], Real]):
        for i in x.dom:
            a[i] = x[i]
        for j in x.dom:
            a[j + 1] = 100.0 * x[j]

    @kernel
    def two_loop_write_then_read_fwd_conc(
        x: Arr[Fin[6], Real], a: Arr[Fin[7], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            a[i + 1] = 10.0 * x[i]
        for j in x.dom:
            y[j] = a[j]

    @kernel
    def two_loop_write_then_read_bwd_conc(
        x: Arr[Fin[6], Real], a: Arr[Fin[7], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            a[i] = 10.0 * x[i]
        for j in x.dom:
            y[j] = a[j + 1]

    @kernel
    def two_loop_war_same_idx_conc(
        x: Arr[Fin[6], Real], a: Arr[Fin[6], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            y[i] = a[i]
        for j in x.dom:
            a[j] = 10.0 * x[j]

    @kernel
    def two_loop_read_then_write_sym(
        x: Arr[Fin[n_sym], Real],
        a: Arr[Fin[n_sym], Real],
        y: Arr[Fin[n_sym], Real],
    ):
        for i in x.dom:
            y[i] = a[i]
        for j in x.dom:
            if j + 1 < x.dom.size:
                a[j + 1] = 10.0 * x[j]

    @kernel
    def two_loop_prod_cons_control(
        x: Arr[Fin[6], Real], a: Arr[Fin[6], Real], y: Arr[Fin[6], Real]
    ):
        for i in x.dom:
            a[i] = 2.0 * x[i]
        for j in x.dom:
            y[j] = a[j] + 1.0

    two_loop_cases: list[tuple[Any, dict[str, np.ndarray], tuple[str, ...]]] = [
        (
            two_loop_read_then_write_conc,
            {"x": np.arange(1.0, 7.0), "a": np.arange(7.0), "y": np.zeros(6)},
            ("a", "y"),
        ),
        (
            two_loop_write_twice_conc,
            {"x": np.arange(1.0, 7.0), "a": np.arange(7.0)},
            ("a",),
        ),
        (
            two_loop_write_then_read_fwd_conc,
            {"x": np.arange(1.0, 7.0), "a": np.arange(7.0), "y": np.zeros(6)},
            ("a", "y"),
        ),
        (
            two_loop_write_then_read_bwd_conc,
            {"x": np.arange(1.0, 7.0), "a": np.arange(7.0), "y": np.zeros(6)},
            ("a", "y"),
        ),
        (
            two_loop_war_same_idx_conc,
            {"x": np.arange(1.0, 7.0), "a": np.arange(6.0), "y": np.zeros(6)},
            ("a", "y"),
        ),
        (
            two_loop_read_then_write_sym,
            {"x": np.arange(1.0, 8.0), "a": np.arange(7.0), "y": np.zeros(7)},
            ("a", "y"),
        ),
        (
            two_loop_prod_cons_control,
            {"x": np.arange(1.0, 7.0), "a": np.zeros(6), "y": np.zeros(6)},
            ("a", "y"),
        ),
    ]

    # Scale 2-loop dependence kernels with LOOPTY_FUZZ_SEEDS.
    for s_idx in range(_fuzz_seed_count() - 1):
        n_len = int(rng.integers(6, 9))
        c_mul = float(rng.choice([4.0, 10.0, 50.0]))
        mode = s_idx % 2
        fn2 = f"fuzz_2loop_dep_{s_idx}"
        if mode == 0:
            src2 = (
                "@kernel\n"
                f"def {fn2}(x: Arr[Fin[{n_len}], Real], "
                f"a: Arr[Fin[{n_len + 1}], Real], y: Arr[Fin[{n_len}], Real]):\n"
                "    for i in x.dom:\n"
                "        y[i] = a[i]\n"
                "    for j in x.dom:\n"
                f"        a[j + 1] = {c_mul} * x[j]\n"
            )
            two_loop_cases.append(
                (
                    _exec_kernel_source(src2, fn2),
                    {
                        "x": rng.integers(1, 9, size=n_len).astype(np.float64),
                        "a": rng.integers(1, 15, size=n_len + 1).astype(np.float64),
                        "y": np.zeros(n_len, dtype=np.float64),
                    },
                    ("a", "y"),
                )
            )
        else:
            src2 = (
                "@kernel\n"
                f"def {fn2}(x: Arr[Fin[{n_len}], Real], "
                f"a: Arr[Fin[{n_len + 1}], Real]):\n"
                "    for i in x.dom:\n"
                "        a[i] = x[i]\n"
                "    for j in x.dom:\n"
                f"        a[j + 1] = {c_mul} * x[j]\n"
            )
            two_loop_cases.append(
                (
                    _exec_kernel_source(src2, fn2),
                    {
                        "x": rng.integers(1, 9, size=n_len).astype(np.float64),
                        "a": rng.integers(1, 15, size=n_len + 1).astype(np.float64),
                    },
                    ("a",),
                )
            )

    for idx_case, (kern, init_arrays, watch) in enumerate(two_loop_cases):
        ref = _run_reference_inputs(kern, init_arrays, watch)
        transforms = [
            ("fuse_poly", lambda k=kern: Schedule(k).fuse(k.i, k.j)),
            (
                "optimize_lir.fuse",
                lambda k=kern: Schedule(k).optimize_lir().fuse("i", "j"),
            ),
        ]
        if idx_case in (0, 1, 2, 3, 6):
            transforms.append(
                ("fuse_shift_p1", lambda k=kern: Schedule(k).fuse(k.i, k.j, shift=1))
            )
            transforms.append(
                ("fuse_shift_m1", lambda k=kern: Schedule(k).fuse(k.i, k.j, shift=-1))
            )
        for tname, make_sched in transforms:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fn = make_sched().compile(
                        openmp=False, opt_level=0, native=False
                    )
            except Exception:
                continue
            d = {k: v.copy() for k, v in init_arrays.items()}
            fn(**d)
            for wk in watch:
                if not np.array_equal(d[wk], ref[wk]):
                    failures.append(
                        f"{kern.__name__} [{tname}] silent wrong answer on {wk!r}: "
                        f"expected={ref[wk]!r}, got={d[wk]!r}"
                    )

    assert not failures, (
        "Metamorphic transform soundness failures:\n  " + "\n  ".join(failures)
    )


def test_fuzzer_metamorphic_distribute_mpi_index_and_size() -> None:
    """``distribute_mpi(axis=0, halo=0)`` must either refuse kernels that use
    ``i`` or ``dom.size`` as values/guards, OR produce identical results across
    ``ranks in (1, 2, 3)`` matching the untransformed reference (#1051)."""
    n, = dims("n")

    @kernel
    def mpi_by_index(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] * i

    @kernel
    def mpi_by_size_div(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] / y.dom.size

    @kernel
    def mpi_by_size_add(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] + y.dom.size

    @kernel
    def mpi_index_and_size(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] + (2.0 * i - y.dom.size)

    @kernel
    def mpi_guard_lower(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            if i >= 1:
                y[i] = 2.0 * x[i]
            else:
                y[i] = 0.0

    @kernel
    def mpi_guard_upper(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            if i + 1 < y.dom.size:
                y[i] = 3.0 * x[i]
            else:
                y[i] = 0.0

    @kernel
    def mpi_pure_control(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = 2.0 * x[i] + 1.0

    mpi_kernels: list[Any] = [
        mpi_by_index,
        mpi_by_size_div,
        mpi_by_size_add,
        mpi_index_and_size,
        mpi_guard_lower,
        mpi_guard_upper,
        mpi_pure_control,
    ]
    rng_mpi = np.random.default_rng(20260404)
    for s_idx in range(_fuzz_seed_count() - 1):
        c_val = float(rng_mpi.choice([1.0, 2.0, 3.0, -1.0]))
        fn_m = f"fuzz_mpi_expr_{s_idx}"
        expr = (
            f"{c_val} * x[i] + i"
            if s_idx % 2 == 0
            else f"{c_val} * x[i] + y.dom.size"
        )
        src_m = (
            "n, = dims('n')\n"
            "@kernel\n"
            f"def {fn_m}(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
            "    for i in y.dom:\n"
            f"        y[i] = {expr}\n"
        )
        mpi_kernels.append(_exec_kernel_source(src_m, fn_m))

    failures: list[str] = []
    for kern in mpi_kernels:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dist = Schedule(kern).distribute_mpi(
                    axis=0,
                    halo=0,
                    compile_kwargs={"openmp": False, "opt_level": 0, "native": False},
                )
        except Exception:
            if kern is mpi_pure_control:
                raise
            continue

        for size in (6, 8):
            x_in = np.arange(1.0, float(size) + 1.0)
            ref_y = np.zeros(size, dtype=np.float64)
            kern(x=x_in.copy(), y=ref_y)

            for ranks in (1, 2, 3):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out, _ = dist.run_global_loopback(
                        ranks,
                        inputs={"x": x_in.copy()},
                        outputs={"y": np.zeros(size, dtype=np.float64)},
                    )
                got_y = out["y"]
                if not np.allclose(got_y, ref_y, rtol=1e-13, atol=1e-13):
                    failures.append(
                        f"{kern.__name__} (n={size}, ranks={ranks}) silent wrong "
                        f"answer:\n  expected={ref_y!r}\n  got     ={got_y!r}"
                    )

    assert not failures, "distribute_mpi metamorphic failures:\n  " + "\n  ".join(
        failures
    )


# ===========================================================================
# SUITE 3: Readback Fault-Injection / Mutant Suite (verify_readback="strict")
# ===========================================================================


def _lir_mutate_empty_loop(
    stmts: tuple[lir.LIRStmt, ...],
) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for s in stmts:
        if isinstance(s, lir.LIRFor):
            s = replace(s, stop=s.start)
        elif hasattr(s, "body"):
            s = replace(s, body=_lir_mutate_empty_loop(s.body))
        elif hasattr(s, "then_body"):
            s = replace(
                s,
                then_body=_lir_mutate_empty_loop(s.then_body),
                else_body=_lir_mutate_empty_loop(s.else_body),
            )
        out.append(s)
    return tuple(out)


def _lir_mutate_empty_inner_loop(
    stmts: tuple[lir.LIRStmt, ...], *, depth: int = 0
) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for s in stmts:
        if isinstance(s, lir.LIRFor):
            if depth >= 1:
                s = replace(s, stop=s.start)
            else:
                s = replace(
                    s, body=_lir_mutate_empty_inner_loop(s.body, depth=depth + 1)
                )
        elif isinstance(s, lir.LIRIf):
            s = replace(
                s,
                then_body=_lir_mutate_empty_inner_loop(s.then_body, depth=depth),
                else_body=_lir_mutate_empty_inner_loop(s.else_body, depth=depth),
            )
        elif hasattr(s, "body"):
            s = replace(s, body=_lir_mutate_empty_inner_loop(s.body, depth=depth))
        out.append(s)
    return tuple(out)


def _lir_mutate_drop_store(
    stmts: tuple[lir.LIRStmt, ...],
) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for s in stmts:
        if isinstance(s, lir.LIRStore):
            continue
        if isinstance(s, lir.LIRFor):
            s = replace(s, body=_lir_mutate_drop_store(s.body))
        elif isinstance(s, lir.LIRIf):
            s = replace(
                s,
                then_body=_lir_mutate_drop_store(s.then_body),
                else_body=_lir_mutate_drop_store(s.else_body),
            )
        elif hasattr(s, "body"):
            s = replace(s, body=_lir_mutate_drop_store(s.body))
        out.append(s)
    return tuple(out)


def _lir_flip_float_add_expr(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRBinary):
        left = _lir_flip_float_add_expr(expr.left)
        right = _lir_flip_float_add_expr(expr.right)
        if expr.op == "+" and expr.dtype == lir.F64:
            return replace(expr, op="-", left=left, right=right)
        return replace(expr, left=left, right=right)
    if isinstance(expr, lir.LIRUnary):
        return replace(expr, operand=_lir_flip_float_add_expr(expr.operand))
    if isinstance(expr, lir.LIRCast):
        return replace(expr, expr=_lir_flip_float_add_expr(expr.expr))
    return expr


def _lir_mutate_flip_arith(
    stmts: tuple[lir.LIRStmt, ...],
) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for s in stmts:
        if isinstance(s, lir.LIRStore):
            s = replace(s, value=_lir_flip_float_add_expr(s.value))
        elif isinstance(s, lir.LIRLet):
            s = replace(s, value=_lir_flip_float_add_expr(s.value))
        elif isinstance(s, lir.LIRFor):
            s = replace(s, body=_lir_mutate_flip_arith(s.body))
        elif isinstance(s, lir.LIRIf):
            s = replace(
                s,
                then_body=_lir_mutate_flip_arith(s.then_body),
                else_body=_lir_mutate_flip_arith(s.else_body),
            )
        elif hasattr(s, "body"):
            s = replace(s, body=_lir_mutate_flip_arith(s.body))
        out.append(s)
    return tuple(out)


def _lir_swap_ij_expr(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRVar):
        if expr.name == "i":
            return replace(expr, name="j")
        if expr.name == "j":
            return replace(expr, name="i")
        return expr
    if isinstance(expr, lir.LIRBinary):
        return replace(
            expr,
            left=_lir_swap_ij_expr(expr.left),
            right=_lir_swap_ij_expr(expr.right),
        )
    if isinstance(expr, lir.LIRLoad):
        if expr.buffer == "A":
            return replace(
                expr,
                indices=tuple(_lir_swap_ij_expr(ix) for ix in expr.indices),
            )
        return expr
    if isinstance(expr, lir.LIRUnary):
        return replace(expr, operand=_lir_swap_ij_expr(expr.operand))
    if isinstance(expr, lir.LIRCast):
        return replace(expr, expr=_lir_swap_ij_expr(expr.expr))
    return expr


def _lir_mutate_swap_index(
    stmts: tuple[lir.LIRStmt, ...],
) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for s in stmts:
        if isinstance(s, lir.LIRStore):
            s = replace(s, value=_lir_swap_ij_expr(s.value))
        elif isinstance(s, lir.LIRLet):
            s = replace(s, value=_lir_swap_ij_expr(s.value))
        elif isinstance(s, lir.LIRFor):
            s = replace(s, body=_lir_mutate_swap_index(s.body))
        elif isinstance(s, lir.LIRIf):
            s = replace(
                s,
                then_body=_lir_mutate_swap_index(s.then_body),
                else_body=_lir_mutate_swap_index(s.else_body),
            )
        elif hasattr(s, "body"):
            s = replace(s, body=_lir_mutate_swap_index(s.body))
        out.append(s)
    return tuple(out)


def _loopy_c_mutate(c_src: str, mutant_kind: str) -> str:
    """Apply a deliberate lowering mutant directly to Loopy-generated C99."""
    if mutant_kind == "empty_loop":
        mutated = re.sub(
            r"(for\s*\([^;]+;\s*\w+\s*)(<=|<)([^;]+;)",
            r"\1< 0;",
            c_src,
            count=1,
        )
    elif mutant_kind == "empty_inner_loop":
        # Replace the second `for` loop bound (inner j loop) with `< 0;`.
        matches = list(
            re.finditer(r"(for\s*\([^;]+;\s*\w+\s*)(<=|<)([^;]+;)", c_src)
        )
        assert len(matches) >= 2, f"Expected >=2 loops in C99:\n{c_src}"
        m = matches[1]
        mutated = c_src[: m.start()] + m.group(1) + "< 0;" + c_src[m.end() :]
    elif mutant_kind == "dropped_assignment":
        mutated = re.sub(
            r"^(\s*)C\[[^\n;]+=\s*[^\n;]+;\s*$",
            r"\1{}",
            c_src,
            flags=re.M,
        )
    elif mutant_kind == "flipped_arith_op":
        mutated = re.sub(
            r"(A\[[^\]]+\]\s*)\+(\s*B\[[^\]]+\])",
            r"\1-\2",
            c_src,
            count=1,
        )
    elif mutant_kind == "swapped_index":

        def _swap_in_a(match: re.Match[str]) -> str:
            inner = match.group(1)
            swapped = re.sub(
                r"\b(i|j)\b",
                lambda m: "j" if m.group(1) == "i" else "i",
                inner,
            )
            return f"A[{swapped}]"

        mutated = re.sub(r"A\[([^\]]+)\]", _swap_in_a, c_src, count=1)
    else:
        raise ValueError(f"Unknown mutant kind: {mutant_kind!r}")

    assert mutated != c_src, (
        f"Mutant {mutant_kind!r} failed to modify generated C99:\n{c_src}"
    )
    return mutated


@pytest.mark.parametrize("backend", ["loopy", "lir"])
@pytest.mark.parametrize(
    "mutant_kind",
    [
        "empty_loop",
        "empty_inner_loop",
        "dropped_assignment",
        "flipped_arith_op",
        "swapped_index",
    ],
)
def test_readback_strict_catches_all_mutants(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    mutant_kind: str,
) -> None:
    """``verify_readback="strict"`` must catch 100% of lowering mutants on BOTH
    ``backend="loopy"`` and ``backend="lir"`` (catches #1058)."""
    n, m = dims("n m")

    @kernel
    def add_2d(
        A: Arr[Fin[n], Fin[m], Real],
        B: Arr[Fin[n], Fin[m], Real],
        C: Arr[Fin[n], Fin[m], Real],
    ):
        for i, j in C.dom:
            C[i, j] = A[i, j] + B[i, j]

    if backend == "lir":
        import loopty.backends.lir_target.compose as compose

        lir_mutators = {
            "empty_loop": _lir_mutate_empty_loop,
            "empty_inner_loop": _lir_mutate_empty_inner_loop,
            "dropped_assignment": _lir_mutate_drop_store,
            "flipped_arith_op": _lir_mutate_flip_arith,
            "swapped_index": _lir_mutate_swap_index,
        }
        mutator = lir_mutators[mutant_kind]
        real_lower = compose.lower_loopy_to_lir

        def _broken_lir_lower(*args: Any, **kwargs: Any) -> Any:
            res = real_lower(*args, **kwargs)
            mutated_body = mutator(res.body)
            assert mutated_body != res.body, (
                f"LIR mutant {mutant_kind!r} did not alter LIR body!"
            )
            return replace(res, body=mutated_body)

        monkeypatch.setattr(compose, "lower_loopy_to_lir", _broken_lir_lower)
    else:
        import loopy as lp

        real_gen = lp.generate_code_v2

        class _MutatedCodeResult:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def device_code(self) -> str:
                return _loopy_c_mutate(self._inner.device_code(), mutant_kind)

            def __getattr__(self, item: str) -> Any:
                return getattr(self._inner, item)

        def _broken_loopy_gen(*args: Any, **kwargs: Any) -> Any:
            return _MutatedCodeResult(real_gen(*args, **kwargs))

        monkeypatch.setattr(lp, "generate_code_v2", _broken_loopy_gen)

    # Mutant-off control: with verify_readback=False, the mutant MUST still
    # produce valid compilable code (proving it reaches verify_c_readback
    # rather than crashing earlier with AttributeError / fallback).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unverified_fn = Schedule(add_2d).compile(
            backend=backend,
            verify_readback=False,
            openmp=False,
            opt_level=0,
            native=False,
            cache=False,
        )
    assert callable(unverified_fn)

    # With verify_readback="strict", the readback checker MUST refuse the mutant
    # specifically with ValueError (never AttributeError or lowering fallback).
    with pytest.raises(
        ValueError,
        match=r"(?i)(refused|readback|mismatch|differs|not in the C|not accepted)",
    ):
        Schedule(add_2d).compile(
            backend=backend,
            verify_readback="strict",
            openmp=False,
            opt_level=0,
            native=False,
            cache=False,
        )


def test_readback_strict_accepts_unmutated_control_loopy_and_lir() -> None:
    """Control check: unmutated 2D add kernel passes ``verify_readback="strict"``
    on BOTH ``backend="loopy"`` and ``backend="lir"`` and matches reference."""
    n, m = dims("n m")

    @kernel
    def add_2d_ctrl(
        A: Arr[Fin[n], Fin[m], Real],
        B: Arr[Fin[n], Fin[m], Real],
        C: Arr[Fin[n], Fin[m], Real],
    ):
        for i, j in C.dom:
            C[i, j] = A[i, j] + B[i, j]

    A = np.arange(12.0).reshape(3, 4)
    B = np.arange(100.0, 112.0).reshape(3, 4)
    ref = A + B
    for backend in ("loopy", "lir"):
        fn = Schedule(add_2d_ctrl).compile(
            backend=backend,
            verify_readback="strict",
            openmp=False,
            cache=False,
        )
        assert "readback-checked" in fn.evidence
        C = np.zeros((3, 4), dtype=np.float64)
        fn(A=A, B=B, C=C)
        assert np.array_equal(C, ref)

    # Subtraction, unary negation, power, and C-keyword parameter controls must
    # all pass verify_readback="strict" across loopy, lir, optimize_lir, and aot.
    @kernel
    def sub_ctrl(x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] - z[i]

    @kernel
    def neg_ctrl(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = -x[i]

    @kernel
    def one_minus_ctrl(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = 1.0 - x[i]

    @kernel
    def sq_ctrl(x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] ** 2 + z[i]

    @kernel
    def kw_ctrl(
        double: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
    ):
        for i in y.dom:
            y[i] = double[i] - 2.0 * z[i]

    ctrl_kw: dict[str, Any] = {
        "verify_readback": "strict",
        "openmp": False,
        "opt_level": 0,
        "native": False,
        "cache": False,
    }
    for kern in (sub_ctrl, neg_ctrl, one_minus_ctrl, sq_ctrl, kw_ctrl):
        for build in (
            lambda s: s.compile(**ctrl_kw),
            lambda s: s.compile(backend="lir", **ctrl_kw),
            lambda s: s.optimize_lir().compile(**ctrl_kw),
        ):
            fn = build(Schedule(kern))
            assert "readback-checked" in fn.evidence


def test_bf16_flash_attention_rejects_mutated_bodies() -> None:
    """``compile_c_bf16_flash_attention`` must NEVER stamp ``body_verified=True``
    on non-equivalent attention bodies (catches #1056)."""
    nb, nh, n, d = dims("nb nh n d")
    F = np.float32

    @kernel
    def attn_canonical(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        scale: F,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                loopty_exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(loopty_exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    @kernel
    def attn_negated_sign(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        scale: F,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = -1 * scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                loopty_exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(loopty_exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    @kernel
    def attn_scaled_3x(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        scale: F,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = 3 * scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                loopty_exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(loopty_exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    @kernel
    def attn_squared_scores(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        scale: F,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = (
                scale
                * reduce_sum(
                    q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
                )
            ) * (
                scale
                * reduce_sum(
                    q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
                )
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                loopty_exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(loopty_exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    @kernel
    def attn_shifted_output(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        scale: F,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = 1.0 + 2.0 * (
                reduce_sum(
                    loopty_exp(s[b, h, i, j]) * v[b, h, j, e]
                    for j in s.dom[b, h, i]
                )
                / reduce_sum(loopty_exp(s[b, h, i, j]) for j in s.dom[b, h, i])
            )

    @kernel
    def attn_wrong_denom(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
        scale: F,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                loopty_exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / (
                2.0 * reduce_sum(loopty_exp(s[b, h, i, j]) for j in s.dom[b, h, i])
            )

    # Canonical control must succeed with body_verified=True and accurate output.
    f_ok = compile_c_bf16_flash_attention(
        schedule=Schedule(attn_canonical), openmp=False
    )
    assert f_ok.certificate.body_verified is True
    rng = np.random.default_rng(3)
    q, k, v = (
        decode_bf16_u16(
            encode_bf16_u16(rng.standard_normal((1, 2, 8, 16)).astype(F))
        )
        for _ in range(3)
    )
    scores = np.einsum("bhie,bhje->bhij", q, k) / np.sqrt(16.0)
    weights = np.exp(scores)
    want = np.einsum(
        "bhij,bhje->bhie", weights / weights.sum(-1, keepdims=True), v
    )
    got = f_ok(*(encode_bf16_u16(a) for a in (q, k, v)))
    assert float(np.abs(got - want).max()) < 2e-2

    # Every mutated kernel must be refused OR never claim body_verified=True.
    mutants = (
        attn_negated_sign,
        attn_scaled_3x,
        attn_squared_scores,
        attn_shifted_output,
        attn_wrong_denom,
    )
    failures: list[str] = []
    for mutant in mutants:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f_mut = compile_c_bf16_flash_attention(
                    schedule=Schedule(mutant), openmp=False
                )
        except Exception:
            continue
        if f_mut.certificate.body_verified:
            failures.append(
                f"{mutant.__name__} was accepted with body_verified=True!"
            )

    assert not failures, (
        "FlashAttention body verification failures:\n  " + "\n  ".join(failures)
    )


# ===========================================================================
# SUITE 4: No-Lean Evidence Honesty + Static AST "Lean-proved" Ratchet
# ===========================================================================


def test_no_lean_never_records_lean_proved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``shutil.which("lean") -> None`` and empty ``PATH``,
    ``compile(certify=True)`` must NEVER stamp ``"Lean-proved"`` into
    ``.evidence`` for 0-step or multi-step schedules, nor via an unverified
    ``DisjointWriteContract`` (catches #1059)."""
    n, = dims("n")

    @kernel
    def double_it(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i] = 2.0 * x[i]

    real_which = shutil.which
    real_cc = real_which("cc") or real_which("gcc") or real_which("clang")

    def _which_no_lean(cmd: str, *args: Any, **kwargs: Any) -> str | None:
        if cmd in ("lean", "lake") or str(cmd).endswith("/lean"):
            return None
        return real_which(cmd, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", _which_no_lean)

    # 1. 0-step schedules across loopy, lir, and optimize_lir()
    zero_step_calls = [
        (
            "loopy_0step",
            lambda: Schedule(double_it).compile(
                certify=True,
                backend="loopy",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            ),
        ),
        (
            "lir_0step",
            lambda: Schedule(double_it).compile(
                certify=True,
                backend="lir",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            ),
        ),
        (
            "optimize_lir_0step",
            lambda: Schedule(double_it)
            .optimize_lir()
            .compile(
                certify=True,
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            ),
        ),
    ]
    for label, call in zero_step_calls:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compiled = call()
        except Exception:
            continue
        ev = getattr(compiled, "evidence", ())
        assert "Lean-proved" not in ev, (
            f"{label} recorded 'Lean-proved' without Lean: evidence={ev!r}"
        )

    # 2. Multi-step schedule (split) must raise or never claim Lean-proved.
    for backend in ("loopy", "lir"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compiled = (
                    Schedule(double_it)
                    .split(double_it.i, 2)
                    .compile(
                        certify=True,
                        backend=backend,
                        openmp=False,
                        opt_level=0,
                        native=False,
                        cache=False,
                    )
                )
        except Exception:
            continue
        ev = getattr(compiled, "evidence", ())
        assert "Lean-proved" not in ev, (
            f"multi-step {backend} recorded 'Lean-proved' without Lean: {ev!r}"
        )

    # 3. Forged DisjointWriteContract(evidence="Lean-proved") without witness
    try:
        forged_contract = DisjointWriteContract(
            loop_var="i",
            buffers=("y",),
            statement="forged claim",
            evidence="Lean-proved",
        )
        compiled_forged = (
            Schedule(double_it)
            .optimize_lir()
            .parallelize_disjoint("i", contract=forged_contract)
            .compile(openmp=False, opt_level=0, native=False, cache=False)
        )
    except Exception:
        compiled_forged = None
    if compiled_forged is not None:
        ev = getattr(compiled_forged, "evidence", ())
        assert "Lean-proved" not in ev, (
            f"Witness-less DisjointWriteContract stamped 'Lean-proved': {ev!r}"
        )

    # 3b. on_region(..., lambda sub: sub, certify=True) with 0 region steps
    #     must also NEVER stamp 'Lean-proved' without Lean!
    @kernel(non_polyhedral=True)
    def double_it_np(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i] = 2.0 * x[i]

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s_reg = Schedule(double_it_np).on_region(
                "i:y", lambda sub: sub, certify=True, outline=True
            )
            f_reg = s_reg.compile(
                openmp=False, opt_level=0, native=False, cache=False
            )
    except Exception:
        f_reg = None
    if f_reg is not None:
        ev = getattr(f_reg, "evidence", ())
        assert "Lean-proved" not in ev, (
            f"on_region(0-step, certify=True) stamped 'Lean-proved' without Lean: "
            f"{ev!r}"
        )

    # 4. Empty PATH check (with explicit_cc so C compilation can still run)
    monkeypatch.setenv("PATH", "")
    cert_0 = Schedule(double_it).certify()
    assert cert_0.evidence.get("lean") != "Lean-proved", (
        f"0-step Schedule.certify() claimed Lean-proved under empty PATH: "
        f"{cert_0.evidence!r}"
    )
    if real_cc:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f_empty = Schedule(double_it).compile(
                    certify=True,
                    explicit_cc=real_cc,
                    openmp=False,
                    opt_level=0,
                    native=False,
                    cache=False,
                )
        except Exception:
            f_empty = None
        if f_empty is not None:
            ev = getattr(f_empty, "evidence", ())
            assert "Lean-proved" not in ev, (
                f"compile(certify=True) claimed 'Lean-proved' under empty PATH: "
                f"{ev!r}"
            )


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """Strip module/class/function docstrings in place from a freshly parsed AST."""
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    return tree


def _is_bare_certify_flag(test_node: ast.AST) -> bool:
    """Return True if ``test_node`` is a bare ``certify`` / ``eff_certify`` flag."""
    if isinstance(test_node, ast.Name):
        return test_node.id in ("certify", "eff_certify")
    return False


def _node_contains_lean_proved(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and child.value == "Lean-proved":
            return True
    return False


def test_ast_ratchet_lean_proved_stamping_only_in_verified_gate() -> None:
    """Static AST ratchet over ``src/loopty/``:

    1. Non-docstring ``"Lean-proved"`` string literals may ONLY appear in the
       explicitly authorized evidence/certification/preset/filter modules
       (zero scattered hardcoded ``"Lean-proved"`` strings in unrelated modules).
    2. No module anywhere in ``src/loopty/`` may stamp ``"Lean-proved"`` inside
       a bare ``if certify:`` / ``if eff_certify:`` branch without checking an
       actual verified certification verdict/step result.
    """
    src_root = Path(__file__).resolve().parents[1] / "src" / "loopty"
    assert src_root.is_dir(), f"Missing src/loopty root: {src_root}"

    authorized_relpaths = {
        "schedule/certificate/certify.py",
        "schedule/presets/registry.py",
        "backends/loopy_c_cache.py",
        "backends/c_cache.py",
        "backends/_stage_bundle_helpers.py",
        "backends/aot/prepare.py",
        "backends/aot/wheel.py",
        "ir/lir_schedule/compile.py",
        "ir/lir_schedule/schedule.py",
        "ir/lir_schedule/types.py",
    }

    unauthorized_hits: list[str] = []
    unguarded_stamps: list[str] = []

    for py_path in sorted(src_root.rglob("*.py")):
        rel = py_path.relative_to(src_root).as_posix()
        source = py_path.read_text(encoding="utf-8")
        if "Lean-proved" not in source:
            continue
        tree = _strip_docstrings(ast.parse(source, filename=str(py_path)))

        hits = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value == "Lean-proved"
        ]
        if hits and rel not in authorized_relpaths:
            unauthorized_hits.append(f"{rel}: lines {hits}")

        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _is_bare_certify_flag(node.test):
                for stmt in node.body:
                    if isinstance(
                        stmt, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)
                    ) and _node_contains_lean_proved(stmt):
                        unguarded_stamps.append(
                            f"{rel}:{stmt.lineno} stamps 'Lean-proved' directly "
                            f"under `if {ast.unparse(node.test)}:`"
                        )
            elif isinstance(node, ast.IfExp) and _is_bare_certify_flag(node.test):
                if _node_contains_lean_proved(node.body):
                    unguarded_stamps.append(
                        f"{rel}:{node.lineno} stamps 'Lean-proved' in ternary "
                        f"`... if {ast.unparse(node.test)} else ...`"
                    )

    assert not unauthorized_hits, (
        "Unauthorized hardcoded 'Lean-proved' literals outside authorized "
        "modules:\n  " + "\n  ".join(unauthorized_hits)
    )
    assert not unguarded_stamps, (
        "Unguarded 'Lean-proved' stamping under bare certify flag "
        "(bypassing verified Lean gate):\n  " + "\n  ".join(unguarded_stamps)
    )
