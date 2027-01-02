# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Full shipped library corpus ``verify_readback="strict"`` and integer/heap tests.

Covers:
1. Pure integer kernels (``x[i] + z[i]``, subtraction, scaling, products, 2D)
   under ``verify_readback="strict"`` across ``loopy``, ``lir``,
   ``optimize_lir()``, and ``aot_native`` (exact integer arithmetic has no
   floating-point FMA contraction).
2. Planted fault detection on integer kernels (``+`` vs ``-``, ``* 2`` vs ``* 3``,
   empty loop, swapped 2D indices) with mutant-off controls on both ``loopy``
   and ``lir``.
3. Overflow-checked heap-allocated local scratch buffers (``loopty_heap_alloc``)
   under ``verify_readback="strict"``, plus planted faults (tampered helper body,
   mismatched ``sizeof``, missing ``free`` leak).
4. Exact-output floating-point contraction enforcement (stripping
   ``FP_CONTRACT OFF`` on a float exact-output kernel remains refused).
5. Full 85-kernel shipped library corpus across Loopy direct ``read_back``,
   compiled ``backend="loopy"``, ``backend="lir"``, ``optimize_lir()``, and
   ``aot_native`` (via ``build_library`` + per-kernel ``compile("aot_native")``).
"""

from __future__ import annotations

import importlib
import re
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import loopty
import loopty.backends.lir_target.compose as compose
import loopty.ir.lir as lir
from loopty import Arr, Fin, Int, Real, Schedule, build_library, dims, kernel
from loopty.backends.aot import AOTLibrary, AOTVerificationError
from loopty.backends.c_cache import LIRCFallbackNeeded
from loopty.ir.kernel import Kernel
from loopty.verify.c_readback import (
    CReadbackMismatch,
    CReadbackParseError,
    parse_c99_kernel,
    verify_c_readback,
)
from loopty.verify.read_back import read_back

# ---------------------------------------------------------------------------
# Shipped Library Corpus Discovery (85+ top-level Kernel instances)
# ---------------------------------------------------------------------------

_LIBRARY_SUBPACKAGES: tuple[str, ...] = (
    "stdlib",
    "methods",
    "derive",
    "linalg",
    "special",
    "pipeline",
)

# Known direct Loopy `read_back` exclusions (9 of 85: 7 non-affine / non-C99
# helper constructs + 2 genuine int64 counter-range overflow refusals).
_LOOPY_READBACK_KNOWN_EXCLUDED: frozenset[str] = frozenset(
    {
        "_bit_reversal_permute_kernel",
        "_bitrev_load_complex_kernel",
        "_ewald_3d_coulomb_kernel",
        "_graf_2d_multipole_kernel",
        "_makhoul_dct2_kernel",
        "_makhoul_dst2_kernel",
        "_radix2_fft_kernel",
        "_radix2_stage_kernel",
        "_sobol_gray_recurrence_kernel",
    }
)

# Kernels that LIRTarget cannot lower yet (7 of 85: non-constant RightShift
# and unregistered `loopty_rint` / narrow-int index coercions).
_LIR_UNSUPPORTED_LOWERING: frozenset[str] = frozenset(
    {
        "_bit_reversal_permute_kernel",
        "_bitrev_load_complex_kernel",
        "_ewald_1d_gaussian_kernel",
        "_jacobi_theta3_modular_kernel",
        "_makhoul_dct2_kernel",
        "_makhoul_dst2_kernel",
        "_radix2_fft_kernel",
    }
)

# Genuine strict-readback refusals caught on LIR C99 (17 of 85):
# - 12 exact-output kernels missing `#pragma STDC FP_CONTRACT OFF` in LIR
# - 3 int-to-float rounding reorderings `(double)x + 1.0` vs `(double)(x + 1)`
# - 1 narrowed subscript / non-C99 helper (`_sobol_gray_recurrence_kernel`)
# - 1 non-affine fallback cast mismatch (`_radix2_stage_kernel`)
_LIR_STRICT_KNOWN_REFUSALS: frozenset[str] = frozenset(
    {
        "_branchless_bsearch_le_kernel",
        "_branchless_bsearch_lt_kernel",
        "_cyclic_reduction_tridiag_kernel",
        "_filon_clenshaw_curtis_kernel",
        "_graf_2d_multipole_kernel",
        "_levin_collocation_kernel",
        "_philox2x32_counter_kernel",
        "_radix2_stage_kernel",
        "_schulten_gordon_wigner3j_kernel",
        "_shewchuk_det2_kernel",
        "_shewchuk_det3_kernel",
        "_shewchuk_incircle_kernel",
        "_shewchuk_orient2d_kernel",
        "_shewchuk_orient3d_kernel",
        "_sobol_gray_recurrence_kernel",
        "_splitmix64_counter_kernel",
        "_woodbury_rank_k_kernel",
    }
)


# The 25 shipped library kernels without promoted temporary buffers on the
# Loopy target that compile directly via `Schedule.compile(backend="loopy",
# verify_readback="strict")`. Direct Loopy `read_back` verifies 76 / 85.
_LOOPY_DIRECT_COMPILE_KERNELS: frozenset[str] = frozenset(
    {
        "_barycentric_eval_kernel",
        "_bit_reversal_indices_kernel",
        "_bjorck_pereyra_dual_kernel",
        "_bjorck_pereyra_primal_kernel",
        "_bluestein_chirp_finish_kernel",
        "_bluestein_chirp_prep_kernel",
        "_cd_closed_form_kernel",
        "_complex_pointwise_mul_kernel",
        "_ewald_1d_gaussian_kernel",
        "_gamma_duplication_kernel",
        "_gamma_reflection_kernel",
        "_golub_welsch_quad_kernel",
        "_haar_lift_fwd",
        "_haar_lift_inv",
        "_hmm_forward_prob_kernel",
        "_jacobi_theta3_modular_kernel",
        "_montgomery_from_domain_kernel",
        "_montgomery_mul_kernel",
        "_montgomery_to_domain_kernel",
        "_shewchuk_insphere_kernel",
        "_singular_sub_custom_kernel",
        "_singular_sub_inv_sqrt_kernel",
        "_singular_sub_log_kernel",
        "_singular_sub_power_kernel",
        "_splitmix64_counter_kernel",
    }
)


_OPTIONAL_DEP_ROOTS: frozenset[str] = frozenset(
    {
        "cuda",
        "egglog",
        "jax",
        "ml_dtypes",
        "mpmath",
        "pyopencl",
        "scipy",
        "sympy",
        "torch",
        "wasmtime",
        "ziglang",
    }
)


def _discover_shipped_library_kernels() -> list[tuple[str, Kernel]]:
    """Discover all top-level shipped ``@kernel`` instances across ``loopty``."""
    root = Path(loopty.__file__).parent
    seen: set[int] = set()
    found: list[tuple[str, Kernel]] = []
    for sub in _LIBRARY_SUBPACKAGES:
        sub_dir = root / sub
        if not sub_dir.is_dir():
            continue
        for py_path in sorted(sub_dir.rglob("*.py")):
            if py_path.name.startswith("__"):
                continue
            rel = py_path.relative_to(root).with_suffix("")
            modname = "loopty." + ".".join(rel.parts)
            try:
                mod = importlib.import_module(modname)
            except ModuleNotFoundError as exc:
                missing_root = (exc.name or "").partition(".")[0]
                if missing_root in _OPTIONAL_DEP_ROOTS:
                    continue
                raise
            for attr, val in sorted(vars(mod).items()):
                if isinstance(val, Kernel) and id(val) not in seen:
                    seen.add(id(val))
                    found.append((f"{modname}.{attr}", val))
    return found


_SHIPPED_KERNELS: list[tuple[str, Kernel]] = _discover_shipped_library_kernels()
_LIR_STRICT_KERNELS: list[tuple[str, Kernel]] = [
    (fq, k)
    for fq, k in _SHIPPED_KERNELS
    if k.__name__ not in _LIR_UNSUPPORTED_LOWERING
    and k.__name__ not in _LIR_STRICT_KNOWN_REFUSALS
]

_FAST_STRICT_KW: dict[str, Any] = {
    "verify_readback": "strict",
    "openmp": False,
    "opt_level": 0,
    "native": False,
    "cache": False,
}


def _short_id(item: tuple[str, Kernel]) -> str:
    return item[0].rsplit(".", 1)[-1]


# ---------------------------------------------------------------------------
# 1. Integer-Kernel Strict C99 Readback + Planted Fault Controls
# ---------------------------------------------------------------------------


def test_integer_kernels_pass_strict_readback_all_backends(tmp_path: Path) -> None:
    """Pure integer kernels pass ``verify_readback='strict'`` across loopy,
    LIR, ``optimize_lir()``, and ``aot_native`` with bit-exact results."""
    n, m = dims("n m")

    @kernel
    def int_add(x: Arr[Fin[n], Int], z: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):
        for i in y.dom:
            y[i] = x[i] + z[i]

    @kernel
    def int_sub_scaled(
        x: Arr[Fin[n], Int], z: Arr[Fin[n], Int], y: Arr[Fin[n], Int]
    ):
        for i in y.dom:
            y[i] = 2 * x[i] - 3 * z[i]

    @kernel
    def int_mul_add(x: Arr[Fin[n], Int], z: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):
        for i in y.dom:
            y[i] = x[i] * z[i] + x[i]

    @kernel
    def int_add_2d(
        A: Arr[Fin[n], Fin[m], Int],
        B: Arr[Fin[n], Fin[m], Int],
        C: Arr[Fin[n], Fin[m], Int],
    ):
        for i, j in C.dom:
            C[i, j] = A[i, j] + B[i, j]

    x_1d = np.array([3, -7, 11, 0, 42, -19], dtype=np.int64)
    z_1d = np.array([5, 2, -4, 9, -8, 13], dtype=np.int64)
    A_2d = np.arange(1, 13, dtype=np.int64).reshape(3, 4)
    B_2d = np.arange(100, 112, dtype=np.int64).reshape(3, 4)

    cases: list[tuple[Kernel, dict[str, np.ndarray], str]] = [
        (int_add, {"x": x_1d, "z": z_1d}, "y"),
        (int_sub_scaled, {"x": x_1d, "z": z_1d}, "y"),
        (int_mul_add, {"x": x_1d, "z": z_1d}, "y"),
        (int_add_2d, {"A": A_2d, "B": B_2d}, "C"),
    ]

    for kern, inputs, out_name in cases:
        first_in = next(iter(inputs.values()))
        want = np.zeros_like(first_in)
        kern(**{k: v.copy() for k, v in inputs.items()}, **{out_name: want})

        builders = (
            ("loopy", lambda s: s.compile(backend="loopy", **_FAST_STRICT_KW)),
            ("lir", lambda s: s.compile(backend="lir", **_FAST_STRICT_KW)),
            ("optimize_lir", lambda s: s.optimize_lir().compile(**_FAST_STRICT_KW)),
        )
        for label, build in builders:
            fn = build(Schedule(kern))
            assert "readback-checked" in fn.evidence, (
                f"{kern.__name__} via {label} missing readback-checked evidence"
            )
            got = np.zeros_like(want)
            fn(**{k: v.copy() for k, v in inputs.items()}, **{out_name: got})
            assert np.array_equal(got, want), (
                f"Integer mismatch for {kern.__name__} via {label}: "
                f"want={want!r}, got={got!r}"
            )

        # Also check aot_native with strict readback and fresh AOTLibrary.load().
        art = Schedule(kern).compile(
            "aot_native",
            verify_readback="strict",
            openmp=False,
            opt_level=0,
            native=False,
        )
        assert art.shared_lib_path is not None
        lib = AOTLibrary.load(art.shared_lib_path, verify_sha256=True)
        aot_fn = getattr(lib, kern.__name__)
        got_aot = np.zeros_like(want)
        aot_fn(**{k: v.copy() for k, v in inputs.items()}, **{out_name: got_aot})
        assert np.array_equal(got_aot, want)


def _lir_map_exprs(stmts: tuple[lir.LIRStmt, ...], fn: Any) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for st in stmts:
        if isinstance(st, lir.LIRStore):
            st = replace(st, value=fn(st.value))
        elif isinstance(st, lir.LIRFor):
            st = replace(st, body=_lir_map_exprs(st.body, fn))
        elif isinstance(st, lir.LIRIf):
            st = replace(
                st,
                then_body=_lir_map_exprs(st.then_body, fn),
                else_body=_lir_map_exprs(st.else_body, fn),
            )
        out.append(st)
    return tuple(out)


def _lir_int_flip_add(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRBinary):
        left = _lir_int_flip_add(expr.left)
        right = _lir_int_flip_add(expr.right)
        if expr.op == "+":
            return replace(expr, op="-", left=left, right=right)
        return replace(expr, left=left, right=right)
    return expr


def _lir_int_mul_2_to_3(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRConst) and expr.value == 2:
        return replace(expr, value=3)
    if isinstance(expr, lir.LIRBinary):
        return replace(
            expr,
            left=_lir_int_mul_2_to_3(expr.left),
            right=_lir_int_mul_2_to_3(expr.right),
        )
    return expr


def _lir_int_empty_loop(stmts: tuple[lir.LIRStmt, ...]) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for st in stmts:
        if isinstance(st, lir.LIRFor):
            st = replace(st, stop=st.start)
        elif isinstance(st, lir.LIRIf):
            st = replace(
                st,
                then_body=_lir_int_empty_loop(st.then_body),
                else_body=_lir_int_empty_loop(st.else_body),
            )
        out.append(st)
    return tuple(out)


def _lir_int_swap_ij(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRVar):
        if expr.name == "i":
            return replace(expr, name="j")
        if expr.name == "j":
            return replace(expr, name="i")
        return expr
    if isinstance(expr, lir.LIRLoad):
        if expr.buffer == "A":
            return replace(
                expr, indices=tuple(_lir_int_swap_ij(ix) for ix in expr.indices)
            )
        return expr
    if isinstance(expr, lir.LIRBinary):
        return replace(
            expr,
            left=_lir_int_swap_ij(expr.left),
            right=_lir_int_swap_ij(expr.right),
        )
    return expr


@pytest.mark.parametrize("backend", ["loopy", "lir"])
@pytest.mark.parametrize(
    "fault",
    ["add_to_sub", "mul_2_to_3", "empty_loop", "swap_index"],
)
def test_integer_kernel_planted_faults_100pct_caught_with_mutant_off_control(
    monkeypatch: pytest.MonkeyPatch, backend: str, fault: str
) -> None:
    """Strict readback on integer kernels MUST catch 100% of planted faults
    (``+`` vs ``-``, ``* 2`` vs ``* 3``, empty loop, swapped index), verified
    with mutant-off controls on both ``loopy`` and ``lir``."""
    n, m = dims("n m")

    @kernel
    def int_scaled_add(
        A: Arr[Fin[n], Fin[m], Int],
        B: Arr[Fin[n], Fin[m], Int],
        C: Arr[Fin[n], Fin[m], Int],
    ):
        for i, j in C.dom:
            C[i, j] = 2 * A[i, j] + B[i, j]

    if backend == "lir":
        real_lower = compose.lower_loopy_to_lir
        mutators = {
            "add_to_sub": lambda b: _lir_map_exprs(b, _lir_int_flip_add),
            "mul_2_to_3": lambda b: _lir_map_exprs(b, _lir_int_mul_2_to_3),
            "empty_loop": _lir_int_empty_loop,
            "swap_index": lambda b: _lir_map_exprs(b, _lir_int_swap_ij),
        }
        mutator = mutators[fault]

        def _broken_lower(*args: Any, **kwargs: Any) -> Any:
            res = real_lower(*args, **kwargs)
            mutated = mutator(res.body)
            assert mutated != res.body, f"LIR int mutant {fault!r} was a no-op"
            return replace(res, body=mutated)

        monkeypatch.setattr(compose, "lower_loopy_to_lir", _broken_lower)
    else:
        import loopy as lp

        real_gen = lp.generate_code_v2

        def _mutate_loopy_c(c_src: str) -> str:
            if fault == "add_to_sub":
                mut = re.sub(r"(\+\s*B\[)", "- B[", c_src, count=1)
            elif fault == "mul_2_to_3":
                mut = re.sub(r"\b2\s*\*\s*(A\[)", r"3 * \1", c_src, count=1)
                if mut == c_src:
                    mut = re.sub(r"2LL\s*\*\s*(A\[)", r"3LL * \1", c_src, count=1)
            elif fault == "empty_loop":
                mut = re.sub(
                    r"(for\s*\([^;]+;\s*\w+\s*)(<=|<)([^;]+;)",
                    r"\1< 0;",
                    c_src,
                    count=1,
                )
            elif fault == "swap_index":
                mut = re.sub(
                    r"A\[([^\]]+)\]",
                    lambda mt: "A["
                    + re.sub(
                        r"\b(i|j)\b",
                        lambda v: "j" if v.group(1) == "i" else "i",
                        mt.group(1),
                    )
                    + "]",
                    c_src,
                    count=1,
                )
            else:
                raise AssertionError(fault)
            assert mut != c_src, f"Loopy int mutant {fault!r} was a no-op:\n{c_src}"
            return mut

        class _MutRes:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def device_code(self) -> str:
                return _mutate_loopy_c(self._inner.device_code())

            def __getattr__(self, item: str) -> Any:
                return getattr(self._inner, item)

        monkeypatch.setattr(
            lp, "generate_code_v2", lambda *a, **kw: _MutRes(real_gen(*a, **kw))
        )

    # Mutant-off control: verifies mutant compiles cleanly when readback is off.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unverified = Schedule(int_scaled_add).compile(
            backend=backend,
            verify_readback=False,
            openmp=False,
            opt_level=0,
            native=False,
            cache=False,
        )
    assert callable(unverified)

    # Strict readback MUST refuse every planted fault with ValueError.
    with pytest.raises(
        ValueError,
        match=r"(?i)(refused|readback|mismatch|differs|not accepted)",
    ):
        Schedule(int_scaled_add).compile(backend=backend, **_FAST_STRICT_KW)


# ---------------------------------------------------------------------------
# 2. Heap-Allocated Local Scratch Buffers + Exact-FP Contraction Enforcement
# ---------------------------------------------------------------------------


def test_heap_alloc_local_buffer_strict_readback_and_planted_faults() -> None:
    """Dynamic heap-allocated local scratch buffers pass ``verify_readback='strict'``,
    while tampered helpers, wrong ``sizeof``, and missing ``free`` are refused."""
    n, = dims("n")

    @kernel
    def dyn_scratch(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        tmp: Arr[Fin[n], Real]
        for i in x.dom:
            tmp[i] = 2.0 * x[i] + 1.0
        for i in y.dom:
            y[i] = tmp[i] - x[i]

    fn = Schedule(dyn_scratch).compile(backend="lir", **_FAST_STRICT_KW)
    assert "readback-checked" in fn.evidence
    x = np.arange(1.0, 9.0, dtype=np.float64)
    y = np.zeros_like(x)
    fn(x=x, y=y)
    np.testing.assert_allclose(y, x + 1.0)

    # Emit LIR C directly and verify planted faults on heap-alloc helpers/calls.
    lk = lir.lower_term_to_lir(dyn_scratch.term)
    good_c = lir.emit_c(lk)
    assert "loopty_heap_alloc" in good_c
    good_rep = verify_c_readback(lk, code=good_c, schedule=Schedule(dyn_scratch))
    assert good_rep.accepted, good_rep.reason

    # Fault 1: tampered helper body (remove overflow abort).
    tampered_helper = good_c.replace("abort();", "return 0;", 1)
    assert tampered_helper != good_c
    with pytest.raises(CReadbackMismatch, match="helper_tampered"):
        parse_c99_kernel(tampered_helper)

    # Fault 2: wrong sizeof(float) for double * buffer.
    wrong_sizeof = good_c.replace("sizeof(double)", "sizeof(float)", 1)
    assert wrong_sizeof != good_c
    with pytest.raises(CReadbackMismatch, match="type mismatch"):
        parse_c99_kernel(wrong_sizeof)

    # Fault 3: missing free(tmp); leak.
    leaked_c = good_c.replace("free(tmp);", "", 1)
    assert leaked_c != good_c
    with pytest.raises(CReadbackMismatch, match="never freed"):
        parse_c99_kernel(leaked_c)

    # Fault 4: arbitrary free(x); on parameter buffer.
    bad_free = good_c.replace("free(tmp);", "free(tmp);\n    free(x);", 1)
    with pytest.raises(CReadbackParseError, match="free"):
        parse_c99_kernel(bad_free)


def test_exact_float_kernel_without_fp_contract_off_still_refused() -> None:
    """Allowing integer kernels without ``FP_CONTRACT OFF`` must NEVER relax
    floating-point contraction enforcement on exact-output float kernels."""
    from loopty.derive.predicates.eft import _shewchuk_det2_kernel

    with pytest.raises(ValueError, match="rounded once"):
        Schedule(_shewchuk_det2_kernel).compile(backend="lir", **_FAST_STRICT_KW)


# ---------------------------------------------------------------------------
# 3. Full 85-Kernel Shipped Library Corpus Strict Readback Suite
# ---------------------------------------------------------------------------


def test_shipped_library_corpus_size_ratchet() -> None:
    """Corpus discovery finds at least 85 shipped top-level ``@kernel``s."""
    assert len(_SHIPPED_KERNELS) >= 85, (
        f"Expected >= 85 shipped library kernels, discovered {len(_SHIPPED_KERNELS)}"
    )
    assert len(_LIR_STRICT_KERNELS) >= 61, (
        f"Expected >= 61 LIR strict-readback library kernels, "
        f"found {len(_LIR_STRICT_KERNELS)}"
    )


@pytest.mark.parametrize(
    "item",
    [
        item
        for item in _SHIPPED_KERNELS
        if item[1].__name__ not in _LOOPY_READBACK_KNOWN_EXCLUDED
    ],
    ids=_short_id,
)
def test_library_corpus_loopy_read_back_accepted(item: tuple[str, Kernel]) -> None:
    """Every non-excluded shipped library kernel (76 / 85) passes Loopy C99
    strict ``read_back``."""
    fq_name, kern = item
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rb = read_back(Schedule(kern))
    assert rb.accepted, (
        f"Loopy read_back failed on {fq_name}: {rb.verdict}: {rb.reason}"
    )


@pytest.mark.parametrize(
    "item",
    [
        item
        for item in _SHIPPED_KERNELS
        if item[1].__name__ in _LOOPY_DIRECT_COMPILE_KERNELS
        and item[1].__name__ not in _LOOPY_READBACK_KNOWN_EXCLUDED
    ],
    ids=_short_id,
)
def test_library_corpus_loopy_compile_strict(
    item: tuple[str, Kernel],
) -> None:
    """Every Loopy-direct-compilable shipped library kernel (25 / 85) passes
    ``Schedule.compile(backend='loopy', verify_readback='strict')``."""
    fq_name, kern = item
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn = Schedule(kern).compile(backend="loopy", **_FAST_STRICT_KW)
    assert "readback-checked" in fn.evidence, (
        f"Loopy strict compile missing readback-checked on {fq_name}: {fn.evidence!r}"
    )


@pytest.mark.parametrize("item", _LIR_STRICT_KERNELS, ids=_short_id)
def test_library_corpus_lir_and_optimize_lir_strict_readback(
    item: tuple[str, Kernel],
) -> None:
    """All 57 LIR-verified shipped library kernels pass ``verify_readback='strict'``
    on BOTH ``backend='lir'`` and ``optimize_lir().compile()``."""
    fq_name, kern = item
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn_lir = Schedule(kern).compile(backend="lir", **_FAST_STRICT_KW)
        fn_opt = Schedule(kern).optimize_lir().compile(**_FAST_STRICT_KW)
    assert "readback-checked" in fn_lir.evidence, (
        f"{fq_name} (lir): {fn_lir.evidence!r}"
    )
    assert "readback-checked" in fn_opt.evidence, (
        f"{fq_name} (optimize_lir): {fn_opt.evidence!r}"
    )


_AOT_CHUNKS = 8


@pytest.mark.parametrize("chunk_idx", range(_AOT_CHUNKS))
def test_library_corpus_aot_native_strict_readback_all_57(
    tmp_path: Path, chunk_idx: int
) -> None:
    """All 57 LIR-verified shipped library kernels pass ``aot_native`` strict
    readback (sharded into 4 parallel ``build_library`` chunks for fast CI)."""
    chunk = _LIR_STRICT_KERNELS[chunk_idx::_AOT_CHUNKS]
    assert chunk
    schedules = [Schedule(kern) for _fq, kern in chunk]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        art = build_library(
            schedules,
            output_dir=tmp_path / f"lib_corpus_chunk_{chunk_idx}",
            name=f"loopty_corpus_strict_c{chunk_idx}",
            verify_readback="strict",
            openmp=False,
            opt_level=0,
        )
    assert art.shared_lib_path is not None and art.shared_lib_path.is_file()
    assert len(art.manifest.kernels) == len(chunk)
    lib = AOTLibrary.load(art.shared_lib_path, verify_sha256=True)
    assert len(lib.kernel_names) == len(chunk)


def test_library_corpus_aot_native_single_kernel_spot_checks() -> None:
    """Individual ``Schedule.compile('aot_native', verify_readback='strict')``
    passes across integer, dynamic-heap-alloc, 2D, and reduction library kernels."""
    spot_names = {
        "_cdf53_int_lift_fwd",
        "_verlet_harmonic_fsal_kernel",
        "_householder_reflector_kernel",
        "_lbfgs_two_loop_kernel",
    }
    spot_kernels = [
        (fq, k) for fq, k in _LIR_STRICT_KERNELS if k.__name__ in spot_names
    ]
    assert len(spot_kernels) == len(spot_names)
    for fq, kern in spot_kernels:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            single = Schedule(kern).compile(
                "aot_native",
                verify_readback="strict",
                openmp=False,
                opt_level=0,
                native=False,
            )
        assert single.shared_lib_path is not None, f"aot_native failed for {fq}"


@pytest.mark.parametrize(
    "item",
    [
        item
        for item in _SHIPPED_KERNELS
        if item[1].__name__ in _LIR_UNSUPPORTED_LOWERING
        or item[1].__name__ in _LIR_STRICT_KNOWN_REFUSALS
    ],
    ids=_short_id,
)
def test_library_corpus_known_lir_refusals_raise_typed_errors_never_crash(
    item: tuple[str, Kernel],
) -> None:
    """Known LIR-refused / unsupported library kernels raise clean typed
    exceptions (never ``RecursionError`` or ``AttributeError``)."""
    _fq, kern = item
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kern.__name__ in _LIR_UNSUPPORTED_LOWERING:
            with pytest.raises((LIRCFallbackNeeded, NotImplementedError, ValueError)):
                Schedule(kern).compile(backend="lir", **_FAST_STRICT_KW)
        else:
            with pytest.raises((ValueError, AOTVerificationError)):
                Schedule(kern).compile(backend="lir", **_FAST_STRICT_KW)
