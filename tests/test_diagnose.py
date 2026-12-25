"""Tests for loopty.diagnose: cast safety, backend bisector, and perf advisor."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest

import loopty
import loopty.diagnose as diagnose
from loopty import (
    Arr,
    Distinct,
    Fin,
    Nat,
    Real,
    Schedule,
    decided_facts,
    dims,
    kernel,
    local,
    reduce_sum,
    scratch,
)
from loopty.diagnose import (
    BackendDiagnosis,
    CastFinding,
    PerfAdvice,
    advise_schedule,
    check_cast_safety,
    diagnose_backend_miscompile,
    format_report,
)
from loopty.math import cast, cos, sin

n, m, n_modes = dims("n m n_modes")


# {{{ 1. Static Unsigned-Cast & Signedness Safety Audit


def test_cast_safety_catches_negative_2m_minus_1_at_m0() -> None:
    """Reproduces the OpenCL `convert_ulong(2*m - 1)` bug at `m = 0`."""

    @kernel
    def unsafe_harmonics(out: Arr[Fin[n], Real]) -> None:
        for k in Fin[n]:
            out[k] = cast(2 * k - 1, np.uint64)

    findings = check_cast_safety(unsafe_harmonics)
    assert len(findings) == 1
    f = findings[0]
    assert isinstance(f, CastFinding)
    assert f.status == "POTENTIAL_NEGATIVE"
    assert f.target_dtype == "uint64"
    assert f.witness is not None
    assert f.witness["k"] == 0
    assert f.witness_value == -1
    assert "k >= 1" in f.recommendation
    assert "float64" in f.recommendation
    rendered = findings.format_report()
    assert "POTENTIAL_NEGATIVE" in rendered
    assert "k=0" in rendered


def test_cast_safety_catches_float_affine_negative_cast() -> None:
    """Floating-point affine `2.0 * k - 1.0` cast to uint64 is also caught."""

    @kernel
    def unsafe_float_cast(out: Arr[Fin[n], Real]) -> None:
        for k in Fin[n]:
            out[k] = cast(2.0 * k - 1.0, np.uint64)

    findings = check_cast_safety(Schedule(unsafe_float_cast, target="c"))
    assert len(findings) == 1
    assert findings[0].status == "POTENTIAL_NEGATIVE"
    assert findings[0].witness is not None
    assert findings[0].witness["k"] == 0
    assert findings[0].witness_value == -1


def test_cast_safety_proves_guarded_2m_minus_1_safe() -> None:
    """With `k >= 1`, ISL statically proves `2*k - 1 >= 1 >= 0` -> SAFE."""

    @kernel
    def safe_harmonics(out: Arr[Fin[n], Real]) -> None:
        for k in Fin[n]:
            if k >= 1:
                out[k] = cast(2 * k - 1, np.uint64)

    findings = check_cast_safety(safe_harmonics)
    assert len(findings) == 1
    assert findings[0].status == "SAFE"
    assert findings[0].witness is None
    assert findings[0].target_dtype == "uint64"
    # Filtering out SAFE leaves an empty list
    assert check_cast_safety(safe_harmonics, include_safe=False) == []


def test_cast_safety_proves_nonneg_affine_and_ternary_safe() -> None:
    """`2*k + 1` and guarded conditional expressions are proven SAFE."""

    @kernel
    def safe_casts(out: Arr[Fin[n], Real]) -> None:
        for k in Fin[n]:
            a = cast(2 * k + 1, np.uint32)
            b = cast(2 * k - 1, np.uint64) if k >= 1 else np.uint64(0)
            out[k] = a + b

    findings = check_cast_safety(safe_casts)
    assert len(findings) >= 2
    assert any(f.expr == "2 * k - 1" and f.status == "SAFE" for f in findings)
    assert all(f.status == "SAFE" for f in findings)


def test_cast_safety_flags_uint32_and_nat_subtractions() -> None:
    """Catches both unguarded `uint32` casts and unconstrained `Nat` subtractions."""

    @kernel
    def unsafe_u32(out: Arr[Fin[n], np.uint32]) -> None:
        for k in Fin[n]:
            out[k] = cast(k - 2, np.uint32)

    f_u32 = check_cast_safety(unsafe_u32)
    assert len(f_u32) == 1
    assert f_u32[0].status == "POTENTIAL_NEGATIVE"
    assert f_u32[0].target_dtype == "uint32"
    assert f_u32[0].witness is not None and f_u32[0].witness["k"] == 0
    assert f_u32[0].witness_value == -2

    @kernel
    def unsafe_nat_sub(
        a: Arr[Fin[n], Nat], b: Arr[Fin[n], Nat], out: Arr[Fin[n], Nat]
    ) -> None:
        for i in Fin[n]:
            out[i] = a[i] - b[i]

    f_nat = check_cast_safety(unsafe_nat_sub)
    assert any(
        f.kind == "unsigned_subtraction" and f.status == "POTENTIAL_NEGATIVE"
        for f in f_nat
    )

    @kernel
    def safe_nat_sub(
        a: Arr[Fin[n], Nat], b: Arr[Fin[n], Nat], out: Arr[Fin[n], Nat]
    ) -> None:
        for i in Fin[n]:
            if a[i] >= b[i]:
                out[i] = a[i] - b[i]

    f_nat_safe = check_cast_safety(safe_nat_sub)
    assert f_nat_safe
    assert all(f.status == "SAFE" for f in f_nat_safe)


def test_cast_safety_unproven_signed_data_and_safe_signed_casts() -> None:
    """Arbitrary signed data cast to uint64 is UNPROVEN; float64 cast is ignored."""

    @kernel
    def unproven_cast(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = cast(x[i], np.uint64)

    findings = check_cast_safety(unproven_cast)
    assert len(findings) == 1
    assert findings[0].status == "UNPROVEN"

    @kernel
    def safe_square_cast(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = cast(x[i] * x[i], np.uint64)

    sq_findings = check_cast_safety(safe_square_cast)
    assert len(sq_findings) == 1
    assert sq_findings[0].status == "SAFE"

    @kernel
    def signed_float_cast(out: Arr[Fin[n], Real]) -> None:
        for k in Fin[n]:
            out[k] = cast(2 * k - 1, np.float64)

    assert check_cast_safety(signed_float_cast) == []


def test_cast_safety_implicit_unsigned_store() -> None:
    """Implicit store of `2*k - 1` into a `uint64` array is flagged."""

    @kernel
    def implicit_u64_store(out: Arr[Fin[n], np.uint64]) -> None:
        for k in Fin[n]:
            out[k] = 2 * k - 1

    findings = check_cast_safety(implicit_u64_store)
    assert len(findings) == 1
    assert findings[0].status == "POTENTIAL_NEGATIVE"
    assert findings[0].kind == "unsigned_store"
    assert findings[0].witness is not None and findings[0].witness["k"] == 0


# }}}


# {{{ 2. Differential Compiler-Bug & Hang Bisector


def _make_axpy_kernel() -> Any:
    @kernel
    def axpy(
        a: np.float64,
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[n], np.float64],
        out: Arr[Fin[n], np.float64],
    ) -> None:
        for i in Fin[n]:
            out[i] = a * x[i] + y[i]

    return axpy


def test_diagnose_backend_all_match_real_c_subprocesses() -> None:
    """Real end-to-end differential check across python_ref, c_O0, c_O3, opencl."""
    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")
    rng = np.random.default_rng(42)
    x = rng.standard_normal(32)
    y = rng.standard_normal(32)
    inputs = {"a": 2.5, "x": x, "y": y, "out": np.zeros(32, dtype=np.float64)}

    diag = diagnose_backend_miscompile(sched, inputs, timeout_s=30.0)
    assert isinstance(diag, BackendDiagnosis)
    assert diag.classification == "ALL_MATCH"
    by_name = {r.backend: r for r in diag.runs}
    assert by_name["python_ref"].status == "OK"
    assert by_name["c_O0"].status == "OK"
    assert by_name["c_O3"].status == "OK"
    assert by_name["opencl_O0"].status in ("OK", "SKIPPED")
    assert by_name["opencl_default"].status in ("OK", "SKIPPED")
    report = diag.format_report()
    assert "ALL_MATCH" in report
    assert "python_ref" in report


def test_diagnose_backend_classifies_optimizer_miscompile() -> None:
    """Simulates OpenCL PTX SROA & C -O3 miscompiles avoided at O0."""
    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")
    x = np.arange(8, dtype=np.float64)
    y = np.ones(8, dtype=np.float64)
    inputs = {"a": 2.0, "x": x, "y": y, "out": np.zeros(8, dtype=np.float64)}
    truth = 2.0 * x + y

    def _corrupt(_s: Any, _inp: Any) -> dict[str, np.ndarray]:
        bad = truth.copy()
        bad[3] = 0.0
        return {"out": bad}

    diag = diagnose_backend_miscompile(
        sched,
        inputs,
        backends=("python_ref", "opencl_O0", "opencl_default"),
        runners={
            "opencl_O0": lambda _s, _inp: {"out": truth.copy()},
            "opencl_default": _corrupt,
        },
    )
    assert diag.classification == "OPTIMIZER_MISCOMPILE"
    assert diag.failing_backend == "opencl_default"
    assert diag.first_failing_output == "out"
    assert diag.first_failing_index == (3,)
    assert diag.max_abs_err == pytest.approx(7.0)
    assert "-cl-opt-disable" in diag.workaround
    assert "OPTIMIZER_MISCOMPILE" in format_report(diag)

    diag_c = diagnose_backend_miscompile(
        sched,
        inputs,
        backends=("python_ref", "c_O0", "c_O3"),
        runners={
            "c_O0": lambda _s, _inp: {"out": truth.copy()},
            "c_O3": _corrupt,
        },
    )
    assert diag_c.classification == "OPTIMIZER_MISCOMPILE"
    assert diag_c.failing_backend == "c_O3"
    assert "-O1" in diag_c.workaround


def test_diagnose_backend_classifies_codegen_bug_with_cast_audit() -> None:
    """Both O0 and default OpenCL diverge (e.g. UB unsigned cast clamping to 0)."""

    @kernel
    def cast_kernel(out: Arr[Fin[n], Real]) -> None:
        for k in Fin[n]:
            out[k] = cast(2 * k - 1, np.uint64)

    sched = Schedule(cast_kernel, target="c")
    inputs = {"out": np.zeros(4, dtype=np.float64)}
    ref = np.array([1.8446744073709552e19, 1.0, 3.0, 5.0], dtype=np.float64)

    def _clamped_opencl(_s: Any, _inp: Any) -> dict[str, np.ndarray]:
        clamped = ref.copy()
        clamped[0] = 0.0
        return {"out": clamped}

    diag = diagnose_backend_miscompile(
        sched,
        inputs,
        backends=("python_ref", "opencl_O0", "opencl_default"),
        runners={
            "python_ref": lambda _s, _inp: {"out": ref.copy()},
            "opencl_O0": _clamped_opencl,
            "opencl_default": _clamped_opencl,
        },
    )
    assert diag.classification == "BACKEND_CODEGEN_BUG"
    assert diag.failing_backend == "opencl_O0"
    assert diag.first_failing_index == (0,)
    assert any(f.status == "POTENTIAL_NEGATIVE" for f in diag.cast_findings)


def test_diagnose_backend_classifies_compiler_hang_without_deadlock() -> None:
    """Simulates LLVM InstCombine stall: default times out while O0 finishes."""
    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")
    x = np.arange(4, dtype=np.float64)
    y = np.ones(4, dtype=np.float64)
    inputs = {"a": 2.0, "x": x, "y": y, "out": np.zeros(4, dtype=np.float64)}
    truth = 2.0 * x + y

    def _hanging_compiler(_s: Any, _inp: Any) -> dict[str, np.ndarray]:
        time.sleep(5.0)
        return {"out": truth.copy()}

    t0 = time.perf_counter()
    diag = diagnose_backend_miscompile(
        sched,
        inputs,
        backends=("python_ref", "opencl_O0", "opencl_default"),
        timeout_s=0.25,
        runners={
            "opencl_O0": lambda _s, _inp: {"out": truth.copy()},
            "opencl_default": _hanging_compiler,
        },
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0
    assert diag.classification == "COMPILER_HANG"
    assert diag.failing_backend == "opencl_default"
    assert "-cl-opt-disable" in diag.workaround


def test_diagnose_backend_classifies_numeric_drift() -> None:
    """Small finite floating-point discrepancy classifies as NUMERIC_DRIFT."""
    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")
    x = np.linspace(1.0, 2.0, 8)
    y = np.linspace(0.5, 1.5, 8)
    inputs = {"a": 1.3, "x": x, "y": y, "out": np.zeros(8, dtype=np.float64)}
    truth = 1.3 * x + y

    diag = diagnose_backend_miscompile(
        sched,
        inputs,
        backends=("python_ref", "c_O0", "c_O3"),
        rtol=1e-12,
        atol=1e-12,
        runners={
            "c_O0": lambda _s, _inp: {"out": truth.copy()},
            "c_O3": lambda _s, _inp: {"out": truth + 5e-10},
        },
    )
    assert diag.classification == "NUMERIC_DRIFT"
    assert diag.failing_backend == "c_O3"
    assert diag.max_abs_err == pytest.approx(5e-10, rel=1e-3)


def test_diagnose_backend_classifies_math_or_spec_bug() -> None:
    """python_ref mismatching an expected oracle classifies as MATH_OR_SPEC_BUG."""
    axpy = _make_axpy_kernel()
    sched = Schedule(axpy, target="c")
    x = np.ones(4, dtype=np.float64)
    y = np.ones(4, dtype=np.float64)
    inputs = {"a": 2.0, "x": x, "y": y, "out": np.zeros(4, dtype=np.float64)}

    diag = diagnose_backend_miscompile(
        sched,
        inputs,
        expected={"out": np.full(4, 99.0, dtype=np.float64)},
    )
    assert diag.classification == "MATH_OR_SPEC_BUG"
    assert diag.failing_backend == "python_ref"

    def _boom(_s: Any, _inp: Any) -> dict[str, np.ndarray]:
        raise ZeroDivisionError("bad formula")

    diag_err = diagnose_backend_miscompile(
        sched,
        inputs,
        runners={"python_ref": _boom},
    )
    assert diag_err.classification == "MATH_OR_SPEC_BUG"


# }}}


# {{{ 3. Static Performance & Anti-Pattern Advisor


def test_advise_catches_4096b_cache_set_aliasing_and_clears_when_fixed() -> None:
    """Reproduces the 59.6x `l2p_mat (n_modes, 512)` 4096-byte set-aliasing wall."""

    @kernel
    def l2p_bad(
        l2p_mat: Arr[Fin[n_modes], Fin[512], np.float64],
        vec: Arr[Fin[n_modes], np.float64],
        out: Arr[Fin[512], np.float64],
    ) -> None:
        for j in Fin.loop(512):
            out[j] = reduce_sum(l2p_mat[k, j] * vec[k] for k in Fin[n_modes])

    advice = advise_schedule(Schedule(l2p_bad, target="c"))
    codes = [a.code for a in advice]
    assert "CACHE_SET_ALIASING" in codes
    hit = next(a for a in advice if a.code == "CACHE_SET_ALIASING")
    assert isinstance(hit, PerfAdvice)
    assert hit.severity == "high"
    assert "4096 B" in hit.summary

    # Power-of-two 2048 B stride (256 * 8) is also caught at medium severity
    @kernel
    def l2p_pow2(
        mat256: Arr[Fin[n_modes], Fin[256], np.float64],
        vec: Arr[Fin[n_modes], np.float64],
        out: Arr[Fin[256], np.float64],
    ) -> None:
        for j in Fin.loop(256):
            out[j] = reduce_sum(mat256[k, j] * vec[k] for k in Fin[n_modes])

    pow2_adv = advise_schedule(Schedule(l2p_pow2, target="c"))
    assert any(
        a.code == "CACHE_SET_ALIASING" and a.severity == "medium" for a in pow2_adv
    )

    # Padding to 513 (4104 B) breaks power-of-two / 4096 B aliasing -> 0 warnings
    @kernel
    def l2p_padded(
        mat513: Arr[Fin[n_modes], Fin[513], np.float64],
        vec: Arr[Fin[n_modes], np.float64],
        out: Arr[Fin[513], np.float64],
    ) -> None:
        for j in Fin.loop(513):
            out[j] = reduce_sum(mat513[k, j] * vec[k] for k in Fin[n_modes])

    assert advise_schedule(Schedule(l2p_padded, target="c")) == []

    # Fix 1: transpose to (512, n_modes) so inner loop `k` is unit-stride
    @kernel
    def l2p_transposed(
        l2p_mat_t: Arr[Fin[512], Fin[n_modes], np.float64],
        vec: Arr[Fin[n_modes], np.float64],
        out: Arr[Fin[512], np.float64],
    ) -> None:
        for j in Fin.loop(512):
            out[j] = reduce_sum(l2p_mat_t[j, k] * vec[k] for k in Fin[n_modes])

    assert advise_schedule(Schedule(l2p_transposed, target="c")) == []

    # Fix 2: explicit loop nest interchanged so contiguous axis `j` is innermost
    @kernel
    def scale_2d(
        mat: Arr[Fin[n_modes], Fin[512], np.float64],
        out: Arr[Fin[n_modes], Fin[512], np.float64],
    ) -> None:
        for j in Fin.loop(512):
            for k in Fin[n_modes]:
                out[k, j] = mat[k, j] * 2.0

    bad_sched = Schedule(scale_2d, target="c")
    assert any(a.code == "CACHE_SET_ALIASING" for a in advise_schedule(bad_sched))
    fixed_sched = bad_sched.interchange(scale_2d.k, scale_2d.j)
    assert advise_schedule(fixed_sched) == []


def test_advise_catches_indirect_gather_and_scatter() -> None:
    """Flags indirect `arr[idx[i, j]]` table lookups inside inner loops."""

    @kernel
    def indirect_gather(
        arr: Arr[Fin[n], np.float64],
        idx: Arr[Fin[n], Fin[m], Fin[n]],
        out: Arr[Fin[n], np.float64],
    ) -> None:
        for i in Fin[n]:
            out[i] = reduce_sum(arr[idx[i, j]] for j in Fin[m])

    advice = advise_schedule(Schedule(indirect_gather, target="c"))
    assert any(a.code == "INDIRECT_INNER_ACCESS" for a in advice)
    hit = next(a for a in advice if a.code == "INDIRECT_INNER_ACCESS")
    assert hit.severity == "high"
    assert "gather" in hit.summary

    @kernel
    def indirect_scatter(
        src: Arr[Fin[m], np.float64],
        dst_idx: Arr[Fin[m], Distinct[Fin[n]]],
        out: Arr[Fin[n], np.float64],
    ) -> None:
        for i in Fin[m]:
            out[dst_idx[i]] = src[i]

    scatter_adv = advise_schedule(Schedule(indirect_scatter, target="c"))
    assert any(
        a.code == "INDIRECT_INNER_ACCESS" and "scatter" in a.summary
        for a in scatter_adv
    )


def test_advise_catches_local_mem_occupancy_cliff_and_overflow() -> None:
    """Flags > 24 KiB __local (occupancy cliff) and > 48 KiB (launch failure)."""

    @kernel
    def matvec_loop(
        a: Arr[Fin[n], Fin[m], np.float64],
        x: Arr[Fin[m], np.float64],
        y: Arr[Fin[n], np.float64],
    ) -> None:
        for i in Fin[n]:
            y[i] = 0.0
            for j in Fin[m]:
                y[i] += a[i, j] * x[j]

    # 4096 * 8 B = 32768 B > 24576 B (50% of 49152 B) -> occupancy cliff
    cliff_sched = (
        Schedule(matvec_loop, target="opencl")
        .split(matvec_loop.i, 64)
        .split(matvec_loop.j, 4096)
        .cache_local(matvec_loop.x, at=matvec_loop.j.outer)
        .on_groups(matvec_loop.i.outer)
        .on_items(matvec_loop.i.inner)
    )
    cliff_adv = advise_schedule(cliff_sched, target="gpu", local_mem_bytes=49152)
    assert any(a.code == "LOCAL_MEM_OCCUPANCY_CLIFF" for a in cliff_adv)
    assert (
        "32768 B"
        in next(a for a in cliff_adv if a.code == "LOCAL_MEM_OCCUPANCY_CLIFF").summary
    )

    # 8192 * 8 B = 65536 B > 49152 B -> launch failure
    overflow_sched = (
        Schedule(matvec_loop, target="opencl")
        .split(matvec_loop.i, 64)
        .split(matvec_loop.j, 8192)
        .cache_local(matvec_loop.x, at=matvec_loop.j.outer)
        .on_groups(matvec_loop.i.outer)
        .on_items(matvec_loop.i.inner)
    )
    overflow_adv = advise_schedule(overflow_sched, target="gpu", local_mem_bytes=49152)
    assert any(a.code == "LOCAL_MEM_EXCEEDED" for a in overflow_adv)

    # 1024 * 8 B = 8192 B <= 24576 B -> clean!
    clean_gpu = (
        Schedule(matvec_loop, target="opencl")
        .split(matvec_loop.i, 64)
        .split(matvec_loop.j, 1024)
        .cache_local(matvec_loop.x, at=matvec_loop.j.outer)
        .on_groups(matvec_loop.i.outer)
        .on_items(matvec_loop.i.inner)
    )
    assert advise_schedule(clean_gpu, target="gpu", local_mem_bytes=49152) == []

    # Also detects body-level `scratch(..., memory="local")`
    @kernel
    def scratch_cliff(x: Arr[Fin[n], np.float64], out: Arr[Fin[n], np.float64]) -> None:
        buf = scratch(Fin[4096], np.float64, memory="local")
        for i in Fin[n]:
            buf[i % 4096] = x[i]
            out[i] = buf[i % 4096]

    assert any(
        a.code == "LOCAL_MEM_OCCUPANCY_CLIFF"
        for a in advise_schedule(scratch_cliff, target="gpu")
    )


def test_advise_catches_uncached_gpu_contract_overhead() -> None:
    """Suggests `.compiled(ctx).checking_once(...)` for static GPU index arrays."""

    @kernel
    def indexed_gpu(
        arr: Arr[Fin[n], np.float64],
        idx: Arr[Fin[m], Fin[n]],
        out: Arr[Fin[m], np.float64],
    ) -> None:
        for i in Fin[m]:
            out[i] = arr[idx[i]]

    gpu_adv = advise_schedule(Schedule(indexed_gpu, target="opencl"), target="gpu")
    assert any(a.code == "UNCACHED_CONTRACT_OVERHEAD" for a in gpu_adv)
    hit = next(a for a in gpu_adv if a.code == "UNCACHED_CONTRACT_OVERHEAD")
    assert "checking_once" in hit.fix_hint
    assert "idx" in hit.summary

    # Not emitted on CPU target
    cpu_adv = advise_schedule(Schedule(indexed_gpu, target="c"), target="cpu")
    assert not any(a.code == "UNCACHED_CONTRACT_OVERHEAD" for a in cpu_adv)


def test_advise_catches_hoistable_loop_invariant_and_clears_when_hoisted() -> None:
    """Detects invariant `{C_m(x,y), S_m(x,y)}`-style recomputation in inner loops."""

    @kernel
    def unhoisted_harmonics(
        theta: Arr[Fin[n], np.float64],
        z: Arr[Fin[m], np.float64],
        out: Arr[Fin[n], Fin[m], np.float64],
    ) -> None:
        for i in Fin[n]:
            for j in Fin[m]:
                out[i, j] = (cos(theta[i]) + sin(theta[i])) * z[j]

    adv = advise_schedule(Schedule(unhoisted_harmonics, target="c"))
    assert any(a.code == "HOISTABLE_LOOP_INVARIANT" for a in adv)
    hit = next(a for a in adv if a.code == "HOISTABLE_LOOP_INVARIANT")
    assert "j" in hit.summary

    # Also catches invariant expressions inside reductions
    @kernel
    def unhoisted_red(
        x: Arr[Fin[n], np.float64],
        y: Arr[Fin[n], np.float64],
        z: Arr[Fin[m], np.float64],
        out: Arr[Fin[n], np.float64],
    ) -> None:
        for i in Fin[n]:
            out[i] = reduce_sum((x[i] * x[i] + y[i] * y[i]) * z[j] for j in Fin[m])

    red_adv = advise_schedule(Schedule(unhoisted_red, target="c"))
    assert any(a.code == "HOISTABLE_LOOP_INVARIANT" for a in red_adv)

    # Clean hoisted version produces ZERO warnings
    @kernel
    def hoisted_harmonics(
        theta: Arr[Fin[n], np.float64],
        z: Arr[Fin[m], np.float64],
        out: Arr[Fin[n], Fin[m], np.float64],
    ) -> None:
        cs = local(Fin[n], np.float64)
        for i in Fin[n]:
            cs[i] = cos(theta[i]) + sin(theta[i])
        for i in Fin[n]:
            for j in Fin[m]:
                out[i, j] = cs[i] * z[j]

    assert advise_schedule(Schedule(hoisted_harmonics, target="c")) == []


def test_advise_clean_well_scheduled_kernel_has_zero_warnings() -> None:
    """A clean well-scheduled kernel produces 0 warnings and 0 IslOracle refusals."""
    from lanky.ledger import Status

    @kernel
    def clean_matvec(
        a: Arr[Fin[n], Fin[m], np.float64],
        x: Arr[Fin[m], np.float64],
        y: Arr[Fin[n], np.float64],
    ) -> None:
        for i in Fin[n]:
            y[i] = reduce_sum(a[i, j] * x[j] for j in Fin[m])

    facts = decided_facts(clean_matvec.term)
    assert not any(f.status == Status.REFUTED for f in facts)

    sched = Schedule(clean_matvec, target="c")
    advice = advise_schedule(sched, target="cpu")
    assert advice == []
    assert "0 findings" in advice.format_report()
    assert "0 findings" in format_report(advice)


def test_top_level_and_submodule_exports() -> None:
    """Public symbols are importable from both `loopty.diagnose` and `loopty`."""
    assert diagnose.check_cast_safety is loopty.check_cast_safety
    assert diagnose.diagnose_backend_miscompile is loopty.diagnose_backend_miscompile
    assert diagnose.advise_schedule is loopty.advise_schedule
    assert diagnose.CastFinding is loopty.CastFinding
    assert diagnose.BackendDiagnosis is loopty.BackendDiagnosis
    assert diagnose.PerfAdvice is loopty.PerfAdvice


# }}}
