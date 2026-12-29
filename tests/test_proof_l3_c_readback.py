# SPDX-License-Identifier: MIT
"""Deterministic tests for Proof L3 zero-``loopy`` C99 readback (#753, #756).

Covers:
1. Independent zero-``loopy`` C99 readback on clean Loopty kernels and direct
   :class:`~loopty.ir.lir.LIRKernel` specifications (loops, bounds, strides,
   subscripts, read/write sets, reductions, conditionals, math calls, atomics,
   barriers, local buffers, floor-div/mod helpers).
2. Zero-``loopy`` isolation (AST check + subprocess with ``loopy`` blocked).
3. Library kernel plain-C99 readback sweep (0 refused, explicit accounting of
   any kernels outside the plain-LIR C99 subset).
4. Planted C99 tamper refutation across 12 distinct mutation classes.
5. Parser refusals on unsupported C constructs (OpenMP, SIMD intrinsics, BLAS /
   microkernels, ``while``/``goto``/pointer arithmetic/macros) reported by name.
6. ``Schedule.certify()`` integration with separate ``c_readback`` evidence
   distinct from Lean proof verdicts.
"""

# ruff: noqa: F821
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_max, reduce_min, reduce_sum
from loopty.ir.lir import (
    BOOL,
    F32,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStore,
    LIRUnary,
    LIRVar,
    emit_c,
    lower_term_to_lir,
    verify_lir,
)
from loopty.verify.c_readback import (
    CReadbackParseError,
    CReadbackReport,
    parse_c99_kernel,
    verify_c_readback,
)

# ---------------------------------------------------------------------------
# Reference Kernels
# ---------------------------------------------------------------------------


@kernel
def axpy(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
    alpha: Real,
):
    for i in out.dom:
        out[i] = alpha * x[i] + y[i]


@kernel
def matvec(
    A: Arr[Fin[m], Fin[n], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[m], Real],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def matmul(
    A: Arr[Fin[m], Fin[k], Real],
    B: Arr[Fin[k], Fin[n], Real],
    C: Arr[Fin[m], Fin[n], Real],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, p] * B[p, j] for p in B.dom[0])


@kernel
def stencil_2d(u: Arr[Fin[m], Fin[n], Real], v: Arr[Fin[m], Fin[n], Real]):
    for i, j in v.dom:
        if 1 <= i < u.shape[0] - 1 and 1 <= j < u.shape[1] - 1:
            v[i, j] = 0.25 * (u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1])


@kernel
def two_writes(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    z: Arr[Fin[n], Real],
):
    for i in x.dom:
        y[i] = x[i] + 0.5
        z[i] = x[i] - 0.25


@kernel
def row_reductions(
    A: Arr[Fin[m], Fin[n], Real],
    s_out: Arr[Fin[m], Real],
    hi_out: Arr[Fin[m], Real],
    lo_out: Arr[Fin[m], Real],
):
    for i in s_out.dom:
        s_out[i] = reduce_sum(A[i, j] for j in A.dom[1])
        if A.dom[1].size > 0:
            hi_out[i] = reduce_max(A[i, j] for j in A.dom[1])
            lo_out[i] = reduce_min(A[i, j] for j in A.dom[1])


@kernel
def floor_div_mod(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if i >= 3:
            y[i] = x[(i - 3) // 2] + x[i % 2]


@kernel
def f32_math_kernel(
    x: Arr[Fin[n], np.float32],
    y: Arr[Fin[n], np.float32],
):
    for i in y.dom:
        y[i] = abs(x[i]) + x[i] * np.float32(0.5)


def _strided_lir_kernel() -> LIRKernel:
    """Hand-built LIRKernel exercising non-unit stride, local buffer init,
    let bindings, ternary select, if/else, cast, math calls, atomics, and barrier.
    """
    n_var = LIRVar("n", I64)
    i_var = LIRVar("i", I64)
    x_i = LIRLoad("x", (i_var,), F64)
    k = LIRKernel(
        name="strided_rich_kernel",
        params=(
            LIRParam("x", F64, shape=(n_var,), readonly=True),
            LIRParam("y", F64, shape=(n_var,), readonly=False),
            LIRParam("hist", F64, shape=(LIRConst(4, I64),), readonly=False),
            LIRParam("n", I64),
        ),
        body=(
            LIRAlloc(
                name="scratch",
                dtype=F64,
                shape=(LIRConst(4, I64),),
                address_space=AddressSpace.PRIVATE,
                init=LIRConst(0.0, F64),
            ),
            LIRFor(
                var="i",
                start=LIRConst(0, I64),
                stop=n_var,
                step=LIRConst(2, I64),
                body=(
                    LIRLet(
                        "scaled",
                        LIRBinary("*", x_i, LIRConst(2.0, F64), F64),
                        F64,
                    ),
                    LIRLet(
                        "sq",
                        LIRCall(
                            "sqrt",
                            (LIRCall("abs", (LIRVar("scaled", F64),), F64),),
                            F64,
                        ),
                        F64,
                    ),
                    LIRIf(
                        cond=LIRBinary(
                            ">", LIRVar("scaled", F64), LIRConst(0.0, F64), BOOL
                        ),
                        then_body=(
                            LIRStore(
                                "y",
                                (i_var,),
                                LIRSelect(
                                    LIRBinary(
                                        "<",
                                        LIRVar("sq", F64),
                                        LIRConst(10.0, F64),
                                        BOOL,
                                    ),
                                    LIRVar("sq", F64),
                                    LIRConst(10.0, F64),
                                    F64,
                                ),
                            ),
                        ),
                        else_body=(
                            LIRStore(
                                "y",
                                (i_var,),
                                LIRUnary("-", LIRVar("sq", F64), F64),
                            ),
                        ),
                    ),
                    LIRStore(
                        "scratch",
                        (LIRBinary("%", i_var, LIRConst(4, I64), I64),),
                        LIRVar("sq", F64),
                        address_space=AddressSpace.PRIVATE,
                        op="+",
                    ),
                    LIRAtomic(
                        buffer="hist",
                        indices=(LIRBinary("%", i_var, LIRConst(4, I64), I64),),
                        op="add",
                        value=LIRCast(LIRCast(LIRVar("sq", F64), F32), F64),
                        result_var="prev_h",
                    ),
                ),
            ),
            LIRBarrier(scope=AddressSpace.SHARED),
        ),
    )
    assert verify_lir(k) == []
    return k


# ---------------------------------------------------------------------------
# 1. Clean C99 Readback Acceptance Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "knl,expected_reads,expected_writes,expected_loops",
    [
        (axpy, ("x", "y"), ("out",), ("i",)),
        (matvec, ("A", "x"), ("y",), ("i", "j")),
        (matmul, ("A", "B"), ("C",), ("i", "j", "p")),
        (stencil_2d, ("u",), ("v",), ("i", "j")),
        (two_writes, ("x",), ("y", "z"), ("i", "i")),
        (floor_div_mod, ("x",), ("y",), ("i",)),
        (f32_math_kernel, ("x",), ("y",), ("i",)),
    ],
)
def test_clean_emitted_c99_kernels_are_readback_checked(
    knl,
    expected_reads: tuple[str, ...],
    expected_writes: tuple[str, ...],
    expected_loops: tuple[str, ...],
) -> None:
    report = verify_c_readback(knl)
    assert isinstance(report, CReadbackReport)
    assert report.accepted, str(report)
    assert not report.refused
    assert report.verdict == "accepted"
    assert report.evidence_label == "readback-checked"
    assert report.backend == "lir-c99"
    assert report.mismatches == ()
    assert report.read_buffers == expected_reads
    assert report.written_buffers == expected_writes
    assert report.loop_vars == expected_loops
    assert report.statement_count > 0
    assert "readback-checked" in str(report)
    assert "Lean-proved" not in str(report)


def test_clean_reduction_ops_extracted_and_verified() -> None:
    report = verify_c_readback(row_reductions)
    assert report.accepted, str(report)
    assert report.evidence_label == "readback-checked"
    assert set(report.reduction_ops) == {"+", "max", "min"}
    assert report.read_buffers == ("A",)
    assert report.written_buffers == ("hi_out", "lo_out", "s_out")


def test_clean_rich_lir_kernel_strided_alloc_atomic_barrier() -> None:
    lir = _strided_lir_kernel()
    code = emit_c(lir)
    parsed = parse_c99_kernel(code)
    assert parsed.name == "strided_rich_kernel"
    assert "loopty_mod_i64" in parsed.helpers

    report = verify_c_readback(lir, code)
    assert report.accepted, str(report)
    assert report.evidence_label == "readback-checked"
    assert report.read_buffers == ("hist", "scratch", "x")
    assert report.written_buffers == ("hist", "scratch", "y")
    assert "+" in report.reduction_ops
    assert "atomic_add" in report.reduction_ops


def test_zero_loopy_isolation_ast_and_runtime() -> None:
    """``verify/c_readback/`` imports zero ``loopy`` and runs without ``loopy``."""
    pkg_dir = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "loopty"
        / "verify"
        / "c_readback"
    )
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, f"No Python modules found in {pkg_dir}"
    for mod_path in py_files:
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("loopy"), (
                        f"{mod_path.name}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("loopy"), f"{mod_path.name}: {mod}"

    # Execute verify_c_readback in a fresh interpreter with loopy explicitly blocked.
    script = (
        "import sys; sys.modules['loopy'] = None; "
        "from loopty.ir.lir import F64, I64, LIRBinary, LIRConst, LIRFor, "
        "LIRKernel, LIRLoad, LIRParam, LIRStore, LIRVar, emit_c; "
        "from loopty.verify.c_readback import verify_c_readback; "
        "n = LIRVar('n', I64); i = LIRVar('i', I64); "
        "k = LIRKernel('add1', (LIRParam('x', F64, (n,), readonly=True), "
        "LIRParam('y', F64, (n,), readonly=False), LIRParam('n', I64)), "
        "(LIRFor('i', LIRConst(0, I64), n, LIRConst(1, I64), "
        "(LIRStore('y', (i,), LIRBinary('+', LIRLoad('x', (i,), F64), "
        "LIRConst(1.0, F64), F64)),)),)); "
        "r = verify_c_readback(k, emit_c(k)); "
        "assert r.accepted and r.evidence_label == 'readback-checked', r; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_corpus_plain_c_sweep_zero_refused() -> None:
    """Every corpus kernel that lowers to plain LIR C99 is read back with 0 refused."""
    import importlib

    from loopty.ir.kernel import Kernel

    corpus_modules = (
        "tests.kernels.axpy",
        "tests.kernels.certificates",
        "tests.kernels.lean_programs",
        "tests.kernels.right_values",
        "tests.kernels.stencil",
    )
    accepted: list[str] = []
    not_read_back: list[tuple[str, str]] = []
    refused: list[tuple[str, str]] = []
    seen: set[int] = set()

    for mod_name in corpus_modules:
        mod = importlib.import_module(mod_name)
        for name, obj in sorted(vars(mod).items()):
            if not isinstance(obj, Kernel) or id(obj) in seen:
                continue
            seen.add(id(obj))
            rep = verify_c_readback(obj)
            if rep.accepted:
                accepted.append(f"{mod_name}.{name}")
            elif rep.refused:
                refused.append((f"{mod_name}.{name}", rep.reason))
            else:
                not_read_back.append(
                    (f"{mod_name}.{name}", rep.not_read_construct or rep.reason)
                )

    assert not refused, f"Refused clean corpus kernels: {refused}"
    assert len(accepted) >= 10, (
        f"Expected >= 10 corpus plain-C kernels accepted, got {accepted} "
        f"(not_read_back={not_read_back[:10]})"
    )


# ---------------------------------------------------------------------------
# 2. Planted C99 Tamper Refutation Tests (12 Distinct Mutation Classes)
# ---------------------------------------------------------------------------


def _must_replace(code: str, old: str, new: str) -> str:
    assert old in code, f"expected substring {old!r} in:\n{code}"
    return code.replace(old, new, 1)


def test_tamper_01_swapped_array_index_refused() -> None:
    lir = lower_term_to_lir(matvec.term)
    clean = emit_c(lir)
    tampered = _must_replace(clean, "((i) * (n) + (j))", "((j) * (n) + (i))")
    rep = verify_c_readback(lir, tampered)
    assert rep.refused, str(rep)
    assert rep.evidence_label == "refused"
    assert any("[subscript]" in m for m in rep.mismatches)


def test_tamper_02_altered_loop_upper_bound_refused() -> None:
    lir = lower_term_to_lir(axpy.term)
    clean = emit_c(lir)
    for bad_bound in ("i < (n - 1LL);", "i < (n + 1LL);", "i <= n;"):
        tampered = _must_replace(clean, "i < n;", bad_bound)
        rep = verify_c_readback(lir, tampered)
        assert rep.refused, f"bound {bad_bound!r} was not refused: {rep}"
        assert any("[loop_bound]" in m for m in rep.mismatches)


def test_tamper_03_altered_loop_lower_bound_refused() -> None:
    lir = lower_term_to_lir(axpy.term)
    clean = emit_c(lir)
    tampered = _must_replace(clean, "int64_t i = 0LL;", "int64_t i = 1LL;")
    rep = verify_c_readback(lir, tampered)
    assert rep.refused, str(rep)
    assert any("[loop_bound]" in m for m in rep.mismatches)


def test_tamper_04_altered_loop_stride_refused() -> None:
    lir = _strided_lir_kernel()
    clean = emit_c(lir)
    for bad_step in ("i += 1LL)", "i += 4LL)", "i += 0LL)"):
        tampered = _must_replace(clean, "i += 2LL)", bad_step)
        rep = verify_c_readback(lir, tampered)
        assert rep.refused, f"stride {bad_step!r} was not refused: {rep}"
        assert any("[loop_stride]" in m for m in rep.mismatches)


def test_tamper_05_out_of_bounds_array_stride_refused() -> None:
    lir = lower_term_to_lir(matvec.term)
    clean = emit_c(lir)
    for bad_idx in (
        "((i) * (n + 1LL) + (j))",
        "((i) * (m) + (j))",
        "((i) * (2LL * n) + (j))",
    ):
        tampered = _must_replace(clean, "((i) * (n) + (j))", bad_idx)
        rep = verify_c_readback(lir, tampered)
        assert rep.refused, f"stride index {bad_idx!r} was not refused: {rep}"
        assert any("[subscript]" in m for m in rep.mismatches)


def test_tamper_06_dropped_statement_refused() -> None:
    lir = lower_term_to_lir(two_writes.term)
    clean = emit_c(lir)
    # Drop the second store statement z[i] = ...
    lines = [ln for ln in clean.splitlines() if "z[i] =" not in ln]
    tampered = "\n".join(lines) + "\n"
    rep = verify_c_readback(lir, tampered)
    assert rep.refused, str(rep)
    assert any("[dropped_statement]" in m for m in rep.mismatches)
    assert any("[read_write_set]" in m for m in rep.mismatches)


def test_tamper_07_swapped_statements_and_swapped_loops_refused() -> None:
    # Swapped statements inside a loop body
    lir_two = lower_term_to_lir(two_writes.term)
    clean_two = emit_c(lir_two)
    lines = clean_two.splitlines()
    yi = next(idx for idx, ln in enumerate(lines) if "y[i] =" in ln)
    zi = next(idx for idx, ln in enumerate(lines) if "z[i] =" in ln)
    lines[yi], lines[zi] = lines[zi], lines[yi]
    rep_swap = verify_c_readback(lir_two, "\n".join(lines) + "\n")
    assert rep_swap.refused, str(rep_swap)
    assert any("[store_target]" in m for m in rep_swap.mismatches)

    # Swapped loop nest (j outside i)
    lir_mv = lower_term_to_lir(matmul.term)
    clean_mv = emit_c(lir_mv)
    mv_lines = clean_mv.splitlines()
    i_idx = next(idx for idx, ln in enumerate(mv_lines) if "for (int64_t i =" in ln)
    j_idx = next(idx for idx, ln in enumerate(mv_lines) if "for (int64_t j =" in ln)
    mv_lines[i_idx], mv_lines[j_idx] = mv_lines[j_idx], mv_lines[i_idx]
    swapped_loops = "\n".join(mv_lines) + "\n"
    assert swapped_loops != clean_mv
    rep_nest = verify_c_readback(lir_mv, swapped_loops)
    assert rep_nest.refused, str(rep_nest)
    assert any("[loop_nest]" in m for m in rep_nest.mismatches)


def test_tamper_08_wrong_operator_and_fp_commutation_refused() -> None:
    lir = lower_term_to_lir(axpy.term)
    clean = emit_c(lir)
    # Wrong arithmetic operator (+ -> -)
    tampered_op = _must_replace(clean, "+ y[i]", "- y[i]")
    rep_op = verify_c_readback(lir, tampered_op)
    assert rep_op.refused, str(rep_op)
    assert any("[operator]" in m for m in rep_op.mismatches)

    # Floating-point operand swap must NEVER be silently accepted
    tampered_comm = _must_replace(
        clean, "((alpha * x[i]) + y[i])", "(y[i] + (alpha * x[i]))"
    )
    rep_comm = verify_c_readback(lir, tampered_comm)
    assert rep_comm.refused, str(rep_comm)

    # Replacing Euclidean floor division helper with truncating C '/'
    lir_div = lower_term_to_lir(floor_div_mod.term)
    clean_div = emit_c(lir_div)
    tampered_div = _must_replace(
        clean_div,
        "loopty_floordiv_i64((int64_t)((i - 3LL)), (int64_t)(2LL))",
        "((i - 3LL) / 2LL)",
    )
    rep_div = verify_c_readback(lir_div, tampered_div)
    assert rep_div.refused, str(rep_div)
    assert any("[operator]" in m for m in rep_div.mismatches)

    # Replacing Euclidean floor mod helper with truncating C '%'
    tampered_mod = _must_replace(
        clean_div,
        "loopty_mod_i64((int64_t)(i), (int64_t)(2LL))",
        "(i % 2LL)",
    )
    rep_mod = verify_c_readback(lir_div, tampered_mod)
    assert rep_mod.refused, str(rep_mod)
    assert any("[operator]" in m for m in rep_mod.mismatches)


def test_tamper_09_narrowed_integer_counter_param_or_index_cast_refused() -> None:
    lir = lower_term_to_lir(matvec.term)
    clean = emit_c(lir)

    # Narrowed loop counter: int32_t i instead of int64_t i
    narrow_loop = _must_replace(clean, "for (int64_t i = 0LL;", "for (int32_t i = 0LL;")
    rep_loop = verify_c_readback(lir, narrow_loop)
    assert rep_loop.refused, str(rep_loop)
    assert any("[integer_width]" in m for m in rep_loop.mismatches)

    # Narrowed size parameter: int32_t n instead of int64_t n
    narrow_param = _must_replace(clean, "int64_t n)", "int32_t n)")
    rep_param = verify_c_readback(lir, narrow_param)
    assert rep_param.refused, str(rep_param)
    assert any("[integer_width]" in m for m in rep_param.mismatches)

    # Narrowed subscript cast: (int32_t)(i)
    narrow_sub = _must_replace(
        clean, "((i) * (n) + (j))", "(((int32_t)(i)) * (n) + (j))"
    )
    rep_sub = verify_c_readback(lir, narrow_sub)
    assert rep_sub.refused, str(rep_sub)
    assert any("[integer_width]" in m for m in rep_sub.mismatches)


def test_tamper_10_literal_value_and_precision_suffix_refused() -> None:
    # Wrong reduction initializer (1.0 instead of 0.0)
    lir_mv = lower_term_to_lir(matvec.term)
    clean_mv = emit_c(lir_mv)
    bad_init = _must_replace(clean_mv, "= 0.0;", "= 1.0;")
    rep_init = verify_c_readback(lir_mv, bad_init)
    assert rep_init.refused, str(rep_init)
    assert any("[literal]" in m for m in rep_init.mismatches)

    # Wrong float literal precision suffix (0.5f instead of 0.5 in f64 kernel)
    lir_two = lower_term_to_lir(two_writes.term)
    clean_two = emit_c(lir_two)
    bad_suffix = _must_replace(clean_two, "0.5", "0.5f")
    rep_suffix = verify_c_readback(lir_two, bad_suffix)
    assert rep_suffix.refused, str(rep_suffix)
    assert any("[literal_type]" in m for m in rep_suffix.mismatches)


def test_tamper_11_altered_guard_and_dropped_const_qualifier_refused() -> None:
    lir_s = lower_term_to_lir(stencil_2d.term)
    clean_s = emit_c(lir_s)
    # Altered guard condition: < -> <= on an explicit LIRIf guard
    lir_rich = _strided_lir_kernel()
    clean_rich = emit_c(lir_rich)
    bad_guard = _must_replace(clean_rich, "(scaled > 0.0)", "(scaled >= 0.0)")
    rep_guard = verify_c_readback(lir_rich, bad_guard)
    assert rep_guard.refused, str(rep_guard)
    assert any("[operator]" in m for m in rep_guard.mismatches)

    # Dropped const qualifier on readonly input u
    no_const = _must_replace(
        clean_s, "const double *__restrict__ u", "double *__restrict__ u"
    )
    rep_const = verify_c_readback(lir_s, no_const)
    assert rep_const.refused, str(rep_const)
    assert any("[signature]" in m for m in rep_const.mismatches)


def test_tamper_12_tampered_helper_body_refused() -> None:
    lir_div = lower_term_to_lir(floor_div_mod.term)
    clean_div = emit_c(lir_div)
    tampered_helper = _must_replace(
        clean_div,
        "if (r != 0 && ((r < 0) != (b < 0))) q -= 1;",
        "if (r != 0 && ((r < 0) != (b < 0))) q += 1;",
    )
    rep = verify_c_readback(lir_div, tampered_helper)
    assert rep.refused, str(rep)
    assert any("[helper_tampered]" in m for m in rep.mismatches)


# ---------------------------------------------------------------------------
# 3. Reader Refusals on Unsupported C Constructs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,snippet,expected_substr",
    [
        (
            "openmp_pragma",
            "#pragma omp parallel for\n"
            "void f(double *x, int64_t n) { "
            "for (int64_t i = 0; i < n; ++i) { x[i] = 0.0; } }",
            "OpenMP pragma",
        ),
        (
            "openmp_header",
            "#include <omp.h>\n"
            "void f(double *x, int64_t n) { "
            "for (int64_t i = 0; i < n; ++i) { x[i] = 0.0; } }",
            "OpenMP header",
        ),
        (
            "simd_intrinsic_header",
            "#include <immintrin.h>\n"
            "void f(double *x, int64_t n) { "
            "for (int64_t i = 0; i < n; ++i) { x[i] = 0.0; } }",
            "SIMD intrinsic header",
        ),
        (
            "simd_intrinsic_call",
            "void f(double *x, int64_t n) { "
            "for (int64_t i = 0; i < n; ++i) { "
            "x[i] = _mm256_fmadd_pd(x[i], x[i], x[i]); } }",
            "SIMD intrinsic _mm256_fmadd_pd",
        ),
        (
            "blas_call",
            "void f(double *a, double *b, double *c, int64_t n) { "
            "cblas_dgemm(a, b, c, n); }",
            "BLAS/microkernel call cblas_dgemm",
        ),
        (
            "blas_header",
            "#include <cblas.h>\nvoid f(double *x, int64_t n) { x[0] = 0.0; }",
            "BLAS header",
        ),
        (
            "while_loop",
            "void f(double *x, int64_t n) { "
            "int64_t i = 0; while (i < n) { x[i] = 0.0; } }",
            "unsupported statement while",
        ),
        (
            "do_while_loop",
            "void f(double *x, int64_t n) { do { x[0] = 0.0; } while (0); }",
            "unsupported statement do",
        ),
        (
            "goto_stmt",
            "void f(double *x, int64_t n) { goto end; }",
            "unsupported statement goto",
        ),
        (
            "switch_stmt",
            "void f(double *x, int64_t n) { switch (n) { default: x[0] = 0.0; } }",
            "unsupported statement switch",
        ),
        (
            "break_stmt",
            "void f(double *x, int64_t n) { "
            "for (int64_t i = 0; i < n; ++i) { break; } }",
            "unsupported statement break",
        ),
        (
            "continue_stmt",
            "void f(double *x, int64_t n) { "
            "for (int64_t i = 0; i < n; ++i) { continue; } }",
            "unsupported statement continue",
        ),
        (
            "pointer_deref",
            "void f(double *x, int64_t n) { *x = 1.0; }",
            "pointer dereference",
        ),
        (
            "double_pointer",
            "void f(double **x, int64_t n) { }",
            "pointer-to-pointer",
        ),
        (
            "macro_define",
            "#define N 10\nvoid f(double *x) { x[0] = 0.0; }",
            "preprocessor macro",
        ),
        (
            "ifdef_branch",
            "#ifdef FOO\n#endif\nvoid f(double *x) { x[0] = 0.0; }",
            "conditional compilation",
        ),
        (
            "empty_stmt",
            "void f(double *x, int64_t n) { ; }",
            "empty statement",
        ),
        (
            "plain_char",
            "void f(char *x, int64_t n) { x[0] = 0; }",
            "unqualified char",
        ),
        (
            "descending_for",
            "void f(double *x, int64_t n) { "
            "for (int64_t i = n; i > 0; i -= 1) { x[i] = 0.0; } }",
            "unsupported loop bound operator",
        ),
        (
            "malloc_call",
            "void f(double *x, int64_t n) { x[0] = malloc(n); }",
            "memory management call malloc",
        ),
    ],
)
def test_parser_refuses_unsupported_c_by_name(
    label: str, snippet: str, expected_substr: str
) -> None:
    with pytest.raises(CReadbackParseError) as exc_info:
        parse_c99_kernel(snippet)
    assert expected_substr in exc_info.value.construct or expected_substr in str(
        exc_info.value
    ), f"[{label}] got {exc_info.value!r}"

    # Also verify verify_c_readback reports it cleanly as "not read back".
    rep = verify_c_readback(axpy, code=snippet)
    assert rep.verdict == "not read back"
    assert rep.evidence_label == "not read back"
    assert not rep.accepted
    assert not rep.refused
    assert rep.not_read_construct


# ---------------------------------------------------------------------------
# 4. Schedule.certify() Proof L3 Evidence Integration
# ---------------------------------------------------------------------------


def test_schedule_certify_exposes_separate_c_readback_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``Schedule.certify()`` attaches ``c_readback`` distinct from Lean verdicts."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")

    # 4a. Untransformed C schedule uses zero-loopy LIR C99 readback.
    sched_plain = Schedule(matvec)
    cert_plain = sched_plain.certify()
    assert cert_plain.c_readback is not None
    assert cert_plain.c_readback.accepted
    assert cert_plain.c_readback.evidence_label == "readback-checked"
    assert cert_plain.c_readback.backend == "lir-c99"
    assert cert_plain.c_readback_checked is True
    assert cert_plain.evidence == {"lean": "no-steps", "c_readback": "readback-checked"}
    assert "C readback [readback-checked]" in str(cert_plain)

    # 4b. Tampered C code passed into certify() is refused (distinct from Lean).
    clean_c = emit_c(lower_term_to_lir(matvec.term))
    tampered_c = _must_replace(clean_c, "((i) * (n) + (j))", "((j) * (n) + (i))")
    cert_bad = sched_plain.certify(c_code=tampered_c)
    assert cert_bad.c_readback is not None
    assert cert_bad.c_readback.refused
    assert cert_bad.c_readback.evidence_label == "refused"
    assert cert_bad.c_readback_checked is False
    assert cert_bad.evidence["c_readback"] == "refused"
    assert "C readback [refused]" in str(cert_bad)

    # 4c. Transformed C schedule checks actual emitted C for the transformed schedule.
    sched_tiled = Schedule(matvec).split(matvec.loops.i, 4)
    cert_tiled = sched_tiled.certify()
    assert cert_tiled.c_readback is not None
    assert cert_tiled.c_readback.accepted, str(cert_tiled.c_readback)
    assert cert_tiled.c_readback.evidence_label == "readback-checked"
    assert cert_tiled.c_readback.backend == "loopy-c99"
    assert cert_tiled.c_readback_checked is True
    # Lean is disabled here, so Lean evidence is explicitly "not certified"
    # while C readback is "readback-checked" — never conflated!
    assert cert_tiled.evidence["lean"] == "not certified"
    assert cert_tiled.evidence["c_readback"] == "readback-checked"

    # 4d. Transformed C schedule via zero-loopy LIR lowering (read_back_backend="lir")
    # is verified end-to-end as readback-checked, and tampered tiled C99 is refused!
    sched_axpy_tiled = Schedule(axpy).split(axpy.loops.i, 4)
    cert_lir_on_tiled = sched_axpy_tiled.certify(read_back_backend="lir")
    assert cert_lir_on_tiled.c_readback is not None
    assert cert_lir_on_tiled.c_readback.accepted, str(cert_lir_on_tiled.c_readback)
    assert cert_lir_on_tiled.c_readback.evidence_label == "readback-checked"
    assert cert_lir_on_tiled.c_readback.backend == "lir-c99"
    assert cert_lir_on_tiled.c_readback.loop_vars == ("i_outer", "i_inner")

    from loopty.backends.lir_lower import lower_schedule_to_lir

    tiled_lir = lower_schedule_to_lir(sched_axpy_tiled, check_soundness=False)
    tiled_c = emit_c(tiled_lir)
    tampered_tiled_c = _must_replace(
        tiled_c, "((4LL * i_outer) + i_inner)", "((8LL * i_outer) + i_inner)"
    )
    cert_lir_bad = sched_axpy_tiled.certify(
        read_back_backend="lir", c_code=tampered_tiled_c
    )
    assert cert_lir_bad.c_readback is not None
    assert cert_lir_bad.c_readback.refused
    assert cert_lir_bad.c_readback.evidence_label == "refused"

    # Parallel OpenMP LIR schedule honestly reports "not read back".
    sched_par = Schedule(axpy).parallel(axpy.loops.i)
    cert_par_lir = sched_par.certify(read_back_backend="lir")
    assert cert_par_lir.c_readback is not None
    assert cert_par_lir.c_readback.verdict == "not read back"
    assert cert_par_lir.c_readback.evidence_label == "not read back"

    # 4e. Non-C target reports "not read back".
    cert_ocl = Schedule(matvec, target="opencl").certify()
    assert cert_ocl.c_readback is not None
    assert cert_ocl.c_readback.verdict == "not read back"
    assert cert_ocl.c_readback.evidence_label == "not read back"
    assert cert_ocl.c_readback_checked is False

    # 4f. Opting out via read_back=False skips readback cleanly.
    cert_skip = sched_plain.certify(read_back=False)
    assert cert_skip.c_readback is None
    assert cert_skip.c_readback_checked is False
    assert cert_skip.evidence["c_readback"] == "skipped"
