# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Regression tests for soundness hardening across LIR lowering, strict readback,
mixed signed/unsigned promotion, and Lean disjoint-write witness verification."""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path
from typing import Any

import lanky
import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Schedule,
    dims,
    kernel,
    reduce_max,
    reduce_min,
)
from loopty.backends.c_cache import compile_lir_c_cached
from loopty.backends.executor import emit_code
from loopty.ir.lir import lower_term_to_lir
from loopty.ir.lir_frontend import lower_kernel_ast_to_lir
from loopty.ir.lir_schedule import DisjointWriteContract, LIRTransformError
from loopty.ir.lir_schedule._disjoint_witness import _disjoint_write_targets
from loopty.math import lshift, rshift
from loopty.verify.read_back import read_back


def _exec_kernel(src: str, fn_name: str, extra: dict[str, Any] | None = None) -> Any:
    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "dims": dims,
        "kernel": kernel,
        "reduce_max": reduce_max,
        "reduce_min": reduce_min,
        "lshift": lshift,
        "rshift": rshift,
        "np": np,
    }
    if extra:
        ns.update(extra)
    exec(compile(src, f"<soundness_hardening:{fn_name}>", "exec"), ns)
    return ns[fn_name]


def test_lower_term_narrow_int_reduction_identities() -> None:
    """``lower_term_to_lir`` uses exact min/max identities for all 8 int widths."""
    for dt in (
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    ):
        src = (
            "n, m = dims('n m')\n"
            "@kernel\n"
            f"def k_minmax_{dt.__name__}("
            "x: Arr[Fin[n], Fin[m + 1], dt], y: Arr[Fin[2], Fin[n], dt]):\n"
            "    for i in y.dom[0]:\n"
            "        y[0, i] = reduce_min(x[i, j] for j in x.dom[i])\n"
            "        y[1, i] = reduce_max(x[i, j] for j in x.dom[i])\n"
        )
        kern = _exec_kernel(src, f"k_minmax_{dt.__name__}", {"dt": dt})
        if np.issubdtype(dt, np.signedinteger):
            x_arr = np.array([[-10, -5, -20], [5, 10, 20]], dtype=dt)
        else:
            x_arr = np.array([[10, 5, 20], [200, 150, 250]], dtype=dt)
        ref = np.zeros((2, 2), dtype=dt)
        kern(x=x_arr.copy(), y=ref)

        fn = compile_lir_c_cached(
            lower_term_to_lir(kern.term), openmp=False, opt_level=0, native=False
        )
        got = np.zeros((2, 2), dtype=dt)
        fn(x=x_arr.copy(), y=got)
        assert np.array_equal(got, ref), (
            f"lower_term_to_lir min/max/{dt.__name__}: "
            f"got={got.tolist()}, ref={ref.tolist()}"
        )


def test_lower_term_mixed_signed_unsigned_subtraction() -> None:
    """``lower_term_to_lir`` promotes ``Difference`` before subtracting."""
    cases = (
        (np.int8, np.uint8, [-128, -1, -7, 5], [200, 255, 128, 3]),
        (np.int16, np.uint16, [-32768, -1, -7, 5], [50000, 65535, 32768, 3]),
        (
            np.int64,
            np.uint64,
            [-(1 << 63), -1, -7, 5],
            [1 << 63, (1 << 64) - 1, 1 << 62, 3],
        ),
        (
            np.uint64,
            np.int64,
            [1 << 63, (1 << 64) - 1, 1 << 62, 3],
            [-(1 << 63), -1, -7, 5],
        ),
        (
            np.int32,
            np.uint64,
            [-(1 << 31), -1, -7, 5],
            [1 << 63, (1 << 64) - 1, 10, 3],
        ),
        (np.int8, np.uint64, [-128, -1, -7, 5], [1 << 63, (1 << 64) - 1, 10, 3]),
    )
    for dt_a, dt_b, av, bv in cases:
        res_dt = np.result_type(dt_a, dt_b)
        src = (
            "n, = dims('n')\n"
            "@kernel\n"
            f"def k_sub_{dt_a.__name__}_{dt_b.__name__}("
            "a: Arr[Fin[n], dt_a], b: Arr[Fin[n], dt_b], y: Arr[Fin[n], res_dt]):\n"
            "    for i in a.dom:\n"
            "        y[i] = a[i] - b[i]\n"
        )
        kern = _exec_kernel(
            src,
            f"k_sub_{dt_a.__name__}_{dt_b.__name__}",
            {"dt_a": dt_a, "dt_b": dt_b, "res_dt": res_dt},
        )
        a_arr = np.array(av, dtype=dt_a)
        b_arr = np.array(bv, dtype=dt_b)
        ref = (a_arr - b_arr).astype(res_dt)
        fn = compile_lir_c_cached(
            lower_term_to_lir(kern.term), openmp=False, opt_level=0, native=False
        )
        got = np.zeros(len(av), dtype=res_dt)
        fn(a=a_arr.copy(), b=b_arr.copy(), y=got)
        assert np.array_equal(got, ref), (
            f"lower_term_to_lir {dt_a.__name__} - {dt_b.__name__}: "
            f"got={got.tolist()}, ref={ref.tolist()}"
        )


def test_lir_frontend_mixed_signed_unsigned_and_floordiv_mod_shifts(
    tmp_path: Path,
) -> None:
    """LIR AST frontend matches exact NumPy promotion for mixed int/uint/float."""
    cases = (
        ("int8", "uint8", [-128, -1, -7, 5], [200, 255, 128, 3], True),
        (
            "int32",
            "uint32",
            [-(1 << 31), -1, -7, 5],
            [3000000000, (1 << 32) - 1, 1 << 31, 3],
            True,
        ),
        (
            "int64",
            "uint64",
            [-(1 << 63), -1, -7, 5],
            [1 << 63, (1 << 64) - 1, 1 << 62, 3],
            False,
        ),
        ("uint64", "uint32", [1 << 63, (1 << 64) - 10, 10, 3], [5, 3, 2, 1], True),
        ("uint64", "uint64", [1 << 63, (1 << 64) - 1, 10, 3], [2, 3, 2, 1], True),
        ("float32", "int32", [1.0, 2.0, 3.0, 4.0], [16777217, -16777217, 1, 2], False),
    )
    for idx_c, (na, nb, av, bv, has_shift) in enumerate(cases):
        dt_a, dt_b = getattr(np, na), getattr(np, nb)
        res_dt = np.result_type(dt_a, dt_b)
        rows = 7 if has_shift else 5
        shift_lines = (
            "        y[5, i] = a[i] << sh[i]\n"
            "        y[6, i] = a[i] >> sh[i]\n"
            if has_shift
            else ""
        )
        mod_path = tmp_path / f"fe_mix_{idx_c}.py"
        mod_path.write_text(
            "from __future__ import annotations\n"
            "import numpy as np\n"
            "from loopty import Arr, Fin, Nat, kernel\n"
            "@kernel(non_polyhedral=True)\n"
            f"def k_fe(n: Nat, a: Arr[Fin[n], np.{na}], b: Arr[Fin[n], np.{nb}], "
            f"sh: Arr[Fin[n], np.{nb}], "
            f"y: Arr[Fin[{rows}], Fin[n], np.{res_dt.name}]):\n"
            "    for i in Fin[n]:\n"
            "        y[0, i] = a[i] + b[i]\n"
            "        y[1, i] = a[i] - b[i]\n"
            "        y[2, i] = a[i] * b[i]\n"
            "        y[3, i] = a[i] // b[i]\n"
            "        y[4, i] = a[i] % b[i]\n"
            f"{shift_lines}",
            encoding="utf-8",
        )
        spec = importlib.util.spec_from_file_location(f"fe_mix_{idx_c}", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        a_vals = np.array(av, dtype=dt_a)
        b_vals = np.array(bv, dtype=dt_b)
        sh_vals = np.array([0, 1, 2, 3], dtype=dt_b)
        with np.errstate(all="ignore"):
            expected_rows = [
                (a_vals + b_vals).astype(res_dt),
                (a_vals - b_vals).astype(res_dt),
                (a_vals * b_vals).astype(res_dt),
                (a_vals // b_vals).astype(res_dt),
                (a_vals % b_vals).astype(res_dt),
            ]
            if has_shift:
                expected_rows.extend(
                    [
                        (a_vals << sh_vals).astype(res_dt),
                        (a_vals >> sh_vals).astype(res_dt),
                    ]
                )
        ref = np.stack(expected_rows)
        lk = lower_kernel_ast_to_lir(mod.k_fe).kernel
        fn = compile_lir_c_cached(lk, openmp=False, opt_level=0, native=False)
        got = np.zeros_like(ref)
        fn(n=4, a=a_vals.copy(), b=b_vals.copy(), sh=sh_vals.copy(), y=got)
        assert np.array_equal(got, ref), (
            f"LIR frontend mismatch {na} x {nb} -> {res_dt.name}:\n"
            f"  got={got.tolist()}\n  ref={ref.tolist()}"
        )


def test_strict_readback_accepts_int_uint_float_helpers_and_refuses_tampers() -> None:
    """``verify_readback='strict'`` accepts valid integer/mixed/float helpers
    on both Loopy and LIR backends while refusing tampered helper bodies."""
    n, = dims("n")

    @kernel
    def k_i8_fused(
        x: Arr[Fin[n], np.int8],
        z: Arr[Fin[n], np.int8],
        y: Arr[Fin[6], Fin[n], np.int8],
    ):
        for i in x.dom:
            y[0, i] = x[i] + z[i]
            y[1, i] = x[i] - z[i]
            y[2, i] = x[i] - 1
            y[3, i] = abs(x[i])
            y[4, i] = lshift(x[i], z[i])
            y[5, i] = rshift(x[i], z[i])

    @kernel
    def k_u32_fdiv_mod(
        x: Arr[Fin[n], np.uint32],
        z: Arr[Fin[n], np.uint32],
        y: Arr[Fin[2], Fin[n], np.uint32],
    ):
        for i in x.dom:
            y[0, i] = x[i] // z[i]
            y[1, i] = x[i] % z[i]

    @kernel
    def k_f64_fdiv_mod(
        x: Arr[Fin[n], np.float64],
        z: Arr[Fin[n], np.float64],
        y: Arr[Fin[2], Fin[n], np.float64],
    ):
        for i in x.dom:
            y[0, i] = x[i] // z[i]
            y[1, i] = x[i] % z[i]

    @kernel
    def k_mix_i8_u8(
        a: Arr[Fin[n], np.int8],
        b: Arr[Fin[n], np.uint8],
        y: Arr[Fin[5], Fin[n], np.int16],
    ):
        for i in a.dom:
            y[0, i] = a[i] + b[i]
            y[1, i] = a[i] - b[i]
            y[2, i] = a[i] * b[i]
            y[3, i] = a[i] // b[i]
            y[4, i] = a[i] % b[i]

    @kernel
    def k_mix_i32_u32(
        a: Arr[Fin[n], np.int32],
        b: Arr[Fin[n], np.uint32],
        y: Arr[Fin[2], Fin[n], np.int64],
    ):
        for i in a.dom:
            y[0, i] = a[i] // b[i]
            y[1, i] = a[i] % b[i]

    for kern in (
        k_i8_fused,
        k_u32_fdiv_mod,
        k_f64_fdiv_mod,
        k_mix_i8_u8,
        k_mix_i32_u32,
    ):
        sched = Schedule(kern)
        for mode in ("compile", "lir", "opt_lir"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if mode == "compile":
                    fn = sched.compile(
                        verify_readback="strict",
                        openmp=False,
                        opt_level=0,
                        native=False,
                        cache=False,
                    )
                elif mode == "lir":
                    fn = sched.compile(
                        backend="lir",
                        verify_readback="strict",
                        openmp=False,
                        opt_level=0,
                        native=False,
                        cache=False,
                    )
                else:
                    fn = sched.optimize_lir().compile(
                        verify_readback="strict",
                        openmp=False,
                        opt_level=0,
                        native=False,
                        cache=False,
                    )
            assert "readback-checked" in getattr(fn, "evidence", ()), (
                f"missing readback-checked on {kern.__name__} [{mode}]"
            )

    # Tamper controls: mutating helper bodies MUST NOT be accepted!
    s_i8 = Schedule(k_i8_fused)
    c_i8 = emit_code(s_i8, "c")
    bad_rshift = c_i8.replace("return a >> b;", "return a << b;", 1)
    assert bad_rshift != c_i8
    assert not read_back(s_i8, code=bad_rshift).accepted

    s_u32 = Schedule(k_u32_fdiv_mod)
    c_u32 = emit_code(s_u32, "c")
    bad_udiv = c_u32.replace("n / d;", "n % d;", 1)
    assert bad_udiv != c_u32
    assert not read_back(s_u32, code=bad_udiv).accepted

    s_f64 = Schedule(k_f64_fdiv_mod)
    c_f64 = emit_code(s_f64, "c")
    bad_fdiv = c_f64.replace("div -= 1;", "div += 1;", 1)
    assert bad_fdiv != c_f64
    assert not read_back(s_f64, code=bad_fdiv).accepted


def test_lean_disjoint_write_witness_rejects_vacuous_and_degenerate_claims() -> None:
    """Lean-proved disjoint-write contracts reject ``Fin 0``/``Fin 1`` and
    smuggled hypotheses inside ``forall`` prefixes, accepting only exact claims."""
    bad_statements = (
        "forall i : Fin 0, j : Fin 0, i != j -> idx[i] != idx[j]",
        "forall i : Fin 1, j : Fin 1, i != j -> idx[i] != idx[j]",
        "forall (h : False), Function.Injective idx",
        "forall (h : 0 = 1), Function.Injective idx",
        "forall (h : n <= 1), Function.Injective idx",
        "forall (h : False) (i j : Nat), i != j -> idx[i] != idx[j]",
        "forall (h : 0 = 1) (i j : Nat), i != j -> idx[i] != idx[j]",
        "i, j | False |- idx[i] != idx[j]",
        "forall i != j, idx[i] != idx[j] or True",
    )
    for stmt in bad_statements:
        fact = lanky.Fact(
            id="bad_disjoint",
            kind="disjoint-writes",
            statement=stmt,
            status=lanky.Status.CERTIFIED,
            decided_by="lean4",
        )
        assert _disjoint_write_targets(fact) is None, (
            f"Vacuous/degenerate witness erroneously accepted: {stmt!r}"
        )
        with pytest.raises(LIRTransformError):
            DisjointWriteContract(loop_var="i", witness=fact, evidence="Lean-proved")

    good_statements = (
        "Function.Injective idx",
        "forall (n : Nat), Function.Injective idx",
        "forall i : Fin n, j : Fin n, i != j -> idx[i] != idx[j]",
        "forall i != j, idx[i] != idx[j]",
    )
    for stmt in good_statements:
        fact = lanky.Fact(
            id="good_disjoint",
            kind="disjoint-writes",
            statement=stmt,
            status=lanky.Status.CERTIFIED,
            decided_by="lean4",
        )
        assert _disjoint_write_targets(fact) == {"idx"}, f"Rejected valid: {stmt!r}"
        c = DisjointWriteContract.from_lanky(fact, loop_var="i")
        assert c.evidence == "Lean-proved"
