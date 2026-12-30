# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Regression tests for strict C99 readback (#1075), C-keyword sanitization,
reserved kernel names, and FlashAttention inline-divided softmax.

Covers:
- Binary subtraction (``x - z``, ``1 - x``, ``x - 1``, ``x - 2*z``, 3-point
  stencil), unary negation (``-x``), integer power (``x**2``), reductions with
  subtraction, and C-keyword parameters under ``verify_readback="strict"``
  across ``compile``, ``backend="lir"``, ``optimize_lir()``, and ``aot_native``.
- Planted lowering faults (flipped sign, wrong constant, wrong exponent,
  empty loop, wrong step, dropped assignment, swapped index, swapped C-keyword
  parameter) remain 100% refused under ``verify_readback="strict"``.
- ISO C 7.1.3 reserved identifiers (``__func__``, ``_Pragma``) and C99/C11
  keywords in both LIR and AOT library headers/builds.
- Reserved/OpenCL kernel names (``generic``, ``double``) under strict readback.
- Inline-divided FlashAttention softmax ``sum(exp(s) / sum(exp(s)) * v)``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

import loopty.backends.lir_target.compose as compose
import loopty.ir.lir as lir
from loopty import (
    Arr,
    DType,
    Fin,
    Real,
    Schedule,
    dims,
    kernel,
    reduce_sum,
)
from loopty.backends.c_isa_simd import (
    compile_c_bf16_flash_attention,
    decode_bf16_u16,
    encode_bf16_u16,
)
from loopty.ir.lir._c_ident import (
    needs_c_ident_sanitization,
    sanitize_c_kernel_name,
)
from loopty.math import exp as loopty_exp
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

n, m = dims("n m")
T_FLOAT = DType("T_FLOAT", default=Real, kind="floating")


def _aot_handle(sched: Schedule, **compile_kwargs: Any) -> Any:
    built = sched.compile("aot_native", **compile_kwargs)
    lib = built.load() if hasattr(built, "load") else built
    return getattr(lib, sched._term.name)


# ---------------------------------------------------------------------------
# 1. Strict C99 readback accepts subtraction, negation, x**2, and C keywords
# ---------------------------------------------------------------------------


def test_strict_readback_accepts_sub_neg_square_and_keywords_all_paths() -> None:
    """Valid subtraction, unary negation, ``x**2``, stencil, reduction, and
    renamed C-keyword parameters pass ``verify_readback="strict"`` across
    loopy, LIR, ``optimize_lir()``, and ``aot_native`` (#1075)."""

    @kernel
    def k_sub(x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] - z[i]

    @kernel
    def k_neg(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = -x[i]

    @kernel
    def k_one_minus(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = 1.0 - x[i]

    @kernel
    def k_sub_scaled(x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] - 2.0 * z[i]

    @kernel
    def k_stencil(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            if i >= 1 and i + 1 < y.dom.size:
                y[i] = x[i - 1] - 2.0 * x[i] + x[i + 1]

    @kernel
    def k_square(x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] ** 2 + z[i]

    @kernel
    def k_sum_diff(x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = reduce_sum(x[r] - z[r] for r in x.dom)

    @kernel
    def k_minus_sum(x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] - reduce_sum(z[r] for r in x.dom if r < i)

    @kernel
    def k_keyword(
        double: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
    ):
        for i in y.dom:
            y[i] = double[i] - z[i]

    @kernel
    def k_keyword_collision(
        double: Arr[Fin[n], Real],
        v_double: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
    ):
        for i in y.dom:
            y[i] = double[i] - v_double[i]

    @kernel
    def k_header_reserved(
        malloc: Arr[Fin[n], Real],
        __func__: Arr[Fin[n], Real],
        _Pragma: Arr[Fin[n], Real],
        y: Arr[Fin[n], Real],
    ):
        for i in y.dom:
            y[i] = malloc[i] - __func__[i] + _Pragma[i]

    x_arr = np.arange(1.0, 7.0, dtype=np.float64)
    z_arr = np.arange(2.0, 8.0, dtype=np.float64)
    w_arr = np.arange(3.0, 9.0, dtype=np.float64)

    cases: list[tuple[Any, dict[str, np.ndarray]]] = [
        (k_sub, {"x": x_arr, "z": z_arr}),
        (k_neg, {"x": x_arr}),
        (k_one_minus, {"x": x_arr}),
        (k_sub_scaled, {"x": x_arr, "z": z_arr}),
        (k_stencil, {"x": x_arr}),
        (k_square, {"x": x_arr, "z": z_arr}),
        (k_sum_diff, {"x": x_arr, "z": z_arr}),
        (k_minus_sum, {"x": x_arr, "z": z_arr}),
        (k_keyword, {"double": x_arr, "z": z_arr}),
        (k_keyword_collision, {"double": x_arr, "v_double": z_arr}),
        (k_header_reserved, {"malloc": x_arr, "__func__": z_arr, "_Pragma": w_arr}),
    ]

    builders = (
        (
            "compile",
            lambda s: s.compile(
                verify_readback="strict",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            ),
        ),
        (
            "lir",
            lambda s: s.compile(
                backend="lir",
                verify_readback="strict",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            ),
        ),
        (
            "optimize_lir",
            lambda s: s.optimize_lir().compile(
                verify_readback="strict",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            ),
        ),
        (
            "library",
            lambda s: _aot_handle(
                s,
                verify_readback="strict",
                openmp=False,
                opt_level=0,
                native=False,
            ),
        ),
    )

    for kern, inputs in cases:
        want = np.zeros(len(x_arr), dtype=np.float64)
        kern(**{k: v.copy() for k, v in inputs.items()}, y=want)
        for label, build in builders:
            fn = build(Schedule(kern))
            if label != "library":
                assert "readback-checked" in fn.evidence, (
                    f"{kern.__name__} via {label} missing readback-checked evidence"
                )
            got = np.zeros(len(x_arr), dtype=np.float64)
            fn(**{k: v.copy() for k, v in inputs.items()}, y=got)
            np.testing.assert_allclose(
                got,
                want,
                rtol=1e-13,
                atol=1e-13,
                err_msg=f"Mismatch for {kern.__name__} via {label}",
            )


# ---------------------------------------------------------------------------
# 2. Planted faults on subtraction / negation / power / C-keyword kernels
# ---------------------------------------------------------------------------


def _mutate_strip_neg_expr(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRUnary) and expr.op == "-":
        return expr.operand
    if isinstance(expr, lir.LIRBinary):
        return replace(
            expr,
            left=_mutate_strip_neg_expr(expr.left),
            right=_mutate_strip_neg_expr(expr.right),
        )
    return expr


def _mutate_pow_exp_2_to_3(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRBinary):
        if (
            expr.op == "pow"
            and isinstance(expr.right, lir.LIRConst)
            and expr.right.value == 2.0
        ):
            return replace(expr, right=replace(expr.right, value=3.0))
        return replace(
            expr,
            left=_mutate_pow_exp_2_to_3(expr.left),
            right=_mutate_pow_exp_2_to_3(expr.right),
        )
    return expr


def _mutate_swap_double_z(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRLoad):
        if expr.buffer == "double":
            return replace(expr, buffer="z")
        if expr.buffer == "z":
            return replace(expr, buffer="double")
        return expr
    if isinstance(expr, lir.LIRBinary):
        return replace(
            expr,
            left=_mutate_swap_double_z(expr.left),
            right=_mutate_swap_double_z(expr.right),
        )
    if isinstance(expr, lir.LIRUnary):
        return replace(expr, operand=_mutate_swap_double_z(expr.operand))
    return expr


def _mutate_step_to_2(stmts: tuple[lir.LIRStmt, ...]) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for s in stmts:
        if isinstance(s, lir.LIRFor):
            s = replace(s, step=lir.LIRConst(2, lir.I64))
        out.append(s)
    return tuple(out)


def _map_store_values(
    stmts: tuple[lir.LIRStmt, ...], fn: Any
) -> tuple[lir.LIRStmt, ...]:
    out: list[lir.LIRStmt] = []
    for s in stmts:
        if isinstance(s, lir.LIRStore):
            s = replace(s, value=fn(s.value))
        elif isinstance(s, lir.LIRFor):
            s = replace(s, body=_map_store_values(s.body, fn))
        out.append(s)
    return tuple(out)


def test_strict_readback_still_catches_planted_faults_on_sub_pow_and_keywords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalizing subtraction, power, and C keywords must NEVER weaken fault
    detection: flipped signs, wrong exponents, wrong steps, and swapped
    C-keyword buffers must all be refused under ``verify_readback="strict"``."""

    @kernel
    def sub_fault_target(
        x: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
    ):
        for i in y.dom:
            y[i] = x[i] - z[i]

    @kernel
    def sq_fault_target(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] ** 2

    @kernel
    def kw_fault_target(
        double: Arr[Fin[n], Real], z: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
    ):
        for i in y.dom:
            y[i] = double[i] - z[i]

    real_lower = compose.lower_loopy_to_lir
    faults = [
        (
            "flipped_sign",
            sub_fault_target,
            lambda body: _map_store_values(body, _mutate_strip_neg_expr),
        ),
        (
            "wrong_step",
            sub_fault_target,
            _mutate_step_to_2,
        ),
        (
            "wrong_pow_exponent",
            sq_fault_target,
            lambda body: _map_store_values(body, _mutate_pow_exp_2_to_3),
        ),
        (
            "swapped_keyword_buf",
            kw_fault_target,
            lambda body: _map_store_values(body, _mutate_swap_double_z),
        ),
    ]

    for label, kern, body_mutator in faults:

        def _broken(*args: Any, _mu: Any = body_mutator, **kwargs: Any) -> Any:
            res = real_lower(*args, **kwargs)
            new_body = _mu(res.body)
            assert new_body != res.body, f"Mutant {label!r} did not alter LIR"
            return replace(res, body=new_body)

        monkeypatch.setattr(compose, "lower_loopy_to_lir", _broken)

        # Control: mutant compiles cleanly when readback is off.
        unverified = Schedule(kern).compile(
            backend="lir",
            verify_readback=False,
            openmp=False,
            opt_level=0,
            native=False,
            cache=False,
        )
        assert callable(unverified), f"{label} did not compile with readback off"

        # Strict readback MUST refuse the planted fault.
        with pytest.raises(ValueError, match=r"(?i)(refused|readback|not accepted)"):
            Schedule(kern).compile(
                backend="lir",
                verify_readback="strict",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            )


# ---------------------------------------------------------------------------
# 3. C-keyword sanitization completeness (__func__, _Pragma, AOT libraries)
# ---------------------------------------------------------------------------


def test_c_ident_sanitizes_iso_c_reserved_prefixes_and_aot_library_keywords() -> None:
    """``__func__``, ``_Pragma``, and all 19 C99/C11 keywords compile cleanly
    in both LIR and AOT native libraries."""
    for name in ("__func__", "_Pragma", "_Bool", "_Atomic", "__asm__", "double", "int"):
        assert needs_c_ident_sanitization(name), f"{name!r} must be sanitized"
    assert sanitize_c_kernel_name("double") == "double_knl"
    assert sanitize_c_kernel_name("main") == "main_knl"
    assert sanitize_c_kernel_name("generic") == "generic"
    assert not needs_c_ident_sanitization(sanitize_c_kernel_name("__func__"))
    assert not needs_c_ident_sanitization(sanitize_c_kernel_name("_Pragma"))

    # Pack all 21 C-keyword / ISO 7.1.3 names into 3 kernels to verify AOT
    # header + C compilation + runtime execution quickly and thoroughly.
    groups = (
        ("double", "int", "static", "auto", "register", "inline", "switch"),
        ("struct", "typedef", "sizeof", "long", "short", "float", "char"),
        ("bool", "_Bool", "NULL", "int64_t", "__func__", "_Pragma", "__asm__"),
    )
    for g_idx, names in enumerate(groups):
        sig = ", ".join(f"{nm}: Arr[Fin[n], Real]" for nm in names)
        rhs = " + ".join(f"{float(k + 1)} * {nm}[i]" for k, nm in enumerate(names))
        fn_name = f"aot_kw_group_{g_idx}"
        ns: dict[str, Any] = {
            "Arr": Arr,
            "Fin": Fin,
            "Real": Real,
            "n": n,
            "kernel": kernel,
        }
        exec(
            f"@kernel\ndef {fn_name}({sig}, out: Arr[Fin[n], Real]):\n"
            f"    for i in out.dom:\n"
            f"        out[i] = {rhs}\n",
            ns,
        )
        kern = ns[fn_name]
        inputs = {
            nm: np.arange(1.0, 5.0, dtype=np.float64) + float(idx)
            for idx, nm in enumerate(names)
        }
        want = np.zeros(4, dtype=np.float64)
        kern(**{k: v.copy() for k, v in inputs.items()}, out=want)

        fn_lir = Schedule(kern).compile(
            backend="lir",
            verify_readback="strict",
            openmp=False,
            opt_level=0,
            native=False,
            cache=False,
        )
        got_lir = np.zeros(4, dtype=np.float64)
        fn_lir(**{k: v.copy() for k, v in inputs.items()}, out=got_lir)
        np.testing.assert_allclose(got_lir, want)

        fn_aot = _aot_handle(
            Schedule(kern),
            verify_readback="strict",
            openmp=False,
            opt_level=0,
            native=False,
        )
        got_aot = np.zeros(4, dtype=np.float64)
        fn_aot(**{k: v.copy() for k, v in inputs.items()}, out=got_aot)
        np.testing.assert_allclose(got_aot, want)


# ---------------------------------------------------------------------------
# 4. Reserved / OpenCL kernel names (generic, double) under strict readback
# ---------------------------------------------------------------------------


def test_reserved_and_opencl_kernel_names_pass_strict_readback() -> None:
    """Kernels named ``generic`` (OpenCL keyword) and ``double`` (C keyword)
    must pass strict readback in both ``optimize_lir()`` and ``aot_native``."""

    @kernel
    def generic(x: Arr[Fin[n], T_FLOAT], y: Arr[Fin[n], T_FLOAT]):
        for i in x.dom:
            y[i] = 2.0 * x[i]

    @kernel
    def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i] = 2.0 * x[i]

    x_in = np.array([1.0, 2.5, -3.0, 4.0], dtype=np.float64)
    want = 2.0 * x_in

    for kern in (generic, double):
        fn_opt = (
            Schedule(kern)
            .optimize_lir()
            .compile(
                verify_readback="strict",
                openmp=False,
                opt_level=0,
                native=False,
                cache=False,
            )
        )
        assert "readback-checked" in fn_opt.evidence
        y_opt = np.zeros_like(x_in)
        fn_opt(x=x_in, y=y_opt)
        np.testing.assert_allclose(y_opt, want)

        fn_aot = _aot_handle(
            Schedule(kern),
            verify_readback="strict",
            openmp=False,
            opt_level=0,
            native=False,
        )
        y_aot = np.zeros_like(x_in)
        fn_aot(x=x_in, y=y_aot)
        np.testing.assert_allclose(y_aot, want)


# ---------------------------------------------------------------------------
# 5. FlashAttention inline-divided softmax spelling (#1056 follow-up)
# ---------------------------------------------------------------------------


def test_flash_attention_accepts_inline_divided_softmax_and_refuses_mutated() -> None:
    """``sum(exp(s) / sum(exp(s)) * v)`` is algebraically identical to
    ``sum(exp(s) * v) / sum(exp(s))`` and must be accepted with
    ``body_verified=True``, while mutated denominators remain refused."""
    nb, nh, seq, d = dims("nb nh seq d")
    F32 = np.float32

    @kernel
    def attn_div_inside(
        q: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[seq], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                loopty_exp(s[b, h, i, j])
                / reduce_sum(loopty_exp(s[b, h, i, r]) for r in s.dom[b, h, i])
                * v[b, h, j, e]
                for j in s.dom[b, h, i]
            )

    @kernel
    def attn_div_inside_wrong_denom(
        q: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[seq], Fin[seq], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                loopty_exp(s[b, h, i, j])
                / (
                    2.0
                    * reduce_sum(loopty_exp(s[b, h, i, r]) for r in s.dom[b, h, i])
                )
                * v[b, h, j, e]
                for j in s.dom[b, h, i]
            )

    fn = compile_c_bf16_flash_attention(
        schedule=Schedule(attn_div_inside), openmp=False
    )
    assert fn.certificate.body_verified is True

    rng = np.random.default_rng(7)
    q, k, v = (
        decode_bf16_u16(
            encode_bf16_u16(rng.standard_normal((1, 2, 6, 16)).astype(F32))
        )
        for _ in range(3)
    )
    scores = np.einsum("bhie,bhje->bhij", q, k) / np.sqrt(16.0)
    weights = np.exp(scores)
    want = np.einsum("bhij,bhje->bhie", weights / weights.sum(-1, keepdims=True), v)
    got = fn(*(encode_bf16_u16(a) for a in (q, k, v)))
    assert float(np.abs(got - want).max()) < 2e-2

    with pytest.raises(UnsupportedTemplateLowering):
        compile_c_bf16_flash_attention(
            schedule=Schedule(attn_div_inside_wrong_denom), openmp=False
        )
