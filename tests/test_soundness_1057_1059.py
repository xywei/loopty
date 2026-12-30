# SPDX-License-Identifier: MIT
"""Regression tests for soundness issues #1057, #1058, and #1059.

- #1057: ``Schedule.compile()`` must never silently fall back to ``compiled()``
  while dropping ``verify_readback``, ``certify=True``, ``extra_flags``, or
  ``explicit_cc``; and missing ``explicit_cc`` must never silently use another
  compiler.
- #1058: ``backend="lir"`` C99 readback (``verify_readback="strict"`` / ``True``)
  must verify generated C against the original ``Schedule`` / ``Term``, catching
  any ``Schedule -> LIR`` lowering fault (empty loops, wrong bounds, wrong
  constants).
- #1059: ``compile(certify=True)`` (loopy, LIR, and AOT) must never record
  ``"Lean-proved"`` when Lean did not actually run (e.g. 0-step schedules or
  machines without ``lean``), and ``DisjointWriteContract(..., evidence="Lean-proved")``
  must require a certified Lean witness.
"""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import lanky
import numpy as np
import pytest

import loopty.backends.lir_target.compose as compose
import loopty.ir.lir as lir
from loopty import (
    Arr,
    DType,
    Fin,
    Nat,
    Real,
    Schedule,
    aot,
    dims,
    kernel,
    reduce_sum,
    region,
)
from loopty.backends.compiled import PolymorphicCompiled
from loopty.backends.native_c import NativeCUnavailableError, find_c_compiler
from loopty.ir.lir_schedule import DisjointWriteContract, LIRTransformError
from loopty.verify.c_readback import verify_c_readback

(_n, _m) = dims("n m")
_T = DType("T", default=Real, kind="floating")


@kernel
def _generic_double(x: Arr[Fin[_n], _T], y: Arr[Fin[_n], _T]):
    for i in x.dom:
        y[i] = 2 * x[i]


@kernel
def _plain_double(x: Arr[Fin[_n], Real], y: Arr[Fin[_n], Real]):
    for i in x.dom:
        y[i] = 2 * x[i]


@kernel
def _matvec(
    A: Arr[Fin[_m], Fin[_n], Real],
    x: Arr[Fin[_n], Real],
    y: Arr[Fin[_m], Real],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


@kernel
def _sub_kernel(x: Arr[Fin[_n], Real], out: Arr[Fin[_n], Real]):
    t = Arr.zeros_like(x)
    for i in x.dom:
        t[i] = 2.0 * x[i]
    for j in out.dom:
        out[j] = t[j] + 1.0


@kernel
def _shift_kernel(
    x: Arr[Fin[_n], Real],
    a: Arr[Fin[_n], Real],
    b: Arr[Fin[_n], Real],
):
    for i in a.dom:
        a[i] = 3.0 * x[i] - 0.5
    for j in b.dom:
        b[j] = a[j] + 2.0


# ---------------------------------------------------------------------------
# #1057: No silent fallback from compile() to compiled() dropping strict/flags
# ---------------------------------------------------------------------------


class TestIssue1057CompileFallbackAndExplicitCC:
    def test_generic_compile_refuses_dropping_strict_flags(self) -> None:
        # Plain kernel compiles with strict readback & certify cleanly.
        f_plain = Schedule(_plain_double).compile(
            verify_readback="strict", certify=True, openmp=False, cache=False
        )
        assert "readback-checked" in f_plain.evidence

        # Generic DType kernel MUST refuse instead of silently falling back to
        # PolymorphicCompiled and dropping verify_readback / certify / extra_flags.
        with pytest.raises(ValueError, match="specialize"):
            Schedule(_generic_double).compile(
                verify_readback="strict", certify=True, openmp=False
            )

        with pytest.raises(ValueError, match="verify_readback"):
            Schedule(_generic_double).compile(verify_readback=True)

        with pytest.raises(ValueError, match="certify=True"):
            Schedule(_generic_double).compile(certify=True)

        with pytest.raises(ValueError, match="extra_flags"):
            Schedule(_generic_double).compile(
                extra_flags=("-fno-such-flag-at-all",)
            )

        with pytest.raises(ValueError, match="explicit_cc"):
            Schedule(_generic_double).compile(explicit_cc="/no/such/cc")

    def test_specialized_generic_compiles_and_rejects_bogus_flag(self) -> None:
        spec = _generic_double.specialize({_T: Real})
        fn = Schedule(spec).compile(
            verify_readback="strict", openmp=False, cache=False
        )
        assert "readback-checked" in fn.evidence
        x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        y = np.zeros_like(x)
        fn(x=x, y=y)
        np.testing.assert_allclose(y, 2.0 * x)

        with pytest.raises(RuntimeError):
            Schedule(spec).compile(
                extra_flags=("-fno-such-flag-at-all",), cache=False
            )

    def test_plain_generic_compile_without_strict_flags_still_works(self) -> None:
        f = Schedule(_generic_double).compile()
        assert isinstance(f, PolymorphicCompiled)
        x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        y = np.zeros_like(x)
        f(x=x, y=y)
        np.testing.assert_allclose(y, 2.0 * x)

    def test_nonexistent_explicit_cc_never_silently_uses_other_compiler(self) -> None:
        assert find_c_compiler("/no/such/cc") is None

        with pytest.raises(FileNotFoundError, match="/no/such/cc"):
            Schedule(_plain_double).compile(
                explicit_cc="/no/such/cc", openmp=False, cache=False
            )

        with pytest.raises(FileNotFoundError, match="/no/such/cc"):
            Schedule(_plain_double).compile(
                backend="lir", explicit_cc="/no/such/cc", openmp=False, cache=False
            )

        with pytest.raises(NativeCUnavailableError, match="/no/such/cc"):
            Schedule(_plain_double).compile_c(explicit_cc="/no/such/cc")


# ---------------------------------------------------------------------------
# #1058: backend="lir" strict C readback checks original Term/Schedule
# ---------------------------------------------------------------------------


def _empty_loops(body: tuple[lir.LIRStmt, ...]) -> tuple[lir.LIRStmt, ...]:
    out = []
    for s in body:
        if isinstance(s, lir.LIRFor):
            s = replace(s, stop=s.start)
        elif hasattr(s, "body"):
            s = replace(s, body=_empty_loops(s.body))
        elif hasattr(s, "then_body"):
            s = replace(s, then_body=_empty_loops(s.then_body))
        out.append(s)
    return tuple(out)


def _corrupt_const_2_to_3(expr: lir.LIRExpr) -> lir.LIRExpr:
    if isinstance(expr, lir.LIRConst) and expr.value == 2.0:
        return replace(expr, value=3.0)
    if isinstance(expr, lir.LIRBinary):
        return replace(
            expr,
            left=_corrupt_const_2_to_3(expr.left),
            right=_corrupt_const_2_to_3(expr.right),
        )
    return expr


def _corrupt_stmts_const(body: tuple[lir.LIRStmt, ...]) -> tuple[lir.LIRStmt, ...]:
    out = []
    for s in body:
        if isinstance(s, lir.LIRFor):
            s = replace(s, body=_corrupt_stmts_const(s.body))
        elif isinstance(s, lir.LIRStore):
            s = replace(s, value=_corrupt_const_2_to_3(s.value))
        elif hasattr(s, "body"):
            s = replace(s, body=_corrupt_stmts_const(s.body))
        out.append(s)
    return tuple(out)


class TestIssue1058LIRStrictReadbackAgainstOrigin:
    def test_empty_loop_lowering_fault_is_refused_verbatim(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = compose.lower_loopy_to_lir

        def broken(*args, **kwargs):
            result = real(*args, **kwargs)
            return replace(result, body=_empty_loops(result.body))

        monkeypatch.setattr(compose, "lower_loopy_to_lir", broken)

        # Verbatim #1058 reproducer: strict readback MUST refuse empty loops.
        with pytest.raises(ValueError, match="REFUSED"):
            Schedule(_plain_double).compile(
                backend="lir", verify_readback="strict", openmp=False, cache=False
            )

        # Non-strict verify_readback=True also refuses semantic mismatches.
        with pytest.raises(ValueError, match="REFUSED"):
            Schedule(_plain_double).compile(
                backend="lir", verify_readback=True, openmp=False, cache=False
            )

        # Transformed schedule with empty loops MUST also be refused.
        with pytest.raises(ValueError, match="REFUSED"):
            Schedule(_plain_double).split(_plain_double.i, 8).compile(
                backend="lir", verify_readback="strict", openmp=False, cache=False
            )

    def test_wrong_constant_lowering_fault_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = compose.lower_loopy_to_lir

        def wrong_const(*args, **kwargs):
            result = real(*args, **kwargs)
            return replace(result, body=_corrupt_stmts_const(result.body))

        monkeypatch.setattr(compose, "lower_loopy_to_lir", wrong_const)

        with pytest.raises(ValueError, match="REFUSED"):
            Schedule(_plain_double).compile(
                backend="lir", verify_readback="strict", openmp=False, cache=False
            )

    def test_zero_loopy_term_readback_still_catches_empty_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Even if Schedule-level read_back is unavailable (zero-loopy mode),
        # untransformed LIR readback checks against independent lower_term_to_lir.
        real = compose.lower_loopy_to_lir
        good_lir = real(Schedule(_plain_double), verify=True)
        bad_lir = replace(good_lir, body=_empty_loops(good_lir.body))
        bad_c = lir.emit_c(bad_lir, openmp=False, simd=False, unroll_pragmas=False)

        import loopty.verify.read_back as rb_mod

        def _raise_import(*args, **kwargs):
            raise ImportError("simulated zero-loopy environment")

        monkeypatch.setattr(rb_mod, "read_back", _raise_import)
        rep = verify_c_readback(
            bad_lir,
            bad_c,
            original_term=_plain_double.term,
            schedule=Schedule(_plain_double),
        )
        assert rep.verdict == "refused", rep

    def test_clean_lir_schedules_pass_strict_readback(self) -> None:
        rng = np.random.default_rng(1058)
        x = rng.standard_normal(17)

        for sched in (
            Schedule(_plain_double),
            Schedule(_plain_double).split(_plain_double.i, 8),
        ):
            fn = sched.compile(
                backend="lir", verify_readback="strict", openmp=False, cache=False
            )
            assert "readback-checked" in fn.evidence
            y = np.zeros_like(x)
            fn(x=x, y=y)
            np.testing.assert_allclose(y, 2.0 * x)

        fn_mv = Schedule(_matvec).compile(
            backend="lir", verify_readback="strict", openmp=False, cache=False
        )
        assert "readback-checked" in fn_mv.evidence
        A = rng.standard_normal((5, 17))
        y_mv = np.zeros(5)
        fn_mv(A=A, x=x, y=y_mv)
        np.testing.assert_allclose(y_mv, A @ x, atol=1e-12)

        fn_sub = (
            Schedule(_sub_kernel)
            .substitute(_sub_kernel.t)
            .compile(backend="lir", verify_readback="strict", openmp=False, cache=False)
        )
        assert "readback-checked" in fn_sub.evidence
        out_sub = np.zeros_like(x)
        fn_sub(x=x, out=out_sub)
        np.testing.assert_allclose(out_sub, 2.0 * x + 1.0, atol=1e-12)

        fn_shift = (
            Schedule(_shift_kernel)
            .fuse(_shift_kernel.i, _shift_kernel.j, shift=1)
            .compile(backend="lir", verify_readback="strict", openmp=False, cache=False)
        )
        assert "readback-checked" in fn_shift.evidence
        a = np.zeros_like(x)
        b = np.zeros_like(x)
        fn_shift(x=x, a=a, b=b)
        np.testing.assert_allclose(a, 3.0 * x - 0.5, atol=1e-12)
        np.testing.assert_allclose(b, 3.0 * x + 1.5, atol=1e-12)


# ---------------------------------------------------------------------------
# #1059: compile(certify=True) never records "Lean-proved" when Lean did not run
# ---------------------------------------------------------------------------


class TestIssue1059LeanProvedEvidenceHonesty:
    def test_zero_step_schedule_without_lean_never_claims_lean_proved(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        real_which = shutil.which

        def no_lean(cmd: str, *args, **kwargs):
            if cmd == "lean":
                return None
            return real_which(cmd, *args, **kwargs)

        monkeypatch.setattr(shutil, "which", no_lean)
        assert shutil.which("lean") is None

        # Default loopy backend: 0-step schedule must NOT record "Lean-proved".
        fn_loopy = Schedule(_plain_double).compile(
            certify=True, openmp=False, cache=False
        )
        assert "Lean-proved" not in fn_loopy.evidence
        assert "ISL-decided" in fn_loopy.evidence

        # LIR backend: 0-step schedule must NOT record "Lean-proved".
        fn_lir = Schedule(_plain_double).compile(
            backend="lir", certify=True, openmp=False, cache=False
        )
        assert "Lean-proved" not in fn_lir.evidence
        assert "ISL-decided" in fn_lir.evidence

        # AOT builder: 0-step schedule must NOT record "Lean-proved".
        art = aot.build_library(
            [Schedule(_plain_double)],
            tmp_path / "aot_no_lean",
            name="aot_no_lean",
            openmp=False,
            certify=True,
            verify_readback="strict",
        )
        ke = art.manifest.kernels[0]
        assert "Lean-proved" not in ke.evidence_labels
        assert ke.lean_certified is None
        assert ke.lean_evidence_label == "no-steps"

        # With an actual step and no Lean on PATH, certify=True MUST raise.
        s_split = Schedule(_plain_double).split(_plain_double.i, 8)
        with pytest.raises(RuntimeError, match="Lean certification"):
            s_split.compile(certify=True, openmp=False, cache=False)
        with pytest.raises(RuntimeError, match="Lean certification"):
            s_split.compile(backend="lir", certify=True, openmp=False, cache=False)

    def test_zero_step_schedule_even_with_lean_available_not_lean_proved(self) -> None:
        # Even if lean exists on PATH, 0 steps means Lean was never invoked.
        fn = Schedule(_plain_double).compile(certify=True, openmp=False, cache=False)
        assert "Lean-proved" not in fn.evidence

    def test_disjoint_write_contract_refuses_unwitnessed_lean_proved(self) -> None:
        # Without a witness, claiming "Lean-proved" MUST be refused!
        with pytest.raises(LIRTransformError, match="Lean-proved"):
            DisjointWriteContract(loop_var="i", evidence="Lean-proved")

        with pytest.raises(LIRTransformError, match="ISL-decided"):
            DisjointWriteContract(loop_var="i", evidence="ISL-decided")

        # An unproved lanky.Claim cannot forge "Lean-proved"!
        @lanky.claim
        def unproved_disjoint(n: lanky.Nat) -> lanky.Prop:  # pragma: no cover
            return n >= 0

        with pytest.raises(LIRTransformError, match="Lean-proved"):
            DisjointWriteContract(
                loop_var="i",
                witness=unproved_disjoint,
                evidence="Lean-proved",
            )

        # A certified Lean lanky.Fact is honestly accepted as "Lean-proved".
        cert_fact = lanky.Fact(
            id="disjoint_lean_cert",
            kind="disjoint-writes",
            statement="forall i != j, idx[i] != idx[j]",
            status=lanky.Status.CERTIFIED,
            decided_by="lean4",
        )
        c_ok = DisjointWriteContract.from_lanky(cert_fact, loop_var="i")
        assert c_ok.evidence == "Lean-proved"

    def test_on_region_zero_step_certify_without_lean_never_claims_lean_proved(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        real_which = shutil.which

        def no_lean(cmd: str, *args, **kwargs):
            if cmd == "lean":
                return None
            return real_which(cmd, *args, **kwargs)

        monkeypatch.setattr(shutil, "which", no_lean)
        assert shutil.which("lean") is None

        @kernel(non_polyhedral=True)
        def double_it(x: Arr[Fin[_n], Real], y: Arr[Fin[_n], Real]):
            for i in x.dom:
                y[i] = 2.0 * x[i]

        @kernel(non_polyhedral=True)
        def double_region(
            n: Nat,
            x: Arr[Fin[n], Real],  # noqa: F821
            y: Arr[Fin[n], Real],  # noqa: F821
        ) -> None:
            with region("core"):
                for i in Fin[n]:
                    y[i] = 2.0 * x[i]

        x = np.array([1.5, -2.0, 4.0], dtype=np.float64)

        # Exact reproducer: auto-discovered region with outline=True, 0 steps, lean=None
        fn_auto = (
            Schedule(double_it)
            .on_region("i:y", lambda sub: sub, certify=True, outline=True)
            .compile(openmp=False, cache=False)
        )
        assert "Lean-proved" not in fn_auto.evidence
        assert "structural-checked" in fn_auto.evidence
        y = np.zeros_like(x)
        fn_auto(x=x, y=y)
        np.testing.assert_allclose(y, 2.0 * x)

        # Explicit named region: both outline=False and outline=True, 0 steps, lean=None
        for outline in (False, True):
            fn_reg = (
                Schedule(double_region)
                .on_region("core", lambda sub: sub, certify=True, outline=outline)
                .compile(openmp=False, cache=False)
            )
            assert "Lean-proved" not in fn_reg.evidence
            assert "structural-checked" in fn_reg.evidence
            y = np.zeros_like(x)
            fn_reg(x=x, y=y)
            np.testing.assert_allclose(y, 2.0 * x)

            # With an actual step and no Lean on PATH, certify=True MUST raise.
            with pytest.raises(RuntimeError, match="Lean certification"):
                Schedule(double_region).on_region(
                    "core",
                    lambda sub: sub.split(sub.i, 4),
                    certify=True,
                    outline=outline,
                )
