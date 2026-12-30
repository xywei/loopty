# SPDX-License-Identifier: MIT
"""Tests for end-to-end StageBundle precision-budget propagation and
compile-time catastrophic-cancellation linting.
"""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from lanky.diagnose import audit_cancellation
from lanky.ir import Var as LankyVar
from lanky.ledger import Status
from lanky.proof_ir import (
    bernstein_ellipse_bound,
    multipole_truncation_bound,
)

import loopty
from loopty import (
    Arr,
    Fin,
    LIRSchedule,
    PrecisionBudget,
    PrecisionBudgetError,
    PrecisionReport,
    Real,
    Schedule,
    StageBundle,
    dims,
    kernel,
    lint_numerics,
    propagate_precision_budget,
    reduce_sum,
    verify_numerics,
)
from loopty.ir.lir import (
    F64,
    I64,
    LIRBinary,
    LIRCall,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
)
from loopty.math import cos, cosh, exp, expm1, log, log1p, sin, sinh, sqrt
from loopty.verify.numeric_lint import (
    NUMERIC_LINT_RULES,
    NumericLintError,
    NumericLintFinding,
    NumericLintReport,
)

# ---------------------------------------------------------------------------
# 1. End-to-End StageBundle Precision-Budget Propagation
# ---------------------------------------------------------------------------


def test_cross_stage_fp16_to_fp32_raises_precision_budget_error() -> None:
    """An fp16 input flowing into an fp32 reduction stage violates target_tol=1e-5."""
    m, n = dims("m n")

    @kernel
    def unpack_density(
        leaf_density: Arr[Fin[n], Real],
        tmp: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            tmp[i] = leaf_density[i] * 1.0

    @kernel
    def eval_potential(
        mat: Arr[Fin[m], Fin[n], Real],
        tmp: Arr[Fin[n], Real],
        potential: Arr[Fin[m], Real],
    ) -> None:
        for i in Fin[m]:
            potential[i] = reduce_sum(mat[i, j] * tmp[j] for j in Fin[n])

    s_unpack = Schedule(unpack_density).precision(
        {"leaf_density": "fp16", "tmp": "fp32"}, strict=False
    )
    s_eval = Schedule(eval_potential).precision("fp32", strict=False)

    bundle = StageBundle(
        {"unpack": s_unpack, "eval": s_eval},
        name="fmm_fp16_trap",
        target_tol=1e-5,
    )

    with pytest.raises(PrecisionBudgetError) as exc_info:
        bundle.compile()

    err = exc_info.value
    msg = str(err)
    assert "leaf_density" in msg
    assert "eval" in msg
    assert "u_16" in msg
    assert "1.000e-05" in msg
    assert err.array_name == "leaf_density"
    assert err.target_tol == pytest.approx(1e-5)
    assert err.effective_floor is not None
    assert err.effective_floor >= 2.0**-11
    assert err.fact is not None
    assert err.fact.status is Status.REFUTED
    assert isinstance(err.report, PrecisionReport)
    assert not err.report.passed
    # Propagated floor on downstream fp32 output reflects upstream u_16.
    pot_floor = err.report.array_floors["potential"]
    assert pot_floor.origin_array == "leaf_density"
    assert pot_floor.origin_fmt == "fp16"
    assert pot_floor.effective_floor > 2.0**-11


def test_explicit_flows_and_input_formats_propagate_across_renamed_buffers() -> None:
    """Host-quantized fp16 input propagates across explicit stage flow edges."""
    n = dims("n")[0]

    @kernel
    def stage_a(src: Arr[Fin[n], Real], dst: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            dst[i] = src[i] + 1.0

    @kernel
    def stage_b(x_in: Arr[Fin[n], Real], y_out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            y_out[i] = x_in[i] * 2.0

    @kernel
    def independent_fp64(a: Arr[Fin[n], Real], b: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            b[i] = a[i] * 3.0

    bundle = StageBundle(
        {
            "stage_a": Schedule(stage_a).precision("fp32", strict=False),
            "stage_b": Schedule(stage_b).precision("fp32", strict=False),
            "indep": Schedule(independent_fp64),
        },
        name="renamed_flow_bundle",
    ).with_precision_budget(
        target_tol=1e-5,
        input_formats={"stage_a.src": "fp16"},
        flows=[("stage_a.dst", "stage_b.x_in")],
        strict=False,
    )

    rep = bundle.precision_report(strict=False)
    assert not rep.passed
    assert rep.array_floors["stage_b.y_out"].origin_array == "src"
    assert rep.array_floors["stage_b.y_out"].origin_fmt == "fp16"
    assert rep.array_floors["stage_b.y_out"].effective_floor == pytest.approx(2.0**-11)
    # Independent fp64 stage stays at u_64 and passes.
    assert rep.stage_map()["indep"].passed
    assert rep.array_floors["indep.b"].effective_floor == pytest.approx(2.0**-53)

    # Strict compilation refuses the bundle.
    strict_bundle = bundle.with_precision_budget(
        target_tol=1e-5,
        input_formats={"stage_a.src": "fp16"},
        flows=[("stage_a.dst", "stage_b.x_in")],
        strict=True,
    )
    with pytest.raises(PrecisionBudgetError) as exc_info:
        strict_bundle.compile()
    assert "stage_b" in str(exc_info.value)
    assert "u_16" in str(exc_info.value)


def test_condition_factor_amplification_catches_borderline_stage() -> None:
    """Stage condition factor amplifies upstream rounding floor across stages."""
    n = dims("n")[0]

    @kernel
    def prep(x: Arr[Fin[n], Real], mid: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            mid[i] = x[i] + 0.5

    @kernel
    def solve(mid: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = mid[i] * 2.0

    # fp32 unit roundoff is ~5.96e-8 (passes 1e-6 unamplified, fails at cond=100).
    s1 = Schedule(prep).precision("fp32", strict=False)
    s2 = Schedule(solve).precision("fp32", strict=False)

    rep_ok = propagate_precision_budget(
        {"prep": s1, "solve": s2},
        PrecisionBudget(target_tol=1e-6, cond_factors={"solve": 1.0}),
    )
    assert rep_ok.passed
    assert rep_ok.effective_floor == pytest.approx(2.0**-24)

    with pytest.raises(PrecisionBudgetError) as exc_info:
        propagate_precision_budget(
            {"prep": s1, "solve": s2},
            PrecisionBudget(target_tol=1e-6, cond_factors={"solve": 100.0}),
        )
    assert exc_info.value.stage_name == "solve"
    assert exc_info.value.effective_floor == pytest.approx(100.0 * 2.0**-24)


def test_lanky_error_budget_cert_and_cond_bound_cert_integration() -> None:
    """Wire lanky ErrorBudgetCert and CondBoundCert into StageBundle budget."""
    m, n = dims("m n")

    @kernel
    def m2l_eval(
        kmat: Arr[Fin[m], Fin[n], Real],
        src: Arr[Fin[n], Real],
        dst: Arr[Fin[m], Real],
    ) -> None:
        for i in Fin[m]:
            dst[i] = reduce_sum(kmat[i, j] * src[j] for j in Fin[n])

    s_f32 = Schedule(m2l_eval).precision("fp32", strict=False)
    s_f64 = Schedule(m2l_eval)

    # 1. Tight multipole truncation cert (order=20 -> ~9.5e-7) + fp32 (K=16 -> ~9.5e-7)
    tight_cert = multipole_truncation_bound(Fraction(1, 2), order=20, M_bound=1)
    budget_ok = PrecisionBudget(
        target_tol=1e-5,
        certs={"m2l": tight_cert},
        sizes={"n": 16},
    )
    bundle_ok = StageBundle(
        {"m2l": s_f32}, name="m2l_certified_ok", precision_budget=budget_ok
    )
    comp = bundle_ok.compile()
    assert comp.precision_report.passed
    assert comp.precision_floor <= 1e-5
    assert comp.stage_precision_report("m2l").reduction_length == 16
    assert len(comp.precision_report.lanky_certificates) == 1
    assert comp.precision_report.lanky_certificates[0].status == "proved"

    # 2. Coarse ErrorBudgetCert exceeds target_tol even with fp64 arithmetic
    coarse_cert = bernstein_ellipse_bound(Fraction(3, 2), degree=5, M_bound=1)
    assert coarse_cert.bound_float > 1e-3
    budget_bad = PrecisionBudget(
        target_tol=1e-5,
        certs={"m2l": coarse_cert},
        sizes={"n": 16},
    )
    with pytest.raises(PrecisionBudgetError) as exc_info:
        StageBundle(
            {"m2l": s_f64}, name="m2l_coarse_cert", precision_budget=budget_bad
        ).compile()
    assert "cert_bound=" in str(exc_info.value)

    # 3. CondBoundCert from lanky.diagnose.audit_cancellation amplifies rounding floor
    # a - b on a in [10, 10.1], b in [9.9, 10] hits zero crossing -> unbounded cond!
    cond_cert = audit_cancellation(
        LankyVar("a") - LankyVar("b"),
        {
            "a": (Fraction(10, 1), Fraction(101, 10)),
            "b": (Fraction(99, 10), Fraction(10, 1)),
        },
    )
    assert not cond_cert.cancellation_free
    with pytest.raises(PrecisionBudgetError):
        propagate_precision_budget(
            {"m2l": s_f64},
            PrecisionBudget(target_tol=1e-6, certs={"m2l": cond_cert}),
        )


def test_compiled_stage_bundle_always_exposes_precision_report_across_cache_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CompiledStageBundle exposes precision_report on cold compile & cache hit."""
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    n = dims("n")[0]

    @kernel
    def scale_f32(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = x[i] * 2.0

    s = Schedule(scale_f32).precision("fp32", strict=False)
    b1 = StageBundle({"scale": s}, name="cached_prec_bundle")
    c1 = b1.compile()
    assert isinstance(c1.precision_report, PrecisionReport)
    assert c1.precision_report.passed
    assert c1.precision_floor == pytest.approx(2.0**-24)
    # JSON export round-trips cleanly.
    payload = json.loads(json.dumps(c1.precision_report.to_dict()))
    assert payload["name"] == "cached_prec_bundle"
    assert "array_floors" in payload

    # Re-compiling from disk cache still exposes precision_report and enforces budget!
    b2 = StageBundle({"scale": s}, name="cached_prec_bundle")
    c2 = b2.compile()
    assert c2.cache_hit
    assert isinstance(c2.precision_report, PrecisionReport)
    assert c2.precision_floor == pytest.approx(2.0**-24)

    # Even if .so is cached, requesting a tighter target_tol still refuses!
    with pytest.raises(PrecisionBudgetError):
        b2.compile(target_tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Compile-Time Catastrophic-Cancellation Lint
# ---------------------------------------------------------------------------


def test_lint_catches_expanded_squared_distance_variants() -> None:
    """Catch expanded |u|^2 - 2*(u·y) + |y|^2 across 1D/2D/temp/reduce_sum."""
    n, d = dims("n d")

    @kernel
    def dist_2d_grouped(
        u0: Arr[Fin[n], Real],
        u1: Arr[Fin[n], Real],
        y0: Arr[Fin[n], Real],
        y1: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            out[i] = (
                u0[i] * u0[i]
                + u1[i] * u1[i]
                - 2.0 * (u0[i] * y0[i] + u1[i] * y1[i])
                + y0[i] * y0[i]
                + y1[i] * y1[i]
            )

    @kernel
    def dist_2d_distributed(
        u0: Arr[Fin[n], Real],
        u1: Arr[Fin[n], Real],
        y0: Arr[Fin[n], Real],
        y1: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            out[i] = (
                u0[i] * u0[i]
                + y0[i] * y0[i]
                - 2.0 * u0[i] * y0[i]
                + u1[i] * u1[i]
                + y1[i] * y1[i]
                - 2.0 * u1[i] * y1[i]
            )

    @kernel
    def dist_1d_pow(
        u: Arr[Fin[n], Real], y: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
    ) -> None:
        for i in Fin[n]:
            out[i] = u[i] ** 2 - 2.0 * u[i] * y[i] + y[i] ** 2

    @kernel
    def dist_temp_split(
        u0: Arr[Fin[n], Real],
        u1: Arr[Fin[n], Real],
        y0: Arr[Fin[n], Real],
        y1: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            u2 = u0[i] * u0[i] + u1[i] * u1[i]
            y2 = y0[i] * y0[i] + y1[i] * y1[i]
            dot = u0[i] * y0[i] + u1[i] * y1[i]
            out[i] = u2 - 2.0 * dot + y2

    @kernel
    def dist_reduce_sum(
        u: Arr[Fin[n], Fin[d], Real],
        y: Arr[Fin[n], Fin[d], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            out[i] = (
                reduce_sum(u[i, k] * u[i, k] for k in Fin[d])
                - 2.0 * reduce_sum(u[i, k] * y[i, k] for k in Fin[d])
                + reduce_sum(y[i, k] * y[i, k] for k in Fin[d])
            )

    @kernel
    def dist_safe(
        u0: Arr[Fin[n], Real],
        u1: Arr[Fin[n], Real],
        y0: Arr[Fin[n], Real],
        y1: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            d0 = u0[i] - y0[i]
            d1 = u1[i] - y1[i]
            out[i] = d0 * d0 + d1 * d1

    for bad in (
        dist_2d_grouped,
        dist_2d_distributed,
        dist_1d_pow,
        dist_temp_split,
        dist_reduce_sum,
    ):
        rep = lint_numerics(bad)
        assert not rep.passed, f"expected finding for {bad.term.name}"
        rules = {f.rule for f in rep.findings}
        assert "expanded_squared_distance" in rules
        f = next(x for x in rep.findings if x.rule == "expanded_squared_distance")
        assert f.severity == "error"
        assert f.rewrite_hint is not None
        assert "-" in f.rewrite_hint and "**2" in f.rewrite_hint
        assert "sum((u - y)**2)" in f.suggestion

    assert lint_numerics(dist_safe).passed


def test_lint_catches_elementary_cancellation_patterns_and_accepts_safe_forms() -> None:
    """Catch classic elementary cancellation patterns and accept safe rewrites."""
    n = dims("n")[0]

    @kernel
    def k_one_minus_cos(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = 1.0 - cos(x[i])

    @kernel
    def k_one_minus_cos_safe(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            s = sin(0.5 * x[i])
            out[i] = 2.0 * s * s

    @kernel
    def k_exp_minus_one(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = exp(x[i]) - 1.0

    @kernel
    def k_exp_safe(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = expm1(x[i])

    @kernel
    def k_log_one_plus(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = log(1.0 + x[i])

    @kernel
    def k_log_safe(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = log1p(x[i])

    @kernel
    def k_sqrt_diff(x: Arr[Fin[n], Real], eps: Real, out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = sqrt(x[i] + eps) - sqrt(x[i])

    @kernel
    def k_sqrt_rat(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = sqrt(x[i] * x[i] + 1.0) - x[i]

    @kernel
    def k_cosh_m1(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = cosh(x[i]) - 1.0

    @kernel
    def k_cosh_safe(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            s = sinh(0.5 * x[i])
            out[i] = 2.0 * s * s

    @kernel
    def k_log_add_exp(
        a: Arr[Fin[n], Real], b: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
    ) -> None:
        for i in Fin[n]:
            out[i] = log(exp(a[i]) + exp(b[i]))

    @kernel
    def k_softplus(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = log(1.0 + exp(x[i]))

    @kernel
    def k_quad(
        a: Arr[Fin[n], Real],
        b: Arr[Fin[n], Real],
        c: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            out[i] = (-b[i] + sqrt(b[i] * b[i] - 4.0 * a[i] * c[i])) / (2.0 * a[i])

    cases = [
        (k_one_minus_cos, "one_minus_cos", "sin(0.5"),
        (k_exp_minus_one, "exp_minus_one", "expm1("),
        (k_log_one_plus, "log_one_plus", "log1p("),
        (k_sqrt_diff, "sqrt_difference", "sqrt("),
        (k_sqrt_rat, "sqrt_rationalize", "sqrt("),
        (k_cosh_m1, "cosh_minus_one", "sinh(0.5"),
        (k_log_add_exp, "log_add_exp", "log1p("),
        (k_softplus, "softplus", "log1p("),
        (k_quad, "naive_quadratic", "citardauq"),
    ]
    for knl, expected_rule, expected_substr in cases:
        rep = lint_numerics(knl)
        assert isinstance(rep, NumericLintReport)
        assert not rep.passed, f"expected {expected_rule} for {knl.term.name}"
        finding = next((f for f in rep.findings if f.rule == expected_rule), None)
        assert finding is not None, f"missing {expected_rule}, got {rep.findings}"
        assert isinstance(finding, NumericLintFinding)
        assert finding.rewrite_hint is not None
        assert (
            expected_substr in finding.rewrite_hint
            or expected_substr in finding.suggestion
        )
        assert finding.locus
        # Verify JSON serialization and Markdown summary
        assert json.loads(json.dumps(rep.to_dict()))["passed"] is False
        assert expected_rule in rep.summary()

    for safe_knl in (k_one_minus_cos_safe, k_exp_safe, k_log_safe, k_cosh_safe):
        rep_s = lint_numerics(safe_knl)
        assert rep_s.passed, (
            f"false positive on safe kernel {safe_knl.term.name}: {rep_s.findings}"
        )


def test_schedule_lir_and_stage_bundle_check_cancellation_integration() -> None:
    """Verify Schedule, LIRSchedule, and StageBundle check_cancellation hooks."""
    n = dims("n")[0]

    @kernel
    def bad_exp(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = exp(x[i]) - 1.0

    @kernel
    def good_exp(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = expm1(x[i])

    # Schedule.check_cancellation() & verify_numerics()
    sched_bad = Schedule(bad_exp)
    rep = sched_bad.check_cancellation()
    assert not rep.passed
    assert rep.findings[0].rule == "exp_minus_one"

    with pytest.raises(NumericLintError) as exc_info:
        sched_bad.check_cancellation(strict=True)
    assert exc_info.value.report.findings[0].rule == "exp_minus_one"

    vrep = sched_bad.verify_numerics()
    assert len(vrep.facts) == 1
    assert vrep.facts[0].status is Status.REFUTED

    vrep_ok = Schedule(good_exp).verify_numerics()
    assert vrep_ok.passed
    assert len(vrep_ok.facts) == 1
    assert vrep_ok.facts[0].status is Status.DECIDED

    # StageBundle: non-breaking by default (check_cancellation=False), raises when True.
    bundle_bad = StageBundle({"bad": bad_exp}, name="lint_bundle_bad")
    comp_default = bundle_bad.compile()  # does not raise by default
    assert comp_default.numeric_lint_report is None

    with pytest.raises(NumericLintError) as exc_info2:
        bundle_bad.compile(check_cancellation=True)
    assert "exp_minus_one" in str(exc_info2.value)

    bundle_good = StageBundle(
        {"good": good_exp}, name="lint_bundle_good", check_cancellation=True
    )
    comp_good = bundle_good.compile()
    assert comp_good.numeric_lint_report is not None
    assert comp_good.numeric_lint_report.passed

    # LIRKernel / LIRSchedule direct linting (1 - cos(x[i]))
    lir_knl = LIRKernel(
        name="lir_one_minus_cos",
        params=(
            LIRParam("n", I64),
            LIRParam("x", F64, shape=(LIRVar("n", I64),), readonly=True),
            LIRParam("out", F64, shape=(LIRVar("n", I64),), readonly=False),
        ),
        body=(
            LIRFor(
                var="i",
                start=LIRConst(0, I64),
                stop=LIRVar("n", I64),
                step=LIRConst(1, I64),
                body=(
                    LIRStore(
                        buffer="out",
                        indices=(LIRVar("i", I64),),
                        value=LIRBinary(
                            "-",
                            LIRConst(1.0, F64),
                            LIRCall(
                                "cos",
                                (LIRLoad("x", (LIRVar("i", I64),), F64),),
                                F64,
                            ),
                            F64,
                        ),
                    ),
                ),
            ),
        ),
    )
    lir_rep = lint_numerics(LIRSchedule(lir_knl))
    assert not lir_rep.passed
    assert lir_rep.findings[0].rule == "one_minus_cos"

    # Rule filtering and validation
    assert lint_numerics(bad_exp, rules="one_minus_cos").passed
    assert not lint_numerics(bad_exp, rules=["exp_minus_one"]).passed
    with pytest.raises(ValueError, match="unknown numeric lint rule"):
        lint_numerics(bad_exp, rules="nonexistent_rule")
    with pytest.raises(ValueError, match="unknown min_severity"):
        lint_numerics(bad_exp, min_severity="fatal")  # type: ignore[arg-type]
    assert "expanded_squared_distance" in NUMERIC_LINT_RULES


def test_low_false_positive_rate_on_loopty_library_kernels() -> None:
    """Verify 0 false positives across stdlib ML, scan, and standard kernels."""
    from loopty.stdlib.ml import _ml_kernels
    from loopty.stdlib.scan import make_exclusive_scan, make_inclusive_scan

    ml_kernels = _ml_kernels()
    assert len(ml_kernels) >= 10
    false_positives: list[tuple[str, list[str]]] = []
    for name, knl in ml_kernels.items():
        rep = lint_numerics(knl)
        if not rep.passed:
            false_positives.append((name, [f.rule for f in rep.findings]))

    for scan_kind, scan_obj in (
        ("exclusive_scan", make_exclusive_scan(block_size=8)),
        ("inclusive_scan", make_inclusive_scan(block_size=8)),
    ):
        for idx, sc in enumerate(scan_obj.schedules()):
            rep = lint_numerics(sc)
            if not rep.passed:
                false_positives.append(
                    (f"{scan_kind}[{idx}]", [f.rule for f in rep.findings])
                )

    # Also verify standard numerical kernels (GEMM, sigmoid, shifted softmax,
    # cross product, complex multiply, Horner polynomial) produce 0 findings.
    m, n, k = dims("m n k")

    @kernel
    def gemm(
        a: Arr[Fin[m], Fin[k], Real],
        b: Arr[Fin[k], Fin[n], Real],
        c: Arr[Fin[m], Fin[n], Real],
    ) -> None:
        for i in Fin[m]:
            for j in Fin[n]:
                c[i, j] = reduce_sum(a[i, p] * b[p, j] for p in Fin[k])

    @kernel
    def sigmoid(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = 1.0 / (1.0 + exp(-x[i]))

    @kernel
    def complex_mul(
        ar: Arr[Fin[n], Real],
        ai: Arr[Fin[n], Real],
        br: Arr[Fin[n], Real],
        bi: Arr[Fin[n], Real],
        cr: Arr[Fin[n], Real],
        ci: Arr[Fin[n], Real],
    ) -> None:
        for i in Fin[n]:
            cr[i] = ar[i] * br[i] - ai[i] * bi[i]
            ci[i] = ar[i] * bi[i] + ai[i] * br[i]

    @kernel
    def horner_poly(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = 1.0 + x[i] * (0.5 + x[i] * (-0.125 + x[i] * 0.0625))

    for std_knl in (gemm, sigmoid, complex_mul, horner_poly):
        rep = lint_numerics(std_knl)
        if not rep.passed:
            false_positives.append((std_knl.term.name, [f.rule for f in rep.findings]))

    assert not false_positives, f"Unexpected false positives: {false_positives}"


def test_lazy_import_boundary_and_top_level_exports() -> None:
    """New modules keep Loopty's lazy import boundary and <= 100 __all__ cap."""
    assert len(loopty.__all__) <= 100
    assert "lint_numerics" in loopty.__all__
    assert loopty.lint_numerics is lint_numerics
    assert loopty.verify_numerics is verify_numerics
    assert loopty.PrecisionBudget is PrecisionBudget
    assert loopty.propagate_precision_budget is propagate_precision_budget

    probe = (
        "import sys\n"
        "import loopty\n"
        "import loopty.verify.numeric_lint\n"
        "import loopty.verify.precision\n"
        "import loopty.backends.stage_bundle\n"
        "bad = [\n"
        "    m for m in ('loopy', 'islpy', 'pyopencl', 'lanky') if m in sys.modules\n"
        "]\n"
        "assert not bad, f'eager heavy imports: {bad}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
