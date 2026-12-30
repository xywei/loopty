# SPDX-License-Identifier: MIT
"""Compile-time IR-level catastrophic-cancellation linter for Loopty kernels.

Scans Loopty ``Term`` IR (``@kernel``, ``Schedule``, ``DerivedKernel``),
``LIRKernel`` / ``LIRSchedule``, and ``StageBundle`` expressions for
catastrophic-cancellation anti-patterns that silently lose 6–15 digits near
cancellation loci:

- ``expanded_squared_distance``: ``|u|^2 - 2*(u·y) + |y|^2`` -> ``sum((u - y)**2)``
- ``one_minus_cos``: ``1 - cos(x)`` -> ``2 * sin(0.5 * x)**2``
- ``exp_minus_one``: ``exp(x) - 1`` -> ``expm1(x)``
- ``log_one_plus``: ``log(1 + x)`` -> ``log1p(x)``
- ``sqrt_difference``: ``sqrt(x + eps) - sqrt(x)`` -> rationalized quotient
- ``sqrt_rationalize``: ``sqrt(x*x + c) - x`` -> ``c / (sqrt(x*x + c) + x)``
- ``cosh_minus_one``: ``cosh(x) - 1`` -> ``2 * sinh(0.5 * x)**2``
- ``log_add_exp``: ``log(exp(a) + exp(b))`` -> ``fmax(a, b) + log1p(exp(-abs(a - b)))``
- ``softplus``: ``log(1 + exp(x))`` -> ``fmax(x, 0) + log1p(exp(-abs(x)))``
- ``naive_quadratic``: ``(-b +/- sqrt(b^2 - 4*a*c)) / (2*a)`` -> Citardauq root

Zero heavy top-level imports (preserves Loopty's lazy import boundary).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ._numeric_lint_patterns import (
    _children_of,
    _lir_to_nexpr,
    _match_cosh_minus_one,
    _match_exp_minus_one,
    _match_expanded_squared_distance,
    _match_log_patterns,
    _match_naive_quadratic,
    _match_one_minus_cos,
    _match_sqrt_difference,
    _match_sqrt_rationalize,
    _NExpr,
    _norm_key,
    _term_to_nexpr,
)

__all__ = [
    "NUMERIC_LINT_RULES",
    "NumericLintError",
    "NumericLintFinding",
    "NumericLintReport",
    "lint_numerics",
    "verify_numerics",
]

Severity = Literal["error", "warning", "info"]
_SEVERITY_RANK: dict[str, int] = {"info": 0, "warning": 1, "error": 2}

NUMERIC_LINT_RULES: frozenset[str] = frozenset(
    {
        "expanded_squared_distance",
        "one_minus_cos",
        "exp_minus_one",
        "log_one_plus",
        "sqrt_difference",
        "sqrt_rationalize",
        "cosh_minus_one",
        "log_add_exp",
        "softplus",
        "naive_quadratic",
    }
)


@dataclass(frozen=True)
class NumericLintFinding:
    """One detected catastrophic-cancellation or numerical-stability hazard."""

    rule: str
    severity: Severity
    expression: str
    locus: str
    suggestion: str
    kernel_name: str
    stmt_id: str | None = None
    assignee: str | None = None
    digits_lost: str = ""
    rewrite_hint: str | None = None
    lanky_piecewise_candidate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity,
            "expression": self.expression,
            "locus": self.locus,
            "suggestion": self.suggestion,
            "kernel_name": self.kernel_name,
            "stmt_id": self.stmt_id,
            "assignee": self.assignee,
            "digits_lost": self.digits_lost,
            "rewrite_hint": self.rewrite_hint,
            "lanky_piecewise_candidate": self.lanky_piecewise_candidate,
        }


@dataclass(frozen=True)
class NumericLintReport:
    """Structured numerical-lint report across one or more kernels/stages."""

    name: str
    findings: tuple[NumericLintFinding, ...]
    checked_kernels: tuple[str, ...]
    checked_statements: int
    rules_enabled: tuple[str, ...]
    facts: tuple[Any, ...] = ()

    @property
    def passed(self) -> bool:
        """``True`` when no reported findings were detected."""
        return len(self.findings) == 0

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def summary(self) -> str:
        """Render a concise Markdown report of all numerical-lint findings."""
        verdict = "CLEAN" if self.passed else f"{len(self.findings)} FINDING(S)"
        lines = [
            f"## Numeric Lint Report: `{self.name}` — **{verdict}**",
            "",
            f"Checked `{len(self.checked_kernels)}` kernel(s), "
            f"`{self.checked_statements}` statement(s).",
        ]
        if self.findings:
            lines.extend(
                [
                    "",
                    "| Kernel | Rule | Severity | Expression | Locus | Suggestion |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for f in self.findings:
                expr_s = f.expression.replace("|", "\\|")
                sug_s = f.suggestion.replace("|", "\\|")
                lines.append(
                    f"| `{f.kernel_name}` | `{f.rule}` | `{f.severity}` | "
                    f"`{expr_s}` | {f.locus} | {sug_s} |"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "checked_kernels": list(self.checked_kernels),
            "checked_statements": self.checked_statements,
            "rules_enabled": list(self.rules_enabled),
            "findings": [f.to_dict() for f in self.findings],
        }


class NumericLintError(ValueError):
    """Raised when ``lint_numerics(..., strict=True)`` or ``check_cancellation=True``
    detects catastrophic cancellation hazards."""

    def __init__(self, message: str, *, report: NumericLintReport) -> None:
        super().__init__(message)
        self.report = report
        self.findings = report.findings


def _scan_nexpr(
    root: _NExpr,
    *,
    active_rules: frozenset[str],
    min_rank: int,
    kernel_name: str,
    stmt_id: str | None,
    assignee: str | None,
    findings: list[NumericLintFinding],
    seen: set[tuple[str, str | None, str, Any]],
) -> None:
    def _emit(
        *,
        rule: str,
        severity: Severity,
        expression: str,
        locus: str,
        suggestion: str,
        digits_lost: str,
        rewrite_hint: str | None,
        lanky_piecewise: bool,
        dedup_key: Any,
    ) -> None:
        if rule not in active_rules or _SEVERITY_RANK[severity] < min_rank:
            return
        sig = (kernel_name, stmt_id, rule, dedup_key)
        if sig in seen:
            return
        seen.add(sig)
        findings.append(
            NumericLintFinding(
                rule=rule,
                severity=severity,
                expression=expression,
                locus=locus,
                suggestion=suggestion,
                kernel_name=kernel_name,
                stmt_id=stmt_id,
                assignee=assignee,
                digits_lost=digits_lost,
                rewrite_hint=rewrite_hint,
                lanky_piecewise_candidate=lanky_piecewise,
            )
        )

    stack: list[_NExpr] = [root]
    while stack:
        node = stack.pop()
        nkey = _norm_key(node)

        if "naive_quadratic" in active_rules:
            m_q = _match_naive_quadratic(node)
            if m_q is not None:
                expr_s, hint = m_q
                _emit(
                    rule="naive_quadratic",
                    severity="error",
                    expression=expr_s,
                    locus="4*a*c << b^2",
                    suggestion=(
                        "Use Citardauq's stable quadratic root formula via "
                        "loopty.derive.cancellation_rescue(kernel, rules='citardauq')"
                    ),
                    digits_lost="up to 7 digits (fp32) / 15 digits (fp64)",
                    rewrite_hint=hint,
                    lanky_piecewise=True,
                    dedup_key=nkey,
                )

        if "expanded_squared_distance" in active_rules:
            m_sq = _match_expanded_squared_distance(node)
            if m_sq is not None:
                expr_s, hint, locus = m_sq
                _emit(
                    rule="expanded_squared_distance",
                    severity="error",
                    expression=expr_s,
                    locus=locus,
                    suggestion=(
                        f"Rewrite expanded |u|^2 - 2*(u·y) + |y|^2 as "
                        f"{hint} (i.e. sum((u - y)**2)) to avoid catastrophic "
                        "cancellation when u ≈ y"
                    ),
                    digits_lost=(
                        "up to 7 digits (fp32) / 15 digits (fp64) for |u - y| << |u|"
                    ),
                    rewrite_hint=hint,
                    lanky_piecewise=False,
                    dedup_key=nkey,
                )

        if "one_minus_cos" in active_rules:
            m_cos = _match_one_minus_cos(node)
            if m_cos is not None:
                expr_s, hint = m_cos
                _emit(
                    rule="one_minus_cos",
                    severity="error",
                    expression=expr_s,
                    locus="x -> 0 (or x -> 2*pi*k)",
                    suggestion=(
                        f"Rewrite as {hint} (loopty.derive.cancellation_rescue "
                        "or lanky.synthesize_safe_piecewise)"
                    ),
                    digits_lost="up to 7 digits (fp32) / 15 digits (fp64) near x = 0",
                    rewrite_hint=hint,
                    lanky_piecewise=True,
                    dedup_key=nkey,
                )

        if "exp_minus_one" in active_rules:
            m_exp = _match_exp_minus_one(node)
            if m_exp is not None:
                expr_s, hint = m_exp
                _emit(
                    rule="exp_minus_one",
                    severity="error",
                    expression=expr_s,
                    locus="x -> 0",
                    suggestion=(
                        f"Rewrite as {hint} (loopty.math.expm1 / "
                        "loopty.derive.cancellation_rescue)"
                    ),
                    digits_lost="up to 7 digits (fp32) / 15 digits (fp64) near x = 0",
                    rewrite_hint=hint,
                    lanky_piecewise=True,
                    dedup_key=nkey,
                )

        if "cosh_minus_one" in active_rules:
            m_ch = _match_cosh_minus_one(node)
            if m_ch is not None:
                expr_s, hint = m_ch
                _emit(
                    rule="cosh_minus_one",
                    severity="error",
                    expression=expr_s,
                    locus="x -> 0",
                    suggestion=(
                        f"Rewrite as {hint} (or use lanky.synthesize_safe_piecewise)"
                    ),
                    digits_lost="up to 7 digits (fp32) / 15 digits (fp64) near x = 0",
                    rewrite_hint=hint,
                    lanky_piecewise=True,
                    dedup_key=nkey,
                )

        if active_rules & {"log_one_plus", "softplus", "log_add_exp"}:
            m_log = _match_log_patterns(node)
            if m_log is not None:
                rule_nm, expr_s, hint, locus = m_log
                if rule_nm == "log_one_plus":
                    sug = (
                        f"Rewrite as {hint} (loopty.math.log1p / "
                        "loopty.derive.cancellation_rescue)"
                    )
                else:
                    sug = f"Rewrite as {hint} (loopty.derive.cancellation_rescue)"
                _emit(
                    rule=rule_nm,
                    severity="error",
                    expression=expr_s,
                    locus=locus,
                    suggestion=sug,
                    digits_lost="up to 7 digits (fp32) / 15 digits (fp64) for |x| << 1",
                    rewrite_hint=hint,
                    lanky_piecewise=(rule_nm == "log_one_plus"),
                    dedup_key=nkey,
                )

        if "sqrt_difference" in active_rules:
            m_sd = _match_sqrt_difference(node)
            if m_sd is not None:
                expr_s, hint, locus = m_sd
                _emit(
                    rule="sqrt_difference",
                    severity="error",
                    expression=expr_s,
                    locus=locus,
                    suggestion=(
                        f"Rationalize as {hint} "
                        "(or use lanky.synthesize_safe_piecewise)"
                    ),
                    digits_lost="up to 7 digits (fp32) / 15 digits (fp64) as a -> b",
                    rewrite_hint=hint,
                    lanky_piecewise=True,
                    dedup_key=nkey,
                )

        if "sqrt_rationalize" in active_rules:
            m_sr = _match_sqrt_rationalize(node)
            if m_sr is not None:
                expr_s, hint, locus = m_sr
                _emit(
                    rule="sqrt_rationalize",
                    severity="error",
                    expression=expr_s,
                    locus=locus,
                    suggestion=(
                        f"Rationalize as {hint} for x >= 0 "
                        "(loopty.derive.cancellation_rescue / "
                        "lanky.synthesize_safe_piecewise)"
                    ),
                    digits_lost="up to 7 digits (fp32) / 15 digits (fp64) for large x",
                    rewrite_hint=hint,
                    lanky_piecewise=True,
                    dedup_key=nkey,
                )

        stack.extend(_children_of(node))


def _scan_term(
    term: Any,
    *,
    kernel_name: str,
    active_rules: frozenset[str],
    min_rank: int,
    inline_temps: bool,
    findings: list[NumericLintFinding],
    seen: set[tuple[str, str | None, str, Any]],
) -> int:
    """Scan all statements in a Loopty ``Term``; return checked statement count."""
    temp_names = {nm for nm, _ in getattr(term, "temporaries", ())}
    temp_defs: dict[str, Any] = {}
    if inline_temps and temp_names:
        write_counts: dict[str, int] = {}
        for st in term.stmts:
            arr = st.assignee.array
            if arr in temp_names:
                write_counts[arr] = write_counts.get(arr, 0) + 1
        for st in term.stmts:
            arr = st.assignee.array
            if (
                arr in temp_names
                and write_counts.get(arr) == 1
                and getattr(st, "kind", "assign") == "assign"
            ):
                temp_defs[arr] = st.expr

    count = 0
    for st in term.stmts:
        count += 1
        use_env = inline_temps and st.assignee.array not in temp_defs
        nexpr = _term_to_nexpr(st.expr, temp_defs if use_env else None)
        _scan_nexpr(
            nexpr,
            active_rules=active_rules,
            min_rank=min_rank,
            kernel_name=kernel_name,
            stmt_id=getattr(st, "id", None),
            assignee=getattr(st.assignee, "array", None),
            findings=findings,
            seen=seen,
        )
    return count


def _scan_lir_kernel(
    lir_knl: Any,
    *,
    kernel_name: str,
    active_rules: frozenset[str],
    min_rank: int,
    inline_temps: bool,
    findings: list[NumericLintFinding],
    seen: set[tuple[str, str | None, str, Any]],
) -> int:
    """Scan all statements in an ``LIRKernel``; return checked statement count."""
    from loopty.ir.lir import (
        LIRAffineRegion,
        LIRFor,
        LIRIf,
        LIRLet,
        LIRReturn,
        LIRStore,
        LIRWhile,
    )

    count = 0

    def _walk_block(stmts: Sequence[Any], let_env: dict[str, Any]) -> None:
        nonlocal count
        local_env = dict(let_env)
        for idx, st in enumerate(stmts):
            if isinstance(st, LIRLet):
                count += 1
                nexpr = _lir_to_nexpr(st.value, local_env if inline_temps else None)
                _scan_nexpr(
                    nexpr,
                    active_rules=active_rules,
                    min_rank=min_rank,
                    kernel_name=kernel_name,
                    stmt_id=f"let_{st.name}",
                    assignee=st.name,
                    findings=findings,
                    seen=seen,
                )
                if inline_temps:
                    local_env[st.name] = st.value
            elif isinstance(st, LIRStore):
                count += 1
                nexpr = _lir_to_nexpr(st.value, local_env if inline_temps else None)
                _scan_nexpr(
                    nexpr,
                    active_rules=active_rules,
                    min_rank=min_rank,
                    kernel_name=kernel_name,
                    stmt_id=f"store_{st.buffer}_{idx}",
                    assignee=st.buffer,
                    findings=findings,
                    seen=seen,
                )
            elif isinstance(st, LIRReturn):
                if st.value is not None:
                    count += 1
                    nexpr = _lir_to_nexpr(
                        st.value, local_env if inline_temps else None
                    )
                    _scan_nexpr(
                        nexpr,
                        active_rules=active_rules,
                        min_rank=min_rank,
                        kernel_name=kernel_name,
                        stmt_id="return",
                        assignee=None,
                        findings=findings,
                        seen=seen,
                    )
            elif isinstance(st, LIRFor | LIRWhile | LIRAffineRegion):
                _walk_block(st.body, local_env)
            elif isinstance(st, LIRIf):
                _walk_block(st.then_body, local_env)
                _walk_block(st.else_body, local_env)

    _walk_block(lir_knl.body, {})
    return count


def _resolve_active_rules(rules: str | Sequence[str]) -> frozenset[str]:
    if rules == "all":
        return NUMERIC_LINT_RULES
    if isinstance(rules, str):
        if rules not in NUMERIC_LINT_RULES:
            raise ValueError(
                f"unknown numeric lint rule {rules!r}; expected one of "
                f"{sorted(NUMERIC_LINT_RULES)}"
            )
        return frozenset({rules})
    active = frozenset(rules)
    unknown = active - NUMERIC_LINT_RULES
    if unknown:
        raise ValueError(
            f"unknown numeric lint rule(s) {sorted(unknown)}; expected subset of "
            f"{sorted(NUMERIC_LINT_RULES)}"
        )
    return active


def _lint_one_target(
    target: Any,
    *,
    explicit_name: str | None,
    active_rules: frozenset[str],
    min_rank: int,
    inline_temps: bool,
    findings: list[NumericLintFinding],
    checked_kernels: list[str],
    seen: set[tuple[str, str | None, str, Any]],
) -> int:
    """Dispatch linting for a single kernel, Schedule, LIRKernel, Term, or expr."""
    cls_name = type(target).__name__

    if cls_name == "DerivedResult" and hasattr(target, "kernel"):
        target = target.kernel
        cls_name = type(target).__name__
    if cls_name == "StageKernel" and hasattr(target, "kernel"):
        target = target.kernel
        cls_name = type(target).__name__

    if cls_name == "StageBundle":
        total = 0
        for exp_name, item in getattr(target, "_raw_items", ()):
            total += _lint_one_target(
                item,
                explicit_name=exp_name,
                active_rules=active_rules,
                min_rank=min_rank,
                inline_temps=inline_temps,
                findings=findings,
                checked_kernels=checked_kernels,
                seen=seen,
            )
        return total

    if cls_name == "LIRKernel" and hasattr(target, "body"):
        kname = explicit_name or target.name
        checked_kernels.append(kname)
        return _scan_lir_kernel(
            target,
            kernel_name=kname,
            active_rules=active_rules,
            min_rank=min_rank,
            inline_temps=inline_temps,
            findings=findings,
            seen=seen,
        )

    if cls_name == "LIRSchedule" and hasattr(target, "kernel"):
        total = _lint_one_target(
            target.kernel,
            explicit_name=explicit_name or target.kernel.name,
            active_rules=active_rules,
            min_rank=min_rank,
            inline_temps=inline_temps,
            findings=findings,
            checked_kernels=checked_kernels,
            seen=seen,
        )
        for callee in getattr(target, "callees", ()):
            total += _lint_one_target(
                callee,
                explicit_name=f"{explicit_name or target.kernel.name}.{callee.name}",
                active_rules=active_rules,
                min_rank=min_rank,
                inline_temps=inline_temps,
                findings=findings,
                checked_kernels=checked_kernels,
                seen=seen,
            )
        return total

    if cls_name == "Kernel" and getattr(target, "non_polyhedral", False):
        from loopty.ir.lir_frontend import lower_kernel_ast_to_lir

        lowered = lower_kernel_ast_to_lir(target)
        kname = explicit_name or lowered.kernel.name
        total = _lint_one_target(
            lowered.kernel,
            explicit_name=kname,
            active_rules=active_rules,
            min_rank=min_rank,
            inline_temps=inline_temps,
            findings=findings,
            checked_kernels=checked_kernels,
            seen=seen,
        )
        for callee in lowered.callees:
            total += _lint_one_target(
                callee,
                explicit_name=f"{kname}.{callee.name}",
                active_rules=active_rules,
                min_rank=min_rank,
                inline_temps=inline_temps,
                findings=findings,
                checked_kernels=checked_kernels,
                seen=seen,
            )
        return total

    if cls_name == "Schedule":
        lir_sched = getattr(target, "_lir_schedule", None)
        if lir_sched is not None:
            return _lint_one_target(
                lir_sched,
                explicit_name=explicit_name,
                active_rules=active_rules,
                min_rank=min_rank,
                inline_temps=inline_temps,
                findings=findings,
                checked_kernels=checked_kernels,
                seen=seen,
            )
        term = getattr(target, "_term", None) or getattr(target, "term", None)
        if term is not None:
            kname = explicit_name or term.name
            checked_kernels.append(kname)
            return _scan_term(
                term,
                kernel_name=kname,
                active_rules=active_rules,
                min_rank=min_rank,
                inline_temps=inline_temps,
                findings=findings,
                seen=seen,
            )

    if cls_name == "Term" and hasattr(target, "stmts"):
        kname = explicit_name or target.name
        checked_kernels.append(kname)
        return _scan_term(
            target,
            kernel_name=kname,
            active_rules=active_rules,
            min_rank=min_rank,
            inline_temps=inline_temps,
            findings=findings,
            seen=seen,
        )

    if hasattr(target, "term"):
        term = target.term
        kname = explicit_name or getattr(target, "__name__", None) or term.name
        checked_kernels.append(kname)
        return _scan_term(
            term,
            kernel_name=kname,
            active_rules=active_rules,
            min_rank=min_rank,
            inline_temps=inline_temps,
            findings=findings,
            seen=seen,
        )

    if cls_name in ("ForeignFunc", "AOTExternalCModule", "AOTExternalCFunc"):
        return 0

    kname = explicit_name or "<expr>"
    checked_kernels.append(kname)
    nexpr = (
        _lir_to_nexpr(target) if cls_name.startswith("LIR") else _term_to_nexpr(target)
    )
    _scan_nexpr(
        nexpr,
        active_rules=active_rules,
        min_rank=min_rank,
        kernel_name=kname,
        stmt_id=None,
        assignee=None,
        findings=findings,
        seen=seen,
    )
    return 1


def _make_lint_fact(report: NumericLintReport) -> Any:
    """Build a ``lanky.ledger.Fact(kind='numeric-lint')`` lazily."""
    from lanky.ledger import Fact, Status, fact_id

    passed = report.passed
    rules_hit = sorted({f.rule for f in report.findings})
    stmt = (
        f"numeric lint on {report.name!r} ({len(report.checked_kernels)} kernel(s), "
        f"{report.checked_statements} stmt(s)): "
        + (
            "0 cancellation hazards detected"
            if passed
            else f"{len(report.findings)} cancellation hazard(s) detected ({rules_hit})"
        )
    )
    return Fact(
        id=fact_id("numeric-lint", report.name, detail=",".join(rules_hit) or "clean"),
        kind="numeric-lint",
        statement=stmt,
        status=Status.DECIDED if passed else Status.REFUTED,
        decided_by="loopty.verify.numeric_lint",
        provenance={
            "trust_class": "static-lint",
            "name": report.name,
            "finding_count": len(report.findings),
            "rules_hit": rules_hit,
            "checked_kernels": report.checked_kernels,
            "checked_statements": report.checked_statements,
        },
        owner=report.name,
    )


def lint_numerics(
    target: Any,
    *,
    rules: str | Sequence[str] = "all",
    min_severity: Severity = "warning",
    strict: bool = False,
    inline_temps: bool = True,
    emit_fact: bool = False,
) -> NumericLintReport:
    """Scan a Loopty kernel, ``Schedule``, ``LIRSchedule``, or ``StageBundle`` for
    catastrophic-cancellation patterns.

    Non-breaking by default (``strict=False``): returns a structured
    :class:`NumericLintReport` containing :class:`NumericLintFinding` entries with
    exact expression, locus, severity, and concrete cancellation-free rewrite
    suggestions. Pass ``strict=True`` to raise :class:`NumericLintError` when any
    finding is reported.
    """
    if min_severity not in _SEVERITY_RANK:
        raise ValueError(
            f"unknown min_severity {min_severity!r}; "
            "expected 'info', 'warning', or 'error'"
        )
    active_rules = _resolve_active_rules(rules)
    min_rank = _SEVERITY_RANK[min_severity]

    findings: list[NumericLintFinding] = []
    checked_kernels: list[str] = []
    seen: set[tuple[str, str | None, str, Any]] = set()
    total_stmts = 0

    if isinstance(target, Mapping):
        report_name = "bundle"
        for k, v in target.items():
            total_stmts += _lint_one_target(
                v,
                explicit_name=str(k),
                active_rules=active_rules,
                min_rank=min_rank,
                inline_temps=inline_temps,
                findings=findings,
                checked_kernels=checked_kernels,
                seen=seen,
            )
    elif isinstance(target, Sequence) and not isinstance(target, str | bytes):
        report_name = "kernels"
        for item in target:
            total_stmts += _lint_one_target(
                item,
                explicit_name=None,
                active_rules=active_rules,
                min_rank=min_rank,
                inline_temps=inline_temps,
                findings=findings,
                checked_kernels=checked_kernels,
                seen=seen,
            )
    else:
        report_name = (
            getattr(target, "name", None)
            or getattr(target, "__name__", None)
            or getattr(getattr(target, "_term", None), "name", None)
            or getattr(getattr(target, "kernel", None), "name", None)
            or type(target).__name__
        )
        total_stmts = _lint_one_target(
            target,
            explicit_name=None,
            active_rules=active_rules,
            min_rank=min_rank,
            inline_temps=inline_temps,
            findings=findings,
            checked_kernels=checked_kernels,
            seen=seen,
        )

    report = NumericLintReport(
        name=str(report_name),
        findings=tuple(findings),
        checked_kernels=tuple(dict.fromkeys(checked_kernels)),
        checked_statements=total_stmts,
        rules_enabled=tuple(sorted(active_rules)),
    )
    if emit_fact:
        report = NumericLintReport(
            name=report.name,
            findings=report.findings,
            checked_kernels=report.checked_kernels,
            checked_statements=report.checked_statements,
            rules_enabled=report.rules_enabled,
            facts=(_make_lint_fact(report),),
        )

    if strict and not report.passed:
        lines = [
            f"Catastrophic cancellation lint failed for {report.name!r} "
            f"({len(report.findings)} finding(s)):"
        ]
        for f in report.findings:
            loc = f"{f.kernel_name}.{f.stmt_id}" if f.stmt_id else f.kernel_name
            lines.append(
                f"  - [{f.severity}] {f.rule} at {loc}: `{f.expression}` "
                f"(locus: {f.locus}) -> {f.suggestion}"
            )
        raise NumericLintError("\n".join(lines), report=report)

    return report


def verify_numerics(
    target: Any,
    *,
    rules: str | Sequence[str] = "all",
    min_severity: Severity = "warning",
    strict: bool = False,
    inline_temps: bool = True,
) -> NumericLintReport:
    """Run :func:`lint_numerics` and attach a formal ``lanky.ledger.Fact``."""
    return lint_numerics(
        target,
        rules=rules,
        min_severity=min_severity,
        strict=strict,
        inline_temps=inline_temps,
        emit_fact=True,
    )
