"""Shared report dataclasses, types, formatting, and IR helpers for ``diagnose``."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

CastStatus = Literal["SAFE", "POTENTIAL_NEGATIVE", "UNPROVEN"]


DiagnosisClass = Literal[
    "ALL_MATCH",
    "OPTIMIZER_MISCOMPILE",
    "BACKEND_CODEGEN_BUG",
    "COMPILER_HANG",
    "NUMERIC_DRIFT",
    "MATH_OR_SPEC_BUG",
]


RunStatus = Literal[
    "OK",
    "DIVERGED",
    "TIMEOUT",
    "COMPILE_ERROR",
    "RUNTIME_ERROR",
    "SKIPPED",
]


Severity = Literal["high", "medium", "low", "info"]


@dataclass(frozen=True)
class CastFinding:
    """Result of statically auditing one unsigned cast or unsigned subtraction."""

    location: str
    expr: str
    target_dtype: str
    status: CastStatus
    witness: dict[str, int] | None = None
    recommendation: str = ""
    kind: str = "unsigned_cast"
    witness_value: int | float | None = None

    def format(self) -> str:
        """Render a human-readable single/multi-line finding summary."""
        head = (
            f"[{self.status}] {self.location}: {self.kind} -> {self.target_dtype} "
            f"on `{self.expr}`"
        )
        parts = [head]
        if self.witness is not None:
            pts = ", ".join(f"{k}={v}" for k, v in sorted(self.witness.items()))
            if self.witness_value is not None:
                parts.append(f"  witness: {pts} => {self.witness_value}")
            elif pts:
                parts.append(f"  witness: {pts}")
        if self.recommendation:
            parts.append(f"  recommendation: {self.recommendation}")
        return "\n".join(parts)

    def __str__(self) -> str:
        return self.format()


class FindingList(list[CastFinding]):
    """List of :class:`CastFinding` items with a :meth:`format_report` helper."""

    def format_report(self, *, title: str | None = None) -> str:
        """Format all findings into a structured plain-text report."""
        return format_report(self, title=title or "Cast Safety Audit")


@dataclass(frozen=True)
class BackendRun:
    """Execution outcome for one backend configuration in the bisector matrix."""

    backend: str
    family: str
    opt_level: str
    status: RunStatus
    elapsed_s: float = 0.0
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    first_failing_output: str | None = None
    first_failing_index: tuple[int, ...] | None = None
    got_value: Any = None
    ref_value: Any = None
    detail: str = ""
    outputs: dict[str, np.ndarray] | None = None

    def format(self) -> str:
        """Render one concise line describing this backend run."""
        timing = f" ({self.elapsed_s:.3f}s)" if self.elapsed_s > 0 else ""
        if self.status == "DIVERGED":
            if self.first_failing_output and self.first_failing_index is not None:
                coords = ", ".join(map(str, self.first_failing_index))
                idx = f"{self.first_failing_output}[{coords}]"
            else:
                idx = self.first_failing_output or "?"
            abs_s = f"{self.max_abs_err:.3e}" if self.max_abs_err is not None else "n/a"
            rel_s = f"{self.max_rel_err:.3e}" if self.max_rel_err is not None else "n/a"
            return (
                f"  {self.backend:<16} {self.status:<14}{timing} "
                f"max_abs={abs_s} max_rel={rel_s} first={idx} "
                f"(got={self.got_value}, ref={self.ref_value})"
            )
        extra = f" — {self.detail}" if self.detail else ""
        return f"  {self.backend:<16} {self.status:<14}{timing}{extra}"


@dataclass(frozen=True)
class BackendDiagnosis:
    """Structured classification from :func:`diagnose_backend_miscompile`."""

    classification: DiagnosisClass
    kernel_name: str
    runs: tuple[BackendRun, ...]
    failing_backend: str | None = None
    max_abs_err: float | None = None
    max_rel_err: float | None = None
    first_failing_output: str | None = None
    first_failing_index: tuple[int, ...] | None = None
    summary: str = ""
    workaround: str = ""
    cast_findings: tuple[CastFinding, ...] = ()

    def format_report(self) -> str:
        """Format the differential diagnosis into a readable report."""
        lines = [
            f"BackendDiagnosis({self.kernel_name}): {self.classification}",
        ]
        if self.summary:
            lines.append(f"  Summary: {self.summary}")
        if self.failing_backend:
            lines.append(f"  Failing backend: {self.failing_backend}")
        if self.max_abs_err is not None or self.max_rel_err is not None:
            abs_s = f"{self.max_abs_err:.3e}" if self.max_abs_err is not None else "n/a"
            rel_s = f"{self.max_rel_err:.3e}" if self.max_rel_err is not None else "n/a"
            idx_s = ""
            if self.first_failing_output and self.first_failing_index is not None:
                idx = ", ".join(map(str, self.first_failing_index))
                idx_s = f", first_failing={self.first_failing_output}[{idx}]"
            lines.append(f"  Error: max_abs={abs_s}, max_rel={rel_s}{idx_s}")
        if self.workaround:
            lines.append(f"  Workaround: {self.workaround}")
        lines.append("  Matrix:")
        for run in self.runs:
            lines.append(run.format())
        if self.cast_findings:
            lines.append("  Related unsigned-cast findings:")
            for finding in self.cast_findings:
                lines.append(f"    - {finding.format()}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format_report()


@dataclass(frozen=True)
class PerfAdvice:
    """One static performance or anti-pattern recommendation."""

    code: str
    severity: Severity
    location: str
    summary: str
    estimated_impact: str
    fix_hint: str

    def format(self) -> str:
        """Render a structured multi-line advisory entry."""
        head = (
            f"[{self.severity.upper()}] {self.code} ({self.location}): {self.summary}"
        )
        return "\n".join(
            [
                head,
                f"  Estimated impact: {self.estimated_impact}",
                f"  Fix hint: {self.fix_hint}",
            ]
        )

    def __str__(self) -> str:
        return self.format()


class AdviceList(list[PerfAdvice]):
    """List of :class:`PerfAdvice` items with a :meth:`format_report` helper."""

    def format_report(self, *, title: str | None = None) -> str:
        """Format all performance advice into a structured report."""
        return format_report(self, title=title or "Static Performance Advisor")


def format_report(
    items: BackendDiagnosis | Sequence[PerfAdvice] | Sequence[CastFinding],
    *,
    title: str | None = None,
) -> str:
    """Format a diagnosis report, advice list, or cast-safety list cleanly."""
    if isinstance(items, BackendDiagnosis):
        return items.format_report()
    header = title or "Loopty Diagnostic Report"
    if not items:
        return f"{header}: 0 findings (clean)."
    lines = [f"{header} ({len(items)} finding{'s' if len(items) != 1 else ''}):"]
    for idx, item in enumerate(items, start=1):
        rendered = item.format() if hasattr(item, "format") else str(item)
        indented = "\n".join(
            f"  {idx}. {line}" if pos == 0 else f"     {line}"
            for pos, line in enumerate(rendered.splitlines())
        )
        lines.append(indented)
    return "\n".join(lines)


def _unwrap_term_and_schedule(obj: Any) -> tuple[Any, Any | None]:
    """Return ``(term, schedule_or_None)`` from a Term, Kernel, or Schedule."""
    from loopty.ir.term import Term

    if isinstance(obj, Term):
        return obj, None
    # Schedule carries both `_term` / `term` and `_kernel` / `target`.
    if hasattr(obj, "term") and hasattr(obj, "target") and hasattr(obj, "_kernel"):
        return obj.term, obj
    if hasattr(obj, "term"):
        return obj.term, None
    raise TypeError(
        f"expected a loopty Kernel, Schedule, or Term, got {type(obj).__name__}"
    )


def _dtype_itemsize(dtype_obj: Any) -> int | None:
    """Return element size in bytes for a Loopty/NumPy/Loopy dtype."""
    if dtype_obj is None:
        return None
    np_dt = getattr(dtype_obj, "numpy_dtype", None)
    if np_dt is not None:
        return int(np_dt.itemsize)
    if isinstance(dtype_obj, np.dtype):
        return int(dtype_obj.itemsize)
    if isinstance(dtype_obj, np.generic):
        return int(dtype_obj.dtype.itemsize)
    sort_name = getattr(dtype_obj, "name", None)
    if sort_name in ("Real", "Int", "Nat"):
        return 8
    if sort_name == "Complex":
        return 16
    if sort_name == "Bool":
        return 1
    cls_name = type(dtype_obj).__name__
    if cls_name in ("Fin", "Distinct"):
        return 8
    try:
        return int(np.dtype(dtype_obj).itemsize)
    except (TypeError, ValueError):
        return None


def _expr_str(expr: Any) -> str:
    """Compact readable string representation of a Term/pymbolic expression."""

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        FLOORDIV_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, int | float | np.integer | np.floating):
        return str(expr)
    if isinstance(expr, VAR_TYPES):
        return str(expr.name)
    if isinstance(expr, SUBSCRIPT_TYPES):
        agg = _expr_str(expr.aggregate)
        idx = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return f"{agg}[{', '.join(_expr_str(i) for i in idx)}]"
    if isinstance(expr, ADD_TYPES):
        parts: list[str] = []
        for pos, child in enumerate(expr.children):
            if isinstance(child, int | float | np.integer | np.floating) and child < 0:
                if pos == 0:
                    parts.append(str(child))
                else:
                    parts.append(f"- {-child}")
            elif (
                isinstance(child, PRODUCT_TYPES)
                and len(child.children) >= 2
                and isinstance(
                    child.children[0], int | float | np.integer | np.floating
                )
                and child.children[0] == -1
            ):
                from lanky.ir import Product

                rest = (
                    child.children[1]
                    if len(child.children) == 2
                    else Product(child.children[1:])
                )
                if pos == 0:
                    parts.append(f"-{_expr_str(rest)}")
                else:
                    parts.append(f"- {_expr_str(rest)}")
            else:
                s = _expr_str(child)
                parts.append(s if pos == 0 else f"+ {s}")
        return " ".join(parts)
    if isinstance(expr, PRODUCT_TYPES):
        rendered = []
        for child in expr.children:
            s = _expr_str(child)
            if isinstance(child, ADD_TYPES):
                s = f"({s})"
            rendered.append(s)
        return " * ".join(rendered)
    if isinstance(expr, QUOTIENT_TYPES):
        return f"{_expr_str(expr.numerator)} / {_expr_str(expr.denominator)}"
    if isinstance(expr, FLOORDIV_TYPES):
        return f"{_expr_str(expr.numerator)} // {_expr_str(expr.denominator)}"
    if isinstance(expr, REMAINDER_TYPES):
        return f"{_expr_str(expr.numerator)} % {_expr_str(expr.denominator)}"
    if isinstance(expr, POWER_TYPES):
        return f"{_expr_str(expr.base)} ** {_expr_str(expr.exponent)}"
    if isinstance(expr, CALL_TYPES):
        fn = _expr_str(expr.function)
        args = ", ".join(_expr_str(p) for p in expr.parameters)
        return f"{fn}({args})"
    return str(expr)


def _walk_term_expr(expr: Any) -> Iterable[Any]:
    """Yield every subexpression node in pre-order (handles Term/lanky/pymbolic)."""
    from loopty.backends.exprs import walk

    return walk(expr)


def _free_vars(expr: Any) -> set[str]:
    """All variable names (excluding subscript array bases and call functions)."""
    from loopty.ir.expr import (
        CALL_TYPES,
        EXPR_NODE_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, Reduction

    out: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, VAR_TYPES):
            out.add(node.name)
        elif isinstance(node, SUBSCRIPT_TYPES):
            idx = node.index if isinstance(node.index, tuple) else (node.index,)
            stack.extend(idx)
            if not isinstance(node.aggregate, VAR_TYPES):
                stack.append(node.aggregate)
        elif isinstance(node, Access):
            stack.extend(node.indices)
        elif isinstance(node, CALL_TYPES):
            stack.extend(node.parameters)
        elif isinstance(node, Reduction):
            inner_vars = _free_vars(node.body) - set(node.inames)
            out.update(inner_vars)
        elif isinstance(node, tuple | list):
            stack.extend(node)
        elif isinstance(node, EXPR_NODE_TYPES):
            from loopty.backends.exprs import expr_children

            stack.extend(expr_children(node))
    return out


def _arrays_read_in(expr: Any) -> set[str]:
    """Array names read via ``Subscript`` inside ``expr``."""
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    names: set[str] = set()
    for node in _walk_term_expr(expr):
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            names.add(node.aggregate.name)
    return names
