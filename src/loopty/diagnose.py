"""Compiler-bug bisector, cast-signedness verifier, and static performance advisor.

Provides three diagnostic tools built on Loopty's ``Term`` IR, ISL polyhedral
domains, and multi-backend lowering:

1. :func:`check_cast_safety` — statically proves non-negativity of unsigned
   casts and unsigned/``Nat`` subtractions via ISL, producing concrete domain
   boundary counterexamples when an expression can go negative.
2. :func:`diagnose_backend_miscompile` — runs a timeout-guarded differential
   matrix across ``(python_ref, c_O0, c_O3, opencl_O0, opencl_default)`` to
   classify optimizer miscompiles, backend codegen bugs, compiler hangs,
   floating-point numeric drift, and specification bugs.
3. :func:`advise_schedule` — statically audits schedules for cache set-aliasing
   strides, indirect inner-loop gathers/scatters, GPU ``__local`` occupancy
   cliffs, uncached per-launch contract checks, and hoistable loop-invariant
   subexpressions.
"""

from __future__ import annotations

import copy
import functools
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np

__all__ = [
    "AdviceList",
    "BackendDiagnosis",
    "BackendRun",
    "CastFinding",
    "CastStatus",
    "DEFAULT_BACKENDS",
    "DiagnosisClass",
    "FindingList",
    "PerfAdvice",
    "Severity",
    "advise_schedule",
    "check_cast_safety",
    "diagnose_backend_miscompile",
    "format_report",
]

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

DEFAULT_BACKENDS: tuple[str, ...] = (
    "python_ref",
    "c_O0",
    "c_O3",
    "opencl_O0",
    "opencl_default",
)

_UNSIGNED_DTYPE_ALIASES: dict[str, str] = {
    "uint8": "uint8",
    "uint16": "uint16",
    "uint32": "uint32",
    "uint64": "uint64",
    "uchar": "uint8",
    "ushort": "uint16",
    "uint": "uint32",
    "ulong": "uint64",
    "uint8_t": "uint8",
    "uint16_t": "uint16",
    "uint32_t": "uint32",
    "uint64_t": "uint64",
    "np.uint8": "uint8",
    "np.uint16": "uint16",
    "np.uint32": "uint32",
    "np.uint64": "uint64",
    "convert_uchar": "uint8",
    "convert_ushort": "uint16",
    "convert_uint": "uint32",
    "convert_ulong": "uint64",
}

_PURE_MATH_FUNCS: frozenset[str] = frozenset(
    {
        "abs",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "cbrt",
        "ceil",
        "conj",
        "copysign",
        "cos",
        "cosh",
        "erf",
        "erfc",
        "exp",
        "exp1",
        "exp2",
        "expm1",
        "fabs",
        "floor",
        "fma",
        "fmax",
        "fmin",
        "hypot",
        "imag",
        "j0",
        "j1",
        "ldexp",
        "log",
        "log10",
        "log1p",
        "log2",
        "max",
        "min",
        "pow",
        "real",
        "rint",
        "round",
        "rsqrt",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "trunc",
        "y0",
        "y1",
    }
)


# {{{ Report dataclasses & formatting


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


# }}}


# {{{ Shared IR & ISL helpers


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


def _unsigned_dtype_name(dtype_obj: Any) -> str | None:
    """Return canonical unsigned dtype name if ``dtype_obj`` is unsigned or ``Nat``."""
    if dtype_obj is None:
        return None
    if isinstance(dtype_obj, str):
        key = dtype_obj.strip().lower()
        if key == "nat":
            return "Nat"
        return _UNSIGNED_DTYPE_ALIASES.get(key)
    # lanky Sort(name="Nat", ...)
    if getattr(dtype_obj, "name", None) == "Nat":
        return "Nat"
    # loopy NumpyType
    np_dt = getattr(dtype_obj, "numpy_dtype", None)
    if np_dt is not None:
        return _unsigned_dtype_name(np_dt)
    if isinstance(dtype_obj, np.generic):
        return _unsigned_dtype_name(dtype_obj.dtype)
    try:
        dt = np.dtype(dtype_obj)
    except (TypeError, ValueError):
        return None
    if dt.kind == "u":
        return dt.name
    return None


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


def _is_nonneg_sort(dtype_obj: Any) -> bool:
    """Whether values of ``dtype_obj`` are guaranteed non-negative."""
    if _unsigned_dtype_name(dtype_obj) is not None:
        return True
    cls_name = type(dtype_obj).__name__
    return cls_name in ("Fin", "Distinct")


def _expr_str(expr: Any) -> str:
    """Compact readable string representation of a Term/pymbolic expression."""
    import pymbolic.primitives as prim

    if isinstance(expr, int | float | np.integer | np.floating):
        return str(expr)
    if isinstance(expr, prim.Variable):
        return str(expr.name)
    if isinstance(expr, prim.Subscript):
        agg = _expr_str(expr.aggregate)
        idx = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return f"{agg}[{', '.join(_expr_str(i) for i in idx)}]"
    if isinstance(expr, prim.Sum):
        parts: list[str] = []
        for pos, child in enumerate(expr.children):
            if isinstance(child, int | float | np.integer | np.floating) and child < 0:
                if pos == 0:
                    parts.append(str(child))
                else:
                    parts.append(f"- {-child}")
            elif (
                isinstance(child, prim.Product)
                and len(child.children) >= 2
                and isinstance(
                    child.children[0], int | float | np.integer | np.floating
                )
                and child.children[0] == -1
            ):
                rest = (
                    child.children[1]
                    if len(child.children) == 2
                    else prim.Product(child.children[1:])
                )
                if pos == 0:
                    parts.append(f"-{_expr_str(rest)}")
                else:
                    parts.append(f"- {_expr_str(rest)}")
            else:
                s = _expr_str(child)
                parts.append(s if pos == 0 else f"+ {s}")
        return " ".join(parts)
    if isinstance(expr, prim.Product):
        rendered = []
        for child in expr.children:
            s = _expr_str(child)
            if isinstance(child, prim.Sum):
                s = f"({s})"
            rendered.append(s)
        return " * ".join(rendered)
    if isinstance(expr, prim.Quotient):
        return f"{_expr_str(expr.numerator)} / {_expr_str(expr.denominator)}"
    if isinstance(expr, prim.FloorDiv):
        return f"{_expr_str(expr.numerator)} // {_expr_str(expr.denominator)}"
    if isinstance(expr, prim.Remainder):
        return f"{_expr_str(expr.numerator)} % {_expr_str(expr.denominator)}"
    if isinstance(expr, prim.Power):
        return f"{_expr_str(expr.base)} ** {_expr_str(expr.exponent)}"
    if isinstance(expr, prim.Call):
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
    import pymbolic.primitives as prim

    from loopty.ir.term import Access, Reduction

    out: set[str] = set()
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, prim.Variable):
            out.add(node.name)
        elif isinstance(node, prim.Subscript):
            idx = node.index if isinstance(node.index, tuple) else (node.index,)
            stack.extend(idx)
            if not isinstance(node.aggregate, prim.Variable):
                stack.append(node.aggregate)
        elif isinstance(node, Access):
            stack.extend(node.indices)
        elif isinstance(node, prim.Call):
            stack.extend(node.parameters)
        elif isinstance(node, Reduction):
            inner_vars = _free_vars(node.body) - set(node.inames)
            out.update(inner_vars)
        elif isinstance(node, tuple | list):
            stack.extend(node)
        elif isinstance(node, prim.ExpressionNode):
            from loopty.backends.exprs import expr_children

            stack.extend(expr_children(node))
    return out


def _arrays_read_in(expr: Any) -> set[str]:
    """Array names read via ``Subscript`` inside ``expr``."""
    import pymbolic.primitives as prim

    names: set[str] = set()
    for node in _walk_term_expr(expr):
        if isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            names.add(node.aggregate.name)
    return names


def _ensure_isl_params(
    domain: Any, extra_params: Iterable[str], nonneg_params: set[str]
) -> Any:
    """Return ``domain`` with ``extra_params`` added as ISL parameter dimensions."""
    import islpy as isl

    set_names = {
        domain.get_dim_name(isl.dim_type.set, k)
        for k in range(domain.dim(isl.dim_type.set))
    }
    param_names = {
        domain.get_dim_name(isl.dim_type.param, k)
        for k in range(domain.dim(isl.dim_type.param))
    }
    for name in sorted(extra_params):
        if name in set_names or name in param_names:
            continue
        pos = domain.dim(isl.dim_type.param)
        domain = domain.add_dims(isl.dim_type.param, 1)
        domain = domain.set_dim_name(isl.dim_type.param, pos, name)
        param_names.add(name)
        if name in nonneg_params:
            ls = isl.LocalSpace.from_space(domain.get_space())
            p_aff = isl.Aff.var_on_domain(ls, isl.dim_type.param, pos)
            zero = isl.Aff.zero_on_domain(ls)
            domain = domain.intersect(p_aff.ge_set(zero))
    return domain


def _expr_to_scaled_isl_aff(expr: Any, space: Any) -> tuple[Any, int] | None:
    """Convert an affine expression to ``(isl.Aff, positive_denom)`` or ``None``.

    Returns ``(aff, d)`` representing ``expr == aff / d`` with integer ``d >= 1``
    so exact rational/float-literal affine expressions like ``2.5*m - 1.5`` or
    ``2.0*m - 1.0`` can also be decided via ISL sign checks.
    """
    import islpy as isl
    import pymbolic.primitives as prim
    from loopy.symbolic import TypeCast

    ctx = space.get_ctx()
    ls = isl.LocalSpace.from_space(space)
    set_pos = {
        space.get_dim_name(isl.dim_type.set, k): k
        for k in range(space.dim(isl.dim_type.set))
    }
    param_pos = {
        space.get_dim_name(isl.dim_type.param, k): k
        for k in range(space.dim(isl.dim_type.param))
    }

    def _const(num: int) -> Any:
        return isl.Aff.val_on_domain(ls, isl.Val.int_from_si(ctx, num))

    def _scale(aff: Any, factor: int) -> Any:
        if factor == 1:
            return aff
        return aff.scale_val(isl.Val.int_from_si(ctx, factor))

    def _rec(node: Any) -> tuple[Any, int] | None:
        if isinstance(node, bool | np.bool_):
            return _const(int(node)), 1
        if isinstance(node, int | np.integer):
            return _const(int(node)), 1
        if isinstance(node, float | np.floating):
            val = float(node)
            if not math.isfinite(val):
                return None
            if val.is_integer():
                return _const(int(val)), 1
            frac = Fraction(val).limit_denominator(1024)
            if abs(float(frac) - val) <= 1e-12 * max(1.0, abs(val)):
                return _const(frac.numerator), frac.denominator
            return None
        if isinstance(node, prim.Variable):
            if node.name in set_pos:
                return (
                    isl.Aff.var_on_domain(ls, isl.dim_type.set, set_pos[node.name]),
                    1,
                )
            if node.name in param_pos:
                return (
                    isl.Aff.var_on_domain(ls, isl.dim_type.param, param_pos[node.name]),
                    1,
                )
            return None
        if isinstance(node, TypeCast):
            # Signed/floating cast preserves sign; unsigned cast does not.
            if _unsigned_dtype_name(node.type) is not None:
                return None
            return _rec(node.child)
        if isinstance(node, prim.Call):
            fn = getattr(node.function, "name", "")
            if fn == "cast" and len(node.parameters) == 2:
                if _unsigned_dtype_name(node.parameters[1]) is not None:
                    return None
                return _rec(node.parameters[0])
            return None
        if isinstance(node, prim.Sum):
            converted = [_rec(c) for c in node.children]
            if any(c is None for c in converted):
                return None
            denom = 1
            for item in converted:
                assert item is not None
                denom = math.lcm(denom, item[1])
            acc = _const(0)
            for item in converted:
                assert item is not None
                aff, d = item
                acc = acc.add(_scale(aff, denom // d))
            return acc, denom
        if isinstance(node, prim.Product):
            const_num = 1
            const_den = 1
            linear_aff: Any = None
            linear_den = 1
            for child in node.children:
                if isinstance(child, int | np.integer) and not isinstance(child, bool):
                    const_num *= int(child)
                elif isinstance(child, float | np.floating):
                    val = float(child)
                    if not math.isfinite(val):
                        return None
                    frac = Fraction(val).limit_denominator(1024)
                    if abs(float(frac) - val) > 1e-12 * max(1.0, abs(val)):
                        return None
                    const_num *= frac.numerator
                    const_den *= frac.denominator
                else:
                    if linear_aff is not None:
                        return None
                    res = _rec(child)
                    if res is None:
                        return None
                    linear_aff, linear_den = res
            g = math.gcd(abs(const_num), const_den)
            const_num //= g
            const_den //= g
            if linear_aff is None:
                return _const(const_num), const_den
            return _scale(linear_aff, const_num), linear_den * const_den
        if isinstance(node, prim.Quotient):
            num = _rec(node.numerator)
            den = _rec(node.denominator)
            if num is None or den is None:
                return None
            if not den[0].is_cst():
                return None
            den_val = den[0].get_constant_val().to_python()
            if den_val == 0:
                return None
            # (num_aff / num_d) / (den_val / den_d)
            sign = 1 if den_val > 0 else -1
            return (
                _scale(num[0], sign * den[1]),
                num[1] * abs(den_val),
            )
        if isinstance(node, prim.FloorDiv):
            num = _rec(node.numerator)
            if num is None or num[1] != 1:
                return None
            if (
                isinstance(node.denominator, int | np.integer)
                and not isinstance(node.denominator, bool)
                and int(node.denominator) > 0
            ):
                d = int(node.denominator)
                return num[0].scale_down_val(isl.Val.int_from_si(ctx, d)).floor(), 1
            return None
        return None

    return _rec(expr)


def _refine_domain_with_cond(domain: Any, cond: Any, *, truth: bool) -> Any:
    """Intersect ``domain`` with affine comparison ``cond`` (or its negation)."""
    import islpy as isl
    import pymbolic.primitives as prim

    if cond is None:
        return domain
    if isinstance(cond, prim.LogicalNot):
        return _refine_domain_with_cond(domain, cond.child, truth=not truth)
    if isinstance(cond, prim.LogicalAnd):
        if truth:
            for c in cond.children:
                domain = _refine_domain_with_cond(domain, c, truth=True)
            return domain
        # Negation of AND is OR
        pieces = [
            _refine_domain_with_cond(domain, c, truth=False) for c in cond.children
        ]
        acc = pieces[0]
        for p in pieces[1:]:
            acc = acc.union(p)
        return acc
    if isinstance(cond, prim.LogicalOr):
        if truth:
            pieces = [
                _refine_domain_with_cond(domain, c, truth=True) for c in cond.children
            ]
            acc = pieces[0]
            for p in pieces[1:]:
                acc = acc.union(p)
            return acc
        for c in cond.children:
            domain = _refine_domain_with_cond(domain, c, truth=False)
        return domain
    if isinstance(cond, prim.Comparison):
        op = cond.operator
        if not truth:
            flip = {
                "<": ">=",
                "<=": ">",
                ">": "<=",
                ">=": "<",
                "==": "!=",
                "!=": "==",
            }
            op = flip.get(op, op)
        lhs = _expr_to_scaled_isl_aff(cond.left, domain.get_space())
        rhs = _expr_to_scaled_isl_aff(cond.right, domain.get_space())
        if lhs is None or rhs is None:
            return domain
        ctx = domain.get_ctx()
        denom = math.lcm(lhs[1], rhs[1])
        la = lhs[0].scale_val(isl.Val.int_from_si(ctx, denom // lhs[1]))
        ra = rhs[0].scale_val(isl.Val.int_from_si(ctx, denom // rhs[1]))
        if op == "<":
            return domain.intersect(la.lt_set(ra))
        if op == "<=":
            return domain.intersect(la.le_set(ra))
        if op == ">":
            return domain.intersect(la.gt_set(ra))
        if op == ">=":
            return domain.intersect(la.ge_set(ra))
        if op == "==":
            return domain.intersect(la.eq_set(ra))
        if op == "!=":
            return domain.intersect(la.ne_set(ra))
    return domain


def _sample_isl_witness(
    neg_set: Any, aff: Any, denom: int
) -> tuple[dict[str, int], int | float]:
    """Return a deterministic minimal counterexample point and expression value."""
    import islpy as isl

    try:
        target = neg_set.lexmin()
        if target.is_empty():
            target = neg_set
    except Exception:  # noqa: BLE001
        target = neg_set
    pt = target.sample_point()
    witness: dict[str, int] = {}
    for k in range(target.dim(isl.dim_type.set)):
        name = target.get_dim_name(isl.dim_type.set, k) or f"i{k}"
        witness[name] = int(pt.get_coordinate_val(isl.dim_type.set, k).to_python())
    for k in range(target.dim(isl.dim_type.param)):
        name = target.get_dim_name(isl.dim_type.param, k) or f"p{k}"
        witness[name] = int(pt.get_coordinate_val(isl.dim_type.param, k).to_python())
    raw_val = int(aff.eval(pt).to_python())
    val: int | float = (
        raw_val // denom if raw_val % denom == 0 else raw_val / float(denom)
    )
    return witness, val


def _suggest_nonneg_guard(domain: Any, aff: Any, denom: int) -> str | None:
    """Derive a clean guard string like ``m >= 1`` from ``aff >= 0`` when simple."""
    import islpy as isl

    try:
        ls = isl.LocalSpace.from_space(domain.get_space())
        zero = isl.Aff.zero_on_domain(ls)
        safe = domain.intersect(aff.ge_set(zero))
        if safe.is_empty():
            return None
        diff = safe.gist(domain).coalesce()
        bsets = diff.get_basic_sets()
        if len(bsets) != 1:
            return None
        bs = bsets[0]
        if bs.dim(isl.dim_type.div) > 0:
            return None
        n_set = bs.dim(isl.dim_type.set)
        n_param = bs.dim(isl.dim_type.param)
        set_names = [bs.get_dim_name(isl.dim_type.set, k) for k in range(n_set)]
        param_names = [bs.get_dim_name(isl.dim_type.param, k) for k in range(n_param)]
        clauses: list[str] = []
        for c in bs.get_constraints():
            coeffs: list[tuple[str, int]] = []
            for k, name in enumerate(set_names):
                v = int(c.get_coefficient_val(isl.dim_type.set, k).to_python())
                if v != 0 and name:
                    coeffs.append((name, v))
            for k, name in enumerate(param_names):
                v = int(c.get_coefficient_val(isl.dim_type.param, k).to_python())
                if v != 0 and name:
                    coeffs.append((name, v))
            cst = int(c.get_constant_val().to_python())
            if len(coeffs) == 1:
                var_name, coeff = coeffs[0]
                if c.is_equality():
                    if (-cst) % coeff == 0:
                        clauses.append(f"{var_name} == {-cst // coeff}")
                elif coeff > 0:
                    # coeff * var + cst >= 0 => var >= ceil(-cst / coeff)
                    bound = math.ceil(-cst / coeff)
                    clauses.append(f"{var_name} >= {bound}")
                else:
                    # coeff * var + cst >= 0 => var <= floor(cst / -coeff)
                    bound = math.floor(cst / (-coeff))
                    clauses.append(f"{var_name} <= {bound}")
        if clauses:
            return " and ".join(clauses)
    except Exception:  # noqa: BLE001
        return None
    return None


# }}}


# {{{ 1. Static Unsigned-Cast & Signedness Safety Audit


def _is_obviously_nonneg(
    expr: Any,
    array_types: Mapping[str, Any],
    scalar_types: Mapping[str, Any],
    domain_vars: set[str],
) -> bool:
    """Fast structural non-negativity prover for non-affine expressions."""
    import pymbolic.primitives as prim
    from lanky.terms import Abs, Extremum

    if isinstance(expr, bool | np.bool_):
        return True
    if isinstance(expr, int | float | np.integer | np.floating):
        return bool(float(expr) >= 0.0)
    if isinstance(expr, Abs):
        return True
    if isinstance(expr, Extremum) and expr.function == "max":
        return any(
            _is_obviously_nonneg(c, array_types, scalar_types, domain_vars)
            for c in expr.arguments
        )
    if isinstance(expr, prim.Variable):
        if expr.name in scalar_types and _is_nonneg_sort(scalar_types[expr.name]):
            return True
        return False
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        arr = array_types.get(expr.aggregate.name)
        return arr is not None and _is_nonneg_sort(arr.dtype)
    if isinstance(expr, prim.Call):
        fn = getattr(expr.function, "name", "")
        if fn in ("abs", "fabs", "sqrt", "exp", "exp2", "hypot", "popcount", "clz"):
            return True
        if fn in ("max", "fmax") and any(
            _is_obviously_nonneg(p, array_types, scalar_types, domain_vars)
            for p in expr.parameters
        ):
            return True
        if fn == "cast" and len(expr.parameters) == 2:
            return _unsigned_dtype_name(expr.parameters[1]) is not None
        if fn in _UNSIGNED_DTYPE_ALIASES:
            return True
    if isinstance(expr, prim.Power):
        if (
            isinstance(expr.exponent, int | np.integer)
            and int(expr.exponent) >= 0
            and int(expr.exponent) % 2 == 0
        ):
            return True
        return _is_obviously_nonneg(expr.base, array_types, scalar_types, domain_vars)
    if isinstance(expr, prim.Product):
        # x * x is always non-negative
        from lanky.terms import structurally_equal

        if len(expr.children) == 2 and structurally_equal(
            expr.children[0], expr.children[1]
        ):
            return True
        return all(
            _is_obviously_nonneg(c, array_types, scalar_types, domain_vars)
            for c in expr.children
        )
    if isinstance(expr, prim.Sum):
        return all(
            _is_obviously_nonneg(c, array_types, scalar_types, domain_vars)
            for c in expr.children
        )
    return False


def _guard_proves_ge(guards: Sequence[Any], lhs: Any, rhs: Any) -> bool:
    """Return True if any active guard syntactically establishes ``lhs >= rhs``."""
    import pymbolic.primitives as prim
    from lanky.terms import structurally_equal

    for g in guards:
        if isinstance(g, prim.LogicalAnd):
            if _guard_proves_ge(g.children, lhs, rhs):
                return True
        elif isinstance(g, prim.Comparison):
            if (
                g.operator in (">=", ">", "==")
                and structurally_equal(g.left, lhs)
                and structurally_equal(g.right, rhs)
            ):
                return True
            if (
                g.operator in ("<=", "<", "==")
                and structurally_equal(g.left, rhs)
                and structurally_equal(g.right, lhs)
            ):
                return True
    return False


def _guard_proves_nonneg(guards: Sequence[Any], expr: Any) -> bool:
    """Return True if any active guard syntactically establishes ``expr >= 0``."""
    import pymbolic.primitives as prim
    from lanky.terms import structurally_equal

    for g in guards:
        if isinstance(g, prim.LogicalAnd):
            if _guard_proves_nonneg(g.children, expr):
                return True
        elif isinstance(g, prim.Comparison):
            if (
                g.operator in (">=", ">")
                and structurally_equal(g.left, expr)
                and isinstance(g.right, int | float | np.integer | np.floating)
                and float(g.right) >= 0.0
            ):
                return True
            if (
                g.operator in ("<=", "<")
                and structurally_equal(g.right, expr)
                and isinstance(g.left, int | float | np.integer | np.floating)
                and float(g.left) >= 0.0
            ):
                return True
    return False


def _audit_nonneg_expr(
    child: Any,
    *,
    domain: Any,
    guards: Sequence[Any],
    target_dtype: str,
    location: str,
    kind: str,
    array_types: Mapping[str, Any],
    scalar_types: Mapping[str, Any],
    nonneg_params: set[str],
    display_expr: str | None = None,
) -> CastFinding:
    """Check whether ``child >= 0`` holds over ``domain`` and build a CastFinding."""
    import islpy as isl

    expr_text = display_expr or _expr_str(child)

    # 1. Exact constant check
    if isinstance(child, int | float | np.integer | np.floating) and not isinstance(
        child, bool | np.bool_
    ):
        val: int | float = (
            int(child) if isinstance(child, int | np.integer) else float(child)
        )
        if val >= 0:
            return CastFinding(
                location=location,
                expr=expr_text,
                target_dtype=target_dtype,
                status="SAFE",
                witness=None,
                recommendation="",
                kind=kind,
            )
        return CastFinding(
            location=location,
            expr=expr_text,
            target_dtype=target_dtype,
            status="POTENTIAL_NEGATIVE",
            witness={"value": int(val) if float(val).is_integer() else 0},
            witness_value=val,
            recommendation=(
                f"Negative constant ({val}) converted to unsigned `{target_dtype}` "
                "is undefined/clamped on OpenCL devices; cast to `np.float64` or "
                "`np.int64` instead."
            ),
            kind=kind,
        )

    # 2. ISL affine decision procedure
    free = _free_vars(child)
    # Only promote scalar parameters (not arrays or non-integer vars) to ISL params
    scalar_free = {name for name in free if name not in array_types}
    ext_domain = _ensure_isl_params(domain, scalar_free, nonneg_params)
    aff_pair = _expr_to_scaled_isl_aff(child, ext_domain.get_space())
    if aff_pair is not None:
        aff, denom = aff_pair
        ls = isl.LocalSpace.from_space(ext_domain.get_space())
        zero = isl.Aff.zero_on_domain(ls)
        neg_set = ext_domain.intersect(aff.lt_set(zero))
        if neg_set.is_empty():
            return CastFinding(
                location=location,
                expr=expr_text,
                target_dtype=target_dtype,
                status="SAFE",
                witness=None,
                recommendation="",
                kind=kind,
            )
        witness, wval = _sample_isl_witness(neg_set, aff, denom)
        guard_hint = _suggest_nonneg_guard(ext_domain, aff, denom)
        guard_clause = (
            f"add a guard (`if {guard_hint}:`)"
            if guard_hint
            else "guard the domain so the expression is >= 0"
        )
        rec = (
            f"`{expr_text}` can evaluate to {wval} (negative) when "
            f"{', '.join(f'{k}={v}' for k, v in sorted(witness.items()))}, "
            f"which may wrap or silently clamp to 0 under unsigned `{target_dtype}` "
            f"(e.g. OpenCL `convert_ulong`); {guard_clause} or cast explicitly to "
            "`np.float64` / `np.int64`."
        )
        return CastFinding(
            location=location,
            expr=expr_text,
            target_dtype=target_dtype,
            status="POTENTIAL_NEGATIVE",
            witness=witness,
            witness_value=wval,
            recommendation=rec,
            kind=kind,
        )

    # 3. Syntactic guards / obviously non-negative forms
    if _guard_proves_nonneg(guards, child) or _is_obviously_nonneg(
        child, array_types, scalar_types, set()
    ):
        return CastFinding(
            location=location,
            expr=expr_text,
            target_dtype=target_dtype,
            status="SAFE",
            witness=None,
            recommendation="",
            kind=kind,
        )

    # 4. Non-affine expression: cannot statically prove non-negativity
    return CastFinding(
        location=location,
        expr=expr_text,
        target_dtype=target_dtype,
        status="UNPROVEN",
        witness=None,
        recommendation=(
            f"Cannot statically prove `{expr_text} >= 0` before unsigned "
            f"`{target_dtype}` conversion; add an explicit `>= 0` guard, clamp "
            "with `max(0, ...)`, or use signed `np.int64` / `np.float64`."
        ),
        kind=kind,
    )


def _split_subtraction(node: Any) -> tuple[Any, Any] | None:
    """Split ``lhs - rhs`` (``Difference`` or sum with negated term) into operands."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Difference

    if not isinstance(node, prim.Sum):
        return None
    children = node.children
    if len(children) < 2:
        return None
    last = children[-1]
    is_diff = isinstance(node, Difference)
    if (
        isinstance(last, prim.Product)
        and len(last.children) >= 2
        and isinstance(last.children[0], int | float | np.integer | np.floating)
        and last.children[0] == -1
    ):
        rhs = (
            last.children[1]
            if len(last.children) == 2
            else prim.Product(last.children[1:])
        )
        lhs = children[0] if len(children) == 2 else type(node)(children[:-1])
        return lhs, rhs
    if (
        is_diff
        and isinstance(last, int | float | np.integer | np.floating)
        and last < 0
    ):
        lhs = children[0] if len(children) == 2 else type(node)(children[:-1])
        return lhs, -last
    return None


def _expr_unsigned_dtype(
    expr: Any,
    array_types: Mapping[str, Any],
    scalar_types: Mapping[str, Any],
) -> str | None:
    """Infer whether ``expr`` directly holds an unsigned or ``Nat`` value."""
    import pymbolic.primitives as prim
    from loopy.symbolic import TypeCast

    if isinstance(expr, prim.Variable):
        return _unsigned_dtype_name(scalar_types.get(expr.name))
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        arr = array_types.get(expr.aggregate.name)
        return _unsigned_dtype_name(arr.dtype) if arr is not None else None
    if isinstance(expr, np.unsignedinteger):
        return _unsigned_dtype_name(expr.dtype)
    if isinstance(expr, TypeCast):
        return _unsigned_dtype_name(expr.type)
    if isinstance(expr, prim.Call):
        fn = getattr(expr.function, "name", "")
        if fn == "cast" and len(expr.parameters) == 2:
            return _unsigned_dtype_name(expr.parameters[1])
        if fn in _UNSIGNED_DTYPE_ALIASES:
            return _UNSIGNED_DTYPE_ALIASES[fn]
    return None


def check_cast_safety(
    kernel_or_sched: Any,
    *,
    include_safe: bool = True,
) -> FindingList:
    """Statically audit unsigned casts and unsigned/``Nat`` subtractions via ISL.

    Parameters
    ----------
    kernel_or_sched:
        A Loopty ``@kernel``, :class:`~loopty.Schedule`, or :class:`~loopty.Term`.
    include_safe:
        When ``True`` (default), include findings statically proven ``"SAFE"``
        alongside ``"POTENTIAL_NEGATIVE"`` and ``"UNPROVEN"`` findings.
    """
    import pymbolic.primitives as prim
    from loopy.symbolic import TypeCast

    from loopty.ir.term import ArrType, Reduction
    from loopty.verify.named import as_isl_set

    term, _sched = _unwrap_term_and_schedule(kernel_or_sched)
    array_types = term.array_types
    scalar_types: dict[str, Any] = {
        name: typ for name, typ in term.params if not isinstance(typ, ArrType)
    }
    nonneg_params: set[str] = set(term.sizes) | {
        name for name, typ in scalar_types.items() if _is_nonneg_sort(typ)
    }

    findings: list[CastFinding] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    def _record(finding: CastFinding) -> None:
        if not include_safe and finding.status == "SAFE":
            return
        key = (finding.location, finding.kind, finding.target_dtype, finding.expr)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(finding)

    def _inspect_expr(
        node: Any,
        domain: Any,
        guards: tuple[Any, ...],
        location: str,
    ) -> None:
        if isinstance(node, Reduction):
            red_dom = as_isl_set(node.domain)
            _inspect_expr(node.body, red_dom, guards, f"{location} (reduction)")
            return

        if isinstance(node, prim.If):
            _inspect_expr(node.condition, domain, guards, location)
            then_dom = _refine_domain_with_cond(domain, node.condition, truth=True)
            else_dom = _refine_domain_with_cond(domain, node.condition, truth=False)
            _inspect_expr(node.then, then_dom, (*guards, node.condition), location)
            _inspect_expr(
                node.else_,
                else_dom,
                (*guards, prim.LogicalNot(node.condition)),
                location,
            )
            return

        # Explicit unsigned cast: loopty.math.cast(x, np.uint64), np.uint64(x), TypeCast
        cast_target: str | None = None
        cast_child: Any = None
        if isinstance(node, prim.Call):
            fn = getattr(node.function, "name", "")
            if fn == "cast" and len(node.parameters) == 2:
                cast_target = _unsigned_dtype_name(node.parameters[1])
                cast_child = node.parameters[0]
            elif fn in _UNSIGNED_DTYPE_ALIASES and len(node.parameters) == 1:
                cast_target = _UNSIGNED_DTYPE_ALIASES[fn]
                cast_child = node.parameters[0]
        elif isinstance(node, TypeCast):
            cast_target = _unsigned_dtype_name(node.type)
            cast_child = node.child

        if cast_target is not None:
            finding = _audit_nonneg_expr(
                cast_child,
                domain=domain,
                guards=guards,
                target_dtype=cast_target,
                location=location,
                kind="unsigned_cast",
                array_types=array_types,
                scalar_types=scalar_types,
                nonneg_params=nonneg_params,
            )
            _record(finding)
            _inspect_expr(cast_child, domain, guards, location)
            return

        # Unsigned / Nat subtraction: lhs - rhs where operands are unsigned/Nat
        sub = _split_subtraction(node)
        if sub is not None:
            lhs, rhs = sub
            u_lhs = _expr_unsigned_dtype(lhs, array_types, scalar_types)
            u_rhs = _expr_unsigned_dtype(rhs, array_types, scalar_types)
            u_type = u_lhs or u_rhs
            if u_type is not None:
                if _guard_proves_ge(guards, lhs, rhs):
                    _record(
                        CastFinding(
                            location=location,
                            expr=_expr_str(node),
                            target_dtype=u_type,
                            status="SAFE",
                            witness=None,
                            recommendation="",
                            kind="unsigned_subtraction",
                        )
                    )
                else:
                    finding = _audit_nonneg_expr(
                        node,
                        domain=domain,
                        guards=guards,
                        target_dtype=u_type,
                        location=location,
                        kind="unsigned_subtraction",
                        array_types=array_types,
                        scalar_types=scalar_types,
                        nonneg_params=nonneg_params,
                        display_expr=_expr_str(node),
                    )
                    # Unconstrained unsigned/Nat array subtraction `a[i] - b[i]`
                    # can underflow whenever `a[i] < b[i]` (unless guarded).
                    if (
                        finding.status == "UNPROVEN"
                        and u_lhs is not None
                        and u_rhs is not None
                    ):
                        lhs_s, rhs_s = _expr_str(lhs), _expr_str(rhs)
                        finding = CastFinding(
                            location=location,
                            expr=_expr_str(node),
                            target_dtype=u_type,
                            status="POTENTIAL_NEGATIVE",
                            witness=None,
                            recommendation=(
                                f"Unsigned/`{u_type}` subtraction `{lhs_s} - {rhs_s}` "
                                f"underflows when `{lhs_s} < {rhs_s}`; guard with "
                                f"`if {lhs_s} >= {rhs_s}:` or cast operands to "
                                "`np.int64` / `np.float64` before subtracting."
                            ),
                            kind="unsigned_subtraction",
                        )
                    _record(finding)

        # Recurse into children
        from loopty.backends.exprs import expr_children

        for child in expr_children(node):
            _inspect_expr(child, domain, guards, location)

    for stmt in term.stmts:
        loc = f"{term.name}:{stmt.id}"
        if stmt.where:
            loc = f"{loc} ({stmt.where})"
        dom = as_isl_set(stmt.domain)
        guards: tuple[Any, ...] = (stmt.guard,) if stmt.guard is not None else ()
        if stmt.guard is not None:
            dom = _refine_domain_with_cond(dom, stmt.guard, truth=True)

        before_count = len(findings)
        _inspect_expr(stmt.expr, dom, guards, loc)
        for idx_expr in stmt.assignee.indices:
            _inspect_expr(idx_expr, dom, guards, f"{loc}[index]")

        # Implicit unsigned/Nat store: e.g. `out[m] = 2 * m - 1` into Nat/uint64 array
        target_arr = array_types.get(stmt.assignee.array)
        target_u = (
            _unsigned_dtype_name(target_arr.dtype) if target_arr is not None else None
        )
        if target_u is not None and len(findings) == before_count:
            # Skip if RHS is already an explicit unsigned cast or plain unsigned load
            rhs_u = _expr_unsigned_dtype(stmt.expr, array_types, scalar_types)
            if rhs_u is None and not isinstance(stmt.expr, Reduction):
                finding = _audit_nonneg_expr(
                    stmt.expr,
                    domain=dom,
                    guards=guards,
                    target_dtype=target_u,
                    location=loc,
                    kind="unsigned_store",
                    array_types=array_types,
                    scalar_types=scalar_types,
                    nonneg_params=nonneg_params,
                )
                _record(finding)

    return FindingList(findings)


# }}}


# {{{ 2. Differential Compiler-Bug & Hang Bisector


def _copy_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in inputs.items():
        if hasattr(v, "copy"):
            out[k] = v.copy()
        else:
            out[k] = copy.deepcopy(v)
    return out


def _as_numpy_dict(
    raw: Mapping[str, Any], output_names: Sequence[str]
) -> dict[str, np.ndarray]:
    from loopty.backends.standalone import buffer_of

    out: dict[str, np.ndarray] = {}
    for name in output_names:
        if name in raw:
            out[name] = np.array(buffer_of(raw[name]), copy=True)
    return out


def _compare_outputs(
    got: Mapping[str, np.ndarray],
    ref: Mapping[str, np.ndarray],
    *,
    rtol: float,
    atol: float,
) -> tuple[
    bool,
    bool,
    float,
    float,
    str | None,
    tuple[int, ...] | None,
    Any,
    Any,
]:
    """Compare ``got`` against ``ref``.

    Returns ``(within_tol, is_numeric_drift, max_abs, max_rel, first_name,
    first_idx, got_val, ref_val)``.
    """
    max_abs = 0.0
    max_rel = 0.0
    first_name: str | None = None
    first_idx: tuple[int, ...] | None = None
    first_got: Any = None
    first_ref: Any = None
    within_tol = True
    drift_candidate = True

    for name in sorted(ref.keys()):
        if name not in got:
            return False, False, float("inf"), float("inf"), name, (), None, None
        a = np.asarray(got[name])
        b = np.asarray(ref[name])
        if a.shape != b.shape:
            return (
                False,
                False,
                float("inf"),
                float("inf"),
                name,
                (),
                a.shape,
                b.shape,
            )
        if a.size == 0:
            continue

        is_float = b.dtype.kind in "fc" or a.dtype.kind in "fc"
        if not is_float:
            mismatch = a != b
            if np.any(mismatch):
                within_tol = False
                drift_candidate = False
                idx = tuple(int(i) for i in np.argwhere(mismatch)[0])
                diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
                ma = float(np.max(diff))
                denom = np.maximum(np.abs(b.astype(np.float64)), 1.0)
                mr = float(np.max(diff / denom))
                max_abs = max(max_abs, ma)
                max_rel = max(max_rel, mr)
                if first_name is None:
                    first_name = name
                    first_idx = idx
                    first_got = a[idx].item()
                    first_ref = b[idx].item()
            continue

        af = a.astype(
            np.complex128 if np.iscomplexobj(a) or np.iscomplexobj(b) else np.float64
        )
        bf = b.astype(af.dtype)
        both_nan = np.isnan(af) & np.isnan(bf)
        same_inf = np.isinf(af) & np.isinf(bf) & (af == bf)
        nonfinite_bad = (~np.isfinite(af) | ~np.isfinite(bf)) & ~(both_nan | same_inf)
        abs_diff = np.where(both_nan | same_inf, 0.0, np.abs(af - bf))
        ref_mag = np.abs(bf)
        rel_diff = np.where(
            both_nan | same_inf,
            0.0,
            abs_diff / np.where(ref_mag > 0.0, ref_mag, 1.0),
        )
        bad = nonfinite_bad | (abs_diff > (atol + rtol * ref_mag))

        if np.any(nonfinite_bad):
            within_tol = False
            drift_candidate = False
            idx = tuple(int(i) for i in np.argwhere(nonfinite_bad)[0])
            max_abs = float("inf")
            max_rel = float("inf")
            if first_name is None:
                first_name = name
                first_idx = idx
                first_got = a[idx].item()
                first_ref = b[idx].item()
            continue

        cur_abs = float(np.max(abs_diff))
        cur_rel = float(np.max(rel_diff))
        max_abs = max(max_abs, cur_abs)
        max_rel = max(max_rel, cur_rel)

        if np.any(bad):
            within_tol = False
            idx = tuple(int(i) for i in np.argwhere(bad)[0])
            if first_name is None:
                first_name = name
                first_idx = idx
                first_got = a[idx].item()
                first_ref = b[idx].item()
            # Floating-point FMA/reassociation drift bound
            is_f32 = b.dtype in (np.dtype(np.float32), np.dtype(np.complex64))
            drift_r = max(1e-3 if is_f32 else 1e-6, rtol * 1e3)
            drift_a = max(1e-3 if is_f32 else 1e-6, atol * 1e3)
            exceeds_drift = np.any(abs_diff > (drift_a + drift_r * ref_mag))
            if exceeds_drift:
                drift_candidate = False

    return (
        within_tol,
        (not within_tol) and drift_candidate,
        max_abs,
        max_rel,
        first_name,
        first_idx,
        first_got,
        first_ref,
    )


def _backend_meta(name: str) -> tuple[str, str]:
    """Return ``(family, opt_level)`` for a backend matrix entry."""
    if name == "python_ref":
        return "python", "ref"
    if name.startswith("c_"):
        lvl = name[2:]
        return "c", ("O0" if lvl in ("O0", "opt0", "unopt") else "opt")
    if name.startswith("opencl_"):
        lvl = name[7:]
        return "opencl", ("O0" if lvl in ("O0", "opt_disable", "unopt") else "opt")
    if name.endswith("_O0"):
        return name[:-3], "O0"
    return name, "opt"


def _run_with_timeout(
    fn: Callable[[], Any], timeout_s: float
) -> tuple[bool, Any, BaseException | None]:
    """Run ``fn`` in a daemon thread enforcing ``timeout_s``."""
    result_box: list[Any] = []
    error_box: list[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(fn())
        except BaseException as exc:  # noqa: BLE001
            error_box.append(exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)
    if thread.is_alive():
        return False, None, None
    if error_box:
        return True, None, error_box[0]
    return True, result_box[0] if result_box else None, None


def _run_python_ref(
    sched: Any,
    term: Any,
    inputs: Mapping[str, Any],
    output_names: Sequence[str],
    timeout_s: float,
) -> tuple[RunStatus, dict[str, np.ndarray] | None, str, float]:
    t0 = time.perf_counter()

    def _exec() -> dict[str, np.ndarray]:
        from loopty.ir.interpret import interpret

        copied = _copy_inputs(inputs)
        with np.errstate(all="ignore"):
            interpret(term, copied)
        return _as_numpy_dict(copied, output_names)

    done, res, exc = _run_with_timeout(_exec, timeout_s)
    elapsed = time.perf_counter() - t0
    if not done:
        return "TIMEOUT", None, f"timed out after {timeout_s:g}s", elapsed
    if exc is not None:
        return "RUNTIME_ERROR", None, f"{type(exc).__name__}: {exc}", elapsed
    return "OK", res, "", elapsed


def _find_c_compiler() -> str | None:
    for env_var in ("LOOPTY_CC", "CC"):
        val = os.environ.get(env_var)
        if val:
            found = shutil.which(val)
            if found:
                return found
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _run_c_subprocess(
    sched: Any,
    inputs: Mapping[str, Any],
    *,
    opt_flag: str,
    timeout_s: float,
) -> tuple[RunStatus, dict[str, np.ndarray] | None, str, float]:
    """Compile and execute a standalone C harness in a timeout-guarded subprocess."""
    cc = _find_c_compiler()
    if cc is None:
        return "SKIPPED", None, "no C compiler (gcc/clang/cc) found", 0.0

    from loopty.backends import known_faults
    from loopty.backends.standalone import NotCovered, Stage, program_for

    t0 = time.perf_counter()
    try:
        stage = Stage.of(sched, "c")
        program = program_for(stage, [inputs])
    except NotCovered as exc:
        return "SKIPPED", None, f"standalone C skipped: {exc}", time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        return (
            "COMPILE_ERROR",
            None,
            f"C lowering failed: {type(exc).__name__}: {exc}",
            time.perf_counter() - t0,
        )

    flags = ["-std=c99", opt_flag, "-fwrapv"]
    with tempfile.TemporaryDirectory(prefix="loopty_diagnose_c_") as folder:
        source_path = Path(folder) / "kernel.c"
        bin_path = Path(folder) / "kernel"
        source_path.write_text(program.text(), encoding="utf-8")
        cmd = [cc, *flags, str(source_path), "-o", str(bin_path), "-lm"]
        try:
            made = known_faults.limited_run(cmd, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            cc_name = Path(cc).name
            return (
                "TIMEOUT",
                None,
                f"C compiler ({cc_name} {opt_flag}) timed out after {timeout_s:g}s",
                time.perf_counter() - t0,
            )
        if made.returncode != 0:
            err = (made.stderr or "").strip().splitlines()
            msg = err[0][:200] if err else f"exit code {made.returncode}"
            return "COMPILE_ERROR", None, msg, time.perf_counter() - t0

        rem = max(0.5, timeout_s - (time.perf_counter() - t0))
        try:
            ran = known_faults.limited_run([str(bin_path)], timeout=rem)
        except subprocess.TimeoutExpired:
            return (
                "TIMEOUT",
                None,
                f"C binary ({opt_flag}) timed out after {timeout_s:g}s",
                time.perf_counter() - t0,
            )
        if ran.returncode != 0:
            err = (ran.stderr or "").strip().splitlines()
            msg = err[0][:200] if err else f"exit code {ran.returncode}"
            return "RUNTIME_ERROR", None, msg, time.perf_counter() - t0

        numbers = [
            float.fromhex(tok) if "x" in tok or "n" in tok else int(tok)
            for tok in ran.stdout.split()
        ]
        raw_out = program.read(numbers)[0]
        outputs = stage.left(inputs, raw_out)
        return "OK", outputs, "", time.perf_counter() - t0


def _run_opencl_subprocess(
    sched: Any,
    inputs: Mapping[str, Any],
    *,
    build_flags: Sequence[str],
    timeout_s: float,
) -> tuple[RunStatus, dict[str, np.ndarray] | None, str, float]:
    """Compile and run an OpenCL kernel in an isolated timeout-guarded subprocess."""
    import importlib.util
    import json

    if importlib.util.find_spec("pyopencl") is None:
        return "SKIPPED", None, "pyopencl not installed", 0.0

    from loopty.backends import known_faults
    from loopty.backends.standalone import NotCovered, Stage, opencl_program

    devices, dev_state = known_faults.opencl_devices()
    if dev_state != "done" or not devices:
        return "SKIPPED", None, "no OpenCL device available", 0.0
    device = next((d for d in devices if d.has_doubles), devices[0])

    t0 = time.perf_counter()
    try:
        stage = Stage.of(sched, "opencl")
        program = opencl_program(stage, [inputs])
    except NotCovered as exc:
        return (
            "SKIPPED",
            None,
            f"standalone OpenCL skipped: {exc}",
            time.perf_counter() - t0,
        )
    except Exception as exc:  # noqa: BLE001
        return (
            "COMPILE_ERROR",
            None,
            f"OpenCL lowering failed: {type(exc).__name__}: {exc}",
            time.perf_counter() - t0,
        )

    with (
        tempfile.TemporaryDirectory(prefix="loopty_diagnose_cl_") as folder,
        tempfile.TemporaryFile("w+") as out_file,
    ):
        script = Path(folder) / "kernel_cl.py"
        script.write_text(program.text(), encoding="utf-8")
        cmd = [
            sys.executable,
            "-P",
            "-W",
            "ignore",
            str(script),
            str(device.platform),
            str(device.index),
            *build_flags,
        ]
        try:
            done = known_faults.limited_run(cmd, timeout=timeout_s, stdout=out_file)
        except subprocess.TimeoutExpired:
            opt_desc = " ".join(build_flags) or "default options"
            return (
                "TIMEOUT",
                None,
                f"OpenCL ({device.title}, {opt_desc}) timed out after {timeout_s:g}s",
                time.perf_counter() - t0,
            )
        out_file.seek(0)
        lines = out_file.read().splitlines()

    if done.returncode != 0:
        err = (done.stderr or "").strip().splitlines()
        msg = err[-1][:200] if err else f"exit code {done.returncode}"
        status: RunStatus = "COMPILE_ERROR" if done.returncode == 1 else "RUNTIME_ERROR"
        return status, None, msg, time.perf_counter() - t0

    prefix = "loopty "
    answers = [
        json.loads(line[len(prefix) :]) for line in lines if line.startswith(prefix)
    ]
    if len(answers) != len(program.calls):
        return (
            "RUNTIME_ERROR",
            None,
            "OpenCL driver exited without output",
            time.perf_counter() - t0,
        )

    call = program.calls[0]
    raw_out = {
        name: np.frombuffer(bytes.fromhex(hex_text), call[name].dtype)[
            : call[name].size
        ].reshape(call[name].shape)
        for name, hex_text in zip(program.outputs, answers[0], strict=True)
    }
    outputs = stage.left(inputs, raw_out)
    return "OK", outputs, "", time.perf_counter() - t0


def _workaround_for(family: str, *, is_hang: bool = False) -> str:
    if family == "opencl":
        return (
            'Pass `build_options=["-cl-opt-disable"]` (disables OpenCL backend '
            "optimizer passes such as SROA/InstCombine)."
        )
    if family == "c":
        if is_hang:
            return (
                'Compile with `opt_level=0` or `extra_flags=["-O1"]` to bypass '
                "the stalling C optimizer pass."
            )
        return (
            'Compile with `opt_level=1` (`extra_flags=["-O1"]`) or '
            "`opt_level=0` (`-O0`) as an immediate workaround, and bisect with "
            "`-fno-tree-vectorize` / `-fno-strict-aliasing`."
        )
    return (
        f"Disable optimization on backend `{family}` or switch to an unaffected target."
    )


def diagnose_backend_miscompile(
    sched: Any,
    inputs: Mapping[str, Any],
    *,
    backends: Sequence[str] | None = None,
    rtol: float = 1e-12,
    atol: float = 1e-12,
    timeout_s: float = 30.0,
    expected: Mapping[str, np.ndarray] | None = None,
    runners: Mapping[str, Callable[[Any, Mapping[str, Any]], Mapping[str, np.ndarray]]]
    | None = None,
) -> BackendDiagnosis:
    """Differentially bisect compiler miscompiles and hangs across backends.

    Executes ``(python_ref, c_O0, c_O3, opencl_O0, opencl_default)`` by default,
    skipping unavailable backends cleanly and enforcing ``timeout_s`` per
    compile/run step so compiler hangs never deadlock.

    Parameters
    ----------
    sched:
        A Loopty :class:`~loopty.Schedule` or ``@kernel``.
    inputs:
        Mapping of kernel parameter names to NumPy arrays / scalars.
    backends:
        Explicit ordered sequence of backend names to probe; defaults to
        :data:`DEFAULT_BACKENDS`.
    rtol, atol:
        Relative and absolute comparison tolerances against ``python_ref``.
    timeout_s:
        Maximum wall-clock seconds per compile/run backend entry.
    expected:
        Optional ground-truth oracle mapping output array names to expected
        arrays; used to detect ``"MATH_OR_SPEC_BUG"`` when ``python_ref`` itself
        disagrees with the mathematical specification.
    runners:
        Optional mapping of ``backend_name -> callable(sched, copied_inputs) ->
        outputs_dict`` for testing or integrating custom backend harnesses.
    """
    from loopty.schedule import Schedule

    term, resolved_sched = _unwrap_term_and_schedule(sched)
    if resolved_sched is None:
        resolved_sched = Schedule(sched, target="c")

    # Determine output parameter names written by the kernel
    param_set = set(term.param_names)
    written = [
        name
        for name in dict.fromkeys(stmt.assignee.array for stmt in term.stmts)
        if name in param_set
    ]
    if not written and expected is not None:
        written = list(expected.keys())

    matrix = tuple(backends) if backends is not None else DEFAULT_BACKENDS
    custom = dict(runners or {})

    # 1. Always establish python_ref first
    raw_runs: dict[str, BackendRun] = {}
    ref_outputs: dict[str, np.ndarray] | None = None

    if "python_ref" in custom:
        t0 = time.perf_counter()
        done, res, exc = _run_with_timeout(
            lambda: _as_numpy_dict(
                custom["python_ref"](resolved_sched, _copy_inputs(inputs)), written
            ),
            timeout_s,
        )
        elapsed = time.perf_counter() - t0
        if not done:
            ref_status: RunStatus = "TIMEOUT"
            ref_detail = f"python_ref timed out after {timeout_s:g}s"
        elif exc is not None:
            ref_status = "RUNTIME_ERROR"
            ref_detail = f"{type(exc).__name__}: {exc}"
        else:
            ref_status = "OK"
            ref_outputs = res
            ref_detail = ""
    else:
        ref_status, ref_outputs, ref_detail, elapsed = _run_python_ref(
            resolved_sched, term, inputs, written, timeout_s
        )

    if ref_status != "OK" or ref_outputs is None:
        ref_run = BackendRun(
            backend="python_ref",
            family="python",
            opt_level="ref",
            status=ref_status,
            elapsed_s=elapsed,
            detail=ref_detail,
        )
        return BackendDiagnosis(
            classification="MATH_OR_SPEC_BUG",
            kernel_name=term.name,
            runs=(ref_run,),
            failing_backend="python_ref",
            summary=f"Python reference execution failed: {ref_detail}",
            workaround=(
                "Fix the kernel specification or input contract before comparing "
                "backends."
            ),
        )

    if expected is not None:
        exp_np = {k: np.asarray(v) for k, v in expected.items()}
        ok, _drift, ma, mr, fname, fidx, fgot, fref = _compare_outputs(
            ref_outputs, exp_np, rtol=rtol, atol=atol
        )
        if not ok:
            ref_run = BackendRun(
                backend="python_ref",
                family="python",
                opt_level="ref",
                status="DIVERGED",
                elapsed_s=elapsed,
                max_abs_err=ma,
                max_rel_err=mr,
                first_failing_output=fname,
                first_failing_index=fidx,
                got_value=fgot,
                ref_value=fref,
                detail="disagrees with expected oracle",
                outputs=ref_outputs,
            )
            return BackendDiagnosis(
                classification="MATH_OR_SPEC_BUG",
                kernel_name=term.name,
                runs=(ref_run,),
                failing_backend="python_ref",
                max_abs_err=ma,
                max_rel_err=mr,
                first_failing_output=fname,
                first_failing_index=fidx,
                summary=(
                    f"python_ref disagrees with expected oracle "
                    f"(max_abs={ma:.3e}, max_rel={mr:.3e})."
                ),
                workaround=(
                    "Fix the mathematical formula or domain bounds in the @kernel."
                ),
            )

    raw_runs["python_ref"] = BackendRun(
        backend="python_ref",
        family="python",
        opt_level="ref",
        status="OK",
        elapsed_s=elapsed,
        max_abs_err=0.0,
        max_rel_err=0.0,
        outputs=ref_outputs,
    )

    # 2. Run remaining backends in the differential matrix
    drift_flags: dict[str, bool] = {}

    for bname in matrix:
        if bname == "python_ref":
            continue
        family, opt_level = _backend_meta(bname)
        if bname in custom:
            t0 = time.perf_counter()
            fn = custom[bname]
            done, res, exc = _run_with_timeout(
                functools.partial(fn, resolved_sched, _copy_inputs(inputs)),
                timeout_s,
            )
            b_elapsed = time.perf_counter() - t0
            if not done:
                status: RunStatus = "TIMEOUT"
                b_out = None
                detail = f"{bname} timed out after {timeout_s:g}s"
            elif exc is not None:
                status = "RUNTIME_ERROR"
                b_out = None
                detail = f"{type(exc).__name__}: {exc}"
            elif res is None:
                status = "SKIPPED"
                b_out = None
                detail = "runner returned None (skipped)"
            else:
                status = "OK"
                b_out = _as_numpy_dict(res, written)
                detail = ""
        elif bname == "c_O0":
            status, b_out, detail, b_elapsed = _run_c_subprocess(
                resolved_sched, inputs, opt_flag="-O0", timeout_s=timeout_s
            )
        elif bname == "c_O3":
            status, b_out, detail, b_elapsed = _run_c_subprocess(
                resolved_sched, inputs, opt_flag="-O3", timeout_s=timeout_s
            )
        elif bname == "opencl_O0":
            status, b_out, detail, b_elapsed = _run_opencl_subprocess(
                resolved_sched,
                inputs,
                build_flags=["-cl-opt-disable"],
                timeout_s=timeout_s,
            )
        elif bname == "opencl_default":
            status, b_out, detail, b_elapsed = _run_opencl_subprocess(
                resolved_sched, inputs, build_flags=[], timeout_s=timeout_s
            )
        else:
            status = "SKIPPED"
            b_out = None
            detail = f"unknown backend {bname!r}"
            b_elapsed = 0.0

        if status == "OK" and b_out is not None:
            ok, is_drift, ma, mr, fname, fidx, fgot, fref = _compare_outputs(
                b_out, ref_outputs, rtol=rtol, atol=atol
            )
            drift_flags[bname] = is_drift
            raw_runs[bname] = BackendRun(
                backend=bname,
                family=family,
                opt_level=opt_level,
                status="OK" if ok else "DIVERGED",
                elapsed_s=b_elapsed,
                max_abs_err=ma,
                max_rel_err=mr,
                first_failing_output=None if ok else fname,
                first_failing_index=None if ok else fidx,
                got_value=None if ok else fgot,
                ref_value=None if ok else fref,
                detail="within tolerance"
                if ok
                else ("numeric drift" if is_drift else "diverged"),
                outputs=b_out,
            )
        else:
            drift_flags[bname] = False
            raw_runs[bname] = BackendRun(
                backend=bname,
                family=family,
                opt_level=opt_level,
                status=status,
                elapsed_s=b_elapsed,
                detail=detail,
            )

    ordered_runs = tuple(
        raw_runs[name]
        for name in dict.fromkeys(("python_ref", *matrix))
        if name in raw_runs
    )

    # 3. Group non-skipped non-python runs by backend family
    by_family: dict[str, list[BackendRun]] = {}
    for run in ordered_runs:
        if run.family == "python" or run.status == "SKIPPED":
            continue
        by_family.setdefault(run.family, []).append(run)

    # Priority 1: COMPILER_HANG — optimized timed out while unoptimized finished
    for family, fam_runs in by_family.items():
        opt_timeouts = [
            r for r in fam_runs if r.opt_level == "opt" and r.status == "TIMEOUT"
        ]
        unopt_ok = [
            r
            for r in fam_runs
            if r.opt_level == "O0" and r.status in ("OK", "DIVERGED")
        ]
        if opt_timeouts and unopt_ok:
            hung = opt_timeouts[0]
            fast = unopt_ok[0]
            return BackendDiagnosis(
                classification="COMPILER_HANG",
                kernel_name=term.name,
                runs=ordered_runs,
                failing_backend=hung.backend,
                summary=(
                    f"{hung.backend} timed out after {timeout_s:g}s while "
                    f"{fast.backend} completed in {fast.elapsed_s:.3f}s — "
                    "indicative of an optimizer pass hang."
                ),
                workaround=_workaround_for(family, is_hang=True),
            )

    # Priority 2: OPTIMIZER_MISCOMPILE — O0 matches while optimized diverges/fails
    for family, fam_runs in by_family.items():
        unopt_ok = [r for r in fam_runs if r.opt_level == "O0" and r.status == "OK"]
        opt_bad = [
            r
            for r in fam_runs
            if r.opt_level == "opt"
            and (
                (r.status == "DIVERGED" and not drift_flags.get(r.backend, False))
                or r.status in ("COMPILE_ERROR", "RUNTIME_ERROR")
            )
        ]
        if unopt_ok and opt_bad:
            bad = opt_bad[0]
            return BackendDiagnosis(
                classification="OPTIMIZER_MISCOMPILE",
                kernel_name=term.name,
                runs=ordered_runs,
                failing_backend=bad.backend,
                max_abs_err=bad.max_abs_err,
                max_rel_err=bad.max_rel_err,
                first_failing_output=bad.first_failing_output,
                first_failing_index=bad.first_failing_index,
                summary=(
                    f"{unopt_ok[0].backend} matches python_ref while {bad.backend} "
                    f"diverged ({bad.detail})."
                ),
                workaround=_workaround_for(family, is_hang=False),
            )

    # Priority 3: BACKEND_CODEGEN_BUG — both O0 and opt (or O0 alone) diverge/fail
    for family, fam_runs in by_family.items():
        severe_bad = [
            r
            for r in fam_runs
            if (r.status == "DIVERGED" and not drift_flags.get(r.backend, False))
            or r.status in ("COMPILE_ERROR", "RUNTIME_ERROR", "TIMEOUT")
        ]
        if severe_bad:
            bad = severe_bad[0]
            risky_casts = tuple(
                f
                for f in check_cast_safety(resolved_sched, include_safe=False)
                if f.status != "SAFE"
            )
            cast_note = (
                f" Found {len(risky_casts)} unsafe/unproven unsigned cast(s) that may "
                "explain undefined backend lowering."
                if risky_casts
                else ""
            )
            return BackendDiagnosis(
                classification="BACKEND_CODEGEN_BUG",
                kernel_name=term.name,
                runs=ordered_runs,
                failing_backend=bad.backend,
                max_abs_err=bad.max_abs_err,
                max_rel_err=bad.max_rel_err,
                first_failing_output=bad.first_failing_output,
                first_failing_index=bad.first_failing_index,
                summary=(
                    f"Backend `{family}` fails even without optimization "
                    f"({bad.backend}: {bad.status}, {bad.detail}) while python_ref "
                    f"succeeded.{cast_note}"
                ),
                workaround=(
                    "Inspect emitted target code with `emit_code(sched)` and audit "
                    "unsigned casts with `check_cast_safety(sched)`, or run on an "
                    "unaffected backend."
                ),
                cast_findings=risky_casts,
            )

    # Priority 4: NUMERIC_DRIFT — only small floating-point discrepancies remain
    drifted = [
        r
        for r in ordered_runs
        if r.status == "DIVERGED" and drift_flags.get(r.backend, False)
    ]
    if drifted:
        worst = max(drifted, key=lambda r: r.max_rel_err or 0.0)
        return BackendDiagnosis(
            classification="NUMERIC_DRIFT",
            kernel_name=term.name,
            runs=ordered_runs,
            failing_backend=worst.backend,
            max_abs_err=worst.max_abs_err,
            max_rel_err=worst.max_rel_err,
            first_failing_output=worst.first_failing_output,
            first_failing_index=worst.first_failing_index,
            summary=(
                f"{worst.backend} shows small finite floating-point drift "
                f"(max_abs={worst.max_abs_err:.3e}, max_rel={worst.max_rel_err:.3e}) "
                "consistent with FMA contraction or reassociation."
            ),
            workaround=(
                "Pass `-ffp-contract=off` / `MathPolicy.EXACT` for bit-reproducible "
                "IEEE-754 rounding, or relax `rtol`/`atol` if drift is acceptable."
            ),
        )

    return BackendDiagnosis(
        classification="ALL_MATCH",
        kernel_name=term.name,
        runs=ordered_runs,
        max_abs_err=max(
            (r.max_abs_err for r in ordered_runs if r.max_abs_err is not None),
            default=0.0,
        ),
        max_rel_err=max(
            (r.max_rel_err for r in ordered_runs if r.max_rel_err is not None),
            default=0.0,
        ),
        summary=(
            f"All {sum(1 for r in ordered_runs if r.status == 'OK')} executed "
            f"backend(s) match python_ref within rtol={rtol:g}, atol={atol:g}."
        ),
    )


# }}}


# {{{ 3. Static Performance & Anti-Pattern Advisor


def _eval_const_int(expr: Any, hints: Mapping[str, int]) -> int | None:
    """Evaluate a constant or hint-resolvable integer expression."""
    import pymbolic.primitives as prim

    if isinstance(expr, bool | np.bool_):
        return int(expr)
    if isinstance(expr, int | np.integer):
        return int(expr)
    if isinstance(expr, prim.Variable):
        return hints.get(expr.name)
    if isinstance(expr, prim.Sum):
        vals = [_eval_const_int(c, hints) for c in expr.children]
        return (
            None
            if any(v is None for v in vals)
            else sum(v for v in vals if v is not None)
        )
    if isinstance(expr, prim.Product):
        vals = [_eval_const_int(c, hints) for c in expr.children]
        return (
            None
            if any(v is None for v in vals)
            else math.prod(v for v in vals if v is not None)
        )
    return None


def _affine_coeff(expr: Any, var_name: str) -> int | None:
    """Return the constant integer coefficient of ``var_name`` in affine ``expr``."""
    import pymbolic.primitives as prim

    if isinstance(expr, int | float | np.integer | np.floating):
        return 0
    if isinstance(expr, prim.Variable):
        return 1 if expr.name == var_name else 0
    if isinstance(expr, prim.Sum):
        total = 0
        for child in expr.children:
            c = _affine_coeff(child, var_name)
            if c is None:
                return None
            total += c
        return total
    if isinstance(expr, prim.Product):
        const_prod = 1
        var_coeff: int | None = None
        for child in expr.children:
            if isinstance(child, int | np.integer) and not isinstance(child, bool):
                const_prod *= int(child)
            elif var_name not in _free_vars(child):
                # Non-constant multiplier if var also appears elsewhere
                if var_coeff is not None:
                    return None
                return 0 if var_name not in _free_vars(expr) else None
            else:
                if var_coeff is not None:
                    return None
                c = _affine_coeff(child, var_name)
                if c is None:
                    return None
                var_coeff = c
        return 0 if var_coeff is None else const_prod * var_coeff
    if var_name not in _free_vars(expr):
        return 0
    return None


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _resolve_array_strides(
    term: Any, sched: Any | None, hints: Mapping[str, int]
) -> dict[str, tuple[tuple[int | None, ...], int]]:
    """Return ``name -> (element_strides_per_axis, itemsize_bytes)``."""
    result: dict[str, tuple[tuple[int | None, ...], int]] = {}

    # Prefer lowered Loopy ArrayArgs when Schedule is present (captures specialize)
    entry = None
    if sched is not None:
        t_unit = getattr(sched, "_kernel", None)
        entry = getattr(t_unit, "default_entrypoint", None)

    if entry is not None:
        import loopy as lp

        for arg in entry.args:
            if not isinstance(arg, lp.ArrayArg):
                continue
            itemsize = _dtype_itemsize(getattr(arg, "dtype", None))
            if itemsize is None:
                continue
            shape = getattr(arg, "shape", None)
            if not isinstance(shape, tuple) or not shape:
                continue
            dim_tags = getattr(arg, "dim_tags", None)
            strides: list[int | None] | None = None
            if dim_tags and len(dim_tags) == len(shape):
                parsed: list[int | None] = []
                ok = True
                for tag in dim_tags:
                    st = getattr(tag, "stride", None)
                    if st is None:
                        ok = False
                        break
                    parsed.append(_eval_const_int(st, hints))
                if ok:
                    strides = parsed
            if strides is None:
                # Default C-contiguous strides from shape
                extents = [_eval_const_int(ax, hints) for ax in shape]
                strides = [None] * len(extents)
                running: int | None = 1
                for idx in range(len(extents) - 1, -1, -1):
                    strides[idx] = running
                    ext = extents[idx]
                    if running is not None and ext is not None:
                        running *= ext
                    else:
                        running = None
            result[arg.name] = (tuple(strides), itemsize)

    # Fill any remaining arrays from Term.array_types
    for name, arr_type in term.array_types.items():
        if name in result or arr_type.domain is not None:
            continue
        itemsize = _dtype_itemsize(arr_type.dtype)
        if itemsize is None or not arr_type.axes:
            continue
        extents = [_eval_const_int(ax, hints) for ax in arr_type.axes]
        strides = [None] * len(extents)
        running = 1
        for idx in range(len(extents) - 1, -1, -1):
            strides[idx] = running
            ext = extents[idx]
            if running is not None and ext is not None:
                running *= ext
            else:
                running = None
        result[name] = (tuple(strides), itemsize)

    return result


def _effective_loop_order(stmt: Any, sched: Any | None) -> tuple[str, ...]:
    """Return ``stmt.inames`` ordered outermost-to-innermost per ``sched``."""
    inames = tuple(stmt.inames)
    if sched is None or len(inames) <= 1:
        return inames
    order = getattr(sched, "_order", None)
    if order:
        pos = {name: i for i, name in enumerate(order)}
        if all(n in pos for n in inames):
            return tuple(sorted(inames, key=lambda n: pos[n]))
    return inames


def _check_cache_set_aliasing(
    term: Any,
    sched: Any | None,
    hints: Mapping[str, int],
    l1_set_stride_bytes: int,
) -> list[PerfAdvice]:
    """Detect non-unit inner-loop strides that alias cache sets (e.g. 4096 B)."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Access, Reduction

    array_strides = _resolve_array_strides(term, sched, hints)
    min_pow2 = max(1024, l1_set_stride_bytes // 2)
    advice: list[PerfAdvice] = []
    seen: set[tuple[str, str, int]] = set()

    def _check_access(
        arr_name: str,
        indices: tuple[Any, ...],
        inner_var: str,
        location: str,
    ) -> None:
        info = array_strides.get(arr_name)
        if info is None:
            return
        strides, itemsize = info
        if len(indices) != len(strides):
            return
        elem_stride = 0
        uses_inner = False
        for idx_expr, axis_stride in zip(indices, strides, strict=True):
            coeff = _affine_coeff(idx_expr, inner_var)
            if coeff is None:
                return
            if coeff != 0:
                uses_inner = True
                if axis_stride is None:
                    return
                elem_stride += coeff * axis_stride
        if not uses_inner:
            return
        elem_stride = abs(elem_stride)
        if elem_stride <= 1:
            return
        stride_bytes = elem_stride * itemsize
        is_exact_mult = (
            l1_set_stride_bytes > 0 and stride_bytes % l1_set_stride_bytes == 0
        )
        is_large_pow2 = stride_bytes >= min_pow2 and _is_power_of_two(stride_bytes)
        if not (is_exact_mult or is_large_pow2):
            return
        key = (arr_name, inner_var, stride_bytes)
        if key in seen:
            return
        seen.add(key)
        sev: Severity = "high" if is_exact_mult else "medium"
        reason = (
            f"exact multiple of {l1_set_stride_bytes} B cache-set stride"
            if is_exact_mult
            else f"power-of-two stride >= {min_pow2} B"
        )
        advice.append(
            PerfAdvice(
                code="CACHE_SET_ALIASING",
                severity=sev,
                location=location,
                summary=(
                    f"Inner loop `{inner_var}` accesses `{arr_name}` with stride "
                    f"{elem_stride} elems ({stride_bytes} B — {reason})."
                ),
                estimated_impact=(
                    "5x-60x slowdown from L1D/L2 cache set-associativity misses"
                ),
                fix_hint=(
                    f"Transpose `{arr_name}` so `{inner_var}` is the contiguous "
                    "unit-stride axis, interchange loops so the contiguous axis is "
                    "innermost, or pad the inner dimension by +1/+8 elements."
                ),
            )
        )

    def _visit(node: Any, inner_var: str | None, location: str) -> None:
        if isinstance(node, Reduction):
            red_inner = node.inames[-1] if node.inames else inner_var
            _visit(node.body, red_inner, location)
            return
        if isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            idx = node.index if isinstance(node.index, tuple) else (node.index,)
            if inner_var is not None:
                _check_access(node.aggregate.name, idx, inner_var, location)
            for c in idx:
                _visit(c, inner_var, location)
            return
        if isinstance(node, Access):
            if inner_var is not None:
                _check_access(node.array, node.indices, inner_var, location)
            for c in node.indices:
                _visit(c, inner_var, location)
            return
        from loopty.backends.exprs import expr_children

        for child in expr_children(node):
            _visit(child, inner_var, location)

    for stmt in term.stmts:
        loc = f"{term.name}:{stmt.id}"
        ordered = _effective_loop_order(stmt, sched)
        inner = ordered[-1] if ordered else None
        _visit(stmt.expr, inner, loc)
        _visit(stmt.assignee, inner, loc)

    return advice


def _check_indirect_accesses(term: Any, sched: Any | None) -> list[PerfAdvice]:
    """Detect indirect gather/scatter lookups ``A[idx[...]]`` inside loops."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Reduction

    advice: list[PerfAdvice] = []
    seen: set[tuple[str, str, str]] = set()

    # Track 1-hop scalar/temp loads from arrays within the same loop nest
    # e.g. `k[i] = idx[i, j]; out[i] = arr[k[i]]` is already a nested Subscript,
    # and scalar temporaries holding array loads are caught via data-dependent reads.

    def _inner_subscripts(expr: Any) -> list[Any]:
        return [
            n
            for n in _walk_term_expr(expr)
            if isinstance(n, prim.Subscript) and isinstance(n.aggregate, prim.Variable)
        ]

    def _visit(
        node: Any,
        active_inames: tuple[str, ...],
        inner_var: str | None,
        location: str,
    ) -> None:
        if isinstance(node, Reduction):
            sub_active = (*active_inames, *node.inames)
            sub_inner = node.inames[-1] if node.inames else inner_var
            _visit(node.body, sub_active, sub_inner, location)
            return
        if isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            idx = node.index if isinstance(node.index, tuple) else (node.index,)
            if active_inames:
                for ix in idx:
                    nested = _inner_subscripts(ix)
                    if nested:
                        outer_arr = node.aggregate.name
                        idx_arr = nested[0].aggregate.name
                        varies_inner = (
                            inner_var is not None and inner_var in _free_vars(ix)
                        )
                        key = ("gather", outer_arr, idx_arr)
                        if key not in seen:
                            seen.add(key)
                            advice.append(
                                PerfAdvice(
                                    code="INDIRECT_INNER_ACCESS",
                                    severity="high" if varies_inner else "medium",
                                    location=location,
                                    summary=(
                                        f"Indirect gather `{_expr_str(node)}` "
                                        f"(indexed by `{idx_arr}`) inside loop "
                                        f"`{inner_var or active_inames[-1]}`."
                                    ),
                                    estimated_impact=(
                                        "3x-16x slowdown (breaks contiguous SIMD loads "
                                        "and forces scalar/vgather traffic)"
                                    ),
                                    fix_hint=(
                                        f"Replace `{outer_arr}[{idx_arr}[...]]` with "
                                        "contiguous pre-packing, a sequential cursor, "
                                        "or a structured `LayoutTransform` (TriPack)."
                                    ),
                                )
                            )
            for c in idx:
                _visit(c, active_inames, inner_var, location)
            return
        from loopty.backends.exprs import expr_children

        for child in expr_children(node):
            _visit(child, active_inames, inner_var, location)

    for stmt in term.stmts:
        loc = f"{term.name}:{stmt.id}"
        ordered = _effective_loop_order(stmt, sched)
        inner = ordered[-1] if ordered else None
        _visit(stmt.expr, ordered, inner, loc)

        if ordered:
            for ix in stmt.assignee.indices:
                nested = _inner_subscripts(ix)
                if nested:
                    outer_arr = stmt.assignee.array
                    idx_arr = nested[0].aggregate.name
                    varies_inner = inner is not None and inner in _free_vars(ix)
                    key = ("scatter", outer_arr, idx_arr)
                    if key not in seen:
                        seen.add(key)
                        advice.append(
                            PerfAdvice(
                                code="INDIRECT_INNER_ACCESS",
                                severity="high" if varies_inner else "medium",
                                location=loc,
                                summary=(
                                    f"Indirect scatter `{outer_arr}[{_expr_str(ix)}]` "
                                    f"(indexed by `{idx_arr}`) inside loop "
                                    f"`{inner or ordered[-1]}`."
                                ),
                                estimated_impact=(
                                    "3x-16x slowdown (breaks SIMD stores and "
                                    "serializes scatter/atomic updates)"
                                ),
                                fix_hint=(
                                    "Invert to a contiguous gather, sort/pack targets "
                                    "into sequential buckets, or use a structured "
                                    "layout."
                                ),
                            )
                        )

    return advice


def _compute_local_mem_bytes(
    term: Any, sched: Any | None, hints: Mapping[str, int]
) -> tuple[int, list[tuple[str, int]]]:
    """Compute total ``__local`` scratch bytes from lowered schedule and Term."""
    breakdown: dict[str, int] = {}

    if sched is not None:
        t_unit = getattr(sched, "_kernel", None)
        entry = getattr(t_unit, "default_entrypoint", None)
        if entry is not None:
            import loopy as lp

            for tv_name, tv in entry.temporary_variables.items():
                if getattr(tv, "address_space", None) != lp.AddressSpace.LOCAL:
                    continue
                shape = getattr(tv, "shape", ()) or ()
                itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
                if itemsize is None:
                    continue
                dims = [_eval_const_int(d, hints) for d in shape]
                if any(d is None for d in dims):
                    continue
                n_elems = math.prod(d for d in dims if d is not None) if dims else 1
                breakdown[tv_name] = n_elems * itemsize

    for temp in term.scoped_temporaries:
        if temp.memory != "local" or temp.name in breakdown:
            continue
        itemsize = _dtype_itemsize(temp.typ.dtype)
        if itemsize is None:
            continue
        dims = [_eval_const_int(ax, hints) for ax in temp.typ.axes]
        if any(d is None for d in dims):
            continue
        n_elems = math.prod(d for d in dims if d is not None) if dims else 1
        breakdown[temp.name] = n_elems * itemsize

    items = sorted(breakdown.items())
    return sum(v for _, v in items), items


def _check_local_mem_occupancy(
    term: Any,
    sched: Any | None,
    hints: Mapping[str, int],
    local_mem_bytes: int,
) -> list[PerfAdvice]:
    """Warn when ``__local`` scratch crosses 50% (cliff) or 100% (launch fail)."""
    smem_bytes, breakdown = _compute_local_mem_bytes(term, sched, hints)
    if smem_bytes <= 0 or local_mem_bytes <= 0:
        return []

    half_limit = local_mem_bytes // 2
    buf_desc = ", ".join(f"{name}={n} B" for name, n in breakdown)

    if smem_bytes > local_mem_bytes:
        return [
            PerfAdvice(
                code="LOCAL_MEM_EXCEEDED",
                severity="high",
                location=term.name,
                summary=(
                    f"__local scratch ({smem_bytes} B: {buf_desc}) exceeds device "
                    f"limit ({local_mem_bytes} B) — launch will fail."
                ),
                estimated_impact=(
                    "Kernel launch failure (CL_OUT_OF_RESOURCES / local mem exceeded)"
                ),
                fix_hint=(
                    f"Reduce __local tile sizes below {local_mem_bytes} B "
                    f"(ideally <= {half_limit} B for >= 2 WGs/SM) or reuse buffers."
                ),
            )
        ]

    if smem_bytes > half_limit:
        return [
            PerfAdvice(
                code="LOCAL_MEM_OCCUPANCY_CLIFF",
                severity="high",
                location=term.name,
                summary=(
                    f"__local scratch ({smem_bytes} B: {buf_desc}) exceeds 50% of "
                    f"{local_mem_bytes} B ({half_limit} B), capping to 1 WG/SM."
                ),
                estimated_impact=(
                    "Up to 2x GPU occupancy loss (1 resident work-group per SM)"
                ),
                fix_hint=(
                    f"Shrink __local buffers to <= {half_limit} B (halve cached tile "
                    "extent or pack scratch buffers) to restore >= 2 WGs/SM."
                ),
            )
        ]

    return []


def _check_uncached_contract_overhead(term: Any, *, is_gpu: bool) -> list[PerfAdvice]:
    """Advise ``.compiled(ctx).checking_once()`` for static GPU index arrays."""
    if not is_gpu:
        return []

    import pymbolic.primitives as prim

    from loopty.ir.term import ArrType

    written = {stmt.assignee.array for stmt in term.stmts}
    index_used: set[str] = set()
    for stmt in term.stmts:
        for node in _walk_term_expr(stmt.expr):
            if isinstance(node, prim.Subscript):
                idx = node.index if isinstance(node.index, tuple) else (node.index,)
                for ix in idx:
                    index_used.update(_arrays_read_in(ix))
        for ix in stmt.assignee.indices:
            index_used.update(_arrays_read_in(ix))

    static_checked: list[str] = []
    for name, typ in term.params:
        if not isinstance(typ, ArrType) or name in written:
            continue
        dtype_cls = type(typ.dtype).__name__
        has_contract = (
            dtype_cls in ("Fin", "Distinct") or any(typ.ragged) or name in index_used
        )
        if has_contract:
            static_checked.append(name)

    if not static_checked:
        return []

    names_str = ", ".join(static_checked)
    args_str = ", ".join(repr(n) for n in static_checked)
    return [
        PerfAdvice(
            code="UNCACHED_CONTRACT_OVERHEAD",
            severity="medium",
            location=term.name,
            summary=(
                f"Static read-only index/contract array(s) ({names_str}) will trigger "
                "per-launch contract verification on GPU unless cached."
            ),
            estimated_impact=(
                "O(N) host/device contract check overhead per launch in hot GPU loops"
            ),
            fix_hint=(
                f"Compile with `sched.compiled(ctx).checking_once({args_str})` "
                "(or `.checking_once()`) so static index contracts are verified once."
            ),
        )
    ]


def _is_nontrivial_pure_expr(expr: Any, written_in_loop: set[str]) -> bool:
    """True if ``expr`` is a pure computing subexpression worth hoisting."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Reduction

    # Must be a computing node (not a bare leaf or bare array load)
    is_compute = isinstance(
        expr,
        prim.Sum
        | prim.Product
        | prim.Quotient
        | prim.FloorDiv
        | prim.Remainder
        | prim.Power
        | prim.Call,
    )
    if not is_compute:
        return False

    # Ignore bare unary negation `-x` or `-x[i]`
    if (
        isinstance(expr, prim.Product)
        and len(expr.children) == 2
        and isinstance(expr.children[0], int | float | np.integer | np.floating)
        and expr.children[0] == -1
        and isinstance(expr.children[1], prim.Variable | prim.Subscript)
    ):
        return False

    # Check purity and nontriviality
    has_non_const = False
    for node in _walk_term_expr(expr):
        if isinstance(node, Reduction):
            return False
        if isinstance(node, prim.Call):
            fn = getattr(node.function, "name", "")
            if (
                fn
                and fn not in _PURE_MATH_FUNCS
                and fn != "cast"
                and not fn.startswith("np.")
            ):
                return False
        if isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            if node.aggregate.name in written_in_loop:
                return False
            has_non_const = True
        elif isinstance(node, prim.Variable):
            has_non_const = True

    return has_non_const


def _find_maximal_invariants(
    expr: Any,
    inner_vars: set[str],
    outer_vars: set[str],
    written_in_loop: set[str],
) -> list[Any]:
    """Find maximal pure computing subexpressions independent of ``inner_vars``."""
    import pymbolic.primitives as prim

    from loopty.ir.term import Reduction

    found: list[Any] = []

    def _rec(node: Any) -> None:
        if isinstance(node, Reduction):
            return
        free = _free_vars(node)
        reads = _arrays_read_in(node)
        depends_on_inner = bool(free & inner_vars) or bool(reads & written_in_loop)
        if not depends_on_inner:
            # Must depend on at least one outer loop variable or array read
            # (avoid noisy warnings on simple scalar parameter math like `n - 1`)
            if _is_nontrivial_pure_expr(node, written_in_loop) and (
                bool(free & outer_vars) or bool(reads)
            ):
                found.append(node)
                return
        # Special case: product/sum with >=2 invariant operands alongside variant ones
        if isinstance(node, prim.Product | prim.Sum):
            inv_children = []
            var_children = []
            for c in node.children:
                c_free = _free_vars(c)
                c_reads = _arrays_read_in(c)
                if not ((c_free & inner_vars) or (c_reads & written_in_loop)):
                    inv_children.append(c)
                else:
                    var_children.append(c)
            if var_children and len(inv_children) >= 2:
                grouped = type(node)(tuple(inv_children))
                if _is_nontrivial_pure_expr(grouped, written_in_loop) and (
                    bool(_free_vars(grouped) & outer_vars)
                    or bool(_arrays_read_in(grouped))
                ):
                    found.append(grouped)
                    for vc in var_children:
                        _rec(vc)
                    return
        if isinstance(node, prim.Subscript):
            # Do not hoist trivial index arithmetic inside subscripts unless expensive
            return
        from loopty.backends.exprs import expr_children

        for child in expr_children(node):
            _rec(child)

    _rec(expr)
    return found


def _check_hoistable_invariants(term: Any, sched: Any | None) -> list[PerfAdvice]:
    """Detect pure subexpressions inside inner loops independent of inner loop var."""
    from loopty.ir.term import Reduction

    # Arrays written inside each loop variable
    written_by_iname: dict[str, set[str]] = {}
    for stmt in term.stmts:
        for iname in stmt.inames:
            written_by_iname.setdefault(iname, set()).add(stmt.assignee.array)

    advice: list[PerfAdvice] = []
    seen: set[tuple[str, str, str]] = set()

    for stmt in term.stmts:
        loc = f"{term.name}:{stmt.id}"
        ordered = _effective_loop_order(stmt, sched)

        # Case A: explicit nested loops (len >= 2)
        if len(ordered) >= 2:
            inner = ordered[-1]
            outer_vars = set(ordered[:-1])
            written_in = written_by_iname.get(inner, set())
            invariants = _find_maximal_invariants(
                stmt.expr, {inner}, outer_vars, written_in
            )
            for inv in invariants:
                inv_s = _expr_str(inv)
                key = (loc, inner, inv_s)
                if key in seen:
                    continue
                seen.add(key)
                advice.append(
                    PerfAdvice(
                        code="HOISTABLE_LOOP_INVARIANT",
                        severity="medium",
                        location=loc,
                        summary=(
                            f"Loop-invariant subexpression `{inv_s}` is recomputed "
                            f"every iteration of inner loop `{inner}`."
                        ),
                        estimated_impact=(
                            "1.5x-3x speedup by lifting invariant math out of loop"
                        ),
                        fix_hint=(
                            f"Hoist `{inv_s}` before `for {inner}` into a `let(...)` "
                            "binding or outer-loop temporary array."
                        ),
                    )
                )

        # Case B: reductions with invariant subexpressions inside reduction body
        for node in _walk_term_expr(stmt.expr):
            if isinstance(node, Reduction):
                red_inames = set(node.inames)
                outer_vars = set(ordered)
                invariants = _find_maximal_invariants(
                    node.body, red_inames, outer_vars, set()
                )
                for inv in invariants:
                    inv_s = _expr_str(inv)
                    inner_s = ", ".join(node.inames)
                    key = (loc, inner_s, inv_s)
                    if key in seen:
                        continue
                    seen.add(key)
                    advice.append(
                        PerfAdvice(
                            code="HOISTABLE_LOOP_INVARIANT",
                            severity="medium",
                            location=f"{loc} (reduction)",
                            summary=(
                                f"Reduction-invariant subexpression `{inv_s}` does not "
                                f"depend on reduction variable(s) `{inner_s}`."
                            ),
                            estimated_impact=(
                                "1.5x-3x speedup by hoisting invariant work outside "
                                "the reduction"
                            ),
                            fix_hint=(
                                f"Factor `{inv_s}` outside `reduce_{node.op}(...)` or "
                                "bind it with `loopty.let(...)` before the reduction."
                            ),
                        )
                    )

    return advice


def advise_schedule(
    sched: Any,
    *,
    target: str = "cpu",
    local_mem_bytes: int = 49152,
    l1_set_stride_bytes: int = 4096,
    shapes: Mapping[str, int] | None = None,
) -> AdviceList:
    """Statically audit a schedule or kernel for performance anti-patterns.

    Checks five high-impact patterns:

    1. ``CACHE_SET_ALIASING`` — non-unit inner-loop stride that is a multiple
       of ``l1_set_stride_bytes`` (default 4096 B) or power-of-two ``>= 2048 B``.
    2. ``INDIRECT_INNER_ACCESS`` — indirect gather/scatter lookups
       (``A[idx[...]]``) inside inner loops.
    3. ``LOCAL_MEM_OCCUPANCY_CLIFF`` / ``LOCAL_MEM_EXCEEDED`` — ``__local``
       scratch exceeding 50% (occupancy cliff) or 100% (launch failure) of
       ``local_mem_bytes`` (default 48 KiB = 49152 B).
    4. ``UNCACHED_CONTRACT_OVERHEAD`` — static read-only index/contract arrays
       on GPU schedules that should use ``.compiled(ctx).checking_once()``.
    5. ``HOISTABLE_LOOP_INVARIANT`` — pure computing subexpressions inside an
       inner loop or reduction that do not depend on the inner loop variable.
    """
    term, resolved_sched = _unwrap_term_and_schedule(sched)
    hints = {str(k): int(v) for k, v in (shapes or {}).items()}
    sched_target = getattr(resolved_sched, "target", None) if resolved_sched else None
    is_gpu = (target.strip().lower() in ("gpu", "opencl", "cuda")) or (
        sched_target in ("opencl", "cuda")
    )

    advice: list[PerfAdvice] = []
    advice.extend(
        _check_cache_set_aliasing(term, resolved_sched, hints, l1_set_stride_bytes)
    )
    advice.extend(_check_indirect_accesses(term, resolved_sched))
    advice.extend(
        _check_local_mem_occupancy(term, resolved_sched, hints, local_mem_bytes)
    )
    advice.extend(_check_uncached_contract_overhead(term, is_gpu=is_gpu))
    advice.extend(_check_hoistable_invariants(term, resolved_sched))

    return AdviceList(advice)


# }}}
