# SPDX-License-Identifier: MIT
"""Provenance extraction, LIR verification, and Decimal accuracy checks."""

from __future__ import annotations

import decimal
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from loopty.derive._core import DerivationError
from loopty.ir.lir import (
    F32,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStmt,
    LIRType,
    LIRUnary,
    LIRVar,
    verify_lir,
)
from loopty.ir.lir_schedule import CompiledLIRKernel

_PI_85 = (
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280"
)


class PiecewiseAccuracyError(DerivationError):
    """Raised when piecewise synthesis, LIR lowering, or accuracy checks fail."""


@dataclass(frozen=True)
class PiecewiseBranchEvidence:
    """Per-branch provenance preserved verbatim from ``lanky``."""

    branch_id: str
    rewritten: bool
    evidence_tier: str | None
    sterbenz_exact: bool = False
    lemmas_used: tuple[str, ...] = ()
    digits_lost_before: float = 0.0
    digits_lost_after: float = 0.0
    digits_recovered: float = 0.0


@dataclass(frozen=True)
class PiecewiseEvidence:
    """Exact ``lanky`` provenance bundle preserved through LIR lowering."""

    status: str
    certificate_status: str
    evidence_tier: str | None
    proof_digest: str | None = None
    worst_cond_before: Fraction | None = None
    worst_cond_after: Fraction | None = None
    worst_digits_lost_before: float = 0.0
    worst_digits_lost_after: float = 0.0
    digits_recovered: float = 0.0
    lemmas_used: tuple[str, ...] = ()
    branches: tuple[PiecewiseBranchEvidence, ...] = ()


@dataclass(frozen=True)
class AccuracyVerificationReport:
    """High-precision numerical verification summary across the synthesized domain."""

    passed: bool
    sample_count: int
    max_rel_error: float
    max_abs_error: float
    rel_tol: float
    abs_tol: float
    dtype: LIRType
    worst_point: Mapping[str, float]

    def __post_init__(self) -> None:
        if not isinstance(self.worst_point, MappingProxyType):
            object.__setattr__(
                self, "worst_point", MappingProxyType(dict(self.worst_point))
            )


def _norm_tier(tier: Any) -> str | None:
    return None if tier is None else str(getattr(tier, "value", tier))


def _as_exact_number(node: Any) -> Fraction | None:
    if isinstance(node, bool):
        return None
    if isinstance(node, (int, Fraction)):
        return Fraction(node)
    if isinstance(node, float) and math.isfinite(node):
        return Fraction(node)
    return None


def extract_piecewise_and_evidence(
    piecewise_result: Any,
) -> tuple[Any, PiecewiseEvidence]:
    """Unwrap a ``lanky`` piecewise result/term/guard node and preserve provenance."""
    status = "lowered"
    pw = piecewise_result
    if hasattr(piecewise_result, "piecewise") and hasattr(piecewise_result, "status"):
        status = str(piecewise_result.status)
        pw = piecewise_result.piecewise

    if hasattr(pw, "guard_tree") and hasattr(pw, "proof_bundle"):
        cert = pw.proof_bundle.certificate
        cert_status = str(getattr(cert, "status", "unproved"))
        if status == "lowered":
            meta = getattr(cert, "metadata", None) or {}
            default_st = "synthesized" if cert_status == "proved" else "unrepaired"
            status = str(meta.get("status", default_st))
        branch_evs: list[PiecewiseBranchEvidence] = []
        all_lemmas: set[str] = set()
        for br in getattr(pw, "branches", ()):
            cond_cert = getattr(br.cond_after, "certificate", None)
            raw_tier = (
                br.equiv_cert.evidence_tier
                if br.equiv_cert is not None
                else getattr(cond_cert, "evidence_tier", None)
            )
            lemmas = tuple(str(x) for x in getattr(br, "lemmas_used", ()))
            all_lemmas.update(lemmas)
            branch_evs.append(
                PiecewiseBranchEvidence(
                    branch_id=str(br.branch_id),
                    rewritten=bool(br.rewritten),
                    evidence_tier=_norm_tier(raw_tier),
                    sterbenz_exact=bool(getattr(br, "sterbenz_exact", False)),
                    lemmas_used=lemmas,
                    digits_lost_before=float(getattr(br, "digits_lost_before", 0.0)),
                    digits_lost_after=float(getattr(br, "digits_lost_after", 0.0)),
                    digits_recovered=float(getattr(br, "digits_recovered", 0.0)),
                )
            )
        digest_fn = getattr(pw, "digest", None)
        ev = PiecewiseEvidence(
            status=status,
            certificate_status=cert_status,
            evidence_tier=_norm_tier(getattr(cert, "evidence_tier", None)),
            proof_digest=str(digest_fn()) if callable(digest_fn) else None,
            worst_cond_before=getattr(pw, "worst_cond_before", None),
            worst_cond_after=getattr(pw, "worst_cond_after", None),
            worst_digits_lost_before=float(
                getattr(pw, "worst_digits_lost_before", 0.0)
            ),
            worst_digits_lost_after=float(getattr(pw, "worst_digits_lost_after", 0.0)),
            digits_recovered=float(getattr(pw, "digits_recovered", 0.0)),
            lemmas_used=tuple(sorted(all_lemmas)),
            branches=tuple(branch_evs),
        )
        return pw.guard_tree, ev

    if (hasattr(pw, "then_branch") and hasattr(pw, "else_branch")) or (
        hasattr(pw, "term") and hasattr(pw, "branch_id")
    ):
        return pw, PiecewiseEvidence(
            status="lowered", certificate_status="unproved", evidence_tier=None
        )
    raise TypeError(
        "lower_piecewise_safe_to_lir expects PiecewiseSynthesisResult, "
        "PiecewiseSafeTerm, GuardedIf, or GuardedBranch; "
        f"got {type(piecewise_result).__name__}"
    )


def _collect_refs(
    expr: LIRExpr,
    svars: dict[str, LIRType],
    bufs: dict[str, tuple[LIRType, int, AddressSpace]],
) -> None:
    if isinstance(expr, LIRVar):
        svars.setdefault(expr.name, expr.dtype)
    elif isinstance(expr, LIRUnary):
        _collect_refs(expr.operand, svars, bufs)
    elif isinstance(expr, LIRBinary):
        _collect_refs(expr.left, svars, bufs)
        _collect_refs(expr.right, svars, bufs)
    elif isinstance(expr, LIRCast):
        _collect_refs(expr.expr, svars, bufs)
    elif isinstance(expr, LIRCall):
        for a in expr.args:
            _collect_refs(a, svars, bufs)
    elif isinstance(expr, LIRLoad):
        info = (expr.dtype, len(expr.indices), expr.address_space)
        bufs.setdefault(expr.buffer, info)
        for idx in expr.indices:
            _collect_refs(idx, svars, bufs)


def verify_lowered_stmts(
    stmts: tuple[LIRStmt, ...],
    *,
    var_map: Mapping[str, LIRExpr],
    out_var: str,
    out_indices: tuple[LIRExpr, ...],
    out_address_space: AddressSpace,
    dtype: LIRType,
) -> None:
    """Structurally verify lowered LIR statements via :func:`verify_lir`."""
    svars: dict[str, LIRType] = {}
    bufs: dict[str, tuple[LIRType, int, AddressSpace]] = {}
    for expr in (*var_map.values(), *out_indices):
        _collect_refs(expr, svars, bufs)
    size_name = "__pw_check_n"
    while size_name in svars or size_name in bufs or size_name == out_var:
        size_name += "_"
    params: list[LIRParam] = [LIRParam(size_name, I64)] if (bufs or out_indices) else []
    params.extend(
        LIRParam(v, dt) for v, dt in svars.items() if v != out_var and v not in bufs
    )
    for bname, (bdt, rank, bsp) in bufs.items():
        if bname != out_var:
            sp = AddressSpace.GLOBAL if bsp is AddressSpace.PRIVATE else bsp
            shape = (LIRVar(size_name, I64),) * rank
            params.append(
                LIRParam(bname, bdt, shape=shape, address_space=sp, readonly=True)
            )
    prefix: list[LIRStmt] = []
    if out_indices:
        sp = (
            AddressSpace.GLOBAL
            if out_address_space is AddressSpace.PRIVATE
            else out_address_space
        )
        shape = (LIRVar(size_name, I64),) * len(out_indices)
        params.append(LIRParam(out_var, dtype, shape=shape, address_space=sp))
    else:
        prefix.append(
            LIRAlloc(
                out_var,
                dtype,
                shape=(),
                address_space=out_address_space,
                init=LIRConst(0.0, dtype),
            )
        )
    wrapper = LIRKernel(
        name="_pw_verify_wrapper", params=tuple(params), body=(*prefix, *stmts)
    )
    errors = verify_lir(wrapper)
    if errors:
        raise PiecewiseAccuracyError(
            "Lowered piecewise LIR failed verify_lir: " + "; ".join(errors)
        )


def _dec_sin_cos(x: decimal.Decimal) -> tuple[decimal.Decimal, decimal.Decimal]:
    pi = decimal.Decimal(_PI_85)
    two_pi = pi * 2
    r = x % two_pi
    if r > pi:
        r -= two_pi
    r2 = r * r
    s_term, s_sum = r, r
    c_term, c_sum = decimal.Decimal(1), decimal.Decimal(1)
    k = 1
    while True:
        s_term = -s_term * r2 / ((2 * k) * (2 * k + 1))
        c_term = -c_term * r2 / ((2 * k - 1) * (2 * k))
        ns, nc = s_sum + s_term, c_sum + c_term
        if ns == s_sum and nc == c_sum:
            return s_sum, c_sum
        s_sum, c_sum, k = ns, nc, k + 1


def _eval_decimal_term(
    node: Any,
    point: Mapping[str, decimal.Decimal],
    *,
    extra_funcs: Mapping[str, Any] = (),
) -> decimal.Decimal:
    if isinstance(node, (bool, int)):
        return decimal.Decimal(int(node))
    if isinstance(node, Fraction):
        return decimal.Decimal(node.numerator) / decimal.Decimal(node.denominator)
    if isinstance(node, float):
        return decimal.Decimal.from_float(node)

    cname = type(node).__name__
    if cname == "Var":
        return point[str(node.name)]
    if cname == "Add":
        acc = decimal.Decimal(0)
        for ch in node.children:
            acc += _eval_decimal_term(ch, point, extra_funcs=extra_funcs)
        return acc
    if cname == "Product":
        acc = decimal.Decimal(1)
        for ch in node.children:
            acc *= _eval_decimal_term(ch, point, extra_funcs=extra_funcs)
        return acc
    if cname == "Quotient":
        num = _eval_decimal_term(node.numerator, point, extra_funcs=extra_funcs)
        den = _eval_decimal_term(node.denominator, point, extra_funcs=extra_funcs)
        return num / den
    if cname == "Power":
        base = _eval_decimal_term(node.base, point, extra_funcs=extra_funcs)
        e_num = _as_exact_number(node.exponent)
        if e_num is not None and e_num.denominator == 1:
            return base ** e_num.numerator
        if e_num == Fraction(1, 2):
            return base.sqrt()
        return base ** _eval_decimal_term(node.exponent, point, extra_funcs=extra_funcs)
    if cname == "Abs":
        return abs(_eval_decimal_term(node.operand, point, extra_funcs=extra_funcs))
    if cname in ("Elementary", "Call", "OpaqueCall"):
        if cname == "Elementary":
            fn, raw_args = str(node.function), (node.argument,)
        elif cname == "Call":
            fn = (
                str(node.function.name)
                if hasattr(node.function, "name")
                else str(node.function)
            )
            raw_args = tuple(node.parameters)
        else:
            fn, raw_args = str(node.symbol.name), tuple(node.arguments)
        args = [_eval_decimal_term(a, point, extra_funcs=extra_funcs) for a in raw_args]
        ops = {
            "sqrt": lambda a: a[0].sqrt(),
            "exp": lambda a: a[0].exp(),
            "expm1": lambda a: a[0].exp() - decimal.Decimal(1),
            "log": lambda a: a[0].ln(),
            "log1p": lambda a: (decimal.Decimal(1) + a[0]).ln(),
            "sin": lambda a: _dec_sin_cos(a[0])[0],
            "cos": lambda a: _dec_sin_cos(a[0])[1],
            "tan": lambda a: _dec_sin_cos(a[0])[0] / _dec_sin_cos(a[0])[1],
        }
        if fn in ops:
            return ops[fn](args)
        if fn in extra_funcs:
            val = float(extra_funcs[fn](*(float(a) for a in args)))
            return decimal.Decimal.from_float(val)
        raise PiecewiseAccuracyError(
            f"No high-precision reference evaluator for {fn!r}"
        )
    raise PiecewiseAccuracyError(f"Unsupported node {cname!r} in Decimal evaluator")


def _sample_axis(lo: Fraction, hi: Fraction, count: int) -> list[float]:
    lo_f, hi_f = float(lo), float(hi)
    if lo == hi or count <= 1:
        return [lo_f]
    pts: list[float] = [lo_f, 0.5 * (lo_f + hi_f), hi_f]
    if lo_f > 0.0 and hi_f / lo_f > 10.0:
        n_log = max(4, count // 2)
        log_lo, log_hi = math.log(lo_f), math.log(hi_f)
        pts.extend(
            math.exp(log_lo + (log_hi - log_lo) * k / n_log) for k in range(1, n_log)
        )
    elif lo_f < 0.0 < hi_f:
        pts.append(0.0)
        for mag in (1e-12, 1e-8, 1e-4, 1e-2):
            if lo_f <= mag <= hi_f:
                pts.append(mag)
            if lo_f <= -mag <= hi_f:
                pts.append(-mag)
    elif lo_f == 0.0 and hi_f > 0.0:
        pts.extend(mag for mag in (1e-12, 1e-8, 1e-5, 1e-3, 1e-1) if mag <= hi_f)
    rem = max(2, count - len(pts))
    pts.extend(lo_f + (hi_f - lo_f) * k / (rem + 1) for k in range(1, rem + 1))
    return sorted({min(hi_f, max(lo_f, p)) for p in pts})


def _sample_domain_points(
    branches: Sequence[Any],
    var_names: tuple[str, ...],
    n_samples: int,
) -> list[dict[str, float]]:
    per_branch = max(8, n_samples // max(1, len(branches)))
    points: list[dict[str, float]] = []
    seen: set[tuple[float, ...]] = set()
    for br in branches:
        axes = {
            v: _sample_axis(br.sub_box[v][0], br.sub_box[v][1], per_branch)
            for v in var_names
        }
        max_len = max(len(vals) for vals in axes.values())
        for idx in range(max_len):
            pt = {v: axes[v][idx % len(axes[v])] for v in var_names}
            key = tuple(pt[v] for v in var_names)
            if key not in seen:
                seen.add(key)
                points.append(pt)
    return points


def verify_compiled_accuracy(
    *,
    term: Any,
    compiled: CompiledLIRKernel,
    branches: Sequence[Any],
    var_names: tuple[str, ...],
    out_var: str,
    dtype: LIRType,
    vectorized: bool,
    n_samples: int,
    rel_tol: float,
    abs_tol: float,
    extra_funcs: Mapping[str, Any],
) -> AccuracyVerificationReport:
    """Evaluate a compiled LIR kernel against an 80-digit ``Decimal`` reference."""
    import numpy as np

    np_dtype = np.float32 if dtype == F32 else np.float64
    points = _sample_domain_points(branches, var_names, n_samples)
    if vectorized:
        arrays = {
            v: np.array([pt[v] for pt in points], dtype=np_dtype) for v in var_names
        }
        out = np.empty(len(points), dtype=np_dtype)
        compiled.execute({**arrays, out_var: out})
        got_vals = [float(x) for x in out]
        eval_pts = [
            {v: float(arrays[v][i]) for v in var_names} for i in range(len(points))
        ]
    else:
        eval_pts = [{v: float(np_dtype(pt[v])) for v in var_names} for pt in points]
        got_vals = [float(compiled.execute(pt)["__return__"]) for pt in eval_pts]

    max_rel, max_abs, all_ok = 0.0, 0.0, True
    worst_pt: dict[str, float] = eval_pts[0] if eval_pts else {}
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        for pt, got in zip(eval_pts, got_vals, strict=True):
            dec_pt = {v: decimal.Decimal.from_float(pt[v]) for v in var_names}
            try:
                ref_dec = _eval_decimal_term(term, dec_pt, extra_funcs=extra_funcs)
                ref_f = float(ref_dec)
            except (ZeroDivisionError, decimal.InvalidOperation, ValueError):
                all_ok, max_rel, max_abs, worst_pt = False, math.inf, math.inf, pt
                continue
            if not (math.isfinite(got) and math.isfinite(ref_f)):
                all_ok, max_rel, max_abs, worst_pt = False, math.inf, math.inf, pt
                continue
            err_dec = abs(decimal.Decimal.from_float(got) - ref_dec)
            abs_err = float(err_dec)
            rel_err = float(err_dec / abs(ref_dec)) if ref_dec != 0 else abs_err
            max_abs = max(max_abs, abs_err)
            if rel_err > max_rel:
                max_rel, worst_pt = rel_err, pt
            if abs_err > max(abs_tol, rel_tol * abs(ref_f)):
                all_ok = False
    return AccuracyVerificationReport(
        passed=all_ok,
        sample_count=len(eval_pts),
        max_rel_error=max_rel,
        max_abs_error=max_abs,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        dtype=dtype,
        worst_point=worst_pt,
    )
