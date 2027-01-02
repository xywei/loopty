# SPDX-License-Identifier: MIT
"""Certified piecewise cancellation-free LIR synthesis via ``lanky >= 0.17``.

Lowers ``lanky.diagnose.synthesize_safe_piecewise`` (``PiecewiseSafeTerm`` /
``GuardedIf``) into ``verify_lir``-checked :class:`~loopty.ir.lir.LIRIf` trees
compilable to C99, OpenCL, CUDA, and WebAssembly while preserving exact
``lanky`` evidence provenance (``"lean-proved"`` / ``"interval-proved"`` /
``"egraph-proved"``). All ``lanky`` and ``numpy`` imports remain strictly lazy.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from loopty.derive._piecewise_verify import (
    AccuracyVerificationReport,
    PiecewiseAccuracyError,
    PiecewiseBranchEvidence,
    PiecewiseEvidence,
    _as_exact_number,
    extract_piecewise_and_evidence,
    verify_compiled_accuracy,
    verify_lowered_stmts,
)
from loopty.ir.lir import (
    BOOL,
    F32,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRReturn,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    emit_c,
    verify_lir,
)
from loopty.ir.lir.types import _IDENT_RE
from loopty.ir.lir_schedule import CompiledLIRKernel, LIRSchedule

__all__ = [
    "AccuracyVerificationReport",
    "LoweredPiecewiseLIR",
    "PiecewiseAccuracyError",
    "PiecewiseBranchEvidence",
    "PiecewiseEvidence",
    "SynthesizedLIRKernel",
    "has_lanky_piecewise",
    "lower_piecewise_safe_to_lir",
    "synthesize_safe_lir_kernel",
]

_CMP_OPS = frozenset({"<", "<=", ">", ">=", "==", "!="})


def has_lanky_piecewise() -> bool:
    """Return True if the installed ``lanky`` exposes ``synthesize_safe_piecewise``."""
    try:
        diag = importlib.import_module("lanky.diagnose")
    except Exception:
        return False
    return hasattr(diag, "synthesize_safe_piecewise") and hasattr(diag, "GuardedIf")


def _require_lanky_piecewise() -> Any:
    """Lazily load ``lanky.diagnose`` piecewise API, failing cleanly if < 0.17."""
    try:
        lanky = importlib.import_module("lanky")
        diag = importlib.import_module("lanky.diagnose")
    except ImportError as exc:
        raise ImportError(
            "lanky>=0.17.0 is required for piecewise cancellation-free LIR synthesis"
        ) from exc
    if not (hasattr(diag, "synthesize_safe_piecewise") and hasattr(diag, "GuardedIf")):
        ver = getattr(lanky, "__version__", "unknown")
        raise ImportError(
            "lanky>=0.17.0 with lanky.diagnose.synthesize_safe_piecewise is required "
            f"(installed lanky version: {ver})"
        )
    return diag


def _as_negated_child(node: Any) -> Any | None:
    num = _as_exact_number(node)
    if num is not None and num < 0:
        return -num
    if type(node).__name__ == "Product" and len(getattr(node, "children", ())) >= 2:
        if _as_exact_number(node.children[0]) == -1:
            rest = node.children[1:]
            return rest[0] if len(rest) == 1 else type(node)(rest)
    return None


class _TermToLIRLowerer:
    """Translates ``lanky.ir.Term`` expressions and ``GuardedIf`` trees to LIR."""

    def __init__(
        self,
        var_map: Mapping[str, LIRExpr],
        dtype: LIRType,
        *,
        out_var: str,
        out_indices: tuple[LIRExpr, ...],
        out_address_space: AddressSpace,
        uniform: bool,
    ) -> None:
        self.var_map = var_map
        self.dtype = dtype
        self.out_var = out_var
        self.out_indices = out_indices
        self.out_address_space = out_address_space
        self.uniform = uniform
        self._used = {out_var, *var_map.keys()}
        for expr in var_map.values():
            if isinstance(expr, LIRVar):
                self._used.add(expr.name)
            elif isinstance(expr, LIRLoad):
                self._used.add(expr.buffer)
        self._tmp = 0
        self.branch_count = 0
        self.guard_count = 0

    def _fresh(self, prefix: str) -> str:
        while True:
            cand = f"{prefix}_{self._tmp}"
            self._tmp += 1
            if cand not in self._used:
                self._used.add(cand)
                return cand

    def _const(self, val: int | float | Fraction) -> LIRConst:
        return LIRConst(float(val) if self.dtype.is_float else int(val), self.dtype)

    def _bind(self, expr: LIRExpr, lets: list[LIRStmt], prefix: str) -> LIRExpr:
        if isinstance(expr, (LIRVar, LIRConst)):
            return expr
        name = self._fresh(prefix)
        lets.append(LIRLet(name=name, value=expr, dtype=expr.dtype))
        return LIRVar(name, expr.dtype)

    def _int_pow(self, base: LIRExpr, exp_int: int, lets: list[LIRStmt]) -> LIRExpr:
        if exp_int == 0:
            return self._const(1)
        if exp_int == 1:
            return base
        if exp_int < 0:
            pos = self._int_pow(base, -exp_int, lets)
            return LIRBinary("/", self._const(1), pos, self.dtype)
        b = self._bind(base, lets, "_pw_pow")
        acc: LIRExpr | None = None
        cur: LIRExpr = b
        k = exp_int
        while k > 0:
            if k & 1:
                acc = cur if acc is None else LIRBinary("*", acc, cur, self.dtype)
            k >>= 1
            if k > 0:
                cur = self._bind(LIRBinary("*", cur, cur, self.dtype), lets, "_pw_sq")
        assert acc is not None
        return acc

    def lower_expr(self, node: Any, lets: list[LIRStmt]) -> LIRExpr:
        if isinstance(node, bool):
            return LIRConst(node, BOOL)
        if isinstance(node, (int, float, Fraction)):
            return self._const(node)
        cname = type(node).__name__
        if cname == "Var" and hasattr(node, "name"):
            vname = str(node.name)
            if vname not in self.var_map:
                raise PiecewiseAccuracyError(
                    f"Variable {vname!r} from piecewise term is missing from var_map "
                    f"(provided: {sorted(self.var_map)})"
                )
            expr = self.var_map[vname]
            if expr.dtype.scalar != self.dtype.scalar:
                return LIRCast(expr, self.dtype)
            return expr
        if cname == "Add" and hasattr(node, "children"):
            children = tuple(node.children)
            if not children:
                return self._const(0)
            signed = [
                (-1, neg) if (neg := _as_negated_child(ch)) is not None else (1, ch)
                for ch in children
            ]
            if len(signed) == 2 and signed[0][0] == -1 and signed[1][0] == 1:
                signed = [signed[1], signed[0]]
            acc = self.lower_expr(signed[0][1], lets)
            if signed[0][0] == -1:
                acc = LIRUnary("-", acc, self.dtype)
            for sgn, term_i in signed[1:]:
                rhs = self.lower_expr(term_i, lets)
                acc = LIRBinary("+" if sgn == 1 else "-", acc, rhs, self.dtype)
            return acc
        if cname == "Product" and hasattr(node, "children"):
            negate, factors = False, []
            for ch in node.children:
                num = _as_exact_number(ch)
                if num == -1:
                    negate = not negate
                elif num != 1:
                    factors.append(ch)
            if not factors:
                return self._const(-1 if negate else 1)
            acc = self.lower_expr(factors[0], lets)
            for f in factors[1:]:
                acc = LIRBinary("*", acc, self.lower_expr(f, lets), self.dtype)
            return LIRUnary("-", acc, self.dtype) if negate else acc
        if cname == "Quotient" and hasattr(node, "numerator"):
            num = self.lower_expr(node.numerator, lets)
            den = self.lower_expr(node.denominator, lets)
            return LIRBinary("/", num, den, self.dtype)
        if cname == "Power" and hasattr(node, "base"):
            base_expr = self.lower_expr(node.base, lets)
            exp_num = _as_exact_number(node.exponent)
            if exp_num is not None:
                if exp_num.denominator == 1 and abs(exp_num.numerator) <= 8:
                    return self._int_pow(base_expr, exp_num.numerator, lets)
                if exp_num == Fraction(1, 2):
                    return LIRCall("sqrt", (base_expr,), self.dtype)
                if exp_num == Fraction(-1, 2):
                    sq = LIRCall("sqrt", (base_expr,), self.dtype)
                    return LIRBinary("/", self._const(1), sq, self.dtype)
            exp_expr = self.lower_expr(node.exponent, lets)
            return LIRBinary("pow", base_expr, exp_expr, self.dtype)
        if cname == "Abs" and hasattr(node, "operand"):
            return LIRCall("abs", (self.lower_expr(node.operand, lets),), self.dtype)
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
            if not _IDENT_RE.match(fn):
                raise PiecewiseAccuracyError(f"Invalid LIR function identifier {fn!r}")
            args = tuple(self.lower_expr(a, lets) for a in raw_args)
            return LIRCall(fn, args, self.dtype)
        if cname == "Extremum" and hasattr(node, "children"):
            op = "min" if str(node.kind).lower() == "min" else "max"
            acc = self.lower_expr(node.children[0], lets)
            for item in node.children[1:]:
                acc = LIRBinary(op, acc, self.lower_expr(item, lets), self.dtype)
            return acc
        if cname in ("FloorDiv", "Remainder") and hasattr(node, "numerator"):
            op = "//" if cname == "FloorDiv" else "%"
            lhs = self.lower_expr(node.numerator, lets)
            rhs = self.lower_expr(node.denominator, lets)
            return LIRBinary(op, lhs, rhs, self.dtype)
        raise PiecewiseAccuracyError(
            f"Unsupported lanky IR node {cname!r} in piecewise lowering"
        )

    def lower_cond(self, node: Any, lets: list[LIRStmt]) -> LIRExpr:
        if isinstance(node, bool):
            return LIRConst(node, BOOL)
        cname = type(node).__name__
        if cname == "Comparison" and hasattr(node, "operator"):
            op = str(node.operator)
            if op not in _CMP_OPS:
                raise PiecewiseAccuracyError(f"Unsupported comparison operator {op!r}")
            lhs = self.lower_expr(node.left, lets)
            rhs = self.lower_expr(node.right, lets)
            return LIRBinary(op, lhs, rhs, BOOL)
        if cname in ("LogicalAnd", "LogicalOr") and hasattr(node, "children"):
            op, empty = ("&&", True) if cname == "LogicalAnd" else ("||", False)
            ch = tuple(node.children)
            if not ch:
                return LIRConst(empty, BOOL)
            acc = self.lower_cond(ch[0], lets)
            for item in ch[1:]:
                acc = LIRBinary(op, acc, self.lower_cond(item, lets), BOOL)
            return acc
        if cname == "LogicalNot" and hasattr(node, "operand"):
            return LIRUnary("!", self.lower_cond(node.operand, lets), BOOL)
        raise PiecewiseAccuracyError(
            f"Unsupported guard condition node {cname!r}: {node!r}"
        )

    def lower_guard_tree(self, node: Any) -> tuple[LIRStmt, ...]:
        if hasattr(node, "then_branch") and hasattr(node, "else_branch"):
            self.guard_count += 1
            cond_lets: list[LIRStmt] = []
            if getattr(node, "condition", None) is not None:
                cond_expr = self.lower_cond(node.condition, cond_lets)
            else:
                v_expr = self.var_map[str(node.split_var)]
                if v_expr.dtype.scalar != self.dtype.scalar:
                    v_expr = LIRCast(v_expr, self.dtype)
                cond_expr = LIRBinary("<=", v_expr, self._const(node.threshold), BOOL)
            if_stmt = LIRIf(
                cond=cond_expr,
                then_body=self.lower_guard_tree(node.then_branch),
                else_body=self.lower_guard_tree(node.else_branch),
                uniform=self.uniform,
            )
            return (*cond_lets, if_stmt)
        if hasattr(node, "term") and hasattr(node, "branch_id"):
            self.branch_count += 1
            lets: list[LIRStmt] = []
            val = self.lower_expr(node.term, lets)
            store = LIRStore(
                self.out_var,
                self.out_indices,
                val,
                address_space=self.out_address_space,
            )
            return (*lets, store)
        raise PiecewiseAccuracyError(
            f"Unexpected guarded tree node {type(node).__name__!r}"
        )


@dataclass(frozen=True)
class LoweredPiecewiseLIR:
    """Checked ``LIRIf`` statement tree lowered from a ``lanky`` piecewise synthesis."""

    stmt: LIRStmt
    stmts: tuple[LIRStmt, ...]
    dtype: LIRType
    out_var: str
    out_indices: tuple[LIRExpr, ...]
    out_address_space: AddressSpace
    var_names: tuple[str, ...]
    branch_count: int
    guard_count: int
    evidence: PiecewiseEvidence

    @property
    def evidence_tier(self) -> str | None:
        return self.evidence.evidence_tier

    @property
    def status(self) -> str:
        return self.evidence.status

    @property
    def lemmas_used(self) -> tuple[str, ...]:
        return self.evidence.lemmas_used

    @property
    def proof_digest(self) -> str | None:
        return self.evidence.proof_digest

    @property
    def digits_recovered(self) -> float:
        return self.evidence.digits_recovered


def lower_piecewise_safe_to_lir(
    piecewise_result: Any,
    *,
    var_map: Mapping[str, str | LIRExpr],
    out_var: str | LIRLoad,
    dtype: LIRType | str | Any = F64,
    out_indices: Sequence[LIRExpr] = (),
    out_address_space: AddressSpace | None = None,
    uniform: bool = False,
    require_safe: bool = False,
) -> LoweredPiecewiseLIR:
    """Lower a ``lanky`` ``PiecewiseSafeTerm`` / ``GuardedIf`` tree to ``LIRIf``."""
    lir_dtype = LIRType.from_dtype(dtype)
    if not lir_dtype.is_float:
        raise PiecewiseAccuracyError(
            "lower_piecewise_safe_to_lir requires a floating-point dtype, "
            f"got {lir_dtype.scalar!r}"
        )
    guard_tree, evidence = extract_piecewise_and_evidence(piecewise_result)
    if require_safe and evidence.status in ("partial", "unrepaired"):
        raise PiecewiseAccuracyError(
            f"Refusing to lower unsafe piecewise synthesis (status={evidence.status!r})"
        )
    if isinstance(out_var, LIRLoad):
        out_name = out_var.buffer
        eff_indices = tuple(out_var.indices)
        eff_space = out_address_space or out_var.address_space
    else:
        out_name = str(out_var)
        eff_indices = tuple(out_indices)
        eff_space = (
            out_address_space
            if out_address_space is not None
            else (AddressSpace.GLOBAL if eff_indices else AddressSpace.PRIVATE)
        )
    if not _IDENT_RE.match(out_name):
        raise PiecewiseAccuracyError(f"Invalid LIR out_var identifier: {out_name!r}")

    norm_map: dict[str, LIRExpr] = {}
    for k, v in var_map.items():
        if isinstance(v, str):
            if not _IDENT_RE.match(v):
                raise PiecewiseAccuracyError(f"Invalid LIR variable name: {v!r}")
            norm_map[str(k)] = LIRVar(v, lir_dtype)
        else:
            norm_map[str(k)] = v

    lowerer = _TermToLIRLowerer(
        norm_map,
        lir_dtype,
        out_var=out_name,
        out_indices=eff_indices,
        out_address_space=eff_space,
        uniform=uniform,
    )
    stmts = lowerer.lower_guard_tree(guard_tree)
    verify_lowered_stmts(
        stmts,
        var_map=norm_map,
        out_var=out_name,
        out_indices=eff_indices,
        out_address_space=eff_space,
        dtype=lir_dtype,
    )
    return LoweredPiecewiseLIR(
        stmt=stmts[-1],
        stmts=stmts,
        dtype=lir_dtype,
        out_var=out_name,
        out_indices=eff_indices,
        out_address_space=eff_space,
        var_names=tuple(norm_map.keys()),
        branch_count=lowerer.branch_count,
        guard_count=lowerer.guard_count,
        evidence=evidence,
    )


def _non_colliding_name(preferred: str, used: set[str]) -> str:
    cand = preferred
    while cand in used:
        cand = f"_{cand}"
    used.add(cand)
    return cand


@dataclass
class SynthesizedLIRKernel:
    """End-to-end compiled guarded ``LIRIf`` kernel with provenance & accuracy check."""

    name: str
    dtype: LIRType
    var_names: tuple[str, ...]
    out_var: str
    vectorized: bool
    kernel: LIRKernel
    schedule: LIRSchedule
    compiled: CompiledLIRKernel | None
    c_source: str
    lowered: LoweredPiecewiseLIR
    synthesis: Any
    evidence: PiecewiseEvidence
    verification: AccuracyVerificationReport | None

    @property
    def evidence_tier(self) -> str | None:
        return self.evidence.evidence_tier

    @property
    def status(self) -> str:
        return self.evidence.status

    @property
    def is_safe(self) -> bool:
        return self.evidence.status in ("already-safe", "synthesized")

    @property
    def digits_recovered(self) -> float:
        return self.evidence.digits_recovered

    @property
    def lemmas_used(self) -> tuple[str, ...]:
        return self.evidence.lemmas_used

    def execute(self, args: Mapping[str, Any]) -> dict[str, Any]:
        if self.compiled is None:
            raise PiecewiseAccuracyError(
                f"SynthesizedLIRKernel {self.name!r} is closed or uncompiled"
            )
        return self.compiled.execute(args)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if self.compiled is None:
            raise PiecewiseAccuracyError(
                f"SynthesizedLIRKernel {self.name!r} is closed or uncompiled"
            )
        return self.compiled(*args, **kwargs)

    def close(self) -> None:
        if self.compiled is not None:
            self.compiled.close()
            self.compiled = None

    def __enter__(self) -> SynthesizedLIRKernel:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def synthesize_safe_lir_kernel(
    term: Any,
    domain: Mapping[str, Any],
    *,
    name: str = "piecewise_safe_kernel",
    dtype: LIRType | str | Any = F64,
    max_cond: Any = None,
    max_splits: int = 8,
    extra_rules: Sequence[Any] = (),
    max_subdivisions: int = 32,
    egraph_max_iters: int = 8,
    egraph_max_nodes: int = 2_000,
    target: str = "c",
    vectorized: bool = True,
    parallel: bool = False,
    verify_accuracy: bool = True,
    n_samples: int = 64,
    rel_tol: float | None = None,
    abs_tol: float | None = None,
    require_safe: bool = False,
    extra_funcs: Mapping[str, Any] = (),
) -> SynthesizedLIRKernel:
    """Synthesize a certified guarded ``LIRIf`` kernel and verify its accuracy.

    ``extra_rules`` are proposals that lanky does not prove, so their kernel always
    has to pass the accuracy check.
    """
    if extra_rules and not verify_accuracy:
        raise PiecewiseAccuracyError("extra_rules are not proved: keep verify_accuracy")
    if not _IDENT_RE.match(name):
        raise PiecewiseAccuracyError(f"Invalid LIR kernel name: {name!r}")
    lir_dtype = LIRType.from_dtype(dtype)
    if not lir_dtype.is_float:
        raise PiecewiseAccuracyError(
            "synthesize_safe_lir_kernel requires a floating-point dtype, "
            f"got {lir_dtype.scalar!r}"
        )

    diag = _require_lanky_piecewise()
    synth = diag.synthesize_safe_piecewise(
        term,
        domain,
        max_cond=diag.DEFAULT_MAX_COND if max_cond is None else max_cond,
        max_splits=max_splits,
        extra_rules=extra_rules,
        max_subdivisions=max_subdivisions,
        egraph_max_iters=egraph_max_iters,
        egraph_max_nodes=egraph_max_nodes,
    )
    if require_safe and not synth.is_safe:
        raise PiecewiseAccuracyError(
            "synthesize_safe_piecewise did not reach a safe rewrite "
            f"(status={synth.status!r}): {synth.summary}"
        )

    var_names = tuple(str(k) for k in domain.keys())
    for v in var_names:
        if not _IDENT_RE.match(v):
            raise PiecewiseAccuracyError(f"Invalid domain variable identifier: {v!r}")
    used = set(var_names)
    out_var = _non_colliding_name("out", used)

    if vectorized:
        size_param = _non_colliding_name("n", used)
        idx_var = _non_colliding_name("i", used)
        idx_expr, n_expr = LIRVar(idx_var, I64), LIRVar(size_param, I64)
        load_lets: list[LIRStmt] = []
        var_map: dict[str, LIRExpr] = {}
        for v in var_names:
            lv = _non_colliding_name(f"_{v}", used)
            load_lets.append(LIRLet(lv, LIRLoad(v, (idx_expr,), lir_dtype), lir_dtype))
            var_map[v] = LIRVar(lv, lir_dtype)
        lowered = lower_piecewise_safe_to_lir(
            synth,
            var_map=var_map,
            out_var=out_var,
            out_indices=(idx_expr,),
            out_address_space=AddressSpace.GLOBAL,
            dtype=lir_dtype,
            require_safe=require_safe,
        )
        in_params = tuple(
            LIRParam(v, lir_dtype, shape=(n_expr,), readonly=True) for v in var_names
        )
        params = (
            LIRParam(size_param, I64),
            *in_params,
            LIRParam(out_var, lir_dtype, shape=(n_expr,), readonly=False),
        )
        loop = LIRFor(
            var=idx_var,
            start=0,
            stop=n_expr,
            body=(*load_lets, *lowered.stmts),
            parallel=parallel,
        )
        lir_kernel = LIRKernel(name=name, params=params, body=(loop,))
    else:
        lowered = lower_piecewise_safe_to_lir(
            synth,
            var_map={v: LIRVar(v, lir_dtype) for v in var_names},
            out_var=out_var,
            out_address_space=AddressSpace.PRIVATE,
            dtype=lir_dtype,
            require_safe=require_safe,
        )
        alloc = LIRAlloc(
            out_var,
            lir_dtype,
            shape=(),
            address_space=AddressSpace.PRIVATE,
            init=LIRConst(0.0, lir_dtype),
        )
        lir_kernel = LIRKernel(
            name=name,
            params=tuple(LIRParam(v, lir_dtype) for v in var_names),
            body=(alloc, *lowered.stmts, LIRReturn(LIRVar(out_var, lir_dtype))),
            return_type=lir_dtype,
        )

    errors = verify_lir(lir_kernel)
    if errors:
        raise PiecewiseAccuracyError(
            f"Synthesized LIRKernel {name!r} failed verify_lir: " + "; ".join(errors)
        )
    schedule = LIRSchedule(lir_kernel)
    c_source = emit_c(lir_kernel, openmp=parallel)
    compiled = schedule.compile(target=target, openmp=parallel)

    verification: AccuracyVerificationReport | None = None
    if verify_accuracy:
        eff_rel = (1e-5 if lir_dtype == F32 else 1e-12) if rel_tol is None else rel_tol
        eff_abs = (1e-6 if lir_dtype == F32 else 1e-15) if abs_tol is None else abs_tol
        try:
            verification = verify_compiled_accuracy(
                term=term,
                compiled=compiled,
                branches=synth.branches,
                var_names=var_names,
                out_var=out_var,
                dtype=lir_dtype,
                vectorized=vectorized,
                n_samples=n_samples,
                rel_tol=eff_rel,
                abs_tol=eff_abs,
                extra_funcs=extra_funcs,
            )
        except Exception:
            compiled.close()
            raise
        if (synth.is_safe or extra_rules) and not verification.passed:
            compiled.close()
            raise PiecewiseAccuracyError(
                f"Synthesized LIRKernel {name!r} failed numerical accuracy check: "
                f"max_rel_error={verification.max_rel_error:.3e} "
                f"(tol={verification.rel_tol:.3e}) at {dict(verification.worst_point)}"
            )

    return SynthesizedLIRKernel(
        name=name,
        dtype=lir_dtype,
        var_names=var_names,
        out_var=out_var,
        vectorized=vectorized,
        kernel=lir_kernel,
        schedule=schedule,
        compiled=compiled,
        c_source=c_source,
        lowered=lowered,
        synthesis=synth,
        evidence=lowered.evidence,
        verification=verification,
    )
