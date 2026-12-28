# SPDX-License-Identifier: MIT
"""Sound ISL Presburger + bilinear slice implication prover for inner LIR calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from loopty.ir.lir import (
    BOOL,
    I64,
    LIRBinary,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRLoad,
    LIRSelect,
    LIRType,
    LIRUnary,
    LIRVar,
    _affine_linear_form,
    _subst_expr,
)

__all__ = [
    "_ContractContext",
    "_add_exprs",
    "_as_i64",
    "_conjoin_bools",
    "_const_int",
    "_expr_has_load_or_call",
    "_fmt_expr",
    "_mul_exprs",
    "_resolve_contract_expr",
    "_slice_flat_offset",
    "_subst_vars",
]

_NEG_REL: dict[str, str] = {
    ">=": "<",
    ">": "<=",
    "<=": ">",
    "<": ">=",
    "==": "!=",
    "!=": "==",
}


def _as_i64(expr: LIRExpr) -> LIRExpr:
    if expr.dtype.scalar == "i64":
        return expr
    if (
        isinstance(expr, LIRConst)
        and isinstance(expr.value, int)
        and not isinstance(expr.value, bool)
    ):
        return LIRConst(int(expr.value), I64)
    return LIRCast(expr, I64)


def _const_int(expr: LIRExpr) -> int | None:
    if (
        isinstance(expr, LIRConst)
        and expr.dtype.is_int
        and not isinstance(expr.value, bool)
    ):
        return int(expr.value)
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _const_int(expr.expr)
    return None


def _expr_has_load_or_call(expr: LIRExpr) -> bool:
    if isinstance(expr, (LIRLoad, LIRCall)):
        return True
    if isinstance(expr, LIRUnary):
        return _expr_has_load_or_call(expr.operand)
    if isinstance(expr, LIRBinary):
        return _expr_has_load_or_call(expr.left) or _expr_has_load_or_call(expr.right)
    if isinstance(expr, LIRSelect):
        return (
            _expr_has_load_or_call(expr.cond)
            or _expr_has_load_or_call(expr.then_val)
            or _expr_has_load_or_call(expr.else_val)
        )
    if isinstance(expr, LIRCast):
        return _expr_has_load_or_call(expr.expr)
    return False


def _subst_vars(expr: LIRExpr, env: Mapping[str, LIRExpr]) -> LIRExpr:
    return _subst_expr(expr, env) if env else expr


def _mul_exprs(exprs: Sequence[LIRExpr]) -> LIRExpr:
    if not exprs:
        return LIRConst(1, I64)
    acc = _as_i64(exprs[0])
    for e in exprs[1:]:
        e64 = _as_i64(e)
        c1, c2 = _const_int(acc), _const_int(e64)
        if c1 is not None and c2 is not None:
            acc = LIRConst(c1 * c2, I64)
        elif c1 == 1:
            acc = e64
        elif c2 != 1:
            acc = LIRBinary("*", acc, e64, I64)
    return acc


def _add_exprs(a: LIRExpr, b: LIRExpr) -> LIRExpr:
    a64, b64 = _as_i64(a), _as_i64(b)
    ca, cb = _const_int(a64), _const_int(b64)
    if ca is not None and cb is not None:
        return LIRConst(ca + cb, I64)
    if ca == 0:
        return b64
    if cb == 0:
        return a64
    return LIRBinary("+", a64, b64, I64)


def _conjoin_bools(conds: Sequence[LIRExpr]) -> LIRExpr:
    if not conds:
        return LIRConst(True, BOOL)
    acc = conds[0]
    for c in conds[1:]:
        acc = LIRBinary("&&", acc, c, BOOL)
    return acc


def _fmt_expr(expr: LIRExpr) -> str:
    if isinstance(expr, LIRConst):
        return str(expr.value)
    if isinstance(expr, LIRVar):
        return expr.name
    if isinstance(expr, LIRUnary):
        return f"({expr.op}{_fmt_expr(expr.operand)})"
    if isinstance(expr, LIRBinary):
        return f"({_fmt_expr(expr.left)} {expr.op} {_fmt_expr(expr.right)})"
    if isinstance(expr, LIRLoad):
        ixs = ", ".join(_fmt_expr(ix) for ix in expr.indices)
        return f"{expr.buffer}[{ixs}]"
    if isinstance(expr, LIRCast):
        return _fmt_expr(expr.expr)
    return repr(expr)


def _decompose_product(expr: LIRExpr) -> tuple[LIRExpr, LIRExpr] | None:
    raw = expr.expr if isinstance(expr, LIRCast) else expr
    if isinstance(raw, LIRBinary) and raw.op == "*":
        return raw.left, raw.right
    return None


def _exprs_equal(a: LIRExpr, b: LIRExpr) -> bool:
    af, bf = _affine_linear_form(a), _affine_linear_form(b)
    if af is not None and bf is not None:
        return af == bf
    return _fmt_expr(a) == _fmt_expr(b)


def _diff_affine(
    lf: tuple[int, dict[str, int]],
    rf: tuple[int, dict[str, int]],
) -> tuple[int, dict[str, int]]:
    dv = dict(lf[1])
    for k, v in rf[1].items():
        nv = dv.get(k, 0) - v
        if nv == 0:
            dv.pop(k, None)
        else:
            dv[k] = nv
    return lf[0] - rf[0], dv


def _slice_flat_offset(
    arg: str | LIRBufferSlice,
    host_shape: tuple[LIRExpr, ...],
) -> LIRExpr:
    if isinstance(arg, str):
        return LIRConst(0, I64)
    parts: list[LIRExpr] = []
    if arg.indices:
        acc = _as_i64(arg.indices[0])
        for k in range(1, len(arg.indices)):
            stride = _as_i64(host_shape[k]) if k < len(host_shape) else LIRConst(1, I64)
            acc = _add_exprs(LIRBinary("*", acc, stride, I64), _as_i64(arg.indices[k]))
        if len(arg.indices) < len(host_shape):
            acc = LIRBinary("*", acc, _mul_exprs(host_shape[len(arg.indices) :]), I64)
        parts.append(acc)
    if _const_int(arg.offset) != 0:
        parts.append(_as_i64(arg.offset))
    if not parts:
        return LIRConst(0, I64)
    return parts[0] if len(parts) == 1 else _add_exprs(parts[0], parts[1])


def _resolve_contract_expr(
    raw: LIRExpr | str | int,
    scalar_subst: Mapping[str, LIRExpr],
) -> LIRExpr:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return LIRConst(raw, I64)
    if isinstance(raw, str):
        return _as_i64(scalar_subst.get(raw, LIRVar(raw, I64)))
    return _as_i64(_subst_vars(raw, scalar_subst))


class _ContractContext:
    """Ambient caller facts active at a point inside the host LIR kernel."""

    def __init__(
        self,
        *,
        host_buffers: Mapping[str, tuple[LIRType, tuple[LIRExpr, ...], bool]],
        scalar_types: Mapping[str, LIRType],
        affine_facts: Sequence[tuple[str, LIRExpr, LIRExpr]] = (),
        let_bindings: Mapping[str, LIRExpr] = (),
        data_dependent_vars: frozenset[str] = frozenset(),
        disjoint_contracts: Sequence[Any] = (),
    ) -> None:
        self.host_buffers = dict(host_buffers)
        self.scalar_types = dict(scalar_types)
        self.affine_facts: list[tuple[str, LIRExpr, LIRExpr]] = list(affine_facts)
        self.let_bindings: dict[str, LIRExpr] = dict(let_bindings)
        self.data_dependent_vars: set[str] = set(data_dependent_vars)
        self.disjoint_contracts = tuple(disjoint_contracts)

    def copy(self) -> _ContractContext:
        return _ContractContext(
            host_buffers=self.host_buffers,
            scalar_types=self.scalar_types,
            affine_facts=self.affine_facts,
            let_bindings=self.let_bindings,
            data_dependent_vars=frozenset(self.data_dependent_vars),
            disjoint_contracts=self.disjoint_contracts,
        )

    def expand_pure(self, expr: LIRExpr) -> LIRExpr:
        cur = expr
        for _ in range(8):
            env = {
                k: v
                for k, v in self.let_bindings.items()
                if k not in self.data_dependent_vars
            }
            nxt = _subst_vars(cur, env)
            if nxt == cur:
                break
            cur = nxt
        return cur

    def add_fact(self, op: str, lhs: LIRExpr, rhs: LIRExpr) -> None:
        if op in _NEG_REL:
            self.affine_facts.append((op, _as_i64(lhs), _as_i64(rhs)))

    def add_cond_facts(self, cond: LIRExpr, *, negated: bool = False) -> None:
        if isinstance(cond, LIRUnary) and cond.op == "!":
            self.add_cond_facts(cond.operand, negated=not negated)
            return
        if isinstance(cond, LIRBinary):
            if (cond.op == "&&" and not negated) or (cond.op == "||" and negated):
                self.add_cond_facts(cond.left, negated=negated)
                self.add_cond_facts(cond.right, negated=negated)
            elif (
                cond.op in _NEG_REL
                and cond.left.dtype.is_int
                and cond.right.dtype.is_int
            ):
                eff_op = _NEG_REL[cond.op] if negated else cond.op
                self.add_fact(eff_op, cond.left, cond.right)

    def prove_ineq(self, lhs: LIRExpr, op: str, rhs: LIRExpr) -> bool:
        """Check whether ambient affine facts imply ``lhs <op> rhs`` via ISL."""
        lhs_e, rhs_e = self.expand_pure(lhs), self.expand_pure(rhs)
        if _expr_has_load_or_call(lhs_e) or _expr_has_load_or_call(rhs_e):
            return False
        lf, rf = _affine_linear_form(lhs_e), _affine_linear_form(rhs_e)
        if lf is None or rf is None:
            return False
        diff_c, diff_v = _diff_affine(lf, rf)
        if not diff_v:
            return {
                ">=": diff_c >= 0,
                ">": diff_c > 0,
                "<=": diff_c <= 0,
                "<": diff_c < 0,
                "==": diff_c == 0,
                "!=": diff_c != 0,
            }.get(op, False)

        expanded: list[tuple[str, int, dict[str, int]]] = []
        for fop, fl, fr in self.affine_facts:
            fl_e, fr_e = self.expand_pure(fl), self.expand_pure(fr)
            if _expr_has_load_or_call(fl_e) or _expr_has_load_or_call(fr_e):
                continue
            flf, frf = _affine_linear_form(fl_e), _affine_linear_form(fr_e)
            if flf is not None and frf is not None:
                dc, dv = _diff_affine(flf, frf)
                expanded.append((fop, dc, dv))

        var_names = sorted(
            set(diff_v.keys()) | {v for _op, _c, dv in expanded for v in dv}
        )
        if not var_names:
            return False

        import islpy as isl

        space = isl.Space.create_from_names(isl.DEFAULT_CONTEXT, set=var_names)
        ls = isl.LocalSpace.from_space(space)
        v_pos = {nm: idx for idx, nm in enumerate(var_names)}

        def _con(c_val: int, coeffs: Mapping[str, int], eq: bool) -> Any:
            con = (
                isl.Constraint.equality_alloc(ls)
                if eq
                else isl.Constraint.inequality_alloc(ls)
            ).set_constant_val(c_val)
            for nm, coeff in coeffs.items():
                con = con.set_coefficient_val(isl.dim_type.set, v_pos[nm], coeff)
            return con

        def _apply(s: Any, rel: str, c_val: int, coeffs: Mapping[str, int]) -> Any:
            if rel == ">=":
                return s.add_constraint(_con(c_val, coeffs, False))
            if rel == ">":
                return s.add_constraint(_con(c_val - 1, coeffs, False))
            if rel == "<=":
                neg = {k: -v for k, v in coeffs.items()}
                return s.add_constraint(_con(-c_val, neg, False))
            if rel == "<":
                neg = {k: -v for k, v in coeffs.items()}
                return s.add_constraint(_con(-c_val - 1, neg, False))
            if rel == "==":
                return s.add_constraint(_con(c_val, coeffs, True))
            if rel == "!=":
                return _apply(s, "<", c_val, coeffs).union(
                    _apply(s, ">", c_val, coeffs)
                )
            return s

        ctx_set: Any = isl.Set.universe(space)
        for fop, fc, fdv in expanded:
            ctx_set = _apply(ctx_set, fop, fc, fdv)
        return bool(_apply(ctx_set, _NEG_REL[op], diff_c, diff_v).is_empty())

    def prove_bilinear_slice(
        self,
        offset: LIRExpr,
        req_len: LIRExpr,
        total_len: LIRExpr,
    ) -> tuple[bool, str]:
        """Prove ``0 <= offset`` and ``offset + req_len <= total_len``."""
        off_e = self.expand_pure(offset)
        req_e = self.expand_pure(req_len)
        tot_e = self.expand_pure(total_len)
        zero = LIRConst(0, I64)
        if (
            self.prove_ineq(off_e, ">=", zero)
            and self.prove_ineq(req_e, ">=", zero)
            and self.prove_ineq(_add_exprs(off_e, req_e), "<=", tot_e)
        ):
            return (
                True,
                f"ISL Presburger proof: 0 <= {_fmt_expr(off_e)} and "
                f"{_fmt_expr(off_e)} + {_fmt_expr(req_e)} <= {_fmt_expr(tot_e)}",
            )

        off_prod = _decompose_product(off_e)
        tot_prod = _decompose_product(tot_e)
        if off_prod is not None and tot_prod is not None:
            for idx_c, str_c in (off_prod, (off_prod[1], off_prod[0])):
                for bnd_c, tot_s in (tot_prod, (tot_prod[1], tot_prod[0])):
                    if not _exprs_equal(str_c, tot_s):
                        continue
                    if (
                        self.prove_ineq(str_c, ">=", zero)
                        and self.prove_ineq(idx_c, ">=", zero)
                        and self.prove_ineq(
                            _add_exprs(idx_c, LIRConst(1, I64)), "<=", bnd_c
                        )
                        and self.prove_ineq(req_e, ">=", zero)
                        and self.prove_ineq(req_e, "<=", str_c)
                    ):
                        return (
                            True,
                            f"bilinear slice lemma: 0 <= {_fmt_expr(idx_c)} < "
                            f"{_fmt_expr(bnd_c)} and 0 <= {_fmt_expr(req_e)} <= "
                            f"{_fmt_expr(str_c)}",
                        )
        return (
            False,
            f"cannot prove 0 <= {_fmt_expr(off_e)} and "
            f"{_fmt_expr(off_e)} + {_fmt_expr(req_e)} <= {_fmt_expr(tot_e)}",
        )
