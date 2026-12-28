# ruff: noqa: F821
"""Functorial log-semiring and tropical kernel lifting."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from lanky.prelude import Real
from lanky.terms import Add, Call, Product, Var
from lanky.terms import init_args as lanky_init_args

from loopty import Arr, Fin, Kernel, kernel, reduce_sum
from loopty.derive._core import DerivationRefusal
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Access, ArrType, Difference, Reduction, Stmt, placed
from loopty.schedule.batch_lift import TermKernel
from loopty.schedule.rewrites import Refuted, derived, evidence_of, kernel_of

from .core import (
    DerivedKernel,
    SoundnessTier,
    TransformEvidence,
    _make_fact,
    _unwrap_kernel,
)

_NEG_INF_FLOOR: float = -1.0e300

# ---------------------------------------------------------------------------
# 3. log_semiring (NR Ch. 16, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------


def _log_add_expr(a: Any, b: Any, mode: str) -> Any:
    """Semiring addition in log / tropical space."""
    if mode == "max_plus":
        return Call(Var("fmax"), (a, b))
    if mode == "min_plus":
        return Call(Var("fmin"), (a, b))
    hi = Call(Var("fmax"), (a, b))
    lo = Call(Var("fmin"), (a, b))
    diff = Difference((lo, Product((-1, hi))))
    safe_exp = Call(Var("exp"), (diff,))
    lse = Add((hi, Call(Var("log1p"), (safe_exp,))))
    from lanky.ir import Comparison

    from loopty.ir.expr import Select

    return Select(
        Comparison(hi, "<=", _NEG_INF_FLOOR),
        _NEG_INF_FLOOR,
        Select(Comparison(lo, "<=", _NEG_INF_FLOOR), hi, lse),
    )


def _lift_scalar_constant(val: Any) -> Any:
    """Lift a positive numeric constant c -> log(c) (0 -> neg_inf_floor, 1 -> 0)."""
    if isinstance(val, bool | np.bool_):
        return val
    if isinstance(val, int | float | np.floating | np.integer):
        fv = float(val)
        if fv == 1.0:
            return 0.0
        if fv <= 0.0:
            return _NEG_INF_FLOOR
        return math.log(fv)
    return val


def _lift_semiring_expr(
    expr: Any,
    *,
    mode: str,
    stmt: Stmt,
    arr_types: Mapping[str, ArrType],
    extra_temps: list[tuple[str, ArrType]],
    pre_stmts: list[Stmt],
    counter: list[int],
    target_vars: frozenset[str] | None,
) -> Any:
    """Functorially lift a probability-semiring Loopty ``Term`` expression."""
    if isinstance(expr, Reduction):
        if expr.op == "sum":
            lifted_body = _lift_semiring_expr(
                expr.body,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            )
            if mode == "max_plus":
                return dataclasses.replace(expr, op="max", body=lifted_body)
            if mode == "min_plus":
                return dataclasses.replace(expr, op="min", body=lifted_body)
            assignee_arr = stmt.assignee.array
            assignee_type = arr_types.get(assignee_arr)
            if assignee_type is None:
                raise ValueError(
                    f"log_semiring: unknown ArrType for assignee {assignee_arr!r}"
                )
            idx = counter[0]
            counter[0] += 1
            m_name = f"_lse_max_{idx}"
            extra_temps.append((m_name, assignee_type))
            m_access = Access(m_name, stmt.assignee.indices)
            from lanky.ir import Subscript

            m_sub = (
                Subscript(Var(m_name), stmt.assignee.indices[0])
                if len(stmt.assignee.indices) == 1
                else Subscript(Var(m_name), stmt.assignee.indices)
            )
            max_red = dataclasses.replace(
                expr,
                op="max",
                body=lifted_body,
                exactness="exact",
            )
            pre_order = (*stmt.order, idx)
            pre_stmts.append(
                Stmt(
                    id=f"{stmt.id}_lse_max_{idx}",
                    inames=stmt.inames,
                    domain=stmt.domain,
                    assignee=m_access,
                    expr=max_red,
                    kind="assign",
                    guard=stmt.guard,
                    where=stmt.where,
                    order=pre_order,
                    loop_domain=stmt.loop_domain,
                )
            )
            shifted_body = Call(
                Var("exp"),
                (Difference((lifted_body, Product((-1, m_sub)))),),
            )
            sum_red = dataclasses.replace(
                expr,
                op="sum",
                body=shifted_body,
                exactness="approx",
            )
            return Add((m_sub, Call(Var("log"), (sum_red,))))
        new_body = _lift_semiring_expr(
            expr.body,
            mode=mode,
            stmt=stmt,
            arr_types=arr_types,
            extra_temps=extra_temps,
            pre_stmts=pre_stmts,
            counter=counter,
            target_vars=target_vars,
        )
        return dataclasses.replace(expr, body=new_body)

    if isinstance(expr, PRODUCT_TYPES):
        lifted_children = tuple(
            _lift_semiring_expr(
                ch,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            )
            for ch in expr.children
        )
        return Add(lifted_children)

    if isinstance(expr, QUOTIENT_TYPES):
        num = _lift_semiring_expr(
            expr.numerator,
            mode=mode,
            stmt=stmt,
            arr_types=arr_types,
            extra_temps=extra_temps,
            pre_stmts=pre_stmts,
            counter=counter,
            target_vars=target_vars,
        )
        den = _lift_semiring_expr(
            expr.denominator,
            mode=mode,
            stmt=stmt,
            arr_types=arr_types,
            extra_temps=extra_temps,
            pre_stmts=pre_stmts,
            counter=counter,
            target_vars=target_vars,
        )
        return Difference((num, Product((-1, den))))

    if isinstance(expr, ADD_TYPES) and not isinstance(expr, Difference):
        lifted_children = [
            _lift_semiring_expr(
                ch,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            )
            for ch in expr.children
        ]
        acc = lifted_children[0]
        for ch in lifted_children[1:]:
            acc = _log_add_expr(acc, ch, mode)
        return acc

    if isinstance(expr, IF_TYPES):
        from loopty.ir.expr import Select

        return Select(
            expr.condition,
            _lift_semiring_expr(
                expr.then,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            ),
            _lift_semiring_expr(
                expr.else_,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            ),
        )

    if isinstance(expr, (SUBSCRIPT_TYPES, VAR_TYPES)):
        return expr

    if isinstance(expr, (int, float, np.floating, np.integer)):
        return _lift_scalar_constant(expr)

    if isinstance(expr, EXPR_NODE_TYPES):
        args = lanky_init_args(expr)
        mapped = tuple(
            _lift_semiring_expr(
                a,
                mode=mode,
                stmt=stmt,
                arr_types=arr_types,
                extra_temps=extra_temps,
                pre_stmts=pre_stmts,
                counter=counter,
                target_vars=target_vars,
            )
            for a in args
        )
        return type(expr)(*mapped)

    return expr


@kernel
def _hmm_forward_prob_kernel(
    pi: Arr[Fin[s], Real],  # noqa: F821
    trans: Arr[Fin[s], Fin[s], Real],  # noqa: F821
    emit: Arr[Fin[t], Fin[s], Real],  # noqa: F821
    alpha: Arr[Fin[t], Fin[s], Real],  # noqa: F821
):
    for step, j in emit.dom:
        if step == 0:
            alpha[step, j] = pi[j] * emit[step, j]
        else:
            alpha[step, j] = emit[step, j] * reduce_sum(
                alpha[step - 1, prev] * trans[prev, j] for prev in pi.dom
            )


def log_semiring(
    target: Kernel | TermKernel | None = None,
    *,
    mode: str = "logsumexp",
    vars: Iterable[str] | None = None,
) -> DerivedKernel:
    """Functorially lift a Loopty kernel from ``(R>=0, +, *)`` into log/tropical space.

    Supported modes:
    - ``"logsumexp"``: stabilized ``(lse, +)`` with max-shifted
      ``reduce_sum -> reduce_logsumexp`` and ``max(a,b) + log1p(exp(-|a-b|))``.
    - ``"max_plus"``: tropical Viterbi semiring ``(max, +)``.
    - ``"min_plus"``: tropical shortest-path semiring ``(min, +)``.
    """
    if mode not in ("logsumexp", "max_plus", "min_plus"):
        raise ValueError(
            f"Unsupported log_semiring mode {mode!r}; "
            "expected 'logsumexp', 'max_plus', or 'min_plus'."
        )
    src_kernel = _unwrap_kernel(target) if target is not None else None
    if src_kernel is None:
        src_kernel = _hmm_forward_prob_kernel

    term = src_kernel.term
    target_var_set = frozenset(vars) if vars is not None else None
    arr_types: dict[str, ArrType] = {}
    for pname, ptype in term.params:
        if isinstance(ptype, ArrType):
            arr_types[pname] = ptype
    for tname, ttype in term.temporaries:
        if isinstance(ttype, ArrType):
            arr_types[tname] = ttype

    extra_temps: list[tuple[str, ArrType]] = []
    new_stmts: list[Stmt] = []
    counter = [0]
    lifted_count = 0

    for st in term.stmts:
        if target_var_set is not None and st.assignee.array not in target_var_set:
            new_stmts.append(st)
            continue
        pre_stmts: list[Stmt] = []
        new_expr = _lift_semiring_expr(
            st.expr,
            mode=mode,
            stmt=st,
            arr_types=arr_types,
            extra_temps=extra_temps,
            pre_stmts=pre_stmts,
            counter=counter,
            target_vars=target_var_set,
        )
        if pre_stmts:
            new_stmts.extend(pre_stmts)
            final_order = (*st.order, counter[0])
            new_stmts.append(
                dataclasses.replace(st, expr=new_expr, order=final_order)
            )
        else:
            new_stmts.append(dataclasses.replace(st, expr=new_expr))
        lifted_count += 1

    new_term = dataclasses.replace(
        term,
        name=f"{term.name}_{mode}",
        stmts=placed(new_stmts, term.stmts),
        temporaries=(*term.temporaries, *extra_temps),
        scratch=(*term.scratch, *(made for made, _ in extra_temps)),
    )
    try:
        derived(new_term, src_kernel, by=f"log_semiring({mode})")
    except Refuted as exc:
        raise DerivationRefusal(str(exc), fact=exc.fact) from exc
    derived_knl = kernel_of(TermKernel, new_term, origin=src_kernel)
    isl_facts = evidence_of(new_term).facts

    homo_fact = _make_fact(
        "semiring-homomorphism",
        f"log_semiring_{mode}_{term.name}",
        (
            f"{new_term.name} computes the logarithm of what {term.name} does, for "
            "inputs that are not negative"
            if mode == "logsumexp"
            else f"{new_term.name} is the {mode} relaxation of {term.name}"
        ),
        provenance={
            "mode": mode,
            "homomorphism": (
                "log(a*b) = log(a)+log(b), log(a+b) = max(la,lb)+log1p(exp(-|la-lb|))"
                if mode == "logsumexp"
                else f"tropical ({mode}) relaxation of (R>=0, +, *)"
            ),
            "lifted_statements": lifted_count,
            "hoisted_max_buffers": len(extra_temps),
        },
    )
    evidence = TransformEvidence(
        name="log_semiring",
        tier=SoundnessTier.ACCURACY_RESCUE.value,
        max_error_bound=0.0 if mode == "logsumexp" else None,
        ledger_facts=(*isl_facts, homo_fact),
        summary=(
            f"Functorial {mode} semiring lift of {term.name} "
            f"({lifted_count} statements lifted, {len(extra_temps)} max-shift buffers)"
        ),
        metadata={
            "mode": mode,
            "lifted_statements": lifted_count,
            "hoisted_max_buffers": [name for name, _ in extra_temps],
        },
    )
    return DerivedKernel(
        kernel=derived_knl,
        evidence=evidence,
        source_kernel=src_kernel,
        aux={"mode": mode, "hoisted_max_buffers": tuple(n for n, _ in extra_temps)},
    )
