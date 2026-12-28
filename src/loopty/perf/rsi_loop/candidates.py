# SPDX-License-Identifier: MIT
"""Deterministic TermArena algebraic rewrite candidate generators."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from loopty.ir.arena import (
    NodeId,
    OpTag,
    TermArena,
)

# ---------------------------------------------------------------------------
# Deterministic TermArena Candidate Generators (Polynomial, Stencil, FMA, CSE)
# ---------------------------------------------------------------------------

_STRATEGY_LEMMAS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    "pow_strength_reduce": ("poly.pow_two", "poly.pow_three", "poly.pow_four"),
    "horner": ("poly.horner_step", "ring.mul_distrib_right", "ring.add_assoc"),
    "horner_commuted": ("poly.horner_step", "ring.add_comm", "ring.mul_comm"),
    "horner_fma": ("poly.horner_step", "ring.fma_group"),
    "estrin": ("poly.pow_two", "ring.mul_distrib_right", "ring.mul_assoc"),
    "estrin_fma": ("poly.pow_two", "ring.mul_distrib_right", "ring.fma_group"),
    "factor_common": ("ring.mul_distrib_left", "ring.add_comm"),
    "factor_common_commuted": ("ring.mul_distrib_right", "ring.add_comm"),
    "factor_scale": ("ring.mul_distrib_left", "arith.const_eval"),
    "factor_scale_add": ("ring.mul_distrib_left", "ring.two_mul", "arith.const_eval"),
    "factor_fma": ("ring.mul_distrib_left", "ring.fma_group"),
    "fma_contract": ("ring.fma_group",),
    "egraph_fma": ("poly.horner_step", "ring.fma_group", "ring.mul_distrib_left"),
    "egraph_horner": ("poly.horner_step", "ring.mul_distrib_left"),
    "egraph_low_depth": ("ring.mul_distrib_left", "ring.mul_assoc", "ring.fma_group"),
    "custom": ("user.candidate",),
}


@dataclass(frozen=True)
class _RawCandidate:
    root_id: NodeId
    strategy: str
    lemmas: tuple[str, ...] = ()


def _is_const_number(arena: TermArena, nid: NodeId) -> bool:
    if arena.op_tags[nid] is not OpTag.CONST:
        return False
    lit = arena.literals[nid]
    return isinstance(lit, int | float) and not isinstance(lit, bool)


def _const_value(arena: TermArena, nid: NodeId) -> int | float | None:
    if _is_const_number(arena, nid):
        return arena.literals[nid]
    return None


def _is_zero_node(arena: TermArena, nid: NodeId) -> bool:
    val = _const_value(arena, nid)
    return val is not None and val == 0


def _is_one_node(arena: TermArena, nid: NodeId) -> bool:
    val = _const_value(arena, nid)
    return val is not None and val == 1


def _has_float_leaf(arena: TermArena, root_id: NodeId) -> bool:
    for nid in arena.topological_order(root_id):
        op = arena.op_tags[nid]
        if op is OpTag.CONST and isinstance(arena.literals[nid], float):
            return True
        if op is OpTag.LOAD:
            return True
    return False


def _ensure_float_const(arena: TermArena, nid: NodeId, prefer_float: bool) -> NodeId:
    if not prefer_float:
        return nid
    if arena.op_tags[nid] is OpTag.CONST and type(arena.literals[nid]) is int:
        return arena.const(float(arena.literals[nid]))
    return nid


def _make_fma(
    arena: TermArena, a: NodeId, b: NodeId, c: NodeId, *, prefer_float: bool
) -> NodeId:
    """Build ``fma(a, b, c)`` with non-int-const operand first for LIR typing."""
    a_n = _ensure_float_const(arena, a, prefer_float)
    b_n = _ensure_float_const(arena, b, prefer_float)
    c_n = _ensure_float_const(arena, c, prefer_float)
    # Prefer a non-constant (e.g. F64 var/load) as first arg so LIRCall infers F64.
    if arena.op_tags[a_n] is OpTag.CONST and arena.op_tags[b_n] is not OpTag.CONST:
        a_n, b_n = b_n, a_n
    return arena.call("fma", a_n, b_n, c_n)


def _rewrite_pow_strength_reduce(arena: TermArena, root_id: NodeId) -> NodeId:
    """Strength-reduce small integer ``pow(base, k)`` to multiplication DAGs."""
    memo: dict[NodeId, NodeId] = {}
    op_tags = arena.op_tags
    children = arena.children
    literals = arena.literals

    for nid in arena.topological_order(root_id):
        op = op_tags[nid]
        kids = tuple(memo[c] for c in children[nid])
        lit = literals[nid]

        if op is OpTag.POW:
            base, exp_id = kids
            exp_val = _const_value(arena, exp_id)
            if (
                exp_val is not None
                and float(exp_val).is_integer()
                and 0 <= int(exp_val) <= 8
            ):
                k = int(exp_val)
                if k == 0:
                    memo[nid] = arena.const(1.0)
                elif k == 1:
                    memo[nid] = base
                else:
                    memo[nid] = arena.mul(*([base] * k))
                continue

        if kids == children[nid]:
            memo[nid] = nid
        else:
            memo[nid] = _rebuild_node(arena, op, kids, lit)

    return memo[root_id]


def _rebuild_node(
    arena: TermArena, op: OpTag, kids: tuple[NodeId, ...], lit: Any
) -> NodeId:
    if op is OpTag.CONST:
        return arena.const(lit)
    if op is OpTag.VAR:
        return arena.var(lit)
    if op is OpTag.ADD:
        return arena.add(*kids)
    if op is OpTag.SUB:
        return arena.sub(kids[0], kids[1])
    if op is OpTag.MUL:
        return arena.mul(*kids)
    if op is OpTag.DIV:
        return arena.div(kids[0], kids[1])
    if op is OpTag.FLOORDIV:
        return arena.floordiv(kids[0], kids[1])
    if op is OpTag.MOD:
        return arena.mod(kids[0], kids[1])
    if op is OpTag.POW:
        return arena.pow(kids[0], kids[1])
    if op is OpTag.NEG:
        return arena.neg(kids[0])
    if op is OpTag.MIN:
        return arena.min_(*kids)
    if op is OpTag.MAX:
        return arena.max_(*kids)
    if op is OpTag.AND:
        return arena.logical_and(*kids)
    if op is OpTag.OR:
        return arena.logical_or(*kids)
    if op is OpTag.NOT:
        return arena.logical_not(kids[0])
    if op is OpTag.CMP:
        return arena.cmp(lit, kids[0], kids[1])
    if op is OpTag.SELECT:
        return arena.select(kids[0], kids[1], kids[2])
    if op is OpTag.LOAD:
        return arena.load(lit, *kids)
    if op is OpTag.CALL:
        return arena.call(lit, *kids)
    return arena.intern(op, *kids, literal=lit)


def _flatten_sum_terms(arena: TermArena, nid: NodeId) -> list[tuple[int, NodeId]]:
    """Expand top-level ``ADD``/``SUB``/``NEG`` into ``(sign, node_id)`` summands."""
    op = arena.op_tags[nid]
    kids = arena.children[nid]
    if op is OpTag.ADD:
        out: list[tuple[int, NodeId]] = []
        for c in kids:
            out.extend(_flatten_sum_terms(arena, c))
        return out
    if op is OpTag.SUB:
        left = _flatten_sum_terms(arena, kids[0])
        right = [(-s, t) for s, t in _flatten_sum_terms(arena, kids[1])]
        return left + right
    if op is OpTag.NEG:
        return [(-s, t) for s, t in _flatten_sum_terms(arena, kids[0])]
    return [(1, nid)]


def _extract_mul_factors(arena: TermArena, nid: NodeId) -> tuple[int, list[NodeId]]:
    """Split a term into ``(sign, factors)``, expanding small integer powers."""
    op = arena.op_tags[nid]
    kids = arena.children[nid]
    if op is OpTag.NEG:
        s, factors = _extract_mul_factors(arena, kids[0])
        return -s, factors
    if op is OpTag.MUL:
        sign = 1
        out: list[NodeId] = []
        for c in kids:
            cs, cf = _extract_mul_factors(arena, c)
            sign *= cs
            out.extend(cf)
        return sign, out
    if op is OpTag.POW:
        base, exp_id = kids
        exp_val = _const_value(arena, exp_id)
        if (
            exp_val is not None
            and float(exp_val).is_integer()
            and 0 <= int(exp_val) <= 10
        ):
            k = int(exp_val)
            if k == 0:
                return 1, [arena.const(1)]
            return 1, [base] * k
    return 1, [nid]


def _product_of_factors(
    arena: TermArena, sign: int, factors: Sequence[NodeId], *, prefer_float: bool
) -> NodeId:
    if not factors:
        val: int | float = (
            float(sign) if prefer_float else sign
        )
        return arena.const(val)
    prod = factors[0] if len(factors) == 1 else arena.mul(*factors)
    if sign < 0:
        return arena.neg(prod)
    return prod


def _sum_nodes(
    arena: TermArena, nodes: Sequence[NodeId], *, prefer_float: bool
) -> NodeId:
    if not nodes:
        return arena.const(0.0 if prefer_float else 0)
    if len(nodes) == 1:
        return nodes[0]
    return arena.add(*nodes)


def _node_depends_on(arena: TermArena, nid: NodeId, target: NodeId) -> bool:
    if nid == target:
        return True
    return target in arena.live_nodes(nid)


def _generate_polynomial_candidates(
    arena: TermArena, root_id: NodeId, *, fma_supported: bool
) -> list[_RawCandidate]:
    """Detect univariate polynomial structure and emit Horner / Estrin / FMA forms."""
    summands = _flatten_sum_terms(arena, root_id)
    if len(summands) < 2:
        return []

    prefer_float = _has_float_leaf(arena, root_id)

    # Expand every summand into (sign, factors).
    expanded: list[tuple[int, list[NodeId]]] = []
    candidate_indets: list[NodeId] = []
    seen_indets: set[NodeId] = set()

    for sign, term_id in summands:
        t_sign, factors = _extract_mul_factors(arena, term_id)
        total_sign = sign * t_sign
        expanded.append((total_sign, factors))
        counts: dict[NodeId, int] = {}
        for f in factors:
            if arena.op_tags[f] in (OpTag.VAR, OpTag.LOAD):
                counts[f] = counts.get(f, 0) + 1
        for f, cnt in counts.items():
            if cnt >= 2 and f not in seen_indets:
                seen_indets.add(f)
                candidate_indets.append(f)

    if not candidate_indets:
        return []

    results: list[_RawCandidate] = []
    for indet in candidate_indets:
        coeffs_by_deg: dict[int, list[NodeId]] = {}
        valid_poly = True
        for sign, factors in expanded:
            deg = 0
            rest: list[NodeId] = []
            for f in factors:
                if f == indet:
                    deg += 1
                else:
                    if _node_depends_on(arena, f, indet):
                        valid_poly = False
                        break
                    rest.append(f)
            if not valid_poly:
                break
            coeff_node = _product_of_factors(
                arena, sign, rest, prefer_float=prefer_float
            )
            coeffs_by_deg.setdefault(deg, []).append(coeff_node)

        if not valid_poly:
            continue
        max_deg = max(coeffs_by_deg, default=0)
        if max_deg < 2:
            continue

        coeffs: list[NodeId | None] = []
        for d in range(max_deg + 1):
            terms = coeffs_by_deg.get(d, [])
            if not terms:
                coeffs.append(None)
            else:
                c_node = _sum_nodes(arena, terms, prefer_float=prefer_float)
                coeffs.append(None if _is_zero_node(arena, c_node) else c_node)

        # 1. Horner form: ((c_n * x + c_{n-1}) * x + ...) * x + c_0
        horner_acc = coeffs[max_deg]
        assert horner_acc is not None
        for d in range(max_deg - 1, -1, -1):
            prod = arena.mul(horner_acc, indet)
            c_d = coeffs[d]
            horner_acc = prod if c_d is None else arena.add(prod, c_d)
        results.append(
            _RawCandidate(horner_acc, "horner", _STRATEGY_LEMMAS["horner"])
        )

        # 2. Commuted Horner (exercises O(1) TermArena hash-consing deduplication).
        comm_acc = coeffs[max_deg]
        assert comm_acc is not None
        for d in range(max_deg - 1, -1, -1):
            prod = arena.mul(indet, comm_acc)
            c_d = coeffs[d]
            comm_acc = prod if c_d is None else arena.add(c_d, prod)
        results.append(
            _RawCandidate(
                comm_acc, "horner_commuted", _STRATEGY_LEMMAS["horner_commuted"]
            )
        )

        # 3. Horner + FMA form: fma(fma(fma(c_3, x, c_2), x, c_1), x, c_0)
        if fma_supported:
            fma_acc = coeffs[max_deg]
            assert fma_acc is not None
            for d in range(max_deg - 1, -1, -1):
                c_d = coeffs[d]
                if c_d is None:
                    fma_acc = arena.mul(fma_acc, indet)
                else:
                    fma_acc = _make_fma(
                        arena, fma_acc, indet, c_d, prefer_float=prefer_float
                    )
            results.append(
                _RawCandidate(fma_acc, "horner_fma", _STRATEGY_LEMMAS["horner_fma"])
            )

        # 4. Estrin's method (low critical-path depth tree).
        if max_deg >= 3:
            estrin_plain = _build_estrin(
                arena, coeffs, indet, use_fma=False, prefer_float=prefer_float
            )
            results.append(
                _RawCandidate(estrin_plain, "estrin", _STRATEGY_LEMMAS["estrin"])
            )
            if fma_supported:
                estrin_fma = _build_estrin(
                    arena, coeffs, indet, use_fma=True, prefer_float=prefer_float
                )
                results.append(
                    _RawCandidate(
                        estrin_fma, "estrin_fma", _STRATEGY_LEMMAS["estrin_fma"]
                    )
                )

    return results


def _build_estrin(
    arena: TermArena,
    coeffs: Sequence[NodeId | None],
    indet: NodeId,
    *,
    use_fma: bool,
    prefer_float: bool,
) -> NodeId:
    """Build Estrin's tree-structured polynomial evaluation in ``arena``."""
    level: list[NodeId | None] = list(coeffs)
    power = indet

    while len(level) > 1:
        next_level: list[NodeId | None] = []
        for j in range(0, len(level), 2):
            lo = level[j]
            hi = level[j + 1] if j + 1 < len(level) else None
            if lo is None and hi is None:
                next_level.append(None)
            elif hi is None:
                next_level.append(lo)
            elif lo is None:
                next_level.append(arena.mul(hi, power))
            elif use_fma:
                next_level.append(
                    _make_fma(arena, hi, power, lo, prefer_float=prefer_float)
                )
            else:
                next_level.append(arena.add(arena.mul(hi, power), lo))
        level = next_level
        if len(level) > 1:
            power = arena.mul(power, power)

    out = level[0]
    if out is None:
        return arena.const(0.0 if prefer_float else 0)
    return out


def _generate_factored_candidates(
    arena: TermArena, root_id: NodeId, *, fma_supported: bool
) -> list[_RawCandidate]:
    """Factor common multiplicative factors and rational scales in sums."""
    summands = _flatten_sum_terms(arena, root_id)
    if len(summands) < 2:
        return []

    prefer_float = _has_float_leaf(arena, root_id)
    parsed: list[tuple[int, list[NodeId]]] = []
    for sign, term_id in summands:
        t_sign, factors = _extract_mul_factors(arena, term_id)
        parsed.append((sign * t_sign, factors))

    results: list[_RawCandidate] = []

    # 1. Greedy common-factor extraction across summands.
    factor_freq: dict[NodeId, int] = {}
    for _, factors in parsed:
        for f in set(factors):
            if not _is_one_node(arena, f):
                factor_freq[f] = factor_freq.get(f, 0) + 1

    common_factors = [f for f, cnt in factor_freq.items() if cnt >= 2]
    # Order by frequency descending, then NodeId for determinism.
    common_factors.sort(key=lambda f: (-factor_freq[f], f))

    for factor in common_factors[:4]:
        grouped_terms: list[NodeId] = []
        remainder_terms: list[NodeId] = []
        for sign, factors in parsed:
            if factor in factors:
                rest = list(factors)
                rest.remove(factor)
                grouped_terms.append(
                    _product_of_factors(arena, sign, rest, prefer_float=prefer_float)
                )
            else:
                remainder_terms.append(
                    _product_of_factors(arena, sign, factors, prefer_float=prefer_float)
                )
        grouped_sum = _sum_nodes(arena, grouped_terms, prefer_float=prefer_float)
        factored_part = arena.mul(factor, grouped_sum)
        factored_node = (
            factored_part
            if not remainder_terms
            else arena.add(factored_part, *remainder_terms)
        )
        results.append(
            _RawCandidate(
                factored_node, "factor_common", _STRATEGY_LEMMAS["factor_common"]
            )
        )
        # Commuted form to exercise TermArena O(1) hash-consing dedup.
        comm_part = arena.mul(grouped_sum, factor)
        comm_node = (
            comm_part
            if not remainder_terms
            else arena.add(*remainder_terms, comm_part)
        )
        results.append(
            _RawCandidate(
                comm_node,
                "factor_common_commuted",
                _STRATEGY_LEMMAS["factor_common_commuted"],
            )
        )

        # FMA version of factored expression: fma(factor, grouped_sum, rest).
        if fma_supported and remainder_terms:
            rest_sum = _sum_nodes(arena, remainder_terms, prefer_float=prefer_float)
            fma_node = _make_fma(
                arena, factor, grouped_sum, rest_sum, prefer_float=prefer_float
            )
            results.append(
                _RawCandidate(fma_node, "factor_fma", _STRATEGY_LEMMAS["factor_fma"])
            )

    # 2. Common rational scale factoring (e.g. 0.25*a + 0.5*b + 0.25*c -> 0.25*(...))
    #    and 0.25*(a + b + b + c) when all ratios are small exact integers.
    const_terms: list[tuple[float, list[NodeId]]] = []
    all_have_const = True
    for sign, factors in parsed:
        c_val = float(sign)
        sym_factors: list[NodeId] = []
        found_const = False
        for f in factors:
            cv = _const_value(arena, f)
            if cv is not None:
                c_val *= float(cv)
                found_const = True
            else:
                sym_factors.append(f)
        if not found_const or not sym_factors or c_val == 0.0:
            all_have_const = False
            break
        const_terms.append((c_val, sym_factors))

    if all_have_const and len(const_terms) >= 2:
        min_abs = min(abs(c) for c, _ in const_terms)
        if min_abs > 0.0 and math.isfinite(min_abs):
            ratios: list[int] = []
            exact_small = True
            for c, _ in const_terms:
                q = c / min_abs
                rq = round(q)
                if rq == 0 or abs(rq) > 8 or abs(q - rq) > 1e-12:
                    exact_small = False
                    break
                ratios.append(int(rq))

            if exact_small and any(abs(r) > 1 for r in ratios) and any(
                abs(r) == 1 for r in ratios
            ):
                scale_node = arena.const(min_abs)
                inner_mul_terms: list[NodeId] = []
                inner_add_terms: list[NodeId] = []
                sym_lists = [s for _, s in const_terms]
                for r, sym_factors in zip(ratios, sym_lists, strict=True):
                    base_sym = _product_of_factors(
                        arena, 1, sym_factors, prefer_float=prefer_float
                    )
                    if r == 1:
                        inner_mul_terms.append(base_sym)
                        inner_add_terms.append(base_sym)
                    elif r == -1:
                        neg_s = arena.neg(base_sym)
                        inner_mul_terms.append(neg_s)
                        inner_add_terms.append(neg_s)
                    else:
                        r_const = arena.const(float(r) if prefer_float else r)
                        inner_mul_terms.append(arena.mul(r_const, base_sym))
                        if abs(r) == 2:
                            unit = base_sym if r > 0 else arena.neg(base_sym)
                            inner_add_terms.append(unit)
                            inner_add_terms.append(unit)
                        else:
                            inner_add_terms.append(arena.mul(r_const, base_sym))

                scaled_mul = arena.mul(
                    scale_node,
                    _sum_nodes(arena, inner_mul_terms, prefer_float=prefer_float),
                )
                results.append(
                    _RawCandidate(
                        scaled_mul, "factor_scale", _STRATEGY_LEMMAS["factor_scale"]
                    )
                )

                if len(inner_add_terms) > len(inner_mul_terms):
                    scaled_add = arena.mul(
                        scale_node,
                        _sum_nodes(arena, inner_add_terms, prefer_float=prefer_float),
                    )
                    results.append(
                        _RawCandidate(
                            scaled_add,
                            "factor_scale_add",
                            _STRATEGY_LEMMAS["factor_scale_add"],
                        )
                    )

    return results


def _contract_fma_in_arena(arena: TermArena, root_id: NodeId) -> NodeId:
    """Greedily contract ``add(mul(a, b), c)`` into ``call('fma', a, b, c)``."""
    prefer_float = _has_float_leaf(arena, root_id)
    memo: dict[NodeId, NodeId] = {}
    op_tags = arena.op_tags
    children = arena.children
    literals = arena.literals

    for nid in arena.topological_order(root_id):
        op = op_tags[nid]
        kids = tuple(memo[c] for c in children[nid])
        lit = literals[nid]

        if op is OpTag.ADD and len(kids) >= 2:
            mul_terms: list[NodeId] = []
            other_terms: list[NodeId] = []
            for k in kids:
                if op_tags[k] is OpTag.MUL:
                    mul_terms.append(k)
                else:
                    other_terms.append(k)

            if mul_terms and (other_terms or len(mul_terms) >= 2):
                # Start accumulator from non-mul terms (or last mul term).
                if other_terms:
                    acc = _sum_nodes(arena, other_terms, prefer_float=prefer_float)
                    to_fuse = mul_terms
                else:
                    acc = mul_terms[0]
                    to_fuse = mul_terms[1:]

                for m_id in to_fuse:
                    m_kids = arena.children[m_id]
                    if len(m_kids) == 2:
                        a_n, b_n = m_kids
                    else:
                        a_n = arena.mul(*m_kids[:-1])
                        b_n = m_kids[-1]
                    acc = _make_fma(arena, a_n, b_n, acc, prefer_float=prefer_float)
                memo[nid] = acc
                continue

        if kids == children[nid]:
            memo[nid] = nid
        else:
            memo[nid] = _rebuild_node(arena, op, kids, lit)

    return memo[root_id]
