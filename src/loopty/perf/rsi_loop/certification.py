# SPDX-License-Identifier: MIT
"""Tier 3 equivalence proof construction and exact algebraic verification."""

from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from loopty.ir.arena import (
    NodeId,
    OpTag,
    TermArena,
)

from .candidates import _STRATEGY_LEMMAS
from .egraph import (
    _arena_to_egraph_expr,
    _build_egraph_rules,
    _EGraphSession,
)
from .models import (
    FallbackEquivalenceProof,
    FallbackProofStep,
    FallbackProofVerification,
    RSICandidate,
    RSICostModel,
    _effective_load_lanky_egraph,
)

# ---------------------------------------------------------------------------
# Tier 3 Proof Construction & Verification (lanky.egraph + Fallback)
# ---------------------------------------------------------------------------


def _certify_with_egraph(
    arena: TermArena,
    baseline: RSICandidate,
    winner: RSICandidate,
    session: _EGraphSession | None,
    *,
    cost_model: RSICostModel,
    max_iters: int,
    max_nodes: int,
) -> tuple[Any, Any] | None:
    """Build and verify a ``lanky.egraph.EquivalenceProof`` when available."""
    eg_mod = _effective_load_lanky_egraph()
    if eg_mod is None:
        return None

    load_to_var = dict(session.load_to_var) if session is not None else {}
    var_to_load = dict(session.var_to_load) if session is not None else {}

    try:
        src_expr = _arena_to_egraph_expr(
            arena, baseline.arena_root_id, eg_mod, load_to_var, var_to_load
        )
        dst_expr = _arena_to_egraph_expr(
            arena, winner.arena_root_id, eg_mod, load_to_var, var_to_load
        )
    except TypeError:
        return None

    # Reflexive case (winner == baseline).
    if src_expr == dst_expr:
        proof = eg_mod.EquivalenceProof(
            source=src_expr,
            target=dst_expr,
            steps=(),
            lemmas_used=frozenset(),
        )
        ver = eg_mod.verify_proof_with_lanky(proof, check_each_step=True)
        return proof, ver

    rules = (
        session.rules
        if session is not None
        else _build_egraph_rules(eg_mod, include_fma=True)
    )

    eg = session.egraph if session is not None else None
    if eg is not None and eg.equivalent(src_expr, dst_expr):
        proof = eg.explain(src_expr, dst_expr)
        ver = eg_mod.verify_proof_with_lanky(proof, check_each_step=True)
        return proof, ver

    # Saturate a fresh E-graph containing BOTH source and target with per-iteration
    # early stop so meet-in-the-middle finds a minimal proof in milliseconds.
    staged_rule_sets = (
        _build_egraph_rules(eg_mod, include_fma=True, include_distrib=True),
        tuple(
            {
                r.name: r
                for r in (
                    *eg_mod.HORNER_RULES,
                    *eg_mod.FMA_RULES,
                    *eg_mod.RING_RULES,
                )
            }.values()
        ),
    )
    iter_budget = max(max_iters, 12)
    node_budget = max(max_nodes, 4000)

    for stage_rules in staged_rule_sets:
        fresh_eg = eg_mod.EGraph()
        src_cid = fresh_eg.add_expr(src_expr)
        dst_cid = fresh_eg.add_expr(dst_expr)
        for _ in range(iter_budget):
            if fresh_eg.find(src_cid) == fresh_eg.find(dst_cid):
                break
            stats = fresh_eg.saturate(
                stage_rules, max_iters=1, max_nodes=node_budget
            )
            if fresh_eg.find(src_cid) == fresh_eg.find(dst_cid):
                break
            if stats.saturated or stats.stop_reason == "node_limit":
                break
        if fresh_eg.find(src_cid) == fresh_eg.find(dst_cid):
            proof = fresh_eg.explain(src_expr, dst_expr)
            ver = eg_mod.verify_proof_with_lanky(proof, check_each_step=True)
            return proof, ver

    _ = rules, cost_model
    return None


def _certify_with_fallback(
    arena: TermArena,
    baseline: RSICandidate,
    winner: RSICandidate,
) -> tuple[FallbackEquivalenceProof, FallbackProofVerification]:
    """Build and verify a lightweight fallback proof when ``lanky.egraph`` is absent."""
    src_str = arena.dump(baseline.arena_root_id).splitlines()[-1]
    dst_str = arena.dump(winner.arena_root_id).splitlines()[-1]
    lemmas = frozenset(_STRATEGY_LEMMAS.get(winner.strategy, ("ring.equiv",)))

    if baseline.arena_root_id == winner.arena_root_id:
        proof = FallbackEquivalenceProof(
            source=src_str,
            target=dst_str,
            steps=(),
            lemmas_used=frozenset(),
        )
        ver = FallbackProofVerification(
            verified=True,
            status="reflexive",
            oracle="arena-identity",
            steps_checked=0,
            lemmas_used=frozenset(),
        )
        return proof, ver

    step = FallbackProofStep(
        before=src_str,
        after=dst_str,
        rule_name=winner.strategy or "rewrite",
        lemma_ref=next(iter(sorted(lemmas)), "ring.equiv"),
    )
    proof = FallbackEquivalenceProof(
        source=src_str,
        target=dst_str,
        steps=(step,),
        lemmas_used=lemmas,
    )

    # First try exact lanky PolynomialOracle (available on lanky 0.12.1+) by
    # abstracting pure LOADs to fresh Real vars and expanding fma(a,b,c) -> a*b+c.
    poly_ver = _verify_pair_with_polynomial_oracle(
        arena, baseline.arena_root_id, winner.arena_root_id, lemmas
    )
    if poly_ver is not None:
        return proof, poly_ver

    # Exact rational multi-point evaluation fallback in TermArena.
    verified, detail = _verify_pair_exact_rational(
        arena, baseline.arena_root_id, winner.arena_root_id
    )
    ver = FallbackProofVerification(
        verified=verified,
        status="decided" if verified else "refuted",
        oracle="arena-exact-rational",
        steps_checked=1,
        lemmas_used=lemmas,
        detail=detail,
    )
    return proof, ver


def _arena_to_abstract_lanky_term(
    arena: TermArena,
    root_id: NodeId,
    load_to_var: dict[NodeId, str],
) -> tuple[Any, set[str]]:
    """Convert an arena DAG to ``lanky.terms`` with LOADs abstracted and FMA lowered."""
    import lanky.terms as lt

    memo: dict[NodeId, Any] = {}
    free_names: set[str] = set()
    op_tags = arena.op_tags
    children = arena.children
    literals = arena.literals

    for nid in arena.topological_order(root_id):
        op = op_tags[nid]
        kids = tuple(memo[c] for c in children[nid])
        lit = literals[nid]

        if op is OpTag.CONST:
            if isinstance(lit, float) and math.isfinite(lit):
                memo[nid] = Fraction(lit)
            else:
                memo[nid] = lit
        elif op is OpTag.VAR:
            name = str(lit)
            free_names.add(name)
            memo[nid] = lt.Var(name)
        elif op is OpTag.LOAD:
            vname = load_to_var.get(nid)
            if vname is None:
                vname = f"__rsi_load_{len(load_to_var)}"
                load_to_var[nid] = vname
            free_names.add(vname)
            memo[nid] = lt.Var(vname)
        elif op is OpTag.ADD:
            memo[nid] = lt.Add(kids)
        elif op is OpTag.SUB:
            memo[nid] = lt.Add((kids[0], lt.Product((-1, kids[1]))))
        elif op is OpTag.MUL:
            memo[nid] = lt.Product(kids)
        elif op is OpTag.NEG:
            memo[nid] = lt.Product((-1, kids[0]))
        elif op is OpTag.POW:
            memo[nid] = lt.Power(kids[0], kids[1])
        elif op is OpTag.DIV:
            memo[nid] = lt.Quotient(kids[0], kids[1])
        elif op is OpTag.CALL and lit == "fma" and len(kids) == 3:
            memo[nid] = lt.Add((lt.Product((kids[0], kids[1])), kids[2]))
        else:
            raise TypeError(f"Non-polynomial op {op.name}")

    return memo[root_id], free_names


def _verify_pair_with_polynomial_oracle(
    arena: TermArena,
    lhs_id: NodeId,
    rhs_id: NodeId,
    lemmas: frozenset[str],
) -> FallbackProofVerification | None:
    try:
        from lanky.ledger import Fact, Status
        from lanky.oracles.polynomials import PolynomialOracle
        from lanky.prelude import Real
        from lanky.terms import Comparison, Forall, Var, render
    except ImportError:
        return None

    load_to_var: dict[NodeId, str] = {}
    try:
        lhs_t, lhs_vars = _arena_to_abstract_lanky_term(arena, lhs_id, load_to_var)
        rhs_t, rhs_vars = _arena_to_abstract_lanky_term(arena, rhs_id, load_to_var)
    except TypeError:
        return None

    names = sorted(lhs_vars | rhs_vars)
    eq_term = Comparison(lhs_t, "==", rhs_t)
    binders = tuple((Var(name), Real) for name in names)
    goal = Forall(binders, eq_term) if binders else eq_term
    fact = Fact(
        id="claim:rsi:fallback_equiv",
        kind="claim",
        statement=render(goal),
        term=goal,
        owner="rsi_loop",
    )
    oracle = PolynomialOracle()
    if not oracle.can_establish(fact):
        return None
    verdict = oracle.establish(fact)
    if verdict is None:
        return None
    ok = verdict.status is Status.DECIDED
    return FallbackProofVerification(
        verified=ok,
        status="decided" if ok else str(verdict.status.value),
        oracle=f"lanky.{oracle.name}",
        steps_checked=1,
        lemmas_used=lemmas,
        detail="" if ok else str(verdict.provenance.get("declined", "")),
    )


def _eval_arena_exact_rational(
    arena: TermArena,
    root_id: NodeId,
    env: Mapping[str, Fraction],
    load_vals: Mapping[NodeId, Fraction],
) -> Fraction:
    vals: dict[NodeId, Fraction] = {}
    op_tags = arena.op_tags
    children = arena.children
    literals = arena.literals

    for nid in arena.topological_order(root_id):
        op = op_tags[nid]
        kids = children[nid]
        lit = literals[nid]

        if op is OpTag.CONST:
            if isinstance(lit, bool):
                vals[nid] = Fraction(int(lit))
            elif isinstance(lit, int):
                vals[nid] = Fraction(lit)
            else:
                vals[nid] = Fraction(float(lit))
        elif op is OpTag.VAR:
            vals[nid] = env[str(lit)]
        elif op is OpTag.LOAD:
            vals[nid] = load_vals[nid]
        elif op is OpTag.ADD:
            acc = vals[kids[0]]
            for c in kids[1:]:
                acc = acc + vals[c]
            vals[nid] = acc
        elif op is OpTag.SUB:
            vals[nid] = vals[kids[0]] - vals[kids[1]]
        elif op is OpTag.MUL:
            acc = vals[kids[0]]
            for c in kids[1:]:
                acc = acc * vals[c]
            vals[nid] = acc
        elif op is OpTag.NEG:
            vals[nid] = -vals[kids[0]]
        elif op is OpTag.DIV:
            vals[nid] = vals[kids[0]] / vals[kids[1]]
        elif op is OpTag.POW:
            exp = vals[kids[1]]
            if exp.denominator != 1:
                raise TypeError("non-integer exponent")
            vals[nid] = vals[kids[0]] ** int(exp.numerator)
        elif op is OpTag.CALL and lit == "fma" and len(kids) == 3:
            vals[nid] = vals[kids[0]] * vals[kids[1]] + vals[kids[2]]
        else:
            raise TypeError(f"unsupported op {op.name} for exact rational eval")

    return vals[root_id]


def _verify_pair_exact_rational(
    arena: TermArena,
    lhs_id: NodeId,
    rhs_id: NodeId,
    *,
    trials: int = 8,
) -> tuple[bool, str]:
    """Check exact rational equivalence on independent prime-ratio test points."""
    live = arena.live_nodes([lhs_id, rhs_id])
    var_names = sorted(
        {str(arena.literals[n]) for n in live if arena.op_tags[n] is OpTag.VAR}
    )
    load_ids = sorted(n for n in live if arena.op_tags[n] is OpTag.LOAD)

    primes = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59)
    try:
        for t in range(trials):
            env = {
                name: Fraction(primes[(t + idx) % len(primes)] + 2 * t, 7 + idx)
                for idx, name in enumerate(var_names)
            }
            lvals = {
                lid: Fraction(primes[(t + idx + 5) % len(primes)] - 3 * t, 11 + idx)
                for idx, lid in enumerate(load_ids)
            }
            lv = _eval_arena_exact_rational(arena, lhs_id, env, lvals)
            rv = _eval_arena_exact_rational(arena, rhs_id, env, lvals)
            if lv != rv:
                return False, f"mismatch at trial {t}: {lv} != {rv}"
    except Exception as exc:
        return False, f"exact rational check declined: {exc}"
    return True, ""
