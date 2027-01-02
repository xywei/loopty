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

    if new := _does_something_new(arena, baseline.arena_root_id, winner.arena_root_id):
        return proof, FallbackProofVerification(
            verified=False,
            status="declined",
            oracle="arena-atoms",
            steps_checked=1,
            lemmas_used=lemmas,
            detail=f"the candidate {new}, which the baseline does not",
        )

    # lanky's PolynomialOracle decides ring identities over the atoms.
    poly_ver = _verify_pair_with_polynomial_oracle(
        arena, baseline.arena_root_id, winner.arena_root_id, lemmas
    )
    if poly_ver is not None:
        return proof, poly_ver

    # Exact evaluation at a few points can refute an identity, never prove it.
    agreed, detail = _verify_pair_exact_rational(
        arena, baseline.arena_root_id, winner.arena_root_id
    )
    ver = FallbackProofVerification(
        verified=False,
        status="tested" if agreed else "refuted",
        oracle="arena-exact-rational",
        steps_checked=1,
        lemmas_used=lemmas,
        detail=detail or "agrees at a few points, which is no proof",
    )
    return proof, ver


#: The constant exponents the polynomial check expands.
_LARGEST_EXPONENT = 16


def _small_power(arena: TermArena, nid: NodeId) -> bool:
    exponent = arena.children[nid][1]
    value = arena.literals[exponent]
    return (
        arena.op_tags[exponent] is OpTag.CONST
        and type(value) is int
        and 0 <= value <= _LARGEST_EXPONENT
    )


def _finite_constant(arena: TermArena, nid: NodeId) -> bool:
    value = arena.literals[nid]
    return (
        arena.op_tags[nid] is OpTag.CONST
        and isinstance(value, int | float | Fraction)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _arena_to_abstract_lanky_term(
    arena: TermArena,
    root_id: NodeId,
    atoms: dict[tuple[str, NodeId], str],
) -> tuple[Any, set[tuple[str, NodeId]]]:
    """Convert an arena DAG to a polynomial in ``lanky.terms`` over opaque atoms.

    A variable, a read, a call and every other operation that is not ring
    arithmetic is an atom, named by its node, and so is the inverse of a divisor
    that is not a constant. What is inside an atom is not looked at: one node is
    one expression. Returns the atoms met as well.
    """
    import lanky.terms as lt

    memo: dict[NodeId, Any] = {}
    met: set[tuple[str, NodeId]] = set()

    def atom(kind: str, nid: NodeId) -> Any:
        key = (kind, nid)
        met.add(key)
        return lt.Var(atoms.setdefault(key, f"__rsi_atom_{len(atoms)}"))

    def operands(nid: NodeId) -> tuple[NodeId, ...]:
        """The children that the polynomial is built from."""
        op, kids = arena.op_tags[nid], arena.children[nid]
        if op in (OpTag.ADD, OpTag.SUB, OpTag.MUL, OpTag.NEG):
            return kids
        if op is OpTag.CALL and arena.literals[nid] == "fma" and len(kids) == 3:
            return kids
        if op is OpTag.DIV or (op is OpTag.POW and _small_power(arena, nid)):
            return kids[:1]
        return ()

    def made(nid: NodeId) -> Any:
        op, kids = arena.op_tags[nid], arena.children[nid]
        if _finite_constant(arena, nid):
            return Fraction(arena.literals[nid])
        of = [memo[kid] for kid in operands(nid)]
        if not of:
            return atom("value", nid)
        if op is OpTag.ADD:
            return lt.Add(tuple(of))
        if op is OpTag.SUB:
            return lt.Add((of[0], lt.Product((-1, of[1]))))
        if op is OpTag.MUL:
            return lt.Product(tuple(of))
        if op is OpTag.NEG:
            return lt.Product((-1, of[0]))
        if op is OpTag.POW:
            return lt.Power(of[0], arena.literals[kids[1]])
        if op is OpTag.DIV:
            divisor = arena.literals[kids[1]]
            if _finite_constant(arena, kids[1]) and divisor != 0:
                return lt.Product((of[0], 1 / Fraction(divisor)))
            return lt.Product((of[0], atom("inverse", kids[1])))
        return lt.Add((lt.Product((of[0], of[1])), of[2]))  # fma

    pending = [root_id]
    while pending:
        nid = pending[-1]
        left = [kid for kid in operands(nid) if kid not in memo]
        if left:
            pending.extend(left)
            continue
        pending.pop()
        if nid not in memo:
            memo[nid] = made(nid)
    return memo[root_id], met


def _does_something_new(
    arena: TermArena, baseline_id: NodeId, candidate_id: NodeId
) -> str:
    """What ``candidate_id`` evaluates that ``baseline_id`` does not, or nothing.

    ``x[i+9] - x[i+9]`` is zero over the reals, and still reads ``x[i+9]``. Only
    the baseline's accesses, calls and divisors were checked, so a candidate has
    to do with those.
    """
    atoms: dict[tuple[str, NodeId], str] = {}
    _term, had = _arena_to_abstract_lanky_term(arena, baseline_id, atoms)
    _term, has = _arena_to_abstract_lanky_term(arena, candidate_id, atoms)
    for kind, nid in sorted(has - had):
        text = str(arena.to_expr(nid, dialect="lanky"))
        return f"divides by {text}" if kind == "inverse" else f"evaluates {text}"
    return ""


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

    atoms: dict[tuple[str, NodeId], str] = {}
    lhs_t, _met = _arena_to_abstract_lanky_term(arena, lhs_id, atoms)
    rhs_t, _met = _arena_to_abstract_lanky_term(arena, rhs_id, atoms)

    names = sorted(atoms.values())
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
