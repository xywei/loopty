# SPDX-License-Identifier: MIT
"""Default algebraic rules, ``lanky.egraph`` verification, and polynomial fallback."""

from __future__ import annotations

import math
import time
from collections.abc import (
    Iterable,
    Sequence,
)
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from .bridge import _egraph_expr_to_dialect
from .cost import HardwareExprCost
from .fallback import (
    FallbackEquivalenceProof,
    FallbackExpr,
    FallbackProofStep,
    FallbackSaturationStats,
    FallbackVerificationResult,
    _get_lanky_egraph,
)


def _build_estrin_rules(eg_mod: Any) -> tuple[Any, ...]:
    """Verified Estrin low-depth polynomial factoring rules for cubic polynomials."""
    a, b, c, d, x = (
        eg_mod.PatVar("a"),
        eg_mod.PatVar("b"),
        eg_mod.PatVar("c"),
        eg_mod.PatVar("d"),
        eg_mod.PatVar("x"),
    )
    return (
        eg_mod.RewriteRule(
            "estrin_cubic",
            ((a * x + b) * x + c) * x + d,
            (a * x + b) * (x * x) + (c * x + d),
            lemma_ref="poly.estrin_cubic",
            bidirectional=True,
        ),
        eg_mod.RewriteRule(
            "estrin_pow3_pair",
            a * ((x * x) * x) + b * (x * x),
            (a * x + b) * (x * x),
            lemma_ref="poly.estrin_pair",
        ),
    )


def _safe_ring_cancel_rules(eg_mod: Any) -> tuple[Any, ...]:
    """Non-explosive subset of ``RING_RULES`` for additive/multiplicative cleanup."""
    keep = frozenset(
        {
            "add_zero_left",
            "mul_one_left",
            "mul_zero_left",
            "sub_self",
            "sub_zero",
            "neg_neg",
            "add_neg_self",
            "neg_one_mul",
        }
    )
    return tuple(r for r in eg_mod.RING_RULES if r.name in keep)


def default_rules(
    *,
    include_ring: bool = False,
    include_horner: bool = True,
    include_fma: bool = True,
    include_estrin: bool = True,
    extra_rules: Iterable[Any] = (),
) -> tuple[Any, ...]:
    """Assemble verified ``lanky.egraph.RewriteRule`` packs."""
    eg_mod = _get_lanky_egraph()
    if eg_mod is None:
        return tuple(extra_rules)

    combined: list[Any] = []
    if include_horner:
        combined.extend(eg_mod.HORNER_RULES)
    if include_ring:
        combined.extend(eg_mod.RING_RULES)
    else:
        combined.extend(_safe_ring_cancel_rules(eg_mod))
    if include_estrin:
        combined.extend(_build_estrin_rules(eg_mod))
    if include_fma:
        combined.extend(eg_mod.FMA_RULES)
    combined.extend(extra_rules)

    # Deduplicate by rule name preserving order.
    deduped: list[Any] = []
    seen: set[str] = set()
    for rule in combined:
        if rule.name not in seen:
            seen.add(rule.name)
            deduped.append(rule)
    return tuple(deduped)


def _resolve_rules(
    rules: Any,
    cost_model: Any,
    orig_expr: Any,
    extra_rules: Iterable[Any],
) -> tuple[Any, ...]:
    eg_mod = _get_lanky_egraph()
    if eg_mod is None:
        return tuple(extra_rules)

    if rules is None:
        want_fma = True
        if isinstance(cost_model, HardwareExprCost):
            want_fma = cost_model.fma_beneficial or (
                orig_expr.op_counts().get("fma", 0) > 0
            )
        return default_rules(
            include_ring=False,
            include_horner=True,
            include_fma=want_fma,
            include_estrin=True,
            extra_rules=extra_rules,
        )

    if isinstance(rules, str):
        preset = rules.lower()
        if preset == "default":
            return _resolve_rules(None, cost_model, orig_expr, extra_rules)
        if preset == "horner":
            return default_rules(
                include_ring=False,
                include_horner=True,
                include_fma=False,
                include_estrin=False,
                extra_rules=extra_rules,
            )
        if preset == "fma":
            return default_rules(
                include_ring=False,
                include_horner=True,
                include_fma=True,
                include_estrin=False,
                extra_rules=extra_rules,
            )
        if preset == "estrin":
            return default_rules(
                include_ring=False,
                include_horner=True,
                include_fma=True,
                include_estrin=True,
                extra_rules=extra_rules,
            )
        if preset == "ring":
            return default_rules(
                include_ring=True,
                include_horner=False,
                include_fma=False,
                include_estrin=False,
                extra_rules=extra_rules,
            )
        if preset == "all":
            return default_rules(
                include_ring=True,
                include_horner=True,
                include_fma=True,
                include_estrin=True,
                extra_rules=extra_rules,
            )
        raise ValueError(f"Unknown E-graph rule preset: {rules!r}")

    combined = [*rules, *extra_rules]
    deduped: list[Any] = []
    seen: set[str] = set()
    for rule in combined:
        if rule.name not in seen:
            seen.add(rule.name)
            deduped.append(rule)
    return tuple(deduped)


_POLY_CORE_OPS = frozenset(
    {"const", "bool", "var", "add", "sub", "mul", "neg", "pow", "fma"}
)


def _is_nonneg_int_const(expr: Any) -> bool:
    return expr.op == "const" and type(expr.value) is int and 0 <= expr.value <= 16


def _abstract_opaque_expr(
    expr: Any,
    atom_map: dict[Any, Any],
    used_names: set[str],
    expr_cls: Any,
) -> Any:
    """Alpha-abstract non-polynomial atoms (e.g. ``a[i]``, ``sin(x)``) to vars.

    Soundness: proving ``forall u_k, P(u_k) == Q(u_k)`` implies
    ``P(e_k) == Q(e_k)`` by universal instantiation.
    """
    op = expr.op
    if op in ("const", "bool", "var"):
        return expr
    if op == "pow":
        if len(expr.children) == 2 and _is_nonneg_int_const(expr.children[1]):
            base = _abstract_opaque_expr(
                expr.children[0], atom_map, used_names, expr_cls
            )
            return expr_cls("pow", (base, expr.children[1]), expr.value)
        # Non-polynomial power (symbolic or fractional exponent): treat as opaque atom.
        return _intern_opaque_atom(expr, atom_map, used_names, expr_cls)
    if op in _POLY_CORE_OPS:
        new_kids = tuple(
            _abstract_opaque_expr(c, atom_map, used_names, expr_cls)
            for c in expr.children
        )
        return expr_cls(op, new_kids, expr.value)
    return _intern_opaque_atom(expr, atom_map, used_names, expr_cls)


def _intern_opaque_atom(
    expr: Any,
    atom_map: dict[Any, Any],
    used_names: set[str],
    expr_cls: Any,
) -> Any:
    existing = atom_map.get(expr)
    if existing is not None:
        return existing
    idx = len(atom_map)
    while f"__egraph_atom_{idx}" in used_names:
        idx += 1
    name = f"__egraph_atom_{idx}"
    used_names.add(name)
    var_node = expr_cls("var", (), name)
    atom_map[expr] = var_node
    return var_node


def _verify_lanky_egraph_proof(eg_mod: Any, proof: Any, rules: Sequence[Any]) -> Any:
    """Verify ``proof`` via replay and ``verify_proof_with_lanky``."""
    if not eg_mod.replay_proof(proof, rules=rules):
        return eg_mod.ProofVerificationResult(
            verified=False,
            status="replay_failed",
            oracle="replay",
            steps_checked=0,
            lemmas_used=proof.lemmas_used,
            detail="proof step chain failed structural replay",
        )

    direct = eg_mod.verify_proof_with_lanky(proof, rules=rules)
    if direct.verified or direct.status != "declined":
        return direct

    # PolynomialOracle declined opaque atoms such as array subscripts `x[i]`.
    # Alpha-abstract structurally identical opaque atoms to fresh variables and
    # verify the universal polynomial identity (concrete replay already passed).
    used_names: set[str] = set(proof.source.free_vars() | proof.target.free_vars())
    for step in proof.steps:
        used_names.update(step.before.free_vars())
        used_names.update(step.after.free_vars())
    atom_map: dict[Any, Any] = {}

    abs_source = _abstract_opaque_expr(proof.source, atom_map, used_names, eg_mod.Expr)
    abs_target = _abstract_opaque_expr(proof.target, atom_map, used_names, eg_mod.Expr)
    abs_steps = tuple(
        eg_mod.ProofStep(
            before=_abstract_opaque_expr(s.before, atom_map, used_names, eg_mod.Expr),
            after=_abstract_opaque_expr(s.after, atom_map, used_names, eg_mod.Expr),
            rule_name=s.rule_name,
            lemma_ref=s.lemma_ref,
            direction=s.direction,
            path=s.path,
            substitution=MappingProxyType(
                {
                    k: _abstract_opaque_expr(v, atom_map, used_names, eg_mod.Expr)
                    for k, v in s.substitution.items()
                }
            ),
        )
        for s in proof.steps
    )
    abs_proof = eg_mod.EquivalenceProof(
        source=abs_source,
        target=abs_target,
        steps=abs_steps,
        lemmas_used=proof.lemmas_used,
    )
    abs_res = eg_mod.verify_proof_with_lanky(abs_proof, rules=None)
    if abs_res.verified:
        return eg_mod.ProofVerificationResult(
            verified=True,
            status=abs_res.status,
            oracle=f"{abs_res.oracle}+alpha_abstract",
            steps_checked=abs_res.steps_checked,
            lemmas_used=proof.lemmas_used,
            detail=(
                "verified via universal instantiation over "
                f"{len(atom_map)} opaque atom(s)"
            ),
        )
    return direct


_Monomial = tuple[tuple[str, int], ...]


_Poly = dict[_Monomial, Fraction]


def _poly_add(p: _Poly, q: _Poly, sign: int = 1) -> _Poly:
    out = dict(p)
    for mono, coeff in q.items():
        nv = out.get(mono, Fraction(0)) + sign * coeff
        if nv == 0:
            out.pop(mono, None)
        else:
            out[mono] = nv
    return out


def _poly_mul(p: _Poly, q: _Poly) -> _Poly:
    out: _Poly = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            counts: dict[str, int] = dict(m1)
            for v, e in m2:
                counts[v] = counts.get(v, 0) + e
            mono = tuple(sorted(counts.items()))
            nv = out.get(mono, Fraction(0)) + c1 * c2
            if nv == 0:
                out.pop(mono, None)
            else:
                out[mono] = nv
    return out


def _expr_to_exact_poly(expr: Any) -> _Poly | None:
    """Convert an alpha-abstracted polynomial ``Expr`` to exact rational normal form."""
    op = expr.op
    kids = expr.children
    val = expr.value
    if op == "const":
        if isinstance(val, bool) or not isinstance(val, int | float | Fraction):
            return None
        if isinstance(val, float) and not math.isfinite(val):
            return None
        frac = Fraction(val)
        return {(): frac} if frac != 0 else {}
    if op == "var":
        return {((str(val), 1),): Fraction(1)}
    if op == "neg":
        sub = _expr_to_exact_poly(kids[0])
        return None if sub is None else {m: -c for m, c in sub.items()}
    if op == "add":
        a, b = _expr_to_exact_poly(kids[0]), _expr_to_exact_poly(kids[1])
        return None if (a is None or b is None) else _poly_add(a, b, 1)
    if op == "sub":
        a, b = _expr_to_exact_poly(kids[0]), _expr_to_exact_poly(kids[1])
        return None if (a is None or b is None) else _poly_add(a, b, -1)
    if op == "mul":
        a, b = _expr_to_exact_poly(kids[0]), _expr_to_exact_poly(kids[1])
        return None if (a is None or b is None) else _poly_mul(a, b)
    if op == "fma":
        a = _expr_to_exact_poly(kids[0])
        b = _expr_to_exact_poly(kids[1])
        c = _expr_to_exact_poly(kids[2])
        if a is None or b is None or c is None:
            return None
        return _poly_add(_poly_mul(a, b), c, 1)
    if op == "pow" and len(kids) == 2 and _is_nonneg_int_const(kids[1]):
        base = _expr_to_exact_poly(kids[0])
        if base is None:
            return None
        exp = int(kids[1].value)
        acc: _Poly = {(): Fraction(1)}
        for _ in range(exp):
            acc = _poly_mul(acc, base)
        return acc
    return None


def _verify_fallback_proof(
    proof: FallbackEquivalenceProof,
) -> FallbackVerificationResult:
    """Verify fallback proof via replay and ``PolynomialOracle`` / exact algebra."""
    # 1. Step-chain structural replay.
    if not proof.steps:
        if proof.source != proof.target:
            return FallbackVerificationResult(
                verified=False,
                status="replay_failed",
                oracle="replay",
                steps_checked=0,
                lemmas_used=proof.lemmas_used,
                detail="empty step chain with distinct endpoints",
            )
        return FallbackVerificationResult(
            verified=True,
            status="decided",
            oracle="reflexivity",
            steps_checked=0,
            lemmas_used=frozenset(),
        )

    cur = proof.source
    for step in proof.steps:
        if step.before != cur or not step.lemma_ref:
            return FallbackVerificationResult(
                verified=False,
                status="replay_failed",
                oracle="replay",
                steps_checked=0,
                lemmas_used=proof.lemmas_used,
                detail="broken proof step chain",
            )
        cur = step.after
    if cur != proof.target:
        return FallbackVerificationResult(
            verified=False,
            status="replay_failed",
            oracle="replay",
            steps_checked=0,
            lemmas_used=proof.lemmas_used,
            detail="proof chain does not end at target",
        )

    # 2. Alpha-abstract opaque atoms so Subscript/Call expressions verify universally.
    used_names: set[str] = set(proof.source.free_vars() | proof.target.free_vars())
    atom_map: dict[Any, Any] = {}
    abs_src = _abstract_opaque_expr(proof.source, atom_map, used_names, FallbackExpr)
    abs_dst = _abstract_opaque_expr(proof.target, atom_map, used_names, FallbackExpr)

    # 3. Try lanky.oracles.polynomials.PolynomialOracle (present in lanky >= 0.12).
    try:
        from lanky.ledger import Fact, Status
        from lanky.oracles.polynomials import PolynomialOracle
        from lanky.prelude import Real
        from lanky.terms import Comparison, Forall, Var, render

        oracle = PolynomialOracle()
        lhs_t = _egraph_expr_to_dialect(abs_src, dialect="lanky", expand_fma=True)
        rhs_t = _egraph_expr_to_dialect(abs_dst, dialect="lanky", expand_fma=True)
        names = sorted(abs_src.free_vars() | abs_dst.free_vars())
        eq_term = Comparison(lhs_t, "==", rhs_t)
        binders = tuple((Var(name), Real) for name in names)
        goal = Forall(binders, eq_term) if binders else eq_term
        fact = Fact(
            id="claim:egraph:fallback_endpoint",
            kind="claim",
            statement=render(goal),
            term=goal,
            owner="egraph_opt",
        )
        if oracle.can_establish(fact):
            verdict = oracle.establish(fact)
            if verdict is not None and verdict.status in (
                Status.DECIDED,
                Status.PROVED,
                Status.CERTIFIED,
            ):
                oracle_name = (
                    f"{oracle.name}+alpha_abstract" if atom_map else oracle.name
                )
                return FallbackVerificationResult(
                    verified=True,
                    status=verdict.status.value,
                    oracle=oracle_name,
                    steps_checked=len(proof.steps),
                    lemmas_used=proof.lemmas_used,
                )
    except (ImportError, ModuleNotFoundError):
        pass

    # 4. Exact Fraction multivariate polynomial normalization fallback.
    p_src = _expr_to_exact_poly(abs_src)
    p_dst = _expr_to_exact_poly(abs_dst)
    if p_src is not None and p_dst is not None and p_src == p_dst:
        return FallbackVerificationResult(
            verified=True,
            status="decided",
            oracle="exact_poly_fraction",
            steps_checked=len(proof.steps),
            lemmas_used=proof.lemmas_used,
        )

    return FallbackVerificationResult(
        verified=False,
        status="declined",
        oracle="exact_poly_fraction",
        steps_checked=0,
        lemmas_used=proof.lemmas_used,
        detail="could not verify non-polynomial equivalence in fallback mode",
    )


def _flatten_assoc(expr: FallbackExpr, op: str) -> list[FallbackExpr]:
    if expr.op == op and len(expr.children) == 2:
        return _flatten_assoc(expr.children[0], op) + _flatten_assoc(
            expr.children[1], op
        )
    return [expr]


def _lower_small_pows(
    expr: FallbackExpr, steps: list[FallbackProofStep]
) -> FallbackExpr:
    """Lower small integer powers ``x**2``, ``x**3``, ``x**4`` to multiplications."""
    new_kids = tuple(_lower_small_pows(c, steps) for c in expr.children)
    cur = FallbackExpr(expr.op, new_kids, expr.value)
    if cur.op == "pow" and len(cur.children) == 2:
        base, exp = cur.children
        if exp.op == "const" and type(exp.value) is int:
            if exp.value == 0:
                nxt = FallbackExpr("const", (), 1)
                steps.append(FallbackProofStep(cur, nxt, "pow_zero", "poly.pow_zero"))
                return nxt
            if exp.value == 1:
                steps.append(FallbackProofStep(cur, base, "pow_one", "poly.pow_one"))
                return base
            if exp.value == 2:
                nxt = FallbackExpr("mul", (base, base))
                steps.append(FallbackProofStep(cur, nxt, "pow_two", "poly.pow_two"))
                return nxt
            if exp.value == 3:
                nxt = FallbackExpr("mul", (FallbackExpr("mul", (base, base)), base))
                steps.append(FallbackProofStep(cur, nxt, "pow_three", "poly.pow_three"))
                return nxt
            if exp.value == 4:
                sq = FallbackExpr("mul", (base, base))
                nxt = FallbackExpr("mul", (FallbackExpr("mul", (sq, base)), base))
                steps.append(FallbackProofStep(cur, nxt, "pow_four", "poly.pow_four"))
                return nxt
    return cur


def _split_term_by_var(
    term: FallbackExpr, var_expr: FallbackExpr
) -> tuple[int, FallbackExpr]:
    """Return ``(degree, coeff_expr)`` for ``term`` with respect to ``var_expr``."""
    factors = _flatten_assoc(term, "mul")
    deg = 0
    rest: list[FallbackExpr] = []
    for fac in factors:
        if fac == var_expr:
            deg += 1
        else:
            rest.append(fac)
    if not rest:
        coeff = FallbackExpr("const", (), 1)
    else:
        coeff = rest[0]
        for r in rest[1:]:
            coeff = FallbackExpr("mul", (coeff, r))
    return deg, coeff


def _sum_list(items: Sequence[FallbackExpr]) -> FallbackExpr:
    acc = items[0]
    for item in items[1:]:
        acc = FallbackExpr("add", (acc, item))
    return acc


def _balanced_add_tree(items: Sequence[FallbackExpr]) -> FallbackExpr:
    if len(items) == 1:
        return items[0]
    mid = len(items) // 2
    return FallbackExpr(
        "add",
        (_balanced_add_tree(items[:mid]), _balanced_add_tree(items[mid:])),
    )


def _apply_fma_bottom_up(expr: FallbackExpr) -> FallbackExpr:
    kids = tuple(_apply_fma_bottom_up(c) for c in expr.children)
    cur = FallbackExpr(expr.op, kids, expr.value)
    if cur.op == "add" and len(cur.children) == 2:
        lhs, rhs = cur.children
        if lhs.op == "mul" and len(lhs.children) == 2:
            return FallbackExpr("fma", (lhs.children[0], lhs.children[1], rhs))
        if rhs.op == "mul" and len(rhs.children) == 2:
            return FallbackExpr("fma", (rhs.children[0], rhs.children[1], lhs))
    return cur


def _expand_fma_bottom_up(expr: FallbackExpr) -> FallbackExpr:
    kids = tuple(_expand_fma_bottom_up(c) for c in expr.children)
    cur = FallbackExpr(expr.op, kids, expr.value)
    if cur.op == "fma" and len(cur.children) == 3:
        a, b, c = cur.children
        return FallbackExpr("add", (FallbackExpr("mul", (a, b)), c))
    return cur


def _candidate_polynomial_forms(
    base_expr: FallbackExpr,
) -> list[tuple[FallbackExpr, str, str]]:
    """Generate sound Horner, Estrin, and balanced-tree algebraic candidates."""
    out: list[tuple[FallbackExpr, str, str]] = []
    if base_expr.op != "add":
        return out

    terms = _flatten_assoc(base_expr, "add")
    if len(terms) >= 4:
        bal = _balanced_add_tree(terms)
        if bal != base_expr:
            out.append((bal, "add_assoc", "ring.add_assoc"))

    # Collect candidate polynomial variables (atoms appearing with power >= 2).
    candidate_vars: list[FallbackExpr] = []
    seen_vars: set[FallbackExpr] = set()
    for term in terms:
        factors = _flatten_assoc(term, "mul")
        counts: dict[FallbackExpr, int] = {}
        for fac in factors:
            if fac.op in ("var", "subscript"):
                counts[fac] = counts.get(fac, 0) + 1
        for fac, cnt in counts.items():
            if cnt >= 2 and fac not in seen_vars:
                seen_vars.add(fac)
                candidate_vars.append(fac)

    for x in candidate_vars:
        buckets: dict[int, list[FallbackExpr]] = {}
        max_deg = 0
        for term in terms:
            deg, coeff = _split_term_by_var(term, x)
            buckets.setdefault(deg, []).append(coeff)
            if deg > max_deg:
                max_deg = deg
        if max_deg < 2:
            continue

        coeffs = {d: _sum_list(cs) for d, cs in buckets.items()}

        # 1. Horner form: (...((c_d * x + c_{d-1}) * x + ...) * x + c_0)
        acc = coeffs[max_deg]
        for deg in range(max_deg - 1, -1, -1):
            acc = FallbackExpr("mul", (acc, x))
            if deg in coeffs:
                acc = FallbackExpr("add", (acc, coeffs[deg]))
        out.append((acc, "horner_factor_right", "poly.horner_step"))

        # 2. Cubic Estrin form: (c3 * x + c2) * (x * x) + (c1 * x + c0)
        if max_deg == 3 and all(d in coeffs for d in (0, 1, 2, 3)):
            hi = FallbackExpr("add", (FallbackExpr("mul", (coeffs[3], x)), coeffs[2]))
            lo = FallbackExpr("add", (FallbackExpr("mul", (coeffs[1], x)), coeffs[0]))
            x2 = FallbackExpr("mul", (x, x))
            estrin = FallbackExpr("add", (FallbackExpr("mul", (hi, x2)), lo))
            out.append((estrin, "estrin_cubic", "poly.estrin_cubic"))

    return out


def _optimize_fallback(
    orig_expr: FallbackExpr,
    cost_model: HardwareExprCost,
) -> tuple[FallbackExpr, float, FallbackEquivalenceProof, FallbackSaturationStats]:
    t0 = time.perf_counter()
    pow_steps: list[FallbackProofStep] = []
    lowered = _lower_small_pows(orig_expr, pow_steps)

    # Candidate list: (expr, steps_from_orig)
    candidates: list[tuple[FallbackExpr, list[FallbackProofStep]]] = [
        (orig_expr, []),
    ]
    if lowered != orig_expr:
        base_step = [
            FallbackProofStep(
                orig_expr,
                lowered,
                pow_steps[0].rule_name,
                pow_steps[0].lemma_ref,
            )
        ]
        candidates.append((lowered, base_step))
    else:
        base_step = []

    if orig_expr.op_counts().get("fma", 0) > 0:
        expanded = _expand_fma_bottom_up(orig_expr)
        if expanded != orig_expr:
            candidates.append(
                (
                    expanded,
                    [
                        FallbackProofStep(
                            orig_expr,
                            expanded,
                            "fma_group_left",
                            "ring.fma_group",
                            direction="backward",
                        )
                    ],
                )
            )

    for cand_expr, rule_name, lemma_ref in _candidate_polynomial_forms(lowered):
        steps_list = list(base_step)
        if cand_expr != lowered:
            steps_list.append(
                FallbackProofStep(lowered, cand_expr, rule_name, lemma_ref)
            )
        candidates.append((cand_expr, steps_list))

    # Add FMA-grouped variant of every candidate.
    fma_variants: list[tuple[FallbackExpr, list[FallbackProofStep]]] = []
    for cand_expr, steps_list in candidates:
        fma_expr = _apply_fma_bottom_up(cand_expr)
        if fma_expr != cand_expr:
            fma_steps = [
                *steps_list,
                FallbackProofStep(
                    cand_expr, fma_expr, "fma_group_left", "ring.fma_group"
                ),
            ]
            fma_variants.append((fma_expr, fma_steps))
    candidates.extend(fma_variants)

    best_expr = orig_expr
    best_steps: list[FallbackProofStep] = []
    best_cost = cost_model.expr_cost(orig_expr)
    best_depth = orig_expr.depth()

    for cand_expr, steps_list in candidates:
        c = cost_model.expr_cost(cand_expr)
        d = cand_expr.depth()
        if c < best_cost - 1e-12 or (abs(c - best_cost) <= 1e-12 and d < best_depth):
            best_expr = cand_expr
            best_steps = steps_list
            best_cost = c
            best_depth = d

    lemmas = frozenset(s.lemma_ref for s in best_steps)
    proof = FallbackEquivalenceProof(
        source=orig_expr,
        target=best_expr,
        steps=tuple(best_steps),
        lemmas_used=lemmas,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stats = FallbackSaturationStats(
        iterations=1,
        applied_rewrites=len(candidates) - 1,
        congruence_merges=0,
        num_classes=len(candidates),
        num_nodes=len(candidates),
        saturated=True,
        stop_reason="saturated",
        elapsed_ms=elapsed_ms,
    )
    return best_expr, best_cost, proof, stats
