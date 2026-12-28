# SPDX-License-Identifier: MIT
"""Optional ``lanky.egraph`` equality saturation bridge."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from loopty.ir.arena import (
    NodeId,
    OpTag,
    TermArena,
)

from .candidates import (
    _STRATEGY_LEMMAS,
    _has_float_leaf,
    _make_fma,
    _RawCandidate,
)
from .models import (
    RSICostModel,
    _effective_load_lanky_egraph,
)

# ---------------------------------------------------------------------------
# Optional lanky.egraph Bridge (Saturation + Proof Extraction + Verification)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _EGraphSession:
    """State retained from Tier 0 ``lanky.egraph`` saturation for Tier 3 proofs."""

    egraph: Any
    source_expr: Any
    load_to_var: dict[NodeId, str]
    var_to_load: dict[str, NodeId]
    rules: tuple[Any, ...]
    prefer_float: bool


def _arena_to_egraph_expr(
    arena: TermArena,
    root_id: NodeId,
    egraph_mod: Any,
    load_to_var: dict[NodeId, str],
    var_to_load: dict[str, NodeId],
) -> Any:
    """Translate an arena DAG into ``lanky.egraph.Expr``, abstracting pure LOADs."""
    Expr = egraph_mod.Expr
    memo: dict[NodeId, Any] = {}
    op_tags = arena.op_tags
    children = arena.children
    literals = arena.literals

    for nid in arena.topological_order(root_id):
        op = op_tags[nid]
        kids = children[nid]
        lit = literals[nid]

        if op is OpTag.CONST:
            if isinstance(lit, bool):
                memo[nid] = Expr("bool", (), lit)
            elif isinstance(lit, int):
                memo[nid] = Expr("const", (), int(lit))
            elif isinstance(lit, float):
                if math.isfinite(lit):
                    frac = Fraction(lit)
                    norm = int(frac.numerator) if frac.denominator == 1 else frac
                    memo[nid] = Expr("const", (), norm)
                else:
                    memo[nid] = Expr("const", (), lit)
            else:
                memo[nid] = Expr("const", (), lit)
        elif op is OpTag.VAR:
            memo[nid] = Expr("var", (), str(lit))
        elif op is OpTag.LOAD:
            vname = load_to_var.get(nid)
            if vname is None:
                vname = f"__rsi_load_{len(load_to_var)}"
                load_to_var[nid] = vname
                var_to_load[vname] = nid
            memo[nid] = Expr("var", (), vname)
        elif op is OpTag.ADD:
            acc = memo[kids[0]]
            for c in kids[1:]:
                acc = Expr("add", (acc, memo[c]))
            memo[nid] = acc
        elif op is OpTag.MUL:
            acc = memo[kids[0]]
            for c in kids[1:]:
                acc = Expr("mul", (acc, memo[c]))
            memo[nid] = acc
        elif op is OpTag.SUB:
            memo[nid] = Expr("sub", (memo[kids[0]], memo[kids[1]]))
        elif op is OpTag.NEG:
            memo[nid] = Expr("neg", (memo[kids[0]],))
        elif op is OpTag.DIV:
            memo[nid] = Expr("div", (memo[kids[0]], memo[kids[1]]))
        elif op is OpTag.FLOORDIV:
            memo[nid] = Expr("floordiv", (memo[kids[0]], memo[kids[1]]))
        elif op is OpTag.MOD:
            memo[nid] = Expr("mod", (memo[kids[0]], memo[kids[1]]))
        elif op is OpTag.POW:
            memo[nid] = Expr("pow", (memo[kids[0]], memo[kids[1]]))
        elif op is OpTag.CALL:
            c_args = tuple(memo[c] for c in kids)
            if lit == "fma" and len(c_args) == 3:
                memo[nid] = Expr("fma", c_args)
            elif lit == "abs" and len(c_args) == 1:
                memo[nid] = Expr("abs", c_args)
            else:
                memo[nid] = Expr("call", c_args, str(lit))
        elif op in (OpTag.MIN, OpTag.MAX):
            name = "min" if op is OpTag.MIN else "max"
            acc = memo[kids[0]]
            for c in kids[1:]:
                acc = Expr(name, (acc, memo[c]))
            memo[nid] = acc
        else:
            raise TypeError(f"Unsupported OpTag for egraph translation: {op.name}")

    return memo[root_id]


def _egraph_expr_to_arena(
    arena: TermArena,
    eg_expr: Any,
    var_to_load: Mapping[str, NodeId],
    *,
    prefer_float: bool,
) -> NodeId:
    """Intern ``lanky.egraph.Expr`` into ``arena``, restoring abstracted LOADs."""
    op = eg_expr.op
    val = eg_expr.value
    kids = eg_expr.children

    if op == "bool":
        return arena.const(bool(val))
    if op == "const":
        if isinstance(val, Fraction):
            if val.denominator == 1 and not prefer_float:
                return arena.const(int(val.numerator))
            return arena.const(float(val))
        if isinstance(val, int) and prefer_float:
            return arena.const(float(val))
        return arena.const(val)
    if op == "var":
        name = str(val)
        if name in var_to_load:
            return var_to_load[name]
        return arena.var(name)

    c_ids = tuple(
        _egraph_expr_to_arena(arena, c, var_to_load, prefer_float=prefer_float)
        for c in kids
    )
    if op == "add":
        return arena.add(*c_ids)
    if op == "sub":
        return arena.sub(c_ids[0], c_ids[1])
    if op == "mul":
        return arena.mul(*c_ids)
    if op == "neg":
        return arena.neg(c_ids[0])
    if op == "div":
        return arena.div(c_ids[0], c_ids[1])
    if op == "floordiv":
        return arena.floordiv(c_ids[0], c_ids[1])
    if op == "mod":
        return arena.mod(c_ids[0], c_ids[1])
    if op == "pow":
        return arena.pow(c_ids[0], c_ids[1])
    if op == "fma":
        return _make_fma(
            arena, c_ids[0], c_ids[1], c_ids[2], prefer_float=prefer_float
        )
    if op == "abs":
        return arena.call("abs", c_ids[0])
    if op == "min":
        return arena.min_(*c_ids)
    if op == "max":
        return arena.max_(*c_ids)
    if op == "call":
        return arena.call(str(val), *c_ids)
    if op == "elementary":
        return arena.call(str(val), *c_ids)
    raise TypeError(f"Unsupported egraph op {op!r} for arena interning")


def _build_egraph_rules(
    egraph_mod: Any, *, include_fma: bool, include_distrib: bool = False
) -> tuple[Any, ...]:
    PatVar = egraph_mod.PatVar
    RewriteRule = egraph_mod.RewriteRule
    a, b, c, x = PatVar("a"), PatVar("b"), PatVar("c"), PatVar("x")
    rules: list[Any] = list(egraph_mod.HORNER_RULES)
    if include_fma:
        rules.extend(egraph_mod.FMA_RULES)
    if include_distrib:
        # Directed expansion rules for fast meet-in-the-middle proof convergence
        # without bidirectional distributive blowup.
        rules.extend(
            [
                RewriteRule(
                    "mul_distrib_left_expand",
                    a * (b + c),
                    a * b + a * c,
                    lemma_ref="ring.mul_distrib_left",
                ),
                RewriteRule(
                    "mul_distrib_right_expand",
                    (a + b) * c,
                    a * c + b * c,
                    lemma_ref="ring.mul_distrib_right",
                ),
                RewriteRule(
                    "mul_two_to_add",
                    2 * x,
                    x + x,
                    lemma_ref="ring.two_mul",
                ),
                RewriteRule(
                    "sub_def_expand",
                    a - b,
                    a + (-b),
                    lemma_ref="ring.sub_eq_add_neg",
                ),
            ]
        )
    # Deduplicate by rule name while preserving order.
    deduped: list[Any] = []
    seen_names: set[str] = set()
    for r in rules:
        if r.name not in seen_names:
            seen_names.add(r.name)
            deduped.append(r)
    return tuple(deduped)


def _run_egraph_generation(
    arena: TermArena,
    baseline_root: NodeId,
    cost_model: RSICostModel,
    *,
    max_iters: int,
    max_nodes: int,
) -> tuple[list[_RawCandidate], _EGraphSession | None]:
    """Run bounded ``lanky.egraph`` equality saturation to discover rewrites."""
    eg_mod = _effective_load_lanky_egraph()
    if eg_mod is None:
        return [], None

    prefer_float = _has_float_leaf(arena, baseline_root)
    load_to_var: dict[NodeId, str] = {}
    var_to_load: dict[str, NodeId] = {}
    try:
        src_expr = _arena_to_egraph_expr(
            arena, baseline_root, eg_mod, load_to_var, var_to_load
        )
    except TypeError:
        return [], None

    rules = _build_egraph_rules(eg_mod, include_fma=cost_model.fma_supported)
    eg = eg_mod.EGraph()
    root_cid = eg.add_expr(src_expr)
    eg.saturate(rules, max_iters=max_iters, max_nodes=max_nodes)

    OpCostModel = eg_mod.OpCostModel
    profiles: list[tuple[str, Any]] = [
        (
            "egraph_horner",
            OpCostModel(
                mul_cost=cost_model.mul_weight,
                add_cost=cost_model.add_weight,
                sub_cost=cost_model.sub_weight,
                div_cost=cost_model.div_weight,
                pow_cost=cost_model.pow_weight,
                fma_cost=1000.0,
                depth_weight=0.0,
            ),
        ),
    ]
    if cost_model.fma_supported:
        profiles.append(
            (
                "egraph_fma",
                OpCostModel(
                    mul_cost=cost_model.mul_weight,
                    add_cost=cost_model.add_weight,
                    sub_cost=cost_model.sub_weight,
                    div_cost=cost_model.div_weight,
                    pow_cost=cost_model.pow_weight,
                    fma_cost=cost_model.fma_weight,
                    depth_weight=cost_model.depth_weight,
                ),
            )
        )
        profiles.append(
            (
                "egraph_low_depth",
                OpCostModel(
                    mul_cost=cost_model.mul_weight,
                    add_cost=cost_model.add_weight,
                    sub_cost=cost_model.sub_weight,
                    div_cost=cost_model.div_weight,
                    pow_cost=cost_model.pow_weight,
                    fma_cost=cost_model.fma_weight,
                    depth_weight=2.5,
                ),
            )
        )

    out: list[_RawCandidate] = []
    for strat_name, model in profiles:
        try:
            extracted_expr, _, proof = eg.extract(root_cid, model)
            nid = _egraph_expr_to_arena(
                arena, extracted_expr, var_to_load, prefer_float=prefer_float
            )
            lemmas = tuple(sorted(proof.lemmas_used)) or _STRATEGY_LEMMAS.get(
                strat_name, ()
            )
            out.append(_RawCandidate(nid, strat_name, lemmas))
        except Exception:
            continue

    session = _EGraphSession(
        egraph=eg,
        source_expr=src_expr,
        load_to_var=load_to_var,
        var_to_load=var_to_load,
        rules=rules,
        prefer_float=prefer_float,
    )
    return out, session
