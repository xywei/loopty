# SPDX-License-Identifier: MIT
"""Public expression and kernel proof-carrying E-graph optimization API."""

from __future__ import annotations

import dataclasses
from collections.abc import (
    Iterable,
    Mapping,
)
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

from loopty.ir.arena import (
    ArenaCost,
    NodeId,
    TermArena,
)

from .bridge import (
    _egraph_expr_to_dialect,
    arena_node_to_egraph_expr,
    arena_to_egraph,
    egraph_to_arena,
)
from .cost import HardwareExprCost, TargetCaps
from .fallback import (
    FallbackENode,
    FallbackExpr,
    _get_lanky_egraph,
    has_lanky_egraph,
)
from .verify_fallback import (
    _optimize_fallback,
    _resolve_rules,
    _verify_fallback_proof,
    _verify_lanky_egraph_proof,
)

if TYPE_CHECKING:
    from loopty.ir.term import Term


@dataclass(frozen=True)
class EGraphOptResult:
    """Result of proof-carrying E-graph optimization on a single expression."""

    original_expr: Any
    optimized_expr: Any
    original_egraph_expr: Any
    optimized_egraph_expr: Any
    proof: Any
    verification: Any | None
    stats: Any
    cost_before: float
    cost_after: float
    arena_cost_before: ArenaCost
    arena_cost_after: ArenaCost
    arena: TermArena
    root_before: NodeId
    root_after: NodeId
    backend: Literal["lanky.egraph", "fallback"]

    @property
    def improved(self) -> bool:
        """Whether extraction strictly reduced hardware cost."""
        return self.cost_after < self.cost_before - 1e-12

    @property
    def verified(self) -> bool:
        """Whether proof verification ran and succeeded."""
        return bool(self.verification) if self.verification is not None else False

    @property
    def lemmas_used(self) -> frozenset[str]:
        """Mathematical lemmas cited by the equivalence proof."""
        return self.proof.lemmas_used


@dataclass(frozen=True)
class EGraphKernelResult:
    """Result of proof-carrying E-graph optimization across a Loopty kernel."""

    term: Term
    original_kernel: Any
    original_term: Term
    target: str
    cost_model: HardwareExprCost
    stmt_results: Mapping[str, EGraphOptResult]
    optimized_exprs: Mapping[str, Any]
    proofs: Mapping[str, Any]
    verifications: Mapping[str, Any]
    cost_before: float
    cost_after: float
    arena_cost_before: ArenaCost
    arena_cost_after: ArenaCost
    arena_before: TermArena
    arena_after: TermArena
    skipped_stmts: tuple[str, ...]
    backend: Literal["lanky.egraph", "fallback"]

    @cached_property
    def kernel(self) -> Any:
        """Provenance-checked kernel wrapping :attr:`term`.

        Constructed lazily via :func:`loopty.schedule.rewrites.made_kernel`
        after recording a checked rewrite (:func:`replaced` / :func:`rewritten`),
        preserving Loopty's rewrite-record invariant while keeping
        :func:`optimize_kernel_egraph` itself free of ``loopy`` imports.

        Refuses with :class:`~loopty.schedule.IllegalCast` if a changed statement
        has no verified proof, and so does a :class:`~loopty.schedule.Schedule` of
        this result or of :attr:`term`. Rules, cost models and ``verify=False``
        choose what is proposed, never what is accepted.
        """
        from loopty.schedule.helpers import refuse_unproved
        from loopty.schedule.rewrites import (
            evidence_of,
            made_kernel,
            replaced,
            rewritten,
        )

        refuse_unproved(self.term)
        if (
            getattr(self.original_kernel, "term", None) is not self.term
            and evidence_of(self.term) is None
        ):
            summary = (
                f"proof-carrying e-graph optimization ({self.backend}, "
                f"target={self.target})"
            )
            record = replaced(self.original_term, self.term, "egraph_opt", summary)
            rewritten(self.original_term, self.term, record)
        return made_kernel(self.term, self.original_kernel, "egraph_opt")

    @property
    def improved(self) -> bool:
        """Whether total statement hardware cost strictly decreased."""
        return self.cost_after < self.cost_before - 1e-12

    @property
    def all_verified(self) -> bool:
        """Whether every optimized statement carries a verified equivalence proof."""
        if not self.stmt_results:
            return True
        return all(res.verified for res in self.stmt_results.values())

    @property
    def lemmas_used(self) -> frozenset[str]:
        """Union of all mathematical lemmas cited across statement proofs."""
        out: set[str] = set()
        for proof in self.proofs.values():
            out.update(proof.lemmas_used)
        return frozenset(out)


def _unproved(
    stmt_results: Mapping[str, EGraphOptResult],
) -> tuple[str, str] | None:
    """Why no kernel may be made of these statements, and what to do about it."""
    for stmt_id, res in stmt_results.items():
        if res.verified or res.optimized_egraph_expr == res.original_egraph_expr:
            continue
        why = (
            "verify=False skipped the check"
            if res.verification is None
            else getattr(res.verification, "detail", "") or "the check failed"
        )
        return (
            f"egraph_opt illegal: {stmt_id} would store {res.optimized_expr} "
            f"for {res.original_expr}, which was not proved equal: {why}",
            "drop the rule that is not an identity over the reals, and "
            "leave verify=True.",
        )
    return None


def _is_egraph_expr_like(obj: Any) -> bool:
    return isinstance(obj, FallbackExpr) or (
        type(obj).__name__ == "Expr" and type(obj).__module__.startswith("lanky.egraph")
    )


def _eval_cost_with_model(cost_model: Any, expr: Any) -> float:
    if isinstance(cost_model, HardwareExprCost):
        return cost_model.expr_cost(expr)

    def _walk(node: Any) -> tuple[float, int]:
        if not node.children:
            enode = FallbackENode(node.op, (), node.value)
            return (float(cost_model.node_cost(enode, (), ())), 0)
        sub = [_walk(c) for c in node.children]
        child_costs = tuple(c for c, _ in sub)
        child_depths = tuple(d for _, d in sub)
        enode = FallbackENode(node.op, tuple(range(len(node.children))), node.value)
        return (
            float(cost_model.node_cost(enode, child_costs, child_depths)),
            1 + max(child_depths),
        )

    return _walk(expr)[0]


def optimize_expr_egraph(
    expr: Any,
    *,
    rules: Any = None,
    cost_model: Any = None,
    target: str | TargetCaps = "c",
    max_iters: int = 8,
    max_nodes: int = 3000,
    verify: bool = True,
    expand_fma: bool = False,
    dialect: str = "lanky",
    extra_rules: Iterable[Any] = (),
) -> EGraphOptResult:
    """Optimize a single expression via proof-carrying E-graph saturation.

    Accepts ``lanky.terms``, ``pymbolic``, ``lanky.egraph.Expr``,
    :class:`FallbackExpr`, scalar constants, or a ``(TermArena, NodeId)`` pair.
    Translates through :class:`TermArena` and :mod:`lanky.egraph`, saturates
    under verified rewrite rules, extracts the minimum-cost expression and its
    :class:`EquivalenceProof`, and optionally verifies the proof with ``lanky``.
    """
    hw_cost: HardwareExprCost | None
    if cost_model is None:
        hw_cost = HardwareExprCost.for_target(target)
        active_cost_model: Any = hw_cost
    elif isinstance(cost_model, HardwareExprCost):
        hw_cost = cost_model
        active_cost_model = cost_model
    else:
        hw_cost = None
        active_cost_model = cost_model

    # 1. Intern original expression into a flat-ID TermArena.
    if (
        isinstance(expr, tuple)
        and len(expr) == 2
        and isinstance(expr[0], TermArena)
        and isinstance(expr[1], int)
    ):
        arena, root_before = expr[0], expr[1]
        original_expr = arena.to_expr(root_before, dialect=dialect)
    elif _is_egraph_expr_like(expr):
        arena = TermArena()
        root_before = egraph_to_arena(expr, arena)
        original_expr = _egraph_expr_to_dialect(
            expr, dialect=dialect, expand_fma=expand_fma
        )
    else:
        arena = TermArena()
        root_before = arena.intern_expr(expr)
        original_expr = expr

    arena_cost_before = arena.cost(root_before)

    eg_mod = _get_lanky_egraph()
    if eg_mod is not None:
        backend: Literal["lanky.egraph", "fallback"] = "lanky.egraph"
        egraph, root_cid = arena_to_egraph(arena, root_before)
        orig_eg_expr = egraph.expr_of(root_cid)
        active_rules = _resolve_rules(
            rules, active_cost_model, orig_eg_expr, extra_rules
        )
        extract_cost = (
            hw_cost.to_lanky_cost_model() if hw_cost is not None else active_cost_model
        )
        cost_before = _eval_cost_with_model(extract_cost, orig_eg_expr)
        stats = egraph.saturate(active_rules, max_iters=max_iters, max_nodes=max_nodes)
        opt_eg_expr, cost_after, proof = egraph.extract(root_cid, extract_cost)
        verification = (
            _verify_lanky_egraph_proof(eg_mod, proof, active_rules) if verify else None
        )
    else:
        backend = "fallback"
        fallback_cost = (
            hw_cost if hw_cost is not None else HardwareExprCost.for_target(target)
        )
        orig_eg_expr = arena_node_to_egraph_expr(arena, root_before)
        cost_before = fallback_cost.expr_cost(orig_eg_expr)
        opt_eg_expr, cost_after, proof, stats = _optimize_fallback(
            orig_eg_expr, fallback_cost
        )
        verification = _verify_fallback_proof(proof) if verify else None

    root_after = egraph_to_arena(opt_eg_expr, arena)
    arena_cost_after = arena.cost(root_after)
    optimized_expr = _egraph_expr_to_dialect(
        opt_eg_expr, dialect=dialect, expand_fma=expand_fma
    )

    return EGraphOptResult(
        original_expr=original_expr,
        optimized_expr=optimized_expr,
        original_egraph_expr=orig_eg_expr,
        optimized_egraph_expr=opt_eg_expr,
        proof=proof,
        verification=verification,
        stats=stats,
        cost_before=cost_before,
        cost_after=cost_after,
        arena_cost_before=arena_cost_before,
        arena_cost_after=arena_cost_after,
        arena=arena,
        root_before=root_before,
        root_after=root_after,
        backend=backend,
    )


def _unwrap_kernel_and_term(kernel_or_term: Any) -> tuple[Any, Term]:
    from loopty.ir.term import Term

    if isinstance(kernel_or_term, Term):
        return kernel_or_term, kernel_or_term
    term = getattr(kernel_or_term, "term", None)
    if isinstance(term, Term):
        return kernel_or_term, term
    trace_fn = getattr(kernel_or_term, "trace", None)
    if callable(trace_fn):
        traced = trace_fn()
        if isinstance(traced, Term):
            return kernel_or_term, traced
    raise TypeError(
        "optimize_kernel_egraph() expects a Loopty @kernel, TermKernel, "
        f"Derivation, or Term; got {type(kernel_or_term).__name__}"
    )


def optimize_kernel_egraph(
    kernel: Any,
    *,
    target: str | TargetCaps = "c",
    rules: Any = None,
    cost_model: Any = None,
    max_iters: int = 8,
    max_nodes: int = 3000,
    verify: bool = True,
    expand_fma: bool = False,
    extra_rules: Iterable[Any] = (),
) -> EGraphKernelResult:
    """Apply proof-carrying E-graph optimization across kernel statement RHS exprs.

    Accepts a Loopty ``@kernel``, :class:`~loopty.schedule.batch_lift.TermKernel`,
    :class:`~loopty.derive.Derivation`, or :class:`~loopty.ir.term.Term`.
    Rewrites each optimizable statement RHS (and reduction body) with a verified
    :class:`EquivalenceProof`, returning the rewritten :class:`~loopty.ir.term.Term`,
    a zero-``loopy`` :class:`~loopty.schedule.batch_lift.TermKernel`, per-statement
    proofs, and combined :class:`TermArena` before/after cost statistics.
    """
    from loopty.ir.term import Reduction

    origin, term = _unwrap_kernel_and_term(kernel)
    unproved = term.__dict__.get("_unproved")
    target_name = target.name if isinstance(target, TargetCaps) else str(target)

    if cost_model is None:
        hw_cost = HardwareExprCost.for_target(target)
        active_cost: Any = hw_cost
    elif isinstance(cost_model, HardwareExprCost):
        hw_cost = cost_model
        active_cost = cost_model
    else:
        hw_cost = HardwareExprCost.for_target(target)
        active_cost = cost_model

    stmt_results: dict[str, EGraphOptResult] = {}
    optimized_exprs: dict[str, Any] = {}
    proofs: dict[str, Any] = {}
    verifications: dict[str, Any] = {}
    skipped: list[str] = []
    new_stmts: list[Any] = []

    arena_before = TermArena()
    arena_after = TermArena()
    roots_before: list[NodeId] = []
    roots_after: list[NodeId] = []
    total_cost_before = 0.0
    total_cost_after = 0.0
    backend: Literal["lanky.egraph", "fallback"] = (
        "lanky.egraph" if has_lanky_egraph() else "fallback"
    )

    for stmt in term.stmts:
        is_reduction = isinstance(stmt.expr, Reduction)
        rhs = stmt.expr.body if is_reduction else stmt.expr

        try:
            res = optimize_expr_egraph(
                rhs,
                rules=rules,
                cost_model=active_cost,
                target=target,
                max_iters=max_iters,
                max_nodes=max_nodes,
                verify=verify,
                expand_fma=expand_fma,
                dialect="lanky",
                extra_rules=extra_rules,
            )
        except TypeError:
            skipped.append(stmt.id)
            new_stmts.append(stmt)
            continue

        backend = res.backend
        stmt_results[stmt.id] = res
        proofs[stmt.id] = res.proof
        if res.verification is not None:
            verifications[stmt.id] = res.verification
        total_cost_before += res.cost_before
        total_cost_after += res.cost_after

        roots_before.append(egraph_to_arena(res.original_egraph_expr, arena_before))
        roots_after.append(egraph_to_arena(res.optimized_egraph_expr, arena_after))

        new_rhs = (
            dataclasses.replace(stmt.expr, body=res.optimized_expr)
            if is_reduction
            else res.optimized_expr
        )
        optimized_exprs[stmt.id] = new_rhs
        new_stmts.append(dataclasses.replace(stmt, expr=new_rhs))

    new_term = dataclasses.replace(term, stmts=tuple(new_stmts))
    # Read by refuse_unproved(), wherever a schedule is made of this term.
    if unproved := unproved or _unproved(stmt_results):
        new_term.__dict__["_unproved"] = unproved
    arena_cost_before = arena_before.cost(roots_before)
    arena_cost_after = arena_after.cost(roots_after)

    return EGraphKernelResult(
        term=new_term,
        original_kernel=origin,
        original_term=term,
        target=target_name,
        cost_model=hw_cost,
        stmt_results=MappingProxyType(stmt_results),
        optimized_exprs=MappingProxyType(optimized_exprs),
        proofs=MappingProxyType(proofs),
        verifications=MappingProxyType(verifications),
        cost_before=total_cost_before,
        cost_after=total_cost_after,
        arena_cost_before=arena_cost_before,
        arena_cost_after=arena_cost_after,
        arena_before=arena_before,
        arena_after=arena_after,
        skipped_stmts=tuple(skipped),
        backend=backend,
    )
