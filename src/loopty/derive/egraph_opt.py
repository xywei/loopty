# SPDX-License-Identifier: MIT
"""Proof-carrying E-graph algebraic & recurrence optimizer for ``loopty.derive``.

Bridges Loopty's flat-ID hash-consed :class:`~loopty.ir.arena.TermArena`
(Phase 3 IR foundation, RFC #971) and :mod:`lanky.egraph` (proof-carrying
equality saturation) into :mod:`loopty.derive` with target-aware hardware
cost models (:class:`HardwareExprCost` over
:class:`~loopty.backends.protocol.TargetCaps`).

Design invariants:
- **Zero** ``loopy`` imports anywhere in this module (static or dynamic).
- **Zero** eager ``lanky``, ``pymbolic``, ``islpy``, ``numpy``, or ``sympy``
  imports at module import time.
- **Dual-lanky compatibility**: uses full :mod:`lanky.egraph` equality
  saturation and proof replay when installed (``lanky`` main / ``>=0.13``),
  and degrades cleanly to a minimal verified algebraic adapter when running
  against released ``lanky 0.12.x`` without :mod:`lanky.egraph`.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from loopty.backends.protocol import TargetCaps, get_target_caps
from loopty.ir.arena import ArenaCost, NodeId, OpTag, TermArena

if TYPE_CHECKING:
    from loopty.ir.term import Term

__all__ = [
    "EGraphKernelResult",
    "EGraphOptResult",
    "FallbackEGraph",
    "FallbackENode",
    "FallbackEquivalenceProof",
    "FallbackExpr",
    "FallbackProofStep",
    "FallbackSaturationStats",
    "FallbackVerificationResult",
    "HardwareExprCost",
    "arena_node_to_egraph_expr",
    "arena_to_egraph",
    "default_rules",
    "egraph_to_arena",
    "has_lanky_egraph",
    "optimize_expr_egraph",
    "optimize_kernel_egraph",
]

# ---------------------------------------------------------------------------
# Lazy lanky.egraph availability probing
# ---------------------------------------------------------------------------


def _load_lanky_egraph() -> Any | None:
    """Return the :mod:`lanky.egraph` module if installed, else ``None``."""
    try:
        spec = importlib.util.find_spec("lanky.egraph")
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None:
        return None
    try:
        return importlib.import_module("lanky.egraph")
    except ImportError:
        return None


def has_lanky_egraph() -> bool:
    """Return ``True`` iff :mod:`lanky.egraph` is available in this environment."""
    return _load_lanky_egraph() is not None


# ---------------------------------------------------------------------------
# Minimal fallback E-graph / proof types (used when lanky.egraph is absent)
# ---------------------------------------------------------------------------


def _normalize_fallback_const(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, Fraction) and value.denominator == 1:
        return int(value.numerator)
    return value


@dataclass(frozen=True, slots=True)
class FallbackENode:
    """Minimal E-node compatible with :class:`lanky.egraph.ENode`."""

    op: str
    children: tuple[int, ...] = ()
    value: Any = None


@dataclass(frozen=True, slots=True)
class FallbackExpr:
    """Minimal immutable expression tree compatible with :class:`lanky.egraph.Expr`."""

    op: str
    children: tuple[FallbackExpr, ...] = ()
    value: Any = None

    def __post_init__(self) -> None:
        if self.op == "const":
            if isinstance(self.value, bool):
                object.__setattr__(self, "op", "bool")
            else:
                object.__setattr__(self, "value", _normalize_fallback_const(self.value))

    def free_vars(self) -> frozenset[str]:
        if self.op == "var":
            return frozenset({str(self.value)})
        out: set[str] = set()
        for child in self.children:
            out.update(child.free_vars())
        return frozenset(out)

    def op_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {self.op: 1}
        for child in self.children:
            for op, n in child.op_counts().items():
                counts[op] = counts.get(op, 0) + n
        return counts

    def depth(self) -> int:
        if not self.children:
            return 0
        return 1 + max(c.depth() for c in self.children)


def _render_fallback_expr(expr: Any) -> str:
    op = expr.op
    kids = expr.children
    val = expr.value
    if op in ("const", "bool"):
        return repr(val)
    if op == "var":
        return str(val)
    if op == "neg":
        return f"(-{_render_fallback_expr(kids[0])})"
    if op == "not":
        return f"(not {_render_fallback_expr(kids[0])})"
    infix = {
        "add": "+",
        "sub": "-",
        "mul": "*",
        "div": "/",
        "floordiv": "//",
        "mod": "%",
        "pow": "**",
    }
    if op in infix and len(kids) == 2:
        return (
            f"({_render_fallback_expr(kids[0])} {infix[op]} "
            f"{_render_fallback_expr(kids[1])})"
        )
    if op == "fma" and len(kids) == 3:
        args = ", ".join(_render_fallback_expr(c) for c in kids)
        return f"fma({args})"
    if op == "subscript" and len(kids) >= 2:
        agg = _render_fallback_expr(kids[0])
        idx = ", ".join(_render_fallback_expr(c) for c in kids[1:])
        return f"{agg}[{idx}]"
    if op in ("call", "elementary"):
        args = ", ".join(_render_fallback_expr(c) for c in kids)
        return f"{val}({args})"
    args = ", ".join(_render_fallback_expr(c) for c in kids)
    return f"{op}({args})"


@dataclass(frozen=True)
class FallbackProofStep:
    """One verified algebraic rewrite step in fallback mode."""

    before: FallbackExpr
    after: FallbackExpr
    rule_name: str
    lemma_ref: str
    direction: Literal["forward", "backward"] = "forward"
    path: tuple[int, ...] = ()
    substitution: Mapping[str, FallbackExpr] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def is_congruence(self) -> bool:
        return bool(self.path)

    def format(self) -> str:
        loc = f" at path {self.path}" if self.path else ""
        arrow = "->" if self.direction == "forward" else "<-"
        return (
            f"{_render_fallback_expr(self.before)} == "
            f"{_render_fallback_expr(self.after)}  "
            f"[{self.rule_name} ({arrow}) | {self.lemma_ref}{loc}]"
        )


@dataclass(frozen=True)
class FallbackEquivalenceProof:
    """Proof certificate produced in fallback mode when ``lanky.egraph`` is absent."""

    source: FallbackExpr
    target: FallbackExpr
    steps: tuple[FallbackProofStep, ...]
    lemmas_used: frozenset[str]

    def __len__(self) -> int:
        return len(self.steps)

    def format(self) -> str:
        lines = [
            f"Proof: {_render_fallback_expr(self.source)} == "
            f"{_render_fallback_expr(self.target)}"
        ]
        if not self.steps:
            lines.append("  (reflexivity)")
        else:
            for idx, step in enumerate(self.steps, start=1):
                lines.append(f"  {idx}. {step.format()}")
        if self.lemmas_used:
            lines.append(f"  Lemmas: {', '.join(sorted(self.lemmas_used))}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format()


@dataclass(frozen=True)
class FallbackSaturationStats:
    """Summary metrics compatible with :class:`lanky.egraph.SaturationStats`."""

    iterations: int
    applied_rewrites: int
    congruence_merges: int
    num_classes: int
    num_nodes: int
    saturated: bool
    stop_reason: Literal["saturated", "iter_limit", "node_limit"]
    elapsed_ms: float


@dataclass(frozen=True)
class FallbackVerificationResult:
    """Verification outcome compatible with ``lanky.egraph.ProofVerificationResult``."""

    verified: bool
    status: str
    oracle: str
    steps_checked: int
    lemmas_used: frozenset[str]
    detail: str = ""

    def __bool__(self) -> bool:
        return self.verified


class FallbackEGraph:
    """Minimal hash-consed expression container for ``lanky 0.12.x`` compatibility."""

    def __init__(self) -> None:
        self._nodes: list[FallbackENode] = []
        self._hashcons: dict[FallbackENode, int] = {}

    @property
    def num_classes(self) -> int:
        return len(self._nodes)

    @property
    def num_nodes(self) -> int:
        return len(self._nodes)

    def find(self, cid: int) -> int:
        return cid

    def classes(self) -> tuple[int, ...]:
        return tuple(range(len(self._nodes)))

    def nodes(self, cid: int) -> tuple[FallbackENode, ...]:
        return (self._nodes[cid],)

    def add(self, node: FallbackENode) -> int:
        existing = self._hashcons.get(node)
        if existing is not None:
            return existing
        cid = len(self._nodes)
        self._nodes.append(node)
        self._hashcons[node] = cid
        return cid

    def add_expr(self, expr: Any) -> int:
        child_ids = tuple(self.add_expr(c) for c in expr.children)
        return self.add(FallbackENode(expr.op, child_ids, expr.value))

    def expr_of(self, cid: int) -> FallbackExpr:
        node = self._nodes[cid]
        return FallbackExpr(
            node.op,
            tuple(self.expr_of(c) for c in node.children),
            node.value,
        )


# ---------------------------------------------------------------------------
# Hardware-aware expression cost model bridging TargetCaps -> OpCostModel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareExprCost:
    """Hardware-aware algebraic cost model bridging :class:`TargetCaps` to E-graphs.

    Implements the ``lanky.egraph.CostModel`` protocol directly (via
    :meth:`node_cost`) and converts losslessly to :class:`lanky.egraph.OpCostModel`
    via :meth:`to_lanky_cost_model`.

    Hardware intuition:
    - **Scalar CPU** (:meth:`scalar_cpu`, default :meth:`for_target` for ``"c"``):
      penalizes multiplies over adds, disables FMA preference, and uses
      ``depth_weight=0.0`` so extraction selects minimal-multiply Horner form
      ``(a*x + b)*x + c``.
    - **SIMD / CPU with FMA** (:meth:`simd_fma`, ``for_target("c", prefer_fma=True)``):
      gives FMA lower cost than ``mul + add``, selecting Horner-FMA
      ``fma(fma(a, x, b), x, c)``.
    - **GPU / Wide Parallel Pipes** (:meth:`gpu`, ``for_target("cuda")`` /
      ``for_target("opencl")``): combines cheap single-cycle FMA with positive
      ``depth_weight`` so extraction favors low-depth Estrin / balanced FMA trees
      (e.g. ``fma(fma(c3, x, c2), x*x, fma(c1, x, c0))``) that hide FMA latency.
    """

    mul_cost: float = 4.0
    add_cost: float = 1.0
    sub_cost: float = 1.0
    fma_cost: float = 4.0
    div_cost: float = 10.0
    floordiv_cost: float = 10.0
    mod_cost: float = 10.0
    pow_cost: float = 12.0
    neg_cost: float = 1.0
    const_cost: float = 0.5
    var_cost: float = 0.5
    default_cost: float = 2.0
    depth_weight: float = 0.0
    prefer_fma: bool = True
    target_name: str = "c"

    def __post_init__(self) -> None:
        for field_name in (
            "mul_cost",
            "add_cost",
            "sub_cost",
            "fma_cost",
            "div_cost",
            "floordiv_cost",
            "mod_cost",
            "pow_cost",
            "neg_cost",
            "const_cost",
            "var_cost",
            "default_cost",
            "depth_weight",
        ):
            val = getattr(self, field_name)
            if (
                isinstance(val, bool)
                or not isinstance(val, int | float)
                or not math.isfinite(val)
                or val < 0.0
            ):
                raise ValueError(
                    f"HardwareExprCost.{field_name} must be a finite non-negative "
                    f"number, got {val!r}"
                )

    @property
    def effective_fma_cost(self) -> float:
        """FMA cost used during extraction (penalized when ``prefer_fma=False``)."""
        if not self.prefer_fma:
            return max(self.fma_cost, self.mul_cost + self.add_cost + 4.0)
        return self.fma_cost

    @property
    def fma_beneficial(self) -> bool:
        """Return ``True`` when FMA is strictly cheaper than separate ``mul + add``."""
        return (
            self.prefer_fma
            and self.effective_fma_cost < self.mul_cost + self.add_cost - 1e-12
        )

    def op_cost(self, op: str) -> float:
        """Return the base hardware weight for operator ``op``."""
        table = {
            "mul": self.mul_cost,
            "add": self.add_cost,
            "sub": self.sub_cost,
            "div": self.div_cost,
            "floordiv": self.floordiv_cost,
            "mod": self.mod_cost,
            "pow": self.pow_cost,
            "neg": self.neg_cost,
            "fma": self.effective_fma_cost,
            "const": self.const_cost,
            "bool": self.const_cost,
            "var": self.var_cost,
        }
        return table.get(op, self.default_cost)

    def node_cost(
        self,
        node: Any,
        child_costs: tuple[float, ...],
        child_depths: tuple[int, ...] = (),
    ) -> float:
        """``lanky.egraph.CostModel`` callback for bottom-up E-graph extraction."""
        base = self.op_cost(node.op) + sum(child_costs)
        if self.depth_weight:
            depth = 0 if not child_depths else 1 + max(child_depths)
            base += self.depth_weight * depth
        return base

    def expr_cost(self, expr: Any) -> float:
        """Compute total hardware cost (including depth) for an E-graph ``Expr``."""

        def _walk(node: Any) -> tuple[float, int]:
            if not node.children:
                return (self.op_cost(node.op), 0)
            sub = [_walk(c) for c in node.children]
            child_costs = tuple(c for c, _ in sub)
            child_depths = tuple(d for _, d in sub)
            depth = 1 + max(child_depths)
            cost = self.node_cost(node, child_costs, child_depths)
            return (cost, depth)

        return _walk(expr)[0]

    def arena_cost(self, arena: TermArena, root_id: NodeId) -> float:
        """Compute hardware cost of ``root_id`` directly via its E-graph tree view."""
        return self.expr_cost(arena_node_to_egraph_expr(arena, root_id))

    def to_lanky_cost_model(self) -> Any:
        """Convert to a :class:`lanky.egraph.OpCostModel` instance."""
        eg_mod = _load_lanky_egraph()
        if eg_mod is None:
            raise ImportError(
                "lanky.egraph is not available in the installed lanky version; "
                "use HardwareExprCost directly or upgrade lanky"
            )
        return eg_mod.OpCostModel(
            mul_cost=self.mul_cost,
            add_cost=self.add_cost,
            sub_cost=self.sub_cost,
            div_cost=self.div_cost,
            floordiv_cost=self.floordiv_cost,
            mod_cost=self.mod_cost,
            pow_cost=self.pow_cost,
            neg_cost=self.neg_cost,
            fma_cost=self.effective_fma_cost,
            const_cost=self.const_cost,
            var_cost=self.var_cost,
            default_cost=self.default_cost,
            depth_weight=self.depth_weight,
        )

    @classmethod
    def scalar_cpu(cls, *, target_name: str = "c") -> HardwareExprCost:
        """Scalar CPU preset: minimizes multiply count (favors Horner, no FMA)."""
        return cls(
            mul_cost=4.0,
            add_cost=1.0,
            sub_cost=1.0,
            fma_cost=10.0,
            div_cost=12.0,
            pow_cost=16.0,
            depth_weight=0.0,
            prefer_fma=False,
            target_name=target_name,
        )

    @classmethod
    def simd_fma(
        cls, *, target_name: str = "c", depth_weight: float = 0.0
    ) -> HardwareExprCost:
        """SIMD / FMA CPU preset: favors fused multiply-add chains (Horner-FMA)."""
        return cls(
            mul_cost=4.0,
            add_cost=1.0,
            sub_cost=1.0,
            fma_cost=3.5,
            div_cost=12.0,
            pow_cost=16.0,
            depth_weight=depth_weight,
            prefer_fma=True,
            target_name=target_name,
        )

    @classmethod
    def gpu(
        cls, *, target_name: str = "cuda", depth_weight: float = 5.0
    ) -> HardwareExprCost:
        """Wide GPU pipe preset: favors FMA and shallow critical-path Estrin trees."""
        return cls(
            mul_cost=4.0,
            add_cost=1.0,
            sub_cost=1.0,
            fma_cost=3.5,
            div_cost=16.0,
            pow_cost=20.0,
            depth_weight=depth_weight,
            prefer_fma=True,
            target_name=target_name,
        )

    @classmethod
    def for_target(
        cls,
        target: str | TargetCaps = "c",
        *,
        prefer_fma: bool | None = None,
        depth_weight: float | None = None,
    ) -> HardwareExprCost:
        """Derive a calibrated :class:`HardwareExprCost` for ``target``."""
        caps = target if isinstance(target, TargetCaps) else get_target_caps(target)

        if caps.is_gpu:
            use_fma = True if prefer_fma is None else prefer_fma
            dw = 5.0 if depth_weight is None else depth_weight
            return cls(
                mul_cost=4.0,
                add_cost=1.0,
                sub_cost=1.0,
                fma_cost=3.5 if use_fma else 10.0,
                div_cost=16.0,
                floordiv_cost=16.0,
                mod_cost=16.0,
                pow_cost=20.0,
                depth_weight=dw,
                prefer_fma=use_fma,
                target_name=caps.name,
            )

        if caps.is_wasm:
            use_fma = caps.supports_relaxed_simd if prefer_fma is None else prefer_fma
            dw = (
                (1.5 if caps.supports_simd else 0.0)
                if depth_weight is None
                else depth_weight
            )
            return cls(
                mul_cost=4.0,
                add_cost=1.0,
                sub_cost=1.0,
                fma_cost=3.5 if use_fma else 10.0,
                div_cost=14.0,
                floordiv_cost=14.0,
                mod_cost=14.0,
                pow_cost=18.0,
                depth_weight=dw,
                prefer_fma=use_fma,
                target_name=caps.name,
            )

        # CPU targets: default to minimal-multiply Horner unless FMA is requested.
        use_fma = False if prefer_fma is None else prefer_fma
        dw = 0.0 if depth_weight is None else depth_weight
        return cls(
            mul_cost=4.0,
            add_cost=1.0,
            sub_cost=1.0,
            fma_cost=3.5 if use_fma else 10.0,
            div_cost=12.0,
            floordiv_cost=12.0,
            mod_cost=12.0,
            pow_cost=16.0,
            depth_weight=dw,
            prefer_fma=use_fma,
            target_name=caps.name,
        )


# ---------------------------------------------------------------------------
# TermArena <-> EGraph bridge
# ---------------------------------------------------------------------------


def _make_expr_node(
    eg_mod: Any | None, op: str, children: tuple[Any, ...], value: Any = None
) -> Any:
    if eg_mod is not None:
        return eg_mod.Expr(op, children, value)
    return FallbackExpr(op, children, value)


def _fold_binary_expr(eg_mod: Any | None, op: str, items: Sequence[Any]) -> Any:
    acc = items[0]
    for item in items[1:]:
        acc = _make_expr_node(eg_mod, op, (acc, item))
    return acc


def _fold_binary_egraph(
    egraph: Any, enode_cls: Any, op: str, cids: Sequence[int]
) -> int:
    acc = cids[0]
    for cid in cids[1:]:
        acc = egraph.add(enode_cls(op, (acc, cid)))
    return acc


def arena_node_to_egraph_expr(arena: TermArena, root_id: NodeId) -> Any:
    """Convert ``root_id`` in ``arena`` to a standalone E-graph ``Expr``."""
    eg_mod = _load_lanky_egraph()
    order = arena.topological_order(root_id)
    memo: dict[NodeId, Any] = {}

    for nid in order:
        op = arena.op_tags[nid]
        kids = tuple(memo[c] for c in arena.children[nid])
        lit = arena.literals[nid]

        if op is OpTag.CONST:
            node_op = "bool" if isinstance(lit, bool) else "const"
            expr = _make_expr_node(eg_mod, node_op, (), lit)
        elif op is OpTag.VAR:
            expr = _make_expr_node(eg_mod, "var", (), str(lit))
        elif op is OpTag.ADD:
            expr = _fold_binary_expr(eg_mod, "add", kids)
        elif op is OpTag.MUL:
            expr = _fold_binary_expr(eg_mod, "mul", kids)
        elif op is OpTag.SUB:
            expr = _make_expr_node(eg_mod, "sub", (kids[0], kids[1]))
        elif op is OpTag.DIV:
            expr = _make_expr_node(eg_mod, "div", (kids[0], kids[1]))
        elif op is OpTag.FLOORDIV:
            expr = _make_expr_node(eg_mod, "floordiv", (kids[0], kids[1]))
        elif op is OpTag.MOD:
            expr = _make_expr_node(eg_mod, "mod", (kids[0], kids[1]))
        elif op is OpTag.POW:
            expr = _make_expr_node(eg_mod, "pow", (kids[0], kids[1]))
        elif op is OpTag.NEG:
            expr = _make_expr_node(eg_mod, "neg", (kids[0],))
        elif op is OpTag.MIN:
            expr = _fold_binary_expr(eg_mod, "min", kids)
        elif op is OpTag.MAX:
            expr = _fold_binary_expr(eg_mod, "max", kids)
        elif op is OpTag.AND:
            expr = _fold_binary_expr(eg_mod, "and", kids)
        elif op is OpTag.OR:
            expr = _fold_binary_expr(eg_mod, "or", kids)
        elif op is OpTag.NOT:
            expr = _make_expr_node(eg_mod, "not", (kids[0],))
        elif op is OpTag.CMP:
            expr = _make_expr_node(eg_mod, "cmp", (kids[0], kids[1]), str(lit))
        elif op is OpTag.SELECT:
            expr = _make_expr_node(eg_mod, "select", (kids[0], kids[1], kids[2]))
        elif op is OpTag.LOAD:
            agg = _make_expr_node(eg_mod, "var", (), str(lit))
            expr = _make_expr_node(eg_mod, "subscript", (agg, *kids))
        elif op is OpTag.CALL:
            fn_name = str(lit)
            if fn_name == "fma" and len(kids) == 3:
                expr = _make_expr_node(eg_mod, "fma", kids)
            elif fn_name == "abs" and len(kids) == 1:
                expr = _make_expr_node(eg_mod, "abs", kids)
            else:
                expr = _make_expr_node(eg_mod, "call", kids, fn_name)
        elif op is OpTag.LET:
            expr = _make_expr_node(eg_mod, "let", (kids[0], kids[1]), str(lit))
        elif op is OpTag.REDUCE:
            expr = _make_expr_node(eg_mod, "reduce", kids, lit)
        else:
            raise TypeError(f"Unsupported TermArena OpTag for E-graph bridge: {op!r}")

        memo[nid] = expr

    return memo[root_id]


def arena_to_egraph(
    arena: TermArena,
    root_id: NodeId,
    *,
    egraph: Any | None = None,
) -> tuple[Any, int]:
    """Translate ``root_id`` in ``arena`` into an E-graph using topological DAG sharing.

    Returns ``(egraph, root_eclass_id)``. Creates a :class:`lanky.egraph.EGraph`
    when :mod:`lanky.egraph` is available, or a :class:`FallbackEGraph` otherwise.
    """
    eg_mod = _load_lanky_egraph()
    if egraph is None:
        if eg_mod is not None:
            egraph = eg_mod.EGraph()
            enode_cls = eg_mod.ENode
        else:
            egraph = FallbackEGraph()
            enode_cls = FallbackENode
    else:
        enode_cls = (
            FallbackENode if isinstance(egraph, FallbackEGraph) else eg_mod.ENode
        )

    order = arena.topological_order(root_id)
    memo: dict[NodeId, int] = {}

    for nid in order:
        op = arena.op_tags[nid]
        kids = tuple(memo[c] for c in arena.children[nid])
        lit = arena.literals[nid]

        if op is OpTag.CONST:
            node_op = "bool" if isinstance(lit, bool) else "const"
            cid = egraph.add(enode_cls(node_op, (), lit))
        elif op is OpTag.VAR:
            cid = egraph.add(enode_cls("var", (), str(lit)))
        elif op is OpTag.ADD:
            cid = _fold_binary_egraph(egraph, enode_cls, "add", kids)
        elif op is OpTag.MUL:
            cid = _fold_binary_egraph(egraph, enode_cls, "mul", kids)
        elif op is OpTag.SUB:
            cid = egraph.add(enode_cls("sub", (kids[0], kids[1])))
        elif op is OpTag.DIV:
            cid = egraph.add(enode_cls("div", (kids[0], kids[1])))
        elif op is OpTag.FLOORDIV:
            cid = egraph.add(enode_cls("floordiv", (kids[0], kids[1])))
        elif op is OpTag.MOD:
            cid = egraph.add(enode_cls("mod", (kids[0], kids[1])))
        elif op is OpTag.POW:
            cid = egraph.add(enode_cls("pow", (kids[0], kids[1])))
        elif op is OpTag.NEG:
            cid = egraph.add(enode_cls("neg", (kids[0],)))
        elif op is OpTag.MIN:
            cid = _fold_binary_egraph(egraph, enode_cls, "min", kids)
        elif op is OpTag.MAX:
            cid = _fold_binary_egraph(egraph, enode_cls, "max", kids)
        elif op is OpTag.AND:
            cid = _fold_binary_egraph(egraph, enode_cls, "and", kids)
        elif op is OpTag.OR:
            cid = _fold_binary_egraph(egraph, enode_cls, "or", kids)
        elif op is OpTag.NOT:
            cid = egraph.add(enode_cls("not", (kids[0],)))
        elif op is OpTag.CMP:
            cid = egraph.add(enode_cls("cmp", (kids[0], kids[1]), str(lit)))
        elif op is OpTag.SELECT:
            cid = egraph.add(enode_cls("select", (kids[0], kids[1], kids[2])))
        elif op is OpTag.LOAD:
            agg_cid = egraph.add(enode_cls("var", (), str(lit)))
            cid = egraph.add(enode_cls("subscript", (agg_cid, *kids)))
        elif op is OpTag.CALL:
            fn_name = str(lit)
            if fn_name == "fma" and len(kids) == 3:
                cid = egraph.add(enode_cls("fma", kids))
            elif fn_name == "abs" and len(kids) == 1:
                cid = egraph.add(enode_cls("abs", kids))
            else:
                cid = egraph.add(enode_cls("call", kids, fn_name))
        elif op is OpTag.LET:
            cid = egraph.add(enode_cls("let", (kids[0], kids[1]), str(lit)))
        elif op is OpTag.REDUCE:
            cid = egraph.add(enode_cls("reduce", kids, lit))
        else:
            raise TypeError(f"Unsupported TermArena OpTag for E-graph bridge: {op!r}")

        memo[nid] = cid

    return egraph, memo[root_id]


def egraph_to_arena(expr: Any, arena: TermArena) -> NodeId:
    """Intern an E-graph ``Expr`` into ``arena`` and return its :data:`NodeId`."""
    op = expr.op
    kids = expr.children
    val = expr.value

    if op == "bool":
        return arena.const(bool(val))
    if op == "const":
        if isinstance(val, Fraction):
            if val.denominator == 1:
                return arena.const(int(val.numerator))
            return arena.const(float(val))
        return arena.const(val)
    if op == "var":
        return arena.var(str(val))
    if op == "add":
        return arena.add(*(egraph_to_arena(c, arena) for c in kids))
    if op == "sub":
        return arena.sub(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "mul":
        return arena.mul(*(egraph_to_arena(c, arena) for c in kids))
    if op == "div":
        return arena.div(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "floordiv":
        return arena.floordiv(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "mod":
        return arena.mod(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "pow":
        return arena.pow(
            egraph_to_arena(kids[0], arena), egraph_to_arena(kids[1], arena)
        )
    if op == "neg":
        return arena.neg(egraph_to_arena(kids[0], arena))
    if op == "fma":
        return arena.call(
            "fma",
            egraph_to_arena(kids[0], arena),
            egraph_to_arena(kids[1], arena),
            egraph_to_arena(kids[2], arena),
        )
    if op == "min":
        return arena.min_(*(egraph_to_arena(c, arena) for c in kids))
    if op == "max":
        return arena.max_(*(egraph_to_arena(c, arena) for c in kids))
    if op == "and":
        return arena.logical_and(*(egraph_to_arena(c, arena) for c in kids))
    if op == "or":
        return arena.logical_or(*(egraph_to_arena(c, arena) for c in kids))
    if op == "not":
        return arena.logical_not(egraph_to_arena(kids[0], arena))
    if op == "cmp":
        return arena.cmp(
            str(val),
            egraph_to_arena(kids[0], arena),
            egraph_to_arena(kids[1], arena),
        )
    if op == "select":
        return arena.select(
            egraph_to_arena(kids[0], arena),
            egraph_to_arena(kids[1], arena),
            egraph_to_arena(kids[2], arena),
        )
    if op == "subscript":
        if not kids or kids[0].op != "var":
            got = kids[0] if kids else None
            raise TypeError(f"subscript aggregate must be a var node, got {got!r}")
        array_name = str(kids[0].value)
        idx_ids = tuple(egraph_to_arena(c, arena) for c in kids[1:])
        return arena.load(array_name, *idx_ids)
    if op == "abs":
        return arena.call("abs", egraph_to_arena(kids[0], arena))
    if op in ("call", "elementary"):
        return arena.call(str(val), *(egraph_to_arena(c, arena) for c in kids))
    if op == "let":
        return arena.let(
            str(val),
            egraph_to_arena(kids[0], arena),
            egraph_to_arena(kids[1], arena),
        )
    if op == "reduce":
        reduce_op, binders = val
        body_id = egraph_to_arena(kids[0], arena)
        bound_ids = tuple(egraph_to_arena(c, arena) for c in kids[1:])
        bounds = tuple(
            (bound_ids[2 * k], bound_ids[2 * k + 1]) for k in range(len(bound_ids) // 2)
        )
        return arena.reduce(reduce_op, binders, body_id, bounds)

    raise TypeError(f"Unsupported E-graph op for TermArena conversion: {op!r}")


# ---------------------------------------------------------------------------
# E-graph Expr -> lanky.terms / pymbolic dialect emitter (preserves tree shape)
# ---------------------------------------------------------------------------


def _egraph_expr_to_dialect(
    expr: Any, *, dialect: str = "lanky", expand_fma: bool = False
) -> Any:
    """Convert an E-graph ``Expr`` to ``lanky.terms`` or ``pymbolic``."""
    if dialect not in ("lanky", "pymbolic"):
        raise ValueError(f"dialect must be 'lanky' or 'pymbolic', got {dialect!r}")

    import lanky.terms as lt
    import pymbolic.primitives as prim

    use_lanky = dialect == "lanky"

    def _conv(node: Any) -> Any:
        op = node.op
        kids = node.children
        val = node.value

        if op == "bool":
            return bool(val)
        if op == "const":
            if isinstance(val, Fraction):
                return int(val.numerator) if val.denominator == 1 else float(val)
            return val
        if op == "var":
            return lt.Var(str(val)) if use_lanky else prim.Variable(str(val))
        if op == "add":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Add((a, b)) if use_lanky else prim.Sum((a, b))
        if op == "sub":
            a, b = _conv(kids[0]), _conv(kids[1])
            neg_b = lt.Product((-1, b)) if use_lanky else prim.Product((-1, b))
            return lt.Add((a, neg_b)) if use_lanky else prim.Sum((a, neg_b))
        if op == "mul":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Product((a, b)) if use_lanky else prim.Product((a, b))
        if op == "neg":
            a = _conv(kids[0])
            return lt.Product((-1, a)) if use_lanky else prim.Product((-1, a))
        if op == "div":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Quotient(a, b) if use_lanky else prim.Quotient(a, b)
        if op == "floordiv":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.FloorDiv(a, b) if use_lanky else prim.FloorDiv(a, b)
        if op == "mod":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Remainder(a, b) if use_lanky else prim.Remainder(a, b)
        if op == "pow":
            a, b = _conv(kids[0]), _conv(kids[1])
            return lt.Power(a, b) if use_lanky else prim.Power(a, b)
        if op == "fma":
            a, b, c = _conv(kids[0]), _conv(kids[1]), _conv(kids[2])
            if expand_fma:
                prod = lt.Product((a, b)) if use_lanky else prim.Product((a, b))
                return lt.Add((prod, c)) if use_lanky else prim.Sum((prod, c))
            fn = lt.Var("fma") if use_lanky else prim.Variable("fma")
            return lt.Call(fn, (a, b, c)) if use_lanky else prim.Call(fn, (a, b, c))
        if op == "min":
            args = tuple(_conv(c) for c in kids)
            if use_lanky:
                return lt.Extremum("min", args)
            return prim.Call(prim.Variable("min"), args)
        if op == "max":
            args = tuple(_conv(c) for c in kids)
            if use_lanky:
                return lt.Extremum("max", args)
            return prim.Call(prim.Variable("max"), args)
        if op == "and":
            args = tuple(_conv(c) for c in kids)
            return lt.LogicalAnd(args) if use_lanky else prim.LogicalAnd(args)
        if op == "or":
            args = tuple(_conv(c) for c in kids)
            return lt.LogicalOr(args) if use_lanky else prim.LogicalOr(args)
        if op == "not":
            a = _conv(kids[0])
            return lt.LogicalNot(a) if use_lanky else prim.LogicalNot(a)
        if op == "cmp":
            a, b = _conv(kids[0]), _conv(kids[1])
            return (
                lt.Comparison(a, str(val), b)
                if use_lanky
                else prim.Comparison(a, str(val), b)
            )
        if op == "select":
            if use_lanky:
                from loopty.ir.expr import Select

                return Select(_conv(kids[0]), _conv(kids[1]), _conv(kids[2]))
            return prim.If(_conv(kids[0]), _conv(kids[1]), _conv(kids[2]))
        if op == "subscript":
            agg = _conv(kids[0])
            idx_items = tuple(_conv(c) for c in kids[1:])
            idx = idx_items[0] if len(idx_items) == 1 else idx_items
            return lt.Subscript(agg, idx) if use_lanky else prim.Subscript(agg, idx)
        if op == "abs":
            a = _conv(kids[0])
            if use_lanky:
                return lt.Abs(a)
            return prim.Call(prim.Variable("abs"), (a,))
        if op in ("call", "elementary"):
            fn_name = str(val)
            args = tuple(_conv(c) for c in kids)
            if use_lanky and fn_name in lt.ELEMENTARY_FUNCTIONS and len(args) == 1:
                return lt.Elementary(fn_name, args[0])
            fn = lt.Var(fn_name) if use_lanky else prim.Variable(fn_name)
            return lt.Call(fn, args) if use_lanky else prim.Call(fn, args)
        if op == "let":
            fn = lt.Var("let") if use_lanky else prim.Variable("let")
            v = lt.Var(str(val)) if use_lanky else prim.Variable(str(val))
            args = (v, _conv(kids[0]), _conv(kids[1]))
            return lt.Call(fn, args) if use_lanky else prim.Call(fn, args)
        if op == "reduce":
            reduce_op, binders = val
            fn_name = f"reduce_{reduce_op}"
            fn = lt.Var(fn_name) if use_lanky else prim.Variable(fn_name)
            bvars = tuple(lt.Var(b) if use_lanky else prim.Variable(b) for b in binders)
            args = (*bvars, *(_conv(c) for c in kids))
            return lt.Call(fn, args) if use_lanky else prim.Call(fn, args)

        raise TypeError(f"Unsupported E-graph op for dialect {dialect!r}: {op!r}")

    return _conv(expr)


# ---------------------------------------------------------------------------
# Rule packs (verified rules with mandatory lemma_ref)
# ---------------------------------------------------------------------------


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
    eg_mod = _load_lanky_egraph()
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
    eg_mod = _load_lanky_egraph()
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


# ---------------------------------------------------------------------------
# Sound alpha-abstraction & verification helpers (handles Subscript/Call atoms)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Fallback algebraic optimizer & verifier (for lanky 0.12.x without lanky.egraph)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Public result dataclasses
# ---------------------------------------------------------------------------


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
        """
        from loopty.schedule.rewrites import (
            derived,
            evidence_of,
            made_kernel,
            replaced,
            rewritten,
        )

        if (
            getattr(self.original_kernel, "term", None) is not self.term
            and evidence_of(self.term) is None
        ):
            summary = (
                f"proof-carrying e-graph optimization ({self.backend}, "
                f"target={self.target})"
            )
            try:
                record = replaced(self.original_term, self.term, "egraph_opt", summary)
                rewritten(self.original_term, self.term, record)
            except Exception:
                derived(self.term, self.original_kernel, by="egraph_opt")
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


# ---------------------------------------------------------------------------
# Core optimization entry points
# ---------------------------------------------------------------------------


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

    eg_mod = _load_lanky_egraph()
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
