# SPDX-License-Identifier: MIT
"""Target-aware hardware expression cost model for E-graph extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from loopty.backends.protocol import (
    TargetCaps,
    get_target_caps,
)
from loopty.ir.arena import (
    NodeId,
    TermArena,
)

from .bridge import arena_node_to_egraph_expr
from .fallback import _get_lanky_egraph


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
        eg_mod = _get_lanky_egraph()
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
