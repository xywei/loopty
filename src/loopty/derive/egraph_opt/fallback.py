# SPDX-License-Identifier: MIT
"""Lazy ``lanky.egraph`` loader and minimal verified fallback E-graph types."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import (
    Any,
    Literal,
)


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
    return _get_lanky_egraph() is not None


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


def _get_lanky_egraph() -> Any | None:
    """Resolve ``_load_lanky_egraph`` via package attr so monkeypatching works."""
    pkg = sys.modules.get(__package__ or "")
    loader = (
        getattr(pkg, "_load_lanky_egraph", _load_lanky_egraph)
        if pkg is not None
        else _load_lanky_egraph
    )
    return loader()
