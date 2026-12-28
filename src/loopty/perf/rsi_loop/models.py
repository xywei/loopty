# SPDX-License-Identifier: MIT
"""Data models, cost model, and structural hashing for ``loopty.perf.rsi_loop``."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import sys
from dataclasses import dataclass
from typing import Any, Literal

from loopty.backends.protocol import TargetCaps
from loopty.ir.arena import (
    NodeId,
    OpTag,
    TermArena,
)
from loopty.ir.lir import LIRKernel

# ---------------------------------------------------------------------------
# Environment / Optional lanky.egraph Detection
# ---------------------------------------------------------------------------


def has_lanky_egraph() -> bool:
    """Return True when ``lanky.egraph`` is importable in the current environment."""
    try:
        return importlib.util.find_spec("lanky.egraph") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _load_lanky_egraph() -> Any | None:
    """Lazily import ``lanky.egraph`` if available, returning ``None`` otherwise."""
    if not _effective_has_lanky_egraph():
        return None
    try:
        return importlib.import_module("lanky.egraph")
    except ImportError:
        return None


def _effective_has_lanky_egraph() -> bool:
    """Invoke ``has_lanky_egraph`` via package facade so monkeypatches apply."""
    pkg = sys.modules.get("loopty.perf.rsi_loop")
    fn = (
        getattr(pkg, "has_lanky_egraph", has_lanky_egraph)
        if pkg is not None
        else has_lanky_egraph
    )
    return bool(fn())


def _effective_load_lanky_egraph() -> Any | None:
    """Invoke ``_load_lanky_egraph`` via package facade so monkeypatches apply."""
    pkg = sys.modules.get("loopty.perf.rsi_loop")
    fn = (
        getattr(pkg, "_load_lanky_egraph", _load_lanky_egraph)
        if pkg is not None
        else _load_lanky_egraph
    )
    return fn()


# ---------------------------------------------------------------------------
# Lightweight Fallback Proof Types (for environments without lanky.egraph)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FallbackProofStep:
    """One recorded algebraic rewrite step when ``lanky.egraph`` is unavailable."""

    before: str
    after: str
    rule_name: str
    lemma_ref: str
    direction: Literal["forward", "backward"] = "forward"

    def format(self) -> str:
        arrow = "->" if self.direction == "forward" else "<-"
        return (
            f"{self.before} == {self.after}  "
            f"[{self.rule_name} ({arrow}) | {self.lemma_ref}]"
        )


@dataclass(frozen=True)
class FallbackEquivalenceProof:
    """Lightweight proof certificate produced when ``lanky.egraph`` is unavailable."""

    source: str
    target: str
    steps: tuple[FallbackProofStep, ...]
    lemmas_used: frozenset[str]
    backend: str = "arena-fallback"

    def __len__(self) -> int:
        return len(self.steps)

    def format(self) -> str:
        lines = [f"Proof ({self.backend}): {self.source} == {self.target}"]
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
class FallbackProofVerification:
    """Outcome of verifying a :class:`FallbackEquivalenceProof`."""

    verified: bool
    status: str
    oracle: str
    steps_checked: int
    lemmas_used: frozenset[str]
    detail: str = ""

    def __bool__(self) -> bool:
        return self.verified


# ---------------------------------------------------------------------------
# Core Tiered RSI Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tier0Metrics:
    """Detailed Tier 0 analytical cost metrics for a single arena DAG root."""

    total_cost: float
    op_cost: float
    mul_count: int
    add_count: int
    fma_count: int
    pow_count: int
    div_count: int
    load_count: int
    node_count: int
    depth: int


@dataclass(frozen=True)
class RSICostModel:
    """``TargetCaps``-aware analytical cost model over :class:`TermArena` DAGs."""

    mul_weight: float = 4.0
    add_weight: float = 1.0
    sub_weight: float = 1.0
    div_weight: float = 12.0
    pow_weight: float = 18.0
    fma_weight: float = 3.5
    neg_weight: float = 0.5
    load_weight: float = 1.0
    call_weight: float = 8.0
    depth_weight: float = 0.35
    fma_supported: bool = True

    @classmethod
    def for_target_caps(cls, caps: TargetCaps) -> RSICostModel:
        """Build a cost model tuned to ``caps``."""
        if caps.is_gpu:
            return cls(
                mul_weight=3.0,
                add_weight=1.0,
                sub_weight=1.0,
                div_weight=16.0,
                pow_weight=24.0,
                fma_weight=2.5,
                neg_weight=0.5,
                load_weight=2.0,
                call_weight=10.0,
                depth_weight=0.25,
                fma_supported=True,
            )
        if caps.is_wasm:
            fma_ok = bool(caps.supports_relaxed_simd)
            return cls(
                mul_weight=4.0,
                add_weight=1.0,
                sub_weight=1.0,
                div_weight=14.0,
                pow_weight=20.0,
                fma_weight=3.5 if fma_ok else 5.0,
                neg_weight=0.5,
                load_weight=1.25,
                call_weight=10.0,
                depth_weight=0.4,
                fma_supported=fma_ok,
            )
        return cls(
            mul_weight=4.0,
            add_weight=1.0,
            sub_weight=1.0,
            div_weight=12.0,
            pow_weight=18.0,
            fma_weight=3.5,
            neg_weight=0.5,
            load_weight=1.0,
            call_weight=8.0,
            depth_weight=0.35,
            fma_supported=True,
        )

    def score(self, arena: TermArena, root_id: NodeId) -> Tier0Metrics:
        """Score the unique reachable DAG of ``root_id`` in ``arena``."""
        order = arena.topological_order(root_id)
        op_cost = 0.0
        mul_count = 0
        add_count = 0
        fma_count = 0
        pow_count = 0
        div_count = 0
        load_count = 0

        op_tags = arena.op_tags
        children = arena.children
        literals = arena.literals

        for nid in order:
            op = op_tags[nid]
            arity = len(children[nid])
            if op is OpTag.MUL:
                ops = max(arity - 1, 1)
                mul_count += ops
                op_cost += ops * self.mul_weight
            elif op is OpTag.ADD:
                ops = max(arity - 1, 1)
                add_count += ops
                op_cost += ops * self.add_weight
            elif op is OpTag.SUB:
                add_count += 1
                op_cost += self.sub_weight
            elif op is OpTag.NEG:
                op_cost += self.neg_weight
            elif op in (OpTag.DIV, OpTag.FLOORDIV, OpTag.MOD):
                div_count += 1
                op_cost += self.div_weight
            elif op is OpTag.POW:
                pow_count += 1
                op_cost += self.pow_weight
            elif op is OpTag.LOAD:
                load_count += 1
                op_cost += self.load_weight
            elif op is OpTag.CALL:
                if literals[nid] == "fma":
                    fma_count += 1
                    op_cost += self.fma_weight
                else:
                    op_cost += self.call_weight
            elif op in (OpTag.MIN, OpTag.MAX):
                ops = max(arity - 1, 1)
                op_cost += ops * self.add_weight
            elif op is OpTag.SELECT:
                op_cost += self.add_weight

        depth = arena.depth(root_id)
        total_cost = op_cost + self.depth_weight * depth
        return Tier0Metrics(
            total_cost=total_cost,
            op_cost=op_cost,
            mul_count=mul_count,
            add_count=add_count,
            fma_count=fma_count,
            pow_count=pow_count,
            div_count=div_count,
            load_count=load_count,
            node_count=len(order),
            depth=depth,
        )


@dataclass(frozen=True)
class RSICandidate:
    """One candidate kernel/expression variant tracked through the 4-tier loop."""

    candidate_id: str
    arena_root_id: NodeId
    expr: Any
    lir_kernel: LIRKernel | None = None
    target: str = "c"
    tier0_cost: float = 0.0
    structural_hash: str = ""
    proof_certificate: Any = None
    compiled_parity_err: float | None = None
    median_us: float | None = None
    strategy: str = "baseline"
    mul_count: int = 0
    add_count: int = 0
    fma_count: int = 0
    pow_count: int = 0
    depth: int = 0
    proof_verified: bool | None = None


@dataclass(frozen=True)
class Tier1CacheEntry:
    """Cached Tier 1 lowering, verification, and compatibility gate result."""

    structural_hash: str
    target: str
    lir_kernel: LIRKernel | None
    verify_errors: tuple[str, ...]
    compat_errors: tuple[str, ...]
    passed: bool
    emitted_source: str | None = None


@dataclass(frozen=True)
class RSIReport:
    """Structured summary of a full 4-tier :class:`TieredRSIOptimizer` run."""

    target: str
    baseline: RSICandidate
    winner: RSICandidate
    candidates: tuple[RSICandidate, ...]
    total_candidates_explored: int
    unique_arena_candidates: int
    deduplicated_at_tier0: int
    pruned_at_tier0: int
    tier1_passed: int
    tier1_failed: int
    tier1_cache_hits: int
    tier1_cache_misses: int
    tier2_verified: int
    tier2_failed: int
    tier3_proof_attached: bool
    tier3_proof_verified: bool
    proof_verification: Any
    cost_reduction_ratio: float
    mul_reduction_ratio: float
    speedup: float | None
    tier0_us: float
    tier1_ms: float
    tier2_ms: float
    tier3_ms: float
    used_egraph: bool


# ---------------------------------------------------------------------------
# Canonical Structural Hashing over TermArena
# ---------------------------------------------------------------------------

_COMMUTATIVE_OPS = frozenset(
    {OpTag.ADD, OpTag.MUL, OpTag.MIN, OpTag.MAX, OpTag.AND, OpTag.OR}
)


def _canonical_literal_tag(op: OpTag, lit: Any) -> str:
    if op is OpTag.CONST:
        if isinstance(lit, bool):
            return f"bool:{int(lit)}"
        if isinstance(lit, int):
            return f"int:{lit}"
        if isinstance(lit, float):
            if math.isnan(lit):
                return "float:nan"
            if lit == 0.0:
                sign = "-" if math.copysign(1.0, lit) < 0 else "+"
                return f"float:{sign}0.0"
            return f"float:{lit.hex()}"
    return repr(lit)


def structural_hash_arena(
    arena: TermArena,
    root_id: NodeId,
    *,
    context_tag: str = "",
) -> str:
    """Return an insertion-order-independent SHA-256 structural hash for ``root_id``."""
    memo: dict[NodeId, str] = {}
    op_tags = arena.op_tags
    children = arena.children
    literals = arena.literals

    for nid in arena.topological_order(root_id):
        op = op_tags[nid]
        lit = literals[nid]
        child_hashes = [memo[c] for c in children[nid]]
        if op in _COMMUTATIVE_OPS or (op is OpTag.CMP and lit in ("==", "!=")):
            child_hashes.sort()
        payload = (
            f"{int(op)}|{_canonical_literal_tag(op, lit)}|{','.join(child_hashes)}"
        )
        memo[nid] = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    root_hash = memo[root_id]
    if not context_tag:
        return root_hash
    combined = f"{context_tag}|{root_hash}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()
