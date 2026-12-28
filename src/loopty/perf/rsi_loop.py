# SPDX-License-Identifier: MIT
"""Tiered RSI Micro-Optimizer Loop (Phase 3C, RFC #971).

Bridges :class:`~loopty.ir.arena.TermArena`,
:class:`~loopty.backends.protocol.BackendRegistry` /
:class:`~loopty.backends.protocol.TargetCaps`,
zero-``loopy`` :mod:`~loopty.ir.lir` lowering & multi-target emission, and
optional :mod:`lanky.egraph` equality saturation into a fast, proof-carrying
4-tier optimization loop:

- **Tier 0 (µs — Flat-Arena Screening)**: Interns candidate algebraic rewrites
  into :class:`~loopty.ir.arena.TermArena`, deduplicates via $O(1)$ ``NodeId``
  hash-consing, scores every unique DAG under a :class:`TargetCaps`-aware
  analytical cost model, and Pareto-prunes to top-$K$ candidates.
- **Tier 1 (ms — Structural Cache & Verifier Gate)**: Lowers surviving
  candidates via :func:`~loopty.ir.lir.lower_term_to_lir`, checks
  :func:`~loopty.ir.lir.verify_lir` +
  :func:`~loopty.backends.lir_emitters.validate_target_compatibility`, and
  caches verified ``(structural_hash, target)`` entries across RSI iterations.
- **Tier 2 (ms — Zero-``loopy`` Compiled C99 Parity & Micro-Bench)**: Emits
  standalone C99 via :func:`~loopty.ir.lir.emit_c`, compiles with host
  ``cc -O2``, verifies numerical parity against reference inputs, and
  benchmarks surviving candidates.
- **Tier 3 (Proof Receipt)**: Attaches a verified
  :class:`lanky.egraph.EquivalenceProof` (checked via
  :func:`lanky.egraph.verify_proof_with_lanky`) when ``lanky.egraph`` is
  available, or a lightweight pure-Python fallback proof certificate verified
  via exact algebra when running against older ``lanky`` releases.

Design invariants:
- **Zero** ``loopy`` imports anywhere in this module.
- **Zero** eager ``islpy``, ``lanky``, ``pymbolic``, ``numpy``, or ``pyopencl``
  imports at module load time.
"""

from __future__ import annotations

import atexit
import ctypes
import dataclasses
import hashlib
import importlib
import importlib.util
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from loopty.backends.lir_emitters import (
    emit_for_target,
    validate_target_compatibility,
)
from loopty.backends.protocol import (
    DEFAULT_REGISTRY,
    BackendRegistry,
    TargetCaps,
)
from loopty.ir.arena import NodeId, OpTag, TermArena
from loopty.ir.lir import (
    LIRKernel,
    LIRParam,
    emit_c,
    lower_term_to_lir,
    verify_lir,
)

__all__ = [
    "FallbackEquivalenceProof",
    "FallbackProofStep",
    "FallbackProofVerification",
    "RSICandidate",
    "RSICostModel",
    "RSIReport",
    "Tier0Metrics",
    "Tier1CacheEntry",
    "TieredRSIOptimizer",
    "has_lanky_egraph",
    "structural_hash_arena",
]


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
    if not has_lanky_egraph():
        return None
    try:
        return importlib.import_module("lanky.egraph")
    except ImportError:
        return None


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
    eg_mod = _load_lanky_egraph()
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


# ---------------------------------------------------------------------------
# Term Extraction / Synthesis Helpers (Lazy islpy / loopty.ir.term)
# ---------------------------------------------------------------------------


def _extract_term_and_stmt(
    target_spec: Any,
    arena: TermArena,
    cost_model: RSICostModel,
    *,
    stmt_index: int | None = None,
    array_vars: Sequence[str] | None = None,
) -> tuple[Any, int, NodeId, str]:
    """Normalize ``@kernel`` / ``Term`` / expr into ``(term, idx, root, ctx)``."""
    term = getattr(target_spec, "term", target_spec)
    if hasattr(term, "stmts") and hasattr(term, "params"):
        stmts = term.stmts
        if not stmts:
            raise ValueError(f"Term {getattr(term, 'name', '')!r} has no statements")
        if stmt_index is not None:
            idx = stmt_index
            root_id = arena.intern_expr(stmts[idx].expr)
        else:
            best_idx = 0
            best_cost = -1.0
            best_root: NodeId = 0
            for pos, st in enumerate(stmts):
                try:
                    nid = arena.intern_expr(st.expr)
                    sc = cost_model.score(arena, nid).total_cost
                except TypeError:
                    continue
                if sc > best_cost:
                    best_cost = sc
                    best_idx = pos
                    best_root = nid
            idx = best_idx
            root_id = best_root
        ctx_tag = _term_context_signature(term, idx, arena)
        return term, idx, root_id, ctx_tag

    # Bare expression (lanky.terms / pymbolic / NodeId): wrap into a 1D Term.
    if isinstance(target_spec, int) and not isinstance(target_spec, bool):
        root_id = target_spec
    else:
        root_id = arena.intern_expr(target_spec)
    synthesized_term, rewritten_root = _synthesize_1d_term(
        arena, root_id, array_vars=array_vars
    )
    ctx_tag = _term_context_signature(synthesized_term, 0, arena)
    return synthesized_term, 0, rewritten_root, ctx_tag


def _term_context_signature(term: Any, stmt_idx: int, arena: TermArena) -> str:
    """Stable hash of everything in ``term`` outside ``stmts[stmt_idx].expr``."""
    parts: list[str] = [
        f"name={term.name}",
        f"sizes={term.sizes!r}",
        f"stmt_idx={stmt_idx}",
    ]
    for pname, ptype in term.params:
        parts.append(f"param:{pname}={ptype!r}")
    for pos, st in enumerate(term.stmts):
        parts.append(
            f"stmt[{pos}]:id={st.id}|inames={st.inames!r}|dom={st.domain}|"
            f"assignee={st.assignee!r}|guard={st.guard!r}"
        )
        if pos != stmt_idx:
            try:
                other_nid = arena.intern_expr(st.expr)
                other_hash = structural_hash_arena(arena, other_nid)
                parts.append(f"other_expr[{pos}]={other_hash}")
            except TypeError:
                parts.append(f"other_expr[{pos}]={st.expr!r}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _synthesize_1d_term(
    arena: TermArena,
    root_id: NodeId,
    *,
    array_vars: Sequence[str] | None = None,
) -> tuple[Any, NodeId]:
    """Wrap a pure scalar expression into a 1D vectorized ``Term`` over ``0..n``."""
    import islpy as isl
    import lanky.terms as lt
    from lanky.prelude import Real

    from loopty.ir.term import Access, ArrType, Stmt, Term

    # Collect free variables & loads.
    free_vars: list[str] = []
    seen_vars: set[str] = set()
    existing_loads: set[str] = set()
    for nid in arena.topological_order(root_id):
        op = arena.op_tags[nid]
        if op is OpTag.VAR:
            name = str(arena.literals[nid])
            if name not in seen_vars:
                seen_vars.add(name)
                free_vars.append(name)
        elif op is OpTag.LOAD:
            existing_loads.add(str(arena.literals[nid]))

    # Choose which variables become 1D input arrays.
    if array_vars is not None:
        arr_set = set(array_vars)
    elif existing_loads:
        arr_set = set(existing_loads)
    else:
        # Default: vectorize 'x' if present, else the last variable in the expr.
        if "x" in seen_vars:
            arr_set = {"x"}
        elif free_vars:
            arr_set = {free_vars[0]}
        else:
            arr_set = set()

    # Rewrite chosen scalar vars -> load(v, var("i")) in arena if no loads yet.
    rewritten_root = root_id
    if not existing_loads and arr_set:
        i_var = arena.var("i")
        remap: dict[NodeId, NodeId] = {}
        for nid in arena.topological_order(root_id):
            op = arena.op_tags[nid]
            kids = tuple(remap[c] for c in arena.children[nid])
            lit = arena.literals[nid]
            if op is OpTag.VAR and str(lit) in arr_set:
                remap[nid] = arena.load(str(lit), i_var)
            elif kids == arena.children[nid]:
                remap[nid] = nid
            else:
                remap[nid] = _rebuild_node(arena, op, kids, lit)
        rewritten_root = remap[root_id]

    out_name = "y"
    while out_name in seen_vars or out_name in arr_set or out_name == "n":
        out_name += "_out"

    size_name = "n"
    while size_name in seen_vars or size_name in arr_set or size_name == out_name:
        size_name += "_sz"

    params: list[tuple[str, Any]] = []
    for v in sorted(arr_set):
        params.append((v, ArrType((lt.Var(size_name),), Real, (False,))))
    params.append((out_name, ArrType((lt.Var(size_name),), Real, (False,))))
    for v in sorted(seen_vars - arr_set - {"i"}):
        params.append((v, Real))

    expr_lanky = arena.to_expr(rewritten_root, dialect="lanky")
    stmt = Stmt(
        id="S0",
        inames=("i",),
        domain=isl.Set(f"[{size_name}] -> {{ [i] : 0 <= i < {size_name} }}"),
        assignee=Access(out_name, (lt.Var("i"),)),
        expr=expr_lanky,
        kind="assign",
        guard=None,
        where="rsi_loop",
        order=(0, 0),
    )
    term = Term(
        name="rsi_expr_kernel",
        params=tuple(params),
        sizes=(size_name,),
        stmts=(stmt,),
        post=None,
    )
    return term, rewritten_root


def _replace_term_stmt_expr(term: Any, stmt_idx: int, new_expr: Any) -> Any:
    """Return a copy of ``term`` with ``stmts[stmt_idx].expr`` replaced."""
    old_stmts = list(term.stmts)
    old_stmts[stmt_idx] = dataclasses.replace(old_stmts[stmt_idx], expr=new_expr)
    return dataclasses.replace(term, stmts=tuple(old_stmts))


# ---------------------------------------------------------------------------
# Tier 2 Compilation, Execution, Parity & Micro-Benchmarking Helpers
# ---------------------------------------------------------------------------

_SCALAR_CTYPES: dict[str, Any] = {
    "f64": ctypes.c_double,
    "f32": ctypes.c_float,
    "i64": ctypes.c_int64,
    "i32": ctypes.c_int32,
    "u64": ctypes.c_uint64,
    "u32": ctypes.c_uint32,
    "bool": ctypes.c_bool,
}

_SCALAR_NUMPY_DTYPES: dict[str, str] = {
    "f64": "float64",
    "f32": "float32",
    "i64": "int64",
    "i32": "int32",
    "u64": "uint64",
    "u32": "uint32",
    "bool": "bool",
}


def _find_c_compiler(preferred: str | None = None) -> str | None:
    if preferred:
        found = shutil.which(preferred)
        if found is not None:
            return found
    env_cc = os.environ.get("CC", "").strip()
    if env_cc:
        found = shutil.which(env_cc)
        if found is not None:
            return found
    for cand in ("cc", "gcc", "clang"):
        found = shutil.which(cand)
        if found is not None:
            return found
    return None


def _merge_c99_units(sources: Sequence[str]) -> str:
    """Combine standalone ``emit_c()`` outputs into one C99 translation unit."""
    includes: list[str] = []
    seen_includes: set[str] = set()
    helpers: list[str] = []
    seen_helpers: set[str] = set()
    bodies: list[str] = []

    for src in sources:
        lines = src.splitlines()
        idx = 0
        n = len(lines)
        while idx < n:
            line = lines[idx]
            if line.startswith("#include "):
                if line not in seen_includes:
                    seen_includes.add(line)
                    includes.append(line)
                idx += 1
                continue
            if line.startswith("static inline "):
                block = [line]
                idx += 1
                while idx < n:
                    block.append(lines[idx])
                    if lines[idx] == "}":
                        idx += 1
                        break
                    idx += 1
                if line not in seen_helpers:
                    seen_helpers.add(line)
                    helpers.append("\n".join(block))
                continue
            if line.startswith("/* Generated by loopty.ir.lir.emit_c"):
                idx += 1
                continue
            if not line.strip():
                idx += 1
                continue
            # Remainder of this source is the kernel function definition.
            bodies.append("\n".join(lines[idx:]))
            break

    sections: list[str] = [
        "/* Batched C99 unit emitted via loopty.ir.lir.emit_c (zero-loopy) */",
        *includes,
        "",
    ]
    for helper in helpers:
        sections.append(helper)
        sections.append("")
    for body in bodies:
        sections.append(body)
        sections.append("")
    return "\n".join(sections)


def _compile_c99_shared(
    c_source: str,
    build_dir: Path,
    stem: str,
    cc: str,
) -> ctypes.CDLL:
    src_path = build_dir / f"{stem}.c"
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = build_dir / f"lib{stem}{suffix}"
    if not lib_path.exists():
        src_path.write_text(c_source, encoding="utf-8")
        cmd = [
            cc,
            "-std=c99",
            "-O2",
            "-shared",
            "-fPIC",
            str(src_path),
            "-o",
            str(lib_path),
            "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"C99 compilation failed ({res.returncode}):\n{res.stderr}\n"
                f"SOURCE:\n{c_source}"
            )
    return ctypes.CDLL(str(lib_path))


def _resolve_static_shape(
    param: LIRParam,
    scalar_env: Mapping[str, int],
    default_size: int,
) -> tuple[int, ...]:
    from loopty.ir.lir import LIRBinary, LIRConst, LIRVar

    def eval_dim(expr: Any) -> int:
        if isinstance(expr, LIRConst):
            return int(expr.value)
        if isinstance(expr, LIRVar):
            return int(scalar_env.get(expr.name, default_size))
        if isinstance(expr, LIRBinary):
            lv = eval_dim(expr.left)
            rv = eval_dim(expr.right)
            if expr.op == "+":
                return lv + rv
            if expr.op == "-":
                return lv - rv
            if expr.op == "*":
                return lv * rv
        return default_size

    return tuple(max(eval_dim(d), 1) for d in param.shape)


def _prepare_tier2_call_args(
    kernel: LIRKernel,
    user_inputs: Mapping[str, Any] | None,
    *,
    sample_size: int,
    seed: int,
) -> tuple[list[Any], dict[str, Any], list[Any]]:
    """Build ctypes ``argtypes``, concrete buffer/scalar dict, and output names."""
    import numpy as np

    rng = np.random.default_rng(seed)
    inputs = dict(user_inputs) if user_inputs else {}

    # Pass 1: infer scalar integer sizes from any user-provided arrays.
    inferred_sizes: dict[str, int] = {}
    for p in kernel.params:
        if p.is_buffer and p.name in inputs:
            arr = np.asarray(inputs[p.name])
            for ax_expr, dim_len in zip(p.shape, arr.shape, strict=False):
                if hasattr(ax_expr, "name"):
                    inferred_sizes.setdefault(ax_expr.name, int(dim_len))

    # Populate scalar values first so output buffer shapes can reference them.
    scalar_vals: dict[str, Any] = {}
    int_env: dict[str, int] = dict(inferred_sizes)
    for p in kernel.params:
        if p.is_buffer:
            continue
        if p.name in inputs:
            val = inputs[p.name]
        elif p.dtype.is_int:
            val = int_env.get(p.name, sample_size)
        elif p.dtype.is_float:
            val = float(rng.uniform(-1.5, 1.5))
        else:
            val = True
        scalar_vals[p.name] = val
        if p.dtype.is_int and not isinstance(val, bool):
            int_env[p.name] = int(val)

    # Build buffers and ctypes argtypes.
    argtypes: list[Any] = []
    values: dict[str, Any] = {}
    output_names: list[str] = []

    for p in kernel.params:
        ctype = _SCALAR_CTYPES[p.dtype.scalar]
        if p.is_buffer:
            argtypes.append(ctypes.POINTER(ctype))
            np_dtype = np.dtype(_SCALAR_NUMPY_DTYPES[p.dtype.scalar])
            if p.name in inputs:
                arr = np.ascontiguousarray(inputs[p.name], dtype=np_dtype)
                if not p.readonly:
                    arr = arr.copy()
            else:
                shape = _resolve_static_shape(p, int_env, sample_size)
                if p.readonly:
                    if p.dtype.is_float:
                        arr = rng.uniform(-1.5, 1.5, size=shape).astype(np_dtype)
                    elif p.dtype.is_int:
                        arr = rng.integers(0, 8, size=shape).astype(np_dtype)
                    else:
                        arr = rng.integers(0, 2, size=shape).astype(np_dtype)
                    arr = np.ascontiguousarray(arr)
                else:
                    arr = np.zeros(shape, dtype=np_dtype)
            values[p.name] = arr
            if not p.readonly:
                output_names.append(p.name)
        else:
            argtypes.append(ctype)
            val = scalar_vals[p.name]
            values[p.name] = ctype(val)

    return argtypes, values, output_names


def _invoke_c_kernel(
    fn: Any,
    kernel: LIRKernel,
    argtypes: Sequence[Any],
    base_values: Mapping[str, Any],
    output_names: Sequence[str],
) -> dict[str, Any]:
    """Execute ``fn`` on fresh copies of output buffers and return output arrays."""
    fn.argtypes = list(argtypes)
    fn.restype = None

    call_args: list[Any] = []
    outputs: dict[str, Any] = {}
    out_set = set(output_names)

    for p in kernel.params:
        val = base_values[p.name]
        if p.is_buffer:
            ctype = _SCALAR_CTYPES[p.dtype.scalar]
            arr = val.copy() if p.name in out_set else val
            if p.name in out_set:
                arr.fill(0)
                outputs[p.name] = arr
            call_args.append(arr.ctypes.data_as(ctypes.POINTER(ctype)))
        else:
            call_args.append(val)

    fn(*call_args)
    return outputs


def _benchmark_c_kernel(
    fn: Any,
    kernel: LIRKernel,
    argtypes: Sequence[Any],
    base_values: Mapping[str, Any],
    output_names: Sequence[str],
    *,
    warmup: int,
    repeats: int,
) -> float:
    """Measure median execution latency in microseconds."""
    fn.argtypes = list(argtypes)
    fn.restype = None

    out_set = set(output_names)
    buffers: list[Any] = []
    call_args: list[Any] = []
    for p in kernel.params:
        val = base_values[p.name]
        if p.is_buffer:
            ctype = _SCALAR_CTYPES[p.dtype.scalar]
            arr = val.copy() if p.name in out_set else val
            buffers.append(arr)
            call_args.append(arr.ctypes.data_as(ctypes.POINTER(ctype)))
        else:
            call_args.append(val)

    for _ in range(max(warmup, 1)):
        fn(*call_args)

    # Calibrate batch size so each timing sample spans >= 200 us.
    t0 = time.perf_counter_ns()
    fn(*call_args)
    single_ns = max(time.perf_counter_ns() - t0, 1)
    batch = max(1, min(4000, int(200_000 // single_ns)))

    samples_us: list[float] = []
    for _ in range(max(repeats, 3)):
        ts = time.perf_counter_ns()
        for _ in range(batch):
            fn(*call_args)
        elapsed_ns = time.perf_counter_ns() - ts
        samples_us.append((elapsed_ns / batch) / 1_000.0)

    # Keep buffers alive through the benchmark.
    _ = buffers
    return float(statistics.median(samples_us))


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
    eg_mod = _load_lanky_egraph()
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


# ---------------------------------------------------------------------------
# TieredRSIOptimizer: 4-Tier Screening, Caching, Parity & Proof Loop
# ---------------------------------------------------------------------------


class TieredRSIOptimizer:
    """4-tier proof-carrying RSI micro-optimizer loop over ``TermArena`` + ``LIR``.

    Tiers:
    - **Tier 0 (µs)**: Flat-arena hash-consing deduplication + ``TargetCaps``-aware
      analytical scoring + Pareto top-$K$ pruning.
    - **Tier 1 (ms)**: Direct zero-``loopy`` ``lower_term_to_lir()`` +
      ``verify_lir()`` + ``validate_target_compatibility()``, memoized across
      iterations by ``(structural_hash, target)``.
    - **Tier 2 (ms)**: Zero-``loopy`` ``emit_c()`` + host ``cc -O2`` compilation,
      exact numerical parity verification, and latency micro-benchmarking.
    - **Tier 3**: Proof-carrying receipt via ``lanky.egraph.EquivalenceProof`` +
      ``verify_proof_with_lanky`` (or lightweight fallback proof adapter when
      ``lanky.egraph`` is not installed).
    """

    def __init__(
        self,
        *,
        target: str = "c",
        registry: BackendRegistry | None = None,
        cost_model: RSICostModel | None = None,
        top_k: int = 8,
        parity_rtol: float = 1e-13,
        parity_atol: float = 1e-13,
        bench_repeats: int = 15,
        bench_warmup: int = 3,
        egraph_max_iters: int = 8,
        egraph_max_nodes: int = 1500,
        use_egraph: bool = True,
        selection_policy: Literal["hybrid", "cost", "latency"] = "hybrid",
        cc: str | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        self.registry: BackendRegistry = (
            DEFAULT_REGISTRY if registry is None else registry
        )
        self.target: str = target
        self.target_caps: TargetCaps = self.registry.caps(target)
        self.cost_model: RSICostModel = (
            RSICostModel.for_target_caps(self.target_caps)
            if cost_model is None
            else cost_model
        )
        self.top_k: int = top_k
        self.parity_rtol: float = parity_rtol
        self.parity_atol: float = parity_atol
        self.bench_repeats: int = bench_repeats
        self.bench_warmup: int = bench_warmup
        self.egraph_max_iters: int = egraph_max_iters
        self.egraph_max_nodes: int = egraph_max_nodes
        self.use_egraph: bool = use_egraph
        self.selection_policy: Literal["hybrid", "cost", "latency"] = selection_policy
        self._cc_override: str | None = cc

        # Persistent flat arena and Tier 1/Tier 2 caches across RSI rounds.
        self.arena: TermArena = TermArena(constant_fold=True)
        self.tier1_cache: dict[tuple[str, str], Tier1CacheEntry] = {}
        self._compiled_fns: dict[str, tuple[ctypes.CDLL, Any]] = {}
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def _get_build_dir(self) -> Path:
        if self._temp_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="loopty_rsi_")
            atexit.register(self._cleanup)
        return Path(self._temp_dir.name)

    def _cleanup(self) -> None:
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except OSError:
                pass
            self._temp_dir = None

    def clear_cache(self) -> None:
        """Clear Tier 1 structural verification cache and compiled library handles."""
        self.tier1_cache.clear()
        self._compiled_fns.clear()

    # ------------------------------------------------------------------
    # Tier 0: Candidate Generation & Flat-Arena Pareto Screening (µs)
    # ------------------------------------------------------------------

    def generate_candidates(
        self,
        baseline_root: NodeId,
        *,
        extra_candidates: Sequence[Any] = (),
    ) -> tuple[list[_RawCandidate], _EGraphSession | None]:
        """Generate algebraic rewrite candidates in ``self.arena``."""
        raw: list[_RawCandidate] = [
            _RawCandidate(baseline_root, "baseline", ()),
        ]

        # 1. Power strength reduction.
        pow_reduced = _rewrite_pow_strength_reduce(self.arena, baseline_root)
        raw.append(
            _RawCandidate(
                pow_reduced,
                "pow_strength_reduce",
                _STRATEGY_LEMMAS["pow_strength_reduce"],
            )
        )

        # 2. Polynomial rewrites (Horner, commuted, Horner+FMA, Estrin, Estrin+FMA).
        poly_cands = _generate_polynomial_candidates(
            self.arena,
            baseline_root,
            fma_supported=self.cost_model.fma_supported,
        )
        raw.extend(poly_cands)

        # 3. Common-factor & rational scale factoring (stencils & linear combinations).
        factored_cands = _generate_factored_candidates(
            self.arena,
            pow_reduced,
            fma_supported=self.cost_model.fma_supported,
        )
        raw.extend(factored_cands)

        # 4. General FMA contraction over baseline / strength-reduced / factored forms.
        if self.cost_model.fma_supported:
            seen_for_fma: set[NodeId] = set()
            for base_cand in list(raw):
                if base_cand.root_id in seen_for_fma:
                    continue
                seen_for_fma.add(base_cand.root_id)
                contracted = _contract_fma_in_arena(self.arena, base_cand.root_id)
                if contracted != base_cand.root_id:
                    raw.append(
                        _RawCandidate(
                            contracted,
                            "fma_contract",
                            _STRATEGY_LEMMAS["fma_contract"],
                        )
                    )

        # 5. Optional lanky.egraph equality saturation.
        egraph_session: _EGraphSession | None = None
        if self.use_egraph and has_lanky_egraph():
            eg_cands, egraph_session = _run_egraph_generation(
                self.arena,
                baseline_root,
                self.cost_model,
                max_iters=self.egraph_max_iters,
                max_nodes=self.egraph_max_nodes,
            )
            raw.extend(eg_cands)

        # 6. User-supplied extra candidates.
        for extra in extra_candidates:
            if isinstance(extra, int) and not isinstance(extra, bool):
                nid = extra
            else:
                nid = self.arena.intern_expr(extra)
            raw.append(_RawCandidate(nid, "custom", _STRATEGY_LEMMAS["custom"]))

        return raw, egraph_session

    def screen_tier0(
        self,
        baseline_root: NodeId,
        raw_candidates: Sequence[_RawCandidate],
        *,
        context_tag: str = "",
    ) -> tuple[RSICandidate, list[RSICandidate], dict[str, int]]:
        """Deduplicate via $O(1)$ ``NodeId``, score, and Pareto-prune."""
        # Deduplicate by NodeId (preserving first strategy name, preferring baseline).
        unique_by_id: dict[NodeId, _RawCandidate] = {}
        for rc in raw_candidates:
            if rc.root_id not in unique_by_id:
                unique_by_id[rc.root_id] = rc
            elif rc.strategy == "baseline":
                unique_by_id[rc.root_id] = rc

        scored: list[RSICandidate] = []
        for idx, (nid, rc) in enumerate(unique_by_id.items()):
            metrics = self.cost_model.score(self.arena, nid)
            shash = structural_hash_arena(self.arena, nid, context_tag=context_tag)
            expr_obj = self.arena.to_expr(nid, dialect="lanky")
            cid = f"{rc.strategy}_{idx}" if rc.strategy != "baseline" else "baseline"
            scored.append(
                RSICandidate(
                    candidate_id=cid,
                    arena_root_id=nid,
                    expr=expr_obj,
                    lir_kernel=None,
                    target=self.target,
                    tier0_cost=metrics.total_cost,
                    structural_hash=shash,
                    proof_certificate=None,
                    compiled_parity_err=None,
                    median_us=None,
                    strategy=rc.strategy,
                    mul_count=metrics.mul_count,
                    add_count=metrics.add_count,
                    fma_count=metrics.fma_count,
                    pow_count=metrics.pow_count,
                    depth=metrics.depth,
                )
            )

        baseline_cand = next(
            c for c in scored if c.arena_root_id == baseline_root
        )

        # Pareto-optimal screening in (tier0_cost, depth): keep all non-dominated
        # candidates first, then fill up to top_k by (tier0_cost, depth, mul_count).
        others = [c for c in scored if c.arena_root_id != baseline_root]
        pareto: list[RSICandidate] = []
        dominated: list[RSICandidate] = []
        for c in others:
            is_dom = any(
                (o.tier0_cost <= c.tier0_cost and o.depth <= c.depth)
                and (o.tier0_cost < c.tier0_cost or o.depth < c.depth)
                for o in others
                if o.arena_root_id != c.arena_root_id
            )
            if is_dom:
                dominated.append(c)
            else:
                pareto.append(c)

        pareto.sort(key=lambda c: (c.tier0_cost, c.depth, c.mul_count, c.candidate_id))
        dominated.sort(
            key=lambda c: (c.tier0_cost, c.depth, c.mul_count, c.candidate_id)
        )

        ordered_others = pareto + dominated
        max_others = max(self.top_k - 1, 0)
        surviving_others = ordered_others[:max_others]
        surviving = [baseline_cand, *surviving_others]

        stats = {
            "total_explored": len(raw_candidates),
            "unique_arena": len(unique_by_id),
            "deduplicated": len(raw_candidates) - len(unique_by_id),
            "pruned": len(scored) - len(surviving),
        }
        return baseline_cand, surviving, stats

    # ------------------------------------------------------------------
    # Tier 1: Structural Cache, LIR Lowering & Verifier Gate (ms)
    # ------------------------------------------------------------------

    def verify_tier1(
        self,
        candidate: RSICandidate,
        *,
        base_term: Any,
        stmt_index: int,
    ) -> tuple[RSICandidate, bool, bool]:
        """Lower ``candidate`` via ``lower_term_to_lir``, verify, and check caps.

        Returns ``(updated_candidate, passed, cache_hit)``.
        """
        cache_key = (candidate.structural_hash, self.target)
        cached = self.tier1_cache.get(cache_key)
        if cached is not None:
            updated = dataclasses.replace(candidate, lir_kernel=cached.lir_kernel)
            return updated, cached.passed, True

        cand_term = _replace_term_stmt_expr(base_term, stmt_index, candidate.expr)
        lir_kernel: LIRKernel | None = None
        verify_errs: tuple[str, ...] = ()
        compat_errs: tuple[str, ...] = ()
        emitted_source: str | None = None
        passed = False

        try:
            lir_kernel = lower_term_to_lir(cand_term)
            verify_errs = tuple(verify_lir(lir_kernel))
            compat_errs = tuple(
                validate_target_compatibility(lir_kernel, self.target_caps)
            )
            if not verify_errs and not compat_errs:
                # Validate zero-loopy target source emission for requested target.
                emitted_source = emit_for_target(
                    lir_kernel, self.target, registry=self.registry
                )
                passed = True
        except Exception as exc:
            verify_errs = (*verify_errs, f"lowering/emission error: {exc}")
            passed = False

        entry = Tier1CacheEntry(
            structural_hash=candidate.structural_hash,
            target=self.target,
            lir_kernel=lir_kernel,
            verify_errors=verify_errs,
            compat_errors=compat_errs,
            passed=passed,
            emitted_source=emitted_source,
        )
        self.tier1_cache[cache_key] = entry
        updated = dataclasses.replace(candidate, lir_kernel=lir_kernel)
        return updated, passed, False

    # ------------------------------------------------------------------
    # Tier 2: Zero-loopy Compiled C99 Parity & Micro-Bench (ms)
    # ------------------------------------------------------------------

    def _compile_kernels_batch_c99(
        self, kernels: Sequence[LIRKernel], cc: str
    ) -> dict[str, Any]:
        """Compile uncached LIR kernels via ``emit_c()`` in a single ``cc -O2`` call."""
        resolved: dict[str, Any] = {}
        pending_sources: list[str] = []
        pending_keys: list[tuple[str, str]] = []
        seen_pending: set[str] = set()

        for kernel in kernels:
            raw_source = emit_c(kernel)
            src_hash = hashlib.sha256(raw_source.encode("utf-8")).hexdigest()[:20]
            cached = self._compiled_fns.get(src_hash)
            if cached is not None:
                resolved[src_hash] = cached[1]
                continue
            if src_hash in seen_pending:
                continue
            seen_pending.add(src_hash)
            unique_name = f"rsi_{src_hash}"
            renamed = dataclasses.replace(kernel, name=unique_name)
            pending_sources.append(emit_c(renamed))
            pending_keys.append((src_hash, unique_name))

        if pending_sources:
            merged_c = _merge_c99_units(pending_sources)
            batch_hash = hashlib.sha256(merged_c.encode("utf-8")).hexdigest()[:20]
            lib = _compile_c99_shared(
                merged_c, self._get_build_dir(), f"rsi_batch_{batch_hash}", cc
            )
            for src_hash, unique_name in pending_keys:
                fn = getattr(lib, unique_name)
                self._compiled_fns[src_hash] = (lib, fn)
                resolved[src_hash] = fn

        return resolved

    def _kernel_source_hash(self, lir_kernel: LIRKernel) -> str:
        return hashlib.sha256(emit_c(lir_kernel).encode("utf-8")).hexdigest()[:20]

    def benchmark_tier2(
        self,
        baseline: RSICandidate,
        candidates: Sequence[RSICandidate],
        *,
        inputs: Mapping[str, Any] | None = None,
        sample_size: int = 1024,
        seed: int = 0,
    ) -> tuple[RSICandidate, list[RSICandidate], int, int]:
        """Compile via zero-``loopy`` ``emit_c()`` + ``cc -O2``, verify, and bench."""
        import numpy as np

        cc = _find_c_compiler(self._cc_override)
        if cc is None or baseline.lir_kernel is None:
            return baseline, list(candidates), 0, 0

        argtypes, base_values, output_names = _prepare_tier2_call_args(
            baseline.lir_kernel, inputs, sample_size=sample_size, seed=seed
        )

        # Batch-compile baseline + all Tier 1-passing candidates in ONE cc -O2 call.
        all_kernels = [baseline.lir_kernel] + [
            c.lir_kernel for c in candidates if c.lir_kernel is not None
        ]
        compiled_fns = self._compile_kernels_batch_c99(all_kernels, cc)

        # Run baseline to establish reference outputs & latency.
        base_fn = compiled_fns[self._kernel_source_hash(baseline.lir_kernel)]
        ref_outputs = _invoke_c_kernel(
            base_fn, baseline.lir_kernel, argtypes, base_values, output_names
        )
        base_median = _benchmark_c_kernel(
            base_fn,
            baseline.lir_kernel,
            argtypes,
            base_values,
            output_names,
            warmup=self.bench_warmup,
            repeats=self.bench_repeats,
        )
        verified_baseline = dataclasses.replace(
            baseline, compiled_parity_err=0.0, median_us=base_median
        )

        verified_list: list[RSICandidate] = []
        n_verified = 0
        n_failed = 0

        for cand in candidates:
            if cand.arena_root_id == baseline.arena_root_id:
                verified_list.append(verified_baseline)
                n_verified += 1
                continue
            if cand.lir_kernel is None:
                n_failed += 1
                continue

            try:
                fn = compiled_fns[self._kernel_source_hash(cand.lir_kernel)]
                cand_outputs = _invoke_c_kernel(
                    fn, cand.lir_kernel, argtypes, base_values, output_names
                )
            except Exception:
                n_failed += 1
                continue

            max_err = 0.0
            parity_ok = True
            for out_name in output_names:
                ref_arr = ref_outputs[out_name]
                got_arr = cand_outputs[out_name]
                if not np.all(np.isfinite(got_arr)):
                    parity_ok = False
                    max_err = float("inf")
                    break
                diff = np.abs(got_arr - ref_arr)
                err = float(np.max(diff)) if diff.size else 0.0
                max_err = max(max_err, err)
                if not np.allclose(
                    got_arr, ref_arr, rtol=self.parity_rtol, atol=self.parity_atol
                ):
                    parity_ok = False
                    break

            if not parity_ok:
                n_failed += 1
                continue

            median_us = _benchmark_c_kernel(
                fn,
                cand.lir_kernel,
                argtypes,
                base_values,
                output_names,
                warmup=self.bench_warmup,
                repeats=self.bench_repeats,
            )
            verified_list.append(
                dataclasses.replace(
                    cand,
                    compiled_parity_err=max_err,
                    median_us=median_us,
                )
            )
            n_verified += 1

        return verified_baseline, verified_list, n_verified, n_failed

    # ------------------------------------------------------------------
    # Tier 3: Proof Receipt (lanky.egraph + Fallback Adapter)
    # ------------------------------------------------------------------

    def certify_tier3(
        self,
        baseline: RSICandidate,
        winner: RSICandidate,
        *,
        egraph_session: _EGraphSession | None = None,
    ) -> tuple[RSICandidate, Any]:
        """Attach and verify an equivalence proof from ``baseline`` to ``winner``."""
        eg_result = None
        if self.use_egraph and has_lanky_egraph():
            eg_result = _certify_with_egraph(
                self.arena,
                baseline,
                winner,
                egraph_session,
                cost_model=self.cost_model,
                max_iters=self.egraph_max_iters,
                max_nodes=self.egraph_max_nodes,
            )

        if eg_result is not None:
            proof, ver = eg_result
            certified = dataclasses.replace(
                winner,
                proof_certificate=proof,
                proof_verified=bool(ver.verified),
            )
            return certified, ver

        fb_proof, fb_ver = _certify_with_fallback(self.arena, baseline, winner)
        certified = dataclasses.replace(
            winner,
            proof_certificate=fb_proof,
            proof_verified=bool(fb_ver.verified),
        )
        return certified, fb_ver

    # ------------------------------------------------------------------
    # Winner Selection & End-to-End 4-Tier Orchestration
    # ------------------------------------------------------------------

    def _select_winner(
        self, baseline: RSICandidate, verified_candidates: Sequence[RSICandidate]
    ) -> RSICandidate:
        if not verified_candidates:
            return baseline

        measured = [c for c in verified_candidates if c.median_us is not None]
        if self.selection_policy == "cost" or not measured:
            return min(
                verified_candidates,
                key=lambda c: (c.tier0_cost, c.mul_count, c.depth, c.candidate_id),
            )

        if self.selection_policy == "latency":
            return min(
                measured,
                key=lambda c: (
                    float(c.median_us or float("inf")),
                    c.tier0_cost,
                    c.mul_count,
                ),
            )

        # Hybrid policy: prefer strictly lower Tier 0 cost among candidates within
        # a wall-clock noise band of the fastest measured latency; prefer a
        # genuinely faster candidate when latency clearly beats the noise floor.
        best_lat = min(float(c.median_us or float("inf")) for c in measured)
        within_band = [
            c for c in measured if float(c.median_us or float("inf")) <= best_lat * 1.35
        ]
        if within_band:
            return min(
                within_band,
                key=lambda c: (
                    c.tier0_cost,
                    c.mul_count,
                    float(c.median_us or float("inf")),
                ),
            )
        return min(
            measured,
            key=lambda c: (float(c.median_us or float("inf")), c.tier0_cost),
        )

    def optimize(
        self,
        target_spec: Any,
        *,
        inputs: Mapping[str, Any] | None = None,
        extra_candidates: Sequence[Any] = (),
        stmt_index: int | None = None,
        run_tier2: bool = True,
        run_tier3: bool = True,
        array_vars: Sequence[str] | None = None,
        sample_size: int = 1024,
        seed: int = 0,
    ) -> RSIReport:
        """Run the 4-tier RSI optimization loop on a ``@kernel``, ``Term``, or expr."""
        # --- Tier 0: Flat-Arena Generation, Hash-Cons Dedup, Analytical Screening ---
        t0_start = time.perf_counter_ns()
        base_term, resolved_stmt_idx, baseline_root, ctx_tag = _extract_term_and_stmt(
            target_spec,
            self.arena,
            self.cost_model,
            stmt_index=stmt_index,
            array_vars=array_vars,
        )
        raw_candidates, egraph_session = self.generate_candidates(
            baseline_root, extra_candidates=extra_candidates
        )
        baseline_t0, surviving_t0, t0_stats = self.screen_tier0(
            baseline_root, raw_candidates, context_tag=ctx_tag
        )
        tier0_us = (time.perf_counter_ns() - t0_start) / 1_000.0

        # --- Tier 1: Structural Cache, LIR Lowering, Verifier & Caps Gate ---
        t1_start = time.perf_counter_ns()
        t1_passed_list: list[RSICandidate] = []
        t1_passed = 0
        t1_failed = 0
        t1_hits = 0
        t1_misses = 0
        baseline_t1 = baseline_t0

        for cand in surviving_t0:
            updated, passed, hit = self.verify_tier1(
                cand, base_term=base_term, stmt_index=resolved_stmt_idx
            )
            if hit:
                t1_hits += 1
            else:
                t1_misses += 1
            if cand.arena_root_id == baseline_root:
                baseline_t1 = updated
            if passed:
                t1_passed += 1
                t1_passed_list.append(updated)
            else:
                t1_failed += 1
        tier1_ms = (time.perf_counter_ns() - t1_start) / 1_000_000.0

        # --- Tier 2: Zero-loopy Compiled C99 Parity & Micro-Bench ---
        t2_start = time.perf_counter_ns()
        if run_tier2 and t1_passed_list:
            baseline_t2, t2_candidates, t2_verified, t2_failed = self.benchmark_tier2(
                baseline_t1,
                t1_passed_list,
                inputs=inputs,
                sample_size=sample_size,
                seed=seed,
            )
        else:
            baseline_t2 = baseline_t1
            t2_candidates = list(t1_passed_list)
            t2_verified = 0
            t2_failed = 0
        tier2_ms = (time.perf_counter_ns() - t2_start) / 1_000_000.0

        winner = self._select_winner(baseline_t2, t2_candidates)

        # --- Tier 3: Proof Receipt & Verification ---
        t3_start = time.perf_counter_ns()
        proof_ver: Any = None
        if run_tier3:
            winner, proof_ver = self.certify_tier3(
                baseline_t2, winner, egraph_session=egraph_session
            )
            t2_candidates = [
                winner if c.candidate_id == winner.candidate_id else c
                for c in t2_candidates
            ]
        tier3_ms = (time.perf_counter_ns() - t3_start) / 1_000_000.0

        cost_reduction = (
            (baseline_t2.tier0_cost - winner.tier0_cost) / baseline_t2.tier0_cost
            if baseline_t2.tier0_cost > 0.0
            else 0.0
        )
        # Effective multiply reduction counts power lowering + pure mul drop.
        base_muls = baseline_t2.mul_count + baseline_t2.pow_count * 2
        win_muls = winner.mul_count + winner.pow_count * 2
        mul_reduction = (
            (base_muls - win_muls) / base_muls if base_muls > 0 else 0.0
        )
        speedup = (
            baseline_t2.median_us / winner.median_us
            if (
                baseline_t2.median_us is not None
                and winner.median_us is not None
                and winner.median_us > 0.0
            )
            else None
        )

        return RSIReport(
            target=self.target,
            baseline=baseline_t2,
            winner=winner,
            candidates=tuple(t2_candidates),
            total_candidates_explored=t0_stats["total_explored"],
            unique_arena_candidates=t0_stats["unique_arena"],
            deduplicated_at_tier0=t0_stats["deduplicated"],
            pruned_at_tier0=t0_stats["pruned"],
            tier1_passed=t1_passed,
            tier1_failed=t1_failed,
            tier1_cache_hits=t1_hits,
            tier1_cache_misses=t1_misses,
            tier2_verified=t2_verified,
            tier2_failed=t2_failed,
            tier3_proof_attached=winner.proof_certificate is not None,
            tier3_proof_verified=bool(winner.proof_verified),
            proof_verification=proof_ver,
            cost_reduction_ratio=cost_reduction,
            mul_reduction_ratio=mul_reduction,
            speedup=speedup,
            tier0_us=tier0_us,
            tier1_ms=tier1_ms,
            tier2_ms=tier2_ms,
            tier3_ms=tier3_ms,
            used_egraph=egraph_session is not None,
        )
