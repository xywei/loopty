# SPDX-License-Identifier: MIT
"""Hash-consed flat-ID expression arena (Phase 3 IR foundation, RFC #971).

This module implements a self-contained, RSI-ready Structure-of-Arrays (SoA)
expression arena with canonical structural hash-consing, cached op-trait
bitmasks, algebraic canonicalization, constant folding, bidirectional
``lanky.terms`` / ``pymbolic`` conversion, topological DAG evaluation,
dead-node pruning, and static cost estimation.

Design invariants:
- **Zero** ``loopy`` and **zero** ``islpy`` imports anywhere in this module.
- Compact integer :data:`NodeId` handles indexing parallel contiguous lists
  (``op_tags``, ``children``, ``literals``, ``trait_masks``, ``depths``),
  designed for straightforward porting to Rust/C in future RSI engines.
- Pure functional, non-SSA mathematical core: no mutable storage, no loop
  order, and $O(1)$ structural equality (``id1 == id2``) via hash-consing.
"""

from __future__ import annotations

import builtins
import math
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import Any

__all__ = [
    "ArenaCost",
    "NodeId",
    "OpTag",
    "TermArena",
    "TraitMask",
]

#: Compact integer identifier for an interned expression node in a :class:`TermArena`.
NodeId = int


class OpTag(IntEnum):
    """Compact integer opcode tags for flat-arena expression nodes."""

    CONST = 0
    VAR = 1
    ADD = 2
    SUB = 3
    MUL = 4
    DIV = 5
    FLOORDIV = 6
    MOD = 7
    POW = 8
    NEG = 9
    SELECT = 10
    CMP = 11
    LOAD = 12
    CALL = 13
    LET = 14
    REDUCE = 15
    MIN = 16
    MAX = 17
    AND = 18
    OR = 19
    NOT = 20


class TraitMask(IntFlag):
    """Bitflags summarizing static algebraic and effect traits of a DAG node."""

    NONE = 0
    PURE = 1 << 0
    COMMUTATIVE = 1 << 1
    ASSOCIATIVE = 1 << 2
    CONSTANT = 1 << 3
    AFFINE = 1 << 4
    MEMORY_READ = 1 << 5
    REDUCTION = 1 << 6
    HAS_CONTROL = 1 << 7


_OP_TO_NAME: dict[OpTag, str] = {
    OpTag.CONST: "const",
    OpTag.VAR: "var",
    OpTag.ADD: "add",
    OpTag.SUB: "sub",
    OpTag.MUL: "mul",
    OpTag.DIV: "div",
    OpTag.FLOORDIV: "floordiv",
    OpTag.MOD: "mod",
    OpTag.POW: "pow",
    OpTag.NEG: "neg",
    OpTag.SELECT: "select",
    OpTag.CMP: "cmp",
    OpTag.LOAD: "load",
    OpTag.CALL: "call",
    OpTag.LET: "let",
    OpTag.REDUCE: "reduce",
    OpTag.MIN: "min",
    OpTag.MAX: "max",
    OpTag.AND: "and",
    OpTag.OR: "or",
    OpTag.NOT: "not",
}

_NAME_TO_OP: dict[str, OpTag] = {name: tag for tag, name in _OP_TO_NAME.items()}

_COMMUTATIVE_ASSOC_OPS = frozenset(
    {OpTag.ADD, OpTag.MUL, OpTag.MIN, OpTag.MAX, OpTag.AND, OpTag.OR}
)
_IDEMPOTENT_OPS = frozenset({OpTag.MIN, OpTag.MAX, OpTag.AND, OpTag.OR})

_VALID_CMP_OPS = frozenset({"==", "!=", "<", "<=", ">", ">="})
_COMMUTATIVE_CMP_OPS = frozenset({"==", "!="})

_CMP_FUNCS: dict[str, Callable[[Any, Any], bool]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}

_FLOP_WEIGHTS: dict[OpTag, int] = {
    OpTag.ADD: 1,
    OpTag.SUB: 1,
    OpTag.MUL: 1,
    OpTag.DIV: 4,
    OpTag.FLOORDIV: 4,
    OpTag.MOD: 4,
    OpTag.POW: 8,
    OpTag.NEG: 1,
    OpTag.MIN: 1,
    OpTag.MAX: 1,
    OpTag.CALL: 4,
}

_DEFAULT_MATH_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": builtins.abs,
    "fabs": math.fabs,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "exp2": lambda x: math.pow(2.0, x),
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "floor": math.floor,
    "ceil": math.ceil,
    "erf": math.erf,
    "erfc": math.erfc,
    "pow": math.pow,
    "min": builtins.min,
    "max": builtins.max,
    "fmin": lambda a, b: b if math.isnan(a) else (a if math.isnan(b) else min(a, b)),
    "fmax": lambda a, b: b if math.isnan(a) else (a if math.isnan(b) else max(a, b)),
    "isfinite": math.isfinite,
    "rint": round,
}

FoldHook = Callable[["TermArena", OpTag, tuple[NodeId, ...], Any], NodeId | None]


@dataclass(frozen=True)
class ArenaCost:
    """Static cost summary for one or more root expressions in a :class:`TermArena`."""

    node_count: int
    total_arena_nodes: int
    op_histogram: dict[str, int]
    depth: int
    estimated_flops: int
    memory_reads: int


def _normalize_scalar(value: Any) -> bool | int | float:
    """Convert Python or NumPy-like scalars to plain Python ``bool | int | float``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if hasattr(value, "item") and hasattr(value, "dtype"):
        item = value.item()
        if isinstance(item, bool | int | float):
            return item
    raise TypeError(f"Unsupported constant literal type: {type(value).__name__}")


def _const_hash_key(value: bool | int | float) -> tuple[Any, ...]:
    """Build a collision-free hash key distinguishing bool, int, float, -0.0, NaN."""
    if isinstance(value, bool):
        return (bool, value)
    if isinstance(value, int):
        return (int, value)
    if math.isnan(value):
        return (float, "nan")
    if value == 0.0:
        return (float, 0.0, math.copysign(1.0, value))
    return (float, value)


def _is_exact_int(value: Any, target: int) -> bool:
    """Return True iff ``value`` is a non-bool Python int equal to ``target``."""
    return type(value) is int and value == target


def _resolve_op(op: OpTag | str) -> OpTag:
    """Resolve an :class:`OpTag` or lowercase string name to an :class:`OpTag`."""
    if isinstance(op, OpTag):
        return op
    if isinstance(op, str):
        key = op.lower()
        if key in _NAME_TO_OP:
            return _NAME_TO_OP[key]
    raise ValueError(f"Unknown arena op: {op!r}")


class TermArena:
    """Hash-consed Structure-of-Arrays (SoA) expression arena.

    Every unique canonical expression receives a compact integer :data:`NodeId`.
    Identical subexpressions share the same :data:`NodeId` automatically
    (global CSE + $O(1)$ structural equality ``id1 == id2``).
    """

    __slots__ = (
        "op_tags",
        "children",
        "literals",
        "trait_masks",
        "depths",
        "hash_table",
        "constant_fold",
        "fold_hook",
    )

    def __init__(
        self,
        *,
        constant_fold: bool = True,
        fold_hook: FoldHook | None = None,
    ) -> None:
        self.op_tags: list[OpTag] = []
        self.children: list[tuple[NodeId, ...]] = []
        self.literals: list[Any] = []
        self.trait_masks: list[int] = []
        self.depths: list[int] = []
        self.hash_table: dict[tuple[Any, ...], NodeId] = {}
        self.constant_fold: bool = constant_fold
        self.fold_hook: FoldHook | None = fold_hook

    def __len__(self) -> int:
        return len(self.op_tags)

    def _validate_id(self, node_id: NodeId) -> None:
        if not isinstance(node_id, int) or isinstance(node_id, bool):
            raise TypeError(f"Expected NodeId (int), got {type(node_id).__name__}")
        if node_id < 0 or node_id >= len(self.op_tags):
            raise IndexError(
                f"NodeId {node_id} out of range for arena of size {len(self.op_tags)}"
            )

    def _compute_traits(
        self, op: OpTag, child_ids: tuple[NodeId, ...], literal: Any
    ) -> int:
        """Compute cached :class:`TraitMask` bitflags in $O(\\text{arity})$."""
        masks = self.trait_masks
        child_union = 0
        for cid in child_ids:
            child_union |= masks[cid]

        flags = int(TraitMask.PURE)
        if op in _COMMUTATIVE_ASSOC_OPS:
            flags |= int(TraitMask.COMMUTATIVE | TraitMask.ASSOCIATIVE)
        elif op is OpTag.CMP and literal in _COMMUTATIVE_CMP_OPS:
            flags |= int(TraitMask.COMMUTATIVE)

        # Propagate effect/structural flags from children.
        if op is OpTag.LOAD or (child_union & TraitMask.MEMORY_READ):
            flags |= int(TraitMask.MEMORY_READ)
        if op is OpTag.REDUCE or (child_union & TraitMask.REDUCTION):
            flags |= int(TraitMask.REDUCTION)
        if op is OpTag.SELECT or (child_union & TraitMask.HAS_CONTROL):
            flags |= int(TraitMask.HAS_CONTROL)

        # Constantness and affinity.
        if op is OpTag.CONST:
            flags |= int(TraitMask.CONSTANT | TraitMask.AFFINE)
        elif op is OpTag.VAR:
            flags |= int(TraitMask.AFFINE)
        elif op in (OpTag.ADD, OpTag.SUB, OpTag.NEG):
            if all(masks[c] & TraitMask.CONSTANT for c in child_ids):
                flags |= int(TraitMask.CONSTANT)
            if all(masks[c] & TraitMask.AFFINE for c in child_ids):
                flags |= int(TraitMask.AFFINE)
        elif op is OpTag.MUL:
            if all(masks[c] & TraitMask.CONSTANT for c in child_ids):
                flags |= int(TraitMask.CONSTANT | TraitMask.AFFINE)
            else:
                non_const = [
                    c for c in child_ids if not (masks[c] & TraitMask.CONSTANT)
                ]
                if len(non_const) == 1 and (masks[non_const[0]] & TraitMask.AFFINE):
                    flags |= int(TraitMask.AFFINE)
        elif op in (
            OpTag.DIV,
            OpTag.FLOORDIV,
            OpTag.MOD,
            OpTag.POW,
            OpTag.MIN,
            OpTag.MAX,
            OpTag.CMP,
            OpTag.AND,
            OpTag.OR,
            OpTag.NOT,
            OpTag.SELECT,
            OpTag.CALL,
        ):
            if child_ids and all(masks[c] & TraitMask.CONSTANT for c in child_ids):
                flags |= int(TraitMask.CONSTANT)

        return flags

    def _raw_intern(
        self,
        op: OpTag,
        child_ids: tuple[NodeId, ...],
        literal: Any = None,
        *,
        literal_key: Any = None,
    ) -> NodeId:
        """Insert or retrieve an already-canonicalized node in O(1)."""
        key = (op, child_ids, literal if literal_key is None else literal_key)
        existing = self.hash_table.get(key)
        if existing is not None:
            return existing

        nid = len(self.op_tags)
        self.op_tags.append(op)
        self.children.append(child_ids)
        self.literals.append(literal)
        self.trait_masks.append(self._compute_traits(op, child_ids, literal))
        depth = 1 + max((self.depths[c] for c in child_ids), default=0)
        self.depths.append(depth)
        self.hash_table[key] = nid
        return nid

    # ------------------------------------------------------------------
    # Canonical typed constructors
    # ------------------------------------------------------------------

    def const(self, value: bool | int | float | Any) -> NodeId:
        """Intern a scalar constant (``bool``, ``int``, or ``float``)."""
        norm = _normalize_scalar(value)
        return self._raw_intern(
            OpTag.CONST, (), norm, literal_key=_const_hash_key(norm)
        )

    def var(self, name: str) -> NodeId:
        """Intern a symbolic variable."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"Variable name must be a non-empty string, got {name!r}")
        return self._raw_intern(OpTag.VAR, (), name)

    def _intern_comm_assoc(self, op: OpTag, args: Sequence[NodeId]) -> NodeId:
        if not args:
            if op is OpTag.ADD:
                return self.const(0)
            if op is OpTag.MUL:
                return self.const(1)
            if op is OpTag.AND:
                return self.const(True)
            if op is OpTag.OR:
                return self.const(False)
            raise ValueError(f"{_OP_TO_NAME[op]} requires at least one operand")

        # Flatten nested occurrences of the same associative op.
        flat: list[NodeId] = []
        op_tags = self.op_tags
        children = self.children
        for arg in args:
            self._validate_id(arg)
            if op_tags[arg] is op:
                flat.extend(children[arg])
            else:
                flat.append(arg)

        # Canonical operand sorting by NodeId.
        flat.sort()

        if op in _IDEMPOTENT_OPS:
            deduped: list[NodeId] = []
            for nid in flat:
                if not deduped or deduped[-1] != nid:
                    deduped.append(nid)
            flat = deduped

        if len(flat) == 1:
            return flat[0]

        child_tuple = tuple(flat)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, op, child_tuple, None)
            if folded is not None:
                return folded

        if self.constant_fold:
            folded_id = self._fold_comm_assoc(op, flat)
            if folded_id is not None:
                return folded_id

        return self._raw_intern(op, tuple(flat))

    def _fold_comm_assoc(self, op: OpTag, flat: list[NodeId]) -> NodeId | None:
        op_tags = self.op_tags
        literals = self.literals
        consts = [literals[nid] for nid in flat if op_tags[nid] is OpTag.CONST]
        if not consts:
            return None
        non_consts = [nid for nid in flat if op_tags[nid] is not OpTag.CONST]

        if op is OpTag.ADD:
            # Combine all constant terms; preserve int if all ints, float otherwise.
            has_float = any(isinstance(v, float) for v in consts)
            acc: int | float = 0.0 if has_float else 0
            for v in consts:
                acc = acc + v
            if not non_consts:
                return self.const(acc)
            if _is_exact_int(acc, 0):
                return (
                    non_consts[0]
                    if len(non_consts) == 1
                    else self._raw_intern(op, tuple(non_consts))
                )
            if len(consts) > 1:
                new_children = sorted((*non_consts, self.const(acc)))
                return self._raw_intern(op, tuple(new_children))
            return None

        if op is OpTag.MUL:
            has_float = any(isinstance(v, float) for v in consts)
            acc_m: int | float = 1.0 if has_float else 1
            for v in consts:
                acc_m = acc_m * v
            if not non_consts:
                return self.const(acc_m)
            if _is_exact_int(acc_m, 1):
                return (
                    non_consts[0]
                    if len(non_consts) == 1
                    else self._raw_intern(op, tuple(non_consts))
                )
            if len(consts) > 1:
                new_children = sorted((*non_consts, self.const(acc_m)))
                return self._raw_intern(op, tuple(new_children))
            return None

        if op is OpTag.MIN:
            best = min(consts)
            if not non_consts:
                return self.const(best)
            if len(consts) > 1:
                new_children = sorted((*non_consts, self.const(best)))
                return self._raw_intern(op, tuple(new_children))
            return None

        if op is OpTag.MAX:
            best = max(consts)
            if not non_consts:
                return self.const(best)
            if len(consts) > 1:
                new_children = sorted((*non_consts, self.const(best)))
                return self._raw_intern(op, tuple(new_children))
            return None

        if op is OpTag.AND:
            if any(not bool(v) for v in consts):
                return self.const(False)
            if not non_consts:
                return self.const(True)
            return (
                non_consts[0]
                if len(non_consts) == 1
                else self._raw_intern(op, tuple(non_consts))
            )

        if op is OpTag.OR:
            if any(bool(v) for v in consts):
                return self.const(True)
            if not non_consts:
                return self.const(False)
            return (
                non_consts[0]
                if len(non_consts) == 1
                else self._raw_intern(op, tuple(non_consts))
            )

        return None

    def add(self, *args: NodeId) -> NodeId:
        """Intern an n-ary commutative sum."""
        return self._intern_comm_assoc(OpTag.ADD, args)

    def mul(self, *args: NodeId) -> NodeId:
        """Intern an n-ary commutative product."""
        return self._intern_comm_assoc(OpTag.MUL, args)

    def min_(self, *args: NodeId) -> NodeId:
        """Intern an n-ary commutative minimum."""
        return self._intern_comm_assoc(OpTag.MIN, args)

    def max_(self, *args: NodeId) -> NodeId:
        """Intern an n-ary commutative maximum."""
        return self._intern_comm_assoc(OpTag.MAX, args)

    def logical_and(self, *args: NodeId) -> NodeId:
        """Intern an n-ary commutative logical conjunction."""
        return self._intern_comm_assoc(OpTag.AND, args)

    def logical_or(self, *args: NodeId) -> NodeId:
        """Intern an n-ary commutative logical disjunction."""
        return self._intern_comm_assoc(OpTag.OR, args)

    def logical_not(self, operand: NodeId) -> NodeId:
        """Intern a logical negation."""
        self._validate_id(operand)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, OpTag.NOT, (operand,), None)
            if folded is not None:
                return folded
        if self.constant_fold:
            if self.op_tags[operand] is OpTag.CONST:
                return self.const(not bool(self.literals[operand]))
            if self.op_tags[operand] is OpTag.NOT:
                return self.children[operand][0]
        return self._raw_intern(OpTag.NOT, (operand,))

    def neg(self, operand: NodeId) -> NodeId:
        """Intern a unary arithmetic negation."""
        self._validate_id(operand)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, OpTag.NEG, (operand,), None)
            if folded is not None:
                return folded
        if self.constant_fold:
            if self.op_tags[operand] is OpTag.CONST:
                val = self.literals[operand]
                if not isinstance(val, bool):
                    return self.const(-val)
            if self.op_tags[operand] is OpTag.NEG:
                return self.children[operand][0]
        return self._raw_intern(OpTag.NEG, (operand,))

    def _intern_binary(self, op: OpTag, lhs: NodeId, rhs: NodeId) -> NodeId:
        self._validate_id(lhs)
        self._validate_id(rhs)
        pair = (lhs, rhs)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, op, pair, None)
            if folded is not None:
                return folded
        if self.constant_fold:
            lhs_const = self.op_tags[lhs] is OpTag.CONST
            rhs_const = self.op_tags[rhs] is OpTag.CONST
            if lhs_const and rhs_const:
                lv = self.literals[lhs]
                rv = self.literals[rhs]
                if op is OpTag.SUB:
                    return self.const(lv - rv)
                if op is OpTag.DIV and rv != 0:
                    return self.const(lv / rv)
                if op is OpTag.FLOORDIV and rv != 0:
                    return self.const(lv // rv)
                if op is OpTag.MOD and rv != 0:
                    return self.const(lv % rv)
                if op is OpTag.POW:
                    return self.const(lv**rv)
            if op is OpTag.SUB:
                if rhs_const and _is_exact_int(self.literals[rhs], 0):
                    return lhs
                if lhs_const and _is_exact_int(self.literals[lhs], 0):
                    return self.neg(rhs)
            elif op is OpTag.POW and rhs_const and _is_exact_int(self.literals[rhs], 1):
                return lhs
        return self._raw_intern(op, pair)

    def sub(self, lhs: NodeId, rhs: NodeId) -> NodeId:
        """Intern a binary subtraction ``lhs - rhs``."""
        return self._intern_binary(OpTag.SUB, lhs, rhs)

    def div(self, lhs: NodeId, rhs: NodeId) -> NodeId:
        """Intern a binary true division ``lhs / rhs``."""
        return self._intern_binary(OpTag.DIV, lhs, rhs)

    def floordiv(self, lhs: NodeId, rhs: NodeId) -> NodeId:
        """Intern a binary floor division ``lhs // rhs``."""
        return self._intern_binary(OpTag.FLOORDIV, lhs, rhs)

    def mod(self, lhs: NodeId, rhs: NodeId) -> NodeId:
        """Intern a binary modulo/remainder ``lhs % rhs``."""
        return self._intern_binary(OpTag.MOD, lhs, rhs)

    def pow(self, base: NodeId, exponent: NodeId) -> NodeId:
        """Intern a binary exponentiation ``base ** exponent``."""
        return self._intern_binary(OpTag.POW, base, exponent)

    def select(self, cond: NodeId, then_val: NodeId, else_val: NodeId) -> NodeId:
        """Intern a ternary conditional ``then_val if cond else else_val``."""
        self._validate_id(cond)
        self._validate_id(then_val)
        self._validate_id(else_val)
        triple = (cond, then_val, else_val)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, OpTag.SELECT, triple, None)
            if folded is not None:
                return folded
        if self.constant_fold:
            if self.op_tags[cond] is OpTag.CONST:
                return then_val if bool(self.literals[cond]) else else_val
            if then_val == else_val:
                return then_val
        return self._raw_intern(OpTag.SELECT, triple)

    def cmp(self, op_str: str, lhs: NodeId, rhs: NodeId) -> NodeId:
        """Intern a comparison ``lhs <op_str> rhs``."""
        if op_str not in _VALID_CMP_OPS:
            raise ValueError(f"Unsupported comparison operator: {op_str!r}")
        self._validate_id(lhs)
        self._validate_id(rhs)
        if op_str in _COMMUTATIVE_CMP_OPS and lhs > rhs:
            lhs, rhs = rhs, lhs
        pair = (lhs, rhs)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, OpTag.CMP, pair, op_str)
            if folded is not None:
                return folded
        if (
            self.constant_fold
            and self.op_tags[lhs] is OpTag.CONST
            and self.op_tags[rhs] is OpTag.CONST
        ):
            return self.const(
                _CMP_FUNCS[op_str](self.literals[lhs], self.literals[rhs])
            )
        return self._raw_intern(OpTag.CMP, pair, op_str)

    def load(self, array_name: str, *indices: NodeId) -> NodeId:
        """Intern an array read ``array_name[indices...]``."""
        if not isinstance(array_name, str) or not array_name:
            raise ValueError(
                f"Array name must be a non-empty string, got {array_name!r}"
            )
        for idx in indices:
            self._validate_id(idx)
        idx_tuple = tuple(indices)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, OpTag.LOAD, idx_tuple, array_name)
            if folded is not None:
                return folded
        return self._raw_intern(OpTag.LOAD, idx_tuple, array_name)

    def call(self, func_name: str, *args: NodeId) -> NodeId:
        """Intern a pure function call ``func_name(args...)``."""
        if not isinstance(func_name, str) or not func_name:
            raise ValueError(
                f"Function name must be a non-empty string, got {func_name!r}"
            )
        if func_name == "min" and len(args) >= 1:
            return self.min_(*args)
        if func_name == "max" and len(args) >= 1:
            return self.max_(*args)
        for arg in args:
            self._validate_id(arg)
        arg_tuple = tuple(args)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, OpTag.CALL, arg_tuple, func_name)
            if folded is not None:
                return folded
        return self._raw_intern(OpTag.CALL, arg_tuple, func_name)

    def let(self, var_name: str, value: NodeId, body: NodeId) -> NodeId:
        """Intern a pure DAG let-binding ``let var_name = value in body``."""
        if not isinstance(var_name, str) or not var_name:
            raise ValueError(f"Let binder must be a non-empty string, got {var_name!r}")
        self._validate_id(value)
        self._validate_id(body)
        pair = (value, body)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, OpTag.LET, pair, var_name)
            if folded is not None:
                return folded
        return self._raw_intern(OpTag.LET, pair, var_name)

    def reduce(
        self,
        reduce_op: str,
        binders: Sequence[str],
        body: NodeId,
        bounds: Sequence[tuple[NodeId, NodeId]] = (),
    ) -> NodeId:
        """Intern a first-class monoid reduction over ``binders``.

        ``bounds`` is an optional sequence of ``(start_id, stop_id)`` half-open
        interval bounds aligned with ``binders``.
        """
        if reduce_op not in ("sum", "prod", "min", "max", "any", "all"):
            raise ValueError(f"Unsupported reduction op: {reduce_op!r}")
        binder_tuple = tuple(binders)
        if not binder_tuple or not all(isinstance(b, str) and b for b in binder_tuple):
            raise ValueError(
                f"Reduction binders must be non-empty strings: {binders!r}"
            )
        self._validate_id(body)
        flat_children: list[NodeId] = [body]
        if bounds:
            if len(bounds) != len(binder_tuple):
                raise ValueError(
                    f"Expected {len(binder_tuple)} bound pairs, got {len(bounds)}"
                )
            for lo, hi in bounds:
                self._validate_id(lo)
                self._validate_id(hi)
                flat_children.extend((lo, hi))
        literal = (reduce_op, binder_tuple)
        child_tuple = tuple(flat_children)
        if self.fold_hook is not None:
            folded = self.fold_hook(self, OpTag.REDUCE, child_tuple, literal)
            if folded is not None:
                return folded
        return self._raw_intern(OpTag.REDUCE, child_tuple, literal)

    def intern(self, op: OpTag | str, *args: Any, literal: Any = None) -> NodeId:
        """Generic hash-consing entry point dispatching to canonical constructors.

        Examples::

            arena.intern("const", 3.5)
            arena.intern("var", "x")
            arena.intern("add", a, b)
            arena.intern("cmp", "<", a, b)
            arena.intern("load", "A", i, j)
            arena.intern("call", "sqrt", x)
            arena.intern("let", "t", val, body)
            arena.intern("reduce", "sum", ("j",), body, ((lo, hi),))
        """
        tag = _resolve_op(op)
        if tag is OpTag.CONST:
            val = literal if (literal is not None and not args) else args[0]
            return self.const(val)
        if tag is OpTag.VAR:
            name = literal if (literal is not None and not args) else args[0]
            return self.var(name)
        if tag is OpTag.ADD:
            return self.add(*args)
        if tag is OpTag.MUL:
            return self.mul(*args)
        if tag is OpTag.MIN:
            return self.min_(*args)
        if tag is OpTag.MAX:
            return self.max_(*args)
        if tag is OpTag.AND:
            return self.logical_and(*args)
        if tag is OpTag.OR:
            return self.logical_or(*args)
        if tag is OpTag.NOT:
            return self.logical_not(*args)
        if tag is OpTag.NEG:
            return self.neg(*args)
        if tag is OpTag.SUB:
            return self.sub(*args)
        if tag is OpTag.DIV:
            return self.div(*args)
        if tag is OpTag.FLOORDIV:
            return self.floordiv(*args)
        if tag is OpTag.MOD:
            return self.mod(*args)
        if tag is OpTag.POW:
            return self.pow(*args)
        if tag is OpTag.SELECT:
            return self.select(*args)
        if tag is OpTag.CMP:
            if literal is not None:
                return self.cmp(literal, *args)
            return self.cmp(args[0], args[1], args[2])
        if tag is OpTag.LOAD:
            if literal is not None:
                return self.load(literal, *args)
            return self.load(args[0], *args[1:])
        if tag is OpTag.CALL:
            if literal is not None:
                return self.call(literal, *args)
            return self.call(args[0], *args[1:])
        if tag is OpTag.LET:
            if literal is not None:
                return self.let(literal, *args)
            return self.let(args[0], args[1], args[2])
        if tag is OpTag.REDUCE:
            if literal is not None:
                reduce_op, binders = literal
                body = args[0]
                bounds = args[1] if len(args) > 1 else ()
                return self.reduce(reduce_op, binders, body, bounds)
            return self.reduce(*args)
        raise AssertionError(f"Unhandled OpTag: {tag}")

    # ------------------------------------------------------------------
    # Bidirectional conversion: lanky.terms / pymbolic / Python scalars
    # ------------------------------------------------------------------

    def intern_expr(self, expr: Any) -> NodeId:
        """Intern a ``lanky.terms``, ``pymbolic``, or Python scalar expression."""
        if isinstance(expr, bool | int | float) or (
            hasattr(expr, "item") and hasattr(expr, "dtype")
        ):
            return self.const(expr)

        import lanky.terms as lt

        from loopty.ir.expr import (
            ADD_TYPES,
            CALL_TYPES,
            COMPARISON_TYPES,
            FLOORDIV_TYPES,
            IF_TYPES,
            LOGICAL_AND_TYPES,
            LOGICAL_NOT_TYPES,
            LOGICAL_OR_TYPES,
            POWER_TYPES,
            PRODUCT_TYPES,
            QUOTIENT_TYPES,
            REMAINDER_TYPES,
            SUBSCRIPT_TYPES,
            VAR_TYPES,
        )

        if isinstance(expr, VAR_TYPES):
            return self.var(expr.name)

        if isinstance(expr, ADD_TYPES):
            return self.add(*(self.intern_expr(c) for c in expr.children))

        if isinstance(expr, PRODUCT_TYPES):
            kids = expr.children
            if len(kids) == 2 and _is_exact_int(kids[0], -1):
                return self.neg(self.intern_expr(kids[1]))
            return self.mul(*(self.intern_expr(c) for c in kids))

        if isinstance(expr, QUOTIENT_TYPES):
            return self.div(
                self.intern_expr(expr.numerator),
                self.intern_expr(expr.denominator),
            )

        if isinstance(expr, FLOORDIV_TYPES):
            return self.floordiv(
                self.intern_expr(expr.numerator),
                self.intern_expr(expr.denominator),
            )

        if isinstance(expr, REMAINDER_TYPES):
            return self.mod(
                self.intern_expr(expr.numerator),
                self.intern_expr(expr.denominator),
            )

        if isinstance(expr, POWER_TYPES):
            return self.pow(
                self.intern_expr(expr.base),
                self.intern_expr(expr.exponent),
            )

        if isinstance(expr, IF_TYPES):
            return self.select(
                self.intern_expr(expr.condition),
                self.intern_expr(expr.then),
                self.intern_expr(expr.else_),
            )

        if isinstance(expr, COMPARISON_TYPES):
            return self.cmp(
                expr.operator,
                self.intern_expr(expr.left),
                self.intern_expr(expr.right),
            )

        if isinstance(expr, LOGICAL_AND_TYPES):
            return self.logical_and(*(self.intern_expr(c) for c in expr.children))

        if isinstance(expr, LOGICAL_OR_TYPES):
            return self.logical_or(*(self.intern_expr(c) for c in expr.children))

        if isinstance(expr, LOGICAL_NOT_TYPES):
            return self.logical_not(self.intern_expr(expr.child))

        if isinstance(expr, SUBSCRIPT_TYPES):
            agg = expr.aggregate
            if not isinstance(agg, VAR_TYPES):
                raise TypeError(
                    f"Subscript aggregate must be a Variable, got {type(agg).__name__}"
                )
            raw_idx = expr.index
            indices = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
            return self.load(agg.name, *(self.intern_expr(i) for i in indices))

        if isinstance(expr, lt.Abs):
            return self.call("abs", self.intern_expr(expr.operand))

        if isinstance(expr, lt.Elementary):
            return self.call(expr.function, self.intern_expr(expr.argument))

        if isinstance(expr, lt.Extremum):
            args = tuple(self.intern_expr(a) for a in expr.arguments)
            if expr.function == "min":
                return self.min_(*args)
            if expr.function == "max":
                return self.max_(*args)
            return self.call(expr.function, *args)

        if isinstance(expr, CALL_TYPES):
            fn = expr.function
            fn_name = fn.name if isinstance(fn, VAR_TYPES) else str(fn)
            return self.call(fn_name, *(self.intern_expr(p) for p in expr.parameters))

        raise TypeError(
            f"Cannot intern expression of type {type(expr).__name__}: {expr!r}"
        )

    def to_expr(self, node_id: NodeId, *, dialect: str = "lanky") -> Any:
        """Convert an interned :data:`NodeId` to a ``lanky.terms`` or ``pymbolic`` expr.

        Uses bottom-up topological memoization so shared subexpressions are
        reconstructed once per DAG node.
        """
        self._validate_id(node_id)
        if dialect not in ("lanky", "pymbolic"):
            raise ValueError(f"dialect must be 'lanky' or 'pymbolic', got {dialect!r}")

        import lanky.terms as lt
        import pymbolic.primitives as prim

        use_lanky = dialect == "lanky"
        memo: dict[NodeId, Any] = {}
        order = self.topological_order(node_id)

        for nid in order:
            op = self.op_tags[nid]
            kids = tuple(memo[c] for c in self.children[nid])
            lit = self.literals[nid]

            if op is OpTag.CONST:
                val: Any = lit
            elif op is OpTag.VAR:
                val = lt.Var(lit) if use_lanky else prim.Variable(lit)
            elif op is OpTag.ADD:
                val = lt.Add(kids) if use_lanky else prim.Sum(kids)
            elif op is OpTag.SUB:
                neg_rhs = (
                    lt.Product((-1, kids[1]))
                    if use_lanky
                    else prim.Product((-1, kids[1]))
                )
                val = (
                    lt.Add((kids[0], neg_rhs))
                    if use_lanky
                    else prim.Sum((kids[0], neg_rhs))
                )
            elif op is OpTag.MUL:
                val = lt.Product(kids) if use_lanky else prim.Product(kids)
            elif op is OpTag.DIV:
                val = (
                    lt.Quotient(kids[0], kids[1])
                    if use_lanky
                    else prim.Quotient(kids[0], kids[1])
                )
            elif op is OpTag.FLOORDIV:
                val = (
                    lt.FloorDiv(kids[0], kids[1])
                    if use_lanky
                    else prim.FloorDiv(kids[0], kids[1])
                )
            elif op is OpTag.MOD:
                val = (
                    lt.Remainder(kids[0], kids[1])
                    if use_lanky
                    else prim.Remainder(kids[0], kids[1])
                )
            elif op is OpTag.POW:
                val = (
                    lt.Power(kids[0], kids[1])
                    if use_lanky
                    else prim.Power(kids[0], kids[1])
                )
            elif op is OpTag.NEG:
                val = (
                    lt.Product((-1, kids[0]))
                    if use_lanky
                    else prim.Product((-1, kids[0]))
                )
            elif op is OpTag.SELECT:
                from loopty.ir.expr import Select

                val = (
                    Select(kids[0], kids[1], kids[2])
                    if use_lanky
                    else prim.If(kids[0], kids[1], kids[2])
                )
            elif op is OpTag.CMP:
                val = (
                    lt.Comparison(kids[0], lit, kids[1])
                    if use_lanky
                    else prim.Comparison(kids[0], lit, kids[1])
                )
            elif op is OpTag.AND:
                val = lt.LogicalAnd(kids) if use_lanky else prim.LogicalAnd(kids)
            elif op is OpTag.OR:
                val = lt.LogicalOr(kids) if use_lanky else prim.LogicalOr(kids)
            elif op is OpTag.NOT:
                val = lt.LogicalNot(kids[0]) if use_lanky else prim.LogicalNot(kids[0])
            elif op is OpTag.LOAD:
                agg = lt.Var(lit) if use_lanky else prim.Variable(lit)
                idx = kids[0] if len(kids) == 1 else kids
                val = lt.Subscript(agg, idx) if use_lanky else prim.Subscript(agg, idx)
            elif op is OpTag.MIN:
                if use_lanky:
                    val = lt.Extremum("min", kids)
                else:
                    val = prim.Call(prim.Variable("min"), kids)
            elif op is OpTag.MAX:
                if use_lanky:
                    val = lt.Extremum("max", kids)
                else:
                    val = prim.Call(prim.Variable("max"), kids)
            elif op is OpTag.CALL:
                if use_lanky and lit == "abs" and len(kids) == 1:
                    val = lt.Abs(kids[0])
                elif use_lanky and lit in lt.ELEMENTARY_FUNCTIONS and len(kids) == 1:
                    val = lt.Elementary(lit, kids[0])
                else:
                    fn = lt.Var(lit) if use_lanky else prim.Variable(lit)
                    val = lt.Call(fn, kids) if use_lanky else prim.Call(fn, kids)
            elif op is OpTag.LET:
                fn = lt.Var("let") if use_lanky else prim.Variable("let")
                v = lt.Var(lit) if use_lanky else prim.Variable(lit)
                val = (
                    lt.Call(fn, (v, kids[0], kids[1]))
                    if use_lanky
                    else prim.Call(fn, (v, kids[0], kids[1]))
                )
            elif op is OpTag.REDUCE:
                reduce_op, binders = lit
                fn = (
                    lt.Var(f"reduce_{reduce_op}")
                    if use_lanky
                    else prim.Variable(f"reduce_{reduce_op}")
                )
                bvars = tuple(
                    lt.Var(b) if use_lanky else prim.Variable(b) for b in binders
                )
                val = (
                    lt.Call(fn, (*bvars, *kids))
                    if use_lanky
                    else prim.Call(fn, (*bvars, *kids))
                )
            else:
                raise AssertionError(f"Unhandled OpTag: {op}")

            memo[nid] = val

        return memo[node_id]

    # ------------------------------------------------------------------
    # Graph utilities: topological order, evaluation, pruning, cost
    # ------------------------------------------------------------------

    def topological_order(self, roots: NodeId | Sequence[NodeId]) -> list[NodeId]:
        """Return all nodes reachable from ``roots`` in bottom-up topological order."""
        root_list = [roots] if isinstance(roots, int) else list(roots)
        for r in root_list:
            self._validate_id(r)

        visited: set[NodeId] = set()
        order: list[NodeId] = []
        children = self.children

        for root in root_list:
            if root in visited:
                continue
            stack: list[tuple[NodeId, bool]] = [(root, False)]
            while stack:
                nid, expanded = stack.pop()
                if expanded:
                    order.append(nid)
                    continue
                if nid in visited:
                    continue
                visited.add(nid)
                stack.append((nid, True))
                for cid in reversed(children[nid]):
                    if cid not in visited:
                        stack.append((cid, False))

        return order

    def live_nodes(self, roots: NodeId | Sequence[NodeId]) -> set[NodeId]:
        """Return the set of :data:`NodeId`s reachable from ``roots``."""
        return set(self.topological_order(roots))

    def prune(
        self, roots: NodeId | Sequence[NodeId]
    ) -> tuple[TermArena, dict[NodeId, NodeId]]:
        """Compact the arena to only nodes reachable from ``roots``.

        Returns ``(pruned_arena, old_to_new_id_map)``.
        """
        order = self.topological_order(roots)
        pruned = TermArena(constant_fold=self.constant_fold, fold_hook=self.fold_hook)
        remap: dict[NodeId, NodeId] = {}
        for old_id in order:
            op = self.op_tags[old_id]
            new_kids = tuple(remap[c] for c in self.children[old_id])
            lit = self.literals[old_id]
            lit_key = _const_hash_key(lit) if op is OpTag.CONST else None
            remap[old_id] = pruned._raw_intern(op, new_kids, lit, literal_key=lit_key)
        return pruned, remap

    def evaluate(
        self,
        root: NodeId,
        env: Mapping[str, Any] | None = None,
        *,
        arrays: Mapping[str, Any] | None = None,
        funcs: Mapping[str, Callable[..., Any]] | None = None,
    ) -> Any:
        """Evaluate ``root`` via fast bottom-up topological DAG traversal.

        Every shared subexpression outside ``let``/``reduce`` scopes is
        evaluated at most once.
        """
        self._validate_id(root)
        base_env = dict(env) if env else {}
        arr_map = dict(arrays) if arrays else {}
        fn_map = dict(_DEFAULT_MATH_FUNCS)
        if funcs:
            fn_map.update(funcs)

        return self._eval_in_env(root, base_env, arr_map, fn_map)

    def _eval_in_env(
        self,
        root: NodeId,
        env: dict[str, Any],
        arrays: dict[str, Any],
        funcs: dict[str, Callable[..., Any]],
    ) -> Any:
        op_tags = self.op_tags
        children = self.children
        literals = self.literals

        # Fast iterative pass when no scoped LET, REDUCE, or short-circuit SELECT.
        order = self.topological_order(root)
        has_special = any(
            op_tags[nid] in (OpTag.LET, OpTag.REDUCE, OpTag.SELECT) for nid in order
        )
        if not has_special:
            vals: dict[NodeId, Any] = {}
            for nid in order:
                vals[nid] = self._eval_simple_node(nid, vals, env, arrays, funcs)
            return vals[root]

        # Scoped/short-circuit path: memoize per-environment.
        memo: dict[NodeId, Any] = {}

        def eval_rec(nid: NodeId) -> Any:
            if nid in memo:
                return memo[nid]
            op = op_tags[nid]
            kids = children[nid]
            lit = literals[nid]

            if op is OpTag.SELECT:
                cond_val = bool(eval_rec(kids[0]))
                res = eval_rec(kids[1]) if cond_val else eval_rec(kids[2])
                memo[nid] = res
                return res

            if op is OpTag.LET:
                bound_val = eval_rec(kids[0])
                inner_env = dict(env)
                inner_env[lit] = bound_val
                res = self._eval_in_env(kids[1], inner_env, arrays, funcs)
                memo[nid] = res
                return res

            if op is OpTag.REDUCE:
                reduce_op, binders = lit
                body_id = kids[0]
                bound_ids = kids[1:]
                if len(bound_ids) != 2 * len(binders):
                    raise ValueError(
                        f"Cannot evaluate reduction {reduce_op!r} without bounds"
                    )
                ranges: list[range] = []
                for k in range(len(binders)):
                    lo = int(eval_rec(bound_ids[2 * k]))
                    hi = int(eval_rec(bound_ids[2 * k + 1]))
                    ranges.append(range(lo, hi))
                res = self._eval_reduce(
                    reduce_op, binders, body_id, ranges, env, arrays, funcs
                )
                memo[nid] = res
                return res

            for c in kids:
                if c not in memo:
                    eval_rec(c)
            res = self._eval_simple_node(nid, memo, env, arrays, funcs)
            memo[nid] = res
            return res

        return eval_rec(root)

    def _eval_reduce(
        self,
        reduce_op: str,
        binders: tuple[str, ...],
        body_id: NodeId,
        ranges: list[range],
        env: dict[str, Any],
        arrays: dict[str, Any],
        funcs: dict[str, Callable[..., Any]],
    ) -> Any:
        import itertools

        inner_env = dict(env)
        values: list[Any] = []
        for coords in itertools.product(*ranges):
            for name, coord in zip(binders, coords, strict=True):
                inner_env[name] = coord
            values.append(self._eval_in_env(body_id, inner_env, arrays, funcs))

        if reduce_op == "sum":
            if not values:
                return 0
            acc = values[0]
            for v in values[1:]:
                acc = acc + v
            return acc
        if reduce_op == "prod":
            if not values:
                return 1
            acc = values[0]
            for v in values[1:]:
                acc = acc * v
            return acc
        if reduce_op == "min":
            if not values:
                raise ValueError("Empty min reduction")
            return min(values)
        if reduce_op == "max":
            if not values:
                raise ValueError("Empty max reduction")
            return max(values)
        if reduce_op == "any":
            return any(bool(v) for v in values)
        if reduce_op == "all":
            return all(bool(v) for v in values)
        raise ValueError(f"Unsupported reduction op: {reduce_op!r}")

    def _eval_simple_node(
        self,
        nid: NodeId,
        vals: dict[NodeId, Any],
        env: dict[str, Any],
        arrays: dict[str, Any],
        funcs: dict[str, Callable[..., Any]],
    ) -> Any:
        op = self.op_tags[nid]
        kids = self.children[nid]
        lit = self.literals[nid]

        if op is OpTag.CONST:
            return lit
        if op is OpTag.VAR:
            if lit in env:
                return env[lit]
            raise KeyError(f"Unbound variable in arena evaluation: {lit!r}")
        if op is OpTag.ADD:
            acc = vals[kids[0]]
            for c in kids[1:]:
                acc = acc + vals[c]
            return acc
        if op is OpTag.SUB:
            return vals[kids[0]] - vals[kids[1]]
        if op is OpTag.MUL:
            acc = vals[kids[0]]
            for c in kids[1:]:
                acc = acc * vals[c]
            return acc
        if op is OpTag.DIV:
            return vals[kids[0]] / vals[kids[1]]
        if op is OpTag.FLOORDIV:
            return vals[kids[0]] // vals[kids[1]]
        if op is OpTag.MOD:
            return vals[kids[0]] % vals[kids[1]]
        if op is OpTag.POW:
            return vals[kids[0]] ** vals[kids[1]]
        if op is OpTag.NEG:
            return -vals[kids[0]]
        if op is OpTag.MIN:
            return min(vals[c] for c in kids)
        if op is OpTag.MAX:
            return max(vals[c] for c in kids)
        if op is OpTag.AND:
            return all(bool(vals[c]) for c in kids)
        if op is OpTag.OR:
            return any(bool(vals[c]) for c in kids)
        if op is OpTag.NOT:
            return not bool(vals[kids[0]])
        if op is OpTag.SELECT:
            return vals[kids[1]] if bool(vals[kids[0]]) else vals[kids[2]]
        if op is OpTag.CMP:
            return _CMP_FUNCS[lit](vals[kids[0]], vals[kids[1]])
        if op is OpTag.LOAD:
            arr = arrays[lit] if lit in arrays else env.get(lit)
            if arr is None:
                raise KeyError(f"Unbound array in arena evaluation: {lit!r}")
            idx_vals = tuple(int(vals[c]) for c in kids)
            if len(idx_vals) == 1:
                return arr[idx_vals[0]]
            try:
                return arr[idx_vals]
            except TypeError:
                cur = arr
                for i in idx_vals:
                    cur = cur[i]
                return cur
        if op is OpTag.CALL:
            fn = funcs.get(lit)
            if fn is None:
                raise KeyError(f"Unknown function in arena evaluation: {lit!r}")
            return fn(*(vals[c] for c in kids))
        raise AssertionError(f"Unhandled OpTag: {op}")

    def node_count(self, roots: NodeId | Sequence[NodeId] | None = None) -> int:
        """Unique live node count reachable from ``roots`` (or total arena size)."""
        if roots is None:
            return len(self.op_tags)
        return len(self.topological_order(roots))

    def op_histogram(
        self, roots: NodeId | Sequence[NodeId] | None = None
    ) -> dict[str, int]:
        """Op count histogram reachable from ``roots`` (or across the whole arena)."""
        nodes: Iterable[NodeId] = (
            range(len(self.op_tags)) if roots is None else self.topological_order(roots)
        )
        hist: dict[str, int] = {}
        for nid in nodes:
            name = _OP_TO_NAME[self.op_tags[nid]]
            hist[name] = hist.get(name, 0) + 1
        return hist

    def depth(self, root: NodeId) -> int:
        """Cached DAG depth of ``root`` in $O(1)$."""
        self._validate_id(root)
        return self.depths[root]

    def traits(self, node_id: NodeId) -> TraitMask:
        """Return cached :class:`TraitMask` for ``node_id`` in $O(1)$."""
        self._validate_id(node_id)
        return TraitMask(self.trait_masks[node_id])

    def cost(self, roots: NodeId | Sequence[NodeId]) -> ArenaCost:
        """Compute static :class:`ArenaCost` metrics for ``roots``."""
        root_list = [roots] if isinstance(roots, int) else list(roots)
        order = self.topological_order(root_list)
        hist: dict[str, int] = {}
        flops = 0
        mem_reads = 0
        for nid in order:
            op = self.op_tags[nid]
            name = _OP_TO_NAME[op]
            hist[name] = hist.get(name, 0) + 1
            if op in (OpTag.ADD, OpTag.MUL, OpTag.MIN, OpTag.MAX):
                flops += max(len(self.children[nid]) - 1, 1) * _FLOP_WEIGHTS[op]
            elif op in _FLOP_WEIGHTS:
                flops += _FLOP_WEIGHTS[op]
            if op is OpTag.LOAD:
                mem_reads += 1
        max_depth = max((self.depths[r] for r in root_list), default=0)
        return ArenaCost(
            node_count=len(order),
            total_arena_nodes=len(self.op_tags),
            op_histogram=hist,
            depth=max_depth,
            estimated_flops=flops,
            memory_reads=mem_reads,
        )

    def format_node(self, node_id: NodeId) -> str:
        """Render a concise human-readable representation of ``node_id``."""
        self._validate_id(node_id)
        op = self.op_tags[node_id]
        kids = self.children[node_id]
        lit = self.literals[node_id]
        if op is OpTag.CONST:
            return repr(lit)
        if op is OpTag.VAR:
            return str(lit)
        arg_str = ", ".join(f"%{c}" for c in kids)
        if lit is not None:
            return f"{_OP_TO_NAME[op]}[{lit!r}]({arg_str})"
        return f"{_OP_TO_NAME[op]}({arg_str})"

    def dump(self, roots: NodeId | Sequence[NodeId] | None = None) -> str:
        """Dump the arena (or reachable subgraph) as flat SSA-style lines."""
        nodes: Iterable[NodeId] = (
            range(len(self.op_tags)) if roots is None else self.topological_order(roots)
        )
        return "\n".join(f"%{nid} = {self.format_node(nid)}" for nid in nodes)
