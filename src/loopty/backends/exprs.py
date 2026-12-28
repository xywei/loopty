"""Term walkers, let-hoisting, and pymbolic expression lowering."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from lanky.ir import (
    Abs as LankyAbs,
)
from lanky.ir import (
    Add as LankyAdd,
)
from lanky.ir import (
    BitwiseXor as LankyBitwiseXor,
)
from lanky.ir import (
    Call as LankyCall,
)
from lanky.ir import (
    Comparison as LankyComparison,
)
from lanky.ir import (
    Elementary as LankyElementary,
)
from lanky.ir import (
    Extremum as LankyExtremum,
)
from lanky.ir import (
    FloorDiv as LankyFloorDiv,
)
from lanky.ir import (
    LeftShift as LankyLeftShift,
)
from lanky.ir import (
    LogicalAnd as LankyLogicalAnd,
)
from lanky.ir import (
    LogicalNot as LankyLogicalNot,
)
from lanky.ir import (
    LogicalOr as LankyLogicalOr,
)
from lanky.ir import (
    OpaqueCall as LankyOpaqueCall,
)
from lanky.ir import (
    Power as LankyPower,
)
from lanky.ir import (
    Product as LankyProduct,
)
from lanky.ir import (
    Quotient as LankyQuotient,
)
from lanky.ir import (
    Remainder as LankyRemainder,
)
from lanky.ir import (
    RightShift as LankyRightShift,
)
from lanky.ir import (
    Subscript as LankySubscript,
)
from lanky.ir import (
    Sum as LankySum,
)
from lanky.ir import (
    Term as LankyTerm,
)
from lanky.ir import (
    Var as LankyVar,
)
from loopy.symbolic import IdentityMapper, TypeCast
from loopy.symbolic import Reduction as LoopyReduction
from pymbolic.mapper import Mapper

from loopty.backends.targets import (
    _OPERATIONS,
    LoweringError,
    is_cuda_target,
)
from loopty.ir.contract import CONVERSIONS, compiled_storage
from loopty.ir.description import fast_init_args
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    BitwiseAnd,
    BitwiseNot,
    BitwiseOr,
    Cast,
    Select,
    structural_value_key,
)
from loopty.ir.library import lowered_call
from loopty.ir.operations import ScalarLiteral
from loopty.ir.promotion import MATH_FUNCTIONS, Promotion
from loopty.ir.term import (
    Access,
    Reduction,
    Stmt,
    Term,
    subtracted,
)
from loopty.verify.isl_reading import affine_form

if TYPE_CHECKING:
    from loopty.backends.lower import _Builder, _NullBuilder
from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
)

#: The functions of :mod:`loopty.math` that loopty defines in the generated code.
_INTRINSICS = (
    "popcount",
    "popcount32",
    "popcount64",
    "clz",
    "clz32",
    "clz64",
    "from_bf16",
    "isfinite",
    "rint",
    "exp1",
)

_BITWISE_LOWER: dict[str, Any] = {
    "bit_and": lambda ops: prim.BitwiseAnd(tuple(ops)),
    "bit_or": lambda ops: prim.BitwiseOr(tuple(ops)),
    "bit_xor": lambda ops: prim.BitwiseXor(tuple(ops)),
    "lshift": lambda ops: prim.LeftShift(*ops),
    "rshift": lambda ops: prim.RightShift(*ops),
}


def _names_in(expr: Any) -> set[str]:
    """Free variable names of a size expression."""
    return {node.name for node in walk(expr) if isinstance(node, VAR_TYPES)}


def _same_set(left: isl.Set, right: isl.Set) -> bool:
    """Are two domains the same set, once their parameters are aligned?"""
    try:
        first = left.align_params(right.get_space())
        second = right.align_params(first.get_space())
    except Exception:  # pragma: no cover - isl declines to align
        return False
    return bool(first.is_equal(second))


def expr_children(expr: Any) -> tuple[Any, ...]:
    """The subexpressions of a node, for the generic walks below."""
    if isinstance(expr, Access):
        return tuple(expr.indices)
    if isinstance(expr, Reduction):
        return (expr.body,)
    if isinstance(expr, SUBSCRIPT_TYPES):
        index = expr.index
        return (expr.aggregate, *(index if isinstance(index, tuple) else (index,)))
    if isinstance(expr, LankyTerm):
        return fast_init_args(expr)
    if isinstance(expr, EXPR_NODE_TYPES):
        if dataclasses.is_dataclass(expr):
            return tuple(getattr(expr, f.name) for f in dataclasses.fields(expr))
        return tuple(expr.__getinitargs__())
    if isinstance(expr, tuple | list):
        return tuple(expr)
    return ()


_children = expr_children


def walk(expr: Any) -> Iterator[Any]:
    """Every node of an expression tree, parents before children."""
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        children = _children(node)
        if children:
            stack.extend(reversed(children))


def _distinguish_scalars(insns: list[Any]) -> list[Any]:
    """Protect equal subexpressions whose immediate literals have different types."""
    def scalars(items: tuple[Any, ...]) -> Iterator[Any]:
        for item in items:
            if _is_literal(item):
                yield item
            elif isinstance(item, tuple):
                yield from scalars(item)

    seen: dict[Any, tuple[Any, ...]] = {}
    protect: set[int] = set()
    for insn in insns:
        exprs = (insn.assignee, insn.expression, tuple(insn.predicates))
        for node in walk(exprs):
            if not isinstance(node, EXPR_NODE_TYPES):
                continue
            values = tuple(scalars(_children(node)))
            if not values:
                continue
            node_key = structural_value_key(node)
            before = seen.setdefault(node_key, values)
            if before is values:
                continue
            for left, right in zip(before, values, strict=True):
                if type(left) is not type(right) or (
                    isinstance(left, np.generic) and left.tobytes() != right.tobytes()
                ):
                    protect.update(
                        id(v) for v in (left, right) if isinstance(v, np.generic)
                    )
    if not protect:
        return insns

    class ProtectScalars(IdentityMapper):
        def get_cache_key(self, expr: Any) -> int:
            # The old expression's equality is precisely what this pass repairs.
            return id(expr)

        def map_constant(self, expr: Any) -> Any:
            return ScalarLiteral.of(expr) if id(expr) in protect else expr

    mapper = ProtectScalars()
    return [insn.with_transformed_expressions(mapper) for insn in insns]


# ``arrays_of`` used to live here, walking one expression for the array names in


#: A sum's path: what C asks before it evaluates the sum, outermost first, as
_Path = tuple[tuple[Any, bool], ...]


def _outermost_loopy_sums(expr: Any) -> list[tuple[Any, _Path]]:
    """The loopy reductions of ``expr`` that no other reduction holds, in order."""
    found: list[tuple[Any, _Path]] = []
    stack: list[tuple[Any, _Path]] = [(expr, ())]
    while stack:
        node, path = stack.pop()
        if isinstance(node, LoopyReduction):
            found.append((node, path))
            continue
        if isinstance(node, IF_TYPES):
            stack.append((node.else_, (*path, (node.condition, False))))
            stack.append((node.then, (*path, (node.condition, True))))
            stack.append((node.condition, path))
            continue
        if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
            holds = isinstance(node, LOGICAL_AND_TYPES)
            operands = tuple(node.children)
            for position in reversed(range(len(operands))):
                asked = tuple((before, holds) for before in operands[:position])
                stack.append((operands[position], (*path, *asked)))
            continue
        children = _children(node)
        if children:
            stack.extend((child, path) for child in reversed(children))
    return found


class _Keys:
    """Exact keys for the nodes of one expression, as small integers."""

    def __init__(self) -> None:
        self._of: dict[int, tuple[Any, int]] = {}
        self._table: dict[Any, int] = {}

    def __call__(self, expr: Any) -> int:
        known = self._of.get(id(expr))
        if known is not None:
            return known[1]
        stack: list[tuple[Any, bool]] = [(expr, False)]
        while stack:
            node, ready = stack.pop()
            if id(node) in self._of:
                continue
            children = () if _is_literal(node) else _children(node)
            if children and not ready:
                stack.append((node, True))
                stack.extend((child, False) for child in reversed(children))
                continue
            if _is_literal(node):
                shape: Any = (
                    ("number", type(node), node.dtype.str, node.tobytes())
                    if isinstance(node, np.generic)
                    else ("number", type(node), repr(node))
                )
            elif isinstance(node, Access):
                shape = (
                    Access,
                    node.array,
                    tuple(self._of[id(child)][1] for child in children),
                )
            elif isinstance(node, Reduction):
                shape = (
                    Reduction,
                    node.op,
                    node.inames,
                    node.exactness,
                    node.unnarrowed,
                    str(node.domain),
                    repr(node.dtype),
                    repr(node.clause),
                    self._of[id(node.body)][1],
                )
            elif children or isinstance(node, EXPR_NODE_TYPES | tuple | list):
                shape = (
                    type(node),
                    tuple(self._of[id(child)][1] for child in children),
                )
            else:
                try:
                    hash(node)
                    shape = ("leaf", type(node), node)
                except TypeError:
                    shape = ("leaf", type(node), repr(node))
            # Retain a strong reference to ``node`` alongside its key so CPython
            self._of[id(node)] = (node, self._table.setdefault(shape, len(self._table)))
        return self._of[id(expr)][1]


def _read_where(paths: Sequence[_Path], key: _Keys) -> Any | None:
    """Where C evaluates a sum it reaches along ``paths``; ``None`` for everywhere."""
    conditions: dict[int, Any] = {}
    conjunctions: set[tuple[tuple[int, bool], ...]] = set()
    for path in paths:
        asked: dict[tuple[int, bool], None] = {}
        for condition, holds in path:
            name = key(condition)
            conditions.setdefault(name, condition)
            asked.setdefault((name, holds), None)
        if not asked:
            return None
        conjunctions.add(tuple(asked))
    # A path that asks one condition true and false is never taken: the
    # condition reads the same cells both times.
    taken = {
        asked
        for asked in conjunctions
        if not any((name, not holds) in asked for name, holds in asked)
    }
    if taken:
        conjunctions = taken
    while True:
        minimal: list[tuple[tuple[int, bool], ...]] = []
        sets: list[frozenset[tuple[int, bool]]] = []
        for asked in sorted(conjunctions, key=lambda asked: (len(asked), asked)):
            mine = frozenset(asked)
            if not any(other <= mine for other in sets):
                minimal.append(asked)
                sets.append(mine)
        holes: dict[Any, tuple[tuple[int, bool], ...]] = {}
        used: set[tuple[tuple[int, bool], ...]] = set()
        shorter: set[tuple[tuple[int, bool], ...]] = set()
        for asked in minimal:
            for position, (name, holds) in enumerate(asked):
                hole = (asked[:position], name, asked[position + 1 :])
                other = holes.get((hole, not holds))
                if other is not None and other not in used:
                    if position == 0 and len(asked) == 1:
                        return None
                    used.update((asked, other))
                    shorter.add(asked[:position] + asked[position + 1 :])
                    break
                holes.setdefault((hole, holds), asked)
        if not used:
            break
        conjunctions = (set(minimal) - used) | shorter

    def conjunction(asked: tuple[tuple[int, bool], ...]) -> Any:
        terms = tuple(
            conditions[name] if holds else prim.LogicalNot(conditions[name])
            for name, holds in asked
        )
        return terms[0] if len(terms) == 1 else prim.LogicalAnd(terms)

    terms = tuple(conjunction(asked) for asked in minimal)
    return terms[0] if len(terms) == 1 else prim.LogicalOr(terms)


class _SumsByName(IdentityMapper):
    """Each reduction ``names`` has a temporary for, read from it instead."""

    def __init__(self, names: Mapping[int, str], key: _Keys) -> None:
        super().__init__()
        self.names = names
        self.key = key

    def get_cache_key(self, expr: Any, *args: Any, **kwargs: Any) -> int:
        return id(expr)

    def map_reduction(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        name = self.names.get(self.key(expr))
        if name is not None:
            return prim.Variable(name)
        return super().map_reduction(expr, *args, **kwargs)


def _shared_sums(
    body: Any,
    prefix: str,
    builder: _Builder,
    forced: Mapping[int, str] | None = None,
) -> tuple[list[tuple[str, Any, Any | None]], Any]:
    """A statement's sums, each computed once, where one is written more than once."""
    key = _Keys()
    found = _outermost_loopy_sums(body)
    keys = [key(reduction) for reduction, _path in found]
    forced_by_key: dict[int, str] = {}
    if forced:
        for name, (reduction, _path) in zip(keys, found, strict=True):
            if id(reduction) in forced:
                forced_by_key.setdefault(name, forced[id(reduction)])
    if len(keys) == len(set(keys)) and not forced_by_key:
        return [], body
    sums: dict[int, Any] = {}
    paths: dict[int, list[_Path]] = {}
    for name, (reduction, path) in zip(keys, found, strict=True):
        sums.setdefault(name, reduction)
        paths.setdefault(name, []).append(path)
    where = {name: _read_where(paths[name], key) for name in sums}
    for condition in where.values():
        if condition is not None and _outermost_loopy_sums(condition):
            return [], body
    names: dict[int, str] = {}
    for name in sums:
        if name in forced_by_key:
            names[name] = forced_by_key[name]
        else:
            names[name] = builder.fresh_argument(f"{prefix}_{len(names)}")
    builder.shared_sums.update(names.values())
    return [(names[name], sums[name], where[name]) for name in sums], (
        _SumsByName(names, key)(body)
    )


def _loopy_reduction_inames(expr: Any) -> frozenset[str]:
    """All reduction binder inames occurring inside ``expr``."""
    found: set[str] = set()
    for node in walk(expr):
        if isinstance(node, LoopyReduction):
            found.update(node.inames)
    return frozenset(found)


def _expr_paths(body: Any, target_key: int, key: _Keys) -> list[_Path]:
    """Paths in ``body`` to every subexpression matching ``target_key``."""
    found: list[_Path] = []
    stack: list[tuple[Any, _Path]] = [(body, ())]
    while stack:
        node, path = stack.pop()
        if not _is_literal(node) and key(node) == target_key:
            found.append(path)
            continue
        if isinstance(node, LoopyReduction):
            stack.append((node.expr, path))
            continue
        if isinstance(node, IF_TYPES):
            stack.append((node.else_, (*path, (node.condition, False))))
            stack.append((node.then, (*path, (node.condition, True))))
            stack.append((node.condition, path))
            continue
        if isinstance(node, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
            holds = isinstance(node, LOGICAL_AND_TYPES)
            operands = tuple(node.children)
            for position in reversed(range(len(operands))):
                asked = tuple((before, holds) for before in operands[:position])
                stack.append((operands[position], (*path, *asked)))
            continue
        children = _children(node)
        if children:
            stack.extend((child, path) for child in reversed(children))
    return found


class _ReplaceExprByKey(IdentityMapper):
    """Replace every subexpression matching ``target_key`` with ``temp_name``."""

    def __init__(self, target_key: int, temp_name: str, key: _Keys) -> None:
        super().__init__()
        self.target_key = target_key
        self.temp_name = temp_name
        self.key = key

    def get_cache_key(self, expr: Any, *args: Any, **kwargs: Any) -> int:
        return id(expr)

    def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_literal(expr) and self.key(expr) == self.target_key:
            return prim.Variable(self.temp_name)
        return super().rec(expr, *args, **kwargs)

    __call__ = rec


def _is_trivial_let(expr: Any) -> bool:
    """Whether ``expr`` is already a leaf variable or literal."""
    return _is_literal(expr) or isinstance(expr, VAR_TYPES | ScalarLiteral)


def _arrays_read_in_loopy_expr(expr: Any, builder: _Builder) -> frozenset[str]:
    """Array and temporary names read by a lowered pymbolic expression."""
    known = (
        set(builder.arr_types)
        | set(builder.ragged.values())
        | set(builder.shared_sums)
        | set(builder.shared_scalars)
        | set(builder.argext_temps)
    )
    return frozenset(_names_in(expr) & known)


def _order_is_prefix(prefix: tuple[int, ...], order: tuple[int, ...]) -> bool:
    """Whether ``prefix`` is a prefix of ``order`` (or empty for hand-built terms)."""
    return not prefix or (len(order) >= len(prefix) and order[: len(prefix)] == prefix)


def _hoist_lets(
    insns: list[Any],
    term: Term,
    builder: _Builder,
    insn_ids: Mapping[str, str],
    own_domains: dict[str, list[isl.Set]],
    sum_statements: dict[str, str],
) -> list[Any]:
    """Hoist explicit :func:`loopty.let` scalar bindings into ``PRIVATE`` temporar..."""
    if not builder.statement_lets:
        return insns
    stmt_by_insn = {insn_ids[stmt.id]: stmt for stmt in term.stmts}
    taken = (
        {insn.id for insn in insns}
        | set(builder.shared_sums)
        | set(builder.shared_scalars)
        | set(builder.argext_temps)
    )
    key = _Keys()

    @dataclass
    class _ActiveLet:
        temp_name: str
        expr_key: int
        stmt: Stmt
        predicates: frozenset[Any]
        reads: frozenset[str]

    active: list[_ActiveLet] = []
    # Every hoisted let in the current loop nest, for WAR edges when a later
    # statement overwrites an array read by the hoisted let.
    all_hoisted: list[tuple[str, tuple[int, ...], frozenset[str]]] = []
    out: list[Any] = []

    for insn in insns:
        stmt = stmt_by_insn.get(insn.id)
        if stmt is None:
            out.append(insn)
            continue

        order_prefix = stmt.order[:-1] if stmt.order else ()
        active = [
            entry
            for entry in active
            if _order_is_prefix(
                entry.stmt.order[:-1] if entry.stmt.order else (), stmt.order
            )
            and (
                bool(entry.stmt.order and stmt.order)
                or entry.stmt.inames == stmt.inames
            )
        ]
        all_hoisted = [
            entry
            for entry in all_hoisted
            if _order_is_prefix(entry[1], stmt.order)
        ]

        current_body = insn.expression
        extra_depends: set[str] = set()
        new_let_insns: list[Any] = []
        pending_active: list[_ActiveLet] = []
        applied: list[tuple[int, str]] = []
        let_index = 0

        red_inames = _loopy_reduction_inames(current_body)
        for raw_let in builder.statement_lets.get(insn.id, ()):
            candidate = raw_let
            for prev_key, prev_name in applied:
                candidate = _ReplaceExprByKey(prev_key, prev_name, key)(candidate)
            if _is_trivial_let(candidate) or _outermost_loopy_sums(candidate):
                continue
            if red_inames and (_names_in(candidate) & red_inames):
                continue
            cand_key = key(candidate)
            paths = _expr_paths(current_body, cand_key, key)
            if not paths:
                continue
            where = _read_where(paths, key)
            if where is not None and (
                _outermost_loopy_sums(where)
                or (red_inames and (_names_in(where) & red_inames))
            ):
                continue

            reused: _ActiveLet | None = None
            if where is None:
                for entry in active:
                    if (
                        entry.expr_key == cand_key
                        and entry.stmt.inames == stmt.inames
                        and (
                            not (entry.stmt.order and stmt.order)
                            or entry.stmt.order[:-1] == order_prefix
                        )
                        and _same_set(entry.stmt.domain, stmt.domain)
                        and (
                            entry.predicates == insn.predicates
                            or not entry.predicates
                        )
                    ):
                        reused = entry
                        break
            if reused is not None:
                current_body = _ReplaceExprByKey(cand_key, reused.temp_name, key)(
                    current_body
                )
                extra_depends.add(reused.temp_name)
                applied.append((cand_key, reused.temp_name))
                continue

            name = builder.fresh_argument(f"let_{insn.id}_{let_index}")
            while name in taken:
                let_index += 1
                name = builder.fresh_argument(f"let_{insn.id}_{let_index}")
            let_index += 1
            taken.add(name)
            builder.shared_scalars.add(name)
            reads = _arrays_read_in_loopy_expr(candidate, builder)
            let_depends = frozenset(insn.depends_on | extra_depends)
            let_preds = (
                insn.predicates if where is None else insn.predicates | {where}
            )
            let_insn = lp.Assignment(
                assignee=prim.Variable(name),
                expression=candidate,
                id=name,
                within_inames=insn.within_inames,
                within_inames_is_final=True,
                depends_on=let_depends,
                depends_on_is_final=True,
                predicates=let_preds,
            )
            own_domains[name] = own_domains[insn.id]
            sum_statements[name] = stmt.id
            new_let_insns.append(let_insn)
            current_body = _ReplaceExprByKey(cand_key, name, key)(current_body)
            extra_depends.add(name)
            applied.append((cand_key, name))
            all_hoisted.append((name, order_prefix, reads))
            if where is None:
                pending_active.append(
                    _ActiveLet(name, cand_key, stmt, insn.predicates, reads)
                )

        written = stmt.assignee.array
        for let_id, _prefix, reads in all_hoisted:
            if written in reads:
                extra_depends.add(let_id)

        out.extend(new_let_insns)
        if new_let_insns or extra_depends:
            out.append(
                insn.copy(
                    expression=current_body,
                    depends_on=frozenset(insn.depends_on | extra_depends),
                )
            )
        else:
            out.append(insn)

        active = [entry for entry in active if written not in entry.reads]
        for entry in pending_active:
            if written not in entry.reads:
                active.append(entry)

    return out


def _scalar_dag(
    expr: Any, builder: _Builder, written: set[str], key: _Keys
) -> tuple[list[Any], ...]:
    """Group uses in a single binary64 formula over immutable input elements."""
    uses: dict[int, list[Any]] = {}
    pending = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, SUBSCRIPT_TYPES):
            if not isinstance(node.aggregate, VAR_TYPES):
                return ()
            name = node.aggregate.name
            if (
                name in written or name not in builder.arr_types
                or compiled_storage(builder.arr_types[name].dtype) != np.float64
                or not all(isinstance(i, VAR_TYPES | int) for i in node.index_tuple)
            ):
                return ()
        elif isinstance(node, ADD_TYPES | PRODUCT_TYPES | QUOTIENT_TYPES):
            group = uses.setdefault(key(node), [])
            group.append(node)
            if len(group) == 1:
                if isinstance(node, QUOTIENT_TYPES):
                    pending.extend((node.numerator, node.denominator))
                else:
                    pending.extend(node.children)
        elif type(node) not in (float, np.float64, int):
            return ()
    return tuple(group for group in uses.values() if len(group) > 1)


def _share_scalars(
    insns: list[Any], builder: _Builder, statements: dict[str, str],
    owners: dict[str, str], *, math_calls: bool,
) -> list[Any]:
    """Share arithmetic within one statement and math calls across statements."""
    written = {name for insn in insns for name in insn.assignee_var_names()}
    calls: dict[tuple, list[tuple[Any, Any]]] = {}
    groups = []
    key = _Keys()
    skip = (LoopyReduction, prim.If, prim.LogicalAnd, prim.LogicalOr)
    for insn in insns:
        if insn.id not in statements or insn.predicates:
            continue
        for uses in _scalar_dag(insn.expression, builder, written, key):
            groups.append([(node, insn) for node in uses])
        if not math_calls:
            continue
        candidates = []
        for node in walk(insn.expression):
            if isinstance(node, skip):
                break
            if isinstance(node, CALL_TYPES):
                if not (
                    isinstance(node.function, VAR_TYPES)
                    and node.function.name in MATH_FUNCTIONS
                ):
                    break
                candidates.append(node)
        else:
            for call in candidates:
                if not written.intersection(_names_in(call)):
                    group = (insn.within_inames, insn.depends_on, key(call))
                    calls.setdefault(group, []).append((call, insn))
    replacements: dict[str, dict[int, str]] = {}
    definitions = {}
    taken = {insn.id for insn in insns}
    for uses in [*calls.values(), *groups]:
        if len(uses) < 2:
            continue
        kind = "call" if isinstance(uses[0][0], CALL_TYPES) else "scalar"
        name = builder.fresh_argument(f"shared_{kind}_{len(definitions)}")
        while name in taken:
            name = builder.fresh_argument(name + "_")
        taken.add(name)
        for node, insn in uses:
            replacements.setdefault(insn.id, {})[id(node)] = name
        definitions[name] = uses[0]
    if not definitions:
        return insns

    class ByName(IdentityMapper):
        def __init__(self, insn_id: str):
            super().__init__()
            self.names = replacements[insn_id]

        def get_cache_key(self, expr: Any) -> int:
            return id(expr)

        def expand(self, expr: Any) -> Any:
            return getattr(super(), expr.mapper_method)(expr)

        def map_call(self, expr: Any) -> Any:
            if (name := self.names.get(id(expr))) is not None:
                return prim.Variable(name)
            return self.expand(expr)

        map_sum = map_product = map_quotient = map_call

    def replace(insn: Any, body: Any) -> Any:
        depends = insn.depends_on | (definitions.keys() & _names_in(body))
        return insn.copy(expression=body, depends_on=frozenset(depends))

    builder.shared_scalars.update(definitions)
    out = []
    for name, (node, insn) in definitions.items():
        mapper = ByName(insn.id)
        body = mapper.expand(node)
        owners[name] = statements[insn.id]
        out.append(replace(insn.copy(id=name, assignee=prim.Variable(name)), body))
    for insn in insns:
        if insn.id in replacements:
            insn = replace(insn, ByName(insn.id)(insn.expression))
        out.append(insn)
    return out


def reductions_of(expr: Any) -> tuple[Reduction, ...]:
    """Every :class:`~loopty.ir.term.Reduction` in ``expr``, outermost first."""
    return tuple(node for node in walk(expr) if isinstance(node, Reduction))


def _reduction_nesting(expr: Any) -> list[tuple[Reduction, tuple[int, ...]]]:
    """Every reduction in ``expr``, with the reductions it is nested in."""
    out: list[tuple[Reduction, tuple[int, ...]]] = []

    def visit(node: Any, enclosing: tuple[int, ...]) -> None:
        if isinstance(node, Reduction):
            position = len(out)
            out.append((node, enclosing))
            visit(node.body, (*enclosing, position))
            return
        for child in _children(node):
            visit(child, enclosing)

    visit(expr, ())
    return out


class ExpressionLowerer(Mapper):
    """Rebuild a term's expression out of plain pymbolic nodes."""

    def __init__(self, lowering: _Builder | _NullBuilder) -> None:
        super().__init__()
        self.lowering = lowering
        #: How many subscripts deep the walk is.
        self._subscripts = 0
        #: Whether the index being lowered keeps its integers' widening, and
        self._widened_index = False
        self._left_out = 0
        #: Each lowered node of a widened subscript that C computes in 64 bits
        self._wide_nodes: dict[int, Any] = {}
        #: The guard the walk is in, when it reads no array; see
        self._on_loops: Any = None
        #: Whether the walk is in a guard at all; see :meth:`_absolute`.
        self._in_guard = False
        #: Active ``let`` target keys while lowering one statement's expression.
        self._let_term_key: _Keys | None = None
        self._let_keys: dict[int, int] = {}
        self._captured_lets: dict[int, Any] = {}

    def start_lets(self, term_key: _Keys, let_keys: dict[int, int]) -> None:
        """Begin capturing lowered subexpressions matching ``let_keys``."""
        self._let_term_key = term_key
        self._let_keys = let_keys
        self._captured_lets = {}

    def finish_lets(self) -> list[Any]:
        """Return captured ``let`` expressions in original bottom-up order."""
        captured = [
            self._captured_lets[idx] for idx in sorted(self._captured_lets)
        ]
        self._let_term_key = None
        self._let_keys = {}
        self._captured_lets = {}
        return captured

    def condition(self, guard: Any) -> Any:
        """Lower a statement's guard."""
        lengths = getattr(self.lowering, "row_lengths", {})
        reads = any(
            isinstance(node, Access | SUBSCRIPT_TYPES)
            or (isinstance(node, VAR_TYPES) and node.name in lengths)
            for node in walk(guard)
        )
        self._in_guard = True
        try:
            if reads:
                return self.rec(guard)
            self._on_loops = guard
            try:
                return self.rec(guard)
            finally:
                self._on_loops = None
        finally:
            self._in_guard = False

    @property
    def in_subscript(self) -> bool:
        """Whether the expression being lowered is index arithmetic."""
        return self._subscripts > 0

    def _indices(self, indices: Sequence[Any]) -> tuple[Any, ...]:
        """Lower the indices of a subscript, each by :meth:`_index`."""
        return tuple(self._index(index) for index in indices)

    def _index(self, index: Any) -> Any:
        """Lower one index of a subscript, widened as everywhere else or not."""
        outer = self._widened_index
        domains = getattr(self.lowering, "extra_domains", None)
        recorded = None if domains is None else len(domains)
        captured_before = dict(self._captured_lets) if self._let_keys else None
        left_out = self._left_out
        self._subscripts += 1
        try:
            self._widened_index = False
            narrow = self.rec(index)
            if self._left_out == left_out:
                return narrow
            form = affine_form(narrow)
            if form is not None and not form.dim(isl.dim_type.div):
                return narrow
            if domains is not None:
                del domains[recorded:]
            if captured_before is not None:
                self._captured_lets = captured_before
            self._widened_index = True
            return self.rec(index)
        finally:
            self._subscripts -= 1
            self._widened_index = outer

    # The dispatcher: native lanky.ir.Term + Loopty plugin nodes are lowered
    # directly here at the Loopy boundary, while raw pymbolic nodes fall through
    # to pymbolic's Mapper.rec.
    def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(expr, Access):
            result = self.map_access(expr)
        elif isinstance(expr, Reduction):
            result = self.map_term_reduction(expr)
        elif (chosen := self._chosen_outside(expr)) is not None:
            result = self.rec(chosen, *args, **kwargs)
        elif isinstance(expr, LankyTerm):
            result = self._lower_lanky_term(expr)
        else:
            result = super().rec(expr, *args, **kwargs)
        if (
            self._let_keys
            and self._let_term_key is not None
            and not _is_literal(expr)
        ):
            idx = self._let_keys.get(self._let_term_key(expr))
            if idx is not None and idx not in self._captured_lets:
                self._captured_lets[idx] = result
        return result

    def _lower_lanky_term(self, expr: LankyTerm) -> Any:
        """Lower a native ``lanky.ir.Term`` or Loopty plugin node to pymbolic."""
        if isinstance(expr, LankyVar):
            return self.map_variable(expr)
        if isinstance(expr, LankyAdd):
            return self.map_sum(expr)
        if isinstance(expr, LankyProduct):
            return self.map_product(expr)
        if isinstance(expr, LankySubscript):
            return self.map_subscript(expr)
        if isinstance(expr, LankyCall):
            return self.map_call(expr)
        if isinstance(expr, LankyComparison):
            return self.map_comparison(expr)
        if isinstance(expr, LankyQuotient):
            return self.map_quotient(expr)
        if isinstance(expr, LankyFloorDiv):
            return self.map_floor_div(expr)
        if isinstance(expr, LankyRemainder):
            return self.map_remainder(expr)
        if isinstance(expr, LankyPower):
            return self.map_power(expr)
        if isinstance(expr, LankyLogicalAnd):
            return self.map_logical_and(expr)
        if isinstance(expr, LankyLogicalOr):
            return self.map_logical_or(expr)
        if isinstance(expr, LankyLogicalNot):
            return self.map_logical_not(expr)
        if isinstance(expr, Select):
            return self.map_if(expr)
        if isinstance(expr, Cast):
            return self._conversion(np.dtype(expr.dtype), expr.operand)
        if isinstance(expr, BitwiseAnd):
            return self.map_bitwise_and(expr)
        if isinstance(expr, BitwiseOr):
            return self.map_bitwise_or(expr)
        if isinstance(expr, LankyBitwiseXor):
            return self.map_bitwise_xor(expr)
        if isinstance(expr, BitwiseNot):
            return self.map_bitwise_not(expr)
        if isinstance(expr, LankyLeftShift):
            return self.map_left_shift(expr)
        if isinstance(expr, LankyRightShift):
            return self.map_right_shift(expr)
        if isinstance(expr, LankyAbs):
            return self.map_lanky_abs(expr)
        if isinstance(expr, LankyExtremum):
            return self.map_extremum(expr)
        if isinstance(expr, LankyElementary):
            return self._math(expr, expr.function, expr.argument)
        if isinstance(expr, LankySum):
            return self.map_lanky_sum(expr)
        if isinstance(expr, LankyOpaqueCall):
            return prim.Call(
                prim.Variable(expr.symbol.name),
                tuple(self.rec(a) for a in expr.arguments),
            )
        return self.handle_unsupported_expression(expr)

    __call__ = rec

    def _chosen_outside(self, expr: Any) -> Any:
        """See :meth:`~loopty.ir.promotion.Promotion.outside`; an address keeps ints."""
        promotion = self.lowering.promotion
        if (
            promotion is None
            or self.in_subscript
            or not isinstance(expr, EXPR_NODE_TYPES)
        ):
            return None
        try:
            return promotion.outside(expr)
        except ValueError as error:
            raise LoweringError(str(error)) from None

    def map_access(self, expr: Access) -> prim.Expression:
        """An array reference in index-type axes becomes one in flat storage."""
        return self.lowering.access(expr.array, self._indices(expr.indices))

    def map_term_reduction(self, expr: Reduction) -> prim.Expression:
        """``Reduction`` becomes ``lp.Reduction``; its domain is collected."""
        reused = self.lowering.reused_reduction(expr)
        if reused is not None:
            return prim.Variable(reused)
        renaming = self.lowering.reduction_rename(expr)
        inames = tuple(renaming.get(name, name) for name in expr.inames)
        self.lowering.add_reduction_domain(expr, inames)
        if expr.op in ("argmin", "argmax"):
            if len(inames) != 1:
                raise LoweringError(
                    f"{expr.op} expects a 1-D reduction domain, got {inames!r}"
                )
            (j_name,) = inames
            self.lowering.argext_inames.append(j_name)
            try:
                if not renaming:
                    lowered_body = self.rec(expr.body)
                else:
                    self.lowering.push_renaming(renaming)
                    try:
                        lowered_body = self.rec(expr.body)
                    finally:
                        self.lowering.pop_renaming()
            finally:
                self.lowering.argext_inames.pop()
            val_dtype = np.dtype(np.int64)
            if self.lowering.promotion is not None:
                native_types, compiled_dtype = self.lowering.promotion.types(expr.body)
                if compiled_dtype is not None:
                    val_dtype = np.dtype(compiled_dtype)
                elif native_types:
                    val_dtype = np.result_type(*native_types)
            best_idx = self.lowering.fresh_argument(f"{expr.op}_idx")
            best_val = self.lowering.fresh_argument(f"{expr.op}_val")
            cur_val = self.lowering.fresh_argument(f"{expr.op}_cur")
            take_flag = self.lowering.fresh_argument(f"{expr.op}_take")
            self.lowering.argext_temps[best_idx] = np.dtype(np.int64)
            self.lowering.argext_temps[best_val] = val_dtype
            self.lowering.argext_temps[cur_val] = val_dtype
            self.lowering.argext_temps[take_flag] = np.dtype(np.int32)
            self.lowering.pending_argexts.append(
                (
                    expr.op,
                    j_name,
                    tuple(self.lowering.argext_inames),
                    lowered_body,
                    val_dtype,
                    best_idx,
                    best_val,
                    cur_val,
                    take_flag,
                )
            )
            return prim.Variable(best_idx)
        operation = _OPERATIONS.get(expr.op, expr.op)
        if not renaming:
            result = LoopyReduction(operation, inames, self._summed(expr))
        else:
            self.lowering.push_renaming(renaming)
            try:
                body = self._summed(expr)
            finally:
                self.lowering.pop_renaming()
            result = LoopyReduction(operation, inames, body)
        self.lowering.note_forced_reduction(expr, result)
        return result

    def map_lanky_sum(self, expr: Any) -> prim.Expression:
        """A lanky ``Sum`` the tracer left in place becomes a loopy reduction."""
        inames = tuple(binder.name for binder, _domain in expr.binders)
        self.lowering.add_binder_domains(expr.binders)
        return LoopyReduction("sum", inames, self._summed(expr))

    def _summed(self, expr: Any) -> Any:
        """The body of a sum, converted where numpy adds its terms in more bits."""
        body = self.rec(expr.body)
        promotion = self.lowering.promotion
        try:
            steps = () if promotion is None else promotion.of_sum(expr)
        except ValueError as error:
            raise LoweringError(str(error)) from None
        for step in steps:
            if step.right is not None:
                body = self._convert(body, step.right)
        return body

    def map_constant(self, expr: Any) -> Any:
        """A Python ``float`` becomes ``np.float64``, a ``complex`` ``np.complex12..."""
        if isinstance(expr, int) and _untyped(expr):
            raise LoweringError(_untyped_message(expr))
        if isinstance(expr, np.generic | bool | int):
            return expr
        if isinstance(expr, float):
            return np.float64(expr)
        if isinstance(expr, complex):
            return np.complex128(expr)
        return expr

    def map_variable(self, expr: Any) -> Any:
        length = getattr(self.lowering, "row_lengths", {}).get(expr.name)
        if length is not None:
            # val.dom[r].size, read from the layout where the body reads it
            counts, row = length
            return self.lowering.row_length(counts, self._index(row))
        return prim.Variable(self.lowering.rename(expr.name))

    def map_subscript(self, expr: Any) -> prim.Expression:
        if not isinstance(expr.aggregate, VAR_TYPES):
            raise LoweringError(f"cannot lower a subscript of {expr.aggregate!r}")
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return self.lowering.access(expr.aggregate.name, self._indices(index))

    def _operation(
        self, expr: Any, operands: Sequence[Any], build: Any
    ) -> prim.Expression:
        """An operation, with its operands converted where numpy's type is not C's."""
        promotion = self.lowering.promotion
        # The plan of the whole operation first: a sum plans the negations
        # it adds, ``a - b``, before they are lowered (Promotion._subtracted).
        steps = () if promotion is None else promotion.steps(expr)
        lowered = [
            operand if _untyped(operand) else self.rec(operand)
            for operand in operands
        ]
        index_sum = (
            self.in_subscript and promotion is not None and promotion.index_sum(expr)
        )
        if self.in_subscript and not self._widened_index:
            narrow = tuple(_without_widening(step) for step in steps)
            self._left_out += sum(
                before is not after for before, after in zip(steps, narrow)
            )
            # An index sum is a widening left out too: whether it may stay in
            # 32 bits is the subscript's question (_index, #149).
            self._left_out += index_sum
            steps = narrow
        if self._widened_index and index_sum:
            return self._wide(self._index_sum(lowered, build))
        if not any(step.converts for step in steps):
            _refuse_untyped(lowered)
            return self._widened(build(lowered), lowered, steps)
        head = [lowered[0]]
        for operand, step in zip(lowered[1:], steps, strict=True):
            if step.left is not None:
                before = head[0] if len(head) == 1 else build(head)
                head = [self._convert(before, step.left)]
            if step.right is not None:
                operand = self._convert(operand, step.right)
            head.append(operand)
            if step.result is not None:
                head = [self._convert(build(head), step.result, narrowing=True)]
        _refuse_untyped(head)
        if len(head) == 1:
            return head[0]
        return self._widened(build(head), lowered, steps)

    def _index_sum(self, lowered: Sequence[Any], build: Any) -> prim.Expression:
        """An index sum of a widened subscript, computed in 64 bits (#149)."""
        operands = list(lowered)
        if not any(self._is_wide(operand) for operand in operands):
            operands[0] = self._convert(operands[0], np.dtype(np.int64))
        return build(operands)

    def _wide(self, node: Any) -> Any:
        """``node``, recorded as computed in 64 bits; see :attr:`_wide_nodes`."""
        self._wide_nodes[id(node)] = node
        return node

    def _is_wide(self, node: Any) -> bool:
        """Whether ``node`` is one :meth:`_wide` recorded."""
        return self._wide_nodes.get(id(node)) is node

    def _widened(self, node: Any, operands: Sequence[Any], steps: Sequence[Any]) -> Any:
        """``node``, recorded as 64 bits wide when an operand is and it is integral."""
        if not any(self._is_wide(operand) for operand in operands):
            return node
        compiled = steps[-1].compiled if steps else None
        if any(step.result is not None for step in steps) or compiled is None:
            return node
        if compiled.kind not in "iu":
            return node
        return self._wide(node)

    def _convert(self, operand: Any, dtype: np.dtype, narrowing: bool = False) -> Any:
        """``operand`` computed in ``dtype``, as a guard on the loops allows."""
        if not narrowing and dtype == np.int64 and self._is_wide(operand):
            # Already 64 bits wide: an index sum of a widened subscript.
            return operand
        if self._on_loops is None or (_is_literal(operand) and not narrowing):
            return _converted(operand, dtype)
        if not narrowing and (dtype == np.float64 or dtype.kind in "iu"):
            return prim.Product((dtype.type(1), operand))
        return TypeCast(dtype, operand)

    def map_sum(self, expr: Any) -> prim.Expression:
        promotion = self.lowering.promotion
        last = len(expr.children) - 1
        if promotion is not None and promotion.subtracts_minimum_int64(expr, last):
            # Add half the modulus by toggling the sign bit. ~INT64_MAX
            start = expr.children[:last]
            left = start[0] if len(start) == 1 else prim.Sum(start)
            sign_bit = prim.BitwiseNot(np.int64(2**63 - 1))
            return prim.BitwiseXor((self.rec(left), sign_bit))
        operands = _subtracted_zero(expr, promotion)
        return self._operation(expr, operands, lambda ops: prim.Sum(tuple(ops)))

    def map_product(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, expr.children, lambda ops: prim.Product(tuple(ops))
        )

    def map_quotient(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.numerator, expr.denominator), lambda ops: prim.Quotient(*ops)
        )

    def map_floor_div(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.numerator, expr.denominator), lambda ops: prim.FloorDiv(*ops)
        )

    def map_remainder(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.numerator, expr.denominator), lambda ops: prim.Remainder(*ops)
        )

    def map_power(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.base, expr.exponent), lambda ops: prim.Power(*ops)
        )

    def map_bitwise_and(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, expr.children, lambda ops: prim.BitwiseAnd(tuple(ops))
        )

    def map_bitwise_or(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, expr.children, lambda ops: prim.BitwiseOr(tuple(ops))
        )

    def map_bitwise_not(self, expr: Any) -> prim.Expression:
        return prim.BitwiseNot(self.rec(expr.child))

    def map_bitwise_xor(self, expr: Any) -> prim.Expression:
        """``a ^ b``, which C computes as numpy does in the type numpy does (#107)."""
        return self._operation(
            expr, expr.children, lambda ops: prim.BitwiseXor(tuple(ops))
        )

    def map_left_shift(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.shiftee, expr.shift), lambda ops: prim.LeftShift(*ops)
        )

    def map_right_shift(self, expr: Any) -> prim.Expression:
        return self._operation(
            expr, (expr.shiftee, expr.shift), lambda ops: prim.RightShift(*ops)
        )

    def map_call(self, expr: Any) -> prim.Expression:
        library = lowered_call(self, expr)  # a function of a target's library
        if library is not None:
            return library
        function = expr.function
        if (
            isinstance(function, VAR_TYPES)
            and function.name == "subgroup_lane_id"
            and not expr.parameters
        ):
            return prim.Call(prim.Variable("loopty_subgroup_lane_id"), ())
        if (
            isinstance(function, VAR_TYPES)
            and function.name == "subgroup_ballot"
            and len(expr.parameters) == 1
        ):
            return prim.Call(
                prim.Variable("loopty_subgroup_ballot"),
                (self.rec(expr.parameters[0]),),
            )
        if (
            isinstance(function, VAR_TYPES)
            and function.name == "abs"
            and len(expr.parameters) == 1
        ):
            return self._absolute(expr, expr.parameters[0])
        if (
            isinstance(function, VAR_TYPES)
            and function.name in _BITWISE_LOWER
            and len(expr.parameters) == 2
        ):
            return self._operation(
                expr, expr.parameters, _BITWISE_LOWER[function.name]
            )
        if (
            isinstance(function, VAR_TYPES)
            and function.name in MATH_FUNCTIONS
            and len(expr.parameters) in (1, 2)
        ):
            if len(expr.parameters) == 2:
                return self._binary_math(expr, function.name, *expr.parameters)
            return self._math(expr, function.name, expr.parameters[0])
        if (
            isinstance(function, VAR_TYPES)
            and function.name in CONVERSIONS
            and len(expr.parameters) == 1
        ):
            return self._conversion(CONVERSIONS[function.name], expr.parameters[0])
        if (
            isinstance(function, VAR_TYPES)
            and function.name == "cast"
            and len(expr.parameters) == 2
            and isinstance(expr.parameters[1], np.generic)
        ):
            return self._conversion(expr.parameters[1].dtype, expr.parameters[0])
        if (
            isinstance(function, VAR_TYPES)
            and function.name == "ipow"
            and len(expr.parameters) == 2
        ):
            return self._integer_power(expr, *expr.parameters)
        return prim.Call(
            self.rec(expr.function), tuple(self.rec(p) for p in expr.parameters)
        )

    def _conversion(self, dtype: np.dtype, operand: Any) -> prim.Expression:
        """A scalar a called kernel converts into its sort's storage, ``np.float32..."""
        promotion = self.lowering.promotion
        compiled = None if promotion is None else promotion.types(operand)[1]
        lowered = self.rec(operand)
        if dtype.kind == "b" and _is_literal(operand):
            # pymbolic takes no truth value for a number; C's is 0 or 1.
            return int(bool(np.real(operand)))
        is_index_var = (
            isinstance(operand, VAR_TYPES)
            and promotion is not None
            and operand.name not in promotion.scalars
            and operand.name not in promotion.arrays
        )
        if compiled == dtype and not (is_index_var and dtype == np.int32):
            return lowered
        if dtype.kind == "b":
            if compiled is not None and compiled.kind == "b":
                return lowered
            return prim.Comparison(lowered, "!=", 0)
        widening = dtype == np.float64 or (
            dtype == np.int64 and compiled is not None and compiled.kind in "bi"
        )
        return self._convert(lowered, dtype, narrowing=not widening)

    def _math(self, expr: Any, name: str, operand: Any) -> prim.Expression:
        """A function of :mod:`loopty.math`, computed in the type numpy computes i..."""
        promotion = self.lowering.promotion
        if promotion is None:
            lowered_name = (
                f"loopty_{name}"
                if name in _INTRINSICS
                else name
            )
            return prim.Call(prim.Variable(lowered_name), (self.rec(operand),))
        native_arg, compiled = promotion.types(operand)
        target = promotion.types(expr)[1]
        if name in ("popcount", "popcount32", "popcount64", "clz", "clz32", "clz64"):
            from loopty.ir.promotion import _weak_integers

            lowered = self.rec(operand)
            if (
                _weak_integers(native_arg)
                and compiled is not None
                and compiled.itemsize < 8
            ):
                lowered = self._convert(lowered, np.dtype(np.int64))
            return prim.Call(prim.Variable(f"loopty_{name}"), (lowered,))
        if name == "from_bf16":
            return prim.Call(prim.Variable("loopty_from_bf16"), (self.rec(operand),))
        if name == "isfinite":
            lowered = self.rec(operand)
            if self._in_guard:
                if compiled is not None and compiled.kind in "biu":
                    return 1
                if compiled is not None and compiled.kind == "f":
                    return _real_isfinite(lowered, compiled)
            if compiled is not None and compiled.kind == "c":
                re = prim.Call(prim.Variable("real"), (lowered,))
                im = prim.Call(prim.Variable("imag"), (lowered,))
                return prim.LogicalAnd((
                    prim.Call(prim.Variable("loopty_isfinite"), (re,)),
                    prim.Call(prim.Variable("loopty_isfinite"), (im,)),
                ))
            if compiled is not None and compiled.kind in "biu":
                lowered = self._convert(lowered, np.dtype(np.float64))
            return prim.Call(prim.Variable("loopty_isfinite"), (lowered,))
        if compiled is not None and compiled.kind != "c":
            if name == "imag":
                return (target if target is not None else compiled).type(0)
            if name in ("real", "conj"):
                lowered = self.rec(operand)
                if target is not None and target != compiled:
                    lowered = self._convert(lowered, target)
                return lowered
        lowered = self.rec(operand)
        if compiled is None or target is None:
            lowered_name = (
                f"loopty_{name}" if name in ("rint", "exp1") else name
            )
            return prim.Call(prim.Variable(lowered_name), (lowered,))
        if compiled.kind == "c":
            if name in ("asin", "acos", "atan") and self.lowering.target == "opencl":
                from loopty.math import _PUBLIC_NAME

                public = _PUBLIC_NAME[name]
                raise LoweringError(
                    f"OpenCL has no complex {public}; use the C target for a "
                    f"complex result or {public}(real(x)) for a real one"
                )
            if name in ("log2", "log10"):
                real_type = np.float32 if target == np.complex64 else np.float64
                base = 2 if name == "log2" else 10
                return prim.Quotient(
                    prim.Call(prim.Variable("log"), (lowered,)),
                    np.log(real_type(base)),
                )
            return prim.Call(prim.Variable(name), (lowered,))
        if target != compiled:
            lowered = self._convert(lowered, target)
        if name in ("floor", "ceil") and target.kind in "biu":
            return lowered
        if name in ("rint", "exp1"):
            return prim.Call(prim.Variable(f"loopty_{name}"), (lowered,))
        if (
            name == "exp2"
            and self.lowering.target == "opencl"
            and target == np.float32
            and self.lowering.fast_math
        ):
            name = "native_exp2"
        elif (
            name == "exp2"
            and is_cuda_target(self.lowering.target)
            and target == np.float32
            and self.lowering.fast_math
        ):
            name = "exp2f"
        elif (
            name in ("log2", "exp2")
            and (self.lowering.target == "c" or is_cuda_target(self.lowering.target))
            and target == np.float32
        ):
            name = f"{name}f"
        return prim.Call(prim.Variable(name), (lowered,))

    def _binary_math(self, expr: Any, name: str, left: Any, right: Any) -> Any:
        """Convert both operands into the dtype of numpy's ufunc loop."""
        promotion = self.lowering.promotion
        target = None if promotion is None else promotion.types(expr)[1]
        if target is None:
            return prim.Call(prim.Variable(name), (self.rec(left), self.rec(right)))
        values = []
        for operand in (left, right):
            value = self.rec(operand)
            if promotion.types(operand)[1] != target:
                value = self._convert(value, target)
            values.append(value)
        x, y = values
        if name == "pow":
            return prim.Power(x, y)
        if name not in ("fmin", "fmax"):
            return prim.Call(prim.Variable(name), (x, y))

        # Numpy's scalar loops preserve the first operand on a tie or two
        # NaNs, and ignore a single NaN (either component of a complex value).
        inclusive = "<=" if name == "fmin" else ">="
        if target.kind == "c":
            xr, yr = (prim.Call(prim.Variable("real"), (v,)) for v in (x, y))
            xi, yi = (prim.Call(prim.Variable("imag"), (v,)) for v in (x, y))
            ordered = prim.LogicalOr((
                prim.Comparison(xr, inclusive[0], yr),
                prim.LogicalAnd((
                    prim.Comparison(xr, "==", yr), prim.Comparison(xi, inclusive, yi),
                )),
            ))
            xnan = prim.LogicalOr((
                prim.Comparison(xr, "!=", xr), prim.Comparison(xi, "!=", xi),
            ))
            ynan = prim.LogicalOr((
                prim.Comparison(yr, "!=", yr), prim.Comparison(yi, "!=", yi),
            ))
            take_x = prim.LogicalOr((
                ynan, prim.LogicalAnd((prim.LogicalNot(xnan), ordered)),
            ))
        else:
            take_x = prim.Comparison(x, inclusive, y)
            if target.kind == "f":
                take_x = prim.LogicalOr((take_x, prim.Comparison(y, "!=", y)))
        return prim.If(take_x, x, y)

    def _integer_power(self, expr: Any, base: Any, exponent: Any) -> prim.Expression:
        """``ipow(x, n)`` of :mod:`loopty.math`: loopy's own integer power."""
        promotion = self.lowering.promotion
        lowered = self.rec(base)
        power = self.rec(exponent)
        if promotion is not None:
            compiled = promotion.types(base)[1]
            target = promotion.types(expr)[1]
            if compiled is not None and target is not None and compiled != target:
                lowered = self._convert(lowered, target)
        return prim.Power(lowered, power)

    def _absolute(self, expr: Any, operand: Any) -> prim.Expression:
        """``abs(operand)``: C's ``abs`` of a number, and numpy's of an integer."""
        promotion = self.lowering.promotion
        native, compiled = (
            (None, None) if promotion is None else promotion.types(operand)
        )
        lowered = self.rec(operand)
        if compiled is None or compiled.kind not in "biu":
            if self._in_guard and compiled is not None and compiled.kind == "f":
                return _real_absolute(lowered, compiled)
            return prim.Call(prim.Variable("abs"), (lowered,))
        truths = bool(native) and all(
            isinstance(sample, bool | np.bool_) for sample in native
        )
        if compiled.kind in "bu" or truths:
            return lowered
        wide = self._is_wide(lowered)
        bits = 63 if wide else 8 * max(compiled.itemsize, 4) - 1
        sign = prim.RightShift(lowered, bits)
        value: Any = prim.Sum(
            (prim.BitwiseXor((lowered, sign)), prim.Product((-1, sign)))
        )
        assert promotion is not None
        steps = promotion.steps(expr)
        for step in steps:
            if step.result is not None:
                value = self._convert(value, step.result, narrowing=True)
        if wide and not steps:
            # abs of an index sum of a widened subscript, in 64 bits too.
            return self._wide(value)
        return value

    def map_comparison(self, expr: Any) -> prim.Expression:
        """A comparison, its sign compared first where C would lose it (#122)."""
        promotion = self.lowering.promotion
        steps = () if promotion is None else promotion.steps(expr)
        sign = steps[0].sign if steps else None
        operands = (expr.left, expr.right)
        if promotion is not None:
            operands = tuple(
                _beyond_integers(operand, promotion.types(other)[1])
                for operand, other in zip(operands, operands[::-1], strict=True)
            )

        def build(ops: Sequence[Any]) -> prim.Expression:
            compared = prim.Comparison(ops[0], expr.operator, ops[1])
            if sign is None:
                return compared
            signed = ops[sign]
            # Whether the comparison holds where the signed operand is
            # negative and the other, unsigned, is not.
            holds = ("<", "<=", "!=") if sign == 0 else (">", ">=", "!=")
            if expr.operator in holds:
                return prim.LogicalOr((prim.Comparison(signed, "<", 0), compared))
            return prim.LogicalAnd((prim.Comparison(signed, ">=", 0), compared))

        return self._operation(expr, operands, build)

    def map_logical_and(self, expr: Any) -> prim.Expression:
        return prim.LogicalAnd(tuple(self.rec(c) for c in expr.children))

    def map_logical_or(self, expr: Any) -> prim.Expression:
        return prim.LogicalOr(tuple(self.rec(c) for c in expr.children))

    def map_logical_not(self, expr: Any) -> prim.Expression:
        return prim.LogicalNot(self.rec(expr.child))

    def map_if(self, expr: Any) -> prim.Expression:
        """A select, ``a if c else b``, which C computes with ``c ? a : b`` (#266)."""
        then, other = self.rec(expr.then), self.rec(expr.else_)
        promotion = self.lowering.promotion
        if promotion is not None and not self.in_subscript:
            wide = promotion.types(expr)[1]
            kinds = [promotion.types(value)[1] for value in (expr.then, expr.else_)]
            if wide in (np.float64, np.complex128) and wide not in kinds:
                # An int32 and a float32, which C would make a float32.
                then = self._convert(then, wide)
        return prim.If(self.rec(expr.condition), then, other)

    def map_lanky_abs(self, expr: Any) -> prim.Expression:
        """lanky's ``Abs``, as a call of ``abs`` is (:meth:`_absolute`)."""
        return self._absolute(expr, expr.operand)

    # lanky's Abs may dispatch under either name depending on its mapper method.
    map_abs = map_lanky_abs

    def map_extremum(self, expr: Any) -> prim.Expression:
        """The smaller or larger value, keeping Python's first value on a tie."""
        promotion = self.lowering.promotion
        if promotion is None:
            # The size mapper feeds loopy's PwAff reader. Its dedicated nodes
            # retain the piecewise-affine shape through the bounds check.
            node = prim.Min if expr.function == "min" else prim.Max
            return node(tuple(self.rec(arg) for arg in expr.arguments))
        types = {promotion.types(arg)[1] for arg in expr.arguments}
        if len(types) == 1:
            dtype = next(iter(types))
            if dtype is not None and dtype.kind in "iu":
                selected = self.rec(expr.arguments[0])
                function = prim.Variable(expr.function)
                for argument in expr.arguments[1:]:
                    selected = function(selected, self.rec(argument))
                return selected
        # A floating-point min/max intrinsic drops a leading NaN and can
        # choose the other signed zero. Python updates only on a strict order.
        chosen = expr.arguments[0]
        operator = "<" if expr.function == "min" else ">"
        for argument in expr.arguments[1:]:
            condition = prim.Comparison(argument, operator, chosen)
            chosen = prim.If(condition, argument, chosen)
        return self.rec(chosen)

    def map_reduction(self, expr: Any) -> prim.Expression:
        """A loopy reduction that is already lowered passes through."""
        return LoopyReduction(expr.operation, tuple(expr.inames), self.rec(expr.expr))

    def handle_unsupported_expression(
        self, expr: Any, *args: Any, **kwargs: Any
    ) -> Any:
        raise LoweringError(
            f"cannot lower {type(expr).__name__} into a loopy expression: {expr!r}"
        )


def _real_isfinite(operand: Any, dtype: np.dtype) -> prim.Expression:
    """``isfinite`` of a real ``operand`` of ``dtype``, written without a call."""
    limit = dtype.type(np.finfo(dtype).max)
    return prim.LogicalAnd((
        prim.Comparison(ScalarLiteral.of(-limit), "<=", operand),
        prim.Comparison(operand, "<=", ScalarLiteral.of(limit)),
    ))


def _real_absolute(operand: Any, dtype: np.dtype) -> prim.Expression:
    """``abs`` of a real ``operand`` of ``dtype``, written without a call (#154)."""
    zero = dtype.type(0)
    return prim.If(
        prim.Comparison(operand, "<", zero),
        prim.Product((dtype.type(-1), operand)),
        prim.If(prim.Comparison(operand, "==", zero), zero, operand),
    )


def _subtracted_zero(expr: Any, promotion: Promotion | None) -> tuple[Any, ...]:
    """The operands of a sum, the integer ``0`` a real difference subtracts as ``-..."""
    children = tuple(expr.children)
    last = len(children) - 1
    zero = children[last]
    if (
        promotion is None
        or not subtracted(expr, last)
        or isinstance(zero, bool)
        or not isinstance(zero, int)
        or zero != 0
    ):
        return children
    steps = promotion.steps(expr)
    dtype = steps[-1].compiled if len(steps) == last else None
    if dtype is None or dtype.kind not in "fc":
        return children
    return (*children[:last], np.finfo(dtype).dtype.type(-0.0))


def _without_widening(step: Any) -> Any:
    """``step`` without converting an operand to an integer dtype."""

    def kept(dtype: np.dtype | None) -> np.dtype | None:
        return dtype if dtype is None or dtype.kind not in "biu" else None

    left, right = kept(step.left), kept(step.right)
    if left is step.left and right is step.right:
        return step
    return dataclasses.replace(step, left=left, right=right)


def _untyped(expr: Any) -> bool:
    """Whether ``expr`` is a Python int loopy cannot type, past 64 bits (#140)."""
    return (
        isinstance(expr, int)
        and not isinstance(expr, bool)
        and not -(2**63) <= expr < 2**63
    )


def _beyond_integers(operand: Any, other: np.dtype | None) -> Any:
    """``operand`` as :meth:`ExpressionLowerer.map_comparison` compares it."""
    if (
        not _untyped(operand)
        or other is None
        or other.kind not in "biu"
        or 0 <= operand < 2**64
    ):
        return operand
    return np.float64(2.0**65 if operand > 0 else -(2.0**65))


def _untyped_message(value: int, where: str = "") -> str:
    """Why an integer literal past 64 bits is refused, and what to write."""
    at = f" at {where}" if where else ""
    exponent = abs(value).bit_length() - 1
    try:
        real = float(value)
    except OverflowError:
        # Past the largest double: numpy refuses it beside a real too.
        fix = (
            "no real holds it either (numpy raises 'int too large to convert "
            "to float'), so compute without it"
        )
    else:
        if abs(value) == 2**exponent:
            spelled = f"{'-' if value < 0 else ''}2.0 ** {exponent}"
        else:
            spelled = repr(real)
        fix = f"write it as a real, {spelled}, which both runs compute with alike"
    return (
        f"the integer {value}{at} is past 64 bits, and the compiled kernel has "
        "no integer type that holds it: loopy types an integer literal as "
        "int32 or int64. Such a literal is written in numpy's type where numpy "
        "computes the operation it stands in in a real or a uint64 that holds "
        f"it, x[i] * 2**70, and nowhere else; {fix}"
    )


def _refuse_untyped(operands: Sequence[Any]) -> None:
    """Refuse an integer literal past 64 bits that no step wrote in a type."""
    for operand in operands:
        if _untyped(operand):
            raise LoweringError(_untyped_message(operand))


def _is_literal(expr: Any) -> bool:
    """Whether ``expr`` is a number, which :func:`_converted` writes in a dtype."""
    return isinstance(expr, bool | int | float | complex | np.number | np.bool_)


def _converted(expr: Any, dtype: np.dtype) -> Any:
    """``expr`` computed in ``dtype``: a literal written in it, anything else cast."""
    if _is_literal(expr):
        return dtype.type(expr)
    return TypeCast(dtype, expr)
