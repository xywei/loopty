"""Scalar let-hoisting, shared-sum extraction, and scalar DAG sharing."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from loopy.symbolic import IdentityMapper
from loopy.symbolic import Reduction as LoopyReduction

from loopty.ir.contract import compiled_storage
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    structural_value_key,
)
from loopty.ir.operations import ScalarLiteral
from loopty.ir.promotion import MATH_FUNCTIONS
from loopty.ir.term import (
    Stmt,
    Term,
)

if TYPE_CHECKING:
    from loopty.backends.lower import _Builder
from loopty.ir.expr import (
    ADD_TYPES,
    CALL_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
)

from .utils import _children, _is_literal, _Keys, _names_in, _same_set, walk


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

