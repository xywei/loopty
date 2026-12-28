"""Optional, bounded proposal generation for a pure Real expression.

Only ordinary Schedule.rewrite steps can reach the compiler. The extracted
syntax serves solely as a target for independent directed reconstruction.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class Derivation[State, Rule]:
    result: State
    steps: tuple[Rule, ...]


def derive[State, Rule, Key: Hashable](
    source: State,
    target: Key,
    rules: Sequence[Rule],
    *,
    key: Callable[[State], Key],
    apply: Callable[[State, Rule], State | None],
    depth: int = 3,
    attempts: int = 64,
) -> Derivation[State, Rule] | None:
    """Find a shortest directed path to a structural key in caller rule order."""
    if depth < 0 or attempts < 0:
        raise ValueError("depth and attempts must be nonnegative")
    first = key(source)
    start = Derivation(source, ())
    if first == target:
        return start
    seen = {first}
    queue = deque([start])
    while queue:
        path = queue.popleft()
        if len(path.steps) >= depth:
            continue
        for rule in rules:
            if not attempts:
                return None
            attempts -= 1
            result = apply(path.result, rule)
            if result is None:
                continue
            identity = key(result)
            if identity in seen:
                continue
            seen.add(identity)
            child = Derivation(result, (*path.steps, rule))
            if identity == target:
                return child
            queue.append(child)
    return None

# A soft limit checked between saturation rounds. Even a few rounds of
# distributivity in both directions can give a small kernel a large graph.
_MAX_ROWS = 10_000


@dataclass(frozen=True)
class ContractionSearch:
    """Retain two passes and optionally split both reductions by each width."""

    where: Any
    blocks: tuple[int, ...] = ()

    def __post_init__(self):
        if not isinstance(self.blocks, (tuple, list)) or any(
            type(width) is not int or width <= 0 for width in self.blocks
        ):
            raise ValueError("blocks must be a sequence of positive integers")
        object.__setattr__(self, "blocks", tuple(dict.fromkeys(self.blocks)))


@dataclass(frozen=True)
class RewriteSearch:
    """Search one expression or summand using unconditional Real claims over + and *."""

    where: Any
    using: tuple[Any, ...]
    rounds: int = 4
    depth: int = 3
    attempts: int = 64
    extractor: str = "tree"
    variants: int = 1

    def __post_init__(self):
        if not isinstance(self.using, (tuple, list)) or not self.using:
            raise ValueError("give an ordered, nonempty sequence of claims")
        object.__setattr__(self, "using", tuple(self.using))
        if self.extractor not in ("tree", "greedy-dag"):
            raise ValueError("extractor must be tree or greedy-dag")
        for field in ("rounds", "depth", "attempts", "variants"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")


def propose(base, request: RewriteSearch | ContractionSearch, *, cache=None):
    """Return a replayed schedule or None for unsupported or unchanged input."""
    return next(iter(proposals(base, request, cache=cache)), None)


def proposals(base, request: RewriteSearch | ContractionSearch | None, *, cache=None):
    """Replay up to variants distinct alternatives, preferred extraction first.

    A single attempt budget covers all targets, including rejected steps.
    The source schedule is never an alternative.
    """
    if request is None:
        return ()
    if isinstance(request, ContractionSearch):
        from benchmarks.experiments.contractions import propose_contraction

        result = propose_contraction(base, request.where)
        if result is None:
            return ()
        if not request.blocks:
            return (result,)
        from benchmarks.experiments.search import _handles

        loops, _ = _handles(result)
        producer, consumer = result.term.stmts
        inner = loops[producer.expr.inames[0]]
        outer = loops[consumer.expr.inames[0]]
        blocked = tuple(
            result.split(inner, width).split(outer, width) for width in request.blocks
        )
        return (result, *blocked)

    try:
        from egglog import EGraph, Expr, String, expr_parts, rewrite, var
    except ImportError as exc:
        raise ImportError("rewrite search needs egglog 14") from exc

    from lanky.prelude import FinType, Real
    from lanky.terms import (
        Add,
        Call,
        Product,
        Quotient,
        Subscript,
        Var,
        structurally_equal,
    )

    from loopty.ir.flow import access_relation, cell_set
    from loopty.ir.term import ArrType, Difference, ExplicitProduct, Reduction
    from loopty.verify.rewriting import IllegalRewrite, identity_of

    class Scalar(Expr):
        def __init__(self, name: String) -> None: ...
        def __add__(self, other: Scalar) -> Scalar: ...
        def __mul__(self, other: Scalar) -> Scalar: ...

    array = base._array(request.where, "rewrite search")
    term = base.term
    matches = [s for s in term.stmts if s.assignee.array == array]
    if len(matches) != 1:
        return ()
    stmt = matches[0]
    if (
        stmt.unnarrowed
        or stmt.kind != "assign"
        or term.array_types[array].dtype != Real
    ):
        return ()
    # Bind one graph to one scalar context. Keep the reduction outside it,
    # so a scalar equality can never reorder, split or remove the sum.
    reduction = stmt.expr if isinstance(stmt.expr, Reduction) else None
    scope = stmt.inames
    if reduction is not None:
        if (
            reduction.op != "sum"
            or reduction.exactness != "approx"
            or reduction.unnarrowed
            or set(scope).intersection(reduction.inames)
        ):
            return ()
        scope = (*scope, *reduction.inames)

    written = {s.assignee.array for s in term.stmts}
    leaves = {}
    representatives = {}
    guarded = stmt.guard is not None
    if guarded and reduction is not None:
        return ()

    class Unsupported(Exception):
        pass

    inputs = dict(term.params)
    domain = stmt.domain if reduction is None else reduction.domain
    checked = set()

    def read_key(e):
        """One immutable Real read, possibly through a Fin-valued input."""
        if type(e) is not Subscript or type(e.aggregate) is not Var:
            raise Unsupported
        name = e.aggregate.name
        array = inputs.get(name)
        if (
            name in written
            or not isinstance(array, ArrType)
            or array.dtype != Real
            or len(e.index_tuple) != array.ndim
        ):
            raise Unsupported
        indices = []
        for axis, index in enumerate(e.index_tuple):
            if type(index) is Var and index.name in scope:
                indices.append(index.name)
                continue
            if (
                type(index) is not Subscript
                or type(index.aggregate) is not Var
                or array.domain is not None
                or any(array.ragged)
            ):
                raise Unsupported
            table = index.aggregate.name
            typ = inputs.get(table)
            if (
                table in written
                or not isinstance(typ, ArrType)
                or typ.domain is not None
                or any(typ.ragged)
                or not isinstance(typ.dtype, FinType)
                or not structurally_equal(typ.dtype.bound, array.axes[axis])
                or len(index.index_tuple) != typ.ndim
                or not all(
                    type(i) is Var and i.name in scope for i in index.index_tuple
                )
            ):
                raise Unsupported
            lookup = (table, tuple(i.name for i in index.index_tuple))
            if lookup not in checked:
                reached = access_relation(scope, domain, index.index_tuple).range()
                if not reached.is_subset(cell_set(typ, reflections=term.reflections)):
                    raise Unsupported
                checked.add(lookup)
            indices.append(lookup)
        return name, tuple(indices)

    def argument(e):
        # Preserve operation types, signed zero, grouping and the full read
        # tuple. Avoid repr, which abbreviates deep subtrees identically.
        if type(e) is Var and e.name not in scope and inputs.get(e.name) == Real:
            return Var, e.name
        if type(e) is Subscript:
            return Subscript, read_key(e)
        if type(e) is int:
            return int, e
        if type(e) is float and isfinite(e):
            return float, e.hex()
        if type(e) in (Add, Product, Difference, ExplicitProduct):
            return type(e), tuple(argument(child) for child in e.children)
        if type(e) is Quotient:
            return Quotient, argument(e.numerator), argument(e.denominator)
        raise Unsupported

    def encode(e, variables=None):
        if type(e) in (Add, Product) and len(e.children) >= 2:
            nodes = [encode(child, variables) for child in e.children]
            is_add = type(e) is Add
            while len(nodes) > 1:
                paired = []
                for idx in range(0, len(nodes), 2):
                    if idx + 1 < len(nodes):
                        a, b = nodes[idx], nodes[idx + 1]
                        paired.append(a + b if is_add else a * b)
                    else:
                        paired.append(nodes[idx])
                nodes = paired
            return nodes[0]
        if variables is not None:
            if type(e) is Var and e.name in variables:
                return variables[e.name]
            raise Unsupported
        if (
            type(e) is Call
            and type(e.function) is Var
            and e.function.name in {"exp", "sin", "cos"}
            and len(e.parameters) == 1
        ):
            # The graph can reuse a whole function value, never rewrite its argument.
            key = (Call, e.function.name, argument(e.parameters[0]))
            return Scalar(str(leaves.setdefault(key, len(leaves))))
        read = read_key(e)
        if guarded and read not in leaves:
            from loopty.verify.read_equivalence import compare_reads

            for previous, cell in representatives.items():
                if previous[0] == read[0] and compare_reads(term, stmt, cell, e).equal:
                    leaves[read] = leaves[previous]
                    break
            else:
                representatives[read] = e
        return Scalar(str(leaves.setdefault(read, len(leaves))))

    try:
        source = encode(stmt.expr if reduction is None else reduction.body)
    except Unsupported:
        return ()

    rules = []
    for claim in request.using:
        identity = identity_of(claim, "rewrite search")
        if identity.hypotheses or any(t != Real for _, t in identity.variables):
            raise ValueError("rewrite search requires unconditional Real claims")
        variables = {name: var(name, Scalar) for name, _ in identity.variables}
        try:
            rules.append(
                rewrite(encode(identity.left, variables)).to(
                    encode(identity.right, variables)
                )
            )
        except Unsupported as exc:
            raise ValueError("only binary sums and products are supported") from exc

    def key(schedule):
        value = schedule.term.stmt(stmt.id).expr
        return expr_parts(encode(value if reduction is None else value.body))

    remaining = request.attempts

    def apply(schedule, claim):
        nonlocal remaining
        remaining -= 1
        try:
            result = schedule.rewrite(request.where, by=claim, equal_reads=guarded)
        except IllegalRewrite:
            return None
        if guarded:
            replayed = result.term.stmt(stmt.id)
            if replayed.domain is not stmt.domain or replayed.guard is not stmt.guard:
                return None
        if reduction is not None:
            # Scalar replay retains the original domain objects, including
            # the source descriptions used to state the Lean obligation.
            value = result.term.stmt(stmt.id).expr
            if (
                not isinstance(value, Reduction)
                or value.op != reduction.op
                or value.inames != reduction.inames
                or value.exactness != reduction.exactness
                or value.domain is not reduction.domain
                or value.loop_domain is not reduction.loop_domain
                or value.unnarrowed
            ):
                return None
        return result

    if cache is not None:
        # Reuse only the path through the abstract expression, never a
        # schedule or its evidence. The current scope supplied the leaves
        # and decides every read equivalence afresh before we get here.
        token = (
            "loopty.scalar-path",
            key(base),
            request.using,
            request.rounds,
            request.depth,
            request.attempts,
            request.extractor,
            request.variants,
            guarded,
            reduction is not None,
        )
        if token in cache:
            results = []
            for expected, indices in cache[token]:
                replay = base
                for index in indices:
                    replay = apply(replay, request.using[index])
                    if replay is None:
                        break
                if replay is None or key(replay) != expected:
                    break
                results.append(replay)
            else:
                return tuple(results)

    graph = EGraph()
    graph.register(source, *rules)
    for step in range(request.rounds + 1):
        if sum(size for _, size in graph.all_function_sizes()) > _MAX_ROWS:
            return ()
        if step == request.rounds or not graph.run(1).updated:
            break
    best = graph.extract(source, extractor=request.extractor)
    targets = [best]
    if request.variants > 1:
        # Allow room for the source, which may itself be the cheapest.
        targets.extend(
            graph.extract_multiple(
                source,
                min(request.variants, request.attempts) + 1,
                extractor=request.extractor,
            )
        )

    seen = {expr_parts(source)}
    results = []
    paths = []
    for expression in targets:
        if not remaining or len(results) == request.variants:
            break
        target = expr_parts(expression)
        if target in seen:
            continue
        seen.add(target)
        path = derive(
            base,
            target,
            request.using,
            key=key,
            apply=apply,
            depth=request.depth,
            attempts=remaining,
        )
        if path and path.steps:
            results.append(path.result)
            if cache is not None:
                indices = tuple(request.using.index(step) for step in path.steps)
                paths.append((target, indices))
    if cache is not None and paths:
        cache[token] = tuple(paths)
    return tuple(results)
