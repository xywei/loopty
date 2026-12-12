"""Optional, bounded proposal generation for a pure Real expression.

Only ordinary Schedule.rewrite steps can reach the compiler. The extracted
syntax serves solely as a target for independent directed reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# A soft limit checked between saturation rounds. Even a few rounds of
# distributivity in both directions can give a small kernel a large graph.
_MAX_ROWS = 10_000


@dataclass(frozen=True)
class RewriteSearch:
    """Search one expression or summand using unconditional Real claims over + and *."""

    where: Any
    using: tuple[Any, ...]
    rounds: int = 4
    depth: int = 3
    attempts: int = 64

    def __post_init__(self):
        if not isinstance(self.using, (tuple, list)) or not self.using:
            raise ValueError("give an ordered, nonempty sequence of claims")
        object.__setattr__(self, "using", tuple(self.using))
        for field in ("rounds", "depth", "attempts"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")


def propose(base, request: RewriteSearch):
    """Return a replayed schedule or None for unsupported or unchanged input."""
    try:
        from egglog import EGraph, Expr, String, expr_parts, rewrite, var
        from lanky.derivation import derive
    except ImportError as exc:
        raise ImportError(
            "rewrite search needs egglog 14 and Lanky with lanky.derivation"
        ) from exc

    from lanky.prelude import Real
    from lanky.terms import Add, Product, Subscript, Var

    from loopty.rewriting import IllegalRewrite, identity_of
    from loopty.term import Reduction

    class Scalar(Expr):
        def __init__(self, name: String) -> None: ...
        def __add__(self, other: Scalar) -> Scalar: ...
        def __mul__(self, other: Scalar) -> Scalar: ...

    array = base._array(request.where, "rewrite search")
    term = base.term
    matches = [s for s in term.stmts if s.assignee.array == array]
    if len(matches) != 1:
        return None
    stmt = matches[0]
    if (
        stmt.unnarrowed
        or stmt.kind != "assign"
        or term.array_types[array].dtype != Real
    ):
        return None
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
            return None
        scope = (*scope, *reduction.inames)

    written = {s.assignee.array for s in term.stmts}
    leaves = {}
    representatives = {}
    guarded = stmt.guard is not None
    if guarded and reduction is not None:
        return None

    class Unsupported(Exception):
        pass

    def encode(e, variables=None):
        if type(e) in (Add, Product) and len(e.children) == 2:
            a, b = (encode(child, variables) for child in e.children)
            return a + b if type(e) is Add else a * b
        if variables is not None:
            if type(e) is Var and e.name in variables:
                return variables[e.name]
        elif type(e) is Subscript and type(e.aggregate) is Var:
            name = e.aggregate.name
            if name not in written and term.array_types[name].dtype == Real:
                # Intern the whole read, including its index, in this scope.
                indices = e.index_tuple
                if all(type(i) is Var and i.name in scope for i in indices):
                    read = (name, tuple(i.name for i in indices))
                    if guarded and read not in leaves:
                        from loopty.read_equivalence import compare_reads

                        for previous, cell in representatives.items():
                            if (
                                previous[0] == name
                                and compare_reads(term, stmt, cell, e).equal
                            ):
                                leaves[read] = leaves[previous]
                                break
                        else:
                            representatives[read] = e
                    return Scalar(str(leaves.setdefault(read, len(leaves))))
        raise Unsupported

    try:
        source = encode(stmt.expr if reduction is None else reduction.body)
    except Unsupported:
        return None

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

    graph = EGraph()
    graph.register(source, *rules)
    for step in range(request.rounds + 1):
        if sum(size for _, size in graph.all_function_sizes()) > _MAX_ROWS:
            return None
        if step == request.rounds or not graph.run(1).updated:
            break
    target = expr_parts(graph.extract(source))

    def key(schedule):
        value = schedule.term.stmt(stmt.id).expr
        return expr_parts(encode(value if reduction is None else value.body))

    def apply(schedule, claim):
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

    path = derive(
        base,
        target,
        request.using,
        key=key,
        apply=apply,
        depth=request.depth,
        attempts=request.attempts,
    )
    return path.result if path and path.steps else None
