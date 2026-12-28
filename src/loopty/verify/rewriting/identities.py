"""Rewrite identities, pattern matching, type checking, and ISL condition helpers."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import islpy as isl
from lanky.prelude import FinType, FnType, Refined
from lanky.terms import Comparison, Var, conjuncts, init_args, render
from lanky.terms import Sum as LankySum

from loopty.ir.expr import COMPARISON_TYPES, EXPR_NODE_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.term import ArrType, Reduction, Stmt, Term

#: The kind of a math step's equality row: lanky's rewrite shape
KIND = "rewrite"


#: The kind of a row that tests or decides a theorem's condition at the kernel.
CONDITION = "rewrite-condition"


#: The kind of the row that compares the compiled rewritten run with the native one.
COMPARED = "rewrite-compared"


#: The most nodes of a statement a theorem's side is matched against.
_MOST_NODES = 50_000


class IllegalRewrite(TypeError):
    """A math step loopty refuses, with the reason and the fix in the user's terms."""

    def __init__(self, message: str, fact: Any = None) -> None:
        super().__init__(message)
        self.fact = fact


def _base(sort: Any) -> Any:
    while isinstance(sort, Refined):
        sort = sort.base
    return sort


@dataclass(frozen=True, eq=False)
class Identity:
    """A theorem read as a rewrite rule: its left side, its right side, its condit..."""

    theorem: Any
    name: str
    variables: tuple[tuple[str, Any], ...]
    functions: frozenset[str]
    scalars: frozenset[str]
    left: Any
    right: Any
    hypotheses: tuple[tuple[str, Any], ...]

    @property
    def fact_id(self) -> str:
        return getattr(self.theorem, "fact_id", self.name)


def identity_of(theorem: Any, text: str, *, cite: bool = False) -> Identity:
    """``theorem`` as a rule that turns its left side into its right side."""
    name = getattr(theorem, "__name__", None) or getattr(theorem, "qualname", None)
    goal = getattr(theorem, "goal", None)
    variables = getattr(theorem, "variables", None)
    if name is None or variables is None or goal is None:
        raise IllegalRewrite(
            f"{text}: by= takes claims, each stated as 'what the kernel says == "
            f"what it should compute', and {theorem!r} is not one; decorate it "
            "with @claim"
        )
    if not (isinstance(goal, COMPARISON_TYPES) and goal.operator == "=="):
        raise IllegalRewrite(
            f"{text}: {name} concludes {render(goal)}, which is no equation; a "
            "rewrite turns the left side of an equation into its right side"
        )
    variables = tuple(variables)
    functions = frozenset(
        var for var, sort in variables if isinstance(_base(sort), FnType)
    )
    scalars = frozenset(var for var, _ in variables) - functions
    left, right = goal.left, goal.right
    if isinstance(left, VAR_TYPES) and left.name in functions | scalars:
        raise IllegalRewrite(
            f"{text}: the left side of {name} is the variable {left.name}, which "
            "matches every term; state the claim so that its left side says "
            "what the kernel computes"
        )
    identity = Identity(
        theorem=theorem,
        name=name,
        variables=variables,
        functions=functions,
        scalars=scalars,
        left=left,
        right=right,
        hypotheses=tuple(getattr(theorem, "hypotheses", ())),
    )
    if not cite:
        _refuse_unbound(identity, text)
    return identity


def _refuse_unbound(identity: Identity, text: str) -> None:
    """Refuse a rule whose right side names what its left side does not bind."""
    names = identity.functions | identity.scalars
    unbound = _names(identity.right) & names - _names(identity.left)
    if unbound:
        listed = ", ".join(sorted(unbound))
        raise IllegalRewrite(
            f"{text}: the right side of {identity.name} names {listed}, which its "
            "left side does not bind, so a match would not say what to compute; "
            f"state {identity.name} with {listed} on its left side too"
        )


def cited(theorem: Any) -> Any:
    """The statement a rewrite's part states ``theorem`` by, as a hypothesis: its..."""
    return getattr(theorem, "term", None)


def _names(expr: Any) -> set[str]:
    from loopty.verify.hypotheses import _names as names

    return names(expr)


def _kernel_types(term: Term) -> dict[str, Any]:
    """Each array and scalar of ``term`` as Lean reads it, of numbers."""
    from loopty.verify.summands import _kernel_sorts

    types = _kernel_sorts(term)
    for name, typ in term.temporaries:
        from loopty.verify.obligations import _array_sort
        from loopty.verify.summands import _number_sort

        sort = _number_sort(typ)
        if sort is not None:
            types[name] = _array_sort(typ.ndim, sort)
    for stmt in term.stmts:
        for iname in stmt.inames:
            types.setdefault(iname, _int())
    return types


def _int() -> Any:
    from lanky.prelude import Int

    return Int


def _kind(expr: Any, types: Mapping[str, Any]) -> str | None:
    """``ℂ``, ``ℝ`` or ``Int``: what ``expr`` is a number of, or ``None``."""
    from loopty.verify.summands import _kind as kind

    return kind(expr, dict(types))


def _sort_kind(sort: Any) -> str | None:
    """What a theorem's scalar variable is a number of: ``ℂ``, ``ℝ`` or ``Int``."""
    base = _base(sort)
    if isinstance(base, FinType):
        return "Int"
    name = getattr(base, "name", None)
    return {"Complex": "ℂ", "Real": "ℝ", "Nat": "Int", "Int": "Int"}.get(name)


def _codomain(sort: Any) -> Any:
    sort = _base(sort)
    while isinstance(sort, FnType):
        sort = _base(sort.codomain)
    return sort


def _arity(sort: Any) -> int:
    sort = _base(sort)
    count = 0
    while isinstance(sort, FnType):
        count += 1
        sort = _base(sort.codomain)
    return count


def _number_name(sort: Any) -> str | None:
    """``Real`` or ``Complex`` for a sort or an element type of numbers."""
    from loopty.verify.summands import _number_sort

    found = _number_sort(sort)
    return getattr(found, "name", None)


@dataclass(frozen=True, eq=False)
class Condition:
    """A condition a theorem needs, at the kernel: tested, decided or proved by kind."""

    theorem: str
    hypothesis: str
    claim: Any
    kind: str
    over: tuple[tuple[str, Any], ...]
    stmt: str
    #: How the source names the statement's loops, ``(("x_0", "x"), ...)``.
    spelled: tuple[tuple[str, str], ...] = ()
    #: The statement as the source writes it, where the same claim is a row
    statement: str = ""
    #: The statement's guard where it reads data, which isl leaves out of the
    runs_where: str = ""
    read_equality: bool = False

    @property
    def shown(self) -> str:
        """The claim with the statement's loops as the source names them."""
        return render(_respelled(self.claim, self.spelled))

    @property
    def text(self) -> str:
        """``c[t] - y[s] != 0 for every t and every s``."""
        text = self.shown
        if self.over:
            names = dict(self.spelled)
            text += " for " + " and ".join(
                f"every {names.get(name, name)}" for name, _ in self.over
            )
        if self.runs_where:
            text += f" where {self.runs_where}"
        if self.statement:
            text += f", in {self.statement}"
        return text


def _respelled(expr: Any, spelled: Sequence[tuple[str, str]]) -> Any:
    """``expr`` with loops renamed as the source spells them, where none collide."""
    from loopty.verify.hypotheses import _names as names_of
    from loopty.verify.hypotheses import substitute

    names = {old: new for old, new in spelled if old != new}
    used = names_of(expr)
    names = {old: new for old, new in names.items() if old in used}
    if not names:
        return expr
    kept = used - set(names)
    if kept & set(names.values()) or len(set(names.values())) != len(names):
        return expr
    return substitute(expr, {old: Var(new) for old, new in names.items()})


@dataclass(frozen=True, eq=False)
class Match:
    """One place a theorem's left side was found, and what replaced it."""

    identity: Identity
    stmt: str
    old: Any
    new: Any
    stated: Any
    replaced: Any
    sigma: tuple[tuple[str, Any], ...]
    within: tuple[tuple[str, Any], ...]
    conditions: tuple[Condition, ...]


def _statement_outer(stmt: Stmt, term: Term | None = None) -> frozenset[str]:
    """Where the statement runs, conjunct by conjunct, and every size not negative."""
    from loopty.ir.description import description_of

    names = set(stmt.domain.get_var_names(isl.dim_type.param))
    if term is not None:
        names |= set(term.sizes)
    sizes = frozenset(render(Comparison(Var(name), ">=", 0)) for name in names)
    described = description_of(stmt.domain)
    if described is None:
        return sizes
    dims = stmt.domain.get_var_names(isl.dim_type.set)
    predicate = described.predicate([Var(name) for name in dims])
    return sizes | frozenset(render(part) for part in conjuncts(predicate))


def _reduction_parts(reduction: Reduction) -> frozenset[str]:
    from loopty.ir.description import description_of

    described = description_of(reduction.domain)
    if described is None:
        return frozenset()
    dims = reduction.domain.get_var_names(isl.dim_type.set)
    predicate = described.predicate([Var(name) for name in dims])
    return frozenset(render(part) for part in conjuncts(predicate))


def _bound_of(reduction: Reduction, iname: str) -> Any:
    """The exclusive upper bound of one of a sum's binders, as loopty wrote it."""
    from loopty.verify.unfolding import Unstatable, _as_sum

    try:
        found = _as_sum(reduction, frozenset())
    except Unstatable:
        return None
    for var, sort in found.binders:
        if var.name == iname and isinstance(sort, FinType):
            return sort.bound
    return None


class _Walk:
    """One theorem matched against one statement, outermost first, and replaced."""

    def __init__(
        self,
        identity: Identity,
        stmt: Stmt,
        term: Term,
        types: Mapping[str, Any],
        replace: bool = True,
        pattern: Any = None,
        equal_reads: bool = False,
    ) -> None:
        self.equal_reads = equal_reads
        self.identity = identity
        self.stmt = stmt
        self.term = term
        self.types = types
        self.replace = replace
        self.pattern = identity.left if pattern is None else pattern
        self.other = identity.right if pattern is None else identity.left
        self.matches: list[Match] = []
        self.refused: list[str] = []
        self.seen = 0

    def run(self, expr: Any) -> Any:
        outer = _statement_outer(self.stmt, self.term)
        return self.visit(expr, (), outer)

    def visit(self, node: Any, within: tuple, outer: frozenset[str]) -> Any:
        from loopty.math import as_stated
        from loopty.verify.unfolding import Unstatable, _as_sum

        self.seen += 1
        if self.seen > _MOST_NODES:
            return node
        if isinstance(node, tuple):
            items = tuple(self.visit(item, within, outer) for item in node)
            same = all(a is b for a, b in zip(items, node, strict=True))
            return node if same else items
        if isinstance(node, Reduction):
            if isinstance(self.pattern, LankySum) and node.op == "sum":
                try:
                    stated = _as_sum(as_stated(node), outer)
                except Unstatable:
                    stated = None
                if stated is not None:
                    found = self.attempt(node, stated, within, exactness=node.exactness)
                    if found is not None:
                        return found
            bounds = tuple((iname, _bound_of(node, iname)) for iname in node.inames)
            body = self.visit(
                node.body, (*within, *bounds), outer | _reduction_parts(node)
            )
            return node if body is node.body else dataclasses.replace(node, body=body)
        if isinstance(node, EXPR_NODE_TYPES):
            if not isinstance(self.pattern, LankySum):
                found = self.attempt(node, as_stated(node), within)
                if found is not None:
                    return found
            args = init_args(node)
            new = tuple(self.visit(arg, within, outer) for arg in args)
            if all(a is b for a, b in zip(new, args, strict=True)):
                return node
            return type(node)(*new)
        return node

    def attempt(
        self, node: Any, stated: Any, within: tuple, exactness: str | None = None
    ) -> Any:
        """The replacement of ``node`` where the pattern matches it, or ``None``."""
        from loopty.verify.unfolding import _instantiate, _Sections

        identity = self.identity
        outside = frozenset(name for name, _ in within)
        equations = []
        if self.equal_reads and not within and not identity.functions:
            from loopty.verify.read_equivalence import ScopedSections

            matcher = ScopedSections(
                self.term, self.stmt, identity.scalars, equations, self.refused
            )
        else:
            matcher = _Sections(set(identity.functions), set(identity.scalars), outside)
        sigma: dict[str, Any] = {}
        if not matcher.match(self.pattern, stated, sigma, {}):
            return None
        why = _of_its_sorts(identity, sigma, self.types, self.term)
        if why is not None:
            self.refused.append(why)
            return None
        if not self.replace:
            self.matches.append(
                Match(
                    identity,
                    self.stmt.id,
                    node,
                    node,
                    stated,
                    stated,
                    tuple(sigma.items()),
                    within,
                    (),
                )
            )
            return node
        replaced = _instantiate(self.other, sigma, set(identity.functions))
        exactness = exactness or _stored_class(self.term, self.stmt)
        new = _as_kernel(replaced, self.stmt, within, exactness, self.term)
        conditions = _conditions(identity, sigma, self.stmt, within, self.term)
        if equations:
            condition = Condition(
                theorem=identity.name,
                hypothesis="equal reads",
                read_equality=True,
                claim=_conjunction(equations),
                kind="index",
                over=tuple((i, None) for i in self.stmt.inames),
                stmt=self.stmt.id,
                runs_where=(
                    render(self.stmt.guard) if self.stmt.guard is not None else ""
                ),
            )
            if _decided_by_isl(condition, self.term)[0] is not True:
                return None
            conditions = (condition, *conditions)
        self.matches.append(
            Match(
                identity=identity,
                stmt=self.stmt.id,
                old=node,
                new=new,
                stated=stated,
                replaced=replaced,
                sigma=tuple(sigma.items()),
                within=within,
                conditions=conditions,
            )
        )
        return new


def _of_its_sorts(
    identity: Identity, sigma: Mapping[str, Any], types: Mapping[str, Any], term: Term
) -> str | None:
    """Why a binding is not of the sort the theorem takes it at, or ``None``."""
    variables = dict(identity.variables)
    for name, value in sigma.items():
        sort = variables.get(name)
        if sort is None:
            continue
        if name in identity.functions:
            array = (
                value.aggregate.name
                if isinstance(value, SUBSCRIPT_TYPES)
                else (value.name if isinstance(value, VAR_TYPES) else None)
            )
            typ = term.array_types.get(array) if array else None
            if not isinstance(typ, ArrType):
                return (
                    f"{name} of {identity.name} is a family, and matched "
                    f"{render(value)}"
                )
            fixed = (
                len(value.index)
                if isinstance(value, SUBSCRIPT_TYPES) and isinstance(value.index, tuple)
                else (1 if isinstance(value, SUBSCRIPT_TYPES) else 0)
            )
            if typ.ndim - fixed != _arity(sort):
                return (
                    f"{name} of {identity.name} takes {_arity(sort)} indices, and "
                    f"{render(value)} has {typ.ndim - fixed} left"
                )
            want = getattr(_codomain(sort), "name", None)
            got = _number_name(typ.dtype)
            if want in ("Real", "Complex") and want != got:
                return (
                    f"{name} of {identity.name} holds {want} values, and the cells of "
                    f"{array} are not"
                )
            continue
        want = _sort_kind(sort)
        if want is None:
            return (
                f"{name} of {identity.name} is of the sort {sort}, which nothing binds"
            )
        got = _kind(value, types)
        if got != want:
            return (
                f"{name} of {identity.name} is {_sort_word(sort)}, and "
                f"{render(value)}, which it matched, is "
                f"{_kind_word(got)}"
            )
    return None


def _sort_word(sort: Any) -> str:
    base = _base(sort)
    if isinstance(base, FinType):
        return f"a point of Fin[{render(base.bound)}]"
    name = getattr(base, "name", str(base))
    return f"{'an' if name[:1] in 'AEIOU' else 'a'} {name}"


def _kind_word(kind: str | None) -> str:
    return {
        "ℂ": "a complex number",
        "ℝ": "a real number",
        "Int": "an integer",
    }.get(kind, "of no sort loopty reads")


def _stored_class(term: Term, stmt: Stmt) -> str:
    """The class of the array ``stmt`` stores: the class a new sum in it adds at."""
    from loopty.verify.tolerance import element_class

    typ = term.array_types.get(stmt.assignee.array)
    return element_class(typ.dtype) if isinstance(typ, ArrType) else "approx"


def _as_kernel(expr: Any, stmt: Stmt, within: tuple, exactness: str, term: Term) -> Any:
    """A theorem's side, instantiated, as the kernel spells it: calls, loopty's sums."""
    from loopty.math import as_traced

    def visit(node: Any, enclosing: tuple) -> Any:
        if isinstance(node, LankySum):
            binders = []
            for var, sort in node.binders:
                base = _base(sort)
                if not isinstance(base, FinType):
                    raise IllegalRewrite(
                        f"the right side sums over {var.name} in {sort}, and a "
                        "kernel sums over Fin[n]"
                    )
                binders.append((var.name, base.bound))
            if node.guard is not None:
                raise IllegalRewrite(
                    "the right side sums under a condition, which a kernel's sum "
                    "states over its domain; state the claim's sums over Fin[n]"
                )
            inner = (*enclosing, *binders)
            body = visit(node.body, inner)
            domain = _sum_domain(stmt, enclosing, tuple(binders), term)
            return Reduction(
                "sum",
                tuple(name for name, _ in binders),
                domain,
                body,
                exactness,
            )
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            new = tuple(visit(arg, enclosing) for arg in args)
            if all(a is b for a, b in zip(new, args, strict=True)):
                return node
            return type(node)(*new)
        if isinstance(node, tuple):
            return tuple(visit(item, enclosing) for item in node)
        return node

    return visit(as_traced(expr), within)


def _sum_domain(stmt: Stmt, enclosing: tuple, binders: tuple, term: Term) -> isl.Set:
    """The domain of a new sum: the statement's loops, then the sum's own binders."""
    from loopty.ir.description import Description, Disjunct, describe, description_of
    from loopty.ir.flow import _assemble, expr_text, free_names

    table = term.reflections
    reflected: dict[str, Any] = {}
    described = description_of(stmt.domain)
    dims = tuple(stmt.domain.get_var_names(isl.dim_type.set))
    if (
        described is not None
        and len(described.disjuncts) == 1
        and not described.renamings
    ):
        pieces = list(described.disjuncts[0].constraints)
        nonneg = list(described.disjuncts[0].nonneg)
        names = tuple(described.dims)
    else:
        raise IllegalRewrite(
            f"the statement {stmt.text or stmt.id} runs over a set isl computed, and "
            "a sum the rewrite adds is stated over the statement's own domain"
        )
    if names != dims:
        raise IllegalRewrite(
            f"the statement {stmt.text or stmt.id} names its loops apart from its "
            "domain, and a sum the rewrite adds is stated over that domain"
        )
    for name, bound in (*enclosing, *binders):
        if bound is None:
            raise IllegalRewrite(
                f"the sum over {name} has no bound loopty wrote, so a sum inside it "
                "has no domain to be stated over"
            )
        text = expr_text(bound, None, reflected, table)
        pieces.append(f"0 <= {name} < {text}")
        nonneg.extend(
            sorted(
                free_names(text) - {n for n, _ in (*enclosing, *binders)} - set(dims)
            )
        )
    all_dims = (*dims, *(name for name, _ in binders))
    free: set[str] = set()
    for piece in pieces:
        free |= free_names(piece)
    parameters = sorted(free - set(all_dims))
    nonneg = [name for name in dict.fromkeys(nonneg) if name in parameters]
    out = isl.Set(_assemble(list(all_dims), pieces, parameters, set(nonneg)))
    return describe(
        out,
        Description(
            dims=all_dims,
            names=all_dims,
            disjuncts=(Disjunct(tuple(pieces), tuple(nonneg)),),
            reflected=tuple(reflected.items()),
        ),
    )


def _conditions(
    identity: Identity,
    sigma: Mapping[str, Any],
    stmt: Stmt,
    within: tuple,
    term: Term,
) -> tuple[Condition, ...]:
    """The theorem's conditions at a match, each with its kind and what it is over."""
    from loopty.verify.unfolding import _instantiate

    variables = dict(identity.variables)
    claims: list[tuple[str, Any]] = []
    for name, prop in identity.hypotheses:
        claims.append((name, _instantiate(prop, dict(sigma), set(identity.functions))))
    for name, value in sigma.items():
        sort = _base(variables.get(name))
        if isinstance(sort, FinType):
            bound = _instantiate(sort.bound, dict(sigma), set(identity.functions))
            claims.append(
                (
                    f"{name} in Fin",
                    _conjunction(
                        [Comparison(value, ">=", 0), Comparison(value, "<", bound)]
                    ),
                )
            )
        elif getattr(sort, "name", None) == "Nat":
            claims.append((f"{name} in Nat", Comparison(value, ">=", 0)))
    loops = [(iname, None) for iname in stmt.inames]
    out = []
    for name, claim in claims:
        if claim is True:
            continue
        mentioned = _names(claim)
        over = tuple(
            (iname, bound) for iname, bound in (*loops, *within) if iname in mentioned
        )
        out.append(
            Condition(
                theorem=identity.name,
                hypothesis=name,
                claim=claim,
                kind=_condition_kind(claim, term, over),
                over=over,
                stmt=stmt.id,
                spelled=tuple(
                    zip(stmt.inames, stmt.spelled or stmt.inames, strict=False)
                ),
                runs_where=(
                    render(_spelled_in(stmt.guard, stmt))
                    if stmt.unnarrowed and stmt.guard is not None
                    else ""
                ),
            )
        )
    return tuple(out)


def _conjunction(parts: Sequence[Any]) -> Any:
    from loopty.ir.description import conjunction

    return conjunction(list(parts))


def _condition_kind(claim: Any, term: Term, over: Sequence[Any] = ()) -> str:
    """``index``, ``table`` or ``data``: who settles a condition."""
    from loopty.verify.summands import _number_sort
    from loopty.verify.unfolding import _read

    arrays = _read(claim)
    if not arrays:
        named = _names(claim)
        if any(
            name in named and _number_sort(typ) is not None for name, typ in term.params
        ):
            return "data"
        return "index"
    tables = {name for name, _ in term.tables}
    if arrays <= tables or not over:
        return "table"
    return "data"


def _decided_by_isl(condition: Condition, term: Term) -> tuple[bool | None, str]:
    """Whether isl shows a condition of indices on every point it is over."""
    from loopty.ir.description import description_of
    from loopty.ir.flow import NonAffine, _assemble, expr_text, free_names, size_names

    stmt = term.stmt(condition.stmt)
    described = description_of(stmt.domain)
    if described is None or len(described.disjuncts) != 1:
        return None, "the statement runs over a set isl computed"
    pieces = list(described.disjuncts[0].constraints)
    # A theorem can mention a reduction extent absent from the output
    nonneg = set(described.disjuncts[0].nonneg) | size_names(term)
    dims = list(described.dims)
    loops = set(stmt.inames)
    try:
        for name, bound in condition.over:
            if name in loops:
                continue
            dims.append(name)
            pieces.append(f"0 <= {name} < {expr_text(bound)}")
        negated = []
        for part in conjuncts(condition.claim):
            if not isinstance(part, COMPARISON_TYPES):
                return None, f"{render(part)} is no comparison isl reads"
            operator = {
                "==": "!=",
                "!=": "=",
                "<": ">=",
                "<=": ">",
                ">": "<=",
                ">=": "<",
            }[part.operator]
            if operator == "!=":
                left, right = expr_text(part.left), expr_text(part.right)
                negated.append(f"({left} < {right} or {left} > {right})")
            else:
                negated.append(
                    f"{expr_text(part.left)} {operator} {expr_text(part.right)}"
                )
    except (NonAffine, KeyError) as exc:
        return None, f"isl does not read {render(condition.claim)}: {exc}"
    free: set[str] = set()
    for piece in pieces:
        free |= free_names(piece)
    for piece in negated:
        free |= free_names(piece)
    params = sorted(free - set(dims))
    for piece in negated:
        text = _assemble(dims, [*pieces, piece], params, nonneg)
        failing = isl.Set(text)
        if not failing.is_empty():
            point = failing.sample_point()
            return False, (f"{render(condition.claim)} fails where isl finds {point}")
    return True, f"{render(condition.claim)} holds on every point, isl decides"


def _spelled_in(expr: Any, stmt: Stmt) -> Any:
    """``expr`` with the statement's loops as the source names them."""
    from loopty.verify.hypotheses import substitute

    names = dict(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))
    return substitute(expr, {old: Var(new) for old, new in names.items() if old != new})
