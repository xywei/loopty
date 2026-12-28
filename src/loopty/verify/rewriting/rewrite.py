"""Term rewriting, MathRewrite records, and statement/domain condition builders."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import islpy as isl
from lanky.prelude import FinType
from lanky.rewrites import RewriteTerm
from lanky.terms import Comparison, Forall, Var, conjuncts, init_args, render

from loopty.ir.expr import CALL_TYPES, EXPR_NODE_TYPES, VAR_TYPES
from loopty.ir.term import ArrType, Reduction, Stmt, Term

from .identities import (
    Condition,
    Identity,
    IllegalRewrite,
    Match,
    _codomain,
    _conjunction,
    _kernel_types,
    _refuse_unbound,
    _statement_outer,
    _Walk,
    cited,
)


@dataclass(frozen=True, eq=False)
class Kept:
    """An array ``keep=`` stores a nested sum in, and the statement that stores it."""

    name: str
    stmt: str
    indices: tuple[str, ...]
    spelled: tuple[str, ...]
    shape: tuple[Any, ...]


@dataclass(frozen=True, eq=False)
class Step:
    """One theorem's step: the statements as it found them and as it left them."""

    identity: Identity
    before: Term
    after: Term
    matches: tuple[Match, ...]


@dataclass(frozen=True, eq=False)
class Rewritten:
    """A rewrite of one array's statements by theorems, in order."""

    array: str
    shown: str
    text: str
    before: Term
    after: Term
    steps: tuple[Step, ...]
    #: The arrays ``keep=`` stores the nested sums in, innermost first.
    kept: tuple[Kept, ...] = ()
    #: The program ``into=`` names as the target, or ``None``.
    into: Any = None
    #: The claims ``by=`` names that match nowhere in what the array stores,
    cited: tuple[Identity, ...] = ()
    #: The claim of a structural rewrite, for Lean: the kernel's statement as
    proof: Any = None
    #: Whether ``kept`` holds sums of tables, each computed once over the
    tables: bool = False

    @property
    def matches(self) -> tuple[Match, ...]:
        return tuple(match for step in self.steps for match in step.matches)

    @property
    def conditions(self) -> tuple[Condition, ...]:
        """Every condition of every match, once, with every theorem that needs it."""
        from loopty.verify.hypotheses import structural_key

        found: dict[Any, Condition] = {}
        needs: dict[Any, list[str]] = {}
        index: dict[Any, list[Any]] = {}
        for match in self.matches:
            for condition in match.conditions:
                key = (
                    condition.kind,
                    condition.read_equality,
                    condition.stmt,
                    structural_key(condition.claim),
                    structural_key(condition.over),
                )
                if key not in found and condition.kind == "index":
                    # a statement's conditions on indices under the same sums
                    index.setdefault(_index_group(condition), []).append(key)
                found.setdefault(key, condition)
                names = needs.setdefault(key, [])
                if condition.theorem not in names:
                    names.append(condition.theorem)
        out = []
        merged: set[Any] = set()
        for key, condition in found.items():
            if condition.kind != "index":
                out.append(dataclasses.replace(condition, theorem=_listed(needs[key])))
                continue
            group = _index_group(condition)
            if group in merged:
                continue
            merged.add(group)
            parts = [found[part] for part in index[group]]
            theorems = list(
                dict.fromkeys(name for part in index[group] for name in needs[part])
            )
            over = tuple(
                dict.fromkeys(
                    (name, bound) for part in parts for name, bound in part.over
                )
            )
            out.append(
                dataclasses.replace(
                    condition,
                    claim=_conjunction([part.claim for part in parts]),
                    over=over,
                    theorem=_listed(theorems),
                )
            )
        return tuple(self._told_apart(out))

    def _told_apart(self, conditions: list[Condition]) -> list[Condition]:
        """Each condition another statement also needs, with its statement named."""
        from loopty.verify.hypotheses import structural_key

        statements: dict[Any, set[str]] = {}
        for condition in conditions:
            key = (condition.kind, structural_key(condition.claim))
            statements.setdefault(key, set()).add(condition.stmt)
        out = []
        for condition in conditions:
            if len(statements[(condition.kind, structural_key(condition.claim))]) > 1:
                stmt = self.before.stmt(condition.stmt)
                condition = dataclasses.replace(
                    condition, statement=stmt.text or stmt.id
                )
            out.append(condition)
        return out


def _index_group(condition: Condition) -> Any:
    """Which index conditions share a row: one statement's, under the same sums."""
    from loopty.verify.hypotheses import structural_key

    sums = tuple((name, bound) for name, bound in condition.over if bound is not None)
    return condition.stmt, structural_key(sums), condition.read_equality


def _listed(names: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _named(term: Term) -> set[str]:
    """Every name ``term``'s statements mention: arrays, sizes, loops, in sums too."""
    out: set[str] = set()
    reflected = dict(term.reflected)

    def visit(node: Any) -> None:
        if isinstance(node, Reduction):
            out.update(node.domain.get_var_names(isl.dim_type.param))
            visit(node.body)
        elif isinstance(node, VAR_TYPES):
            out.add(node.name)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    for stmt in term.stmts:
        out.add(stmt.assignee.array)
        visit(stmt.assignee.indices)
        visit(stmt.expr)
        visit(stmt.guard)
        out.update(stmt.domain.get_var_names(isl.dim_type.param))
    for name in list(out):
        if name in reflected:
            visit(reflected[name])
    return out


def set_aside(before: Term, after: Term) -> Term:
    """``after`` with the arrays it does not read, that ``before`` read, set aside."""
    named = _named(after)
    before_named = _named(before)
    unread = tuple(
        name
        for name, typ in after.params
        if isinstance(typ, ArrType)
        and name not in named
        and (name in before_named or name in before.set_aside)
    )
    if unread == after.set_aside:
        return after
    return dataclasses.replace(after, set_aside=unread)


def _occurs(
    identity: Identity, stmt: Stmt, term: Term, types: Mapping[str, Any]
) -> bool:
    """Whether the theorem's right side is in what ``stmt`` stores."""
    walk = _Walk(identity, stmt, term, types, replace=False, pattern=identity.right)
    walk.run(stmt.expr)
    return bool(walk.matches)


def rewrite_term(
    term: Term,
    array: str,
    identities: Sequence[Identity],
    text: str,
    shown: str,
    *,
    equal_reads: bool = False,
    cite: bool = False,
) -> Rewritten:
    """``term`` with what ``array`` stores rewritten by each theorem in turn."""
    from loopty.ir.handles import statement_names

    stmts = [stmt for stmt in term.stmts if stmt.assignee.array == array]
    if not stmts:
        raise IllegalRewrite(f"{text}: {term.name} stores nothing in {shown}")
    named = statement_names(term)
    types = _kernel_types(term)
    current = term
    steps: list[Step] = []
    rests_on: list[Identity] = []
    for identity in identities:
        by_id = {stmt.id: stmt for stmt in current.stmts}
        matches: list[Match] = []
        refused: list[str] = []
        new_stmts = []
        for stmt in current.stmts:
            if stmt.assignee.array != array:
                new_stmts.append(stmt)
                continue
            walk = _Walk(identity, stmt, current, types, equal_reads=equal_reads)
            expr = walk.run(stmt.expr)
            matches.extend(walk.matches)
            refused.extend(walk.refused)
            new_stmts.append(
                stmt if expr is stmt.expr else dataclasses.replace(stmt, expr=expr)
            )
        if not matches and cite:
            rests_on.append(identity)
            continue
        if cite:
            # a claim that matches is applied, into= or not
            _refuse_unbound(identity, text)
        if not matches:
            where = " and ".join(named(stmt.id) for stmt in stmts)
            if any(_occurs(identity, by_id[stmt.id], current, types) for stmt in stmts):
                raise IllegalRewrite(
                    f"{text}: {render(identity.right)}, the right side of "
                    f"{identity.name}, is in what {shown} stores, and its left side "
                    f"is not: state it the other way round, as 'what the kernel "
                    f"says == what it should compute' ({where})"
                )
            reason = ""
            if refused:
                reason = f"; it matched only where {refused[0]}"
            raise IllegalRewrite(
                f"{text}: {render(identity.left)}, the left side of {identity.name}, "
                f"is nowhere in what {shown} stores: {where}{reason}"
            )
        after = dataclasses.replace(current, stmts=tuple(new_stmts))
        steps.append(Step(identity, current, after, tuple(matches)))
        current = after
    return Rewritten(
        array=array,
        shown=shown,
        text=text,
        before=term,
        after=current,
        steps=tuple(steps),
        cited=tuple(rests_on),
    )


def _over_words(term: Term, identity: Identity) -> str:
    """``the complex numbers`` or ``the reals``: what the row reads the terms over."""
    from loopty.verify.summands import _number_sort

    sorts = [_number_sort(typ) for _name, typ in term.params]
    sorts += [_codomain(sort) for _name, sort in identity.variables]
    complex_ = any(getattr(sort, "name", None) == "Complex" for sort in sorts)
    return "the complex numbers" if complex_ else "the reals"


def _stated_statement(stmt: Stmt, term: Term) -> Any:
    """What ``stmt`` stores, in the theorems' spelling, its sums lanky's."""
    from loopty.math import as_stated
    from loopty.verify.unfolding import as_sums

    return as_sums(as_stated(stmt.expr), _statement_outer(stmt, term))


@dataclass(frozen=True, eq=False)
class MathRewrite(RewriteTerm):
    """One theorem's step as the claim of its row, for Lean: ``T == T'`` where it..."""

    step: Any = None
    owner: str = ""
    label: str = ""

    def lean_obligation(self) -> Any:
        from loopty.ir.description import Unstatable
        from loopty.verify.obligations import (
            Claim,
            _declined,
            _lanky_obligations,
            _obligation,
        )
        from loopty.verify.obligations import cited as citations_of
        from loopty.verify.summands import _number_sort

        lanky = _lanky_obligations()
        if not hasattr(lanky, "Rewrite") or "mathlib" not in getattr(
            lanky.Part, "__dataclass_fields__", {}
        ):
            return _declined(
                "this lanky's Lean oracle rewrites no part's goal with its "
                "hypotheses; lanky 0.3 does"
            )
        step: Step = self.step
        theorem_term = cited(step.identity.theorem)
        if theorem_term is None:
            return _declined(f"{step.identity.name} has no statement to restate")
        before = {stmt.id: stmt for stmt in step.before.stmts}
        sorts: dict[str, Any] = {}
        for name, typ in (*step.after.params, *step.after.temporaries):
            sort = _number_sort(typ)
            if sort is not None:
                sorts[name] = sort
        parts = []
        rewritten = sorted({match.stmt for match in step.matches})
        for stmt_id in rewritten:
            old = before[stmt_id]
            new = step.after.stmt(stmt_id)
            claim = Claim(step.after, sorts=sorts)
            claim.coordinates(old.inames)
            claim.hypotheses.append(theorem_term)
            try:
                claim.hypotheses.extend(_domain_conditions(old))
                if old.unnarrowed and old.guard is not None:
                    # the statement runs only where its guard holds, which its
                    from loopty.math import as_stated

                    claim.hypotheses.append(as_stated(old.guard))
                read_indices = set()
                for condition in _stmt_conditions(step, stmt_id):
                    premise = _quantified(condition, old)
                    claim.hypotheses.append(premise)
                    if condition.read_equality:
                        # Normalize variable aliases before applying the identity.
                        # Leave affine equations and quantified guards to other tactics.
                        for eq in conjuncts(premise):
                            if (
                                isinstance(eq, Comparison)
                                and eq.operator == "=="
                                and isinstance(eq.left, Var)
                                and isinstance(eq.right, Var)
                            ):
                                read_indices.add(render(eq))
                goal = Comparison(
                    _stated_statement(old, step.before),
                    "==",
                    _stated_statement(new, step.after),
                )
                closed = claim.close(goal)
            except (Unstatable, IllegalRewrite) as exc:
                return _declined(str(exc))
            guards = [render(part) for part in conjuncts(closed.guard)]
            try:
                position = guards.index(render(theorem_term))
            except ValueError:
                return _declined("the claim is no hypothesis of its own part")
            aliases = tuple(
                lanky.Rewrite(i)
                for i, guard in enumerate(guards)
                if guard in read_indices
            )
            rewrites = (lanky.Rewrite(position),)
            # a guard that aliases two reads is rewritten with the theorem by
            # simp, together; only a theorem alone is rewritten place by place
            instances = [] if aliases else _instances(step, stmt_id, theorem_term)
            if instances:
                rewrites = tuple(
                    lanky.Rewrite(position, arguments) for arguments in instances
                )
            parts.append(
                lanky.Part(
                    f"rewrite_{stmt_id}",
                    f"{step.identity.name} rewrites what {self.owner}'s "
                    f"{old.assignee.array} stores, {old.text or stmt_id}",
                    closed,
                    lanky.Hints(rewrites=(*aliases, *rewrites)),
                    mathlib=True,
                    **citations_of(guards, (step.identity.theorem,)),
                )
            )
        return _obligation(parts, rests_on=(step.identity.fact_id,), decider="")

    def __str__(self) -> str:
        return self.label


def _instances(step: Step, stmt_id: str, theorem: Any) -> list[tuple[Any, ...]]:
    """The theorem at each place it matched, where its right side holds its left."""
    identity = step.identity
    if not isinstance(theorem, Forall) or theorem.guard is not None:
        return []
    if not _reappears(identity.left, identity.right):
        return []
    order = [var.name for var, _domain in theorem.binders]
    out: list[tuple[Any, ...]] = []
    seen: set[str] = set()
    for match in step.matches:
        if match.stmt != stmt_id:
            continue
        sigma = dict(match.sigma)
        if match.within or any(name not in sigma for name in order):
            return []
        arguments = tuple(sigma[name] for name in order)
        key = " | ".join(render(argument) for argument in arguments)
        if key not in seen:
            seen.add(key)
            out.append(arguments)
    return out


def _reappears(left: Any, right: Any) -> bool:
    """Whether a node of ``right`` has ``left``'s head: ``exp`` in ``exp(y*log(2))``."""
    from lanky.terms import Elementary

    def head(node: Any) -> Any:
        if isinstance(node, Elementary):
            return ("elementary", node.function)
        if isinstance(node, CALL_TYPES) and isinstance(node.function, VAR_TYPES):
            return ("call", node.function.name)
        if isinstance(node, EXPR_NODE_TYPES):
            return (type(node).__name__,)
        return None

    wanted = head(left)
    if wanted is None:
        return False

    def visit(node: Any) -> bool:
        if head(node) == wanted:
            return True
        if isinstance(node, EXPR_NODE_TYPES):
            return any(visit(arg) for arg in init_args(node))
        if isinstance(node, tuple):
            return any(visit(item) for item in node)
        return False

    return visit(right)


def _domain_conditions(stmt: Stmt) -> list[Any]:
    """Where ``stmt`` runs, as hypotheses over its loops."""
    from loopty.ir.description import Unstatable, description_of

    described = description_of(stmt.domain)
    if described is None:
        raise Unstatable(f"statement {stmt.id} runs over a set isl computed")
    dims = stmt.domain.get_var_names(isl.dim_type.set)
    return list(conjuncts(described.predicate([Var(name) for name in dims])))


def _stmt_conditions(step: Step, stmt_id: str) -> list[Condition]:
    from loopty.verify.hypotheses import structural_key

    out: list[Condition] = []
    seen: set[Any] = set()
    for match in step.matches:
        if match.stmt != stmt_id:
            continue
        for condition in match.conditions:
            key = (structural_key(condition.claim), structural_key(condition.over))
            if key not in seen:
                seen.add(key)
                out.append(condition)
    return out


def _quantified(condition: Condition, stmt: Stmt) -> Any:
    """A condition over the sums it is under, as a hypothesis of the statement's p..."""
    loops = set(stmt.inames)
    binders = [
        (Var(name), FinType(bound))
        for name, bound in condition.over
        if name not in loops
    ]
    if not binders:
        return condition.claim
    if any(sort.bound is None for _var, sort in binders):
        raise IllegalRewrite(
            f"{condition.text} is under a sum with no bound loopty wrote"
        )
    return Forall(tuple(binders), condition.claim, None)
