"""Derivation steps, cited library facts, and Lean obligation emission."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import islpy as isl
from lanky.ir import Subscript, Var
from lanky.ledger import Fact, Status
from lanky.rewrites import RewriteTerm
from lanky.terms import init_args, render

from loopty.ir.expr import EXPR_NODE_TYPES
from loopty.ir.term import Reduction, Stmt, Term
from loopty.schedule.streaming.helpers import (
    Blocks,
    IllegalStreaming,
    SplitReduce,
    Walk,
    _dims,
    _walked,
)
from loopty.verify.rewriting import IllegalRewrite, Kept, Rewritten, Rows


def _resolve_cited_fact() -> Any:
    import sys

    pkg = sys.modules.get("loopty.schedule.streaming")
    return getattr(pkg, "cited_fact", cited_fact) if pkg is not None else cited_fact


#: The kind of a derivation step's equality row.
KIND = "derivation"


#: The kind of the row isl decides for a derivation step.
DECIDED = "derivation-decided"


@dataclass(eq=False)
class Step:
    """One derivation step, as :class:`Derived` makes its rows."""

    kind: str
    words: str
    reason: str
    decided: tuple[tuple[str, Any], ...] = ()
    kept: tuple[Kept, ...] = ()
    stmts: tuple[str, ...] = ()
    made: Mapping[str, str] = field(default_factory=dict)
    #: What the step's row is stated from for Lean: the blocks a split made,
    blocks: Blocks | None = None
    walk: Walk | None = None
    walk_before: Walk | None = None
    #: The positions in ``decided`` of the rows the step's row stated for Lean
    needs: tuple[int, ...] = ()
    #: Optional explicit ``(module, name)`` claim citations for this step.
    cited: tuple[str | tuple[str, str], ...] = ()
    #: Metadata for a ``split_reduce`` step.
    split_reduce: SplitReduce | None = None

    def __post_init__(self) -> None:
        # refused here, where the step is taken, and not when its rows are read
        cited_facts_for(self)


class Derived(Rows):
    """The rows of one derivation step: its equality, what isl decides, and the run."""

    def __init__(self, rewritten: Rewritten, step: Step, *args: Any) -> None:
        super().__init__(rewritten, *args)
        self.step = step

    def _make(
        self, schedule: Any, arguments: Mapping[str, Any] | None
    ) -> tuple[Fact, ...]:
        from loopty.verify.rewriting import (
            _drawn_terms,
            _schedule_name,
            compared_fact,
        )

        rewritten = self.rewritten
        step = self.step
        owner = rewritten.before.name
        agreed, detail = _drawn_terms(
            rewritten.before, rewritten.after, rewritten.array, rewritten.text
        )
        status = (
            Status.TESTED
            if agreed
            else Status.REFUTED
            if agreed is False
            else Status.ASSUMED
        )
        provenance: dict[str, Any] = {"detail": detail, "rests on": step.reason}
        theorems = cited_facts_for(step)
        # the library fact(s) the row applies join the file's ledger as claims
        # a rewrite cites do (loopty.kernel.cited_claim_facts)
        rests_on = tuple(theorem.fact_id for theorem in theorems)
        # the rows isl decides that the statement for Lean takes as given
        needed = [
            (self.identifier(f"{DECIDED}:{step.kind}:{position}"),
             step.decided[position][0])
            for position in step.needs
        ]
        rests_on = (*rests_on, *(identifier for identifier, _ in needed))
        if needed:
            provenance["needs"] = "; ".join(words for _, words in needed)
        if agreed is False:
            provenance["reason"] = (
                f"{rewritten.text}: the term after the step does not leave what the "
                f"term before it leaves in {rewritten.array}; {detail}"
            )
        elif agreed is None:
            provenance["reason"] = detail
        rows: list[Fact] = [
            Fact(
                id=self.identifier(f"{KIND}:{step.kind}"),
                kind=KIND,
                statement=step.words,
                term=DerivedRewrite(
                    source=(),
                    target=(),
                    rewritten=rewritten,
                    step=step,
                    owner=owner,
                    label=step.words,
                ),
                status=status,
                decided_by=None if status is Status.ASSUMED else "interpreter",
                provenance=provenance,
                where=self.where,
                owner=owner,
                rests_on=rests_on,
            ),
        ]
        for position, decided in enumerate(step.decided):
            words, refuting = decided[0], decided[1]
            decider = decided[2] if len(decided) > 2 else "isl"
            empty = refuting is None or refuting.is_empty()
            rows.append(
                Fact(
                    id=self.identifier(f"{DECIDED}:{step.kind}:{position}"),
                    kind=DECIDED,
                    statement=words,
                    term=None,
                    status=Status.DECIDED if empty else Status.REFUTED,
                    decided_by=decider,
                    provenance=(
                        {
                            "detail": (
                                "read off the term the step left"
                                if decider != "isl"
                                else "checked by isl when the step was taken, which "
                                "refuses the step otherwise"
                                if refuting is None
                                else "isl finds no instance that breaks it"
                            )
                        }
                        if empty
                        else {
                            "reason": f"isl finds {refuting.sample_point()}",
                        }
                    ),
                    where=self.where,
                    owner=owner,
                )
            )
        rows.extend(_state_facts(rewritten, step, owner, self.identifier))
        exactness = Fact(
            id=self.identifier(f"exactness:{rewritten.array}"),
            kind="exactness",
            statement=(
                f"after {rewritten.text}, {rewritten.array} is compared at approx "
                f"(it was {self.was})"
            ),
            term=None,
            status=Status.DECIDED,
            decided_by="type",
            provenance={"detail": f"exactness of {rewritten.array} after a math step"},
            where=self.where,
            owner=owner,
        )
        name = _schedule_name(self, self.kernel) or (
            f"{rewritten.before.name} after {rewritten.text}"
        )
        compared = compared_fact(
            self, arguments, self.compared_id, owner, self.where, name
        )
        return (*rows, exactness, compared)


#: The library fact each derivation step's row applies, by ``(module, name)``;
CITED: dict[str, str | tuple[str, str]] = {
    "running": ("lanky.known", "running_sum_between"),
    "offset": ("lanky.known", "rescaled_running_sum_between"),
    "split_reduce": ("loopty.stdlib.attention", "merged_parts"),
    "split_reduce_sink": ("loopty.stdlib.attention", "sink_merge"),
}


def cited_fact(kind: str | tuple[str, str]) -> Any:
    """Resolve a cited library claim by step kind or ``(module, name)`` pair.

    A step kind that cites nothing gives ``None``. A claim that is named and cannot be
    looked up is refused: without it the row would not say what it rests on.
    """
    import importlib

    if isinstance(kind, tuple) and len(kind) == 2:
        module_name, attr_name = kind
    else:
        entry = CITED.get(kind)
        if entry is None:
            return None
        if isinstance(entry, tuple):
            module_name, attr_name = entry
        else:
            module_name, attr_name = "lanky.known", entry
    claim = f"{module_name}.{attr_name}"
    try:
        found = getattr(importlib.import_module(module_name), attr_name)
    except (ImportError, AttributeError) as exc:
        raise IllegalStreaming(
            f"this step rests on the claim {claim}, which cannot be looked up "
            f"({type(exc).__name__}: {exc}). Without it nobody could tell what the "
            f"step assumes. Install the version of {module_name.partition('.')[0]} "
            "that has it, or leave the step out"
        ) from exc
    if getattr(found, "fact_id", None) is None:
        raise IllegalStreaming(
            f"this step rests on the claim {claim}, and what has that name is a "
            f"{type(found).__name__} and no claim"
        )
    return found


def cited_facts_for(step: Any) -> tuple[Any, ...]:
    """All library claims cited by a derivation :class:`Step`, each looked up.

    A claim that cannot be looked up is refused, as :func:`cited_fact` says.
    """
    if step is None:
        return ()
    specs: tuple[str | tuple[str, str], ...] = getattr(step, "cited", ()) or ()
    if not specs:
        found = _resolve_cited_fact()(step.kind)
        return (found,) if found is not None else ()
    out: list[Any] = []
    seen: set[str] = set()
    for spec in specs:
        found = _resolve_cited_fact()(spec)
        if found is None:
            raise IllegalStreaming(
                f"this step rests on {spec!r}, which names no claim that loopty knows"
            )
        fid = found.fact_id
        if fid not in seen:
            seen.add(fid)
            out.append(found)
    return tuple(out)


def _described_set(domain: isl.Set, what: str) -> isl.Set:
    """``domain``, or a copy of it with isl's own text as its description."""
    from loopty.ir.description import (
        Unstatable,
        describe,
        described_by_isl,
        description_of,
    )

    if description_of(domain) is not None:
        return domain
    try:
        described = described_by_isl(domain)
    except Unstatable as exc:
        raise Unstatable(f"{what}: {exc}") from None
    return describe(domain.copy(), described)


def _described_expr(expr: Any, what: str) -> Any:
    """``expr`` with every sum over a set isl computed described."""
    if isinstance(expr, Reduction):
        return dataclasses.replace(
            expr,
            domain=_described_set(expr.domain, what),
            body=_described_expr(expr.body, what),
        )
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        items = tuple(_described_expr(arg, what) for arg in args)
        if all(a is b for a, b in zip(items, args, strict=True)):
            return expr
        return type(expr)(*items)
    if isinstance(expr, tuple):
        return tuple(_described_expr(item, what) for item in expr)
    return expr


def _described_term(term: Term) -> Term:
    """``term`` with every set a step built described, statement by statement."""
    stmts = tuple(
        dataclasses.replace(
            stmt,
            domain=_described_set(stmt.domain, f"where {stmt.text or stmt.id} runs"),
            expr=_described_expr(stmt.expr, f"a sum of {stmt.text or stmt.id}"),
        )
        for stmt in term.stmts
    )
    return dataclasses.replace(term, stmts=stmts)


def _real_sorts(*terms: Term) -> dict[str, Any]:
    from loopty.verify.summands import _number_sort

    sorts: dict[str, Any] = {}
    for term in terms:
        for name, typ in (*term.params, *term.temporaries):
            sort = _number_sort(typ)
            if sort is not None:
                sorts[name] = sort
    return sorts


def _predicate(domain: isl.Set, coords: Mapping[str, Any]) -> Any:
    """That the point ``coords`` (by dimension name) is in ``domain``, described."""
    from loopty.ir.description import description_of

    described = description_of(domain)
    dims = _dims(domain)
    return described.predicate([coords.get(name, Var(name)) for name in dims])


def _store_equation(
    claim: Any, stmt: Stmt, term: Term, renames: Mapping[str, str]
) -> Any:
    """The store equation of ``stmt``."""
    from lanky.prelude import Int
    from lanky.terms import Comparison, Forall

    from loopty.verify.hypotheses import substitute
    from loopty.verify.rewriting import _stated_statement

    fresh = {loop: claim.fresh(f"{loop}_") for loop in stmt.inames}
    renamed = {old: Var(new) for old, new in renames.items()}
    guard = _predicate(stmt.domain, fresh)
    cell = Subscript(
        Var(renames.get(stmt.assignee.array, stmt.assignee.array)),
        tuple(substitute(index, fresh) for index in stmt.assignee.indices),
    )
    value = substitute(substitute(_stated_statement(stmt, term), fresh), renamed)
    return Forall(
        tuple((var, Int) for var in fresh.values()),
        Comparison(cell, "==", value),
        guard,
    )


def _merged_starts(
    claim: Any, term: Term, ids: Sequence[str], renames: Mapping[str, str]
) -> Any:
    """The start pieces of a state, which store one value, as one equation."""
    from lanky.terms import Forall

    from loopty.ir.description import disjunction

    equations = [_store_equation(claim, term.stmt(i), term, renames) for i in ids]
    first = equations[0]
    if len(equations) == 1:
        return first
    names = [var for var, _sort in first.binders]
    guards = [first.guard]
    from loopty.verify.hypotheses import substitute

    for other in equations[1:]:
        mapping = {
            var.name: mine
            for (var, _sort), mine in zip(other.binders, names, strict=True)
        }
        if render(substitute(other.body, mapping)) != render(first.body):
            raise IllegalRewrite(
                "the start pieces of a state store different values, which one "
                "equation does not state"
            )
        guards.append(substitute(other.guard, mapping))
    return Forall(first.binders, first.body, disjunction(guards))


def _args(walk_loops: Sequence[str], t: str, at: str, pins: Sequence[str]) -> str:
    """The arguments a script instantiates an equation over the walk's loops with."""
    out = []
    for loop in walk_loops:
        if loop == t:
            out.append(at)
        elif loop in pins:
            out.append("0")
        else:
            out.append(f"{{x:{loop}}}")
    return " ".join(out)


def _premises(equation: Any) -> str:
    """``(by omega)`` per premise the printer gives an equation, one per conjunct."""
    return " ".join(["(by omega)"] * len(_conjuncts(equation.guard)))


def _cell_text(name: str, index: Sequence[str], t: str, at: str) -> str:
    """``{x:O} {x:b} u'``: a state's cell in a script, at block ``at``."""
    items = [at if loop == t else f"{{x:{loop}}}" for loop in index]
    return f"{{x:{name}}} {' '.join(items)}".strip()


#: The block a script's lambda binds: a primed name, which no Python name is.
U = "u'"


#: The congruence that matches what the walk left with the sums over blocks:
_MATCH_SUMS = (
    "repeat' (first | (with_reducible show Finset.sum _ _ = _; "
    "refine Finset.sum_congr ?_ (fun x' hx' => ?_); "
    "(ext y'; simp only [Finset.mem_filter, Finset.mem_Ico]; omega); "
    "try simp only [Finset.mem_filter, Finset.mem_Ico] at hx') | congr 1)"
)


def _guard_position(closed: Any, hypothesis: Any) -> int:
    from lanky.terms import conjuncts

    guards = [render(part) for part in conjuncts(closed.guard)]
    try:
        return guards.index(render(hypothesis))
    except ValueError:
        raise IllegalRewrite(
            "a hypothesis of the row is not one of its part's"
        ) from None


def _split_parts(rewritten: Rewritten, step: Step, owner: str, lanky: Any) -> list[Any]:
    """split's row: o's statement stores what it stored, its sums in isl's blocks."""
    from lanky.terms import Comparison

    from loopty.verify.obligations import Claim
    from loopty.verify.rewriting import _domain_conditions, _stated_statement

    blocks = step.blocks
    before = _described_term(rewritten.before)
    after = _described_term(rewritten.after)
    old = before.stmt(blocks.stmt)
    new = after.stmt(blocks.stmt)
    claim = Claim(after, sorts=_real_sorts(before, after))
    claim.coordinates(old.inames)
    claim.hypotheses.extend(_domain_conditions(old))
    goal = Comparison(
        _stated_statement(new, after), "==", _stated_statement(old, before)
    )
    closed = claim.close(goal)
    factor = blocks.factor
    pad = " " * len("repeat' (first | (")
    body = [
        "with_reducible show Finset.sum _ _ = _",
        "apply Eq.trans (Finset.sum_fiberwise_of_maps_to "
        f"(g := fun j' => j' / {factor}) ?maps _).symm",
        "· refine Finset.sum_congr rfl (fun y' _ => ?_)",
        "  try rw [Finset.filter_filter]",
        "  refine Finset.sum_congr ?_ (fun _ _ => rfl)",
        "  ext x'",
        "  simp only [Finset.mem_filter, Finset.mem_Ico]",
        "  omega",
        "case maps =>",
        "  intro x' hx'",
        "  simp only [Finset.mem_filter, Finset.mem_Ico] at hx' ⊢",
        "  omega) | congr 1)",
    ]
    script = "\n".join(
        ["symm", "repeat' (first | (" + body[0], *(pad + line for line in body[1:])]
    )
    return [
        lanky.Part(
            f"split_{blocks.stmt}",
            f"{rewritten.text}: {old.text or old.id} stores what it stored, its sums "
            "over the blocks isl gives",
            closed,
            lanky.Hints(script=script),
            mathlib=True,
        )
    ]


def _walk_claim(
    after: Term,
    sorts: Mapping[str, Any],
    out: Stmt,
    walk: Walk,
) -> tuple[Any, Any, Any]:
    """The claim over one instance of the output and its row's first block."""
    from loopty.verify.obligations import Claim
    from loopty.verify.rewriting import _domain_conditions

    claim = Claim(after, sorts=sorts)
    coords = claim.coordinates(out.inames)
    first = claim.fresh(f"{walk.t}_first")
    claim.coords.append(first)
    at_first = {name: var for name, var in zip(out.inames, coords, strict=True)}
    at_first[walk.t] = first
    first_set = _described_set(walk.first, "the cell before a row's first block")
    return claim, first, (_domain_conditions(out), _predicate(first_set, at_first))


def _running_parts(
    rewritten: Rewritten, step: Step, owner: str, lanky: Any
) -> tuple[list[Any], tuple[str, ...]]:
    """running's row: after a row's last block, a state is its start and the blocks."""
    from lanky.terms import Comparison

    from loopty.verify.obligations import cited as citations_of
    from loopty.verify.rewriting import _stated_statement

    walk = step.walk
    theorem = _resolve_cited_fact()("running")
    if theorem is None:
        raise IllegalRewrite(
            "this lanky has no running_sum_between; a newer lanky does"
        )
    if walk.empty:
        raise IllegalRewrite(
            "a row with no block is stored apart, and its statement is not stated "
            "for Lean yet"
        )
    before = _described_term(rewritten.before)
    after = _described_term(rewritten.after)
    sorts = _real_sorts(before, after)
    source = before.stmt(walk.stmts[0])
    parts = []
    for out_id in walk.stmts:
        out = after.stmt(out_id)
        claim, first, (where, first_at) = _walk_claim(after, sorts, out, walk)
        claim.hypotheses.append(theorem.term)
        equations = []
        for state in walk.states:
            start = _merged_starts(claim, after, state.start, {})
            step_eq = _store_equation(claim, after.stmt(state.step), after, {})
            claim.hypotheses.extend([start, step_eq])
            equations.append((state, start, step_eq))
        claim.hypotheses.extend(where)
        claim.hypotheses.append(first_at)
        goal = Comparison(
            _stated_statement(out, after), "==", _stated_statement(source, before)
        )
        closed = claim.close(goal)
        fact = f"{{h{_guard_position(closed, theorem.term)}}}"
        lines = []
        t = walk.t
        for k, (state, start, step_eq) in enumerate(equations):
            pins = state.pinned
            acc = _cell_text(state.name, state.indices, t, "u'")
            lines.append(
                f"have k{k} := {fact} {{x:{first.name}}} {{x:{t}}} _ "
                f"(fun u' => {acc}) _ "
                f"(by omega) (by omega) "
                f"({{h{_guard_position(closed, start)}}} "
                f"{_args(walk.loops, t, '{x:' + first.name + '}', pins)} "
                f"{_premises(start)}) "
                f"(fun u' a' b' c' => {{h{_guard_position(closed, step_eq)}}} "
                f"{_args(walk.loops, t, U, pins)} {_premises(step_eq)})"
            )
        names = " ".join(f"k{k}" for k in range(len(equations)))
        lines.append(f"beta_reduce at {names}")
        lines.append(f"rw [{', '.join(names.split())}]")
        lines.append("try simp only [zero_add]")
        lines.append(_MATCH_SUMS)
        guards = [render(part) for part in _conjuncts(closed.guard)]
        parts.append(
            lanky.Part(
                f"running_{out_id}",
                f"{rewritten.text}: {out.text or out.id} after its row's last block "
                "stores what it stored",
                closed,
                lanky.Hints(script="\n".join(lines)),
                mathlib=True,
                **citations_of(guards, (theorem,)),
            )
        )
    return parts, (theorem.fact_id,)


def _conjuncts(prop: Any) -> tuple[Any, ...]:
    from lanky.terms import conjuncts

    return conjuncts(prop)


def _offset_parts(
    rewritten: Rewritten, step: Step, owner: str, lanky: Any
) -> tuple[list[Any], tuple[str, ...]]:
    """offset's row: o is unchanged, the states kept at exp(-m), whatever m holds."""
    from lanky.terms import Comparison

    from loopty.verify.obligations import cited as citations_of
    from loopty.verify.rewriting import _stated_statement

    walk = step.walk
    old_walk = step.walk_before
    theorem = _resolve_cited_fact()("offset")
    if theorem is None:
        raise IllegalRewrite(
            "this lanky has no rescaled_running_sum_between; a newer lanky does"
        )
    if walk.empty:
        raise IllegalRewrite(
            "a row with no block is stored apart, and its statement is not stated "
            "for Lean yet"
        )
    if walk.read_as != "ratio":
        raise IllegalRewrite(
            "an output read through a log takes the offset out as + m, which is "
            "not stated for Lean yet"
        )
    before = _described_term(rewritten.before)
    after = _described_term(rewritten.after)
    sorts = _real_sorts(before, after)
    offset = walk.offset
    parts = []
    for out_id in walk.stmts:
        out = after.stmt(out_id)
        claim, first, (where, first_at) = _walk_claim(after, sorts, out, walk)
        renames = {
            state.name: claim.fresh(f"{state.name}_before").name
            for state in old_walk.states
        }
        for old_name, new_name in renames.items():
            if old_name in sorts:
                claim.sorts[new_name] = sorts[old_name]
        claim.hypotheses.append(theorem.term)
        olds = []
        for state in old_walk.states:
            start = _merged_starts(claim, before, state.start, renames)
            step_eq = _store_equation(claim, before.stmt(state.step), before, renames)
            claim.hypotheses.extend([start, step_eq])
            olds.append((start, step_eq))
        m_start = None
        if not any(isinstance(node, Reduction) for node in _walked(offset.start_value)):
            m_start = _merged_starts(claim, after, offset.start, {})
            claim.hypotheses.append(m_start)
        weights_eq = None
        weights_stmt = None
        if walk.weights_stmt is not None:
            weights_stmt = after.stmt(walk.weights_stmt)
            weights_eq = _store_equation(claim, weights_stmt, after, {})
            claim.hypotheses.append(weights_eq)
        rescale_eq = None
        if walk.rescale_stmt is not None:
            rescale_eq = _store_equation(
                claim, after.stmt(walk.rescale_stmt), after, {}
            )
            claim.hypotheses.append(rescale_eq)
        news = []
        for state in walk.states:
            start = _merged_starts(claim, after, state.start, {})
            step_eq = _store_equation(claim, after.stmt(state.step), after, {})
            claim.hypotheses.extend([start, step_eq])
            news.append((start, step_eq))
        claim.hypotheses.extend(where)
        claim.hypotheses.append(first_at)
        source = before.stmt(out_id)
        goal = Comparison(
            _stated_statement(out, after),
            "==",
            _renamed_arrays(_stated_statement(source, before), renames),
        )
        closed = claim.close(goal)
        fact = f"{{h{_guard_position(closed, theorem.term)}}}"
        t = walk.t
        f = "{x:" + first.name + "}"
        m = offset.name

        def m_at(at: str) -> str:
            return _cell_text(m, offset.indices, t, at)

        lines = []
        for k, (state, old_state, (a_start, a_step), (b_start, b_step)) in enumerate(
            zip(walk.states, old_walk.states, news, olds, strict=True)
        ):
            pins = state.pinned
            old_pins = old_state.pinned
            a_loops = after.stmt(state.step).inames
            b_loops = before.stmt(old_state.step).inames
            m_loops = after.stmt(offset.step).inames
            kept = _cell_text(state.name, state.indices, t, "u'")
            acc = _cell_text(renames[old_state.name], old_state.indices, t, "u'")
            starts = [
                f"{{h{_guard_position(closed, a_start)}}} "
                f"{_args(a_loops, t, f, pins)} {_premises(a_start)}",
                f"{{h{_guard_position(closed, b_start)}}} "
                f"{_args(b_loops, t, f, old_pins)} {_premises(b_start)}",
            ]
            if m_start is not None:
                starts.append(
                    f"{{h{_guard_position(closed, m_start)}}} "
                    f"{_args(m_loops, t, f, offset.pinned)} {_premises(m_start)}"
                )
            start_proof = (
                f"(by beta_reduce; rw [{', '.join(starts)}]; "
                "first | simp | (rw [← Real.exp_add]; simp) | "
                "(simp only [sub_eq_add_neg, neg_mul, one_mul, Real.exp_add, "
                "Real.exp_neg]; ring) | (simp only [sub_eq_add_neg, neg_mul, one_mul, "
                "Real.exp_add, Real.exp_neg]; field_simp))"
            )
            step_rws = [
                f"{{h{_guard_position(closed, a_step)}}} "
                f"{_args(a_loops, t, U, pins)} {_premises(a_step)}",
            ]
            if rescale_eq is not None:
                a_res_loops = after.stmt(walk.rescale_stmt).inames
                step_rws.append(
                    f"{{h{_guard_position(closed, rescale_eq)}}} "
                    f"{_args(a_res_loops, t, U, offset.pinned)} "
                    f"{_premises(rescale_eq)}"
                )
            step_rws.append("Finset.mul_sum")
            if weights_eq is not None and weights_stmt is not None:
                if len(weights_stmt.inames) > len(walk.loops_without_rest):
                    p_args = _args(walk.loops_without_rest, t, U, ())
                    inner_rw = (
                        "simp only [Finset.mem_filter, Finset.mem_Ico] at hj'; "
                        f"rw [{{h{_guard_position(closed, weights_eq)}}} "
                        f"{p_args} j' {_premises(weights_eq)}]; "
                    )
                    binder_arg = "j' hj'"
                else:
                    step_rws.insert(
                        -1,
                        f"{{h{_guard_position(closed, weights_eq)}}} "
                        f"{_args(weights_stmt.inames, t, U, offset.pinned)} "
                        f"{_premises(weights_eq)}",
                    )
                    inner_rw = ""
                    binder_arg = "j' _"
            else:
                inner_rw = ""
                binder_arg = "j' _"
            lines.append(
                f"have k{k} := {fact} {f} {{x:{t}}} (fun u' => {acc}) "
                f"(fun u' => {kept}) (fun u' => Real.exp (-({m_at(U)}))) "
                f"(fun u' => Real.exp ({m_at(U)} - {m_at(f'({U} + 1)')})) _ "
                f"(by omega) (by omega) {start_proof} "
                f"(fun u' a' b' c' => {{h{_guard_position(closed, b_step)}}} "
                f"{_args(b_loops, t, U, old_pins)} {_premises(b_step)}) "
                "(fun u' a' b' c' => by beta_reduce; rw [← Real.exp_add]; "
                "congr 1; ring) "
                "(fun u' a' b' c' => by beta_reduce; "
                f"rw [{', '.join(step_rws)}]; "
                f"congr 1; refine Finset.sum_congr rfl (fun {binder_arg} => ?_); "
                f"{inner_rw}"
                "simp only [sub_eq_add_neg, neg_mul, one_mul, Real.exp_add, "
                "Real.exp_neg]; "
                "ring)"
            )
        names = " ".join(f"k{k}" for k in range(len(news)))
        lines.append(f"beta_reduce at {names}")
        lines.append(f"rw [{', '.join(names.split())}]")
        lines.append("rw [mul_div_mul_left _ _ (Real.exp_ne_zero _)]")
        guards = [render(part) for part in _conjuncts(closed.guard)]
        parts.append(
            lanky.Part(
                f"offset_{out_id}",
                f"{rewritten.text}: {out.text or out.id} after its row's last block "
                "stores what it stored before the offset",
                closed,
                lanky.Hints(script="\n".join(lines)),
                mathlib=True,
                **citations_of(guards, (theorem,)),
            )
        )
    return parts, (theorem.fact_id,)


def _renamed_arrays(expr: Any, renames: Mapping[str, str]) -> Any:
    from loopty.verify.hypotheses import substitute

    return substitute(expr, {old: Var(new) for old, new in renames.items()})


@dataclass(frozen=True, eq=False)
class DerivedRewrite(RewriteTerm):
    """A derivation step's equality as the claim of its row, for Lean."""

    rewritten: Any = None
    step: Any = None
    owner: str = ""
    label: str = ""

    def lean_obligation(self) -> Any:
        from loopty.ir.description import Unstatable
        from loopty.verify.obligations import _declined, _lanky_obligations, _obligation

        lanky = _lanky_obligations()
        if "script" not in getattr(lanky.Hints, "__dataclass_fields__", {}):
            return _declined("this lanky takes no script on a part; a newer lanky does")
        try:
            if self.step.kind == "split":
                parts = _split_parts(self.rewritten, self.step, self.owner, lanky)
                rests: tuple[str, ...] = ()
            elif self.step.kind == "running":
                parts, rests = _running_parts(
                    self.rewritten, self.step, self.owner, lanky
                )
            elif self.step.kind == "offset":
                parts, rests = _offset_parts(
                    self.rewritten, self.step, self.owner, lanky
                )
            elif self.step.kind == "split_reduce":
                theorems = cited_facts_for(self.step)
                rests = tuple(th.fact_id for th in theorems)
                return _obligation([], rests_on=rests, decider="")
            else:
                return _declined(f"a {self.step.kind} step is not stated for Lean")
        except (Unstatable, IllegalRewrite, ValueError) as exc:
            return _declined(str(exc))
        return _obligation(parts, rests_on=rests, decider="")

    def __str__(self) -> str:
        return self.label


def _state_facts(
    rewritten: Rewritten, step: Step, owner: str, identifier: Any
) -> list[Fact]:
    """The states' facts: in bounds, distinct writes and stored before read, by isl."""
    if not step.kept:
        return []
    from loopty.verify.oracle import settle
    from loopty.verify.typing import (
        in_bounds_facts,
        kernel_definedness_facts,
        write_disjointness_facts,
    )

    after = rewritten.after
    view = dataclasses.replace(
        after, params=(*after.params, *after.temporaries), temporaries=()
    )
    arrays = {kept.name for kept in step.kept}
    stmts = set(step.stmts)
    found: list[Fact] = []
    for fact in in_bounds_facts(view, owner):
        statement = fact.provenance.get("statement")
        access = str(fact.provenance.get("access", ""))
        if statement in stmts and access.split("[", 1)[0] in arrays:
            found.append(fact)
    for fact in write_disjointness_facts(view, owner):
        if fact.provenance.get("statement") in stmts:
            stored = fact.provenance.get("array")
            if stored is None or stored in arrays:
                found.append(fact)
    for fact in kernel_definedness_facts(view, owner):
        if fact.provenance.get("array") in arrays:
            found.append(fact)
    return [
        settle(dataclasses.replace(fact, id=identifier(f"state:{fact.kind}:{k}")))
        for k, fact in enumerate(found)
    ]
