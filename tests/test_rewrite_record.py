# ruff: noqa: F821
"""A kernel made from another one is checked against the record of how.

Each wrong transform here is planted: the new term is made by hand, with a
record that says it is right. The one constructor has to refuse it.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import islpy as isl
import numpy as np
import pytest
from lanky.ir import Add, Product, Subscript, Var
from lanky.prelude import Int

import loopty.derive
import loopty.schedule
from loopty import Arr, Fin, Schedule, dims, kernel, reduce_sum
from loopty.ir.compose import rename_expr
from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term, placed
from loopty.ir.validate import IllFormed
from loopty.schedule import IllegalCast, rewrites
from loopty.schedule.rewrites import (
    INTEGER,
    SAME,
    Added,
    Origin,
    Refuted,
    Rewrite,
    decided,
    derived,
    evidence_of,
    kept,
    made_kernel,
    reassociated,
    rewritten,
)
from loopty.verify.decided import Outcome

n, m = dims("n m")


@kernel
def scaled(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = 2.0 * x[i]


@kernel
def through(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    t: Arr[Fin[n], np.float64]
    for i in x.dom:
        t[i] = 2.0 * x[i]
    for k in y.dom:
        y[k] = t[k]


@kernel
def through_one(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    t: Arr[Fin[n], np.float64]
    for i in x.dom:
        t[i] = 2.0 * x[i]
        y[i] = t[i]


@kernel
def read_then_stored(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = 2.0 * x[i]
    for k in x.dom:
        x[k] = 1.0


@kernel
def stored_twice(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = 2.0 * x[i]
    for k in y.dom:
        y[k] = 1.0


@kernel
def summed(A: Arr[Fin[n], Fin[m], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] for j in Fin[m])


@kernel
def counted(A: Arr[Fin[n], Fin[m], Int], y: Arr[Fin[n], Int]):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] for j in Fin[m])


def refused(old: Term, new: Term, record: Rewrite | None, why: str) -> IllegalCast:
    with pytest.raises(IllegalCast, match=why) as caught:
        rewritten(old, new, record)
    return caught.value


def with_stmts(term: Term, *stmts: Stmt, **more) -> Term:
    return replace(term, stmts=placed(stmts, term.stmts), **more)


# {{{ the record


def test_a_step_without_a_record_is_an_error():
    term = scaled.term
    refused(term, with_stmts(term, *term.stmts), None, "without a record")


def test_a_statement_the_record_leaves_out_is_an_error():
    term = through.term
    record = kept(term, term, "nothing")
    short = replace(record, stmts=record.stmts[:1])
    refused(term, with_stmts(term, *term.stmts), short, "does not say where .* from")


def test_a_kernel_without_evidence_is_not_made():
    term = scaled.term
    new = replace(term, name="other")
    with pytest.raises(IllegalCast, match="made without a record"):
        made_kernel(new, scaled)


def test_the_term_keeps_what_it_was_made_from():
    term = through.term
    new = with_stmts(term, *term.stmts, name="again")
    record = kept(term, new, "again")
    assert rewritten(term, new, record) is new
    evidence = evidence_of(new)
    assert evidence.source is term
    assert evidence.record is record
    assert evidence.facts
    # The maps are data, so that another prover can read them.
    (origin,) = dict(record.stmts)[new.stmts[0].id]
    assert origin == Origin(term.stmts[0].id, (("i", Var("i")),))
    assert made_kernel(new, through, "again()").term is new


def test_a_derived_kernel_says_what_it_is_derived_from():
    new = replace(scaled.term, name="gradient")
    with pytest.raises(IllegalCast, match="what it is derived from"):
        derived(new, None, "reverse mode")
    with pytest.raises(IllegalCast, match="what it is derived from"):
        derived(new, scaled, "")
    derived(new, scaled, "reverse mode")
    evidence = evidence_of(new)
    assert evidence.record is None
    assert (evidence.source, evidence.by) == (scaled.term, "reverse mode")


# }}}


# {{{ check 1: every old instance runs once


def cut(stmt: Stmt, text: str) -> Stmt:
    return replace(stmt, domain=stmt.domain.intersect(isl.Set(text)))


def test_a_lost_instance_is_refused():
    term = scaled.term
    new = with_stmts(term, cut(term.stmts[0], "[n] -> { [i] : i < n - 1 }"))
    refused(term, new, kept(term, new, "cut()"), "instances of .* do not run")


def test_an_instance_that_runs_twice_is_refused():
    term = scaled.term
    (stmt,) = term.stmts
    again = replace(stmt, id="again", order=(1, 0))
    new = with_stmts(term, stmt, again)
    origins = {"again": Origin(stmt.id, (("i", Var("i")),))}
    refused(term, new, kept(term, new, "twice()", origins), "again runs .* again")


def test_two_parts_that_make_a_whole_are_accepted():
    term = scaled.term
    (stmt,) = term.stmts
    low = cut(stmt, "[n] -> { [i] : 2*i < n }")
    high = replace(cut(stmt, "[n] -> { [i] : 2*i >= n }"), id="high", order=(1, 0))
    new = with_stmts(term, low, high)
    origins = {"high": Origin(stmt.id, (("i", Var("i")),))}
    rewritten(term, new, kept(term, new, "halves()", origins))


def test_a_statement_is_not_removed_without_a_reason():
    term = through.term
    first, second = term.stmts
    new = with_stmts(term, first)
    record = kept(term, new, "drop()")
    refused(term, new, record, "no longer runs, and its record does not say")
    why = replace(record, removed=((second.id, "nobody reads it"),))
    refused(term, new, why, "still there to be read")


# }}}


# {{{ check 2: dependences keep their direction


@pytest.mark.parametrize(
    ("made", "how"),
    [
        (through, "read by"),
        (read_then_stored, "overwritten by"),
        (stored_twice, "also written by"),
    ],
)
def test_two_statements_that_share_a_cell_are_not_swapped(made, how):
    term = made.term
    first, second = term.stmts
    new = replace(
        term,
        stmts=(replace(second, order=(0, 0)), replace(first, order=(1, 0))),
    )
    caught = refused(term, new, kept(term, new, "swap()"), how)
    assert caught.witness is not None


def test_a_loop_is_not_reversed_across_its_own_values():
    @kernel
    def running(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
        for i in y.dom:
            y[i] = x[i] if i == 0 else y[i - 1]

    term = running.term
    new_stmts = []
    back = n - 1 - Var("i")
    for stmt in term.stmts:
        flip = isl.Map("[n] -> { [i] -> [n - 1 - i] }")
        new_stmts.append(
            replace(
                stmt,
                domain=stmt.domain.apply(flip).set_dim_name(isl.dim_type.set, 0, "i"),
                loop_domain=None,
                path=(),
                guard=None
                if stmt.guard is None
                else rename_expr(stmt.guard, {}, {"i": back}),
                assignee=Access("y", (back,)),
                expr=rename_expr(stmt.expr, {}, {"i": back}),
            )
        )
    new = with_stmts(term, *new_stmts)
    origins = {stmt.id: Origin(stmt.id, (("i", back),)) for stmt in new_stmts}
    refused(term, new, kept(term, new, "reverse()", origins), r"writes y\[0\], read by")


# }}}


# {{{ check 3: reads see the write they saw


def one_cell(term: Term) -> tuple[Term, Rewrite]:
    """``t`` in one cell, whether or not that is enough."""

    def at_zero(expr):
        if isinstance(expr, Subscript) and expr.aggregate.name == "t":
            return Subscript(Var("t"), (0,))
        return expr

    stmts = [
        replace(
            stmt,
            assignee=Access("t", (0,)) if stmt.assignee.array == "t" else stmt.assignee,
            expr=at_zero(stmt.expr),
        )
        for stmt in term.stmts
    ]
    ((name, typ),) = term.temporaries
    small = (name, ArrType(axes=(1,), dtype=typ.dtype, ragged=(False,)))
    new = with_stmts(term, *stmts, temporaries=(small,))
    return new, kept(term, new, "contract('t')", contracted=(("t", ("t",)),))


def test_a_cell_is_not_shared_by_values_still_to_be_read():
    new, record = one_cell(through.term)
    refused(through.term, new, record, "where another value has replaced the one")


def test_a_cell_is_shared_by_values_that_were_read():
    new, record = one_cell(through_one.term)
    rewritten(through_one.term, new, record)


def test_a_stored_copy_of_an_input_is_not_read_after_the_input_changed():
    @kernel
    def changing(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
        for i in x.dom:
            x[i] = 1.0
        for k in y.dom:
            y[k] = x[k]

    term = changing.term
    first, second = term.stmts
    copy = replace(
        first,
        id="copy",
        assignee=Access("early", (Var("i"),)),
        expr=Subscript(Var("x"), (Var("i"),)),
    )
    late = replace(second, expr=Subscript(Var("early"), (Var("k"),)))
    new = replace(
        term,
        stmts=tuple(
            replace(stmt, order=(place, 0))
            for place, stmt in enumerate((copy, first, late))
        ),
        temporaries=(("early", term.array_types["x"]),),
    )
    origins = {
        "copy": Added("a copy of x"),
        second.id: Origin(second.id, (("k", Var("k")),), decided("the copy")),
    }
    record = kept(term, new, "early()", origins, arrays=(("early", "a copy of x"),))
    refused(term, new, record, r"writes x\[0\], read by")
    right = replace(
        new,
        stmts=tuple(
            replace(stmt, order=(place, 0))
            for place, stmt in enumerate((first, copy, late))
        ),
    )
    rewritten(term, right, record)


# }}}


# {{{ the law of an expression


def test_an_expression_that_changed_needs_a_law():
    term = scaled.term
    (stmt,) = term.stmts
    new = with_stmts(term, replace(stmt, expr=Product((3.0, stmt.expr))))
    refused(term, new, kept(term, new, "triple()"), "is said to compute what")


def written_out(term: Term, law, *, backwards=False, short=False) -> tuple:
    """The sum of ``term`` as a statement that starts it and one that adds."""
    (stmt,) = term.stmts
    (red,) = [stmt.expr] if isinstance(stmt.expr, Reduction) else stmt.expr.children
    cell = Subscript(Var("y"), (Var("i"),))
    j = m - 1 - Var("j") if backwards else Var("j")
    start = replace(stmt, id="start", expr=0, order=(0, 0))
    points = red.domain.to_set() if isinstance(red.domain, isl.BasicSet) else red.domain
    if short:
        points = points.intersect(isl.Set("[n, m] -> { [i, j] : j > 0 }"))
    step = replace(
        stmt,
        id="step",
        inames=("i", "j"),
        domain=points,
        loop_domain=None,
        kind="accumulate",
        expr=Add((cell, rename_expr(red.body, {}, {"j": j}))),
        order=(0, 1, 0),
    )
    new = replace(term, stmts=(start, step))
    at = (("i", Var("i")),)
    origins = {
        "start": Origin(stmt.id, at, law, "start"),
        "step": Origin(stmt.id, at, law, "step", (("j", j),)),
    }
    return new, kept(term, new, "write_out()", origins)


def test_a_sum_is_written_out_in_its_own_order():
    new, record = written_out(summed.term, SAME)
    rewritten(summed.term, new, record)


def test_a_sum_is_not_reordered_without_a_law():
    new, record = written_out(summed.term, SAME, backwards=True)
    refused(summed.term, new, record, "in another order")
    new, record = written_out(summed.term, INTEGER, backwards=True)
    refused(summed.term, new, record, "does not add integers")
    new, record = written_out(counted.term, INTEGER, backwards=True)
    rewritten(counted.term, new, record)


def test_an_exact_sum_is_not_reassociated():
    new, record = written_out(counted.term, reassociated("a guess"), backwards=True)
    refused(counted.term, new, record, "an exact sum")


def test_a_term_left_out_of_a_sum_is_refused():
    new, record = written_out(summed.term, SAME, short=True)
    refused(summed.term, new, record, "are not the terms of")


# }}}


# {{{ check 4: the new term


def past_the_end() -> tuple[Term, Rewrite]:
    term = scaled.term
    (stmt,) = term.stmts
    wrong = Subscript(Var("x"), (Var("i") + 1,))
    new = with_stmts(term, replace(stmt, expr=wrong))
    at = (("i", Var("i")),)
    origins = {stmt.id: Origin(stmt.id, at, decided("nothing"))}
    return new, kept(term, new, "shift()", origins)


def test_a_term_with_a_refuted_fact_is_refused():
    new, record = past_the_end()
    with pytest.raises(Refuted, match="failed ISL verification") as caught:
        rewritten(scaled.term, new, record)
    assert caught.value.fact in caught.value.facts
    with pytest.raises(Refuted, match="failed ISL verification"):
        derived(new, scaled, "a shift")


def test_an_undecided_fact_is_kept_as_undecided():
    @kernel(non_polyhedral=True)
    def scattered(
        x: Arr[Fin[n], np.float64], p: Arr[Fin[n], Int], y: Arr[Fin[n], np.float64]
    ):
        for i in x.dom:
            y[p[i] * p[i]] = 2.0 * x[i]

    term = scattered.term
    (stmt,) = term.stmts
    new = with_stmts(term, replace(stmt, text="again"))
    rewritten(term, new, kept(term, new, "again()"))
    outcomes = {fact.outcome for fact in evidence_of(new).facts}
    assert Outcome.UNDECIDED in outcomes
    assert Outcome.REFUTED not in outcomes


def test_both_constructors_ask_whether_the_term_is_well_formed():
    term = through.term
    first, second = term.stmts
    broken = replace(term, stmts=(first, replace(second, order=first.order)))
    with pytest.raises(IllFormed, match="its order") as caught:
        derived(broken, through, "a step")
    assert caught.value.rule == "order"
    more = (*term.temporaries, ("a cell", term.array_types["t"]))
    again = replace(term, temporaries=more)
    record = kept(term, again, "again()", arrays=(("a cell", "for the step"),))
    with pytest.raises(IllFormed, match="not an identifier"):
        rewritten(term, again, record)


# }}}


# {{{ kernels written out as source


@kernel
def through_a_cell(b: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    t: Arr[Fin[1], np.float64]
    for i in Fin[n]:
        t[0] = b[i]
        y[i] = t[0]


@kernel
def after_the_loop(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], Fin[n], np.float64]):
    for i in Fin[n]:
        for j in Fin[n]:
            y[i, j] = x[0]
        x[i] = 0.5


@pytest.mark.parametrize(
    ("made", "loop", "how"),
    [
        (through_a_cell, "i", r"reads t\[0\], overwritten by"),
        (after_the_loop, "j", r"writes x\[0\], read by"),
    ],
)
def test_strips_do_not_run_one_statement_past_another(made, loop, how):
    """The kernels of #761: the constructor alone refuses them."""
    schedule = Schedule(made, target="c")
    with pytest.raises(IllegalCast, match=how):
        schedule.tile_waterfall(loop, widths=(2, 1))


def test_strips_keep_a_record():
    schedule = Schedule(summed, target="c").tile_waterfall("i", widths=(4, 1))
    assert evidence_of(schedule.kernel.term).source is summed.term


# }}}


# {{{ the only way


def _kernel_classes(tree: ast.AST) -> set[str]:
    """``TermKernel``, and the classes in ``tree`` made from it."""
    found = {"TermKernel"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(
            isinstance(base, ast.Name) and base.id in found for base in node.bases
        ):
            found.add(node.name)
    return found


def _made_directly(text: str) -> list[int]:
    """The lines that make a transformed kernel or a schedule of a new term."""
    tree = ast.parse(text)
    classes = _kernel_classes(tree)
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Attribute)
            and target.attr == "_term"
            and getattr(target.value, "id", "") != "self"
            for target in node.targets
        ):
            made = getattr(node.value, "func", None)
            if getattr(made, "attr", getattr(made, "id", "")) != "rewritten":
                lines.append(node.lineno)
        if not isinstance(node, ast.Call):
            continue
        called = node.func
        name = getattr(called, "id", getattr(called, "attr", ""))
        term = any(keyword.arg == "_term" for keyword in node.keywords)
        if name in classes or name == "_from_term" or (
            term and name != "Derivation"
        ):
            lines.append(node.lineno)
    return lines


def _written_out(text: str) -> list[str]:
    """The functions that compile the source of a kernel and leave no evidence."""
    out = []
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_compile_"):
            continue
        called = {
            getattr(call.func, "attr", getattr(call.func, "id", ""))
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
        }
        writes = any(
            name.startswith("_compile_") and "kernel" in name for name in called
        )
        if writes and not called & {"rewritten", "derived"}:
            out.append(node.name)
    return out


def test_a_kernel_written_out_as_source_has_evidence():
    assert _written_out("def f():\n    _compile_waterfall_kernel(s)") == ["f"]
    (folder,) = loopty.schedule.__path__
    found = {
        f"{path.name}:{name}"
        for path in sorted(Path(folder).rglob("*.py"))
        for name in _written_out(path.read_text(encoding="utf-8"))
    }
    assert found == set()


def test_the_source_test_sees_a_direct_construction():
    assert _made_directly("TermKernel(term)") == [1]
    assert _made_directly("batch_lift.TermKernel(term)") == [1]
    assert _made_directly("class K(TermKernel): pass\nK(term)") == [2]
    assert _made_directly("self._from_term(term)") == [1]
    assert _made_directly("type(self)(source, _term=term)") == [1]
    assert _made_directly("other._term = term") == [1]
    assert _made_directly("made_kernel(term, origin)") == []
    assert _made_directly("other._term = rewrites.rewritten(a, b, record)") == []


@pytest.mark.parametrize("package", [loopty.schedule, loopty.derive])
def test_no_other_module_makes_a_kernel_from_a_kernel(package):
    (folder,) = package.__path__
    rewrites_dir = Path(rewrites.__file__).parent
    found = {
        f"{path.name}:{line}"
        for path in sorted(Path(folder).rglob("*.py"))
        if not path.is_relative_to(rewrites_dir)
        for line in _made_directly(path.read_text(encoding="utf-8"))
    }
    assert found == set()


# }}}


def test_a_schedule_step_leaves_its_record():
    schedule = Schedule(summed, target="c")
    out = schedule.expand_reduction(summed.y)
    evidence = evidence_of(out._term)
    assert evidence.source is schedule._term
    assert evidence.record.stmts


def test_a_sum_is_not_written_out_into_a_narrower_cell():
    """The steps would add in ``y``, and lose what the wide accumulator keeps."""

    @kernel
    def rows(A: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], np.float32]):
        for i in y.dom:
            y[i] = reduce_sum(A[i, j] for j in A.dom[i])

    term = rows.term
    (stmt,) = term.stmts
    wide = with_stmts(
        term, replace(stmt, expr=replace(stmt.expr, dtype=np.float64))
    )
    out = Schedule(rows, target="c").expand_reduction(rows.y)._term
    record = evidence_of(out).record
    rewritten(term, out, record)
    refused(wide, out, record, "adds in float64")


def test_a_sum_inside_a_sum_written_out_keeps_its_terms():
    """The outer binder is a loop of the inner sum then, and still bounds it."""

    @kernel
    def below(x: Arr[Fin[n], Fin[m], np.float64], y: Arr[Fin[n], np.float64]):
        for i in y.dom:
            y[i] = reduce_sum(
                x[i, j] * reduce_sum(x[i, p] for p in Fin[j]) for j in Fin[m]
            )

    out = Schedule(below, target="c").expand_reduction(below.y)._term
    record = evidence_of(out).record
    rewritten(below.term, out, record)
    step = out.stmts[-1]
    cell, (factor, inner) = step.expr.children[0], step.expr.children[1].children
    everything = inner.domain.eliminate(isl.dim_type.set, len(step.inames), 1)
    wrong = replace(inner, domain=everything.intersect(isl.Set(
        "[m, n] -> { [i, j, p] : 0 <= p < m }"
    )))
    product = type(step.expr.children[1])((factor, wrong))
    more = replace(step, expr=type(step.expr)((cell, product)))
    refused(below.term, with_stmts(out, out.stmts[0], more), record, "no term of")


def test_a_sum_in_its_own_sort_is_stored_and_then_written_out():
    @kernel
    def wide_rows(A: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], np.float32]):
        for i in y.dom:
            y[i] = reduce_sum((A[i, j] for j in A.dom[i]), dtype=np.float64)

    schedule = Schedule(wide_rows, target="c").expand_reduction(wide_rows.y)
    held = evidence_of(schedule._term).source
    assert "y_sum" in dict(held.temporaries)
    assert evidence_of(held).source is wide_rows.term


def test_a_derivation_on_the_same_loops_is_checked_against_the_old_kernel():
    @kernel
    def polynomial(
        c: Arr[Fin[m], np.float64],
        x: Arr[Fin[n], np.float64],
        out: Arr[Fin[n], np.float64],
    ):
        for i in out.dom:
            out[i] = reduce_sum(c[k] * x[i] ** k for k in c.dom)

    term = loopty.derive(polynomial).horner("out", "k").term
    evidence = evidence_of(term)
    assert evidence.source is polynomial.term
    assert evidence.record is not None
