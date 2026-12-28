"""Precompute and its converse: the parts found, the refusals, the rows, the bits."""

from __future__ import annotations

import dataclasses

import numpy as np
import pymbolic.primitives as prim
import pytest
from lanky.ledger import Ledger, Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp
from loopty.schedule.precompute import (
    IllegalPrecompute,
    same_statements,
    structural_check,
)


@kernel
def classes(
    u: Arr[Fin[ne], Fin[nq], Real],  # noqa: F821
    cls: Arr[Fin[ne], Fin[nc]],  # noqa: F821
    off: Arr[Fin[nc], Real],  # noqa: F821
    R: Arr[Fin[nq], Real],  # noqa: F821
    t: Real,
    y: Arr[Fin[ne], Fin[nq], Real],  # noqa: F821
):
    """A factor that depends on an element's class and two nodes, and a value."""
    for e in y.dom:
        for q in y.dom[e]:
            y[e, q] = reduce_sum(
                exp(-(off[cls[e]] + R[q] - R[s]) / t) * R[s] * u[e, s]
                for s in R.dom
            )


@kernel
def classes_exact(
    u: Arr[Fin[ne], Fin[nq], Real.exact],  # noqa: F821
    cls: Arr[Fin[ne], Fin[nc]],  # noqa: F821
    off: Arr[Fin[nc], Real.exact],  # noqa: F821
    R: Arr[Fin[nq], Real.exact],  # noqa: F821
    t: Real.exact,
    y: Arr[Fin[ne], Fin[nq], Real.exact],  # noqa: F821
):
    """A class factor without a call or a quotient, compared bit for bit.

    A call or a quotient makes a sum ``approx`` (the trace's
    ``reduction_exactness``), and an ``approx`` output leaves contraction to
    the compiler; this sum of products of exact reals stays ``exact``, so the
    kernel is compiled without contraction.
    """
    for e in y.dom:
        for q in y.dom[e]:
            y[e, q] = reduce_sum(
                (off[cls[e]] + R[q] - R[s]) * t * R[s] * u[e, s] for s in R.dom
            )


@kernel
def nodes_only(
    u: Arr[Fin[ne], Fin[nq], Real],  # noqa: F821
    R: Arr[Fin[nq], Real],  # noqa: F821
    y: Arr[Fin[ne], Fin[nq], Real],  # noqa: F821
):
    """A factor of two nodes alone."""
    for e in y.dom:
        for q in y.dom[e]:
            y[e, q] = reduce_sum(exp(R[q] * R[s]) * u[e, s] for s in R.dom)


@kernel
def scaled(
    x: Arr[Fin[ne], Real],  # noqa: F821
    R: Arr[Fin[nq], Real],  # noqa: F821
    y: Arr[Fin[ne], Fin[nq], Real],  # noqa: F821
):
    """A sum of two nodes' factor, scaled by an element's value outside the sum."""
    for e in y.dom:
        for q in y.dom[e]:
            y[e, q] = reduce_sum(exp(R[q] * R[s]) for s in R.dom) * x[e]


@kernel
def triangle(
    R: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A sum over a triangle: a table of it would not be a box."""
    for i in y.dom:
        y[i] = reduce_sum(exp(R[j]) * R[i] for j in Fin[i])  # noqa: F821


@kernel
def two_cells(
    cls: Arr[Fin[ne], Fin[nc]],  # noqa: F821
    nb: Arr[Fin[ne], Fin[ne]],  # noqa: F821
    off: Arr[Fin[nc], Real],  # noqa: F821
    y: Arr[Fin[ne], Real],  # noqa: F821
):
    """A value of two classes: two cells of one index array."""
    for e in y.dom:
        y[e] = exp(off[cls[e]] - off[cls[nb[e]]]) * 2.0


@kernel
def reads_written(
    x: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A value of an array the kernel writes."""
    for i in w.dom:
        w[i] = x[i] * 2.0
    for j in y.dom:
        y[j] = exp(w[j]) * x[j]


def inputs(ne: int = 5, nq: int = 3, nc: int = 2, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "u": Arr.from_numpy(rng.standard_normal((ne, nq))),
        "cls": Arr.from_numpy(rng.integers(0, nc, size=ne).astype(np.int64)),
        "off": Arr.from_numpy(rng.uniform(-1.0, 1.0, size=nc)),
        "R": Arr.from_numpy(rng.uniform(-1.0, 1.0, size=nq)),
        "t": 0.75,
        "y": Arr.zeros((ne, nq)),
    }


def per_class(source=classes) -> Schedule:
    return Schedule(source).precompute(
        source.y, over=(source.cls, source.q, source.s), name="G"
    )


def rows(schedule: Schedule) -> dict[str, list]:
    out: dict[str, list] = {}
    for fact in schedule.facts():
        out.setdefault(fact.kind, []).append(fact)
    return out


# {{{ the step


def test_the_leading_operands_are_stored_and_the_statement_reads_them() -> None:
    fast = per_class()
    assert [name for name, _ in fast.term.temporaries] == ["G"]
    fill, reader = fast.term.stmts
    assert fill.assignee.array == "G"
    assert reader.assignee.array == "y"
    (table,) = fast.precomputed
    assert table.name == "G"
    # The trace builds a * b * c two operands at a time, as (a * b) * c, so
    # exp(...) * R[s] is a whole subterm here, stored as it stands; an n-ary
    # product would offer the same operands as its leading ones.
    from loopty.ir.expr import CALL_TYPES, PRODUCT_TYPES, SUBSCRIPT_TYPES

    part = table.part
    assert isinstance(part, PRODUCT_TYPES) and len(part.children) == 2
    call, weight = part.children
    assert isinstance(call, CALL_TYPES)
    assert isinstance(weight, SUBSCRIPT_TYPES) and weight.aggregate.name == "R"
    assert table.reads == 1
    # the statement reads G at the class of e, then multiplies by u
    product = reader.expr.body
    assert isinstance(product, PRODUCT_TYPES)
    first = product.children[0]
    assert isinstance(first, SUBSCRIPT_TYPES) and first.aggregate.name == "G"


def test_a_table_has_a_handle_and_its_loops_are_the_axes() -> None:
    fast = per_class()
    assert repr(fast.G) == "classes.G"
    (table,) = fast.precomputed
    assert table.spelled == ("c", "q", "s")


def test_the_converse_gives_the_term_as_written_back() -> None:
    fast = per_class()
    back = fast.substitute(fast.G)
    assert same_statements(back.term, Schedule(classes).term) is None
    assert back.precomputed == ()
    assert "G" not in {name for name, _ in back.term.temporaries}


def test_the_storage_plan_of_a_part_is_the_precompute() -> None:
    schedule = Schedule(classes)
    part = schedule.part(classes.y, over=(classes.cls, classes.q, classes.s))
    plan = schedule.storage(part)
    plan.stage(name="G")
    staged = schedule.materialize(plan)
    assert same_statements(staged.term, per_class().term) is None


def test_a_part_kept_anywhere_but_global_memory_is_unsupported() -> None:
    from loopty.schedule.storage import UnsupportedStoragePlan

    schedule = Schedule(classes)
    part = schedule.part(classes.y, over=(classes.cls, classes.q, classes.s))
    plan = schedule.storage(part)
    plan.stage(name="G", memory="private")
    with pytest.raises(UnsupportedStoragePlan, match="global memory"):
        schedule.materialize(plan)


# }}}


# {{{ the refusals


def test_no_part_over_the_axes_is_refused_with_what_each_subterm_reads() -> None:
    with pytest.raises(IllegalPrecompute, match="no part of .* reads only q"):
        Schedule(classes).precompute(classes.y, over=(classes.q,), name="G")


def test_a_precompute_after_a_cast_is_refused_with_where_to_put_it() -> None:
    with pytest.raises(IllegalPrecompute, match="comes after split"):
        Schedule(classes).split(classes.e, 2).precompute(
            classes.y, over=(classes.cls, classes.q, classes.s), name="G"
        )


def test_a_table_over_a_triangle_is_refused() -> None:
    with pytest.raises(IllegalPrecompute, match="would not be a box"):
        Schedule(triangle).precompute(triangle.y, over=(triangle.j,), name="G")


def test_two_cells_of_one_index_array_are_refused_naming_both() -> None:
    with pytest.raises(IllegalPrecompute, match="two cells of cls"):
        Schedule(two_cells).precompute(two_cells.y, over=(two_cells.cls,), name="G")


def test_a_part_reading_an_array_the_kernel_writes_is_no_part() -> None:
    with pytest.raises(IllegalPrecompute, match="no part of"):
        Schedule(reads_written).precompute(
            reads_written.y, over=(reads_written.j,), name="G"
        )


def test_a_loop_of_another_statement_is_refused() -> None:
    with pytest.raises(IllegalPrecompute, match="is no loop of"):
        Schedule(reads_written).precompute(
            reads_written.y, over=(reads_written.i,), name="G"
        )


def test_a_name_the_kernel_has_is_refused() -> None:
    with pytest.raises(IllegalPrecompute, match="names a new array"):
        Schedule(classes).precompute(
            classes.y, over=(classes.cls, classes.q, classes.s), name="u"
        )


def test_an_axis_the_part_does_not_read_is_refused() -> None:
    with pytest.raises(IllegalPrecompute, match="drop e from over="):
        Schedule(scaled).precompute(
            scaled.y, over=(scaled.e, scaled.q, scaled.s), name="G"
        )


# }}}


# {{{ the rows


def test_the_equality_is_decided_by_the_structural_check() -> None:
    fast = per_class().example(**inputs())
    found = rows(fast)
    (row,) = [fact for fact in found["rewrite"] if fact.id.startswith("precompute:")]
    assert row.status is Status.DECIDED, row.provenance
    assert row.decided_by == "loopty"
    assert row.provenance["trust_class"] == "decision-procedure"
    assert "what y stores is unchanged, over the reals" in row.statement
    assert "G[c, q, s] holds" in row.statement


def test_the_equality_is_worth_decided_once_what_it_rests_on_is_counted() -> None:
    from loopty.verify.oracle import settle

    fast = per_class().example(**inputs())
    facts = [settle(fact) for fact in fast.facts()]
    ledger = Ledger(facts)
    (row,) = [fact for fact in facts if fact.kind == "rewrite"]
    support = ledger.support(row)
    assert support.effective is Status.DECIDED, (support, row.rests_on)


def test_the_tables_facts_are_decided() -> None:
    fast = per_class().example(**inputs())
    found = rows(fast)
    for kind in ("single-assignment", "definedness", "monotone"):
        statuses = {fact.status for fact in found[kind]}
        assert statuses == {Status.DECIDED}, (kind, found[kind])
    bounds = [
        fact
        for fact in found["in-bounds"]
        if str(fact.provenance.get("access", "")).startswith("G[")
    ]
    assert bounds
    assert {fact.status for fact in bounds} == {Status.DECIDED}, bounds


def test_a_corrupted_fill_is_found_by_the_structural_check() -> None:
    fast = per_class()
    rows_ = fast.__dict__["_precomputes"][-1]
    done = rows_.done
    (table,) = done.tables
    corrupted = dataclasses.replace(table, fill=prim.Product((2.0, table.fill)))
    assert structural_check(done) is None
    assert structural_check(dataclasses.replace(done, tables=(corrupted,))) is not None


def test_the_lean_statement_of_a_loop_table_is_made() -> None:
    fast = Schedule(nodes_only).precompute(
        nodes_only.y, over=(nodes_only.q, nodes_only.s), name="G"
    )
    (row,) = [fact for fact in rows(fast)["rewrite"]]
    assert row.term is not None, row.provenance.get("lean")
    assert not row.term.lean_obligation().declined


def test_a_tables_value_equation_reads_its_calls_as_the_goal_does() -> None:
    """``G[c, q, s] = exp(...)``, the table's value equation, has the goal's ``exp``.

    The equation was built from the statement as traced, where ``exp`` is a
    call of a function lanky has no node for, while the goal is in the
    theorems' spelling (:func:`loopty.math.as_stated`). Lean bound the first
    as a parameter ``(exp : Int → Int)`` beside the goal's ``Real.exp``, and
    the row did not typecheck with Mathlib: it was not proved, and said so.
    """
    from lanky.obligations import part_statement

    fast = per_class()
    (row,) = rows(fast)["rewrite"]
    obligation = row.term.lean_obligation()
    assert not obligation.declined
    assert obligation.parts
    for part in obligation.parts:
        source = part_statement(part, "table_row").source("sorry")
        assert "(exp :" not in source, source
        assert "Real.exp" in source, source


def test_a_tables_row_bounds_the_values_of_the_index_array_it_reads() -> None:
    """``G[cls[e], q, s]`` is rewritten by the table's equation, for ``c`` below ``nc``.

    That premise holds because ``cls``'s values are points of ``Fin[nc]``,
    its sort, which the contract checks; the statement takes it as a
    hypothesis after the family (``lanky.lean.codomain_bound``). Without it
    the row's statement is stronger than the claim the code makes, a claim
    about any values of ``cls``, and Lean cannot rewrite by the table.
    """
    from lanky.obligations import part_statement

    fast = per_class()
    (row,) = rows(fast)["rewrite"]
    (part,) = row.term.lean_obligation().parts
    source = part_statement(part, "table_row").source("sorry")
    assert "(cls cls_arg : Int) < nc" in source, source


def _row_source(unfolded) -> str:
    from lanky.obligations import part_statement

    (part,) = unfolded.lean_obligation().parts
    return part_statement(part, "table_row").source("sorry")


def test_a_rows_bound_is_on_no_index_array_the_kernel_writes() -> None:
    """Only an array the contract checks and the run keeps gets its ``Fin``'s bound.

    The bound is a hypothesis of the row's statement. For a parameter the
    kernel only reads, the contract checks it when the call starts, and it
    holds for the whole run. An array the kernel writes, a temporary or a
    parameter, owes it through the element-sort facts of its writes, which
    the row does not rest on: a write of a value outside the ``Fin`` would
    make the hypotheses contradict each other, and Lean would prove the row
    from them whatever the kernel computes. So such an array's values are
    stated with no bound.
    """
    fast = per_class()
    (row,) = rows(fast)["rewrite"]
    unfolded = row.term
    term = unfolded.term
    (cls_type,) = [typ for name, typ in term.params if name == "cls"]

    as_temporary = dataclasses.replace(
        term,
        params=tuple((name, typ) for name, typ in term.params if name != "cls"),
        temporaries=(*term.temporaries, ("cls", cls_type)),
    )
    source = _row_source(dataclasses.replace(unfolded, term=as_temporary))
    assert "(cls cls_arg : Int) < nc" not in source, source

    fill = term.stmts[0]
    writes_cls = dataclasses.replace(
        fill,
        id=f"{fill.id}_cls",
        assignee=dataclasses.replace(fill.assignee, array="cls"),
    )
    as_written = dataclasses.replace(term, stmts=(*term.stmts, writes_cls))
    source = _row_source(dataclasses.replace(unfolded, term=as_written))
    assert "(cls cls_arg : Int) < nc" not in source, source


def test_the_converse_row_is_decided_and_rests_on_the_tables() -> None:
    fast = per_class()
    back = fast.substitute(fast.G)
    found = [fact for fact in back.facts() if fact.id.startswith("recompute:")]
    (row,) = found
    assert row.status is Status.DECIDED
    assert any("definedness" in name for name in row.rests_on)


# }}}


# {{{ what the compiled code computes


def test_the_compiled_precompute_agrees_with_the_native_run() -> None:
    from loopty.backends.executor import LoopyExecutor

    fact = LoopyExecutor().differential(classes, per_class(), inputs())
    assert fact.status.value == "tested", fact.provenance


def test_an_exact_output_reads_the_bits_it_computed_before() -> None:
    from loopty.backends.executor import LoopyExecutor, _copy

    data = inputs()
    before = LoopyExecutor().run(
        Schedule(classes_exact), **{n: _copy(v) for n, v in data.items()}
    )["y"]
    after = LoopyExecutor().run(
        per_class(classes_exact), **{n: _copy(v) for n, v in data.items()}
    )["y"]
    before, after = np.ascontiguousarray(before), np.ascontiguousarray(after)
    assert np.array_equal(before.view(np.uint64), after.view(np.uint64))


def test_the_bits_row_of_an_exact_output_rests_on_the_compiled_artifact() -> None:
    fast = per_class(classes_exact).example(**inputs())
    (bits,) = rows(fast)["precompute-bits"]
    assert bits.status is Status.DECIDED
    assert bits.rests_on == (fast.fact_id("compiled-artifact"),)


def test_the_bits_row_where_contraction_is_allowed_is_tested() -> None:
    fast = per_class().example(**inputs())
    (bits,) = rows(fast)["precompute-bits"]
    assert bits.status is Status.TESTED, bits.provenance
    assert "multiply-add" in bits.statement
    # what is said is what is tested: the reassoc room, not the approx one
    assert "1e-12" in bits.statement
    assert bits.provenance["max_ulps"] >= 0.0
    assert bits.provenance["tolerance"].startswith("1e-12")


def test_the_round_trip_compiles_to_the_same_bits() -> None:
    from loopty.backends.executor import LoopyExecutor, _copy

    data = inputs()
    fast = per_class(classes_exact)
    back = fast.substitute(fast.G)
    first = LoopyExecutor().run(
        Schedule(classes_exact), **{n: _copy(v) for n, v in data.items()}
    )["y"]
    again = LoopyExecutor().run(back, **{n: _copy(v) for n, v in data.items()})["y"]
    first, again = np.ascontiguousarray(first), np.ascontiguousarray(again)
    assert np.array_equal(first.view(np.uint64), again.view(np.uint64))


# }}}
