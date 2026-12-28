"""The length of a ragged row as a value: ``if val.dom[r].size > 0:``.

A row of a ragged array may be empty, and the guard that keeps a minimum or
an argmax off an empty row is the one a dense row takes. ``val.dom[r].size``
of a ragged row used to be a bare pymbolic subscript of the counts family,
which has no order (``> 0`` raised ``TypeError``) and whose ``== 0`` was
Python's ``False``, so the ``if`` branch was never traced. These kernels cover
a named family, ``Ragged("grp")``, and the counts-array form, ``Arr[Fin[n],
Fin[cnt], T]``: the trace, the obligations the guard discharges, the code it
lowers to, and runs on rows that are empty first, in the middle, last and
everywhere, natively and compiled, against numpy.
"""

from __future__ import annotations

import re

import islpy as isl
import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    Int,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    TraceError,
    argmax,
    argmin,
    dims,
    facts_for,
    kernel,
    reduce_max,
    reduce_min,
    reduce_sum,
)
from loopty.backends.executor import emit_code
from loopty.ir.interpret import InterpretError, interpret
from loopty.verify.oracle import IslOracle

pytest.importorskip("loopy")

(n,) = dims("n")
grp = Ragged("grp")
seg = Ragged("seg")


# {{{ kernels


@kernel
def smallest_in_row(key: Arr[Fin[n], grp, Int], low: Arr[Fin[n], Int]):
    """The smallest key of each row, and -1 for an empty row."""
    for r in low.dom:
        if key.dom[r].size > 0:
            low[r] = reduce_min(key[r, j] for j in key.dom[r])
        else:
            low[r] = -1


@kernel
def largest_in_row(val: Arr[Fin[n], grp, Real], top: Arr[Fin[n], Real]):
    """The largest value of each row, and 0 for an empty row, asked by ``== 0``."""
    for r in top.dom:
        if val.dom[r].size == 0:
            top[r] = 0.0
        else:
            top[r] = reduce_max(val[r, j] for j in val.dom[r])


@kernel
def where_smallest(val: Arr[Fin[n], grp, Real], at: Arr[Fin[n], Int]):
    """Where in its row the smallest value is, and -1 for an empty row."""
    for r in at.dom:
        if val.dom[r].size > 0:
            at[r] = argmin(val[r, j] for j in val.dom[r])
        else:
            at[r] = -1


@kernel
def where_largest(val: Arr[Fin[n], grp, Real], at: Arr[Fin[n], Int]):
    """The same for the largest, with the size on the right of the comparison."""
    for r in at.dom:
        if 0 < val.dom[r].size:
            at[r] = argmax(val[r, j] for j in val.dom[r])
        else:
            at[r] = -1


@kernel
def row_mean(
    val: Arr[Fin[n], grp, Real],
    mean: Arr[Fin[n], Real],
    length: Arr[Fin[n], Int],
):
    """Arithmetic on a row's length: the row's mean, and twice its length plus one."""
    for r in mean.dom:
        length[r] = 2 * val.dom[r].size + 1
        if val.dom[r].size > 0:
            mean[r] = reduce_sum(val[r, j] for j in val.dom[r]) / val.dom[r].size
        else:
            mean[r] = 0.0


@kernel
def forward_difference(val: Arr[Fin[n], grp, Real], diff: Arr[Fin[n], grp, Real]):
    """``j + 1 < size`` keeps the read of the next entry inside the row."""
    for r in val.dom:
        for j in val.dom[r]:
            if j + 1 < val.dom[r].size:
                diff[r, j] = val[r, j + 1] - val[r, j]
            else:
                diff[r, j] = 0.0


@kernel
def counted_smallest(
    cnt: Arr[Fin[n], Nat],
    key: Arr[Fin[n], Fin[cnt], Int],  # noqa: F821
    low: Arr[Fin[n], Int],
):
    """:func:`smallest_in_row` over the counts-array form."""
    for r in low.dom:
        if key.dom[r].size > 0:
            low[r] = reduce_min(key[r, j] for j in key.dom[r])
        else:
            low[r] = -1


@kernel
def counted_mean(
    cnt: Arr[Fin[n], Nat],
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    mean: Arr[Fin[n], Real],
):
    """:func:`row_mean`'s mean over the counts-array form."""
    for r in mean.dom:
        if val.dom[r].size == 0:
            mean[r] = 0.0
        else:
            mean[r] = reduce_sum(val[r, j] for j in val.dom[r]) / val.dom[r].size


@kernel
def unguarded(key: Arr[Fin[n], grp, Int], low: Arr[Fin[n], Int]):
    """A row with no entries has no minimum."""
    for r in low.dom:
        low[r] = reduce_min(key[r, j] for j in key.dom[r])


@kernel
def last_by_index(val: Arr[Fin[n], grp, Real], last: Arr[Fin[n], Real]):
    """A cell picked by a row's length, which is refused for now."""
    for r in last.dom:
        if val.dom[r].size > 0:
            last[r] = val[r, val.dom[r].size - 1]
        else:
            last[r] = 0.0


@kernel
def started_length(
    starts: Arr[Fin[n + 1], Nat],
    val: Arr[Fin[n], Ragged[starts], Real],  # noqa: F821
    length: Arr[Fin[n], Int],
):
    """The length of each row, through offsets the kernel declares."""
    for r in length.dom:
        length[r] = val.dom[r].size


@kernel
def next_row_length(val: Arr[Fin[n], grp, Real], out: Arr[Fin[n], Int]):
    """The length of the next row, which the last row has none of."""
    for r in out.dom:
        out[r] = val.dom[r + 1].size


@kernel
def next_row_guarded(val: Arr[Fin[n], grp, Real], out: Arr[Fin[n], Int]):
    """:func:`next_row_length` as a guard."""
    for r in out.dom:
        if val.dom[r + 1].size > 0:
            out[r] = 1
        else:
            out[r] = 0


@kernel
def next_row_counted(
    cnt: Arr[Fin[n], Nat],
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    out: Arr[Fin[n], Int],
):
    """:func:`next_row_length` over the counts-array form."""
    for r in out.dom:
        out[r] = val.dom[r + 1].size


@kernel
def next_row_started(
    starts: Arr[Fin[n + 1], Nat],
    val: Arr[Fin[n], Ragged[starts], Real],  # noqa: F821
    out: Arr[Fin[n], Int],
):
    """:func:`next_row_length` through offsets the kernel declares."""
    for r in out.dom:
        out[r] = val.dom[r + 1].size


@kernel
def length_then_index_written(
    p: Arr[Fin[n], Fin[n]], val: Arr[Fin[n], grp, Real], out: Arr[Fin[n], Int]
):
    """The length of the row ``p[i]`` chose, then ``p[i]`` written."""
    for i in out.dom:
        size = val.dom[p[i]].size
        p[i] = 0
        out[i] = size


@kernel
def clause_on_a_length(
    val: Arr[Fin[n], grp, Real], x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]
):
    """A sum's clause on a length no loop of the sum runs to."""
    for r in out.dom:
        out[r] = reduce_sum(x[j] for j in x.dom if val.dom[r].size > 0)


@kernel
def all_but_last(val: Arr[Fin[n], grp, Real], out: Arr[Fin[n], Real]):
    """A sum's clause on the length its own loop runs to."""
    for r in out.dom:
        out[r] = reduce_sum(val[r, j] for j in val.dom[r] if j + 1 < val.dom[r].size)


@kernel
def row_by_a_length(
    a: Arr[Fin[n], grp, Real], b: Arr[Fin[n], seg, Real], out: Arr[Fin[n], Int]
):
    """The length of the row of ``b`` a length of ``a`` names."""
    for r in out.dom:
        out[r] = b.dom[a.dom[r + 1].size].size


@kernel
def row_by_a_length_guarded(
    a: Arr[Fin[n], grp, Real], b: Arr[Fin[n], seg, Real], out: Arr[Fin[n], Int]
):
    """:func:`row_by_a_length` as a guard."""
    for r in out.dom:
        if b.dom[a.dom[r + 1].size].size > 0:
            out[r] = 1
        else:
            out[r] = 0


@kernel
def row_by_a_named_length(
    a: Arr[Fin[n], grp, Real], b: Arr[Fin[n], seg, Real], out: Arr[Fin[n], Int]
):
    """:func:`row_by_a_length` through a local name."""
    for r in out.dom:
        k = a.dom[r + 1].size
        out[r] = b.dom[k].size


@kernel
def row_by_a_length_less_one(
    a: Arr[Fin[n], grp, Real], b: Arr[Fin[n], seg, Real], out: Arr[Fin[n], Int]
):
    """The length deeper in the row's index."""
    for r in out.dom:
        out[r] = b.dom[a.dom[r].size - 1].size


@kernel
def loop_over_a_row_by_a_length(
    a: Arr[Fin[n], grp, Real], b: Arr[Fin[n], seg, Real], out: Arr[Fin[n], Real]
):
    """A loop over the row a length names."""
    for r in out.dom:
        out[r] = reduce_sum(b[0, j] for j in b.dom[a.dom[r].size])


@kernel
def row_view_by_a_length(
    a: Arr[Fin[n], grp, Real], b: Arr[Fin[n], seg, Real], out: Arr[Fin[n], Int]
):
    """:func:`row_by_a_length` through the row view ``b[k]``."""
    for r in out.dom:
        out[r] = b[a.dom[r + 1].size].dom.size


@kernel
def row_by_an_index(
    p: Arr[Fin[n], Fin[n]], b: Arr[Fin[n], seg, Real], out: Arr[Fin[n], Int]
):
    """The length of the row an index array names, which no length chooses."""
    for r in out.dom:
        out[r] = b.dom[p[r]].size


NAMED = (
    smallest_in_row,
    largest_in_row,
    where_smallest,
    where_largest,
    row_mean,
    forward_difference,
)
COUNTED = (counted_smallest, counted_mean)
#: Each reads the length of row ``r + 1`` at the last row ``r``, which has none.
PAST_THE_LAST = (next_row_length, next_row_guarded, next_row_counted, next_row_started)
#: Each picks a row by the length of another row.
ROWS_BY_A_LENGTH = (
    row_by_a_length,
    row_by_a_length_guarded,
    row_by_a_named_length,
    row_by_a_length_less_one,
    loop_over_a_row_by_a_length,
    row_view_by_a_length,
)

#: Row offsets with an empty row first, in the middle, last, and everywhere.
LAYOUTS = {
    "first": np.array([0, 0, 3, 5], dtype=np.int64),
    "middle": np.array([0, 2, 2, 5], dtype=np.int64),
    "last": np.array([0, 2, 5, 5], dtype=np.int64),
    "all": np.array([0, 0, 0, 0], dtype=np.int64),
}


# }}}


# {{{ references


def rows_of(offsets: np.ndarray, values: np.ndarray) -> list[np.ndarray]:
    return [values[offsets[r] : offsets[r + 1]] for r in range(offsets.size - 1)]


def distinct_keys(total: int) -> np.ndarray:
    return np.random.default_rng(total).permutation(total).astype(np.int64) * 3 - 4


def distinct_values(total: int) -> np.ndarray:
    return np.random.default_rng(total + 7).permutation(total) * 0.75 - 1.25


def reference(kern, offsets: np.ndarray, values: np.ndarray) -> dict[str, np.ndarray]:
    rows = rows_of(offsets, values)

    def each(f, empty):
        return np.array([f(row) if row.size else empty for row in rows])

    if kern in (smallest_in_row, counted_smallest):
        return {"low": each(np.min, -1).astype(np.int64)}
    if kern is largest_in_row:
        return {"top": each(np.max, 0.0).astype(np.float64)}
    if kern is where_smallest:
        return {"at": each(np.argmin, -1).astype(np.int64)}
    if kern is where_largest:
        return {"at": each(np.argmax, -1).astype(np.int64)}
    if kern in (row_mean, counted_mean):
        out = {"mean": each(np.mean, 0.0).astype(np.float64)}
        if kern is row_mean:
            out["length"] = np.array([2 * row.size + 1 for row in rows], np.int64)
        return out
    if kern is forward_difference:
        return {
            "diff": np.concatenate(
                [np.append(np.diff(row), 0.0) if row.size else row for row in rows]
                + [np.zeros(0)]
            )
        }
    raise AssertionError(kern)


def outputs(kern, offsets: np.ndarray) -> dict[str, np.ndarray]:
    rows = offsets.size - 1
    if kern in (smallest_in_row, counted_smallest):
        return {"low": np.full(rows, 99, np.int64)}
    if kern is largest_in_row:
        return {"top": np.full(rows, 99.0)}
    if kern in (where_smallest, where_largest):
        return {"at": np.full(rows, 99, np.int64)}
    if kern is row_mean:
        return {"mean": np.full(rows, 99.0), "length": np.full(rows, 99, np.int64)}
    if kern is counted_mean:
        return {"mean": np.full(rows, 99.0)}
    if kern is forward_difference:
        return {"diff": np.full(int(offsets[-1]), 99.0)}
    raise AssertionError(kern)


def values_for(kern, total: int) -> tuple[str, np.ndarray]:
    if kern in (smallest_in_row, counted_smallest):
        return "key", distinct_keys(total)
    return "val", distinct_values(total)


# }}}


# {{{ the trace


def test_eager_size_of_a_ragged_row_is_an_int() -> None:
    x = Arr.ragged(offsets=LAYOUTS["middle"], values=np.arange(5.0))
    assert [x.dom[r].size for r in range(3)] == [2, 0, 3]
    assert all(type(x.dom[r].size) is int for r in range(3))


@pytest.mark.parametrize("kern", [*NAMED, *COUNTED], ids=lambda k: k.__name__)
def test_a_guard_on_a_row_length_traces_and_narrows(kern) -> None:
    term = kern.term
    guarded = [stmt for stmt in term.stmts if stmt.guard is not None]
    # the branch and the else are both traced: == 0 is no Python False
    assert len(guarded) >= 2, term.stmts
    # and isl states the guard, which narrows each statement to its rows
    for stmt in guarded:
        assert not stmt.unnarrowed, (stmt.id, stmt.unnarrowed)
    assert term.lengths_read, term
    for stmt in guarded:
        assert any(
            stmt.domain.find_dim_by_name(isl.dim_type.param, name) >= 0
            for name in term.lengths_read
        ), (stmt.id, stmt.domain)


def test_the_else_of_a_length_guard_is_the_empty_row() -> None:
    term = smallest_in_row.term
    (name,) = term.lengths_read
    for stmt in term.stmts:
        position = stmt.domain.find_dim_by_name(isl.dim_type.param, name)
        empty = stmt.domain.fix_val(isl.dim_type.param, position, 0)
        two = stmt.domain.fix_val(isl.dim_type.param, position, 2)
        if "reduce_min" in (stmt.text or ""):
            assert empty.is_empty() and not two.is_empty(), stmt.domain
        else:
            assert two.is_empty() and not empty.is_empty(), stmt.domain


def test_a_minimum_over_a_row_that_may_be_empty_is_refused_naming_the_guard() -> None:
    with pytest.raises(TraceError) as caught:
        unguarded.trace()
    message = str(caught.value)
    assert "a minimum of nothing has no value" in message, message
    assert "if key.dom[r].size > 0:" in message, message


def test_a_cell_picked_by_a_row_length_is_refused_with_the_loop_to_write() -> None:
    with pytest.raises(TraceError, match="picks its cell by the length of a ragged"):
        last_by_index.trace()


# }}}


# {{{ the obligations


@pytest.mark.parametrize(
    "kern", [*NAMED, *COUNTED, started_length], ids=lambda k: k.__name__
)
def test_the_guard_discharges_the_obligations(kern) -> None:
    """The rules state in-bounds facts ``ASSUMED``; the isl oracle decides them,
    as ``lanky check`` arranges it."""
    oracle = IslOracle()
    facts = [
        (oracle.establish(fact) or fact) if oracle.can_establish(fact) else fact
        for fact in kern.facts()
    ]
    refuted = [f for f in facts if f.status is Status.REFUTED]
    assert not refuted, [(f.statement, f.provenance) for f in refuted]
    for fact in facts:
        if fact.kind in ("nonempty", "in-bounds"):
            assert fact.status in (Status.DECIDED, Status.PROVED), (
                fact.statement,
                fact.provenance,
            )
    faithful = [f for f in facts if f.kind == "trace-faithful"]
    assert faithful and faithful[0].status is Status.TESTED, faithful[0].provenance


def sized_facts(kern) -> list:
    """The in-bounds facts of the reads a row's length makes, as isl decides them."""
    oracle = IslOracle()
    return [
        oracle.establish(fact) or fact
        for fact in facts_for(kern.trace(), owner=kern.__name__)
        if fact.kind == "in-bounds" and "reads as a size" in fact.statement
    ]


@pytest.mark.parametrize("kern", PAST_THE_LAST, ids=lambda k: k.__name__)
def test_the_length_of_a_row_past_the_last_is_an_in_bounds_finding(kern) -> None:
    """``val.dom[r + 1].size`` at the last ``r`` reads the offsets past their end.

    Through the counts, the declared offsets, or offsets the lowering adds,
    which no array of the kernel holds: there the row is stated over the
    family's rows, and refuted all the same.
    """
    found = sized_facts(kern)
    refuted = [fact for fact in found if fact.status is Status.REFUTED]
    assert refuted, [(fact.statement, fact.status) for fact in found]
    if kern in (next_row_length, next_row_guarded):
        assert all("of the ragged family" in fact.statement for fact in refuted)


@pytest.mark.parametrize(
    "kern",
    (smallest_in_row, row_mean, counted_smallest, started_length),
    ids=lambda k: k.__name__,
)
def test_the_length_of_a_row_in_range_is_in_bounds(kern) -> None:
    found = sized_facts(kern)
    assert found, kern.__name__
    assert all(fact.status in (Status.DECIDED, Status.PROVED) for fact in found), [
        (fact.statement, fact.status) for fact in found
    ]


def test_a_row_past_the_last_is_refused_natively_and_by_the_interpreter() -> None:
    offsets = LAYOUTS["middle"]
    counts = np.diff(offsets)
    values = distinct_values(int(offsets[-1]))
    named = {"val": Arr.ragged(offsets=offsets, values=values)}
    cases = (
        (next_row_length, named),
        (next_row_guarded, named),
        (next_row_counted, {"cnt": counts, "val": Arr.ragged(counts, values=values)}),
        (next_row_started, {"starts": offsets, **named}),
    )
    for kern, arrays in cases:
        with pytest.raises(IndexError):
            kern(**arrays, out=np.zeros(offsets.size - 1, np.int64))
        out = np.zeros(offsets.size - 1, np.int64)
        with pytest.raises((IndexError, InterpretError)):
            interpret(kern.term, {**arrays, "out": out})


def test_a_length_whose_row_index_the_kernel_writes_is_refused() -> None:
    """The length is computed where it is used: after ``p[i] = 0``, of another row."""
    with pytest.raises(TraceError, match="which chooses that row"):
        length_then_index_written.trace()


@pytest.mark.parametrize("kern", ROWS_BY_A_LENGTH, ids=lambda k: k.__name__)
def test_a_row_picked_by_a_length_is_refused(kern) -> None:
    """``b.dom[a.dom[r + 1].size]``: the length of the row it picks would hide
    the row of ``a`` behind its own parameter, so neither that row's layout
    reads nor its in-bounds fact would be stated, and the interpreter would have
    no value for it."""
    with pytest.raises(TraceError, match="picks its row by the length of a ragged"):
        kern.trace()


def test_a_row_picked_by_an_index_array_still_traces_and_runs() -> None:
    row_by_an_index.trace()
    offsets = LAYOUTS["middle"]
    counts = np.diff(offsets)
    p = np.array([2, 0, 1], dtype=np.int32)
    out = np.full(counts.size, 99, np.int64)
    row_by_an_index(
        p=Arr.from_numpy(p),
        b=Arr.ragged(offsets=offsets, values=distinct_values(int(offsets[-1]))),
        out=out,
    )
    np.testing.assert_array_equal(out, counts[p])


def test_a_clause_on_a_length_is_kept_to_the_bound_of_its_loop() -> None:
    with pytest.raises(TraceError, match="bounds none of the sum's loops"):
        clause_on_a_length.trace()
    compiled_fn = Schedule(all_but_last, target="c").compiled()
    for layout, offsets in LAYOUTS.items():
        values = distinct_values(int(offsets[-1]))
        want = np.array([row[:-1].sum() for row in rows_of(offsets, values)])
        native = np.full(offsets.size - 1, 99.0)
        all_but_last(Arr.ragged(offsets=offsets, values=values.copy()), native)
        np.testing.assert_allclose(native, want, rtol=1e-14, err_msg=layout)
        compiled = np.full(offsets.size - 1, 99.0)
        compiled_fn(val=Rows(values.copy(), offsets=offsets), out=compiled)
        np.testing.assert_allclose(compiled, want, rtol=1e-14, err_msg=layout)


def test_a_minimum_under_the_guard_is_never_of_nothing() -> None:
    for kern in (smallest_in_row, largest_in_row, where_smallest, where_largest):
        nonempty = [f for f in kern.facts() if f.kind == "nonempty"]
        assert nonempty, kern.__name__
        assert all(f.status is Status.DECIDED for f in nonempty), kern.__name__
    (nonempty,) = [f for f in counted_smallest.facts() if f.kind == "nonempty"]
    assert (nonempty.status, nonempty.decided_by) == (Status.DECIDED, "isl")


def test_schedules_of_length_guards_are_buildable() -> None:
    for kern in (*NAMED, *COUNTED):
        assert Schedule(kern).buildable == (True, ""), kern.__name__


# }}}


# {{{ the code


def test_the_code_reads_the_length_from_the_offsets_as_the_loop_does() -> None:
    for target in ("c", "opencl"):
        code = emit_code(Schedule(smallest_in_row, target=target))
        assert "off_grp[" in code, code
        # no array named after the family: it has none
        assert re.search(r"(?<![\w])grp\[", code) is None, code
        code = emit_code(Schedule(counted_smallest, target=target))
        assert re.search(r"(?<![\w])cnt\[", code), code


# }}}


# {{{ runs


@pytest.mark.parametrize("kern", NAMED[:-1], ids=lambda k: k.__name__)
def test_named_family_natively_and_on_c_against_numpy(kern) -> None:
    compiled_fn = Schedule(kern, target="c").compiled()
    for layout in sorted(LAYOUTS):
        offsets = LAYOUTS[layout]
        name, values = values_for(kern, int(offsets[-1]))
        want = reference(kern, offsets, values)

        native = outputs(kern, offsets)
        kern(**{name: Arr.ragged(offsets=offsets, values=values.copy())}, **native)
        for key, value in want.items():
            np.testing.assert_allclose(
                native[key], value, rtol=1e-14, err_msg=f"{layout}:{key}"
            )

        compiled = outputs(kern, offsets)
        compiled_fn(**{name: Rows(values.copy(), offsets=offsets)}, **compiled)
        for key, value in want.items():
            np.testing.assert_allclose(
                compiled[key], value, rtol=1e-14, err_msg=f"{layout}:{key}"
            )


def test_forward_difference_natively_and_on_c_against_numpy() -> None:
    compiled_fn = Schedule(forward_difference, target="c").compiled()
    for layout in sorted(LAYOUTS):
        offsets = LAYOUTS[layout]
        values = distinct_values(int(offsets[-1]))
        want = reference(forward_difference, offsets, values)["diff"]

        diff = Arr.ragged(offsets=offsets, values=np.full(int(offsets[-1]), 99.0))
        forward_difference(Arr.ragged(offsets=offsets, values=values.copy()), diff)
        np.testing.assert_allclose(diff.numpy(), want, err_msg=layout)

        flat = np.full(int(offsets[-1]), 99.0)
        compiled_fn(
            val=Rows(values.copy(), offsets=offsets), diff=Rows(flat, offsets=offsets)
        )
        np.testing.assert_allclose(flat, want, err_msg=layout)


@pytest.mark.parametrize("kern", COUNTED, ids=lambda k: k.__name__)
def test_counts_form_natively_and_on_c_against_numpy(kern) -> None:
    compiled_fn = Schedule(kern, target="c").compiled()
    for layout in sorted(LAYOUTS):
        offsets = LAYOUTS[layout]
        counts = np.diff(offsets)
        name, values = values_for(kern, int(offsets[-1]))
        want = reference(kern, offsets, values)

        native = outputs(kern, offsets)
        kern(counts, Arr.ragged(counts, values=values.copy()), *native.values())
        for key, value in want.items():
            np.testing.assert_allclose(
                native[key], value, rtol=1e-14, err_msg=f"{layout}:{key}"
            )

        compiled = outputs(kern, offsets)
        starts = offsets.astype(np.int64)
        compiled_fn(
            cnt=counts, **{name: Rows(values.copy(), offsets=starts)}, **compiled
        )
        for key, value in want.items():
            np.testing.assert_allclose(
                compiled[key], value, rtol=1e-14, err_msg=f"{layout}:{key}"
            )


def test_named_family_on_opencl_against_numpy() -> None:
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as cla

    try:
        ctx = cl.create_some_context(interactive=False)
    except Exception:  # noqa: BLE001 - no device, nothing to run on
        pytest.skip("no OpenCL device")
    queue = cl.CommandQueue(ctx)
    schedule = Schedule(smallest_in_row, target="opencl").on_groups(smallest_in_row.r)
    call = schedule.compiled(ctx)
    for layout in ("first", "middle", "last"):
        offsets = LAYOUTS[layout]
        keys = distinct_keys(int(offsets[-1]))
        low = cla.zeros(queue, offsets.size - 1, np.int64)
        call(
            key=Rows(cla.to_device(queue, keys), offsets=cla.to_device(queue, offsets)),
            low=low,
        )
        np.testing.assert_array_equal(
            low.get(), reference(smallest_in_row, offsets, keys)["low"]
        )


# }}}
