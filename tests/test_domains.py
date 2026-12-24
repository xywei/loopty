"""Array arguments over polyhedral domains: written, iterated, checked, lowered.

``Where[...]`` cuts a box by constraints, ``Sigma[...]`` is a sum with affine
fibers, and ``Fin[n] + Fin[m]`` is a union of pieces (loopty #12). Each kind is
annotated and iterated, refused at the boundary when an argument is over other
points, decided in bounds over its exact set rather than the box around it, and
lowered and run on the C target in both layouts, agreeing with the native run.
The kernels are in ``tests/kernels/domains.py``.
"""

from __future__ import annotations

from pathlib import Path

import islpy as isl
import numpy as np
import pytest
from lanky.check import import_path
from lanky.ledger import Status
from lanky.prelude import Fin, Real, SumType
from lanky.terms import Var, evaluate_annotations

from loopty import Arr, Schedule, Sigma, Where, kernel, program, reduce_sum, table
from loopty.ir.domain import Polyhedron, Union, index_domain
from loopty.ir.interpret import interpret
from loopty.ir.trace import TraceError, array_type, reductions_in, trace
from loopty.verify import typing as rules
from loopty.verify.faithful import KIND
from loopty.verify.oracle import IslOracle

KERNELS = Path(__file__).parent / "kernels"
K = import_path(str(KERNELS / "domains.py"))

i, j, n, m = Var("i"), Var("j"), Var("n"), Var("m")

#: The lower triangle, written in this module as a kernel file writes it.
TRIANGLE = Where[i : Fin[n], j : Fin[n], j < i]
off_f = table([2.0, 3.0, 5.0])


def test_a_packed_offset_argument_keeps_its_name_apart_from_a_constant_table():
    from loopty.backends.executor import LoopyExecutor

    # A band has no one formula for its row starts, and keeps their table.
    band = Where[i : Fin[n], j : Fin[n], (i - j <= 1) & (j - i <= 1)]

    @kernel
    def fill(f: Arr[band, Real]):
        for i, j in f.dom:
            f[i, j] = off_f[j % 3]

    packed = Schedule(fill).pack(fill.f)
    assert packed.lowering.tables == {"f": "off_f_"}
    storage = Arr.zeros(band, n=3, storage="packed")
    LoopyExecutor().run(packed, f=storage)
    assert storage.cells().tolist() == [2.0, 3.0, 2.0, 3.0, 5.0, 3.0, 5.0]


def settled(facts):
    """The facts, each decided by the isl oracle when it takes it."""
    oracle = IslOracle()
    return [
        (oracle.establish(fact) or fact) if oracle.can_establish(fact) else fact
        for fact in facts
    ]


def isl_set(text: str) -> isl.Set:
    return isl.Set(text)


# {{{ the written forms


def test_where_takes_binders_and_then_the_constraints_that_cut_their_box() -> None:
    assert isinstance(TRIANGLE, Polyhedron)
    assert TRIANGLE.names == ("i", "j")
    assert TRIANGLE.ndim == 2
    assert TRIANGLE.size_names() == {"n"}
    assert str(TRIANGLE) == "Where[i: Fin(n), j: Fin(n), j < i]"
    band = Where[i : Fin[n], j : Fin[n], (i - j <= 1) & (j - i <= 1)]
    # A conjunction is kept as its comparisons.
    assert len(band.constraints) == 2


def test_the_annotation_is_evaluated_with_its_binders_invented() -> None:
    annotation = evaluate_annotations(K.pairs.fn)["f"]
    arrtype = array_type(annotation, {"f": annotation}, "f")
    assert arrtype.axes == ()
    assert arrtype.ndim == 2
    assert arrtype.domain == TRIANGLE


def test_sigma_takes_named_binders_and_an_unnamed_last_fiber() -> None:
    total = Sigma[i : Fin[n], Fin[i + 1]]
    assert total.ndim == 2
    assert str(total) == "Sigma[i: Fin(n), Fin(i + 1)]"
    # The fiber gets a name nothing in the domain uses.
    assert total.names[1] not in {"i", "n"}
    assert total.isl_set().is_equal(
        isl_set("[n] -> { [a0, a1] : 0 <= a1 <= a0 < n }")
    )


def test_a_sum_of_index_types_is_a_union_of_pieces() -> None:
    both = Fin[n] + Fin[m]
    assert isinstance(both, SumType)
    union = index_domain(both)
    assert isinstance(union, Union)
    assert union.ndim == 2
    assert str(union) == "Fin(n) + Fin(m)"
    # Each piece assumes its own sizes non-negative, as a loop nest does.
    assert union.isl_set().is_equal(
        isl_set("[n, m] -> { [0, a1] : 0 <= a1 < n; [1, a1] : 0 <= a1 < m }")
    )
    # A Where or a Sigma is a piece too, on either side of the '+'.
    mixed = index_domain(Fin[n] + Where[i : Fin[m], i >= 1])
    assert isinstance(mixed, Union) and len(mixed.pieces) == 2
    assert index_domain(Where[i : Fin[m], i >= 1] + Fin[n]).pieces[1].spelling == (
        "Fin"
    )


@pytest.mark.parametrize(
    ("build", "words"),
    [
        (lambda: Where[i : Real, j : Fin[n]], "ranges over Fin"),
        (lambda: Where[i : Fin[n], j : Fin[n], i != j], "!="),
        (lambda: Where[i : Fin[n], j : Fin[n], (i < j) | (j < i)], "disjunction"),
        (lambda: Where[i : Fin[n], j : Fin[n], i * j < n], "quasi-affine"),
        (lambda: Where[i : Fin[n], i < n, j : Fin[n]], "after a constraint"),
        (lambda: Where[i : Fin[n], i : Fin[n]], "twice"),
        (lambda: Where[i : Fin[j], j : Fin[n]], "bound at or after"),
        (lambda: Where[i : Fin[n], j : Fin[i * i]], "not linear"),
        (lambda: Where[i : Fin[n], j : Fin[n], j + 1], "not a constraint"),
        (lambda: Where[3 : Fin[n]], "not a name"),
        (lambda: Sigma[Fin[n], i : Fin[n]], "only the last part"),
        (lambda: Sigma[i : Fin[n], i < n], "neither"),
    ],
)
def test_a_domain_isl_cannot_state_exactly_is_refused(build, words) -> None:
    with pytest.raises(TypeError, match=words):
        build()


@pytest.mark.parametrize("storage", ["box", "packed"])
def test_batched_triangle_is_the_product_of_its_factors(storage):
    from loopty.backends.executor import LoopyExecutor

    @kernel
    def fill(f: Arr[Fin[m], TRIANGLE, Real]):
        for batch, row, col in f.dom:
            f[batch, row, col] = batch * 100 + row * 10 + col

    product = (Fin[m], TRIANGLE)
    expected = [100*b + 10*r + c for b in range(2) for r in range(4) for c in range(r)]
    for compiled in (False, True):
        f = Arr.zeros(product, m=2, n=4, storage=storage)
        if compiled:
            schedule = Schedule(fill)
            if storage == "packed":
                schedule = schedule.pack(fill.f)
            LoopyExecutor().run(schedule, f=f)
        else:
            fill(f=f)
        assert f.cells().tolist() == expected


def test_a_size_of_one_factor_can_be_a_binder_in_another():
    domain = index_domain((TRIANGLE, Fin[i]))
    assert domain.size_names() == {"n", "i"}
    assert domain.fixed({"n": 3, "i": 2}).count == 6


# }}}


# {{{ runtime arrays


def test_an_array_over_the_triangle_is_iterated_binder_by_binder() -> None:
    f = Arr.zeros(TRIANGLE, n=4)
    assert list(f.dom) == [0, 1, 2, 3]
    assert [list(f.dom[r]) for r in f.dom] == [[], [0], [0, 1], [0, 1, 2]]
    # ``size`` is the binder's bound, as it is in a trace; ``len`` the points.
    assert f.dom[2].size == 4 and len(f.dom[2]) == 2
    assert f.sizes == {"n": 4}
    assert f.domain.count == 6


def test_a_cell_of_the_box_outside_the_domain_is_not_a_cell() -> None:
    for storage in ("box", "packed"):
        f = Arr.zeros(TRIANGLE, n=4, storage=storage)
        f[2, 1] = 5.0
        assert f[2, 1] == 5.0
        with pytest.raises(IndexError, match="not a point"):
            f[1, 1]
        with pytest.raises(IndexError, match="not a point"):
            f[1, 1] = 1.0
        row = f[2]
        assert row[1] == 5.0
        with pytest.raises(IndexError, match="not a point"):
            row[2]
        with pytest.raises(IndexError, match="one integer for each"):
            f[1, 0, 0]


def test_both_layouts_hold_the_same_cells_in_one_order() -> None:
    values = np.arange(6.0)
    boxed = Arr.from_cells(TRIANGLE, values, n=4)
    packed = Arr.from_cells(TRIANGLE, values, n=4, storage="packed")
    assert boxed.numpy().shape == (4, 4)
    assert packed.numpy().shape == (6,)
    assert np.array_equal(boxed.cells(), values)
    assert np.array_equal(packed.cells(), values)
    assert boxed[3, 1] == packed[3, 1] == 4.0
    assert np.array_equal(packed.stored("box"), boxed.numpy())
    assert np.array_equal(boxed.stored("packed"), packed.numpy())


def test_the_packed_table_keeps_a_row_where_it_starts_less_its_first_column() -> (
    None
):
    band = K.band_product.arg_types["b"].domain
    b = Arr.from_cells(band, np.arange(13.0), n=5, storage="packed")
    # Rows [0, 1], [0, 2], [1, 3], [2, 4], [3, 4] start at 0, 2, 5, 8, 11.
    assert b.table().tolist() == [0, 2, 4, 6, 8]
    assert b[2, 1] == 5.0 and b[4, 4] == 12.0
    upper = K.upper.arg_types["g"].domain
    g = Arr.from_cells(upper, np.arange(6.0), n=4, storage="packed")
    # The first row starts at column 1, so its entry is one before the buffer,
    # and the last row is empty, so its entry is where it would start.
    assert g.table().tolist() == [-1, 1, 2, 6]
    assert g[0, 1] == 0.0 and g[2, 3] == 5.0


def test_a_domain_whose_rows_skip_columns_cannot_be_packed() -> None:
    domain = K.even_columns.arg_types["s"].domain
    assert not domain.rows_are_intervals()
    assert TRIANGLE.rows_are_intervals()
    with pytest.raises(ValueError, match="not an interval"):
        Arr.zeros(domain, n=4, storage="packed")
    boxed = Arr.zeros(domain, n=4)
    assert [list(boxed.dom[0])] == [[0, 2]]


MIXED_RANK = Fin[n] + Where[i : Fin[m], j : Fin[m], j < i]


@kernel
def fill_mixed(a: Arr[MIXED_RANK, Real]):
    for i in a.dom[0]:
        a[0, i] = i + 7
    for i, j in a.dom[1]:
        a[1, i, j] = 10 * i + j + a[0, 0]


@pytest.mark.parametrize("storage", ["box", "packed"])
@pytest.mark.parametrize("target", ["native", "interpreter", "c", "opencl"])
def test_union_pieces_have_their_own_coordinate_arity(storage, target):
    from loopty.backends.executor import LoopyExecutor

    if target == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            cl.create_some_context(interactive=False)
        except cl.Error:
            pytest.skip("no OpenCL device")
    a = Arr.zeros(MIXED_RANK, n=2, m=3, storage=storage)
    assert a.domain.points() == [(0, 0), (0, 1), (1, 1, 0), (1, 2, 0), (1, 2, 1)]
    if target == "native":
        fill_mixed(a=a)
    elif target == "interpreter":
        interpret(fill_mixed.term, {"a": a})
    else:
        schedule = Schedule(fill_mixed, target=target)
        if storage == "packed":
            schedule = schedule.pack(fill_mixed.a)
        LoopyExecutor().run(schedule, a=a)
    assert a.cells().tolist() == [7, 8, 17, 27, 28]
    with pytest.raises(IndexError):
        _ = a[0, 1, 0]
    assert a[1, 1].cells().tolist() == [17.0]
    with pytest.raises(IndexError):
        _ = a.dom[0, 1]


@kernel
def gather_mixed_rows(
    p: Arr[Fin[n], Fin[m]], a: Arr[MIXED_RANK, Real], y: Arr[Fin[n], Real],
):
    for r in p.dom:
        for j in a.dom[1, p[r]]:
            y[r] = y[r] + a[1, p[r], j]


@pytest.mark.parametrize("storage", ["box", "packed"])
@pytest.mark.parametrize("target", ["native", "interpreter", "c", "opencl"])
def test_indirect_fiber_of_a_heterogeneous_union(storage, target):
    from loopty.backends.executor import LoopyExecutor

    if target == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            cl.create_some_context(interactive=False)
        except cl.Error:
            pytest.skip("no OpenCL device")
    # Read rows 3, 0, 2 and 3. The vector stored before the triangle
    # has a different rank, and the empty row contributes no summands.
    a = Arr.from_cells(MIXED_RANK, np.arange(10.0), n=4, m=4, storage=storage)
    p = Arr.from_numpy(np.array([3, 0, 2, 3], dtype=np.int64))
    y = Arr.zeros(Fin[4])
    arguments = {"a": a, "p": p, "y": y}
    if target == "native":
        gather_mixed_rows(**arguments)
    elif target == "interpreter":
        interpret(gather_mixed_rows.term, arguments)
    else:
        schedule = Schedule(gather_mixed_rows, target=target)
        if storage == "packed":
            schedule = schedule.pack(gather_mixed_rows.a)
        LoopyExecutor().run(schedule, **arguments)
    np.testing.assert_array_equal(y.numpy(), [24, 0, 11, 24])


def test_same_isl_coordinates_with_different_piece_arities_are_distinct():
    expected = Fin[2] + Where[i : Fin[3], j : Fin[1]]
    given = Where[i : Fin[2], j : Fin[1]] + Fin[3]
    assert index_domain(expected).isl_set().is_equal(index_domain(given).isl_set())

    @kernel
    def fill(a: Arr[Fin[2] + Where[i : Fin[3], j : Fin[1]], Real]):
        for k in a.dom[0]:
            a[0, k] = 1

    a = Arr.zeros(given)
    with pytest.raises(ValueError, match="pieces take different numbers"):
        fill(a)
    assert a.cells().tolist() == [0.0] * 5


@pytest.mark.parametrize("target", ["native", "c"])
def test_check_between_calls_visits_cells_of_each_piece_arity(target):
    from loopty.backends.executor import LoopyExecutor

    @kernel
    def write(a: Arr[MIXED_RANK, Fin[2]]):
        a[1, 1, 0] = 2

    @kernel
    def read(a: Arr[MIXED_RANK, Fin[2]], y: Arr[Fin[1], Real]):
        y[0] = a[0, 0]

    @program
    def composed(a, y):
        write(a)
        read(a, y)

    a = Arr.zeros(MIXED_RANK, n=1, m=2, dtype=np.int64)
    y = np.array([9.0])
    with pytest.raises(ValueError):
        if target == "native":
            composed(a, y)
        else:
            LoopyExecutor(target).run(composed, a=a, y=y)
    assert a[1, 1, 0] == 2 and y.tolist() == [9.0]


def test_short_union_pieces_have_one_canonical_cell_in_the_proof_space():
    domain = index_domain(MIXED_RANK)
    expected = isl.Set("[n,m] -> { [0,i,0]: 0 <= i < n; [1,i,j]: 0 <= j < i < m }")
    assert domain.isl_set().is_equal(expected)
    facts = [f for f in settled(fill_mixed.facts()) if f.kind == "in-bounds"]
    # A zero-length first piece leaves its constant source read genuinely unsafe.
    assert any("a[0, 0" in f.statement and f.status is Status.REFUTED for f in facts)


def test_an_array_over_a_union_is_indexed_by_piece_then_point() -> None:
    u = Arr.from_cells(Fin[2] + Fin[3], np.arange(5.0))
    assert list(u.dom) == [0, 1]
    assert list(u.dom[1]) == [0, 1, 2]
    assert u[0, 1] == 1.0 and u[1, 2] == 4.0
    with pytest.raises(IndexError):
        u[0, 2]
    with pytest.raises(IndexError, match="piece 2"):
        u.dom[2]


def test_membership_and_interval_fibers_do_not_enumerate_the_domain(monkeypatch):
    import loopty.ir.domain as domains

    def enumerated(*args, **kwargs):
        pytest.fail("membership or an interval fiber enumerated logical points")

    monkeypatch.setattr(domains, "_points", enumerated)
    size = 10_000
    fixed = TRIANGLE.fixed({"n": size})
    assert not fixed.contains((1.5, 0))
    assert not fixed.fiber((1.5,))
    assert fixed.contains((size - 1, size - 2))
    assert not fixed.contains((size - 1, size - 1))
    assert len(fixed.fiber((size - 1,))) == size - 1
    assert not fixed.fiber((-1,))
    # A short packed row table can also be produced without visiting every cell.
    packed = Arr.zeros(TRIANGLE, n=5, storage="packed")
    assert packed.domain.count == 10
    assert packed.table().tolist() == [0, 0, 1, 3, 6]


@pytest.mark.parametrize("storage", ["box", "packed"])
def test_equal_layouts_reuse_the_buffer_with_the_declared_binders(storage):
    a, b = Var("a"), Var("b")
    same = Where[a : Fin[4], b : Fin[4], b < a]
    values = Arr.zeros(same, storage=storage)
    declared = TRIANGLE.fixed({"n": 4})
    assert values.stored(storage, declared) is values.numpy()
    if storage == "packed":
        # Sigma has a narrower box, and identical lexicographic packed cells.
        different_box = Sigma[a : Fin[4], Fin[a]]
        values = Arr.zeros(different_box, storage="packed")
        assert values.stored("packed", declared) is values.numpy()
        assert values.dom[2].size == 2

    @kernel
    def put_size(v: Arr[TRIANGLE, Real]):
        for i in v.dom:
            for j in v.dom[i]:
                v[i, j] = v.dom[i].size

    # Native loop bounds still come from the declaration, even where its
    # source is spelled differently and the argument's buffer is shared.
    args = put_size._over_declared_domains({"v": values}, {})
    assert args["v"].numpy() is values.numpy()
    put_size(values)
    assert values.cells().tolist() == [4.0] * 6


def test_the_sizes_of_a_domain_have_to_be_given() -> None:
    with pytest.raises(ValueError, match="names n"):
        Arr.zeros(TRIANGLE)
    with pytest.raises(ValueError, match="stored"):
        Arr.zeros(TRIANGLE, n=3, storage="rows")
    with pytest.raises(TypeError, match="not a domain"):
        Arr.zeros(Fin[3], n=3)


# }}}


# {{{ the term and its facts


def test_a_statement_in_a_fiber_loop_is_over_the_exact_domain() -> None:
    stmt = K.pairs.term.stmts[0]
    assert stmt.inames == ("i", "j")
    assert stmt.domain.is_equal(isl_set("[n] -> { [i, j] : 0 <= j < i < n }"))


def test_every_in_bounds_obligation_is_decided_over_the_exact_triangle() -> None:
    facts = settled(rules.facts_for(K.pairs.term, owner="pairs"))
    in_bounds = [fact for fact in facts if fact.kind == "in-bounds"]
    assert in_bounds
    assert all(fact.status is Status.DECIDED for fact in in_bounds)
    assert {fact.decided_by for fact in in_bounds} == {"isl"}
    # The cells f[k, p] is compared with are the triangle's, not the box's.
    column = next(f for f in in_bounds if "f[k, p]" in f.statement)
    cells = column.term.large
    assert cells.is_equal(isl_set("[n] -> { [a0, a1] : 0 <= a1 < a0 < n }"))


def test_an_access_in_the_box_but_outside_the_domain_is_refuted() -> None:
    """``f[i, i]`` is a cell of the ``n x n`` box and not of the triangle.

    The facts are stated over the domain and not over its bounding box: the
    same access against the box would be decided, and against the domain it
    is refuted, with the witness on the diagonal.
    """
    facts = settled(rules.facts_for(K.diagonal.term, owner="diagonal"))
    fact = next(f for f in facts if "f[i, i]" in f.statement)
    assert fact.status is Status.REFUTED
    assert fact.decided_by == "isl"
    witness = fact.provenance["witness"]
    assert witness[0] == witness[1]
    reached = fact.term.small
    box = isl_set("[n] -> { [a0, a1] : 0 <= a0 < n and 0 <= a1 < n }")
    reached, box = reached.align_params(box.get_space()), box.align_params(
        reached.get_space()
    )
    assert reached.is_subset(box)


def test_a_fiber_at_a_point_outside_the_domain_is_empty_in_both_runs() -> None:
    term = K.later_rows.term
    inner = term.stmts[1]
    assert inner.domain.is_equal(
        isl_set("[n] -> { [i, j] : 2 <= i < n and 0 <= j < i }")
    )
    fact = K.later_rows.facts()[-1]
    assert fact.kind == KIND
    assert fact.status is Status.TESTED, fact.provenance


def test_the_statement_order_is_kept_at_two_depths_of_one_fiber_loop() -> None:
    x = Arr.from_numpy(np.arange(5.0))
    domain = K.later_rows.arg_types["h"].domain
    for storage in ("box", "packed"):
        h = Arr.zeros(domain, n=5, storage=storage)
        y = Arr.zeros(Fin[5])
        K.later_rows(x, h, y)
        assert h[4, 3] == 3.0 and h[2, 0] == 0.0
        assert np.array_equal(y.numpy(), x.numpy())


def test_the_interpreter_runs_a_term_over_domains() -> None:
    n_ = 4
    x = Arr.from_numpy(np.arange(1.0, n_ + 1))
    f = Arr.zeros(TRIANGLE, n=n_, storage="packed")
    e = Arr.zeros(Fin[n_])
    interpret(K.pairs.term, {"x": x, "f": f, "e": e})
    want = np.array([x.numpy().sum() * v - v * v for v in x.numpy()])
    assert np.allclose(e.numpy(), want)
    assert f[3, 2] == 12.0


@pytest.mark.parametrize(
    "name",
    [
        "pairs",
        "symmetric_product",
        "band_product",
        "upper",
        "two_pieces",
        "every_piece",
        "later_rows",
        "offset_rows",
        "total",
        "far_pairs",
        "after_a_short_piece",
        "first_rows",
        "rows_from_one",
        "row_sizes",
    ],
)
def test_the_trace_of_a_kernel_over_a_domain_is_faithful(name: str) -> None:
    fact = getattr(K, name).facts()[-1]
    assert fact.kind == KIND
    assert fact.status is Status.TESTED, fact.provenance


def test_a_piece_of_a_union_is_chosen_by_a_python_integer() -> None:
    def symbolic_piece(u: Arr[Fin[n] + Fin[m], Real], w: Arr[Fin[2], Real]):  # noqa: F821
        for p in w.dom:
            for k in u.dom[0]:
                u[p, k] = 1.0

    def missing_piece(u: Arr[Fin[n] + Fin[m], Real]):  # noqa: F821
        for k in u.dom[0]:
            u[2, k] = 1.0

    def sum_of_pieces(u: Arr[Fin[n] + Fin[m], Real], y: Arr[Fin[1], Real]):  # noqa: F821
        for r in y.dom:
            y[r] = reduce_sum(u[p, 0] for p in u.dom)

    for body, words in (
        (symbolic_piece, "Python integer"),
        (missing_piece, "has 2 pieces"),
        (sum_of_pieces, "Reduce over each piece"),
    ):
        with pytest.raises(TraceError, match=words):
            trace(body, evaluate_annotations(body))


def test_a_reduction_over_a_fiber_of_its_own_binder_is_over_the_triangle() -> None:
    (reduction,) = reductions_in(K.total.term.stmts[0].expr)
    assert reduction.inames == ("i", "j")
    assert reduction.domain.is_equal(
        isl_set("[n] -> { [r, i, j] : r = 0 and 0 <= j < i < n }")
    )


def test_a_fiber_taken_at_the_variable_of_a_closed_loop_is_refused() -> None:
    def escaped(
        x: Arr[Fin[n], Real],  # noqa: F821
        f: Arr[Where[i : Fin[n], j : Fin[n], j < i], Real],  # noqa: F821
    ):
        for r in x.dom:
            x[r] = 0.0
        for c in f.dom[r]:
            f[c + 1, c] = 1.0

    with pytest.raises(TraceError, match="outside that loop"):
        trace(escaped, evaluate_annotations(escaped))


def test_a_fiber_selected_by_a_nonintegral_array_is_refused() -> None:
    def indirect(
        p: Arr[Fin[n], Real],  # noqa: F821
        f: Arr[Where[i : Fin[n], j : Fin[n], j < i], Real],  # noqa: F821
    ):
        for r in p.dom:
            for c in f.dom[p[r]]:
                f[p[r], c] = 0.0

    with pytest.raises(TraceError, match="not quasi-affine"):
        trace(indirect, evaluate_annotations(indirect))


# }}}


# {{{ the boundary


def test_an_argument_over_other_points_is_refused_natively_and_compiled() -> None:
    from loopty.backends.executor import LoopyExecutor

    x = Arr.from_numpy(np.arange(5.0))
    e = Arr.zeros(Fin[5])
    short = Arr.zeros(TRIANGLE, n=4)
    with pytest.raises(ValueError, match="its type says"):
        K.pairs(x, short, e)
    with pytest.raises(ValueError, match="its type says"):
        LoopyExecutor().run(K.pairs, x, short, e)
    with pytest.raises(ValueError, match="array over a domain"):
        K.pairs(x, np.zeros((5, 5)), e)
    diagonal = Where[i : Fin[n], j : Fin[n], j <= i]
    with pytest.raises(ValueError, match="is a point of the argument's"):
        K.pairs(x, Arr.zeros(diagonal, n=5), e)
    strict = Where[i : Fin[n], j : Fin[n], j < i - 1]
    with pytest.raises(ValueError, match="is a point of the declared domain"):
        K.pairs(x, Arr.zeros(strict, n=5), e)
    # And an array over a domain is not a box: x has no domain.
    with pytest.raises(ValueError, match="has no domain"):
        K.pairs(Arr.zeros(TRIANGLE, n=5), Arr.zeros(TRIANGLE, n=5), e)


def test_an_argument_over_the_same_points_written_otherwise_is_accepted() -> None:
    """The points are compared, not the spelling: ``Sigma[a: Fin[n], Fin[a]]``."""
    a = Var("a")
    same = Sigma[a : Fin[n], Fin[a]]
    x = Arr.from_numpy(np.arange(1.0, 5.0))
    f = Arr.zeros(same, n=4, storage="packed")
    e = Arr.zeros(Fin[4])
    K.pairs(x, f, e)
    assert f[3, 1] == 8.0


def test_a_size_a_bound_runs_up_to_is_a_whole_number_and_not_negative() -> None:
    with pytest.raises(ValueError, match="never negative"):
        Arr.zeros(Fin[n] + Fin[m], n=-1, m=3)
    with pytest.raises(ValueError, match="is an integer"):
        Arr.zeros(TRIANGLE, n=2.5)
    # A size only a constraint names is no extent, and may be negative.
    rows = K.offset_rows.arg_types["w"].domain
    assert Arr.zeros(rows, n=3, k=-1).domain.count == 3
    # A scalar of the call can be negative where an array's extent cannot: at
    # k = -1 the declared domain is as empty as the argument's, and the
    # contract still refuses the size.
    a = Var("a")
    x = Arr.from_numpy(np.arange(5.0))
    empty = Arr.zeros(Where[a : Fin[n], a < 0], n=5)
    with pytest.raises(ValueError, match="never negative"):
        K.first_rows(-1, x, empty)
    w = Arr.zeros(K.first_rows.arg_types["w"].domain, n=5, k=3)
    K.first_rows(3, x, w)
    assert w.cells().tolist() == [0.0, 1.0, 2.0]


def test_a_native_run_is_over_the_declared_domain_whatever_the_spelling() -> None:
    """The points are the contract's; the loops and sizes are the declared ones.

    ``rows_from_one`` declares rows from ``i = 1`` and reads ``y[i - 1]`` in
    the loop over them, in bounds by its facts; the strict triangle has the
    same points and a row at ``i = 0``. ``row_sizes`` reads
    ``f.dom[i].size``, which is ``n`` for the declared triangle and ``i`` for
    ``Sigma[a: Fin[n], Fin[a]]``. Either argument runs as the declared domain
    does, natively and compiled, and gets the writes back in its own layout.
    """
    from loopty.backends.executor import LoopyExecutor

    a, b = Var("a"), Var("b")
    strict = Where[a : Fin[n], b : Fin[n], b < a]
    for storage in ("box", "packed"):
        f = Arr.zeros(strict, n=4, storage=storage)
        y = Arr.zeros(Fin[4])
        K.rows_from_one(f, y)
        assert y.numpy().tolist() == [1.0, 1.0, 1.0, 0.0]
        assert f.cells().tolist() == [2.0] * 6 and f.domain.domain == strict
        arguments = {
            "f": Arr.zeros(strict, n=4, storage=storage),
            "y": Arr.zeros(Fin[4]),
        }
        fact = LoopyExecutor().differential(
            K.rows_from_one, Schedule(K.rows_from_one), arguments
        )
        assert fact.status is Status.TESTED, fact.provenance
        f = Arr.zeros(Sigma[a : Fin[n], Fin[a]], n=4, storage=storage)
        y = Arr.zeros(Fin[4])
        K.row_sizes(f, y)
        assert y.numpy().tolist() == [4.0] * 4
        arguments = {
            "f": Arr.zeros(Sigma[a : Fin[n], Fin[a]], n=4, storage=storage),
            "y": Arr.zeros(Fin[4]),
        }
        fact = LoopyExecutor().differential(
            K.row_sizes, Schedule(K.row_sizes), arguments
        )
        assert fact.status is Status.TESTED, fact.provenance


def test_a_scalar_the_domain_names_is_a_size_of_the_call() -> None:
    domain = K.offset_rows.arg_types["w"].domain
    x = Arr.from_numpy(np.arange(5.0))
    w = Arr.zeros(domain, n=5, k=2)
    K.offset_rows(2, x, w)
    assert w.cells().tolist() == [3.0, 4.0, 5.0]
    with pytest.raises(ValueError, match="its type says"):
        K.offset_rows(1, x, w)


# }}}


# {{{ lowering and the C target


def _arguments(
    name: str, storage: str, seed: int = 0, sizes: dict | None = None
) -> dict:
    """Inputs for one of the kernels, its arrays over domains stored so."""
    rng = np.random.default_rng(seed)
    kernel = getattr(K, name)
    sizes = {"n": 5, "m": 3, "k": 2, **(sizes or {})}
    out: dict = {}
    for param, typ in kernel.arg_types.items():
        if not hasattr(typ, "domain"):
            out[param] = sizes[param]
            continue
        if typ.domain is not None:
            needed = {size: sizes[size] for size in typ.domain.size_names()}
            count = typ.domain.fixed(needed).count
            out[param] = Arr.from_cells(
                typ.domain, rng.normal(size=count), storage=storage, **needed
            )
            continue
        axis = typ.axes[0]
        extent = axis if isinstance(axis, int) else sizes[axis.name]
        out[param] = Arr.from_numpy(rng.normal(size=extent))
    return out


RUNS = [
    ("pairs", ("f",)),
    ("symmetric_product", ("a",)),
    ("band_product", ("b",)),
    ("upper", ("g",)),
    ("two_pieces", ("u",)),
    ("every_piece", ("u", "v")),
    ("later_rows", ("h",)),
    ("offset_rows", ("w",)),
    ("total", ("f",)),
]


@pytest.mark.parametrize(("name", "packable"), RUNS)
@pytest.mark.parametrize("storage", ["box", "packed"])
@pytest.mark.parametrize("pack", [False, True])
def test_each_kind_runs_on_the_c_target_and_agrees_with_the_native_run(
    name: str, packable: tuple[str, ...], storage: str, pack: bool
) -> None:
    from loopty.backends.executor import LoopyExecutor

    kernel = getattr(K, name)
    schedule = Schedule(kernel)
    if pack:
        schedule = schedule.pack(*(getattr(kernel, array) for array in packable))
    fact = LoopyExecutor().differential(kernel, schedule, _arguments(name, storage))
    assert fact.status is Status.TESTED, fact.provenance


def test_an_argument_in_another_box_runs_compiled_in_the_declared_one() -> None:
    """The contract asks for the declared points, and the layout is the declared one.

    ``Sigma[a: Fin[n], Fin[a]]`` is the strict triangle in an ``n x (n - 1)``
    box, and a union whose first piece is written ``Where[a: Fin[n + 2], a <
    n]`` puts its second piece two cells later than ``Fin[n] + Fin[m]`` does.
    A compiled run addresses the declared domain's box, so the argument is
    copied into it and back, in either layout.
    """
    from loopty.backends.executor import LoopyExecutor

    a, b = Var("a"), Var("b")
    x = Arr.from_numpy(np.arange(1.0, 5.0))
    want = Arr.zeros(TRIANGLE, n=4)
    K.pairs(x, want, Arr.zeros(Fin[4]))
    triangles = (
        Sigma[a : Fin[n], Fin[a]],
        Where[a : Fin[n + 1], b : Fin[n], (b < a) & (a < n)],
    )
    for domain in triangles:
        for storage in ("box", "packed"):
            for schedule in (Schedule(K.pairs), Schedule(K.pairs).pack(K.pairs.f)):
                f = Arr.zeros(domain, n=4, storage=storage)
                LoopyExecutor().run(schedule, x=x, f=f, e=Arr.zeros(Fin[4]))
                assert np.array_equal(f.cells(), want.cells()), (domain, storage)
    xs = Arr.from_numpy(np.arange(1.0, 4.0))
    z = Arr.from_numpy(np.arange(10.0, 12.0))
    for storage in ("box", "packed"):
        packed = Schedule(K.two_pieces).pack(K.two_pieces.u)
        for schedule in (Schedule(K.two_pieces), packed):
            wide = Where[a : Fin[n + 2], a < n] + Fin[m]
            u = Arr.zeros(wide, n=3, m=2, storage=storage)
            LoopyExecutor().run(schedule, u=u, x=xs, z=z)
            assert u.cells().tolist() == [2.0, 4.0, 6.0, 11.0, 12.0], storage


def test_the_run_writes_back_into_the_callers_layout_and_answers_cells() -> None:
    from loopty.backends.executor import LoopyExecutor

    x = Arr.from_numpy(np.arange(1.0, 5.0))
    f = Arr.zeros(TRIANGLE, n=4)
    e = Arr.zeros(Fin[4])
    out = LoopyExecutor().run(Schedule(K.pairs).pack(K.pairs.f), x=x, f=f, e=e)
    assert f.storage == "box" and f[3, 2] == 12.0
    assert np.array_equal(out["f"], f.cells())


def test_the_packed_triangle_is_read_at_a_formula_without_a_table() -> None:
    from loopty.backends.executor import emit_code

    boxed = emit_code(Schedule(K.pairs))
    packed = emit_code(Schedule(K.pairs).pack(K.pairs.f))
    assert "off_f" not in boxed
    assert "f[(i * (i + -1)) / 2 + j]" in packed
    assert "off_f" not in packed
    assert "f[(k * (k + -1)) / 2 + p]" in packed


def test_an_extent_that_can_be_negative_is_found_by_isl() -> None:
    assert TRIANGLE.extents_never_negative() == (True, True)
    # The strict triangle as a sum spans n x (n - 1), which is -1 at n = 0.
    assert Sigma[i : Fin[n], Fin[i]].extents_never_negative() == (True, False)
    assert Where[i : Fin[n + m], j : Fin[n - m]].extents_never_negative() == (
        True,
        False,
    )


@pytest.mark.parametrize("size", [0, 1, 4])
@pytest.mark.parametrize("storage", ["box", "packed"])
@pytest.mark.parametrize("pack", [False, True])
def test_a_piece_after_an_empty_one_starts_where_the_domain_says(
    size: int, storage: str, pack: bool
) -> None:
    """At ``n = 0`` the first piece is empty, and its box term is not.

    ``(n - 1) * (n - 1)`` is one cell there, and ``n - 1`` rows, so a start
    read off the terms would put the second piece a cell, or a row of the
    table, away from where the argument has it: past the end of the buffer
    for its last cell.
    """
    from loopty.backends.executor import LoopyExecutor, emit_code

    kernel = K.after_a_short_piece
    schedule = Schedule(kernel).pack(kernel.u) if pack else Schedule(kernel)
    arguments = _arguments("after_a_short_piece", storage, sizes={"n": size, "m": 3})
    fact = LoopyExecutor().differential(kernel, schedule, arguments)
    assert fact.status is Status.TESTED, fact.provenance
    # The start is an argument the executor computes, not a term of n.
    assert "base_u_1" in emit_code(schedule)


@pytest.mark.parametrize("size", [1, 2, 5])
@pytest.mark.parametrize("storage", ["box", "packed"])
@pytest.mark.parametrize("pack", [False, True])
def test_a_box_whose_extent_can_be_negative_is_a_flat_buffer(
    size: int, storage: str, pack: bool
) -> None:
    """``Sigma[i: Fin[n], Fin[i - 1]]`` spans ``n x (n - 2)``, no shape at ``n = 1``."""
    from loopty.backends.executor import LoopyExecutor

    kernel = K.far_pairs
    schedule = Schedule(kernel).pack(kernel.t) if pack else Schedule(kernel)
    arguments = _arguments("far_pairs", storage, sizes={"n": size})
    fact = LoopyExecutor().differential(kernel, schedule, arguments)
    assert fact.status is Status.TESTED, fact.provenance
    # The triangle's box, n x n, stays an array of that shape.
    shape = schedule.lowering.kernel.default_entrypoint.arg_dict["t"].shape
    assert shape is None
    boxed = Schedule(K.pairs).lowering.kernel.default_entrypoint.arg_dict["f"]
    assert boxed.shape is not None


def test_the_dimension_names_of_a_domain_are_none_of_its_sizes() -> None:
    """A size called ``a1`` or ``x`` is not taken for a dimension of that name."""
    a1, x = Var("a1"), Var("x")
    assert Arr.zeros(Where[i : Fin[a1], j : Fin[a1], j < i], a1=4).domain.count == 6
    assert not Where[i : Fin[x], j : Fin[x], j % 2 == 0].rows_are_intervals()

    def named(f: Arr[Where[i : Fin[a1], j : Fin[a1], j < i], Real]):  # noqa: F821
        for r in f.dom:
            for c in f.dom[r]:
                f[r, c] = 1.0

    def dense(y: Arr[Fin[a0], Real]):  # noqa: F821
        for r in y.dom:
            y[r] = 1.0

    for body in (named, dense):
        term = trace(body, evaluate_annotations(body))
        facts = settled(rules.facts_for(term, owner=body.__name__))
        in_bounds = [fact for fact in facts if fact.kind == "in-bounds"]
        assert in_bounds
        assert all(fact.status is Status.DECIDED for fact in in_bounds), body


def test_pack_is_a_step_of_the_schedule() -> None:
    schedule = Schedule(K.pairs).split(K.pairs.p, 2).pack(K.pairs.f)
    assert schedule.history[-1] == "pack(pairs.f)"
    assert schedule.key.endswith(".pack(pairs.f)")
    assert repr(schedule).endswith(".pack(pairs.f)")
    assert schedule.lowering.storage == {"f": "packed"}
    assert schedule.lowering.tables == {}
    assert Schedule(K.pairs).lowering.storage == {"f": "box"}
    with pytest.raises(ValueError, match="not an array over"):
        Schedule(K.pairs).pack(K.pairs.x)


def test_packing_a_domain_whose_rows_skip_columns_is_refused_when_lowered() -> None:
    from loopty.backends.lower import LoweringError, lower_generic

    with pytest.raises(LoweringError, match="not an interval"):
        Schedule(K.even_columns).pack(K.even_columns.s)
    with pytest.raises(LoweringError, match="no layout to choose"):
        lower_generic(K.pairs.term, layouts={"x": "packed"})


# }}}


def test_a_size_of_the_declared_domain_is_read_off_the_arguments_binders() -> None:
    # The triangle built over names of its own: the call fixes the kernel's
    # n through the bound of the argument's first binder, as a kernel called
    # inside another one is given its caller's triangle (loopty.ir.calls).
    theirs = Where[j : Fin[m], i : Fin[m], i < j]
    f = Arr.from_cells(theirs, np.arange(6.0), m=4)
    out = Arr.zeros(1)
    K.total(f, out)
    assert out.numpy()[0] == 15.0
    # and the points are still compared: the band at m = 4 is not a triangle
    band = Where[j : Fin[m], i : Fin[m], (i - j <= 1) & (j - i <= 1)]
    with pytest.raises(ValueError, match="is a point of"):
        K.total(Arr.zeros(band, m=4), Arr.zeros(1))
