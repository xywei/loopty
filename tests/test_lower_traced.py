"""Lowering and scheduling terms that came from the tracer, not from hand.

The rest of this wave's tests build terms by hand so that the two halves of the
compiler can be developed apart. This one joins them: a decorated kernel is
traced, the term is lowered, the compiled code is compared with the kernel's own
Python body, and the stencil is put through the rejection and the fix. If the
tracer is not landed yet, the whole module skips rather than failing, because the
two waves are written at the same time.
"""

from __future__ import annotations

import islpy as isl
import numpy as np
import pytest
from lanky.prelude import Bool, Nat, Real

from loopty import Arr, Fin, kernel
from loopty import sum as reduce_sum
from loopty.verify.isl_reading import declining
from loopty.verify.named import as_isl_set, domains_of

pytest.importorskip("loopy")

kernels = pytest.importorskip("kernels")


def traced(name: str, module: str):
    """A decorated kernel from ``tests/kernels``, or a skip with the reason."""
    import importlib

    try:
        loaded = importlib.import_module(f"kernels.{module}")
        kernel = getattr(loaded, name)
        kernel.trace()
    except Exception as exc:  # pragma: no cover - depends on the tracer's state
        pytest.skip(f"tracing {name} is not available yet: {type(exc).__name__}: {exc}")
    return kernel


def run(obj, **arguments):
    from loopty.backends.executor import LoopyExecutor

    try:
        return LoopyExecutor().run(obj, **arguments)
    except Exception as exc:  # pragma: no cover - depends on the local toolchain
        if "compil" in str(exc).lower() or isinstance(exc, OSError):
            pytest.skip(f"the C toolchain path is unusable here: {exc}")
        raise


def test_a_traced_dense_kernel_lowers_runs_and_agrees() -> None:
    from loopty.backends.executor import LoopyExecutor
    from loopty.ir.arr import Arr
    from loopty.schedule import Schedule

    axpy = traced("axpy", "axpy")
    # The kernel's Python body iterates ``y.dom``, so the reference run is given
    # runtime arrays; the compiled run unwraps them to numpy itself.
    arrays = {
        "a": 2.0,
        "x": Arr.from_numpy(np.arange(4, dtype=np.float64)),
        "y": Arr.zeros(4),
    }
    schedule = Schedule(axpy)
    fact = LoopyExecutor().differential(axpy, schedule, arrays)
    assert fact.status.value == "tested", fact.provenance


def test_a_traced_ragged_kernel_computes_the_sparse_product() -> None:
    spmv = traced("spmv", "spmv_min")
    module = __import__("kernels.spmv_min", fromlist=["example"])
    cnt, col, val, x, y, _off = module.example()

    out = run(spmv.trace(), cnt=cnt, col=col, val=val, x=x, y=y)

    want = np.zeros(3)
    offsets = val.offsets
    flat_val, flat_col, x_values = val.numpy(), col.numpy(), x.numpy()
    for row in range(3):
        for a in range(offsets[row], offsets[row + 1]):
            want[row] += flat_val[a] * x_values[flat_col[a]]
    assert np.allclose(out["y"], want)


def test_a_traced_reduction_is_split_tagged_and_reassociated() -> None:
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import Schedule, UnbuildableSchedule

    spmv = traced("spmv", "spmv_min")
    schedule = (
        Schedule(spmv, target="c")
        .split(spmv.j, 2)
        .tag(spmv.j.inner, "l.0")
        .realize(spmv.y, tree=True)
    )
    assert schedule.reassociated == frozenset({"y"})
    # Every cast is legal: the instances are untouched and nothing is reordered.
    casts = [fact for fact in schedule.facts() if fact.kind != "buildable"]
    assert all(fact.status.value == "decided" for fact in casts)

    # And yet loopy cannot generate it: ``j_in`` is a hardware axis inside a
    # ragged fiber. The schedule says so instead of letting code generation
    # throw, and refuses when something asks it for code.
    ok, reason = schedule.buildable
    assert not ok
    assert "ragged fiber" in reason
    buildable = [fact for fact in schedule.facts() if fact.kind == "buildable"]
    assert [fact.status.value for fact in buildable] == ["refuted"]
    assert buildable[0].decided_by == "loopy-target"
    with pytest.raises(UnbuildableSchedule, match="ragged fiber"):
        LoopyExecutor().run(schedule)


def test_the_traced_stencil_refuses_a_tiling_and_accepts_a_skewed_one() -> None:
    from loopty.schedule import IllegalCast, Schedule

    jacobi = traced("jacobi", "stencil")
    schedule = Schedule(jacobi, sizes={"nt": 16, "nx": 16})

    with pytest.raises(IllegalCast) as caught:
        schedule.tile(jacobi.t, jacobi.i, 8, 8)
    assert "scheduled earlier" in str(caught.value)

    tiled = schedule.skew(jacobi.i, by=jacobi.t).tile(jacobi.t, jacobi.i, 8, 8)

    u = np.zeros((6, 6))
    u[0] = np.arange(6.0)
    want = u.copy()
    for t in range(5):
        for i in range(1, 5):
            want[t + 1, i] = (want[t, i - 1] + want[t, i + 1]) / 2
    out = run(tiled, u=u.copy())
    assert np.allclose(out["u"], want)


# {{{ two reductions that reuse one binder name


@kernel
def two_sums(
    a: Arr[Fin[2], Real],  # noqa: F821
    b: Arr[Fin[4], Real],  # noqa: F821
    y: Arr[Fin[2], Real],  # noqa: F821
):
    """Two reductions, both written over ``j``, over rows of different length."""
    y[0] = reduce_sum(a[j] for j in a.dom)
    y[1] = reduce_sum(b[j] for j in b.dom)


def test_two_reductions_over_one_binder_keep_their_own_domains() -> None:
    # loopy gives an iname one domain, and lowering used to hand both
    # reductions the union of theirs: the sum over ``a`` became a sum over four
    # points, reading two cells past the end of a two-cell array. A statement in
    # that position gets its own domain back as a predicate, which a reduction
    # cannot carry, so the second binder becomes an iname of its own instead.
    from loopty.backends.lower import lower_generic

    term = two_sums.trace()
    lowering = lower_generic(term, "c")
    inames = set(lowering.kernel.default_entrypoint.inames)
    assert "j" in inames, inames
    assert len(inames) == 2, inames
    extents = {
        tuple(domain.get_var_names(isl.dim_type.set)): as_isl_set(domain)
        .count_val()
        .to_python()
        for domain in domains_of(lowering.kernel.default_entrypoint)
    }
    assert extents[("j",)] == 2, extents
    assert 4 in extents.values(), extents

    a = np.array([1.0, 2.0])
    b = np.array([10.0, 20.0, 30.0, 40.0])
    out = run(term, a=a, b=b, y=np.zeros(2))
    assert np.allclose(out["y"], [a.sum(), b.sum()])


def test_a_reduction_whose_binder_is_unambiguous_keeps_the_name() -> None:
    # Renaming unconditionally would rename the inames the demos and
    # ``Schedule.split("j", ...)`` refer to. A binder is renamed only when the
    # same name is already bound to a different domain.
    spmv = traced("spmv", "spmv_min")
    lowering = __import__(
        "loopty.backends.lower", fromlist=["lower_generic"]
    ).lower_generic(spmv.trace(), "c")
    assert "j" in lowering.kernel.default_entrypoint.inames


# }}}


# {{{ a size spelled like the parameter a ragged bound reflects to


@kernel
def shadowed_bound(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    w: Arr[Fin[nl_cnt_r], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A ragged row sum, in a kernel whose vector size is called ``nl_cnt_r``."""
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * w[0] for j in val.dom[r])


def test_a_shadowed_reflected_bound_still_lowers_as_a_ragged_bound() -> None:
    # The bound ``cnt[r]`` cannot be called ``nl_cnt_r`` here, because a size
    # already is. Lowering has to follow the name the trace actually allocated:
    # recognizing ragged bounds by their spelling alone would declare this one
    # as a size argument nobody passes.
    from loopty.ir.arr import Arr as RuntimeArr

    term = shadowed_bound.trace()
    (name,) = [symbol for symbol, _ in term.reflected]
    assert name != "nl_cnt_r"

    lowering = __import__(
        "loopty.backends.lower", fromlist=["lower_generic"]
    ).lower_generic(term, "c")
    assert name not in lowering.value_args, lowering.value_args
    assert lowering.ragged == {"val": "off_cnt"}

    counts = [2, 0, 3]
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    out = run(
        term,
        cnt=RuntimeArr.from_numpy(np.array(counts, dtype=np.int64)),
        val=RuntimeArr.ragged(counts, values=values),
        w=np.array([3.0, 0.0]),
        y=np.zeros(3),
    )
    assert np.allclose(out["y"], [3.0 * 3.0, 0.0, 3.0 * 12.0])


# }}}


# {{{ a kernel that writes the offsets it reads through


@kernel
def scan_then_row_sums(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    off: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A scan of the counts, then row sums of ``val``, whose flat index is ``off``."""
    for r in cnt.dom:
        off[r + 1] = off[r] + cnt[r]
    for r in y.dom:
        for j in val.dom[r]:
            y[r] = y[r] + val[r, j]


@kernel
def row_sums_then_scan(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    off: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The same two loops the other way round."""
    for r in y.dom:
        for j in val.dom[r]:
            y[r] = y[r] + val[r, j]
    for r in cnt.dom:
        off[r + 1] = off[r] + cnt[r]


@pytest.mark.parametrize(
    "which", [scan_then_row_sums, row_sums_then_scan], ids=lambda k: k.__name__
)
def test_reading_through_offsets_is_ordered_against_writing_them(which) -> None:
    # ``val[r, j]`` is ``val[off[r] + j]`` once lowered, a read of ``off`` that
    # belongs to the layout and not to the body. loopy's single-writer
    # heuristic used to order it after the scan wherever the scan was, so the
    # second kernel read its rows after rewriting their offsets. With every
    # instruction's dependences final the edge has to come from the access
    # collector, which lists that read, or loopy refuses the kernel with
    # VariableAccessNotOrdered; it now follows the body in both kernels.
    from loopty.backends.lower import lower_generic
    from loopty.ir.arr import Arr as RuntimeArr

    term = which.trace()
    lowering = lower_generic(term, "c")
    assert lowering.ragged == {"val": "off"}
    insns = {insn.id: insn for insn in lowering.kernel.default_entrypoint.instructions}
    assert "S0" in insns["S1"].depends_on
    assert "S1" not in insns["S0"].depends_on

    counts = [2, 0, 3, 1]
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    out = run(
        term,
        cnt=RuntimeArr.from_numpy(np.array(counts, dtype=np.int64)),
        off=RuntimeArr.from_numpy(np.array([0, 2, 2, 5, 6], dtype=np.int64)),
        val=RuntimeArr.ragged(counts, values=values),
        y=np.zeros(4),
    )
    assert np.allclose(out["y"], [3.0, 0.0, 12.0, 6.0])
    assert np.array_equal(out["off"], [0, 2, 2, 5, 6])


# }}}


# {{{ a reduction nested in another one


@kernel
def nested_total(a: Arr[Fin[n], Fin[m], Real], s: Arr[Fin[1], Real]):  # noqa: F821
    """A double sum over a dense matrix."""
    s[0] = reduce_sum(reduce_sum(a[i, j] for j in a.dom[i]) for i in a.dom)


@kernel
def lower_total(a: Arr[Fin[n], Fin[n], Real], s: Arr[Fin[1], Real]):  # noqa: F821
    """A double sum over the lower triangle, whose inner bound is the outer binder."""
    s[0] = reduce_sum(reduce_sum(a[i, j] for j in Fin[i + 1]) for i in a.dom)


@kernel
def two_totals(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    s: Arr[Fin[2], Real],
):
    """Two double sums whose inner binders share a name under different outer ones."""
    s[0] = reduce_sum(reduce_sum(a[i, j] for j in a.dom[i]) for i in a.dom)
    s[1] = reduce_sum(reduce_sum(b[k, j] for j in b.dom[k]) for k in b.dom)


def test_a_nested_reduction_still_lowers_and_runs() -> None:
    # The inner domain now names the outer binder and its bound as parameters.
    # The lowering already treats a reduction domain's extra names that way, so
    # the dense and the triangular double sum compute what they did before.
    a = np.arange(12.0).reshape(3, 4)
    out = run(nested_total.trace(), a=a, s=np.zeros(1))
    assert np.allclose(out["s"], [a.sum()])
    t = np.arange(9.0).reshape(3, 3)
    out = run(lower_total.trace(), a=t, s=np.zeros(1))
    assert np.allclose(out["s"], [np.tril(t).sum()])


def test_inner_binders_under_different_outer_binders_get_their_own_inames() -> None:
    # Without the outer binder the two inner domains were the same set, so both
    # inner sums shared the iname ``j`` while nested in ``i`` and in ``k``, and
    # loopy found no loop nest to schedule. With it they differ, and the second
    # is given an iname of its own as any two different reduction domains are.
    a = np.arange(12.0).reshape(3, 4)
    out = run(two_totals.trace(), a=a, b=2.0 * a, s=np.zeros(2))
    assert np.allclose(out["s"], [a.sum(), 2.0 * a.sum()])


@kernel
def two_totals_one_spelling(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    s: Arr[Fin[2], Real],
):
    """Two double sums that bind ``i`` and ``j`` at the same two levels."""
    s[0] = reduce_sum(reduce_sum(a[i, j] for j in a.dom[i]) for i in a.dom)
    s[1] = reduce_sum(reduce_sum(b[i, j] for j in b.dom[i]) for i in b.dom)


@kernel
def sum_then_loop(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    s: Arr[Fin[1], Real],
):
    """A sum over ``j``, then a loop over ``j`` that reads the sum."""
    s[0] = reduce_sum(x[j] for j in x.dom)
    for j in x.dom:
        y[j] = x[j] + s[0]


@kernel
def pair_and_single(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    s: Arr[Fin[1], Real],
):
    """One statement with a sum over ``i, j`` and a sum over ``j`` alone."""
    s[0] = reduce_sum(a[i, j] for i in a.dom for j in a.dom[i]) + reduce_sum(
        b[j] for j in b.dom
    )


def test_two_statements_with_the_same_nested_binders_lower_and_run() -> None:
    # loopy realizes a reduction as a loop inside its instruction, and two
    # instructions that reduce over one iname share that loop. ``s[1]`` is
    # ordered after ``s[0]``, so its sums had to run inside loops that must
    # finish before it starts, and loopy stopped with a CycleError. The second
    # statement's binders get inames of their own, and the inner domain names
    # the renamed outer binder, not the first statement's ``i``.
    from loopty.backends.lower import lower_generic

    a = np.arange(12.0).reshape(3, 4)
    out = run(two_totals_one_spelling.trace(), a=a, b=2.0 * a, s=np.zeros(2))
    assert np.allclose(out["s"], [a.sum(), 2.0 * a.sum()])

    lowering = lower_generic(two_totals_one_spelling.trace(), "c")
    assert lowering.reduction_inames == {
        "S0:0": ("i",),
        "S0:1": ("j",),
        "S1:0": ("i_0",),
        "S1:1": ("j_0",),
    }
    params = {
        tuple(domain.get_var_names(isl.dim_type.set)): set(
            domain.get_var_names(isl.dim_type.param)
        )
        for domain in domains_of(lowering.kernel.default_entrypoint)
    }
    assert "i_0" in params[("j_0",)] and "i" not in params[("j_0",)], params


def test_a_sum_and_a_later_loop_over_the_same_name_lower_and_run() -> None:
    # The same collision between a reduction binder and another statement's
    # loop variable: the loop over ``j`` reads the sum, and the sum's own loop
    # was that loop.
    x = np.arange(4.0)
    out = run(sum_then_loop.trace(), x=x, y=np.zeros(4), s=np.zeros(1))
    assert np.allclose(out["y"], x + x.sum())


def test_a_binder_pair_and_a_single_binder_in_one_statement_lower_and_run() -> None:
    # ``j`` bound as the second of a pair and then alone used to be kept for
    # both, and loopy refused the second domain for redefining ``j``.
    a = np.arange(12.0).reshape(3, 4)
    b = np.arange(4.0)
    out = run(pair_and_single.trace(), a=a, b=b, s=np.zeros(1))
    assert np.allclose(out["s"], [a.sum() + b.sum()])


@kernel
def approx_then_exact(
    a: Arr[Fin[n], Real],  # noqa: F821
    c: Arr[Fin[n], Nat],  # noqa: F821
    s: Arr[Fin[1], Real],
    t: Arr[Fin[1], Nat],
):
    """Two sums over ``j``, the first ``approx`` and the second ``exact``."""
    s[0] = reduce_sum(a[j] for j in a.dom)
    t[0] = reduce_sum(c[j] for j in c.dom)


def test_a_schedule_names_a_renamed_reduction_by_its_own_handle() -> None:
    # The second sum is ``j_0`` in the kernel and ``j[1]`` to a schedule,
    # the second sum over ``j`` of the source, which a step reaches with its
    # own exactness. The integer sum stays exact under reassociation.
    # ``j[0]`` is the floating sum alone, and ``j`` names both.
    from loopty.schedule import Schedule

    first, second = approx_then_exact.j
    schedule = Schedule(approx_then_exact)
    integer = schedule.split(second, 2).tag(second.inner, "l.0")
    assert integer.reassociated == frozenset()
    tagged = schedule.split(first, 2).tag(first.inner, "l.0")
    assert tagged.reassociated == frozenset({"s"})
    with pytest.raises(ValueError) as caught:
        schedule.split(approx_then_exact.j, 2)
    where_first, where_second = first.where, second.where
    assert str(caught.value) == (
        f"split(approx_then_exact.j, 2): approx_then_exact.j names 2 loops, "
        f"approx_then_exact.j[0] at {where_first} and approx_then_exact.j[1] at "
        f"{where_second}; name one"
    )


@kernel
def ragged_row_sums_twice(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """Two ragged row sums over ``j``, in two loops one after the other."""
    for q in val.dom:
        y[q] = reduce_sum(val[q, j] for j in val.dom[q])
    for p in val.dom:
        z[p] = reduce_sum(val[p, j] * val[p, j] for j in val.dom[p])


def test_a_renamed_ragged_reduction_nests_under_its_own_row_loop() -> None:
    # The second sum is ``j_0``, and its row length is computed in the loop
    # over ``p``; its domain has to follow that loop's, as the first one's
    # follows ``q``'s, or loopy fixes the nesting up through a call islpy
    # deprecates.
    from loopty.backends.lower import lower_generic

    counts = [2, 0, 3]
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = run(
        ragged_row_sums_twice.trace(),
        cnt=np.array(counts),
        val=Arr.ragged(counts, values=values),
        y=np.zeros(3),
        z=np.zeros(3),
    )
    assert np.allclose(out["y"], [3.0, 0.0, 12.0])
    assert np.allclose(out["z"], [5.0, 0.0, 50.0])
    names = [
        tuple(domain.get_var_names(isl.dim_type.set))
        for domain in domains_of(
            lower_generic(ragged_row_sums_twice.trace(), "c").kernel.default_entrypoint
        )
    ]
    assert names.index(("j",)) == names.index(("q",)) + 1, names
    assert names.index(("j_0",)) == names.index(("p",)) + 1, names


def test_a_renamed_ragged_reduction_is_still_a_ragged_fiber() -> None:
    # The second row sum is ``j_0`` in the kernel, and its bound is a row length
    # just as the first one's is. A hardware axis on it is the ragged-fiber case
    # under the name the step used; if the renamed sum were looked up under its
    # written name, ``j_0`` would pass for a loop with a known extent.
    from loopty.backends.lower import lower_generic
    from loopty.schedule import Schedule, data_dependent_inames

    term = ragged_row_sums_twice.trace()
    renamed = lower_generic(term, "c").reduction_inames
    assert {"j", "j_0"} <= data_dependent_inames(term, renamed)

    second = ragged_row_sums_twice.j[1]
    schedule = (
        Schedule(ragged_row_sums_twice).split(second, 2).tag(second.inner, "l.0")
    )
    ok, reason = schedule.buildable
    assert not ok
    assert "ragged fiber" in reason
    assert "ragged_row_sums_twice.j[1].inner" in reason


@kernel
def ragged_total(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    s: Arr[Fin[2], Real],
):
    """A double sum whose inner bound is the row length the outer binder selects.

    The second statement reads ``cnt``, which the first one does only through
    the row length it cannot compute; without it the lowering would refuse
    ``cnt`` as a parameter the body never touches.
    """
    s[0] = reduce_sum(reduce_sum(val[q, j] for j in val.dom[q]) for q in val.dom)
    s[1] = reduce_sum(cnt[r] for r in cnt.dom)


@kernel
def ragged_total_by_rows(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    s: Arr[Fin[1], Real],
):
    """The same sum with the outer reduction written as an accumulation loop."""
    for q in val.dom:
        s[0] += reduce_sum(val[q, j] for j in val.dom[q])


@kernel
def ragged_total_by_cells(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    rows: Arr[Fin[n], Real],  # noqa: F821
    s: Arr[Fin[1], Real],
):
    """A ragged double sum with each row's sum kept in a cell indexed by the row."""
    for q in val.dom:
        rows[q] = reduce_sum(val[q, j] for j in val.dom[q])
    s[0] = reduce_sum(rows[p] for p in rows.dom)


def test_a_ragged_bound_over_an_outer_reduction_binder_is_refused_by_name() -> None:
    # The analysis decides this term (``val[q, j]`` is in bounds). The lowering
    # cannot build it: ``cnt[q]`` is computed inside the loop over ``q``, and a
    # reduction binder has no loop another instruction can run in. It used to
    # get as far as the run and fail there with loopy's "value argument
    # 'nl_cnt_q' was not given".
    from loopty.backends.lower import LoweringError

    counts = [2, 0, 3]
    with pytest.raises(LoweringError, match=r"bounded by cnt\[q\].*binder of the"):
        run(
            ragged_total.trace(),
            cnt=np.array(counts),
            val=Arr.ragged(counts, values=[1.0, 2.0, 3.0, 4.0, 5.0]),
            s=np.zeros(2),
        )


def test_the_nestings_the_refusal_suggests_lower_and_run() -> None:
    counts = [2, 0, 3]
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    out = run(
        ragged_total_by_rows.trace(),
        cnt=np.array(counts),
        val=Arr.ragged(counts, values=values),
        s=np.zeros(1),
    )
    assert np.allclose(out["s"], [15.0])
    out = run(
        ragged_total_by_cells.trace(),
        cnt=np.array(counts),
        val=Arr.ragged(counts, values=values),
        rows=np.zeros(3),
        s=np.zeros(1),
    )
    assert np.allclose(out["rows"], [3.0, 0.0, 12.0])
    assert np.allclose(out["s"], [15.0])


def test_a_ragged_domain_follows_the_loop_it_is_nested_in() -> None:
    # loopy reads the nesting of domains off their order. The row-length domain
    # of ``j`` used to come after the domain of the second loop, ``p``, so
    # loopy made it a root and fixed the loop up through a call islpy
    # deprecates, and the run failed on that DeprecationWarning.
    from loopty.backends.lower import lower_generic

    counts = [2, 0, 3]
    out = run(
        ragged_total_by_cells.trace(),
        cnt=np.array(counts),
        val=Arr.ragged(counts, values=[1.0, 2.0, 3.0, 4.0, 5.0]),
        rows=np.zeros(3),
        s=np.zeros(1),
    )
    assert np.allclose(out["s"], [15.0])
    lowered = lower_generic(ragged_total_by_cells.trace(), "c").kernel
    names = [
        tuple(domain.get_var_names(isl.dim_type.set))
        for domain in domains_of(lowered.default_entrypoint)
    ]
    assert names.index(("j",)) == names.index(("q",)) + 1


# }}}


# {{{ statements at two depths of one loop


@kernel
def after_inner(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """A statement inside the loop over ``j``, and one after it, in ``r``'s."""
    for r in y.dom:
        for j in a.dom[r]:
            y[r] = y[r] + a[r, j]
        z[r] = 1.0


@kernel
def before_inner(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """The same two statements the other way round."""
    for r in y.dom:
        z[r] = 1.0
        for j in a.dom[r]:
            y[r] = y[r] + a[r, j]


@kernel
def guarded_inner(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """The statement inside the inner loop skips the first row; the other not."""
    for r in y.dom:
        for j in a.dom[r]:
            if r > 0:
                y[r] = y[r] + a[r, j]
        z[r] = 1.0


@kernel
def side_by_side(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    b: Arr[Fin[n], Fin[p], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """Two inner loops of different extents in one outer loop, nothing between."""
    for r in y.dom:
        for j in a.dom[r]:
            y[r] = y[r] + a[r, j]
        for k in b.dom[r]:
            z[r] = z[r] + b[r, k]


@kernel
def three_depths(
    a: Arr[Fin[n], Fin[m], Fin[p], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    """A statement at each depth of a triple nest."""
    for r in y.dom:
        y[r] = 0.0
        for j in z.dom[r]:
            z[r, j] = 0.0
            for k in a.dom[r, j]:
                z[r, j] = z[r, j] + a[r, j, k]
            y[r] = y[r] + z[r, j]


@kernel
def rows_and_lengths(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    c: Arr[Fin[n], Nat],  # noqa: F821
):
    """A ragged and a dense inner loop in one row loop, and the row's length."""
    for r in y.dom:
        for j in val.dom[r]:
            y[r] = y[r] + val[r, j]
        for k in a.dom[r]:
            z[r] = z[r] + a[r, k]
        c[r] = cnt[r]


def native(fn, **arguments):
    """The body's own run, on copies, as runtime arrays; the outputs as numpy."""
    copies = {
        name: Arr.from_numpy(np.array(value))
        if isinstance(value, np.ndarray)
        else value
        for name, value in arguments.items()
    }
    fn(**copies)
    return {
        name: value.numpy() if isinstance(value, Arr) else value
        for name, value in copies.items()
    }


def test_statements_at_two_depths_of_one_loop_lower_and_run() -> None:
    # loopy defined ``r`` twice, once in the domain of the statement inside the
    # loop over ``j`` and once in the other's, and refused the second with a
    # bare RuntimeError that the executor and ``Schedule`` passed on.
    a = np.arange(12.0).reshape(3, 4)
    for fn in (after_inner, before_inner):
        arguments = {"a": a, "y": np.zeros(3), "z": np.zeros(3)}
        want = native(fn, **arguments)
        out = run(fn.trace(), **arguments)
        assert np.allclose(out["y"], a.sum(axis=1)), fn.__name__
        assert np.array_equal(out["z"], np.ones(3)), fn.__name__
        assert np.allclose(out["y"], want["y"]), fn.__name__


def test_a_guard_inside_the_inner_loop_narrows_only_its_statement() -> None:
    # The outer stretch of the guarded statement is ``1 <= r < n``, the other
    # statement's is ``0 <= r < n``, and the loop runs over the second with the
    # first put back as a predicate on the guarded statement alone.
    a = np.arange(12.0).reshape(3, 4)
    arguments = {"a": a, "y": np.zeros(3), "z": np.zeros(3)}
    want = native(guarded_inner, **arguments)
    out = run(guarded_inner.trace(), **arguments)
    assert np.allclose(out["y"], [0.0, *a.sum(axis=1)[1:]])
    assert np.array_equal(out["z"], np.ones(3))
    assert np.allclose(out["y"], want["y"])


def test_statements_at_two_depths_agree_with_the_body_under_a_schedule() -> None:
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import Schedule

    square = Arr.from_numpy(np.arange(12.0).reshape(3, 4))
    for fn in (after_inner, before_inner):
        arrays = {"a": square, "y": Arr.zeros(3), "z": Arr.zeros(3)}
        schedule = Schedule(fn).split(fn.r, 2)
        fact = LoopyExecutor().differential(fn, schedule, arrays)
        assert fact.status.value == "tested", (fn.__name__, fact.provenance)


def test_the_inner_loop_is_its_own_domain_nested_in_the_outer_one() -> None:
    from loopty.backends.lower import lower_generic

    domains = domains_of(
        lower_generic(after_inner.trace(), "c").kernel.default_entrypoint
    )
    shapes = {
        tuple(domain.get_var_names(isl.dim_type.set)): set(
            domain.get_var_names(isl.dim_type.param)
        )
        for domain in domains
    }
    assert set(shapes) == {("r",), ("j",)}
    assert "r" in shapes[("j",)]
    # The loop over ``r`` is the rows: its domain keeps nothing of ``j``'s,
    # ``m >= 1`` included.
    (outer,) = [
        domain
        for domain in domains
        if domain.get_var_names(isl.dim_type.set) == ["r"]
    ]
    outer = outer.to_set() if isinstance(outer, isl.BasicSet) else outer
    rows = isl.Set("[n] -> { [r] : 0 <= r < n }").align_params(outer.get_space())
    assert outer.align_params(rows.get_space()).is_equal(rows), outer


def test_two_inner_loops_of_different_extents_lower_and_run() -> None:
    # Projected out of their statements' domains, the two loops over ``r`` were
    # ``m >= 1`` and ``p >= 1`` apart, a union loopy cannot take as one loop.
    a = np.arange(12.0).reshape(3, 4)
    b = np.arange(6.0).reshape(3, 2)
    out = run(side_by_side.trace(), a=a, b=b, y=np.zeros(3), z=np.zeros(3))
    assert np.allclose(out["y"], a.sum(axis=1))
    assert np.allclose(out["z"], b.sum(axis=1))


def test_a_statement_at_every_depth_of_a_triple_nest_lowers_and_runs() -> None:
    a = np.arange(3.0 * 4 * 2).reshape(3, 4, 2)
    arguments = {"a": a, "y": np.full(3, 7.0), "z": np.full((3, 4), 7.0)}
    want = native(three_depths, **arguments)
    out = run(three_depths.trace(), **arguments)
    assert np.allclose(out["z"], a.sum(axis=2))
    assert np.allclose(out["y"], a.sum(axis=(1, 2)))
    assert np.allclose(out["z"], want["z"])
    assert np.allclose(out["y"], want["y"])


def test_a_ragged_and_a_dense_inner_loop_share_their_row_loop() -> None:
    counts = [2, 0, 3]
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    a = np.arange(6.0).reshape(3, 2)
    out = run(
        rows_and_lengths.trace(),
        cnt=np.array(counts),
        val=Arr.ragged(counts, values=values),
        a=a,
        y=np.zeros(3),
        z=np.zeros(3),
        c=np.zeros(3, dtype=np.int64),
    )
    assert np.allclose(out["y"], [3.0, 0.0, 12.0])
    assert np.allclose(out["z"], a.sum(axis=1))
    assert list(out["c"]) == counts


@kernel
def total_after_inner(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """A statement after the inner loop that reads what the loop accumulates."""
    for r in y.dom:
        for j in a.dom[r]:
            y[r] = y[r] + a[r, j]
        z[r] = z[r] + y[r]


@kernel
def copy_before_inner(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """A statement before the inner loop that reads what the loop then updates."""
    for r in y.dom:
        z[r] = y[r]
        for j in a.dom[r]:
            y[r] = y[r] + a[r, j]


@kernel
def total_in_a_later_loop(
    a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """The same total, read by a loop of its own after the nest."""
    for r in y.dom:
        for j in a.dom[r]:
            y[r] = y[r] + a[r, j]
    for q in z.dom:
        z[q] = z[q] + y[q]


@kernel
def total_after_ragged(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    """A statement after a ragged inner loop that reads what the loop sums."""
    for r in y.dom:
        for j in val.dom[r]:
            y[r] = y[r] + val[r, j]
        z[r] = z[r] + y[r]


def test_a_statement_that_reads_the_inner_loop_stays_outside_it() -> None:
    # loopy adds to an instruction whose loops are not final the loops of the
    # instructions that write what it reads, less those the writer's subscripts
    # name: the statement reading ``y[r]`` went into the loop over ``j``. It ran
    # once per ``j``, which gave ``z`` the sum of the partial sums, and the
    # copy before the loop saw ``y[r]`` after all but the last update.
    a = np.arange(12.0).reshape(3, 4)
    totals = 1.0 + a.sum(axis=1)
    for fn, z in (
        (total_after_inner, 10.0 + totals),
        (copy_before_inner, np.ones(3)),
    ):
        arguments = {"a": a, "y": np.ones(3), "z": np.full(3, 10.0)}
        want = native(fn, **arguments)
        out = run(fn.trace(), **arguments)
        assert np.allclose(out["y"], totals), fn.__name__
        assert np.allclose(out["z"], z), (fn.__name__, out["z"])
        assert np.allclose(out["z"], want["z"]), fn.__name__


def test_a_loop_that_reads_an_earlier_nest_stays_out_of_its_inner_loop() -> None:
    # The same inference, on shapes that lowered before statements at two
    # depths did: a later loop of its own, and a ragged inner loop.
    a = np.arange(12.0).reshape(3, 4)
    arguments = {"a": a, "y": np.ones(3), "z": np.full(3, 10.0)}
    out = run(total_in_a_later_loop.trace(), **arguments)
    assert np.allclose(out["z"], 11.0 + a.sum(axis=1))

    counts = [2, 0, 3]
    out = run(
        total_after_ragged.trace(),
        cnt=np.array(counts),
        val=Arr.ragged(counts, values=[1.0, 2.0, 3.0, 4.0, 5.0]),
        y=np.ones(3),
        z=np.full(3, 10.0),
    )
    assert np.allclose(out["z"], [14.0, 11.0, 23.0])


@kernel
def fiber_then_other_in_a_loop_of_the_row(
    x: Arr[Fin[m], Real],  # noqa: F821
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    """A ragged fiber in a dense loop of its row, beside a statement of that loop."""
    for r in y.dom:
        for i in x.dom:
            for j in val.dom[r]:
                y[r] = y[r] + x[i] * val[r, j]
            z[r, i] = 1.0


def fiber_arguments() -> dict:
    counts = [2, 0, 3]
    return {
        "x": np.array([1.0, 10.0]),
        "cnt": np.array(counts),
        "val": Arr.ragged(counts, values=[1.0, 2.0, 3.0, 4.0, 5.0]),
        "y": np.zeros(3),
        "z": np.zeros((3, 2)),
    }


def test_a_fiber_beside_a_statement_in_a_loop_of_its_row_lowers_and_runs() -> None:
    # The statement inside the fiber was cut after its row, where the row's
    # length is assigned, and the one beside the fiber was not, so ``r`` came
    # out in ``{ [r] }`` and in ``{ [r, i] }``, and lowering refused the kernel
    # for using ``r`` for two loops, which it does not (#53).
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import Schedule

    fn = fiber_then_other_in_a_loop_of_the_row
    want = native(fn, **fiber_arguments())
    out = run(fn.trace(), **fiber_arguments())
    assert np.allclose(out["y"], [33.0, 0.0, 132.0])
    assert np.array_equal(out["z"], np.ones((3, 2)))
    assert np.allclose(out["y"], want["y"])

    arrays = {
        name: value if isinstance(value, Arr) else Arr.from_numpy(value)
        for name, value in fiber_arguments().items()
    }
    fact = LoopyExecutor().differential(fn, Schedule(fn), arrays)
    assert fact.status.value == "tested", fact.provenance


def test_every_statement_sharing_a_cut_loop_is_cut_alike() -> None:
    from loopty.backends.lower import lower_generic

    domains = domains_of(
        lower_generic(
            fiber_then_other_in_a_loop_of_the_row.trace(), "c"
        ).kernel.default_entrypoint
    )
    shapes = {
        tuple(domain.get_var_names(isl.dim_type.set)): set(
            domain.get_var_names(isl.dim_type.param)
        )
        for domain in domains
    }
    assert set(shapes) == {("r",), ("i",), ("j",)}
    assert "r" in shapes[("i",)]
    assert {"r", "i"} <= shapes[("j",)]


def test_a_loop_the_lowering_cannot_define_once_is_not_blamed_on_its_name(
    monkeypatch,
) -> None:
    # Were a nest ever cut unalike again, the refusal says so, rather than
    # asking for a rename that does not exist: every statement that has ``r``
    # has the same loops around it, so ``r`` is one loop.
    from loopty.backends import lower

    monkeypatch.setattr(
        lower,
        "_depth_cuts",
        lambda term, bounds=None: {stmt.id: frozenset() for stmt in term.stmts},
    )
    with pytest.raises(lower.LoweringError) as caught:
        lower.lower_generic(fiber_then_other_in_a_loop_of_the_row.trace(), "c")
    message = str(caught.value)
    assert "the loop r, which S0, S1 share, came out of the lowering in two" in message
    assert "a limit of loopty's lowering" in message
    assert "name of its own" not in message


def test_one_name_for_two_different_loops_is_refused_by_name() -> None:
    # A term built by hand can use ``j`` inside ``r`` in one statement and on
    # its own in another, which no cut can make one loop. loopy refused it with
    # a RuntimeError about a generated domain.
    import dataclasses

    import pymbolic.primitives as prim

    from loopty.backends.lower import LoweringError, lower_generic
    from loopty.ir.term import Access

    term = after_inner.trace()
    inner, after = term.stmts
    alone = dataclasses.replace(
        after,
        inames=("j",),
        domain=isl.Set("[m] -> { [j] : 0 <= j < m }"),
        loop_domain=None,
        assignee=Access("z", (prim.Variable("j"),)),
    )
    reused = dataclasses.replace(term, stmts=(inner, alone))
    with pytest.raises(LoweringError, match="loop variable j for two different"):
        lower_generic(reused, "c")


# }}}


# {{{ a bound affine in an outer binder, and hardware axes on nested reductions


@kernel
def lower_total8(a: Arr[Fin[8], Fin[8], Real], s: Arr[Fin[1], Real]):
    """The lower-triangle double sum at a size known when the code is generated."""
    s[0] = reduce_sum(reduce_sum(a[i, j] for j in Fin[i + 1]) for i in a.dom)


def test_an_inner_bound_affine_in_the_outer_binder_is_not_a_ragged_fiber() -> None:
    # ``j < i + 1`` names ``i`` as a parameter of the inner domain, and every
    # parameter that was not a size used to count as data.
    from loopty.schedule import Schedule, data_dependent_inames

    assert data_dependent_inames(lower_total.trace()) == frozenset()
    schedule = (
        Schedule(lower_total).split(lower_total.j, 2).tag(lower_total.j.inner, "l.0")
    )
    ok, reason = schedule.buildable
    assert not ok
    assert "ragged fiber" not in reason
    assert "nested in the reduction over lower_total.i" in reason
    assert "lower_total.j.inner" in reason


def test_a_ragged_fiber_inside_a_statement_loop_is_still_one() -> None:
    from loopty.schedule import data_dependent_inames

    assert data_dependent_inames(rows_and_lengths.trace()) == frozenset({"j"})


@kernel
def ragged_inside_a_sum(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    b: Arr[Fin[p], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A ragged sum nested in a dense one, and the other way round."""
    for r in y.dom:
        y[r] = reduce_sum(
            reduce_sum(val[r, j] * b[k] for j in val.dom[r]) for k in b.dom
        ) + reduce_sum(
            reduce_sum(val[r, i] * b[q] for q in b.dom) for i in val.dom[r]
        )


def test_a_ragged_fiber_nested_in_another_sum_is_still_one() -> None:
    # The enclosing binder is no longer data; the row length beside it still
    # is, and the ragged reason comes first.
    from loopty.schedule import Schedule, data_dependent_inames

    assert data_dependent_inames(ragged_inside_a_sum.trace()) == frozenset(
        {"j", "i"}
    )
    ok, reason = (
        Schedule(ragged_inside_a_sum).tag(ragged_inside_a_sum.j, "l.0").buildable
    )
    assert not ok
    assert "ragged fiber" in reason


def test_the_nested_axis_loopty_refuses_is_one_loopy_cannot_build(plain_opencl):
    # Measured, not guessed: loopy's plain OpenCL target stands in for the
    # pyopencl one (see the fixture in conftest.py).
    import warnings

    from loopty.schedule import Schedule

    lp = plain_opencl
    outer = Schedule(lower_total8, target="opencl").tag(lower_total8.i, "l.0")
    assert outer.buildable == (True, "")
    with warnings.catch_warnings(), declining():
        # Every work item stores the finished sum into ``s[0]``, the same
        # value, and loopy says so the first time it generates the code.
        warnings.simplefilter("ignore", lp.diagnostic.WriteRaceConditionWarning)
        code = lp.generate_code_v2(outer.kernel).device_code()
    assert "get_local_id" in code

    inner = Schedule(lower_total8, target="opencl").tag(lower_total8.j, "l.0")
    ok, reason = inner.buildable
    assert not ok
    assert "nested in the reduction over lower_total8.i" in reason
    with (
        pytest.raises(Exception, match="does not use all local hw axes"),
        declining(),
    ):
        lp.generate_code_v2(inner.kernel)


# }}}


# {{{ the other limits loopy has on reductions (#35)


@kernel
def total8(a: Arr[Fin[8], Real], s: Arr[Fin[1], Real]):
    """A sum over a size known when the code is generated."""
    s[0] = reduce_sum(a[i] for i in a.dom)


@kernel
def triangle_rows(a: Arr[Fin[n], Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """Each row summed up to the diagonal: the extent of j is at most n."""
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in Fin[i + 1])


@kernel
def triangle_rows8(a: Arr[Fin[8], Fin[8], Real], y: Arr[Fin[8], Real]):
    """The same at a size known when the code is generated."""
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in Fin[i + 1])


@kernel
def rows_of_eight(a: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """Rows of a fixed length, and any number of them."""
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in a.dom[i])


def generated(lp, schedule) -> str:
    """The device code loopy generates for ``schedule``."""
    import warnings

    with warnings.catch_warnings(), declining():
        # A work item per cell of a sum stores one finished value, and an
        # unrolled loop sends loopy to its older scheduler; both say so.
        warnings.simplefilter("ignore", lp.diagnostic.LoopyWarning)
        return lp.generate_code_v2(schedule.kernel).device_code()


@pytest.mark.parametrize("tag", ["g.0", "ilp.seq", "vec"])
def test_a_reduction_on_a_concurrent_axis_that_is_not_local_is_refused(
    plain_opencl, tag
) -> None:
    from loopty.schedule import Schedule

    lp = plain_opencl
    schedule = Schedule(total8, target="opencl").tag(total8.i, tag)
    ok, reason = schedule.buildable
    assert not ok
    assert f"runs over total8.i on {tag!r}" in reason
    assert "on a local axis (l.*)" in reason
    with pytest.raises(Exception, match="only form of parallelism supported"):
        generated(lp, schedule)


def test_a_reduction_across_two_local_axes_is_refused(plain_opencl) -> None:
    from loopty.schedule import Schedule

    lp = plain_opencl
    schedule = (
        Schedule(total8, target="opencl")
        .split(total8.i, 2)
        .tag({total8.i.inner: "l.0", total8.i.outer: "l.1"})
    )
    ok, reason = schedule.buildable
    assert not ok
    assert "runs over total8.i.inner, total8.i.outer on 2 local axes" in reason
    with pytest.raises(Exception, match="more than one parallel iname"):
        generated(lp, schedule)


def test_an_unrolled_reduction_loop_is_a_sequence_as_loopy_reads_it(
    plain_opencl,
) -> None:
    # loopy unrolls an ``ilp`` loop and, when it realizes a reduction, counts
    # it as a sequence. Beside a local axis that is a reduction partly in
    # parallel, which loopy refuses and the check used to pass. Beside an
    # untagged loop it passes that stage, and loopy then privatizes the
    # accumulator along it and refuses the instruction that initializes it,
    # under some string hash seeds and not others; it is refused for that.
    # ``unr`` unrolls the sum in order and builds.
    from loopty.schedule import Schedule

    lp = plain_opencl
    split = Schedule(total8, target="opencl").split(total8.i, 2)
    mixed = split.tag({total8.i.inner: "l.0", total8.i.outer: "ilp"})
    ok, reason = mixed.buildable
    assert not ok
    assert (
        "over total8.i.inner in parallel and total8.i.outer in sequence "
        "(loopy unrolls total8.i.outer"
    ) in reason
    with pytest.raises(Exception, match="both parallel and sequential"):
        generated(lp, mixed)

    for privatized in (
        split.tag(total8.i.inner, "ilp"),
        Schedule(total8).tag(total8.i, "ilp"),
    ):
        ok, reason = privatized.buildable
        assert not ok
        assert "on an ilp axis" in reason and "Tag it unr instead" in reason

    unrolled = split.tag(total8.i.inner, "unr")
    assert unrolled.buildable == (True, "")
    assert generated(lp, unrolled)


def test_a_local_reduction_needs_a_numeric_maximum_of_its_extent(plain_opencl):
    from loopty.schedule import Schedule

    lp = plain_opencl
    symbolic = Schedule(triangle_rows, target="opencl").tag(triangle_rows.j, "l.0")
    ok, reason = symbolic.buildable
    assert not ok
    assert "runs over triangle_rows.j on a local axis" in reason
    assert "the extent of triangle_rows.j is at most n" in reason
    with pytest.raises(Exception, match="a numeric maximum was not found"):
        generated(lp, symbolic)

    fixed = Schedule(triangle_rows8, target="opencl").tag(triangle_rows8.j, "l.0")
    assert fixed.buildable == (True, "")
    assert "get_local_id" in generated(lp, fixed)


def test_a_local_loop_around_a_local_reduction_needs_one_too(plain_opencl):
    # loopy sizes the reduction's array in local memory by every local axis
    # the statement runs on, and n is not a number.
    from loopty.schedule import Schedule

    lp = plain_opencl
    around = Schedule(rows_of_eight, target="opencl").tag(
        {rows_of_eight.i: "l.1", rows_of_eight.j: "l.0"}
    )
    ok, reason = around.buildable
    assert not ok
    assert "inside the loop rows_of_eight.i, which is on a local axis too" in reason
    assert "the extent of rows_of_eight.i is at most n" in reason
    with pytest.raises(Exception, match="a numeric maximum was not found"):
        generated(lp, around)

    grouped = Schedule(rows_of_eight, target="opencl").tag(
        {rows_of_eight.i: "g.0", rows_of_eight.j: "l.0"}
    )
    assert grouped.buildable == (True, "")
    assert "get_group_id" in generated(lp, grouped)


# }}}


# {{{ one Reduction object in two statements


@kernel
def two_sums_of_one_array(
    x: Arr[Fin[n], Real],  # noqa: F821
    s: Arr[Fin[2], Real],
):
    """The same sum twice, which the tracer records as two Reduction objects."""
    s[0] = reduce_sum(x[j] for j in x.dom)
    s[1] = reduce_sum(x[j] for j in x.dom)


def test_a_reduction_object_two_statements_share_is_planned_in_each() -> None:
    # The tracer builds a Reduction per statement; a term built by hand may
    # share one. The plan was keyed by the object alone, so the second
    # statement's overwrote the first's, both reduced over one iname, and loopy
    # stopped with a CycleError.
    import dataclasses

    from loopty.backends.lower import lower_generic

    term = two_sums_of_one_array.trace()
    first, second = term.stmts
    shared = dataclasses.replace(
        term, stmts=(first, dataclasses.replace(second, expr=first.expr))
    )
    assert lower_generic(shared, "c").reduction_inames == {
        "S0:0": ("j",),
        "S1:0": ("j_0",),
    }
    out = run(shared, x=np.arange(4.0), s=np.zeros(2))
    assert np.allclose(out["s"], [6.0, 6.0])


# }}}


# {{{ a sum's domain names the loops its bounds read, and no others (#264)


@kernel
def along_rows(
    F: Arr[Fin[nq], Fin[n], Fin[n], Real],  # noqa: F821
    v: Arr[Fin[nq], Fin[ne], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[nq], Fin[ne], Fin[n], Real],  # noqa: F821
):
    """Each field's own matrix applied to each element's row, as along_s is."""
    for q in y.dom:
        for e in y.dom[q]:
            for j in y.dom[q, e]:
                y[q, e, j] = reduce_sum(F[q, j, b] * v[q, e, b] for b in F.dom[q, j])


def _domain_of(term, iname: str) -> isl.Set:
    """The loopy domain that defines ``iname`` in the lowered ``term``."""
    from loopty.backends.lower import lower_generic

    for domain in domains_of(lower_generic(term, "c").kernel.default_entrypoint):
        if iname in domain.get_var_names(isl.dim_type.set):
            return domain
    raise AssertionError(f"no domain defines {iname}")


def test_a_sum_over_a_box_names_no_loop_of_its_statement() -> None:
    # The bound of b is n, whatever q and j are, so b's domain is a box of its
    # own, as plain loopy writes it, and not one nested in q, e and j.
    params = set(_domain_of(along_rows.trace(), "b").get_var_names(isl.dim_type.param))
    assert not params & {"q", "e", "j"}, params


def test_a_sum_whose_bound_reads_a_loop_stays_nested_in_it() -> None:
    # The bound of j is i + 1: its domain names i, and loopy opens the loop
    # over j inside the one over i.
    domain = _domain_of(triangle_rows.trace(), "j")
    assert "i" in domain.get_var_names(isl.dim_type.param)
    t = np.arange(16.0).reshape(4, 4)
    out = run(triangle_rows.trace(), a=t, y=np.zeros(4))
    assert np.allclose(out["y"], np.tril(t).sum(axis=1))


def test_an_ilp_split_runs_its_lanes_in_one_loop_of_the_sum() -> None:
    # The fields three at a time: each lane has an accumulator of its own, and
    # the three are updated in one loop over b, which is the instruction-level
    # parallelism the tag asks for. With b's domain nested in q, loopy opened
    # a loop over b per lane and ran the lanes one after another.
    from loopty.backends.executor import emit_code
    from loopty.schedule import Schedule

    schedule = (
        Schedule(along_rows).split(along_rows.q, 3).tag(along_rows.q.inner, "ilp")
    )
    assert {fact.status.value for fact in schedule.facts()} == {"decided"}
    code = emit_code(schedule)
    assert code.count("for (int64_t b = ") == 1, code
    rng = np.random.default_rng(0)
    for nq in (3, 5):  # a multiple of the split, and not
        F = rng.standard_normal((nq, 4, 4))
        v = rng.standard_normal((nq, 2, 4))
        out = run(schedule, F=F, v=v, y=np.zeros((nq, 2, 4)))
        assert np.allclose(out["y"], np.einsum("qjb,qeb->qej", F, v)), nq


@kernel
def added_up(m: Nat, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """Each cell added up m times: a sum bounded by a scalar."""
    for i in y.dom:
        y[i] = reduce_sum(x[i] for j in Fin[m])


@kernel
def first_rows(x: Arr[Fin[n], Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """The first three rows summed, under a guard on the row."""
    for i in y.dom:
        if i < 3:
            y[i] = reduce_sum(x[i, j] for j in x.dom[i])


def test_a_sum_bounded_by_a_scalar_or_under_a_guard_names_no_loop() -> None:
    # A scalar is fixed for the call, as a size is; the guard's i < 3 is the
    # statement's own domain, which the sum's update runs within. So both
    # sums' loops hold every lane of an ilp split.
    from loopty.backends.executor import emit_code
    from loopty.schedule import Schedule

    for each in (added_up, first_rows):
        params = set(_domain_of(each.trace(), "j").get_var_names(isl.dim_type.param))
        assert "i" not in params, (each, params)
    x = np.arange(25.0).reshape(5, 5)
    schedule = (
        Schedule(first_rows).split(first_rows.i, 2).tag(first_rows.i.inner, "ilp")
    )
    assert emit_code(schedule).count("for (int64_t j = ") == 1
    out = run(schedule, x=x, y=np.zeros(5))
    assert np.allclose(out["y"], np.where(np.arange(5) < 3, x.sum(axis=1), 0.0))
    schedule = Schedule(added_up).split(added_up.i, 2).tag(added_up.i.inner, "ilp")
    assert emit_code(schedule).count("for (int64_t j = ") == 1
    out = run(schedule, m=3, x=np.arange(5.0), y=np.zeros(5))
    assert np.allclose(out["y"], 3.0 * np.arange(5.0))


@kernel
def never_summed(x: Arr[Fin[n], Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A sum on a branch that holds nowhere, and a copy on the one that holds."""
    for i in y.dom:
        if i < 0:
            y[i] = reduce_sum(x[i, j] for j in x.dom[i])
        else:
            y[i] = x[i, i]


def test_a_branch_that_holds_nowhere_records_nothing() -> None:
    # isl shows i < 0 empty in a loop over Fin[n]: the run stops there, and
    # the sum is in no statement, while the else holds wherever the loop
    # runs and is recorded with no guard.
    term = never_summed.trace()
    (stmt,) = term.stmts
    assert stmt.guard is None
    x = np.arange(16.0).reshape(4, 4)
    out = run(term, x=x, y=np.ones(4))
    assert np.array_equal(out["y"], np.diag(x))


def test_an_ilp_split_around_a_triangle_runs_each_lane_in_turn() -> None:
    # Here the bound of j reads the lane's row, so each lane has its own loop
    # over j, and the result is the same.
    from loopty.schedule import Schedule

    schedule = (
        Schedule(triangle_rows)
        .split(triangle_rows.i, 2)
        .tag(triangle_rows.i.inner, "ilp")
    )
    t = np.arange(25.0).reshape(5, 5)
    out = run(schedule, a=t, y=np.zeros(5))
    assert np.allclose(out["y"], np.tril(t).sum(axis=1))


# }}}


# {{{ names the generated code cannot use


@kernel
def long_extent(x: Arr[Fin[long], Real]):  # noqa: F821
    """A size spelled like a C type: loopy declares it ``int32_t const long``."""
    for i in x.dom:
        x[i] = 1.0


@kernel
def double_counter(x: Arr[Fin[n], Real]):  # noqa: F821
    """A loop variable spelled like a C type: ``for (int64_t double = 0; ...)``."""
    for double in x.dom:
        x[double] = 1.0


@kernel
def int_binder(
    x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A reduction variable spelled like a C type."""
    for r in y.dom:
        y[r] = reduce_sum(x[r, int] for int in x.dom[r])


@kernel
def keyword_parameter(long: Arr[Fin[n], Real]):  # noqa: F821
    """A parameter spelled like a C type, which was refused already."""
    for i in long.dom:
        long[i] = 1.0


def test_a_size_spelled_like_a_keyword_is_refused() -> None:
    # Only parameters used to be checked, so this reached the C compiler and
    # failed there, about generated code the user never wrote.
    from loopty.backends.lower import LoweringError, lower_generic

    with pytest.raises(LoweringError, match=r"sizes long\b"):
        lower_generic(long_extent.trace(), "c")


def test_a_loop_or_reduction_variable_spelled_like_a_keyword_is_refused() -> None:
    from loopty.backends.lower import LoweringError, lower_generic

    with pytest.raises(LoweringError, match=r"loop variables double\b"):
        lower_generic(double_counter.trace(), "c")
    with pytest.raises(LoweringError, match=r"reduction variables int\b"):
        lower_generic(int_binder.trace(), "c")


def test_a_parameter_spelled_like_a_keyword_is_still_refused() -> None:
    from loopty.backends.lower import LoweringError, lower_generic

    with pytest.raises(LoweringError, match=r"parameters long\b"):
        lower_generic(keyword_parameter.trace(), "c")


@kernel
def underscored_names(x: Arr[Fin[_Complex], Real]):  # noqa: F821
    """A size and a loop variable spelled like C's own underscored keywords."""
    for _Bool in x.dom:
        x[_Bool] = 1.0


@kernel
def double_underscored(x: Arr[Fin[n], Real]):  # noqa: F821
    """A loop variable spelled like an OpenCL C qualifier."""
    for __global in x.dom:
        x[__global] = 1.0


def test_names_c_reserves_by_their_spelling_are_refused() -> None:
    # C reserves every name that starts with an underscore and a capital letter
    # or with two underscores, which is where ``_Bool``, ``_Complex`` and
    # ``_Generic`` live, and OpenCL C's ``__global``. Only the unprefixed
    # spellings were listed, so these passed the check and failed in the
    # compiler.
    from loopty.backends.lower import LoweringError, is_reserved, lower_generic

    refused = r"sizes _Complex\b.*loop variables _Bool\b"
    with pytest.raises(LoweringError, match=refused):
        lower_generic(underscored_names.trace(), "c")
    with pytest.raises(LoweringError, match=r"loop variables __global\b"):
        lower_generic(double_underscored.trace(), "c")
    for name in ("_Generic", "_Static_assert", "_Thread_local", "__kernel", "__x"):
        assert is_reserved(name)
    for name in ("_", "_x", "_x1", "x_", "Bool", "generic_"):
        assert not is_reserved(name)


def test_a_kernel_named_like_an_underscored_keyword_is_renamed_with_a_prefix() -> None:
    from loopty.backends.lower import _kernel_name

    # A suffix leaves ``_Generic_knl`` in the reserved space; a prefix does not.
    assert _kernel_name("_Generic", []) == "k_Generic"
    assert _kernel_name("double", []) == "double_knl"
    assert _kernel_name("axpy", []) == "axpy"


# }}}


# {{{ dense buffer extents


def test_buffers_supply_strides_for_sizes_that_only_shapes_name():
    from loopty.backends.executor import LoopyExecutor

    @kernel
    def first_column(A: Arr[Fin[m], Fin[n], Real], y: Arr[Fin[m], Real]):  # noqa: F821
        for i in y.dom:
            y[i] = A[i, 0]

    @kernel
    def assembled(
        cell: Arr[Fin[nc], Fin[3], Fin[nv]],  # noqa: F821
        M: Arr[Fin[nc], Fin[3], Fin[3], Real],  # noqa: F821
        A: Arr[Fin[nv], Fin[nv], Real],  # noqa: F821
    ):
        for c in M.dom:
            for j in Fin[3]:
                for k in Fin[3]:
                    A[cell[c, j], cell[c, k]] += M[c, j, k]

    data = np.arange(12.0).reshape(3, 4)
    executor = LoopyExecutor()
    out = executor.run(first_column, A=data, y=np.zeros(3))
    np.testing.assert_array_equal(out["y"], data[:, 0])
    cells = np.array([[0, 2, 3], [3, 2, 1]], dtype=np.int32)
    values = np.arange(18.0).reshape(2, 3, 3)
    expected = np.zeros((4, 4))
    for row, local in zip(cells, values, strict=True):
        expected[np.ix_(row, row)] += local
    out = executor.run(assembled, cell=cells, M=values, A=np.zeros_like(expected))
    np.testing.assert_array_equal(out["A"], expected)


def test_an_affine_index_into_a_product_extent_builds_for_both_targets():
    from loopty.backends.executor import LoopyExecutor, emit_code

    @kernel
    def inside(
        x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n * m], Real]  # noqa: F821
    ):
        for a in x.dom:
            for b in x.dom[a]:
                y[a] = x[a, b]

    data = np.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(
        LoopyExecutor().run(inside, x=data, y=np.zeros(6))["y"], [2, 5, 0, 0, 0, 0]
    )
    assert "y[a]" in emit_code(inside, "opencl")


# }}}


# {{{ sorts that are free names


@kernel
def scaled_by_float(
    a: float,
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``a: float`` under postponed annotations: lanky gives ``Var("float")``."""
    for i in y.dom:
        y[i] = a * x[i]


@kernel
def int_elements(c: Arr[Fin[n], int], y: Arr[Fin[n], Real]):  # noqa: F821
    """An element sort spelled with the builtin ``int``."""
    for i in y.dom:
        y[i] = 2.0 * c[i]


def test_a_sort_that_is_a_free_name_is_refused_with_the_sort_to_write() -> None:
    # The sort used to reach the lowering as ``Var("float")``: no numpy dtype,
    # not an integral sort, and read as an ``exact`` index type by the ledger.
    from loopty.backends.lower import LoweringError, lower_generic
    from loopty.ir.trace import TraceError

    with pytest.raises(TraceError, match=r"a: float.*write Real.*np\.float64"):
        scaled_by_float.trace()
    with pytest.raises(TraceError, match=r"the elements of c as int.*write Nat"):
        int_elements.trace()
    # ``lanky check`` reports the refusal as the kernel's one fact.
    (fact,) = scaled_by_float.facts()
    assert fact.status.value == "refuted"
    assert "write Real" in fact.provenance["error"]
    # A hand-built term with such a sort is refused by the lowering, by name.
    from lanky.terms import Var

    from loopty.ir.term import Term

    term = Term(
        name="bad", params=(("a", Var("float")),), sizes=(), stmts=(), post=None
    )
    with pytest.raises(LoweringError, match=r"a: float.*free name"):
        lower_generic(term, "c")
    # The native run needs no sort, and still runs.
    y = np.zeros(3)
    scaled_by_float(2.0, np.array([1.0, 2.0, 3.0]), y)
    assert np.array_equal(y, [2.0, 4.0, 6.0])


def test_an_attribute_error_in_the_body_is_reported_without_tracing_again():
    @kernel
    def broken(x: Arr[Fin[4], Real]):
        for i in x.unknown_axis:
            x[i] = 0.0

    (fact,) = broken.facts()
    assert fact.status.value == "refuted"
    assert "unknown_axis" in fact.provenance["error"]
    assert "RecursionError" not in fact.provenance["error"]


# }}}


def test_an_equality_guard_and_an_equality_condition_lower_and_run() -> None:
    # isl spells equality with one '='. The guard used to be handed to it as
    # 'i == 0' and tracing stopped on isl's syntax error, for a statement guard
    # and a reduction condition alike.
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import Schedule

    @kernel
    def first(y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            if i == 0:
                y[i] = 1.0

    @kernel
    def diagonal(a: Arr[Fin[n], Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            y[i] = reduce_sum(a[i, j] for j in a.dom[i] if j == i)

    (stmt,) = first.term.stmts
    assert stmt.domain.is_equal(isl.Set("[n] -> { [i = 0] : n > 0 }"))
    square = Arr.from_numpy(np.arange(16.0).reshape(4, 4))
    for k, arguments in (
        (first, {"y": Arr.zeros(4)}),
        (diagonal, {"a": square, "y": Arr.zeros(4)}),
    ):
        fact = LoopyExecutor().differential(k, Schedule(k, target="c"), arguments)
        assert fact.status.value == "tested", fact.provenance
    y = Arr.zeros(4)
    run(diagonal, a=square, y=y)
    assert list(y.numpy()) == [0.0, 5.0, 10.0, 15.0]


def test_a_guard_against_a_real_scalar_agrees_on_the_c_target() -> None:
    # The guard used to be a domain constraint, with a an integer parameter of
    # the compiled kernel, and at a = 2.5 the compiled run disagreed with the
    # native one by 1.0 at a cell. It is now a predicate on the real a.
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import Schedule

    @kernel
    def below(a: Real, y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            if i < a:
                y[i] = 1.0

    fact = LoopyExecutor().differential(
        below, Schedule(below, target="c"), {"a": 2.5, "y": Arr.zeros(5)}
    )
    assert fact.status.value == "tested", fact.provenance
    y = Arr.zeros(5)
    run(below, a=2.5, y=y)
    assert list(y.numpy()) == [1.0, 1.0, 1.0, 0.0, 0.0]
    (stmt,) = below.term.stmts
    assert "a" not in stmt.domain.get_var_names(isl.dim_type.param)


def test_a_natural_scalar_does_not_make_a_loop_free_access_unprovable() -> None:
    # A Nat scalar is told to loopy as an assumption, which made n a parameter
    # of the domain loopy checks off[0] over, and loopy then refused off[0] for
    # n = -1: the sizes were not said to be non-negative alongside it.
    @kernel
    def seeded(a: Nat, cnt: Arr[Fin[n], Nat], off: Arr[Fin[n + 1], Nat]):  # noqa: F821
        off[0] = a
        for r in cnt.dom:
            off[r + 1] = off[r] + cnt[r]

    off = Arr.zeros(3, dtype=np.int64)
    run(seeded, a=1, cnt=Arr.from_numpy(np.array([1, 2], dtype=np.int64)), off=off)
    assert list(off.numpy()) == [1, 2, 4]


# {{{ a guard that names no loop variable (#90)


def test_a_guard_that_reads_only_scalars_is_kept_in_the_compiled_kernel() -> None:
    # loopy hoisted a guard shared by every instruction of the kernel and
    # naming no iname out of the device function, into host code that
    # lp.ExecutableCTarget generates and never runs, so every one of these
    # wrote its cells whatever the scalar said.
    from loopty.backends.executor import LoopyExecutor, emit_code
    from loopty.schedule import Schedule

    @kernel
    def g_flag(flag: Bool, y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            if flag:
                y[i] = 1.0

    @kernel
    def g_real(a: Real, y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            if a > 0.5:
                y[i] = 1.0

    @kernel
    def g_cell(flag: Bool, y: Arr[Fin[n + 1], Real]):  # noqa: F821
        if flag:
            y[0] = 1.0

    @kernel
    def g_two(flag: Bool, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            if flag:
                x[i] = 1.0
        for i in y.dom:
            if flag:
                y[i] = 2.0

    @kernel
    def g_nest(flag: Bool, y: Arr[Fin[n], Fin[m], Real]):  # noqa: F821
        if flag:
            for i in y.dom:
                for j in y.dom[i]:
                    y[i, j] = 1.0

    @kernel
    def g_read(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        # One cell of an array names no loop variable either.
        for i in y.dom:
            if x[0] > 0.5:
                y[i] = 1.0

    cases = (
        (g_flag, "flag", (False, True), {"y": 2}),
        (g_real, "a", (0.0, 1.0), {"y": 2}),
        (g_cell, "flag", (False, True), {"y": 3}),
        (g_two, "flag", (False, True), {"x": 2, "y": 2}),
        (g_nest, "flag", (False, True), {"y": (2, 2)}),
        (g_read, "x", (np.zeros(2), np.ones(2)), {"y": 2}),
    )
    for k, scalar, values, sizes in cases:
        for value in values:
            arguments = {scalar: value, **{a: np.zeros(m) for a, m in sizes.items()}}
            fact = LoopyExecutor().differential(k, Schedule(k), arguments)
            assert fact.status.value == "tested", (k, value, fact.provenance)
            native = {scalar: value, **{a: np.zeros(m) for a, m in sizes.items()}}
            k(**native)
            out = LoopyExecutor().run(
                k, **{scalar: value, **{a: np.zeros(m) for a, m in sizes.items()}}
            )
            for name in sizes:
                assert np.array_equal(out[name], native[name]), (k, value, name)
    # The guard is in the function that runs, around the loop it guards.
    code = emit_code(Schedule(g_real))
    assert "if (a > 0.5)" in code
    assert code.index("if (a > 0.5)") < code.index("for (")


# }}}
