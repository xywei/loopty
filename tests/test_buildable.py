"""What the target can build, measured against loopy's own code generation.

A schedule's ``buildable`` fact is a claim about loopy: that code generation
for the schedule's kernel will not stop. Each case below is asked both ways,
of the schedule and of loopy itself, with loopy's caches off so that code it
generated once is generated again rather than found. The cases are the ones
the reviews of the wave C1 batch measured (#47, #48, #55) and the rest of the
matrix they came from: hardware axes on the C target, unrolled and vectorized
loops without a numeric length, loopy's rules for sharing and numbering
hardware axes, temporaries a vectorized loop cannot hold, and concurrent loops
in a domain whose extent is read out of an array.

The OpenCL cases are generated for loopy's plain OpenCL target, which stands in
for the pyopencl one (see the ``plain_opencl`` fixture), since code generation
is all that is asked. Note 14 of ``docs/loopy-notes.md`` has the same table in
words.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, kernel, scratch
from loopty import sum as reduce_sum
from loopty.ir.handles import scope
from loopty.schedule import Schedule
from loopty.verify.isl_reading import declining
from loopty.verify.named import NAMEDISL

pytest.importorskip("loopy")


# {{{ kernels


@kernel
def copy_n(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A copy over a size that is free."""
    for i in y.dom:
        y[i] = x[i]


@kernel
def copy8(x: Arr[Fin[8], Real], y: Arr[Fin[8], Real]):
    """A copy over a size known when the code is generated."""
    for i in y.dom:
        y[i] = x[i]


@kernel
def copy2_8(a: Arr[Fin[8], Fin[8], Real], b: Arr[Fin[8], Fin[8], Real]):
    """A two-level copy: one statement, two loops."""
    for i in b.dom:
        for j in b.dom[i]:
            b[i, j] = a[i, j]


@kernel
def total_n(a: Arr[Fin[n], Real], s: Arr[Fin[1], Real]):  # noqa: F821
    """A sum over a size that is free."""
    s[0] = reduce_sum(a[i] for i in a.dom)


@kernel
def rowsum8(a: Arr[Fin[8], Fin[8], Real], y: Arr[Fin[8], Real]):
    """Row sums: a statement loop around a sum."""
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def two_sums8(a: Arr[Fin[8], Real], b: Arr[Fin[8], Real], s: Arr[Fin[1], Real]):
    """Two sums side by side in one statement."""
    s[0] = reduce_sum(a[i] for i in a.dom) + reduce_sum(b[j] for j in b.dom)


@kernel
def lower_total8(a: Arr[Fin[8], Fin[8], Real], s: Arr[Fin[1], Real]):
    """A sum nested in a sum, over a triangle."""
    s[0] = reduce_sum(reduce_sum(a[i, j] for j in Fin[i + 1]) for i in a.dom)


@kernel
def triangle8(a: Arr[Fin[8], Fin[8], Real], y: Arr[Fin[8], Real]):
    """Each row summed up to the diagonal: at most 8 terms."""
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in Fin[i + 1])


@kernel
def two_loops8(x: Arr[Fin[8], Real], y: Arr[Fin[8], Real], z: Arr[Fin[8], Real]):
    """Two statements in two loops of their own."""
    for i in y.dom:
        y[i] = x[i]
    for k in z.dom:
        z[k] = x[k]


@kernel
def outer_and_inner8(
    a: Arr[Fin[8], Fin[8], Real],
    y: Arr[Fin[8], Real],
    b: Arr[Fin[8], Fin[8], Real],
):
    """A statement of the outer loop beside the inner loop."""
    for i in y.dom:
        y[i] = 1.0
        for j in b.dom[i]:
            b[i, j] = a[i, j]


@kernel
def ragged_copy(
    cnt: Arr[Fin[n], Nat],  # noqa: F821
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    w: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
):
    """A copy over the fibers of a ragged array."""
    for r in w.dom:
        for j in val.dom[r]:
            w[r, j] = val[r, j]


@kernel
def between8(
    x: Arr[Fin[8], Real],
    cnt: Arr[Fin[8], Nat],
    val: Arr[Fin[8], Fin[cnt], Real],  # noqa: F821
    z: Arr[Fin[8], Fin[8], Real],
):
    """A dense loop between a ragged row and its fiber."""
    for r in z.dom:
        for i in x.dom:
            for j in val.dom[r]:
                z[r, i] = z[r, i] + x[i] * val[r, j]


@kernel
def ragged_rows8(
    cnt: Arr[Fin[8], Nat],
    val: Arr[Fin[8], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[8], Real],
):
    """The sum of each row of a ragged array with a fixed number of rows."""
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])


@kernel
def potential(
    z: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
    w: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    """Each target's sum over every source: sumpy's layer potential, in short."""
    for t in out.dom:
        out[t] = reduce_sum(w[s] * (z[t] - y[s]) * (z[t] - y[s]) for s in y.dom)


@kernel
def row_sums_by_column8(
    x: Arr[Fin[8], Real],
    cnt: Arr[Fin[8], Nat],
    val: Arr[Fin[8], Fin[cnt], Real],  # noqa: F821
    z: Arr[Fin[8], Fin[8], Real],
):
    """A ragged sum inside a dense loop inside its row."""
    for r in z.dom:
        for i in x.dom:
            z[r, i] = x[i] * reduce_sum(val[r, j] for j in val.dom[r])


@kernel
def row_sums_and_by_column8(
    x: Arr[Fin[8], Real],
    cnt: Arr[Fin[8], Nat],
    val: Arr[Fin[8], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[8], Real],
    z: Arr[Fin[8], Fin[8], Real],
):
    """A ragged row used both on the row alone and inside a dense inner loop."""
    for r in z.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])
        for i in x.dom:
            z[r, i] = x[i] * reduce_sum(val[r, j] for j in val.dom[r])


# }}}


def loopy_says(lp, schedule) -> str | None:
    """What loopy's code generation says to the schedule's kernel.

    ``None`` when it generates the code, and otherwise the exception's type
    and message. With loopy's caches off, so that code generated once for the
    same kernel is generated again.

    loopy's code generation for a ``vec`` loop warns through its own
    deprecated ``loopy.diagnostic.warn``, which this suite would turn into an
    error; it is loopy's, like the two in note 5 of ``docs/loopy-notes.md``,
    and is silenced here only.

    Inside loopty's readings, as loopty asks loopy for code
    (:mod:`loopty.verify.isl_reading`).
    """
    import warnings

    with warnings.catch_warnings(), lp.CacheMode(False), declining():
        warnings.simplefilter("ignore", lp.diagnostic.LoopyWarning)
        warnings.filterwarnings(
            "ignore",
            message="This function is deprecated and will go away",
            category=DeprecationWarning,
        )
        try:
            lp.generate_code_v2(schedule.kernel).device_code()
        except Exception as exc:  # noqa: BLE001 - loopy raises anything
            return f"{type(exc).__name__}: {exc}"
    return None


def loopy_says_code(lp, schedule) -> str:
    """The device code loopy generates for the schedule's kernel, caches off.

    With loopy's deprecated warning for a ``vec`` loop silenced, as in
    :func:`loopy_says`.
    """
    import warnings

    with warnings.catch_warnings(), lp.CacheMode(False), declining():
        warnings.simplefilter("ignore", lp.diagnostic.LoopyWarning)
        warnings.filterwarnings(
            "ignore",
            message="This function is deprecated and will go away",
            category=DeprecationWarning,
        )
        return lp.generate_code_v2(schedule.kernel).device_code()


def scheduled(fn, target: str, steps) -> Schedule:
    """``Schedule(fn, target)`` with each ``(method, args, kwargs)`` step applied.

    A loop is written in a step by its binder, and ``t_outer`` for the outer
    loop a split of ``t`` makes: each is the handle of ``fn`` it names.
    """
    names = scope(fn)

    def loop(name: str):
        for side in ("outer", "inner"):
            if name.endswith(f"_{side}"):
                return getattr(loop(name[: -len(side) - 1]), side)
        return getattr(names, name)

    schedule = Schedule(fn, target=target)
    for method, args, kwargs in steps:
        if method == "tag":
            schedule = schedule.tag({loop(name): tag for name, tag in kwargs.items()})
            continue
        handles = [loop(arg) if isinstance(arg, str) else arg for arg in args]
        schedule = getattr(schedule, method)(*handles, **kwargs)
    return schedule


def tag(**tags):
    return ("tag", (), tags)


def split(iname, factor, **names):
    return ("split", (iname, factor), names)


def prioritize(*inames):
    return ("prioritize", inames, {})


#: sumpy's CPU tile of a layer potential (``LayerPotential``'s
#: ``get_optimized_kernel``): 16 targets to a group, one to a work item, and
#: 256 sources at a time outside the work items' loop.
QBX_TILE = [
    split("t", 16),
    tag(t_outer="g.0", t_inner="l.0"),
    split("s", 256),
    prioritize("s_outer", "t_inner"),
]


#: ``(kernel, target, steps, part of loopty's reason, part of loopy's error)``,
#: with ``None`` for both when the schedule builds.
CASES = {
    # {{{ the C target has no hardware axes (#47)
    "c-local-axis": (
        copy8, "c", [tag(i="l.0")],
        "the loop copy8.i on l.0 is on a hardware axis, and the C target has "
        "none",
        "plain C does not have local hw axes",
    ),
    "c-group-axis": (
        copy8, "c", [tag(i="g.0")],
        "Retarget to opencl, or leave the loop sequential",
        "plain C does not have group hw axes",
    ),
    "c-local-reduction": (
        rowsum8, "c", [tag(j="l.0")],
        "the loop rowsum8.j on l.0 is on a hardware axis",
        "NotImplementedError",
    ),
    "c-vector-accumulator": (
        rowsum8, "c", [tag(i="vec")],
        "as a vector along it; the C target has no vector types",
        "does not understand axis tag",
    ),
    "opencl-local-axis": (copy8, "opencl", [tag(i="l.0")], None, None),
    "c-vector-copy": (copy8, "c", [tag(i="vec")], None, None),
    # }}}
    # {{{ an unrolled loop needs a numeric length (#48)
    "unr-symbolic": (
        copy_n, "opencl", [tag(i="unr")],
        "the extent of copy_n.i is at most n, which no number bounds",
        "unbounded optimum",
    ),
    "unr-symbolic-c": (
        copy_n, "c", [tag(i="unr")],
        "loopy unrolls a loop tagged unr",
        "unbounded optimum",
    ),
    "ilp-symbolic": (
        copy_n, "opencl", [tag(i="ilp")],
        "loopy unrolls a loop tagged ilp",
        "unbounded optimum",
    ),
    "vec-symbolic": (
        copy_n, "opencl", [tag(i="vec")],
        "loopy vectorizes a loop tagged vec",
        "unbounded optimum",
    ),
    "unr-symbolic-reduction": (
        total_n, "opencl", [tag(i="unr")],
        "the loop total_n.i is tagged unr",
        "unbounded optimum",
    ),
    "unr-ragged-fiber": (
        ragged_copy, "opencl", [tag(j="unr")],
        "the extent of ragged_copy.j is read out of an array (a ragged fiber)",
        "unbounded optimum",
    ),
    "unr-split": (
        copy_n, "opencl", [split("i", 4), tag(i_inner="unr")], None, None
    ),
    "unr-fixed": (copy8, "c", [tag(i="unr")], None, None),
    "unr-triangle": (triangle8, "opencl", [tag(j="unr")], None, None),
    # }}}
    # {{{ loopy's numbering of hardware axes (#55)
    "local-axis-gap": (
        copy8, "opencl", [tag(i="l.1")],
        "the loop copy8.i is on the local axis l.1, and no loop of the kernel is "
        "on l.0",
        "local axis 0 unused",
    ),
    "group-axis-gap": (
        copy8, "opencl", [tag(i="g.1")],
        "no loop of the kernel is on g.0",
        "global axis 0 unused",
    ),
    "gap-across-statements": (
        two_loops8, "opencl", [tag(i="l.1", k="l.1")],
        "no loop of the kernel is on l.0",
        "local axis 0 unused",
    ),
    # }}}
    # {{{ one loop of an instruction per axis (#55)
    "two-loops-one-local-axis": (
        copy2_8, "opencl", [tag(i="l.0", j="l.0")],
        "runs in two loops tagged l.0, copy2_8.i and copy2_8.j",
        "has multiple inames tagged 'l.0'",
    ),
    "two-loops-one-group-axis": (
        copy2_8, "opencl", [tag(i="g.0", j="g.0")],
        "runs in two loops tagged g.0, copy2_8.i and copy2_8.j",
        "has multiple inames tagged 'g.0'",
    ),
    "two-loops-vectorized": (
        copy2_8, "opencl", [tag(i="vec", j="vec")],
        "loopy vectorizes one loop of an instruction at most",
        "has multiple inames tagged 'vec'",
    ),
    "a-statement-loop-and-its-sum-on-one-axis": (
        rowsum8, "opencl", [tag(i="l.0", j="l.0")],
        "runs in two loops tagged l.0, rowsum8.i and rowsum8.j",
        "has multiple inames tagged 'l.0'",
    ),
    "two-sums-on-one-axis": (
        two_sums8, "opencl", [tag(i="l.0", j="l.0")],
        "runs in two loops tagged l.0, two_sums8.i and two_sums8.j",
        "has multiple inames tagged 'l.0'",
    ),
    "a-statement-loop-and-its-sum-on-two-axes": (
        rowsum8, "opencl", [tag(i="g.0", j="l.0")], None, None
    ),
    # }}}
    # {{{ every instruction on every axis of the kernel
    "a-statement-off-the-group-axis": (
        two_loops8, "opencl", [tag(i="g.0")],
        "runs in no loop on g.0, the group axis two_loops8.i is on",
        "does not use all group hw axes",
    ),
    "both-statements-on-the-group-axis": (
        two_loops8, "opencl", [tag(i="g.0", k="g.0")], None, None
    ),
    "a-sum-beside-a-local-sum": (
        two_sums8, "opencl", [tag(i="l.0")],
        "the sum over two_sums8.j in the statement ",
        "does not use all local hw axes",
    ),
    "an-outer-statement-beside-a-local-loop": (
        outer_and_inner8, "opencl", [tag(j="l.0")],
        "runs in no loop on l.0, the local axis outer_and_inner8.j is on",
        "does not use all local hw axes",
    ),
    "a-row-length-off-the-local-axis": (
        row_sums_and_by_column8, "opencl", [tag(i="l.0")],
        "which reads the length of a ragged row, runs in no loop on l.0",
        "does not use all local hw axes",
    ),
    "a-row-length-replicated-onto-co-located-local-axis": (
        row_sums_by_column8, "opencl", [tag(i="l.0")], None, None
    ),
    "an-outer-sum-on-a-local-axis": (
        lower_total8, "opencl", [tag(i="l.0")], None, None
    ),
    # }}}
    # {{{ a sum's loop outside a loop of its statement
    "a-sum-outside-a-local-loop": (potential, "opencl", QBX_TILE, None, None),
    "a-sum-outside-an-ilp-loop": (
        potential, "c",
        [
            split("t", 4),
            tag(t_inner="ilp"),
            split("s", 4),
            prioritize("s_outer", "t_inner"),
        ],
        None, None,
    ),
    # }}}
    # {{{ an axis loopy is asked to choose
    "automatic-local-axis": (
        copy8, "opencl", [tag(i="l.auto")],
        "the tag l.auto on copy8.i asks loopy to choose a local axis",
        "automatically-assigned local axes",
    ),
    # }}}
    # {{{ temporaries a vectorized loop cannot hold
    "a-local-sum-in-a-vectorized-loop": (
        rowsum8, "opencl", [tag(i="vec", j="l.0")],
        "runs on a local axis inside the loop rowsum8.i, which is tagged vec",
        "TypeError",
    ),
    # }}}
    # {{{ a concurrent loop in a domain whose extent is read out of an array
    "a-vectorized-ragged-fiber": (
        ragged_copy, "opencl", [tag(j="vec")],
        "tag(ragged_copy.j, 'vec') makes a loop inside a ragged fiber concurrent",
        "data-dependent parameter",
    ),
    "a-local-loop-beside-a-ragged-fiber": (
        between8, "opencl", [tag(i="l.0")],
        None, None,
    ),
    # }}}
}


#: The cases loopy main generates code for where loopy 2025.2 raised, and the
#: code it generates is wrong: what in it is wrong, as a pattern the code has
#: and one it has not. The partial sums are a vector per work item, and the
#: vectorized loop's variable is read and never declared; the fiber's loop is
#: bounded by the vector of the rows' lengths. Neither compiles in OpenCL. On
#: loopy 2025.2 they are checked as the others are, by loopy's own error.
WRONG_CODE = {
    "a-local-sum-in-a-vectorized-loop": (
        r"__local double8 acc_j\[8\];[\s\S]*a\[8 \* i \+ lid\(0\)\]",
        r"\bint i\b",
    ),
    "a-row-length-in-a-vectorized-loop": (
        r"\b(?:int|long)8 (nl_\w+);[\s\S]*if \(-1 \+ \1 >= 0\)",
        r"\bint nl_",
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_buildable_says_what_loopy_does(plain_opencl, case) -> None:
    fn, target, steps, reason, error = CASES[case]
    schedule = scheduled(fn, target, steps)
    ok, said = schedule.buildable
    loopy = loopy_says(plain_opencl, schedule)
    if reason is None:
        assert (ok, said) == (True, ""), said
        assert loopy is None, loopy
        return
    assert not ok
    assert reason in said, said
    if NAMEDISL and case in WRONG_CODE:
        assert "loopy cannot generate working code for it" in said, said
        assert loopy is None, loopy
        code = loopy_says_code(plain_opencl, schedule)
        has, has_not = WRONG_CODE[case]
        assert re.search(has, code) and not re.search(has_not, code), code
    else:
        assert loopy is not None, "loopy generated the code"
        assert error in loopy, loopy
    (fact,) = [fact for fact in schedule.facts() if fact.kind == "buildable"]
    assert fact.status.value == "refuted"
    assert fact.provenance["reason"] == said


# {{{ what each refusal is for


@pytest.mark.filterwarnings("ignore:This function is deprecated:DeprecationWarning")
def test_opencl_vector_sums_refuse_a_lane_dependent_update(plain_opencl) -> None:
    from loopty import emit_code

    @kernel
    def columns(a: Arr[Fin[8], Fin[8], Real], y: Arr[Fin[8], Real]):
        for i in y.dom:
            y[i] = reduce_sum(a[j, i] for j in a.dom[i])

    @kernel
    def columns_unaligned(
        a: Arr[Fin[n], Fin[10], Real], y: Arr[Fin[8], Real]  # noqa: F821
    ):
        for i in y.dom:
            y[i] = reduce_sum(a[j, i] for j in a.dom)

    @kernel
    def columns_div_lane(a: Arr[Fin[8], Fin[8], Real], y: Arr[Fin[8], Real]):
        for i in y.dom:
            y[i] = reduce_sum(a[j, i] / (i + 1.0) for j in a.dom[i])

    @kernel
    def broadcast(a: Arr[Fin[8], Real], y: Arr[Fin[8], Real]):
        for i in y.dom:
            y[i] = reduce_sum(a[j] for j in a.dom)

    # Non-unit-stride, unaligned, or bare-lane-index summands cannot be
    # promoted to native OpenCL vector types and must still be refused.
    for fn in (rowsum8, columns_unaligned, columns_div_lane):
        schedule = Schedule(fn, target="opencl").tag(fn.i, "vec")
        ok, reason = schedule.buildable
        assert not ok and "undeclared in OpenCL" in reason and "summand" in reason
        code = loopy_says_code(plain_opencl, schedule)
        assert "acc_j = acc_j + a[" in code and "int i" not in code
        assert Schedule(fn, target="opencl").tag(fn.i, "unr").buildable == (True, "")

    # Aligned unit-stride column reductions promote cleanly to double8 vectors
    # via lower_opencl_vector_axes with no undeclared lane variable.
    col_sched = Schedule(columns, target="opencl").tag(columns.i, "vec")
    assert col_sched.buildable == (True, "")
    col_code = emit_code(col_sched)
    assert "__global double8 const *__restrict__ a" in col_code
    assert "acc_j = acc_j + a[j]" in col_code
    assert "int i" not in col_code

    schedule = Schedule(broadcast, target="opencl").tag(broadcast.i, "vec")
    assert schedule.buildable == (True, "")
    assert "acc_j = acc_j + a[j]" in loopy_says_code(plain_opencl, schedule)


@pytest.mark.filterwarnings("ignore:This function is deprecated:DeprecationWarning")
def test_a_vector_of_ragged_row_lengths_cannot_bound_one_fiber(plain_opencl):
    schedule = Schedule(between8, target="opencl").tag(between8.r, "vec")
    ok, reason = schedule.buildable
    assert not ok and "the length of a ragged row" in reason and "vec" in reason
    (fact,) = [f for f in schedule.facts() if f.kind == "buildable"]
    assert fact.status.value == "refuted" and fact.provenance["reason"] == reason
    code = loopy_says_code(plain_opencl, schedule)
    (length,) = re.findall(r"\b(?:int|long)8 (nl_\w+);", code)
    assert re.search(rf"\bj <= -1 \+ {length};", code), code


@pytest.mark.filterwarnings("ignore:This function is deprecated:DeprecationWarning")
def test_opencl_refuses_the_generated_vector_row_length(plain_opencl):
    cl = pytest.importorskip("pyopencl")
    context = cl.create_some_context(interactive=False)
    schedule = Schedule(between8, target="opencl").tag(between8.r, "vec")
    code = loopy_says_code(plain_opencl, schedule)
    with pytest.raises(cl.RuntimeError) as caught:
        cl.Program(context, code).build()
    assert caught.value.code == cl.status_code.BUILD_PROGRAM_FAILURE


@pytest.mark.parametrize("axis", ["l.0", "g.0"])
def test_dense_axis_next_to_a_fiber_reads_a_private_count(plain_opencl, axis):
    import islpy as isl
    import loopy as lp

    sched = Schedule(between8, target="opencl").tag(between8.i, axis)
    assert sched.buildable == (True, "")
    entry = sched.kernel.default_entrypoint
    count = next(iter(sched._lowering.row_length_inits))
    from loopty.verify.named import domains_of

    domains = domains_of(entry)
    dense = domains[entry.get_home_domain_index("i")]
    fiber = domains[entry.get_home_domain_index("j")]
    assert count not in dense.get_var_names(isl.dim_type.param)
    assert count in fiber.get_var_names(isl.dim_type.param)
    writer = entry.id_to_insn[sched._lowering.row_length_inits[count]]
    assert writer.within_inames == {"r", "i"}
    assert entry.temporary_variables[count].address_space == lp.AddressSpace.PRIVATE
    source = loopy_says_code(plain_opencl, sched)
    assert ("get_local_id" if axis == "l.0" else "get_group_id") in source


def test_a_modified_count_or_shared_temporary_is_never_replicated():
    import loopy as lp
    import pymbolic.primitives as prim

    from loopty.schedule import _replicate_row_lengths

    schedule = Schedule(between8, target="opencl")
    tagged = lp.tag_inames(schedule.kernel, {"i": "l.0"})
    entry = tagged.default_entrypoint
    inits = schedule._lowering.row_length_inits
    count, iid = next(iter(inits.items()))
    writer = entry.id_to_insn[iid]
    # A count read from an array also written by this kernel is sensitive
    # to when it was read. Its original snapshot must remain on the row.
    mutable = writer.copy(expression=prim.Variable("z")[prim.Variable("r"), 0])
    changed = tagged.with_kernel(
        entry.copy(
            instructions=[
                mutable if insn.id == iid else insn for insn in entry.instructions
            ]
        )
    )
    assert _replicate_row_lengths(changed, inits) is changed
    temps = dict(entry.temporary_variables)
    temps[count] = temps[count].copy(address_space=lp.AddressSpace.LOCAL)
    shared = tagged.with_kernel(entry.copy(temporary_variables=temps))
    assert _replicate_row_lengths(shared, inits) is shared


@pytest.mark.parametrize("target", ["c", "opencl"])
@pytest.mark.parametrize("tag", ["ilp", "ilp.seq"])
def test_an_ilp_loop_around_a_row_length_is_refused_for_the_code_loopy_writes(
    plain_opencl, target, tag
) -> None:
    # loopy generates this code, and it is wrong: it gives the row's length,
    # written inside the ilp loop, an array along the loop, and the fiber's
    # loop still reads the length by its name, so it compares its variable
    # with the array. The compiled C run read past the rows, and crashed. It
    # was buildable, since nothing concurrent sits in the fiber's domain.
    schedule = Schedule(ragged_rows8, target=target).tag(ragged_rows8.r, tag)
    ok, reason = schedule.buildable
    assert not ok
    assert reason.startswith(
        "the length of a ragged row is read inside the loop ragged_rows8.r, which "
        f"is tagged {tag}, and the code loopy generates for it is wrong"
    )
    code = loopy_says_code(plain_opencl, schedule)
    (length,) = re.findall(r"\b(nl_\w+)\[8\];", code)
    assert re.search(rf"\bj <= -1 \+ {length};", code), code
    unrolled = Schedule(ragged_rows8, target=target).tag(ragged_rows8.r, "unr")
    assert unrolled.buildable == (True, "")


def test_sumpys_qbx_tile_is_buildable_and_runs_each_target_on_a_work_item(
    plain_opencl,
) -> None:
    # The sources' outer loop is outside the work items' loop, which is no
    # loop of the generated code: every work item adds its target's sum 256
    # sources at a time, in order, with an accumulator of its own.
    schedule = scheduled(potential, "opencl", QBX_TILE)
    assert schedule.buildable == (True, "")
    code = loopy_says_code(plain_opencl, schedule)
    assert code.index("for (int s_outer") < code.index("for (int s_inner")
    # loopy main prints an affine expression in namedisl's order of names:
    # out[lid(0) + 16 * gid(0)], where loopy 2025.2 writes 16 * gid(0) first
    expected = "out[lid(0) + 16 * gid(0)]" if NAMEDISL else "out[16 * gid(0) + lid(0)]"
    assert expected in code


def test_a_sum_outside_a_sequential_loop_is_the_order_loopy_drops(
    plain_opencl,
) -> None:
    # On a loop that runs in sequence loopy keeps one accumulator, and runs
    # the sum inside the loop whatever the priority says. The schedule says
    # so, rather than claim the order.
    steps = [split("t", 4), split("s", 4), prioritize("s_outer", "t_inner")]
    schedule = scheduled(potential, "c", steps)
    ok, reason = schedule.buildable
    assert not ok
    assert "which runs in sequence: loopy keeps one accumulator" in reason
    with pytest.warns(UserWarning, match="Cannot satisfy constraint"):
        code = loopy_says_code(plain_opencl, schedule)
    assert "acc_s_outer_s_inner[" not in code
    assert code.index("for (int64_t t_inner") < code.index("for (int64_t s_outer")


def test_retargeting_a_device_schedule_to_c_refuses_its_axes(plain_opencl) -> None:
    # ``loopty run --target c`` on a file written for a device replays its
    # steps against C, and used to come out buildable.
    device = Schedule(copy8, target="opencl").tag(copy8.i, "g.0")
    assert device.buildable == (True, "")
    on_c = device.retarget("c")
    ok, reason = on_c.buildable
    assert not ok
    assert "the C target has none" in reason


def test_the_c_target_is_named_only_when_nothing_else_stands_in_the_way() -> None:
    # A limit that holds on every target comes first: retargeting would only
    # trade the one refusal for the next. The design's spmv device schedule
    # on C keeps its ragged-fiber reason, and carries one buildable fact.
    import hand_terms as ht

    SPMV = scope(ht.spmv_term())

    rows = Schedule(ht.spmv_term()).tag(SPMV.r, "g.0")
    assert "the C target has none" in rows.buildable[1]
    device = rows.split(SPMV.j, 32).tag(SPMV.j.inner, "l.0")
    assert "ragged fiber" in device.buildable[1]
    (fact,) = [fact for fact in device.facts() if fact.kind == "buildable"]
    assert fact.id.endswith(".tag(spmv.j.inner, 'l.0'):buildable")


def test_ilp_on_a_nested_sum_is_refused_as_ilp_not_as_a_hardware_axis() -> None:
    # The check for a hardware axis on a nested reduction counted ilp as one.
    # loopy unrolls an ilp loop; what stands in the way is the privatization
    # that makes the build depend on the string hash seed (note 11).
    ok, reason = Schedule(lower_total8).tag(lower_total8.j, "ilp").buildable
    assert not ok
    assert "hardware axis" not in reason
    assert "on an ilp axis" in reason and "Tag it unr instead" in reason
    assert Schedule(lower_total8).tag(lower_total8.j, "unr").buildable == (True, "")


def test_a_later_step_puts_an_unrolled_loop_right_by_splitting_it() -> None:
    # The question is asked of the schedule as it stands: tagging the inner
    # half after a split is the remedy the reason names.
    whole = Schedule(copy_n).tag(copy_n.i, "unr")
    assert not whole.buildable[0]
    assert "split(copy_n.i, 4)" in whole.buildable[1]
    halves = Schedule(copy_n).split(copy_n.i, 4).tag(copy_n.i.inner, "unr")
    assert halves.buildable == (True, "")
    assert not [fact for fact in halves.facts() if fact.kind == "buildable"]


# }}}


def test_backend_simd_tags_require_complete_active_lane_groups():
    import numpy as np

    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import _full_simd_lanes, parallel_tag

    assert all(parallel_tag(tag) for tag in ("c_vec", "omp_simd"))
    split = Schedule(copy8, target="c").split(copy8.i, 4)
    assert _full_simd_lanes(split.kernel.default_entrypoint, "i_inner", 4)
    tail = Schedule(copy8, target="c").split(copy8.i, 3)
    assert not _full_simd_lanes(tail.kernel.default_entrypoint, "i_inner", 3)
    dynamic = Schedule(copy_n, target="c")
    partial = dynamic.split(copy_n.i, 4)
    complete = dynamic.assume(copy_n.n % 4 == 0).split(copy_n.i, 4)
    assert not _full_simd_lanes(partial.kernel.default_entrypoint, "i_inner", 4)
    assert _full_simd_lanes(complete.kernel.default_entrypoint, "i_inner", 4)
    for tag in ("c_vec", "omp_simd"):
        assert split.tag(copy8.i.inner, tag).buildable[0]
        assert not tail.tag(copy8.i.inner, tag).buildable[0]
        emitted = complete.tag(copy_n.i.inner, tag)
        assert emitted.buildable == (True, "")
        values = np.arange(8.0)
        output = LoopyExecutor().run(emitted, x=values, y=np.zeros_like(values))
        np.testing.assert_array_equal(output["y"], values)
        assert not partial.tag(copy_n.i.inner, tag).buildable[0]


@pytest.mark.parametrize("target", ["c", "c-source"])
def test_c_vec_uses_the_host_c_vec_lowering(target):
    from loopty.backends.executor import emit_code

    s = Schedule(copy_n, target=target).assume(copy_n.n % 4 == 0)
    tagged = s.split(copy_n.i, 4).tag(copy_n.i.inner, "c_vec")
    assert tagged.buildable == (True, "")
    code = emit_code(tagged)
    ivdep = code.index("#pragma GCC ivdep")
    clang_vec = code.index("#pragma clang loop vectorize(enable)")
    assert code.index("i_outer") < ivdep < clang_vec < code.index("i_inner")
    assert not s.tag(copy_n.i, "c_vec").buildable[0]
    assert not s.split(copy_n.i, 1).tag(copy_n.i.inner, "c_vec").buildable[0]

    with pytest.raises(ValueError, match="already has tag"):
        tagged.tag(copy_n.i.inner, "for")
    with pytest.raises(ValueError, match="already has tag"):
        s.split(copy_n.i, 4).tag(copy_n.i.inner, "unr").tag(copy_n.i.inner, "c_vec")


@pytest.mark.parametrize("target", ["c", "c-source"])
def test_omp_simd_uses_the_host_lane_lowering(target):
    from loopty.backends.executor import emit_code

    s = Schedule(copy_n, target=target).assume(copy_n.n % 4 == 0)
    tagged = s.split(copy_n.i, 4).tag(copy_n.i.inner, "omp_simd")
    assert tagged.buildable == (True, "")
    code = emit_code(tagged)
    pragma = code.index("#pragma omp simd")
    assert code.index("i_outer") < pragma < code.index("i_inner")
    assert "-fopenmp-simd" in tagged.kernel.default_entrypoint.options.build_options
    assert not s.tag(copy_n.i, "omp_simd").buildable[0]
    assert s.simd(copy_n.i).buildable[0]

    with pytest.raises(ValueError, match="already has tag"):
        tagged.tag(copy_n.i.inner, "for")
    with pytest.raises(ValueError, match="already has tag"):
        s.split(copy_n.i, 4).tag(copy_n.i.inner, "unr").tag(copy_n.i.inner, "omp_simd")


@kernel
def first_only(y: Arr[Fin[n], Real]):  # noqa: F821
    """One cell, written by the one iteration its guard leaves."""
    for i in y.dom:
        if i == 0:
            y[0] = 2.0


@kernel
def positive8(x: Arr[Fin[8], Real], y: Arr[Fin[8], Real]):
    """A guard on the data, over a size every vector fills."""
    for i in y.dom:
        if x[i] > 0:
            y[i] = x[i]


@kernel
def from_two(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A guard in a loop whose last vector is partial."""
    for i in y.dom:
        if i >= 2:
            y[i] = x[i]


@pytest.mark.parametrize("fn", [first_only, positive8], ids=lambda fn: fn.__name__)
def test_a_guard_on_the_lane_of_a_full_vector_is_refused(fn):
    """loopy writes the guard once, with a loop variable it does not declare."""
    schedule = Schedule(fn, target="opencl")
    built, reason = schedule.vectorize(fn.i, 4).buildable
    assert not built
    assert "a guard of" in reason and "unr" in reason
    assert schedule.split(fn.i, 4).tag(fn.i.inner, "unr").buildable[0]


def test_a_guard_is_kept_where_loopy_runs_the_lanes_one_by_one():
    vectorized = Schedule(from_two, target="opencl").vectorize(from_two.i, 4)
    assert vectorized.buildable == (True, "")


@kernel
def counted(z: Arr[Fin[n], Fin[m], Real]):  # noqa: F821
    """A counter of each row's own."""
    for i in z.dom:
        w = scratch((1,), dtype=np.float64)
        w[0] = 1.0
        for j in z.dom[i]:
            w[0] += 1.0
            z[i, j] = 1.0


def test_atomic_updates_of_a_private_scratch_array_are_refused():
    schedule = Schedule(counted, target="opencl")
    built, reason = schedule.atomic(counted.w).buildable
    assert not built
    assert "'w' is private to each work item" in reason
    assert schedule.atomic(counted.w).set_memory(counted.w, "local").buildable[0]
    assert schedule.buildable[0]
