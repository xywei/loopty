# ruff: noqa: F821
"""A kernel may write a cell of its own array again, and casts keep what it reads.

The first part is the ``overwrites`` fact: which arrays get it, and which still
owe distinct cells. The second part runs casts over kernels with such an array.
Each cast is refused with the instances whose order it would change, or the
compiled kernel gives what a direct computation gives.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, dims, kernel, program, reduce_sum, scratch
from loopty.schedule import IllegalCast, UnbuildableSchedule
from loopty.verify.oracle import settle
from loopty.verify.typing import facts_for

pytest.importorskip("loopy")

n, m = dims("n m")
N, M = 8, 8
X = np.random.default_rng(0).standard_normal((N, M))


@kernel
def running(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Fin[m], Real]):
    s: Arr[Fin[1], Real]
    for i in Fin[n]:
        s[0] = 0.0
        for j in Fin[m]:
            s[0] = 0.5 * s[0] + x[i, j]
            y[i, j] = s[0]


@kernel
def one_value(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Fin[m], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            t[0] = 2.0 * x[i, j]
            y[i, j] = t[0] + t[0] * t[0]


@kernel
def one_row(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Fin[m], Real]):
    b: Arr[Fin[m], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            b[j] = x[i, j]
        for k in Fin[m]:
            y[i, k] = b[m - 1 - k] + 2.0 * b[k]


@kernel
def scaled_rows(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[n]:
        t[0] = 1.0 * i + 1.0
        y[i] = reduce_sum(t[0] * x[i, j] for j in Fin[m])


@kernel
def two_nests(x: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[n]:
        t[0] = x[i, 0] * 2.0
        y[i] = t[0] * t[0]
    for k in Fin[n]:
        t[0] = x[k, 0] + 1.0
        z[k] = t[0] * 3.0


@kernel
def private_scratch(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Fin[m], Real]):
    for i in Fin[n]:
        w = scratch((1,), dtype=np.float64)
        for j in Fin[m]:
            y[i, j] = 0.5 * w[0] + x[i, j]
            w[0] = y[i, j]


def direct_running(x):
    y, s = np.zeros_like(x), np.zeros(len(x))
    for j in range(x.shape[1]):
        s = 0.5 * s + x[:, j]
        y[:, j] = s
    return {"y": y}


DIRECT = {
    running: direct_running,
    one_value: lambda x: {"y": 2.0 * x + 4.0 * x**2},
    one_row: lambda x: {"y": x[:, ::-1] + 2.0 * x},
    scaled_rows: lambda x: {"y": (np.arange(len(x)) + 1.0) * x.sum(1)},
    private_scratch: direct_running,
    two_nests: lambda x: {"y": 4.0 * x[:, 0] ** 2, "z": 3.0 * (x[:, 0] + 1.0)},
}


# {{{ the fact


def settled(knl):
    return [settle(fact) for fact in facts_for(knl.term)]


@pytest.mark.parametrize("knl", list(DIRECT), ids=lambda k: k.term.name)
def test_an_overwritten_local_is_decided_under_its_own_name(knl) -> None:
    facts = settled(knl)
    over = [fact for fact in facts if fact.kind == "overwrites"]
    (local,) = dict(knl.term.temporaries)
    assert over
    for fact in over:
        assert fact.provenance["array"] == local
        assert "more than once" in fact.statement
        assert fact.status is Status.DECIDED
        assert fact.decided_by == "isl"
    assert not refuted_writes(facts)
    assert not [fact for fact in facts if fact.status is Status.REFUTED]


def test_a_local_written_once_per_cell_keeps_its_disjoint_writes() -> None:
    @kernel
    def squares(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        s: Arr[Fin[n], Real]
        for i in Fin[n]:
            s[i] = x[i] * x[i]
        for j in Fin[n]:
            y[j] = s[j] + s[0]

    kinds = {fact.provenance.get("array"): fact.kind for fact in settled(squares)
             if fact.kind in ("overwrites", "disjoint-writes")}
    assert kinds == {"s": "disjoint-writes", "y": "disjoint-writes"}


def refuted_writes(facts) -> set[str]:
    return {
        fact.provenance["array"]
        for fact in facts
        if fact.kind == "disjoint-writes" and fact.status is Status.REFUTED
    }


def test_a_parameter_stays_strict() -> None:
    @kernel
    def last(x: Arr[Fin[n], Real], t: Arr[Fin[1], Real], y: Arr[Fin[n], Real]):
        for i in Fin[n]:
            t[0] = 2.0 * x[i]
            y[i] = t[0]

    facts = settled(last)
    assert refuted_writes(facts) == {"t"}
    assert not [fact for fact in facts if fact.kind == "overwrites"]


@kernel
def group_scratch(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Fin[m], Real]):
    for i in Fin[n]:
        w = scratch((1,), dtype=np.float64, memory="local")
        for j in Fin[m]:
            w[0] = x[i, j] * 3.0
            y[i, j] = w[0] - 1.0


def test_a_scratch_array_stays_strict_where_a_work_group_shares_it() -> None:
    facts = settled(private_scratch)
    assert not refuted_writes(facts)
    assert {f.provenance["array"] for f in facts if f.kind == "overwrites"} == {"w"}
    reads = {f.provenance["array"]: f for f in facts if f.kind == "definedness"}
    assert reads["w"].status is Status.DECIDED
    facts = settled(group_scratch)
    assert refuted_writes(facts) == {"w"}
    assert not [fact for fact in facts if fact.kind == "overwrites"]


def test_a_buffer_of_a_program_stays_strict() -> None:
    @kernel
    def store_last(x: Arr[Fin[n], Real], t: Arr[Fin[n], Real]):
        for i in Fin[n]:
            t[0] = 2.0 * x[i]

    @kernel
    def copy_first(t: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in Fin[n]:
            y[i] = t[0]

    @program
    def stages(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        t = Arr.zeros_like(x)
        store_last(x, t)
        copy_first(t, y)

    facts = settled(stages)
    assert not [fact for fact in facts if fact.kind == "overwrites"]


def test_a_local_with_storage_a_program_chose_stays_strict() -> None:
    import dataclasses

    shared = dataclasses.replace(
        one_value.term, temporary_storage=(("t", "global"),)
    )
    facts = [settle(fact) for fact in facts_for(shared)]
    assert refuted_writes(facts) == {"t"}
    assert not [fact for fact in facts if fact.kind == "overwrites"]


# }}}


# {{{ casts over an overwritten local


def own_array(knl):
    (name,) = dict(knl.term.temporaries)
    return getattr(knl, name)


def reverse(schedule, loop, last):
    return schedule.affine({loop: last - 1 - loop})


def groups_and_items(schedule, loop):
    out = schedule.split(loop, 4)
    return out.on_groups(loop.outer).on_items(loop.inner)


def batch_and(cast):
    def step(schedule):
        out = schedule.batch("copy", 3)
        return getattr(out, cast)(out.source.copy) if cast else out

    return step


CASTS = {
    "interchange": lambda k: lambda s: s.interchange(k.j, k.i),
    "reverse outer": lambda k: lambda s: reverse(s, k.i, k.sizes.n),
    "reverse inner": lambda k: lambda s: reverse(s, k.j, k.sizes.m),
    "tile": lambda k: lambda s: s.tile(k.i, k.j, 4, 4),
    "split and interchange": lambda k: lambda s: s.split(k.i, 4).interchange(
        k.i.inner, k.i.outer
    ),
    "fuse": lambda k: lambda s: s.fuse(k.i, k.k),
    "fuse inner": lambda k: lambda s: s.fuse(k.j, k.k),
    "vectorize outer": lambda k: lambda s: s.vectorize(k.i, 4),
    "vectorize inner": lambda k: lambda s: s.vectorize(k.j, 4),
    "parallel_for outer": lambda k: lambda s: s.parallel_for(k.i, local_size=4),
    "parallel_for inner": lambda k: lambda s: s.parallel_for(k.j, local_size=4),
    "parallel_for cpu": lambda k: lambda s: s.parallel_for(k.i, device="cpu"),
    "parallel_reduce": lambda k: lambda s: s.parallel_reduce(k.j, 4),
    "expand_reduction": lambda k: lambda s: s.expand_reduction(k.j),
    "on_groups": lambda k: lambda s: s.on_groups(k.i),
    "on_items": lambda k: lambda s: s.on_items(k.i),
    "groups and items": lambda k: lambda s: groups_and_items(s, k.i),
    "contract": lambda k: lambda s: s.contract(own_array(k)),
    "contract private": lambda k: lambda s: s.contract(
        own_array(k), memory="private"
    ),
    "contract private, on_groups": lambda k: lambda s: s.contract(
        own_array(k), memory="private"
    ).on_groups(k.i),
    "batch": lambda k: batch_and(""),
    "batch, on_items": lambda k: batch_and("on_items"),
    "batch, simd": lambda k: batch_and("simd"),
}
#: What is refused for every kernel, because rows would no longer run in order.
SIDE_BY_SIDE = (
    "reverse outer", "split and interchange", "vectorize outer",
    "parallel_for outer", "parallel_for cpu", "on_groups", "on_items",
    "groups and items",
)
REFUSED = {
    private_scratch: ("reverse inner", "vectorize inner", "parallel_for inner"),
    running: (
        *SIDE_BY_SIDE, "interchange", "reverse inner", "tile", "vectorize inner",
        "parallel_for inner",
    ),
    one_value: (
        *SIDE_BY_SIDE, "interchange", "reverse inner", "tile", "vectorize inner",
        "parallel_for inner", "contract", "contract private",
    ),
    one_row: (
        *SIDE_BY_SIDE, "interchange", "tile", "fuse inner", "parallel_for inner",
        "contract", "contract private",
    ),
    scaled_rows: (
        *SIDE_BY_SIDE, "interchange", "parallel_for inner", "parallel_reduce",
        "expand_reduction", "contract", "contract private",
    ),
    two_nests: (*SIDE_BY_SIDE, "fuse", "contract private, on_groups"),
}
ACCEPTED = {
    # each row has a scratch array of its own, so rows may run in any order
    private_scratch: (
        "reverse outer", "split and interchange", "vectorize outer",
        "parallel_for outer", "on_groups", "on_items", "batch",
    ),
    running: ("batch",),
    one_value: ("batch", "batch, on_items", "batch, simd"),
    one_row: ("reverse inner", "vectorize inner", "batch"),
    scaled_rows: ("vectorize inner", "batch", "batch, on_items", "batch, simd"),
    two_nests: ("contract", "contract private", "batch"),
}
#: Accepted casts that can be built for one of the two targets only.
ONE_TARGET = {
    (private_scratch, "vectorize outer"): "c",
    (private_scratch, "parallel_for outer"): "opencl",
    (private_scratch, "on_groups"): "opencl",
    (private_scratch, "on_items"): "opencl",
    (one_value, "batch, on_items"): "opencl",
    (one_value, "batch, simd"): "c",
    (scaled_rows, "batch, on_items"): "opencl",
    (scaled_rows, "batch, simd"): "c",
    (scaled_rows, "vectorize inner"): "c",
}


@pytest.fixture(scope="module")
def cl_ctx():
    cl = pytest.importorskip("pyopencl")
    try:
        return cl.create_some_context(interactive=False)
    except cl.Error as exc:
        pytest.skip(f"no OpenCL device: {exc}")


def cases(names, table, targets=("c",)):
    """One test for each cast of ``table`` and each target that can build it."""
    found = [
        (knl, cast, target)[: len(names)]
        for knl, casts in table.items()
        for cast in casts
        for target in targets
        if ONE_TARGET.get((knl, cast), target) == target
    ]
    ids = ["-".join((knl.term.name, *rest)) for knl, *rest in found]
    return pytest.mark.parametrize(names, found, ids=ids)


@cases(("knl", "cast"), REFUSED)
def test_a_cast_that_changes_what_a_read_sees_is_refused(knl, cast) -> None:
    with pytest.raises(IllegalCast) as caught:
        CASTS[cast](knl)(Schedule(knl, target="c"))
    (local,) = dict(knl.term.temporaries)
    message = str(caught.value)
    assert f"{local}[" in message
    assert " at i=" in message or " at k=" in message


@pytest.mark.parametrize("cast", ["interchange", "tile"])
def test_rows_of_one_scratch_array_cannot_be_interleaved(cast) -> None:
    schedule = CASTS[cast](private_scratch)(Schedule(private_scratch, target="c"))
    with pytest.raises(UnbuildableSchedule, match="is ordered outside"):
        schedule.compiled()


@cases(("knl", "cast", "target"), ACCEPTED, ("c", "opencl"))
def test_an_accepted_cast_gives_the_direct_result(request, knl, cast, target) -> None:
    queue = None
    if target == "opencl":
        context = request.getfixturevalue("cl_ctx")
        queue = pytest.importorskip("pyopencl").CommandQueue(context)
    schedule = CASTS[cast](knl)(Schedule(knl, target=target))
    want = DIRECT[knl](X)
    x = X
    if cast.startswith("batch"):
        x = np.stack([X] * 3, axis=-1)
        want = {name: np.stack([v] * 3, axis=-1) for name, v in want.items()}
    given = {"x": np.ascontiguousarray(x)}
    given |= {name: np.full(v.shape, -7.0) for name, v in want.items()}
    if queue is None:
        schedule.compiled()(**given)
    else:
        import pyopencl.array as cla

        given = {name: cla.to_device(queue, v) for name, v in given.items()}
        schedule.compiled(queue)(**given)
        queue.finish()
        given = {name: v.get() for name, v in given.items()}
    for name, value in want.items():
        np.testing.assert_allclose(given[name], value, rtol=1e-12, atol=1e-12)


# }}}
