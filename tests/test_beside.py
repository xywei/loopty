"""Independent calls run side by side on separate work groups of one launch."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, IllegalCast, Schedule, kernel, program
from loopty.backends.executor import emit_code
from loopty.pipeline.launches import launch_plan


@kernel
def twice(
    x: Arr[Fin[n], Fin[8], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[8], Real],  # noqa: F821
):
    for i, j in y.dom:
        y[i, j] = x[i, j] * 2


@kernel
def bump(
    u: Arr[Fin[m], Fin[4], Real],  # noqa: F821
    v: Arr[Fin[m], Fin[4], Real],  # noqa: F821
):
    for r, c in v.dom:
        v[r, c] = u[r, c] + 1


@program
def two_calls(x, y, u, v):
    twice(x, y)
    bump(u, v)


@kernel
def produce(
    x: Arr[Fin[n], Fin[8], Real],  # noqa: F821
    buf: Arr[Fin[n], Fin[8], Real],  # noqa: F821
):
    for i, j in x.dom:
        buf[i, j] = x[i, j] * 2


@kernel
def read_back(
    buf: Arr[Fin[n], Fin[8], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[8], Real],  # noqa: F821
):
    for i, t in y.dom:
        y[i, t] = buf[i, 7 - t]


@program
def chained_calls(x, y):
    buf = Arr.zeros_like(x)
    produce(x, buf)
    read_back(buf, y)


def placed(share=(5, 3)):
    k = two_calls
    s = Schedule(k, target="opencl").beside(k.twice.i, k.bump.r, share=share)
    return s.on_items(k.twice.j).on_items(k.bump.c)


def test_one_launch_with_the_calls_on_separate_groups():
    plan = launch_plan(placed())
    assert len(plan.launches) == 1
    code = emit_code(placed())
    assert code.count("__kernel void") == 1
    assert "gid(0)" in code and "get_group_id(1)" in code


def test_facts_name_the_independence_and_the_placement():
    s = placed()
    assert s.history[0] == "beside(two_calls.twice.i, two_calls.bump.r, share=(5, 3))"
    kinds = {fact.kind: fact for fact in s.facts()}
    assert kinds["independent"].status is Status.DECIDED
    assert kinds["placement"].status is Status.DECIDED
    assert "slots 0 to 4" in kinds["placement"].statement
    assert "slots 5 to 7" in kinds["placement"].statement
    casts = [f for f in s.facts() if f.kind in ("bijective", "monotone")]
    assert casts and all(f.status is Status.DECIDED for f in casts)
    assert s.tags[next(n for n in s.order if n.startswith("slot"))] == "g.0"


def test_several_loops_on_one_axis_in_one_step():
    k = two_calls
    s = Schedule(k, target="opencl").beside(k.twice.i, k.bump.r)
    both = s.on_items(k.twice.j, k.bump.c)
    assert both.history[-1] == "on_items(two_calls.twice.j, two_calls.bump.c)"
    assert both.tags["j"] == both.tags["c"] == "l.0"
    assert launch_plan(both).launches


def test_calls_of_different_sizes_on_one_axis_name_beside():
    k = two_calls
    s = Schedule(k, target="opencl").on_groups(k.twice.i, k.bump.r)
    ok, reason = s.buildable
    assert not ok
    assert "beside(" in reason


def test_every_call_needs_a_loop_on_each_local_axis():
    # bump's statement runs in no loop on l.0 while twice's does: loopy runs
    # every instruction of a kernel on every hardware axis the kernel uses,
    # so the schedule is unbuildable until bump puts a loop there as well.
    k = two_calls
    s = Schedule(k, target="opencl").beside(k.twice.i, k.bump.r)
    one = s.on_items(k.twice.j)
    ok, reason = one.buildable
    assert not ok
    assert "runs in no loop on" in reason
    assert "every hardware axis the kernel uses" in reason
    both = one.on_items(k.bump.c)
    assert both.buildable[0]


def test_new_loops_are_named_by_handles():
    k = two_calls
    s = Schedule(k, target="opencl").beside(k.twice.i, k.bump.r)
    assert {"block", "slot"} <= set(s.order)
    s.on_items(k.twice.j)  # the calls' inner loops keep their handles


def test_replay_and_retarget_keep_the_step():
    s = placed()
    again = Schedule(s)
    assert again.history == s.history
    assert again.key == s.key


def test_a_dependence_between_the_calls_is_refused_with_a_pair():
    k = chained_calls
    with pytest.raises(IllegalCast) as caught:
        Schedule(k, target="opencl").beside(k.produce.i, k.read_back.i)
    error = caught.value
    assert error.fact.kind == "independent"
    assert error.fact.status is Status.REFUTED
    assert error.witness
    assert "buf[" in str(error)
    assert "run in no order" in str(error)


@pytest.mark.parametrize(
    "build, words",
    [
        (lambda s, k: s.beside(k.twice.i), "two calls or more"),
        (lambda s, k: s.beside(k.twice.i, k.bump.r, share=(1,)), "one number per loop"),
        (lambda s, k: s.beside(k.twice.i, k.bump.r, share=(2, 0)), "positive number"),
        (lambda s, k: s.beside(k.twice.j, k.bump.r), "outermost loop"),
        (lambda s, k: s.beside(k.twice.i, k.twice.i), "named twice"),
        (
            lambda s, k: s.on_groups(k.twice.i).beside(k.twice.i, k.bump.r),
            "carries a tag",
        ),
    ],
)
def test_refusals_in_words(build, words):
    k = two_calls
    with pytest.raises(ValueError, match=words):
        build(Schedule(k, target="opencl"), k)


def test_the_c_target_has_no_groups():
    k = two_calls
    with pytest.raises(ValueError, match="no work groups"):
        Schedule(k).beside(k.twice.i, k.bump.r)


def test_opencl_run_matches_the_program():
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    for share in ((5, 3), (1, 1), (2, 7)):
        run = placed(share).compiled(queue)
        for n, m in ((1, 1), (13, 4), (4, 29)):
            rng = np.random.default_rng(n + m)
            x = rng.normal(size=(n, 8))
            u = rng.normal(size=(m, 4))
            y = ca.zeros(queue, x.shape, x.dtype)
            v = ca.zeros(queue, u.shape, u.dtype)
            run(x=ca.to_device(queue, x), y=y, u=ca.to_device(queue, u), v=v)
            np.testing.assert_array_equal(y.get(), x * 2)
            np.testing.assert_array_equal(v.get(), u + 1)
