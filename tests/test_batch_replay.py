# ruff: noqa: F821
"""A step that takes the earlier ones again, after ``batch`` or ``fold_symmetric``."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from loopty import (
    Arr,
    Complex,
    DType,
    Fin,
    Real,
    Schedule,
    dims,
    emit_code,
    kernel,
    reduce_sum,
)
from loopty.pipeline.arena import Stage
from loopty.pipeline.stage_rewrites import source_term, with_term

n, m = dims("n m")
T = DType("T", kind="floating")


@kernel
def matvec(a: Arr[Fin[n], Fin[m], Real], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] * x[j] for j in x.dom)


@kernel
def generic(a: Arr[Fin[n], Fin[m], T], x: Arr[Fin[m], T], y: Arr[Fin[n], T]):
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] * x[j] for j in x.dom)


@kernel
def rotated(z: Arr[Fin[n], Complex], y: Arr[Fin[n], Complex]):
    for i in y.dom:
        y[i] = 1j * z[i]


def batched(knl=matvec, target="c"):
    return Schedule(knl, target=target).batch("rhs", 3, shared_arrays=("a",))


def compare(schedule, dtype=np.float64) -> None:
    rng = np.random.default_rng(1)
    for rows in (0, 1, 5):
        a = rng.normal(size=(rows, 4)).astype(dtype)
        x = rng.normal(size=(4, 3)).astype(dtype)
        y = np.ones((rows, 3), dtype)
        schedule.compiled()(a=a, x=x, y=y)
        near = 1e-4 if dtype == np.float32 else 1e-12
        np.testing.assert_allclose(y, a @ x, rtol=near)


def test_retarget_after_batch() -> None:
    there = batched().retarget("opencl")
    assert there.target == "opencl"
    assert there.history == batched().history
    assert emit_code(there) == emit_code(batched(target="opencl"))
    compare(there.retarget("c"))


def test_precision_after_batch() -> None:
    schedule = batched().precision("fp32")
    assert "double" not in emit_code(schedule)
    compare(schedule, np.float32)


def test_loop_steps_after_batch_are_taken_again() -> None:
    schedule = batched()
    schedule = schedule.parallel(matvec.i).simd(schedule.source.rhs)
    for made in (
        Schedule(schedule, target="c"),
        schedule.precision("fp64"),
    ):
        assert made.history[: len(schedule.history)] == schedule.history
        compare(made)
    assert "omp parallel for" in emit_code(schedule.precision("fp32"))
    split = batched().split(matvec.i, 4)
    compare(split.retarget("opencl").retarget("c"))


def test_the_batched_kernel_is_not_batched_again() -> None:
    kernel_ = batched().source
    compare(Schedule(kernel_, target="opencl").retarget("c"))


def test_batch_then_batch() -> None:
    twice = batched().batch("time", 2)
    assert emit_code(twice.retarget("opencl")) == emit_code(
        batched(target="opencl").batch("time", 2)
    )


def test_a_type_chosen_after_batch() -> None:
    compare(batched(generic).specialize({T: np.float32}), np.float32)


def test_split_complex_then_batch() -> None:
    schedule = Schedule(rotated, target="c").split_complex().batch("rhs", 2)
    assert emit_code(schedule.retarget("cuda").retarget("c")) == emit_code(schedule)


@pytest.mark.parametrize("step", ["retarget", "precision"])
def test_after_fold_symmetric(step) -> None:
    folded = Schedule(matvec, target="c").fold_symmetric(matvec.j)
    made = folded.retarget("opencl") if step == "retarget" else folded.precision("fp32")
    assert made.history == folded.history
    assert len(made.term.stmts) == len(folded.term.stmts)


def test_a_batched_stage_of_a_pipeline_gets_another_kernel() -> None:
    schedule = batched().split(matvec.i, 4)
    stage = Stage(schedule, args={"a": "a", "x": "x", "y": "y"})
    new = dataclasses.replace(source_term(stage), name="renamed")
    made = with_term(stage, new, "a new name").schedule
    assert made.history == ("split(matvec.i, 4)",)
    compare(made)
