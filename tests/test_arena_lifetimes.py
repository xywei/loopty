"""Two buffers of a pipeline share bytes only while one of them is not in use.

Each pipeline runs twice from compiled C: as Loopty plans it, and with every
buffer in its own memory. Issues #801, #802 and #814.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, Schedule, kernel, program, reduce_sum
from loopty.pipeline.arena import (
    BufferSpec,
    IndexView,
    LoopStage,
    Pipeline,
    ReshapeView,
    SliceRef,
    Stage,
    SubView,
    pipeline_from_program,
)

# {{{ kernels


@kernel
def double(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    for i in p.dom:
        q[i] = 2 * p[i]


@kernel
def add(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    for i in p.dom:
        q[i] += p[i]


@kernel
def inner(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    for i in p.dom:
        if i >= 1:
            q[i] = 3 * p[i]


@kernel
def flip(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    """The cells of ``p``, all three of them, in the other order."""
    for i in p.dom:
        for j in q.dom:
            if i + j == 2:
                q[j] = p[i]


@kernel
def reset_and_add(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    for i in p.dom:
        q[i] = 0
        q[i] += 5 * p[i]


@kernel
def scatter(p: Arr[Fin[n], Real], at: Arr[Fin[n], Fin[n]], q: Arr[Fin[n], Real]):
    for i in p.dom:
        q[at[i]] = p[i]


@kernel
def put(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real], at: Nat):
    for i in p.dom:
        if i == at:
            q[i] = p[i]


@kernel
def total(rows: Arr[Fin[m], Fin[n], Real], q: Arr[Fin[n], Real], last: Nat):
    for j in q.dom:
        q[j] = reduce_sum(rows[r, j] for r in rows.dom if r <= last)


@kernel
def collect(rows: Arr[Fin[m], Fin[n], Real], q: Arr[Fin[n], Real]):
    for j in q.dom:
        q[j] += reduce_sum(rows[r, j] for r in rows.dom)


@kernel
def spread(p: Arr[Fin[n], Real], rows: Arr[Fin[m], Fin[n], Real]):
    for r, j in rows.dom:
        rows[r, j] = (r + 1) * p[j]


# }}}


# {{{ planned and apart


class Apart(Pipeline):
    """The same pipeline with every buffer in use from start to end."""

    def liveness_intervals(self) -> dict[str, tuple[int, int]]:
        last = len(self._flat_stages) - 1
        return {name: (0, last) for name in self._scratch_specs}


def apart(pipe: Pipeline) -> Pipeline:
    return Apart(
        pipe.name, pipe.stages, inputs=pipe._input_specs, outputs=pipe._output_specs,
        buffers=pipe._scratch_specs, size_hints=pipe.size_hints,
    )


X = np.array([1.0, 2.0, 3.0])
VECTOR = ((3,), np.float64)
ZEROS = BufferSpec(shape=(3,), dtype=np.float64, zero_init=True)


def outputs(pipe: Pipeline, junk: bool = True, **given: Any) -> list[np.ndarray]:
    """The outputs of two runs. The second finds what the first left in the arena."""
    given = {"x": X, **given}
    call = pipe.compile_c(opt_level=1)
    results = []
    if junk and call.arena_plan is not None:
        given["arena"] = np.full(call.arena_bytes + 64, 77, dtype=np.uint8)
    for _ in range(2):
        out = call.run(**given, **{n: np.zeros(3) for n in pipe.outputs})
        results += [out[name].copy() for name in pipe.outputs]
    return results


def check(pipe: Pipeline, junk: bool = True, **given: Any) -> list[np.ndarray]:
    planned = outputs(pipe, junk, **given)
    for one, other in zip(planned, outputs(apart(pipe), junk, **given), strict=True):
        np.testing.assert_array_equal(one, other)
    return planned


def pipeline(stages: list[Any], buffers: Any = (), **more: Any) -> Pipeline:
    more.setdefault("inputs", {"x": VECTOR})
    return Pipeline("f", stages, outputs={"y": VECTOR}, buffers=buffers, **more)


def shares(pipe: Pipeline, one: str, other: str) -> bool:
    plan = pipe.plan_arena(sizes={"n": 3})
    a, b = plan.allocations[one], plan.allocations[other]
    return a.offset < b.offset + b.nbytes and b.offset < a.offset + a.nbytes


# }}}


# {{{ the two issues


@program
def late_zeros(x, y):
    a = Arr.zeros_like(x)
    double(x, a)
    double(a, y)
    b = Arr.zeros_like(x)
    add(y, b)
    double(b, y)


@pytest.mark.parametrize("sizes", [None, {"n": 3}])
def test_a_buffer_that_starts_as_zeros(sizes: Mapping[str, int] | None) -> None:
    pipe = pipeline_from_program(late_zeros)
    out = pipe.compile_c(sizes=sizes).run(x=X, y=np.zeros(3))["y"]
    np.testing.assert_array_equal(out, [8, 16, 24])
    assert pipe.liveness_intervals() == {"a": (0, 1), "b": (0, 3)}


def rows_of_a_loop(count: int | str = 2, rows: Any = (2, 3)) -> Pipeline:
    return pipeline(
        [
            LoopStage("k", count, [
                Stage(double, {"p": "x", "q": "a"}),
                Stage(double, {"p": "a", "q": "b"}),
                Stage(double, {"p": "b", "q": IndexView("rows", "k")}),
                Stage(total, {"rows": "rows", "q": "y", "last": "k"}),
            ])
        ],
        {"rows": (rows, np.float64)},
    )


def test_a_buffer_that_a_loop_fills_row_by_row() -> None:
    pipe = rows_of_a_loop()
    np.testing.assert_array_equal(check(pipe, junk=False)[0], [16, 32, 48])
    assert pipe.liveness_intervals()["rows"] == (0, 3)
    assert shares(pipe, "a", "b") is False


# }}}


# {{{ more of the same kind


def test_zeros_under_a_partial_write() -> None:
    """``c`` is written first, but not its cell 0, which stays the zero."""
    pipe = pipeline(
        [
            Stage(double, {"p": "x", "q": "a"}),
            Stage(double, {"p": "a", "q": "b"}),
            Stage(inner, {"p": "b", "q": "c"}),
            Stage(double, {"p": "c", "q": "y"}),
        ],
        {"c": ZEROS},
    )
    np.testing.assert_array_equal(check(pipe)[0], [0, 48, 72])
    assert pipe.liveness_intervals()["c"] == (0, 3)


def test_zeros_that_are_all_written_first_need_no_time() -> None:
    pipe = pipeline(
        [
            Stage(double, {"p": "x", "q": "a"}),
            Stage(double, {"p": "a", "q": "b"}),
            Stage(double, {"p": "b", "q": "c"}),
            Stage(double, {"p": "c", "q": "y"}),
        ],
        {"c": ZEROS},
    )
    check(pipe)
    assert shares(pipe, "a", "c")


def test_a_cell_per_round() -> None:
    """Each round writes one cell of ``c`` and then reads all of them."""
    pipe = pipeline(
        [
            Stage(double, {"p": "x", "q": "a"}),
            LoopStage("k", 3, [
                Stage(double, {"p": "x", "q": "b"}),
                Stage(add, {"p": "x", "q": "b"}),
                Stage(put, {"p": "b", "q": "c", "at": "k"}),
                Stage(double, {"p": "c", "q": "y"}),
            ]),
        ],
        {"c": ZEROS},
    )
    np.testing.assert_array_equal(check(pipe)[0], [6, 12, 18])
    assert pipe.liveness_intervals()["c"] == (0, 4)


def test_a_write_through_an_index_array() -> None:
    """isl does not know which cells are written, so a zero may be read."""
    pipe = pipeline(
        [
            Stage(double, {"p": "x", "q": "a"}),
            Stage(double, {"p": "a", "q": "b"}),
            Stage(scatter, {"p": "b", "at": "at", "q": "c"}),
            Stage(double, {"p": "c", "q": "y"}),
        ],
        {"c": ZEROS},
        inputs={"x": VECTOR, "at": ((3,), np.int64)},
    )
    assert pipe.liveness_intervals()["c"] == (0, 3)


def test_an_accumulation_over_rounds() -> None:
    pipe = pipeline(
        [
            LoopStage("k", 3, [
                Stage(double, {"p": "x", "q": "a"}),
                Stage(double, {"p": "a", "q": "b"}),
                Stage(add, {"p": "b", "q": "c"}),
                Stage(double, {"p": "c", "q": "y"}),
            ]),
        ],
        {"c": ZEROS},
    )
    np.testing.assert_array_equal(check(pipe)[0], [24, 48, 72])


def test_a_buffer_read_before_anything_is_written_to_it() -> None:
    """Without ``zero_init`` its value is what the arena had, as in own memory."""
    pipe = pipeline([
        Stage(double, {"p": "x", "q": "a"}),
        Stage(double, {"p": "a", "q": "b"}),
        Stage(add, {"p": "b", "q": "c"}),
        Stage(double, {"p": "c", "q": "d"}),
        Stage(double, {"p": "d", "q": "y"}),
    ])
    check(pipe, junk=False)
    assert pipe.liveness_intervals()["c"] == (0, 4)


def test_an_inner_loop_over_rows() -> None:
    pipe = pipeline(
        [
            LoopStage("k", 2, [
                Stage(double, {"p": "x", "q": "a"}),
                LoopStage("r", 2, [
                    Stage(double, {"p": "a", "q": "b"}),
                    Stage(double, {"p": "b", "q": IndexView("rows", "r")}),
                ]),
                Stage(collect, {"rows": "rows", "q": "y"}),
            ]),
        ],
        {"rows": ((2, 3), np.float64)},
    )
    np.testing.assert_array_equal(check(pipe)[0], [32, 64, 96])
    lives = pipe.liveness_intervals()
    # every round of the outer loop writes all rows again before it reads them
    assert lives["rows"] == (1, 3) and lives["b"] == (1, 2)


def test_a_loop_that_may_have_no_rounds() -> None:
    """The zeros are read after the loop if it has none."""
    pipe = pipeline(
        [
            Stage(double, {"p": "x", "q": "a"}),
            Stage(double, {"p": "a", "q": "y"}),
            LoopStage("k", "K", [Stage(double, {"p": "x", "q": "c"})]),
            Stage(double, {"p": "c", "q": "y"}),
        ],
        {"c": ZEROS},
    )
    np.testing.assert_array_equal(check(pipe, K=0)[0], [0, 0, 0])
    np.testing.assert_array_equal(check(pipe, K=2)[0], [4, 8, 12])


def test_a_slice_of_the_pipeline() -> None:
    """After ``prune_dead_slices`` a stage may write only a part of its buffer."""
    pipe = pipeline(
        [
            Stage(double, {"p": "x", "q": "a"}),
            Stage(double, {"p": "a", "q": "b"}),
            Stage(double, {"p": "b", "q": "c"}),
            Stage(add, {"p": "a", "q": "c"}),
            Stage(double, {"p": "c", "q": "y"}),
        ],
        {"c": ZEROS},
    )
    whole = check(pipe)[0]
    pruned, _report = pipe.prune_dead_slices({"y": {0: (1, 3)}})
    np.testing.assert_array_equal(check(pruned)[0][1:], whole[1:])


# }}}


# {{{ slices of a pipeline with loops


def rows_then_loop(count: int | str) -> Pipeline:
    return pipeline(
        [
            Stage(double, {"p": "x", "q": "a"}),
            Stage(spread, {"p": "a", "rows": "rows"}),
            LoopStage("k", count, [
                Stage(add, {"p": IndexView("rows", "k"), "q": "c"}),
            ]),
            Stage(add, {"p": "c", "q": "y"}),
        ],
        {"rows": ((3, 3), np.float64), "c": ZEROS},
        size_hints={"K": 3} if count == "K" else None,
    )


@pytest.mark.parametrize("count", [3, "K"])
@pytest.mark.parametrize("demand", [(0, 3), (1, 3)])
def test_a_slice_keeps_what_every_round_reads(
    count: int | str, demand: tuple[int, int]
) -> None:
    """Only the last row of ``rows`` used to be computed, the last round's."""
    pipe = rows_then_loop(count)
    pruned, _report = pipe.prune_dead_slices({"y": {0: demand}})
    for rounds in [3] if count == 3 else [0, 1, 3]:
        given = {} if count == 3 else {"K": rounds}
        whole = check(pipe, **given)[0]
        np.testing.assert_array_equal(whole, sum(range(rounds + 1)) * 2 * X)
        first = slice(*demand)
        np.testing.assert_array_equal(check(pruned, **given)[0][first], whole[first])


@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_a_slice_of_a_loop_without_rounds(rounds: int) -> None:
    """The last round, which is taken out of the loop, ran even if there was none."""
    pipe = pipeline(
        [
            Stage(add, {"p": "x", "q": "c"}),
            LoopStage("k", "K", [
                Stage(double, {"p": "c", "q": "b"}),
                Stage(flip, {"p": "b", "q": "c"}),
            ]),
            Stage(double, {"p": "c", "q": "y"}),
        ],
        {"c": ZEROS},
        size_hints={"K": 3},
    )
    pruned, _report = pipe.prune_dead_slices({"y": {0: (0, 1)}})
    whole, some = check(pipe, K=rounds)[0], check(pruned, K=rounds)[0]
    assert some[0] == whole[0] == [2, 12, None, 48][rounds]


def test_a_slice_keeps_the_rounds_that_carry_a_value() -> None:
    """Only the rows asked for ran, on a ``y`` that held nothing before them."""

    @kernel
    def running(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):  # noqa: F821
        for i in q.dom:
            if i > 0:
                q[i] = q[i - 1] + p[i]

    pipe = pipeline(
        [Stage(double, {"p": "x", "q": "y"}), Stage(running, {"p": "x", "q": "y"})], {},
    )
    pruned, _report = pipe.prune_dead_slices({"y": {0: (2, 3)}})
    assert check(pruned)[0][2] == check(pipe)[0][2]


def test_a_slice_keeps_what_a_condition_leaves_alone() -> None:
    @kernel
    def large(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):  # noqa: F821
        for i in q.dom:
            if p[i] > 2:
                q[i] = 0

    pipe = pipeline(
        [Stage(double, {"p": "x", "q": "y"}), Stage(large, {"p": "x", "q": "y"})], {},
    )
    pruned, _report = pipe.prune_dead_slices({"y": {0: (0, 2)}})
    np.testing.assert_array_equal(check(pruned)[0][:2], check(pipe)[0][:2])


def test_a_slice_of_a_loop_in_a_loop() -> None:
    """The kernels of an inner loop have to keep the sizes they are called with."""
    pipe = pipeline(
        [
            LoopStage("k", 2, [
                LoopStage("r", 2, [
                    Stage(double, {"p": "x", "q": IndexView("rows", "r")}),
                ]),
                Stage(collect, {"rows": "rows", "q": "b"}),
                Stage(flip, {"p": "b", "q": "c"}),
                Stage(add, {"p": "c", "q": "y"}),
            ]),
        ],
        {"rows": replace(ZEROS, shape=(3, 3)), "b": ZEROS},
    )
    pruned, _report = pipe.prune_dead_slices({"y": {0: (0, 1)}})
    assert check(pruned)[0][0] == check(pipe)[0][0] == 36


# }}}


# {{{ OpenCL


def test_opencl_uses_the_same_plan() -> None:
    cl = pytest.importorskip("pyopencl")
    try:
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error:
        pytest.skip("no OpenCL device")
    if not queue.device.double_fp_config:
        pytest.skip("no FP64 device")
    zeros = pipeline_from_program(late_zeros).compile_opencl(queue, sizes={"n": 3})
    rows = rows_of_a_loop().compile_opencl(queue)
    for call, want in ((zeros, [8, 16, 24]), (rows, [16, 32, 48])):
        for _ in range(2):
            y = np.zeros(3)
            out = call.run(x=X, y=y)
            np.testing.assert_array_equal(out["y"], want)


# }}}


# {{{ what must still share


def chain() -> list[Any]:
    return [
        Stage(double, {"p": "x", "q": "a"}),
        Stage(double, {"p": "a", "q": "b"}),
        Stage(double, {"p": "b", "q": "c"}),
        Stage(double, {"p": "c", "q": "y"}),
    ]


@pytest.mark.parametrize("symbolic", [False, True])
@pytest.mark.parametrize("count", [None, 2, "K"])
def test_a_chain_shares(symbolic: bool, count: int | str | None) -> None:
    stages = chain()
    if count is not None:
        stages = [LoopStage("k", count, stages)]
    shape = (("n",), np.float64) if symbolic else VECTOR
    pipe = Pipeline("f", stages, inputs={"x": shape}, outputs={"y": shape})
    check(pipe, junk=not symbolic, **({"K": 2} if count == "K" else {}))
    assert shares(pipe, "a", "c") and not shares(pipe, "a", "b")


def test_a_kernel_that_clears_its_buffer_first_shares() -> None:
    stages = chain()
    stages[2] = Stage(reset_and_add, {"p": "b", "q": "c"})
    pipe = pipeline([LoopStage("k", 2, stages)])
    check(pipe)
    assert shares(pipe, "a", "c")


@pytest.mark.parametrize(
    "view",
    [
        IndexView("rows", "k"),
        SliceRef("rows", "k * 3"),
        SubView("rows", "3 * k", (3,)),
        "rows + 3 * k",
    ],
    ids=["index", "slice", "sub", "text"],
)
def test_a_row_that_only_its_own_round_reads_shares(view: Any) -> None:
    pipe = pipeline(
        [
            LoopStage("k", 2, [
                Stage(double, {"p": "x", "q": "a"}),
                Stage(double, {"p": "a", "q": "b"}),
                Stage(double, {"p": "b", "q": view}),
                Stage(double, {"p": view, "q": "y"}),
            ]),
        ],
        {"rows": ((2, 3), np.float64)},
    )
    check(pipe)
    assert shares(pipe, "a", "rows")


def test_a_reshaped_buffer_shares() -> None:
    pipe = pipeline(
        [
            Stage(double, {"p": "x", "q": "a"}),
            Stage(spread, {"p": "a", "rows": "rows"}),
            Stage(double, {"p": ReshapeView("rows", (6,)), "q": "line"}),
            Stage(double, {"p": SubView("line", 3, (3,)), "q": "y"}),
        ],
        {"rows": ((2, 3), np.float64)},
    )
    np.testing.assert_array_equal(check(pipe)[0], [16, 32, 48])
    assert shares(pipe, "a", "line")


def test_a_split_kernel_shares() -> None:
    split = Schedule(double).split(double.i, 2)
    stages = chain()
    stages[2] = Stage(split, {"p": "b", "q": "c"})
    pipe = pipeline([LoopStage("k", 2, stages)])
    check(pipe)
    assert shares(pipe, "a", "c")


# }}}


# {{{ random pipelines


def random_pipeline(seed: int) -> Pipeline:
    pick = random.Random(seed)
    names = ["a", "b", "c", "d"]
    zeros = {name: ZEROS for name in names if pick.random() < 0.6}
    rows = BufferSpec(shape=(3, 3), dtype=np.float64, zero_init=pick.random() < 0.7)
    ready = ["x", *zeros]

    def stage(loop: str | None) -> Stage:
        source, target = pick.choice(ready), pick.choice([*names, *names, "y"])
        if target == source:
            target = "y"
        kind = pick.random()
        at = loop if loop is not None and pick.random() < 0.8 else pick.randrange(3)
        if kind < 0.15 and rows.zero_init:
            return Stage(collect, {"rows": "rows", "q": target})
        if kind < 0.3:
            return Stage(double, {"p": source, "q": IndexView("rows", at)})
        if kind < 0.4 and rows.zero_init:
            return Stage(double, {"p": IndexView("rows", at), "q": target})
        if kind < 0.45:
            return Stage(spread, {"p": source, "rows": "rows"})
        if target in ready or target == "y":
            if kind < 0.6:
                return Stage(add, {"p": source, "q": target})
            if kind < 0.7:
                return Stage(inner, {"p": source, "q": target})
            if kind < 0.8:
                return Stage(put, {"p": source, "q": target, "at": at})
        if loop is None and target not in ready and target != "y":
            ready.append(target)
        return Stage(pick.choice([double, reset_and_add]), {"p": source, "q": target})

    stages: list[Any] = []
    for number in range(pick.randrange(2, 5)):
        if pick.random() < 0.5:
            stages.append(stage(None))
            continue
        var = f"k{number}"
        body: list[Any] = [stage(var) for _ in range(pick.randrange(1, 5))]
        if pick.random() < 0.3:
            at = pick.randrange(len(body) + 1)
            body.insert(at, LoopStage("r", 2, [stage("r"), stage("r")]))
        stages.append(LoopStage(var, pick.choice([1, 2, 3]), body))
    stages.append(Stage(add, {"p": pick.choice(ready), "q": "y"}))
    used = {**zeros, "rows": rows}
    return pipeline(stages, used)


@pytest.mark.parametrize("seed", range(12))
def test_random_pipelines(seed: int) -> None:
    pipe = random_pipeline(seed)
    check(pipe, junk=False)


# }}}
