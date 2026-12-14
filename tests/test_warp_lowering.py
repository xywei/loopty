"""GPU schedules, register ownership and launch bindings without CUDA."""

from dataclasses import replace

import pytest
from examples.steps import step_02 as step

from loopty import Schedule
from loopty.stdlib.fragments import fragment
from loopty.stdlib.warp import WarpSum, exchange


@pytest.fixture(scope="module")
def plan():
    return Schedule(step.dense).rewrite(step.dense.Y, by=step.two_passes, keep=("V",))


@pytest.mark.parametrize(
    ("n", "name", "grid", "threads", "storage"),
    [
        (8, "fused", (1,), 32, 512),
        (16, "fused", (2,), 64, 1024),
        (32, "fused", (4,), 128, 2048),
        (64, "split8", (8, 8), 256, 4096),
        (128, "warp16x16s8c", (8, 8), 256, 16384),
        (256, "warp32x16s8c", (16, 8), 256, 32768),
    ],
)
def test_selected_program(plan, n, name, grid, threads, storage):
    program = step.selected(plan, n)
    assert (program.name, program.grid, program.threads, program.scratch_bytes) == (
        name,
        grid,
        threads,
        storage,
    )
    program.handoff.check().require()
    assert f"void {program.entry}(" in program.source
    assert program.source.count("__syncthreads()") == 1
    launched = []

    class Device:
        @staticmethod
        def RawKernel(code, entry):
            assert code == program.source and entry == program.entry
            return lambda g, b, args: launched.append((g, b, args))

    program.bind(Device, "A", "U", "B", "V", "Y")()
    if name == "fused":
        # The physical warp selects its own tile, but ALL warps must start
        # at reduction term zero, even when several share one block.
        assert "const int warp=0" in program.source
        assert launched == [(grid, (threads,), ("A", "U", "B", "Y"))]
    else:
        assert launched == [
            (grid, (threads,), ("B", "U", "V")),
            (grid, (threads,), ("A", "V", "Y")),
        ]


@pytest.mark.parametrize(("h", "parts"), [(1, 8), (2, 4)])
def test_addition_owners(plan, h, parts):
    _, split, _, _, result = step.gpu_layout(plan, 128, h=h, parts=parts)
    fold = WarpSum(split, result)
    writes = []
    for w in range(parts):
        for lane in range(32):
            for (i, j), other in fold.stores(w, lane):
                assert other == (i, j + 1) and j % 2 == 0
                writes.extend([(i, j), other])
    rows, cols = result.shape
    assert sorted(writes) == [(i, j) for i in range(rows) for j in range(cols)]
    # If every warp publishes but readers skip the block barrier, the
    # first warp could see a partial before it was written.
    unsafe = replace(fold.handoff(), syncs=())
    assert not unsafe.check().ok


def test_non_tensor_update_and_bad_pairs(plan):
    # A warp can own a vector of 64 independent sums in four rows.
    def rectangle(index):
        return fragment((4, 16), lanes=32, slots=2, at=index).repeat(
            (1, 1), axes=(0, 1)
        )

    _, split = step.gpu_sums(plan, 64, 4, 1, "cyclic")
    paired = rectangle(lambda lane, s: (lane // 8, 2 * (lane % 8) + s))
    fold = WarpSum(split, paired)
    source = fold.emit("acc[0][0][0]+=k; acc[0][0][1]+=k*k;")
    assert "mma.sync" not in source and "k*k" in source
    # A bijection can still be unsuitable for vector stores.
    striped = rectangle(lambda lane, s: (lane // 8, lane % 8 + 8 * s))
    assert striped.accesses.bijective
    with pytest.raises(ValueError, match="adjacent columns"):
        WarpSum(split, striped)
    with pytest.raises(ValueError, match="complete chunks"):
        WarpSum(replace(split, extent=63), paired)


def test_refuse_unsupported_and_oversized_plans(plan):
    with pytest.raises(ValueError, match="factored"):
        step.gpu_program(Schedule(step.dense), 64)
    with pytest.raises(ValueError, match="panel"):
        step.gpu_program(plan, 64, parts=2, fused=True)
    with pytest.raises(ValueError, match="48 KiB"):
        step.gpu_program(plan, 256, tile=(32, 16), parts=16)
    _, split, left, right, out = step.gpu_layout(plan, 128, h=2)
    with pytest.raises(ValueError, match="whole tiles"):
        step.split_source(64, split, left, right, out)
    with pytest.raises(ValueError, match="matching FP64"):
        step.split_source(128, split, right, left, out)
    with pytest.raises(ValueError, match="outside"):
        exchange("panel", ((0, 1),))


def test_staged_program_uses_no_scratch(plan):
    small = step.gpu_program(plan, 8)
    assert small.entry == "stage" and not small.handoff.events
    assert small.scratch_bytes == 0
    assert "__syncthreads" not in small.source


def test_tuning_space_keeps_old_order(plan):
    names = [c.name for c in step.candidates(plan, 128, wide=True)]
    assert names == ["staged", "fused", "split2", "split4", "split8", "split16"] + [
        f"warp{rows}x16s{p}{suffix}"
        for rows in (16, 32)
        for p in (4, 8)
        for suffix in ("", "c")
    ]
