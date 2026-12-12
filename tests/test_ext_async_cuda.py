"""Inspect async CUDA without a GPU, including the prologue and drain."""

import re
from dataclasses import replace

import numpy as np
import pymbolic as pm
import pytest

from loopty.loopy_ext.async_cuda import source
from loopty.loopy_ext.async_program import AsyncProgram


@pytest.mark.parametrize("depth,stages", [(8, 1), (8, 2), (16, 3)])
def test_flat_grid_and_one_tile_drain(depth, stages):
    p = AsyncProgram(256, 192, depth, depth, stages, depth + 2, 72, stages - 1)
    code = source(p)
    assert "__launch_bounds__(128) mma_gemm(" in code
    assert "blockIdx.y" not in code
    assert "(blockIdx.x / (N / 64)) * 128" in code
    assert "(blockIdx.x % (N / 64)) * 64" in code
    assert f"DEPTH = {depth}, S = {stages}" in code
    assert f"saPitch = {depth + 2}, sbPitch = 72" in code
    assert "extern __shared__ __align__(16) double pool[]" in code
    assert "pool + S * 128 * saPitch" in code
    assert "cp.async.cg.shared.global [%0], [%1], 16;" in code
    assert "q < steps + S - 1" in code
    for operand in ("A", "B"):
        row, col = p.cuda_coords(operand)
        assert f"int row = {row}, col = {col};" in code
        assert f"r < {p.rounds(operand)};" in code
    before, compute, after = code.split("__syncthreads();")
    assert before.count("if (q < steps)") == 2
    # The commit sits outside both guards, including for empty groups.
    copies, wait = before.split("cp.async.commit_group;")
    assert copies.count("{") == copies.count("}") + 2  # kernel and q loop
    assert wait.index("if (q < S - 1) continue;") < wait.index("cp.async.wait_group")
    assert f'"n"({stages - 1})' in wait
    assert "mma.sync.aligned.m16n8k8" in compute
    assert "C[" in after


def test_source_renders_checked_actions_and_offsets():
    base = AsyncProgram(128, 64, 48, 16, 3, 16, 64, 2)
    actions = ("copy_b", "copy_a", *base.actions[2:])
    code = source(replace(base, actions=actions, wait_groups=0, slot_offset=4))
    assert code.index("transfer_pair(&sb") < code.index("transfer_pair(&sa")
    assert 'cp.async.wait_group %0;" :: "n"(0)' in code
    assert "slot = (q + 4) % S" in code
    with pytest.raises(ValueError, match="barriers"):
        source(replace(base, actions=base.actions[:-1]))
    with pytest.raises(ValueError, match="32-bit"):
        source(replace(base, m=2**30))


@pytest.mark.parametrize("depth", [8, 16])
def test_rendered_copy_coords_for_every_thread(depth):
    program = AsyncProgram(128, 64, depth, depth, 2, depth + 2, 72, 1)
    expressions = re.findall(r"int row = ([^,]+), col = ([^;]+);", source(program))
    for operand, (row, col) in zip(("A", "B"), expressions, strict=True):
        # These indices use only nonnegative integers, so C truncation is floor.
        r, t = np.indices((program.rounds(operand), 128))
        env = {"t": t, "r": r}
        emitted = tuple(
            pm.evaluate(pm.parse(expr.replace("/", "//")), env) for expr in (row, col)
        )
        expected = np.array(
            [
                [
                    program.copy_coords(operand, thread, iteration)
                    for thread in range(128)
                ]
                for iteration in range(program.rounds(operand))
            ]
        )
        np.testing.assert_array_equal(np.stack(emitted, axis=-1), expected)
