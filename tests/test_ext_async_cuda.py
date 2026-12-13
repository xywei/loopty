"""Inspect async CUDA without a GPU, including the prologue and drain."""

import re
from dataclasses import replace

import numpy as np
import pymbolic as pm
import pytest
from benchmarks.kernels.async_cuda import source
from benchmarks.kernels.async_program import AsyncProgram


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


def _evaluate(expr, **values):
    # All divisions in these shared-memory coordinates have nonnegative operands.
    return pm.evaluate(pm.parse(expr.replace("/", "//")), values)


@pytest.mark.parametrize("depth", [8, 16])
@pytest.mark.parametrize("swizzle", [(), ("A",), ("B",), ("A", "B")])
def test_panel_transfers_reach_every_fragment(depth, swizzle):
    program = AsyncProgram(128, 64, depth, depth, 2, depth, 64, 1, swizzle=swizzle)
    code = source(program)
    for operand, shape, registers in (("A", (128, depth), 4), ("B", (depth, 64), 2)):
        panel = "s" + operand.lower()
        # Place unique IDs into the emitted shared addresses as 16-byte pairs.
        pair = re.search(rf"transfer_pair\(&{panel}\[q % S\]\[row\]\[([^\]]+)\]", code)
        assert pair
        rows, cols = np.indices(shape)
        row, col = rows[:, ::2], cols[:, ::2]
        dst = _evaluate(pair[1], row=row, col=col)
        np.testing.assert_array_equal(dst, program.shared_col(operand, row, col))
        assert np.all((0 <= dst) & (dst < shape[1]) & (dst % 2 == 0))
        assert bool(np.any(dst != col)) == (operand in swizzle)
        logical = np.arange(rows.size).reshape(shape)
        shared = np.full(shape, -1)
        for offset in (0, 1):
            shared[row, dst + offset] = logical[row, col + offset]
        assert np.all(shared >= 0)

        # Replay the consumer expressions for all warps, lanes, K slices,
        # register tiles and FP64 fragment elements. Compare against the
        # logical m16n8k8 PTX coordinates before any shared permutation.
        read = re.search(rf"= {panel}\[slot\]\[([^\]]+)\]\[([^\]]+)\]", code)
        assert read
        t, step, x, r = np.indices((128, depth // 8, 4, registers))
        lane = t % 32
        i = 64 * (t // 64) + lane // 4
        j = 32 * ((t // 32) % 2) + lane // 4
        k0 = step * 8
        env = dict(i=i, j=j, k0=k0, lane=lane, x=x, r=r)
        actual = shared[_evaluate(read[1], **env), _evaluate(read[2], **env)]
        if operand == "A":
            expected = logical[i + 16 * x + 8 * (r % 2), k0 + lane % 4 + 4 * (r // 2)]
        else:
            expected = logical[k0 + lane % 4 + 4 * r, j + 8 * x]
        np.testing.assert_array_equal(actual, expected)


def test_realization_checks_emitted_protocol():
    from benchmarks.kernels.async_cuda import check_realization

    p = AsyncProgram(128, 64, 48, 16, 3, 16, 64, 2)
    code = source(p)
    wait = next(line for line in code.splitlines() if "cp.async.wait" in line)
    barrier = "    __syncthreads();"
    for bad in (
        code.replace(wait, ""),
        code.replace(wait, wait.replace('"n"(2)', '"n"(3)')),
        code.replace(f"{wait}\n{barrier}", f"{barrier}\n{wait}"),
        code.replace(barrier, "", 1),
        code.replace(barrier, "    __syncwarp();"),
        code.replace("q + 1", "q + 2"),
        code.replace("m16n8k8", "m16n8k16"),
        code.replace("f64.f64.f64.f64.rn", "f64.f64.f64.f64.rz"),
        code.replace("[%1], 16;", "[%1], 8;"),
        code.replace("transfer_pair(&sb", "transfer_pair(&sa"),
        code.replace("steps + S - 1", "steps"),
    ):
        assert bad != code
        with pytest.raises(ValueError, match="CUDA panel realization"):
            check_realization(p, bad)


def test_source_checks_renderer_even_when_program_is_valid(monkeypatch):
    from benchmarks.kernels import async_cuda

    p = AsyncProgram(128, 64, 48, 16, 3, 16, 64, 2)
    action = async_cuda._action
    monkeypatch.setattr(
        async_cuda,
        "_action",
        lambda p, name: "" if name == "release" else action(p, name),
    )
    with pytest.raises(ValueError, match="copy-group order"):
        source(p)
