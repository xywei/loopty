"""Check warp register reuse in generated CUDA without requiring a GPU."""

import loopy as lp
import pytest
from benchmarks.kernels.fragments import gemm, instruction_shape, launch


@pytest.mark.parametrize("rows,cols", [(1, 1), (1, 4), (2, 1), (2, 2), (4, 4)])
def test_fragment_reuse_in_one_loop(rows, cols):
    opts = dict(warps=2, tiles_m=rows, tiles_n=cols)
    assert launch(64, 128, **opts) == (64 // (rows * cols), 64)
    unit = gemm(64, 128, 12, **opts)
    code = lp.generate_code_v2(unit).device_code()
    assert code.count("for (") == 1 and "if (" not in code
    _, loop = code.split("for (")
    assert loop.count("= A[") == rows
    assert loop.count("= B[") == cols
    assert loop.count("mma.sync.aligned.m8n8k4") == rows * cols
    assert loop.count("C[") == 2 * rows * cols
    assert loop.rindex("mma.sync") < loop.index("C[")


def test_each_fragment_reads_its_row_and_column():
    unit = gemm(
        32, 128, 12, warps=2, tiles_m=2, tiles_n=4, transpose_a=True, transpose_b=True
    )
    entry = unit.default_entrypoint
    assert [arg.shape for arg in entry.args] == [(12, 32), (128, 12), (32, 128)]
    instructions = entry.id_to_insn
    for x in range(2):
        for y in range(4):
            mma = instructions[f"mma_{x}_{y}"]
            assert mma.within_inames == {"block", "tid", "step"} and not mma.predicates
            c0, c1 = f"c_{x}_{y}_0", f"c_{x}_{y}_1"
            assert mma.read_variables == {f"a_{x}", f"b_{y}", c0, c1}
            assert set(mma.assignee_var_names()) == {c0, c1}
            for r, name in enumerate((c0, c1)):
                assert (
                    entry.temporary_variables[name].address_space
                    == lp.AddressSpace.PRIVATE
                )
                init = instructions[f"zero_{x}_{y}_{r}"]
                store = instructions[f"store_{x}_{y}_{r}"]
                assert init.within_inames == store.within_inames == {"block", "tid"}
                assert str(init.assignee) == str(store.expression) == name
                assert init.id in mma.depends_on and mma.id in store.depends_on


@pytest.mark.parametrize(
    "rows,cols,why",
    [
        (True, 1, "tiles_m"),
        (0, 1, "tiles_m"),
        (2, 3, "tiles_n"),
        (1, 2.0, "tiles_n"),
        (4, 1, "m must"),
        (1, 4, "n must"),
    ],
)
def test_unsupported_fragment_sizes(rows, cols, why):
    with pytest.raises(ValueError, match=why):
        gemm(16, 32, 12, warps=2, tiles_m=rows, tiles_n=cols)


@pytest.mark.parametrize(
    "stage_a,stage_b", [(False, False), (True, False), (False, True), (True, True)]
)
def test_rectangular_warp_group_and_shared_panels(stage_a, stage_b):
    # A 2x3 rectangle of warps, each with four 8x8 fragments.
    layout = dict(warps=6, warp_rows=2, tiles_m=2, tiles_n=2)
    assert launch(64, 96, **layout) == (4, 192)
    unit = gemm(
        64, 96, 12, **layout, stage_a=stage_a, stage_b=stage_b, transpose_b=True
    )
    entry = unit.default_entrypoint
    code = lp.generate_code_v2(unit).device_code()
    assert "__launch_bounds__(192)" in code
    assert code.count("for (") == 1
    if not stage_a and not stage_b:
        assert "__syncthreads" not in code and "__shared__" not in code
        return

    insns = entry.id_to_insn
    before, body, after = code.split("__syncthreads()")
    assert "for (" in before and "mma.sync" not in before
    assert body.count("mma.sync") == 4 and "if (" not in body
    assert "panel_" not in after and after.index("}") < after.index("C[")
    expected_fills = set()
    for operand, staged, size in [("a", stage_a, 64), ("b", stage_b, 96)]:
        for index in range(2):
            name = f"{operand}_{index}"
            panel = f"panel_{name}"
            if not staged:
                assert panel not in code
                continue
            expected_fills.add(f"fill_{name}")
            assert f"__shared__ double {panel}[{size}]" in before
            assert f"{name} = {panel}[" in body
            assert insns[f"fill_{name}"].predicates
            assert "ready" in insns[f"load_{name}"].depends_on
    assert insns["ready"].depends_on == expected_fills
    assert insns["release"].depends_on == {
        f"mma_{x}_{y}" for x in range(2) for y in range(2)
    }
    for name in ("ready", "release"):
        barrier = insns[name]
        assert isinstance(barrier, lp.BarrierInstruction)
        assert not barrier.predicates
        assert barrier.synchronization_kind == barrier.mem_kind == "local"
        assert barrier.within_inames == {"block", "tid", "step"}


@pytest.mark.parametrize("rows", [0, -1, True, 2.0, 3, 8])
def test_warp_rows_divide_warps(rows):
    with pytest.raises(ValueError, match="warp_rows"):
        launch(64, 64, warps=4, warp_rows=rows, tiles_m=1, tiles_n=1)


def test_check_block_extents_and_stage_types():
    opts = dict(warps=4, warp_rows=2, tiles_m=2, tiles_n=1)
    with pytest.raises(ValueError, match="m must be a positive multiple of 32"):
        launch(16, 32, **opts)
    with pytest.raises(ValueError, match="n must be a positive multiple of 16"):
        launch(32, 24, **opts)
    for kw in ({"stage_a": 1}, {"stage_b": "yes"}):
        with pytest.raises(ValueError, match="boolean"):
            gemm(32, 32, 8, **opts, **kw)


@pytest.mark.parametrize(
    "warp_rows,stage_a,stage_b",
    [(1, False, False), (1, True, False), (2, False, True), (2, True, True)],
)
def test_single_fragment_at_one_k_step(warp_rows, stage_a, stage_b):
    unit = gemm(
        16,
        32,
        4,
        tiles_m=1,
        tiles_n=1,
        warps=4,
        warp_rows=warp_rows,
        stage_a=stage_a,
        stage_b=stage_b,
    )
    code = lp.generate_code_v2(unit).device_code()
    assert code.count("mma.sync") == 1
    assert code.count("__syncthreads()") == (2 if stage_a or stage_b else 0)
    assert code.count("= A[") == code.count("= B[") == 1
    assert code.count("C[") == 2


@pytest.mark.parametrize("stage", [False, True])
def test_hopper_operand_order_and_fragment_reuse(stage):
    opts = dict(instruction="m16n8k8", warps=4, warp_rows=2, tiles_m=1, tiles_n=2)
    assert launch(64, 96, **opts) == (6, 128)
    unit = gemm(64, 96, 24, **opts, stage_a=stage, stage_b=stage)
    code = lp.generate_code_v2(unit).device_code()
    assert code.count("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64.rn") == 2
    assert code.count("= A[") == code.count("= B[") == 4
    assert code.count("C[") == 8
    assert code.count("__syncthreads()") == (2 if stage else 0)
    mma = unit.default_entrypoint.id_to_insn["mma_0_1"]
    assert "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}" in mma.code
    assert '"+d"(c_0_1_0), "+d"(c_0_1_1), "+d"(c_0_1_2), "+d"(c_0_1_3)' in mma.code
    assert (
        '"d"(a_0_0), "d"(a_0_1), "d"(a_0_2), "d"(a_0_3), "d"(b_1_0), "d"(b_1_1)'
        in mma.code
    )


def test_instruction_shapes_and_bounds():
    assert instruction_shape("m8n8k4") == (8, 8, 4)
    assert instruction_shape("m16n8k8") == (16, 8, 8)
    opts = dict(warps=1, tiles_m=1, tiles_n=1)
    with pytest.raises(ValueError, match="instruction"):
        launch(16, 8, **opts, instruction="bogus")
    with pytest.raises(ValueError, match="m must be a positive multiple of 16"):
        launch(8, 8, **opts, instruction="m16n8k8")
    with pytest.raises(ValueError, match="k must be a positive multiple of 8"):
        gemm(16, 8, 12, **opts, instruction="m16n8k8")
    with pytest.raises(ValueError, match="48 KiB"):
        gemm(
            1024,
            8,
            8,
            warps=16,
            warp_rows=16,
            tiles_m=4,
            tiles_n=1,
            stage_a=True,
            instruction="m16n8k8",
        )
