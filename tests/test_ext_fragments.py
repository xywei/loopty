"""Check warp register reuse in generated CUDA without requiring a GPU."""

import loopy as lp
import pytest

from loopty.loopy_ext.fragments import gemm, launch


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
