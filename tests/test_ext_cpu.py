"""CPU GEMM, including separate FP64 rounding and both edge tiles."""

import loopy as lp
import numpy as np
import pytest

from loopty.loopy_ext.cpu import gemm


@pytest.mark.parametrize("pack", [False, True])
@pytest.mark.parametrize(
    "m,n,k,rows,width", [(1, 1, 1, 3, 2), (5, 7, 9, 2, 4), (4, 16, 3, 4, 8)]
)
def test_ordered_product(m, n, k, rows, width, pack):
    unit = gemm(m, n, k, rows=rows, width=width, pack=pack)
    rng = np.random.default_rng(42)
    a, b = rng.normal(size=(m, k)), rng.normal(size=(k, n))
    expected = np.zeros((m, n))
    for s in range(k):
        expected += a[:, s, None] * b[None, s, :]
    _, (result,) = unit.executor()(A=a, B=b)
    np.testing.assert_array_equal(result, expected)


def test_pack_once_for_all_rows():
    unit = gemm(7, 11, 3, rows=2, width=4, pack=True)
    kernel = unit.default_entrypoint
    fill = kernel.id_to_insn["fill"]
    update = kernel.id_to_insn["accumulate"]
    assert fill.within_inames == {"tile_c", "s", "lane"}
    assert update.within_inames == {"tile_c", "tile_r"}
    assert fill.id in update.depends_on
    assert update.read_variables == {"A", "panel"}
    assert kernel.temporary_variables["panel"].shape == (3, 4)
    code = lp.generate_code_v2(unit).device_code()
    assert code.index("tile_c = 0") < code.index("B[") < code.index("tile_r = 0")
    assert (
        code.index("vec acc1")
        < code.index("for (int t")
        < code.index("out_1_3 = acc1[3]")
        < code.index("C[")
    )


def test_separate_rounding():
    # A fused multiply-add would produce -2**-54 in lane zero.
    delta = 2.0**-27
    a = np.array([[-1.0, 1 + delta]])
    b = np.array([[1.0, 1.0], [1 - delta, 2.0]])
    unit = gemm(1, 2, 2, rows=1, width=2)
    _, (result,) = unit.executor()(A=a, B=b)
    assert result[0, 0] == 0
    assert "-ffp-contract=off" in unit.target.compiler.toolchain.cflags


@pytest.mark.parametrize(
    "args,reason",
    [
        ((0, 3, 4, 2, 4, False), "positive"),
        ((2, True, 4, 2, 4, False), "positive"),
        ((2, 3, 4, 17, 4, False), "rows"),
        ((2, 3, 4, 2, 3, False), "width"),
        ((2, 3, 4, 2, 4, 1), "boolean"),
        ((2, 3, 8193, 2, 8, True), "512 KiB"),
        ((2**30, 2, 1, 2, 4, False), "32-bit"),
    ],
)
def test_invalid_parameters(args, reason):
    m, n, k, rows, width, pack = args
    with pytest.raises(ValueError, match=reason):
        gemm(m, n, k, rows=rows, width=width, pack=pack)
