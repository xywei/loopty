"""Inspect the CUDA launch and the lifetime of its FP64 warp accumulators."""

import loopy as lp
import numpy as np
import pytest

from loopty.loopy_ext.cuda import gemm, launch


@pytest.mark.parametrize(
    "m,n,warps,grid,threads",
    [(8, 8, 1, 1, 32), (16, 32, 2, 4, 64), (24, 48, 3, 6, 96), (8, 256, 32, 1, 1024)],
)
def test_full_warps(m, n, warps, grid, threads):
    assert launch(m, n, warps=warps) == (grid, threads)
    unit = gemm(m, n, 4, warps=warps)
    code = lp.generate_code_v2(unit).device_code()
    assert f"__launch_bounds__({threads})" in code
    assert "if (" not in code and "return;" not in code
    assert code.count("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64") == 1


def test_accumulator_lifetime():
    unit = gemm(16, 32, 12, warps=2)
    entry = lp.preprocess_kernel(unit).default_entrypoint
    assert [(arg.name, arg.shape) for arg in entry.args] == [
        ("A", (16, 12)),
        ("B", (12, 32)),
        ("C", (16, 32)),
    ]
    outer = {"block", "tid"}
    insns = entry.id_to_insn
    mma = insns["mma"]
    assert mma.within_inames == outer | {"step"}
    assert not mma.predicates
    assert mma.depends_on == {"load_a", "load_b", "zero0", "zero1"}
    for i in (0, 1):
        reg = f"c{i}"
        acc = entry.temporary_variables[reg]
        assert acc.address_space == lp.AddressSpace.PRIVATE
        assert acc.shape == () and acc.dtype.numpy_dtype == np.float64
        init, store = insns[f"zero{i}"], insns[f"store{i}"]
        assert init.within_inames == store.within_inames == outer
        assert str(init.assignee) == str(store.expression) == reg
        assert init.expression == 0 and "mma" in store.depends_on
        assert reg in mma.read_variables
        assert reg in mma.assignee_var_names()
    code = lp.generate_code_v2(unit).device_code()
    assert code.index("c1 =") < code.index("for (") < code.index("mma.sync")
    assert code.index("mma.sync") < code.index("C[")
    assert '"+d"(c0), "+d"(c1)' in code


@pytest.mark.parametrize(
    "m,n,k,warps,message",
    [
        (4, 8, 4, 1, "m must"),
        (0, 8, 4, 1, "m must"),
        (8, 8, 4, 2, "n must"),
        (8, 8.0, 4, 1, "n must"),
        (8, 8, 6, 1, "k must"),
        (8, 8, -4, 1, "k must"),
        (8, 8, 4, True, "warps"),
        (8, 8, 4, 0, "warps"),
        (8, 8, 4, 33, "warps"),
        (2**34, 8, 4, 1, "grid"),
        (8, 8, 2**58, 1, "address space"),
    ],
)
def test_unsupported_shapes(m, n, k, warps, message):
    with pytest.raises(ValueError, match=message):
        gemm(m, n, k, warps=warps)
