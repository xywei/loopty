"""CPU GEMM, including separate FP64 rounding and both edge tiles."""

import pickle

import loopy as lp
import numpy as np
import pytest
from benchmarks.kernels.cpu import compiler_flags, gemm

from loopty.backends.lower import _process_compiler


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
        < code.index("out_1_3 = acc1_0[3]")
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
    assert "-ffp-contract=off" in unit.default_entrypoint.options.build_options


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


@pytest.mark.parametrize(
    "block_k,transpose_a,transpose_b",
    [(1, True, False), (4, False, True), (32, True, True)],
)
def test_blocked_order_and_tails(block_k, transpose_a, transpose_b):
    m, n, k = 5, 7, 9
    unit = gemm(
        m,
        n,
        k,
        rows=2,
        width=4,
        pack=True,
        block_k=block_k,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
    )
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(m, k)), rng.normal(size=(k, n))
    expected = np.zeros((m, n))
    for s in range(k):
        expected += a[:, s, None] * b[None, s, :]
    _, (result,) = unit.executor()(
        A=a.T.copy() if transpose_a else a, B=b.T.copy() if transpose_b else b
    )
    np.testing.assert_array_equal(result, expected)
    kernel = unit.default_entrypoint
    assert kernel.temporary_variables["panel"].shape == (min(k, block_k), 4)
    assert kernel.id_to_insn["fill"].within_inames == {"tile_c", "tile_k", "s", "lane"}
    assert kernel.id_to_insn["accumulate"].read_variables == {"A", "panel", "C"}
    if block_k < k:
        code = lp.generate_code_v2(unit).device_code()
        assert (
            code.index("tile_c = 0")
            < code.index("tile_k = 0")
            < code.index("B[")
            < code.index("tile_r = 0")
        )


def test_long_reduction_uses_bounded_scratch():
    unit = gemm(2, 3, 8193, rows=2, width=8, pack=True, block_k=128)
    assert unit.default_entrypoint.temporary_variables["panel"].shape == (128, 8)


def test_fma_permission():
    unit = gemm(3, 2, 4, rows=2, width=2, pack=True, block_k=2, contract=True)
    flags = unit.default_entrypoint.options.build_options
    assert "-ffp-contract=fast" in flags
    assert "-fno-fast-math" in flags
    a = np.arange(12, dtype=float).reshape(3, 4)
    b = np.arange(8, dtype=float).reshape(4, 2)
    _, (result,) = unit.executor()(A=a, B=b)
    np.testing.assert_array_equal(result, a @ b)


@pytest.mark.parametrize(
    "opts,reason",
    [
        (dict(pack=False, block_k=1), "requires pack=True"),
        (dict(pack=True, block_k=0), "positive integer"),
        (dict(pack=True, block_k=True), "positive integer"),
        (dict(contract=1), "boolean"),
        (dict(native=1), "boolean"),
    ],
)
def test_invalid_block_options(opts, reason):
    with pytest.raises(ValueError, match=reason):
        gemm(3, 2, 4, rows=2, width=2, **opts)


def test_native_flags():
    unit = gemm(2, 3, 4, rows=2, width=4, native=True)
    flags = compiler_flags(native=True)
    assert flags == ("-fno-fast-math", "-ffp-contract=off", "-march=native")
    assert tuple(unit.default_entrypoint.options.build_options) == flags
    assert "-march=native" not in compiler_flags()


@pytest.mark.parametrize(
    "vectors,block_k,n",
    [(2, None, 16), (2, 2, 13), (4, None, 5), (4, 3, 17)],
)
def test_multiple_vectors(vectors, block_k, n):
    m, k, width = 5, 7, 4
    unit = gemm(
        m, n, k, rows=2, width=width, vectors=vectors, pack=True, block_k=block_k
    )
    rng = np.random.default_rng(23)
    a, b = rng.normal(size=(m, k)), rng.normal(size=(k, n))
    expected = np.zeros((m, n))
    for s in range(k):
        expected += a[:, s, None] * b[None, s, :]
    _, (out,) = unit.executor()(A=a, B=b)
    np.testing.assert_array_equal(out, expected)
    kernel = unit.default_entrypoint
    assert kernel.temporary_variables["panel"].shape == (block_k or k, width * vectors)
    body = kernel.id_to_insn["accumulate"].code
    assert body.count("const double a = A[") == 2
    assert body.count("+= a * b") == 2 * vectors
    assert f"out_1_{width * vectors - 1} = acc1_{vectors - 1}[{width - 1}]" in body


@pytest.mark.parametrize(
    "vectors,pack,reason",
    [
        (True, True, "vectors"),
        (3, True, "vectors"),
        (2, False, "pack=True"),
        (4, True, "512 KiB"),
    ],
)
def test_invalid_vectors(vectors, pack, reason):
    with pytest.raises(ValueError, match=reason):
        gemm(1, 2, 2049, rows=1, width=8, vectors=vectors, pack=pack)


def test_builds_share_the_compiler_but_keep_independent_flags():
    compiler = _process_compiler()
    original = tuple(compiler.toolchain.cflags)
    strict = gemm(2, 3, 4, rows=2, width=4)
    fast = gemm(2, 3, 4, rows=2, width=4, contract=True, native=True)
    assert strict.target.compiler is fast.target.compiler is compiler
    assert tuple(compiler.toolchain.cflags) == original
    assert tuple(strict.default_entrypoint.options.build_options) == compiler_flags()
    data = pickle.dumps(fast)
    assert compiler.tempdir.encode() not in data
    restored = pickle.loads(data)
    assert restored.target.compiler is compiler
    assert tuple(restored.default_entrypoint.options.build_options) == compiler_flags(
        contract=True, native=True
    )
