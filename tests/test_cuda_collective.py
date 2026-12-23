"""The CUDA target with a collective: the code loopy writes, and its refusals.

A collective is a step a warpgroup takes together on tiles: here CuTe's
warpgroup MMA, behind ``loopty::sm90::mma_bf16_64x128``. These tests need
neither nvcc nor a device: they hold what loopy writes for a kernel that
stages two tiles in shared memory and calls the collective on them (one
statement per thread, with the tiles' addresses, the header included before
the kernel) and the contract's refusals in words. Building and running the
code needs CUTLASS, nvcc and an sm_90a device; that is not done here.
"""

from __future__ import annotations

import loopy as lp
import numpy as np
import pytest
from examples.cuda import gemm_bf16
from examples.cuda.hopper.mma import mma_bf16_64x128
from loopy.diagnostic import LoopyError
from loopy.target.cuda import vec

from loopty.backends.cuda import CudaTarget
from loopty.backends.cuda.collectives import CollectiveCallable, Operand


def _tile_kernel(
    space: lp.AddressSpace = lp.AddressSpace.LOCAL,
    *,
    sa_shape: tuple[int, ...] = (8, 128),
    sa_tile: str = "[k1, m1]: sa[k1, m1]",
    sa_alignment: int | None = 128,
    sa_store: str = "sa[tid // 128, tid % 128]",
    target: lp.target.TargetBase | None = None,
    callable_: CollectiveCallable | None = None,
    threads: int = 256,
    group: str = "tid // 128",
    around: tuple[str, str] = ("", ""),
    domain: str = "",
    tags: dict[str, str] | None = None,
) -> lp.TranslationUnit:
    """Two tiles staged in shared memory and the collective called on them.

    ``sa``'s declaration, the store into it (one element per thread) and
    the sub-array passed for it vary per test; so do the block's size, the
    group index the call passes, what the call is wrapped in (``around``,
    the lines before and after it), more of the domain and more tags.
    """
    before, after = around
    knl = lp.make_kernel(
        f"{{ [tid, z, r2, k1, m1, k2, m2, q, u]: 0 <= tid < {threads} and 0 <= z < 64 "
        "and 0 <= r2 < 64 and 0 <= k1, k2 < 8 and 0 <= m1, m2 < 128 "
        f"and 0 <= q <= 1 and 0 <= u <= 1 {domain} }}",
        f"""
        for tid
            for z
                acc[z] = 0 {{id=zero}}
            end
            {sa_store} = a[tid // 128, tid % 128] {{id=lda}}
            sb[tid // 128, tid % 128] = b[tid // 128, tid % 128] {{id=ldb}}
            ... lbarrier {{id=bar, dep=lda:ldb}}
            {before}
            [r2]: acc[r2] = mma_bf16_64x128([r2]: acc[r2], {sa_tile}, \
                [k2, m2]: sb[k2, m2], {group}) {{id=mma, dep=bar:zero}}
            {after}
            c[tid, 0] = acc[0] {{dep=mma}}
        end
        """,
        [
            lp.GlobalArg("a", vec.uint4, shape=(8, 128)),
            lp.GlobalArg("b", vec.uint4, shape=(8, 128)),
            lp.GlobalArg("c", np.float32, shape=(threads, 1)),
            lp.TemporaryVariable("sa", vec.uint4, shape=sa_shape,
                                 address_space=space, alignment=sa_alignment),
            lp.TemporaryVariable("sb", vec.uint4, shape=(8, 128),
                                 address_space=lp.AddressSpace.LOCAL, alignment=128),
            lp.TemporaryVariable("acc", np.float32, shape=(64,),
                                 address_space=lp.AddressSpace.PRIVATE),
        ],
        target=target if target is not None else CudaTarget("sm_90a"),
        name="tile",
        lang_version=(2018, 2),
        silenced_warnings=["unused_inames"],
    )
    knl = lp.tag_inames(knl, {"tid": "l.0", "z": "unr", **(tags or {})})
    return lp.register_callable(
        knl, "mma_bf16_64x128",
        callable_ if callable_ is not None else mma_bf16_64x128.callable())


def _calls(t_unit: lp.TranslationUnit) -> list[str]:
    code = lp.generate_code_v2(t_unit).device_code()
    return [line.strip() for line in code.splitlines() if "mma_bf16_64x128(" in line]


def _mma_with_tile_alignment(align: int) -> CollectiveCallable:
    """The MMA's contract with the tiles' alignment raised to ``align`` bytes,
    as a swizzled layout would ask."""
    base = mma_bf16_64x128.callable()
    operands = tuple(
        Operand(op.name, op.dtype, op.space, op.shape, op.written, op.strides, align)
        if op.space == "shared" else op
        for op in base.operands
    )
    return CollectiveCallable(base.name, base.name_in_target, base.header,
                              base.group, operands, archs=base.archs)


def test_call_is_one_statement_with_the_tiles_addresses() -> None:
    code = lp.generate_code_v2(_tile_kernel()).device_code()
    assert '#include "loopty/cuda/sm90.cuh"' in code
    assert code.index("#include") < code.index('extern "C"')
    calls = [line.strip() for line in code.splitlines() if "mma_bf16_64x128(" in line]
    assert calls == [
        "loopty::sm90::mma_bf16_64x128(&(acc[0]), &(sa[0]), &(sb[0]), tIdx(x) / 128);"
    ]
    assert "__launch_bounds__(256)" in code
    assert "__attribute__ ((aligned (128)))" in code


def test_a_tile_in_the_wrong_space_is_refused_in_words() -> None:
    with pytest.raises(LoopyError, match="reads a in shared memory"):
        lp.generate_code_v2(_tile_kernel(space=lp.AddressSpace.PRIVATE))


def test_a_call_inside_an_expression_is_refused() -> None:
    callable_ = CollectiveCallable(
        "f", "g", "h.cuh", 128,
        (Operand("acc", "float32", "registers", (64,), written=True),),
        archs=("sm_80",),
    )
    with pytest.raises(LoopyError, match="statement of its own"):
        callable_.emit_call(None, None, None)


def test_the_architecture_is_part_of_the_target() -> None:
    assert CudaTarget("sm_90a") == CudaTarget("sm_90a")
    assert CudaTarget("sm_90a") != CudaTarget("sm_80")
    with pytest.raises(ValueError, match="invalid CUDA architecture"):
        CudaTarget("invalid")
    with pytest.raises(LoopyError, match="written for sm_90a"):
        lp.generate_code_v2(_tile_kernel(target=CudaTarget("sm_80")))


def test_a_transposed_tile_is_refused_in_words() -> None:
    # The right shape, (8, 128), read across a (128, 8) array: strides (1, 8).
    t_unit = _tile_kernel(sa_shape=(128, 8), sa_tile="[k1, m1]: sa[m1, k1]",
                          sa_store="sa[tid % 128, tid // 128]")
    with pytest.raises(LoopyError, match=r"strides \(128, 1\)"):
        lp.generate_code_v2(t_unit)


def test_a_window_into_a_wider_array_is_refused_in_words() -> None:
    # An (8, 128) window of an (8, 256) array: strides (256, 1).
    t_unit = _tile_kernel(sa_shape=(8, 256), sa_tile="[k1, m1]: sa[k1, m1 + 128]")
    with pytest.raises(LoopyError, match=r"has strides \(256, 1\)"):
        lp.generate_code_v2(t_unit)


def test_a_tile_of_a_stack_of_tiles_is_accepted() -> None:
    # The second of two tiles: strides (128, 1), starting 1024 uint4 in.
    t_unit = _tile_kernel(sa_shape=(2, 8, 128), sa_tile="[k1, m1]: sa[1, k1, m1]",
                          sa_store="sa[1, tid // 128, tid % 128]")
    assert _calls(t_unit) == [
        "loopty::sm90::mma_bf16_64x128(&(acc[0]), &(sa[1024]), &(sb[0]), "
        "tIdx(x) / 128);"
    ]


def test_the_start_of_a_tile_is_checked_against_the_layouts_alignment() -> None:
    # A tile of a flat array, starting 4 uint4 (64 bytes) in: aligned for the
    # unswizzled layout (16 bytes), not for one that asks for 128.
    flat = {"sa_shape": (1028,), "sa_tile": "[k1, m1]: sa[128*k1 + m1 + 4]",
            "sa_store": "sa[tid + 4]"}
    assert _calls(_tile_kernel(**flat)) == [
        "loopty::sm90::mma_bf16_64x128(&(acc[0]), &(sa[4]), &(sb[0]), tIdx(x) / 128);"
    ]
    refused = "128-byte boundary; the kernel's sub-array starts 4"
    with pytest.raises(LoopyError, match=refused):
        lp.generate_code_v2(
            _tile_kernel(**flat, callable_=_mma_with_tile_alignment(128)))


def test_an_array_declared_with_too_small_an_alignment_is_refused() -> None:
    t_unit = _tile_kernel(sa_alignment=None, callable_=_mma_with_tile_alignment(128))
    with pytest.raises(LoopyError, match="Declare it with alignment=128"):
        lp.generate_code_v2(t_unit)


def test_a_target_without_the_architecture_is_refused_in_words() -> None:
    t_unit = _tile_kernel(target=lp.CudaTarget())
    with pytest.raises(LoopyError, match="written for sm_90a"):
        lp.generate_code_v2(t_unit)


def test_the_build_takes_the_architecture_from_the_target() -> None:
    from loopty.backends.cuda.build import build_kernel

    with pytest.raises(ValueError, match="names no architecture"):
        build_kernel(_tile_kernel(target=lp.CudaTarget()))


# {{{ who reaches the call


def test_a_block_that_is_not_a_whole_number_of_groups_is_refused() -> None:
    with pytest.raises(LoopyError, match="block of 192 threads is not a whole number"):
        lp.generate_code_v2(_tile_kernel(threads=192))


@pytest.mark.parametrize("threads", [384, 512])
def test_a_block_of_more_groups_than_the_tiles_hold_is_refused(threads: int) -> None:
    # The A tile holds two warpgroups' 64 rows; a third would read past it.
    with pytest.raises(LoopyError, match=(
            rf"has tiles for 2 groups of 128 threads .* block of {threads} threads "
            rf"is {threads // 128} groups.* Make the block 256 threads or fewer")):
        lp.generate_code_v2(_tile_kernel(threads=threads))


@pytest.mark.parametrize("threads", [128, 256])
def test_a_block_of_as_many_groups_as_the_tiles_hold_is_accepted(threads: int) -> None:
    assert len(_calls(_tile_kernel(threads=threads))) == 1


def test_a_group_past_the_tiles_is_refused_by_the_reference_body() -> None:
    acc = np.zeros((128, 64), np.float32)
    tile = np.zeros((8, 128), vec.uint4)
    for wg in (2, -1):
        with pytest.raises(ValueError, match="has tiles for 2 groups"):
            mma_bf16_64x128(acc, tile, tile, wg)


def test_a_block_of_two_thread_axes_is_refused() -> None:
    t_unit = lp.add_inames_for_unused_hw_axes(
        _tile_kernel(around=("for u", "end"), tags={"u": "l.1"}))
    with pytest.raises(LoopyError, match=r"along one thread axis \(l.0\)"):
        lp.generate_code_v2(t_unit)


def test_a_call_under_a_condition_is_refused() -> None:
    t_unit = _tile_kernel(around=("if tid < 128", "end"))
    with pytest.raises(LoopyError, match="under a condition"):
        lp.generate_code_v2(t_unit)


def test_a_loop_whose_trip_count_depends_on_the_thread_is_refused() -> None:
    # The second pass over q is made by the second warpgroup only.
    t_unit = _tile_kernel(around=("for q", "end"), domain="and 128 q <= tid")
    with pytest.raises(LoopyError, match="does not cover the whole block of 256"):
        lp.generate_code_v2(t_unit)


def test_a_loop_every_thread_runs_alike_is_accepted() -> None:
    t_unit = _tile_kernel(around=("for q", "end"))
    assert _calls(t_unit) == [
        "loopty::sm90::mma_bf16_64x128(&(acc[0]), &(sa[0]), &(sb[0]), tIdx(x) / 128);"
    ]


@pytest.mark.parametrize("group", ["tid // 64", "0", "(tid + 128) // 128"])
def test_the_group_index_must_be_passed_as_it_is(group: str) -> None:
    with pytest.raises(LoopyError, match=r"group, as tid // 128; the call passes"):
        lp.generate_code_v2(_tile_kernel(group=group))


# }}}


# {{{ @collective and the reference body


def test_collective_reads_its_contract_from_the_keywords() -> None:
    from loopty.backends.cuda import collective, group_index, registers, shared

    @collective("ns::f", header="h.cuh", threads=128, archs=("sm_80",),
                acc=registers("float32", 4, written=True),
                tile=shared("uint4", (8, 128), align=16), wg=group_index())
    def f(acc, tile, wg):
        return acc + wg

    assert [op.name for op in f.operands] == ["acc", "tile", "wg"]
    assert f.operands[1].align == 16 and f.operands[2].space == "group index"
    assert f.callable().name_in_target == "ns::f"
    out = f(np.zeros((128, 4), np.float32), np.zeros((8, 128), vec.uint4), 1)
    assert (out == 1).all()
    with pytest.raises(ValueError, match=r"acc as float32 of shape \(128, 4\)"):
        f(np.zeros((64, 4), np.float32), np.zeros((8, 128), vec.uint4), 1)


def test_collective_refuses_operands_that_do_not_name_the_arguments() -> None:
    from loopty.backends.cuda import collective, registers

    with pytest.raises(TypeError, match="Name each argument once"):
        @collective("ns::f", header="h.cuh", threads=128, archs=("sm_80",),
                    acc=registers("float32", 4))
        def f(acc, b):
            return acc


def _tile(values: np.ndarray) -> np.ndarray:
    """A 128 x 64 bfloat16 tile in the MMA's (8, 128) uint4 layout."""
    from examples.cuda.hopper.mma import bfloat16_bits

    bits = bfloat16_bits(values)  # (128, 64): (m, k)
    lanes = bits.reshape(128, 8, 8).transpose(1, 0, 2)  # [k // 8, m, k % 8]
    return np.ascontiguousarray(lanes).view(np.dtype(vec.uint4)).reshape(8, 128)


def test_the_fragment_map_covers_each_cell_of_the_tile_once() -> None:
    from examples.cuda.hopper.mma import _fragment

    rows, cols = _fragment()
    cells = rows * 128 + cols
    assert rows.shape == (128, 64) and rows.max() == 63 and cols.max() == 127
    assert np.array_equal(np.sort(cells.ravel()), np.arange(64 * 128))


def test_the_reference_body_is_the_product_on_integer_tiles() -> None:
    rng = np.random.default_rng(7)
    a = rng.integers(-3, 4, (128, 64)).astype(np.float32)
    b = rng.integers(-3, 4, (128, 64)).astype(np.float32)
    acc = rng.integers(-5, 6, (128, 64)).astype(np.float32)
    from examples.cuda.hopper.mma import _fragment

    rows, cols = _fragment()
    for wg in (0, 1):
        out = mma_bf16_64x128(acc, _tile(a), _tile(b), wg)
        product = a[64 * wg:64 * wg + 64].astype(np.float64) @ b.T.astype(np.float64)
        assert np.array_equal(out, (acc + product[rows, cols]).astype(np.float32))


def test_bfloat16_rounds_to_nearest_even() -> None:
    from examples.cuda.hopper.mma import bfloat16_bits, bfloat16_values

    x = np.array([1.0, 1 + 2**-8, 1 + 3 * 2**-9, -2.5, np.inf, 0.0], np.float32)
    assert list(bfloat16_values(bfloat16_bits(x))) == [1.0, 1.0, 1 + 2**-7, -2.5,
                                                       np.inf, 0.0]
    assert bfloat16_bits(np.float32(np.nan)) == 0x7FC0


def test_the_accumulation_bound_counts_blocks_of_sixteen() -> None:
    from examples.cuda.hopper.mma import accumulation_error_bound

    assert accumulation_error_bound(64, 1.0) == 4 * 2.0**-22
    assert accumulation_error_bound(2048, 2.0) == 128 * 2.0**-21
    assert accumulation_error_bound(17, 1.0) == 2 * 2.0**-22


# }}}


# {{{ the example's kernel


def test_the_example_gemm_is_written_with_one_call_per_k_step() -> None:
    example = gemm_bf16
    loop = example.k_loop(example.gemm_kernel())
    assert loop.startswith("for (int kt = 0; kt <= -1 + nkt; ++kt)")
    assert loop.count("loopty::sm90::mma_bf16_64x128(") == 1
    assert ("loopty::sm90::mma_bf16_64x128(&(acc[0]), &(sA[0]), &(sB[0]), "
            "tIdx(x) / 128);") in loop
    assert loop.count("__syncthreads()") == 2
    assert loop.index("fence_shared_to_async") < loop.index("mma_bf16_64x128")
    code = lp.generate_code_v2(example.gemm_kernel()).device_code()
    assert '#include "loopty/cuda/sm90.cuh"' in code
    assert "__launch_bounds__(256)" in code


# }}}
