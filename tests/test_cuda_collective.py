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
from loopy.diagnostic import LoopyError
from loopy.target.cuda import vec

from loopty.cuda.collective import CollectiveCallable, Operand, mma_bf16_64x128
from loopty.cuda.target import CuteCudaTarget


def _tile_kernel(
    space: lp.AddressSpace = lp.AddressSpace.LOCAL,
    *,
    sa_shape: tuple[int, ...] = (8, 128),
    sa_tile: str = "[k1, m1]: sa[k1, m1]",
    sa_alignment: int | None = 128,
    sa_store: str = "sa[tid // 128, tid % 128]",
    target: lp.target.TargetBase | None = None,
    callable_: CollectiveCallable | None = None,
) -> lp.TranslationUnit:
    """Two tiles staged in shared memory and the collective called on them.

    ``sa``'s declaration, the store into it (one element per thread) and
    the sub-array passed for it vary per test.
    """
    knl = lp.make_kernel(
        "{ [tid, z, r2, k1, m1, k2, m2]: 0 <= tid < 256 and 0 <= z < 64 "
        "and 0 <= r2 < 64 and 0 <= k1, k2 < 8 and 0 <= m1, m2 < 128 }",
        f"""
        for tid
            for z
                acc[z] = 0 {{id=zero}}
            end
            {sa_store} = a[tid // 128, tid % 128] {{id=lda}}
            sb[tid // 128, tid % 128] = b[tid // 128, tid % 128] {{id=ldb}}
            ... lbarrier {{id=bar, dep=lda:ldb}}
            [r2]: acc[r2] = mma_bf16_64x128([r2]: acc[r2], {sa_tile}, \
                [k2, m2]: sb[k2, m2], tid // 128) {{id=mma, dep=bar:zero}}
            c[tid, 0] = acc[0] {{dep=mma}}
        end
        """,
        [
            lp.GlobalArg("a", vec.uint4, shape=(8, 128)),
            lp.GlobalArg("b", vec.uint4, shape=(8, 128)),
            lp.GlobalArg("c", np.float32, shape=(256, 1)),
            lp.TemporaryVariable("sa", vec.uint4, shape=sa_shape,
                                 address_space=space, alignment=sa_alignment),
            lp.TemporaryVariable("sb", vec.uint4, shape=(8, 128),
                                 address_space=lp.AddressSpace.LOCAL, alignment=128),
            lp.TemporaryVariable("acc", np.float32, shape=(64,),
                                 address_space=lp.AddressSpace.PRIVATE),
        ],
        target=target if target is not None else CuteCudaTarget("sm_90a"),
        name="tile",
        lang_version=(2018, 2),
        silenced_warnings=["unused_inames"],
    )
    knl = lp.tag_inames(knl, {"tid": "l.0", "z": "unr"})
    return lp.register_callable(
        knl, "mma_bf16_64x128", callable_ if callable_ is not None else mma_bf16_64x128())


def _calls(t_unit: lp.TranslationUnit) -> list[str]:
    code = lp.generate_code_v2(t_unit).device_code()
    return [line.strip() for line in code.splitlines() if "mma_bf16_64x128(" in line]


def _mma_with_tile_alignment(align: int) -> CollectiveCallable:
    """The MMA's contract with the tiles' alignment raised to ``align`` bytes,
    as a swizzled layout would ask."""
    base = mma_bf16_64x128()
    operands = tuple(
        Operand(op.name, op.dtype, op.space, op.shape, op.written, op.strides, align)
        if op.space == "shared" else op
        for op in base.operands
    )
    return CollectiveCallable(base.name, base.name_in_target, base.header,
                              base.group, operands)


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
    )
    with pytest.raises(LoopyError, match="statement of its own"):
        callable_.emit_call(None, None, None)


def test_the_architecture_is_part_of_the_target() -> None:
    assert CuteCudaTarget("sm_90a") == CuteCudaTarget("sm_90a")
    with pytest.raises(ValueError, match="sm_80"):
        CuteCudaTarget("sm_80")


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
        "loopty::sm90::mma_bf16_64x128(&(acc[0]), &(sa[1024]), &(sb[0]), tIdx(x) / 128);"
    ]


def test_the_start_of_a_tile_is_checked_against_the_layouts_alignment() -> None:
    # A tile of a flat array, starting 4 uint4 (64 bytes) in: aligned for the
    # unswizzled layout (16 bytes), not for one that asks for 128.
    flat = {"sa_shape": (1028,), "sa_tile": "[k1, m1]: sa[128*k1 + m1 + 4]",
            "sa_store": "sa[tid + 4]"}
    assert _calls(_tile_kernel(**flat)) == [
        "loopty::sm90::mma_bf16_64x128(&(acc[0]), &(sa[4]), &(sb[0]), tIdx(x) / 128);"
    ]
    with pytest.raises(LoopyError, match="128-byte boundary; the kernel's sub-array starts 4"):
        lp.generate_code_v2(_tile_kernel(**flat, callable_=_mma_with_tile_alignment(128)))


def test_an_array_declared_with_too_small_an_alignment_is_refused() -> None:
    t_unit = _tile_kernel(sa_alignment=None, callable_=_mma_with_tile_alignment(128))
    with pytest.raises(LoopyError, match="Declare it with alignment=128"):
        lp.generate_code_v2(t_unit)


def test_a_target_without_the_architecture_is_refused_in_words() -> None:
    t_unit = _tile_kernel(target=lp.CudaTarget())
    with pytest.raises(LoopyError, match="written for sm_90a"):
        lp.generate_code_v2(t_unit)


def test_the_build_takes_the_architecture_from_the_target() -> None:
    from loopty.cuda.build import build_kernel

    with pytest.raises(ValueError, match="names no architecture"):
        build_kernel(_tile_kernel(target=lp.CudaTarget()))
