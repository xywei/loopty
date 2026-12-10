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


def _tile_kernel(space: lp.AddressSpace = lp.AddressSpace.LOCAL) -> lp.TranslationUnit:
    knl = lp.make_kernel(
        "{ [tid, z, r2, k1, m1, k2, m2]: 0 <= tid < 256 and 0 <= z < 64 "
        "and 0 <= r2 < 64 and 0 <= k1, k2 < 8 and 0 <= m1, m2 < 128 }",
        """
        for tid
            for z
                acc[z] = 0 {id=zero}
            end
            sa[tid // 128, tid % 128] = a[tid // 128, tid % 128] {id=lda}
            sb[tid // 128, tid % 128] = b[tid // 128, tid % 128] {id=ldb}
            ... lbarrier {id=bar, dep=lda:ldb}
            [r2]: acc[r2] = mma_bf16_64x128([r2]: acc[r2], [k1, m1]: sa[k1, m1], \
                [k2, m2]: sb[k2, m2], tid // 128) {id=mma, dep=bar:zero}
            c[tid, 0] = acc[0] {dep=mma}
        end
        """,
        [
            lp.GlobalArg("a", vec.uint4, shape=(8, 128)),
            lp.GlobalArg("b", vec.uint4, shape=(8, 128)),
            lp.GlobalArg("c", np.float32, shape=(256, 1)),
            lp.TemporaryVariable("sa", vec.uint4, shape=(8, 128),
                                 address_space=space, alignment=128),
            lp.TemporaryVariable("sb", vec.uint4, shape=(8, 128),
                                 address_space=lp.AddressSpace.LOCAL, alignment=128),
            lp.TemporaryVariable("acc", np.float32, shape=(64,),
                                 address_space=lp.AddressSpace.PRIVATE),
        ],
        target=CuteCudaTarget("sm_90a"),
        name="tile",
        lang_version=(2018, 2),
        silenced_warnings=["unused_inames"],
    )
    knl = lp.tag_inames(knl, {"tid": "l.0", "z": "unr"})
    return lp.register_callable(knl, "mma_bf16_64x128", mma_bf16_64x128())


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


def test_a_value_where_a_tile_is_due_is_refused() -> None:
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
