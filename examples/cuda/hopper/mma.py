"""BF16 tile contract, host reference and accumulation model for Hopper."""

from __future__ import annotations

from typing import Any

import numpy as np

from loopty.backends.cuda import collective, group_index, registers, shared

# {{{ bfloat16 on the host


def bfloat16_bits(values: Any) -> np.ndarray:
    """The bfloat16 nearest each value (ties to even), as its 16 bits."""
    single = np.ascontiguousarray(values, dtype=np.float32)
    bits = single.view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    nan = np.isnan(single)
    out = rounded.astype(np.uint16)
    out[nan] = 0x7FC0
    return out


def bfloat16_values(bits: Any) -> np.ndarray:
    """The values of bfloat16 bits, as float32 (exactly)."""
    wide = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16
    return wide.view(np.float32)


def accumulation_error_bound(depth: int, magnitude: Any) -> Any:
    """How far a warpgroup MMA's FP32 result may be from the exact sum, by a model.

    ``depth`` is K, the number of products summed into each result, and
    ``magnitude`` is ``sum_k |a_ik| |b_kj|`` for that result. The model: the
    tensor core adds K/16 blocks, each of 16 products (exact: a product of
    two bfloat16 values fits in FP32) together with the accumulator, and
    each block's addition is off by at most 2^-22 of the block's own
    magnitude plus the accumulator's, allowing for truncation instead of
    rounding and for the alignment of the addends. Summed over the blocks,
    the error is at most ``(K / 16) 2^-22 magnitude``. This is a model of the
    hardware, not a guarantee of it: the device tests hold the device to it.
    """
    blocks = -(-int(depth) // 16)
    return blocks * 2.0**-22 * np.asarray(magnitude, dtype=np.float64)


# }}}


# {{{ the warpgroup MMA


def _bfloat16_tile(tile: np.ndarray) -> np.ndarray:
    """A 128 x 64 bfloat16 tile from its (8, 128) ``uint4`` layout, as float64.

    Element (m, k) is lane ``k % 8`` of ``tile[k // 8, m]``.
    """
    lanes = np.ascontiguousarray(tile).view(np.uint16).reshape(8, 128, 8)
    return bfloat16_values(lanes.transpose(1, 0, 2).reshape(128, 64)).astype(np.float64)


def _fragment() -> tuple[np.ndarray, np.ndarray]:
    """Where register r of thread t of a warpgroup sits in its 64 x 128 tile."""
    t = np.arange(128)[:, None]
    r = np.arange(64)[None, :]
    rows = (t % 32) // 4 + 16 * (t // 32) + 8 * ((r // 2) % 2)
    cols = 2 * (t % 4) + r % 2 + 8 * (r // 4)
    return rows, cols


@collective(
    "loopty::sm90::mma_bf16_64x128",
    header="loopty/cuda/sm90.cuh",
    threads=128,
    archs=("sm_90a",),
    acc=registers("float32", 64, written=True),
    a=shared("uint4", (8, 128), align=16),
    b=shared("uint4", (8, 128), align=16),
    wg=group_index(count=2),
)
def mma_bf16_64x128(acc: np.ndarray, a: np.ndarray, b: np.ndarray,
                    wg: int) -> np.ndarray:
    """acc += a b^T on one warpgroup's 64 x 128 tile, BF16 in, FP32 accumulated.

    The operands, as the call passes them:

    * ``acc``: this thread's 64 float32 registers of the warpgroup's 64 x 128
      accumulator, written in place. Register r of thread t (of the group)
      holds row ``(t % 32) // 4 + 16 (t // 32) + 8 ((r // 2) % 2)`` and
      column ``2 (t % 4) + r % 2 + 8 (r // 4)``;
    * ``a``: the block's 128 x 64 BF16 tile of A in shared memory, as 8 x 128
      ``uint4`` (eight BF16 each): element (m, k) is lane ``k % 8`` of
      ``a[k // 8, m]`` (CuTe's K-major interleaved layout, no swizzle);
    * ``b``: the 128 x 64 tile of B, laid out as ``a``;
    * both tiles: row-major ``(8, 128)`` sub-arrays (strides ``(128, 1)``),
      starting on a 16-byte boundary (the shared-memory descriptor holds the
      start address in 16-byte units; this layout has no swizzle);
    * ``wg``: the warpgroup, ``tid // 128``, 0 or 1 (a block has at most two
      warpgroups), whose rows ``64 wg`` to ``64 wg + 63`` of ``a`` it
      multiplies.

    The function is ``loopty::sm90::mma_bf16_64x128`` of
    ``loopty/cuda/sm90.cuh``: CuTe's ``SM90_64x128x16_F32BF16BF16_SS``, four
    k-blocks of 16, completed (``wgmma.wait_group 0``) before it returns.

    The reference body sums each result's 64 products exactly (in float64,
    where the products and sums of bfloat16 values of moderate range are
    exact) and rounds once to float32; the tensor core adds them in blocks
    of 16, within :func:`accumulation_error_bound`. On integer inputs small
    enough that every partial sum is an integer below 2^24, the two agree
    bit for bit.
    """
    tile_a, tile_b = _bfloat16_tile(a), _bfloat16_tile(b)
    product = tile_a[64 * wg:64 * wg + 64] @ tile_b.T
    rows, cols = _fragment()
    return (acc.astype(np.float64) + product[rows, cols]).astype(np.float32)


# }}}
